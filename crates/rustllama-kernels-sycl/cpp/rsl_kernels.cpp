// rustllama SYCL kernel translation unit.
//
// Phase 3 ships the first real GPU kernel: `rsl_gemm_f16` — a naive
// tiled F16 GEMM. The other entry points still stub in this phase;
// they fill in incrementally as the model forward pass moves piece-by-
// piece onto the GPU. Compiles to a no-op when SYCL isn't available
// (so non-Intel build hosts can still link without SYCL headers).
//
// Build:
//   `crates/rustllama-kernels-sycl/build.rs` invokes Intel `icx`:
//      icx -fsycl -fsycl-targets=spir64_gen -O3 -DRUSTLLAMA_HAS_SYCL cpp/rsl_kernels.cpp
//   When `RUSTLLAMA_HAS_SYCL` is undefined (no Intel oneAPI toolchain)
//   the stubs below compile under a stock C++ toolchain, which keeps
//   the build working without SYCL headers.

#include "../include/rsl_kernels.h"
#include "rsl_formats.h" // RSL_FMT_*: the blocks' weight format codes (OUT_DIR)

#include <algorithm>
#include <cmath> // INFINITY — MSVC leaks it via <windows.h>; clang/icpx needs this
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept> // std::runtime_error (P17 delta-net scratch alloc failure)
#include <string>

// Stash the most-recent USM allocation diagnostic. Set on every
// failed `sycl::malloc_shared`; consumed (and cleared) by the Rust
// side via `rsl_consume_last_usm_alloc_diag` so a diagnostic event
// surfaces in the engine's tracing log. Defined here so both the
// allocator and the consume-fn link to the same instance.
std::string g_last_usm_alloc_diag;

#if !defined(RUSTLLAMA_HAS_SYCL)
#error "rustllama-kernels-sycl is real-only; build with icx/icpx -fsycl -DRUSTLLAMA_HAS_SYCL (see build.rs)."
#endif
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

// IQ-family codebook tables, generated from rustllama-gguf at
// build time (see kernels-sycl/build.rs `generate_iq_grids_inl`).
// Pulled in via the build script's `-I$OUT_DIR` include path.
#include "iq_grids.inl"

#ifdef _WIN32
#include <windows.h>
#endif

struct rsl_stream {
    sycl::queue q;
    // Copies of the queue's device + context, kept by value so the
    // interop accessors below have stable addresses to hand out. The
    // SYCL runtime copies devices/contexts cheaply (they're
    // reference-counted handles), so the extra fields cost ~16 bytes.
    // Required because `sycl::queue::get_device()` / `get_context()`
    // return BY VALUE, which means no stable address to take a
    // pointer of — and oneDNN's SYCL interop functions need raw
    // `sycl::device*` / `sycl::context*` pointers.
    sycl::device dev;
    sycl::context ctx;
    // Reusable device-USM scratch for embedding-lookup token IDs.
    // Sized lazily on first use; grows monotonically to the largest
    // batch seen this run. Avoids the per-call `malloc_device` +
    // `wait()` round-trip that dominated decode (n_ids=1 per token).
    // Freed in `rsl_stream_destroy` below.
    int32_t* embed_ids_scratch = nullptr;
    std::size_t embed_ids_capacity = 0;
    // The decode block's shared-USM slab (activations, staged norms / biases, the
    // flash-decode split partials). Kept across calls and grown on demand — a
    // malloc_shared + free per layer per token was pure overhead. Freed in
    // `rsl_stream_destroy`.
    float* blk_slab = nullptr;
    std::size_t blk_slab_cap = 0;
    // The decode block's per-layer slots (shared USM): each layer's K / V row and its
    // staged norms / inv_freq / biases. A chained layer (submitted without a sync)
    // leaves its K / V row in its slot until `rsl_decode_block_drain`, and a later
    // layer stages its vectors into its OWN slot while earlier layers' kernels may
    // still be reading theirs. `blk_lslab_stride` floats a slot.
    float* blk_lslab = nullptr;
    std::size_t blk_lslab_cap = 0;
    std::size_t blk_lslab_stride = 0;
    // Layers queued without a sync since the last drain (their slots are live).
    bool blk_chain = false;
    // `blk_slab[0..d_model)` holds the residual the last block left there.
    bool blk_hidden_ok = false;
    // The PREFILL block's shared-USM slab (`rsl_prefill_block_usm`): a chunk's
    // activations, grown on demand. `pf_slab[0..pf_hidden_elems)` holds the residual
    // the last prefill block left there when `pf_hidden_ok`.
    float* pf_slab = nullptr;
    std::size_t pf_slab_cap = 0;
    std::size_t pf_hidden_elems = 0;
    bool pf_hidden_ok = false;
    // An ATTENTION-ONLY prefill block (`flags` bit 3, a MoE layer) left the chunk's FFN
    // input — the post-attention norm — at `pf_slab[pf_hidden_elems..)` for the router and
    // `rsl_moe_prefill_usm`.
    bool pf_ffn_in_ok = false;
    // The MoE prefill FFN's shared-USM scratch (`rsl_moe_prefill_usm`): the routing tables,
    // the sorted rows' activations, the shared expert's, the int8 codes. Grown on demand.
    float* mp_slab = nullptr;
    std::size_t mp_cap = 0;
    // Its kernels were queued with no wait since (they read the routing tables).
    bool mp_inflight = false;
    // The MoE decode FFN's shared-USM slab (`rsl_moe_ffn_usm`): the staged router input,
    // then each picked expert's silu(gate)·up row. Grown on demand.
    float* moe_slab = nullptr;
    std::size_t moe_slab_cap = 0;
    // Its expert tables (`RslMoeTab`, shared USM): slot 0 for a call that stages x, slot 1
    // for one that reuses it (the shared expert), so the second never overwrites a table
    // the first call's kernels are reading.
    void* moe_tab = nullptr;
    // Calls reusing the staged x since it was staged (see `rsl_moe_ffn_usm`).
    int moe_reuse_calls = 0;
    // The host-batched int8 GEMM's activation scratch (`rsl_batched_gemm_w8a8_usm`): N·K
    // codes and the per-32 scales / sums, grown on demand.
    int8_t* bg_xq = nullptr;
    float* bg_xd = nullptr;
    float* bg_xs = nullptr;
    std::size_t bg_cap = 0;
};

// Intel XMX/DPAS joint_matrix bf16 GEMM, gated on RSL_SYCL_XMX (build.rs sets it
// when RUSTLLAMA_SYCL_XMX=1). Included here so its extern "C" host entry can see
// `struct rsl_stream` (uses s->q). Real DPAS path on Arc (Xe-HPG) / PVC
// (Xe-HPC); a -2 "unavailable" stub otherwise, so the non-XMX (Iris Xe) build +
// behavior is byte-for-byte unchanged. WRITE-BLIND: compile-only, no XMX HW here.
#include "rsl_xmx.hpp"

// Forward declarations of the OCP Microscaling (MX) element decoders,
// whose definitions live far below beside the MX weight matvecs
// (~line 9134). Declared up here so the quantized-KV MX row-dequant
// helpers in the anonymous namespace below can call them; these are the
// same file-scope (external-linkage) `inline` entities, so no duplicate
// definition is introduced — we just make the names visible early.
inline float rsl_mx_e8m0_to_f32(uint8_t s);
inline float rsl_mx_e2m1_to_f32(uint8_t code);
inline float rsl_mx_e3m2_to_f32(uint8_t c);
inline float rsl_mx_e4m3_to_f32(uint8_t b);

namespace {

// Convert a u16 IEEE-754 binary16 bit pattern to f32. SYCL's
// `sycl::half` lacks a direct from_bits, so we round-trip via
// memcpy onto a sycl::half-shaped storage. Used only on the device
// side to load A/B values.
inline float bits_to_f32(uint16_t bits) {
    sycl::half h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

inline uint16_t f32_to_bits(float v) {
    sycl::half h = static_cast<sycl::half>(v);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

// Local work-group size for our 1D kernels. Hand-picked instead of
// letting SYCL auto-derive from `MAX_WORK_GROUPS_3D`, because the
// Iris Xe / Tiger Lake compute-runtime (driver `32.0.101.7076` and
// also `32.0.101.7xxx` from March 2026) reports the limit as
// `{u32::MAX, u32::MAX, u32::MAX}`, which makes the SYCL runtime
// over-allocate / crash when sizing the work-group internally.
//
// 64 is the Intel iGPU sweet spot: matches the typical sub-group
// size on Gen12LP EUs, fits multiple work-groups per slice, and
// works on every Intel GPU we care about (Iris Xe / Arc / Lunar
// Lake). The autotuner (phase 5) will sweep this per `(device,
// kernel, problem-shape)` once we have correctness baselines.
constexpr std::size_t RSL_LWS = 64;

// Pad a logical work-item count up to a multiple of `RSL_LWS` so
// it's a valid nd_range global size. The kernel body then bounds-
// checks `get_global_id(0) >= N` and bails on the tail items.
constexpr std::size_t round_up_to_lws(std::size_t n) {
    return ((n + RSL_LWS - 1) / RSL_LWS) * RSL_LWS;
}

// Per-thread error state. The catch handlers in the
// `RSL_FFI_BODY_*` macros increment this counter and copy the
// exception message into `g_last_error`. Rust consumes both via
// `rsl_consume_error_count` + `rsl_get_last_error_message`
// after every FFI call so a swallowed exception turns into a
// SyclError on the Rust side, which the engine treats as
// "kernel failed — fall back to CPU" rather than silently
// producing garbage output.
thread_local int g_rsl_error_count = 0;
thread_local std::string g_rsl_last_error;

// Side channel for surfacing the *exact* `ze_result_t` from a
// failed `zeMemAllocHost` call inside the L0 import path. The
// public return value of `rsl_try_import_win32_handle_as_usm`
// stays at our 0-4 category code so the Rust enum stays stable;
// the L0 code goes here for diagnostics. Rust drains it via
// `rsl_consume_last_l0_import_code` after each call.
thread_local uint32_t g_rsl_last_l0_import_code = 0;

// Log a SYCL/C++ exception to stderr, record it for Rust to
// consume, and swallow it. Used by the `RSL_FFI_*` macros below
// so a thrown `sycl::exception` (OOM, kernel-launch failure,
// JIT error, etc.) never escapes an `extern "C"` boundary into
// Rust — which would otherwise abort the process with
// `fatal runtime error: Rust cannot catch foreign exceptions`.
inline void log_ffi_exception(const char* fn, const char* what) {
    std::fprintf(stderr, "[rsl-sycl] %s threw: %s\n", fn, what);
    std::fflush(stderr);
    ++g_rsl_error_count;
    // Best-effort string copy; if `string::operator=` itself
    // throws (allocator OOM in an OOM scenario) we just leave
    // the previous message in place. The counter is what Rust
    // gates on; the message is only diagnostic.
    try {
        g_rsl_last_error = std::string(fn) + ": " + what;
    } catch (...) {
        // ignore — counter is enough to signal failure
    }
}

// ------------------------------------------------------------
// Quantized-KV dequant helpers (device-side). Byte-exact ports of
// the CPU reference dequant in rustllama-kernels-cpu
// (q4_0_kv.rs / nvfp4.rs / turboquant.rs). Each writes one
// dequantized KV row of `head_dim` f32 into `row`. Used by the
// quantized-KV FlashAttention kernels below, which dequantize a
// whole K (then V) row per kv position — same element order as the
// CPU kernels' dequant-into-scratch + online_softmax_attn_f32_scratch
// so `doctor --sycl-parity` matches within tolerance.
// ------------------------------------------------------------

// Cap on head_dim so the per-work-item dequant buffer is fixed-size
// (private memory). The kernels reject larger head_dim so the caller
// falls back to the CPU kernel.
constexpr int RSL_FLASH_MAX_HEAD_DIM = 256;

// Q4_0 KV row: 18 B / 32 elems, embedded f16 scale;
// weight = (nibble - 8) * d.
inline void deq_q4_0_row(const uint8_t* p, float* row, int head_dim) {
    int nb = head_dim / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * 18;
        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = bits_to_f32(d_bits);
        const uint8_t* qs = blk + 2;
        int o = b * 32;
        for (int j = 0; j < 16; ++j) {
            row[o + j]      = (float)((int)(qs[j] & 0x0F) - 8) * d;
            row[o + j + 16] = (float)((int)(qs[j] >> 4) - 8) * d;
        }
    }
}

// FP8 E4M3 -> f32 for the K/V scale bytes: the one decoder, `rsl_mx_e4m3_to_f32`
// (exact 2^e by ldexp, the CPU reference's bits).
inline float rsl_flash_e4m3_to_f32(uint8_t b) { return rsl_mx_e4m3_to_f32(b); }

// NVFP4 KV row: 9 B / 16 elems, interleaved nibbles (lo->2j, hi->2j+1)
// + FP8 E4M3 scale byte. Codebook = E2M1 signed table.
inline void deq_nvfp4_row(const uint8_t* p, float* row, int head_dim) {
    const float codebook[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    int nb = head_dim / 16;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * 9;
        float scale = rsl_flash_e4m3_to_f32(blk[8]);
        int o = b * 16;
        for (int j = 0; j < 8; ++j) {
            uint8_t byte = blk[j];
            int lo = byte & 0x0F;
            int hi = (byte >> 4) & 0x0F;
            row[o + j * 2]     = codebook[lo] * scale;
            row[o + j * 2 + 1] = codebook[hi] * scale;
        }
    }
}

// OCP Microscaling (MX) KV rows: 32 elements per block, one trailing
// E8M0 shared-scale byte, weight = scale * decode(code). Same block
// layout as the MXFP weight matvecs (~line 9190) and byte-exact with the
// CPU dequant in rustllama-gguf (dequant_mxfp4/6/8). Each writes one
// dequantized KV row of `head_dim` f32 (sequential element order, so the
// dot product against `q_usm` matches), then the flash kernels below run
// the identical online-softmax as NVFP4. head_dim % 32 == 0.

// MXFP4 KV row: 17 B / 32 elems — 16 bytes of two E2M1 nibbles each
// (low nibble -> elem 2j, high -> elem 2j+1) + byte[16] = E8M0 scale.
inline void deq_mxfp4_row(const uint8_t* p, float* row, int head_dim) {
    int nb = head_dim / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * 17;
        const float scale = rsl_mx_e8m0_to_f32(blk[16]);
        int o = b * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[j];
            row[o + j * 2]     = rsl_mx_e2m1_to_f32(byte & 0x0F) * scale;
            row[o + j * 2 + 1] = rsl_mx_e2m1_to_f32((byte >> 4) & 0x0F) * scale;
        }
    }
}

// MXFP6 KV row: 25 B / 32 elems — 24-byte little-endian bitstream of 32
// six-bit E3M2 codes (elem j at bit 6j; for j not a multiple of 4 it
// spans two adjacent bytes) + byte[24] = E8M0 scale. Read a 16-bit LE
// window (zero high byte once past the 24-byte code region) and shift
// out 6 bits — byte-for-byte with dequant_mxfp6 / the MXFP6 matvec.
inline void deq_mxfp6_row(const uint8_t* p, float* row, int head_dim) {
    int nb = head_dim / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * 25;                  // 24 code bytes ...
        const float scale = rsl_mx_e8m0_to_f32(blk[24]);  // + scale
        int o = b * 32;
        for (int j = 0; j < 32; ++j) {
            const int bitpos = j * 6;
            const int byte_idx = bitpos >> 3;   // / 8
            const int bit_off = bitpos & 7;     // % 8
            const uint32_t lo = blk[byte_idx];
            // j=31 ends exactly on the 24-byte boundary, so only pull the
            // high byte when it still lies inside the code region.
            const uint32_t hi = (byte_idx + 1 < 24)
                ? static_cast<uint32_t>(blk[byte_idx + 1]) : 0u;
            const uint32_t word = lo | (hi << 8);
            const uint8_t code =
                static_cast<uint8_t>((word >> bit_off) & 0x3Fu);
            row[o + j] = rsl_mx_e3m2_to_f32(code) * scale;
        }
    }
}

// MXFP8 KV row: 33 B / 32 elems — 32 E4M3 bytes (one per element) +
// byte[32] = E8M0 scale. Byte-for-byte with dequant_mxfp8.
inline void deq_mxfp8_row(const uint8_t* p, float* row, int head_dim) {
    int nb = head_dim / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * 33;
        const float scale = rsl_mx_e8m0_to_f32(blk[32]);
        int o = b * 32;
        for (int j = 0; j < 32; ++j)
            row[o + j] = rsl_mx_e4m3_to_f32(blk[j]) * scale;
    }
}

// TurboQuant KV row: unpack signed codes (bits in {1,2,4,8}), multiply
// by the row's separate scale, then inverse WHT (forward butterfly +
// 1/N). Matches turboquant::dequantize_row's op order (scale BEFORE the
// transform). head_dim must be a power of two.
inline void deq_tq_row(const uint8_t* p, float scale, int bits,
                       float* row, int head_dim) {
    int max_level = (bits == 1) ? 1 : ((bits == 2) ? 1 : ((bits == 4) ? 7 : 127));
    unsigned mask = (bits == 1) ? 0x1u : ((bits == 2) ? 0x3u : ((bits == 4) ? 0xFu : 0xFFu));
    for (int i = 0; i < head_dim; ++i) {
        int bit_off = i * bits;
        int byte_idx = bit_off >> 3;
        int bit_in = bit_off & 7;
        unsigned cell = (unsigned)p[byte_idx] >> bit_in;
        if (bit_in + bits > 8) {
            int spill = bit_in + bits - 8;
            int shift = bits - spill;
            cell |= (unsigned)p[byte_idx + 1] << shift;
        }
        unsigned u = cell & mask;
        int code = (bits == 1) ? ((u == 0) ? -1 : 1) : ((int)u - max_level);
        row[i] = (float)code * scale;
    }
    // Inverse WHT = forward WHT (butterfly) then * (1/N).
    for (int h = 1; h < head_dim; h <<= 1) {
        for (int i = 0; i < head_dim; i += (h << 1)) {
            for (int j = i; j < i + h; ++j) {
                float a = row[j];
                float bqv = row[j + h];
                row[j]     = a + bqv;
                row[j + h] = a - bqv;
            }
        }
    }
    float inv_n = 1.0f / (float)head_dim;
    for (int i = 0; i < head_dim; ++i) row[i] *= inv_n;
}

}  // namespace

// Wrap a function body in `try { ... } catch` so any SYCL or std
// exception is logged + swallowed instead of unwinding past the
// C ABI. `RSL_FFI_BODY_VOID(name, ...)` is for `void`-returning
// entry points; `RSL_FFI_BODY_RET(name, default, ...)` is for the
// few that return a value (returns `default` on exception).
//
// Usage:
//   void rsl_foo(...) RSL_FFI_BODY_VOID("rsl_foo", { ...body... })
//   int  rsl_bar(...) RSL_FFI_BODY_RET("rsl_bar", -1, { ...body... })
#define RSL_FFI_BODY_VOID(fn_name, ...)                                 \
    {                                                                    \
        /* Clear any stale error from a prior consume-less caller so   */ \
        /* the post-call `rsl_consume_error_count` reflects only THIS   */ \
        /* call's outcome. */                                            \
        g_rsl_error_count = 0;                                           \
        try __VA_ARGS__                                                  \
        catch (const std::exception& e) { log_ffi_exception(fn_name, e.what()); } \
        catch (...) { log_ffi_exception(fn_name, "unknown C++ exception"); } \
    }

#define RSL_FFI_BODY_RET(fn_name, default_val, ...)                     \
    {                                                                    \
        g_rsl_error_count = 0;                                           \
        try __VA_ARGS__                                                  \
        catch (const std::exception& e) { log_ffi_exception(fn_name, e.what()); return default_val; } \
        catch (...) { log_ffi_exception(fn_name, "unknown C++ exception"); return default_val; } \
    }


extern "C" {


rsl_stream* rsl_stream_create(int device_index) RSL_FFI_BODY_RET("rsl_stream_create", nullptr, {
    // Backend selection.
    //
    // Default policy: prefer the **Level Zero** backend over OpenCL.
    // L0 enables the USM-shared-allocation import fast-path and is
    // typically 20-50% faster on Intel iGPU/Arc for our kernel mix.
    // OpenCL is the universal fallback — kept available for drivers
    // where L0 is missing or buggy. Override via the env var
    // `RUSTLLAMA_SYCL_BACKEND`:
    //
    //   - unset / "auto" / "level_zero" → prefer L0, fall back to
    //     OpenCL with a runtime warning if no L0 GPU is visible.
    //   - "opencl"                      → force OpenCL (skip L0 even
    //     when available; useful when an L0 driver bug surfaces).
    //   - "any"                         → take the SYCL runtime's
    //     default selection (legacy behavior).
    //
    // ONEAPI_DEVICE_SELECTOR env var (Intel's official knob) is
    // honored too — if the SYCL runtime has already filtered the
    // device list, we operate on that filtered set. Our preference
    // is additive: we further-filter within whatever the runtime
    // gives us.
    const char* prefer_env = std::getenv("RUSTLLAMA_SYCL_BACKEND");
    std::string prefer = prefer_env ? std::string(prefer_env) : std::string("level_zero");
    // Normalize to lowercase + trim hyphens for matching.
    for (auto& c : prefer) { c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }

    auto all_gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (all_gpus.empty()) {
        return nullptr;
    }

    // Partition by backend so we can prefer one without losing the
    // others as a fallback.
    std::vector<sycl::device> l0_gpus;
    std::vector<sycl::device> ocl_gpus;
    std::vector<sycl::device> other_gpus;
    for (auto& d : all_gpus) {
        auto b = d.get_backend();
        if (b == sycl::backend::ext_oneapi_level_zero) {
            l0_gpus.push_back(d);
        } else if (b == sycl::backend::opencl) {
            ocl_gpus.push_back(d);
        } else {
            other_gpus.push_back(d);
        }
    }

    // Pick the working set based on the preference + availability.
    std::vector<sycl::device>* chosen = nullptr;
    const char* chosen_label = "";
    if (prefer == "opencl") {
        if (!ocl_gpus.empty()) {
            chosen = &ocl_gpus;
            chosen_label = "opencl (forced)";
        } else if (!l0_gpus.empty()) {
            chosen = &l0_gpus;
            chosen_label = "level_zero (opencl requested but unavailable)";
        } else {
            chosen = &other_gpus;
            chosen_label = "other (opencl + l0 both unavailable)";
        }
    } else if (prefer == "any" || prefer == "default") {
        chosen = &all_gpus;
        chosen_label = "any (runtime default)";
    } else {
        // "level_zero", "l0", "auto", anything-else → prefer L0.
        if (!l0_gpus.empty()) {
            chosen = &l0_gpus;
            chosen_label = "level_zero (preferred)";
        } else if (!ocl_gpus.empty()) {
            chosen = &ocl_gpus;
            chosen_label = "opencl (level_zero unavailable, fell back)";
        } else {
            chosen = &other_gpus;
            chosen_label = "other (level_zero + opencl unavailable)";
        }
    }
    if (chosen == nullptr || chosen->empty()) {
        return nullptr;
    }
    if (device_index < 0 ||
        static_cast<std::size_t>(device_index) >= chosen->size()) {
        return nullptr;
    }

    // In-order queue: enforces FIFO ordering on submitted command
    // groups and lets the SYCL runtime use a leaner internal
    // command-pool. On Intel iGPU (Iris Xe / Arc) with oneAPI
    // 2026, out-of-order queues were observed to throw
    // `std::bad_alloc` on every `q.submit` after a few hundred
    // calls — the in-order path is the supported fast path on
    // those drivers. Our forward pass is inherently sequential
    // (every kernel `.wait()`s its predecessor anyway), so we
    // lose nothing.
    sycl::property_list props{ sycl::property::queue::in_order() };
    sycl::queue q((*chosen)[device_index], props);
    // Copy the device + context out of the queue so the interop
    // accessors below have stable addresses. SYCL device/context
    // handles are reference-counted, so the copies don't duplicate
    // underlying runtime resources — just bump refcounts.
    auto dev = q.get_device();
    auto ctx = q.get_context();
    auto* s = new (std::nothrow) rsl_stream{
        std::move(q), std::move(dev), std::move(ctx)
    };
    // Diagnostic: leave the chosen-backend label in a per-process
    // static so the Rust side's `rsl_stream_backend` log can pair it
    // with the numeric backend id. The label is set on every stream
    // creation but the log only fires once per process.
    static const char* g_backend_label = "";
    g_backend_label = chosen_label;
    (void)g_backend_label; // currently used only for future telemetry
    return s;
})

// SYCL interop accessors — return raw pointers to the queue/device/
// context stored on the `rsl_stream`. Used by `rustllama-onednn-sys`
// to construct `dnnl_engine_t` + `dnnl_stream_t` via
// `dnnl_sycl_interop_engine_create` / `dnnl_sycl_interop_stream_create`
// without exposing SYCL types across the FFI boundary.
//
// SAFETY contract:
//   - The returned pointers alias the corresponding field on
//     `*stream` and are valid for as long as `*stream` outlives them.
//   - Callers MUST NOT call `delete` on these pointers; the
//     `rsl_stream` owner does that on `rsl_stream_destroy`.
//   - Returns nullptr when `stream == nullptr` so the safe wrappers
//     can handle a None-input gracefully.
void* rsl_stream_sycl_queue(rsl_stream* stream) {
    if (!stream) return nullptr;
    return static_cast<void*>(&stream->q);
}
void* rsl_stream_sycl_device(rsl_stream* stream) {
    if (!stream) return nullptr;
    return static_cast<void*>(&stream->dev);
}
void* rsl_stream_sycl_context(rsl_stream* stream) {
    if (!stream) return nullptr;
    return static_cast<void*>(&stream->ctx);
}

// Returns the numeric `sycl::backend` enum value of the queue's
// runtime backend. Used by Rust to log via `tracing::info!` (which
// reaches `gui.log`) rather than C++ `fprintf(stderr)` (which the
// Tauri GUI process discards). Returns -1 on null input.
//
// Decoding the value Rust-side:
//   0 = host (cpu)
//   1 = opencl
//   2 = ext_oneapi_level_zero        ← L0 import path eligible
//   3 = ext_oneapi_cuda
//   4 = ext_oneapi_hip
//   5 = ext_oneapi_native_cpu
// (Underlying enum is implementation-defined; mapping comes from
// the SYCL spec + libsycl9's `backend_types.hpp`.)
int rsl_stream_backend(rsl_stream* s) RSL_FFI_BODY_RET("rsl_stream_backend", -1, {
    if (s == nullptr) return -1;
    return static_cast<int>(s->q.get_backend());
})

void rsl_stream_destroy(rsl_stream* s) RSL_FFI_BODY_VOID("rsl_stream_destroy", {
    if (s != nullptr) {
        if (s->embed_ids_scratch != nullptr) {
            sycl::free(s->embed_ids_scratch, s->q);
            s->embed_ids_scratch = nullptr;
            s->embed_ids_capacity = 0;
        }
        if (s->blk_slab != nullptr || s->blk_lslab != nullptr || s->pf_slab != nullptr
            || s->bg_xq != nullptr || s->moe_slab != nullptr || s->moe_tab != nullptr
            || s->mp_slab != nullptr)
            s->q.wait();
        if (s->mp_slab != nullptr) sycl::free(s->mp_slab, s->q);
        s->mp_slab = nullptr;
        s->mp_cap = 0;
        if (s->moe_slab != nullptr) sycl::free(s->moe_slab, s->q);
        s->moe_slab = nullptr;
        s->moe_slab_cap = 0;
        if (s->moe_tab != nullptr) sycl::free(s->moe_tab, s->q);
        s->moe_tab = nullptr;
        if (s->bg_xq != nullptr) sycl::free(s->bg_xq, s->q);
        if (s->bg_xd != nullptr) sycl::free(s->bg_xd, s->q);
        if (s->bg_xs != nullptr) sycl::free(s->bg_xs, s->q);
        s->bg_xq = nullptr;
        s->bg_xd = s->bg_xs = nullptr;
        s->bg_cap = 0;
        if (s->pf_slab != nullptr) {
            sycl::free(s->pf_slab, s->q);
            s->pf_slab = nullptr;
            s->pf_slab_cap = 0;
        }
        if (s->blk_slab != nullptr) {
            sycl::free(s->blk_slab, s->q);
            s->blk_slab = nullptr;
            s->blk_slab_cap = 0;
        }
        if (s->blk_lslab != nullptr) {
            sycl::free(s->blk_lslab, s->q);
            s->blk_lslab = nullptr;
            s->blk_lslab_cap = 0;
        }
    }
    delete s;
})

int rsl_sycl_device_count(void) RSL_FFI_BODY_RET("rsl_sycl_device_count", 0, {
    auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    return static_cast<int>(gpus.size());
})

// Per-thread error state accessors used by the Rust safe wrappers
// to detect a swallowed exception after every FFI call. These are
// intentionally NOT wrapped in `RSL_FFI_BODY_*` so a failure to
// read the counter doesn't itself bump the counter and produce a
// feedback loop.
int rsl_consume_error_count(void) {
    int n = g_rsl_error_count;
    g_rsl_error_count = 0;
    return n;
}

void rsl_get_last_error_message(char* buf, int capacity) {
    if (buf == nullptr || capacity <= 0) {
        return;
    }
    const std::size_t to_copy =
        std::min<std::size_t>(g_rsl_last_error.size(),
                              static_cast<std::size_t>(capacity - 1));
    std::memcpy(buf, g_rsl_last_error.data(), to_copy);
    buf[to_copy] = '\0';
}

// Returns the most recent `zeMemAllocHost` `ze_result_t` from
// the L0 import path, then resets it to 0. Diagnostic-only; the
// public import call's return value is the stable surface.
uint32_t rsl_consume_last_l0_import_code(void) {
    uint32_t c = g_rsl_last_l0_import_code;
    g_rsl_last_l0_import_code = 0;
    return c;
}

namespace {
// Write a UTF-8 string into `buf` with capacity `cap` (includes the
// trailing NUL slot). Truncates on overflow and always NUL-terminates.
// No-op when `buf == nullptr` or `cap <= 0`.
inline void write_truncated(const std::string& src, char* buf, int cap) {
    if (buf == nullptr || cap <= 0) {
        return;
    }
    const std::size_t to_copy =
        std::min<std::size_t>(src.size(), static_cast<std::size_t>(cap - 1));
    std::memcpy(buf, src.data(), to_copy);
    buf[to_copy] = '\0';
}
}  // namespace

int rsl_sycl_device_info(int device_index,
                         char* name_out, int name_capacity,
                         char* driver_out, int driver_capacity,
                         uint32_t* vendor_id_out,
                         uint64_t* vram_bytes_out,
                         uint8_t* uuid_out,
                         uint8_t* is_integrated_out) {
    if (device_index < 0) {
        return -1;
    }
    // A zeroed UUID is the "unsupported / unknown" sentinel the Rust side
    // falls back from; fill it whenever the device exposes one.
    if (uuid_out != nullptr) {
        std::memset(uuid_out, 0, 16);
    }
    // Default 0 = discrete (dedicated VRAM); overwritten below from the
    // device's host_unified_memory flag inside the try.
    if (is_integrated_out != nullptr) {
        *is_integrated_out = 0;
    }
    auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (static_cast<std::size_t>(device_index) >= gpus.size()) {
        return -1;
    }
    try {
        const sycl::device& dev = gpus[device_index];
        write_truncated(dev.get_info<sycl::info::device::name>(),
                        name_out, name_capacity);
        write_truncated(dev.get_info<sycl::info::device::driver_version>(),
                        driver_out, driver_capacity);
        if (vendor_id_out != nullptr) {
            *vendor_id_out =
                static_cast<uint32_t>(dev.get_info<sycl::info::device::vendor_id>());
        }
        if (vram_bytes_out != nullptr) {
            *vram_bytes_out =
                static_cast<uint64_t>(dev.get_info<sycl::info::device::global_mem_size>());
        }
        // Integrated vs discrete. `host_unified_memory` is true for a GPU
        // whose memory is physically shared with the host (integrated iGPU
        // like Iris Xe — no separate dedicated VRAM), false for a discrete
        // GPU with its own VRAM (Intel Arc). The placement planner uses
        // this to decide whether `vram_only` can be enforced.
        // NOTE: the authoritative alternative, if host_unified_memory ever
        // proves unreliable across backends, is the Level-Zero property
        // `ZE_DEVICE_PROPERTY_FLAG_INTEGRATED` read via L0 interop
        // (`sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev)` →
        // `zeDeviceGetProperties`).
        if (is_integrated_out != nullptr) {
            *is_integrated_out =
                dev.get_info<sycl::info::device::host_unified_memory>() ? 1 : 0;
        }
        // Stable, driver-invariant device UUID (Level-Zero exposes it via the
        // Intel SYCL extension). Guarded by the aspect so it never throws on a
        // backend (e.g. OpenCL) that doesn't support it — leaving the zeroed
        // sentinel so the fingerprint falls back to vendor/name/vram.
#ifdef SYCL_EXT_INTEL_DEVICE_INFO
        if (uuid_out != nullptr &&
            dev.has(sycl::aspect::ext_intel_device_info_uuid)) {
            auto id = dev.get_info<sycl::ext::intel::info::device::uuid>();
            std::memcpy(uuid_out, id.data(),
                        std::min<std::size_t>(id.size(), 16));
        }
#endif
        return 0;
    } catch (...) {
        // Any SYCL exception during get_info — leave outputs at
        // their post-write_truncated state (could be partially
        // written if name succeeded but driver_version threw) and
        // signal failure.
        return -1;
    }
}

// USM-shared allocator. `sycl::malloc_shared` returns memory page-
// mapped to both host and device; on integrated GPUs (Iris Xe with
// shared LPDDR) this is the same physical pages, on discrete GPUs
// the runtime migrates pages on first device access.
void* rsl_usm_alloc_shared(rsl_stream* s, std::size_t n_bytes) RSL_FFI_BODY_RET("rsl_usm_alloc_shared", nullptr, {
    if (s == nullptr || n_bytes == 0) {
        return nullptr;
    }
    // First try: USM shared. On integrated GPUs (Iris Xe) shared
    // is the same physical pages as host; on discrete Arc the
    // runtime migrates on first device access.
    void* p = sycl::malloc_shared(n_bytes, s->q);
    if (p != nullptr) {
        return p;
    }
    // Diagnostic + fallback. The Intel L0 driver on Iris Xe was
    // observed to fail `malloc_shared` while OpenCL succeeded for
    // the same byte count on the same device. USM aspects vary
    // per backend: L0 may not advertise `usm_shared_allocations`
    // even when the OpenCL path does. Probe the aspect support
    // and fall back to USM host (which on integrated graphics is
    // the same physical memory — GPU + CPU both read it through
    // the same LPDDR controller).
    bool has_shared = s->dev.has(sycl::aspect::usm_shared_allocations);
    bool has_host   = s->dev.has(sycl::aspect::usm_host_allocations);
    bool has_device = s->dev.has(sycl::aspect::usm_device_allocations);
    // Stash the diagnostic in a per-process slot so the Rust side
    // can log it via tracing (C++ fprintf is invisible in the Tauri
    // GUI). Updated on each failure; the Rust side picks it up via
    // `rsl_consume_last_usm_alloc_diag`.
    {
        static std::mutex diag_mu;
        std::lock_guard<std::mutex> g(diag_mu);
        std::ostringstream os;
        os << "malloc_shared failed: bytes=" << n_bytes
           << " has_shared=" << has_shared
           << " has_host=" << has_host
           << " has_device=" << has_device;
        // The diagnostic ring is read by Rust the next time it polls
        // — keep just the most recent message to avoid unbounded
        // growth on repeated failures. `g_last_usm_alloc_diag` is the
        // file-scope std::string defined above.
        ::g_last_usm_alloc_diag = os.str();
    }
    // Host USM fallback. Returns nullptr if even this isn't
    // supported; the caller treats nullptr as "USM unavailable"
    // and falls back to the CPU dispatch path. The
    // `sycl::malloc_host` path is universally supported on every
    // SYCL implementation we ship against, so this should land.
    if (has_host) {
        return sycl::malloc_host(n_bytes, s->q);
    }
    return nullptr;
})

void rsl_usm_free(rsl_stream* s, void* ptr) RSL_FFI_BODY_VOID("rsl_usm_free", {
    if (s == nullptr || ptr == nullptr) {
        return;
    }
    sycl::free(ptr, s->q);
})

// Dedicated-VRAM weight tier: allocate device-local USM and populate
// it from a host source in one shot. `sycl::malloc_device` returns
// memory that is NOT host-accessible — on the integrated Iris Xe it
// is carved from the BIOS-reserved "dedicated" VRAM aperture (shown
// as Dedicated GPU memory), which is separate from the shared-LPDDR /
// system-RAM pool. So a weight placed here fills dedicated VRAM AND
// relieves host-RAM pressure (unlike malloc_shared, which on an iGPU
// is double-resident host RAM). Because device memory can't be
// written through a host pointer, the copy goes through an explicit
// blocking `q.memcpy` H2D (the same idiom the transient host-pointer
// kernels use). Returns the populated device pointer, or nullptr when
// device USM is unavailable / the alloc fails — the caller then falls
// back to the shared tier. Free with rsl_usm_free (sycl::free is
// tier-agnostic).
void* rsl_usm_alloc_device_from_host(rsl_stream* s, const void* src_host, std::size_t n_bytes)
        RSL_FFI_BODY_RET("rsl_usm_alloc_device_from_host", nullptr, {
    if (s == nullptr || src_host == nullptr || n_bytes == 0) {
        return nullptr;
    }
    if (!s->dev.has(sycl::aspect::usm_device_allocations)) {
        return nullptr;
    }
    void* p = sycl::malloc_device(n_bytes, s->q);
    if (p == nullptr) {
        return nullptr;
    }
    try {
        s->q.memcpy(p, src_host, n_bytes).wait();
    } catch (...) {
        // Free the device allocation before surfacing the failure so a
        // transient copy error can't leak the VRAM aperture.
        sycl::free(p, s->q);
        return nullptr;
    }
    return p;
})

// PP-0s (multi-GPU SYCL) — cross-device USM copy: the SYCL twin of the CUDA peer
// transport (`rsl_cuda_memcpy_peer`). `queue.memcpy` copies USM->USM; when `dst`
// and `src` share a context (devices on one platform share oneAPI's default
// context) this is a cross-device transfer, otherwise SYCL host-stages it — so it
// is correct whether or not direct P2P is available, exactly like
// `cudaMemcpyPeerAsync`. On a SINGLE device `src` and `dst` are on the same device
// => a device-local copy (what the peer self-check exercises on 1 SYCL GPU).
// Synchronous. rc: 0 ok, -1 bad args; a SYCL exception maps to the macro's error.
int rsl_sycl_memcpy_peer(rsl_stream* dst_s, void* dst, const void* src,
                         std::size_t n_bytes)
        RSL_FFI_BODY_RET("rsl_sycl_memcpy_peer", -1, {
    if (dst_s == nullptr || dst == nullptr || src == nullptr || n_bytes == 0) {
        return -1;
    }
    dst_s->q.memcpy(dst, src, n_bytes).wait();
    return 0;
})

// Pull the most-recent USM allocation diagnostic into `dst_buf` and
// clear it. Returns the byte length copied (excluding NUL); 0 when
// no diagnostic has been stored since the last consume call. Buffer
// is NUL-terminated when capacity allows. Single-shot so the Rust
// side can log each failure exactly once per occurrence.
int rsl_consume_last_usm_alloc_diag(char* dst_buf, int capacity) RSL_FFI_BODY_RET("rsl_consume_last_usm_alloc_diag", 0, {
    if (dst_buf == nullptr || capacity <= 0) {
        return 0;
    }
    static std::mutex diag_mu;
    std::string take;
    {
        std::lock_guard<std::mutex> g(diag_mu);
        take = std::move(::g_last_usm_alloc_diag);
        ::g_last_usm_alloc_diag.clear();
    }
    if (take.empty()) {
        dst_buf[0] = '\0';
        return 0;
    }
    int n = static_cast<int>(std::min<std::size_t>(take.size(), static_cast<std::size_t>(capacity - 1)));
    std::memcpy(dst_buf, take.data(), static_cast<std::size_t>(n));
    dst_buf[n] = '\0';
    return n;
})

// Naive tiled F16 GEMM: C[M,N] = A[M,K] @ B[K,N], row-major.
//
// Tile dimensions are conservative (16x16) so the same kernel runs on
// integrated GPUs (Iris Xe, 96 EUs, shared LPDDR) and discrete Arc
// devices (A380/A770) without retuning. The autotuner (`rustllama-tuner`,
// phase 5) will sweep tile_m/tile_n/tile_k once we have correctness here.
//
// Accumulation is f32 on-chip to avoid the precision loss that f16
// accumulation incurs over long K; the final write rounds back to f16.
void rsl_gemm_f16(rsl_stream* s,
                  const uint16_t* A, const uint16_t* B, uint16_t* C,
                  int M, int N, int K,
                  int lda, int ldb, int ldc) RSL_FFI_BODY_VOID("rsl_gemm_f16", {
    if (s == nullptr || A == nullptr || B == nullptr || C == nullptr) {
        return;
    }
    constexpr int TILE = 16;
    auto& q = s->q;

    // Allocate USM device buffers, copy in A/B, run kernel, copy out C.
    // Device-side USM keeps the kernel zero-copy on systems where the
    // GPU shares LPDDR with the CPU; on discrete Arc it falls back to
    // an explicit DMA, both handled by the SYCL runtime.
    const std::size_t a_sz = static_cast<std::size_t>(M) * K * sizeof(uint16_t);
    const std::size_t b_sz = static_cast<std::size_t>(K) * N * sizeof(uint16_t);
    const std::size_t c_sz = static_cast<std::size_t>(M) * N * sizeof(uint16_t);
    auto* a_d = sycl::malloc_device<uint16_t>(M * K, q);
    auto* b_d = sycl::malloc_device<uint16_t>(K * N, q);
    auto* c_d = sycl::malloc_device<uint16_t>(M * N, q);
    if (!a_d || !b_d || !c_d) {
        if (a_d) sycl::free(a_d, q);
        if (b_d) sycl::free(b_d, q);
        if (c_d) sycl::free(c_d, q);
        return;
    }
    q.memcpy(a_d, A, a_sz);
    q.memcpy(b_d, B, b_sz);
    q.wait();

    const int M_tiles = (M + TILE - 1) / TILE;
    const int N_tiles = (N + TILE - 1) / TILE;

    sycl::range<2> global(M_tiles * TILE, N_tiles * TILE);
    sycl::range<2> local(TILE, TILE);

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int row = static_cast<int>(it.get_global_id(0));
                const int col = static_cast<int>(it.get_global_id(1));
                if (row >= M || col >= N) {
                    return;
                }
                float acc = 0.0f;
                for (int p = 0; p < K; ++p) {
                    const uint16_t a_bits = a_d[row * lda + p];
                    const uint16_t b_bits = b_d[p * ldb + col];
                    acc += bits_to_f32(a_bits) * bits_to_f32(b_bits);
                }
                c_d[row * ldc + col] = f32_to_bits(acc);
            });
    }).wait();

    q.memcpy(C, c_d, c_sz).wait();
    sycl::free(a_d, q);
    sycl::free(b_d, q);
    sycl::free(c_d, q);
})

// ----- Phase 3.1 kernels: RMSNorm, RoPE, softmax-attn, SwiGLU, embedding -----

// Per-row RMS normalization: y[r,i] = w[i] * x[r,i] / sqrt(mean(x[r,:]^2) + eps).
// One work-item per row — d-dimensional reduction inside the kernel. Suitable
// when n_rows is small (single decode position) up through a few hundred (a
// prefill batch). The reduction is sequential within a work-item, but rows are
// independent so the GPU's many EUs stay busy across them.
void rsl_rmsnorm(rsl_stream* s,
                 const uint16_t* x, const uint16_t* w, uint16_t* y,
                 int n_rows, int d, float eps) RSL_FFI_BODY_VOID("rsl_rmsnorm", {
    if (s == nullptr || x == nullptr || w == nullptr || y == nullptr) return;
    if (n_rows <= 0 || d <= 0) return;
    auto& q = s->q;
    const std::size_t total = static_cast<std::size_t>(n_rows) * d;
    auto* xd = sycl::malloc_device<uint16_t>(total, q);
    auto* wd = sycl::malloc_device<uint16_t>(d, q);
    auto* yd = sycl::malloc_device<uint16_t>(total, q);
    if (!xd || !wd || !yd) {
        if (xd) sycl::free(xd, q);
        if (wd) sycl::free(wd, q);
        if (yd) sycl::free(yd, q);
        return;
    }
    q.memcpy(xd, x, total * sizeof(uint16_t));
    q.memcpy(wd, w, d * sizeof(uint16_t));
    q.wait();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_rows)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int r = static_cast<int>(it.get_global_id(0));
                if (r >= n_rows) return;
                const int base = r * d;
                float sum_sq = 0.0f;
                for (int i = 0; i < d; ++i) {
                    float v = bits_to_f32(xd[base + i]);
                    sum_sq += v * v;
                }
                float scale = 1.0f / sycl::sqrt(sum_sq / static_cast<float>(d) + eps);
                for (int i = 0; i < d; ++i) {
                    float v = bits_to_f32(xd[base + i]);
                    float wv = bits_to_f32(wd[i]);
                    yd[base + i] = f32_to_bits(v * scale * wv);
                }
            });
    }).wait();
    q.memcpy(y, yd, total * sizeof(uint16_t)).wait();
    sycl::free(xd, q);
    sycl::free(wd, q);
    sycl::free(yd, q);
})

// USM-resident FlashAttention decode. Fuses Q·Kᵀ, softmax, and ·V
// via the online-softmax recurrence. One work-item per head:
// walks kv_len positions sequentially, maintains running max/sum/
// output. The cross-`t` dependency rules out parallelism inside a
// single head, but the n_heads-wide outer loop saturates the
// device on typical configs (n_heads = 32+ for 7B-class models).
//
// Mirrors the CPU `gqa_attention_flash_decode` algorithm exactly
// so bit-for-bit parity holds (up to float reduction order).
// `window` (0 = full causal) + `softcap` (0 = off) mirror the CPU reference
// `gqa_attention_flash_decode_capped_windowed`: a sliding window trims the
// attended range to the last `window` cached positions, and the Gemma2
// attention-logit soft-cap `s = c*tanh(s/c)` is applied AFTER the `1/sqrt`
// scale and BEFORE the online-softmax max/exp. Both are passthrough no-ops at
// 0 — the window=0/softcap=0 instruction path is byte-identical to the
// pre-feature kernel (the two guards fold away), so non-SWA / non-Gemma2 models
// are unaffected.
void rsl_flash_attn_decode_usm(rsl_stream* s,
                               const uint16_t* q_usm,
                               const uint16_t* k_usm,
                               const uint16_t* v_usm,
                               uint16_t* out_usm,
                               int n_heads, int n_kv_heads,
                               int head_dim, int max_ctx, int kv_len,
                               int window, float softcap) RSL_FFI_BODY_VOID("rsl_flash_attn_decode_usm", {
    if (s == nullptr || q_usm == nullptr || k_usm == nullptr || v_usm == nullptr || out_usm == nullptr) return;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || kv_len <= 0) {
        // kv_len == 0 case: zero the output and return. We use the
        // submit pattern below to keep the device active.
        if (out_usm != nullptr && n_heads > 0 && head_dim > 0 && s != nullptr) {
            auto& q = s->q;
            std::size_t total = static_cast<std::size_t>(n_heads) * head_dim;
            q.memset(out_usm, 0, total * sizeof(uint16_t)).wait();
        }
        return;
    }
    if ((n_heads % n_kv_heads) != 0) return;
    auto& q = s->q;
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    // Sliding-window lower bound: attend only `[t_start, kv_len)`. Matches the
    // CPU `..._windowed` composition (`start = kv_len - window`, saturating;
    // window==0 or window>=kv_len ⇒ t_start=0 ⇒ full attention).
    const int t_start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_heads)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                if (hh >= n_heads) return;
                const int kv_h = hh / n_gqa;
                const int q_base = hh * head_dim;
                const int out_base = hh * head_dim;
            // PRECISION: keep the running weighted-V accumulator in f32
            // across the whole kv loop, converting to f16 only at the end.
            // The original v1 stored the accumulator in the f16 `out_usm`
            // and read-modified-wrote it EVERY timestep, re-rounding to a
            // 10-bit mantissa on each of up to `kv_len` steps — that
            // per-step requantization was a real precision loss (max_rel
            // ~0.12 vs the f32 CPU reference; v2/v3 keep an f32 accumulator
            // and land ~0.04). A private f32 array covers the whole
            // decode-kernel suite's head_dim<=256 assumption (cf. v2's
            // MAX_DIM_PER_LANE). The rare head_dim>256 (no real model —
            // v2/v3 also reject it) keeps the legacy in-place f16
            // accumulation so v1 stays the universal fallback.
            constexpr int RSL_FA_V1_MAXDIM = 256;
            if (head_dim <= RSL_FA_V1_MAXDIM) {
                float acc[RSL_FA_V1_MAXDIM];
                for (int i = 0; i < head_dim; ++i) acc[i] = 0.0f;
                float m = -INFINITY;
                float l = 0.0f;
                for (int t = t_start; t < kv_len; ++t) {
                    const int k_off = (kv_h * max_ctx + t) * head_dim;
                    // Q · K row.
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) {
                        s_dot += bits_to_f32(q_usm[q_base + i]) * bits_to_f32(k_usm[k_off + i]);
                    }
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    // Online softmax update.
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    // V accumulation with rescale — stays in f32 `acc`.
                    const int v_off = (kv_h * max_ctx + t) * head_dim;
                    for (int i = 0; i < head_dim; ++i) {
                        acc[i] = acc[i] * rescale + p * bits_to_f32(v_usm[v_off + i]);
                    }
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    out_usm[out_base + i] = f32_to_bits(acc[i] * inv_l);
                }
            } else {
                // Legacy in-place f16 accumulation (head_dim > 256 only).
                for (int i = 0; i < head_dim; ++i) {
                    out_usm[out_base + i] = 0;
                }
                float m = -INFINITY;
                float l = 0.0f;
                for (int t = t_start; t < kv_len; ++t) {
                    const int k_off = (kv_h * max_ctx + t) * head_dim;
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) {
                        s_dot += bits_to_f32(q_usm[q_base + i]) * bits_to_f32(k_usm[k_off + i]);
                    }
                    s_dot *= scale;
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    const int v_off = (kv_h * max_ctx + t) * head_dim;
                    for (int i = 0; i < head_dim; ++i) {
                        const float cur = bits_to_f32(out_usm[out_base + i]);
                        const float vv = bits_to_f32(v_usm[v_off + i]);
                        out_usm[out_base + i] = f32_to_bits(cur * rescale + p * vv);
                    }
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    const float cur = bits_to_f32(out_usm[out_base + i]);
                    out_usm[out_base + i] = f32_to_bits(cur * inv_l);
                }
            }
        });
    }).wait();
})

// GPU paged attention (Phase E — SYCL twin): block-table flash-decode. A COPY
// of rsl_flash_attn_decode_usm's v1 one-work-item-per-head body with ONE
// semantic change — K/V are read from the paged-pool device mirror (one
// whole-pool USM slab, byte-identical geometry to the host PagedKvStore AND to
// the CUDA Phase-A slab: off = page*page_stride + layer*layer_stride +
// kv_axis*kv_stride + h*head_stride + pos_in_page*head_dim) via a per-sequence
// block table (logical block -> physical page id), instead of a contiguous
// [n_kv_heads, max_ctx, head_dim] cache. The pool + Q + out are F32 (not f16),
// so this is BIT-EXACT to the CPU reference
// gqa_attention_flash_decode_capped_windowed — the same reference the CUDA
// twin grades against. Online softmax, SWA `window`, and Gemma2 `softcap` are
// IDENTICAL. Offsets are `long`: page*page_stride overflows int for a big pool.
void rsl_flash_attn_decode_paged_usm(rsl_stream* s,
                                     const float* q_usm,
                                     const float* kv_pool,
                                     const int* block_table,
                                     float* out_usm,
                                     int n_heads, int n_kv_heads, int head_dim,
                                     int layer_idx, int n_layers, int page_size,
                                     int kv_len, int window,
                                     float softcap) RSL_FFI_BODY_VOID("rsl_flash_attn_decode_paged_usm", {
    if (s == nullptr || q_usm == nullptr || kv_pool == nullptr ||
        block_table == nullptr || out_usm == nullptr) return;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || page_size <= 0 ||
        n_layers <= 0 || layer_idx < 0 || layer_idx >= n_layers) return;
    if (kv_len <= 0) {
        // Zero the output and return (keeps the device active via the queue).
        if (s != nullptr) {
            auto& q = s->q;
            std::size_t total = static_cast<std::size_t>(n_heads) * head_dim;
            q.memset(out_usm, 0, total * sizeof(float)).wait();
        }
        return;
    }
    if ((n_heads % n_kv_heads) != 0) return;
    if (head_dim > RSL_FLASH_MAX_HEAD_DIM) return;
    auto& q = s->q;
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    const int t_start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    // Paged-pool strides (long: page*page_stride overflows int for a big pool).
    const long head_stride = static_cast<long>(page_size) * head_dim;
    const long kv_stride = static_cast<long>(n_kv_heads) * head_stride;  // kv_axis 1 = V
    const long layer_stride = 2L * kv_stride;
    const long page_stride = static_cast<long>(n_layers) * layer_stride;
    const long layer_base = static_cast<long>(layer_idx) * layer_stride;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_heads)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                if (hh >= n_heads) return;
                const int kv_h = hh / n_gqa;
                const int q_base = hh * head_dim;
                const int out_base = hh * head_dim;
                // f32 accumulator across the whole kv loop (head_dim <= 256).
                float acc[RSL_FLASH_MAX_HEAD_DIM];
                for (int i = 0; i < head_dim; ++i) acc[i] = 0.0f;
                float m = -INFINITY;
                float l = 0.0f;
                for (int t = t_start; t < kv_len; ++t) {
                    // Block-table indirection: logical pos t -> physical page slab.
                    const int block = t / page_size;
                    const int in_page = t - block * page_size;
                    const int page = block_table[block];
                    const long k_off = static_cast<long>(page) * page_stride + layer_base +
                                       static_cast<long>(kv_h) * head_stride +
                                       static_cast<long>(in_page) * head_dim;
                    const long v_off = k_off + kv_stride;  // kv_axis 1 = V
                    // Q · K row.
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) {
                        s_dot += q_usm[q_base + i] * kv_pool[k_off + i];
                    }
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    // Online softmax update.
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    for (int i = 0; i < head_dim; ++i) {
                        acc[i] = acc[i] * rescale + p * kv_pool[v_off + i];
                    }
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    out_usm[out_base + i] = acc[i] * inv_l;
                }
            });
    }).wait();
})

// ============================================================
// FlashAttention v2 (sub-group cooperation)
// ============================================================
//
// Same algorithmic shape as `rsl_flash_attn_decode_usm` (online
// softmax over a single query attending to `kv_len` cached K/V
// positions), but each attention head is processed by a *sub-group*
// of SG_SIZE work-items instead of a single WI. The head_dim is
// striped across SG lanes: lane `i` owns dimensions
// `[i, i+SG_SIZE, i+2*SG_SIZE, ...]`. The per-position Q·K dot
// product is computed by every WI contributing its partial sum,
// then `sycl::reduce_over_group` collapses to the full dot in one
// SG-wide reduction tree (`O(log SG_SIZE)` rather than the v1
// `O(head_dim)` per-WI loop).
//
// Wins over v1:
//   - Dot product is parallel across SG lanes; the linear scan
//     becomes a per-lane partial + one reduce.
//   - V accumulation is parallel across lanes (each lane updates
//     its own slice of the accumulator).
//   - Register pressure per WI drops by ~16x for the Q/output
//     storage — fewer spills on heads with `head_dim ≥ 96`.
//   - Sub-group reductions on Intel Xe map directly onto the
//     `sub_group_shuffle_*` primitives the IR exposes; the
//     compiler doesn't have to invent the reduction tree.
//
// Constraints (caller-enforced; the Rust dispatch hook falls back
// to v1 when these aren't met):
//   - `head_dim % SG_SIZE == 0` — striping requires exact
//     divisibility. SG_SIZE = 16 covers head_dim ∈ {64, 80, 96,
//     112, 128, 160, 192, 256}. head_dim ∈ {48, 88} (rare) fall
//     back.
//   - `head_dim / SG_SIZE <= MAX_DIM_PER_LANE` — caps private-
//     reg array size at compile time so the compiler can unroll
//     the per-lane inner loops. MAX_DIM_PER_LANE = 16 → head_dim
//     ≤ 256.
//   - `n_heads % n_kv_heads == 0` — same GQA invariant as v1.
//
// Layout (matches v1 exactly):
//   q:   [n_heads, head_dim]                  fp16 (USM)
//   k:   [n_kv_heads, max_ctx, head_dim]      fp16 (USM)
//   v:   [n_kv_heads, max_ctx, head_dim]      fp16 (USM)
//   out: [n_heads, head_dim]                  fp16 (USM, written)
//
// Per-WI floating-point op order differs from v1 (parallel partial
// sums with SG reduction vs. serial accumulation), so output is
// *numerically equivalent* not bit-identical. Parity tests gate
// element-wise difference at <= 1e-2 of the v1 / CPU reference.
void rsl_flash_attn_decode_v2_usm(rsl_stream* s,
                                  const uint16_t* q_usm,
                                  const uint16_t* k_usm,
                                  const uint16_t* v_usm,
                                  uint16_t* out_usm,
                                  int n_heads, int n_kv_heads,
                                  int head_dim, int max_ctx, int kv_len,
                                  int window, float softcap) RSL_FFI_BODY_VOID("rsl_flash_attn_decode_v2_usm", {
    if (s == nullptr || q_usm == nullptr || k_usm == nullptr || v_usm == nullptr || out_usm == nullptr) return;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0) return;
    if (kv_len <= 0) {
        auto& q = s->q;
        std::size_t total = static_cast<std::size_t>(n_heads) * head_dim;
        q.memset(out_usm, 0, total * sizeof(uint16_t)).wait();
        return;
    }
    if ((n_heads % n_kv_heads) != 0) return;

    constexpr int SG_SIZE = 16;
    constexpr int MAX_DIM_PER_LANE = 16;  // head_dim <= 256
    if ((head_dim % SG_SIZE) != 0) return;
    const int dim_per_lane = head_dim / SG_SIZE;
    if (dim_per_lane > MAX_DIM_PER_LANE) return;

    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    // SWA lower bound + softcap, same composition as v1 (see its comment).
    const int t_start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;

    auto& q_queue = s->q;
    // Global = n_heads sub-groups × SG_SIZE WIs each. Local = SG_SIZE
    // (one sub-group per WG). Keeping HEADS_PER_WG = 1 simplifies
    // dispatch; v2.1 can pack multiple heads per WG once profiling
    // confirms that's a win on Iris Xe.
    const std::size_t global_size =
        static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(SG_SIZE);
    q_queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_size),
                              sycl::range<1>(SG_SIZE)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = it.get_sub_group();
                const int hh = static_cast<int>(it.get_group(0));
                const int lane = static_cast<int>(it.get_local_id(0));
                if (hh >= n_heads) return;
                const int kv_h = hh / n_gqa;
                const int q_base = hh * head_dim;
                const int out_base = hh * head_dim;
                const int lane_off = lane * dim_per_lane;

                // Load this lane's slice of Q into private regs.
                float q_slice[MAX_DIM_PER_LANE];
                for (int d = 0; d < dim_per_lane; ++d) {
                    q_slice[d] = bits_to_f32(q_usm[q_base + lane_off + d]);
                }
                // Output accumulator slice (private).
                float out_slice[MAX_DIM_PER_LANE];
                for (int d = 0; d < dim_per_lane; ++d) {
                    out_slice[d] = 0.0f;
                }

                float m_state = -INFINITY;
                float l_state = 0.0f;

                for (int t = t_start; t < kv_len; ++t) {
                    const int kv_off = (kv_h * max_ctx + t) * head_dim;
                    // Partial dot — this lane's contribution.
                    float partial = 0.0f;
                    for (int d = 0; d < dim_per_lane; ++d) {
                        const float kv = bits_to_f32(k_usm[kv_off + lane_off + d]);
                        partial += q_slice[d] * kv;
                    }
                    // SG-wide sum → every lane sees the full dot.
                    float full_dot = sycl::reduce_over_group(
                        sg, partial, sycl::plus<float>());
                    full_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) full_dot = softcap * sycl::tanh(full_dot / softcap);
                    // Online softmax update. Every lane computes the
                    // same values (deterministic; m_state/l_state
                    // start identical across lanes and update from
                    // the broadcast full_dot).
                    const float m_new = sycl::fmax(m_state, full_dot);
                    const float rescale =
                        sycl::isfinite(m_state) ? sycl::exp(m_state - m_new) : 0.0f;
                    const float p = sycl::exp(full_dot - m_new);
                    l_state = l_state * rescale + p;
                    m_state = m_new;
                    // V accumulation — each lane updates its slice.
                    for (int d = 0; d < dim_per_lane; ++d) {
                        const float vv = bits_to_f32(v_usm[kv_off + lane_off + d]);
                        out_slice[d] = out_slice[d] * rescale + p * vv;
                    }
                }

                const float inv_l = (l_state > 0.0f) ? 1.0f / l_state : 0.0f;
                for (int d = 0; d < dim_per_lane; ++d) {
                    out_usm[out_base + lane_off + d] = f32_to_bits(out_slice[d] * inv_l);
                }
            });
    }).wait();
})

// ============================================================
// FlashAttention v3 (SLM K/V tiling + sub-group cooperation)
// ============================================================
//
// Builds on v2's sub-group striping by adding *shared local memory*
// (SLM) tiles of K and V. The outer kv-position loop is chunked into
// blocks of `KV_TILE` positions; on each outer iteration the whole
// sub-group cooperatively loads the K_tile + V_tile slabs from USM
// into SLM, then the inner per-position loop reads from SLM only.
//
// Why this is a win on Intel GPUs (Iris Xe / Arc) even at
// HEADS_PER_WG=1:
//   - SLM has deterministic per-EU latency (~5 cycles) and bandwidth
//     that doesn't depend on cache state. USM reads can hit any
//     level of the cache hierarchy and stall the EU unpredictably.
//   - Loads are coalesced cooperatively: all SG_SIZE lanes load
//     adjacent fp16 elements in one transaction, which the GPU
//     vectorizes into a single 32-byte block load. The v2 kernel
//     does per-lane 8-element strided reads, which the L1 may
//     re-coalesce but not as reliably.
//   - The K and V tiles in SLM are reused across every inner-loop
//     iteration of the block, so the per-position dot product reads
//     are pure SLM (one local-memory op per element).
//
// SLM sizing: KV_TILE * head_dim * 2 bytes (K) + same for V.
// With KV_TILE=32 and head_dim<=256 → max 32KB per WG. Iris Xe has
// 64KB SLM per WG, so we have comfortable headroom. For head_dim=64
// (Llama-3-8B): 32*64*4 = 8KB. For head_dim=128 (Qwen2.5-Coder-7B):
// 16KB. For head_dim=256 (some Mistral variants): 32KB.
//
// HEADS_PER_WG=1 in this first cut: one sub-group per WG, so each
// WG processes exactly one attention head. A later v3.1 can pack
// HEADS_PER_WG = n_gqa heads into one WG (when GQA grouping allows
// it) so the K/V tile is loaded once and reused across all heads
// in the group — that's the bigger win.
//
// Constraints (same as v2, plus the SLM check at dispatch time):
//   - head_dim % SG_SIZE == 0  (SG_SIZE = 16; head_dim ∈ {16, 32,
//     48 … 256} covered)
//   - head_dim / SG_SIZE <= MAX_DIM_PER_LANE  (head_dim <= 256)
//   - n_heads % n_kv_heads == 0
//
// Numerical equivalence (not bit-identical) to v2 / v1 / CPU
// reference — same online-softmax recurrence; only the memory path
// changes.
// Templated kernel-body helper for `rsl_flash_attn_decode_v3_usm`.
// Templating on `DIM_PER_LANE` lets the compiler fully unroll the
// inner Q-dot / V-rescale loops at compile time (the most common
// values — 4 for head_dim=64, 8 for head_dim=128 — are the hot
// paths in practice). Falls back to the runtime-sized loop when the
// caller's head_dim doesn't match a specialized DIM_PER_LANE.
// KV_TILE is a compile-time constant. Templating it (E2 attempted
// a 3 × 3 sweep over DIM_PER_LANE × KV_TILE) regressed the icx
// build with "no matching function for call" for the 32/64 variants
// and was never validated on real hardware. Keeping the documented
// default = 32 here unblocks the SYCL build; reintroducing the
// autotuned KV_TILE sweep requires a GPU-validated kernel
// re-implementation as a follow-up.
//
// The surrounding `extern "C" {` (opened at line 180 for the
// FFI exports) gives every declaration C linkage by default, but
// C++ templates are not allowed under C linkage. Wrap the
// template + the generic kernel below in `extern "C++"` so they
// keep C++ linkage while the FFI dispatchers immediately after
// stay under the outer extern "C". Matches the pattern used by
// the other templated kernels in this file (Q4_K_M, Q5_K_M, etc.,
// which close + reopen extern "C" around their templates).
extern "C++" {
template <int DIM_PER_LANE, int SG_SIZE, int KV_TILE_T>
inline void flash_attn_decode_v3_tpl(sycl::queue& q_queue,
                                     const uint16_t* q_usm,
                                     const uint16_t* k_usm,
                                     const uint16_t* v_usm,
                                     uint16_t* out_usm,
                                     int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx, int kv_len,
                                     int window, float softcap) {
    // H11: KV_TILE is now templated so the dispatcher can pick
    // 16/32/64 based on kv_len. 32 was the historic default.
    constexpr int KV_TILE = KV_TILE_T;
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    // SWA lower bound (see v1). The SLM tile loop still walks from 0 and loads
    // whole tiles cooperatively; the per-position guard below skips positions
    // `< t_start` so the online-softmax attends exactly `[t_start, kv_len)`.
    const int t_start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    const std::size_t slm_elems = static_cast<std::size_t>(KV_TILE) * head_dim;
    const std::size_t global_size =
        static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(SG_SIZE);
    q_queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> k_tile(sycl::range<1>(slm_elems), h);
        sycl::local_accessor<uint16_t, 1> v_tile(sycl::range<1>(slm_elems), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_size),
                              sycl::range<1>(SG_SIZE)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = it.get_sub_group();
                const int hh = static_cast<int>(it.get_group(0));
                const int lane = static_cast<int>(it.get_local_id(0));
                if (hh >= n_heads) return;
                const int kv_h = hh / n_gqa;
                const int q_base = hh * head_dim;
                const int out_base = hh * head_dim;
                const int lane_off = lane * DIM_PER_LANE;

                // Q slice in private regs (compile-time unrolled).
                float q_slice[DIM_PER_LANE];
                #pragma unroll
                for (int d = 0; d < DIM_PER_LANE; ++d) {
                    q_slice[d] = bits_to_f32(q_usm[q_base + lane_off + d]);
                }
                float out_slice[DIM_PER_LANE];
                #pragma unroll
                for (int d = 0; d < DIM_PER_LANE; ++d) {
                    out_slice[d] = 0.0f;
                }
                float m_state = -INFINITY;
                float l_state = 0.0f;

                for (int kv_base = 0; kv_base < kv_len; kv_base += KV_TILE) {
                    const int kv_block_end = (kv_base + KV_TILE < kv_len)
                        ? (kv_base + KV_TILE) : kv_len;
                    const int kv_block_size = kv_block_end - kv_base;
                    const int tile_elems = kv_block_size * head_dim;

                    for (int i = lane; i < tile_elems; i += SG_SIZE) {
                        const int t = i / head_dim;
                        const int d = i % head_dim;
                        const int src_off = (kv_h * max_ctx + kv_base + t) * head_dim + d;
                        k_tile[i] = k_usm[src_off];
                        v_tile[i] = v_usm[src_off];
                    }
                    sycl::group_barrier(it.get_group());

                    for (int t_off = 0; t_off < kv_block_size; ++t_off) {
                        // SWA: skip cached positions before the window start.
                        if (kv_base + t_off < t_start) continue;
                        const int tile_off = t_off * head_dim;
                        float partial = 0.0f;
                        #pragma unroll
                        for (int d = 0; d < DIM_PER_LANE; ++d) {
                            const float kv = bits_to_f32(k_tile[tile_off + lane_off + d]);
                            partial += q_slice[d] * kv;
                        }
                        float full_dot = sycl::reduce_over_group(
                            sg, partial, sycl::plus<float>());
                        full_dot *= scale;
                        // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                        if (softcap > 0.0f) full_dot = softcap * sycl::tanh(full_dot / softcap);
                        const float m_new = sycl::fmax(m_state, full_dot);
                        const float rescale =
                            sycl::isfinite(m_state) ? sycl::exp(m_state - m_new) : 0.0f;
                        const float p = sycl::exp(full_dot - m_new);
                        l_state = l_state * rescale + p;
                        m_state = m_new;
                        #pragma unroll
                        for (int d = 0; d < DIM_PER_LANE; ++d) {
                            const float vv = bits_to_f32(v_tile[tile_off + lane_off + d]);
                            out_slice[d] = out_slice[d] * rescale + p * vv;
                        }
                    }

                    sycl::group_barrier(it.get_group());
                }

                const float inv_l = (l_state > 0.0f) ? 1.0f / l_state : 0.0f;
                #pragma unroll
                for (int d = 0; d < DIM_PER_LANE; ++d) {
                    out_usm[out_base + lane_off + d] = f32_to_bits(out_slice[d] * inv_l);
                }
            });
    }).wait();
}

// Generic-`dim_per_lane` fallback kernel — used when head_dim doesn't
// match one of the compile-time-specialized variants above. Same
// algorithm as the templated form; just `dim_per_lane` is runtime.
inline void flash_attn_decode_v3_generic(sycl::queue& q_queue,
                                         const uint16_t* q_usm,
                                         const uint16_t* k_usm,
                                         const uint16_t* v_usm,
                                         uint16_t* out_usm,
                                         int n_heads, int n_kv_heads,
                                         int head_dim, int max_ctx, int kv_len,
                                         int dim_per_lane,
                                         int window, float softcap) {
    constexpr int SG_SIZE = 16;
    constexpr int MAX_DIM_PER_LANE = 16;
    constexpr int KV_TILE = 32;
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    // SWA lower bound (see v1 / the templated v3 helper).
    const int t_start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    const std::size_t slm_elems = static_cast<std::size_t>(KV_TILE) * head_dim;
    const std::size_t global_size =
        static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(SG_SIZE);
    q_queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> k_tile(sycl::range<1>(slm_elems), h);
        sycl::local_accessor<uint16_t, 1> v_tile(sycl::range<1>(slm_elems), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_size),
                              sycl::range<1>(SG_SIZE)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = it.get_sub_group();
                const int hh = static_cast<int>(it.get_group(0));
                const int lane = static_cast<int>(it.get_local_id(0));
                if (hh >= n_heads) return;
                const int kv_h = hh / n_gqa;
                const int q_base = hh * head_dim;
                const int out_base = hh * head_dim;
                const int lane_off = lane * dim_per_lane;

                float q_slice[MAX_DIM_PER_LANE];
                for (int d = 0; d < dim_per_lane; ++d) {
                    q_slice[d] = bits_to_f32(q_usm[q_base + lane_off + d]);
                }
                float out_slice[MAX_DIM_PER_LANE];
                for (int d = 0; d < dim_per_lane; ++d) {
                    out_slice[d] = 0.0f;
                }
                float m_state = -INFINITY;
                float l_state = 0.0f;

                for (int kv_base = 0; kv_base < kv_len; kv_base += KV_TILE) {
                    const int kv_block_end = (kv_base + KV_TILE < kv_len)
                        ? (kv_base + KV_TILE) : kv_len;
                    const int kv_block_size = kv_block_end - kv_base;
                    const int tile_elems = kv_block_size * head_dim;

                    for (int i = lane; i < tile_elems; i += SG_SIZE) {
                        const int t = i / head_dim;
                        const int d = i % head_dim;
                        const int src_off = (kv_h * max_ctx + kv_base + t) * head_dim + d;
                        k_tile[i] = k_usm[src_off];
                        v_tile[i] = v_usm[src_off];
                    }
                    sycl::group_barrier(it.get_group());

                    for (int t_off = 0; t_off < kv_block_size; ++t_off) {
                        // SWA: skip cached positions before the window start.
                        if (kv_base + t_off < t_start) continue;
                        const int tile_off = t_off * head_dim;
                        float partial = 0.0f;
                        for (int d = 0; d < dim_per_lane; ++d) {
                            const float kv = bits_to_f32(k_tile[tile_off + lane_off + d]);
                            partial += q_slice[d] * kv;
                        }
                        float full_dot = sycl::reduce_over_group(
                            sg, partial, sycl::plus<float>());
                        full_dot *= scale;
                        // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                        if (softcap > 0.0f) full_dot = softcap * sycl::tanh(full_dot / softcap);
                        const float m_new = sycl::fmax(m_state, full_dot);
                        const float rescale =
                            sycl::isfinite(m_state) ? sycl::exp(m_state - m_new) : 0.0f;
                        const float p = sycl::exp(full_dot - m_new);
                        l_state = l_state * rescale + p;
                        m_state = m_new;
                        for (int d = 0; d < dim_per_lane; ++d) {
                            const float vv = bits_to_f32(v_tile[tile_off + lane_off + d]);
                            out_slice[d] = out_slice[d] * rescale + p * vv;
                        }
                    }

                    sycl::group_barrier(it.get_group());
                }

                const float inv_l = (l_state > 0.0f) ? 1.0f / l_state : 0.0f;
                for (int d = 0; d < dim_per_lane; ++d) {
                    out_usm[out_base + lane_off + d] = f32_to_bits(out_slice[d] * inv_l);
                }
            });
    }).wait();
}
}  // extern "C++" — restore C linkage for the FFI dispatcher below

void rsl_flash_attn_decode_v3_usm(rsl_stream* s,
                                  const uint16_t* q_usm,
                                  const uint16_t* k_usm,
                                  const uint16_t* v_usm,
                                  uint16_t* out_usm,
                                  int n_heads, int n_kv_heads,
                                  int head_dim, int max_ctx, int kv_len,
                                  int window, float softcap, int tile_size) RSL_FFI_BODY_VOID("rsl_flash_attn_decode_v3_usm", {
    if (s == nullptr || q_usm == nullptr || k_usm == nullptr || v_usm == nullptr || out_usm == nullptr) return;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0) return;
    if (kv_len <= 0) {
        auto& q = s->q;
        std::size_t total = static_cast<std::size_t>(n_heads) * head_dim;
        q.memset(out_usm, 0, total * sizeof(uint16_t)).wait();
        return;
    }
    if ((n_heads % n_kv_heads) != 0) return;

    constexpr int SG_SIZE = 16;
    constexpr int MAX_DIM_PER_LANE = 16;
    if ((head_dim % SG_SIZE) != 0) return;
    const int dim_per_lane = head_dim / SG_SIZE;
    if (dim_per_lane > MAX_DIM_PER_LANE) return;

    auto& q_queue = s->q;
    // H11 / P19: adaptive KV_TILE selection. Smaller tiles (16) reduce SLM
    // pressure for short context; larger tiles (64) amortize the per-tile
    // load/barrier overhead for long context. Crossover points empirical on
    // Iris Xe. P19 adds the explicit `tile_size` param: the dispatch
    // (`accel::fa_v3_tile_for`) passes the per-`kv_len`-bucket TUNED winner
    // (16/32/64) from `tune --flash-v3-kv-tile`, which OVERRIDES the env + the
    // built-in kv_len heuristic. `tile_size == 0` (no tuned winner — the serde
    // default) falls through to EXACTLY the historical env+heuristic path, so
    // the default is byte-identical to before P19.
    int effective_tile = 32;
    if (tile_size == 16 || tile_size == 32 || tile_size == 64) {
        effective_tile = tile_size;
    } else {
        const char* env_tile = std::getenv("RUSTLLAMA_FLASH_V3_KV_TILE");
        if (env_tile) {
            int v = std::atoi(env_tile);
            if (v == 16 || v == 32 || v == 64) {
                effective_tile = v;
            } else if (v == 0 || v == -1) {
                // Auto mode — fall through to kv_len heuristic.
                effective_tile = (kv_len < 512) ? 16 : ((kv_len >= 4096) ? 64 : 32);
            }
        } else {
            effective_tile = (kv_len < 512) ? 16 : ((kv_len >= 4096) ? 64 : 32);
        }
    }
    // Dispatch on (dim_per_lane, KV_TILE) — 3 × 3 = 9 explicit arms.
    switch (dim_per_lane) {
        case 4:
            switch (effective_tile) {
                case 16: flash_attn_decode_v3_tpl<4, SG_SIZE, 16>(q_queue, q_usm, k_usm, v_usm, out_usm, n_heads, n_kv_heads, head_dim, max_ctx, kv_len, window, softcap); break;
                case 64: flash_attn_decode_v3_tpl<4, SG_SIZE, 64>(q_queue, q_usm, k_usm, v_usm, out_usm, n_heads, n_kv_heads, head_dim, max_ctx, kv_len, window, softcap); break;
                default: flash_attn_decode_v3_tpl<4, SG_SIZE, 32>(q_queue, q_usm, k_usm, v_usm, out_usm, n_heads, n_kv_heads, head_dim, max_ctx, kv_len, window, softcap); break;
            }
            break;
        case 8:
            switch (effective_tile) {
                case 16: flash_attn_decode_v3_tpl<8, SG_SIZE, 16>(q_queue, q_usm, k_usm, v_usm, out_usm, n_heads, n_kv_heads, head_dim, max_ctx, kv_len, window, softcap); break;
                case 64: flash_attn_decode_v3_tpl<8, SG_SIZE, 64>(q_queue, q_usm, k_usm, v_usm, out_usm, n_heads, n_kv_heads, head_dim, max_ctx, kv_len, window, softcap); break;
                default: flash_attn_decode_v3_tpl<8, SG_SIZE, 32>(q_queue, q_usm, k_usm, v_usm, out_usm, n_heads, n_kv_heads, head_dim, max_ctx, kv_len, window, softcap); break;
            }
            break;
        case 16:
            switch (effective_tile) {
                case 16: flash_attn_decode_v3_tpl<16, SG_SIZE, 16>(q_queue, q_usm, k_usm, v_usm, out_usm, n_heads, n_kv_heads, head_dim, max_ctx, kv_len, window, softcap); break;
                case 64: flash_attn_decode_v3_tpl<16, SG_SIZE, 64>(q_queue, q_usm, k_usm, v_usm, out_usm, n_heads, n_kv_heads, head_dim, max_ctx, kv_len, window, softcap); break;
                default: flash_attn_decode_v3_tpl<16, SG_SIZE, 32>(q_queue, q_usm, k_usm, v_usm, out_usm, n_heads, n_kv_heads, head_dim, max_ctx, kv_len, window, softcap); break;
            }
            break;
        default:
            flash_attn_decode_v3_generic(
                q_queue, q_usm, k_usm, v_usm, out_usm,
                n_heads, n_kv_heads, head_dim, max_ctx, kv_len,
                dim_per_lane, window, softcap);
            break;
    }
})

// USM-resident FlashAttention prefill. Computes attention for `n_new`
// new query positions in one launch. One work-item per `(head, q_pos)`
// pair → `n_heads * n_new` parallelism. Each work-item walks `t` from
// 0 to `kv_len_base + q_pos` (causal mask), maintaining its own
// online-softmax state — no cross-WI dependencies. Per-WI floating-
// point op order matches the CPU scalar reference's inner loop, so
// the two should produce bit-identical output for matching inputs
// (modulo small `sycl::exp` / `sycl::sqrt` precision differences vs
// libm, which haven't shown up in the decode parity tests).
//
// Inputs (all USM-resident, f32):
//   q_usm:       `[N, n_heads, head_dim]`        row-major
//   k_cache_usm: `[n_kv_heads, max_ctx, head_dim]`
//   v_cache_usm: `[n_kv_heads, max_ctx, head_dim]`
//   out_usm:     `[N, n_heads, head_dim]`        row-major (zeroed by kernel)
//
// Caller guarantees `kv_len_base + n_new <= max_ctx` and
// `n_heads % n_kv_heads == 0`. The K/V cache must already contain
// the n_new new rows appended at positions `[kv_len_base,
// kv_len_base + n_new)` — the caller's append-then-attend pattern.
// `window` (0 = full causal) + `softcap` (0 = off) mirror the CPU reference
// `gqa_attention_flash_prefill_capped_windowed`: a query at absolute position
// `P = kv_len_base + q_pos` attends keys `[max(0, P-window+1), P]` instead of
// the full causal `[0, P]`, and the Gemma2 soft-cap `s = c*tanh(s/c)` is applied
// after the `1/sqrt` scale and before the online-softmax max/exp. Passthrough
// no-ops at 0 (byte-identical instruction path).
void rsl_flash_attn_prefill_usm(rsl_stream* s,
                                const float* q_usm,
                                const float* k_cache_usm,
                                const float* v_cache_usm,
                                float* out_usm,
                                int n_heads, int n_kv_heads,
                                int head_dim, int max_ctx,
                                int kv_len_base, int n_new,
                                int window, float softcap) RSL_FFI_BODY_VOID("rsl_flash_attn_prefill_usm", {
    if (s == nullptr || q_usm == nullptr || k_cache_usm == nullptr
        || v_cache_usm == nullptr || out_usm == nullptr) return;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0) return;
    if (n_new <= 0) return;  // matches CPU reference's early-return
    if ((n_heads % n_kv_heads) != 0) return;
    if (kv_len_base < 0 || kv_len_base + n_new > max_ctx) return;
    auto& q = s->q;
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    // 2D dispatch: x = head index (n_heads), y = query position
    // (n_new). LWS in x mirrors the decode kernel's RSL_LWS (so
    // sub-group occupancy on the same device class is preserved);
    // LWS in y = 1 keeps each row of work-items independent so no
    // cross-q_pos sync is needed.
    const std::size_t global_h = round_up_to_lws(n_heads);
    sycl::range<2> global(global_h, static_cast<std::size_t>(n_new));
    sycl::range<2> local(RSL_LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                const int q_pos = static_cast<int>(it.get_global_id(1));
                if (hh >= n_heads || q_pos >= n_new) return;
                const int kv_h = hh / n_gqa;
                const int q_off = (q_pos * n_heads + hh) * head_dim;
                const int out_off = q_off;  // out shape matches Q
                // Causal mask: query at new-batch position `q_pos`
                // attends absolute positions `[0, kv_len_base + q_pos]`
                // inclusive (its own newly-appended K/V row included).
                const int kv_len_for_q = kv_len_base + q_pos + 1;
                // SWA lower bound: P = kv_len_base + q_pos; attend `[P-window+1, P]`.
                const int p_abs = kv_len_base + q_pos;
                const int t_start = (window > 0 && p_abs - window + 1 > 0)
                    ? (p_abs - window + 1) : 0;
                for (int i = 0; i < head_dim; ++i) {
                    out_usm[out_off + i] = 0.0f;
                }
                float m_state = -INFINITY;
                float l_state = 0.0f;
                for (int t = t_start; t < kv_len_for_q; ++t) {
                    const int kv_off = (kv_h * max_ctx + t) * head_dim;
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) {
                        s_dot += q_usm[q_off + i] * k_cache_usm[kv_off + i];
                    }
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m_state, s_dot);
                    const float rescale =
                        sycl::isfinite(m_state) ? sycl::exp(m_state - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l_state = l_state * rescale + p;
                    for (int i = 0; i < head_dim; ++i) {
                        out_usm[out_off + i] =
                            out_usm[out_off + i] * rescale + p * v_cache_usm[kv_off + i];
                    }
                    m_state = m_new;
                }
                const float inv_l = (l_state > 0.0f) ? 1.0f / l_state : 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    out_usm[out_off + i] *= inv_l;
                }
            });
    }).wait();
})

// ============================================================
// Quantized-KV FlashAttention (F32 Q / F32 out, packed K/V
// dequantized on the fly). Same online-softmax recurrence as the
// v1 F32 decode/prefill above; only the K/V source differs. Each
// work-item dequantizes one K (then V) row into a private buffer per
// kv position via the deq_* helpers, reproducing the CPU reference's
// dequant-then-attend float op order (q4_0_kv.rs / nvfp4.rs /
// turboquant.rs). One WI per head (decode) / per (head,q_pos)
// (prefill). head_dim capped at RSL_FLASH_MAX_HEAD_DIM; kernels
// early-return on larger / mis-shaped inputs (caller falls back to
// CPU). Q is F32, K/V are packed bytes; TQ also takes per-row f32
// scales (indexed kv_h*max_ctx + t) + bit width.
// ============================================================

int rsl_flash_attn_decode_q4_0_usm(rsl_stream* s,
                                    const float* q_usm,
                                    const void* k_packed_usm,
                                    const void* v_packed_usm,
                                    float* out_usm,
                                    int n_heads, int n_kv_heads,
                                    int head_dim, int max_ctx,
                                    int kv_len,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_decode_q4_0_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || out_usm == nullptr) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    if (head_dim > RSL_FLASH_MAX_HEAD_DIM || (head_dim % 32) != 0) return -1;
    auto& q = s->q;
    if (kv_len <= 0) {
        std::size_t total = static_cast<std::size_t>(n_heads) * head_dim;
        q.memset(out_usm, 0, total * sizeof(float)).wait();
        return 0;
    }
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    // SWA lower bound: attend only [t_start, kv_len). window==0 => full.
    const int t_start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    const int bytes_per_row = (head_dim / 32) * 18;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_packed_usm);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_packed_usm);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_heads)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                if (hh >= n_heads) return;
                const int kv_h = hh / n_gqa;
                const int q_base = hh * head_dim;
                const int out_base = hh * head_dim;
                float row[RSL_FLASH_MAX_HEAD_DIM];
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len; ++t) {
                    const uint8_t* kp = k_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_q4_0_row(kp, row, head_dim);
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) s_dot += q_usm[q_base + i] * row[i];
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    const uint8_t* vp = v_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_q4_0_row(vp, row, head_dim);
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_base + i] = out_usm[out_base + i] * rescale + p * row[i];
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] *= inv_l;
            });
    }).wait();
    return 0;
})

int rsl_flash_attn_prefill_q4_0_usm(rsl_stream* s,
                                     const float* q_usm,
                                     const void* k_packed_usm,
                                     const void* v_packed_usm,
                                     float* out_usm,
                                     int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx,
                                     int kv_len_base, int n_new,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_prefill_q4_0_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || out_usm == nullptr) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || n_new <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    if (head_dim > RSL_FLASH_MAX_HEAD_DIM || (head_dim % 32) != 0) return -1;
    if (kv_len_base < 0 || kv_len_base + n_new > max_ctx) return -1;
    auto& q = s->q;
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    const int bytes_per_row = (head_dim / 32) * 18;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_packed_usm);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_packed_usm);
    const std::size_t global_h = round_up_to_lws(n_heads);
    sycl::range<2> global(global_h, static_cast<std::size_t>(n_new));
    sycl::range<2> local(RSL_LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                const int q_pos = static_cast<int>(it.get_global_id(1));
                if (hh >= n_heads || q_pos >= n_new) return;
                const int kv_h = hh / n_gqa;
                const int q_off = (q_pos * n_heads + hh) * head_dim;
                const int out_off = q_off;
                const int kv_len_for_q = kv_len_base + q_pos + 1;
                // SWA per-query lower bound (abs pos P=kv_len_for_q-1).
                const int t_start = (window > 0 && kv_len_for_q - window > 0) ? (kv_len_for_q - window) : 0;
                float row[RSL_FLASH_MAX_HEAD_DIM];
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len_for_q; ++t) {
                    const uint8_t* kp = k_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_q4_0_row(kp, row, head_dim);
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) s_dot += q_usm[q_off + i] * row[i];
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    const uint8_t* vp = v_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_q4_0_row(vp, row, head_dim);
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_off + i] = out_usm[out_off + i] * rescale + p * row[i];
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] *= inv_l;
            });
    }).wait();
    return 0;
})

// ---- Q8_0-KV decode / prefill (i8 slab + per-row f32 scale) ----
// Byte-exact port of the CPU reference gqa_attention_flash_decode_q8_0 /
// _prefill_q8_0 (rustllama-kernels-cpu/src/lib.rs). Unlike the Q4_0/NVFP4/TQ
// KV kernels above, the engine's KvLayer::Q8_0 stores K/V as a PLAIN i8 slab
// [n_kv_heads, max_ctx, head_dim] (one byte per element, NO 34B/32 GGUF
// blocks) + a separate per-row absmax f32 scale in k_scales/v_scales =
// [n_kv_heads*max_ctx] (indexed kv_h*max_ctx + t, same shape as the TQ
// scales). The CPU Q8_0 reference does NOT materialize a dequantized row — it
// dots the raw i8 codes then factors the row scale out of the inner loop
// (s *= k_scale*attn_scale; out += (p*v_scale)*i8). We reproduce that
// factoring exactly for float parity, so there is NO private row buffer here
// and head_dim is unconstrained (no block-alignment, no power-of-two).
int rsl_flash_attn_decode_q8_0_usm(rsl_stream* s,
                                    const float* q_usm,
                                    const void* k_packed_usm,
                                    const void* v_packed_usm,
                                    const float* k_scales_usm,
                                    const float* v_scales_usm,
                                    float* out_usm,
                                    int n_heads, int n_kv_heads,
                                    int head_dim, int max_ctx,
                                    int kv_len,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_decode_q8_0_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || k_scales_usm == nullptr
        || v_scales_usm == nullptr || out_usm == nullptr) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    auto& q = s->q;
    if (kv_len <= 0) {
        std::size_t total = static_cast<std::size_t>(n_heads) * head_dim;
        q.memset(out_usm, 0, total * sizeof(float)).wait();
        return 0;
    }
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    // SWA lower bound: attend only [t_start, kv_len). window==0 => full.
    const int t_start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    const int8_t* k_bytes = static_cast<const int8_t*>(k_packed_usm);
    const int8_t* v_bytes = static_cast<const int8_t*>(v_packed_usm);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_heads)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                if (hh >= n_heads) return;
                const int kv_h = hh / n_gqa;
                const int q_base = hh * head_dim;
                const int out_base = hh * head_dim;
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len; ++t) {
                    const std::size_t ridx = static_cast<std::size_t>(kv_h * max_ctx + t);
                    const int8_t* kp = k_bytes + ridx * head_dim;
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i)
                        s_dot += q_usm[q_base + i] * static_cast<float>(kp[i]);
                    s_dot *= k_scales_usm[ridx] * scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    const int8_t* vp = v_bytes + ridx * head_dim;
                    const float p_eff = p * v_scales_usm[ridx];
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_base + i] = out_usm[out_base + i] * rescale
                                              + p_eff * static_cast<float>(vp[i]);
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] *= inv_l;
            });
    }).wait();
    return 0;
})

int rsl_flash_attn_prefill_q8_0_usm(rsl_stream* s,
                                     const float* q_usm,
                                     const void* k_packed_usm,
                                     const void* v_packed_usm,
                                     const float* k_scales_usm,
                                     const float* v_scales_usm,
                                     float* out_usm,
                                     int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx,
                                     int kv_len_base, int n_new,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_prefill_q8_0_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || k_scales_usm == nullptr
        || v_scales_usm == nullptr || out_usm == nullptr) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || n_new <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    if (kv_len_base < 0 || kv_len_base + n_new > max_ctx) return -1;
    auto& q = s->q;
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    const int8_t* k_bytes = static_cast<const int8_t*>(k_packed_usm);
    const int8_t* v_bytes = static_cast<const int8_t*>(v_packed_usm);
    const std::size_t global_h = round_up_to_lws(n_heads);
    sycl::range<2> global(global_h, static_cast<std::size_t>(n_new));
    sycl::range<2> local(RSL_LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                const int q_pos = static_cast<int>(it.get_global_id(1));
                if (hh >= n_heads || q_pos >= n_new) return;
                const int kv_h = hh / n_gqa;
                const int q_off = (q_pos * n_heads + hh) * head_dim;
                const int out_off = q_off;
                const int kv_len_for_q = kv_len_base + q_pos + 1;
                // SWA per-query lower bound (abs pos P=kv_len_for_q-1).
                const int t_start = (window > 0 && kv_len_for_q - window > 0) ? (kv_len_for_q - window) : 0;
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len_for_q; ++t) {
                    const std::size_t ridx = static_cast<std::size_t>(kv_h * max_ctx + t);
                    const int8_t* kp = k_bytes + ridx * head_dim;
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i)
                        s_dot += q_usm[q_off + i] * static_cast<float>(kp[i]);
                    s_dot *= k_scales_usm[ridx] * scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    const int8_t* vp = v_bytes + ridx * head_dim;
                    const float p_eff = p * v_scales_usm[ridx];
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_off + i] = out_usm[out_off + i] * rescale
                                             + p_eff * static_cast<float>(vp[i]);
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] *= inv_l;
            });
    }).wait();
    return 0;
})

int rsl_flash_attn_decode_nvfp4_usm(rsl_stream* s,
                                     const float* q_usm,
                                     const void* k_packed_usm,
                                     const void* v_packed_usm,
                                     float* out_usm,
                                     int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx,
                                     int kv_len,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_decode_nvfp4_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || out_usm == nullptr) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    if (head_dim > RSL_FLASH_MAX_HEAD_DIM || (head_dim % 16) != 0) return -1;
    auto& q = s->q;
    if (kv_len <= 0) {
        std::size_t total = static_cast<std::size_t>(n_heads) * head_dim;
        q.memset(out_usm, 0, total * sizeof(float)).wait();
        return 0;
    }
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    // SWA lower bound: attend only [t_start, kv_len). window==0 => full.
    const int t_start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    const int bytes_per_row = (head_dim / 16) * 9;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_packed_usm);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_packed_usm);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_heads)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                if (hh >= n_heads) return;
                const int kv_h = hh / n_gqa;
                const int q_base = hh * head_dim;
                const int out_base = hh * head_dim;
                float row[RSL_FLASH_MAX_HEAD_DIM];
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len; ++t) {
                    const uint8_t* kp = k_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_nvfp4_row(kp, row, head_dim);
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) s_dot += q_usm[q_base + i] * row[i];
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    const uint8_t* vp = v_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_nvfp4_row(vp, row, head_dim);
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_base + i] = out_usm[out_base + i] * rescale + p * row[i];
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] *= inv_l;
            });
    }).wait();
    return 0;
})

int rsl_flash_attn_prefill_nvfp4_usm(rsl_stream* s,
                                      const float* q_usm,
                                      const void* k_packed_usm,
                                      const void* v_packed_usm,
                                      float* out_usm,
                                      int n_heads, int n_kv_heads,
                                      int head_dim, int max_ctx,
                                      int kv_len_base, int n_new,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_prefill_nvfp4_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || out_usm == nullptr) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || n_new <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    if (head_dim > RSL_FLASH_MAX_HEAD_DIM || (head_dim % 16) != 0) return -1;
    if (kv_len_base < 0 || kv_len_base + n_new > max_ctx) return -1;
    auto& q = s->q;
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    const int bytes_per_row = (head_dim / 16) * 9;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_packed_usm);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_packed_usm);
    const std::size_t global_h = round_up_to_lws(n_heads);
    sycl::range<2> global(global_h, static_cast<std::size_t>(n_new));
    sycl::range<2> local(RSL_LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                const int q_pos = static_cast<int>(it.get_global_id(1));
                if (hh >= n_heads || q_pos >= n_new) return;
                const int kv_h = hh / n_gqa;
                const int q_off = (q_pos * n_heads + hh) * head_dim;
                const int out_off = q_off;
                const int kv_len_for_q = kv_len_base + q_pos + 1;
                // SWA per-query lower bound (abs pos P=kv_len_for_q-1).
                const int t_start = (window > 0 && kv_len_for_q - window > 0) ? (kv_len_for_q - window) : 0;
                float row[RSL_FLASH_MAX_HEAD_DIM];
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len_for_q; ++t) {
                    const uint8_t* kp = k_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_nvfp4_row(kp, row, head_dim);
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) s_dot += q_usm[q_off + i] * row[i];
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    const uint8_t* vp = v_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_nvfp4_row(vp, row, head_dim);
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_off + i] = out_usm[out_off + i] * rescale + p * row[i];
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] *= inv_l;
            });
    }).wait();
    return 0;
})

// =========================================================================
// Quantized-KV FlashAttention for the OCP Microscaling (MX) KV formats:
// MXFP4 / MXFP6 / MXFP8. Structurally identical to the NVFP4 kernels above
// — one work-item per head (decode) or per (head, q_pos) (prefill), the
// same dequant-then-online-softmax recurrence. Only three things change
// per format: (a) the packed block byte count, hence `bytes_per_row =
// (head_dim/32) * {17,25,33}`; (b) the `head_dim % 32 == 0` gate (MX
// blocks span 32 elems, vs NVFP4's 16); (c) the per-row dequant helper
// (deq_mxfp4_row / deq_mxfp6_row / deq_mxfp8_row). The K/V slab layout is
// `[n_kv_heads, max_ctx, bytes_per_row]`, same as NVFP4.
// =========================================================================

// ---- MXFP4 KV (17 B / 32 elems: 16 nibble-pair bytes + E8M0 scale) ----
int rsl_flash_attn_decode_mxfp4_usm(rsl_stream* s,
                                     const float* q_usm,
                                     const void* k_packed_usm,
                                     const void* v_packed_usm,
                                     float* out_usm,
                                     int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx,
                                     int kv_len,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_decode_mxfp4_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || out_usm == nullptr) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    if (head_dim > RSL_FLASH_MAX_HEAD_DIM || (head_dim % 32) != 0) return -1;
    auto& q = s->q;
    if (kv_len <= 0) {
        std::size_t total = static_cast<std::size_t>(n_heads) * head_dim;
        q.memset(out_usm, 0, total * sizeof(float)).wait();
        return 0;
    }
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    // SWA lower bound: attend only [t_start, kv_len). window==0 => full.
    const int t_start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    const int bytes_per_row = (head_dim / 32) * 17;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_packed_usm);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_packed_usm);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_heads)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                if (hh >= n_heads) return;
                const int kv_h = hh / n_gqa;
                const int q_base = hh * head_dim;
                const int out_base = hh * head_dim;
                float row[RSL_FLASH_MAX_HEAD_DIM];
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len; ++t) {
                    const uint8_t* kp = k_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_mxfp4_row(kp, row, head_dim);
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) s_dot += q_usm[q_base + i] * row[i];
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    const uint8_t* vp = v_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_mxfp4_row(vp, row, head_dim);
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_base + i] = out_usm[out_base + i] * rescale + p * row[i];
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] *= inv_l;
            });
    }).wait();
    return 0;
})

int rsl_flash_attn_prefill_mxfp4_usm(rsl_stream* s,
                                      const float* q_usm,
                                      const void* k_packed_usm,
                                      const void* v_packed_usm,
                                      float* out_usm,
                                      int n_heads, int n_kv_heads,
                                      int head_dim, int max_ctx,
                                      int kv_len_base, int n_new,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_prefill_mxfp4_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || out_usm == nullptr) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || n_new <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    if (head_dim > RSL_FLASH_MAX_HEAD_DIM || (head_dim % 32) != 0) return -1;
    if (kv_len_base < 0 || kv_len_base + n_new > max_ctx) return -1;
    auto& q = s->q;
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    const int bytes_per_row = (head_dim / 32) * 17;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_packed_usm);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_packed_usm);
    const std::size_t global_h = round_up_to_lws(n_heads);
    sycl::range<2> global(global_h, static_cast<std::size_t>(n_new));
    sycl::range<2> local(RSL_LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                const int q_pos = static_cast<int>(it.get_global_id(1));
                if (hh >= n_heads || q_pos >= n_new) return;
                const int kv_h = hh / n_gqa;
                const int q_off = (q_pos * n_heads + hh) * head_dim;
                const int out_off = q_off;
                const int kv_len_for_q = kv_len_base + q_pos + 1;
                // SWA per-query lower bound (abs pos P=kv_len_for_q-1).
                const int t_start = (window > 0 && kv_len_for_q - window > 0) ? (kv_len_for_q - window) : 0;
                float row[RSL_FLASH_MAX_HEAD_DIM];
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len_for_q; ++t) {
                    const uint8_t* kp = k_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_mxfp4_row(kp, row, head_dim);
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) s_dot += q_usm[q_off + i] * row[i];
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    const uint8_t* vp = v_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_mxfp4_row(vp, row, head_dim);
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_off + i] = out_usm[out_off + i] * rescale + p * row[i];
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] *= inv_l;
            });
    }).wait();
    return 0;
})

// ---- MXFP6 KV (25 B / 32 elems: 24-byte E3M2 bitstream + E8M0 scale) ----
int rsl_flash_attn_decode_mxfp6_usm(rsl_stream* s,
                                     const float* q_usm,
                                     const void* k_packed_usm,
                                     const void* v_packed_usm,
                                     float* out_usm,
                                     int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx,
                                     int kv_len,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_decode_mxfp6_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || out_usm == nullptr) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    if (head_dim > RSL_FLASH_MAX_HEAD_DIM || (head_dim % 32) != 0) return -1;
    auto& q = s->q;
    if (kv_len <= 0) {
        std::size_t total = static_cast<std::size_t>(n_heads) * head_dim;
        q.memset(out_usm, 0, total * sizeof(float)).wait();
        return 0;
    }
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    // SWA lower bound: attend only [t_start, kv_len). window==0 => full.
    const int t_start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    const int bytes_per_row = (head_dim / 32) * 25;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_packed_usm);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_packed_usm);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_heads)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                if (hh >= n_heads) return;
                const int kv_h = hh / n_gqa;
                const int q_base = hh * head_dim;
                const int out_base = hh * head_dim;
                float row[RSL_FLASH_MAX_HEAD_DIM];
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len; ++t) {
                    const uint8_t* kp = k_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_mxfp6_row(kp, row, head_dim);
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) s_dot += q_usm[q_base + i] * row[i];
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    const uint8_t* vp = v_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_mxfp6_row(vp, row, head_dim);
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_base + i] = out_usm[out_base + i] * rescale + p * row[i];
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] *= inv_l;
            });
    }).wait();
    return 0;
})

int rsl_flash_attn_prefill_mxfp6_usm(rsl_stream* s,
                                      const float* q_usm,
                                      const void* k_packed_usm,
                                      const void* v_packed_usm,
                                      float* out_usm,
                                      int n_heads, int n_kv_heads,
                                      int head_dim, int max_ctx,
                                      int kv_len_base, int n_new,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_prefill_mxfp6_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || out_usm == nullptr) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || n_new <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    if (head_dim > RSL_FLASH_MAX_HEAD_DIM || (head_dim % 32) != 0) return -1;
    if (kv_len_base < 0 || kv_len_base + n_new > max_ctx) return -1;
    auto& q = s->q;
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    const int bytes_per_row = (head_dim / 32) * 25;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_packed_usm);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_packed_usm);
    const std::size_t global_h = round_up_to_lws(n_heads);
    sycl::range<2> global(global_h, static_cast<std::size_t>(n_new));
    sycl::range<2> local(RSL_LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                const int q_pos = static_cast<int>(it.get_global_id(1));
                if (hh >= n_heads || q_pos >= n_new) return;
                const int kv_h = hh / n_gqa;
                const int q_off = (q_pos * n_heads + hh) * head_dim;
                const int out_off = q_off;
                const int kv_len_for_q = kv_len_base + q_pos + 1;
                // SWA per-query lower bound (abs pos P=kv_len_for_q-1).
                const int t_start = (window > 0 && kv_len_for_q - window > 0) ? (kv_len_for_q - window) : 0;
                float row[RSL_FLASH_MAX_HEAD_DIM];
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len_for_q; ++t) {
                    const uint8_t* kp = k_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_mxfp6_row(kp, row, head_dim);
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) s_dot += q_usm[q_off + i] * row[i];
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    const uint8_t* vp = v_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_mxfp6_row(vp, row, head_dim);
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_off + i] = out_usm[out_off + i] * rescale + p * row[i];
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] *= inv_l;
            });
    }).wait();
    return 0;
})

// ---- MXFP8 KV (33 B / 32 elems: 32 E4M3 bytes + E8M0 scale) ----
int rsl_flash_attn_decode_mxfp8_usm(rsl_stream* s,
                                     const float* q_usm,
                                     const void* k_packed_usm,
                                     const void* v_packed_usm,
                                     float* out_usm,
                                     int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx,
                                     int kv_len,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_decode_mxfp8_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || out_usm == nullptr) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    if (head_dim > RSL_FLASH_MAX_HEAD_DIM || (head_dim % 32) != 0) return -1;
    auto& q = s->q;
    if (kv_len <= 0) {
        std::size_t total = static_cast<std::size_t>(n_heads) * head_dim;
        q.memset(out_usm, 0, total * sizeof(float)).wait();
        return 0;
    }
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    // SWA lower bound: attend only [t_start, kv_len). window==0 => full.
    const int t_start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    const int bytes_per_row = (head_dim / 32) * 33;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_packed_usm);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_packed_usm);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_heads)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                if (hh >= n_heads) return;
                const int kv_h = hh / n_gqa;
                const int q_base = hh * head_dim;
                const int out_base = hh * head_dim;
                float row[RSL_FLASH_MAX_HEAD_DIM];
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len; ++t) {
                    const uint8_t* kp = k_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_mxfp8_row(kp, row, head_dim);
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) s_dot += q_usm[q_base + i] * row[i];
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    const uint8_t* vp = v_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_mxfp8_row(vp, row, head_dim);
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_base + i] = out_usm[out_base + i] * rescale + p * row[i];
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] *= inv_l;
            });
    }).wait();
    return 0;
})

int rsl_flash_attn_prefill_mxfp8_usm(rsl_stream* s,
                                      const float* q_usm,
                                      const void* k_packed_usm,
                                      const void* v_packed_usm,
                                      float* out_usm,
                                      int n_heads, int n_kv_heads,
                                      int head_dim, int max_ctx,
                                      int kv_len_base, int n_new,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_prefill_mxfp8_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || out_usm == nullptr) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || n_new <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    if (head_dim > RSL_FLASH_MAX_HEAD_DIM || (head_dim % 32) != 0) return -1;
    if (kv_len_base < 0 || kv_len_base + n_new > max_ctx) return -1;
    auto& q = s->q;
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    const int bytes_per_row = (head_dim / 32) * 33;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_packed_usm);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_packed_usm);
    const std::size_t global_h = round_up_to_lws(n_heads);
    sycl::range<2> global(global_h, static_cast<std::size_t>(n_new));
    sycl::range<2> local(RSL_LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                const int q_pos = static_cast<int>(it.get_global_id(1));
                if (hh >= n_heads || q_pos >= n_new) return;
                const int kv_h = hh / n_gqa;
                const int q_off = (q_pos * n_heads + hh) * head_dim;
                const int out_off = q_off;
                const int kv_len_for_q = kv_len_base + q_pos + 1;
                // SWA per-query lower bound (abs pos P=kv_len_for_q-1).
                const int t_start = (window > 0 && kv_len_for_q - window > 0) ? (kv_len_for_q - window) : 0;
                float row[RSL_FLASH_MAX_HEAD_DIM];
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len_for_q; ++t) {
                    const uint8_t* kp = k_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_mxfp8_row(kp, row, head_dim);
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) s_dot += q_usm[q_off + i] * row[i];
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    const uint8_t* vp = v_bytes + static_cast<std::size_t>(kv_h * max_ctx + t) * bytes_per_row;
                    deq_mxfp8_row(vp, row, head_dim);
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_off + i] = out_usm[out_off + i] * rescale + p * row[i];
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] *= inv_l;
            });
    }).wait();
    return 0;
})

int rsl_flash_attn_decode_tq_usm(rsl_stream* s,
                                  const float* q_usm,
                                  const void* k_packed_usm,
                                  const void* v_packed_usm,
                                  const float* k_scales_usm,
                                  const float* v_scales_usm,
                                  int bits,
                                  float* out_usm,
                                  int n_heads, int n_kv_heads,
                                  int head_dim, int max_ctx,
                                  int kv_len,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_decode_tq_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || k_scales_usm == nullptr
        || v_scales_usm == nullptr || out_usm == nullptr) return -1;
    if (bits != 1 && bits != 2 && bits != 4 && bits != 8) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    if (head_dim > RSL_FLASH_MAX_HEAD_DIM || (head_dim & (head_dim - 1)) != 0) return -1;
    auto& q = s->q;
    if (kv_len <= 0) {
        std::size_t total = static_cast<std::size_t>(n_heads) * head_dim;
        q.memset(out_usm, 0, total * sizeof(float)).wait();
        return 0;
    }
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    // SWA lower bound: attend only [t_start, kv_len). window==0 => full.
    const int t_start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    const int bytes_per_row = (head_dim * bits + 7) / 8;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_packed_usm);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_packed_usm);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_heads)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                if (hh >= n_heads) return;
                const int kv_h = hh / n_gqa;
                const int q_base = hh * head_dim;
                const int out_base = hh * head_dim;
                float row[RSL_FLASH_MAX_HEAD_DIM];
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len; ++t) {
                    const std::size_t ridx = static_cast<std::size_t>(kv_h * max_ctx + t);
                    deq_tq_row(k_bytes + ridx * bytes_per_row, k_scales_usm[ridx], bits, row, head_dim);
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) s_dot += q_usm[q_base + i] * row[i];
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    deq_tq_row(v_bytes + ridx * bytes_per_row, v_scales_usm[ridx], bits, row, head_dim);
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_base + i] = out_usm[out_base + i] * rescale + p * row[i];
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_base + i] *= inv_l;
            });
    }).wait();
    return 0;
})

int rsl_flash_attn_prefill_tq_usm(rsl_stream* s,
                                   const float* q_usm,
                                   const void* k_packed_usm,
                                   const void* v_packed_usm,
                                   const float* k_scales_usm,
                                   const float* v_scales_usm,
                                   int bits,
                                   float* out_usm,
                                   int n_heads, int n_kv_heads,
                                   int head_dim, int max_ctx,
                                   int kv_len_base, int n_new,
                                    int window, float softcap) RSL_FFI_BODY_RET("rsl_flash_attn_prefill_tq_usm", -1, {
    if (s == nullptr || q_usm == nullptr || k_packed_usm == nullptr
        || v_packed_usm == nullptr || k_scales_usm == nullptr
        || v_scales_usm == nullptr || out_usm == nullptr) return -1;
    if (bits != 1 && bits != 2 && bits != 4 && bits != 8) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || n_new <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0) return -1;
    if (head_dim > RSL_FLASH_MAX_HEAD_DIM || (head_dim & (head_dim - 1)) != 0) return -1;
    if (kv_len_base < 0 || kv_len_base + n_new > max_ctx) return -1;
    auto& q = s->q;
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    const int bytes_per_row = (head_dim * bits + 7) / 8;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_packed_usm);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_packed_usm);
    const std::size_t global_h = round_up_to_lws(n_heads);
    sycl::range<2> global(global_h, static_cast<std::size_t>(n_new));
    sycl::range<2> local(RSL_LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int hh = static_cast<int>(it.get_global_id(0));
                const int q_pos = static_cast<int>(it.get_global_id(1));
                if (hh >= n_heads || q_pos >= n_new) return;
                const int kv_h = hh / n_gqa;
                const int q_off = (q_pos * n_heads + hh) * head_dim;
                const int out_off = q_off;
                const int kv_len_for_q = kv_len_base + q_pos + 1;
                // SWA per-query lower bound (abs pos P=kv_len_for_q-1).
                const int t_start = (window > 0 && kv_len_for_q - window > 0) ? (kv_len_for_q - window) : 0;
                float row[RSL_FLASH_MAX_HEAD_DIM];
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] = 0.0f;
                float m = -INFINITY, l = 0.0f;
                for (int t = t_start; t < kv_len_for_q; ++t) {
                    const std::size_t ridx = static_cast<std::size_t>(kv_h * max_ctx + t);
                    deq_tq_row(k_bytes + ridx * bytes_per_row, k_scales_usm[ridx], bits, row, head_dim);
                    float s_dot = 0.0f;
                    for (int i = 0; i < head_dim; ++i) s_dot += q_usm[q_off + i] * row[i];
                    s_dot *= scale;
                    // Gemma2 attention-logit soft-cap (no-op at softcap==0).
                    if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                    const float m_new = sycl::fmax(m, s_dot);
                    const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(s_dot - m_new);
                    l = l * rescale + p;
                    deq_tq_row(v_bytes + ridx * bytes_per_row, v_scales_usm[ridx], bits, row, head_dim);
                    for (int i = 0; i < head_dim; ++i)
                        out_usm[out_off + i] = out_usm[out_off + i] * rescale + p * row[i];
                    m = m_new;
                }
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
                for (int i = 0; i < head_dim; ++i) out_usm[out_off + i] *= inv_l;
            });
    }).wait();
    return 0;
})

// FlashAttention v3 prefill (F32 K/V cache, or the prefill block's f16 mirror): key
// tiles, one reduction a tile, each tile staged in shared memory for a work-group.
//
// One sub-group per (query position, head); a work-group is 16 sub-groups of ONE kv
// head — its GQA group's heads (all of them, or 16 at a time past a group of 16) at
// 16 / G consecutive positions, latest first — and every 16-key K / V tile is staged
// into shared memory once for all of them (the work-items copy it in 16-byte units,
// then a barrier). A sub-group walks the work-group's key range 16 keys at a time: each
// lane dots its head_dim/16 slice of q against the slice of every key of the tile, one
// transposed butterfly (15 shuffles) leaves lane j the score of key j, one max and one
// sum reduction update the running softmax, and each key's probability is broadcast
// lane to lane for P·V. Keys outside a sub-group's causal / SWA range are masked; a tile
// with none of its keys is skipped (its staging and barriers still run).
//
// The form before this read each key row from L3 once per (position, head) — 16x the
// bytes of this one at a 16-sub-group work-group — and sat at ~19% EU active / 78%
// stalled: Qwen3-0.6B (G = 2) at 512 tokens 13.0 -> 2.6 ms a layer, Qwen3-4B's G = 4
// 31.2 -> 5.1 ms, on an Iris Xe (interleaved microbenchmark). A one-sub-group work-group
// holding a 32 KB tile (an earlier v3) left a subslice a few threads and was 8x slower;
// 8 sub-groups a work-group measured the same as 16; a register double buffer of the
// next tile, 32- or 64-key tiles, and two heads a sub-group were all slower.
}  // extern "C" — the kernel template needs C++ linkage

// K / V element loads for the tiled prefill kernel: the host path's f32 copy, or the
// device-resident prefill block's f16 mirror (the rows decode attends over).
static inline float rsl_kv_ld(float v) { return v; }
static inline float rsl_kv_ld(uint16_t v) { return bits_to_f32(v); }

template <int DPL, typename KT>
static void rsl_fa_prefill_tiled_submit(sycl::queue& queue, const float* q_usm,
                                        const KT* k_cache_usm, const KT* v_cache_usm,
                                        float* out_usm, int n_heads, int n_kv_heads,
                                        int max_ctx, int kv_len_base, int n_new,
                                        int window, float softcap) {
    constexpr int SG = 16;
    constexpr int NSG = 16;  // sub-groups a work-group
    constexpr int TK = 16;   // keys a tile
    constexpr int HD = DPL * SG;
    // Shared-memory unit: the widest vector a lane's DPL-element slice splits into.
    constexpr int UW = (DPL % 8 == 0) ? 8 : (DPL % 4 == 0) ? 4 : (DPL % 2 == 0) ? 2 : 1;
    constexpr int LU = DPL / UW;  // units a lane's slice
    constexpr int RU = HD / UW;   // units a K / V row
    using U = sycl::vec<KT, UW>;
    const int n_gqa = n_heads / n_kv_heads;
    const int hpw = n_gqa < NSG ? n_gqa : NSG;  // heads a work-group
    const int n_hc = (n_gqa + hpw - 1) / hpw;   // head chunks of a kv head
    const int ppw = NSG / hpw;                  // positions a work-group
    const int n_blk = (n_new + ppw - 1) / ppw;
    const std::size_t n_wg = static_cast<std::size_t>(n_kv_heads) * n_hc * n_blk;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(HD));
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<U, 1> kt(sycl::range<1>(TK * RU), h);
        sycl::local_accessor<U, 1> vt(sycl::range<1>(TK * RU), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wg * NSG * SG, NSG * SG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int sgi = static_cast<int>(sg.get_group_linear_id());
                const int lid = static_cast<int>(it.get_local_id(0));
                const long wg = static_cast<long>(it.get_group(0));
                // Position blocks vary fastest: the work-groups in flight share a kv
                // head's rows in L3.
                const int blk = static_cast<int>(wg % n_blk);
                const int hc = static_cast<int>((wg / n_blk) % n_hc);
                const int kvh = static_cast<int>(wg / n_blk / n_hc);
                const int qi_hi = n_new - 1 - blk * ppw;  // the work-group's latest query
                const int qi_lo = (qi_hi - (ppw - 1) > 0) ? (qi_hi - (ppw - 1)) : 0;
                const int lim_wg = kv_len_base + qi_hi + 1;
                const int p_lo = kv_len_base + qi_lo;
                const int ts_wg = (window > 0 && p_lo - window + 1 > 0) ? (p_lo - window + 1) : 0;
                const int g = hc * hpw + sgi % hpw;
                const int qi = qi_hi - sgi / hpw;
                const bool active = sgi < ppw * hpw && g < n_gqa && qi >= 0;
                // causal: keys [0, kv_len_base + qi]; SWA: the last `window` of them
                const int p_abs = kv_len_base + (active ? qi : 0);
                const int lim = active ? p_abs + 1 : 0;
                const int t_start = (window > 0 && p_abs - window + 1 > 0) ? (p_abs - window + 1) : 0;
                const int hh = kvh * n_gqa + (active ? g : 0);
                const long row = (static_cast<long>(active ? qi : 0) * n_heads + hh) * HD + lane * DPL;
                float qv[DPL];
                float o[DPL];
#pragma unroll
                for (int d = 0; d < DPL; ++d) {
                    qv[d] = active ? q_usm[row + d] : 0.0f;
                    o[d] = 0.0f;
                }
                const U* kg = reinterpret_cast<const U*>(k_cache_usm + static_cast<long>(kvh) * max_ctx * HD);
                const U* vg = reinterpret_cast<const U*>(v_cache_usm + static_cast<long>(kvh) * max_ctx * HD);
                float m = -INFINITY;
                float l = 0.0f;
                for (int t0 = ts_wg; t0 < lim_wg; t0 += TK) {
                    // Stage the tile. Rows past the work-group's last key take that key's
                    // row again, so a masked key's (p = 0) V row is finite. NOT zeros: a
                    // constant zero-vector store into SLM here made EVERY SLM kernel of the
                    // module 4-6x slower on an Iris Xe (IGC, oneAPI 2026.0) — this kernel
                    // 1.8 -> ~9 ms at 512 tokens, the others even when it never ran.
                    const int live_u = ((lim_wg - t0 < TK) ? (lim_wg - t0) : TK) * RU;
                    for (int c = lid; c < TK * RU; c += NSG * SG) {
                        const int cs = (c < live_u) ? c : (live_u - RU + (c % RU));
                        kt[c] = kg[static_cast<long>(t0) * RU + cs];
                        vt[c] = vg[static_cast<long>(t0) * RU + cs];
                    }
                    sycl::group_barrier(it.get_group());
                    // Every tile this test passes holds at least one of the sub-group's
                    // keys, so the running max never stays -inf after it.
                    if (t0 < lim && t0 + TK > t_start) {
                        float part[TK];
#pragma unroll
                        for (int j = 0; j < TK; ++j) {
                            float acc = 0.0f;
#pragma unroll
                            for (int i = 0; i < LU; ++i) {
                                const U u = kt[j * RU + lane * LU + i];
#pragma unroll
                                for (int e = 0; e < UW; ++e) acc += qv[i * UW + e] * rsl_kv_ld(u[e]);
                            }
                            part[j] = acc;
                        }
                        // Transposed butterfly: at stage w a lane keeps the half of its
                        // partial dots whose key bit w matches its own lane bit and adds
                        // its partner's copy of that half; after w = 8, 4, 2, 1 lane j
                        // holds key j's full dot.
                        {
                            const bool hi = (lane & 8) != 0;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float send = hi ? part[i] : part[i + 8];
                                const float keep = hi ? part[i + 8] : part[i];
                                part[i] = keep + sycl::permute_group_by_xor(sg, send, 8);
                            }
                        }
                        {
                            const bool hi = (lane & 4) != 0;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float send = hi ? part[i] : part[i + 4];
                                const float keep = hi ? part[i + 4] : part[i];
                                part[i] = keep + sycl::permute_group_by_xor(sg, send, 4);
                            }
                        }
                        {
                            const bool hi = (lane & 2) != 0;
#pragma unroll
                            for (int i = 0; i < 2; ++i) {
                                const float send = hi ? part[i] : part[i + 2];
                                const float keep = hi ? part[i + 2] : part[i];
                                part[i] = keep + sycl::permute_group_by_xor(sg, send, 2);
                            }
                        }
                        {
                            const bool hi = (lane & 1) != 0;
                            const float send = hi ? part[0] : part[1];
                            const float keep = hi ? part[1] : part[0];
                            part[0] = keep + sycl::permute_group_by_xor(sg, send, 1);
                        }
                        const int kj = t0 + lane;
                        const bool live = kj >= t_start && kj < lim;
                        float sc = part[0] * scale;
                        // Gemma2 attention-logit soft-cap (no-op at softcap == 0).
                        if (softcap > 0.0f) sc = softcap * sycl::tanh(sc / softcap);
                        sc = live ? sc : -INFINITY;
                        const float m_tile = sycl::reduce_over_group(sg, sc, sycl::maximum<float>());
                        const float m_new = (m > m_tile) ? m : m_tile;
                        const float rescale = sycl::exp(m - m_new);
                        const float p = live ? sycl::exp(sc - m_new) : 0.0f;
                        l = l * rescale + sycl::reduce_over_group(sg, p, sycl::plus<float>());
                        m = m_new;
#pragma unroll
                        for (int d = 0; d < DPL; ++d) o[d] *= rescale;
#pragma unroll
                        for (int j = 0; j < TK; ++j) {
                            const float pj = sycl::select_from_group(sg, p, j);
#pragma unroll
                            for (int i = 0; i < LU; ++i) {
                                const U u = vt[j * RU + lane * LU + i];
#pragma unroll
                                for (int e = 0; e < UW; ++e) o[i * UW + e] += pj * rsl_kv_ld(u[e]);
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
                if (!active) return;
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
#pragma unroll
                for (int d = 0; d < DPL; ++d) out_usm[row + d] = o[d] * inv_l;
            });
    });
}

extern "C" {

// (outside the FFI body: a directive inside the RSL_FFI_BODY macro's argument is not
// preprocessed)
#define RSL_FAP_CASE(N)                                                                  \
    case N:                                                                              \
        rsl_fa_prefill_tiled_submit<N, float>(queue, q_usm, k_cache_usm, v_cache_usm,    \
                                              out_usm, n_heads, n_kv_heads, max_ctx,     \
                                              kv_len_base, n_new, window, softcap);      \
        break;

void rsl_flash_attn_prefill_v3_usm(rsl_stream* s,
                                   const float* q_usm,
                                   const float* k_cache_usm,
                                   const float* v_cache_usm,
                                   float* out_usm,
                                   int n_heads, int n_kv_heads,
                                   int head_dim, int max_ctx,
                                   int kv_len_base, int n_new,
                                   int window, float softcap) RSL_FFI_BODY_VOID("rsl_flash_attn_prefill_v3_usm", {
    if (s == nullptr || q_usm == nullptr || k_cache_usm == nullptr
        || v_cache_usm == nullptr || out_usm == nullptr) return;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0) return;
    if (n_new <= 0) return;
    if ((n_heads % n_kv_heads) != 0) return;
    if (kv_len_base < 0 || kv_len_base + n_new > max_ctx) return;
    if ((head_dim % 16) != 0 || head_dim > 256) return;
    auto& queue = s->q;
    switch (head_dim / 16) {
        RSL_FAP_CASE(1)
        RSL_FAP_CASE(2)
        RSL_FAP_CASE(3)
        RSL_FAP_CASE(4)
        RSL_FAP_CASE(5)
        RSL_FAP_CASE(6)
        RSL_FAP_CASE(7)
        RSL_FAP_CASE(8)
        RSL_FAP_CASE(9)
        RSL_FAP_CASE(10)
        RSL_FAP_CASE(11)
        RSL_FAP_CASE(12)
        RSL_FAP_CASE(13)
        RSL_FAP_CASE(14)
        RSL_FAP_CASE(15)
        RSL_FAP_CASE(16)
        default:
            return;
    }
    queue.wait();
})
#undef RSL_FAP_CASE

// USM-resident Q8_0 weight × F32 activation matvec.
// One work-item per output row. Each walks K = (K/32) blocks of
// 32 i8 weights, dequants inline (× per-block f32 scale), and
// accumulates the dot product with the f32 activation.
void rsl_matvec_q8_0_f32_usm(rsl_stream* s,
                             const int8_t* w_q_usm,
                             const float* w_scales_usm,
                             const float* x_usm,
                             float* out_usm,
                             int M, int K) RSL_FFI_BODY_VOID("rsl_matvec_q8_0_f32_usm", {
    if (s == nullptr || w_q_usm == nullptr || w_scales_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int blocks_per_row = K / 32;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(M)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                if (m >= M) return;
                const int row_off = m * K;
                const int scales_off = m * blocks_per_row;
                float acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const float scale = w_scales_usm[scales_off + b];
                    float block_dot = 0.0f;
                    const int b_off = row_off + b * 32;
                    const int x_off = b * 32;
                    for (int d = 0; d < 32; ++d) {
                        const int8_t w_i8 = w_q_usm[b_off + d];
                        block_dot += static_cast<float>(w_i8) * x_usm[x_off + d];
                    }
                    acc += scale * block_dot;
                }
                out_usm[m] = acc;
            });
    }).wait();
})

// ============================================================
// Level Zero host-memory import
// ============================================================
//
// Path that lets the engine reuse GGUF mmap'd pages directly as a
// device-accessible USM allocation instead of memcpy'ing every weight
// tensor into a fresh `sycl::malloc_shared` region. On Iris Xe shared
// memory this saves ~4 GB of RAM duplication for a 7B Q4_K_M model
// + ~150 ms of memcpy at load time. On dGPUs with separate VRAM it
// would be a smaller win (the memcpy is over PCIe vs in-DRAM), but
// the same code path applies.
//
// The mechanism: `zeMemAllocHost` accepts a chained
// `ze_external_memory_import_win32_handle_t` descriptor that asks
// the L0 driver to import an existing Win32 NT handle (typically a
// file-mapping SECTION handle from `CreateFileMappingW`) as device-
// accessible host memory. The resulting pointer is owned by L0 (must
// be freed with `zeMemFree`) but the underlying pages are still the
// same physical RAM as the host mmap.
//
// We bypass any L0 SDK / header dependency: the oneAPI compiler
// install doesn't bundle `level_zero/ze_api.h`, and the driver-
// supplied `ze_loader.dll` doesn't ship a matching `.lib`. Instead
// we hand-roll the few types we need (mirroring the upstream
// `ze_api.h` v1.13) and resolve the function pointers at runtime via
// `GetProcAddress`. Failure modes degrade cleanly: the engine's
// caller checks the return code and falls back to its existing
// copy-to-USM path.
//
// Lifetime: imported pointers must be freed with
// `rsl_release_imported_usm` before the SYCL queue's context is
// destroyed. The engine pairs each `rsl_try_import_*` with a release
// on tensor eviction / model unload.

namespace {

// Type aliases for the L0 ABI subset we use. Hand-rolled to match
// the upstream `level_zero/ze_api.h` v1.13 — see comments below for
// each struct's spec-defined field order.
using rsl_ze_result_t = uint32_t;
using rsl_ze_structure_type_t = uint32_t;
using rsl_ze_host_mem_alloc_flags_t = uint32_t;
using rsl_ze_external_memory_type_flags_t = uint32_t;

// Spec constants pinned to their numeric values so this TU has no
// header dependency. `ZE_BIT(n)` in the upstream header expands to
// `(1 << n)`.
//   ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC                = 0x16 (ze_api.h line 290)
//   ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_WIN32       = 0x22 (ze_api.h line 302)
//   ZE_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32            = ZE_BIT(2) = 4 ("an NT handle")
constexpr rsl_ze_result_t RSL_ZE_RESULT_SUCCESS = 0;
constexpr rsl_ze_structure_type_t RSL_ZE_STYPE_HOST_MEM_ALLOC_DESC = 0x16;
constexpr rsl_ze_structure_type_t RSL_ZE_STYPE_EXTERNAL_MEMORY_IMPORT_WIN32 = 0x22;
constexpr rsl_ze_external_memory_type_flags_t RSL_ZE_EXT_MEM_TYPE_OPAQUE_WIN32 = (1u << 2);

// Layout from `typedef struct _ze_host_mem_alloc_desc_t` at
// `ze_api.h` line 6409. Three fields: stype, pNext, flags.
struct rsl_ze_host_mem_alloc_desc {
    rsl_ze_structure_type_t stype;
    const void* pNext;
    rsl_ze_host_mem_alloc_flags_t flags;
};

// Layout from `typedef struct _ze_external_memory_import_win32_handle_t`
// at `ze_api.h` line 7051. Five fields: stype, pNext, flags, handle, name.
// `name` is `const void*` (NOT `const wchar_t*`) per the spec — used
// only for named imports; we always pass `nullptr` since we have the
// HANDLE directly.
struct rsl_ze_external_memory_import_win32_handle {
    rsl_ze_structure_type_t stype;
    const void* pNext;
    rsl_ze_external_memory_type_flags_t flags;
    void* handle;
    const void* name;
};

// L0 function pointer types. Calling convention: L0 v1.13 defines
// `ZE_APICALL` as the default platform calling convention. On x64
// Windows this is the standard ABI, which Rust/C++ `extern "C"`
// already matches. (32-bit Windows would need `__stdcall`; we don't
// support 32-bit.)
using rsl_zeMemAllocHost_fn = rsl_ze_result_t (*)(
    ze_context_handle_t hContext,
    const rsl_ze_host_mem_alloc_desc* host_desc,
    size_t size,
    size_t alignment,
    void** pptr);

using rsl_zeMemFree_fn = rsl_ze_result_t (*)(
    ze_context_handle_t hContext,
    void* ptr);

// Process-singleton loader for the two L0 entry points we use. The
// constructor runs once (via the meyers-singleton pattern in a
// `static` local) and resolves `zeMemAllocHost` + `zeMemFree` from
// `ze_loader.dll`. On Linux/macOS or when the DLL / symbols are
// missing, `available` stays false and every subsequent
// `rsl_try_import_*` call returns the "L0 unavailable" code.
struct L0ImportLoader {
    rsl_zeMemAllocHost_fn mem_alloc_host = nullptr;
    rsl_zeMemFree_fn mem_free = nullptr;
    bool available = false;
};

const L0ImportLoader& get_l0_import_loader() {
    static const L0ImportLoader loader = []() -> L0ImportLoader {
#ifdef _WIN32
        HMODULE h = LoadLibraryW(L"ze_loader.dll");
        if (h == nullptr) {
            return {};
        }
        auto alloc = reinterpret_cast<rsl_zeMemAllocHost_fn>(
            reinterpret_cast<void*>(GetProcAddress(h, "zeMemAllocHost")));
        auto free_fn = reinterpret_cast<rsl_zeMemFree_fn>(
            reinterpret_cast<void*>(GetProcAddress(h, "zeMemFree")));
        if (alloc == nullptr || free_fn == nullptr) {
            return {};
        }
        return L0ImportLoader{alloc, free_fn, true};
#else
        // Linux path TBD — `libze_loader.so.1` + `dlopen`/`dlsym`.
        // Not implemented in Step 1b since the user's target is
        // Windows-first; can be added without changing the calling
        // contract.
        return {};
#endif
    }();
    return loader;
}

}  // namespace

// Try to import an existing Win32 file-mapping HANDLE (typically from
// `CreateFileMappingW` over a GGUF file) as a device-accessible host
// memory allocation. On success, `*out_dev_ptr` is a pointer that
// can be passed to USM kernels exactly as if it were the result of
// `sycl::malloc_shared(size, queue)`. The backing pages are the same
// physical RAM as the host mmap — no memcpy involved.
//
// Return codes:
//   0  success; `*out_dev_ptr` is set
//   1  invalid arguments (null stream, handle, or output)
//   2  the SYCL queue isn't backed by Level Zero (e.g. OpenCL fallback)
//   3  the L0 loader DLL or its `zeMemAllocHost` symbol isn't available
//   4  `zeMemAllocHost` returned a non-success code; driver doesn't
//      support importing this handle type, or some other runtime error
int rsl_try_import_win32_handle_as_usm(
    rsl_stream* stream,
    void* mapping_handle,
    size_t size,
    void** out_dev_ptr) RSL_FFI_BODY_RET(
    "rsl_try_import_win32_handle_as_usm", 1, {
    if (stream == nullptr || mapping_handle == nullptr
        || out_dev_ptr == nullptr || size == 0) {
        return 1;
    }
    auto backend = stream->q.get_backend();
    if (backend != sycl::backend::ext_oneapi_level_zero) {
        // Diagnostic: log the numeric backend value so the caller
        // can tell OpenCL (commonly 2) from CUDA / HIP / etc. The
        // sycl::backend enum's underlying type is implementation-
        // defined; cast through int for the printout.
        std::fprintf(stderr,
            "[rsl-sycl] rsl_try_import_win32_handle_as_usm: queue "
            "backend is %d (need ext_oneapi_level_zero = %d). Set "
            "ONEAPI_DEVICE_SELECTOR=level_zero:gpu before stream "
            "creation to force L0.\n",
            static_cast<int>(backend),
            static_cast<int>(sycl::backend::ext_oneapi_level_zero));
        return 2;
    }
    const L0ImportLoader& loader = get_l0_import_loader();
    if (!loader.available) {
        return 3;
    }
    // SYCL → L0 interop: extract the underlying ze_context_handle_t.
    // The header forward-declares this type and the backend trait
    // specialization in `backend_traits_level_zero.hpp` maps
    // `backend::ext_oneapi_level_zero + context` to it.
    auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
        stream->q.get_context());
    rsl_ze_external_memory_import_win32_handle import_desc = {
        RSL_ZE_STYPE_EXTERNAL_MEMORY_IMPORT_WIN32,
        nullptr,
        RSL_ZE_EXT_MEM_TYPE_OPAQUE_WIN32,
        mapping_handle,
        nullptr,
    };
    rsl_ze_host_mem_alloc_desc host_desc = {
        RSL_ZE_STYPE_HOST_MEM_ALLOC_DESC,
        &import_desc,
        0u,
    };
    void* ptr = nullptr;
    rsl_ze_result_t r = loader.mem_alloc_host(ze_ctx, &host_desc, size, 0, &ptr);
    if (r != RSL_ZE_RESULT_SUCCESS || ptr == nullptr) {
        // Stash the actual L0 result code so Rust can log it via
        // tracing (and so we can distinguish e.g. UNSUPPORTED_FEATURE
        // = 0x78000003 from INVALID_ARGUMENT = 0x78000004 from
        // OUT_OF_HOST_MEMORY = 0x70000002). Without this side
        // channel the engine just sees "code 4" and can't tell what
        // the driver actually objected to.
        g_rsl_last_l0_import_code = r;
        std::fprintf(stderr,
            "[rsl-sycl] rsl_try_import_win32_handle_as_usm: "
            "zeMemAllocHost returned 0x%x (size=%zu)\n",
            static_cast<unsigned>(r), size);
        return 4;
    }
    g_rsl_last_l0_import_code = 0;
    *out_dev_ptr = ptr;
    return 0;
})

// Diagnostic-only: try a bare `zeMemAllocHost` (no import
// descriptor chained on pNext) to verify our basic struct layout +
// L0 call sequence are correct. If THIS fails, the problem is our
// own code; if it succeeds but `rsl_try_import_win32_handle_as_usm`
// fails, the problem is specifically the import descriptor or the
// handle origin. Returns the same category codes as the import call
// (0 success / 2 not L0 / 3 loader missing / 4 driver rejected),
// and stashes the L0 result code in the same side channel.
int rsl_try_alloc_host_baseline(rsl_stream* stream, size_t size, void** out_dev_ptr)
    RSL_FFI_BODY_RET("rsl_try_alloc_host_baseline", 1, {
    if (stream == nullptr || out_dev_ptr == nullptr || size == 0) {
        return 1;
    }
    if (stream->q.get_backend() != sycl::backend::ext_oneapi_level_zero) {
        return 2;
    }
    const L0ImportLoader& loader = get_l0_import_loader();
    if (!loader.available) {
        return 3;
    }
    auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
        stream->q.get_context());
    // host_desc with no pNext — pure base allocation.
    rsl_ze_host_mem_alloc_desc host_desc = {
        RSL_ZE_STYPE_HOST_MEM_ALLOC_DESC,
        nullptr,
        0u,
    };
    void* ptr = nullptr;
    rsl_ze_result_t r = loader.mem_alloc_host(ze_ctx, &host_desc, size, 0, &ptr);
    if (r != RSL_ZE_RESULT_SUCCESS || ptr == nullptr) {
        g_rsl_last_l0_import_code = r;
        return 4;
    }
    g_rsl_last_l0_import_code = 0;
    // Free immediately — this is just a sanity probe.
    loader.mem_free(ze_ctx, ptr);
    *out_dev_ptr = ptr;  // returned for the caller's info but the
                         // allocation is already freed; don't deref.
    return 0;
})

// Free a pointer obtained from `rsl_try_import_win32_handle_as_usm`.
// Safe to call with `dev_ptr == nullptr` (no-op). Must run on the
// same SYCL queue's context that produced the import — the L0 spec
// requires the context match.
void rsl_release_imported_usm(rsl_stream* stream, void* dev_ptr)
    RSL_FFI_BODY_VOID("rsl_release_imported_usm", {
    if (stream == nullptr || dev_ptr == nullptr) {
        return;
    }
    const L0ImportLoader& loader = get_l0_import_loader();
    if (!loader.available) {
        return;
    }
    if (stream->q.get_backend() != sycl::backend::ext_oneapi_level_zero) {
        return;
    }
    auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
        stream->q.get_context());
    rsl_ze_result_t r = loader.mem_free(ze_ctx, dev_ptr);
    if (r != RSL_ZE_RESULT_SUCCESS) {
        std::fprintf(stderr,
            "[rsl-sycl] rsl_release_imported_usm: zeMemFree returned 0x%x\n",
            static_cast<unsigned>(r));
    }
})

// USM-resident Q8_0 packed matvec. Same algorithm as the separated
// variant, but reads the raw GGUF on-disk block layout (34 bytes per
// block: 2-byte f16 scale + 32 i8 weights). No per-load repack
// needed — the engine just memcpy's the GGUF tensor bytes into USM
// once and dispatches against the same pointer for every forward.
// Close extern "C" so the template below has C++ linkage. Re-opened
// just before the dispatcher (same pattern as Q4_K above).
}  // extern "C"

// ============================================================
// MMVQ-style sub-group matvecs (decode) — the CUDA backend's MMVQ layout
// (rsl_cuda.cu: q4k_mmvq_partial_rows / q80_mmvq_partial_rows / q6k_mmvq_partial)
// brought to SYCL. The one-work-item-per-row kernels below read a row's bytes one at a
// time from a single lane and re-read every activation per row; here a 16-lane sub-group
// takes a block's weights in words (a lane per 16 weights of a Q4_K / Q6_K super-block,
// per 8 weights of a Q8_0 block), NW sub-groups of a work-group (1, 2 or 4 by K —
// `rsl_mmvq_nw`) split the row's blocks,
// and each activation a lane loads serves all R rows of the work-group. Partial dots are
// reduced across the sub-group, then across the NW sub-groups through local memory.
// Graded against the CPU reference like the kernels they replace (a per-block partial
// dot, then the scales — not bit-identical to the per-row form). gate+up runs as ONE
// launch (2·R rows a work-group: R of gate, the same R of up). Every LWS instantiation of
// the old kernels routes here, so the LWS sweep's outputs stay identical to each other.
// The per-row kernels are gone: the block sizes keep every word load aligned on an
// aligned USM base. RUSTLLAMA_SYCL_MMVQ_ROWS=1|2|4 = rows a work-group (default 2).
// The decode block runs a one-format q / k / v as one stacked launch (`rsl_mmvq_run3`).
// ============================================================

constexpr int RSL_MMVQ_SG = 16;

static int rsl_sycl_mmvq_rows() {
    static const int r = [] {
        const char* e = std::getenv("RUSTLLAMA_SYCL_MMVQ_ROWS");
        const int v = e ? std::atoi(e) : 0;
        return (v == 1 || v == 2 || v == 4) ? v : 2;
    }();
    return r;
}

// 4 bytes from a 2-byte-aligned address (Q8_0 / Q6_K blocks are 34 / 210 bytes, so half
// of them sit at ≡ 2 mod 4).
inline uint32_t rsl_ld_u32_a2(const uint8_t* p) {
    const uint16_t* s = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 16);
}

// The four bytes of `w` as floats (byte k to f[k]).
inline void rsl_u8x4_f(uint32_t w, float* f) {
#pragma unroll
    for (int k = 0; k < 4; ++k) f[k] = static_cast<float>((w >> (8 * k)) & 0xFFu);
}

// The 6-bit (scale, min) pairs of K-quant sub-blocks 2g and 2g + 1 from the 12 packed
// bytes at `sb` (4-byte aligned): all eight sub-blocks' scales and mins built word-wide
// from three loads, then the pair's two bytes picked — no byte loads, and no branch on g
// (lanes of one sub-group take both halves; a branch ran both sides masked).
inline void rsl_kq_scale_min2(const uint8_t* sb, int g, float& sc0, float& mn0, float& sc1,
                              float& mn1) {
    const uint32_t s0 = *reinterpret_cast<const uint32_t*>(sb);
    const uint32_t s1 = *reinterpret_cast<const uint32_t*>(sb + 4);
    const uint32_t s2 = *reinterpret_cast<const uint32_t*>(sb + 8);
    const bool hi = g >= 2;
    // sub-blocks 0..3: the low six bits of bytes 0..3 / 4..7; 4..7: a nibble of bytes
    // 8..11 under the top two bits of bytes 0..3 / 4..7
    const uint32_t sc = hi ? ((s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u)) : (s0 & 0x3F3F3F3Fu);
    const uint32_t mn = hi ? (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u))
                           : (s1 & 0x3F3F3F3Fu);
    const int sh = 16 * (g & 1);
    sc0 = static_cast<float>((sc >> sh) & 0xFFu);
    sc1 = static_cast<float>((sc >> (sh + 8)) & 0xFFu);
    mn0 = static_cast<float>((mn >> sh) & 0xFFu);
    mn1 = static_cast<float>((mn >> (sh + 8)) & 0xFFu);
}

// Q4_K: lane t of a super-block owns group g = t/4 (64 weights: sub-blocks 2g low
// nibbles, 2g+1 high) and columns 4j.., 16+4j.. (j = t%4) of its 32-byte qs chunk — two
// aligned words of weights, 16 activations, and the two sub-blocks' activation sums
// (shared by every row for the mins).
struct RslMmvqQ4K {
    static constexpr int QK = 256, BYTES = 144, SLOTS = 16;
    struct X { float al[8], ah[8], slo, shi; };
    static inline void load_x(const float* x, int b, int t, X& v) {
        const int g = t >> 2, j = t & 3;
        const float* xb = x + b * 256 + g * 64 + j * 4;
        v.slo = 0.0f;
        v.shi = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v.al[k] = xb[k];
            v.al[4 + k] = xb[16 + k];
            v.ah[k] = xb[32 + k];
            v.ah[4 + k] = xb[48 + k];
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            v.slo += v.al[k];
            v.shi += v.ah[k];
        }
    }
    static inline float dot(const uint8_t* blk, int t, const X& v) {
        const int g = t >> 2, j = t & 3;
        const uint32_t ddm = *reinterpret_cast<const uint32_t*>(blk);
        const float d = bits_to_f32(static_cast<uint16_t>(ddm & 0xFFFFu));
        const float dmin = bits_to_f32(static_cast<uint16_t>(ddm >> 16));
        float sc0, mn0, sc1, mn1;
        rsl_kq_scale_min2(blk + 4, g, sc0, mn0, sc1, mn1);
        const uint8_t* qs = blk + 16 + g * 32 + j * 4;
        const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qs);
        const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qs + 16);
        float lo[8], hi[8];
        rsl_u8x4_f(q0 & 0x0F0F0F0Fu, lo);
        rsl_u8x4_f(q1 & 0x0F0F0F0Fu, lo + 4);
        rsl_u8x4_f((q0 >> 4) & 0x0F0F0F0Fu, hi);
        rsl_u8x4_f((q1 >> 4) & 0x0F0F0F0Fu, hi + 4);
        float dlo = 0.0f, dhi = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dlo += lo[k] * v.al[k];
            dhi += hi[k] * v.ah[k];
        }
        return d * (sc0 * dlo + sc1 * dhi) - dmin * (mn0 * v.slo + mn1 * v.shi);
    }
};

// Q8_0: four lanes a 32-weight block, 8 weights each (2-byte aligned: the int8 sit at +2
// of a 34-byte stride) — a sub-group over 4 consecutive blocks, 136 contiguous bytes.
struct RslMmvqQ80 {
    static constexpr int QK = 32, BYTES = 34, SLOTS = 4;
    struct X { float a[8]; };
    static inline void load_x(const float* x, int b, int t, X& v) {
        const float* xb = x + b * 32 + t * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) v.a[k] = xb[k];
    }
    static inline float dot(const uint8_t* blk, int t, const X& v) {
        const float d = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
        const uint32_t lo = rsl_ld_u32_a2(blk + 2 + t * 8);
        const uint32_t hi = rsl_ld_u32_a2(blk + 2 + t * 8 + 4);
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            s += static_cast<float>(static_cast<int8_t>((lo >> (8 * k)) & 0xFFu)) * v.a[k];
#pragma unroll
        for (int k = 0; k < 4; ++k)
            s += static_cast<float>(static_cast<int8_t>((hi >> (8 * k)) & 0xFFu)) * v.a[4 + k];
        return d * s;
    }
};

// Q6_K: lane t owns half n = t/8 and lanes c..c+3 (c = 4·(t%8)) of the reference's
// 32-lane loop: three packed words (ql[64n+c], ql[64n+32+c], qh[32n+c]) give its 16
// six-bit codes, assembled four at a time with word-wide masks; positions 128n+c+{0,32,
// 64,96}, each four sharing one 16-weight scale (is = 8n + c/16, +2, +4, +6).
struct RslMmvqQ6K {
    static constexpr int QK = 256, BYTES = 210, SLOTS = 16;
    struct X { float v[16]; };
    static inline void load_x(const float* x, int b, int t, X& v) {
        const int n = t >> 3, c = (t & 7) * 4;
        const float* xb = x + b * 256 + 128 * n + c;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v.v[k] = xb[k];
            v.v[4 + k] = xb[32 + k];
            v.v[8 + k] = xb[64 + k];
            v.v[12 + k] = xb[96 + k];
        }
    }
    static inline float dot(const uint8_t* blk, int t, const X& v) {
        const int n = t >> 3, c = (t & 7) * 4;
        const uint32_t qa = rsl_ld_u32_a2(blk + 64 * n + c);
        const uint32_t qb = rsl_ld_u32_a2(blk + 64 * n + 32 + c);
        const uint32_t qh = rsl_ld_u32_a2(blk + 128 + 32 * n + c);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const int is = 8 * n + (c >> 4);
        const float d = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk + 208));
        const uint32_t c0 = (qa & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u);
        const uint32_t c1 = (qb & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u);
        const uint32_t c2 = ((qa >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
        const uint32_t c3 = ((qb >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int sh = 8 * k;
            d0 += (static_cast<float>((c0 >> sh) & 0xFFu) - 32.0f) * v.v[k];
            d1 += (static_cast<float>((c1 >> sh) & 0xFFu) - 32.0f) * v.v[4 + k];
            d2 += (static_cast<float>((c2 >> sh) & 0xFFu) - 32.0f) * v.v[8 + k];
            d3 += (static_cast<float>((c3 >> sh) & 0xFFu) - 32.0f) * v.v[12 + k];
        }
        return d * (static_cast<float>(sc[is]) * d0 + static_cast<float>(sc[is + 2]) * d1 +
                    static_cast<float>(sc[is + 4]) * d2 + static_cast<float>(sc[is + 6]) * d3);
    }
};

// Sub-groups a work-group, by K: a row's blocks are split across NW sub-groups that
// combine through local memory. A short row has little to split — at K = 1024 a Q8_0 row
// is 8 sub-group passes, so four sub-groups took two each and the barrier + combine was
// much of the work (q / k / v / o ran at 14-28 GB/s on an Iris Xe). Two sub-groups for
// rows under 32 passes, four from there: Qwen3-0.6B Q8_0 decode on an Iris Xe, every
// matvec at NW = 4 / 2 / 1: 29.4 / 30.5 / 28.6 tok/s (one sub-group a row leaves too few
// in flight for the small matrices). RUSTLLAMA_SYCL_MMVQ_NW=1|2|4 pins it; every NW is
// graded the same way (only the f32 summation order differs).
template <typename F>
static int rsl_mmvq_nw(int K) {
    static const int forced = [] {
        const char* e = std::getenv("RUSTLLAMA_SYCL_MMVQ_NW");
        const int v = e ? std::atoi(e) : 0;
        return (v == 1 || v == 2 || v == 4) ? v : 0;
    }();
    if (forced != 0) return forced;
    const int passes = (K / F::QK) / (RSL_MMVQ_SG / F::SLOTS);
    return passes >= 32 ? 4 : 2;
}

// R rows of NSEG matrices (NSEG = 2 is gate + up, the same rows of both) for one
// work-group of NW 16-lane sub-groups, rows `row0..` of an M-row matrix. Tail rows clamp
// their loads to the last valid row (branch-free) and are not stored.
//
// `accum`: out[row] += W·x instead of = (the FFN down projection adding straight into the
// residual — the same float addition the separate add pass made).
//
// `glu` (gate + up, NSEG = 2): 1 = o0[row] = silu(gate)·up, the SwiGLU product, instead of
// the two projections — `rsl_silu_mul_f32_nowait`'s arithmetic on the same sums, one
// launch less a decode layer; 2 = gelu(gate)·up (GeGLU, Gemma). o1 is not written.
inline float rsl_silu_f32(float g) { return g / (1.0f + sycl::exp(-g)); }
// GELU, tanh form (Gemma's `gelu_pytorch_tanh`).
inline float rsl_gelu_tanh_f32(float g) {
    return 0.5f * g * (1.0f + sycl::tanh(0.7978846f * (g + 0.044715f * g * g * g)));
}
// A gated FFN's activation of its gate: 2 = GELU (tanh), else SiLU.
inline float rsl_glu_f32(float g, int glu) {
    return glu == 2 ? rsl_gelu_tanh_f32(g) : rsl_silu_f32(g);
}

template <typename F, int R, int NSEG, int NW>
inline void rsl_mmvq_rows(sycl::nd_item<1> it, float* part, const uint8_t* w0,
                          const uint8_t* w1, const float* x, float* o0, float* o1, int M,
                          int row0, int bpr, std::size_t rstride, bool accum,
                          int glu = 0) {
    constexpr int BPS = RSL_MMVQ_SG / F::SLOTS; // blocks a sub-group pass
    constexpr int NA = NSEG * R;
    auto sg = it.get_sub_group();
    const int lid = static_cast<int>(it.get_local_id(0));
    const int sgi = lid / RSL_MMVQ_SG;
    const int lane = lid % RSL_MMVQ_SG;
    const int nrows = (M - row0 < R) ? (M - row0) : R;
    const int slot = lane % F::SLOTS;
    const uint8_t* rp[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        const int r = i % R;
        const int rr = r < nrows ? r : nrows - 1;
        rp[i] = (i < R ? w0 : w1) + static_cast<std::size_t>(row0 + rr) * rstride;
    }
    float acc[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] = 0.0f;
    for (int b = sgi * BPS + lane / F::SLOTS; b < bpr; b += NW * BPS) {
        typename F::X xv;
        F::load_x(x, b, slot, xv);
#pragma unroll
        for (int i = 0; i < NA; ++i)
            acc[i] += F::dot(rp[i] + static_cast<std::size_t>(b) * F::BYTES, slot, xv);
    }
    if constexpr (NW == 1) {
        float red[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i)
            red[i] = sycl::reduce_over_group(sg, acc[i], sycl::plus<float>());
        if constexpr (NSEG == 2) {
            if (glu != 0) {
#pragma unroll
                for (int r = 0; r < R; ++r)
                    if (lane == 0 && r < nrows)
                        o0[row0 + r] = rsl_glu_f32(red[r], glu) * red[R + r];
                return;
            }
        }
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int r = i % R;
            if (lane == 0 && r < nrows) {
                float& o = (i < R ? o0 : o1)[row0 + r];
                o = accum ? o + red[i] : red[i];
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const float a = sycl::reduce_over_group(sg, acc[i], sycl::plus<float>());
            if (lane == 0) part[i * NW + sgi] = a;
        }
        sycl::group_barrier(it.get_group());
        if constexpr (NSEG == 2) {
            if (glu != 0) {
                if (lid < R && lid < nrows) {
                    float g = 0.0f, u = 0.0f;
#pragma unroll
                    for (int k = 0; k < NW; ++k) {
                        g += part[lid * NW + k];
                        u += part[(R + lid) * NW + k];
                    }
                    o0[row0 + lid] = rsl_glu_f32(g, glu) * u;
                }
                return;
            }
        }
        if (lid < NA) {
            const int r = lid % R;
            if (r < nrows) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < NW; ++k) s += part[lid * NW + k];
                float& o = (lid < R ? o0 : o1)[row0 + r];
                o = accum ? o + s : s;
            }
        }
    }
}

// One launch: R rows of NSEG matrices a work-group (see `rsl_mmvq_rows`).
template <typename F, int R, int NSEG, int NW>
sycl::event rsl_mmvq_submit(sycl::queue& q, const uint8_t* w0, const uint8_t* w1,
                            const float* x, float* o0, float* o1, int M, int K,
                            bool acc = false, int glu = 0) {
    constexpr int LW = NW * RSL_MMVQ_SG;
    const int bpr = K / F::QK;
    const std::size_t rstride = static_cast<std::size_t>(bpr) * F::BYTES;
    const std::size_t n_wg = static_cast<std::size_t>((M + R - 1) / R);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(NSEG * R * NW), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wg * LW), sycl::range<1>(LW)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(RSL_MMVQ_SG)]] {
                rsl_mmvq_rows<F, R, NSEG, NW>(
                    it, &part[0], w0,
                    w1, x, o0, o1, M, static_cast<int>(it.get_group(0)) * R, bpr, rstride, acc,
                    glu);
            });
    });
}

// q / k / v as ONE launch: three matrices of one format over the same input, stacked —
// the work-groups of q, then k's, then v's, each running exactly what its own launch
// would (the same bits). The small k / v matrices alone did not fill the GPU.
template <typename F, int R, int NW>
sycl::event rsl_mmvq_stack3_submit(sycl::queue& q, const uint8_t* w0, const uint8_t* w1,
                                   const uint8_t* w2, const float* x, float* o0, float* o1,
                                   float* o2, int M0, int M1, int M2, int K) {
    constexpr int LW = NW * RSL_MMVQ_SG;
    const int bpr = K / F::QK;
    const std::size_t rstride = static_cast<std::size_t>(bpr) * F::BYTES;
    const int g0 = (M0 + R - 1) / R, g1 = (M1 + R - 1) / R, g2 = (M2 + R - 1) / R;
    const std::size_t n_wg = static_cast<std::size_t>(g0 + g1 + g2);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(R * NW), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wg * LW), sycl::range<1>(LW)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(RSL_MMVQ_SG)]] {
                int g = static_cast<int>(it.get_group(0));
                const uint8_t* w = w0;
                float* o = o0;
                int M = M0;
                if (g >= g0 + g1) {
                    g -= g0 + g1;
                    w = w2;
                    o = o2;
                    M = M2;
                } else if (g >= g0) {
                    g -= g0;
                    w = w1;
                    o = o1;
                    M = M1;
                }
                rsl_mmvq_rows<F, R, 1, NW>(
                    it, &part[0], w, w,
                    x, o, o, M, g * R, bpr, rstride, false);
            });
    });
}

// Run W·x (and, with w1 / o1, the gate+up pair). A shape or layout these kernels cannot
// take throws: the FFI wrapper logs it and counts the error, and the Rust caller falls
// back to the CPU path for that call (fail-closed; there is no second GPU kernel).
template <typename F>
void rsl_mmvq_run(sycl::queue& q, const void* w0, const void* w1, const float* x, float* o0,
                  float* o1, int M, int K, bool wait_after, bool acc = false,
                  int glu = 0) {
    if (w0 == nullptr || x == nullptr || o0 == nullptr || M <= 0 || K <= 0 || (K % F::QK) != 0)
        throw std::runtime_error("mmvq matvec: bad shape or null pointer");
    // Q4_K takes 4-byte words; Q8_0 / Q6_K 2-byte halves
    const std::uintptr_t amask = (F::BYTES % 4 == 0) ? 3 : 1;
    const bool pair = (w1 != nullptr && o1 != nullptr);
    if ((reinterpret_cast<std::uintptr_t>(w0) & amask) != 0
        || (pair && (reinterpret_cast<std::uintptr_t>(w1) & amask) != 0))
        throw std::runtime_error("mmvq matvec: weight base misaligned");
    const uint8_t* a = static_cast<const uint8_t*>(w0);
    const uint8_t* b = static_cast<const uint8_t*>(w1);
    sycl::event ev;
    const int nw = rsl_mmvq_nw<F>(K);
#define RSL_MMVQ_GO(RR, NWW)                                                              \
    ev = pair ? rsl_mmvq_submit<F, RR, 2, NWW>(q, a, b, x, o0, o1, M, K, false, glu)       \
              : rsl_mmvq_submit<F, RR, 1, NWW>(q, a, a, x, o0, o0, M, K, acc)
#define RSL_MMVQ_NWS(RR)                                                                  \
    if (nw == 1) { RSL_MMVQ_GO(RR, 1); } else if (nw == 2) { RSL_MMVQ_GO(RR, 2); }         \
    else { RSL_MMVQ_GO(RR, 4); }
    switch (rsl_sycl_mmvq_rows()) {
        case 1: RSL_MMVQ_NWS(1); break;
        case 4: RSL_MMVQ_NWS(4); break;
        default: RSL_MMVQ_NWS(2); break;
    }
#undef RSL_MMVQ_NWS
#undef RSL_MMVQ_GO
    if (wait_after) ev.wait();
}

// q / k / v (one format, the same K) as one stacked launch, nowait. False (nothing
// submitted) where it does not apply — the default 2 rows a work-group only — and the
// caller runs the three launches instead.
template <typename F>
bool rsl_mmvq_run3(sycl::queue& q, const void* w0, const void* w1, const void* w2,
                   const float* x, float* o0, float* o1, float* o2, int M0, int M1, int M2,
                   int K) {
    if (rsl_sycl_mmvq_rows() != 2 || w0 == nullptr || w1 == nullptr || w2 == nullptr
        || x == nullptr || M0 <= 0 || M1 <= 0 || M2 <= 0 || K <= 0 || (K % F::QK) != 0)
        return false;
    const std::uintptr_t amask = (F::BYTES % 4 == 0) ? 3 : 1;
    if (((reinterpret_cast<std::uintptr_t>(w0) | reinterpret_cast<std::uintptr_t>(w1)
          | reinterpret_cast<std::uintptr_t>(w2)) & amask) != 0)
        return false;
    const auto* a = static_cast<const uint8_t*>(w0);
    const auto* b = static_cast<const uint8_t*>(w1);
    const auto* c = static_cast<const uint8_t*>(w2);
    switch (rsl_mmvq_nw<F>(K)) {
        case 1: rsl_mmvq_stack3_submit<F, 2, 1>(q, a, b, c, x, o0, o1, o2, M0, M1, M2, K); break;
        case 2: rsl_mmvq_stack3_submit<F, 2, 2>(q, a, b, c, x, o0, o1, o2, M0, M1, M2, K); break;
        default: rsl_mmvq_stack3_submit<F, 2, 4>(q, a, b, c, x, o0, o1, o2, M0, M1, M2, K); break;
    }
    return true;
}

// ============================================================
// Tiled prefill GEMM over quantized weights: out[n, m] = Σ_k W[m, k]·x[n, k] for a
// chunk of N tokens. The batched kernels this replaces ran one work-item per (token,
// row), so every token re-read and re-decoded the whole weight row (a 32-token
// Qwen3-0.6B prefill ran its matrices at ~43 GFLOPS on an Iris Xe). Here a 256-item
// work-group owns a 64-row x TN-token tile: each 32-wide K step it decodes the tile's
// weights into local memory once (8 a work-item, the format's `deq8`), stages the
// tokens' activations beside them, and each work-item accumulates a 4-row x TN/16-token
// register tile from both — a weight is decoded once per TN tokens instead of once per
// token. Work-groups sharing a weight tile run adjacent (token tiles fastest), so the
// weights come from DRAM about once. Graded against the CPU reference (decode, then a
// dot — the f32 summation order differs from the per-block form).
// ============================================================

constexpr int RSL_GT_M = 64;  // weight rows a work-group
constexpr int RSL_GT_K = 32;  // K step (one Q8_0 / Q4_0 block, one K-quant sub-block)

// deq8(row, k0, w): weights k0..k0+7 of a row (k0 a multiple of 8) as f32.
struct RslDeqQ80 {
    static constexpr int QK = 32, BYTES = 34;
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 5) * 34;
        const float d = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
        const uint32_t lo = rsl_ld_u32_a2(blk + 2 + (k0 & 31));
        const uint32_t hi = rsl_ld_u32_a2(blk + 6 + (k0 & 31));
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            w[e] = d * static_cast<float>(static_cast<int8_t>((lo >> (8 * e)) & 0xFFu));
            w[4 + e] = d * static_cast<float>(static_cast<int8_t>((hi >> (8 * e)) & 0xFFu));
        }
    }
};

// Q4_0: 18-byte blocks, d then 16 bytes — elements 0..15 the low nibbles, 16..31 the
// high ones; value d·(q − 8).
struct RslDeqQ40 {
    static constexpr int QK = 32, BYTES = 18;
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 5) * 18;
        const float d = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
        const int l = k0 & 31;
        const int sh = (l >= 16) ? 4 : 0;
        const uint8_t* qs = blk + 2 + (l & 15);
        const uint32_t lo = rsl_ld_u32_a2(qs);
        const uint32_t hi = rsl_ld_u32_a2(qs + 4);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            w[e] = d * (static_cast<float>((lo >> (8 * e + sh)) & 0xFu) - 8.0f);
            w[4 + e] = d * (static_cast<float>((hi >> (8 * e + sh)) & 0xFu) - 8.0f);
        }
    }
};

// The 6-bit (scale, min) pair of K-quant sub-block j from the 12 packed bytes.
inline void rsl_kq_scale_min(const uint8_t* sb, int j, float& sc, float& mn) {
    if (j < 4) {
        sc = static_cast<float>(sb[j] & 0x3F);
        mn = static_cast<float>(sb[j + 4] & 0x3F);
    } else {
        sc = static_cast<float>((sb[j + 4] & 0x0F) | ((sb[j - 4] >> 6) << 4));
        mn = static_cast<float>((sb[j + 4] >> 4) | ((sb[j] >> 6) << 4));
    }
}

// Q4_K: sub-block j = (k0 % 256) / 32 is the low (even j) or high (odd j) nibbles of
// qs[(j/2)·32 + l]; value d·sc·q − dmin·m.
struct RslDeqQ4K {
    static constexpr int QK = 256, BYTES = 144;
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 8) * 144;
        const int j = (k0 & 255) >> 5;
        const int l = k0 & 31;
        const uint32_t ddm = *reinterpret_cast<const uint32_t*>(blk);
        float sc, mn;
        rsl_kq_scale_min(blk + 4, j, sc, mn);
        const float dsc = bits_to_f32(static_cast<uint16_t>(ddm & 0xFFFFu)) * sc;
        const float dmn = bits_to_f32(static_cast<uint16_t>(ddm >> 16)) * mn;
        const uint8_t* qs = blk + 16 + (j >> 1) * 32 + l;
        const uint32_t a = *reinterpret_cast<const uint32_t*>(qs);
        const uint32_t b = *reinterpret_cast<const uint32_t*>(qs + 4);
        const int sh = (j & 1) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            w[e] = dsc * static_cast<float>((a >> (8 * e + sh)) & 0xFu) - dmn;
            w[4 + e] = dsc * static_cast<float>((b >> (8 * e + sh)) & 0xFu) - dmn;
        }
    }
};

// Q5_K: the Q4_K layout with qh[32] (the fifth bits) before qs: element l of sub-block j
// adds bit j of qh[l] as 16.
struct RslDeqQ5K {
    static constexpr int QK = 256, BYTES = 176;
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 8) * 176;
        const int j = (k0 & 255) >> 5;
        const int l = k0 & 31;
        const uint32_t ddm = *reinterpret_cast<const uint32_t*>(blk);
        float sc, mn;
        rsl_kq_scale_min(blk + 4, j, sc, mn);
        const float dsc = bits_to_f32(static_cast<uint16_t>(ddm & 0xFFFFu)) * sc;
        const float dmn = bits_to_f32(static_cast<uint16_t>(ddm >> 16)) * mn;
        const uint8_t* qh = blk + 16 + l;
        const uint8_t* qs = blk + 48 + (j >> 1) * 32 + l;
        const uint32_t a = *reinterpret_cast<const uint32_t*>(qs);
        const uint32_t b = *reinterpret_cast<const uint32_t*>(qs + 4);
        const uint32_t ha = *reinterpret_cast<const uint32_t*>(qh);
        const uint32_t hb = *reinterpret_cast<const uint32_t*>(qh + 4);
        const int sh = (j & 1) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t qa = ((a >> (8 * e + sh)) & 0xFu) | (((ha >> (8 * e + j)) & 1u) << 4);
            const uint32_t qb = ((b >> (8 * e + sh)) & 0xFu) | (((hb >> (8 * e + j)) & 1u) << 4);
            w[e] = dsc * static_cast<float>(qa) - dmn;
            w[4 + e] = dsc * static_cast<float>(qb) - dmn;
        }
    }
};

// Q6_K: half n = (k0 % 256) / 128, quarter qd = (k0 % 128) / 32, lane l: low nibble of
// ql[64n + l] (qd 0) / ql[64n + 32 + l] (qd 1) or their high nibbles (qd 2 / 3), with
// bits 2·qd of qh[32n + l] on top; scale sc[8n + l/16 + 2·qd]; value d·sc·(q − 32).
struct RslDeqQ6K {
    static constexpr int QK = 256, BYTES = 210;
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 8) * 210;
        const int n = (k0 & 255) >> 7;
        const int qd = (k0 & 127) >> 5;
        const int l = k0 & 31;
        const float dsc = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk + 208)) *
                          static_cast<float>(reinterpret_cast<const int8_t*>(blk + 192)[8 * n + (l >> 4) + 2 * qd]);
        const uint8_t* ql = blk + 64 * n + (qd & 1) * 32 + l;
        const uint8_t* qh = blk + 128 + 32 * n + l;
        const uint32_t a = rsl_ld_u32_a2(ql), b = rsl_ld_u32_a2(ql + 4);
        const uint32_t ha = rsl_ld_u32_a2(qh), hb = rsl_ld_u32_a2(qh + 4);
        const int sh = (qd >> 1) * 4;
        const int hs = 2 * qd;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t qa = ((a >> (8 * e + sh)) & 0xFu) | (((ha >> (8 * e + hs)) & 3u) << 4);
            const uint32_t qb = ((b >> (8 * e + sh)) & 0xFu) | (((hb >> (8 * e + hs)) & 3u) << 4);
            w[e] = dsc * (static_cast<float>(qa) - 32.0f);
            w[4 + e] = dsc * (static_cast<float>(qb) - 32.0f);
        }
    }
};

// ============================================================
// The other weight formats on the same kernels. Each `RslDeq*` gives:
//   deq8(row, k0, w)  — weights k0..k0+7 of a row (k0 % 8 == 0), for the tiled GEMM;
//   lane_q(blk, t, q, sc, mo) — lane t's LE codes of one block as floats, in NG groups of
//                       LE / NG sharing a scale sc and offset mo (weight = sc·q + mo), for
//                       the sub-group matvec (`RslMmvqGen`), and xi(t, k) — the in-block
//                       index of lane weight k.
// The lanes are laid out so a lane's weights come from whole aligned words, each word
// read by ONE lane: the nibble formats pair a qs word's low nibbles (elements 4t..) with
// its high ones (16 + 4t..); Q2_K / Q3_K take one qs word through all four 2-bit planes.
// These replace the one-work-item-per-row kernels (a row's bytes strided across a
// sub-group's lanes: ~1-3 GB/s on an Iris Xe — Q4_0 decode ran at a quarter of Q8_0's).
// ============================================================

// The IQ4_NL / IQ4_XS codebook. Must match `KVALUES_IQ4XS` in kernels-cpu
// (`matvec_iq4_xs::KVALUES_IQ4XS`; the parity probes grade both ends).
static constexpr int8_t KVALUES_IQ4XS_SYCL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

// The same codebook as floats, for the matvec lanes: a code is looked up straight as the
// float it multiplies (no int -> float conversion a weight).
static constexpr float KVALUES_IQ4XS_SYCL_F[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f,
};

// Four nibbles (bits 4e + sh of `v` for byte e) through the IQ4 codebook, as int8 bytes.
inline uint32_t rsl_iq4_word(uint32_t v, int sh) {
    uint32_t r = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e)
        r |= static_cast<uint32_t>(static_cast<uint8_t>(KVALUES_IQ4XS_SYCL[(v >> (8 * e + sh)) & 0xFu]))
             << (8 * e);
    return r;
}

// Bits 0..3 of h4 to bit 4 of bytes 0..3 (the multiply's four copies never overlap).
inline uint32_t rsl_spread4(uint32_t h4) { return ((h4 * 0x00204081u) & 0x01010101u) << 4; }

// The nibble formats' lane order (block 32): lane t's weights 0..3 are elements 4t..,
// 4..7 the high nibbles of the same word, elements 16 + 4t...
inline int rsl_nib_xi(int t, int k) { return (k < 4) ? 4 * t + k : 12 + 4 * t + k; }

// Q4_0 lanes (the GEMM's deq8 is `RslDeqQ40` above): value d·(q − 8).
struct RslLaneQ40 : RslDeqQ40 {
    static constexpr int LE = 8, NG = 1;
    static constexpr bool HAS_M = true;
    static inline int xi(int t, int k) { return rsl_nib_xi(t, k); }
    static inline void lane_q(const uint8_t* blk, int t, float* q, float* sc, float* mo) {
        const float d = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
        const uint32_t w = rsl_ld_u32_a2(blk + 2 + 4 * t);
        rsl_u8x4_f(w & 0x0F0F0F0Fu, q);
        rsl_u8x4_f((w >> 4) & 0x0F0F0F0Fu, q + 4);
        sc[0] = d;
        mo[0] = -8.0f * d;
    }
};

// Q4_1: 20-byte blocks, f16 d and m, then Q4_0's 16 nibble bytes; value d·q + m.
struct RslDeqQ41 {
    static constexpr int QK = 32, BYTES = 20, LE = 8;
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 5) * 20;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(blk);
        const float d = bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        const float m = bits_to_f32(static_cast<uint16_t>(dm >> 16));
        const int l = k0 & 31;
        const int sh = (l >= 16) ? 4 : 0;
        const uint8_t* qs = blk + 4 + (l & 15);
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(qs);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(qs + 4);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            w[e] = d * static_cast<float>((lo >> (8 * e + sh)) & 0xFu) + m;
            w[4 + e] = d * static_cast<float>((hi >> (8 * e + sh)) & 0xFu) + m;
        }
    }
    static constexpr int NG = 1;
    static constexpr bool HAS_M = true;
    static inline int xi(int t, int k) { return rsl_nib_xi(t, k); }
    static inline void lane_q(const uint8_t* blk, int t, float* q, float* sc, float* mo) {
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(blk);
        const uint32_t w = *reinterpret_cast<const uint32_t*>(blk + 4 + 4 * t);
        rsl_u8x4_f(w & 0x0F0F0F0Fu, q);
        rsl_u8x4_f((w >> 4) & 0x0F0F0F0Fu, q + 4);
        sc[0] = bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        mo[0] = bits_to_f32(static_cast<uint16_t>(dm >> 16));
    }
};

// Q5_0: 22-byte blocks, f16 d, u32 qh (2-byte aligned), 16 nibble bytes; element e's
// fifth bit is qh bit e; value d·(q − 16).
struct RslDeqQ50 {
    static constexpr int QK = 32, BYTES = 22, LE = 8;
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 5) * 22;
        const float d = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
        const uint32_t qh = rsl_ld_u32_a2(blk + 2);
        const int l = k0 & 31;
        const int sh = (l >= 16) ? 4 : 0;
        const uint8_t* qs = blk + 6 + (l & 15);
        const uint32_t lo = rsl_ld_u32_a2(qs);
        const uint32_t hi = rsl_ld_u32_a2(qs + 4);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t a = ((lo >> (8 * e + sh)) & 0xFu) | (((qh >> (l + e)) & 1u) << 4);
            const uint32_t b = ((hi >> (8 * e + sh)) & 0xFu) | (((qh >> (l + 4 + e)) & 1u) << 4);
            w[e] = d * (static_cast<float>(a) - 16.0f);
            w[4 + e] = d * (static_cast<float>(b) - 16.0f);
        }
    }
    static constexpr int NG = 1;
    static constexpr bool HAS_M = true;
    static inline int xi(int t, int k) { return rsl_nib_xi(t, k); }
    static inline void lane_q(const uint8_t* blk, int t, float* q, float* sc, float* mo) {
        const float d = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
        const uint32_t qh = rsl_ld_u32_a2(blk + 2);
        const uint32_t w = rsl_ld_u32_a2(blk + 6 + 4 * t);
        rsl_u8x4_f((w & 0x0F0F0F0Fu) | rsl_spread4((qh >> (4 * t)) & 0xFu), q);
        rsl_u8x4_f(((w >> 4) & 0x0F0F0F0Fu) | rsl_spread4((qh >> (16 + 4 * t)) & 0xFu), q + 4);
        sc[0] = d;
        mo[0] = -16.0f * d;
    }
};

// Q5_1: 24-byte blocks, f16 d and m, u32 qh, 16 nibble bytes; value d·q + m.
struct RslDeqQ51 {
    static constexpr int QK = 32, BYTES = 24, LE = 8;
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 5) * 24;
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(blk);
        const float d = bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        const float m = bits_to_f32(static_cast<uint16_t>(dm >> 16));
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + 4);
        const int l = k0 & 31;
        const int sh = (l >= 16) ? 4 : 0;
        const uint8_t* qs = blk + 8 + (l & 15);
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(qs);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(qs + 4);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t a = ((lo >> (8 * e + sh)) & 0xFu) | (((qh >> (l + e)) & 1u) << 4);
            const uint32_t b = ((hi >> (8 * e + sh)) & 0xFu) | (((qh >> (l + 4 + e)) & 1u) << 4);
            w[e] = d * static_cast<float>(a) + m;
            w[4 + e] = d * static_cast<float>(b) + m;
        }
    }
    static constexpr int NG = 1;
    static constexpr bool HAS_M = true;
    static inline int xi(int t, int k) { return rsl_nib_xi(t, k); }
    static inline void lane_q(const uint8_t* blk, int t, float* q, float* sc, float* mo) {
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(blk);
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + 4);
        const uint32_t w = *reinterpret_cast<const uint32_t*>(blk + 8 + 4 * t);
        rsl_u8x4_f((w & 0x0F0F0F0Fu) | rsl_spread4((qh >> (4 * t)) & 0xFu), q);
        rsl_u8x4_f(((w >> 4) & 0x0F0F0F0Fu) | rsl_spread4((qh >> (16 + 4 * t)) & 0xFu), q + 4);
        sc[0] = bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        mo[0] = bits_to_f32(static_cast<uint16_t>(dm >> 16));
    }
};

// IQ4_NL: 18-byte blocks, f16 d, 16 nibble bytes indexing the codebook; value d·grid[q].
struct RslDeqIQ4NL {
    static constexpr int QK = 32, BYTES = 18, LE = 8;
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 5) * 18;
        const float d = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
        const int l = k0 & 31;
        const int sh = (l >= 16) ? 4 : 0;
        const uint8_t* qs = blk + 2 + (l & 15);
        const uint32_t lo = rsl_ld_u32_a2(qs);
        const uint32_t hi = rsl_ld_u32_a2(qs + 4);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            w[e] = d * static_cast<float>(KVALUES_IQ4XS_SYCL[(lo >> (8 * e + sh)) & 0xFu]);
            w[4 + e] = d * static_cast<float>(KVALUES_IQ4XS_SYCL[(hi >> (8 * e + sh)) & 0xFu]);
        }
    }
    static constexpr int NG = 1;
    static constexpr bool HAS_M = false;
    static inline int xi(int t, int k) { return rsl_nib_xi(t, k); }
    static inline void lane_q(const uint8_t* blk, int t, float* q, float* sc, float* mo) {
        const uint32_t w = rsl_ld_u32_a2(blk + 2 + 4 * t);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            q[k] = KVALUES_IQ4XS_SYCL_F[(w >> (8 * k)) & 0xFu];
            q[4 + k] = KVALUES_IQ4XS_SYCL_F[(w >> (8 * k + 4)) & 0xFu];
        }
        sc[0] = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
        mo[0] = 0.0f;
    }
};

// IQ4_XS: 136-byte super-blocks — f16 d, u16 scales_h, 4 bytes scales_l, 8 x 16 nibble
// bytes (IQ4_NL's order per 32); sub-block ib's 6-bit scale ls, value d·(ls − 32)·grid[q].
inline float rsl_iq4xs_dl(const uint8_t* blk, int ib) {
    const float d = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
    const uint32_t sh = *reinterpret_cast<const uint16_t*>(blk + 2);
    const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3u) << 4);
    return d * static_cast<float>(ls - 32);
}
struct RslDeqIQ4XS {
    static constexpr int QK = 256, BYTES = 136, LE = 16;
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 8) * 136;
        const int ib = (k0 & 255) >> 5;
        const int l = k0 & 31;
        const int sh = (l >= 16) ? 4 : 0;
        const float dl = rsl_iq4xs_dl(blk, ib);
        const uint8_t* qs = blk + 8 + 16 * ib + (l & 15);
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(qs);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(qs + 4);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            w[e] = dl * static_cast<float>(KVALUES_IQ4XS_SYCL[(lo >> (8 * e + sh)) & 0xFu]);
            w[4 + e] = dl * static_cast<float>(KVALUES_IQ4XS_SYCL[(hi >> (8 * e + sh)) & 0xFu]);
        }
    }
    // lane t: sub-block t/2, qs bytes 8·(t%2).. — their low nibbles, then their high ones
    static inline int xi(int t, int k) {
        return 32 * (t >> 1) + 8 * (t & 1) + (k & 7) + ((k >> 3) << 4);
    }
    static constexpr int NG = 1;
    static constexpr bool HAS_M = false;
    // The codebook lives in the sub-group: lane i holds entry i and each code is a
    // shuffle from that lane — a dynamically indexed constant array was a gather load per
    // code (16 a lane a super-block; the matvec ran at a quarter of Q4_K's bandwidth).
    // Every lane of the sub-group is in the same super-block (SLOTS == 16, so
    // `rsl_mmvq_rows`' block loop is uniform across it), as the shuffle needs.
    static inline void lane_q(const uint8_t* blk, int t, float* q, float* sc, float* mo) {
        static_assert(RSL_MMVQ_SG == 16, "one codebook entry a sub-group lane");
        const int ib = t >> 1;
        const uint8_t* qs = blk + 8 + 16 * ib + 8 * (t & 1);
        const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qs);
        const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qs + 4);
        const auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
        const float tv = KVALUES_IQ4XS_SYCL_F[sg.get_local_linear_id() & 15u];
        auto cb = [&](uint32_t c) { return sycl::select_from_group(sg, tv, c & 0xFu); };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            q[k] = cb(q0 >> (8 * k));
            q[4 + k] = cb(q1 >> (8 * k));
            q[8 + k] = cb(q0 >> (8 * k + 4));
            q[12 + k] = cb(q1 >> (8 * k + 4));
        }
        sc[0] = rsl_iq4xs_dl(blk, ib);
        mo[0] = 0.0f;
    }
};

// Q5_K lanes (deq8 is `RslDeqQ5K` above): `RslMmvqQ4K`'s layout — lane t takes the
// sub-block pair 2g, 2g + 1 (g = t/4) at columns 4j.., 16 + 4j.. (j = t%4) of their
// 32-byte qs chunk, the fifth bits from the same columns of qh (bits 2g / 2g + 1).
struct RslLaneQ5K : RslDeqQ5K {
    static constexpr int LE = 16;
    static inline int xi(int t, int k) { return 64 * (t >> 2) + 16 * (k >> 2) + 4 * (t & 3) + (k & 3); }
    static constexpr int NG = 2;
    static constexpr bool HAS_M = true;
    static inline void lane_q(const uint8_t* blk, int t, float* q, float* sc, float* mo) {
        const int g = t >> 2, j = t & 3;
        const uint32_t ddm = *reinterpret_cast<const uint32_t*>(blk);
        const float d = bits_to_f32(static_cast<uint16_t>(ddm & 0xFFFFu));
        const float dmin = bits_to_f32(static_cast<uint16_t>(ddm >> 16));
        float sc0, mn0, sc1, mn1;
        rsl_kq_scale_min2(blk + 4, g, sc0, mn0, sc1, mn1);
        const uint32_t q0 = *reinterpret_cast<const uint32_t*>(blk + 48 + 32 * g + 4 * j);
        const uint32_t q1 = *reinterpret_cast<const uint32_t*>(blk + 48 + 32 * g + 16 + 4 * j);
        const uint32_t h0 = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * j);
        const uint32_t h1 = *reinterpret_cast<const uint32_t*>(blk + 32 + 4 * j);
        const int b0 = 2 * g, b1 = 2 * g + 1;
        rsl_u8x4_f((q0 & 0x0F0F0F0Fu) | (((h0 >> b0) & 0x01010101u) << 4), q);
        rsl_u8x4_f((q1 & 0x0F0F0F0Fu) | (((h1 >> b0) & 0x01010101u) << 4), q + 4);
        rsl_u8x4_f(((q0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> b1) & 0x01010101u) << 4), q + 8);
        rsl_u8x4_f(((q1 >> 4) & 0x0F0F0F0Fu) | (((h1 >> b1) & 0x01010101u) << 4), q + 12);
        sc[0] = d * sc0;
        mo[0] = -dmin * mn0;
        sc[1] = d * sc1;
        mo[1] = -dmin * mn1;
    }
};

// Q2_K: 84-byte super-blocks — 16 scale bytes (low nibble scale, high nibble min, per
// 16 weights), 64 qs bytes (four 2-bit planes over each 32-byte half), f16 d, f16 dmin.
// Element i: half c = i/128, plane j = (i/32)%4, l = i%32 — bits 2j of qs[32c + l],
// scale byte 8c + 2j + l/16; value d·(sc & 15)·q − dmin·(sc >> 4).
struct RslDeqQ2K {
    static constexpr int QK = 256, BYTES = 84, LE = 16;
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 8) * 84;
        const int i = k0 & 255;
        const int c = i >> 7, j = (i >> 5) & 3, h = (i >> 4) & 1, l = i & 15;
        const uint32_t dd = *reinterpret_cast<const uint32_t*>(blk + 80);
        const int sc = blk[8 * c + 2 * j + h];
        const float dl = bits_to_f32(static_cast<uint16_t>(dd & 0xFFFFu)) * static_cast<float>(sc & 0xF);
        const float ml = bits_to_f32(static_cast<uint16_t>(dd >> 16)) * static_cast<float>(sc >> 4);
        const uint8_t* qs = blk + 16 + 32 * c + 16 * h + l;
        const uint32_t a = *reinterpret_cast<const uint32_t*>(qs);
        const uint32_t b = *reinterpret_cast<const uint32_t*>(qs + 4);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            w[e] = dl * static_cast<float>((a >> (8 * e + 2 * j)) & 3u) - ml;
            w[4 + e] = dl * static_cast<float>((b >> (8 * e + 2 * j)) & 3u) - ml;
        }
    }
    // lane t: one qs word (half c = t/8, bytes 4·(t%8)..) through all four planes, a
    // scale group each; plane j's scale byte is 8c + 2j + h (h = the word's 16-half) —
    // bytes h and 2 + h of the scale words at 8c and 8c + 4
    static constexpr int NG = 4;
    static constexpr bool HAS_M = true;
    static inline int xi(int t, int k) { return 128 * (t >> 3) + 32 * (k >> 2) + 4 * (t & 7) + (k & 3); }
    static inline void lane_q(const uint8_t* blk, int t, float* q, float* sc, float* mo) {
        const int c = t >> 3, b4 = 4 * (t & 7), h = (t & 7) >> 2;
        const uint32_t dd = *reinterpret_cast<const uint32_t*>(blk + 80);
        const float d = bits_to_f32(static_cast<uint16_t>(dd & 0xFFFFu));
        const float dmin = bits_to_f32(static_cast<uint16_t>(dd >> 16));
        const uint32_t w = *reinterpret_cast<const uint32_t*>(blk + 16 + 32 * c + b4);
        const uint32_t sa = *reinterpret_cast<const uint32_t*>(blk + 8 * c) >> (8 * h);
        const uint32_t sb = *reinterpret_cast<const uint32_t*>(blk + 8 * c + 4) >> (8 * h);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rsl_u8x4_f((w >> (2 * j)) & 0x03030303u, q + 4 * j);
            const uint32_t sj = (((j < 2) ? sa : sb) >> (16 * (j & 1))) & 0xFFu;
            sc[j] = d * static_cast<float>(sj & 0xFu);
            mo[j] = -dmin * static_cast<float>(sj >> 4);
        }
    }
};

// Q3_K: 110-byte super-blocks — 32 hmask bytes, 64 qs bytes (Q2_K's planes), 12 bytes of
// sixteen packed 6-bit scales, f16 d. Element i (Q2_K's c / j / l): q = bits 2j of
// qs[32c + l], minus 4 unless bit 4c + j of hmask[l] is set; value d·(scale − 32)·q.
// Scale `is` (0..15): low nibble of byte is%4 (+4 for the odd quarters), high nibble for
// is >= 8, and bits 2·(is/4) of byte 8 + is%4 on top.
inline int rsl_q3k_scale_i(const uint8_t* raw, int is) {
    const int kk = is & 3, grp = is >> 2;
    const int lo = (((grp & 1) ? raw[4 + kk] : raw[kk]) >> ((grp >= 2) ? 4 : 0)) & 0xF;
    const int hi = (raw[8 + kk] >> (2 * grp)) & 3;
    return (lo | (hi << 4)) - 32;
}
inline float rsl_q3k_scale(const uint8_t* raw, int is) {
    return static_cast<float>(rsl_q3k_scale_i(raw, is));
}
struct RslDeqQ3K {
    static constexpr int QK = 256, BYTES = 110, LE = 16;
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 8) * 110;
        const int i = k0 & 255;
        const int c = i >> 7, j = (i >> 5) & 3, h = (i >> 4) & 1, l = i & 15;
        const float dl = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk + 108)) *
                         rsl_q3k_scale(blk + 96, 8 * c + 2 * j + h);
        const uint32_t qa = rsl_ld_u32_a2(blk + 32 + 32 * c + 16 * h + l);
        const uint32_t qb = rsl_ld_u32_a2(blk + 36 + 32 * c + 16 * h + l);
        const uint32_t ha = rsl_ld_u32_a2(blk + 16 * h + l);
        const uint32_t hb = rsl_ld_u32_a2(blk + 4 + 16 * h + l);
        const int hs = 4 * c + j;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t a = ((qa >> (8 * e + 2 * j)) & 3u) | (((ha >> (8 * e + hs)) & 1u) << 2);
            const uint32_t b = ((qb >> (8 * e + 2 * j)) & 3u) | (((hb >> (8 * e + hs)) & 1u) << 2);
            w[e] = dl * (static_cast<float>(a) - 4.0f);
            w[4 + e] = dl * (static_cast<float>(b) - 4.0f);
        }
    }
    // lane t: Q2_K's — one qs word through the four planes with its hmask word; plane j's
    // scale is is = 8c + 2j + h: byte is%4 = h + 2(j%2) of word j/2 (low nibble, high for
    // c = 1) under bits 2(2c + j/2) of byte 8 + is%4. Codes 0..7, the −4 an offset.
    static constexpr int NG = 4;
    static constexpr bool HAS_M = true;
    static inline int xi(int t, int k) { return RslDeqQ2K::xi(t, k); }
    static inline void lane_q(const uint8_t* blk, int t, float* q, float* sc, float* mo) {
        const int c = t >> 3, b4 = 4 * (t & 7), h = (t & 7) >> 2;
        const float d = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk + 108));
        const uint32_t w = rsl_ld_u32_a2(blk + 32 + 32 * c + b4);
        const uint32_t hm = rsl_ld_u32_a2(blk + b4);
        const uint32_t r0 = rsl_ld_u32_a2(blk + 96), r1 = rsl_ld_u32_a2(blk + 100);
        const uint32_t r2 = rsl_ld_u32_a2(blk + 104);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rsl_u8x4_f(((w >> (2 * j)) & 0x03030303u) | (((hm >> (4 * c + j)) & 0x01010101u) << 2),
                       q + 4 * j);
            const int kk = h + 2 * (j & 1), grp = 2 * c + (j >> 1);
            const uint32_t lo = (((j < 2) ? r0 : r1) >> (8 * kk + 4 * c)) & 0xFu;
            const uint32_t hi = (r2 >> (8 * kk + 2 * grp)) & 3u;
            sc[j] = d * static_cast<float>(static_cast<int>(lo | (hi << 4)) - 32);
            mo[j] = -4.0f * sc[j];
        }
    }
};

// The sub-group matvec over any `RslDeq*` with lanes: a 32-weight block is 4 lanes of 8,
// a 256-weight super-block 16 lanes of 16 (`rsl_mmvq_rows`' slots).
// IQ3_S: 110-byte super-blocks — f16 d, qs[64], qh[8], signs[32], scales[4]. Word k (0..7)
// of 32-group ib is grid[qs[8·ib + k] | bit k of qh[ib] << 8] — four odd magnitudes 1..15,
// elements 4k..4k+3 — with sign bits 4k.. of the group's sign word (bytes 4·ib..); value
// d·(1 + 2·s)·grid·sign, s the group's nibble of scales[ib / 2].
// A group's word with its signs applied as int8: a negative odd magnitude's byte is it XOR
// 0xFE (−v = ~v + 1, v odd), the four sign bits spread to bit 0 of each byte by one multiply
// (rsl_spread4's), times 0xFE — no carries between the bytes.
inline uint32_t rsl_iq3s_sword(uint32_t g, uint32_t s4) {
    return g ^ (((s4 * 0x00204081u) & 0x01010101u) * 0xFEu);
}
inline uint32_t rsl_iq3s_word(const uint8_t* blk, int ib, int k) {
    const uint32_t idx = blk[2 + 8 * ib + k] | (((blk[66 + ib] >> k) & 1u) << 8);
    return rsl_iq3s_sword(rsl::IQ3S_GRID_SYCL[idx],
                          (blk[74 + 4 * ib + (k >> 1)] >> (4 * (k & 1))) & 0xFu);
}
// The bytes of v as signed int8 floats.
inline void rsl_s8x4_f(uint32_t v, float* q) {
#pragma unroll
    for (int e = 0; e < 4; ++e) q[e] = static_cast<float>(static_cast<int8_t>(v >> (8 * e)));
}
struct RslDeqIQ3S {
    static constexpr int QK = 256, BYTES = 110, LE = 16;
    // d·(1 + 2·s) of 32-group ib
    static inline float dl(const uint8_t* blk, int ib) {
        return bits_to_f32(*reinterpret_cast<const uint16_t*>(blk)) *
               static_cast<float>(1 + 2 * ((blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF));
    }
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 8) * 110;
        const int i = k0 & 255, ib = i >> 5, k = (i & 31) >> 2;
        const float d = dl(blk, ib);
        float a[4], b[4];
        rsl_s8x4_f(rsl_iq3s_word(blk, ib, k), a);
        rsl_s8x4_f(rsl_iq3s_word(blk, ib, k + 1), b);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            w[e] = d * a[e];
            w[4 + e] = d * b[e];
        }
    }
    // lane t: half h = t & 1 of 32-group ib = t >> 1 — words 4h..4h+3, one scale; its qs
    // bytes one (2-byte aligned) word, its sign bits one halfword
    static constexpr int NG = 1;
    static constexpr bool HAS_M = false;
    static inline int xi(int t, int k) { return 16 * t + k; }
    static inline void lane_q(const uint8_t* blk, int t, float* q, float* sc, float* mo) {
        const int ib = t >> 1, h = t & 1;
        const uint32_t qs = rsl_ld_u32_a2(blk + 2 + 8 * ib + 4 * h);
        const uint32_t qh = static_cast<uint32_t>(blk[66 + ib]) >> (4 * h);
        const uint32_t sg = *reinterpret_cast<const uint16_t*>(blk + 74 + 4 * ib + 2 * h);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t idx = ((qs >> (8 * k)) & 0xFFu) | (((qh >> k) & 1u) << 8);
            rsl_s8x4_f(rsl_iq3s_sword(rsl::IQ3S_GRID_SYCL[idx], (sg >> (4 * k)) & 0xFu), q + 4 * k);
        }
        sc[0] = dl(blk, ib);
        mo[0] = 0.0f;
    }
};

// The 2-, 3- and 1-bit IQ formats (block codes 13..18): 256-weight super-blocks of eight
// 32-groups, elements 8l..8l+7 of a group one codebook entry (IQ3_XXS: two) with their
// signs. `X::oct(blk, ib, l)` = those eight elements as int8 bytes — the grid values with
// their signs applied; IQ1's `g ± 1/8` as `8g ± 1` — and `X::dl(blk, ib, h)` the scale of
// 16-half h of group ib in those units (both halves the same unless the format scales per
// 16, `X::G16`). One decode serves the tiled f32 GEMM (`deq8`), the sub-group matvec (lane
// t = half t & 1 of group t >> 1: one scale) and the int8 GEMM (`RslW8IQ`'s words) — the
// int8 forms CUDA's IQ decoders use, from the tables rustllama-kernels-common derives
// (`KSIGN_MASK`, `IQ1S_NIB`). These ran a work-item a row (a work-item a row and token in
// prefill), every lane re-reading the row's bytes strided.
//
// Negate the bytes of `g` under the 0xFF bytes of `m`: −v = (v ^ 0xFF) + 1, and every grid
// magnitude is >= 1, so no carry crosses a byte.
inline uint64_t rsl_iq_sign8(uint64_t g, uint64_t m) {
    return (g ^ m) + (m & 0x0101010101010101ull);
}
// A sign byte's bits as byte masks (bit j -> 0xFF in byte j): rsl_iq3s_sword's spread, twice.
inline uint64_t rsl_iq_spread8(uint32_t s) {
    const uint64_t lo = ((s & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint64_t hi = (((s >> 4) & 0xFu) * 0x00204081u) & 0x01010101u;
    return (lo | (hi << 32)) * 0xFFull;
}
// IQ1 codes c = g + 1 (0..2, four a word's bytes) as the int8 8g + 1 (`neg`: 8g − 1): one
// multiply-add and an XOR of 0x80 a byte — 8c + 121 (119) is 8g ± 1 + 128, at most 137.
inline uint32_t rsl_iq1_word(uint32_t c, bool neg) {
    return (c * 8u + (neg ? 0x77777777u : 0x79797979u)) ^ 0x80808080u;
}
inline uint64_t rsl_iq1_oct(uint32_t nib, bool neg) {
    return static_cast<uint64_t>(rsl_iq1_word(nib & 0x0F0F0F0Fu, neg)) |
           (static_cast<uint64_t>(rsl_iq1_word((nib >> 4) & 0x0F0F0F0Fu, neg)) << 32);
}
inline float rsl_iq_d(const uint8_t* blk) {
    return bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
}
// IQ2_XXS: 66 bytes — f16 d, then per group two words: four 8-bit grid indices, four 7-bit
// sign indices + the 4-bit scale s on top; value d·(2s + 1)/8 · grid (8 / 25 / 43).
struct RslIqIQ2XXS {
    static constexpr int BYTES = 66;
    static constexpr bool G16 = false;
    static inline uint64_t oct(const uint8_t* blk, int ib, int l) {
        const uint32_t a1 = rsl_ld_u32_a2(blk + 6 + 8 * ib);
        return rsl_iq_sign8(rsl::IQ2XXS_GRID_SYCL[blk[2 + 8 * ib + l]],
                            rsl::KSIGN_MASK_SYCL[(a1 >> (7 * l)) & 127u]);
    }
    static inline float dl(const uint8_t* blk, int ib, int) {
        const uint32_t a1 = rsl_ld_u32_a2(blk + 6 + 8 * ib);
        return rsl_iq_d(blk) * 0.125f * static_cast<float>(2 * (a1 >> 28) + 1);
    }
};
// IQ3_XXS: 98 bytes — f16 d, 64 grid-index bytes (two 4-value entries an 8), then a word a
// group: four 7-bit sign indices + the scale on top; value d·(2s + 1)/4 · grid.
struct RslIqIQ3XXS {
    static constexpr int BYTES = 98;
    static constexpr bool G16 = false;
    static inline uint64_t oct(const uint8_t* blk, int ib, int l) {
        const uint32_t aux = rsl_ld_u32_a2(blk + 66 + 4 * ib);
        const uint32_t q2 = *reinterpret_cast<const uint16_t*>(blk + 2 + 8 * ib + 2 * l);
        const uint64_t g = static_cast<uint64_t>(rsl::IQ3XXS_GRID_SYCL[q2 & 0xFFu]) |
                           (static_cast<uint64_t>(rsl::IQ3XXS_GRID_SYCL[q2 >> 8]) << 32);
        return rsl_iq_sign8(g, rsl::KSIGN_MASK_SYCL[(aux >> (7 * l)) & 127u]);
    }
    static inline float dl(const uint8_t* blk, int ib, int) {
        const uint32_t aux = rsl_ld_u32_a2(blk + 66 + 4 * ib);
        return rsl_iq_d(blk) * 0.25f * static_cast<float>(2 * (aux >> 28) + 1);
    }
};
// IQ2_XS: 74 bytes — f16 d, a halfword an 8 (9-bit grid index, 7-bit sign index), a scale
// byte a group (low nibble for elements 0..15, high for 16..31).
struct RslIqIQ2XS {
    static constexpr int BYTES = 74;
    static constexpr bool G16 = true;
    static inline uint64_t oct(const uint8_t* blk, int ib, int l) {
        const uint32_t q = *reinterpret_cast<const uint16_t*>(blk + 2 + 8 * ib + 2 * l);
        return rsl_iq_sign8(rsl::IQ2XS_GRID_SYCL[q & 511u], rsl::KSIGN_MASK_SYCL[q >> 9]);
    }
    static inline float dl(const uint8_t* blk, int ib, int h) {
        return rsl_iq_d(blk) * 0.125f *
               static_cast<float>(2 * ((blk[66 + ib] >> (4 * h)) & 15) + 1);
    }
};
// IQ2_S: 82 bytes — f16 d, 32 low index bytes, 32 sign bytes (raw, bit j = element j),
// 8 qh bytes (two index bits an 8), 8 scale bytes (IQ2_XS's nibbles).
struct RslIqIQ2S {
    static constexpr int BYTES = 82;
    static constexpr bool G16 = true;
    static inline uint64_t oct(const uint8_t* blk, int ib, int l) {
        const uint32_t idx = blk[2 + 4 * ib + l] | (((blk[66 + ib] >> (2 * l)) & 3u) << 8);
        return rsl_iq_sign8(rsl::IQ2S_GRID_SYCL[idx], rsl_iq_spread8(blk[34 + 4 * ib + l]));
    }
    static inline float dl(const uint8_t* blk, int ib, int h) {
        return rsl_iq_d(blk) * 0.125f *
               static_cast<float>(2 * ((blk[74 + ib] >> (4 * h)) & 15) + 1);
    }
};
// IQ1_S: 50 bytes — f16 d, 32 low index bytes, a halfword a group (3 index bits an 8, the
// 3-bit scale s at bit 12, the delta's sign at 15); value d·(2s + 1)·(g ± 1/8).
struct RslIqIQ1S {
    static constexpr int BYTES = 50;
    static constexpr bool G16 = false;
    static inline uint64_t oct(const uint8_t* blk, int ib, int l) {
        const uint32_t qh = *reinterpret_cast<const uint16_t*>(blk + 34 + 2 * ib);
        const uint32_t idx = blk[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
        return rsl_iq1_oct(rsl::IQ1S_NIB_SYCL[idx], (qh & 0x8000u) != 0);
    }
    static inline float dl(const uint8_t* blk, int ib, int) {
        const uint32_t qh = *reinterpret_cast<const uint16_t*>(blk + 34 + 2 * ib);
        return rsl_iq_d(blk) * 0.125f * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
    }
};
// IQ1_M: 56 bytes — 32 low index bytes, 16 qh bytes (an 8's 3 index bits + delta sign in
// one nibble), 8 scale bytes: four halfwords of 3-bit scales a 16 under the f16 d spread
// over their top nibbles.
struct RslIqIQ1M {
    static constexpr int BYTES = 56;
    static constexpr bool G16 = true;
    static inline uint64_t oct(const uint8_t* blk, int ib, int l) {
        const uint32_t qn = blk[32 + 2 * ib + (l >> 1)] >> (4 * (l & 1));
        const uint32_t idx = blk[4 * ib + l] | ((qn & 7u) << 8);
        return rsl_iq1_oct(rsl::IQ1S_NIB_SYCL[idx], (qn & 8u) != 0);
    }
    static inline float dl(const uint8_t* blk, int ib, int h) {
        const uint32_t s01 = *reinterpret_cast<const uint32_t*>(blk + 48);
        const uint32_t s23 = *reinterpret_cast<const uint32_t*>(blk + 52);
        const uint32_t db = ((s01 >> 12) & 0xFu) | ((s01 >> 24) & 0xF0u) |
                            ((s23 >> 4) & 0xF00u) | ((s23 >> 16) & 0xF000u);
        const uint32_t sw = (((ib >> 1) < 2) ? s01 : s23) >> (16 * ((ib >> 1) & 1));
        const uint32_t sc = (sw >> (6 * (ib & 1) + 3 * h)) & 7u;
        return bits_to_f32(static_cast<uint16_t>(db)) * 0.125f * static_cast<float>(2 * sc + 1);
    }
};
template <typename X>
struct RslDeqIQ {
    static constexpr int QK = 256, BYTES = X::BYTES, LE = 16;
    static inline void deq8(const uint8_t* row, int k0, float* w) {
        const uint8_t* blk = row + (k0 >> 8) * BYTES;
        const int i = k0 & 255, ib = i >> 5, l = (i & 31) >> 3;
        const float d = X::dl(blk, ib, l >> 1);
        const uint64_t o = X::oct(blk, ib, l);
#pragma unroll
        for (int e = 0; e < 8; ++e) w[e] = d * static_cast<float>(static_cast<int8_t>(o >> (8 * e)));
    }
    static constexpr int NG = 1;
    static constexpr bool HAS_M = false;
    static inline int xi(int t, int k) { return 16 * t + k; }
    static inline void lane_q(const uint8_t* blk, int t, float* q, float* sc, float* mo) {
        const int ib = t >> 1, h = t & 1;
        const uint64_t a = X::oct(blk, ib, 2 * h);
        const uint64_t b = X::oct(blk, ib, 2 * h + 1);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            q[e] = static_cast<float>(static_cast<int8_t>(a >> (8 * e)));
            q[8 + e] = static_cast<float>(static_cast<int8_t>(b >> (8 * e)));
        }
        sc[0] = X::dl(blk, ib, h);
        mo[0] = 0.0f;
    }
};
using RslDeqIQ3XXS = RslDeqIQ<RslIqIQ3XXS>;
using RslDeqIQ2XXS = RslDeqIQ<RslIqIQ2XXS>;
using RslDeqIQ2XS = RslDeqIQ<RslIqIQ2XS>;
using RslDeqIQ2S = RslDeqIQ<RslIqIQ2S>;
using RslDeqIQ1S = RslDeqIQ<RslIqIQ1S>;
using RslDeqIQ1M = RslDeqIQ<RslIqIQ1M>;

template <typename D>
struct RslMmvqGen {
    static constexpr int QK = D::QK, BYTES = D::BYTES;
    static constexpr int LE = D::LE, NG = D::NG, GE = D::LE / D::NG;
    static constexpr int SLOTS = QK / LE;
    static_assert(SLOTS == 4 || SLOTS == 16, "a block is 4 or 16 lanes");
    // the lane's activations and, for a format with an offset, each scale group's sum
    // (shared by every row the work-group runs)
    struct X { float a[LE]; float s[NG]; };
    static inline void load_x(const float* x, int b, int t, X& v) {
        const float* xb = x + static_cast<std::size_t>(b) * QK;
#pragma unroll
        for (int k = 0; k < LE; ++k) v.a[k] = xb[D::xi(t, k)];
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            float s = 0.0f;
            if constexpr (D::HAS_M) {
#pragma unroll
                for (int k = 0; k < GE; ++k) s += v.a[g * GE + k];
            }
            v.s[g] = s;
        }
    }
    // Σ_g sc_g·Σ q·a + mo_g·Σ a: one multiply-add a weight (the code times its
    // activation), the scale and offset once a group — dequantizing first spent two
    static inline float dot(const uint8_t* blk, int t, const X& v) {
        float q[LE], sc[NG], mo[NG];
        D::lane_q(blk, t, q, sc, mo);
        float r = 0.0f;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            float p = 0.0f;
#pragma unroll
            for (int k = 0; k < GE; ++k) p += q[g * GE + k] * v.a[g * GE + k];
            r += sc[g] * p;
            if constexpr (D::HAS_M) r += mo[g] * v.s[g];
        }
        return r;
    }
};

// `accum`: out += the product (the prefill block's FFN down projection adding into the
// residual) instead of out = it.
template <typename F, int TNJ>
sycl::event rsl_gemm_tiled_submit(sycl::queue& q, const uint8_t* w, const float* x, float* out,
                                  int M, int K, int N, bool accum = false) {
    constexpr int TN = 16 * TNJ;          // tokens a work-group
    constexpr int WP = RSL_GT_M + 4;      // local-memory row pitches (padded)
    constexpr int XP = TN + 4;
    const std::size_t rstride = static_cast<std::size_t>(K / F::QK) * F::BYTES;
    const int gm = (M + RSL_GT_M - 1) / RSL_GT_M;
    const int gn = (N + TN - 1) / TN;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ws(sycl::range<1>(RSL_GT_K * WP), h);
        sycl::local_accessor<float, 1> xs(sycl::range<1>(RSL_GT_K * XP), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(gm) * gn * 256),
                              sycl::range<1>(256)),
            [=](sycl::nd_item<1> it) {
            const int g = static_cast<int>(it.get_group(0));
            const int m0 = (g / gn) * RSL_GT_M;
            const int n0 = (g % gn) * TN;
            const int lid = static_cast<int>(it.get_local_id(0));
            const int tx = lid & 15;  // 4 rows: m0 + 4·tx ..
            const int ty = lid >> 4;  // TNJ tokens: n0 + TNJ·ty ..
            // staging: work-item → (row or token sr, 8 K-columns from sp)
            const int sr = lid >> 2;
            const int sp = (lid & 3) * 8;
            const int wrow = (m0 + sr < M) ? (m0 + sr) : (M - 1);
            const uint8_t* wr = w + static_cast<std::size_t>(wrow) * rstride;
            const bool xstage = sr < TN;
            const bool xin = xstage && (n0 + sr < N);
            const float* xr = x + static_cast<std::size_t>(xin ? (n0 + sr) : 0) * K;
            float acc[4][TNJ];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < TNJ; ++j) acc[i][j] = 0.0f;
            for (int k0 = 0; k0 < K; k0 += RSL_GT_K) {
                float wv[8];
                F::deq8(wr, k0 + sp, wv);
#pragma unroll
                for (int e = 0; e < 8; ++e) ws[(sp + e) * WP + sr] = wv[e];
                if (xstage) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) xs[(sp + e) * XP + sr] = xin ? xr[k0 + sp + e] : 0.0f;
                }
                sycl::group_barrier(it.get_group());
#pragma unroll 8
                for (int kk = 0; kk < RSL_GT_K; ++kk) {
                    float a[4], b[TNJ];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = ws[kk * WP + 4 * tx + i];
#pragma unroll
                    for (int j = 0; j < TNJ; ++j) b[j] = xs[kk * XP + TNJ * ty + j];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < TNJ; ++j) acc[i][j] += a[i] * b[j];
                }
                sycl::group_barrier(it.get_group());
            }
#pragma unroll
            for (int j = 0; j < TNJ; ++j) {
                const int n = n0 + TNJ * ty + j;
                if (n >= N) continue;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int m = m0 + 4 * tx + i;
                    if (m < M) {
                        float& o = out[static_cast<std::size_t>(n) * M + m];
                        if (accum)
                            o += acc[i][j];
                        else
                            o = acc[i][j];
                    }
                }
            }
        });
    });
}

// Run the tiled GEMM (waits). Shapes it cannot take throw — the FFI wrapper logs and
// counts the error and the Rust caller falls back to the CPU for that call.
template <typename F>
void rsl_gemm_tiled(sycl::queue& q, const void* w, const float* x, float* out, int M, int K,
                    int N) {
    if (w == nullptr || x == nullptr || out == nullptr || M <= 0 || K <= 0 || N <= 0
        || (K % F::QK) != 0 || (K % RSL_GT_K) != 0)
        throw std::runtime_error("tiled gemm: bad shape or null pointer");
    const std::uintptr_t amask = (F::BYTES % 4 == 0) ? 3 : 1;
    if ((reinterpret_cast<std::uintptr_t>(w) & amask) != 0)
        throw std::runtime_error("tiled gemm: weight base misaligned");
    const uint8_t* wb = static_cast<const uint8_t*>(w);
    sycl::event ev;
    if (N <= 16)
        ev = rsl_gemm_tiled_submit<F, 1>(q, wb, x, out, M, K, N);
    else if (N <= 32)
        ev = rsl_gemm_tiled_submit<F, 2>(q, wb, x, out, M, K, N);
    else
        ev = rsl_gemm_tiled_submit<F, 4>(q, wb, x, out, M, K, N);
    ev.wait();
}

template <std::size_t LWS_T>
inline void matvec_q8_0_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K,
    // Feature 1a: see `matvec_q4_k_packed_f32_usm_impl` — `false` drops the
    // trailing `.wait()` so the op chains on the shared in-order queue.
    bool wait_after = true) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqQ80>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, wait_after);
}

extern "C" {

void rsl_matvec_q8_0_packed_f32_usm(rsl_stream* s,
                                    const void* w_bytes_usm,
                                    const float* x_usm,
                                    float* out_usm,
                                    int M, int K,
                                    int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q8_0_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q8_0_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_q8_0_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_q8_0_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_q8_0_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_q8_0_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_q8_0_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

// H4: Q8_0 gate+up FUSED matvec. Shares x_usm loads across both
// matvecs; one kernel launch instead of two.
}  // extern "C" — close so we can declare a template
template <std::size_t LWS_T>
inline void matvec_q8_0_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqQ80>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M,
                      K, true);
}
extern "C" {

void rsl_matvec_q8_0_gate_up_fused_usm(rsl_stream* s,
                                       const void* gate_w_bytes_usm,
                                       const void* up_w_bytes_usm,
                                       const float* x_usm,
                                       float* gate_out_usm,
                                       float* up_out_usm,
                                       int M, int K,
                                       int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q8_0_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q8_0_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_q8_0_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_q8_0_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_q8_0_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_q8_0_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_q8_0_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

// USM-resident Q4_K_M packed matvec — templated on local
// work-group size (LWS). The autotuner (phase 5) sweeps the
// candidate set {16, 32, 64, 128, 256} per (device, problem
// shape) and caches the winner; engine call sites pass the cached
// LWS via the `lws` parameter on the FFI entry point. Passing
// `lws == 0` selects the hand-picked default of 64 (Intel iGPU
// Gen12LP sweet spot, matches the typical sub-group size × 8).
//
// One template instantiation per candidate LWS lives in the
// compiled SPIR-V binary. The dispatcher below switches on the
// runtime value. Adding a candidate = add a `case` here.
//
// Every instantiation now runs the same sub-group kernel
// (`RslMmvqQ4K` above — the CUDA MMVQ layout; the one-work-item-per-
// row kernel this replaced is gone), so LWS no longer changes the
// launch and the outputs are bit-identical across it (gated by the
// `matvec_q4_k_packed_f32_usm_lws_parity` test).
// Close the outer extern "C" block (opened at the top of the SYCL
// implementation section) so we can define a C++ template here.
// Templates can't live inside extern "C" — the language forbids
// template declarations with C linkage. We reopen extern "C" right
// before the dispatcher's `extern "C"` definition so its linkage
// continues to match the header's prior declaration.
}  // extern "C" — temporary close for the template

// File-scope (not in anonymous namespace) so the extern "C"
// dispatcher below can see this template after it's been declared.
// `static inline` would give internal linkage but template
// instantiations need to share linkage across the dispatcher's
// switch arms — leaving them as a non-static `inline` template is
// the conventional choice. The template's body still expands once
// per LWS variant via the explicit instantiations in the dispatcher.
template <std::size_t LWS_T>
inline void matvec_q4_k_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K,
    // Feature 1a (device-resident decode block): `false` enqueues the matvec
    // on the shared in-order queue WITHOUT the trailing `.wait()`, so the whole
    // per-layer attention chain submits as one FIFO that the orchestrator syncs
    // ONCE at the end. Defaults to `true` so every existing single-op caller
    // (the `rsl_matvec_q4_k_packed_f32_usm` switch arms) keeps its wait.
    bool wait_after = true) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqQ4K>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, wait_after);
}

// Reopen extern "C" so the dispatcher's linkage matches the
// `extern "C"` declaration in the header. The closing brace of
// this re-opened block matches the original outer-block close at
// the end of the SYCL implementation section.
extern "C" {

void rsl_matvec_q4_k_packed_f32_usm(rsl_stream* s,
                                    const void* w_bytes_usm,
                                    const float* x_usm,
                                    float* out_usm,
                                    int M, int K,
                                    int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q4_k_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    // lws == 0 → use the hand-picked default (RSL_LWS). The autotuner
    // overrides this on each call with the per-(device, problem-shape)
    // winner from the cache. Unknown values fall back to the default
    // rather than triggering a kernel launch failure.
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:
            matvec_q4_k_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K);
            break;
        case 32:
            matvec_q4_k_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K);
            break;
        case 64:
            matvec_q4_k_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K);
            break;
        case 128:
            matvec_q4_k_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K);
            break;
        case 256:
            matvec_q4_k_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K);
            break;
        default:
            matvec_q4_k_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K);
            break;
    }
})

// H4: Q4_K gate+up FUSED matvec — the sub-group kernel with R rows
// of gate and the same R rows of up a work-group: each activation a
// lane loads serves both matrices, one launch instead of two.
//
// Both `gate_w_bytes_usm` and `up_w_bytes_usm` must point to Q4_K-
// formatted USM buffers (M × blocks_per_row × 144 bytes each); gate
// and up MUST share the same M and K. Outputs are `gate_out_usm`
// and `up_out_usm`, both `M` f32 elements in USM.
}  // extern "C" — close so we can declare a template
template <std::size_t LWS_T>
inline void matvec_q4_k_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqQ4K>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M,
                      K, true);
}
extern "C" {

void rsl_matvec_q4_k_gate_up_fused_usm(rsl_stream* s,
                                       const void* gate_w_bytes_usm,
                                       const void* up_w_bytes_usm,
                                       const float* x_usm,
                                       float* gate_out_usm,
                                       float* up_out_usm,
                                       int M, int K,
                                       int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q4_k_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q4_k_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_q4_k_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_q4_k_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_q4_k_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_q4_k_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_q4_k_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

// USM-resident Q5_K_M packed matvec. Same super-block-of-256
// layout as Q4_K_M plus a 32-byte `qh` section holding the 5th bit
// per weight. Runs the sub-group kernel (`RslMmvqGen<RslLaneQ5K>`).
}  // extern "C" — temporary close for the Q5_K template

template <std::size_t LWS_T>
inline void matvec_q5_k_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslLaneQ5K>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

extern "C" {

void rsl_matvec_q5_k_packed_f32_usm(rsl_stream* s,
                                    const void* w_bytes_usm,
                                    const float* x_usm,
                                    float* out_usm,
                                    int M, int K,
                                    int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q5_k_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q5_k_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_q5_k_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_q5_k_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_q5_k_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_q5_k_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_q5_k_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

}  // extern "C" — close for the Q5_K gate+up fused template

// H4: Q5_K gate + up fused matvec — the sub-group kernel, 2·R rows a
// work-group (R of gate, the same R of up), one launch.
template <std::size_t LWS_T>
inline void matvec_q5_k_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslLaneQ5K>>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K, true);
}
extern "C" {

void rsl_matvec_q5_k_gate_up_fused_usm(rsl_stream* s,
                                       const void* gate_w_bytes_usm,
                                       const void* up_w_bytes_usm,
                                       const float* x_usm,
                                       float* gate_out_usm,
                                       float* up_out_usm,
                                       int M, int K,
                                       int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q5_k_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q5_k_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_q5_k_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_q5_k_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_q5_k_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_q5_k_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_q5_k_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

// USM-resident Q6_K packed matvec. Same super-block-of-256 layout
// shape as Q4_K_M and Q5_K_M but with a different scales+bits
// encoding: 128 bytes of low-4-bit nibbles + 64 bytes of high-2-bit
// pairs + 16 bytes of i8 per-sub-block scales + 2 bytes of f16
// super-block scale (210 bytes total).
//
// Each 6-bit weight is reconstructed as
//   `((ql_nibble | (qh_bits << 4)) - 32)`  (signed [-32, 31]).
// The 8 sub-block scales sit in `scales[]` indexed by `is = l/16 +
// n*8`. Runs the sub-group kernel (`RslMmvqQ6K` above).
}  // extern "C" — temporary close for the Q6_K template

template <std::size_t LWS_T>
inline void matvec_q6_k_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqQ6K>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

extern "C" {

void rsl_matvec_q6_k_packed_f32_usm(rsl_stream* s,
                                    const void* w_bytes_usm,
                                    const float* x_usm,
                                    float* out_usm,
                                    int M, int K,
                                    int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q6_k_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q6_k_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_q6_k_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_q6_k_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_q6_k_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_q6_k_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_q6_k_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

}  // extern "C" — close for the Q6_K gate+up fused template

// H4: Q6_K gate + up fused matvec — see q4_k_gate_up_fused for the
// fusion pattern (the same sub-group kernel, 2·R rows a work-group).
template <std::size_t LWS_T>
inline void matvec_q6_k_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqQ6K>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M,
                      K, true);
}
extern "C" {

void rsl_matvec_q6_k_gate_up_fused_usm(rsl_stream* s,
                                       const void* gate_w_bytes_usm,
                                       const void* up_w_bytes_usm,
                                       const float* x_usm,
                                       float* gate_out_usm,
                                       float* up_out_usm,
                                       int M, int K,
                                       int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q6_k_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q6_k_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_q6_k_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_q6_k_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_q6_k_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_q6_k_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_q6_k_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

// F4: USM-resident IQ4_NL packed matvec. 18 bytes per 32-weight
// block:
//   { d: f16, qs: [u8; 16] }
// Each `qs` byte's low/high nibbles index `KVALUES_IQ4XS` (16-entry
// signed codebook biased toward zero). Per-block dequant:
//   weight[j]      = d * KVALUES[qs[j] & 0x0F]
//   weight[j+16]   = d * KVALUES[qs[j] >> 4]
//
// Runs the sub-group kernel (`RslMmvqGen<RslDeqIQ4NL>`), graded against
// the CPU reference `kernels-cpu::matvec_iq4_nl_w_f32_a_scalar`.
}  // extern "C" — temporary close for the IQ4_NL template

template <std::size_t LWS_T>
inline void matvec_iq4_nl_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ4NL>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

extern "C" {

void rsl_matvec_iq4_nl_packed_f32_usm(rsl_stream* s,
                                      const void* w_bytes_usm,
                                      const float* x_usm,
                                      float* out_usm,
                                      int M, int K,
                                      int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq4_nl_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq4_nl_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_iq4_nl_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_iq4_nl_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_iq4_nl_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_iq4_nl_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_iq4_nl_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

}  // extern "C" — close for the IQ4_NL gate+up fused template

// H4: IQ4_NL gate + up fused matvec — see q4_k_gate_up_fused for the
// fusion pattern (the same sub-group kernel, 2·R rows a work-group).
template <std::size_t LWS_T>
inline void matvec_iq4_nl_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ4NL>>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K, true);
}
extern "C" {

void rsl_matvec_iq4_nl_gate_up_fused_usm(rsl_stream* s,
                                         const void* gate_w_bytes_usm,
                                         const void* up_w_bytes_usm,
                                         const float* x_usm,
                                         float* gate_out_usm,
                                         float* up_out_usm,
                                         int M, int K,
                                         int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq4_nl_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq4_nl_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_iq4_nl_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_iq4_nl_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_iq4_nl_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_iq4_nl_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_iq4_nl_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

// F4: USM-resident IQ4_XS packed matvec. 136 bytes per 256-weight
// super-block:
//   bytes [0..2)    d:         f16 super-block scale
//   bytes [2..4)    scales_h:  u16 — high 2 bits per sub-block scale
//                              (8 sub-blocks; 2 bits each)
//   bytes [4..8)    scales_l:  [u8; 4] — low 4 bits per sub-block
//                              scale (2 nibbles per byte, 8 total)
//   bytes [8..136)  qs:        128 bytes of 4-bit nibbles
//
// Per sub-block (32 weights):
//   ls = ((lo_nibble | (hi_bits << 4)) as i8 - 32) as f32
//   sub_d = d * ls
//   for j in 0..16:
//       q = qs[ib*16 + j]
//       acc += sub_d * KVALUES[q & 0xF] * x[ib*32 + j]
//       acc += sub_d * KVALUES[q >> 4]  * x[ib*32 + 16 + j]
//
// Runs the sub-group kernel (`RslMmvqGen<RslDeqIQ4XS>`).
}  // extern "C" — temporary close for the IQ4_XS template

template <std::size_t LWS_T>
inline void matvec_iq4_xs_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ4XS>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

extern "C" {

void rsl_matvec_iq4_xs_packed_f32_usm(rsl_stream* s,
                                      const void* w_bytes_usm,
                                      const float* x_usm,
                                      float* out_usm,
                                      int M, int K,
                                      int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq4_xs_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq4_xs_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_iq4_xs_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_iq4_xs_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_iq4_xs_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_iq4_xs_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_iq4_xs_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

}  // extern "C" — close for the IQ4_XS gate+up fused template

// H4: IQ4_XS gate + up fused matvec — see q4_k_gate_up_fused for the
// fusion pattern (the same sub-group kernel, 2·R rows a work-group).
template <std::size_t LWS_T>
inline void matvec_iq4_xs_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ4XS>>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K, true);
}
extern "C" {

void rsl_matvec_iq4_xs_gate_up_fused_usm(rsl_stream* s,
                                         const void* gate_w_bytes_usm,
                                         const void* up_w_bytes_usm,
                                         const float* x_usm,
                                         float* gate_out_usm,
                                         float* up_out_usm,
                                         int M, int K,
                                         int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq4_xs_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq4_xs_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_iq4_xs_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_iq4_xs_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_iq4_xs_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_iq4_xs_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_iq4_xs_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

// F4 follow-up: batched IQ4_NL / IQ4_XS matvecs for the prefill path.
// Mirrors the existing per-row kernels (same block layout + arithmetic)
// but adds an outer N dimension so prefill multi-token batches don't
// fall back to CPU. Two new entries: `rsl_matvec_iq4_nl_packed_f32_batched_usm`
// and `rsl_matvec_iq4_xs_packed_f32_batched_usm`.
//
// Both run the tiled GEMM (`rsl_gemm_tiled<RslDeqIQ4NL / RslDeqIQ4XS>`).

}  // extern "C" — temporary close for the IQ4 batched template

template <std::size_t LWS_T>
inline void matvec_iq4_nl_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqIQ4NL>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

template <std::size_t LWS_T>
inline void matvec_iq4_xs_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqIQ4XS>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

extern "C" {

void rsl_matvec_iq4_nl_packed_f32_batched_usm(rsl_stream* s,
                                              const void* w_bytes_usm,
                                              const float* x_usm,
                                              float* out_usm,
                                              int M, int K, int N,
                                              int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq4_nl_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq4_nl_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_iq4_nl_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_iq4_nl_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_iq4_nl_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_iq4_nl_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_iq4_nl_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

void rsl_matvec_iq4_xs_packed_f32_batched_usm(rsl_stream* s,
                                              const void* w_bytes_usm,
                                              const float* x_usm,
                                              float* out_usm,
                                              int M, int K, int N,
                                              int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq4_xs_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq4_xs_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_iq4_xs_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_iq4_xs_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_iq4_xs_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_iq4_xs_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_iq4_xs_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

// F4 inference: IQ1_S packed matvec. 50 bytes per 256-weight super-
// block: f16 d (2) + qs (32 — low 8 bits of grid index per chunk) +
// qh (16 — 8 × u16: high 3 bits of grid idx for 4 chunks + 3-bit
// sub-block scale + delta-sign bit). Mirrors CPU
// `matvec_iq1_s_w_f32_a_scalar`. Per-cell dequant:
//   d_super = f16(d) → f32
//   for each ib32 (8 sub-blocks of 32 weights):
//     qh = u16 at qh_bytes[ib32*2..ib32*2+2]
//     dl = d_super * (2 * ((qh >> 12) & 7) + 1)
//     delta = (qh & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA   (grid already -1/0/+1)
//     for each chunk l (4 per sub-block):
//       grid_idx = qs[ib32*4 + l] | (((qh >> (3*l)) & 7) << 8)
//       grid_bytes = IQ1S_GRID_SYCL[grid_idx]
//       for j in 0..8: acc += dl * (i8(grid_bytes[j]) + delta) * x[…]
//
// Same single-row dispatch shape as the Q4_K/Q5_K/Q6_K kernels.

}  // extern "C" — temporary close for the IQ1_S template

// The sub-group kernel (`RslMmvqGen<RslDeqIQ1S>`).
template <std::size_t LWS_T>
inline void matvec_iq1_s_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ1S>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

extern "C" {

void rsl_matvec_iq1_s_packed_f32_usm(rsl_stream* s,
                                     const void* w_bytes_usm,
                                     const float* x_usm,
                                     float* out_usm,
                                     int M, int K,
                                     int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq1_s_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq1_s_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_iq1_s_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_iq1_s_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_iq1_s_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_iq1_s_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_iq1_s_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

}  // extern "C" — close for the IQ1_S gate+up fused template

// H4: IQ1_S gate + up fused matvec — see q4_k_gate_up_fused for the
// fusion pattern. Per-block dequant arithmetic mirrors
// matvec_iq1_s_packed_f32_usm_impl exactly; the IQ1S_GRID lookup is
// shared between gate and up since each weight indexes independently.
template <std::size_t LWS_T>
inline void matvec_iq1_s_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ1S>>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm,
                                  up_out_usm, M, K, true);
}
extern "C" {

void rsl_matvec_iq1_s_gate_up_fused_usm(rsl_stream* s,
                                        const void* gate_w_bytes_usm,
                                        const void* up_w_bytes_usm,
                                        const float* x_usm,
                                        float* gate_out_usm,
                                        float* up_out_usm,
                                        int M, int K,
                                        int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq1_s_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq1_s_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_iq1_s_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_iq1_s_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_iq1_s_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_iq1_s_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_iq1_s_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

}  // extern "C" — close before the IQ1_S batched template

// Batched IQ1_S packed-USM matvec. Same per-block arithmetic as the
// single-row kernel above; the difference is iterating over N input
// activations (`x_usm` is `[N × K]`) and writing to `out_usm[n*M+m]`.
// Replaces the CPU-rayon fallback in `try_matvec_tensor_batched_usm_f32`
// for IQ1_S, closing the GPU-decode/CPU-prefill asymmetry.
// The tiled GEMM (`rsl_gemm_tiled<RslDeqIQ1S>`).
template <std::size_t LWS_T>
inline void matvec_iq1_s_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqIQ1S>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

extern "C" {

void rsl_matvec_iq1_s_packed_f32_batched_usm(rsl_stream* s,
                                              const void* w_bytes_usm,
                                              const float* x_usm,
                                              float* out_usm,
                                              int M, int K, int N,
                                              int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq1_s_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq1_s_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_iq1_s_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_iq1_s_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_iq1_s_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_iq1_s_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_iq1_s_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

}  // extern "C" — temporary close for the IQ2_XXS template

// =====================================================================
// IQ2_XXS packed-USM single-row matvec.
// =====================================================================
//
// Block layout (66 bytes per 256-weight super-block, per the GGML
// IQ2_XXS spec):
//   { d: f16, qs: [u8; 64] }
// where `qs` is split into 8 sub-blocks of 8 bytes each. Each
// sub-block packs two little-endian u32 words:
//   aux0 : 4 × 8-bit grid indices into `IQ2XXS_GRID` (one byte per chunk)
//   aux1 : 4 × 7-bit sign-table indices in the low 28 bits +
//          a 4-bit sub-block scale shift in the top 4 bits
// Sub-block scale: `db = d * (0.5 + (aux1 >> 28)) * 0.25`.
// Per 8-weight chunk: `grid_bytes = IQ2XXS_GRID[idx]` (8 packed u8
// codebook entries), `signs = KSIGNS_IQ2XS[(aux1 >> 7l) & 127]`,
// then `acc += db * grid_bytes[j] * (signs & KMASK[j] ? -1 : 1) * x[…]`.
//
// One thread per output row — matches the IQ1_S kernel topology.

// The sub-group kernel (`RslMmvqGen<RslDeqIQ2XXS>`).
template <std::size_t LWS_T>
inline void matvec_iq2_xxs_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ2XXS>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

extern "C" {

void rsl_matvec_iq2_xxs_packed_f32_usm(rsl_stream* s,
                                       const void* w_bytes_usm,
                                       const float* x_usm,
                                       float* out_usm,
                                       int M, int K,
                                       int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq2_xxs_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq2_xxs_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_iq2_xxs_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_iq2_xxs_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_iq2_xxs_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_iq2_xxs_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_iq2_xxs_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

}  // extern "C" — close before IQ2_XXS gate+up fused template

// H4: IQ2_XXS gate + up fused matvec — see q4_k_gate_up_fused for the
// fusion pattern. Per-block dequant arithmetic mirrors
// matvec_iq2_xxs_packed_f32_usm_impl exactly.
template <std::size_t LWS_T>
inline void matvec_iq2_xxs_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ2XXS>>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm,
                                  up_out_usm, M, K, true);
}
extern "C" {

void rsl_matvec_iq2_xxs_gate_up_fused_usm(rsl_stream* s,
                                          const void* gate_w_bytes_usm,
                                          const void* up_w_bytes_usm,
                                          const float* x_usm,
                                          float* gate_out_usm,
                                          float* up_out_usm,
                                          int M, int K,
                                          int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq2_xxs_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq2_xxs_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_iq2_xxs_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_iq2_xxs_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_iq2_xxs_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_iq2_xxs_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_iq2_xxs_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

}  // extern "C" — close before the IQ2_XXS batched template

// Batched IQ2_XXS packed-USM matvec. See `matvec_iq2_xxs_packed_f32_usm_impl`
// for the per-block math; this variant iterates over N input rows.
// The tiled GEMM (`rsl_gemm_tiled<RslDeqIQ2XXS>`).
template <std::size_t LWS_T>
inline void matvec_iq2_xxs_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqIQ2XXS>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

extern "C" {

void rsl_matvec_iq2_xxs_packed_f32_batched_usm(rsl_stream* s,
                                                const void* w_bytes_usm,
                                                const float* x_usm,
                                                float* out_usm,
                                                int M, int K, int N,
                                                int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq2_xxs_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq2_xxs_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_iq2_xxs_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_iq2_xxs_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_iq2_xxs_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_iq2_xxs_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_iq2_xxs_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

}  // extern "C" — temporary close for the IQ1_M template

// =====================================================================
// IQ1_M packed-USM single-row matvec.
// =====================================================================
//
// Block layout (56 bytes per 256-weight super-block, per the GGML
// IQ1_M spec):
//   { qs: [u8; 32], qh: [u8; 16], scales: [u8; 8] }
// The 8-byte `scales` is read as 4 × u16 little-endian words. The
// f16 super-block scale `d` is reassembled from nibbles spread
// across all four scale words:
//   d_bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0)
//          | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000)
// Each super-block has 8 sub-blocks of 32 weights. Each sub-block
// has two per-half scales (`dl1`, `dl2`) extracted as 3-bit fields
// from `sc[ib/2]` at offsets `6*(ib%2)` and `6*(ib%2)+3`. Each of
// the 4 lanes in a sub-block (8 weights each) uses dl1 for lanes
// 0-1 and dl2 for lanes 2-3; the delta sign flips per lane on
// `qh[ib*2]` / `qh[ib*2+1]` bits 0x08 and 0x80. Grid index is an
// 11-bit value: low 8 bits from `qs[ib*4 + l]`, high 3 bits from
// `qh` nibbles. Reuses the IQ1S 2048-entry codebook.
//
// One thread per output row — matches the IQ1_S kernel topology.

// The sub-group kernel (`RslMmvqGen<RslDeqIQ1M>`).
template <std::size_t LWS_T>
inline void matvec_iq1_m_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ1M>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

extern "C" {

void rsl_matvec_iq1_m_packed_f32_usm(rsl_stream* s,
                                     const void* w_bytes_usm,
                                     const float* x_usm,
                                     float* out_usm,
                                     int M, int K,
                                     int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq1_m_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq1_m_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_iq1_m_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_iq1_m_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_iq1_m_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_iq1_m_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_iq1_m_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

}  // extern "C" — close before IQ1_M gate+up fused template

// H4: IQ1_M gate + up fused matvec — mirrors matvec_iq1_m_packed_f32_usm_impl
// with paired gate/up accumulators sharing x loads.
template <std::size_t LWS_T>
inline void matvec_iq1_m_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ1M>>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm,
                                  up_out_usm, M, K, true);
}
extern "C" {

void rsl_matvec_iq1_m_gate_up_fused_usm(rsl_stream* s,
                                        const void* gate_w_bytes_usm,
                                        const void* up_w_bytes_usm,
                                        const float* x_usm,
                                        float* gate_out_usm,
                                        float* up_out_usm,
                                        int M, int K,
                                        int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq1_m_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq1_m_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_iq1_m_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_iq1_m_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_iq1_m_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_iq1_m_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_iq1_m_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

}  // extern "C" — close before the IQ1_M batched template

// Batched IQ1_M packed-USM matvec. Same per-block math as the single-row
// kernel above; iterates over N input rows.
// The tiled GEMM (`rsl_gemm_tiled<RslDeqIQ1M>`).
template <std::size_t LWS_T>
inline void matvec_iq1_m_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqIQ1M>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

extern "C" {

void rsl_matvec_iq1_m_packed_f32_batched_usm(rsl_stream* s,
                                              const void* w_bytes_usm,
                                              const float* x_usm,
                                              float* out_usm,
                                              int M, int K, int N,
                                              int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq1_m_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq1_m_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_iq1_m_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_iq1_m_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_iq1_m_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_iq1_m_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_iq1_m_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

}  // extern "C" — temporary close for the IQ2_XS template

// =====================================================================
// IQ2_XS packed-USM single-row matvec.
// =====================================================================
//
// Block layout (74 bytes per 256-weight super-block, per the GGML
// IQ2_XS spec):
//   { d: f16, qs: [u16; 32], scales: [u8; 8] }
// `qs` is stored as 64 bytes interpreted as 32 little-endian u16
// words. Each sub-block (ib32 in 0..8) has 4 such u16 words; for
// each word, the low 9 bits are the grid index into the 512-entry
// IQ2XS codebook and the high 7 bits are the sign-table index
// into KSIGNS_IQ2XS. Each scale byte packs two 4-bit sub-block
// scales: `db_lo` for chunks 0-1, `db_hi` for chunks 2-3.
//
// One thread per output row — matches the IQ1_S/IQ2_XXS topology.

// The sub-group kernel (`RslMmvqGen<RslDeqIQ2XS>`).
template <std::size_t LWS_T>
inline void matvec_iq2_xs_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ2XS>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

extern "C" {

void rsl_matvec_iq2_xs_packed_f32_usm(rsl_stream* s,
                                      const void* w_bytes_usm,
                                      const float* x_usm,
                                      float* out_usm,
                                      int M, int K,
                                      int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq2_xs_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq2_xs_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_iq2_xs_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_iq2_xs_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_iq2_xs_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_iq2_xs_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_iq2_xs_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

}  // extern "C" — close before IQ2_XS gate+up fused template

// H4: IQ2_XS gate + up fused matvec — mirrors matvec_iq2_xs_packed_f32_usm_impl
// with paired accumulators.
template <std::size_t LWS_T>
inline void matvec_iq2_xs_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ2XS>>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm,
                                  up_out_usm, M, K, true);
}
extern "C" {

void rsl_matvec_iq2_xs_gate_up_fused_usm(rsl_stream* s,
                                         const void* gate_w_bytes_usm,
                                         const void* up_w_bytes_usm,
                                         const float* x_usm,
                                         float* gate_out_usm,
                                         float* up_out_usm,
                                         int M, int K,
                                         int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq2_xs_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq2_xs_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_iq2_xs_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_iq2_xs_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_iq2_xs_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_iq2_xs_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_iq2_xs_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

}  // extern "C" — close before the IQ2_XS batched template

// Batched IQ2_XS packed-USM matvec. Iterates over N input rows.
// The tiled GEMM (`rsl_gemm_tiled<RslDeqIQ2XS>`).
template <std::size_t LWS_T>
inline void matvec_iq2_xs_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqIQ2XS>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

extern "C" {

void rsl_matvec_iq2_xs_packed_f32_batched_usm(rsl_stream* s,
                                               const void* w_bytes_usm,
                                               const float* x_usm,
                                               float* out_usm,
                                               int M, int K, int N,
                                               int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq2_xs_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq2_xs_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_iq2_xs_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_iq2_xs_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_iq2_xs_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_iq2_xs_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_iq2_xs_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

}  // extern "C" — temporary close for the IQ2_S template

// =====================================================================
// IQ2_S packed-USM single-row matvec.
// =====================================================================
//
// Block layout (82 bytes per 256-weight super-block, per the GGML
// IQ2_S spec):
//   { d: f16, qs_lo: [u8; 32], signs: [u8; 32], qh: [u8; 8], scales: [u8; 8] }
// Unlike IQ2_XS, the sign mask is stored *directly* (one byte per
// 8-weight chunk) instead of going through a KSIGNS lookup. Grid
// index is 10 bits: low 8 from `qs_lo`, high 2 packed in `qh`
// (4 chunks per qh byte, each chunk's 2 bits live at offset
// `8 - 2*l` to be shifted into bits 8-9). Codebook is 1024 entries.
// Sub-block scales are 4-bit nibbles per ib32, same db_lo/db_hi
// shape as IQ2_XS.
//
// One thread per output row.

// The sub-group kernel (`RslMmvqGen<RslDeqIQ2S>`).
template <std::size_t LWS_T>
inline void matvec_iq2_s_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ2S>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

extern "C" {

void rsl_matvec_iq2_s_packed_f32_usm(rsl_stream* s,
                                     const void* w_bytes_usm,
                                     const float* x_usm,
                                     float* out_usm,
                                     int M, int K,
                                     int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq2_s_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq2_s_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_iq2_s_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_iq2_s_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_iq2_s_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_iq2_s_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_iq2_s_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

}  // extern "C" — close before IQ2_S gate+up fused template

// H4: IQ2_S gate + up fused matvec — mirrors matvec_iq2_s_packed_f32_usm_impl
// with paired accumulators.
template <std::size_t LWS_T>
inline void matvec_iq2_s_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ2S>>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm,
                                  up_out_usm, M, K, true);
}
extern "C" {

void rsl_matvec_iq2_s_gate_up_fused_usm(rsl_stream* s,
                                        const void* gate_w_bytes_usm,
                                        const void* up_w_bytes_usm,
                                        const float* x_usm,
                                        float* gate_out_usm,
                                        float* up_out_usm,
                                        int M, int K,
                                        int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq2_s_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq2_s_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_iq2_s_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_iq2_s_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_iq2_s_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_iq2_s_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_iq2_s_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

}  // extern "C" — close before the IQ2_S batched template

// Batched IQ2_S packed-USM matvec. Iterates over N input rows.
// The tiled GEMM (`rsl_gemm_tiled<RslDeqIQ2S>`).
template <std::size_t LWS_T>
inline void matvec_iq2_s_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqIQ2S>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

extern "C" {

void rsl_matvec_iq2_s_packed_f32_batched_usm(rsl_stream* s,
                                              const void* w_bytes_usm,
                                              const float* x_usm,
                                              float* out_usm,
                                              int M, int K, int N,
                                              int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq2_s_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq2_s_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_iq2_s_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_iq2_s_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_iq2_s_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_iq2_s_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_iq2_s_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

}  // extern "C" — temporary close for the IQ3_XXS template

// =====================================================================
// IQ3_XXS packed-USM single-row matvec.
// =====================================================================
//
// Block layout (98 bytes per 256-weight super-block, per the GGML
// IQ3_XXS spec):
//   { d: f16, qs_grid: [u8; 64], qs_sas: [u32; 8] }
// `qs_grid` provides 64 × u8 indices into the 256-entry IQ3XXS
// codebook (each codebook entry is `u32` = 4 packed u8 grid
// coordinates). `qs_sas` packs the per-sub-block scale (4-bit,
// top nibble) + four 7-bit sign-table indices (low 28 bits).
//
// Sub-block scale: `db = d * (0.5 + (aux32 >> 28)) * 0.5`. Each
// 8-weight chunk uses two grid lookups — one for the low 4
// weights and one for the high 4 — with signs from the same
// KSIGNS lookup split into low/high nibbles via KMASK[0..4] vs
// KMASK[4..8].
//
// One thread per output row.

// The sub-group kernel (`RslMmvqGen<RslDeqIQ3XXS>`).
template <std::size_t LWS_T>
inline void matvec_iq3_xxs_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ3XXS>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

extern "C" {

void rsl_matvec_iq3_xxs_packed_f32_usm(rsl_stream* s,
                                       const void* w_bytes_usm,
                                       const float* x_usm,
                                       float* out_usm,
                                       int M, int K,
                                       int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq3_xxs_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq3_xxs_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_iq3_xxs_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_iq3_xxs_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_iq3_xxs_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_iq3_xxs_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_iq3_xxs_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

}  // extern "C" — close before IQ3_XXS gate+up fused template

// H4: IQ3_XXS gate + up fused matvec — mirrors matvec_iq3_xxs_packed_f32_usm_impl
// with paired accumulators.
template <std::size_t LWS_T>
inline void matvec_iq3_xxs_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ3XXS>>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm,
                                  up_out_usm, M, K, true);
}
extern "C" {

void rsl_matvec_iq3_xxs_gate_up_fused_usm(rsl_stream* s,
                                          const void* gate_w_bytes_usm,
                                          const void* up_w_bytes_usm,
                                          const float* x_usm,
                                          float* gate_out_usm,
                                          float* up_out_usm,
                                          int M, int K,
                                          int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq3_xxs_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq3_xxs_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_iq3_xxs_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_iq3_xxs_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_iq3_xxs_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_iq3_xxs_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_iq3_xxs_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

}  // extern "C" — close before the IQ3_XXS batched template

// Batched IQ3_XXS packed-USM matvec. Iterates over N input rows.
// The tiled GEMM (`rsl_gemm_tiled<RslDeqIQ3XXS>`).
template <std::size_t LWS_T>
inline void matvec_iq3_xxs_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqIQ3XXS>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

extern "C" {

void rsl_matvec_iq3_xxs_packed_f32_batched_usm(rsl_stream* s,
                                                const void* w_bytes_usm,
                                                const float* x_usm,
                                                float* out_usm,
                                                int M, int K, int N,
                                                int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq3_xxs_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq3_xxs_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_iq3_xxs_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_iq3_xxs_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_iq3_xxs_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_iq3_xxs_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_iq3_xxs_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

}  // extern "C" — temporary close for the IQ3_S template

// =====================================================================
// IQ3_S packed-USM single-row matvec.
// =====================================================================
//
// Block layout (110 bytes per 256-weight super-block, per the GGML
// IQ3_S spec):
//   { d: f16, qs: [u8; 64], qh: [u8; 8], signs: [u8; 32], scales: [u8; 4] }
// 9-bit grid index per chunk: low 8 from `qs`, high 1 packed in
// `qh` (one chunk per bit, alternating odd/even via the `<< (8 - 2l)`
// / `<< (7 - 2l)` mask trick). Codebook is 512 × u32 (4 packed u8
// grid coords each). Signs stored inline (32 bytes for 32 chunks).
// Scales are 4 bytes total — 8 sub-block scales packed two-per-byte
// as 4-bit nibbles. Sub-block scale: `db = d * (1 + 2 * nibble)`.
//
// Sub-blocks pair-up: pair p ∈ [0,4) covers ib32 = 2p (using nibble
// low) and ib32 = 2p+1 (using nibble high). Each ib32 walks 8 qs
// bytes (4 chunks × 2 grids) + 4 sign bytes. Each 8-weight chunk
// does two grid lookups for low-4 and high-4 weights, with signs
// split via KMASK[0..4] / KMASK[4..8].
//
// Runs the sub-group kernel (`RslMmvqGen<RslDeqIQ3S>`); the per-row kernel it replaced
// read a row's bytes strided across the lanes.

template <std::size_t LWS_T>
inline void matvec_iq3_s_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ3S>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

extern "C" {

void rsl_matvec_iq3_s_packed_f32_usm(rsl_stream* s,
                                     const void* w_bytes_usm,
                                     const float* x_usm,
                                     float* out_usm,
                                     int M, int K,
                                     int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq3_s_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq3_s_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_iq3_s_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_iq3_s_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_iq3_s_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_iq3_s_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_iq3_s_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

}  // extern "C" — close before IQ3_S gate+up fused template

// H4: IQ3_S gate + up fused matvec — mirrors matvec_iq3_s_packed_f32_usm_impl
// with paired accumulators.
template <std::size_t LWS_T>
inline void matvec_iq3_s_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqIQ3S>>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K, true);
}
extern "C" {

void rsl_matvec_iq3_s_gate_up_fused_usm(rsl_stream* s,
                                        const void* gate_w_bytes_usm,
                                        const void* up_w_bytes_usm,
                                        const float* x_usm,
                                        float* gate_out_usm,
                                        float* up_out_usm,
                                        int M, int K,
                                        int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq3_s_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq3_s_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_iq3_s_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_iq3_s_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_iq3_s_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_iq3_s_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_iq3_s_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

}  // extern "C" — close before the IQ3_S batched template

// Batched IQ3_S packed-USM matvec. Iterates over N input rows.
template <std::size_t LWS_T>
inline void matvec_iq3_s_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqIQ3S>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

extern "C" {

void rsl_matvec_iq3_s_packed_f32_batched_usm(rsl_stream* s,
                                              const void* w_bytes_usm,
                                              const float* x_usm,
                                              float* out_usm,
                                              int M, int K, int N,
                                              int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_iq3_s_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_iq3_s_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_iq3_s_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_iq3_s_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_iq3_s_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_iq3_s_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_iq3_s_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

// =====================================================================
// IQ-encoder codebook-search GPU offload.
// =====================================================================
//
// The CPU encode-side of the IQ-quant family (IQ1_S/M, IQ2_XXS/XS/S,
// IQ3_XXS/S) is dominated by exhaustive grid search per 8-weight chunk
// — a 2048-entry × 8-element FMA loop for IQ1_S, similar shape for the
// IQ2/IQ3 family. The search is embarrassingly parallel across chunks;
// GPU offload of the inner loop turns multi-hour quantization runs
// into minutes on a capable Intel iGPU / Arc card.
//
// This first kernel ships the IQ1_S/IQ1_M path (8-element grid +
// per-batch delta sign, no sign mask). IQ2/IQ3 variants follow the
// same shape with a sign-mask additional output; landing them is a
// follow-up session once the IQ1_S kernel has been hardware-validated.
//
// **Status**: Experimental. The kernel arithmetic is a line-by-line
// port of the CPU `best_iq1s_grid_for_chunk_scalar` reference; the
// SYCL plumbing has not yet been validated on real hardware. Expect
// 1-2 iteration cycles on an Iris Xe / Arc box before defaulting to
// GPU for production quantize runs.
//
// Kernel topology:
//   - One subgroup per input chunk. Intel iGPU SG = 16 by default.
//   - Each lane evaluates GRID_SIZE / 16 = 128 grid candidates serially
//     (for IQ1_S's GRID_SIZE = 2048).
//   - Subgroup reduction picks the winning lane by max of
//     `dot² / norm`; argmin/argmax via custom select_from_group pattern.
//   - Lane 0 writes (grid_idx, signed_score, norm_sq) per chunk.

}  // extern "C" — temporary close for the IQ encoder template

// #3: Variant returning all THREE picks per chunk (max-|score|,
// max-positive-score, max-negative-score) in one kernel dispatch.
// Eliminates the CPU-side AVX2 pos_neg sweep that previously dominated
// the encode_iq1_s_with_encoder bit-pack stage.
template <int GRID_SIZE, int LWS>
inline void iq_search_8elt_delta_all3_impl(
    sycl::queue& q,
    const float* targets,
    float delta,
    const float* grid_f32,
    uint16_t* out_grid_idx_abs,
    float* out_signed_score_abs,
    float* out_norm_sq_abs,
    uint16_t* out_grid_idx_pos,
    float* out_signed_score_pos,
    float* out_norm_sq_pos,
    uint16_t* out_grid_idx_neg,
    float* out_signed_score_neg,
    float* out_norm_sq_neg,
    int n_chunks) {
    static_assert(GRID_SIZE % LWS == 0,
        "GRID_SIZE must be divisible by LWS");
    constexpr int CANDIDATES_PER_LANE = GRID_SIZE / LWS;
    const std::size_t global =
        static_cast<std::size_t>(n_chunks) * LWS;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(LWS)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(LWS)]] {
                auto sg = it.get_sub_group();
                const int chunk = static_cast<int>(it.get_group(0));
                const int lane = static_cast<int>(it.get_local_id(0));

                float target_arr[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    target_arr[j] = targets[chunk * 8 + j];
                }

                // Three independent best-trackers per lane.
                float best_abs_s2n = -1.0f;
                int   best_abs_idx = lane * CANDIDATES_PER_LANE;
                float best_abs_dot = 0.0f;
                float best_abs_norm = 1.0f;

                float best_pos_dot = -INFINITY;
                int   best_pos_idx = lane * CANDIDATES_PER_LANE;
                float best_pos_norm = 1.0f;

                float best_neg_dot = INFINITY;
                int   best_neg_idx = lane * CANDIDATES_PER_LANE;
                float best_neg_norm = 1.0f;

                #pragma unroll
                for (int c = 0; c < CANDIDATES_PER_LANE; ++c) {
                    const int idx = lane + c * LWS;
                    float dot = 0.0f;
                    float norm = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float g = grid_f32[idx * 8 + j] + delta;
                        dot += target_arr[j] * g;
                        norm += g * g;
                    }
                    if (norm > 0.0f) {
                        const float s2n = dot * dot / norm;
                        if (s2n > best_abs_s2n) {
                            best_abs_s2n = s2n;
                            best_abs_idx = idx;
                            best_abs_dot = dot;
                            best_abs_norm = norm;
                        }
                        if (dot > best_pos_dot) {
                            best_pos_dot = dot;
                            best_pos_idx = idx;
                            best_pos_norm = norm;
                        }
                        if (dot < best_neg_dot) {
                            best_neg_dot = dot;
                            best_neg_idx = idx;
                            best_neg_norm = norm;
                        }
                    }
                }

                // Three sub-group reductions.
                // abs (by s2n max):
                const float gw_abs_max = sycl::reduce_over_group(
                    sg, best_abs_s2n, sycl::maximum<float>());
                int my_abs_lane = (best_abs_s2n == gw_abs_max) ? lane : LWS;
                const int abs_lane = sycl::reduce_over_group(
                    sg, my_abs_lane, sycl::minimum<int>());
                const int abs_idx = sycl::select_from_group(sg, best_abs_idx, abs_lane);
                const float abs_dot = sycl::select_from_group(sg, best_abs_dot, abs_lane);
                const float abs_norm = sycl::select_from_group(sg, best_abs_norm, abs_lane);

                // pos (by signed dot max):
                const float gw_pos_max = sycl::reduce_over_group(
                    sg, best_pos_dot, sycl::maximum<float>());
                int my_pos_lane = (best_pos_dot == gw_pos_max) ? lane : LWS;
                const int pos_lane = sycl::reduce_over_group(
                    sg, my_pos_lane, sycl::minimum<int>());
                const int pos_idx = sycl::select_from_group(sg, best_pos_idx, pos_lane);
                const float pos_dot = sycl::select_from_group(sg, best_pos_dot, pos_lane);
                const float pos_norm = sycl::select_from_group(sg, best_pos_norm, pos_lane);

                // neg (by signed dot min):
                const float gw_neg_min = sycl::reduce_over_group(
                    sg, best_neg_dot, sycl::minimum<float>());
                int my_neg_lane = (best_neg_dot == gw_neg_min) ? lane : LWS;
                const int neg_lane = sycl::reduce_over_group(
                    sg, my_neg_lane, sycl::minimum<int>());
                const int neg_idx = sycl::select_from_group(sg, best_neg_idx, neg_lane);
                const float neg_dot = sycl::select_from_group(sg, best_neg_dot, neg_lane);
                const float neg_norm = sycl::select_from_group(sg, best_neg_norm, neg_lane);

                if (lane == 0) {
                    out_grid_idx_abs[chunk] = static_cast<uint16_t>(abs_idx);
                    out_signed_score_abs[chunk] = abs_dot;
                    out_norm_sq_abs[chunk] = abs_norm;
                    out_grid_idx_pos[chunk] = static_cast<uint16_t>(pos_idx);
                    out_signed_score_pos[chunk] = pos_dot;
                    out_norm_sq_pos[chunk] = pos_norm;
                    out_grid_idx_neg[chunk] = static_cast<uint16_t>(neg_idx);
                    out_signed_score_neg[chunk] = neg_dot;
                    out_norm_sq_neg[chunk] = neg_norm;
                }
            });
    }).wait();
}

// Imatrix-weighted sibling of iq_search_8elt_delta_all3_impl. Adds a
// per-chunk `weights` array ([n_chunks × 8] f32 in USM); the dot and
// norm accumulations are weighted per-element so the grid search
// minimizes the importance-weighted reconstruction error. The signed
// score returned is the weighted dot (Σ w·t·g); the norm is the
// weighted grid norm (Σ w·g²). This matches the CPU/AVX2 weighted
// reference `best_iq1s_grid_all3_scalar_w` term-for-term.
template <int GRID_SIZE, int LWS>
inline void iq_search_8elt_delta_all3_w_impl(
    sycl::queue& q,
    const float* targets,
    const float* weights,
    float delta,
    const float* grid_f32,
    uint16_t* out_grid_idx_abs,
    float* out_signed_score_abs,
    float* out_norm_sq_abs,
    uint16_t* out_grid_idx_pos,
    float* out_signed_score_pos,
    float* out_norm_sq_pos,
    uint16_t* out_grid_idx_neg,
    float* out_signed_score_neg,
    float* out_norm_sq_neg,
    int n_chunks) {
    static_assert(GRID_SIZE % LWS == 0,
        "GRID_SIZE must be divisible by LWS");
    constexpr int CANDIDATES_PER_LANE = GRID_SIZE / LWS;
    const std::size_t global =
        static_cast<std::size_t>(n_chunks) * LWS;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(LWS)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(LWS)]] {
                auto sg = it.get_sub_group();
                const int chunk = static_cast<int>(it.get_group(0));
                const int lane = static_cast<int>(it.get_local_id(0));

                float target_arr[8];
                float weight_arr[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    target_arr[j] = targets[chunk * 8 + j];
                    weight_arr[j] = weights[chunk * 8 + j];
                }

                float best_abs_s2n = -1.0f;
                int   best_abs_idx = lane * CANDIDATES_PER_LANE;
                float best_abs_dot = 0.0f;
                float best_abs_norm = 1.0f;

                float best_pos_dot = -INFINITY;
                int   best_pos_idx = lane * CANDIDATES_PER_LANE;
                float best_pos_norm = 1.0f;

                float best_neg_dot = INFINITY;
                int   best_neg_idx = lane * CANDIDATES_PER_LANE;
                float best_neg_norm = 1.0f;

                #pragma unroll
                for (int c = 0; c < CANDIDATES_PER_LANE; ++c) {
                    const int idx = lane + c * LWS;
                    float dot = 0.0f;
                    float norm = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float g = grid_f32[idx * 8 + j] + delta;
                        dot += weight_arr[j] * target_arr[j] * g;
                        norm += weight_arr[j] * g * g;
                    }
                    if (norm > 0.0f) {
                        const float s2n = dot * dot / norm;
                        if (s2n > best_abs_s2n) {
                            best_abs_s2n = s2n;
                            best_abs_idx = idx;
                            best_abs_dot = dot;
                            best_abs_norm = norm;
                        }
                        if (dot > best_pos_dot) {
                            best_pos_dot = dot;
                            best_pos_idx = idx;
                            best_pos_norm = norm;
                        }
                        if (dot < best_neg_dot) {
                            best_neg_dot = dot;
                            best_neg_idx = idx;
                            best_neg_norm = norm;
                        }
                    }
                }

                const float gw_abs_max = sycl::reduce_over_group(
                    sg, best_abs_s2n, sycl::maximum<float>());
                int my_abs_lane = (best_abs_s2n == gw_abs_max) ? lane : LWS;
                const int abs_lane = sycl::reduce_over_group(
                    sg, my_abs_lane, sycl::minimum<int>());
                const int abs_idx = sycl::select_from_group(sg, best_abs_idx, abs_lane);
                const float abs_dot = sycl::select_from_group(sg, best_abs_dot, abs_lane);
                const float abs_norm = sycl::select_from_group(sg, best_abs_norm, abs_lane);

                const float gw_pos_max = sycl::reduce_over_group(
                    sg, best_pos_dot, sycl::maximum<float>());
                int my_pos_lane = (best_pos_dot == gw_pos_max) ? lane : LWS;
                const int pos_lane = sycl::reduce_over_group(
                    sg, my_pos_lane, sycl::minimum<int>());
                const int pos_idx = sycl::select_from_group(sg, best_pos_idx, pos_lane);
                const float pos_dot = sycl::select_from_group(sg, best_pos_dot, pos_lane);
                const float pos_norm = sycl::select_from_group(sg, best_pos_norm, pos_lane);

                const float gw_neg_min = sycl::reduce_over_group(
                    sg, best_neg_dot, sycl::minimum<float>());
                int my_neg_lane = (best_neg_dot == gw_neg_min) ? lane : LWS;
                const int neg_lane = sycl::reduce_over_group(
                    sg, my_neg_lane, sycl::minimum<int>());
                const int neg_idx = sycl::select_from_group(sg, best_neg_idx, neg_lane);
                const float neg_dot = sycl::select_from_group(sg, best_neg_dot, neg_lane);
                const float neg_norm = sycl::select_from_group(sg, best_neg_norm, neg_lane);

                if (lane == 0) {
                    out_grid_idx_abs[chunk] = static_cast<uint16_t>(abs_idx);
                    out_signed_score_abs[chunk] = abs_dot;
                    out_norm_sq_abs[chunk] = abs_norm;
                    out_grid_idx_pos[chunk] = static_cast<uint16_t>(pos_idx);
                    out_signed_score_pos[chunk] = pos_dot;
                    out_norm_sq_pos[chunk] = pos_norm;
                    out_grid_idx_neg[chunk] = static_cast<uint16_t>(neg_idx);
                    out_signed_score_neg[chunk] = neg_dot;
                    out_norm_sq_neg[chunk] = neg_norm;
                }
            });
    }).wait();
}

template <int GRID_SIZE, int LWS>
inline void iq_search_8elt_delta_impl(
    sycl::queue& q,
    const float* targets,
    float delta,
    const float* grid_f32,
    uint16_t* out_grid_idx,
    float* out_signed_score,
    float* out_norm_sq,
    int n_chunks) {
    // Match the SG-sized work-group convention: one chunk per WG,
    // LWS work-items per WG. Each lane evaluates GRID_SIZE/LWS
    // grid candidates serially.
    static_assert(GRID_SIZE % LWS == 0,
        "GRID_SIZE must be divisible by LWS for clean per-lane work assignment");
    constexpr int CANDIDATES_PER_LANE = GRID_SIZE / LWS;

    const std::size_t global =
        static_cast<std::size_t>(n_chunks) * LWS;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(LWS)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(LWS)]] {
                auto sg = it.get_sub_group();
                const int chunk = static_cast<int>(it.get_group(0));
                const int lane = static_cast<int>(it.get_local_id(0));

                // Load target into per-lane private regs — each
                // lane holds the same 8-element target. Costs 8
                // loads per lane but eliminates SLM coordination.
                float target_arr[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    target_arr[j] = targets[chunk * 8 + j];
                }

                // Per-lane best across CANDIDATES_PER_LANE entries.
                // Tracking score_sq_div_norm = dot² / norm so the
                // subgroup reduction is a single max-of-floats.
                float best_score_sq_div_norm = -1.0f;
                int best_idx = lane * CANDIDATES_PER_LANE;
                float best_dot = 0.0f;
                float best_norm = 1.0f;

                #pragma unroll
                for (int c = 0; c < CANDIDATES_PER_LANE; ++c) {
                    const int idx = lane + c * LWS;
                    float dot = 0.0f;
                    float norm = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float g = grid_f32[idx * 8 + j] + delta;
                        dot += target_arr[j] * g;
                        norm += g * g;
                    }
                    if (norm > 0.0f) {
                        const float s2n = dot * dot / norm;
                        if (s2n > best_score_sq_div_norm) {
                            best_score_sq_div_norm = s2n;
                            best_idx = idx;
                            best_dot = dot;
                            best_norm = norm;
                        }
                    }
                }

                // Subgroup reduction: find the max score across
                // all LWS lanes and broadcast the winning lane's
                // (idx, dot, norm) tuple back via select_from_group.
                const float gw_max = sycl::reduce_over_group(
                    sg, best_score_sq_div_norm, sycl::maximum<float>());

                // Determine winner lane (lowest-lane tiebreak).
                int my_lane = (best_score_sq_div_norm == gw_max) ? lane : LWS;
                const int winner_lane = sycl::reduce_over_group(
                    sg, my_lane, sycl::minimum<int>());

                const int winning_idx = sycl::select_from_group(
                    sg, best_idx, winner_lane);
                const float winning_dot = sycl::select_from_group(
                    sg, best_dot, winner_lane);
                const float winning_norm = sycl::select_from_group(
                    sg, best_norm, winner_lane);

                if (lane == 0) {
                    out_grid_idx[chunk] =
                        static_cast<uint16_t>(winning_idx);
                    out_signed_score[chunk] = winning_dot;
                    out_norm_sq[chunk] = winning_norm;
                }
            });
    }).wait();
}

extern "C" {

// IQ1_S / IQ1_M batched grid search. `targets` is `n_chunks × 8`
// f32 in USM; `grid_f32` is the precomputed 2048 × 8 f32 grid;
// outputs are `n_chunks`-sized per-chunk picks. Caller (Rust side)
// must keep all USM pointers alive for the duration of the call;
// the kernel `.wait()`s before returning.
void rsl_iq_search_8elt_delta_iq1s(rsl_stream* s,
                                   const float* targets,
                                   float delta,
                                   const float* grid_f32,
                                   uint16_t* out_grid_idx,
                                   float* out_signed_score,
                                   float* out_norm_sq,
                                   int n_chunks) RSL_FFI_BODY_VOID(
    "rsl_iq_search_8elt_delta_iq1s", {
    if (s == nullptr || targets == nullptr || grid_f32 == nullptr
        || out_grid_idx == nullptr || out_signed_score == nullptr
        || out_norm_sq == nullptr) {
        return;
    }
    if (n_chunks <= 0) return;
    // IQ1_S grid is 2048 entries; LWS=16 matches Intel iGPU's
    // default sub-group size, so 2048/16 = 128 candidates per lane.
    iq_search_8elt_delta_impl<2048, 16>(
        s->q, targets, delta, grid_f32,
        out_grid_idx, out_signed_score, out_norm_sq, n_chunks);
})

// #3: Companion that returns all THREE picks (max-|score|, max-positive,
// max-negative) per chunk in one GPU dispatch.
void rsl_iq_search_8elt_delta_iq1s_all3(rsl_stream* s,
                                        const float* targets,
                                        float delta,
                                        const float* grid_f32,
                                        uint16_t* out_grid_idx_abs,
                                        float* out_signed_score_abs,
                                        float* out_norm_sq_abs,
                                        uint16_t* out_grid_idx_pos,
                                        float* out_signed_score_pos,
                                        float* out_norm_sq_pos,
                                        uint16_t* out_grid_idx_neg,
                                        float* out_signed_score_neg,
                                        float* out_norm_sq_neg,
                                        int n_chunks) RSL_FFI_BODY_VOID(
    "rsl_iq_search_8elt_delta_iq1s_all3", {
    if (s == nullptr || targets == nullptr || grid_f32 == nullptr) return;
    if (out_grid_idx_abs == nullptr || out_signed_score_abs == nullptr
        || out_norm_sq_abs == nullptr || out_grid_idx_pos == nullptr
        || out_signed_score_pos == nullptr || out_norm_sq_pos == nullptr
        || out_grid_idx_neg == nullptr || out_signed_score_neg == nullptr
        || out_norm_sq_neg == nullptr) {
        return;
    }
    if (n_chunks <= 0) return;
    iq_search_8elt_delta_all3_impl<2048, 16>(
        s->q, targets, delta, grid_f32,
        out_grid_idx_abs, out_signed_score_abs, out_norm_sq_abs,
        out_grid_idx_pos, out_signed_score_pos, out_norm_sq_pos,
        out_grid_idx_neg, out_signed_score_neg, out_norm_sq_neg,
        n_chunks);
})

// Imatrix-weighted companion to rsl_iq_search_8elt_delta_iq1s_all3.
// `weights` is [n_chunks × 8] f32 in USM (per-element importance for
// each chunk's 8 targets). Routes to the weighted grid-search kernel.
void rsl_iq_search_8elt_delta_iq1s_all3_w(rsl_stream* s,
                                          const float* targets,
                                          const float* weights,
                                          float delta,
                                          const float* grid_f32,
                                          uint16_t* out_grid_idx_abs,
                                          float* out_signed_score_abs,
                                          float* out_norm_sq_abs,
                                          uint16_t* out_grid_idx_pos,
                                          float* out_signed_score_pos,
                                          float* out_norm_sq_pos,
                                          uint16_t* out_grid_idx_neg,
                                          float* out_signed_score_neg,
                                          float* out_norm_sq_neg,
                                          int n_chunks) RSL_FFI_BODY_VOID(
    "rsl_iq_search_8elt_delta_iq1s_all3_w", {
    if (s == nullptr || targets == nullptr || weights == nullptr
        || grid_f32 == nullptr) return;
    if (out_grid_idx_abs == nullptr || out_signed_score_abs == nullptr
        || out_norm_sq_abs == nullptr || out_grid_idx_pos == nullptr
        || out_signed_score_pos == nullptr || out_norm_sq_pos == nullptr
        || out_grid_idx_neg == nullptr || out_signed_score_neg == nullptr
        || out_norm_sq_neg == nullptr) {
        return;
    }
    if (n_chunks <= 0) return;
    iq_search_8elt_delta_all3_w_impl<2048, 16>(
        s->q, targets, weights, delta, grid_f32,
        out_grid_idx_abs, out_signed_score_abs, out_norm_sq_abs,
        out_grid_idx_pos, out_signed_score_pos, out_norm_sq_pos,
        out_grid_idx_neg, out_signed_score_neg, out_norm_sq_neg,
        n_chunks);
})

// F1 (sampler GPU offload, first piece): USM-resident argmax over
// a logits buffer. Used by the greedy decode short-circuit
// (`temperature == 0`) so the chosen token id can be computed
// without a logits buffer round-trip to host memory.
//
// Tie-break: lowest-index lane wins (matches CPU `argmax_scalar` and
// the AVX2/AVX-512 paths, all of which use strict `>` comparison).
//
// Topology: one work-group of LWS lanes; each lane sweeps a stride
// of LWS across the vocab tracking its local (max, idx); subgroup
// reduction picks the global max + the lowest-index lane that
// achieved it. Sized for vocabs in the 32K-256K range typical of
// LLMs; the loop trip count is `vocab / LWS` per lane (~2K trips
// for 32K vocab + LWS=16). Bigger vocabs scale linearly, still in
// the millisecond-per-call budget.

}  // extern "C" — temporary close for the argmax template

template <int LWS>
inline void sampler_argmax_impl(
    sycl::queue& q,
    const float* logits,
    int vocab,
    int* out_idx) {
    // Single-task linear scan. The earlier parallel_for(LWS, LWS) +
    // subgroup-reduce variant produced silent dispatch failures on
    // Iris Xe (oneAPI 2026.0 + driver 32.0.101.7076) — out_idx stayed
    // at the host-init value of 0 despite the kernel reporting no
    // exception. Switching to single_task with a serial scan keeps
    // the kernel small and deterministic; for typical vocab sizes
    // (≤ 200K) the scan is bandwidth-bound and runs in single-digit
    // microseconds — well within the per-sample budget. The point of
    // the GPU argmax is to avoid a 200K-f32 host round-trip, not to
    // outpace x86 AVX-512 argmax.
    (void)0; // suppress unused LWS template parameter warning
    q.submit([&](sycl::handler& h) {
        h.single_task([=]() {
            float best_v = -3.4028235e38f;
            int best_i = 0;
            for (int i = 0; i < vocab; ++i) {
                const float v = logits[i];
                if (v > best_v) {
                    best_v = v;
                    best_i = i;
                }
            }
            *out_idx = best_i;
        });
    }).wait();
}

extern "C" {

void rsl_sampler_argmax_usm(rsl_stream* s,
                            const float* logits_usm,
                            int vocab,
                            int* out_idx_usm) RSL_FFI_BODY_VOID(
    "rsl_sampler_argmax_usm", {
    if (s == nullptr || logits_usm == nullptr || out_idx_usm == nullptr) {
        return;
    }
    if (vocab <= 0) {
        // Empty vocab — write -1 to signal no valid pick (the Rust
        // wrapper rejects 0-vocab before calling; this is just a
        // defensive write).
        *out_idx_usm = -1;
        return;
    }
    sampler_argmax_impl<16>(s->q, logits_usm, vocab, out_idx_usm);
})

// F1 (sampler GPU offload, second piece): fused temperature scale +
// numerically-stable softmax, in-place over a USM logits buffer.
// Mirrors `fused_temp_softmax_inplace_scalar` in kernels-cpu:
//   pass 1: x[i] *= inv_temp; max = reduce_max(x)
//   pass 2: x[i] = exp(x[i] - max); sum = reduce_sum(x)
//   pass 3: x[i] /= sum
// One work-group of LWS lanes; each lane sweeps a stride of LWS
// across the vocab; subgroup reductions for max and sum. Vocab is
// expected to fit a single SG-sized work-group sweep (128K vocab /
// LWS=16 = 8K trips per lane, ~µs on Intel iGPU).

}  // extern "C" — temporary close for the softmax template

template <int LWS>
inline void sampler_temp_softmax_impl(
    sycl::queue& q,
    float* logits,
    int vocab,
    float inv_temp) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(LWS), sycl::range<1>(LWS)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(LWS)]] {
                auto sg = it.get_sub_group();
                const int lane = static_cast<int>(it.get_local_id(0));

                // Pass 1: scale by inv_temp + find local max.
                // Write scaled values back so passes 2 + 3 don't
                // need to repeat the multiply.
                float local_max = -3.4028235e38f;
                for (int i = lane; i < vocab; i += LWS) {
                    const float v = logits[i] * inv_temp;
                    logits[i] = v;
                    if (v > local_max) local_max = v;
                }
                const float gmax = sycl::reduce_over_group(
                    sg, local_max, sycl::maximum<float>());

                // Pass 2: x[i] = exp(x[i] - max); track local sum.
                // `sycl::exp` (IEEE-compliant) over `sycl::native::exp`
                // (~3-4 ULP error) — softmax amplifies exp's error onto
                // the small-probability tail. Hardware validation on
                // Iris Xe showed `native::exp` produced max_err ~1.7e-3
                // vs CPU `f32::exp`, far above the 5e-5 tolerance the
                // engine parity test requires.
                float local_sum = 0.0f;
                for (int i = lane; i < vocab; i += LWS) {
                    const float e = sycl::exp(logits[i] - gmax);
                    logits[i] = e;
                    local_sum += e;
                }
                const float gsum = sycl::reduce_over_group(
                    sg, local_sum, sycl::plus<float>());
                // Guard against the degenerate gsum == 0 case
                // (every logit was -inf, which can't actually happen
                // post-exp — but float underflow on extreme inputs
                // could in theory produce zero). Caller's CPU
                // reference would divide by 1.0/sum=inf and emit NaN;
                // we match that behavior for parity.
                const float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

                // Pass 3: divide each prob by sum.
                for (int i = lane; i < vocab; i += LWS) {
                    logits[i] *= inv;
                }
            });
    }).wait();
}

extern "C" {

void rsl_sampler_temp_softmax_usm(rsl_stream* s,
                                  float* logits_usm,
                                  int vocab,
                                  float inv_temp) RSL_FFI_BODY_VOID(
    "rsl_sampler_temp_softmax_usm", {
    if (s == nullptr || logits_usm == nullptr) return;
    if (vocab <= 0) return;
    sampler_temp_softmax_impl<16>(s->q, logits_usm, vocab, inv_temp);
})

// F1 (sampler GPU offload, third piece): multinomial draw from a
// normalized probability distribution in USM. Mirrors the CPU
// `multinomial(probs, rng)` reference in `rustllama-engine`:
//   u = next_u64(seed) >> 40 / 2^24  (uniform [0, 1))
//   walk left-to-right: return first i where u < cum_sum(probs[0..=i])
//   fallback: last index if u didn't cross any boundary (FP edge).
//
// Determinism: takes the caller's `rng_state` (SplitMix64 state) as
// input and writes the **updated** state to `rng_state_out`. Both
// pointers are USM so the engine can keep RNG state device-resident
// across many sample calls without a CPU sync. The mixing constants
// and step order match `rustllama-engine::sampling::Rng::next_u64`
// bit-for-bit so seeded outputs are reproducible.
//
// Topology: single work-item — vocab is at most ~200K f32 (~800KB),
// linear scan is bandwidth-bound, fits the iGPU L2/L3. Parallelism
// here would require an exact-order parallel cumsum, which CPU FP
// ordering doesn't grant; single-lane is the only bit-parity option.

}  // extern "C" — temporary close for the multinomial template

inline void sampler_multinomial_impl(
    sycl::queue& q,
    const float* probs,
    int vocab,
    uint64_t* rng_state,
    int* out_idx) {
    q.submit([&](sycl::handler& h) {
        h.single_task([=]() {
            // SplitMix64 next_u64: state += Weyl; mix; output.
            uint64_t state = *rng_state;
            state += 0x9E3779B97F4A7C15ULL;
            uint64_t z = state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            *rng_state = state;  // persist updated state
            // u = (top 24 bits) / 2^24, ∈ [0, 1).
            const float u =
                static_cast<float>(static_cast<uint32_t>(z >> 40))
                / static_cast<float>(1u << 24);

            // Linear cumsum walk — same FP order as CPU multinomial.
            float cum = 0.0f;
            int pick = vocab - 1;
            for (int i = 0; i < vocab; ++i) {
                cum += probs[i];
                if (u < cum) {
                    pick = i;
                    break;
                }
            }
            *out_idx = pick;
        });
    }).wait();
}

extern "C" {

void rsl_sampler_multinomial_usm(rsl_stream* s,
                                 const float* probs_usm,
                                 int vocab,
                                 uint64_t* rng_state_usm,
                                 int* out_idx_usm) RSL_FFI_BODY_VOID(
    "rsl_sampler_multinomial_usm", {
    if (s == nullptr || probs_usm == nullptr
        || rng_state_usm == nullptr || out_idx_usm == nullptr) {
        return;
    }
    if (vocab <= 0) {
        *out_idx_usm = -1;
        return;
    }
    sampler_multinomial_impl(s->q, probs_usm, vocab, rng_state_usm, out_idx_usm);
})

// F1 (sampler GPU offload, fourth piece): penalty pass. Applies
// repetition + frequency + presence penalties to logits before
// softmax. Mirrors the CPU `apply_all_penalties` reference:
//   - repetition (multiplicative): for each unique tok in `recent`,
//     divide `logits[tok]` by `repeat` if logit ≥ 0, else multiply.
//   - frequency + presence (additive): for each unique tok in
//     `recent`, subtract `frequency * count(tok) + presence`.
// O(n²) in `recent.len()` because we sort-free dedup by scanning
// for first-occurrence per token. With typical `recent.len()` ≤ 256
// that's <= 64K compares — trivial.
//
// Single-task kernel. The point is keeping `logits` in USM
// throughout the sampler pipeline (penalty → softmax → multinomial),
// not raw compute speed. CPU dispatch overhead for the equivalent
// op is comparable.

}  // extern "C" — temporary close for the penalty template

inline void sampler_penalty_impl(
    sycl::queue& q,
    float* logits,
    int vocab,
    const uint32_t* recent,
    int recent_n,
    float repeat,
    float frequency,
    float presence) {
    q.submit([&](sycl::handler& h) {
        h.single_task([=]() {
            // Pass 1: repetition penalty (multiplicative). Applied
            // once per UNIQUE token, matching the CPU loop (per
            // occurrence it compounded to repeat^count).
            if (repeat != 1.0f) {
                for (int i = 0; i < recent_n; ++i) {
                    const uint32_t tok = recent[i];
                    bool first = true;
                    for (int j = 0; j < i; ++j) {
                        if (recent[j] == tok) { first = false; break; }
                    }
                    if (first && tok < static_cast<uint32_t>(vocab)) {
                        const float v = logits[tok];
                        logits[tok] = (v >= 0.0f) ? (v / repeat) : (v * repeat);
                    }
                }
            }
            // Pass 2: frequency + presence. Per UNIQUE token —
            // first-occurrence scan + count.
            if (frequency != 0.0f || presence != 0.0f) {
                for (int i = 0; i < recent_n; ++i) {
                    const uint32_t tok = recent[i];
                    if (tok >= static_cast<uint32_t>(vocab)) continue;
                    // First-occurrence check (skip if already counted).
                    bool first = true;
                    for (int j = 0; j < i; ++j) {
                        if (recent[j] == tok) { first = false; break; }
                    }
                    if (!first) continue;
                    int count = 0;
                    for (int j = i; j < recent_n; ++j) {
                        if (recent[j] == tok) count++;
                    }
                    const float penalty =
                        frequency * static_cast<float>(count) + presence;
                    logits[tok] -= penalty;
                }
            }
        });
    }).wait();
}

extern "C" {

void rsl_sampler_penalty_usm(rsl_stream* s,
                             float* logits_usm,
                             int vocab,
                             const uint32_t* recent_usm,
                             int recent_n,
                             float repeat,
                             float frequency,
                             float presence) RSL_FFI_BODY_VOID(
    "rsl_sampler_penalty_usm", {
    if (s == nullptr || logits_usm == nullptr) return;
    if (vocab <= 0) return;
    // recent_n == 0 or null recent_usm means "no penalties to apply";
    // the conditions inside the kernel handle the no-op cleanly, but
    // skip the dispatch if recent_n is zero.
    if (recent_n <= 0 || recent_usm == nullptr) return;
    sampler_penalty_impl(s->q, logits_usm, vocab,
                         recent_usm, recent_n,
                         repeat, frequency, presence);
})

// F1 (sampler GPU offload, fifth piece): top-k mask + renormalize.
// Mirrors the CPU `apply_top_k` reference:
//   1. Find threshold = (k-1)-th-largest probability.
//   2. For each prob: if `prob < threshold`, zero it; else add to sum.
//   3. Divide every prob by sum (so survivors sum to 1.0).
//
// The threshold-selection step is the only delicate part. CPU uses
// `select_nth_unstable_by` (O(n) average); GPU uses an O(n·k)
// insertion-into-sorted-top-k-array scan because that's the simplest
// single-pass algorithm with no dynamic memory. For typical k ≤ 100,
// the inner loop runs ~vocab·100 = 12.8M ops on a 128K vocab — a few
// ms at iGPU clock, fine for the per-token budget.
//
// GPU-side k is capped at MAX_TOP_K_GPU = 256. The host wrapper
// falls back to CPU for larger k (rare in practice; documented).

constexpr int MAX_TOP_K_GPU = 256;

}  // extern "C" — temporary close for the top_k template

inline void sampler_top_k_impl(
    sycl::queue& q,
    float* probs,
    int vocab,
    int k) {
    q.submit([&](sycl::handler& h) {
        h.single_task([=]() {
            if (k <= 0 || k >= vocab) return;  // no-op (caller short-circuits)
            const int kk = (k > MAX_TOP_K_GPU) ? MAX_TOP_K_GPU : k;

            // Top-kk array (descending). Seeded to -inf so any real
            // prob displaces the tail.
            float top_k[MAX_TOP_K_GPU];
            #pragma unroll
            for (int i = 0; i < MAX_TOP_K_GPU; ++i) {
                top_k[i] = -3.4028235e38f;
            }

            // Pass 1: find the kk-th largest probability by streaming
            // insertion-sort. For each prob, if larger than the
            // current smallest of the top-kk, shift it into the
            // sorted descending array.
            for (int i = 0; i < vocab; ++i) {
                const float v = probs[i];
                if (v > top_k[kk - 1]) {
                    int j = kk - 1;
                    while (j > 0 && top_k[j - 1] < v) {
                        top_k[j] = top_k[j - 1];
                        j--;
                    }
                    top_k[j] = v;
                }
            }
            const float threshold = top_k[kk - 1];

            // Pass 2: mask + sum. Cut at `< threshold` (matches CPU
            // tie-semantics: ties at the threshold are kept).
            float sum = 0.0f;
            for (int i = 0; i < vocab; ++i) {
                if (probs[i] < threshold) {
                    probs[i] = 0.0f;
                } else {
                    sum += probs[i];
                }
            }

            // Pass 3: renormalize.
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int i = 0; i < vocab; ++i) {
                probs[i] *= inv;
            }
        });
    }).wait();
}

extern "C" {

void rsl_sampler_top_k_usm(rsl_stream* s,
                           float* probs_usm,
                           int vocab,
                           int k) RSL_FFI_BODY_VOID(
    "rsl_sampler_top_k_usm", {
    if (s == nullptr || probs_usm == nullptr) return;
    if (vocab <= 0) return;
    if (k <= 0 || k >= vocab) return;  // no-op gates match CPU
    sampler_top_k_impl(s->q, probs_usm, vocab, k);
})

// F1 (sampler GPU offload, sixth piece): top-p (nucleus) mask +
// renormalize. Mirrors the CPU `apply_top_p` semantics:
//   1. Find the smallest top-N prefix (by descending probability)
//      whose cumulative sum ≥ p. Threshold = the smallest prob in
//      that prefix.
//   2. Zero probabilities strictly below the threshold.
//   3. Renormalize survivors to sum to 1.0.
//
// Algorithm:
//   Phase 1: streaming min-heap (size MAX_TOP_P_GPU=1024) collects
//            the top-MAX-most-probable values in O(vocab · log MAX).
//   Phase 2: heap-sort the result descending (O(MAX log MAX)).
//   Phase 3: cumsum walk to find the cutoff rank.
//   Phase 4 (skipped on fallback): mask + renormalize.
//
// **Bounded coverage**: caps at the top-MAX entries. If the
// cumulative sum at rank MAX still hasn't crossed p, the kernel
// writes `*needs_fallback_usm = 1` and leaves `probs_usm` UNCHANGED
// — the host wrapper then runs CPU `apply_top_p` on the original
// probs. On success it writes 0 and the mask + renormalize have
// completed.
//
// Phase ordering is critical: phases 1–3 only READ probs; the only
// mutation is in phase 4, which is gated on the cum ≥ p check. So
// the "leave probs untouched on fallback" invariant is structurally
// guaranteed.

constexpr int MAX_TOP_P_GPU = 1024;

}  // extern "C" — temporary close for the top_p template

inline void sampler_top_p_impl(
    sycl::queue& q,
    float* probs,
    int vocab,
    float p,
    int* needs_fallback) {
    q.submit([&](sycl::handler& h) {
        h.single_task([=]() {
            constexpr int MAX_P = MAX_TOP_P_GPU;

            // Phase 1: streaming min-heap of size min(MAX_P, vocab).
            // Seeded with -inf so the first MAX_P inserts fill.
            float heap[MAX_P];
            const int max_p = (vocab < MAX_P) ? vocab : MAX_P;
            for (int i = 0; i < max_p; ++i) heap[i] = -3.4028235e38f;

            for (int i = 0; i < vocab; ++i) {
                const float v = probs[i];
                if (v > heap[0]) {
                    heap[0] = v;
                    // Sift-down to restore min-heap.
                    int j = 0;
                    while (true) {
                        const int l = 2 * j + 1;
                        const int r = 2 * j + 2;
                        int smallest = j;
                        if (l < max_p && heap[l] < heap[smallest]) smallest = l;
                        if (r < max_p && heap[r] < heap[smallest]) smallest = r;
                        if (smallest == j) break;
                        const float t = heap[j];
                        heap[j] = heap[smallest];
                        heap[smallest] = t;
                        j = smallest;
                    }
                }
            }

            // Phase 2: heapsort to ascending, then reverse to descending.
            for (int sz = max_p; sz > 1; --sz) {
                const float t = heap[0];
                heap[0] = heap[sz - 1];
                heap[sz - 1] = t;
                // Sift down on heap[0..sz-1].
                int j = 0;
                const int end = sz - 1;
                while (true) {
                    const int l = 2 * j + 1;
                    const int r = 2 * j + 2;
                    int smallest = j;
                    if (l < end && heap[l] < heap[smallest]) smallest = l;
                    if (r < end && heap[r] < heap[smallest]) smallest = r;
                    if (smallest == j) break;
                    const float u = heap[j];
                    heap[j] = heap[smallest];
                    heap[smallest] = u;
                    j = smallest;
                }
            }
            // Now heap[0..max_p] is ascending. Reverse → descending.
            for (int i = 0; i < max_p / 2; ++i) {
                const float t = heap[i];
                heap[i] = heap[max_p - 1 - i];
                heap[max_p - 1 - i] = t;
            }

            // Phase 3: cumsum walk to find cutoff rank.
            float cum = 0.0f;
            int cutoff = 0;
            for (int i = 0; i < max_p; ++i) {
                cum += heap[i];
                if (cum >= p) {
                    cutoff = i + 1;
                    break;
                }
            }
            if (cutoff == 0) {
                // Top-MAX didn't reach p. Caller must fall back to
                // CPU. We have NOT touched probs yet — invariant.
                *needs_fallback = 1;
                return;
            }
            *needs_fallback = 0;
            const float threshold = heap[cutoff - 1];

            // Phase 4: mask + sum.
            float sum = 0.0f;
            for (int i = 0; i < vocab; ++i) {
                if (probs[i] < threshold) {
                    probs[i] = 0.0f;
                } else {
                    sum += probs[i];
                }
            }
            // Phase 5: renormalize.
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int i = 0; i < vocab; ++i) {
                probs[i] *= inv;
            }
        });
    }).wait();
}

extern "C" {

void rsl_sampler_top_p_usm(rsl_stream* s,
                           float* probs_usm,
                           int vocab,
                           float p,
                           int* needs_fallback_usm) RSL_FFI_BODY_VOID(
    "rsl_sampler_top_p_usm", {
    if (s == nullptr || probs_usm == nullptr
        || needs_fallback_usm == nullptr) {
        return;
    }
    if (vocab <= 0) {
        *needs_fallback_usm = 0;
        return;
    }
    // p ≤ 0 or p ≥ 1 are CPU no-ops; kernel leaves probs untouched.
    if (p <= 0.0f || p >= 1.0f) {
        *needs_fallback_usm = 0;
        return;
    }
    sampler_top_p_impl(s->q, probs_usm, vocab, p, needs_fallback_usm);
})

// IQ2-family batched grid search. Handles IQ2_XXS / IQ2_XS / IQ2_S
// (all 8-element grid; n_grid differs). Per-chunk search: for each
// grid candidate, compute the greedy sign mask (negate each lane
// whose `target[j] * grid[j]` is negative), parity-fix if odd
// popcount by flipping the smallest-|contrib| lane, then compare
// `score²·best_norm vs best_score²·norm` (Cauchy-Schwarz form to
// avoid a divide per candidate). Skip grids whose sign mask isn't
// one of the 128 representable patterns (`ksigns_rev[mask] == 0xFF`).
//
// Inputs in USM:
//   targets   : n_chunks × 8 f32, row-major
//   grid_f32  : n_grid × 8 f32, row-major
//   grid_norm : n_grid f32 — precomputed |grid[g]|²
//   ksigns_rev: 256 u8 — inverse of KSIGNS_IQ2XS; 0xFF for unmapped
// Outputs in USM:
//   out_grid_idx, out_sign_idx, out_signed_score, out_grid_norm_sq
// Status: kernel arithmetic mirrors `search_chunk_8_scalar` in
// `encode_iq_vec`. Hardware validation pending.

}  // extern "C" — temporary close for the IQ2 template

// **One work-item per chunk** — no subgroup ops. Three earlier
// attempts at the subgroup-parallel pattern all failed on Iris Xe
// at higher chunk indices or higher CPL counts (subgroup-op count
// scales with the kernel's complexity, and IGC's SPIR-V codegen
// appears to have a bug interacting with the IQ2 control flow).
// The serial-per-chunk pattern avoids subgroup ops entirely;
// parallelism still comes from running many chunks in parallel.
// For typical IQ2 use the dispatch is bandwidth-bound on grid +
// targets reads, so the per-chunk serial sweep is fine.
inline void iq_search_8elt_signed_impl(
    sycl::queue& q,
    const float* targets,
    const float* grid_f32,
    const float* grid_norm_sq_table,
    const uint8_t* ksigns_rev,  // 256 entries
    int n_grid,
    uint16_t* out_grid_idx,
    uint8_t* out_sign_idx,
    float* out_signed_score,
    float* out_grid_norm_sq,
    int n_chunks) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n_chunks), [=](sycl::id<1> id) {
            const int chunk = static_cast<int>(id[0]);

            float target_arr[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                target_arr[j] = targets[chunk * 8 + j];
            }

            // **Direct-divide form** of the comparison. The earlier
            // Cauchy-Schwarz cross-multiply form
            // (`score² * best_norm > best_score² * norm`) produced
            // wrong results on Iris Xe for certain chunks: hardware
            // diagnostic showed the kernel could correctly compute
            // the winning grid's score on demand, but the running-
            // best update via cross-multiply was being mis-codegen'd
            // by IGC. The direct ratio form costs one FP divide per
            // candidate but avoids the IGC bug.
            //
            // Initial metric=0.0 — any real candidate with a non-
            // zero dot product wins. The earlier baseline of 1.0
            // (mirroring the CPU sentinel `best_score=-1,
            // best_norm=1`) silently zeroed out small-magnitude
            // inputs: an embedding-row chunk with rms ~0.01 has
            // score² ~ 1e-4 against grid_norm ~64–256, never
            // beating metric=1, so every chunk picked the sentinel
            // → sub_scale=0 → super-block d=0 → all output bytes 0.
            float best_metric = 0.0f;
            float best_score = 0.0f;
            float best_norm = 1.0f;
            int best_idx = -1;
            int best_sign = 0;

            for (int idx = 0; idx < n_grid; ++idx) {
                uint8_t mask = 0;
                float score = 0.0f;
                float min_abs = 3.4028235e38f;
                int min_j = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float cv = target_arr[j] * grid_f32[idx * 8 + j];
                    const float a = sycl::fabs(cv);
                    if (a < min_abs) {
                        min_abs = a;
                        min_j = j;
                    }
                    if (cv >= 0.0f) {
                        score += cv;
                    } else {
                        score -= cv;
                        mask |= static_cast<uint8_t>(1u << j);
                    }
                }
                if (sycl::popcount(static_cast<unsigned int>(mask)) & 1u) {
                    mask ^= static_cast<uint8_t>(1u << min_j);
                    score -= 2.0f * min_abs;
                }
                const uint8_t sign_idx = ksigns_rev[mask];
                if (sign_idx == 0xFF) continue;
                const float norm = grid_norm_sq_table[idx];
                const float metric = (norm > 0.0f) ? (score * score / norm) : 0.0f;
                if (metric > best_metric) {
                    best_metric = metric;
                    best_score = score;
                    best_norm = norm;
                    best_idx = idx;
                    best_sign = static_cast<int>(sign_idx);
                }
            }

            if (best_idx < 0) {
                out_grid_idx[chunk] = 0;
                out_sign_idx[chunk] = 0;
                out_signed_score[chunk] = 0.0f;
                out_grid_norm_sq[chunk] = 1.0f;
            } else {
                out_grid_idx[chunk] = static_cast<uint16_t>(best_idx);
                out_sign_idx[chunk] = static_cast<uint8_t>(best_sign);
                out_signed_score[chunk] = best_score;
                out_grid_norm_sq[chunk] = best_norm;
            }
        });
    }).wait();
}

extern "C" {

void rsl_iq_search_8elt_signed(rsl_stream* s,
                               const float* targets,
                               const float* grid_f32,
                               const float* grid_norm_sq_table,
                               const uint8_t* ksigns_rev,
                               int n_grid,
                               uint16_t* out_grid_idx,
                               uint8_t* out_sign_idx,
                               float* out_signed_score,
                               float* out_grid_norm_sq,
                               int n_chunks) RSL_FFI_BODY_VOID(
    "rsl_iq_search_8elt_signed", {
    if (s == nullptr || targets == nullptr || grid_f32 == nullptr
        || grid_norm_sq_table == nullptr || ksigns_rev == nullptr
        || out_grid_idx == nullptr || out_sign_idx == nullptr
        || out_signed_score == nullptr || out_grid_norm_sq == nullptr) {
        return;
    }
    if (n_chunks <= 0 || n_grid <= 0) return;
    iq_search_8elt_signed_impl(
        s->q, targets, grid_f32, grid_norm_sq_table, ksigns_rev, n_grid,
        out_grid_idx, out_sign_idx, out_signed_score, out_grid_norm_sq,
        n_chunks);
})

// IQ3-family batched grid search. Handles IQ3_XXS (n_grid=256) and
// IQ3_S (n_grid=512). Per-chunk algorithm mirrors the CPU
// `search_chunk_iq3xxs` reference:
//   1. Split the 8-element target into lo (j=0..3) and hi (j=4..7).
//   2. For each half independently, find the best 4-element grid
//      entry (Cauchy-Schwarz `score²/norm`). Each search uses a
//      greedy 4-bit sign mask local to its half (bit j ↔ lane j).
//   3. Combine: build the 8-bit global mask via
//      `KMASK_IQ2XS[j]` (lo: j=0..3) and `KMASK_IQ2XS[j+4]` (hi).
//   4. Parity-fix: if odd popcount, flip the smallest-|contrib|
//      lane across all 8 positions (score -= 2 * min_abs).
//   5. Reverse-lookup `sign_idx = ksigns_rev[mask]` (0xFF unmapped).
//
// Inputs in USM:
//   targets   : [n_chunks, 8] f32
//   grid_f32  : [n_grid, 4] f32 (4-element entries)
//   grid_norm : [n_grid] f32 — |grid|² per entry
//   kmask     : [8] u8 — KMASK_IQ2XS (caller's responsibility)
//   ksigns_rev: [256] u8 — inverse KSIGNS_IQ2XS
// Outputs in USM:
//   out_grid1_idx, out_grid2_idx, out_sign_idx,
//   out_signed_score, out_grid_norm_sq

}  // extern "C" — temporary close for the IQ3 template

// **One work-item per chunk** — same rationale as the IQ2 kernel
// above. Subgroup-parallel variants failed on Iris Xe regardless of
// CPL, control-flow shape, or sub-group size attribute. Serial
// per-chunk keeps the kernel small and avoids the SPIR-V codegen
// bug; many chunks still run in parallel via the GPU's work-item
// scheduler.
inline void iq_search_4elt_paired_signed_impl(
    sycl::queue& q,
    const float* targets,
    const float* grid_f32,
    const float* grid_norm_sq_table,
    const uint8_t* kmask,        // KMASK_IQ2XS[8]
    const uint8_t* ksigns_rev,   // 256 entries
    int n_grid,
    uint16_t* out_grid1_idx,
    uint16_t* out_grid2_idx,
    uint8_t* out_sign_idx,
    float* out_signed_score,
    float* out_grid_norm_sq,
    int n_chunks) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n_chunks), [=](sycl::id<1> id) {
            const int chunk = static_cast<int>(id[0]);

            float target_arr[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                target_arr[j] = targets[chunk * 8 + j];
            }

            // --- Inlined lo-half search ---
            // Matches CPU `best_grid_4_scalar`: Cauchy-Schwarz
            // cross-multiply with best_score=-1, best_norm=1 initial,
            // best_g=0 default. The `score² > norm` quality floor
            // rejects poor fits (small-magnitude inputs stay at
            // grid_idx=0); IQ3 round-trip quality depends on this.
            int g1 = 0;
            uint8_t mask_lo = 0;
            float score_lo = -1.0f;
            float norm_lo = 1.0f;
            for (int idx = 0; idx < n_grid; ++idx) {
                uint8_t mask = 0;
                float score = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float cv = target_arr[j] * grid_f32[idx * 4 + j];
                    if (cv >= 0.0f) {
                        score += cv;
                    } else {
                        score -= cv;
                        mask |= static_cast<uint8_t>(1u << j);
                    }
                }
                const float norm = grid_norm_sq_table[idx];
                const float lhs = score * score * norm_lo;
                const float rhs = score_lo * score_lo * norm;
                if (lhs > rhs) {
                    g1 = idx;
                    mask_lo = mask;
                    score_lo = score;
                    norm_lo = norm;
                }
            }

            // --- Inlined hi-half search (target_arr + 4) ---
            // Same `score² > norm` quality-floor sentinel as lo-half.
            int g2 = 0;
            uint8_t mask_hi = 0;
            float score_hi = -1.0f;
            float norm_hi = 1.0f;
            for (int idx = 0; idx < n_grid; ++idx) {
                uint8_t mask = 0;
                float score = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float cv = target_arr[j + 4] * grid_f32[idx * 4 + j];
                    if (cv >= 0.0f) {
                        score += cv;
                    } else {
                        score -= cv;
                        mask |= static_cast<uint8_t>(1u << j);
                    }
                }
                const float norm = grid_norm_sq_table[idx];
                const float lhs = score * score * norm_hi;
                const float rhs = score_hi * score_hi * norm;
                if (lhs > rhs) {
                    g2 = idx;
                    mask_hi = mask;
                    score_hi = score;
                    norm_hi = norm;
                }
            }

            // No "no winner" sentinel — best_g defaults to 0 matching
            // CPU `best_grid_4_scalar` semantics. The combine step
            // below handles parity-fix even if no candidate beat the
            // initial sentinel (signed_score stays 0 for that case,
            // matching CPU behavior).
            if (false) {
                out_grid1_idx[chunk] = 0;
                out_grid2_idx[chunk] = 0;
                out_sign_idx[chunk] = 0;
                out_signed_score[chunk] = 0.0f;
                out_grid_norm_sq[chunk] = 1.0f;
                return;
            }

            // Build combined 8-bit mask.
            uint8_t mask = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (mask_lo & (1u << j)) mask |= kmask[j];
                if (mask_hi & (1u << j)) mask |= kmask[j + 4];
            }
            float signed_score = score_lo + score_hi;
            if (sycl::popcount(static_cast<unsigned int>(mask)) & 1u) {
                float min_abs = 3.4028235e38f;
                int min_j = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float c = sycl::fabs(target_arr[j] * grid_f32[g1 * 4 + j]);
                    if (c < min_abs) { min_abs = c; min_j = j; }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float c = sycl::fabs(target_arr[j + 4] * grid_f32[g2 * 4 + j]);
                    if (c < min_abs) { min_abs = c; min_j = j + 4; }
                }
                mask ^= kmask[min_j];
                signed_score -= 2.0f * min_abs;
            }
            const uint8_t sign_idx = ksigns_rev[mask];
            out_grid1_idx[chunk] = static_cast<uint16_t>(g1);
            out_grid2_idx[chunk] = static_cast<uint16_t>(g2);
            out_sign_idx[chunk] = sign_idx;
            out_signed_score[chunk] = signed_score;
            out_grid_norm_sq[chunk] = norm_lo + norm_hi;
        });
    }).wait();
}

extern "C" {

void rsl_iq_search_4elt_paired_signed(rsl_stream* s,
                                       const float* targets,
                                       const float* grid_f32,
                                       const float* grid_norm_sq_table,
                                       const uint8_t* kmask,
                                       const uint8_t* ksigns_rev,
                                       int n_grid,
                                       uint16_t* out_grid1_idx,
                                       uint16_t* out_grid2_idx,
                                       uint8_t* out_sign_idx,
                                       float* out_signed_score,
                                       float* out_grid_norm_sq,
                                       int n_chunks) RSL_FFI_BODY_VOID(
    "rsl_iq_search_4elt_paired_signed", {
    if (s == nullptr || targets == nullptr || grid_f32 == nullptr
        || grid_norm_sq_table == nullptr || kmask == nullptr
        || ksigns_rev == nullptr || out_grid1_idx == nullptr
        || out_grid2_idx == nullptr || out_sign_idx == nullptr
        || out_signed_score == nullptr || out_grid_norm_sq == nullptr) {
        return;
    }
    if (n_chunks <= 0 || n_grid <= 0) return;
    iq_search_4elt_paired_signed_impl(
        s->q, targets, grid_f32, grid_norm_sq_table, kmask, ksigns_rev, n_grid,
        out_grid1_idx, out_grid2_idx, out_sign_idx,
        out_signed_score, out_grid_norm_sq, n_chunks);
})

// USM-resident Q8_0 packed matvec — batched over N input rows. Same
// per-row math as `rsl_matvec_q8_0_packed_f32_usm` but with one
// kernel launch covering all N rows. Inputs are contiguous row-major:
//   x_usm:    [N, K] f32      (x[n,k] = x_usm[n*K + k])
//   out_usm:  [N, M] f32      (out[n,m] = out_usm[n*M + m])
// Output: out[n, m] = sum_k W[m, k] * x[n, k], on the tiled GEMM
// (`rsl_gemm_tiled`, a work-group a 64-row x TN-token tile).
}  // extern "C" — temporary close for the Q8_0 batched template

template <std::size_t LWS_T>
inline void matvec_q8_0_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqQ80>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

extern "C" {

void rsl_matvec_q8_0_packed_f32_batched_usm(rsl_stream* s,
                                            const void* w_bytes_usm,
                                            const float* x_usm,
                                            float* out_usm,
                                            int M, int K, int N,
                                            int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q8_0_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q8_0_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_q8_0_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_q8_0_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_q8_0_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_q8_0_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_q8_0_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

// USM-resident Q4_K_M packed matvec — batched over N input rows.
// See `rsl_matvec_q4_k_packed_f32_usm` for the super-block layout.
}  // extern "C" — temporary close for the Q4_K batched template

template <std::size_t LWS_T>
inline void matvec_q4_k_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqQ4K>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

extern "C" {

void rsl_matvec_q4_k_packed_f32_batched_usm(rsl_stream* s,
                                            const void* w_bytes_usm,
                                            const float* x_usm,
                                            float* out_usm,
                                            int M, int K, int N,
                                            int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q4_k_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q4_k_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_q4_k_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_q4_k_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_q4_k_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_q4_k_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_q4_k_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

// PrismML PTQ1_0 (Bonsai ternary) packed matvec. Block layout
// (28 B / 128 weights): { qs: [u8;24], qh: [u8;2], d: f16 }. qs packs
// 5 base-3 digits per byte in ceiling fixed point, chunk-staged
// {16, 8} bytes with digit-major element order; qh packs 4 digits
// per byte (first digit pre-shifted to the top). Extraction is the
// same 8-bit trick as the CPU kernel: q' = q * 3^n (wrapping), then
// trit = ((q' * 3) >> 8) in 0..=2, value = (trit - 1) * d.
}  // extern "C" — temporary close for the PTQ1_0 templates

template <std::size_t LWS_T>
inline void matvec_ptq1_0_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 128;
    const int bytes_per_row = blocks_per_row * 28;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    const std::size_t global =
        ((static_cast<std::size_t>(M) + LWS - 1) / LWS) * LWS;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(LWS)),
            [=](sycl::nd_item<1> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                if (m >= M) return;
                const uint8_t pow3[5] = {1, 3, 9, 27, 81};
                const uint8_t* row = w_bytes + m * bytes_per_row;
                float acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* blk = row + b * 28;
                    const uint8_t* qs = blk;
                    const uint8_t* qh = blk + 24;
                    uint16_t d_bits = static_cast<uint16_t>(blk[26])
                                      | (static_cast<uint16_t>(blk[27]) << 8);
                    const float d = bits_to_f32(d_bits);
                    const int x_base = b * 128;
                    float sum = 0.0f;
                    // Chunk 1: qs[0..16], 5 digit stages x 16 lanes -> e 0..80.
                    for (int n = 0; n < 5; ++n) {
                        const uint8_t p3 = pow3[n];
                        const int e0 = x_base + n * 16;
                        for (int mm = 0; mm < 16; ++mm) {
                            const uint8_t qv =
                                static_cast<uint8_t>(qs[mm] * p3);
                            const int trit =
                                ((static_cast<int>(qv) * 3) >> 8) - 1;
                            sum += static_cast<float>(trit) * x_usm[e0 + mm];
                        }
                    }
                    // Chunk 2: qs[16..24], 5 digit stages x 8 lanes -> e 80..120.
                    for (int n = 0; n < 5; ++n) {
                        const uint8_t p3 = pow3[n];
                        const int e0 = x_base + 80 + n * 8;
                        for (int mm = 0; mm < 8; ++mm) {
                            const uint8_t qv =
                                static_cast<uint8_t>(qs[16 + mm] * p3);
                            const int trit =
                                ((static_cast<int>(qv) * 3) >> 8) - 1;
                            sum += static_cast<float>(trit) * x_usm[e0 + mm];
                        }
                    }
                    // qh: 2 bytes x 4 digit stages -> e 120..128.
                    for (int n = 0; n < 4; ++n) {
                        const uint8_t p3 = pow3[n];
                        const int e0 = x_base + 120 + n * 2;
                        for (int hh = 0; hh < 2; ++hh) {
                            const uint8_t qv =
                                static_cast<uint8_t>(qh[hh] * p3);
                            const int trit =
                                ((static_cast<int>(qv) * 3) >> 8) - 1;
                            sum += static_cast<float>(trit) * x_usm[e0 + hh];
                        }
                    }
                    acc += d * sum;
                }
                out_usm[m] = acc;
            });
    }).wait();
}

template <std::size_t LWS_T>
inline void matvec_ptq1_0_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 128;
    const int bytes_per_row = blocks_per_row * 28;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    const std::size_t global_m =
        ((static_cast<std::size_t>(M) + LWS - 1) / LWS) * LWS;
    sycl::range<2> global(global_m, static_cast<std::size_t>(N));
    sycl::range<2> local(LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                const int n_row = static_cast<int>(it.get_global_id(1));
                if (m >= M || n_row >= N) return;
                const uint8_t pow3[5] = {1, 3, 9, 27, 81};
                const uint8_t* row = w_bytes + m * bytes_per_row;
                const float* x_row = x_usm + static_cast<std::size_t>(n_row) * K;
                float acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* blk = row + b * 28;
                    const uint8_t* qs = blk;
                    const uint8_t* qh = blk + 24;
                    uint16_t d_bits = static_cast<uint16_t>(blk[26])
                                      | (static_cast<uint16_t>(blk[27]) << 8);
                    const float d = bits_to_f32(d_bits);
                    const int x_base = b * 128;
                    float sum = 0.0f;
                    for (int n = 0; n < 5; ++n) {
                        const uint8_t p3 = pow3[n];
                        const int e0 = x_base + n * 16;
                        for (int mm = 0; mm < 16; ++mm) {
                            const uint8_t qv =
                                static_cast<uint8_t>(qs[mm] * p3);
                            const int trit =
                                ((static_cast<int>(qv) * 3) >> 8) - 1;
                            sum += static_cast<float>(trit) * x_row[e0 + mm];
                        }
                    }
                    for (int n = 0; n < 5; ++n) {
                        const uint8_t p3 = pow3[n];
                        const int e0 = x_base + 80 + n * 8;
                        for (int mm = 0; mm < 8; ++mm) {
                            const uint8_t qv =
                                static_cast<uint8_t>(qs[16 + mm] * p3);
                            const int trit =
                                ((static_cast<int>(qv) * 3) >> 8) - 1;
                            sum += static_cast<float>(trit) * x_row[e0 + mm];
                        }
                    }
                    for (int n = 0; n < 4; ++n) {
                        const uint8_t p3 = pow3[n];
                        const int e0 = x_base + 120 + n * 2;
                        for (int hh = 0; hh < 2; ++hh) {
                            const uint8_t qv =
                                static_cast<uint8_t>(qh[hh] * p3);
                            const int trit =
                                ((static_cast<int>(qv) * 3) >> 8) - 1;
                            sum += static_cast<float>(trit) * x_row[e0 + hh];
                        }
                    }
                    acc += d * sum;
                }
                out_usm[static_cast<std::size_t>(n_row) * M + m] = acc;
            });
    }).wait();
}

// Blockwise Prism Hadamard rotation on the GPU: out = (1/sqrt(block))
// * WHT(signs (*) x) per `block`-sized span. One work-group per span,
// butterfly staged in SLM with a barrier per stage — the USM-chain
// companion of the PTQ1_0 matvec (rotate once in device memory, then
// every folded matvec reads the rotated activation without a host
// round-trip).
inline void hadamard_forward_usm_impl(
    sycl::queue& q,
    const float* x_usm,
    const float* signs_usm,
    float* out_usm,
    int n_elems, int block) {
    const int n_blocks = n_elems / block;
    const int lws = block < 256 ? block : 256;
    const int per_thread = block / lws;
    const float inv_sqrt = 1.0f / sycl::sqrt(static_cast<float>(block));
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(block), h);
        h.parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(static_cast<std::size_t>(n_blocks) * lws),
                sycl::range<1>(lws)),
            [=](sycl::nd_item<1> it) {
                const int blk = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const int base = blk * block;
                for (int i = 0; i < per_thread; ++i) {
                    const int e = tid * per_thread + i;
                    slm[e] = x_usm[base + e] * signs_usm[base + e];
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int half = 1; half < block; half <<= 1) {
                    for (int i = 0; i < per_thread; ++i) {
                        const int e = tid * per_thread + i;
                        const int lo = (e / half) * (half << 1) + (e % half);
                        if (e < block / 2) {
                            const int hi = lo + half;
                            const float a = slm[lo];
                            const float bqv = slm[hi];
                            slm[lo] = a + bqv;
                            slm[hi] = a - bqv;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                for (int i = 0; i < per_thread; ++i) {
                    const int e = tid * per_thread + i;
                    out_usm[base + e] = slm[e] * inv_sqrt;
                }
            });
    }).wait();
}

extern "C" {

void rsl_matvec_ptq1_0_packed_f32_usm(rsl_stream* s,
                                      const void* w_bytes_usm,
                                      const float* x_usm,
                                      float* out_usm,
                                      int M, int K,
                                      int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_ptq1_0_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 128) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_ptq1_0_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_ptq1_0_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_ptq1_0_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_ptq1_0_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_ptq1_0_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_ptq1_0_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

void rsl_matvec_ptq1_0_packed_f32_batched_usm(rsl_stream* s,
                                              const void* w_bytes_usm,
                                              const float* x_usm,
                                              float* out_usm,
                                              int M, int K, int N,
                                              int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_ptq1_0_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 128) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_ptq1_0_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_ptq1_0_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_ptq1_0_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_ptq1_0_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_ptq1_0_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_ptq1_0_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

void rsl_hadamard_forward_usm(rsl_stream* s,
                              const float* x_usm,
                              const float* signs_usm,
                              float* out_usm,
                              int n_elems, int block) RSL_FFI_BODY_VOID(
    "rsl_hadamard_forward_usm", {
    if (s == nullptr || x_usm == nullptr || signs_usm == nullptr
        || out_usm == nullptr) {
        return;
    }
    if (n_elems <= 0 || block <= 0 || (n_elems % block) != 0
        || (block & (block - 1)) != 0 || block > 4096) {
        return;
    }
    auto& q = s->q;
    hadamard_forward_usm_impl(q, x_usm, signs_usm, out_usm, n_elems, block);
})

// =========================================================================
// CPU-parity packed matvecs: legacy Q4_0/Q5_0/Q4_1/Q5_1 (block 32), K-quant
// Q2_K/Q3_K/Q8_K (block 256), PrismML PQ2_0 (block 128). Each mirrors the
// CPU scalar reference in `rustllama-kernels-cpu` byte-for-byte (same block
// layout, same per-element decode + accumulation order) so the GPU output
// matches the CPU reference under `doctor --gpu-parity`. Q8_K / PQ2_0 run
// one work-item per output row; Q4_0 / Q5_0 / Q4_1 / Q5_1 / Q2_K / Q3_K the
// sub-group kernel (`RslMmvqGen`). The LWS template argument is kept for the
// FFI's LWS switch.
// =========================================================================
}  // extern "C" — close so we can declare the new-format templates

// ---- Q4_0 (18 bytes / 32 weights: f16 d + 16 packed-nibble bytes) ----
// weight = d * (nibble - 8); low nibble -> x[j], high nibble -> x[j+16].
template <std::size_t LWS_T>
inline void matvec_q4_0_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslLaneQ40>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

// Q4_0 BATCHED (prefill): out[n*M + m] = sum_k dequant(W[m,k]) * X[n,k] on the
// tiled GEMM (`rsl_gemm_tiled<RslDeqQ40>`; 18B/32-block dequant d*(nibble-8)).
template <std::size_t LWS_T>
inline void matvec_q4_0_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqQ40>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

// ---- Q5_0 (22 bytes / 32: f16 d + u32 qh + 16 nibble bytes) ----
// 5-bit signed: value = (nibble | 5th_bit<<4) - 16. The 5th bit for the
// low-nibble weight j is qh bit j; for the high-nibble weight it is bit
// j+16 (matches the CPU `((qh>>j)<<4)&0x10` / `(qh>>(j+12))&0x10` trick).
template <std::size_t LWS_T>
inline void matvec_q5_0_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqQ50>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

// ---- Q4_1 (20 bytes / 32: f16 d + f16 min + 16 nibble bytes) ----
// weight = d * nibble + min (no -8 zero-point; min carries the offset).
template <std::size_t LWS_T>
inline void matvec_q4_1_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqQ41>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

// ---- Q5_1 (24 bytes / 32: f16 d + f16 min + u32 qh + 16 nibble bytes) ----
// weight = d * (nibble | 5th_bit<<4) + min. Same qh bit-selection as Q5_0.
template <std::size_t LWS_T>
inline void matvec_q5_1_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqQ51>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

// ---- Q2_K (84 bytes / 256: 16 scale bytes + 64 qs + f16 d + f16 dmin) ----
// 8 sub-blocks of 32 (two 16-wide halves) traversed as 2 chunks x 4 shifts;
// each 6-bit scale byte packs dl=(sc&0xF) and ml=(sc>>4). weight = dl*q - ml.
template <std::size_t LWS_T>
inline void matvec_q2_k_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqQ2K>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

// ---- Q3_K (110 bytes / 256: 32 hmask + 64 qs + 12 scales + f16 d) ----
// 6-bit scales are unpacked via the KMASK1/KMASK2 shuffle into 16 signed
// scales (biased -32). Each weight = (low2 - (hmask_bit ? 0 : 4)); the
// m_bit walks 1..128 across the two chunks. Mirrors the CPU scalar +
// the on-device `rsl_dequant_q3_k_to_f32_usm` unpack.
template <std::size_t LWS_T>
inline void matvec_q3_k_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    (void)LWS_T;
    rsl_mmvq_run<RslMmvqGen<RslDeqQ3K>>(q, w_bytes_usm, nullptr, x_usm, out_usm, nullptr, M, K, true);
}

// ---- Q8_K (292 bytes / 256: f32 d + 256 i8 qs + 16 i16 bsums) ----
// weight = d * i8. The f32 scale is little-endian (GGUF); bsums unused by
// matvec. NOTE: d is F32 here, not the f16 used by the other formats.
template <std::size_t LWS_T>
inline void matvec_q8_k_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 256;
    const int bytes_per_row = blocks_per_row * 292;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    const std::size_t global =
        ((static_cast<std::size_t>(M) + LWS - 1) / LWS) * LWS;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(LWS)),
            [=](sycl::nd_item<1> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                if (m >= M) return;
                const uint8_t* row = w_bytes + m * bytes_per_row;
                float acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* blk = row + b * 292;
                    const uint32_t d_bits =
                        static_cast<uint32_t>(blk[0])
                        | (static_cast<uint32_t>(blk[1]) << 8)
                        | (static_cast<uint32_t>(blk[2]) << 16)
                        | (static_cast<uint32_t>(blk[3]) << 24);
                    float d;
                    std::memcpy(&d, &d_bits, sizeof(float));
                    const uint8_t* qs = blk + 4;
                    const int x_off = b * 256;
                    for (int j = 0; j < 256; ++j) {
                        const int8_t w_i8 = static_cast<int8_t>(qs[j]);
                        acc += d * static_cast<float>(w_i8) * x_usm[x_off + j];
                    }
                }
                out_usm[m] = acc;
            });
    }).wait();
}

// ---- PQ2_0 (PrismML Bonsai, 34 bytes / 128: f16 d + 32 packed 2-bit) ----
// weight = d * (code - 1), code in [0,3] read low-to-high 2 bits per byte.
template <std::size_t LWS_T>
inline void matvec_pq2_0_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 128;
    const int bytes_per_row = blocks_per_row * 34;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    const std::size_t global =
        ((static_cast<std::size_t>(M) + LWS - 1) / LWS) * LWS;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(LWS)),
            [=](sycl::nd_item<1> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                if (m >= M) return;
                const uint8_t* row = w_bytes + m * bytes_per_row;
                float acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* blk = row + b * 34;
                    const float d = bits_to_f32(static_cast<uint16_t>(blk[0])
                                                | (static_cast<uint16_t>(blk[1]) << 8));
                    const uint8_t* qs = blk + 2;
                    const int x_off = b * 128;
                    // Accumulate in the integer-code domain then scale once
                    // per block: acc += d * sum((code-1) * x).
                    float sum = 0.0f;
                    for (int j = 0; j < 128; ++j) {
                        const int qv = static_cast<int>((qs[j / 4] >> ((j % 4) * 2)) & 0x3) - 1;
                        sum += static_cast<float>(qv) * x_usm[x_off + j];
                    }
                    acc += d * sum;
                }
                out_usm[m] = acc;
            });
    }).wait();
}

// PTQ1_0 gate+up FUSED matvec — one launch, shares x_usm across gate + up.
// Same trit decode as `rsl_matvec_ptq1_0_packed_f32_usm`; d folds per block.
template <std::size_t LWS_T>
inline void matvec_ptq1_0_gate_up_fused_usm_impl(
    sycl::queue& q,
    const void* gate_w_bytes_usm,
    const void* up_w_bytes_usm,
    const float* x_usm,
    float* gate_out_usm,
    float* up_out_usm,
    int M, int K) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 128;
    const int bytes_per_row = blocks_per_row * 28;
    const uint8_t* g_bytes = static_cast<const uint8_t*>(gate_w_bytes_usm);
    const uint8_t* u_bytes = static_cast<const uint8_t*>(up_w_bytes_usm);
    const std::size_t global =
        ((static_cast<std::size_t>(M) + LWS - 1) / LWS) * LWS;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(LWS)),
            [=](sycl::nd_item<1> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                if (m >= M) return;
                const uint8_t pow3[5] = {1, 3, 9, 27, 81};
                const uint8_t* g_row = g_bytes + m * bytes_per_row;
                const uint8_t* u_row = u_bytes + m * bytes_per_row;
                float gate_acc = 0.0f;
                float up_acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* g_blk = g_row + b * 28;
                    const uint8_t* u_blk = u_row + b * 28;
                    const float g_d = bits_to_f32(static_cast<uint16_t>(g_blk[26])
                                                  | (static_cast<uint16_t>(g_blk[27]) << 8));
                    const float u_d = bits_to_f32(static_cast<uint16_t>(u_blk[26])
                                                  | (static_cast<uint16_t>(u_blk[27]) << 8));
                    const int x_base = b * 128;
                    float g_sum = 0.0f;
                    float u_sum = 0.0f;
                    // Chunk 1: qs[0..16], 5 digit stages x 16 lanes.
                    for (int n = 0; n < 5; ++n) {
                        const uint8_t p3 = pow3[n];
                        const int e0 = x_base + n * 16;
                        for (int mm = 0; mm < 16; ++mm) {
                            const float xv = x_usm[e0 + mm];
                            const int gt = ((static_cast<int>(static_cast<uint8_t>(g_blk[mm] * p3)) * 3) >> 8) - 1;
                            const int ut = ((static_cast<int>(static_cast<uint8_t>(u_blk[mm] * p3)) * 3) >> 8) - 1;
                            g_sum += static_cast<float>(gt) * xv;
                            u_sum += static_cast<float>(ut) * xv;
                        }
                    }
                    // Chunk 2: qs[16..24], 5 digit stages x 8 lanes.
                    for (int n = 0; n < 5; ++n) {
                        const uint8_t p3 = pow3[n];
                        const int e0 = x_base + 80 + n * 8;
                        for (int mm = 0; mm < 8; ++mm) {
                            const float xv = x_usm[e0 + mm];
                            const int gt = ((static_cast<int>(static_cast<uint8_t>(g_blk[16 + mm] * p3)) * 3) >> 8) - 1;
                            const int ut = ((static_cast<int>(static_cast<uint8_t>(u_blk[16 + mm] * p3)) * 3) >> 8) - 1;
                            g_sum += static_cast<float>(gt) * xv;
                            u_sum += static_cast<float>(ut) * xv;
                        }
                    }
                    // qh: 2 bytes x 4 digit stages.
                    for (int n = 0; n < 4; ++n) {
                        const uint8_t p3 = pow3[n];
                        const int e0 = x_base + 120 + n * 2;
                        for (int hh = 0; hh < 2; ++hh) {
                            const float xv = x_usm[e0 + hh];
                            const int gt = ((static_cast<int>(static_cast<uint8_t>(g_blk[24 + hh] * p3)) * 3) >> 8) - 1;
                            const int ut = ((static_cast<int>(static_cast<uint8_t>(u_blk[24 + hh] * p3)) * 3) >> 8) - 1;
                            g_sum += static_cast<float>(gt) * xv;
                            u_sum += static_cast<float>(ut) * xv;
                        }
                    }
                    gate_acc += g_d * g_sum;
                    up_acc += u_d * u_sum;
                }
                gate_out_usm[m] = gate_acc;
                up_out_usm[m] = up_acc;
            });
    }).wait();
}

// =========================================================================
// OCP Microscaling (MX) packed matvecs: MXFP4 / MXFP6 / MXFP8 (block 32).
// Each 32-weight block is a run of narrow-float element codes followed by
// one trailing E8M0 (power-of-two) shared-scale byte, so the effective
// weight is `scale * decode(code)`. These mirror the CPU reference in
// rustllama-gguf/src/dequant.rs (dequant_mxfp4/6/8 + the e8m0/e2m1/e3m2/
// e4m3 element helpers) byte-for-byte, so the GPU output matches the CPU
// reference under `doctor --gpu-parity`. Structure is identical to the
// Q4_0/Q5_0/... packed matvecs above — one work-item per output row,
// templated on LWS; only the block byte count (17/25/33) and the per-block
// decode differ.
// =========================================================================

// OCP E8M0 shared-scale byte -> f32. 8-bit biased exponent (bias 127), no
// sign / no mantissa: value = 2^(s - 127), a pure power of two. 0xFF is the
// reserved NaN; 0x00 decodes to the subnormal 2^-127. `ldexp(1,e)` gives an
// exact power of two, matching the CPU `e8m0_to_f32`. Shared by all three.
__attribute__((always_inline))
inline float rsl_mx_e8m0_to_f32(uint8_t s) {
    if (s == 0xFF) return sycl::nan(0u);
    return sycl::ldexp(1.0f, static_cast<int>(s) - 127);
}

// OCP E2M1 4-bit code (MXFP4 element) -> f32. Signed codebook
// {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6} (bits `s ee m`). Mirrors the CPU
// E2M1_CODEBOOK exactly; index 8 is -0.0 like the reference.
__attribute__((always_inline))
inline float rsl_mx_e2m1_to_f32(uint8_t code) {
    const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return lut[code & 0x0F];
}

// OCP E3M2 6-bit code (MXFP6 element) -> f32. 1 sign / 3 exp (bias 3) / 2
// mantissa; every bit pattern is finite (no Inf/NaN). Bits `s eee mm`.
// Mirrors the CPU e3m2_to_f32: subnormal (exp==0) = (mant/4) * 2^-2, else
// (1 + mant/4) * 2^(exp-3).
__attribute__((always_inline))
inline float rsl_mx_e3m2_to_f32(uint8_t c) {
    const bool sign = (c & 0x20) != 0;
    const int exp = (c >> 2) & 0x07;
    const int mant = c & 0x03;
    float val;
    if (exp == 0) {
        val = (static_cast<float>(mant) / 4.0f) * sycl::ldexp(1.0f, -2);
    } else {
        val = (1.0f + static_cast<float>(mant) / 4.0f)
              * sycl::ldexp(1.0f, exp - 3);
    }
    return sign ? -val : val;
}

// OCP E4M3 byte (MXFP8 element) -> f32. 1 sign / 4 exp (bias 7) / 3
// mantissa; exp==0xF & mant==7 is the sole NaN. Mirrors the CPU
// e4m3_to_f32 (== the KV `rsl_flash_e4m3_to_f32` above): subnormal
// (exp==0) = mant * 2^-9, else (1 + mant/8) * 2^(exp-7).
__attribute__((always_inline))
inline float rsl_mx_e4m3_to_f32(uint8_t b) {
    const bool sign = (b & 0x80) != 0;
    const int exp = (b >> 3) & 0x0F;
    const int mant = b & 0x07;
    if (exp == 0x0F && mant == 0x07) return sycl::nan(0u);
    float val;
    if (exp == 0) {
        val = static_cast<float>(mant) * (1.0f / 512.0f);  // mant * 2^-9
    } else {
        val = (1.0f + static_cast<float>(mant) / 8.0f)
              * sycl::ldexp(1.0f, exp - 7);
    }
    return sign ? -val : val;
}

// ---- MXFP4 (17 bytes / 32: 16 packed-nibble bytes + 1 E8M0 scale) ----
// qs[j] packs two E2M1 codes: low nibble -> element 2j, high nibble ->
// element 2j+1. weight = scale * E2M1[nibble]. Matches dequant_mxfp4.
template <std::size_t LWS_T>
inline void matvec_mxfp4_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 32;
    const int bytes_per_row = blocks_per_row * 17;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    const std::size_t global =
        ((static_cast<std::size_t>(M) + LWS - 1) / LWS) * LWS;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(LWS)),
            [=](sycl::nd_item<1> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                if (m >= M) return;
                const uint8_t* row = w_bytes + m * bytes_per_row;
                float acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* blk = row + b * 17;
                    const float scale = rsl_mx_e8m0_to_f32(blk[16]);
                    const int x_off = b * 32;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t byte = blk[j];
                        const float w0 =
                            rsl_mx_e2m1_to_f32(byte & 0x0F) * scale;
                        const float w1 =
                            rsl_mx_e2m1_to_f32((byte >> 4) & 0x0F) * scale;
                        acc += w0 * x_usm[x_off + j * 2];
                        acc += w1 * x_usm[x_off + j * 2 + 1];
                    }
                }
                out_usm[m] = acc;
            });
    }).wait();
}

// ---- MXFP6 (25 bytes / 32: 24-byte E3M2 bitstream + 1 E8M0 scale) ----
// qs is a little-endian bitstream of 32 six-bit E3M2 codes; element j
// occupies bits [6*j, 6*j+6), which for j at a non-multiple of 4 spans
// two adjacent bytes — so we read a 16-bit little-endian window (with a
// zero high byte past the 24-byte code region) and shift out the 6 bits,
// exactly as the CPU dequant_mxfp6. weight = scale * E3M2[code].
template <std::size_t LWS_T>
inline void matvec_mxfp6_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 32;
    const int bytes_per_row = blocks_per_row * 25;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    const std::size_t global =
        ((static_cast<std::size_t>(M) + LWS - 1) / LWS) * LWS;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(LWS)),
            [=](sycl::nd_item<1> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                if (m >= M) return;
                const uint8_t* row = w_bytes + m * bytes_per_row;
                float acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* blk = row + b * 25;   // 24 code bytes ...
                    const float scale = rsl_mx_e8m0_to_f32(blk[24]);  // + scale
                    const int x_off = b * 32;
                    for (int j = 0; j < 32; ++j) {
                        const int bitpos = j * 6;
                        const int byte_idx = bitpos >> 3;   // / 8
                        const int bit_off = bitpos & 7;     // % 8
                        const uint32_t lo = blk[byte_idx];
                        // The last code (j=31) ends exactly on the 24-byte
                        // boundary, so the high byte is only needed when it
                        // lies inside the code region.
                        const uint32_t hi =
                            (byte_idx + 1 < 24)
                                ? static_cast<uint32_t>(blk[byte_idx + 1])
                                : 0u;
                        const uint32_t word = lo | (hi << 8);
                        const uint8_t code =
                            static_cast<uint8_t>((word >> bit_off) & 0x3Fu);
                        acc += rsl_mx_e3m2_to_f32(code) * scale
                               * x_usm[x_off + j];
                    }
                }
                out_usm[m] = acc;
            });
    }).wait();
}

// ---- MXFP8 (33 bytes / 32: 32 E4M3 bytes + 1 E8M0 scale) ----
// One E4M3 byte per element. weight = scale * E4M3[byte]. Matches
// dequant_mxfp8.
template <std::size_t LWS_T>
inline void matvec_mxfp8_packed_f32_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 32;
    const int bytes_per_row = blocks_per_row * 33;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    const std::size_t global =
        ((static_cast<std::size_t>(M) + LWS - 1) / LWS) * LWS;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(LWS)),
            [=](sycl::nd_item<1> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                if (m >= M) return;
                const uint8_t* row = w_bytes + m * bytes_per_row;
                float acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* blk = row + b * 33;
                    const float scale = rsl_mx_e8m0_to_f32(blk[32]);
                    const int x_off = b * 32;
                    for (int j = 0; j < 32; ++j) {
                        acc += rsl_mx_e4m3_to_f32(blk[j]) * scale
                               * x_usm[x_off + j];
                    }
                }
                out_usm[m] = acc;
            });
    }).wait();
}

// =========================================================================
// Batched (prefill) twins of the CPU-parity + MX packed matvecs above. Each
// writes `out[n*M + m]` for input rows `x_usm + n*K`. Q5_0 / Q4_1 / Q5_1 /
// Q2_K / Q3_K run the tiled GEMM (`rsl_gemm_tiled`); the others are an
// N-row lift of their single-row impl (`nd_range<2>`, a work-item per
// (m, n)). These close the prefill CPU-fallback gap for Q5_0/Q4_1/
// Q5_1/Q2_K/Q3_K/Q8_K/PQ2_0/MXFP4/MXFP6/MXFP8 (Q4_0 + Q8_0/Q4_K/Q5_K/Q6_K/
// IQ* already had batched kernels). Validated by the `matvecb:` parity probes.
// =========================================================================

// ---- Q5_0 batched (22 bytes / 32) ----
template <std::size_t LWS_T>
inline void matvec_q5_0_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqQ50>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

// ---- Q4_1 batched (20 bytes / 32) ----
template <std::size_t LWS_T>
inline void matvec_q4_1_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqQ41>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

// ---- Q5_1 batched (24 bytes / 32) ----
template <std::size_t LWS_T>
inline void matvec_q5_1_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqQ51>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

// ---- Q2_K batched (84 bytes / 256) ----
template <std::size_t LWS_T>
inline void matvec_q2_k_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqQ2K>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

// ---- Q3_K batched (110 bytes / 256) ----
template <std::size_t LWS_T>
inline void matvec_q3_k_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqQ3K>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

// ---- Q8_K batched (292 bytes / 256; f32 d) ----
template <std::size_t LWS_T>
inline void matvec_q8_k_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 256;
    const int bytes_per_row = blocks_per_row * 292;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    const std::size_t global_m =
        ((static_cast<std::size_t>(M) + LWS - 1) / LWS) * LWS;
    sycl::range<2> global(global_m, static_cast<std::size_t>(N));
    sycl::range<2> local(LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                const int n = static_cast<int>(it.get_global_id(1));
                if (m >= M || n >= N) return;
                const uint8_t* row = w_bytes + m * bytes_per_row;
                const float* x_row = x_usm + static_cast<std::size_t>(n) * K;
                float acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* blk = row + b * 292;
                    const uint32_t d_bits =
                        static_cast<uint32_t>(blk[0])
                        | (static_cast<uint32_t>(blk[1]) << 8)
                        | (static_cast<uint32_t>(blk[2]) << 16)
                        | (static_cast<uint32_t>(blk[3]) << 24);
                    float d;
                    std::memcpy(&d, &d_bits, sizeof(float));
                    const uint8_t* qs = blk + 4;
                    const int x_off = b * 256;
                    for (int j = 0; j < 256; ++j) {
                        const int8_t w_i8 = static_cast<int8_t>(qs[j]);
                        acc += d * static_cast<float>(w_i8) * x_row[x_off + j];
                    }
                }
                out_usm[static_cast<std::size_t>(n) * M + m] = acc;
            });
    }).wait();
}

// ---- PQ2_0 batched (34 bytes / 128) ----
template <std::size_t LWS_T>
inline void matvec_pq2_0_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 128;
    const int bytes_per_row = blocks_per_row * 34;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    const std::size_t global_m =
        ((static_cast<std::size_t>(M) + LWS - 1) / LWS) * LWS;
    sycl::range<2> global(global_m, static_cast<std::size_t>(N));
    sycl::range<2> local(LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                const int n = static_cast<int>(it.get_global_id(1));
                if (m >= M || n >= N) return;
                const uint8_t* row = w_bytes + m * bytes_per_row;
                const float* x_row = x_usm + static_cast<std::size_t>(n) * K;
                float acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* blk = row + b * 34;
                    const float d = bits_to_f32(static_cast<uint16_t>(blk[0])
                                                | (static_cast<uint16_t>(blk[1]) << 8));
                    const uint8_t* qs = blk + 2;
                    const int x_off = b * 128;
                    float sum = 0.0f;
                    for (int j = 0; j < 128; ++j) {
                        const int qv = static_cast<int>((qs[j / 4] >> ((j % 4) * 2)) & 0x3) - 1;
                        sum += static_cast<float>(qv) * x_row[x_off + j];
                    }
                    acc += d * sum;
                }
                out_usm[static_cast<std::size_t>(n) * M + m] = acc;
            });
    }).wait();
}

// ---- MXFP4 batched (17 bytes / 32) ----
template <std::size_t LWS_T>
inline void matvec_mxfp4_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 32;
    const int bytes_per_row = blocks_per_row * 17;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    const std::size_t global_m =
        ((static_cast<std::size_t>(M) + LWS - 1) / LWS) * LWS;
    sycl::range<2> global(global_m, static_cast<std::size_t>(N));
    sycl::range<2> local(LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                const int n = static_cast<int>(it.get_global_id(1));
                if (m >= M || n >= N) return;
                const uint8_t* row = w_bytes + m * bytes_per_row;
                const float* x_row = x_usm + static_cast<std::size_t>(n) * K;
                float acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* blk = row + b * 17;
                    const float scale = rsl_mx_e8m0_to_f32(blk[16]);
                    const int x_off = b * 32;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t byte = blk[j];
                        const float w0 =
                            rsl_mx_e2m1_to_f32(byte & 0x0F) * scale;
                        const float w1 =
                            rsl_mx_e2m1_to_f32((byte >> 4) & 0x0F) * scale;
                        acc += w0 * x_row[x_off + j * 2];
                        acc += w1 * x_row[x_off + j * 2 + 1];
                    }
                }
                out_usm[static_cast<std::size_t>(n) * M + m] = acc;
            });
    }).wait();
}

// ---- MXFP6 batched (25 bytes / 32) ----
template <std::size_t LWS_T>
inline void matvec_mxfp6_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 32;
    const int bytes_per_row = blocks_per_row * 25;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    const std::size_t global_m =
        ((static_cast<std::size_t>(M) + LWS - 1) / LWS) * LWS;
    sycl::range<2> global(global_m, static_cast<std::size_t>(N));
    sycl::range<2> local(LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                const int n = static_cast<int>(it.get_global_id(1));
                if (m >= M || n >= N) return;
                const uint8_t* row = w_bytes + m * bytes_per_row;
                const float* x_row = x_usm + static_cast<std::size_t>(n) * K;
                float acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* blk = row + b * 25;   // 24 code bytes ...
                    const float scale = rsl_mx_e8m0_to_f32(blk[24]);  // + scale
                    const int x_off = b * 32;
                    for (int j = 0; j < 32; ++j) {
                        const int bitpos = j * 6;
                        const int byte_idx = bitpos >> 3;
                        const int bit_off = bitpos & 7;
                        const uint32_t lo = blk[byte_idx];
                        const uint32_t hi =
                            (byte_idx + 1 < 24)
                                ? static_cast<uint32_t>(blk[byte_idx + 1])
                                : 0u;
                        const uint32_t word = lo | (hi << 8);
                        const uint8_t code =
                            static_cast<uint8_t>((word >> bit_off) & 0x3Fu);
                        acc += rsl_mx_e3m2_to_f32(code) * scale
                               * x_row[x_off + j];
                    }
                }
                out_usm[static_cast<std::size_t>(n) * M + m] = acc;
            });
    }).wait();
}

// ---- MXFP8 batched (33 bytes / 32) ----
template <std::size_t LWS_T>
inline void matvec_mxfp8_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 32;
    const int bytes_per_row = blocks_per_row * 33;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    const std::size_t global_m =
        ((static_cast<std::size_t>(M) + LWS - 1) / LWS) * LWS;
    sycl::range<2> global(global_m, static_cast<std::size_t>(N));
    sycl::range<2> local(LWS, 1);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int m = static_cast<int>(it.get_global_id(0));
                const int n = static_cast<int>(it.get_global_id(1));
                if (m >= M || n >= N) return;
                const uint8_t* row = w_bytes + m * bytes_per_row;
                const float* x_row = x_usm + static_cast<std::size_t>(n) * K;
                float acc = 0.0f;
                for (int b = 0; b < blocks_per_row; ++b) {
                    const uint8_t* blk = row + b * 33;
                    const float scale = rsl_mx_e8m0_to_f32(blk[32]);
                    const int x_off = b * 32;
                    for (int j = 0; j < 32; ++j) {
                        acc += rsl_mx_e4m3_to_f32(blk[j]) * scale
                               * x_row[x_off + j];
                    }
                }
                out_usm[static_cast<std::size_t>(n) * M + m] = acc;
            });
    }).wait();
}

extern "C" {

void rsl_matvec_q4_0_packed_f32_usm(rsl_stream* s,
                                    const void* w_bytes_usm,
                                    const float* x_usm,
                                    float* out_usm,
                                    int M, int K,
                                    int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q4_0_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q4_0_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_q4_0_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_q4_0_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_q4_0_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_q4_0_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_q4_0_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

void rsl_matvec_q4_0_packed_f32_batched_usm(rsl_stream* s,
                                            const void* w_bytes_usm,
                                            const float* x_usm,
                                            float* out_usm,
                                            int M, int K, int N,
                                            int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q4_0_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q4_0_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_q4_0_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_q4_0_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_q4_0_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_q4_0_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_q4_0_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

// Batched (prefill) twins of the CPU-parity + MX packed matvecs. Same wrapper
// shape + LWS-switch as `rsl_matvec_q4_0_packed_f32_batched_usm` above; only
// the impl template, byte layout, and K-divisibility constraint differ.
#define RSL_BATCHED_MATVEC_WRAPPER(FNNAME, IMPL, KMOD)                          \
    void FNNAME(rsl_stream* s, const void* w_bytes_usm, const float* x_usm,     \
                float* out_usm, int M, int K, int N, int lws)                   \
        RSL_FFI_BODY_VOID(#FNNAME, {                                            \
        if (s == nullptr || w_bytes_usm == nullptr || x_usm == nullptr          \
            || out_usm == nullptr) {                                            \
            return;                                                             \
        }                                                                       \
        if (M <= 0 || K <= 0 || N <= 0 || (K % (KMOD)) != 0) {                  \
            return;                                                             \
        }                                                                       \
        auto& q = s->q;                                                         \
        const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;       \
        switch (eff_lws) {                                                      \
            case 16:  IMPL<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break; \
            case 32:  IMPL<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break; \
            case 64:  IMPL<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break; \
            case 128: IMPL<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;\
            case 256: IMPL<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;\
            default:  IMPL<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break; \
        }                                                                       \
    })

RSL_BATCHED_MATVEC_WRAPPER(rsl_matvec_q5_0_packed_f32_batched_usm,
                           matvec_q5_0_packed_f32_batched_usm_impl, 32)
RSL_BATCHED_MATVEC_WRAPPER(rsl_matvec_q4_1_packed_f32_batched_usm,
                           matvec_q4_1_packed_f32_batched_usm_impl, 32)
RSL_BATCHED_MATVEC_WRAPPER(rsl_matvec_q5_1_packed_f32_batched_usm,
                           matvec_q5_1_packed_f32_batched_usm_impl, 32)
RSL_BATCHED_MATVEC_WRAPPER(rsl_matvec_q2_k_packed_f32_batched_usm,
                           matvec_q2_k_packed_f32_batched_usm_impl, 256)
RSL_BATCHED_MATVEC_WRAPPER(rsl_matvec_q3_k_packed_f32_batched_usm,
                           matvec_q3_k_packed_f32_batched_usm_impl, 256)
RSL_BATCHED_MATVEC_WRAPPER(rsl_matvec_q8_k_packed_f32_batched_usm,
                           matvec_q8_k_packed_f32_batched_usm_impl, 256)
RSL_BATCHED_MATVEC_WRAPPER(rsl_matvec_pq2_0_packed_f32_batched_usm,
                           matvec_pq2_0_packed_f32_batched_usm_impl, 128)
RSL_BATCHED_MATVEC_WRAPPER(rsl_matvec_mxfp4_packed_f32_batched_usm,
                           matvec_mxfp4_packed_f32_batched_usm_impl, 32)
RSL_BATCHED_MATVEC_WRAPPER(rsl_matvec_mxfp6_packed_f32_batched_usm,
                           matvec_mxfp6_packed_f32_batched_usm_impl, 32)
RSL_BATCHED_MATVEC_WRAPPER(rsl_matvec_mxfp8_packed_f32_batched_usm,
                           matvec_mxfp8_packed_f32_batched_usm_impl, 32)

#undef RSL_BATCHED_MATVEC_WRAPPER

// OCP Microscaling packed matvecs (block 32; 17/25/33 bytes per block).
// Same wrapper shape + LWS-switch as the Q4_0 entry above; only the impl
// template and byte layout differ. See the MX helpers/impls above.
void rsl_matvec_mxfp4_packed_f32_usm(rsl_stream* s,
                                     const void* w_bytes_usm,
                                     const float* x_usm,
                                     float* out_usm,
                                     int M, int K,
                                     int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_mxfp4_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_mxfp4_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_mxfp4_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_mxfp4_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_mxfp4_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_mxfp4_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_mxfp4_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

void rsl_matvec_mxfp6_packed_f32_usm(rsl_stream* s,
                                     const void* w_bytes_usm,
                                     const float* x_usm,
                                     float* out_usm,
                                     int M, int K,
                                     int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_mxfp6_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_mxfp6_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_mxfp6_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_mxfp6_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_mxfp6_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_mxfp6_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_mxfp6_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

void rsl_matvec_mxfp8_packed_f32_usm(rsl_stream* s,
                                     const void* w_bytes_usm,
                                     const float* x_usm,
                                     float* out_usm,
                                     int M, int K,
                                     int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_mxfp8_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_mxfp8_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_mxfp8_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_mxfp8_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_mxfp8_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_mxfp8_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_mxfp8_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

void rsl_matvec_q5_0_packed_f32_usm(rsl_stream* s,
                                    const void* w_bytes_usm,
                                    const float* x_usm,
                                    float* out_usm,
                                    int M, int K,
                                    int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q5_0_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q5_0_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_q5_0_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_q5_0_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_q5_0_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_q5_0_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_q5_0_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

void rsl_matvec_q4_1_packed_f32_usm(rsl_stream* s,
                                    const void* w_bytes_usm,
                                    const float* x_usm,
                                    float* out_usm,
                                    int M, int K,
                                    int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q4_1_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q4_1_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_q4_1_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_q4_1_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_q4_1_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_q4_1_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_q4_1_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

void rsl_matvec_q5_1_packed_f32_usm(rsl_stream* s,
                                    const void* w_bytes_usm,
                                    const float* x_usm,
                                    float* out_usm,
                                    int M, int K,
                                    int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q5_1_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 32) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q5_1_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_q5_1_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_q5_1_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_q5_1_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_q5_1_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_q5_1_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

void rsl_matvec_q2_k_packed_f32_usm(rsl_stream* s,
                                    const void* w_bytes_usm,
                                    const float* x_usm,
                                    float* out_usm,
                                    int M, int K,
                                    int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q2_k_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q2_k_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_q2_k_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_q2_k_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_q2_k_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_q2_k_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_q2_k_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

void rsl_matvec_q3_k_packed_f32_usm(rsl_stream* s,
                                    const void* w_bytes_usm,
                                    const float* x_usm,
                                    float* out_usm,
                                    int M, int K,
                                    int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q3_k_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q3_k_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_q3_k_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_q3_k_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_q3_k_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_q3_k_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_q3_k_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

void rsl_matvec_q8_k_packed_f32_usm(rsl_stream* s,
                                    const void* w_bytes_usm,
                                    const float* x_usm,
                                    float* out_usm,
                                    int M, int K,
                                    int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q8_k_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q8_k_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_q8_k_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_q8_k_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_q8_k_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_q8_k_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_q8_k_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

void rsl_matvec_pq2_0_packed_f32_usm(rsl_stream* s,
                                     const void* w_bytes_usm,
                                     const float* x_usm,
                                     float* out_usm,
                                     int M, int K,
                                     int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_pq2_0_packed_f32_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 128) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_pq2_0_packed_f32_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 32:  matvec_pq2_0_packed_f32_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 64:  matvec_pq2_0_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 128: matvec_pq2_0_packed_f32_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        case 256: matvec_pq2_0_packed_f32_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
        default:  matvec_pq2_0_packed_f32_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K); break;
    }
})

void rsl_matvec_ptq1_0_gate_up_fused_usm(rsl_stream* s,
                                         const void* gate_w_bytes_usm,
                                         const void* up_w_bytes_usm,
                                         const float* x_usm,
                                         float* gate_out_usm,
                                         float* up_out_usm,
                                         int M, int K,
                                         int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_ptq1_0_gate_up_fused_usm", {
    if (s == nullptr || gate_w_bytes_usm == nullptr || up_w_bytes_usm == nullptr
        || x_usm == nullptr || gate_out_usm == nullptr || up_out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 128) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_ptq1_0_gate_up_fused_usm_impl<16>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 32:  matvec_ptq1_0_gate_up_fused_usm_impl<32>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 64:  matvec_ptq1_0_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 128: matvec_ptq1_0_gate_up_fused_usm_impl<128>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        case 256: matvec_ptq1_0_gate_up_fused_usm_impl<256>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
        default:  matvec_ptq1_0_gate_up_fused_usm_impl<64>(q, gate_w_bytes_usm, up_w_bytes_usm, x_usm, gate_out_usm, up_out_usm, M, K); break;
    }
})

// USM-resident Q5_K_M packed matvec — batched over N input rows.
// See `rsl_matvec_q5_k_packed_f32_usm` for the super-block layout.
}  // extern "C" — temporary close for the Q5_K batched template

template <std::size_t LWS_T>
inline void matvec_q5_k_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqQ5K>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

extern "C" {

void rsl_matvec_q5_k_packed_f32_batched_usm(rsl_stream* s,
                                            const void* w_bytes_usm,
                                            const float* x_usm,
                                            float* out_usm,
                                            int M, int K, int N,
                                            int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q5_k_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q5_k_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_q5_k_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_q5_k_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_q5_k_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_q5_k_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_q5_k_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

// USM-resident Q6_K packed matvec — batched over N input rows.
// See `rsl_matvec_q6_k_packed_f32_usm` for the super-block layout.
}  // extern "C" — temporary close for the Q6_K batched template

template <std::size_t LWS_T>
inline void matvec_q6_k_packed_f32_batched_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* x_usm,
    float* out_usm,
    int M, int K, int N) {
    (void)LWS_T;
    rsl_gemm_tiled<RslDeqQ6K>(q, w_bytes_usm, x_usm, out_usm, M, K, N);
}

extern "C" {

void rsl_matvec_q6_k_packed_f32_batched_usm(rsl_stream* s,
                                            const void* w_bytes_usm,
                                            const float* x_usm,
                                            float* out_usm,
                                            int M, int K, int N,
                                            int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q6_k_packed_f32_batched_usm", {
    if (s == nullptr || w_bytes_usm == nullptr
        || x_usm == nullptr || out_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || N <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? static_cast<int>(RSL_LWS) : lws;
    switch (eff_lws) {
        case 16:  matvec_q6_k_packed_f32_batched_usm_impl<16>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 32:  matvec_q6_k_packed_f32_batched_usm_impl<32>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 64:  matvec_q6_k_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 128: matvec_q6_k_packed_f32_batched_usm_impl<128>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        case 256: matvec_q6_k_packed_f32_batched_usm_impl<256>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
        default:  matvec_q6_k_packed_f32_batched_usm_impl<64>(q, w_bytes_usm, x_usm, out_usm, M, K, N); break;
    }
})

// USM-resident F16 GEMM. Same naive tiled algorithm as
// `rsl_gemm_f16` but operating directly on USM pointers — no
// internal alloc/copy. Use M=1 (row × matrix) or N=1 (matvec)
// for the engine's projection call sites.
void rsl_gemm_f16_usm(rsl_stream* s,
                      const uint16_t* a_usm,
                      const uint16_t* b_usm,
                      uint16_t* c_usm,
                      int M, int N, int K,
                      int lda, int ldb, int ldc) RSL_FFI_BODY_VOID("rsl_gemm_f16_usm", {
    if (s == nullptr || a_usm == nullptr || b_usm == nullptr || c_usm == nullptr) {
        return;
    }
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    constexpr int TILE = 16;
    auto& q = s->q;
    const int M_tiles = (M + TILE - 1) / TILE;
    const int N_tiles = (N + TILE - 1) / TILE;
    sycl::range<2> global(M_tiles * TILE, N_tiles * TILE);
    sycl::range<2> local(TILE, TILE);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int row = static_cast<int>(it.get_global_id(0));
                const int col = static_cast<int>(it.get_global_id(1));
                if (row >= M || col >= N) {
                    return;
                }
                float acc = 0.0f;
                for (int p = 0; p < K; ++p) {
                    const uint16_t a_bits = a_usm[row * lda + p];
                    const uint16_t b_bits = b_usm[p * ldb + col];
                    acc += bits_to_f32(a_bits) * bits_to_f32(b_bits);
                }
                c_usm[row * ldc + col] = f32_to_bits(acc);
            });
    }).wait();
})

// USM-resident half-split RoPE. In-place on `qk_usm` —
// `inv_freq_usm` is read-only. Each work-item handles one (head, j)
// pair where j ∈ [0, head_dim/2); writes both `qk[base + j]` and
// `qk[base + j + half]`.
void rsl_rope_usm(rsl_stream* s,
                  uint16_t* qk_usm, int n_heads, int head_dim, int pos,
                  const uint16_t* inv_freq_usm) RSL_FFI_BODY_VOID("rsl_rope_usm", {
    if (s == nullptr || qk_usm == nullptr || inv_freq_usm == nullptr) return;
    if (n_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0) return;
    auto& q = s->q;
    const int half = head_dim / 2;
    const int total = n_heads * half;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(total)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int flat = static_cast<int>(it.get_global_id(0));
            if (flat >= total) return;
            const int head = flat / half;
            const int j = flat % half;
            const float freq = bits_to_f32(inv_freq_usm[j]);
            const float angle = static_cast<float>(pos) * freq;
            const float c = sycl::cos(angle);
            const float si = sycl::sin(angle);
            const int base = head * head_dim;
            const float x0 = bits_to_f32(qk_usm[base + j]);
            const float x1 = bits_to_f32(qk_usm[base + j + half]);
            qk_usm[base + j] = f32_to_bits(x0 * c - x1 * si);
            qk_usm[base + j + half] = f32_to_bits(x0 * si + x1 * c);
        });
    }).wait();
})

// USM-resident SwiGLU. One work-item per element; reads x[i] and
// y[i] from USM, writes silu(x) * y to out[i].
void rsl_silu_mul_usm(rsl_stream* s,
                      const uint16_t* x_usm, const uint16_t* y_usm,
                      uint16_t* out_usm, int n) RSL_FFI_BODY_VOID("rsl_silu_mul_usm", {
    if (s == nullptr || x_usm == nullptr || y_usm == nullptr || out_usm == nullptr) return;
    if (n <= 0) return;
    auto& q = s->q;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(static_cast<std::size_t>(n))),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int i = static_cast<int>(it.get_global_id(0));
            if (i >= n) return;
            const float xv = bits_to_f32(x_usm[i]);
            const float yv = bits_to_f32(y_usm[i]);
            const float silu = xv / (1.0f + sycl::exp(-xv));
            out_usm[i] = f32_to_bits(silu * yv);
        });
    }).wait();
})

// F32-precision twin of `rsl_silu_mul_usm` (F2). `out[i] = silu(x[i]) * y[i]`
// with f32 USM in/out — no f16 round-trip of the SwiGLU activation.
void rsl_silu_mul_f32_usm(rsl_stream* s,
                          const float* x_usm, const float* y_usm,
                          float* out_usm, int n) RSL_FFI_BODY_VOID("rsl_silu_mul_f32_usm", {
    if (s == nullptr || x_usm == nullptr || y_usm == nullptr || out_usm == nullptr) return;
    if (n <= 0) return;
    auto& q = s->q;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(static_cast<std::size_t>(n))),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int i = static_cast<int>(it.get_global_id(0));
            if (i >= n) return;
            const float xv = x_usm[i];
            const float yv = y_usm[i];
            const float silu = xv / (1.0f + sycl::exp(-xv));
            out_usm[i] = silu * yv;
        });
    }).wait();
})

// P17: the Gated-DeltaNet chunked prefill on the device — the CUDA kernels' design
// (rsl_cuda.cu, "The chunked delta rule"): chunks of RSL_DR_L = 32 rows in the UT / WY
// form. In a chunk, with Γ_i = Π_{s<=i} g_s counted from its first row,
// A_ij = b_i (Γ_i/Γ_j) k_i·k_j (j < i), T = (I + A)^-1, Tb = T diag(b),
// P_ij = (Γ_i/Γ_j) q_i·k_j (j <= i), Mb = P Tb and S0 the state entering the chunk:
//   U  = Tb V - W S0,           W  = Tb diag(Γ) K      (the rows written into the state)
//   O  = Q~ S0 + Mb V,          Q~ = diag(Γ) Q - Mb diag(Γ) K
//   S1 = Γ_L S0 + K~^T U,       K~_j = (Γ_L/Γ_j) k_j
// rsl_dr_prep computes W, Q~, K~, Tb, Mb and Γ_L of every (chunk, v head) at once, a
// work-group each; rsl_dr_scan carries S over the chunks, a work-group a (v head, 32 state
// columns) holding them in SLM. Pad rows past `n` (b = 0, g = 1, q = k = v = 0) add
// nothing; float summation order is all that differs from the per-row recurrence. It
// replaced a port that ran each head's whole recurrence on ONE work-item. Key dims 64 /
// 128, value dims a multiple of 32.
#define RSL_DR_L 32
extern "C++" {
template <int QK> struct RslDr {
    static constexpr int L = RSL_DR_L;
    // Per (chunk, v head): W^T [QK][L], Q~^T [QK][L], K~ [L][QK], Tb [L][L], Mb [L][L], Γ_L.
    static constexpr int WT = 0, QT = QK * L, KD = 2 * QK * L, TB = 3 * QK * L,
                         MB = 3 * QK * L + L * L, GE = 3 * QK * L + 2 * L * L,
                         PER = 3 * QK * L + 2 * L * L + 4;
};

// Where the chunked delta rule reads and writes: element e of head h's row t at base +
// head * hs + t * ts + e — q / k for key head h % n_qk, v / o for v head h — and alpha /
// beta one float at base + h * a_hs + t * a_ts. RAW (ssm_a set; a hybrid forward's conv'd
// rows): alpha / beta are the projections (log decay ssm_a softplus(alpha + dt_bias), gate
// sigmoid(beta)) and q / k are l2-normed here, q times 1/sqrt(QK). PRE (ssm_a null; the
// host forward's head-major packing): alpha is the log decay, beta the gate, q / k normed
// already.
struct RslDrIO {
    const float *q, *k, *v, *alpha, *beta, *ssm_a, *dt_bias;
    float *o;
    long long qk_hs, qk_ts, v_hs, v_ts, a_hs, a_ts, o_hs, o_ts;
    int n_qk;
};

template <int QK>
static sycl::event rsl_dr_prep(sycl::queue &q, const RslDrIO io, float *scr, int n, int n_v) {
    using D = RslDr<QK>;
    constexpr int L = RSL_DR_L, QP = QK + 4, LP = L + 1, NT = 128;
    const int nch = (n + L - 1) / L;
    return q.submit([&](sycl::handler &h) {
        // k rows then q rows ([L][QP] each); A then P ([L][LP] each); lg, G, Γ, b.
        sycl::local_accessor<float, 1> KQ(sycl::range<1>(2 * L * QP), h);
        sycl::local_accessor<float, 1> AP(sycl::range<1>(2 * L * LP), h);
        sycl::local_accessor<float, 1> SC(sycl::range<1>(4 * L), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_v, (size_t)nch * NT),
                              sycl::range<2>(1, NT)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto grp = it.get_group();
                auto sg = it.get_sub_group();
                const int hh = (int)it.get_group(0), c = (int)it.get_group(1);
                const int tid = (int)it.get_local_id(1);
                const int kh = hh % io.n_qk, r0 = c * L;
                const int nr = (n - r0 < L) ? n - r0 : L;
                const bool raw = io.ssm_a != nullptr;
                constexpr int QO = L * QP, PO = L * LP, GO = L, EO = 2 * L, BO = 3 * L;
                float *out = scr + ((size_t)c * n_v + hh) * D::PER;
                // a row's log decay and gate (as the per-row kernels)
                if (tid < L) {
                    float lg = 0.0f, b = 0.0f;
                    if (tid < nr) {
                        const long long ai =
                            (long long)hh * io.a_hs + (long long)(r0 + tid) * io.a_ts;
                        if (raw) {
                            const float av = io.alpha[ai] + io.dt_bias[hh];
                            const float sp = av > 20.0f ? av
                                             : (av < -20.0f ? sycl::exp(av)
                                                            : sycl::log(1.0f + sycl::exp(av)));
                            lg = io.ssm_a[hh] * sp;
                            const float bv = io.beta[ai];
                            b = bv >= 0.0f ? 1.0f / (1.0f + sycl::exp(-bv))
                                           : sycl::exp(bv) / (1.0f + sycl::exp(bv));
                        } else {
                            lg = io.alpha[ai];
                            b = io.beta[ai];
                        }
                    }
                    SC[tid] = lg;
                    SC[BO + tid] = b;
                }
                // q and k rows, four work-items a row; RAW: l2-normed (eps 1e-6), q times
                // 1/sqrt(QK). Staged raw, then scaled in place by the row's own items.
                {
                    const int i = tid >> 2, part = tid & 3;
                    const int ri = r0 + (i < nr ? i : nr - 1);
                    const long long ro = (long long)kh * io.qk_hs + (long long)ri * io.qk_ts;
                    float sq = 0.0f, sk = 0.0f;
                    for (int e = part; e < QK; e += 4) {
                        const float qv = i < nr ? io.q[ro + e] : 0.0f;
                        const float kv = i < nr ? io.k[ro + e] : 0.0f;
                        KQ[QO + i * QP + e] = qv;
                        KQ[i * QP + e] = kv;
                        sq += qv * qv;
                        sk += kv * kv;
                    }
                    sq += sycl::permute_group_by_xor(sg, sq, 1);
                    sq += sycl::permute_group_by_xor(sg, sq, 2);
                    sk += sycl::permute_group_by_xor(sg, sk, 1);
                    sk += sycl::permute_group_by_xor(sg, sk, 2);
                    if (raw) {
                        const float qi = 1.0f / sycl::sqrt(sq + 1e-6f) *
                                         (1.0f / sycl::sqrt((float)QK));
                        const float ki = 1.0f / sycl::sqrt(sk + 1e-6f);
                        for (int e = part; e < QK; e += 4) {
                            KQ[QO + i * QP + e] *= qi;
                            KQ[i * QP + e] *= ki;
                        }
                    }
                }
                sycl::group_barrier(grp);
                // the inclusive scan of the log decay
                if (tid < L) {
                    float s = 0.0f;
                    for (int j = 0; j <= tid; ++j) s += SC[j];
                    SC[GO + tid] = s;
                    SC[EO + tid] = sycl::exp(s);
                }
                sycl::group_barrier(grp);
                // A and P: a work-item 8 entries of each, row i = tid / 4, columns
                // tid % 4 + 4 m
                {
                    const int i = tid >> 2, j0 = tid & 3;
                    float ak[8], aq[8];
#pragma unroll
                    for (int m = 0; m < 8; ++m) ak[m] = aq[m] = 0.0f;
                    for (int e = 0; e < QK; ++e) {
                        const float ki = KQ[i * QP + e], qi = KQ[QO + i * QP + e];
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            const float kj = KQ[(j0 + 4 * m) * QP + e];
                            ak[m] += ki * kj;
                            aq[m] += qi * kj;
                        }
                    }
                    const float gi = SC[GO + i], bi = SC[BO + i];
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const int j = j0 + 4 * m;
                        const float dec = sycl::exp(sycl::fmin(gi - SC[GO + j], 0.0f));
                        AP[i * LP + j] = j < i ? bi * dec * ak[m] : 0.0f;
                        AP[PO + i * LP + j] = j <= i ? dec * aq[m] : 0.0f;
                    }
                }
                sycl::group_barrier(grp);
                // T = (I + A)^-1 by forward substitution, item c < L its column c:
                // T_ic = -Σ_{j<i} A_ij T_jc (T_cc = 1, T_jc = 0 for j < c).
                float t[L];
                if (tid < L) {
#pragma unroll
                    for (int i = 0; i < L; ++i) {
                        float acc = 0.0f;
#pragma unroll
                        for (int j = 0; j < i; ++j) acc += AP[i * LP + j] * t[j];
                        t[i] = i == tid ? 1.0f : (i < tid ? 0.0f : -acc);
                    }
                }
                sycl::group_barrier(grp);
                if (tid < L) {
#pragma unroll
                    for (int i = 0; i < L; ++i) AP[i * LP + tid] = t[i];
                }
                sycl::group_barrier(grp);
                // Mb = P T diag(b) and Tb = T diag(b) out; A, P become the W / Q~
                // coefficients Tb diag(Γ) and Mb diag(Γ).
                {
                    const int i = tid >> 2, j0 = tid & 3;
                    float mt[8], tt[8];
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const int cc = j0 + 4 * m;
                        float acc = 0.0f;
                        for (int j = 0; j < L; ++j) acc += AP[PO + i * LP + j] * AP[j * LP + cc];
                        const float bc = SC[BO + cc];
                        mt[m] = acc * bc;
                        tt[m] = AP[i * LP + cc] * bc;
                        out[D::TB + i * L + cc] = tt[m];
                        out[D::MB + i * L + cc] = mt[m];
                    }
                    sycl::group_barrier(grp);
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const int cc = j0 + 4 * m;
                        const float ec = SC[EO + cc];
                        AP[i * LP + cc] = tt[m] * ec;
                        AP[PO + i * LP + cc] = mt[m] * ec;
                    }
                }
                sycl::group_barrier(grp);
                // W and Q~ (stored transposed): a work-item a (column, matrix)
                for (int x = tid; x < 2 * QK; x += NT) {
                    const int e = x % QK;
                    const bool isq = x >= QK;
                    const int co = isq ? PO : 0;
                    float *dst = out + (isq ? D::QT : D::WT) + (size_t)e * L;
                    for (int i = 0; i < L; ++i) {
                        float a = 0.0f;
                        for (int j = 0; j <= i; ++j) a += AP[co + i * LP + j] * KQ[j * QP + e];
                        dst[i] = isq ? SC[EO + i] * KQ[QO + i * QP + e] - a : a;
                    }
                }
                // K~
                const float gl = SC[GO + L - 1];
                for (int idx = tid; idx < L * QK; idx += NT) {
                    const int j = idx / QK, e = idx % QK;
                    out[D::KD + idx] = sycl::exp(gl - SC[GO + j]) * KQ[j * QP + e];
                }
                if (tid == 0) out[D::GE] = sycl::exp(gl);
            });
    });
}

// A work-group a (v head, 32 state columns), the columns' state in SLM. A chunk:
//   X = W S, Y = Q~ S          (64 x 32 outputs, a work-item a 4x4 tile)
//   U = Tb V - X, O = Y + Mb V (the W-row items take U, the Q~-row items O)
//   S = Γ_L S + K~^T U         (a work-item a (row, 16 columns))
template <int QK>
static sycl::event rsl_dr_scan(sycl::queue &q, sycl::event dep, const RslDrIO io,
                               const float *scr, float *S, int n, int n_v, int VD) {
    using D = RslDr<QK>;
    constexpr int L = RSL_DR_L, VC = 32, SP = VC + 1, NT = 128, R = 4;
    static_assert(2 * L * VC == NT * 4 * R, "the [W; Q~] tile covers 2L x VC");
    const int nch = (n + L - 1) / L;
    return q.submit([&](sycl::handler &h) {
        h.depends_on(dep);
        sycl::local_accessor<float, 1> Ss(sycl::range<1>(QK * SP), h);
        sycl::local_accessor<float, 1> Vs(sycl::range<1>(L * SP), h);
        sycl::local_accessor<float, 1> Us(sycl::range<1>(L * SP), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_v, (size_t)(VD / VC) * NT),
                              sycl::range<2>(1, NT)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto grp = it.get_group();
                const int hh = (int)it.get_group(0), c0 = (int)it.get_group(1) * VC;
                const int tid = (int)it.get_local_id(1);
                const float *vh = io.v + (long long)hh * io.v_hs + c0;
                float *oh = io.o + (long long)hh * io.o_hs + c0;
                float *Sh = S + (size_t)hh * QK * VD + c0;
                for (int idx = tid; idx < QK * VC; idx += NT) {
                    const int r = idx / VC, j = idx % VC;
                    Ss[r * SP + j] = Sh[(size_t)r * VD + j];
                }
                const int cg = tid & 7, row0 = (tid >> 3) * R;
                const bool is_q = row0 >= L;
                const int lr0 = is_q ? row0 - L : row0;
                for (int c = 0; c < nch; ++c) {
                    const float *pc = scr + ((size_t)c * n_v + hh) * D::PER;
                    const int r0 = c * L, nr = (n - r0 < L) ? n - r0 : L;
                    for (int idx = tid; idx < L * VC; idx += NT) {
                        const int i = idx / VC, j = idx % VC;
                        Vs[i * SP + j] = i < nr ? vh[(long long)(r0 + i) * io.v_ts + j] : 0.0f;
                    }
                    sycl::group_barrier(grp);
                    float acc[R][4];
#pragma unroll
                    for (int a = 0; a < R; ++a)
#pragma unroll
                        for (int b = 0; b < 4; ++b) acc[a][b] = 0.0f;
                    const float *mt = pc + (is_q ? D::QT : D::WT) + lr0;
                    for (int r = 0; r < QK; ++r) {
                        const float s0 = Ss[r * SP + cg * 4], s1 = Ss[r * SP + cg * 4 + 1],
                                    s2 = Ss[r * SP + cg * 4 + 2], s3 = Ss[r * SP + cg * 4 + 3];
                        const float *mr = mt + (size_t)r * L;
#pragma unroll
                        for (int a = 0; a < R; ++a) {
                            const float m = mr[a];
                            acc[a][0] += m * s0;
                            acc[a][1] += m * s1;
                            acc[a][2] += m * s2;
                            acc[a][3] += m * s3;
                        }
                    }
                    // + Tb V (negating X) or + Mb V
                    const float *cm = pc + (is_q ? D::MB : D::TB);
#pragma unroll
                    for (int a = 0; a < R; ++a) {
                        const int i = lr0 + a;
                        float tv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int j = 0; j <= i; ++j) {
                            const float cf = cm[i * L + j];
#pragma unroll
                            for (int b = 0; b < 4; ++b) tv[b] += cf * Vs[j * SP + cg * 4 + b];
                        }
                        if (is_q) {
                            if (i < nr) {
#pragma unroll
                                for (int b = 0; b < 4; ++b)
                                    oh[(long long)(r0 + i) * io.o_ts + cg * 4 + b] =
                                        acc[a][b] + tv[b];
                            }
                        } else {
#pragma unroll
                            for (int b = 0; b < 4; ++b) Us[i * SP + cg * 4 + b] = tv[b] - acc[a][b];
                        }
                    }
                    sycl::group_barrier(grp);
                    // S = Γ_L S + K~^T U (the next chunk's first barrier orders these
                    // stores before its reads)
                    const float ge = pc[D::GE];
                    const float *kd = pc + D::KD;
                    for (int x = tid; x < 2 * QK; x += NT) {
                        const int r = x % QK, j0 = (x / QK) * 16;
                        float sv[16];
#pragma unroll
                        for (int j = 0; j < 16; ++j) sv[j] = Ss[r * SP + j0 + j] * ge;
                        for (int i = 0; i < L; ++i) {
                            const float kv = kd[(size_t)i * QK + r];
#pragma unroll
                            for (int j = 0; j < 16; ++j) sv[j] += kv * Us[i * SP + j0 + j];
                        }
#pragma unroll
                        for (int j = 0; j < 16; ++j) Ss[r * SP + j0 + j] = sv[j];
                    }
                }
                sycl::group_barrier(grp);
                for (int idx = tid; idx < QK * VC; idx += NT) {
                    const int r = idx / VC, j = idx % VC;
                    Sh[(size_t)r * VD + j] = Ss[r * SP + j];
                }
            });
    });
}

// Scratch floats the chunked delta rule needs for `n` rows (0 where it does not apply).
static long long rsl_dr_floats(int n, int n_v, int QK) {
    if (n <= 0 || n_v <= 0 || (QK != 64 && QK != 128)) return 0;
    const long long per = QK == 64 ? RslDr<64>::PER : RslDr<128>::PER;
    return (long long)((n + RSL_DR_L - 1) / RSL_DR_L) * n_v * per;
}

// Both kernels over `n` rows of `n_v` heads (`scr` holding rsl_dr_floats); false where the
// shape does not fit (nothing submitted).
static bool rsl_dr_launch(sycl::queue &q, const RslDrIO &io, float *S, int n, int n_v, int QK,
                          int VD, float *scr, sycl::event *done) {
    if (n <= 0 || n_v <= 0 || io.n_qk <= 0 || (QK != 64 && QK != 128) || VD <= 0 ||
        (VD % 32) != 0 || scr == nullptr)
        return false;
    if (QK == 128) {
        const sycl::event e = rsl_dr_prep<128>(q, io, scr, n, n_v);
        *done = rsl_dr_scan<128>(q, e, io, scr, S, n, n_v, VD);
    } else {
        const sycl::event e = rsl_dr_prep<64>(q, io, scr, n, n_v);
        *done = rsl_dr_scan<64>(q, e, io, scr, S, n, n_v, VD);
    }
    return true;
}
}  // extern "C++"

// The host forward's chunked prefill (the PRE form). Layouts (f32 USM, head-major;
// H = n_heads, T = seq_len, QK = head_qk_dim, VD = head_v_dim):
//   q_usm      [H][T][QK]   query rows (caller L2-norms + q-scales)
//   k_usm      [H][T][QK]   key rows   (caller L2-norms)
//   v_usm      [H][T][VD]   value rows
//   g_usm      [H][T]       log decay (<= 0 for this arch)
//   beta_usm   [H][T]       gate (already sigmoid'd)
//   state_usm  [H][QK][VD]  recurrent state, IN and OUT
//   out_usm    [H][T][VD]   outputs (written)
// `chunk_len` is not read: the device chunks are RSL_DR_L rows (the length only moves float
// rounding). A shape the kernels do not take (QK not 64 / 128, VD % 32 != 0) is an error, so
// the caller runs its CPU path.
void rsl_delta_net_chunk_f32_usm(
    rsl_stream* s,
    const float* q_usm,
    const float* k_usm,
    const float* v_usm,
    const float* g_usm,
    const float* beta_usm,
    float* state_usm,
    float* out_usm,
    int n_heads,
    int seq_len,
    int head_qk_dim,
    int head_v_dim,
    int chunk_len
) RSL_FFI_BODY_VOID("rsl_delta_net_chunk_f32_usm", {
    (void)chunk_len;
    if (s == nullptr || q_usm == nullptr || k_usm == nullptr || v_usm == nullptr
        || g_usm == nullptr || beta_usm == nullptr || state_usm == nullptr
        || out_usm == nullptr) return;
    if (n_heads <= 0 || seq_len <= 0 || head_qk_dim <= 0 || head_v_dim <= 0) return;
    const int H = n_heads, T = seq_len, QK = head_qk_dim, VD = head_v_dim;
    const long long nscr = rsl_dr_floats(T, H, QK);
    if (nscr == 0 || (VD % 32) != 0)
        throw std::runtime_error("delta_net_chunk: key dim not 64 / 128 or value dim not a "
                                 "multiple of 32");
    auto& q = s->q;
    float* scr = sycl::malloc_device<float>((size_t)nscr, q);
    if (scr == nullptr) throw std::runtime_error("delta_net_chunk: scratch USM alloc failed");
    RslDrIO io;
    io.q = q_usm;
    io.k = k_usm;
    io.v = v_usm;
    io.alpha = g_usm;
    io.beta = beta_usm;
    io.ssm_a = nullptr;
    io.dt_bias = nullptr;
    io.o = out_usm;
    io.qk_hs = (long long)T * QK;
    io.qk_ts = QK;
    io.v_hs = (long long)T * VD;
    io.v_ts = VD;
    io.a_hs = T;
    io.a_ts = 1;
    io.o_hs = (long long)T * VD;
    io.o_ts = VD;
    io.n_qk = H;
    sycl::event done;
    const bool ok = rsl_dr_launch(q, io, state_usm, T, H, QK, VD, scr, &done);
    if (ok) done.wait();
    sycl::free(scr, q);
    if (!ok) throw std::runtime_error("delta_net_chunk: shape not taken");
})

// G2: KV-cache Q8_0 quantize-on-store. Reads f32 activations laid out
// as `[n_new][n_kv_heads][head_dim]` contiguous, writes i8 quantized
// bytes + per-row f32 scales into the strided KV-cache layout
// `[n_kv_heads][max_ctx][head_dim]`. Replaces the CPU
// `quantize_row_q8_0` loop in the prefill/decode paths when KV cache
// is USM-resident (the `kv:usm` verdict; was `RUSTLLAMA_USM_KV`).
//
// Per-row algorithm matches `quantize_row_q8_0` exactly:
//   max_abs = max(|src[i]|)
//   if max_abs == 0: q[i] = 0 for all i, scale = 1.0
//   else: scale = max_abs/127, inv = 1/scale
//         q[i] = clamp(round(src[i] * inv), -128, 127)
//
// 2D dispatch: (n_new, n_kv_heads). Each work-item handles one
// (i, h) pair → one full row of `head_dim` weights.
void rsl_kv_quantize_q8_0_store_usm(
    rsl_stream* s,
    const float* src_usm,      // [n_new × n_kv_heads × head_dim] f32
    int8_t* q_dst_usm,         // [n_kv_heads × max_ctx × head_dim] i8 KV cache
    float* scales_dst_usm,     // [n_kv_heads × max_ctx] f32 KV scales
    int n_new,
    int n_kv_heads,
    int head_dim,
    int max_ctx,
    int kv_len_base
) RSL_FFI_BODY_VOID("rsl_kv_quantize_q8_0_store_usm", {
    if (s == nullptr || src_usm == nullptr || q_dst_usm == nullptr || scales_dst_usm == nullptr) return;
    if (n_new <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0) return;
    auto& q = s->q;
    sycl::range<2> global(
        static_cast<std::size_t>(n_new),
        static_cast<std::size_t>(n_kv_heads));
    q.submit([&](sycl::handler& h) {
        h.parallel_for(global, [=](sycl::id<2> id) {
            const int i = static_cast<int>(id[0]);
            const int hd_h = static_cast<int>(id[1]);
            const int pos_i = kv_len_base + i;
            const int row_idx = hd_h * max_ctx + pos_i;
            const float* src = src_usm + (i * n_kv_heads + hd_h) * head_dim;
            int8_t* qdst = q_dst_usm + row_idx * head_dim;
            float max_abs = 0.0f;
            for (int j = 0; j < head_dim; ++j) {
                const float a = sycl::fabs(src[j]);
                if (a > max_abs) max_abs = a;
            }
            if (max_abs == 0.0f) {
                for (int j = 0; j < head_dim; ++j) qdst[j] = 0;
                scales_dst_usm[row_idx] = 1.0f;
                return;
            }
            const float scale = max_abs / 127.0f;
            const float inv = 1.0f / scale;
            for (int j = 0; j < head_dim; ++j) {
                const float r = sycl::round(src[j] * inv);
                const float c = sycl::clamp(r, -128.0f, 127.0f);
                qdst[j] = static_cast<int8_t>(c);
            }
            scales_dst_usm[row_idx] = scale;
        });
    }).wait();
})

// G6: Q6_K block encoder. One work-item per 256-weight super-block.
// Port of `encode_q6_k` from rustllama-gguf/src/encode_k.rs. Block
// layout (210 bytes): ql[128] + qh[64] + scales[16] + d_f16[2].
// Algorithm is fully analytical (no iterative refinement), so the
// per-block work is bounded and deterministic.
void rsl_encode_q6_k_blocks_usm(
    rsl_stream* s,
    const float* src_usm,   // [n_blocks × 256] f32 weights
    uint8_t* dst_usm,       // [n_blocks × 210] encoded bytes
    int n_blocks
) RSL_FFI_BODY_VOID("rsl_encode_q6_k_blocks_usm", {
    if (s == nullptr || src_usm == nullptr || dst_usm == nullptr || n_blocks <= 0) return;
    auto& q = s->q;
    constexpr int QK_K = 256;
    constexpr int BLOCK_BYTES = 210;
    constexpr int N_SUB = 16;  // 16 sub-blocks of 16 weights each
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(round_up_to_lws(static_cast<std::size_t>(n_blocks))),
                sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int b = static_cast<int>(it.get_global_id(0));
                if (b >= n_blocks) return;
                const float* xs = src_usm + b * QK_K;
                uint8_t* dst = dst_usm + b * BLOCK_BYTES;
                // Stage 1: per-sub-block ideal signed scale = max_val / -32.
                float sub_scales[N_SUB];
                for (int k = 0; k < N_SUB; ++k) {
                    float amax = 0.0f;
                    float max_val = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const float x = xs[k * 16 + j];
                        const float a = sycl::fabs(x);
                        if (a > amax) { amax = a; max_val = x; }
                    }
                    sub_scales[k] = (amax == 0.0f) ? 0.0f : max_val / -32.0f;
                }
                // Stage 2: super-block d.
                float max_abs_scale = 0.0f;
                float max_signed_scale = 0.0f;
                for (int k = 0; k < N_SUB; ++k) {
                    const float a = sycl::fabs(sub_scales[k]);
                    if (a > max_abs_scale) { max_abs_scale = a; max_signed_scale = sub_scales[k]; }
                }
                const float iscale = (max_abs_scale > 0.0f) ? (-128.0f / max_signed_scale) : 0.0f;
                const float d_super = (iscale != 0.0f) ? (1.0f / iscale) : 0.0f;
                // Quantize per-sub-block scales as i8.
                int8_t scales_q[N_SUB];
                for (int k = 0; k < N_SUB; ++k) {
                    const float r = sycl::round(iscale * sub_scales[k]);
                    const float c = sycl::clamp(r, -128.0f, 127.0f);
                    scales_q[k] = static_cast<int8_t>(c);
                }
                // Stage 3: quantize 6-bit weights.
                int32_t q_signed[QK_K];
                for (int k = 0; k < N_SUB; ++k) {
                    const float s_q = static_cast<float>(scales_q[k]);
                    const float dl = d_super * s_q;
                    const float idl = (dl != 0.0f) ? (1.0f / dl) : 0.0f;
                    const int base = k * 16;
                    for (int l = 0; l < 16; ++l) {
                        const float r = sycl::round(xs[base + l] * idl);
                        const float c = sycl::clamp(r, -32.0f, 31.0f);
                        q_signed[base + l] = static_cast<int32_t>(c);
                    }
                }
                // Pack ql + qh.
                uint8_t* ql = dst;          // 128 bytes
                uint8_t* qh = dst + 128;    // 64 bytes
                for (int i = 0; i < 128; ++i) ql[i] = 0;
                for (int i = 0; i < 64; ++i) qh[i] = 0;
                for (int n = 0; n < 2; ++n) {
                    for (int l = 0; l < 32; ++l) {
                        const uint32_t q1 = static_cast<uint32_t>(q_signed[n * 128 + l] + 32);
                        const uint32_t q2 = static_cast<uint32_t>(q_signed[n * 128 + 32 + l] + 32);
                        const uint32_t q3 = static_cast<uint32_t>(q_signed[n * 128 + 64 + l] + 32);
                        const uint32_t q4 = static_cast<uint32_t>(q_signed[n * 128 + 96 + l] + 32);
                        ql[64 * n + l]      = static_cast<uint8_t>((q1 & 0x0F) | ((q3 & 0x0F) << 4));
                        ql[64 * n + l + 32] = static_cast<uint8_t>((q2 & 0x0F) | ((q4 & 0x0F) << 4));
                        const uint32_t qh_byte =
                            ((q1 >> 4) & 0x03)
                            | (((q2 >> 4) & 0x03) << 2)
                            | (((q3 >> 4) & 0x03) << 4)
                            | (((q4 >> 4) & 0x03) << 6);
                        qh[32 * n + l] = static_cast<uint8_t>(qh_byte);
                    }
                }
                // Store i8 sub-scales at offset 128 + 64 = 192.
                uint8_t* scales_out = dst + 192;
                for (int k = 0; k < N_SUB; ++k) {
                    scales_out[k] = static_cast<uint8_t>(scales_q[k]);
                }
                // f16 super-block d at offset 208.
                const uint16_t d_bits = f32_to_bits(d_super);
                dst[208] = static_cast<uint8_t>(d_bits & 0xFF);
                dst[209] = static_cast<uint8_t>((d_bits >> 8) & 0xFF);
            });
    }).wait();
})

} // close extern "C" — templates below need C++ linkage

// G6: iterative asymmetric sub-block quantizer for Q4_K/Q5_K.
// Mirrors `make_qkx2_quants_asym<NMAX>` in encode_k.rs: 20-step
// perturbation walk, weighted-LS refit, accept on improved L2.
// Templated on NMAX (15 for Q4_K, 31 for Q5_K) and N (sub-block
// size = 32 weights). Stack-allocates the candidate arrays so it
// runs entirely on the GPU work-item without heap traffic.
template <int NMAX, int N>
inline void make_qkx2_quants_asym_sycl(
    const float* xs,
    uint8_t* out_q,
    float& out_d,
    float& out_min
) {
    constexpr float nmax_f = static_cast<float>(NMAX);
    // Find min/max.
    float mn = xs[0];
    float mx = xs[0];
    for (int i = 1; i < N; ++i) {
        if (xs[i] < mn) mn = xs[i];
        if (xs[i] > mx) mx = xs[i];
    }
    if (mx == mn) {
        const float m = (mn < 0.0f) ? -mn : 0.0f;
        for (int i = 0; i < N; ++i) out_q[i] = 0;
        out_d = 0.0f;
        out_min = m;
        return;
    }
    float min_used = (mn <= 0.0f) ? -mn : 0.0f;
    float d = (mn <= 0.0f) ? ((mx - mn) / nmax_f) : (mx / nmax_f);
    float id = 1.0f / d;
    uint8_t best_l[N];
    for (int i = 0; i < N; ++i) {
        const float r = sycl::round((xs[i] + min_used) * id);
        const float c = sycl::clamp(r, 0.0f, nmax_f);
        best_l[i] = static_cast<uint8_t>(c);
    }
    float best_d = d;
    float best_min = min_used;
    float best_err = 0.0f;
    for (int i = 0; i < N; ++i) {
        const float v = best_d * static_cast<float>(best_l[i]) - best_min;
        const float diff = v - xs[i];
        best_err += diff * diff;
    }
    constexpr int NSTEP = 20;
    constexpr float RMIN = -1.0f;
    constexpr float RDELTA = 0.1f;
    for (int step = 0; step < NSTEP; ++step) {
        const float factor = RMIN + static_cast<float>(step) * RDELTA;
        if (factor == 0.0f) continue;
        const float inv_scale_try = id * factor;
        uint8_t l_try[N];
        for (int i = 0; i < N; ++i) {
            const float r = sycl::round((xs[i] + min_used) * inv_scale_try);
            l_try[i] = static_cast<uint8_t>(sycl::clamp(r, 0.0f, nmax_f));
        }
        // Refit (d, min) via weighted LS, weights = 1.
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_x = 0.0f, sum_lx = 0.0f;
        for (int i = 0; i < N; ++i) {
            const float li = static_cast<float>(l_try[i]);
            sum_l  += li;
            sum_l2 += li * li;
            sum_x  += xs[i];
            sum_lx += li * xs[i];
        }
        constexpr float n_f = static_cast<float>(N);
        const float denom = n_f * sum_l2 - sum_l * sum_l;
        if (sycl::fabs(denom) < 1e-12f) continue;
        const float refit_d = (n_f * sum_lx - sum_l * sum_x) / denom;
        const float b_val   = (sum_l2 * sum_x - sum_l * sum_lx) / denom;
        const float refit_min_raw = -b_val;
        if (refit_d <= 0.0f) continue;
        const float m_clamped = sycl::fmax(refit_min_raw, 0.0f);
        const float refit_inv = 1.0f / refit_d;
        uint8_t l_refit[N];
        for (int i = 0; i < N; ++i) {
            const float r = sycl::round((xs[i] + m_clamped) * refit_inv);
            l_refit[i] = static_cast<uint8_t>(sycl::clamp(r, 0.0f, nmax_f));
        }
        float err = 0.0f;
        for (int i = 0; i < N; ++i) {
            const float v = refit_d * static_cast<float>(l_refit[i]) - m_clamped;
            const float diff = v - xs[i];
            err += diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_d = refit_d;
            best_min = m_clamped;
            for (int i = 0; i < N; ++i) best_l[i] = l_refit[i];
            id = refit_inv;
            d = refit_d;
            min_used = m_clamped;
        }
    }
    for (int i = 0; i < N; ++i) out_q[i] = best_l[i];
    out_d = best_d;
    out_min = best_min;
}

// G6: shared scale-packing helper for Q4_K and Q5_K. Mirror of
// `pack_q4k_q5k_scales` in encode_k.rs. `sc` + `mn` are 8-element
// 6-bit unsigned arrays; `out` is 12 bytes.
inline void pack_q4k_q5k_scales_sycl(
    const uint8_t* sc,
    const uint8_t* mn,
    uint8_t* out
) {
    for (int i = 0; i < 12; ++i) out[i] = 0;
    for (int j = 0; j < 8; ++j) {
        if (j < 4) {
            out[j]     = sc[j] & 0x3Fu;
            out[j + 4] = mn[j] & 0x3Fu;
        } else {
            out[j + 4] |= sc[j] & 0x0Fu;
            out[j - 4] |= static_cast<uint8_t>((sc[j] >> 4) << 6);
            out[j + 4] |= static_cast<uint8_t>((mn[j] & 0x0Fu) << 4);
            out[j]     |= static_cast<uint8_t>((mn[j] >> 4) << 6);
        }
    }
}

extern "C" {

// G6: Q4_K block encoder. One work-item per 256-weight super-block.
// Block layout (144 bytes): d_f16[2] + dmin_f16[2] + scales[12] + qs[128].
void rsl_encode_q4_k_blocks_usm(
    rsl_stream* s,
    const float* src_usm,
    uint8_t* dst_usm,
    int n_blocks
) RSL_FFI_BODY_VOID("rsl_encode_q4_k_blocks_usm", {
    if (s == nullptr || src_usm == nullptr || dst_usm == nullptr || n_blocks <= 0) return;
    auto& q = s->q;
    constexpr int QK_K = 256;
    constexpr int BLOCK_BYTES = 144;
    constexpr int N_SUB = 8;  // 8 sub-blocks of 32 weights
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(round_up_to_lws(static_cast<std::size_t>(n_blocks))),
                sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int b = static_cast<int>(it.get_global_id(0));
                if (b >= n_blocks) return;
                const float* xs = src_usm + b * QK_K;
                uint8_t* dst = dst_usm + b * BLOCK_BYTES;
                // Stage 1: per-sub-block (d_sub, m_sub) + 4-bit q.
                float sub_d[N_SUB];
                float sub_m[N_SUB];
                uint8_t q_all[QK_K];
                for (int k = 0; k < N_SUB; ++k) {
                    make_qkx2_quants_asym_sycl<15, 32>(
                        xs + k * 32, q_all + k * 32, sub_d[k], sub_m[k]);
                }
                // Stage 2: super-block d / dmin.
                float max_d = 0.0f;
                float max_m = 0.0f;
                for (int k = 0; k < N_SUB; ++k) {
                    if (sub_d[k] > max_d) max_d = sub_d[k];
                    if (sub_m[k] > max_m) max_m = sub_m[k];
                }
                const float d_super = max_d / 63.0f;
                const float dmin_super = max_m / 63.0f;
                const float id_super = (d_super > 0.0f) ? (1.0f / d_super) : 0.0f;
                const float im_super = (dmin_super > 0.0f) ? (1.0f / dmin_super) : 0.0f;
                uint8_t sc[8], mn[8];
                for (int k = 0; k < N_SUB; ++k) {
                    const float r_sc = sycl::round(sub_d[k] * id_super);
                    sc[k] = static_cast<uint8_t>(sycl::clamp(r_sc, 0.0f, 63.0f));
                    const float r_mn = sycl::round(sub_m[k] * im_super);
                    mn[k] = static_cast<uint8_t>(sycl::clamp(r_mn, 0.0f, 63.0f));
                }
                // Stage 3: header (d_f16, dmin_f16) + packed scales.
                const uint16_t d_bits = f32_to_bits(d_super);
                const uint16_t dmin_bits = f32_to_bits(dmin_super);
                dst[0] = static_cast<uint8_t>(d_bits & 0xFF);
                dst[1] = static_cast<uint8_t>((d_bits >> 8) & 0xFF);
                dst[2] = static_cast<uint8_t>(dmin_bits & 0xFF);
                dst[3] = static_cast<uint8_t>((dmin_bits >> 8) & 0xFF);
                pack_q4k_q5k_scales_sycl(sc, mn, dst + 4);
                // Stage 4: pack 256 4-bit q values into 128 qs bytes
                // (group-of-64: 32 lows + 32 highs).
                uint8_t* qs = dst + 16;
                for (int group = 0; group < 4; ++group) {
                    uint8_t* q_chunk = qs + group * 32;
                    const int g_base = group * 64;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t lo = q_all[g_base + l] & 0x0Fu;
                        const uint8_t hi = q_all[g_base + 32 + l] & 0x0Fu;
                        q_chunk[l] = static_cast<uint8_t>(lo | (hi << 4));
                    }
                }
            });
    }).wait();
})

// G6: Q5_K block encoder. Same shape as Q4_K but with NMAX=31 (5-bit
// q values) and an extra `qh` byte array for the 5th bit per weight.
// Block layout (176 bytes): d_f16[2] + dmin_f16[2] + scales[12] +
// qh[32] + qs[128].
void rsl_encode_q5_k_blocks_usm(
    rsl_stream* s,
    const float* src_usm,
    uint8_t* dst_usm,
    int n_blocks
) RSL_FFI_BODY_VOID("rsl_encode_q5_k_blocks_usm", {
    if (s == nullptr || src_usm == nullptr || dst_usm == nullptr || n_blocks <= 0) return;
    auto& q = s->q;
    constexpr int QK_K = 256;
    constexpr int BLOCK_BYTES = 176;
    constexpr int N_SUB = 8;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(round_up_to_lws(static_cast<std::size_t>(n_blocks))),
                sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int b = static_cast<int>(it.get_global_id(0));
                if (b >= n_blocks) return;
                const float* xs = src_usm + b * QK_K;
                uint8_t* dst = dst_usm + b * BLOCK_BYTES;
                float sub_d[N_SUB];
                float sub_m[N_SUB];
                uint8_t q_all[QK_K];
                for (int k = 0; k < N_SUB; ++k) {
                    make_qkx2_quants_asym_sycl<31, 32>(
                        xs + k * 32, q_all + k * 32, sub_d[k], sub_m[k]);
                }
                float max_d = 0.0f;
                float max_m = 0.0f;
                for (int k = 0; k < N_SUB; ++k) {
                    if (sub_d[k] > max_d) max_d = sub_d[k];
                    if (sub_m[k] > max_m) max_m = sub_m[k];
                }
                const float d_super = max_d / 63.0f;
                const float dmin_super = max_m / 63.0f;
                const float id_super = (d_super > 0.0f) ? (1.0f / d_super) : 0.0f;
                const float im_super = (dmin_super > 0.0f) ? (1.0f / dmin_super) : 0.0f;
                uint8_t sc[8], mn[8];
                for (int k = 0; k < N_SUB; ++k) {
                    const float r_sc = sycl::round(sub_d[k] * id_super);
                    sc[k] = static_cast<uint8_t>(sycl::clamp(r_sc, 0.0f, 63.0f));
                    const float r_mn = sycl::round(sub_m[k] * im_super);
                    mn[k] = static_cast<uint8_t>(sycl::clamp(r_mn, 0.0f, 63.0f));
                }
                const uint16_t d_bits = f32_to_bits(d_super);
                const uint16_t dmin_bits = f32_to_bits(dmin_super);
                dst[0] = static_cast<uint8_t>(d_bits & 0xFF);
                dst[1] = static_cast<uint8_t>((d_bits >> 8) & 0xFF);
                dst[2] = static_cast<uint8_t>(dmin_bits & 0xFF);
                dst[3] = static_cast<uint8_t>((dmin_bits >> 8) & 0xFF);
                pack_q4k_q5k_scales_sycl(sc, mn, dst + 4);
                // qh + qs at offsets 16 / 48.
                uint8_t* qh = dst + 16;        // 32 bytes
                uint8_t* qs = dst + 16 + 32;   // 128 bytes
                for (int i = 0; i < 32; ++i) qh[i] = 0;
                for (int group = 0; group < 4; ++group) {
                    uint8_t* q_chunk = qs + group * 32;
                    const int g_base = group * 64;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t lo_full = q_all[g_base + l];
                        const uint8_t hi_full = q_all[g_base + 32 + l];
                        q_chunk[l] = static_cast<uint8_t>((lo_full & 0x0Fu) | ((hi_full & 0x0Fu) << 4));
                        if ((lo_full & 0x10u) != 0) qh[l] |= static_cast<uint8_t>(1u << (group * 2));
                        if ((hi_full & 0x10u) != 0) qh[l] |= static_cast<uint8_t>(1u << (group * 2 + 1));
                    }
                }
            });
    }).wait();
})

// G6: Q3_K block encoder. One work-item per 256-weight super-block.
// Port of `encode_q3_k` + `pack_q3k_scales` from encode_k.rs. Block
// layout (110 bytes): hmask[32] + qs[64] + scales[12] + d_f16[2].
// Analytical (no iterative refinement) so per-block work is bounded.
void rsl_encode_q3_k_blocks_usm(
    rsl_stream* s,
    const float* src_usm,   // [n_blocks × 256] f32 weights
    uint8_t* dst_usm,       // [n_blocks × 110] encoded bytes
    int n_blocks
) RSL_FFI_BODY_VOID("rsl_encode_q3_k_blocks_usm", {
    if (s == nullptr || src_usm == nullptr || dst_usm == nullptr || n_blocks <= 0) return;
    auto& q = s->q;
    constexpr int QK_K = 256;
    constexpr int BLOCK_BYTES = 110;
    constexpr int N_SUB = 16;  // 16 sub-blocks of 16 weights each
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(round_up_to_lws(static_cast<std::size_t>(n_blocks))),
                sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
                const int b = static_cast<int>(it.get_global_id(0));
                if (b >= n_blocks) return;
                const float* xs = src_usm + b * QK_K;
                uint8_t* dst = dst_usm + b * BLOCK_BYTES;
                // Stage 1: per-sub-block analytical signed scale = max_val / -4.
                float sub_scales[N_SUB];
                for (int k = 0; k < N_SUB; ++k) {
                    float amax = 0.0f;
                    float max_val = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const float x = xs[k * 16 + j];
                        const float a = sycl::fabs(x);
                        if (a > amax) { amax = a; max_val = x; }
                    }
                    sub_scales[k] = (amax == 0.0f) ? 0.0f : max_val / -4.0f;
                }
                // Stage 2: super-block d so sub-scales fit in i8 [-32, 31].
                float signed_max = 0.0f;
                for (int k = 0; k < N_SUB; ++k) {
                    if (sycl::fabs(sub_scales[k]) > sycl::fabs(signed_max)) {
                        signed_max = sub_scales[k];
                    }
                }
                const float iscale = (signed_max != 0.0f) ? (-32.0f / signed_max) : 0.0f;
                const float d_super = (iscale != 0.0f) ? (1.0f / iscale) : 0.0f;
                int8_t scales_q[N_SUB];
                for (int k = 0; k < N_SUB; ++k) {
                    const float r = sycl::round(iscale * sub_scales[k]);
                    const float c = sycl::clamp(r, -32.0f, 31.0f);
                    scales_q[k] = static_cast<int8_t>(c);
                }
                // Stage 3: per-weight signed 3-bit q in [-4, 3].
                int32_t q_signed[QK_K];
                for (int k = 0; k < N_SUB; ++k) {
                    const float s_q = static_cast<float>(scales_q[k]);
                    const float dl = d_super * s_q;
                    const float idl = (dl != 0.0f) ? (1.0f / dl) : 0.0f;
                    const int base = k * 16;
                    for (int l = 0; l < 16; ++l) {
                        const float r = sycl::round(xs[base + l] * idl);
                        const float c = sycl::clamp(r, -4.0f, 3.0f);
                        q_signed[base + l] = static_cast<int32_t>(c);
                    }
                }
                // Stage 4: pack hmask + qs in the dequant-matching layout.
                uint8_t* hmask = dst;          // 32 bytes
                uint8_t* qs    = dst + 32;     // 64 bytes
                for (int i = 0; i < 32; ++i) hmask[i] = 0;
                for (int i = 0; i < 64; ++i) qs[i] = 0;
                int q_cursor = 0;
                uint8_t m = 1;
                for (int chunk = 0; chunk < 2; ++chunk) {
                    int shift = 0;
                    for (int jj = 0; jj < 4; ++jj) {
                        const int y_base_a = chunk * 128 + jj * 32;
                        for (int l = 0; l < 16; ++l) {
                            const uint32_t u3 = static_cast<uint32_t>(q_signed[y_base_a + l] + 4);
                            const uint32_t lo2 = u3 & 0x03u;
                            const uint32_t hi1 = (u3 >> 2) & 0x01u;
                            qs[q_cursor + l] |= static_cast<uint8_t>(lo2 << shift);
                            if (hi1 != 0) hmask[l] |= m;
                        }
                        const int y_base_b = chunk * 128 + jj * 32 + 16;
                        for (int l = 0; l < 16; ++l) {
                            const uint32_t u3 = static_cast<uint32_t>(q_signed[y_base_b + l] + 4);
                            const uint32_t lo2 = u3 & 0x03u;
                            const uint32_t hi1 = (u3 >> 2) & 0x01u;
                            qs[q_cursor + l + 16] |= static_cast<uint8_t>(lo2 << shift);
                            if (hi1 != 0) hmask[l + 16] |= m;
                        }
                        shift += 2;
                        m = static_cast<uint8_t>(m << 1);
                    }
                    q_cursor += 32;
                }
                // Stage 5: pack scales via pack_q3k_scales recipe.
                // s6[i] = clamp(scales_q[i] + 32, 0, 63).
                uint8_t s6[16];
                for (int i = 0; i < N_SUB; ++i) {
                    const int raw = static_cast<int>(scales_q[i]) + 32;
                    s6[i] = static_cast<uint8_t>(sycl::clamp(raw, 0, 63));
                }
                uint8_t* scales_out = dst + 96;  // 12 bytes
                for (int jj = 0; jj < 4; ++jj) {
                    const uint32_t v0  = s6[jj];
                    const uint32_t v4  = s6[jj + 4];
                    const uint32_t v8  = s6[jj + 8];
                    const uint32_t v12 = s6[jj + 12];
                    scales_out[jj]     = static_cast<uint8_t>((v0 & 0x0F) | ((v8 & 0x0F) << 4));
                    scales_out[jj + 4] = static_cast<uint8_t>((v4 & 0x0F) | ((v12 & 0x0F) << 4));
                    scales_out[jj + 8] = static_cast<uint8_t>(
                        ((v0  >> 4) & 0x3)
                        | (((v4  >> 4) & 0x3) << 2)
                        | (((v8  >> 4) & 0x3) << 4)
                        | (((v12 >> 4) & 0x3) << 6));
                }
                // f16 super-block d at offset 108.
                const uint16_t d_bits = f32_to_bits(d_super);
                dst[108] = static_cast<uint8_t>(d_bits & 0xFF);
                dst[109] = static_cast<uint8_t>((d_bits >> 8) & 0xFF);
            });
    }).wait();
})

// USM-resident embedding gather. The `ids` array can be host-side
// since it's small (n_ids per call, typically 1 for decode). The
// kernel reads ids by value (captured by lambda copy) so no extra
// USM allocation is needed for the index list.
void rsl_embedding_lookup_usm(rsl_stream* s,
                              const uint16_t* table_usm,
                              const int32_t* ids,
                              uint16_t* out_usm,
                              int n_ids, int d) RSL_FFI_BODY_VOID("rsl_embedding_lookup_usm", {
    if (s == nullptr || table_usm == nullptr || ids == nullptr || out_usm == nullptr) return;
    if (n_ids <= 0 || d <= 0) return;
    auto& q = s->q;
    // Reuse the stream-cached device-USM ID scratch. On decode this
    // is hit once (n_ids=1) at engine load and the same allocation
    // services every subsequent token. Grows monotonically: if a
    // prefill chunk asks for a larger n_ids than we've seen, we
    // resize and keep the new capacity.
    const std::size_t need = static_cast<std::size_t>(n_ids);
    if (s->embed_ids_capacity < need) {
        if (s->embed_ids_scratch != nullptr) {
            sycl::free(s->embed_ids_scratch, q);
            s->embed_ids_scratch = nullptr;
            s->embed_ids_capacity = 0;
        }
        s->embed_ids_scratch = sycl::malloc_device<int32_t>(need, q);
        if (s->embed_ids_scratch == nullptr) return;
        s->embed_ids_capacity = need;
    }
    int32_t* ids_d = s->embed_ids_scratch;
    q.memcpy(ids_d, ids, need * sizeof(int32_t));
    q.wait();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(static_cast<std::size_t>(n_ids))),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int i = static_cast<int>(it.get_global_id(0));
            if (i >= n_ids) return;
            const int32_t row = ids_d[i];
            const std::size_t out_off = static_cast<std::size_t>(i) * d;
            if (row < 0) {
                for (int j = 0; j < d; ++j) {
                    out_usm[out_off + j] = 0;
                }
            } else {
                const std::size_t src_off = static_cast<std::size_t>(row) * d;
                for (int j = 0; j < d; ++j) {
                    out_usm[out_off + j] = table_usm[src_off + j];
                }
            }
        });
    }).wait();
})

// USM-resident rmsnorm. Pointers MUST be USM allocations (e.g. from
// rsl_usm_alloc_shared) backed by the same context as `s->q`. No
// internal alloc/copy — the kernel reads/writes the supplied
// pointers directly. On integrated GPUs (shared LPDDR) this means
// zero host↔device data movement for the call. The submit + wait
// is the only synchronization; the runtime handles page migration
// on discrete GPUs.
void rsl_rmsnorm_usm(rsl_stream* s,
                     const uint16_t* x_usm, const uint16_t* w_usm,
                     uint16_t* y_usm,
                     int n_rows, int d, float eps) RSL_FFI_BODY_VOID("rsl_rmsnorm_usm", {
    if (s == nullptr || x_usm == nullptr || w_usm == nullptr || y_usm == nullptr) return;
    if (n_rows <= 0 || d <= 0) return;
    auto& q = s->q;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_rows)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int r = static_cast<int>(it.get_global_id(0));
            if (r >= n_rows) return;
            const int base = r * d;
            float sum_sq = 0.0f;
            for (int i = 0; i < d; ++i) {
                float v = bits_to_f32(x_usm[base + i]);
                sum_sq += v * v;
            }
            float scale = 1.0f / sycl::sqrt(sum_sq / static_cast<float>(d) + eps);
            for (int i = 0; i < d; ++i) {
                float v = bits_to_f32(x_usm[base + i]);
                float wv = bits_to_f32(w_usm[i]);
                y_usm[base + i] = f32_to_bits(v * scale * wv);
            }
        });
    }).wait();
})

// F32-precision twin of `rsl_rmsnorm_usm` (F2). Same algorithm and topology,
// but x / w / y are f32 USM — so the chain stays single-precision and the
// caller skips the F32→F16→F32 round-trip the f16 variant forces (which
// otherwise drifts the normalized activation on every decode layer).
void rsl_rmsnorm_f32_usm(rsl_stream* s,
                         const float* x_usm, const float* w_usm,
                         float* y_usm,
                         int n_rows, int d, float eps) RSL_FFI_BODY_VOID("rsl_rmsnorm_f32_usm", {
    if (s == nullptr || x_usm == nullptr || w_usm == nullptr || y_usm == nullptr) return;
    if (n_rows <= 0 || d <= 0) return;
    auto& q = s->q;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_rows)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int r = static_cast<int>(it.get_global_id(0));
            if (r >= n_rows) return;
            const int base = r * d;
            float sum_sq = 0.0f;
            for (int i = 0; i < d; ++i) {
                const float v = x_usm[base + i];
                sum_sq += v * v;
            }
            const float scale = 1.0f / sycl::sqrt(sum_sq / static_cast<float>(d) + eps);
            for (int i = 0; i < d; ++i) {
                y_usm[base + i] = x_usm[base + i] * scale * w_usm[i];
            }
        });
    }).wait();
})

// Fused RMSNorm + residual add. Computes
// `y_usm[i] = (x_usm[i] / norm(x_row)) * w_usm[i] + residual_usm[i]`
// in one kernel pass. Useful for architectures that do `norm(x) +
// residual` (some post-norm variants); Llama-family pre-norm uses
// the `rsl_add_rmsnorm_usm` variant below instead.
//
// All four pointers MUST be USM allocations on the same context.
// `residual_usm` is read-only; `y_usm` is the only write target.
// `residual_usm` MAY alias `x_usm` when the caller wants in-place
// behavior (the kernel reads each value before writing).
void rsl_rmsnorm_residual_usm(rsl_stream* s,
                              const uint16_t* x_usm, const uint16_t* w_usm,
                              const uint16_t* residual_usm,
                              uint16_t* y_usm,
                              int n_rows, int d, float eps)
    RSL_FFI_BODY_VOID("rsl_rmsnorm_residual_usm", {
    if (s == nullptr || x_usm == nullptr || w_usm == nullptr
        || residual_usm == nullptr || y_usm == nullptr) return;
    if (n_rows <= 0 || d <= 0) return;
    auto& q = s->q;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_rows)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int r = static_cast<int>(it.get_global_id(0));
            if (r >= n_rows) return;
            const int base = r * d;
            float sum_sq = 0.0f;
            for (int i = 0; i < d; ++i) {
                float v = bits_to_f32(x_usm[base + i]);
                sum_sq += v * v;
            }
            float scale = 1.0f / sycl::sqrt(sum_sq / static_cast<float>(d) + eps);
            for (int i = 0; i < d; ++i) {
                float v = bits_to_f32(x_usm[base + i]);
                float wv = bits_to_f32(w_usm[i]);
                float rv = bits_to_f32(residual_usm[base + i]);
                y_usm[base + i] = f32_to_bits(v * scale * wv + rv);
            }
        });
    }).wait();
})

// Fused "add residual + RMSNorm" — the Llama-family pre-norm pattern.
// Computes:
//   hidden_usm[i] = hidden_usm[i] + branch_usm[i]              (residual)
//   y_norm_usm[i] = rmsnorm(hidden_usm_row)[i] * w_usm[i]      (pre-norm)
//
// `hidden_usm` is read AND written: holds the running residual
// stream. `branch_usm` is the attention or FFN projection output.
// `y_norm_usm` is the pre-norm input for the NEXT block's QKV /
// gate-up matvec. One kernel pass replaces the historical
// (add_inplace → kernel barrier → rmsnorm) pair; on a 32-layer
// decode this eliminates ~64 kernel launches + barriers per token
// (post-attn and post-FFN norms in every block).
//
// All four pointers MUST be USM allocations on the same context.
void rsl_add_rmsnorm_usm(rsl_stream* s,
                         uint16_t* hidden_usm,
                         const uint16_t* branch_usm,
                         const uint16_t* w_usm,
                         uint16_t* y_norm_usm,
                         int n_rows, int d, float eps)
    RSL_FFI_BODY_VOID("rsl_add_rmsnorm_usm", {
    if (s == nullptr || hidden_usm == nullptr || branch_usm == nullptr
        || w_usm == nullptr || y_norm_usm == nullptr) return;
    if (n_rows <= 0 || d <= 0) return;
    auto& q = s->q;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_rows)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int r = static_cast<int>(it.get_global_id(0));
            if (r >= n_rows) return;
            const int base = r * d;
            // Pass 1: residual add + sum of squares (one walk).
            float sum_sq = 0.0f;
            for (int i = 0; i < d; ++i) {
                float a = bits_to_f32(hidden_usm[base + i]);
                float b = bits_to_f32(branch_usm[base + i]);
                float s_val = a + b;
                hidden_usm[base + i] = f32_to_bits(s_val);
                sum_sq += s_val * s_val;
            }
            // Pass 2: rmsnorm scale-and-mul. Reads the residual sum
            // back from `hidden_usm` (just written above) — no
            // need to re-add or temp-buffer.
            float scale = 1.0f / sycl::sqrt(sum_sq / static_cast<float>(d) + eps);
            for (int i = 0; i < d; ++i) {
                float s_val = bits_to_f32(hidden_usm[base + i]);
                float wv = bits_to_f32(w_usm[i]);
                y_norm_usm[base + i] = f32_to_bits(s_val * scale * wv);
            }
        });
    }).wait();
})

// F32-precision variant of `rsl_add_rmsnorm_usm`. Same algorithm
// (residual add + rmsnorm in one pass), but inputs/outputs are F32
// instead of F16-bits — so callers feeding F32 USM scratch (e.g. the
// H6 chained dispatcher) skip the F32→F16→F32 round-trip that the
// F16 variant requires.
//
// Topology mirrors the F16 variant exactly (`round_up_to_lws(n_rows)`
// global, RSL_LWS local, one row per work-item) — proven on the
// post-attn / post-FFN norm sites in decode. `hidden_usm` is read AND
// written (holds running residual stream); `branch_usm` is read-only
// (matvec output, e.g. attn projection). All four pointers MUST be
// USM allocations on the same context.
void rsl_add_rmsnorm_f32_usm(rsl_stream* s,
                              float* hidden_usm,
                              const float* branch_usm,
                              const float* w_usm,
                              float* y_norm_usm,
                              int n_rows, int d, float eps)
    RSL_FFI_BODY_VOID("rsl_add_rmsnorm_f32_usm", {
    if (s == nullptr || hidden_usm == nullptr || branch_usm == nullptr
        || w_usm == nullptr || y_norm_usm == nullptr) return;
    if (n_rows <= 0 || d <= 0) return;
    auto& q = s->q;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_rows)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int r = static_cast<int>(it.get_global_id(0));
            if (r >= n_rows) return;
            const int base = r * d;
            // Pass 1: residual add + sum of squares (one walk).
            float sum_sq = 0.0f;
            for (int i = 0; i < d; ++i) {
                const float a = hidden_usm[base + i];
                const float b = branch_usm[base + i];
                const float s_val = a + b;
                hidden_usm[base + i] = s_val;
                sum_sq += s_val * s_val;
            }
            // Pass 2: rmsnorm scale-and-mul. Reads residual sum back
            // from hidden_usm (just written above).
            const float scale = 1.0f / sycl::sqrt(sum_sq / static_cast<float>(d) + eps);
            for (int i = 0; i < d; ++i) {
                y_norm_usm[base + i] = hidden_usm[base + i] * scale * w_usm[i];
            }
        });
    }).wait();
})

// P6-fusions: RMSNorm-of-the-input fused into the immediately-following matvec.
// One dispatch computes, for an f32 weight `wmat_usm` (`[m rows, k cols]`,
// out-major so row `o` is `wmat_usm[o*k .. o*k+k]`):
//   scale   = 1 / sqrt(mean(x_row²) + eps)              (per input row)
//   y[r, o] = Σ_i (x[r, i]·scale·wnorm[i]) · wmat[o, i]  (normed matvec)
// Folds the attention-input / FFN-input RMSNorm into its matvec with no host
// round-trip of the normalized activation. One work-item per (row, output); the
// row RMS is recomputed per output (an extra O(k), same order as the dot) so
// the kernel stays SINGLE-PASS + MULTI-workgroup — the proven-good topology, NOT
// the 1-workgroup SLM design that regressed Q4_K (see the H6 rewrite note).
// Bit-tolerant vs CPU `rmsnorm_f32_row` then `matvec_f32` (f32, ~1e-4).
void rsl_rmsnorm_matvec_f32_usm(rsl_stream* s,
                                const float* x_usm, const float* wnorm_usm,
                                const float* wmat_usm, float* y_usm,
                                int n_rows, int k, int m, float eps)
    RSL_FFI_BODY_VOID("rsl_rmsnorm_matvec_f32_usm", {
    if (s == nullptr || x_usm == nullptr || wnorm_usm == nullptr
        || wmat_usm == nullptr || y_usm == nullptr) return;
    if (n_rows <= 0 || k <= 0 || m <= 0) return;
    auto& q = s->q;
    const std::size_t total = static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(m);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(static_cast<int>(total))),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const std::size_t gid = it.get_global_id(0);
            if (gid >= total) return;
            const int row = static_cast<int>(gid / static_cast<std::size_t>(m));
            const int o = static_cast<int>(gid % static_cast<std::size_t>(m));
            const int xbase = row * k;
            float sum_sq = 0.0f;
            for (int i = 0; i < k; ++i) {
                const float v = x_usm[xbase + i];
                sum_sq += v * v;
            }
            const float scale = 1.0f / sycl::sqrt(sum_sq / static_cast<float>(k) + eps);
            const int wbase = o * k;
            float dot = 0.0f;
            for (int i = 0; i < k; ++i) {
                dot += (x_usm[xbase + i] * scale * wnorm_usm[i]) * wmat_usm[wbase + i];
            }
            y_usm[gid] = dot;
        });
    }).wait();
})

// P6-fusions: FFN down-projection fused with the residual add. One dispatch
// computes, for an f32 down weight `wmat_usm` (`[m rows, k cols]`, out-major):
//   y[r, o] = residual[r, o] + Σ_i ff[r, i] · wmat[o, i]
// Folds the down matvec + the residual-add into one pass, no host round-trip of
// the matvec output. One work-item per (row, output). Multi-workgroup. Bit-
// tolerant vs CPU `matvec_f32` then `add_inplace_f32` (f32, ~1e-4).
void rsl_down_residual_f32_usm(rsl_stream* s,
                               const float* ff_usm, const float* wmat_usm,
                               const float* resid_usm, float* y_usm,
                               int n_rows, int k, int m)
    RSL_FFI_BODY_VOID("rsl_down_residual_f32_usm", {
    if (s == nullptr || ff_usm == nullptr || wmat_usm == nullptr
        || resid_usm == nullptr || y_usm == nullptr) return;
    if (n_rows <= 0 || k <= 0 || m <= 0) return;
    auto& q = s->q;
    const std::size_t total = static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(m);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(static_cast<int>(total))),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const std::size_t gid = it.get_global_id(0);
            if (gid >= total) return;
            const int row = static_cast<int>(gid / static_cast<std::size_t>(m));
            const int o = static_cast<int>(gid % static_cast<std::size_t>(m));
            const int fbase = row * k;
            const int wbase = o * k;
            float dot = 0.0f;
            for (int i = 0; i < k; ++i) {
                dot += ff_usm[fbase + i] * wmat_usm[wbase + i];
            }
            y_usm[gid] = resid_usm[gid] + dot;
        });
    }).wait();
})

// =========================================================================
// H6: Fused matvec + residual-add + rmsnorm kernels (per packed-quant dtype)
// =========================================================================
//
// Replaces the (matvec_X_packed_f32_usm → add_rmsnorm_usm) two-kernel
// sequence at post-attention norm sites in llama_arch.rs. One SYCL
// submission does:
//   1. matvec_dot[m] = dequant(W[m, :]) · attn[:]             (per output m)
//   2. fused_val[m]  = matvec_dot[m] + residual[m]            (residual add)
//   3. sum_sq = Σ_m fused_val[m]²                             (workgroup reduce)
//   4. inv_rms = 1 / sqrt(sum_sq / M + eps)
//   5. y_norm[m] = fused_val[m] * inv_rms * w_norm[m]         (per output m)
//
// Topology: 1 workgroup of `LWS` work-items per token. Each work-item
// handles `ceil(M / LWS)` output rows. Phase-1 result is staged in
// SLM (`local_accessor<float, 1>` sized to M). sycl::reduce_over_group
// collapses the local sum_sq across the workgroup. Phase-3 reads the
// staged SLM values + applies the normalize-and-scale.
//
// Decode hot path: M = d_model = 4096-8192. SLM cost = 16-32 KB per
// workgroup — well within Iris Xe's 64 KB-per-workgroup budget. LWS
// of 128 gives ~32-64 elements per work-item in Phase 1, matching the
// matvec_X_packed_f32_usm shape closely.
//
// Caller contract: residual is read-only; y_norm is the only write
// target. The matvec output is NOT exposed (callers that need it
// should call the unfused matvec + add_rmsnorm pair instead).
// `K` must be a multiple of the dtype's block size; same alignment
// requirement as the unfused matvec.

}  // extern "C" — close before Q4_K matvec+add+rmsnorm template

// `hidden_usm` is read (running residual stream) AND written (the
// post-attn residual sum, needed by the next FFN-residual add).
// `y_norm_usm` receives the normalized + scaled output (the next
// block's gate/up matvec input). Mirror of the F32-path
// `add_rmsnorm` writeback contract.
template <std::size_t LWS_T>
inline void matvec_q4_k_add_rmsnorm_usm_impl(
    sycl::queue& q,
    const void* w_bytes_usm,
    const float* attn_usm,
    float* hidden_usm,
    const float* w_norm_usm,
    float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 256;
    const int bytes_per_row = blocks_per_row * 144;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(static_cast<std::size_t>(M)), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(LWS), sycl::range<1>(LWS)),
            [=](sycl::nd_item<1> it) {
                const int tid = static_cast<int>(it.get_local_id(0));
                const int per_thread = (M + static_cast<int>(LWS) - 1) / static_cast<int>(LWS);
                // Phase 1: per-row Q4_K matvec dot + residual add → SLM
                // (also written back to hidden_usm for the FFN residual).
                float my_sum_sq = 0.0f;
                for (int p = 0; p < per_thread; ++p) {
                    const int m = tid * per_thread + p;
                    if (m >= M) break;
                    const uint8_t* row = w_bytes + m * bytes_per_row;
                    float dot = 0.0f;
                    for (int b = 0; b < blocks_per_row; ++b) {
                        const uint8_t* blk = row + b * 144;
                        const float d_scale = bits_to_f32(static_cast<uint16_t>(blk[0])
                                                          | (static_cast<uint16_t>(blk[1]) << 8));
                        const float d_min = bits_to_f32(static_cast<uint16_t>(blk[2])
                                                         | (static_cast<uint16_t>(blk[3]) << 8));
                        uint8_t sc[8], mn[8];
                        {
                            const uint8_t* sb = blk + 4;
                            for (int j = 0; j < 8; ++j) {
                                if (j < 4) {
                                    sc[j] = sb[j] & 0x3F;
                                    mn[j] = sb[j + 4] & 0x3F;
                                } else {
                                    sc[j] = (sb[j + 4] & 0x0F) | ((sb[j - 4] >> 6) << 4);
                                    mn[j] = (sb[j + 4] >> 4) | ((sb[j] >> 6) << 4);
                                }
                            }
                        }
                        const uint8_t* qs = blk + 16;
                        const int x_base = b * 256;
                        for (int group = 0; group < 4; ++group) {
                            const float d_lo = d_scale * static_cast<float>(sc[group * 2]);
                            const float m_lo = d_min * static_cast<float>(mn[group * 2]);
                            const float d_hi = d_scale * static_cast<float>(sc[group * 2 + 1]);
                            const float m_hi = d_min * static_cast<float>(mn[group * 2 + 1]);
                            const uint8_t* qc = qs + group * 32;
                            const int x_lo_off = x_base + group * 64;
                            const int x_hi_off = x_lo_off + 32;
                            for (int l = 0; l < 32; ++l) {
                                const uint8_t qb = qc[l];
                                dot += (d_lo * static_cast<float>(qb & 0x0F) - m_lo) * attn_usm[x_lo_off + l];
                                dot += (d_hi * static_cast<float>(qb >> 4)   - m_hi) * attn_usm[x_hi_off + l];
                            }
                        }
                    }
                    const float val = dot + hidden_usm[m];
                    slm[m] = val;
                    hidden_usm[m] = val;
                    my_sum_sq += val * val;
                }
                // Phase 2: workgroup-wide sum_sq reduction
                it.barrier(sycl::access::fence_space::local_space);
                const float total_sum_sq = sycl::reduce_over_group(
                    it.get_group(), my_sum_sq, sycl::plus<float>());
                const float inv_rms = 1.0f / sycl::sqrt(total_sum_sq / static_cast<float>(M) + eps);
                // Phase 3: normalize + scale → y_norm
                for (int p = 0; p < per_thread; ++p) {
                    const int m = tid * per_thread + p;
                    if (m >= M) break;
                    y_norm_usm[m] = slm[m] * inv_rms * w_norm_usm[m];
                }
            });
    }).wait();
}
extern "C" {

void rsl_matvec_q4_k_add_rmsnorm_usm(rsl_stream* s,
                                     const void* w_bytes_usm,
                                     const float* attn_usm,
                                     float* hidden_usm,
                                     const float* w_norm_usm,
                                     float* y_norm_usm,
                                     int M, int K, float eps,
                                     int lws) RSL_FFI_BODY_VOID(
    "rsl_matvec_q4_k_add_rmsnorm_usm", {
    if (s == nullptr || w_bytes_usm == nullptr || attn_usm == nullptr
        || hidden_usm == nullptr || w_norm_usm == nullptr || y_norm_usm == nullptr) {
        return;
    }
    if (M <= 0 || K <= 0 || (K % 256) != 0) {
        return;
    }
    auto& q = s->q;
    const int eff_lws = (lws <= 0) ? 128 : lws;
    switch (eff_lws) {
        case 32:  matvec_q4_k_add_rmsnorm_usm_impl<32>(q, w_bytes_usm, attn_usm, hidden_usm, w_norm_usm, y_norm_usm, M, K, eps); break;
        case 64:  matvec_q4_k_add_rmsnorm_usm_impl<64>(q, w_bytes_usm, attn_usm, hidden_usm, w_norm_usm, y_norm_usm, M, K, eps); break;
        case 128: matvec_q4_k_add_rmsnorm_usm_impl<128>(q, w_bytes_usm, attn_usm, hidden_usm, w_norm_usm, y_norm_usm, M, K, eps); break;
        case 256: matvec_q4_k_add_rmsnorm_usm_impl<256>(q, w_bytes_usm, attn_usm, hidden_usm, w_norm_usm, y_norm_usm, M, K, eps); break;
        default:  matvec_q4_k_add_rmsnorm_usm_impl<128>(q, w_bytes_usm, attn_usm, hidden_usm, w_norm_usm, y_norm_usm, M, K, eps); break;
    }
})

}  // extern "C" — close before the remaining H6 templates

// H6 scaffold: factor out the SLM-staged workgroup-reduction rmsnorm
// shell shared by all packed-quant dtypes. Each dtype's kernel sets
// up `blocks_per_row` / `bytes_per_row` / `w_bytes`, then the BEGIN
// macro opens the per-row loop (declaring `m` and `dot`), the dtype
// body accumulates `dot`, and END does residual-add + writeback +
// workgroup sum_sq reduce + normalize. See
// matvec_q4_k_add_rmsnorm_usm_impl for the expanded reference form.
#define RSL_H6_BEGIN(LWS) \
    q.submit([&](sycl::handler& h) { \
        sycl::local_accessor<float, 1> slm(sycl::range<1>(static_cast<std::size_t>(M)), h); \
        h.parallel_for( \
            sycl::nd_range<1>(sycl::range<1>(LWS), sycl::range<1>(LWS)), \
            [=](sycl::nd_item<1> it) { \
                const int tid = static_cast<int>(it.get_local_id(0)); \
                const int per_thread = (M + static_cast<int>(LWS) - 1) / static_cast<int>(LWS); \
                float my_sum_sq = 0.0f; \
                for (int p = 0; p < per_thread; ++p) { \
                    const int m = tid * per_thread + p; \
                    if (m >= M) break; \
                    float dot = 0.0f;

#define RSL_H6_END \
                    const float val = dot + hidden_usm[m]; \
                    slm[m] = val; \
                    hidden_usm[m] = val; \
                    my_sum_sq += val * val; \
                } \
                it.barrier(sycl::access::fence_space::local_space); \
                const float total_sum_sq = sycl::reduce_over_group( \
                    it.get_group(), my_sum_sq, sycl::plus<float>()); \
                const float inv_rms = 1.0f / sycl::sqrt(total_sum_sq / static_cast<float>(M) + eps); \
                for (int p = 0; p < per_thread; ++p) { \
                    const int m = tid * per_thread + p; \
                    if (m >= M) break; \
                    y_norm_usm[m] = slm[m] * inv_rms * w_norm_usm[m]; \
                } \
            }); \
    }).wait();

// ---- Q8_0 (block 32, 34 bytes) ----
template <std::size_t LWS_T>
inline void matvec_q8_0_add_rmsnorm_usm_impl(
    sycl::queue& q, const void* w_bytes_usm, const float* attn_usm,
    float* hidden_usm, const float* w_norm_usm, float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 32;
    const int bytes_per_row = blocks_per_row * 34;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    RSL_H6_BEGIN(LWS)
        const uint8_t* row = w_bytes + m * bytes_per_row;
        for (int blk_i = 0; blk_i < blocks_per_row; ++blk_i) {
            const uint8_t* blk = row + blk_i * 34;
            const float scale = bits_to_f32(static_cast<uint16_t>(blk[0])
                                            | (static_cast<uint16_t>(blk[1]) << 8));
            const int x_off = blk_i * 32;
            for (int dd = 0; dd < 32; ++dd) {
                dot += scale * static_cast<float>(static_cast<int8_t>(blk[2 + dd]))
                             * attn_usm[x_off + dd];
            }
        }
    RSL_H6_END
}

// ---- Q5_K (block 256, 176 bytes) ----
template <std::size_t LWS_T>
inline void matvec_q5_k_add_rmsnorm_usm_impl(
    sycl::queue& q, const void* w_bytes_usm, const float* attn_usm,
    float* hidden_usm, const float* w_norm_usm, float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 256;
    const int bytes_per_row = blocks_per_row * 176;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    RSL_H6_BEGIN(LWS)
        const uint8_t* row = w_bytes + m * bytes_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row + b * 176;
            const float d = bits_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            const float dmin = bits_to_f32(static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8));
            const uint8_t* sb = blk + 4;
            uint8_t sc[8], mn[8];
            for (int j = 0; j < 8; ++j) {
                if (j < 4) { sc[j] = sb[j] & 0x3F; mn[j] = sb[j + 4] & 0x3F; }
                else { sc[j] = (sb[j + 4] & 0x0F) | ((sb[j - 4] >> 6) << 4); mn[j] = (sb[j + 4] >> 4) | ((sb[j] >> 6) << 4); }
            }
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48;
            const int x_base = b * 256;
            for (int group = 0; group < 4; ++group) {
                const uint8_t* qc = qs + group * 32;
                const float d_lo = d * static_cast<float>(sc[group * 2]);
                const float m_lo = dmin * static_cast<float>(mn[group * 2]);
                const float d_hi = d * static_cast<float>(sc[group * 2 + 1]);
                const float m_hi = dmin * static_cast<float>(mn[group * 2 + 1]);
                const int bit_lo = group * 2, bit_hi = group * 2 + 1;
                const int x_lo_off = x_base + group * 64, x_hi_off = x_lo_off + 32;
                for (int l = 0; l < 32; ++l) {
                    const uint8_t qb = qc[l], qhb = qh[l];
                    const uint32_t lo = static_cast<uint32_t>(qb & 0x0F) | (static_cast<uint32_t>((qhb >> bit_lo) & 1) << 4);
                    const uint32_t hi = static_cast<uint32_t>(qb >> 4) | (static_cast<uint32_t>((qhb >> bit_hi) & 1) << 4);
                    dot += (d_lo * static_cast<float>(lo) - m_lo) * attn_usm[x_lo_off + l];
                    dot += (d_hi * static_cast<float>(hi) - m_hi) * attn_usm[x_hi_off + l];
                }
            }
        }
    RSL_H6_END
}

// ---- Q6_K (block 256, 210 bytes) ----
template <std::size_t LWS_T>
inline void matvec_q6_k_add_rmsnorm_usm_impl(
    sycl::queue& q, const void* w_bytes_usm, const float* attn_usm,
    float* hidden_usm, const float* w_norm_usm, float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 256;
    const int bytes_per_row = blocks_per_row * 210;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    RSL_H6_BEGIN(LWS)
        const uint8_t* row = w_bytes + m * bytes_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row + b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
            const float d = bits_to_f32(static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8));
            const int x_base = b * 256;
            for (int n = 0; n < 2; ++n) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16 + n * 8;
                    const int qhb = qh[32 * n + l];
                    const int q1 = (static_cast<int>(ql[64 * n + l] & 0x0F) | ((qhb >> 0) & 0x03) << 4) - 32;
                    const int q2 = (static_cast<int>(ql[64 * n + l + 32] & 0x0F) | ((qhb >> 2) & 0x03) << 4) - 32;
                    const int q3 = (static_cast<int>(ql[64 * n + l] >> 4) | ((qhb >> 4) & 0x03) << 4) - 32;
                    const int q4 = (static_cast<int>(ql[64 * n + l + 32] >> 4) | ((qhb >> 6) & 0x03) << 4) - 32;
                    const int base = n * 128 + l;
                    dot += d * static_cast<float>(scales[is])     * static_cast<float>(q1) * attn_usm[x_base + base];
                    dot += d * static_cast<float>(scales[is + 2]) * static_cast<float>(q2) * attn_usm[x_base + base + 32];
                    dot += d * static_cast<float>(scales[is + 4]) * static_cast<float>(q3) * attn_usm[x_base + base + 64];
                    dot += d * static_cast<float>(scales[is + 6]) * static_cast<float>(q4) * attn_usm[x_base + base + 96];
                }
            }
        }
    RSL_H6_END
}

// ---- IQ4_NL (block 32, 18 bytes) ----
template <std::size_t LWS_T>
inline void matvec_iq4_nl_add_rmsnorm_usm_impl(
    sycl::queue& q, const void* w_bytes_usm, const float* attn_usm,
    float* hidden_usm, const float* w_norm_usm, float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 32;
    const int bytes_per_row = blocks_per_row * 18;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    RSL_H6_BEGIN(LWS)
        const uint8_t* row = w_bytes + m * bytes_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row + b * 18;
            const float d = bits_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            const uint8_t* qs = blk + 2;
            const int x_base = b * 32;
            for (int j = 0; j < 16; ++j) {
                const uint8_t qb = qs[j];
                dot += d * static_cast<float>(KVALUES_IQ4XS_SYCL[qb & 0x0F]) * attn_usm[x_base + j];
                dot += d * static_cast<float>(KVALUES_IQ4XS_SYCL[qb >> 4])   * attn_usm[x_base + j + 16];
            }
        }
    RSL_H6_END
}

// ---- IQ4_XS (block 256, 136 bytes) ----
template <std::size_t LWS_T>
inline void matvec_iq4_xs_add_rmsnorm_usm_impl(
    sycl::queue& q, const void* w_bytes_usm, const float* attn_usm,
    float* hidden_usm, const float* w_norm_usm, float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 256;
    const int bytes_per_row = blocks_per_row * 136;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    RSL_H6_BEGIN(LWS)
        const uint8_t* row = w_bytes + m * bytes_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row + b * 136;
            const float d = bits_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            const uint16_t scales_h = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
            const uint8_t* scales_l = blk + 4;
            const uint8_t* qs = blk + 8;
            const int x_base = b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t lo_nibble = (ib % 2 == 0) ? (scales_l[ib / 2] & 0x0F) : (scales_l[ib / 2] >> 4);
                const uint8_t hi_bits = static_cast<uint8_t>((scales_h >> (2 * ib)) & 0x03);
                const int8_t ls = static_cast<int8_t>(static_cast<uint8_t>(lo_nibble | (hi_bits << 4))) - 32;
                const float sub_d = d * static_cast<float>(ls);
                const int q_off = ib * 16, x_off = ib * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t qb = qs[q_off + j];
                    dot += sub_d * static_cast<float>(KVALUES_IQ4XS_SYCL[qb & 0x0F]) * attn_usm[x_base + x_off + j];
                    dot += sub_d * static_cast<float>(KVALUES_IQ4XS_SYCL[qb >> 4])   * attn_usm[x_base + x_off + 16 + j];
                }
            }
        }
    RSL_H6_END
}

// ---- IQ1_S (block 256, 50 bytes) ----
template <std::size_t LWS_T>
inline void matvec_iq1_s_add_rmsnorm_usm_impl(
    sycl::queue& q, const void* w_bytes_usm, const float* attn_usm,
    float* hidden_usm, const float* w_norm_usm, float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    constexpr float IQ1S_DELTA = 0.125f;
    const int blocks_per_row = K / 256;
    const int bytes_per_row = blocks_per_row * 50;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    RSL_H6_BEGIN(LWS)
        const uint8_t* row = w_bytes + m * bytes_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row + b * 50;
            const float d = bits_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh_bytes = blk + 34;
            const int x_base = b * 256;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint16_t qh = static_cast<uint16_t>(qh_bytes[ib32 * 2]) | (static_cast<uint16_t>(qh_bytes[ib32 * 2 + 1]) << 8);
                const float dl = d * (2.0f * static_cast<float>((qh >> 12) & 7) + 1.0f);
                const float delta = (qh & 0x8000) ? (-IQ1S_DELTA) : (IQ1S_DELTA);
                const int x_off = x_base + ib32 * 32;
                for (int l = 0; l < 4; ++l) {
                    const std::uint32_t idx = static_cast<std::uint32_t>(qs[ib32 * 4 + l]) | ((static_cast<std::uint32_t>(qh >> (3 * l)) & 7u) << 8);
                    const std::uint64_t grid_bits = rsl::IQ1S_GRID_SYCL[idx];
                    for (int j = 0; j < 8; ++j) {
                        const std::int8_t gi = static_cast<std::int8_t>((grid_bits >> (j * 8)) & 0xFFu);
                        dot += dl * (static_cast<float>(gi) + delta) * attn_usm[x_off + l * 8 + j];
                    }
                }
            }
        }
    RSL_H6_END
}

// ---- IQ1_M (block 256, 56 bytes) ----
template <std::size_t LWS_T>
inline void matvec_iq1_m_add_rmsnorm_usm_impl(
    sycl::queue& q, const void* w_bytes_usm, const float* attn_usm,
    float* hidden_usm, const float* w_norm_usm, float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    constexpr float IQ1S_DELTA = 0.125f;
    const int blocks_per_row = K / 256;
    const int bytes_per_row = blocks_per_row * 56;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    RSL_H6_BEGIN(LWS)
        const uint8_t* row = w_bytes + m * bytes_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row + b * 56;
            const uint8_t* qs = blk;
            const uint8_t* qh = blk + 32;
            const uint8_t* sc_bytes = blk + 48;
            std::uint16_t sc[4];
            for (int ii = 0; ii < 4; ++ii)
                sc[ii] = static_cast<std::uint16_t>(sc_bytes[ii * 2]) | (static_cast<std::uint16_t>(sc_bytes[ii * 2 + 1]) << 8);
            const std::uint16_t d_bits = (std::uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float d = bits_to_f32(d_bits);
            const int x_base = b * 256;
            int x_off = 0;
            for (int ib = 0; ib < 8; ++ib) {
                const std::uint16_t s_word = sc[ib / 2];
                const int shift0 = 6 * (ib % 2), shift1 = 6 * (ib % 2) + 3;
                const float dl1 = d * (2.0f * static_cast<float>((s_word >> shift0) & 0x7u) + 1.0f);
                const float dl2 = d * (2.0f * static_cast<float>((s_word >> shift1) & 0x7u) + 1.0f);
                const std::uint8_t qh0 = qh[ib * 2], qh1 = qh[ib * 2 + 1];
                const float delta_l[4] = {
                    (qh0 & 0x08u) ? (-IQ1S_DELTA) : (IQ1S_DELTA),
                    (qh0 & 0x80u) ? (-IQ1S_DELTA) : (IQ1S_DELTA),
                    (qh1 & 0x08u) ? (-IQ1S_DELTA) : (IQ1S_DELTA),
                    (qh1 & 0x80u) ? (-IQ1S_DELTA) : (IQ1S_DELTA),
                };
                const std::size_t idx_l[4] = {
                    static_cast<std::size_t>(qs[ib * 4 + 0]) | (static_cast<std::size_t>(qh0 & 0x07u) << 8),
                    static_cast<std::size_t>(qs[ib * 4 + 1]) | (static_cast<std::size_t>((qh0 >> 4) & 0x07u) << 8),
                    static_cast<std::size_t>(qs[ib * 4 + 2]) | (static_cast<std::size_t>(qh1 & 0x07u) << 8),
                    static_cast<std::size_t>(qs[ib * 4 + 3]) | (static_cast<std::size_t>((qh1 >> 4) & 0x07u) << 8),
                };
                const float dl_l[4] = { dl1, dl1, dl2, dl2 };
                for (int l = 0; l < 4; ++l) {
                    const std::uint64_t grid_bits = rsl::IQ1S_GRID_SYCL[idx_l[l]];
                    const float dl = dl_l[l];
                    const float dl_delta = dl * delta_l[l];
                    for (int j = 0; j < 8; ++j) {
                        const std::int8_t gi = static_cast<std::int8_t>((grid_bits >> (j * 8)) & 0xFFu);
                        const float val_w = dl * static_cast<float>(gi) + dl_delta;
                        dot += val_w * attn_usm[x_base + x_off + 8 * l + j];
                    }
                }
                x_off += 32;
            }
        }
    RSL_H6_END
}

// ---- IQ2_XXS (block 256, 66 bytes) ----
template <std::size_t LWS_T>
inline void matvec_iq2_xxs_add_rmsnorm_usm_impl(
    sycl::queue& q, const void* w_bytes_usm, const float* attn_usm,
    float* hidden_usm, const float* w_norm_usm, float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 256;
    const int bytes_per_row = blocks_per_row * 66;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    RSL_H6_BEGIN(LWS)
        const uint8_t* row = w_bytes + m * bytes_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row + b * 66;
            const float d = bits_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            const uint8_t* qs = blk + 2;
            const int x_base = b * 256;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const std::uint32_t aux0 = static_cast<std::uint32_t>(qs[8 * ib32]) | (static_cast<std::uint32_t>(qs[8 * ib32 + 1]) << 8) | (static_cast<std::uint32_t>(qs[8 * ib32 + 2]) << 16) | (static_cast<std::uint32_t>(qs[8 * ib32 + 3]) << 24);
                const std::uint32_t aux1 = static_cast<std::uint32_t>(qs[8 * ib32 + 4]) | (static_cast<std::uint32_t>(qs[8 * ib32 + 5]) << 8) | (static_cast<std::uint32_t>(qs[8 * ib32 + 6]) << 16) | (static_cast<std::uint32_t>(qs[8 * ib32 + 7]) << 24);
                const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const std::size_t grid_idx = (aux0 >> (8 * l)) & 0xFFu;
                    const std::uint64_t grid_bits = rsl::IQ2XXS_GRID_SYCL[grid_idx];
                    const std::uint8_t signs = rsl::KSIGNS_IQ2XS_SYCL[(aux1 >> (7 * l)) & 127u];
                    const int x_off = x_base + ib32 * 32 + l * 8;
                    for (int j = 0; j < 8; ++j) {
                        const std::uint8_t gi = static_cast<std::uint8_t>((grid_bits >> (j * 8)) & 0xFFu);
                        const float s = (signs & rsl::KMASK_IQ2XS_SYCL[j]) ? -1.0f : 1.0f;
                        dot += db * static_cast<float>(gi) * s * attn_usm[x_off + j];
                    }
                }
            }
        }
    RSL_H6_END
}

// ---- IQ2_XS (block 256, 74 bytes) ----
template <std::size_t LWS_T>
inline void matvec_iq2_xs_add_rmsnorm_usm_impl(
    sycl::queue& q, const void* w_bytes_usm, const float* attn_usm,
    float* hidden_usm, const float* w_norm_usm, float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 256;
    const int bytes_per_row = blocks_per_row * 74;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    RSL_H6_BEGIN(LWS)
        const uint8_t* row = w_bytes + m * bytes_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row + b * 74;
            const float d = bits_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            const uint8_t* qs = blk + 2;
            const uint8_t* scales = blk + 2 + 64;
            const int x_base = b * 256;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const std::uint8_t scale_byte = scales[ib32];
                const float db_lo = d * (0.5f + static_cast<float>(scale_byte & 0x0Fu)) * 0.25f;
                const float db_hi = d * (0.5f + static_cast<float>(scale_byte >> 4)) * 0.25f;
                const int base = 8 * ib32;
                for (int l = 0; l < 4; ++l) {
                    const std::uint16_t qd = static_cast<std::uint16_t>(qs[base + 2 * l]) | (static_cast<std::uint16_t>(qs[base + 2 * l + 1]) << 8);
                    const std::size_t grid_idx = static_cast<std::size_t>(qd & 0x1FFu);
                    const std::size_t sign_idx = static_cast<std::size_t>(qd >> 9);
                    const std::uint64_t grid_bits = rsl::IQ2XS_GRID_SYCL[grid_idx];
                    const std::uint8_t signs = rsl::KSIGNS_IQ2XS_SYCL[sign_idx];
                    const float db = (l < 2) ? db_lo : db_hi;
                    const int x_off = x_base + ib32 * 32 + l * 8;
                    for (int j = 0; j < 8; ++j) {
                        const std::uint8_t gi = static_cast<std::uint8_t>((grid_bits >> (j * 8)) & 0xFFu);
                        const float s = (signs & rsl::KMASK_IQ2XS_SYCL[j]) ? -1.0f : 1.0f;
                        dot += db * static_cast<float>(gi) * s * attn_usm[x_off + j];
                    }
                }
            }
        }
    RSL_H6_END
}

// ---- IQ2_S (block 256, 82 bytes) ----
template <std::size_t LWS_T>
inline void matvec_iq2_s_add_rmsnorm_usm_impl(
    sycl::queue& q, const void* w_bytes_usm, const float* attn_usm,
    float* hidden_usm, const float* w_norm_usm, float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 256;
    const int bytes_per_row = blocks_per_row * 82;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    RSL_H6_BEGIN(LWS)
        const uint8_t* row = w_bytes + m * bytes_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row + b * 82;
            const float d = bits_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            const uint8_t* qs_lo = blk + 2;
            const uint8_t* signs = blk + 2 + 32;
            const uint8_t* qh = blk + 2 + 64;
            const uint8_t* scales = blk + 2 + 64 + 8;
            const int x_base = b * 256;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const std::uint8_t scale_byte = scales[ib32];
                const float db_lo = d * (0.5f + static_cast<float>(scale_byte & 0x0Fu)) * 0.25f;
                const float db_hi = d * (0.5f + static_cast<float>(scale_byte >> 4)) * 0.25f;
                const int qs_off = ib32 * 4;
                const std::uint8_t qh_byte = qh[ib32];
                for (int l = 0; l < 4; ++l) {
                    const std::size_t high_bits = (static_cast<std::size_t>(qh_byte) << (8 - 2 * l)) & 0x300u;
                    const std::size_t grid_idx = static_cast<std::size_t>(qs_lo[qs_off + l]) | high_bits;
                    const std::uint8_t sign_byte = signs[qs_off + l];
                    const std::uint64_t grid_bits = rsl::IQ2S_GRID_SYCL[grid_idx];
                    const float db = (l < 2) ? db_lo : db_hi;
                    const int x_off = x_base + ib32 * 32 + l * 8;
                    for (int j = 0; j < 8; ++j) {
                        const std::uint8_t gi = static_cast<std::uint8_t>((grid_bits >> (j * 8)) & 0xFFu);
                        const float s = (sign_byte & rsl::KMASK_IQ2XS_SYCL[j]) ? -1.0f : 1.0f;
                        dot += db * static_cast<float>(gi) * s * attn_usm[x_off + j];
                    }
                }
            }
        }
    RSL_H6_END
}

// ---- IQ3_XXS (block 256, 98 bytes) ----
template <std::size_t LWS_T>
inline void matvec_iq3_xxs_add_rmsnorm_usm_impl(
    sycl::queue& q, const void* w_bytes_usm, const float* attn_usm,
    float* hidden_usm, const float* w_norm_usm, float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 256;
    const int bytes_per_row = blocks_per_row * 98;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    RSL_H6_BEGIN(LWS)
        const uint8_t* row = w_bytes + m * bytes_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row + b * 98;
            const float d = bits_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            const uint8_t* qs_grid = blk + 2;
            const uint8_t* qs_sas = blk + 2 + 64;
            const int x_base = b * 256;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const std::uint32_t aux32 = static_cast<std::uint32_t>(qs_sas[4 * ib32]) | (static_cast<std::uint32_t>(qs_sas[4 * ib32 + 1]) << 8) | (static_cast<std::uint32_t>(qs_sas[4 * ib32 + 2]) << 16) | (static_cast<std::uint32_t>(qs_sas[4 * ib32 + 3]) << 24);
                const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
                const int qs_off = 8 * ib32;
                for (int l = 0; l < 4; ++l) {
                    const std::size_t g1_idx = static_cast<std::size_t>(qs_grid[qs_off + 2 * l]);
                    const std::size_t g2_idx = static_cast<std::size_t>(qs_grid[qs_off + 2 * l + 1]);
                    const std::uint32_t grid1 = rsl::IQ3XXS_GRID_SYCL[g1_idx];
                    const std::uint32_t grid2 = rsl::IQ3XXS_GRID_SYCL[g2_idx];
                    const std::uint8_t signs = rsl::KSIGNS_IQ2XS_SYCL[(aux32 >> (7 * l)) & 127u];
                    const int x_off = x_base + ib32 * 32 + l * 8;
                    for (int j = 0; j < 4; ++j) {
                        const std::uint8_t g1 = static_cast<std::uint8_t>((grid1 >> (j * 8)) & 0xFFu);
                        const std::uint8_t g2 = static_cast<std::uint8_t>((grid2 >> (j * 8)) & 0xFFu);
                        const float s_lo = (signs & rsl::KMASK_IQ2XS_SYCL[j]) ? -1.0f : 1.0f;
                        const float s_hi = (signs & rsl::KMASK_IQ2XS_SYCL[j + 4]) ? -1.0f : 1.0f;
                        dot += db * static_cast<float>(g1) * s_lo * attn_usm[x_off + j];
                        dot += db * static_cast<float>(g2) * s_hi * attn_usm[x_off + j + 4];
                    }
                }
            }
        }
    RSL_H6_END
}

// ---- IQ3_S (block 256, 110 bytes) ----
template <std::size_t LWS_T>
inline void matvec_iq3_s_add_rmsnorm_usm_impl(
    sycl::queue& q, const void* w_bytes_usm, const float* attn_usm,
    float* hidden_usm, const float* w_norm_usm, float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 256;
    const int bytes_per_row = blocks_per_row * 110;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    RSL_H6_BEGIN(LWS)
        const uint8_t* row = w_bytes + m * bytes_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row + b * 110;
            const float d = bits_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 2 + 64;
            const uint8_t* signs = blk + 2 + 64 + 8;
            const uint8_t* scales = blk + 2 + 64 + 8 + 32;
            const int x_base = b * 256;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const int pair = ib32 >> 1;
                const std::uint8_t scale_byte = scales[pair];
                const float db = (ib32 & 1)
                    ? d * (1.0f + 2.0f * static_cast<float>(scale_byte >> 4))
                    : d * (1.0f + 2.0f * static_cast<float>(scale_byte & 0x0Fu));
                const int qs_off = ib32 * 8, signs_off = ib32 * 4;
                const std::uint8_t qh_byte = qh[ib32];
                const int x_off_block = ib32 * 32;
                for (int l = 0; l < 4; ++l) {
                    const std::size_t g1_idx = static_cast<std::size_t>(qs[qs_off + 2 * l]) | ((static_cast<std::size_t>(qh_byte) << (8 - 2 * l)) & 0x100u);
                    const std::size_t g2_idx = static_cast<std::size_t>(qs[qs_off + 2 * l + 1]) | ((static_cast<std::size_t>(qh_byte) << (7 - 2 * l)) & 0x100u);
                    const std::uint32_t grid1 = rsl::IQ3S_GRID_SYCL[g1_idx];
                    const std::uint32_t grid2 = rsl::IQ3S_GRID_SYCL[g2_idx];
                    const std::uint8_t sign_byte = signs[signs_off + l];
                    const int x_off = x_base + x_off_block + l * 8;
                    for (int j = 0; j < 4; ++j) {
                        const std::uint8_t g1 = static_cast<std::uint8_t>((grid1 >> (j * 8)) & 0xFFu);
                        const std::uint8_t g2 = static_cast<std::uint8_t>((grid2 >> (j * 8)) & 0xFFu);
                        const float s_lo = (sign_byte & rsl::KMASK_IQ2XS_SYCL[j]) ? -1.0f : 1.0f;
                        const float s_hi = (sign_byte & rsl::KMASK_IQ2XS_SYCL[j + 4]) ? -1.0f : 1.0f;
                        dot += db * static_cast<float>(g1) * s_lo * attn_usm[x_off + j];
                        dot += db * static_cast<float>(g2) * s_hi * attn_usm[x_off + j + 4];
                    }
                }
            }
        }
    RSL_H6_END
}

// ---- PTQ1_0 (block 128, 28 bytes) ----
// Trit decode identical to `matvec_ptq1_0_packed_f32_usm_impl`; the d scale
// folds per block into `dot`, then RSL_H6_END adds the residual + rmsnorm.
template <std::size_t LWS_T>
inline void matvec_ptq1_0_add_rmsnorm_usm_impl(
    sycl::queue& q, const void* w_bytes_usm, const float* attn_usm,
    float* hidden_usm, const float* w_norm_usm, float* y_norm_usm,
    int M, int K, float eps) {
    constexpr std::size_t LWS = LWS_T;
    const int blocks_per_row = K / 128;
    const int bytes_per_row = blocks_per_row * 28;
    const uint8_t* w_bytes = static_cast<const uint8_t*>(w_bytes_usm);
    RSL_H6_BEGIN(LWS)
        const uint8_t pow3[5] = {1, 3, 9, 27, 81};
        const uint8_t* row = w_bytes + m * bytes_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row + b * 28;
            const uint8_t* qs = blk;
            const uint8_t* qh = blk + 24;
            const float d = bits_to_f32(static_cast<uint16_t>(blk[26])
                                        | (static_cast<uint16_t>(blk[27]) << 8));
            const int x_base = b * 128;
            float sum = 0.0f;
            for (int n = 0; n < 5; ++n) {
                const uint8_t p3 = pow3[n];
                const int e0 = x_base + n * 16;
                for (int mm = 0; mm < 16; ++mm) {
                    const int trit = ((static_cast<int>(static_cast<uint8_t>(qs[mm] * p3)) * 3) >> 8) - 1;
                    sum += static_cast<float>(trit) * attn_usm[e0 + mm];
                }
            }
            for (int n = 0; n < 5; ++n) {
                const uint8_t p3 = pow3[n];
                const int e0 = x_base + 80 + n * 8;
                for (int mm = 0; mm < 8; ++mm) {
                    const int trit = ((static_cast<int>(static_cast<uint8_t>(qs[16 + mm] * p3)) * 3) >> 8) - 1;
                    sum += static_cast<float>(trit) * attn_usm[e0 + mm];
                }
            }
            for (int n = 0; n < 4; ++n) {
                const uint8_t p3 = pow3[n];
                const int e0 = x_base + 120 + n * 2;
                for (int hh = 0; hh < 2; ++hh) {
                    const int trit = ((static_cast<int>(static_cast<uint8_t>(qh[hh] * p3)) * 3) >> 8) - 1;
                    sum += static_cast<float>(trit) * attn_usm[e0 + hh];
                }
            }
            dot += d * sum;
        }
    RSL_H6_END
}

extern "C" {

#define RSL_H6_WRAPPER_BODY(IMPL) \
    if (s == nullptr || w_bytes_usm == nullptr || attn_usm == nullptr \
        || hidden_usm == nullptr || w_norm_usm == nullptr || y_norm_usm == nullptr) return; \
    if (M <= 0 || K <= 0) return; \
    auto& q = s->q; \
    const int eff_lws = (lws <= 0) ? 128 : lws; \
    switch (eff_lws) { \
        case 32:  IMPL<32>(q, w_bytes_usm, attn_usm, hidden_usm, w_norm_usm, y_norm_usm, M, K, eps); break; \
        case 64:  IMPL<64>(q, w_bytes_usm, attn_usm, hidden_usm, w_norm_usm, y_norm_usm, M, K, eps); break; \
        case 128: IMPL<128>(q, w_bytes_usm, attn_usm, hidden_usm, w_norm_usm, y_norm_usm, M, K, eps); break; \
        case 256: IMPL<256>(q, w_bytes_usm, attn_usm, hidden_usm, w_norm_usm, y_norm_usm, M, K, eps); break; \
        default:  IMPL<128>(q, w_bytes_usm, attn_usm, hidden_usm, w_norm_usm, y_norm_usm, M, K, eps); break; \
    }

void rsl_matvec_q8_0_add_rmsnorm_usm(rsl_stream* s, const void* w_bytes_usm,
    const float* attn_usm, float* hidden_usm, const float* w_norm_usm,
    float* y_norm_usm, int M, int K, float eps, int lws)
    RSL_FFI_BODY_VOID("rsl_matvec_q8_0_add_rmsnorm_usm", {
    if (K % 32 != 0) return;
    RSL_H6_WRAPPER_BODY(matvec_q8_0_add_rmsnorm_usm_impl)
})

void rsl_matvec_q5_k_add_rmsnorm_usm(rsl_stream* s, const void* w_bytes_usm,
    const float* attn_usm, float* hidden_usm, const float* w_norm_usm,
    float* y_norm_usm, int M, int K, float eps, int lws)
    RSL_FFI_BODY_VOID("rsl_matvec_q5_k_add_rmsnorm_usm", {
    if (K % 256 != 0) return;
    RSL_H6_WRAPPER_BODY(matvec_q5_k_add_rmsnorm_usm_impl)
})

void rsl_matvec_q6_k_add_rmsnorm_usm(rsl_stream* s, const void* w_bytes_usm,
    const float* attn_usm, float* hidden_usm, const float* w_norm_usm,
    float* y_norm_usm, int M, int K, float eps, int lws)
    RSL_FFI_BODY_VOID("rsl_matvec_q6_k_add_rmsnorm_usm", {
    if (K % 256 != 0) return;
    RSL_H6_WRAPPER_BODY(matvec_q6_k_add_rmsnorm_usm_impl)
})

void rsl_matvec_iq4_nl_add_rmsnorm_usm(rsl_stream* s, const void* w_bytes_usm,
    const float* attn_usm, float* hidden_usm, const float* w_norm_usm,
    float* y_norm_usm, int M, int K, float eps, int lws)
    RSL_FFI_BODY_VOID("rsl_matvec_iq4_nl_add_rmsnorm_usm", {
    if (K % 32 != 0) return;
    RSL_H6_WRAPPER_BODY(matvec_iq4_nl_add_rmsnorm_usm_impl)
})

void rsl_matvec_iq4_xs_add_rmsnorm_usm(rsl_stream* s, const void* w_bytes_usm,
    const float* attn_usm, float* hidden_usm, const float* w_norm_usm,
    float* y_norm_usm, int M, int K, float eps, int lws)
    RSL_FFI_BODY_VOID("rsl_matvec_iq4_xs_add_rmsnorm_usm", {
    if (K % 256 != 0) return;
    RSL_H6_WRAPPER_BODY(matvec_iq4_xs_add_rmsnorm_usm_impl)
})

void rsl_matvec_iq1_s_add_rmsnorm_usm(rsl_stream* s, const void* w_bytes_usm,
    const float* attn_usm, float* hidden_usm, const float* w_norm_usm,
    float* y_norm_usm, int M, int K, float eps, int lws)
    RSL_FFI_BODY_VOID("rsl_matvec_iq1_s_add_rmsnorm_usm", {
    if (K % 256 != 0) return;
    RSL_H6_WRAPPER_BODY(matvec_iq1_s_add_rmsnorm_usm_impl)
})

void rsl_matvec_iq1_m_add_rmsnorm_usm(rsl_stream* s, const void* w_bytes_usm,
    const float* attn_usm, float* hidden_usm, const float* w_norm_usm,
    float* y_norm_usm, int M, int K, float eps, int lws)
    RSL_FFI_BODY_VOID("rsl_matvec_iq1_m_add_rmsnorm_usm", {
    if (K % 256 != 0) return;
    RSL_H6_WRAPPER_BODY(matvec_iq1_m_add_rmsnorm_usm_impl)
})

void rsl_matvec_iq2_xxs_add_rmsnorm_usm(rsl_stream* s, const void* w_bytes_usm,
    const float* attn_usm, float* hidden_usm, const float* w_norm_usm,
    float* y_norm_usm, int M, int K, float eps, int lws)
    RSL_FFI_BODY_VOID("rsl_matvec_iq2_xxs_add_rmsnorm_usm", {
    if (K % 256 != 0) return;
    RSL_H6_WRAPPER_BODY(matvec_iq2_xxs_add_rmsnorm_usm_impl)
})

void rsl_matvec_iq2_xs_add_rmsnorm_usm(rsl_stream* s, const void* w_bytes_usm,
    const float* attn_usm, float* hidden_usm, const float* w_norm_usm,
    float* y_norm_usm, int M, int K, float eps, int lws)
    RSL_FFI_BODY_VOID("rsl_matvec_iq2_xs_add_rmsnorm_usm", {
    if (K % 256 != 0) return;
    RSL_H6_WRAPPER_BODY(matvec_iq2_xs_add_rmsnorm_usm_impl)
})

void rsl_matvec_iq2_s_add_rmsnorm_usm(rsl_stream* s, const void* w_bytes_usm,
    const float* attn_usm, float* hidden_usm, const float* w_norm_usm,
    float* y_norm_usm, int M, int K, float eps, int lws)
    RSL_FFI_BODY_VOID("rsl_matvec_iq2_s_add_rmsnorm_usm", {
    if (K % 256 != 0) return;
    RSL_H6_WRAPPER_BODY(matvec_iq2_s_add_rmsnorm_usm_impl)
})

void rsl_matvec_iq3_xxs_add_rmsnorm_usm(rsl_stream* s, const void* w_bytes_usm,
    const float* attn_usm, float* hidden_usm, const float* w_norm_usm,
    float* y_norm_usm, int M, int K, float eps, int lws)
    RSL_FFI_BODY_VOID("rsl_matvec_iq3_xxs_add_rmsnorm_usm", {
    if (K % 256 != 0) return;
    RSL_H6_WRAPPER_BODY(matvec_iq3_xxs_add_rmsnorm_usm_impl)
})

void rsl_matvec_iq3_s_add_rmsnorm_usm(rsl_stream* s, const void* w_bytes_usm,
    const float* attn_usm, float* hidden_usm, const float* w_norm_usm,
    float* y_norm_usm, int M, int K, float eps, int lws)
    RSL_FFI_BODY_VOID("rsl_matvec_iq3_s_add_rmsnorm_usm", {
    if (K % 256 != 0) return;
    RSL_H6_WRAPPER_BODY(matvec_iq3_s_add_rmsnorm_usm_impl)
})

void rsl_matvec_ptq1_0_add_rmsnorm_usm(rsl_stream* s, const void* w_bytes_usm,
    const float* attn_usm, float* hidden_usm, const float* w_norm_usm,
    float* y_norm_usm, int M, int K, float eps, int lws)
    RSL_FFI_BODY_VOID("rsl_matvec_ptq1_0_add_rmsnorm_usm", {
    if (K % 128 != 0) return;
    RSL_H6_WRAPPER_BODY(matvec_ptq1_0_add_rmsnorm_usm_impl)
})

// Rotary positional embedding, half-split (neox / HF-converted-GGUF
// convention): for each head, pair (qk[j], qk[j + head_dim/2]) gets
// rotated by angle = pos * inv_freq[j]. In-place on qk. Work-item per
// (head, j) pair; head_dim/2 pairs per head.
void rsl_rope(rsl_stream* s,
              uint16_t* qk, int n_heads, int head_dim, int pos,
              const uint16_t* inv_freq) RSL_FFI_BODY_VOID("rsl_rope", {
    if (s == nullptr || qk == nullptr || inv_freq == nullptr) return;
    if (n_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0) return;
    auto& q = s->q;
    const int half = head_dim / 2;
    const std::size_t total = static_cast<std::size_t>(n_heads) * head_dim;
    auto* qk_d = sycl::malloc_device<uint16_t>(total, q);
    auto* freq_d = sycl::malloc_device<uint16_t>(half, q);
    if (!qk_d || !freq_d) {
        if (qk_d) sycl::free(qk_d, q);
        if (freq_d) sycl::free(freq_d, q);
        return;
    }
    q.memcpy(qk_d, qk, total * sizeof(uint16_t));
    q.memcpy(freq_d, inv_freq, half * sizeof(uint16_t));
    q.wait();
    const int rope_total = n_heads * half;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(rope_total)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int flat = static_cast<int>(it.get_global_id(0));
            if (flat >= rope_total) return;
            const int head = flat / half;
            const int j = flat % half;
            const float freq = bits_to_f32(freq_d[j]);
            const float angle = static_cast<float>(pos) * freq;
            const float c = sycl::cos(angle);
            const float si = sycl::sin(angle);
            const int base = head * head_dim;
            const float x0 = bits_to_f32(qk_d[base + j]);
            const float x1 = bits_to_f32(qk_d[base + j + half]);
            qk_d[base + j] = f32_to_bits(x0 * c - x1 * si);
            qk_d[base + j + half] = f32_to_bits(x0 * si + x1 * c);
        });
    }).wait();
    q.memcpy(qk, qk_d, total * sizeof(uint16_t)).wait();
    sycl::free(qk_d, q);
    sycl::free(freq_d, q);
})

// In-place softmax across the kv_len dimension, fused with the
// `scale` multiply and (optional) additive mask. Layout:
//   qk_scores[n_heads, seq, kv_len], row-major.
// Each work-item handles one (head, query) pair — a `kv_len`-wide
// pass that does max + exp/sum + normalize in three loops. We use
// the standard "subtract max before exp" trick for numerical
// stability.
//
// `mask` is optional: when null we treat it as all-zeros (no
// position is masked).
void rsl_softmax_attn(rsl_stream* s,
                      uint16_t* qk_scores, const uint16_t* mask,
                      int n_heads, int seq, int kv_len, float scale) RSL_FFI_BODY_VOID("rsl_softmax_attn", {
    if (s == nullptr || qk_scores == nullptr) return;
    if (n_heads <= 0 || seq <= 0 || kv_len <= 0) return;
    auto& q = s->q;
    const std::size_t total =
        static_cast<std::size_t>(n_heads) * seq * kv_len;
    auto* scores_d = sycl::malloc_device<uint16_t>(total, q);
    uint16_t* mask_d = nullptr;
    if (mask) {
        mask_d = sycl::malloc_device<uint16_t>(kv_len, q);
        if (!mask_d) {
            sycl::free(scores_d, q);
            return;
        }
        q.memcpy(mask_d, mask, kv_len * sizeof(uint16_t));
    }
    q.memcpy(scores_d, qk_scores, total * sizeof(uint16_t));
    q.wait();
    const bool has_mask = (mask_d != nullptr);
    const int softmax_total = n_heads * seq;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(softmax_total)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int flat = static_cast<int>(it.get_global_id(0));
            if (flat >= softmax_total) return;
            const int head = flat / seq;
            const int q_pos = flat % seq;
            const int base =
                head * seq * kv_len + q_pos * kv_len;

            // Pass 1: find max for numerical stability.
            float m = -INFINITY;
            for (int k = 0; k < kv_len; ++k) {
                float v = bits_to_f32(scores_d[base + k]) * scale;
                if (has_mask) v += bits_to_f32(mask_d[k]);
                if (v > m) m = v;
            }
            // Pass 2: exp(v - m), accumulate sum, write the exp back.
            float sum = 0.0f;
            for (int k = 0; k < kv_len; ++k) {
                float v = bits_to_f32(scores_d[base + k]) * scale;
                if (has_mask) v += bits_to_f32(mask_d[k]);
                float e = sycl::exp(v - m);
                scores_d[base + k] = f32_to_bits(e);
                sum += e;
            }
            // Pass 3: normalize.
            const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
            for (int k = 0; k < kv_len; ++k) {
                float e = bits_to_f32(scores_d[base + k]) * inv_sum;
                scores_d[base + k] = f32_to_bits(e);
            }
        });
    }).wait();
    q.memcpy(qk_scores, scores_d, total * sizeof(uint16_t)).wait();
    sycl::free(scores_d, q);
    if (mask_d) sycl::free(mask_d, q);
})

// SwiGLU activation: out[i] = silu(x[i]) * y[i] where
// silu(v) = v * sigmoid(v) = v / (1 + exp(-v)).
// One work-item per element.
void rsl_silu_mul(rsl_stream* s,
                  const uint16_t* x, const uint16_t* y, uint16_t* out, int n) RSL_FFI_BODY_VOID("rsl_silu_mul", {
    if (s == nullptr || x == nullptr || y == nullptr || out == nullptr) return;
    if (n <= 0) return;
    auto& q = s->q;
    const std::size_t total = static_cast<std::size_t>(n);
    auto* xd = sycl::malloc_device<uint16_t>(total, q);
    auto* yd = sycl::malloc_device<uint16_t>(total, q);
    auto* od = sycl::malloc_device<uint16_t>(total, q);
    if (!xd || !yd || !od) {
        if (xd) sycl::free(xd, q);
        if (yd) sycl::free(yd, q);
        if (od) sycl::free(od, q);
        return;
    }
    q.memcpy(xd, x, total * sizeof(uint16_t));
    q.memcpy(yd, y, total * sizeof(uint16_t));
    q.wait();
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(total)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const std::size_t i = it.get_global_id(0);
            if (i >= total) return;
            const float xv = bits_to_f32(xd[i]);
            const float yv = bits_to_f32(yd[i]);
            // silu(x) = x * sigmoid(x); 1 / (1 + exp(-x)) is the
            // numerically stable form for both signs.
            const float silu = xv / (1.0f + sycl::exp(-xv));
            od[i] = f32_to_bits(silu * yv);
        });
    }).wait();
    q.memcpy(out, od, total * sizeof(uint16_t)).wait();
    sycl::free(xd, q);
    sycl::free(yd, q);
    sycl::free(od, q);
})

// Gather rows from `table[V, d]` indexed by `ids[N]` into `out[N, d]`.
// Negative ids (or ids beyond table bounds) produce a zero row — same
// safety net the CPU side uses for tokens that decode-then-detokenize
// outside the vocab.
void rsl_embedding_lookup(rsl_stream* s,
                          const uint16_t* table, const int32_t* ids,
                          uint16_t* out, int n_ids, int d) RSL_FFI_BODY_VOID("rsl_embedding_lookup", {
    if (s == nullptr || table == nullptr || ids == nullptr || out == nullptr) return;
    if (n_ids <= 0 || d <= 0) return;
    auto& q = s->q;
    // The table can be large; copy into device memory once per call.
    // A persistent-table caching layer is a v1.x optimization.
    // For now we just need correctness on the GPU side.
    // NOTE: callers that already have `table` resident in USM should
    // bypass this function — that's the path the engine will take in
    // Phase 4 once load-time placement is in place.
    const std::size_t out_sz = static_cast<std::size_t>(n_ids) * d;
    auto* td = sycl::malloc_device<uint16_t>(0, q);  // sized below.
    (void)td;
    // We don't know V here — caller passes `table` sized [V, d] but we
    // only need the rows we look up. Two options:
    //   1. Copy the entire table (caller knows V).
    //   2. Gather row-by-row from the host pointer (slow if N is large).
    // For Phase 3.1 we expect this to be called only at the very start
    // of a forward pass with N tiny (decode: N=1; prefill: N up to
    // ctx_size). The CPU-side host pointer + small-N case → row-by-row
    // is fine.
    auto* od = sycl::malloc_device<uint16_t>(out_sz, q);
    auto* ids_d = sycl::malloc_device<int32_t>(n_ids, q);
    if (!od || !ids_d) {
        if (od) sycl::free(od, q);
        if (ids_d) sycl::free(ids_d, q);
        return;
    }
    q.memcpy(ids_d, ids, n_ids * sizeof(int32_t)).wait();

    // For each id, host-side memcpy the row into `od`. This avoids
    // staging the full table just to fetch a handful of rows.
    // (Negative ids zero the row.)
    for (int i = 0; i < n_ids; ++i) {
        const int32_t row = ids[i];
        if (row < 0) {
            q.memset(od + static_cast<std::size_t>(i) * d, 0,
                     d * sizeof(uint16_t));
        } else {
            q.memcpy(od + static_cast<std::size_t>(i) * d,
                     table + static_cast<std::size_t>(row) * d,
                     d * sizeof(uint16_t));
        }
    }
    q.wait();
    q.memcpy(out, od, out_sz * sizeof(uint16_t)).wait();
    sycl::free(od, q);
    sycl::free(ids_d, q);
})


// Phase 4+ kernels — stubs in both modes. Filled in alongside the
// hybrid CPU/GPU model forward pass.
void rsl_gemm_q4k_f16(rsl_stream*, const void*, const uint16_t*, uint16_t*,
                      int, int, int) {
    // phase 4
}

void rsl_gemm_q8_0_f16(rsl_stream*, const void*, const uint16_t*, uint16_t*,
                       int, int, int) {
    // phase 4
}

void rsl_sample_argmax(rsl_stream*, const uint16_t*, int, int32_t*) {
    // phase 3.2 — full sampler stays on the CPU for v1; argmax on
    // GPU only matters once we add speculative decoding's
    // verification step.
}

// ----- NVFP4 kernels -----
//
// Hardware FP4 tensor cores are Blackwell-only; on Intel / AMD GPUs
// we software-decode FP4 → f32 inside the kernel and accumulate in
// f32, then round to f16 on store. This is correctness-preserving
// (FP4's non-uniform spacing carries through unchanged) but doesn't
// hit Blackwell's 2× BF16 throughput rate. The memory savings (~8×
// over F32 weights, ~4× over F16) are real on every backend.
//
// Both kernels live behind the same SYCL device path as the rest
// of the GEMM family. The non-SYCL stubs return zero-output.


namespace {

// E2M1 codebook (mirrors `rustllama_kernels_cpu::nvfp4::NVFP4_CODEBOOK`).
// Sixteen f32 values indexed by the 4-bit code. Kept inside the
// kernel TU so the GPU side has the table without an extra device
// pointer crossing the ABI.
constexpr float kNvfp4Codebook[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// FP8 E4M3 → f32 for the NVFP4 block scales: the one decoder, `rsl_mx_e4m3_to_f32`.
// (This one had computed 2^e by `native::powr`, which is not exact — the scales could
// differ from the CPU reference's in the last bits.)
inline float e4m3_to_f32_dev(uint8_t b) { return rsl_mx_e4m3_to_f32(b); }

}  // namespace

void rsl_dequant_nvfp4(rsl_stream* s,
                       const void* w_nvfp4,
                       uint16_t* out,
                       int n_blocks) {
    if (s == nullptr || w_nvfp4 == nullptr || out == nullptr) return;
    if (n_blocks <= 0) return;
    auto& q = s->q;
    constexpr int kBlockBytes = 9;
    constexpr int kBlockElems = 16;
    const std::size_t in_sz = static_cast<std::size_t>(n_blocks) * kBlockBytes;
    const std::size_t out_sz = static_cast<std::size_t>(n_blocks) * kBlockElems;
    auto* wd = sycl::malloc_device<uint8_t>(in_sz, q);
    auto* od = sycl::malloc_device<uint16_t>(out_sz, q);
    if (!wd || !od) {
        if (wd) sycl::free(wd, q);
        if (od) sycl::free(od, q);
        return;
    }
    q.memcpy(wd, w_nvfp4, in_sz);
    q.wait();
    // One work-item per block; each unpacks 8 bytes → 16 f16s.
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n_blocks)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int b = static_cast<int>(it.get_global_id(0));
            if (b >= n_blocks) return;
            const int in_off = b * kBlockBytes;
            const int out_off = b * kBlockElems;
            const float scale = e4m3_to_f32_dev(wd[in_off + 8]);
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = wd[in_off + j];
                const int lo = byte & 0x0F;
                const int hi = (byte >> 4) & 0x0F;
                od[out_off + j * 2] = f32_to_bits(kNvfp4Codebook[lo] * scale);
                od[out_off + j * 2 + 1] = f32_to_bits(kNvfp4Codebook[hi] * scale);
            }
        });
    }).wait();
    q.memcpy(out, od, out_sz * sizeof(uint16_t)).wait();
    sycl::free(wd, q);
    sycl::free(od, q);
}

void rsl_matvec_nvfp4_f16(rsl_stream* s,
                          const void* w_nvfp4,
                          const uint16_t* x,
                          uint16_t* out,
                          int M, int K) {
    if (s == nullptr || w_nvfp4 == nullptr || x == nullptr || out == nullptr) return;
    if (M <= 0 || K <= 0) return;
    constexpr int kBlockBytes = 9;
    constexpr int kBlockElems = 16;
    if ((K % kBlockElems) != 0) return;  // shape constraint
    const int blocks_per_row = K / kBlockElems;
    auto& q = s->q;
    const std::size_t w_sz =
        static_cast<std::size_t>(M) * blocks_per_row * kBlockBytes;
    const std::size_t x_sz = static_cast<std::size_t>(K) * sizeof(uint16_t);
    const std::size_t out_sz = static_cast<std::size_t>(M) * sizeof(uint16_t);
    auto* wd = sycl::malloc_device<uint8_t>(w_sz, q);
    auto* xd = sycl::malloc_device<uint16_t>(K, q);
    auto* od = sycl::malloc_device<uint16_t>(M, q);
    if (!wd || !xd || !od) {
        if (wd) sycl::free(wd, q);
        if (xd) sycl::free(xd, q);
        if (od) sycl::free(od, q);
        return;
    }
    q.memcpy(wd, w_nvfp4, w_sz);
    q.memcpy(xd, x, x_sz);
    q.wait();
    // One work-item per output row. Per row: walk blocks_per_row
    // blocks, dequant inline, accumulate dot-product in f32.
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(M)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int row = static_cast<int>(it.get_global_id(0));
            if (row >= M) return;
            const int row_start = row * blocks_per_row * kBlockBytes;
            float acc = 0.0f;
            for (int b = 0; b < blocks_per_row; ++b) {
                const int off = row_start + b * kBlockBytes;
                const float scale = e4m3_to_f32_dev(wd[off + 8]);
                for (int j = 0; j < 8; ++j) {
                    const uint8_t byte = wd[off + j];
                    const int lo = byte & 0x0F;
                    const int hi = (byte >> 4) & 0x0F;
                    const int x_idx = b * kBlockElems + j * 2;
                    acc += scale * kNvfp4Codebook[lo] * bits_to_f32(xd[x_idx]);
                    acc += scale * kNvfp4Codebook[hi] * bits_to_f32(xd[x_idx + 1]);
                }
            }
            od[row] = f32_to_bits(acc);
        });
    }).wait();
    q.memcpy(out, od, out_sz).wait();
    sycl::free(wd, q);
    sycl::free(xd, q);
    sycl::free(od, q);
}

// G5: K-quant → F32 dequant kernels (USM-in/USM-out). Used by the
// quantize pipeline to skip CPU dequant for IQ tensors whose source
// is Q3_K / Q4_K / Q5_K / Q6_K. Caller manages USM buffers; this fn
// just dispatches the kernel and waits.
//
// Per-block work-item topology (one work-item per 256-element
// super-block): trivially parallel, no cross-block dependence. For
// an 80 MiB Q4_K tensor that's ~80000 work-items — saturates the
// iGPU's EUs easily. Arithmetic mirrors the CPU references in
// rustllama_gguf::dequant exactly so parity tests can pin them.

void rsl_dequant_q4_k_to_f32_usm(rsl_stream* s,
                                  const void* bytes_usm,
                                  float* out_usm,
                                  int n_blocks) {
    if (s == nullptr || bytes_usm == nullptr || out_usm == nullptr) return;
    if (n_blocks <= 0) return;
    auto& q = s->q;
    const uint8_t* bytes = static_cast<const uint8_t*>(bytes_usm);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n_blocks), [=](sycl::id<1> id) {
            const int b = static_cast<int>(id[0]);
            const uint8_t* blk = bytes + b * 144;
            uint16_t d_bits = static_cast<uint16_t>(blk[0])
                              | (static_cast<uint16_t>(blk[1]) << 8);
            uint16_t dmin_bits = static_cast<uint16_t>(blk[2])
                                 | (static_cast<uint16_t>(blk[3]) << 8);
            const float d = bits_to_f32(d_bits);
            const float dmin = bits_to_f32(dmin_bits);
            const uint8_t* sb = blk + 4;
            uint8_t sc[8], mn[8];
            for (int j = 0; j < 8; ++j) {
                if (j < 4) {
                    sc[j] = sb[j] & 0x3F;
                    mn[j] = sb[j + 4] & 0x3F;
                } else {
                    sc[j] = (sb[j + 4] & 0x0F) | ((sb[j - 4] >> 6) << 4);
                    mn[j] = (sb[j + 4] >> 4) | ((sb[j] >> 6) << 4);
                }
            }
            const uint8_t* qs = blk + 16;
            float* out_blk = out_usm + b * 256;
            for (int group = 0; group < 4; ++group) {
                const uint8_t* qc = qs + group * 32;
                const float d_lo = d * static_cast<float>(sc[group * 2]);
                const float m_lo = dmin * static_cast<float>(mn[group * 2]);
                const float d_hi = d * static_cast<float>(sc[group * 2 + 1]);
                const float m_hi = dmin * static_cast<float>(mn[group * 2 + 1]);
                const int dst_lo = group * 64;
                for (int l = 0; l < 32; ++l) {
                    const uint8_t qb = qc[l];
                    out_blk[dst_lo + l] =
                        d_lo * static_cast<float>(qb & 0x0F) - m_lo;
                    out_blk[dst_lo + 32 + l] =
                        d_hi * static_cast<float>(qb >> 4) - m_hi;
                }
            }
        });
    }).wait();
}

void rsl_dequant_q3_k_to_f32_usm(rsl_stream* s,
                                  const void* bytes_usm,
                                  float* out_usm,
                                  int n_blocks) {
    if (s == nullptr || bytes_usm == nullptr || out_usm == nullptr) return;
    if (n_blocks <= 0) return;
    auto& q = s->q;
    const uint8_t* bytes = static_cast<const uint8_t*>(bytes_usm);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n_blocks), [=](sycl::id<1> id) {
            const int b = static_cast<int>(id[0]);
            const uint8_t* blk = bytes + b * 110;
            const uint8_t* hmask = blk;
            const uint8_t* qs = blk + 32;
            const uint8_t* sc_raw = blk + 32 + 64;
            uint16_t d_bits = static_cast<uint16_t>(blk[108])
                              | (static_cast<uint16_t>(blk[109]) << 8);
            const float d_all = bits_to_f32(d_bits);
            const uint32_t KMASK1 = 0x03030303u;
            const uint32_t KMASK2 = 0x0f0f0f0fu;
            uint32_t aux[4];
            aux[0] = static_cast<uint32_t>(sc_raw[0])
                     | (static_cast<uint32_t>(sc_raw[1]) << 8)
                     | (static_cast<uint32_t>(sc_raw[2]) << 16)
                     | (static_cast<uint32_t>(sc_raw[3]) << 24);
            aux[1] = static_cast<uint32_t>(sc_raw[4])
                     | (static_cast<uint32_t>(sc_raw[5]) << 8)
                     | (static_cast<uint32_t>(sc_raw[6]) << 16)
                     | (static_cast<uint32_t>(sc_raw[7]) << 24);
            aux[2] = static_cast<uint32_t>(sc_raw[8])
                     | (static_cast<uint32_t>(sc_raw[9]) << 8)
                     | (static_cast<uint32_t>(sc_raw[10]) << 16)
                     | (static_cast<uint32_t>(sc_raw[11]) << 24);
            uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
            aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
            aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
            aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
            int8_t scales[16];
            for (int j = 0; j < 16; ++j) {
                scales[j] = static_cast<int8_t>(
                    static_cast<uint8_t>((aux[j >> 2] >> ((j & 3) * 8)) & 0xFF));
            }
            float* out_blk = out_usm + b * 256;
            int q_cursor = 0;
            int y_cursor = 0;
            uint8_t m = 1;
            int is = 0;
            for (int chunk = 0; chunk < 2; ++chunk) {
                uint32_t shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl = d_all * (static_cast<float>(scales[is]) - 32.0f);
                    ++is;
                    for (int l = 0; l < 16; ++l) {
                        const int lo = static_cast<int>(
                            (qs[q_cursor + l] >> shift) & 3);
                        const int hi_sub = (hmask[l] & m) != 0 ? 0 : 4;
                        out_blk[y_cursor++] =
                            dl * static_cast<float>(lo - hi_sub);
                    }
                    dl = d_all * (static_cast<float>(scales[is]) - 32.0f);
                    ++is;
                    for (int l = 0; l < 16; ++l) {
                        const int lo = static_cast<int>(
                            (qs[q_cursor + l + 16] >> shift) & 3);
                        const int hi_sub = (hmask[l + 16] & m) != 0 ? 0 : 4;
                        out_blk[y_cursor++] =
                            dl * static_cast<float>(lo - hi_sub);
                    }
                    shift += 2;
                    m = static_cast<uint8_t>(m << 1);
                }
                q_cursor += 32;
            }
        });
    }).wait();
}

void rsl_dequant_q5_k_to_f32_usm(rsl_stream* s,
                                  const void* bytes_usm,
                                  float* out_usm,
                                  int n_blocks) {
    if (s == nullptr || bytes_usm == nullptr || out_usm == nullptr) return;
    if (n_blocks <= 0) return;
    auto& q = s->q;
    const uint8_t* bytes = static_cast<const uint8_t*>(bytes_usm);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n_blocks), [=](sycl::id<1> id) {
            const int b = static_cast<int>(id[0]);
            const uint8_t* blk = bytes + b * 176;
            uint16_t d_bits = static_cast<uint16_t>(blk[0])
                              | (static_cast<uint16_t>(blk[1]) << 8);
            uint16_t dmin_bits = static_cast<uint16_t>(blk[2])
                                 | (static_cast<uint16_t>(blk[3]) << 8);
            const float d = bits_to_f32(d_bits);
            const float dmin = bits_to_f32(dmin_bits);
            const uint8_t* sb = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48;
            uint8_t sc[8], mn[8];
            for (int j = 0; j < 8; ++j) {
                if (j < 4) {
                    sc[j] = sb[j] & 0x3F;
                    mn[j] = sb[j + 4] & 0x3F;
                } else {
                    sc[j] = (sb[j + 4] & 0x0F) | ((sb[j - 4] >> 6) << 4);
                    mn[j] = (sb[j + 4] >> 4) | ((sb[j] >> 6) << 4);
                }
            }
            float* out_blk = out_usm + b * 256;
            for (int group = 0; group < 4; ++group) {
                const uint8_t* qc = qs + group * 32;
                const float d_lo = d * static_cast<float>(sc[group * 2]);
                const float m_lo = dmin * static_cast<float>(mn[group * 2]);
                const float d_hi = d * static_cast<float>(sc[group * 2 + 1]);
                const float m_hi = dmin * static_cast<float>(mn[group * 2 + 1]);
                const int bit_lo = group * 2;
                const int bit_hi = group * 2 + 1;
                const int dst = group * 64;
                for (int l = 0; l < 32; ++l) {
                    const uint8_t qb = qc[l];
                    const uint8_t qhb = qh[l];
                    const int lo = static_cast<int>(qb & 0x0F);
                    const int hi = static_cast<int>(qb >> 4);
                    const int lo_full = lo + (((qhb >> bit_lo) & 1) ? 16 : 0);
                    const int hi_full = hi + (((qhb >> bit_hi) & 1) ? 16 : 0);
                    out_blk[dst + l] = d_lo * static_cast<float>(lo_full) - m_lo;
                    out_blk[dst + 32 + l] = d_hi * static_cast<float>(hi_full) - m_hi;
                }
            }
        });
    }).wait();
}

void rsl_dequant_q6_k_to_f32_usm(rsl_stream* s,
                                  const void* bytes_usm,
                                  float* out_usm,
                                  int n_blocks) {
    if (s == nullptr || bytes_usm == nullptr || out_usm == nullptr) return;
    if (n_blocks <= 0) return;
    auto& q = s->q;
    const uint8_t* bytes = static_cast<const uint8_t*>(bytes_usm);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n_blocks), [=](sycl::id<1> id) {
            const int b = static_cast<int>(id[0]);
            const uint8_t* blk = bytes + b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const uint8_t* scales_raw = blk + 128 + 64;
            uint16_t d_bits = static_cast<uint16_t>(blk[208])
                              | (static_cast<uint16_t>(blk[209]) << 8);
            const float d = bits_to_f32(d_bits);
            float* out_blk = out_usm + b * 256;
            for (int n = 0; n < 2; ++n) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16 + n * 8;
                    const int q1 = static_cast<int>(
                        (ql[64 * n + l] & 0x0F)
                        | ((static_cast<int>(qh[32 * n + l] >> 0) & 0x03) << 4)
                    ) - 32;
                    const int q2 = static_cast<int>(
                        (ql[64 * n + l + 32] & 0x0F)
                        | ((static_cast<int>(qh[32 * n + l] >> 2) & 0x03) << 4)
                    ) - 32;
                    const int q3 = static_cast<int>(
                        (ql[64 * n + l] >> 4)
                        | ((static_cast<int>(qh[32 * n + l] >> 4) & 0x03) << 4)
                    ) - 32;
                    const int q4 = static_cast<int>(
                        (ql[64 * n + l + 32] >> 4)
                        | ((static_cast<int>(qh[32 * n + l] >> 6) & 0x03) << 4)
                    ) - 32;
                    const int base = n * 128 + l;
                    const float s0 = static_cast<float>(
                        static_cast<int8_t>(scales_raw[is]));
                    const float s1 = static_cast<float>(
                        static_cast<int8_t>(scales_raw[is + 2]));
                    const float s2 = static_cast<float>(
                        static_cast<int8_t>(scales_raw[is + 4]));
                    const float s3 = static_cast<float>(
                        static_cast<int8_t>(scales_raw[is + 6]));
                    out_blk[base] = d * s0 * static_cast<float>(q1);
                    out_blk[base + 32] = d * s1 * static_cast<float>(q2);
                    out_blk[base + 64] = d * s2 * static_cast<float>(q3);
                    out_blk[base + 96] = d * s3 * static_cast<float>(q4);
                }
            }
        });
    }).wait();
}


}  // extern "C"


// ===========================================================================
// Feature 1a: SYCL device-resident DECODE attention block
//             (rsl_decode_attn_block_usm)
// ===========================================================================
//
// WHY: decode on SYCL was a per-token FLOOD of independent `q.submit().wait()`
// dispatches — one rmsnorm, three qkv matvecs, two RoPEs, a flash-decode, an
// o-proj matvec, a residual+norm — each paying a full submit + host sync. On an
// in-order queue the FIFO already guarantees op ordering, so the waits between
// ops are pure overhead. This entry submits the WHOLE per-layer attention chain
// as one FIFO against RESIDENT USM activation slabs and syncs ONCE at the end.
// It mirrors the CUDA `decode_attn_block_f32` precedent (same op sequence), with
// the SYCL-specific wrinkle handled below.
//
// PRECISION (the one real design choice): the shipped USM primitives are
// SPLIT-precision — `rmsnorm_usm` / `rope_usm` / `flash_attn_decode_usm` are
// f16-I/O (u16 bits), while the matvecs and `add_rmsnorm_f32_usm` are f32-I/O,
// and there is NO USM `qk_head_norm` kernel. Chaining them in their native
// precisions would need an f16<->f32 convert at every boundary (and lossy f16
// rounding on the normalized activation). Instead the block runs its activations
// in f32 END TO END (f32 twins of rmsnorm/RoPE/flash below, reusing the f32
// matvecs + f32 add_rmsnorm unchanged), so it is bit-exact to the CPU reference
// up to float reduction order. The ONLY lossy step is the KV MIRROR, which stays
// f16 on purpose: it IS the `k_caches`/`v_caches` residency this block REUSES and
// the next decode step reads, and its rounding already sits inside the parity
// tolerance the per-op decode path carries. The q/k/v biases (Qwen2) and the
// per-head q/k RMSNorm (Qwen3) run in the block too, in the CPU reference's order:
// projection, bias, head norm, RoPE.

// --- f32, nowait twins of the split-precision USM primitives ---
// Each submits on the shared in-order queue WITHOUT a trailing `.wait()` so the
// whole chain FIFOs; the orchestrator calls `q.wait()` once at the end. The math
// is identical to the shipped f16 kernels, minus the bits<->f32 round-trip.

// RMSNorm over rows, f32 I/O, nowait: one work-group per row (the d_model row, or
// each head's row for the q/k head norms), its work-items striding the row and the
// sum of squares reduced over the group — the one-work-item-per-row form walked a
// 4096-wide row on a single lane. With `branch`, x += branch first (the residual add)
// and x is written back. In place (y == x) is fine: a work-item reads its elements
// before the reduction and writes the same ones after it.
static inline sycl::event rsl_rmsnorm_rows_f32_nowait(
    sycl::queue& q, float* x, const float* branch, const float* w, float* y,
    int n_rows, int d, float eps) {
    const int lw = d >= 1024 ? 256 : (d >= 256 ? 128 : 64);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(n_rows) * lw),
                              sycl::range<1>(lw)),
            [=](sycl::nd_item<1> it) {
            const std::size_t base = static_cast<std::size_t>(it.get_group(0)) * d;
            const int t = static_cast<int>(it.get_local_id(0));
            float ss = 0.0f;
            for (int i = t; i < d; i += lw) {
                float v = x[base + i];
                if (branch != nullptr) {
                    v += branch[base + i];
                    x[base + i] = v;
                }
                ss += v * v;
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float scale = 1.0f / sycl::sqrt(ss / static_cast<float>(d) + eps);
            for (int i = t; i < d; i += lw) y[base + i] = x[base + i] * scale * w[i];
        });
    });
}

// RoPE (neox / half-split), f32 I/O, in place. Matches `rsl_rope_usm`, but reads
// `inv_freq` as f32 so the chain stays single-precision (no f16 freq table). `il`: the
// pairs are INTERLEAVED (2j, 2j + 1) instead — the layout the llama-family GGUFs store q /
// k in (pair j turns by inv_freq[j] either way).
static inline sycl::event rsl_rope_f32_nowait(
    sycl::queue& q, float* qk, int n_heads, int head_dim, int pos,
    const float* inv_freq, bool il = false) {
    const int half = head_dim / 2;
    const int total = n_heads * half;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(total)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int flat = static_cast<int>(it.get_global_id(0));
            if (flat >= total) return;
            const int head = flat / half;
            const int j = flat % half;
            const float angle = static_cast<float>(pos) * inv_freq[j];
            const float c = sycl::cos(angle);
            const float si = sycl::sin(angle);
            const int b = head * head_dim;
            const int i0 = il ? 2 * j : j;
            const int i1 = il ? 2 * j + 1 : j + half;
            const float x0 = qk[b + i0];
            const float x1 = qk[b + i1];
            qk[b + i0] = x0 * c - x1 * si;
            qk[b + i1] = x0 * si + x1 * c;
        });
    });
}

// Scatter one decode token's K (or V) row [n_kv_heads*head_dim], head-major
// contiguous, into the f16 KV mirror at `pos`:
//   mirror[(h*max_ctx + pos)*head_dim + d] = f16(src[h*head_dim + d]).
// One work-item per (h,d). This is the ONLY f16 conversion in the chain — the
// mirror IS the reused `k_caches`/`v_caches` residency the next decode step
// reads, and its rounding sits inside the per-op decode parity gate.
static inline sycl::event rsl_kv_write_f16_nowait(
    sycl::queue& q, const float* src, uint16_t* mirror,
    int n_kv_heads, int head_dim, int pos, int max_ctx) {
    const int total = n_kv_heads * head_dim;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(total)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int flat = static_cast<int>(it.get_global_id(0));
            if (flat >= total) return;
            const int hh = flat / head_dim;
            const int d = flat % head_dim;
            mirror[(hh * max_ctx + pos) * head_dim + d] = f32_to_bits(src[flat]);
        });
    });
}

// FlashAttention decode: F32 query/out over the F16 KV MIRROR (online softmax, the
// SWA window and Gemma2 soft-cap of the shipped `rsl_flash_attn_decode_usm`). A
// 16-lane sub-group per (head, split): each lane holds head_dim/16 contiguous dims of
// q and of the output, a position's score is one sub-group reduction, and the window
// is cut into splits of about RSL_FD_SPLIT_POS positions (at most RSL_FD_MAX_SPLIT)
// so a decode step keeps more than n_heads sub-groups busy. Each split leaves (m, l,
// acc[head_dim]) in `part`; a second pass merges them per head (one split writes the
// output directly). The one-work-item-per-head form this replaced walked every
// position and head_dim element serially, with the output in global memory.
// 16 positions a split, not 64: a decode step's 16 heads x a few splits left most of
// an Iris Xe's 96 EUs idle on a few-hundred-position window, and each split is one
// serial walk (Qwen3-0.6B, 28 layers at ~300 positions: ~0.8 ms a token less).
constexpr int RSL_FD_SPLIT_POS = 16;
constexpr int RSL_FD_MAX_SPLIT = 64;

template <int DPL>
static inline sycl::event rsl_flash_decode_split_submit(
    sycl::queue& q, const float* q_in, const uint16_t* k_mir, const uint16_t* v_mir,
    float* out, float* part, int n_heads, int n_gqa, int head_dim, int max_ctx,
    int t_start, int kv_len, int per, int n_split, float scale, float softcap) {
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(n_heads) * n_split * 16),
                              sycl::range<1>(16)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int g = static_cast<int>(it.get_group(0));
            const int hh = g / n_split;
            const int sp = g % n_split;
            const int lane = static_cast<int>(it.get_local_id(0));
            const int kv_h = hh / n_gqa;
            const int d0 = lane * DPL;
            float qv[DPL], acc[DPL];
#pragma unroll
            for (int i = 0; i < DPL; ++i) {
                qv[i] = q_in[hh * head_dim + d0 + i];
                acc[i] = 0.0f;
            }
            const int t0 = t_start + sp * per;
            const int t1 = (t0 + per < kv_len) ? (t0 + per) : kv_len;
            float m = -INFINITY;
            float l = 0.0f;
            for (int t = t0; t < t1; ++t) {
                const std::size_t off =
                    (static_cast<std::size_t>(kv_h) * max_ctx + t) * head_dim + d0;
                float pdot = 0.0f;
#pragma unroll
                for (int i = 0; i < DPL; ++i) pdot += qv[i] * bits_to_f32(k_mir[off + i]);
                float s_dot = sycl::reduce_over_group(sg, pdot, sycl::plus<float>()) * scale;
                if (softcap > 0.0f) s_dot = softcap * sycl::tanh(s_dot / softcap);
                const float m_new = sycl::fmax(m, s_dot);
                const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                const float p = sycl::exp(s_dot - m_new);
                l = l * rescale + p;
#pragma unroll
                for (int i = 0; i < DPL; ++i)
                    acc[i] = acc[i] * rescale + p * bits_to_f32(v_mir[off + i]);
                m = m_new;
            }
            if (n_split == 1) {
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
#pragma unroll
                for (int i = 0; i < DPL; ++i) out[hh * head_dim + d0 + i] = acc[i] * inv_l;
            } else {
                float* pp = part + (static_cast<std::size_t>(hh) * n_split + sp) * (head_dim + 2);
                if (lane == 0) {
                    pp[0] = m;
                    pp[1] = l;
                }
#pragma unroll
                for (int i = 0; i < DPL; ++i) pp[2 + d0 + i] = acc[i];
            }
        });
    });
}


// The TILED form (CUDA's `RUSTLLAMA_DECODE_F16_TILE` design, on a sub-group of 16): a
// sub-group takes 4 positions a step — their 4 partial dots reduced together in ONE
// transposed butterfly (each lane ends holding one position's full dot: 5 shuffles for the
// four, where four `reduce_over_group`s took 16 and each position waited on its own), then
// broadcast; one rescale a step, not a position. A work-group is one KV head's whole query
// group (a sub-group a head, the split the same), so the group's K / V rows are read at
// the same time and come from L1 after the first head — the per-head launch read them once
// per head, n_split work-groups apart. RUSTLLAMA_SYCL_DECODE_TILE=0 = the form above.
static bool rsl_sycl_decode_tile() {
    static const bool on = [] {
        const char* e = std::getenv("RUSTLLAMA_SYCL_DECODE_TILE");
        return !(e != nullptr && e[0] == '0');
    }();
    return on;
}

template <int DPL>
static inline sycl::event rsl_flash_decode_tiled_submit(
    sycl::queue& q, const float* q_in, const uint16_t* k_mir, const uint16_t* v_mir,
    float* out, float* part, int n_heads, int n_gqa, int head_dim, int max_ctx,
    int t_start, int kv_len, int per, int n_split, float scale, float softcap) {
    constexpr int P = 4;  // positions a step
    const int n_kv = n_heads / n_gqa;
    const int wg = 16 * n_gqa;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(n_kv) * n_split * wg),
                              sycl::range<1>(wg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int g = static_cast<int>(it.get_group(0));
            const int kv_h = g / n_split;
            const int sp = g % n_split;
            const int lid = static_cast<int>(it.get_local_id(0));
            const int hh = kv_h * n_gqa + lid / 16;
            const int lane = lid % 16;
            const int d0 = lane * DPL;
            float qv[DPL], acc[DPL];
#pragma unroll
            for (int i = 0; i < DPL; ++i) {
                qv[i] = q_in[hh * head_dim + d0 + i];
                acc[i] = 0.0f;
            }
            const int t0 = t_start + sp * per;
            const int t1 = (t0 + per < kv_len) ? (t0 + per) : kv_len;
            const std::size_t hb = static_cast<std::size_t>(kv_h) * max_ctx;
            const bool hi8 = (lane & 8) != 0, hi4 = (lane & 4) != 0;
            float m = -INFINITY;
            float l = 0.0f;
            for (int tb = t0; tb < t1; tb += P) {
                // past t1 a step re-reads row t1 − 1 (a live row: the mirror past the window
                // is not written) and its weight is 0
                float sv[P];
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    const int t = (tb + p < t1) ? (tb + p) : (t1 - 1);
                    const uint16_t* kr = k_mir + (hb + t) * head_dim + d0;
                    float pd = 0.0f;
#pragma unroll
                    for (int i = 0; i < DPL; ++i) pd += qv[i] * bits_to_f32(kr[i]);
                    sv[p] = pd;
                }
                // transposed butterfly: lanes with bit 8 keep positions 2, 3, the rest 0, 1;
                // then bit 4 halves again — lane L holds position L >> 2's sum over 4 lanes,
                // and two plain steps finish it
                {
                    const float s0 = sycl::permute_group_by_xor(sg, hi8 ? sv[0] : sv[2], 8);
                    const float s1 = sycl::permute_group_by_xor(sg, hi8 ? sv[1] : sv[3], 8);
                    sv[0] = (hi8 ? sv[2] : sv[0]) + s0;
                    sv[1] = (hi8 ? sv[3] : sv[1]) + s1;
                    const float s2 = sycl::permute_group_by_xor(sg, hi4 ? sv[0] : sv[1], 4);
                    sv[0] = (hi4 ? sv[1] : sv[0]) + s2;
                    sv[0] += sycl::permute_group_by_xor(sg, sv[0], 2);
                    sv[0] += sycl::permute_group_by_xor(sg, sv[0], 1);
                }
                float sc[P];
                float mstep = -INFINITY;
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    float v = sycl::select_from_group(sg, sv[0], 4 * p) * scale;
                    if (softcap > 0.0f) v = softcap * sycl::tanh(v / softcap);
                    sc[p] = v;
                    if (tb + p < t1) mstep = sycl::fmax(mstep, v);
                }
                const float m_new = sycl::fmax(m, mstep);
                const float rescale = sycl::isfinite(m) ? sycl::exp(m - m_new) : 0.0f;
                float e[P];
                float es = 0.0f;
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    e[p] = (tb + p < t1) ? sycl::exp(sc[p] - m_new) : 0.0f;
                    es += e[p];
                }
                l = l * rescale + es;
#pragma unroll
                for (int i = 0; i < DPL; ++i) acc[i] *= rescale;
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    const int t = (tb + p < t1) ? (tb + p) : (t1 - 1);
                    const uint16_t* vr = v_mir + (hb + t) * head_dim + d0;
#pragma unroll
                    for (int i = 0; i < DPL; ++i) acc[i] += e[p] * bits_to_f32(vr[i]);
                }
                m = m_new;
            }
            if (n_split == 1) {
                const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
#pragma unroll
                for (int i = 0; i < DPL; ++i) out[hh * head_dim + d0 + i] = acc[i] * inv_l;
            } else {
                float* pp = part + (static_cast<std::size_t>(hh) * n_split + sp) * (head_dim + 2);
                if (lane == 0) {
                    pp[0] = m;
                    pp[1] = l;
                }
#pragma unroll
                for (int i = 0; i < DPL; ++i) pp[2 + d0 + i] = acc[i];
            }
        });
    });
}

// Returns false (nothing submitted) for a head_dim the sub-group layout does not take
// (head_dim % 16 != 0 or > 256) — the caller then declines the block.
static inline bool rsl_flash_decode_f32q_f16kv_nowait(
    sycl::queue& q, const float* q_in, const uint16_t* k_mir, const uint16_t* v_mir,
    float* out, float* part, int n_heads, int n_kv_heads, int head_dim, int max_ctx,
    int kv_len, int window, float softcap) {
    if (head_dim % 16 != 0 || head_dim > 256) return false;
    const int n_gqa = n_heads / n_kv_heads;
    const float scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
    const int t_start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
    const int span = kv_len - t_start;
    int n_split = (span + RSL_FD_SPLIT_POS - 1) / RSL_FD_SPLIT_POS;
    if (n_split < 1) n_split = 1;
    if (n_split > RSL_FD_MAX_SPLIT) n_split = RSL_FD_MAX_SPLIT;
    const int per = (span + n_split - 1) / n_split;
    n_split = (span + per - 1) / per;
    // a query group of at most 16 heads a work-group (256 work-items)
    const bool tile = rsl_sycl_decode_tile() && n_gqa <= 16 && n_heads % n_kv_heads == 0;
    switch (head_dim / 16) {
#define RSL_FD_CASE(D)                                                                      \
        case D:                                                                             \
            if (tile)                                                                       \
                rsl_flash_decode_tiled_submit<D>(q, q_in, k_mir, v_mir, out, part, n_heads, \
                                                 n_gqa, head_dim, max_ctx, t_start, kv_len, \
                                                 per, n_split, scale, softcap);             \
            else                                                                            \
                rsl_flash_decode_split_submit<D>(q, q_in, k_mir, v_mir, out, part, n_heads, \
                                                 n_gqa, head_dim, max_ctx, t_start, kv_len, \
                                                 per, n_split, scale, softcap);             \
            break;
        RSL_FD_CASE(4) RSL_FD_CASE(5) RSL_FD_CASE(6) RSL_FD_CASE(7) RSL_FD_CASE(8)
        RSL_FD_CASE(16)
#undef RSL_FD_CASE
        default:
            return false;
    }
    if (n_split > 1) {
        const int total = n_heads * head_dim;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(total)),
                                  sycl::range<1>(RSL_LWS)),
                [=](sycl::nd_item<1> it) {
                const int flat = static_cast<int>(it.get_global_id(0));
                if (flat >= total) return;
                const int hh = flat / head_dim;
                const int d = flat % head_dim;
                const float* pp = part + static_cast<std::size_t>(hh) * n_split * (head_dim + 2);
                float mx = -INFINITY;
                for (int s2 = 0; s2 < n_split; ++s2) mx = sycl::fmax(mx, pp[s2 * (head_dim + 2)]);
                float ls = 0.0f, o = 0.0f;
                for (int s2 = 0; s2 < n_split; ++s2) {
                    const float* ps = pp + s2 * (head_dim + 2);
                    const float wgt = sycl::exp(ps[0] - mx);
                    ls += ps[1] * wgt;
                    o += ps[2 + d] * wgt;
                }
                out[flat] = (ls > 0.0f) ? o / ls : 0.0f;
            });
        });
    }
    return true;
}

// SwiGLU activation, f32 I/O, nowait: act[i] = silu(gate[i]) * up[i], with
// silu(v) = v / (1 + exp(-v)). The f32 twin of the shipped f16 `rsl_silu_mul_usm`
// (same math, minus the bits<->f32 round-trip) so the dense-FFN leg of the
// decode block stays single-precision end to end — bit-exact to the CPU SwiGLU
// reference up to float reduction order, matching the attention legs above. One
// work-item per element on the shared in-order queue (no `.wait()`).
//
// `gelu`: act[i] = gelu(gate[i]) * up[i] (GeGLU, the tanh form) instead.
static inline sycl::event rsl_silu_mul_f32_nowait(
    sycl::queue& q, const float* gate, const float* up, float* act, int n, bool gelu = false) {
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int i = static_cast<int>(it.get_global_id(0));
            if (i >= n) return;
            const float g = gate[i];
            act[i] = (gelu ? rsl_gelu_tanh_f32(g) : rsl_silu_f32(g)) * up[i];
        });
    });
}

// Elementwise residual add, f32 I/O, nowait: dst[i] += src[i]. The SYCL twin of
// the CUDA block's `add_f32` (used there for `hidden += ffn_out`). One work-item
// per element on the shared in-order queue (no `.wait()`).
static inline sycl::event rsl_add_f32_nowait(
    sycl::queue& q, float* dst, const float* src, int n) {
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(round_up_to_lws(n)),
                              sycl::range<1>(RSL_LWS)),
            [=](sycl::nd_item<1> it) {
            const int i = static_cast<int>(it.get_global_id(0));
            if (i >= n) return;
            dst[i] += src[i];
        });
    });
}

// The decode / prefill blocks' weight formats, by the code the Rust side passes
// (`sycl_block_weight_kind`): the `RSL_FMT_*` codes of rsl_formats.h (generated from
// rustllama-kernels-common's BlockFmt — one numbering for every backend), Q4_K .. IQ1_M
// here. `f(RslTag<T>{})` with the format's
// sub-group matvec (`_mmvq`) or GEMM dequant (`_deq`); false for an unknown code.
template <typename T> struct RslTag { using type = T; };
template <typename Fn>
static inline bool rsl_block_kind_mmvq(int kind, Fn&& f) {
    switch (kind) {
        case RSL_FMT_Q4_K: f(RslTag<RslMmvqQ4K>{}); return true;
        case RSL_FMT_Q8_0: f(RslTag<RslMmvqQ80>{}); return true;
        case RSL_FMT_Q6_K: f(RslTag<RslMmvqQ6K>{}); return true;
        case RSL_FMT_Q4_0: f(RslTag<RslMmvqGen<RslLaneQ40>>{}); return true;
        case RSL_FMT_Q4_1: f(RslTag<RslMmvqGen<RslDeqQ41>>{}); return true;
        case RSL_FMT_Q5_0: f(RslTag<RslMmvqGen<RslDeqQ50>>{}); return true;
        case RSL_FMT_Q5_1: f(RslTag<RslMmvqGen<RslDeqQ51>>{}); return true;
        case RSL_FMT_IQ4_NL: f(RslTag<RslMmvqGen<RslDeqIQ4NL>>{}); return true;
        case RSL_FMT_IQ4_XS: f(RslTag<RslMmvqGen<RslDeqIQ4XS>>{}); return true;
        case RSL_FMT_Q5_K: f(RslTag<RslMmvqGen<RslLaneQ5K>>{}); return true;
        case RSL_FMT_Q3_K: f(RslTag<RslMmvqGen<RslDeqQ3K>>{}); return true;
        case RSL_FMT_Q2_K: f(RslTag<RslMmvqGen<RslDeqQ2K>>{}); return true;
        case RSL_FMT_IQ3_S: f(RslTag<RslMmvqGen<RslDeqIQ3S>>{}); return true;
        case RSL_FMT_IQ3_XXS: f(RslTag<RslMmvqGen<RslDeqIQ3XXS>>{}); return true;
        case RSL_FMT_IQ2_XXS: f(RslTag<RslMmvqGen<RslDeqIQ2XXS>>{}); return true;
        case RSL_FMT_IQ2_XS: f(RslTag<RslMmvqGen<RslDeqIQ2XS>>{}); return true;
        case RSL_FMT_IQ2_S: f(RslTag<RslMmvqGen<RslDeqIQ2S>>{}); return true;
        case RSL_FMT_IQ1_S: f(RslTag<RslMmvqGen<RslDeqIQ1S>>{}); return true;
        case RSL_FMT_IQ1_M: f(RslTag<RslMmvqGen<RslDeqIQ1M>>{}); return true;
        default: return false;
    }
}
template <typename Fn>
static inline bool rsl_block_kind_deq(int kind, Fn&& f) {
    switch (kind) {
        case RSL_FMT_Q4_K: f(RslTag<RslDeqQ4K>{}); return true;
        case RSL_FMT_Q8_0: f(RslTag<RslDeqQ80>{}); return true;
        case RSL_FMT_Q6_K: f(RslTag<RslDeqQ6K>{}); return true;
        case RSL_FMT_Q4_0: f(RslTag<RslDeqQ40>{}); return true;
        case RSL_FMT_Q4_1: f(RslTag<RslDeqQ41>{}); return true;
        case RSL_FMT_Q5_0: f(RslTag<RslDeqQ50>{}); return true;
        case RSL_FMT_Q5_1: f(RslTag<RslDeqQ51>{}); return true;
        case RSL_FMT_IQ4_NL: f(RslTag<RslDeqIQ4NL>{}); return true;
        case RSL_FMT_IQ4_XS: f(RslTag<RslDeqIQ4XS>{}); return true;
        case RSL_FMT_Q5_K: f(RslTag<RslDeqQ5K>{}); return true;
        case RSL_FMT_Q3_K: f(RslTag<RslDeqQ3K>{}); return true;
        case RSL_FMT_Q2_K: f(RslTag<RslDeqQ2K>{}); return true;
        case RSL_FMT_IQ3_S: f(RslTag<RslDeqIQ3S>{}); return true;
        case RSL_FMT_IQ3_XXS: f(RslTag<RslDeqIQ3XXS>{}); return true;
        case RSL_FMT_IQ2_XXS: f(RslTag<RslDeqIQ2XXS>{}); return true;
        case RSL_FMT_IQ2_XS: f(RslTag<RslDeqIQ2XS>{}); return true;
        case RSL_FMT_IQ2_S: f(RslTag<RslDeqIQ2S>{}); return true;
        case RSL_FMT_IQ1_S: f(RslTag<RslDeqIQ1S>{}); return true;
        case RSL_FMT_IQ1_M: f(RslTag<RslDeqIQ1M>{}); return true;
        default: return false;
    }
}

// Whether a weight of format `kind` takes K columns (its block length divides K; every
// block length is a multiple of the GEMMs' 32-wide K step) and its base is aligned for
// the format's word loads (4 bytes where the block length is a multiple of 4, else 2).
static inline bool rsl_block_k_ok(int kind, int K) {
    int qk = 0;
    rsl_block_kind_deq(kind, [&](auto t) { qk = decltype(t)::type::QK; });
    return qk > 0 && K > 0 && (K % qk) == 0;
}
static inline bool rsl_block_w_al_ok(const void* p, int kind) {
    std::uintptr_t amask = 0;
    const bool known = rsl_block_kind_deq(kind, [&](auto t) {
        amask = (decltype(t)::type::BYTES % 4 == 0) ? 3 : 1;
    });
    return known && (reinterpret_cast<std::uintptr_t>(p) & amask) == 0;
}

// Dispatch one decode-block matvec WITHOUT waiting, on the sub-group (MMVQ) kernels
// (codes above). With `w1` / `o1`, the gate+up pair as ONE launch (both the same format
// and shape). Returns false on an unknown code (the blocks check every code up front).
static inline bool rsl_block_matvec_nowait(
    sycl::queue& q, int kind, const void* w, const float* x, float* out,
    int M, int K, const void* w1 = nullptr, float* o1 = nullptr, bool acc = false,
    int glu = 0) {
    return rsl_block_kind_mmvq(kind, [&](auto t) {
        using F = typename decltype(t)::type;
        rsl_mmvq_run<F>(q, w, w1, x, out, o1, M, K, false, acc, glu);
    });
}

// The decode block's gate + up pair storing silu(gate)·up straight from its sums (see
// `rsl_mmvq_rows`). RUSTLLAMA_SYCL_MMVQ_SWIGLU=0 = the pair, then the silu·up launch.
static bool rsl_sycl_mmvq_swiglu_on() {
    static const bool on = [] {
        const char* e = std::getenv("RUSTLLAMA_SYCL_MMVQ_SWIGLU");
        return !(e != nullptr && e[0] == '0');
    }();
    return on;
}

// Between the q / k / v projections and attention, ONE launch (was up to nine: three
// bias adds, two head norms, two RoPEs, two mirror writes): a work-group per head row —
// q's heads, then k's, then v's — a work-item per rotation pair (j, j + head_dim/2). Each
// row gets its bias, then (q / k) the per-head RMSNorm and RoPE, in the CPU reference's
// order, and is written back; k and v rows also go to the f16 mirror at `pos`. The head
// norm's sum of squares is reduced in another order than `rsl_rmsnorm_rows_f32_nowait`'s
// (graded against the CPU reference like it). RUSTLLAMA_SYCL_QKV_POST=0 = the separate
// launches.
//
// `n_tok` tokens at positions pos, pos + 1, ...: token t's q / k / v rows start at
// t·n_heads·head_dim / t·n_kv_heads·head_dim (the prefill block's token-major chunk);
// decode passes one.
//
// `il`: the rotation pairs are INTERLEAVED, (2j, 2j + 1) — the llama-family GGUFs' stored
// q / k layout, kept as stored (no reordered copy at load). A work-item then takes dims
// 2j and 2j + 1 for the bias, the head norm's weights and the mirror alike; the head
// norm's sum and the attention's dots run over the whole head, so either layout gives
// the same values, permuted within each head.
static inline sycl::event rsl_qkv_post_f32_nowait(
    sycl::queue& q, float* pq, float* pk, float* pv, const float* bq, const float* bk,
    const float* bv, const float* qn, const float* kn, const float* inv_freq,
    uint16_t* k_mir, uint16_t* v_mir, int n_heads, int n_kv_heads, int head_dim, int pos,
    int max_ctx, float eps, int n_tok = 1, bool il = false) {
    const int half = head_dim / 2;
    const int rows = n_heads + 2 * n_kv_heads;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(rows) * n_tok * half),
                              sycl::range<1>(half)),
            [=](sycl::nd_item<1> it) {
            const int g = static_cast<int>(it.get_group(0));
            const int t = g / rows;
            int r = g - t * rows;
            const int j = static_cast<int>(it.get_local_id(0));
            const int p = pos + t;
            // 0 = q, 1 = k, 2 = v
            const int kind = r < n_heads ? 0 : (r < n_heads + n_kv_heads ? 1 : 2);
            r -= kind == 0 ? 0 : (kind == 1 ? n_heads : n_heads + n_kv_heads);
            const std::size_t tok = static_cast<std::size_t>(t) * (kind == 0 ? n_heads : n_kv_heads);
            float* row = (kind == 0 ? pq : (kind == 1 ? pk : pv)) + (tok + r) * head_dim;
            const float* b = kind == 0 ? bq : (kind == 1 ? bk : bv);
            const int i0 = il ? 2 * j : j;
            const int i1 = il ? 2 * j + 1 : j + half;
            float x0 = row[i0];
            float x1 = row[i1];
            if (b != nullptr) {
                x0 += b[r * head_dim + i0];
                x1 += b[r * head_dim + i1];
            }
            if (kind != 2) {
                const float* w = kind == 0 ? qn : kn;
                if (w != nullptr) {
                    const float ss = sycl::reduce_over_group(it.get_group(), x0 * x0 + x1 * x1,
                                                             sycl::plus<float>());
                    const float scale = 1.0f / sycl::sqrt(ss / static_cast<float>(head_dim) + eps);
                    x0 = x0 * scale * w[i0];
                    x1 = x1 * scale * w[i1];
                }
                const float angle = static_cast<float>(p) * inv_freq[j];
                const float c = sycl::cos(angle);
                const float si = sycl::sin(angle);
                const float y0 = x0 * c - x1 * si;
                const float y1 = x0 * si + x1 * c;
                x0 = y0;
                x1 = y1;
            }
            row[i0] = x0;
            row[i1] = x1;
            if (kind != 0) {
                uint16_t* m = (kind == 1 ? k_mir : v_mir)
                              + (static_cast<std::size_t>(r) * max_ctx + p) * head_dim;
                m[i0] = f32_to_bits(x0);
                m[i1] = f32_to_bits(x1);
            }
        });
    });
}

static bool rsl_sycl_qkv_post_on() {
    static const bool on = [] {
        const char* e = std::getenv("RUSTLLAMA_SYCL_QKV_POST");
        return !(e != nullptr && e[0] == '0');
    }();
    return on;
}

// ---- W8A8 prefill GEMMs: int8 activations, dp4a ----------------------------------
//
// The f32 tiled GEMM above stages dequantized f32 weights and activations in shared
// memory and is bound by those reads (~1 byte a multiply-add; 0.5-0.8 TFLOP/s on an Iris
// Xe). Here both operands stay 8-bit: the activations are quantized per 32 (int8 + an
// f32 scale, `rsl_quant_act_q8_nowait`), the weights' codes are staged as packed int8
// words, and each 4-element dot is one dp4a — a quarter of the shared-memory bytes and
// 4 multiply-adds an instruction. LOSSY (the activations' rounding), so it runs only
// under its own verdict (`attn:dev_prefill_block_w8a8_sycl`, graded against the f32
// path fed the same int8 round-tripped activations). Iris Xe, 512 tokens, Qwen3-0.6B
// Q8_0 shapes: 1.5-1.75 TOPS vs 0.55-0.8 TFLOP/s for the f32 kernel.
//
// dp4a: IGC's builtin. The SYCL `dot_acc` is plain C that IGC did not turn into dp4a
// (568 vs 934 G dots/s in a register loop), and the GEMM on it gained only 1.35x.
#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL int __builtin_IB_dp4a_ss(int c, int a, int b) __attribute__((const));
static inline int32_t rsl_dp4a(int32_t a, int32_t b, int32_t c) { return __builtin_IB_dp4a_ss(c, a, b); }
#else
static inline int32_t rsl_dp4a(int32_t a, int32_t b, int32_t c) {
    int32_t s = c;
    for (int e = 0; e < 4; ++e)
        s += static_cast<int32_t>(static_cast<int8_t>(a >> (8 * e))) *
             static_cast<int32_t>(static_cast<int8_t>(b >> (8 * e)));
    return s;
}
#endif

// Activations → int8 per 32: d = max|x| / 127, q = round(x / d) (half away from zero),
// xs = d · Σq (the K-quant minimum term's Σx at the same rounding). Four work-items a
// 32-block, 8 values each. `x` is N·K floats (K % 32 == 0); xq N·K bytes; xd / xs
// N·K/32 floats.
static inline void rsl_quant_act_q8_nowait(sycl::queue& q, const float* x, int8_t* xq,
                                           float* xd, float* xs, int N, int K) {
    const long nb = static_cast<long>(N) * (K / 32);
    const std::size_t gs = static_cast<std::size_t>((nb * 4 + 63) / 64 * 64);
    q.parallel_for(sycl::nd_range<1>(gs, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group();
        const long gid = static_cast<long>(it.get_global_id(0));
        const long b = gid >> 2;
        const int part = static_cast<int>(gid & 3);
        const bool in = b < nb;
        float v[8];
        if (in) {
            const sycl::float4* src = reinterpret_cast<const sycl::float4*>(x + b * 32 + part * 8);
            const sycl::float4 lo = src[0], hi = src[1];
            v[0] = lo.x(); v[1] = lo.y(); v[2] = lo.z(); v[3] = lo.w();
            v[4] = hi.x(); v[5] = hi.y(); v[6] = hi.z(); v[7] = hi.w();
        } else {
            for (int e = 0; e < 8; ++e) v[e] = 0.0f;
        }
        float amax = 0.0f;
        for (int e = 0; e < 8; ++e) amax = sycl::fmax(amax, sycl::fabs(v[e]));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        uint32_t w0 = 0, w1 = 0;
        int sum = 0;
        for (int e = 0; e < 4; ++e) {
            const int q0 = static_cast<int>(sycl::round(v[e] * id));
            const int q1 = static_cast<int>(sycl::round(v[4 + e] * id));
            sum += q0 + q1;
            w0 |= (static_cast<uint32_t>(q0) & 0xFFu) << (8 * e);
            w1 |= (static_cast<uint32_t>(q1) & 0xFFu) << (8 * e);
        }
        sum += sycl::permute_group_by_xor(sg, sum, 1);
        sum += sycl::permute_group_by_xor(sg, sum, 2);
        if (!in) return;
        reinterpret_cast<sycl::uint2*>(xq + b * 32 + part * 8)[0] = sycl::uint2(w0, w1);
        if (part == 0) {
            xd[b] = d;
            xs[b] = d * static_cast<float>(sum);
        }
    });
}

// A weight format's 32-element groups as int8 words: `word(row, k0, wd)` = elements
// k0 + 4·wd .. + 3 (k0 % 32 == 0) as packed int8; `scales` = the group's multipliers —
// a[0] for words 0..3, a[1] for words 4..7 (equal unless the format scales per 16) —
// and `b[0]`, the multiplier of the group's activation sum (the K-quant minimum; 0 if
// none) — `b[0]` / `b[1]` per 16-half where the format's minimums are per 16 (MIN16).
// A group's dot is a·dx·Σ q·xq + b·xs.
struct RslW8Q80 {
    static constexpr bool G16 = false, MIN = false, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        return static_cast<int32_t>(rsl_ld_u32_a2(row + (k0 >> 5) * 34 + 2 + 4 * wd));
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        a[0] = a[1] = bits_to_f32(*reinterpret_cast<const uint16_t*>(row + (k0 >> 5) * 34));
        b[0] = 0.0f;
    }
};
// Q4_K: codes 0..15 (the low or high nibbles of qs), a = d·sc, b = −dmin·m.
struct RslW8Q4K {
    static constexpr bool G16 = false, MIN = true, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        const uint8_t* blk = row + (k0 >> 8) * 144;
        const int j = (k0 & 255) >> 5;
        const uint32_t v = *reinterpret_cast<const uint32_t*>(blk + 16 + (j >> 1) * 32 + 4 * wd);
        return static_cast<int32_t>((v >> ((j & 1) * 4)) & 0x0F0F0F0Fu);
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        const uint8_t* blk = row + (k0 >> 8) * 144;
        const uint32_t ddm = *reinterpret_cast<const uint32_t*>(blk);
        float sc, mn;
        rsl_kq_scale_min(blk + 4, (k0 & 255) >> 5, sc, mn);
        a[0] = a[1] = bits_to_f32(static_cast<uint16_t>(ddm & 0xFFFFu)) * sc;
        b[0] = -bits_to_f32(static_cast<uint16_t>(ddm >> 16)) * mn;
    }
};
// Q6_K: codes q − 32 in [−32, 31] (low / high nibble of ql + two bits of qh), a per 16.
struct RslW8Q6K {
    static constexpr bool G16 = true, MIN = false, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        const uint8_t* blk = row + (k0 >> 8) * 210;
        const int n = (k0 & 255) >> 7;
        const int qd = (k0 & 127) >> 5;
        const int l = 4 * wd;
        const uint32_t lo = (rsl_ld_u32_a2(blk + 64 * n + (qd & 1) * 32 + l) >> ((qd >> 1) * 4)) & 0x0F0F0F0Fu;
        const uint32_t hi = ((rsl_ld_u32_a2(blk + 128 + 32 * n + l) >> (2 * qd)) & 0x03030303u) << 4;
        // per-byte v − 32 with no borrow between bytes: v + 0x60 never wraps a byte, and
        // flipping bit 7 then takes 0x80 off for v >= 32 and adds it below
        return static_cast<int32_t>((((lo | hi) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        const uint8_t* blk = row + (k0 >> 8) * 210;
        const int n = (k0 & 255) >> 7;
        const int qd = (k0 & 127) >> 5;
        const float d = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk + 208));
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192) + 8 * n + 2 * qd;
        a[0] = d * static_cast<float>(sc[0]);
        a[1] = d * static_cast<float>(sc[1]);
        b[0] = 0.0f;
    }
};

// The 32-weight formats: a group is one block, words 0..3 the low nibbles of its four qs
// words, 4..7 their high nibbles. Per-byte v − c (v < 128, c <= 128) with no borrow
// between bytes: as in `RslW8Q6K`, set bit 7, subtract, flip bit 7 back.
// v − c a byte as int8, for codes v <= 0x1F and c in 4..16: v + 128 − c never carries out of
// its byte, and XOR 0x80 takes it to v − c (one add and one XOR; the OR-then-subtract form
// was three). The same bits.
inline int32_t rsl_w8_sub(uint32_t v, uint32_t c4) {
    return static_cast<int32_t>((v + (0x80808080u - c4)) ^ 0x80808080u);
}

// Q4_0: codes q − 8.
struct RslW8Q40 {
    static constexpr bool G16 = false, MIN = false, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        const uint32_t v = rsl_ld_u32_a2(row + (k0 >> 5) * 18 + 2 + 4 * (wd & 3));
        return rsl_w8_sub((v >> (4 * (wd >> 2))) & 0x0F0F0F0Fu, 0x08080808u);
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        a[0] = a[1] = bits_to_f32(*reinterpret_cast<const uint16_t*>(row + (k0 >> 5) * 18));
        b[0] = 0.0f;
    }
};
// Q4_1: codes 0..15, a = d, b = m.
struct RslW8Q41 {
    static constexpr bool G16 = false, MIN = true, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        const uint32_t v = *reinterpret_cast<const uint32_t*>(row + (k0 >> 5) * 20 + 4 + 4 * (wd & 3));
        return static_cast<int32_t>((v >> (4 * (wd >> 2))) & 0x0F0F0F0Fu);
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(row + (k0 >> 5) * 20);
        a[0] = a[1] = bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        b[0] = bits_to_f32(static_cast<uint16_t>(dm >> 16));
    }
};
// Q5_0: codes q − 16; word wd's fifth bits are qh bits 4·wd...
struct RslW8Q50 {
    static constexpr bool G16 = false, MIN = false, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        const uint8_t* blk = row + (k0 >> 5) * 22;
        const uint32_t qh = rsl_ld_u32_a2(blk + 2);
        const uint32_t v = (rsl_ld_u32_a2(blk + 6 + 4 * (wd & 3)) >> (4 * (wd >> 2))) & 0x0F0F0F0Fu;
        return rsl_w8_sub(v | rsl_spread4((qh >> (4 * wd)) & 0xFu), 0x10101010u);
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        a[0] = a[1] = bits_to_f32(*reinterpret_cast<const uint16_t*>(row + (k0 >> 5) * 22));
        b[0] = 0.0f;
    }
};
// Q5_1: codes 0..31, a = d, b = m.
struct RslW8Q51 {
    static constexpr bool G16 = false, MIN = true, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        const uint8_t* blk = row + (k0 >> 5) * 24;
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + 4);
        const uint32_t v = (*reinterpret_cast<const uint32_t*>(blk + 8 + 4 * (wd & 3)) >> (4 * (wd >> 2))) & 0x0F0F0F0Fu;
        return static_cast<int32_t>(v | rsl_spread4((qh >> (4 * wd)) & 0xFu));
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        const uint32_t dm = *reinterpret_cast<const uint32_t*>(row + (k0 >> 5) * 24);
        a[0] = a[1] = bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        b[0] = bits_to_f32(static_cast<uint16_t>(dm >> 16));
    }
};
// IQ4_NL: codes = the codebook's int8 values, a = d.
struct RslW8IQ4NL {
    static constexpr bool G16 = false, MIN = false, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        return static_cast<int32_t>(
            rsl_iq4_word(rsl_ld_u32_a2(row + (k0 >> 5) * 18 + 2 + 4 * (wd & 3)), 4 * (wd >> 2)));
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        a[0] = a[1] = bits_to_f32(*reinterpret_cast<const uint16_t*>(row + (k0 >> 5) * 18));
        b[0] = 0.0f;
    }
};
// IQ4_XS: the codebook's values, a = d·(ls − 32) of the sub-block.
struct RslW8IQ4XS {
    static constexpr bool G16 = false, MIN = false, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        const uint8_t* blk = row + (k0 >> 8) * 136;
        const int ib = (k0 & 255) >> 5;
        return static_cast<int32_t>(rsl_iq4_word(
            *reinterpret_cast<const uint32_t*>(blk + 8 + 16 * ib + 4 * (wd & 3)), 4 * (wd >> 2)));
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        a[0] = a[1] = rsl_iq4xs_dl(row + (k0 >> 8) * 136, (k0 & 255) >> 5);
        b[0] = 0.0f;
    }
};
// Q5_K: codes 0..31 (Q4_K's nibbles + bit j of qh), a = d·sc, b = −dmin·m.
struct RslW8Q5K {
    static constexpr bool G16 = false, MIN = true, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        const uint8_t* blk = row + (k0 >> 8) * 176;
        const int j = (k0 & 255) >> 5;
        const uint32_t v = *reinterpret_cast<const uint32_t*>(blk + 48 + (j >> 1) * 32 + 4 * wd);
        const uint32_t h = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * wd);
        return static_cast<int32_t>(((v >> ((j & 1) * 4)) & 0x0F0F0F0Fu) | (((h >> j) & 0x01010101u) << 4));
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        const uint8_t* blk = row + (k0 >> 8) * 176;
        const uint32_t ddm = *reinterpret_cast<const uint32_t*>(blk);
        float sc, mn;
        rsl_kq_scale_min(blk + 4, (k0 & 255) >> 5, sc, mn);
        a[0] = a[1] = bits_to_f32(static_cast<uint16_t>(ddm & 0xFFFFu)) * sc;
        b[0] = -bits_to_f32(static_cast<uint16_t>(ddm >> 16)) * mn;
    }
};
// Q3_K and Q2_K take each 16-half's scale INTO the int8 codes (as the CUDA raw-block GEMMs
// do), so a group folds once with one multiplier: the per-16 fold in the middle of the
// dot loop (G16) kept two more accumulator sets live, and at four tokens a lane the
// Q2_K kernel spilled 1280 bytes a thread (Q3_K 320; VTune, Iris Xe) — its k / v / o /
// down GEMMs ran 44% slower than Q3_K's. The same integer dot; float order only.
// `-DRSL_W8_ABSORB=0` = the per-16 fold (A/B).
#ifndef RSL_W8_ABSORB
#define RSL_W8_ABSORB 1
#endif
#if RSL_W8_ABSORB
// Q3_K: S·(q − 4) with S = 32 − scale (the scale NEGATED, in [−31, 32]): 128 + S·(v − 4)
// is in [0, 252] for every S and code v in 0..7, so v·S + (128 − 4S)·0x01010101 on the
// packed codes (mod 2^32 for S < 0) has every byte exact with no carry between them, and
// XOR 0x80 makes each the int8 S·(v − 4) in [−128, 124]; a = −d.
struct RslW8Q3K {
    static constexpr bool G16 = false, MIN = false, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        const uint8_t* blk = row + (k0 >> 8) * 110;
        const int c = (k0 & 255) >> 7, j = ((k0 & 255) >> 5) & 3;
        const uint32_t qw = rsl_ld_u32_a2(blk + 32 + 32 * c + 4 * wd);
        const uint32_t hw = rsl_ld_u32_a2(blk + 4 * wd);
        const uint32_t v = ((qw >> (2 * j)) & 0x03030303u) | (((hw >> (4 * c + j)) & 0x01010101u) << 2);
        const uint32_t s = static_cast<uint32_t>(-rsl_q3k_scale_i(blk + 96, 8 * c + 2 * j + (wd >> 2)));
        return static_cast<int32_t>((v * s + (128u - 4u * s) * 0x01010101u) ^ 0x80808080u);
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        a[0] = a[1] = -bits_to_f32(*reinterpret_cast<const uint16_t*>(row + (k0 >> 8) * 110 + 108));
        b[0] = 0.0f;
    }
};
// Q2_K: each 0..3 code times its 16-half's 4-bit scale (<= 45 a byte, no carries), a = d;
// the minimums stay per 16, b = −dmin·(sc >> 4) for each half (MIN16: the kernel sums the
// activations per 16 itself; the quantizer's sums are per 32).
struct RslW8Q2K {
    static constexpr bool G16 = false, MIN = true, MIN16 = true;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        const uint8_t* blk = row + (k0 >> 8) * 84;
        const int c = (k0 & 255) >> 7, j = ((k0 & 255) >> 5) & 3;
        const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk + 16 + 32 * c + 4 * wd);
        const uint32_t sc = blk[8 * c + 2 * j + (wd >> 2)] & 0xFu;
        return static_cast<int32_t>(((qw >> (2 * j)) & 0x03030303u) * sc);
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        const uint8_t* blk = row + (k0 >> 8) * 84;
        const int c = (k0 & 255) >> 7, j = ((k0 & 255) >> 5) & 3;
        const uint32_t dd = *reinterpret_cast<const uint32_t*>(blk + 80);
        const float dmin = bits_to_f32(static_cast<uint16_t>(dd >> 16));
        a[0] = a[1] = bits_to_f32(static_cast<uint16_t>(dd & 0xFFFFu));
        b[0] = -dmin * static_cast<float>(blk[8 * c + 2 * j] >> 4);
        b[1] = -dmin * static_cast<float>(blk[8 * c + 2 * j + 1] >> 4);
    }
};
#else
// Q3_K: codes (q | hbit << 2) − 4 in [−4, 3], a scale per 16.
struct RslW8Q3K {
    static constexpr bool G16 = true, MIN = false, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        const uint8_t* blk = row + (k0 >> 8) * 110;
        const int c = (k0 & 255) >> 7, j = ((k0 & 255) >> 5) & 3;
        const uint32_t qw = rsl_ld_u32_a2(blk + 32 + 32 * c + 4 * wd);
        const uint32_t hw = rsl_ld_u32_a2(blk + 4 * wd);
        const uint32_t v = ((qw >> (2 * j)) & 0x03030303u) | (((hw >> (4 * c + j)) & 0x01010101u) << 2);
        return rsl_w8_sub(v, 0x04040404u);
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        const uint8_t* blk = row + (k0 >> 8) * 110;
        const int c = (k0 & 255) >> 7, j = ((k0 & 255) >> 5) & 3;
        const float d = bits_to_f32(*reinterpret_cast<const uint16_t*>(blk + 108));
        a[0] = d * rsl_q3k_scale(blk + 96, 8 * c + 2 * j);
        a[1] = d * rsl_q3k_scale(blk + 96, 8 * c + 2 * j + 1);
        b[0] = 0.0f;
    }
};
// Q2_K: codes 0..3 (plane j of the qs word), a scale AND a minimum per 16 — a = d·(sc &
// 15), b = −dmin·(sc >> 4) for each 16-half.
struct RslW8Q2K {
    static constexpr bool G16 = true, MIN = true, MIN16 = true;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        const uint8_t* blk = row + (k0 >> 8) * 84;
        const int c = (k0 & 255) >> 7, j = ((k0 & 255) >> 5) & 3;
        const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk + 16 + 32 * c + 4 * wd);
        return static_cast<int32_t>((qw >> (2 * j)) & 0x03030303u);
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        const uint8_t* blk = row + (k0 >> 8) * 84;
        const int c = (k0 & 255) >> 7, j = ((k0 & 255) >> 5) & 3;
        const uint32_t dd = *reinterpret_cast<const uint32_t*>(blk + 80);
        const float d = bits_to_f32(static_cast<uint16_t>(dd & 0xFFFFu));
        const float dmin = bits_to_f32(static_cast<uint16_t>(dd >> 16));
        const int s0 = blk[8 * c + 2 * j], s1 = blk[8 * c + 2 * j + 1];
        a[0] = d * static_cast<float>(s0 & 0xF);
        a[1] = d * static_cast<float>(s1 & 0xF);
        b[0] = -dmin * static_cast<float>(s0 >> 4);
        b[1] = -dmin * static_cast<float>(s1 >> 4);
    }
};
#endif

// IQ3_S: the grid words with their signs (int8 in [−15, 15]), a = d·(1 + 2s) of the 32-group.
struct RslW8IQ3S {
    static constexpr bool G16 = false, MIN = false, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        return static_cast<int32_t>(rsl_iq3s_word(row + (k0 >> 8) * 110, (k0 & 255) >> 5, wd));
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        a[0] = a[1] = RslDeqIQ3S::dl(row + (k0 >> 8) * 110, (k0 & 255) >> 5);
        b[0] = 0.0f;
    }
};

// The IQ formats' int8 words (`RslIqIQ*::oct`'s halves), a scale per 16 where G16.
template <typename X>
struct RslW8IQ {
    static constexpr bool G16 = X::G16, MIN = false, MIN16 = false;
    static inline int32_t word(const uint8_t* row, int k0, int wd) {
        const uint64_t o = X::oct(row + (k0 >> 8) * X::BYTES, (k0 & 255) >> 5, wd >> 1);
        return static_cast<int32_t>(static_cast<uint32_t>(o >> (32 * (wd & 1))));
    }
    static inline void scales(const uint8_t* row, int k0, float* a, float* b) {
        const uint8_t* blk = row + (k0 >> 8) * X::BYTES;
        const int ib = (k0 & 255) >> 5;
        a[0] = X::dl(blk, ib, 0);
        a[1] = G16 ? X::dl(blk, ib, 1) : a[0];
        b[0] = 0.0f;
    }
};

// The block codes' int8 forms with their dequant twins (for the row stride):
// `f(RslTag<W8>{}, RslTag<Deq>{})`. False for unknown codes.
template <typename Fn>
static inline bool rsl_block_kind_w8(int kind, Fn&& f) {
    switch (kind) {
        case RSL_FMT_Q4_K: f(RslTag<RslW8Q4K>{}, RslTag<RslDeqQ4K>{}); return true;
        case RSL_FMT_Q8_0: f(RslTag<RslW8Q80>{}, RslTag<RslDeqQ80>{}); return true;
        case RSL_FMT_Q6_K: f(RslTag<RslW8Q6K>{}, RslTag<RslDeqQ6K>{}); return true;
        case RSL_FMT_Q4_0: f(RslTag<RslW8Q40>{}, RslTag<RslDeqQ40>{}); return true;
        case RSL_FMT_Q4_1: f(RslTag<RslW8Q41>{}, RslTag<RslDeqQ41>{}); return true;
        case RSL_FMT_Q5_0: f(RslTag<RslW8Q50>{}, RslTag<RslDeqQ50>{}); return true;
        case RSL_FMT_Q5_1: f(RslTag<RslW8Q51>{}, RslTag<RslDeqQ51>{}); return true;
        case RSL_FMT_IQ4_NL: f(RslTag<RslW8IQ4NL>{}, RslTag<RslDeqIQ4NL>{}); return true;
        case RSL_FMT_IQ4_XS: f(RslTag<RslW8IQ4XS>{}, RslTag<RslDeqIQ4XS>{}); return true;
        case RSL_FMT_Q5_K: f(RslTag<RslW8Q5K>{}, RslTag<RslDeqQ5K>{}); return true;
        case RSL_FMT_Q3_K: f(RslTag<RslW8Q3K>{}, RslTag<RslDeqQ3K>{}); return true;
        case RSL_FMT_Q2_K: f(RslTag<RslW8Q2K>{}, RslTag<RslDeqQ2K>{}); return true;
        case RSL_FMT_IQ3_S: f(RslTag<RslW8IQ3S>{}, RslTag<RslDeqIQ3S>{}); return true;
        case RSL_FMT_IQ3_XXS: f(RslTag<RslW8IQ<RslIqIQ3XXS>>{}, RslTag<RslDeqIQ3XXS>{}); return true;
        case RSL_FMT_IQ2_XXS: f(RslTag<RslW8IQ<RslIqIQ2XXS>>{}, RslTag<RslDeqIQ2XXS>{}); return true;
        case RSL_FMT_IQ2_XS: f(RslTag<RslW8IQ<RslIqIQ2XS>>{}, RslTag<RslDeqIQ2XS>{}); return true;
        case RSL_FMT_IQ2_S: f(RslTag<RslW8IQ<RslIqIQ2S>>{}, RslTag<RslDeqIQ2S>{}); return true;
        case RSL_FMT_IQ1_S: f(RslTag<RslW8IQ<RslIqIQ1S>>{}, RslTag<RslDeqIQ1S>{}); return true;
        case RSL_FMT_IQ1_M: f(RslTag<RslW8IQ<RslIqIQ1M>>{}, RslTag<RslDeqIQ1M>{}); return true;
        default: return false;
    }
}

// out[n·M + m] (+)= Σ_k W[m, k]·x[n·K + k] from the int8 activations of
// `rsl_quant_act_q8_nowait`. 64 rows x 16·TNJ tokens a 256-item work-group, a lane 4
// rows x TNJ tokens (its tokens uniform across the sub-group), one 32-element group a
// step. Measured on an Iris Xe: 4 rows a lane beat 8, and one group a step beat 2 or 4.
// At 4 tokens a lane every format spills a little (384-640 bytes a thread, VTune), yet 2
// tokens a lane past 32 tokens was 30-50% slower at 512 tokens, and sub-groups of 8 (half
// the registers a value) no faster.
template <typename F, int TNJ>
static void rsl_gemm_w8a8_submit(sycl::queue& q, const uint8_t* w, const int8_t* xq,
                                 const float* xd, const float* xs, float* out, int M, int K,
                                 int N, std::size_t rstride, bool accum) {
    constexpr int TM = 64;
    constexpr int TN = 16 * TNJ;
    constexpr int WP = TM + 4, XP = TN + 4;
    const int gm = (M + TM - 1) / TM;
    const int gn = (N + TN - 1) / TN;
    const int nkb = K / 32;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> wsq(sycl::range<1>(8 * WP), h);
        sycl::local_accessor<float, 1> wsa(sycl::range<1>(2 * TM), h);
        sycl::local_accessor<float, 1> wsb(sycl::range<1>(2 * TM), h);
        sycl::local_accessor<int32_t, 1> xsq(sycl::range<1>(8 * XP), h);
        sycl::local_accessor<float, 1> xsd(sycl::range<1>(TN), h);
        sycl::local_accessor<float, 1> xss(sycl::range<1>(F::MIN16 ? 2 * TN : TN), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(gm) * gn * 256, 256),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int g = static_cast<int>(it.get_group(0));
            const int m0 = (g / gn) * TM;
            const int n0 = (g % gn) * TN;
            const int lid = static_cast<int>(it.get_local_id(0));
            const int tx = lid & 15;  // rows m0 + 4·tx ..
            const int ty = lid >> 4;  // tokens n0 + TNJ·ty ..
            float accf[4][TNJ];
            int32_t acci[4][TNJ];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < TNJ; ++j) accf[i][j] = 0.0f;
            for (int kb = 0; kb < nkb; ++kb) {
                const int k0 = kb * 32;
                // weights: 64 rows x 8 words, two a work-item (rows past M re-read row M − 1)
#pragma unroll
                for (int rep = 0; rep < TM * 8 / 256; ++rep) {
                    const int c = lid + rep * 256;
                    const int r = c >> 3, wd = c & 7;
                    const int row = (m0 + r < M) ? (m0 + r) : (M - 1);
                    const uint8_t* wr = w + static_cast<std::size_t>(row) * rstride;
                    wsq[wd * WP + r] = F::word(wr, k0, wd);
                    if (wd == 0) {
                        float a[2], b[2];
                        F::scales(wr, k0, a, b);
                        wsa[r] = a[0];
                        wsa[TM + r] = a[1];
                        if (F::MIN) wsb[r] = b[0];
                        if (F::MIN16) wsb[TM + r] = b[1];
                    }
                }
                // activations: TN tokens x 8 words (tokens past N are zero)
#pragma unroll
                for (int rep = 0; rep < (TN * 8 + 255) / 256; ++rep) {
                    const int c = lid + rep * 256;
                    if (TN * 8 < 256 && c >= TN * 8) break;
                    const int t = c >> 3, wd = c & 7;
                    const bool in = n0 + t < N;
                    const std::size_t tok = static_cast<std::size_t>(in ? n0 + t : 0);
                    const int32_t xw = in ? reinterpret_cast<const int32_t*>(xq + tok * K + k0)[wd] : 0;
                    xsq[wd * XP + t] = xw;
                    if constexpr (F::MIN16) {
                        // the token's two 16-halves' sums, d·Σq: words 0..3 / 4..7 sit on four
                        // adjacent lanes (whole sub-groups take this loop or leave it)
                        int32_t sq = rsl_dp4a(xw, 0x01010101, 0);
                        auto sg = it.get_sub_group();
                        sq += sycl::permute_group_by_xor(sg, sq, 1);
                        sq += sycl::permute_group_by_xor(sg, sq, 2);
                        if ((wd & 3) == 0)
                            xss[(wd >> 2) * TN + t] = (in ? xd[tok * nkb + kb] : 0.0f) * static_cast<float>(sq);
                        if (wd == 0) xsd[t] = in ? xd[tok * nkb + kb] : 0.0f;
                    } else if (wd == 0) {
                        xsd[t] = in ? xd[tok * nkb + kb] : 0.0f;
                        if (F::MIN) xss[t] = in ? xs[tok * nkb + kb] : 0.0f;
                    }
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < TNJ; ++j) acci[i][j] = 0;
                // (the token scales are read from SLM at each fold, not held across the
                // dot loop: at 4 tokens a lane the loop's 44 live values spilled)
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    int32_t a[4], b[TNJ];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = wsq[kk * WP + 4 * tx + i];
#pragma unroll
                    for (int j = 0; j < TNJ; ++j) b[j] = xsq[kk * XP + TNJ * ty + j];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < TNJ; ++j) acci[i][j] = rsl_dp4a(a[i], b[j], acci[i][j]);
                    if (F::G16 && kk == 3) {
                        // the first 16 elements' scale
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float ai = wsa[4 * tx + i];
#pragma unroll
                            for (int j = 0; j < TNJ; ++j) {
                                accf[i][j] += static_cast<float>(acci[i][j]) * (ai * xsd[TNJ * ty + j]);
                                acci[i][j] = 0;
                            }
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float ai = wsa[TM + 4 * tx + i];
                    const float bi = F::MIN ? wsb[4 * tx + i] : 0.0f;
                    const float bi1 = F::MIN16 ? wsb[TM + 4 * tx + i] : 0.0f;
#pragma unroll
                    for (int j = 0; j < TNJ; ++j) {
                        accf[i][j] += static_cast<float>(acci[i][j]) * (ai * xsd[TNJ * ty + j]);
                        if (F::MIN) accf[i][j] += bi * xss[TNJ * ty + j];
                        if (F::MIN16) accf[i][j] += bi1 * xss[TN + TNJ * ty + j];
                    }
                }
                sycl::group_barrier(it.get_group());
            }
#pragma unroll
            for (int j = 0; j < TNJ; ++j) {
                const int n = n0 + TNJ * ty + j;
                if (n >= N) continue;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int m = m0 + 4 * tx + i;
                    if (m < M) {
                        float& o = out[static_cast<std::size_t>(n) * M + m];
                        if (accum)
                            o += accf[i][j];
                        else
                            o = accf[i][j];
                    }
                }
            }
        });
    });
}

template <typename F>
static inline void rsl_block_gemm_w8a8_t(sycl::queue& q, const void* w, const int8_t* xq,
                                         const float* xd, const float* xs, float* out, int M,
                                         int K, int N, std::size_t rstride, bool accum) {
    const auto* wb = static_cast<const uint8_t*>(w);
    if (N <= 16)
        rsl_gemm_w8a8_submit<F, 1>(q, wb, xq, xd, xs, out, M, K, N, rstride, accum);
    else if (N <= 32)
        rsl_gemm_w8a8_submit<F, 2>(q, wb, xq, xd, xs, out, M, K, N, rstride, accum);
    else
        rsl_gemm_w8a8_submit<F, 4>(q, wb, xq, xd, xs, out, M, K, N, rstride, accum);
}

// The W8A8 twin of `rsl_block_gemm_nowait` (same codes), from activations already
// quantized by `rsl_quant_act_q8_nowait`. False where the format has no int8 form.
static inline bool rsl_block_gemm_w8a8_nowait(sycl::queue& q, int kind, const void* w,
                                              const int8_t* xq, const float* xd,
                                              const float* xs, float* out, int M, int K,
                                              int N, bool accum = false) {
    return rsl_block_kind_w8(kind, [&](auto t8, auto td) {
        using W8 = typename decltype(t8)::type;
        using D = typename decltype(td)::type;
        rsl_block_gemm_w8a8_t<W8>(q, w, xq, xd, xs, out, M, K, N,
                                  static_cast<std::size_t>(K / D::QK) * D::BYTES, accum);
    });
}

// One prefill-block GEMM WITHOUT waiting, on the tiled kernel (`rsl_gemm_tiled_submit`):
// out[n·M + m] (+)= Σ_k W[m, k]·x[n·K + k] over an N-token chunk. Codes as
// `rsl_block_kind_mmvq`.
template <typename F>
static inline void rsl_block_gemm_t(sycl::queue& q, const void* w, const float* x, float* out,
                                    int M, int K, int N, bool accum) {
    const auto* wb = static_cast<const uint8_t*>(w);
    if (N <= 16)
        rsl_gemm_tiled_submit<F, 1>(q, wb, x, out, M, K, N, accum);
    else if (N <= 32)
        rsl_gemm_tiled_submit<F, 2>(q, wb, x, out, M, K, N, accum);
    else
        rsl_gemm_tiled_submit<F, 4>(q, wb, x, out, M, K, N, accum);
}

static inline bool rsl_block_gemm_nowait(sycl::queue& q, int kind, const void* w,
                                         const float* x, float* out, int M, int K, int N,
                                         bool accum = false) {
    return rsl_block_kind_deq(kind, [&](auto t) {
        rsl_block_gemm_t<typename decltype(t)::type>(q, w, x, out, M, K, N, accum);
    });
}

// The prefill block's attention: the tiled prefill kernel over the f16 mirror.
static inline bool rsl_fa_prefill_f16kv_nowait(sycl::queue& q, const float* qv,
                                               const uint16_t* k_mir, const uint16_t* v_mir,
                                               float* out, int n_heads, int n_kv_heads,
                                               int head_dim, int max_ctx, int kv_len_base,
                                               int n_new, int window, float softcap) {
    switch (head_dim / 16) {
#define RSL_FAPB_CASE(N)                                                                  \
        case N:                                                                           \
            rsl_fa_prefill_tiled_submit<N, uint16_t>(q, qv, k_mir, v_mir, out, n_heads,   \
                                                     n_kv_heads, max_ctx, kv_len_base,    \
                                                     n_new, window, softcap);             \
            return true;
        RSL_FAPB_CASE(4) RSL_FAPB_CASE(5) RSL_FAPB_CASE(6) RSL_FAPB_CASE(7) RSL_FAPB_CASE(8)
        RSL_FAPB_CASE(16)
#undef RSL_FAPB_CASE
        default:
            return false;
    }
}

// MoE decode FFN (`rsl_moe_ffn_usm`): the experts one token was routed to, as a table in
// shared USM the kernels read through a pointer — each expert a [d_ff][K] slice of its
// layer's gate / up / down tensors, one format per tensor — and each expert's routing
// weight. NOT a by-value kernel argument: indexed by a runtime expert number, that put the
// table in private memory, and with those two kernels in the module every prefill-block
// kernel ran ~2x slower in the model (Qwen3-0.6B Q8_0 pp512 on an Iris Xe 575-720 ms ->
// ~1.42 s; IGC, oneAPI 2026.0 — see the SLM GOTCHA in CLAUDE.md).
#define RSL_MOE_MAXK 16
struct RslMoeTab {
    const uint8_t* g[RSL_MOE_MAXK];
    const uint8_t* u[RSL_MOE_MAXK];
    const uint8_t* d[RSL_MOE_MAXK];
    float w[RSL_MOE_MAXK];
};

// Every expert's gate + up pair in ONE launch: work-group g runs expert g / gpe, rows
// (g % gpe)·R.., storing silu(gate)·up at act[e·d_ff + row] — `rsl_mmvq_rows`, the
// decode block's SwiGLU pair, per expert.
template <typename F, int R, int NW>
sycl::event rsl_moe_gu_submit(sycl::queue& q, const RslMoeTab* tab, int n, const float* x,
                              float* act, int dff, int K) {
    constexpr int LW = NW * RSL_MMVQ_SG;
    const int bpr = K / F::QK;
    const std::size_t rstride = static_cast<std::size_t>(bpr) * F::BYTES;
    const int gpe = (dff + R - 1) / R;
    const std::size_t n_wg = static_cast<std::size_t>(n) * gpe;
    const RslMoeTab* t = tab;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(2 * R * NW), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wg * LW), sycl::range<1>(LW)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(RSL_MMVQ_SG)]] {
                const int g = static_cast<int>(it.get_group(0));
                const int e = g / gpe;
                float* o = act + static_cast<std::size_t>(e) * dff;
                rsl_mmvq_rows<F, R, 2, NW>(it, &part[0], t->g[e], t->u[e], x, o, o, dff,
                                           (g - e * gpe) * R, bpr, rstride, false, true);
            });
    });
}

// Every expert's down projection in ONE launch, summed into the residual:
// out[row] += Σ_e w_e · (W_down_e · act_e), R rows a work-group. Each lane runs the
// experts in order, folding each one's partial dot in times its weight, so the k
// experts' rows are reduced across the work-group once (the host path added each
// expert's weighted output in turn: the same terms, another float order).
template <typename F, int R, int NW>
sycl::event rsl_moe_down_submit(sycl::queue& q, const RslMoeTab* tab, int n, const float* act,
                                float* out, int M, int dff) {
    constexpr int LW = NW * RSL_MMVQ_SG;
    constexpr int BPS = RSL_MMVQ_SG / F::SLOTS; // blocks a sub-group pass
    const int bpr = dff / F::QK;
    const std::size_t rstride = static_cast<std::size_t>(bpr) * F::BYTES;
    const std::size_t n_wg = static_cast<std::size_t>((M + R - 1) / R);
    const RslMoeTab* t = tab;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(R * NW), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wg * LW), sycl::range<1>(LW)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(RSL_MMVQ_SG)]] {
                auto sg = it.get_sub_group();
                const int lid = static_cast<int>(it.get_local_id(0));
                const int sgi = lid / RSL_MMVQ_SG;
                const int lane = lid % RSL_MMVQ_SG;
                const int row0 = static_cast<int>(it.get_group(0)) * R;
                const int nrows = (M - row0 < R) ? (M - row0) : R;
                const int slot = lane % F::SLOTS;
                float acc[R];
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r] = 0.0f;
                for (int e = 0; e < n; ++e) {
                    const uint8_t* rp[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int rr = r < nrows ? r : nrows - 1;
                        rp[r] = t->d[e] + static_cast<std::size_t>(row0 + rr) * rstride;
                    }
                    const float* xe = act + static_cast<std::size_t>(e) * dff;
                    float ae[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) ae[r] = 0.0f;
                    for (int b = sgi * BPS + lane / F::SLOTS; b < bpr; b += NW * BPS) {
                        typename F::X xv;
                        F::load_x(xe, b, slot, xv);
#pragma unroll
                        for (int r = 0; r < R; ++r)
                            ae[r] += F::dot(rp[r] + static_cast<std::size_t>(b) * F::BYTES, slot, xv);
                    }
                    const float we = t->w[e];
#pragma unroll
                    for (int r = 0; r < R; ++r) acc[r] += we * ae[r];
                }
                if constexpr (NW == 1) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float a = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                        if (lane == 0 && r < nrows) out[row0 + r] += a;
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float a = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                        if (lane == 0) part[r * NW + sgi] = a;
                    }
                    sycl::group_barrier(it.get_group());
                    if (lid < R && lid < nrows) {
                        float sum = 0.0f;
#pragma unroll
                        for (int k = 0; k < NW; ++k) sum += part[lid * NW + k];
                        out[row0 + lid] += sum;
                    }
                }
            });
    });
}

// The two launches above for one format pair, 2 rows a work-group, the decode block's
// sub-group count for each K (`rsl_mmvq_nw`, 1 taken as 2).
template <typename F>
static void rsl_moe_gu_run(sycl::queue& q, const RslMoeTab* tab, int n, const float* x,
                           float* act, int dff, int K) {
    if (rsl_mmvq_nw<F>(K) >= 4)
        rsl_moe_gu_submit<F, 2, 4>(q, tab, n, x, act, dff, K);
    else
        rsl_moe_gu_submit<F, 2, 2>(q, tab, n, x, act, dff, K);
}
template <typename F>
static void rsl_moe_down_run(sycl::queue& q, const RslMoeTab* tab, int n, const float* act,
                             float* out, int M, int dff) {
    if (rsl_mmvq_nw<F>(dff) >= 4)
        rsl_moe_down_submit<F, 2, 4>(q, tab, n, act, out, M, dff);
    else
        rsl_moe_down_submit<F, 2, 2>(q, tab, n, act, out, M, dff);
}

// MoE PREFILL (`rsl_moe_prefill_usm`): the chunk's (token, pick) rows sorted by expert —
// row i of the sorted order is token perm[i]. Gather them out of the post-attention norm
// the attention-only prefill block left in its slab.
static inline void rsl_moe_gather_rows_nowait(sycl::queue& q, const float* src,
                                              const int* perm, float* dst, int rows, int d) {
    const long total = static_cast<long>(rows) * d;
    const std::size_t gs = static_cast<std::size_t>((total + 255) / 256 * 256);
    q.parallel_for(sycl::nd_range<1>(gs, 256), [=](sycl::nd_item<1> it) {
        const long i = static_cast<long>(it.get_global_id(0));
        if (i >= total) return;
        const long r = i / d;
        const long c = i - r * d;
        dst[i] = src[static_cast<long>(perm[r]) * d + c];
    });
}

// hidden[t] += Σ_j wts[t·k + j] · down[combine[t·k + j]] (+ sscale[t] · sh[t]): each token's
// picks in pick order, then the shared expert — the host combine's order.
static inline void rsl_moe_combine_nowait(sycl::queue& q, float* hidden, const float* down,
                                          const int* combine, const float* wts,
                                          const float* sh, const float* sscale, int n, int k,
                                          int d) {
    const long total = static_cast<long>(n) * d;
    const std::size_t gs = static_cast<std::size_t>((total + 255) / 256 * 256);
    q.parallel_for(sycl::nd_range<1>(gs, 256), [=](sycl::nd_item<1> it) {
        const long i = static_cast<long>(it.get_global_id(0));
        if (i >= total) return;
        const long t = i / d;
        const long c = i - t * d;
        float acc = 0.0f;
        for (int j = 0; j < k; ++j) {
            const long slot = t * k + j;
            acc += wts[slot] * down[static_cast<long>(combine[slot]) * d + c];
        }
        if (sh != nullptr) acc += (sscale != nullptr ? sscale[t] : 1.0f) * sh[i];
        hidden[i] += acc;
    });
}

extern "C" {

// Feature 1a entry point. See the big comment above. Returns 1 on full success
// (hidden/h_norm2/k_row/v_row written), 0 on any bad shape / alloc / unsupported
// matvec code — on 0 the Rust caller falls back to the per-op SYCL/CPU ladder and
// the host buffers are left as passed (results are copied out only on success).
//
// Optional fused dense SwiGLU FFN (#2 Phase 1, SYCL sibling of the CUDA block's
// `dense_ffn`): when `d_ff > 0` AND all three FFN weight pointers are non-null,
// the block continues device-resident past the attention residual with
// gate/up = W·h_norm2, act = silu(gate)⊙up, ffn_out = W_down·act, hidden +=
// ffn_out — so a whole DENSE layer's decode stays on one submit-chain. When the
// FFN ran, `*ffn_ran` is set to 1 and the caller SKIPS the host FFN (hidden
// already carries the FFN residual); `h_norm2` is then the intermediate FFN
// input and left unread (not copied back). When `d_ff <= 0` / any null FFN
// pointer / a MoE or hybrid layer, the block stays ATTENTION-ONLY (the historical
// behavior) — `*ffn_ran` = 0, `h_norm2` is copied back, and the caller runs the
// host FFN exactly as for the CUDA attention-only path. The FFN leg stays f32 end
// to end (same bit-exact chain as the attention legs). `ffn_ran` may be null
// (treated as "don't report").
//
// Optional `q_norm` / `k_norm` (Qwen3 per-head RMSNorm weights, head_dim each) and
// `b_q` / `b_k` / `b_v` (Qwen2 biases, d_q / d_kv / d_kv): HOST f32, staged into the
// slab with the other small vectors; null = absent. Applied after the projections
// in the CPU reference's order: bias, head norm, RoPE.
int rsl_decode_attn_block_usm(
    rsl_stream* s,
    // q/k/v/o weights: USM-resident packed bytes + a format code each
    // (0=Q4_K, 1=Q8_0, 2=Q6_K). Caller uploaded + cached them.
    const void* wq_usm, int kq,
    const void* wk_usm, int kk,
    const void* wv_usm, int kv_kind,
    const void* wo_usm, int ko,
    // Optional dense-FFN weights (gate/up/down): USM-resident packed bytes + a
    // format code each (as above), plus `d_ff`. All-null + d_ff<=0 ⇒
    // attention-only. The caller only supplies these for a pure-dense layer whose
    // three FFN weights are all dispatchable; otherwise it passes nulls/0.
    const void* wg_usm, int kg,
    const void* wu_usm, int ku,
    const void* wd_usm, int kd,
    int d_ff,
    int* ffn_ran,
    // Norms + inv_freq as HOST f32 (copied into shared scratch here — tiny
    // O(d_model) vectors, unlike the big cached weights).
    const float* attn_norm, const float* ffn_norm, const float* inv_freq,
    // hidden: HOST f32, in (pre-attn residual) AND out (post-attn [+ FFN]
    // residual).
    float* hidden,
    // h_norm2: HOST f32 out — the post-attn RMSNorm == the FFN input. Copied back
    // only when the device FFN did NOT run (else it is an unread intermediate).
    float* h_norm2,
    // k_row / v_row: HOST f32 out — this token's post-RoPE K / plain V
    // (head-major), for the caller to append to the host KV cache.
    float* k_row, float* v_row,
    // KV MIRROR: the layer's persistent f16 `k_caches`/`v_caches` USM buffers,
    // already seeded with the prefill history rows [0, pos) by the caller.
    uint16_t* k_mirror, uint16_t* v_mirror,
    int n_heads, int n_kv_heads, int head_dim, int d_model,
    int pos, int max_ctx, int kv_len, float rms_eps,
    // SWA window (0 = full causal) + Gemma2 attention-logit soft-cap (0 = off)
    // for THIS layer, threaded into the block's internal flash-decode so a
    // Mistral-SWA / Gemma2 layer runs device-resident correctly. Passthrough
    // no-ops at 0 (byte-identical to the pre-feature block).
    int window, float softcap,
    // Optional Qwen3 per-head q/k RMSNorm weights + Qwen2 q/k/v biases (HOST f32,
    // null = absent; see above).
    const float* q_norm, const float* k_norm,
    const float* b_q, const float* b_k, const float* b_v,
    // CHAINING. `slot` (< `n_slots`, the layer index) picks this layer's K / V row +
    // staging slot. flags bit 0 = the residual is already in the slab (the previous
    // layer's block left it there): `hidden` is not read. Bit 1 = DEFER: submit the
    // layer and return without a sync or any copy-out — `hidden` stays in the slab
    // for the next layer and this layer's K / V row stays in its slot until
    // `rsl_decode_block_drain` (only with the dense FFN, whose h_norm2 nobody reads).
    // Without bit 1 the block syncs (which also completes every layer chained before
    // it) and copies out as described above. Bit 2 = q / k are stored with INTERLEAVED
    // rotation pairs (2j, 2j + 1; the llama family's GGUF layout) — RoPE turns those.
    int slot, int n_slots, int flags,
    // Optional generic-forward extras (sandwich norms, GeGLU; `RslGenExt`), null = none.
    const RslGenExt* gx)
    RSL_FFI_BODY_RET("rsl_decode_attn_block_usm", 0, {
    if (ffn_ran != nullptr) *ffn_ran = 0;
    if (s == nullptr) return 0;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || d_model <= 0
        || (head_dim % 16) != 0 || head_dim > 256 || (n_heads % n_kv_heads) != 0
        || kv_len <= 0 || kv_len > max_ctx || pos < 0 || pos >= max_ctx) {
        return 0;
    }
    const int d_q = n_heads * head_dim;
    const int d_kv = n_kv_heads * head_dim;
    const int half = head_dim / 2;
    // Dense-FFN gate: run the fused FFN only when the caller supplied a positive
    // d_ff AND all three weight pointers (fail-closed — any missing piece leaves
    // the block attention-only, exactly as before this feature existed).
    const bool do_ffn = (d_ff > 0 && wg_usm != nullptr && wu_usm != nullptr
                         && wd_usm != nullptr);
    const int dff = do_ffn ? d_ff : 0;
    const bool resident = (flags & 1) != 0;
    const bool defer = (flags & 2) != 0;
    const bool rope_il = (flags & 4) != 0;
    const float* pan_h = gx != nullptr ? gx->post_attn_norm : nullptr;
    const float* pfn_h = gx != nullptr ? gx->post_ffn_norm : nullptr;
    const int glu = (gx != nullptr && gx->gelu != 0) ? 2 : 1;
    // Everything that could decline is checked BEFORE anything is staged or
    // submitted: with the residual chained in the slab, a block that gave up halfway
    // would leave it half-updated.
    // A weight's code, its K and its base alignment (`rsl_block_k_ok` / `_w_al_ok`).
    const auto w_ok = [](const void* w, int k, int K) {
        return rsl_block_k_ok(k, K) && rsl_block_w_al_ok(w, k);
    };
    const int hd16 = head_dim / 16;
    if (!w_ok(wq_usm, kq, d_model) || !w_ok(wk_usm, kk, d_model)
        || !w_ok(wv_usm, kv_kind, d_model) || !w_ok(wo_usm, ko, d_q)
        || (do_ffn && (!w_ok(wg_usm, kg, d_model) || !w_ok(wu_usm, ku, d_model)
                       || !w_ok(wd_usm, kd, dff)))
        || !((hd16 >= 4 && hd16 <= 8) || hd16 == 16)
        || slot < 0 || slot >= n_slots
        || (resident && !s->blk_hidden_ok)
        || (defer && !do_ffn)) {
        return 0;
    }
    auto& q = s->q;
    // Per-layer slot: k | v | an | fn | if | qn | kn | bq | bk | bv | pan | pfn, 64-byte
    // aligned.
    const size_t lstride = ((4 * static_cast<size_t>(d_kv) + 4 * static_cast<size_t>(d_model)
                             + half + 2 * static_cast<size_t>(head_dim) + d_q) + 15) & ~size_t(15);
    const size_t lneed = lstride * static_cast<size_t>(n_slots);
    if (s->blk_lslab_stride != lstride || s->blk_lslab_cap < lneed) {
        // Chained layers' K / V rows live in the current slots: never move them.
        if (s->blk_chain) return 0;
        if (s->blk_lslab != nullptr) {
            q.wait();
            sycl::free(s->blk_lslab, q);
            s->blk_lslab = nullptr;
            s->blk_lslab_cap = 0;
            s->blk_lslab_stride = 0;
        }
        s->blk_lslab = sycl::malloc_shared<float>(lneed, q);
        if (s->blk_lslab == nullptr) return 0;
        s->blk_lslab_cap = lneed;
        s->blk_lslab_stride = lstride;
    }
    float* ls = s->blk_lslab + lstride * static_cast<size_t>(slot);
    float* p_k  = ls;
    float* p_v  = p_k  + d_kv;
    float* p_an = p_v  + d_kv;
    float* p_fn = p_an + d_model;
    float* p_if = p_fn + d_model;
    float* p_qn = p_if + half;
    float* p_kn = p_qn + head_dim;
    float* p_bq = p_kn + head_dim;
    float* p_bk = p_bq + d_q;
    float* p_bv = p_bk + d_kv;
    float* p_pan = p_bv + d_kv;
    float* p_pfn = p_pan + d_model;
    // One shared-USM f32 slab, kept on the stream (grown on demand), for every
    // intermediate activation + the small staged vectors. malloc_shared is
    // host-addressable, so host inputs stage in and outputs read back with plain
    // memcpy (no explicit H2D/D2H).
    //   layout: hidden | hnorm | q | attn | o | hnorm2 | flash partials
    //           [ | gate | up | act ]
    //   (the FFN region only when do_ffn; k / v and the staged vectors are in the
    //   layer's slot above). The FFN down projection adds straight into `hidden`.
    //   `hidden` stays at offset 0 so a grown slab keeps a chained residual.
    const size_t off_hidden = 0;
    const size_t off_hnorm  = off_hidden + d_model;
    const size_t off_q      = off_hnorm  + d_model;
    const size_t off_attn   = off_q      + d_q;
    const size_t off_o      = off_attn   + d_q;
    const size_t off_hnorm2 = off_o      + d_model;
    const size_t off_part   = off_hnorm2 + d_model;
    const size_t off_gate   = off_part   + static_cast<size_t>(n_heads) * RSL_FD_MAX_SPLIT * (head_dim + 2);
    const size_t off_up     = off_gate   + dff;
    const size_t off_act    = off_up     + dff;
    const size_t slab_elems = off_act    + dff;
    if (s->blk_slab_cap < slab_elems) {
        float* grown = sycl::malloc_shared<float>(slab_elems, q);
        if (grown == nullptr) return 0;
        if (s->blk_slab != nullptr) {
            q.wait();
            // A chained residual (offset 0) moves with the slab.
            const size_t keep = s->blk_slab_cap < static_cast<size_t>(d_model)
                                    ? s->blk_slab_cap : static_cast<size_t>(d_model);
            if (s->blk_hidden_ok) std::memcpy(grown, s->blk_slab, keep * sizeof(float));
            sycl::free(s->blk_slab, q);
        }
        s->blk_slab = grown;
        s->blk_slab_cap = slab_elems;
    }
    float* slab = s->blk_slab;
    float* p_hidden = slab + off_hidden;
    float* p_hnorm  = slab + off_hnorm;
    float* p_q      = slab + off_q;
    float* p_attn   = slab + off_attn;
    float* p_o      = slab + off_o;
    float* p_hnorm2 = slab + off_hnorm2;
    float* p_part   = slab + off_part;
    // FFN slab pointers (valid only when do_ffn; unused otherwise).
    float* p_gate   = slab + off_gate;
    float* p_up     = slab + off_up;
    float* p_act    = slab + off_act;
    // Stage host inputs into the shared slab.
    const auto stage = [](float* dst, const float* src, int n) {
        if (src != nullptr) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
    };
    // A chained residual is already in the slab (and a layer still queued may be
    // reading it): the host copy is stale then and must not be staged.
    // (A host residual over a still-running chain would race its kernels: finish
    // them first. The caller drains before handing a host residual, so this is a
    // guard, not a path.)
    if (!resident) {
        if (s->blk_chain) q.wait();
        stage(p_hidden, hidden, d_model);
    }
    stage(p_an, attn_norm, d_model);
    stage(p_fn, ffn_norm, d_model);
    stage(p_if, inv_freq, half);
    stage(p_qn, q_norm, head_dim);
    stage(p_kn, k_norm, head_dim);
    stage(p_bq, b_q, d_q);
    stage(p_bk, b_k, d_kv);
    stage(p_bv, b_v, d_kv);
    stage(p_pan, pan_h, d_model);
    stage(p_pfn, pfn_h, d_model);
    // --- the device-resident chain, all nowait on the in-order queue ---
    bool ok = true;
    rsl_rmsnorm_rows_f32_nowait(q, p_hidden, nullptr, p_an, p_hnorm, 1, d_model, rms_eps);
    // q / k / v of one format: one stacked launch (the same bits as three).
    bool qkv3 = false;
    if (kq == kk && kk == kv_kind) {
        rsl_block_kind_mmvq(kq, [&](auto t) {
            qkv3 = rsl_mmvq_run3<typename decltype(t)::type>(q, wq_usm, wk_usm, wv_usm, p_hnorm,
                                                             p_q, p_k, p_v, d_q, d_kv, d_kv,
                                                             d_model);
        });
    }
    if (!qkv3) {
        ok = ok && rsl_block_matvec_nowait(q, kq, wq_usm, p_hnorm, p_q, d_q, d_model);
        ok = ok && rsl_block_matvec_nowait(q, kk, wk_usm, p_hnorm, p_k, d_kv, d_model);
        ok = ok && rsl_block_matvec_nowait(q, kv_kind, wv_usm, p_hnorm, p_v, d_kv, d_model);
    }
    if (ok && rsl_sycl_qkv_post_on()) {
        rsl_qkv_post_f32_nowait(q, p_q, p_k, p_v, b_q != nullptr ? p_bq : nullptr,
                                b_k != nullptr ? p_bk : nullptr, b_v != nullptr ? p_bv : nullptr,
                                q_norm != nullptr ? p_qn : nullptr,
                                k_norm != nullptr ? p_kn : nullptr, p_if, k_mirror, v_mirror,
                                n_heads, n_kv_heads, head_dim, pos, max_ctx, rms_eps, 1,
                                rope_il);
    } else if (ok) {
        if (b_q != nullptr) rsl_add_f32_nowait(q, p_q, p_bq, d_q);
        if (b_k != nullptr) rsl_add_f32_nowait(q, p_k, p_bk, d_kv);
        if (b_v != nullptr) rsl_add_f32_nowait(q, p_v, p_bv, d_kv);
        if (q_norm != nullptr)
            rsl_rmsnorm_rows_f32_nowait(q, p_q, nullptr, p_qn, p_q, n_heads, head_dim, rms_eps);
        if (k_norm != nullptr)
            rsl_rmsnorm_rows_f32_nowait(q, p_k, nullptr, p_kn, p_k, n_kv_heads, head_dim, rms_eps);
        rsl_rope_f32_nowait(q, p_q, n_heads, head_dim, pos, p_if, rope_il);
        rsl_rope_f32_nowait(q, p_k, n_kv_heads, head_dim, pos, p_if, rope_il);
        rsl_kv_write_f16_nowait(q, p_k, k_mirror, n_kv_heads, head_dim, pos, max_ctx);
        rsl_kv_write_f16_nowait(q, p_v, v_mirror, n_kv_heads, head_dim, pos, max_ctx);
    }
    if (ok) {
        ok = rsl_flash_decode_f32q_f16kv_nowait(q, p_q, k_mirror, v_mirror, p_attn, p_part,
                                                n_heads, n_kv_heads, head_dim, max_ctx, kv_len,
                                                window, softcap);
        ok = ok && rsl_block_matvec_nowait(q, ko, wo_usm, p_attn, p_o, d_model, d_q);
        // Sandwich norm (Gemma 2 / 3, GLM-4): the attention output normed before its add.
        if (ok && pan_h != nullptr)
            rsl_rmsnorm_rows_f32_nowait(q, p_o, nullptr, p_pan, p_o, 1, d_model, rms_eps);
        if (ok)
            rsl_rmsnorm_rows_f32_nowait(q, p_hidden, p_o, p_fn, p_hnorm2, 1, d_model, rms_eps);
    }
    // --- optional fused dense SwiGLU FFN, still device-resident on the SAME
    //     in-order queue (no extra sync). gate/up = W·h_norm2 (ONE launch when
    //     both are the same format) → act = silu(gate)⊙up → hidden += W_down·act
    //     (the down matvec adds as it stores). In-order FIFO orders it after the
    //     add+norm that read `hidden`.
    bool ffn_done = false;
    if (ok && do_ffn) {
        // One format: the pair stores silu(gate)·up into `act` itself.
        const bool fused = kg == ku && rsl_sycl_mmvq_swiglu_on();
        if (kg == ku) {
            ok = rsl_block_matvec_nowait(q, kg, wg_usm, p_hnorm2, fused ? p_act : p_gate, dff,
                                         d_model, wu_usm, p_up, false, fused ? glu : 0);
        } else {
            ok = rsl_block_matvec_nowait(q, kg, wg_usm, p_hnorm2, p_gate, dff, d_model);
            ok = ok && rsl_block_matvec_nowait(q, ku, wu_usm, p_hnorm2, p_up, dff, d_model);
        }
        if (ok) {
            if (!fused) rsl_silu_mul_f32_nowait(q, p_gate, p_up, p_act, dff, glu == 2);
            if (pfn_h != nullptr) {
                // Sandwich norm: the FFN output normed, then added (o is free by now).
                ok = rsl_block_matvec_nowait(q, kd, wd_usm, p_act, p_o, d_model, dff);
                if (ok) {
                    rsl_rmsnorm_rows_f32_nowait(q, p_o, nullptr, p_pfn, p_o, 1, d_model,
                                                rms_eps);
                    rsl_add_f32_nowait(q, p_hidden, p_o, d_model);
                }
            } else {
                // hidden += W_down·act, added as each row is stored (no ffn_out pass).
                ok = rsl_block_matvec_nowait(q, kd, wd_usm, p_act, p_hidden, d_model, dff,
                                             nullptr, nullptr, true);
            }
            if (ok) ffn_done = true;
        }
    }
    // Every decline was checked up front, so nothing above fails once submitted.
    s->blk_hidden_ok = ok;
    if (ok && defer) {
        // Chained: no sync, no copy-out (see `flags`).
        s->blk_chain = true;
        if (ffn_ran != nullptr) *ffn_ran = 1;
        return 1;
    }
    // ONE sync for the whole layer's chain (and every layer chained before it).
    q.wait();
    s->blk_chain = false;
    if (ok) {
        // Shared slab is host-addressable; read results back out. When the device
        // FFN ran, `hidden` already carries the FFN residual and `h_norm2` is an
        // unread intermediate (the caller skips the host FFN) — so skip its copy,
        // mirroring the CUDA block.
        std::memcpy(hidden, p_hidden, static_cast<size_t>(d_model) * sizeof(float));
        if (!ffn_done)
            std::memcpy(h_norm2, p_hnorm2, static_cast<size_t>(d_model) * sizeof(float));
        std::memcpy(k_row, p_k, static_cast<size_t>(d_kv) * sizeof(float));
        std::memcpy(v_row, p_v, static_cast<size_t>(d_kv) * sizeof(float));
        if (ffn_ran != nullptr) *ffn_ran = ffn_done ? 1 : 0;
    }
    return ok ? 1 : 0;
})

// Complete every layer the decode block chained (`flags` bit 1) since the last sync.
// Copies the residual those layers left in the slab into `hidden` (when non-null)
// and hands back the per-layer slots — layer `l`'s K row at `*kv_base + l *
// *kv_stride`, its V row `n_kv_heads * head_dim` floats after — which stay valid
// until the next block call. Returns 1, or 0 when `hidden` was asked for and no
// block has left a residual.
int rsl_decode_block_drain(rsl_stream* s, float* hidden, int d_model,
                           const float** kv_base, long long* kv_stride)
    RSL_FFI_BODY_RET("rsl_decode_block_drain", 0, {
    if (s == nullptr) return 0;
    s->q.wait();
    s->blk_chain = false;
    if (kv_base != nullptr) *kv_base = s->blk_lslab;
    if (kv_stride != nullptr) *kv_stride = static_cast<long long>(s->blk_lslab_stride);
    if (hidden == nullptr) return 1;
    if (!s->blk_hidden_ok || s->blk_slab == nullptr || d_model <= 0
        || s->blk_slab_cap < static_cast<size_t>(d_model)) {
        return 0;
    }
    std::memcpy(hidden, s->blk_slab, static_cast<size_t>(d_model) * sizeof(float));
    return 1;
})

// The routed MoE FFN of one decode token, queued right after `rsl_decode_attn_block_usm`
// ran the layer's attention (attention-only): `x` (HOST f32, d_model) is the post-attention
// norm that block returned, routed on the host. ONE launch runs every picked expert's gate /
// up pair, storing silu(gate)·up; ONE launch adds Σ_e w_e · W_down_e · act_e into the
// residual the block left in its slab. The residual STAYS there, chained (`blk_chain`), for
// the next layer's block (flags bit 0) or `rsl_decode_block_drain` — so a MoE layer costs
// one host sync (the attention block's, for the router's input) where each expert's three
// matvecs had been a submit + wait. A second call with `stage_x` 0 adds more experts over
// the same input (a shared expert: n = 1, its own d_ff and weight). `wg` / `wu` / `wd`:
// n USM pointers each (gate and up one format, `kgu`; down `kd`); `weights`: n floats.
// Returns 1 when queued, 0 with nothing queued on a bad shape / format / alignment or no
// residual in the slab.
int rsl_moe_ffn_usm(rsl_stream* s, const float* x, int d_model, int d_ff, int n,
                    const void* const* wg, const void* const* wu, int kgu,
                    const void* const* wd, int kd, const float* weights, int stage_x)
    RSL_FFI_BODY_RET("rsl_moe_ffn_usm", 0, {
    if (s == nullptr || d_model <= 0 || d_ff <= 0 || n <= 0 || n > RSL_MOE_MAXK
        || wg == nullptr || wu == nullptr || wd == nullptr || weights == nullptr
        || (stage_x != 0 && x == nullptr)) {
        return 0;
    }
    if (!s->blk_hidden_ok || s->blk_slab == nullptr
        || s->blk_slab_cap < static_cast<size_t>(d_model)) {
        return 0;
    }
    RslMoeTab tab{};
    for (int e = 0; e < n; ++e) {
        if (!rsl_block_k_ok(kgu, d_model) || !rsl_block_k_ok(kd, d_ff)
            || !rsl_block_w_al_ok(wg[e], kgu) || !rsl_block_w_al_ok(wu[e], kgu)
            || !rsl_block_w_al_ok(wd[e], kd)) {
            return 0;
        }
        tab.g[e] = static_cast<const uint8_t*>(wg[e]);
        tab.u[e] = static_cast<const uint8_t*>(wu[e]);
        tab.d[e] = static_cast<const uint8_t*>(wd[e]);
        tab.w[e] = weights[e];
    }
    bool fmt_ok = false;
    rsl_block_kind_mmvq(kgu, [&](auto) { fmt_ok = true; });
    bool fmt_ok_d = false;
    rsl_block_kind_mmvq(kd, [&](auto) { fmt_ok_d = true; });
    if (!fmt_ok || !fmt_ok_d) return 0;
    auto& q = s->q;
    // x | act, one shared-USM slab of its own (host-staged x).
    const size_t need = static_cast<size_t>(d_model) + static_cast<size_t>(n) * d_ff;
    if (s->moe_slab_cap < need) {
        float* grown = sycl::malloc_shared<float>(need, q);
        if (grown == nullptr) return 0;
        if (s->moe_slab != nullptr) {
            // Queued kernels read the old slab; a staged x (offset 0) moves with it.
            q.wait();
            if (stage_x == 0 && s->moe_slab_cap >= static_cast<size_t>(d_model))
                std::memcpy(grown, s->moe_slab, static_cast<size_t>(d_model) * sizeof(float));
            sycl::free(s->moe_slab, q);
        } else if (stage_x == 0) {
            sycl::free(grown, q);
            return 0; // nothing was staged
        }
        s->moe_slab = grown;
        s->moe_slab_cap = need;
    }
    if (s->moe_tab == nullptr) {
        s->moe_tab = sycl::malloc_shared(2 * sizeof(RslMoeTab), q);
        if (s->moe_tab == nullptr) return 0;
    }
    float* px = s->moe_slab;
    float* pact = px + d_model;
    if (stage_x != 0) {
        // The previous layer's experts read x and the tables: they are done unless a
        // chain is in flight.
        if (s->blk_chain) q.wait();
        std::memcpy(px, x, static_cast<size_t>(d_model) * sizeof(float));
        s->moe_reuse_calls = 0;
    } else if (s->moe_reuse_calls++ > 0 && s->blk_chain) {
        // A second reuse call since x was staged: slot 1 may still be read.
        q.wait();
    }
    RslMoeTab* dtab = static_cast<RslMoeTab*>(s->moe_tab) + (stage_x != 0 ? 0 : 1);
    *dtab = tab;
    rsl_block_kind_mmvq(kgu, [&](auto t) {
        rsl_moe_gu_run<typename decltype(t)::type>(q, dtab, n, px, pact, d_ff, d_model);
    });
    rsl_block_kind_mmvq(kd, [&](auto t) {
        rsl_moe_down_run<typename decltype(t)::type>(q, dtab, n, pact, s->blk_slab, d_model, d_ff);
    });
    s->blk_chain = true;
    return 1;
})

// Device-resident PREFILL layer block: one dense layer over an n_new-token chunk on the
// in-order queue, the activations in one shared-USM slab from the input residual to the
// output residual — the prefill twin of `rsl_decode_attn_block_usm`. The host path ran
// each GEMM as its own staged call (activation in, result out, a wait each: ~2.4 ms a
// call for ~0.8 ms of kernel at 128 tokens on an Iris Xe) and its attention over an f32
// K / V copy re-uploaded every layer.
//
//   rmsnorm (N rows) → q / k / v tiled GEMMs → qkv post (bias, head norm, RoPE at
//   kv_len_base + t, K / V rows into the f16 mirror) → tiled flash prefill over the
//   mirror (causal, SWA window, soft-cap) → o GEMM → hidden += o, rmsnorm → gate / up
//   GEMMs → silu·up → down GEMM adding into hidden → ONE wait.
//
// Then this chunk's post-RoPE K and V rows go to the host caches (`k_cache` / `v_cache`,
// head-major [n_kv_heads][max_ctx][head_dim] f32) at kv_len_base.. — the host copy the
// decode seed and every fallback read. The attention reads the f16 mirror, the same
// rounding the decode block attends over. Mirror rows [0, kv_len_base) must be seeded.
//
// flags bit 0 = the residual is already in the slab (the previous layer's prefill
// block left it there, `hidden` is not read); bit 1 = KEEP it there (not copied out —
// `rsl_prefill_block_fetch_hidden` reads it back); bit 2 = the host caches are f16
// (`uint16_t`, kv_dtype f16): the chunk's mirror rows are copied there — the same
// round-to-nearest-even of the same f32 rows, and a head's rows are one run in both
// layouts, so a copy a head; bit 8 + c = the GEMMs of weight
// code c in W8A8 (int8 activations, dp4a — `rsl_gemm_w8a8_submit`; LOSSY, the caller's
// per-format verdicts decide; a code with no int8 form stays f32); bit 3 = ATTENTION ONLY
// (a MoE layer): the block stops after the residual add + post-attention norm — gate / up /
// down and d_ff are ignored — keeps the residual on the device (bit 1 must be set) and
// leaves the norm, the FFN input, in the slab for `rsl_prefill_block_fetch_ffn_in` (the
// router) and `rsl_moe_prefill_usm` (the experts); bit 4 = q / k are stored with
// INTERLEAVED rotation pairs (2j, 2j + 1), as the decode block's bit 2. Otherwise the whole dense FFN is
// required (gate / up / down non-null, d_ff > 0). Returns 1, or 0 with nothing submitted
// when it declines (a shape or format it does not take, an alloc failure, a decode chain
// still queued).
int rsl_prefill_block_usm(
    rsl_stream* s,
    const void* wq_usm, int kq, const void* wk_usm, int kk, const void* wv_usm, int kv_kind,
    const void* wo_usm, int ko,
    const void* wg_usm, int kg, const void* wu_usm, int ku, const void* wd_usm, int kd,
    int d_ff,
    const float* attn_norm, const float* ffn_norm, const float* inv_freq,
    const float* q_norm, const float* k_norm,
    const float* b_q, const float* b_k, const float* b_v,
    float* hidden, float* k_cache, float* v_cache,
    uint16_t* k_mirror, uint16_t* v_mirror,
    int n_heads, int n_kv_heads, int head_dim, int d_model,
    int kv_len_base, int n_new, int max_ctx, float rms_eps,
    int window, float softcap, int flags,
    // Optional generic-forward extras (sandwich norms, GeGLU, no host K/V; `RslGenExt`),
    // null = none.
    const RslGenExt* gx)
    RSL_FFI_BODY_RET("rsl_prefill_block_usm", 0, {
    const bool attn_only = (flags & 8) != 0;
    const bool no_host_kv = gx != nullptr && gx->no_host_kv != 0;
    const float* pan_h = gx != nullptr ? gx->post_attn_norm : nullptr;
    const float* pfn_h = gx != nullptr ? gx->post_ffn_norm : nullptr;
    const bool gelu = gx != nullptr && gx->gelu != 0;
    if (s == nullptr || hidden == nullptr
        || (!no_host_kv && (k_cache == nullptr || v_cache == nullptr))
        || k_mirror == nullptr || v_mirror == nullptr || attn_norm == nullptr
        || ffn_norm == nullptr || inv_freq == nullptr || wq_usm == nullptr
        || wk_usm == nullptr || wv_usm == nullptr || wo_usm == nullptr
        || (attn_only && (flags & 2) == 0)
        || (!attn_only && (wg_usm == nullptr || wu_usm == nullptr || wd_usm == nullptr))) {
        return 0;
    }
    if (attn_only) d_ff = 0;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || d_model <= 0
        || (!attn_only && d_ff <= 0) || n_new <= 0 || (head_dim % 16) != 0 || head_dim > 256
        || (n_heads % n_kv_heads) != 0 || kv_len_base < 0 || max_ctx <= 0
        || kv_len_base + n_new > max_ctx) {
        return 0;
    }
    const int hd16 = head_dim / 16;
    if (!((hd16 >= 4 && hd16 <= 8) || hd16 == 16)) return 0;
    const int d_q = n_heads * head_dim;
    const int d_kv = n_kv_heads * head_dim;
    const int half = head_dim / 2;
    // Every weight's code, K and base alignment (`rsl_block_k_ok` / `_w_al_ok`).
    const auto w_ok = [](const void* w, int k, int K) {
        return rsl_block_k_ok(k, K) && rsl_block_w_al_ok(w, k);
    };
    if (!w_ok(wq_usm, kq, d_model) || !w_ok(wk_usm, kk, d_model)
        || !w_ok(wv_usm, kv_kind, d_model) || !w_ok(wo_usm, ko, d_q)
        || (!attn_only
            && (!w_ok(wg_usm, kg, d_model) || !w_ok(wu_usm, ku, d_model)
                || !w_ok(wd_usm, kd, d_ff)))) {
        return 0;
    }
    const bool resident = (flags & 1) != 0;
    const bool keep = (flags & 2) != 0;
    const size_t N = static_cast<size_t>(n_new);
    const size_t hidden_elems = N * static_cast<size_t>(d_model);
    if (resident && !(s->pf_hidden_ok && s->pf_hidden_elems == hidden_elems)) return 0;
    // A decode chain still queued owns the decode slots; never interleave with it.
    if (s->blk_chain) return 0;
    auto& q = s->q;
    // A MoE layer's experts (`rsl_moe_prefill_usm`) may still be adding into the residual:
    // staging a new one over it must wait for them.
    if (s->mp_inflight && !resident) {
        q.wait();
        s->mp_inflight = false;
    }
    // Slab: hidden | hnorm | q | k | v | attn | o | gate | up | an | fn | if | qn | kn |
    // bq | bk | bv | pan | pfn. `hidden` at offset 0 so a grown slab keeps a resident
    // residual.
    const size_t off_hidden = 0;
    const size_t off_hnorm = off_hidden + hidden_elems;
    const size_t off_q = off_hnorm + hidden_elems;
    const size_t off_k = off_q + N * d_q;
    const size_t off_v = off_k + N * d_kv;
    const size_t off_attn = off_v + N * d_kv;
    const size_t off_o = off_attn + N * d_q;
    const size_t off_gate = off_o + hidden_elems;
    const size_t off_up = off_gate + N * d_ff;
    const size_t off_an = off_up + N * d_ff;
    const size_t off_fn = off_an + d_model;
    const size_t off_if = off_fn + d_model;
    const size_t off_qn = off_if + half;
    const size_t off_kn = off_qn + head_dim;
    const size_t off_bq = off_kn + head_dim;
    const size_t off_bk = off_bq + d_q;
    const size_t off_bv = off_bk + d_kv;
    // W8A8 (flags bits 8..26, one a weight code): one GEMM input quantized at a time —
    // int8 codes (N·K_max bytes, in float slots), per-32 scales and scaled sums.
    const unsigned w8_codes = (static_cast<unsigned>(flags) >> 8) & 0x7FFFFu;
    const bool w8a8 = w8_codes != 0;
    const int k_max_i = d_ff > d_q ? (d_ff > d_model ? d_ff : d_model) : (d_q > d_model ? d_q : d_model);
    const size_t k_max = static_cast<size_t>(k_max_i);
    const size_t off_pan = off_bv + d_kv;
    const size_t off_pfn = off_pan + d_model;
    const size_t off_xq = off_pfn + d_model;
    const size_t off_xd = off_xq + (w8a8 ? (N * k_max + 3) / 4 : 0);
    const size_t off_xs = off_xd + (w8a8 ? N * k_max / 32 : 0);
    const size_t slab_elems = off_xs + (w8a8 ? N * k_max / 32 : 0);
    if (s->pf_slab_cap < slab_elems) {
        float* grown = sycl::malloc_shared<float>(slab_elems, q);
        if (grown == nullptr) return 0;
        if (s->pf_slab != nullptr) {
            q.wait();
            if (resident) std::memcpy(grown, s->pf_slab, hidden_elems * sizeof(float));
            sycl::free(s->pf_slab, q);
        }
        s->pf_slab = grown;
        s->pf_slab_cap = slab_elems;
    }
    float* slab = s->pf_slab;
    float* p_hidden = slab + off_hidden;
    float* p_hnorm = slab + off_hnorm;
    float* p_q = slab + off_q;
    float* p_k = slab + off_k;
    float* p_v = slab + off_v;
    float* p_attn = slab + off_attn;
    float* p_o = slab + off_o;
    float* p_gate = slab + off_gate;
    float* p_up = slab + off_up;
    float* p_an = slab + off_an;
    float* p_fn = slab + off_fn;
    float* p_if = slab + off_if;
    float* p_qn = slab + off_qn;
    float* p_kn = slab + off_kn;
    float* p_bq = slab + off_bq;
    float* p_bk = slab + off_bk;
    float* p_bv = slab + off_bv;
    float* p_pan = slab + off_pan;
    float* p_pfn = slab + off_pfn;
    int8_t* p_xq = reinterpret_cast<int8_t*>(slab + off_xq);
    float* p_xd = slab + off_xd;
    float* p_xs = slab + off_xs;
    // A group of GEMMs over one input: f32 tiled, or (W8A8) the input quantized once
    // and every GEMM of the group reading those codes.
    const auto gemm_in = [&](const float* x, int K) {
        if (w8a8) rsl_quant_act_q8_nowait(q, x, p_xq, p_xd, p_xs, n_new, K);
    };
    // A format whose bit is clear (or with no int8 form) reads the f32 input, which
    // quantizing leaves as it was.
    const auto w8_on = [&](int kind) { return ((w8_codes >> kind) & 1u) != 0; };
    const auto gemm = [&](int kind, const void* w, const float* x, float* out, int M, int K,
                          bool accum) {
        if (!(w8_on(kind)
              && rsl_block_gemm_w8a8_nowait(q, kind, w, p_xq, p_xd, p_xs, out, M, K, n_new,
                                            accum)))
            rsl_block_gemm_nowait(q, kind, w, x, out, M, K, n_new, accum);
    };
    // Every call syncs before returning, so nothing queued still reads the slab here.
    const auto stage = [](float* dst, const float* src, size_t n) {
        if (src != nullptr) std::memcpy(dst, src, n * sizeof(float));
    };
    if (!resident) stage(p_hidden, hidden, hidden_elems);
    stage(p_an, attn_norm, d_model);
    stage(p_fn, ffn_norm, d_model);
    stage(p_if, inv_freq, half);
    stage(p_qn, q_norm, head_dim);
    stage(p_kn, k_norm, head_dim);
    stage(p_bq, b_q, d_q);
    stage(p_bk, b_k, d_kv);
    stage(p_bv, b_v, d_kv);
    stage(p_pan, pan_h, d_model);
    stage(p_pfn, pfn_h, d_model);
    // From here the residual in the slab is being rewritten: not resident until done.
    s->pf_hidden_ok = false;
    s->pf_ffn_in_ok = false;
    const int n = n_new;
    rsl_rmsnorm_rows_f32_nowait(q, p_hidden, nullptr, p_an, p_hnorm, n, d_model, rms_eps);
    gemm_in(p_hnorm, d_model);
    gemm(kq, wq_usm, p_hnorm, p_q, d_q, d_model, false);
    gemm(kk, wk_usm, p_hnorm, p_k, d_kv, d_model, false);
    gemm(kv_kind, wv_usm, p_hnorm, p_v, d_kv, d_model, false);
    rsl_qkv_post_f32_nowait(q, p_q, p_k, p_v, b_q != nullptr ? p_bq : nullptr,
                            b_k != nullptr ? p_bk : nullptr, b_v != nullptr ? p_bv : nullptr,
                            q_norm != nullptr ? p_qn : nullptr,
                            k_norm != nullptr ? p_kn : nullptr, p_if, k_mirror, v_mirror,
                            n_heads, n_kv_heads, head_dim, kv_len_base, max_ctx, rms_eps, n,
                            (flags & 16) != 0);
    rsl_fa_prefill_f16kv_nowait(q, p_q, k_mirror, v_mirror, p_attn, n_heads, n_kv_heads,
                                head_dim, max_ctx, kv_len_base, n, window, softcap);
    gemm_in(p_attn, d_q);
    gemm(ko, wo_usm, p_attn, p_o, d_model, d_q, false);
    // Sandwich norm (Gemma 2 / 3, GLM-4): the attention output normed before its add.
    if (pan_h != nullptr)
        rsl_rmsnorm_rows_f32_nowait(q, p_o, nullptr, p_pan, p_o, n, d_model, rms_eps);
    // hidden += o; hnorm = the FFN input
    rsl_rmsnorm_rows_f32_nowait(q, p_hidden, p_o, p_fn, p_hnorm, n, d_model, rms_eps);
    if (!attn_only) {
        gemm_in(p_hnorm, d_model);
        gemm(kg, wg_usm, p_hnorm, p_gate, d_ff, d_model, false);
        gemm(ku, wu_usm, p_hnorm, p_up, d_ff, d_model, false);
        rsl_silu_mul_f32_nowait(q, p_gate, p_up, p_gate, n * d_ff, gelu);
        gemm_in(p_gate, d_ff);
        if (pfn_h != nullptr) {
            // Sandwich norm: the FFN output normed, then added (o is free by now).
            gemm(kd, wd_usm, p_gate, p_o, d_model, d_ff, false);
            rsl_rmsnorm_rows_f32_nowait(q, p_o, nullptr, p_pfn, p_o, n, d_model, rms_eps);
            rsl_add_f32_nowait(q, p_hidden, p_o, n * d_model);
        } else {
            // hidden += W_down·act, added as each tile is stored
            gemm(kd, wd_usm, p_gate, p_hidden, d_model, d_ff, true);
        }
    }
    const bool host_f16 = (flags & 4) != 0;
    if (host_f16 && !no_host_kv) {
        // f16 host caches: this chunk's mirror rows, a head's [kv_len_base, +n) run each
        // (queued behind the qkv post that wrote them; the wait below covers them).
        const size_t run = static_cast<size_t>(n) * head_dim;
        for (int h = 0; h < n_kv_heads; ++h) {
            const size_t off = (static_cast<size_t>(h) * max_ctx + kv_len_base) * head_dim;
            q.memcpy(reinterpret_cast<uint16_t*>(k_cache) + off, k_mirror + off,
                     run * sizeof(uint16_t));
            q.memcpy(reinterpret_cast<uint16_t*>(v_cache) + off, v_mirror + off,
                     run * sizeof(uint16_t));
        }
    }
    q.wait();
    s->mp_inflight = false;
    s->pf_hidden_ok = true;
    s->pf_hidden_elems = hidden_elems;
    s->pf_ffn_in_ok = attn_only;
    // This chunk's K / V rows into the head-major host caches.
    const size_t row_bytes = static_cast<size_t>(head_dim) * sizeof(float);
    for (int t = 0; t < n && !host_f16 && !no_host_kv; ++t) {
        for (int h = 0; h < n_kv_heads; ++h) {
            const size_t dst = (static_cast<size_t>(h) * max_ctx + kv_len_base + t) * head_dim;
            const size_t src = static_cast<size_t>(t) * d_kv + static_cast<size_t>(h) * head_dim;
            std::memcpy(k_cache + dst, p_k + src, row_bytes);
            std::memcpy(v_cache + dst, p_v + src, row_bytes);
        }
    }
    if (!keep) std::memcpy(hidden, p_hidden, hidden_elems * sizeof(float));
    return 1;
})

// Read back the residual the last prefill block KEPT in its slab (`flags` bit 1 of
// `rsl_prefill_block_usm`) into `hidden` (`n_elems` = n_new · d_model floats). Returns 1,
// or 0 when no block left a residual of that size.
int rsl_prefill_block_fetch_hidden(rsl_stream* s, float* hidden, long long n_elems)
    RSL_FFI_BODY_RET("rsl_prefill_block_fetch_hidden", 0, {
    if (s == nullptr || hidden == nullptr || n_elems <= 0) return 0;
    s->q.wait();
    s->mp_inflight = false;
    if (!s->pf_hidden_ok || s->pf_slab == nullptr
        || s->pf_hidden_elems != static_cast<size_t>(n_elems)) {
        return 0;
    }
    std::memcpy(hidden, s->pf_slab, s->pf_hidden_elems * sizeof(float));
    return 1;
})

// Copy the FFN input an ATTENTION-ONLY prefill block (`flags` bit 3) left in its slab —
// the post-attention norm of the chunk, n_new · d_model floats — into `out` (host), for
// the router. Returns 1, or 0 when no attention-only block left one of that size.
int rsl_prefill_block_fetch_ffn_in(rsl_stream* s, float* out, long long n_elems)
    RSL_FFI_BODY_RET("rsl_prefill_block_fetch_ffn_in", 0, {
    if (s == nullptr || out == nullptr || n_elems <= 0) return 0;
    s->q.wait();
    s->mp_inflight = false;
    if (!s->pf_ffn_in_ok || !s->pf_hidden_ok || s->pf_slab == nullptr
        || s->pf_hidden_elems != static_cast<size_t>(n_elems)) {
        return 0;
    }
    std::memcpy(out, s->pf_slab + s->pf_hidden_elems, s->pf_hidden_elems * sizeof(float));
    return 1;
})

// The routed + shared MoE FFN of a prefill chunk, queued after an ATTENTION-ONLY prefill
// block (`rsl_prefill_block_usm` flags bit 3) on the residual it KEPT in its slab — the
// prefill twin of `rsl_moe_ffn_usm`, of CUDA's `moe_ffn_prefill`. The host routed the
// chunk (`rsl_prefill_block_fetch_ffn_in`) and sorted its n·k (token, pick) rows by expert:
// sorted row i is token perm[i]; group g is rows [g_start[g], + g_cnt[g]) of expert g's
// weights wg[g] / wu[g] / wd[g]; combine[t·k + j] is pick j of token t's sorted row, wts its
// routing weight. On the queue, with no wait: the rows gathered, quantized ONCE (W8A8), each
// group's gate and up GEMMs, ONE silu·up, the product quantized ONCE, each group's down
// GEMM, the shared expert (sg / su / sd, width d_ff_sh, gated per token by sscale or 1) over
// the whole chunk, and ONE combine adding Σ wts · down (+ shared) into the residual, which
// stays in the slab (`rsl_prefill_block_fetch_hidden` or the next block, flags bit 0).
// `flags` bits 8..26 as the block's (W8A8 per weight code). Returns 1, or 0 with nothing
// queued on a shape / format / alignment it does not take.
int rsl_moe_prefill_usm(rsl_stream* s, int n_tok, int d_model, int top_k,
                        const int* perm, const int* combine, const float* wts,
                        int n_groups, const int* g_start, const int* g_cnt,
                        const void* const* wg, const void* const* wu, int kgu,
                        const void* const* wd, int kd, int d_ff,
                        const void* sg, const void* su, int ksgu, const void* sd, int ksd,
                        int d_ff_sh, const float* sscale, int flags)
    RSL_FFI_BODY_RET("rsl_moe_prefill_usm", 0, {
    if (s == nullptr || n_tok <= 0 || d_model <= 0 || top_k <= 0 || d_ff <= 0
        || n_groups <= 0 || perm == nullptr || combine == nullptr || wts == nullptr
        || g_start == nullptr || g_cnt == nullptr || wg == nullptr || wu == nullptr
        || wd == nullptr) {
        return 0;
    }
    const bool shared = sg != nullptr;
    if (shared && (su == nullptr || sd == nullptr || d_ff_sh <= 0)) return 0;
    const size_t N = static_cast<size_t>(n_tok);
    const size_t nk = N * static_cast<size_t>(top_k);
    const size_t hidden_elems = N * static_cast<size_t>(d_model);
    if (!s->pf_ffn_in_ok || !s->pf_hidden_ok || s->pf_slab == nullptr
        || s->pf_hidden_elems != hidden_elems || s->blk_chain) {
        return 0;
    }
    const auto deq_ok = [](int k) {
        bool ok = false;
        rsl_block_kind_deq(k, [&](auto) { ok = true; });
        return ok;
    };
    if (!deq_ok(kgu) || !deq_ok(kd) || !rsl_block_k_ok(kgu, d_model) || !rsl_block_k_ok(kd, d_ff))
        return 0;
    if (shared
        && (!deq_ok(ksgu) || !deq_ok(ksd) || !rsl_block_k_ok(ksgu, d_model)
            || !rsl_block_k_ok(ksd, d_ff_sh) || !rsl_block_w_al_ok(sg, ksgu)
            || !rsl_block_w_al_ok(su, ksgu) || !rsl_block_w_al_ok(sd, ksd))) {
        return 0;
    }
    size_t rows = 0;
    for (int g = 0; g < n_groups; ++g) {
        if (g_cnt[g] <= 0 || static_cast<size_t>(g_start[g]) != rows
            || wg[g] == nullptr || wu[g] == nullptr || wd[g] == nullptr
            || !rsl_block_w_al_ok(wg[g], kgu) || !rsl_block_w_al_ok(wu[g], kgu)
            || !rsl_block_w_al_ok(wd[g], kd)) {
            return 0;
        }
        rows += static_cast<size_t>(g_cnt[g]);
    }
    if (rows != nk) return 0;
    auto& q = s->q;
    if (s->mp_inflight) {
        // The previous call's kernels read the index tables written below.
        q.wait();
        s->mp_inflight = false;
    }
    const unsigned w8_codes = (static_cast<unsigned>(flags) >> 8) & 0x7FFFFu;
    const auto w8_on = [&](int kind) {
        return ((w8_codes >> kind) & 1u) != 0 && rsl_block_kind_w8(kind, [](auto, auto) {});
    };
    const bool w8_gu = w8_on(kgu), w8_d = w8_on(kd);
    const bool w8_sgu = shared && w8_on(ksgu), w8_sd = shared && w8_on(ksd);
    const bool w8a8 = w8_gu || w8_d || w8_sgu || w8_sd;
    // Scratch (shared USM, floats): perm | combine (ints) | wts | sscale | xg | gate | up |
    // down | sh_gate | sh_up | sh_out | xq | xd | xs.
    const size_t dm = static_cast<size_t>(d_model), df = static_cast<size_t>(d_ff);
    const size_t dsh = shared ? static_cast<size_t>(d_ff_sh) : 0;
    size_t qk = nk * (dm > df ? dm : df);
    if (shared) {
        const size_t qs = N * (dm > dsh ? dm : dsh);
        if (qs > qk) qk = qs;
    }
    // Each region starts on a 64-byte boundary.
    const auto al = [](size_t v) { return (v + 15) & ~static_cast<size_t>(15); };
    const size_t off_perm = 0;
    const size_t off_comb = al(off_perm + nk);
    const size_t off_wts = al(off_comb + nk);
    const size_t off_ss = al(off_wts + nk);
    const size_t off_xg = al(off_ss + N);
    const size_t off_gate = al(off_xg + nk * dm);
    const size_t off_up = al(off_gate + nk * df);
    const size_t off_down = al(off_up + nk * df);
    const size_t off_sg = al(off_down + nk * dm);
    const size_t off_su = al(off_sg + N * dsh);
    const size_t off_so = al(off_su + N * dsh);
    const size_t off_xq = al(off_so + (shared ? N * dm : 0));
    const size_t off_xd = al(off_xq + (w8a8 ? (qk + 3) / 4 : 0));
    const size_t off_xs = al(off_xd + (w8a8 ? qk / 32 : 0));
    const size_t need = off_xs + (w8a8 ? qk / 32 : 0);
    if (s->mp_cap < need) {
        float* grown = sycl::malloc_shared<float>(need, q);
        if (grown == nullptr) return 0;
        if (s->mp_slab != nullptr) sycl::free(s->mp_slab, q);  // nothing in flight (above)
        s->mp_slab = grown;
        s->mp_cap = need;
    }
    float* m = s->mp_slab;
    int* p_perm = reinterpret_cast<int*>(m + off_perm);
    int* p_comb = reinterpret_cast<int*>(m + off_comb);
    float* p_wts = m + off_wts;
    float* p_ss = m + off_ss;
    float* p_xg = m + off_xg;
    float* p_gate = m + off_gate;
    float* p_up = m + off_up;
    float* p_down = m + off_down;
    float* p_sg = m + off_sg;
    float* p_su = m + off_su;
    float* p_so = m + off_so;
    int8_t* p_xq = reinterpret_cast<int8_t*>(m + off_xq);
    float* p_xd = m + off_xd;
    float* p_xs = m + off_xs;
    std::memcpy(p_perm, perm, nk * sizeof(int));
    std::memcpy(p_comb, combine, nk * sizeof(int));
    std::memcpy(p_wts, wts, nk * sizeof(float));
    const bool gated = shared && sscale != nullptr;
    if (gated) std::memcpy(p_ss, sscale, N * sizeof(float));
    float* p_hidden = s->pf_slab;
    const float* p_hn = s->pf_slab + hidden_elems;
    // One GEMM over rows [r0, r0 + cnt) of an input quantized once (`w8`) or f32.
    const auto gemm = [&](bool w8, int kind, const void* w, const float* x, float* out, int M,
                          int K, size_t r0, int cnt) {
        const size_t xo = r0 * static_cast<size_t>(K);
        if (!(w8
              && rsl_block_gemm_w8a8_nowait(q, kind, w, p_xq + xo, p_xd + xo / 32,
                                            p_xs + xo / 32, out + r0 * M, M, K, cnt)))
            rsl_block_gemm_nowait(q, kind, w, x + xo, out + r0 * M, M, K, cnt);
    };
    const int nki = static_cast<int>(nk);
    rsl_moe_gather_rows_nowait(q, p_hn, p_perm, p_xg, nki, d_model);
    if (w8_gu) rsl_quant_act_q8_nowait(q, p_xg, p_xq, p_xd, p_xs, nki, d_model);
    for (int g = 0; g < n_groups; ++g) {
        const size_t r0 = static_cast<size_t>(g_start[g]);
        gemm(w8_gu, kgu, wg[g], p_xg, p_gate, d_ff, d_model, r0, g_cnt[g]);
        gemm(w8_gu, kgu, wu[g], p_xg, p_up, d_ff, d_model, r0, g_cnt[g]);
    }
    rsl_silu_mul_f32_nowait(q, p_gate, p_up, p_gate, nk * df);
    if (w8_d) rsl_quant_act_q8_nowait(q, p_gate, p_xq, p_xd, p_xs, nki, d_ff);
    for (int g = 0; g < n_groups; ++g)
        gemm(w8_d, kd, wd[g], p_gate, p_down, d_model, d_ff, static_cast<size_t>(g_start[g]),
             g_cnt[g]);
    if (shared) {
        if (w8_sgu) rsl_quant_act_q8_nowait(q, p_hn, p_xq, p_xd, p_xs, n_tok, d_model);
        gemm(w8_sgu, ksgu, sg, p_hn, p_sg, d_ff_sh, d_model, 0, n_tok);
        gemm(w8_sgu, ksgu, su, p_hn, p_su, d_ff_sh, d_model, 0, n_tok);
        rsl_silu_mul_f32_nowait(q, p_sg, p_su, p_sg, N * dsh);
        if (w8_sd) rsl_quant_act_q8_nowait(q, p_sg, p_xq, p_xd, p_xs, n_tok, d_ff_sh);
        gemm(w8_sd, ksd, sd, p_sg, p_so, d_model, d_ff_sh, 0, n_tok);
    }
    rsl_moe_combine_nowait(q, p_hidden, p_down, p_comb, p_wts, shared ? p_so : nullptr,
                           gated ? p_ss : nullptr, n_tok, top_k, d_model);
    s->pf_ffn_in_ok = false;
    s->mp_inflight = true;
    return 1;
})

// One prefill-block GEMM for a weight code, as the block runs it — for the parity /
// perf probes: out[n·M + m] = Σ_k W[m, k]·x[n·K + k] on the tiled f32 GEMM (w8a8 = 0),
// or x quantized per 32 and the int8 GEMM (w8a8 = 1). `iters` runs back to back, then
// one wait. Returns 1, or 0 for a code / shape / layout the block would decline (or
// w8a8 for a code with no int8 form).
int rsl_block_gemm_probe_usm(rsl_stream* s, int kind, const void* w_usm, const float* x_usm,
                             float* out_usm, int M, int K, int N, int w8a8, int iters)
    RSL_FFI_BODY_RET("rsl_block_gemm_probe_usm", 0, {
    if (s == nullptr || w_usm == nullptr || x_usm == nullptr || out_usm == nullptr || M <= 0
        || N <= 0 || iters <= 0 || !rsl_block_k_ok(kind, K) || !rsl_block_w_al_ok(w_usm, kind)) {
        return 0;
    }
    auto& q = s->q;
    if (w8a8 == 0) {
        for (int i = 0; i < iters; ++i)
            rsl_block_gemm_nowait(q, kind, w_usm, x_usm, out_usm, M, K, N);
        q.wait();
        return 1;
    }
    if (!rsl_block_kind_w8(kind, [](auto, auto) {})) return 0;
    const size_t nk = static_cast<size_t>(N) * static_cast<size_t>(K);
    int8_t* xq = sycl::malloc_device<int8_t>(nk, q);
    float* xd = sycl::malloc_device<float>(nk / 32, q);
    float* xs = sycl::malloc_device<float>(nk / 32, q);
    int ok = (xq != nullptr && xd != nullptr && xs != nullptr) ? 1 : 0;
    if (ok) {
        for (int i = 0; i < iters; ++i) {
            rsl_quant_act_q8_nowait(q, x_usm, xq, xd, xs, N, K);
            rsl_block_gemm_w8a8_nowait(q, kind, w_usm, xq, xd, xs, out_usm, M, K, N);
        }
        q.wait();
    }
    if (xq != nullptr) sycl::free(xq, q);
    if (xd != nullptr) sycl::free(xd, q);
    if (xs != nullptr) sycl::free(xs, q);
    return ok;
})

// One batched GEMM of the host dispatch (the `*_batched_usm` callers: every per-layer
// forward's prefill projections, a pipeline stage's) on the prefill block's int8 GEMM: x
// quantized per 32 into the stream's scratch (`bg_*`), then `rsl_block_gemm_w8a8_nowait`;
// waits. The f32 batched entries run the block's tiled GEMM already — this is the W8A8 half
// of its ladder, which the host path never took. Returns 1, or 0 for a code / shape /
// alignment the block would decline or a format with no int8 form (the caller runs f32).
int rsl_batched_gemm_w8a8_usm(rsl_stream* s, int kind, const void* w_usm, const float* x_usm,
                              float* out_usm, int M, int K, int N)
    RSL_FFI_BODY_RET("rsl_batched_gemm_w8a8_usm", 0, {
    if (s == nullptr || w_usm == nullptr || x_usm == nullptr || out_usm == nullptr || M <= 0
        || N <= 0 || !rsl_block_k_ok(kind, K) || !rsl_block_w_al_ok(w_usm, kind)
        || !rsl_block_kind_w8(kind, [](auto, auto) {})) {
        return 0;
    }
    auto& q = s->q;
    const size_t nk = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (nk > s->bg_cap) {
        q.wait();  // nothing queued may still read the old scratch
        if (s->bg_xq != nullptr) sycl::free(s->bg_xq, q);
        if (s->bg_xd != nullptr) sycl::free(s->bg_xd, q);
        if (s->bg_xs != nullptr) sycl::free(s->bg_xs, q);
        s->bg_xq = sycl::malloc_device<int8_t>(nk, q);
        s->bg_xd = sycl::malloc_device<float>(nk / 32, q);
        s->bg_xs = sycl::malloc_device<float>(nk / 32, q);
        if (s->bg_xq == nullptr || s->bg_xd == nullptr || s->bg_xs == nullptr) {
            if (s->bg_xq != nullptr) sycl::free(s->bg_xq, q);
            if (s->bg_xd != nullptr) sycl::free(s->bg_xd, q);
            if (s->bg_xs != nullptr) sycl::free(s->bg_xs, q);
            s->bg_xq = nullptr;
            s->bg_xd = s->bg_xs = nullptr;
            s->bg_cap = 0;
            return 0;
        }
        s->bg_cap = nk;
    }
    rsl_quant_act_q8_nowait(q, x_usm, s->bg_xq, s->bg_xd, s->bg_xs, N, K);
    rsl_block_gemm_w8a8_nowait(q, kind, w_usm, s->bg_xq, s->bg_xd, s->bg_xs, out_usm, M, K, N);
    q.wait();
    return 1;
})

}  // extern "C" — Feature 1a device-resident decode block

// ============================================================================
// The hybrid (Gated DeltaNet + gated attention: qwen35) device-resident forward
// (rustllama-models llama_arch/hybrid_sycl.rs, the layer sequence shared with the CUDA
// forward in llama_arch/hybrid_ops.rs). The kernels are the SYCL twins of rsl_cuda.cu's
// hyb_* kernels — the host hybrid forward the reference for each — and every entry point
// below only SUBMITS on the stream's in-order queue: the Rust side queues a whole forward
// and syncs once (rsl_hyb_wait). Each returns 0 = queued, -1 = declined (nothing queued: a
// shape or format these kernels do not take); a SYCL exception is latched for
// rsl_consume_error_count (and returns -2).
// ============================================================================

extern "C++" {

// Causal depthwise conv over `n` rows of `C` channels + SiLU, carrying the K-1 input rows
// before the chunk in `state` ([K-1][C], oldest first). A work-item a channel and a run of
// 32 rows; the first run's work-items alone read the old state (32 >= K-1) and leave the
// chunk's last K-1 input rows there.
template <int K>
static void rsl_hyb_conv_silu_submit(sycl::queue& q, const float* x, const float* w,
                                     float* state, float* out, int n, int C) {
    constexpr int RUN = 32;
    const int runs = (n + RUN - 1) / RUN;
    const std::size_t gc = static_cast<std::size_t>((C + 127) / 128) * 128;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(runs), gc),
                                     sycl::range<2>(1, 128)),
                   [=](sycl::nd_item<2> it) {
        const int c = static_cast<int>(it.get_global_id(1));
        if (c >= C) return;
        const int t0 = static_cast<int>(it.get_group(0)) * RUN;
        const int t1 = t0 + RUN < n ? t0 + RUN : n;
        float win[K - 1], wk[K];
#pragma unroll
        for (int k = 0; k < K - 1; ++k) {
            const int tt = t0 - (K - 1) + k;
            win[k] = tt >= 0 ? x[static_cast<std::size_t>(tt) * C + c]
                             : state[static_cast<std::size_t>(K - 1 + tt) * C + c];
        }
#pragma unroll
        for (int k = 0; k < K; ++k) wk[k] = w[static_cast<std::size_t>(c) * K + k];
        for (int t = t0; t < t1; ++t) {
            const float xt = x[static_cast<std::size_t>(t) * C + c];
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < K - 1; ++k) acc += wk[k] * win[k];
            acc += wk[K - 1] * xt;
            out[static_cast<std::size_t>(t) * C + c] = acc / (1.0f + sycl::exp(-acc));
#pragma unroll
            for (int k = 0; k + 1 < K - 1; ++k) win[k] = win[k + 1];
            win[K - 2] = xt;
        }
        if (t0 == 0) {
            if (t1 == n) {
#pragma unroll
                for (int k = 0; k < K - 1; ++k) state[static_cast<std::size_t>(k) * C + c] = win[k];
            } else {
#pragma unroll
                for (int k = 0; k < K - 1; ++k)
                    state[static_cast<std::size_t>(k) * C + c] =
                        x[static_cast<std::size_t>(n - (K - 1) + k) * C + c];
            }
        }
    });
}

// The gated delta rule a row at a time (decode, and chunks too short for the chunked
// form). A work-group a (v head h, 16 state columns), 8 sub-groups of 16: sub-group s
// holds state rows [s QK/8, (s+1) QK/8) of the 16 columns in registers for the whole
// launch, so the state ([QK][VD] a head) is read and written once however many rows.
// Per row, as the host's Ssm arm: q, k = the conv'd rows of key head h % n_qk, l2-normed
// (eps 1e-6), q times 1/sqrt(QK); g = exp(ssm_a[h] softplus(alpha + dt_bias[h])); b =
// sigmoid(beta); S *= g, vt = (v - S^T k) b; S += k vt^T, o = S^T q — the two column
// sums over the sub-groups' partials in SLM.
template <int QK>
static void rsl_hyb_delta_rows_submit(sycl::queue& q, const float* qkv, const float* alpha,
                                      const float* beta, const float* ssm_a,
                                      const float* dt_bias, float* S, float* o, int n,
                                      int n_v, int n_qk, int C, int VD) {
    constexpr int NT = 128, NSG = NT / 16, RPS = QK / NSG;
    const int ncb = VD / 16;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> QS(sycl::range<1>(QK), h);
        sycl::local_accessor<float, 1> KS(sycl::range<1>(QK), h);
        sycl::local_accessor<float, 1> PA(sycl::range<1>(NT), h);
        sycl::local_accessor<float, 1> PB(sycl::range<1>(NT), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(n_v),
                                             static_cast<std::size_t>(ncb) * NT),
                              sycl::range<2>(1, NT)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            auto grp = it.get_group();
            const int hv = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(1));
            const int sgi = tid / 16, lane = tid % 16;
            const int j = static_cast<int>(it.get_group(1)) * 16 + lane;
            const int kh = hv % n_qk;
            const int qb = n_qk * QK;
            const int r0 = sgi * RPS;
            float s[RPS];
            float* Sh = S + static_cast<std::size_t>(hv) * QK * VD + j;
#pragma unroll
            for (int i = 0; i < RPS; ++i) s[i] = Sh[static_cast<std::size_t>(r0 + i) * VD];
            const float a_h = ssm_a[hv], dt = dt_bias[hv];
            const float q_scale = 1.0f / sycl::sqrt(static_cast<float>(QK));
            for (int t = 0; t < n; ++t) {
                const float* row = qkv + static_cast<std::size_t>(t) * C;
                float qv = 0.0f, kv = 0.0f;
                if (tid < QK) {
                    qv = row[kh * QK + tid];
                    kv = row[qb + kh * QK + tid];
                }
                const float sq = sycl::reduce_over_group(grp, qv * qv, sycl::plus<float>());
                const float sk = sycl::reduce_over_group(grp, kv * kv, sycl::plus<float>());
                const float qi = 1.0f / sycl::sqrt(sq + 1e-6f);
                const float ki = 1.0f / sycl::sqrt(sk + 1e-6f);
                if (tid < QK) {
                    QS[tid] = qv * qi * q_scale;
                    KS[tid] = kv * ki;
                }
                sycl::group_barrier(grp);
                const float av = alpha[static_cast<std::size_t>(t) * n_v + hv] + dt;
                const float sp = av > 20.0f ? av
                                            : (av < -20.0f ? sycl::exp(av)
                                                           : sycl::log(1.0f + sycl::exp(av)));
                const float g = sycl::exp(a_h * sp);
                const float bv = beta[static_cast<std::size_t>(t) * n_v + hv];
                const float b = bv >= 0.0f ? 1.0f / (1.0f + sycl::exp(-bv))
                                           : sycl::exp(bv) / (1.0f + sycl::exp(bv));
                const float vj = row[2 * qb + hv * VD + j];
                float a = 0.0f;
#pragma unroll
                for (int i = 0; i < RPS; ++i) {
                    s[i] *= g;
                    a += s[i] * KS[r0 + i];
                }
                PA[tid] = a;
                sycl::group_barrier(grp);
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < NSG; ++w) tot += PA[w * 16 + lane];
                const float vt = (vj - tot) * b;
                float oo = 0.0f;
#pragma unroll
                for (int i = 0; i < RPS; ++i) {
                    s[i] += KS[r0 + i] * vt;
                    oo += QS[r0 + i] * s[i];
                }
                PB[tid] = oo;
                sycl::group_barrier(grp);
                if (sgi == 0) {
                    float ot = 0.0f;
#pragma unroll
                    for (int w = 0; w < NSG; ++w) ot += PB[w * 16 + lane];
                    o[static_cast<std::size_t>(t) * n_v * VD + static_cast<std::size_t>(hv) * VD + j] = ot;
                }
                // The next row's q / k and partials overwrite what this row read.
                sycl::group_barrier(grp);
            }
#pragma unroll
            for (int i = 0; i < RPS; ++i) Sh[static_cast<std::size_t>(r0 + i) * VD] = s[i];
        });
    });
}

// o[r] = rmsnorm(o[r]) * w * silu(z[r]) over `rows` rows of `width`: a sub-group a row.
static void rsl_hyb_gated_rmsnorm_submit(sycl::queue& q, float* o, const float* z,
                                         const float* w, int rows, int width, float eps) {
    const std::size_t gs = (static_cast<std::size_t>(rows) * 16 + 127) / 128 * 128;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(gs), sycl::range<1>(128)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group();
        const long r = static_cast<long>(it.get_global_id(0) / 16);
        const int lane = static_cast<int>(sg.get_local_id()[0]);
        // A row's 16 work-items are one sub-group: they leave together.
        if (r >= rows) return;
        float* x = o + static_cast<std::size_t>(r) * width;
        const float* gz = z + static_cast<std::size_t>(r) * width;
        float ss = 0.0f;
        for (int i = lane; i < width; i += 16) ss += x[i] * x[i];
        ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(width) + eps);
        for (int i = lane; i < width; i += 16) {
            const float gv = gz[i];
            x[i] = x[i] * inv * w[i] * (gv / (1.0f + sycl::exp(-gv)));
        }
    });
}

// The gated attention's q / k / v after their projections, `n` rows at positions pos0..:
// each q head's half of `qg` ([n][nh][2 hd]: q | gate) and each k head RMSNormed (qn / kn,
// either null = none) and turned by the PARTIAL RoPE (pairs (i, i + rd/2) for i < rd/2 at
// angle pos inv[i]; dims past rd pass through); q into `q` ([n][nh][hd]); k and v into the
// f16 mirrors (head-major, `cap` positions a head) and, as f32, into `kst` / `vst` for the
// host K/V cache (row r of head j at r sst + j shs). A work-group a (row, head slot), hd
// work-items: slots below nh are q heads, the rest k / v heads.
static void rsl_hyb_attn_post_submit(sycl::queue& q, const float* qg, const float* k,
                                     const float* v, const float* qn, const float* kn,
                                     const float* inv, float* qo, uint16_t* km, uint16_t* vm,
                                     float* kst, float* vst, long sst, long shs, int n, int nh,
                                     int nkv, int hd, int rd, int cap, int pos0, float eps) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(static_cast<std::size_t>(hd)), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(n),
                                             static_cast<std::size_t>(nh + nkv) * hd),
                              sycl::range<2>(1, static_cast<std::size_t>(hd))),
            [=](sycl::nd_item<2> it) {
            auto grp = it.get_group();
            const int r = static_cast<int>(it.get_group(0));
            const int slot = static_cast<int>(it.get_group(1));
            const int t = static_cast<int>(it.get_local_id(1));
            const int pos = pos0 + r;
            const bool isq = slot < nh;
            const int jh = isq ? slot : slot - nh;
            const float* src = isq ? qg + (static_cast<std::size_t>(r) * nh + jh) * 2 * hd
                                   : k + (static_cast<std::size_t>(r) * nkv + jh) * hd;
            const float* nw = isq ? qn : kn;
            float x = src[t];
            if (nw != nullptr) {
                const float tot = sycl::reduce_over_group(grp, x * x, sycl::plus<float>());
                x = x * (1.0f / sycl::sqrt(tot / static_cast<float>(hd) + eps)) * nw[t];
            }
            sh[t] = x;
            sycl::group_barrier(grp);
            const int half = rd >> 1;
            float y = x;
            if (t < rd) {
                const int i = t < half ? t : t - half;
                const float ang = static_cast<float>(pos) * inv[i];
                const float sn = sycl::sin(ang), cs = sycl::cos(ang);
                y = t < half ? sh[t] * cs - sh[t + half] * sn : sh[t - half] * sn + sh[t] * cs;
            }
            if (isq) {
                qo[(static_cast<std::size_t>(r) * nh + jh) * hd + t] = y;
            } else {
                const std::size_t mo = (static_cast<std::size_t>(jh) * cap + pos) * hd + t;
                const float vv = v[(static_cast<std::size_t>(r) * nkv + jh) * hd + t];
                const std::size_t so = static_cast<std::size_t>(r) * sst +
                                       static_cast<std::size_t>(jh) * shs + t;
                km[mo] = f32_to_bits(y);
                vm[mo] = f32_to_bits(vv);
                kst[so] = y;
                vst[so] = vv;
            }
        });
    });
}

// a[r][h][i] *= sigmoid(qg[r][h][hd + i]): the gated attention's output gate.
static void rsl_hyb_attn_gate_submit(sycl::queue& q, float* a, const float* qg, long total,
                                     int hd) {
    const std::size_t gs = static_cast<std::size_t>((total + 255) / 256) * 256;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(gs), sycl::range<1>(256)),
                   [=](sycl::nd_item<1> it) {
        const long e = static_cast<long>(it.get_global_id(0));
        if (e >= total) return;
        const long rh = e / hd;
        const int i = static_cast<int>(e - rh * hd);
        const float g = qg[rh * 2 * hd + hd + i];
        const float sg = g >= 0.0f ? 1.0f / (1.0f + sycl::exp(-g))
                                   : sycl::exp(g) / (1.0f + sycl::exp(g));
        a[e] *= sg;
    });
}

// The int8 activation scratch of one `rsl_hyb_mm_usm` input (N rows of K): codes, then the
// per-32 scales and sums, each 64-byte aligned.
static long long rsl_hyb_qscr_need(int K, int N) {
    const long long nk = static_cast<long long>(K) * N;
    const auto al = [](long long b) { return (b + 63) / 64 * 64; };
    return al(nk) + 2 * al(nk / 32 * 4);
}
struct RslHybQ {
    int8_t* xq;
    float* xd;
    float* xs;
};
static RslHybQ rsl_hyb_qscr(void* base, int K, int N) {
    const long long nk = static_cast<long long>(K) * N;
    const auto al = [](long long b) { return (b + 63) / 64 * 64; };
    auto* p = static_cast<uint8_t*>(base);
    RslHybQ r;
    r.xq = reinterpret_cast<int8_t*>(p);
    r.xd = reinterpret_cast<float*>(p + al(nk));
    r.xs = reinterpret_cast<float*>(p + al(nk) + al(nk / 32 * 4));
    return r;
}

// `N` rows of `x` (`[N][K]`) through each matrix of the group. One row: the MMVQ matvecs
// (three of one format as one stacked launch). More: the prefill block's GEMMs — the int8
// one for a format whose bit is in `w8a8` (the input quantized ONCE for the group into
// `qscr`), the f32 tiled one otherwise. False = declined before anything was queued.
static bool rsl_hyb_mm_q(sycl::queue& q, const RslHybMat* m, int nm, const float* x, int K,
                         int N, bool accum, unsigned w8a8, void* qscr, long long qbytes) {
    if (nm <= 0 || K <= 0 || N <= 0 || x == nullptr) return false;
    for (int i = 0; i < nm; ++i)
        if (m[i].w == nullptr || m[i].y == nullptr || m[i].M <= 0 || m[i].kind < 0 ||
            m[i].kind > 31)
            return false;
    if (N == 1) {
        bool ok = true;
        if (nm == 3 && !accum && m[0].kind == m[1].kind && m[1].kind == m[2].kind) {
            bool run3 = false;
            const bool known = rsl_block_kind_mmvq(m[0].kind, [&](auto t) {
                run3 = rsl_mmvq_run3<typename decltype(t)::type>(
                    q, m[0].w, m[1].w, m[2].w, x, m[0].y, m[1].y, m[2].y, m[0].M, m[1].M,
                    m[2].M, K);
            });
            if (!known) return false;
            if (run3) return true;
        }
        for (int i = 0; i < nm && ok; ++i)
            ok = rsl_block_matvec_nowait(q, m[i].kind, m[i].w, x, m[i].y, m[i].M, K, nullptr,
                                         nullptr, accum);
        return ok;
    }
    bool want_q = false;
    for (int i = 0; i < nm; ++i) want_q = want_q || ((w8a8 >> m[i].kind) & 1u) != 0;
    want_q = want_q && (K % 32) == 0 && qscr != nullptr && qbytes >= rsl_hyb_qscr_need(K, N);
    RslHybQ hq{};
    if (want_q) {
        hq = rsl_hyb_qscr(qscr, K, N);
        rsl_quant_act_q8_nowait(q, x, hq.xq, hq.xd, hq.xs, N, K);
    }
    bool ok = true;
    for (int i = 0; i < nm && ok; ++i) {
        const bool i8 = want_q && ((w8a8 >> m[i].kind) & 1u) != 0 &&
                        rsl_block_gemm_w8a8_nowait(q, m[i].kind, m[i].w, hq.xq, hq.xd, hq.xs,
                                                   m[i].y, m[i].M, K, N, accum);
        ok = i8 || rsl_block_gemm_nowait(q, m[i].kind, m[i].w, x, m[i].y, m[i].M, K, N, accum);
    }
    return ok;
}

}  // extern "C++"

extern "C" {

// Scratch floats the chunked delta rule needs for `n` rows (0 = it does not apply).
long long rsl_hyb_delta_floats(int n, int n_v, int QK) { return rsl_dr_floats(n, n_v, QK); }

// Bytes of `qscr` an `rsl_hyb_mm_usm` / `rsl_hyb_swiglu_usm` call over N rows of K needs.
long long rsl_hyb_qscr_bytes(int K, int N) { return rsl_hyb_qscr_need(K, N); }

// Floats of the decode attention's split partials (`part`) for `nh` heads of `hd`.
long long rsl_hyb_attn_part_floats(int nh, int hd) {
    return static_cast<long long>(nh) * RSL_FD_MAX_SPLIT * (hd + 2);
}

int rsl_hyb_wait(rsl_stream* s) RSL_FFI_BODY_RET("rsl_hyb_wait", -2, {
    if (s == nullptr) return -1;
    s->q.wait_and_throw();
    return 0;
})

// y = rmsnorm(x) * w over `n` rows of `d`; with `branch`, x += branch first (written back).
// y may alias x or branch.
int rsl_hyb_rmsnorm_usm(rsl_stream* s, float* x, const float* branch, const float* w,
                        float* y, int n, int d, float eps)
    RSL_FFI_BODY_RET("rsl_hyb_rmsnorm_usm", -2, {
    if (s == nullptr || x == nullptr || w == nullptr || y == nullptr || n <= 0 || d <= 0)
        return -1;
    rsl_rmsnorm_rows_f32_nowait(s->q, x, branch, w, y, n, d, eps);
    return 0;
})

int rsl_hyb_add_usm(rsl_stream* s, float* dst, const float* src, long long len)
    RSL_FFI_BODY_RET("rsl_hyb_add_usm", -2, {
    if (s == nullptr || dst == nullptr || src == nullptr || len <= 0 || len > 2147483647LL)
        return -1;
    rsl_add_f32_nowait(s->q, dst, src, static_cast<int>(len));
    return 0;
})

int rsl_hyb_mm_usm(rsl_stream* s, const RslHybMat* mats, int n_mats, const float* x, int K,
                   int N, int accum, unsigned w8a8, void* qscr, long long qscr_bytes)
    RSL_FFI_BODY_RET("rsl_hyb_mm_usm", -2, {
    if (s == nullptr || mats == nullptr) return -1;
    return rsl_hyb_mm_q(s->q, mats, n_mats, x, K, N, accum != 0, w8a8, qscr, qscr_bytes) ? 0
                                                                                          : -1;
})

// The dense SwiGLU FFN of `N` rows: out = W_down (silu(W_gate x) * (W_up x)). `g` / `u`:
// [N][dff] scratch (the product lands in `g`). One row: the gate / up pair as one launch
// storing the product where both are one format.
int rsl_hyb_swiglu_usm(rsl_stream* s, const void* wg, int kg, const void* wu, int ku,
                       const void* wd, int kd, const float* x, float* g, float* u, float* out,
                       int dff, int d, int N, unsigned w8a8, void* qscr, long long qscr_bytes)
    RSL_FFI_BODY_RET("rsl_hyb_swiglu_usm", -2, {
    if (s == nullptr || wg == nullptr || wu == nullptr || wd == nullptr || x == nullptr ||
        g == nullptr || u == nullptr || out == nullptr || dff <= 0 || d <= 0 || N <= 0)
        return -1;
    auto& q = s->q;
    if (N == 1) {
        const bool fused = kg == ku && rsl_sycl_mmvq_swiglu_on();
        bool ok;
        if (kg == ku) {
            ok = rsl_block_matvec_nowait(q, kg, wg, x, g, dff, d, wu, u, false, fused ? 1 : 0);
        } else {
            ok = rsl_block_matvec_nowait(q, kg, wg, x, g, dff, d) &&
                 rsl_block_matvec_nowait(q, ku, wu, x, u, dff, d);
        }
        if (!ok) return -1;
        if (!fused) rsl_silu_mul_f32_nowait(q, g, u, g, dff);
        return rsl_block_matvec_nowait(q, kd, wd, g, out, d, dff) ? 0 : -1;
    }
    const RslHybMat gu[2] = {{wg, kg, g, dff}, {wu, ku, u, dff}};
    if (!rsl_hyb_mm_q(q, gu, 2, x, d, N, false, w8a8, qscr, qscr_bytes)) return -1;
    rsl_silu_mul_f32_nowait(q, g, u, g, N * dff);
    const RslHybMat dn[1] = {{wd, kd, out, d}};
    return rsl_hyb_mm_q(q, dn, 1, g, dff, N, false, w8a8, qscr, qscr_bytes) ? 0 : -1;
})

int rsl_hyb_conv_silu_usm(rsl_stream* s, const float* x, const float* w, float* state,
                          float* out, int n, int C, int K)
    RSL_FFI_BODY_RET("rsl_hyb_conv_silu_usm", -2, {
    if (s == nullptr || x == nullptr || w == nullptr || state == nullptr || out == nullptr ||
        n <= 0 || C <= 0)
        return -1;
    switch (K) {
    case 2: rsl_hyb_conv_silu_submit<2>(s->q, x, w, state, out, n, C); return 0;
    case 3: rsl_hyb_conv_silu_submit<3>(s->q, x, w, state, out, n, C); return 0;
    case 4: rsl_hyb_conv_silu_submit<4>(s->q, x, w, state, out, n, C); return 0;
    case 5: rsl_hyb_conv_silu_submit<5>(s->q, x, w, state, out, n, C); return 0;
    default: return -1;
    }
})

// The gated delta rule over `n` conv'd rows (`qkv`: q heads | k heads | v heads, `C` wide;
// `alpha` / `beta` [n][n_v]; `S` [n_v][QK][VD], in and out; `o` [n][n_v][VD]). From
// `chunk_min` rows (0 = never) the chunked UT / WY form runs (scratch `scr`, at least
// rsl_hyb_delta_floats), else the per-row kernel.
int rsl_hyb_delta_rule_usm(rsl_stream* s, const float* qkv, const float* alpha,
                           const float* beta, const float* ssm_a, const float* dt_bias,
                           float* S, float* o, int n, int n_v, int n_qk, int QK, int C, int VD,
                           float* scr, long long scr_floats, int chunk_min)
    RSL_FFI_BODY_RET("rsl_hyb_delta_rule_usm", -2, {
    if (s == nullptr || qkv == nullptr || alpha == nullptr || beta == nullptr ||
        ssm_a == nullptr || dt_bias == nullptr || S == nullptr || o == nullptr || n <= 0 ||
        n_v <= 0 || n_qk <= 0 || (n_v % n_qk) != 0 || VD <= 0 || (VD % 32) != 0 ||
        (QK != 64 && QK != 128) || C < 2 * n_qk * QK + n_v * VD)
        return -1;
    auto& q = s->q;
    if (chunk_min > 0 && n >= chunk_min && scr != nullptr &&
        rsl_dr_floats(n, n_v, QK) <= scr_floats) {
        const int qb = n_qk * QK;
        RslDrIO io;
        io.q = qkv;
        io.k = qkv + qb;
        io.v = qkv + 2 * qb;
        io.alpha = alpha;
        io.beta = beta;
        io.ssm_a = ssm_a;
        io.dt_bias = dt_bias;
        io.o = o;
        io.qk_hs = QK;
        io.qk_ts = C;
        io.v_hs = VD;
        io.v_ts = C;
        io.a_hs = 1;
        io.a_ts = n_v;
        io.o_hs = VD;
        io.o_ts = static_cast<long long>(n_v) * VD;
        io.n_qk = n_qk;
        sycl::event done;
        if (rsl_dr_launch(q, io, S, n, n_v, QK, VD, scr, &done)) return 0;
    }
    if (QK == 128)
        rsl_hyb_delta_rows_submit<128>(q, qkv, alpha, beta, ssm_a, dt_bias, S, o, n, n_v, n_qk,
                                       C, VD);
    else
        rsl_hyb_delta_rows_submit<64>(q, qkv, alpha, beta, ssm_a, dt_bias, S, o, n, n_v, n_qk,
                                      C, VD);
    return 0;
})

int rsl_hyb_gated_rmsnorm_usm(rsl_stream* s, float* o, const float* z, const float* w,
                              int rows, int width, float eps)
    RSL_FFI_BODY_RET("rsl_hyb_gated_rmsnorm_usm", -2, {
    if (s == nullptr || o == nullptr || z == nullptr || w == nullptr || rows <= 0 || width <= 0)
        return -1;
    rsl_hyb_gated_rmsnorm_submit(s->q, o, z, w, rows, width, eps);
    return 0;
})

int rsl_hyb_attn_post_usm(rsl_stream* s, const float* qg, const float* k, const float* v,
                          const float* qn, const float* kn, const float* inv, float* q_out,
                          void* km, void* vm, float* kst, float* vst, long long sst,
                          long long shs, int n, int nh, int nkv, int hd, int rd, int cap,
                          int pos0, float eps)
    RSL_FFI_BODY_RET("rsl_hyb_attn_post_usm", -2, {
    if (s == nullptr || qg == nullptr || k == nullptr || v == nullptr || inv == nullptr ||
        q_out == nullptr || km == nullptr || vm == nullptr || kst == nullptr || vst == nullptr ||
        n <= 0 || nh <= 0 || nkv <= 0 || hd <= 0 || hd > 512 || (hd % 16) != 0 || rd < 0 ||
        rd > hd || (rd % 2) != 0 || cap <= 0 || pos0 < 0 || pos0 + n > cap || sst < hd ||
        shs < hd)
        return -1;
    rsl_hyb_attn_post_submit(s->q, qg, k, v, qn, kn, inv, q_out, static_cast<uint16_t*>(km),
                             static_cast<uint16_t*>(vm), kst, vst, static_cast<long>(sst),
                             static_cast<long>(shs), n, nh, nkv, hd, rd, cap, pos0, eps);
    return 0;
})

// Attention of `n` query rows at pos0.. over the f16 mirrors (causal, no window): one row
// the split decode kernel (`part`: rsl_hyb_attn_part_floats), more the tiled prefill one.
int rsl_hyb_attn_usm(rsl_stream* s, const float* q, const void* km, const void* vm,
                     float* out, float* part, int nh, int nkv, int hd, int cap, int pos0, int n)
    RSL_FFI_BODY_RET("rsl_hyb_attn_usm", -2, {
    if (s == nullptr || q == nullptr || km == nullptr || vm == nullptr || out == nullptr ||
        n <= 0 || nh <= 0 || nkv <= 0 || (nh % nkv) != 0 || pos0 < 0 || pos0 + n > cap)
        return -1;
    const auto* k16 = static_cast<const uint16_t*>(km);
    const auto* v16 = static_cast<const uint16_t*>(vm);
    if (n == 1) {
        if (part == nullptr) return -1;
        return rsl_flash_decode_f32q_f16kv_nowait(s->q, q, k16, v16, out, part, nh, nkv, hd,
                                                  cap, pos0 + 1, 0, 0.0f)
                   ? 0
                   : -1;
    }
    return rsl_fa_prefill_f16kv_nowait(s->q, q, k16, v16, out, nh, nkv, hd, cap, pos0, n, 0,
                                       0.0f)
               ? 0
               : -1;
})

int rsl_hyb_attn_gate_usm(rsl_stream* s, float* a, const float* qg, int n, int nh, int hd)
    RSL_FFI_BODY_RET("rsl_hyb_attn_gate_usm", -2, {
    if (s == nullptr || a == nullptr || qg == nullptr || n <= 0 || nh <= 0 || hd <= 0) return -1;
    rsl_hyb_attn_gate_submit(s->q, a, qg, static_cast<long>(n) * nh * hd, hd);
    return 0;
})

}  // extern "C" — the hybrid device forward
