// Apple-Metal / MLX kernels for rustllama's macOS backend.
//
// Objective-C++ host shim: it owns the Metal device/queue + MLX stream and
// exposes the `rsl_mlx_*` C ABI that `src/lib.rs` binds to. It is the peer
// of the CUDA crate's `cuda/rsl_cuda.cu` and the SYCL crate's
// `cpp/rsl_kernels.cpp`.
//
// ===================== STATUS: PHASE 4 (compute surface) ================
// The real Metal path (macOS/Apple-Silicon, guarded by RSL_MLX_HAVE_METAL=1)
// now covers the core forward-pass compute surface. Live:
//   * rsl_mlx_device_count / _device_info — MTLCopyAllDevices enumeration,
//     name / recommendedMaxWorkingSetSize / registryID (uuid left zeroed;
//     the tuner keys on registryID on Apple).
//   * stream_create/_destroy — a stream owns an MTLDevice + MTLCommandQueue.
//   * The pointer<->MTLBuffer bridge — malloc_device / malloc_from_host / free
//     back a StorageModeShared MTLBuffer whose `.contents` is the raw "device
//     pointer" handed to Rust; a global registry maps [base,base+len) spans
//     back to their MTLBuffer (see mlx_registry_*/mlx_resolve above).
//     memcpy_h2d/d2h are plain memcpys (unified memory; offsets auto-honored).
//   * A shared MTLLibrary + pipeline-by-name cache (mlx_library / mlx_pipeline)
//     and the mlx_run device-resident dispatch helper.
//   * rsl_mlx_matvec_f32 + rsl_mlx_rmsnorm_f32 — host-pointer reference paths.
//   * Forward-pass primitives: add_rmsnorm, rope, silu_mul, embedding_lookup.
//   * FlashAttention F32: GQA online-softmax decode + causal prefill.
//   * argmax sampling; packed-quant matvec Q8_0 + Q4_0 + the full K-quant
//     family (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K), single + batched — the common
//     dense + K-quant GGUF formats.
// Each kernel body lives in rsl_mlx.metal (compiled + EMBEDDED by build.rs,
// loaded via newLibraryWithData:).
//
// !!! WRITE-BLIND — AUTHORED ON A NON-APPLE HOST (Phase 4). The Metal shaders
// and this real path have NEVER been compiled (no `xcrun metal` off-Mac) or
// run on a GPU. They are byte-exact ports of the SYCL/CPU references; the first
// Mac build is expected to need MSL/ObjC++ fixes, and every kernel must pass
// the Metal parity harness before it is trusted. On a non-Apple host NONE of
// this compiles — the crate links the generated no-op stub (build.rs
// build_mlx_stub) and device_count()==0 → CPU/SYCL/CUDA.
//
// ===================== STILL INERT (-1, Mac-pending) ====================
// The Metal compute surface is now COMPLETE — every entry point declared in
// rsl_mlx.h is implemented: device enumeration + the pointer<->MTLBuffer bridge,
// the forward-pass primitives (rmsnorm/add_rmsnorm/rope/silu_mul/embedding),
// FlashAttention F32 (decode+prefill) + ALL quantized-KV variants
// (q4_0/nvfp4/mxfp4/6/8/q8_0/tq), argmax, the Prism Hadamard, and the full
// packed-quant matvec set (every GGUF/MLX quant the loader produces: base +
// K-quants + IQ4 + IQ1/2/3 grids + MXFP/NVFP + PTQ1_0/PQ2_0). Nothing returns
// the inert -1 anymore. WRITE-BLIND: none of it has been through `xcrun metal`
// or an Apple GPU — the first Mac build needs a compile pass + the Metal parity
// harness before any of it is trusted.
//
// Keep this file, `rsl_mlx.h`, `rsl_mlx.def`, and the `extern "C"` block in
// `src/lib.rs` in lock-step.

#include "rsl_mlx.h"
#include "rsl_formats.h" // RSL_FMT_*: the device blocks' weight format codes (OUT_DIR)

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <new>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <algorithm>

// Flip on in Phase 1 (build.rs `-DRSL_MLX_HAVE_METAL=1`) once the Metal
// shader library (`rsl_mlx.metal` → `.metallib`) + mlx-c link are wired.
#ifndef RSL_MLX_HAVE_METAL
#define RSL_MLX_HAVE_METAL 0
#endif

#if RSL_MLX_HAVE_METAL
// Phase 1a REAL Metal path. Pure Metal — NO mlx-c (libmlx) yet: the device +
// buffer bridge + f32 matvec need only the system Metal/Foundation
// frameworks, so MLX_LIB_DIR stays optional (build.rs).
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>  // dispatch_data_create for newLibraryWithData:
#include <mutex>
#include <vector>
#include <unistd.h>  // getpagesize: the no-copy wraps' page alignment
#include <sys/mman.h>  // rsl_mlx_host_alloc: anonymous pages for the unified K/V
#include <mach/mach_time.h>  // mlx_host_s: the GPU timestamps' host clock (profiler)
// The Metal shader library: build.rs compiles rsl_mlx.metal → a .metallib and
// bin2c's it into this generated header as `static const unsigned char
// rsl_mlx_metallib[]` + `rsl_mlx_metallib_len`. We EMBED the metallib (rather
// than ship a sidecar .metallib and newLibraryWithURL:) so librsl_mlx.dylib is
// self-contained and relocatable — it survives being copied beside the binary
// in the @rpath bundle layout with no runtime path lookup. The `-I$OUT_DIR`
// that puts this header on the include path is added by build.rs alongside
// `-DRSL_MLX_HAVE_METAL=1`, so this #include is only reached on the real path.
#include "rsl_mlx_metallib.h"

// The concrete stream. ObjC object members are __strong under ARC, so this
// MUST be created/destroyed with C++ new/delete (which run ARC retain on
// construction and release on destruction) — never malloc/free. Defined here,
// ahead of mlx_run (which dereferences it).
struct rsl_mlx_stream {
    id<MTLDevice> device;       // strong
    id<MTLCommandQueue> queue;  // strong
    int device_index;
    // The hybrid forward's open command buffer + encoder (rsl_mlx_hyb_begin .. _end; nil
    // outside one): its ops encode into them, one commit and wait a forward.
    id<MTLCommandBuffer> hyb_cb;           // strong
    id<MTLComputeCommandEncoder> hyb_enc;  // strong
    // Whether hyb_enc is a CONCURRENT encoder (every dispatch then takes a buffer barrier
    // first — mlxh_bar — but those inside a group, rsl_mlx_hyb_group), and the group state:
    // 0 none, 1 open (its first dispatch still to come), 2 inside.
    int hyb_conc;
    int hyb_grp;
    // Its split-KV decode attention's partials (mlx_fd_part_elems floats, grown as needed).
    id<MTLBuffer> hyb_part;                // strong
    // The decode block's CHAIN (rsl_mlx_decode_attn_block_f32 chain_out .. the next
    // rsl_mlx_decode_block_drain; nil outside one): consecutive dense layers encode into
    // one open command buffer, the residual living in `chain_hid` between them.
    id<MTLCommandBuffer> chain_cb;           // strong
    id<MTLComputeCommandEncoder> chain_enc;  // strong
    id<MTLBuffer> chain_hid;                 // strong; d_model floats, grown as needed
    // A block that continued the chain committed it and the GPU reported an error: the
    // next drain reports the chained layers lost (the residual in `chain_hid` is not
    // this token's).
    int chain_failed;
    // The chain's command buffers already committed (every RUSTLLAMA_MLX_CHAIN_COMMIT
    // layers, so the GPU runs the first layers while the host encodes the rest), waited by
    // the drain; the layers encoded since the chain opened; when it opened (RSL_MLX_PROF).
    NSMutableArray *chain_sent;  // strong; id<MTLCommandBuffer>
    int chain_n;
    double chain_t0;
    // The decode block's slabs, one a chain position (a chained layer's slab is read by
    // the GPU after the call returns), kept between tokens: every user of slab i has
    // completed by the time it is reused (the drain, or an unchained block, waited).
    NSMutableArray *slabs;  // strong; id<MTLBuffer>
    // A chained layer's FFN output not yet added into the residual (`chain_hid`): the next
    // chained layer adds it as it normalizes (add + RMSNorm, one launch), or the drain
    // adds it. nil = nothing pending.
    id<MTLBuffer> chain_pend;  // strong
    size_t chain_pend_off;
    int chain_pend_n;  // its floats (d_model)
    // The in-chain LM head's (rsl_mlx_decode_chain_head) output-norm weights, normed row and
    // logits, one shared buffer grown as needed.
    id<MTLBuffer> head_buf;  // strong
    // The prefill block (rsl_mlx_prefill_block_f32): its activation slab and the chunk's
    // residual [n_new][d_model], both grown as needed and kept between calls — the residual
    // stays here between layers (`keep_hidden` / `hidden_resident`); `pf_hid_elems` is
    // the element count it holds (0 = none).
    id<MTLBuffer> pf_slab;  // strong
    id<MTLBuffer> pf_hid;   // strong
    size_t pf_hid_elems;
    // BX: the bf16 copies of the block's GEMM inputs (hnorm, then hnorm2, then the FFN
    // activation — each dead before the next is written), n_new x max(d_model, d_ff) bfloats.
    id<MTLBuffer> pf_slab_h;  // strong
    // An ATTENTION-ONLY prefill block (d_ff 0: a MoE layer) leaves the chunk's FFN input —
    // the post-attention norm, `pf_ffn_elems` floats — in `pf_slab` at float `pf_ffn_off`,
    // for the router (rsl_mlx_prefill_block_fetch_ffn_in) and rsl_mlx_moe_prefill_f32
    // (0 = none). `pf_moe`: that call's slab, grown as needed.
    size_t pf_ffn_off;
    size_t pf_ffn_elems;
    id<MTLBuffer> pf_moe;  // strong
    // Prefill command buffers COMMITTED, NOT WAITED, oldest first (NSMutableArray of
    // id<MTLCommandBuffer>; empty = none): rsl_mlx_moe_prefill_f32's, and a CHAINED prefill
    // block's (`act` bit 3). The next layer's block is queued behind them, so the GPU goes
    // from one layer straight into the next while the host encodes. They read `pf_slab` /
    // `pf_sm` and write `pf_hid` / `pf_slab` / `pf_moe` (and the K/V the caller passed);
    // anything that touches those from the host first settles them (mlx_pf_settle), which
    // is also where a failure surfaces. `pf_failed`: one dropped from the list as finished
    // (mlx_pf_defer) had failed — the next settle reports it.
    NSMutableArray *pf_out;  // strong
    int pf_failed;
    // The prefill block's small tensors (norms, inv_freq, head norms, biases): a ring of
    // three buffers, slot `pf_sm_i` next. A chained block's command buffer reads its slot
    // after the call returns, so a slot is rewritten only once the buffer that last read it
    // (`pf_sm_cb`) is done — three layers back, long finished in practice.
    id<MTLBuffer> pf_sm[3];             // strong
    id<MTLCommandBuffer> pf_sm_cb[3];   // strong
    int pf_sm_i;
    // The device-routed MoE decode (rsl_mlx_moe_ffn_routed_f32): `chain_moe_next` (set by
    // rsl_mlx_decode_block_next_moe, consumed by the next decode block) lets an
    // attention-only block chain; it then leaves its FFN input — the post-attention norm,
    // d_model floats — in `moe_in_buf` at byte `moe_in_off` (nil = none), for the routed
    // FFN that encodes after it. `moe_slabs`: that FFN's slabs, one a chain position.
    int chain_moe_next;
    id<MTLBuffer> moe_in_buf;  // strong
    size_t moe_in_off;
    NSMutableArray *moe_slabs;  // strong; id<MTLBuffer>
    // The PIPELINED decode (rsl_mlx_pipe_*): the token slots (u32; 0 / 1 the ring the steps'
    // device argmax writes, 2 the host's), the argmax partials, each step's head buffer (by the
    // step's parity: norm weights | normed row | logits), the slab bank the chain's blocks take
    // (`slab_base`: 0, or kPipeBank for an odd step — a step's slabs are written by the host
    // while the step before it still runs on the GPU), and the command buffers of each step
    // committed and not yet waited (by handle).
    id<MTLBuffer> pipe_tok;      // strong
    id<MTLBuffer> pipe_part;     // strong
    id<MTLBuffer> pipe_kpart;    // strong; the sampled pick's partial top-K lists
    id<MTLBuffer> pipe_head[2];  // strong
    // The raw logits a penalized pick overwrote, per head buffer (64 x {u32 id, f32}), and
    // whether head buffer i's step was penalized (rsl_mlx_pipe_logits puts them back).
    id<MTLBuffer> pipe_pen_save;  // strong
    bool pipe_pen[2];
    int slab_base;
    NSMutableArray *pipe_steps[4];  // strong; id<MTLCommandBuffer>
};
#endif

// Per-thread kernel-error latch, mirroring the CUDA/SYCL crates. A
// launch/encode failure bumps it; the Rust wrapper drains it via
// rsl_mlx_consume_error_count() after each call and turns a non-zero count
// into a CPU fallback.
static thread_local int g_rsl_mlx_errors = 0;

extern "C" int rsl_mlx_consume_error_count(void) {
    int n = g_rsl_mlx_errors;
    g_rsl_mlx_errors = 0;
    return n;
}

#if RSL_MLX_HAVE_METAL
// ======================================================================
// Phase 1a Metal runtime: device list + the pointer<->MTLBuffer bridge +
// the command queue / compute pipeline. All of this is the macOS-real path,
// compiled only when build.rs defines RSL_MLX_HAVE_METAL=1; the inert
// non-Apple stub comes from the generated rsl_mlx_stub.c instead and never
// sees any of it.
// ======================================================================

// ---- Metal device list (retained once) --------------------------------
//
// MTLCopyAllDevices() enumerates every GPU; on Apple Silicon that is the one
// unified SoC GPU. We retain the array in a file-static so index->device is
// stable across calls (the tuner keys on MTLDevice.registryID, resolved in
// rsl_mlx_device_info). Fallback to MTLCreateSystemDefaultDevice() covers the
// rare case where MTLCopyAllDevices reports empty.
static NSArray<id<MTLDevice>> *g_mlx_devices = nil;  // strong (ARC)
static std::once_flag g_mlx_devices_once;

static NSArray<id<MTLDevice>> *mlx_devices(void) {
    std::call_once(g_mlx_devices_once, []() {
        @autoreleasepool {
            NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
            if (devs == nil || devs.count == 0) {
                id<MTLDevice> d = MTLCreateSystemDefaultDevice();
                devs = d ? @[ d ] : @[];
            }
            g_mlx_devices = devs;  // ARC retains into the strong global
        }
    });
    return g_mlx_devices;
}

static id<MTLDevice> mlx_device_at(int idx) {
    NSArray<id<MTLDevice>> *devs = mlx_devices();
    if (idx < 0 || (NSUInteger)idx >= devs.count) return nil;
    return devs[(NSUInteger)idx];
}

// ---- The pointer<->MTLBuffer registry (the crux) -----------------------
//
// rustllama drives the device-resident path with CUDA-style raw device
// pointers and pointer arithmetic (see MlxDeviceBuffer::copy_from_host_at in
// src/lib.rs, which does `ptr + byte_offset`). Metal has no such pointers —
// it has MTLBuffer OBJECTS. Apple Silicon is UNIFIED MEMORY, so a
// StorageModeShared buffer's `.contents` IS a real host-addressable address:
// we hand that pointer to Rust as the "device pointer" and keep a registry
// mapping each [base, base+len) span back to its owning MTLBuffer. That lets
//   * free() find + release the right buffer from just the base pointer, and
//   * a kernel dispatch bind a buffer at a byte offset via
//     setBuffer:offset: (mlx_resolve, below) for an interior pointer.
// Because contents is host-addressable, memcpy_h2d/d2h are plain memcpys that
// already honor offsets (the pointer is the true address) — no blit needed.
//
// We store the MTLBuffer as a manually-retained opaque pointer
// (__bridge_retained) rather than a __strong member so the registry is a POD
// vector, sidestepping any ARC/std::vector move-retain subtlety under
// reallocation.
struct MlxAlloc {
    void *base;          // MTLBuffer.contents — the pointer handed to Rust
    void *buf_retained;  // (__bridge_retained id<MTLBuffer>) — a +1 we own
    size_t len;
};
static std::vector<MlxAlloc> g_mlx_allocs;
static std::mutex g_mlx_alloc_mutex;

static void mlx_registry_insert(void *base, id<MTLBuffer> buf, size_t len) {
    MlxAlloc a;
    a.base = base;
    a.buf_retained = (__bridge_retained void *)buf;  // transfer +1 into the POD slot
    a.len = len;
    std::lock_guard<std::mutex> lk(g_mlx_alloc_mutex);
    g_mlx_allocs.push_back(a);
}

// Index of the allocation whose [base, base+len) contains `ptr` (base
// inclusive); -1 if none. Spans can OVERLAP: the no-copy wraps of a mapped model
// file (rsl_mlx_wrap_host) are windows of one mapping, and a window starts at the
// page of the weight that needed it. Of the spans holding `ptr` this returns the one
// that reaches FURTHEST past it: if any span holds a whole weight [ptr, ptr + len),
// that one does, whatever len is (the resolver is only handed the pointer).
// Caller holds g_mlx_alloc_mutex.
static long mlx_registry_find_locked(const void *ptr) {
    const uint8_t *p = (const uint8_t *)ptr;
    long best = -1;
    const uint8_t *best_end = nullptr;
    for (size_t i = 0; i < g_mlx_allocs.size(); ++i) {
        const uint8_t *b = (const uint8_t *)g_mlx_allocs[i].base;
        const uint8_t *e = b + g_mlx_allocs[i].len;
        if (p >= b && p < e && (best < 0 || e > best_end)) {
            best = (long)i;
            best_end = e;
        }
    }
    return best;
}

static void mlx_registry_remove(void *ptr) {
    std::lock_guard<std::mutex> lk(g_mlx_alloc_mutex);
    // A free names its allocation's base; with overlapping wraps a containing-span
    // search could pick a neighbour, so the exact base is looked for first.
    long i = -1;
    for (size_t j = 0; j < g_mlx_allocs.size(); ++j)
        if (g_mlx_allocs[j].base == ptr) { i = (long)j; break; }
    if (i < 0) i = mlx_registry_find_locked(ptr);
    if (i < 0) return;  // foreign / double free — ignore defensively
    // Reclaim the +1 taken at insert; ARC releases the buffer when `buf` (a
    // local strong) leaves this scope.
    id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)g_mlx_allocs[(size_t)i].buf_retained;
    (void)buf;
    g_mlx_allocs.erase(g_mlx_allocs.begin() + i);
}

// Resolve a (possibly interior) device pointer to its owning MTLBuffer + byte
// offset, for binding at a non-zero offset via setBuffer:offset:.
//   [[maybe_unused]]: exercised by the DEVICE-RESIDENT packed/forward kernels,
//   which are Phase 1b. Phase 1a's only dispatched kernel is the host-pointer
//   matvec_f32, which stages into fresh buffers bound at offset 0.
[[maybe_unused]] static id<MTLBuffer> mlx_resolve(const void *ptr, size_t *out_offset) {
    std::lock_guard<std::mutex> lk(g_mlx_alloc_mutex);
    long i = mlx_registry_find_locked(ptr);
    if (i < 0) {
        if (out_offset) *out_offset = 0;
        return nil;
    }
    const MlxAlloc &a = g_mlx_allocs[(size_t)i];
    if (out_offset)
        *out_offset = (size_t)((const uint8_t *)ptr - (const uint8_t *)a.base);
    return (__bridge id<MTLBuffer>)a.buf_retained;  // +0; kept alive by the registry
}

// ---- Command queue + compute pipeline cache ---------------------------
//
// The host-pointer reference kernels (rsl_mlx_matvec_f32) carry no stream, so
// they run on GPU 0 through a lazily-built, cached command queue + pipeline.
// Both are keyed by device to future-proof multi-GPU, though Apple Silicon has
// exactly one GPU so each builds once.
static id<MTLCommandQueue> g_mlx_default_queue = nil;  // strong
static id<MTLDevice> g_mlx_default_queue_dev = nil;    // strong (which dev it's for)
static std::mutex g_mlx_queue_mutex;

static id<MTLCommandQueue> mlx_default_queue(id<MTLDevice> dev) {
    std::lock_guard<std::mutex> lk(g_mlx_queue_mutex);
    if (g_mlx_default_queue != nil && g_mlx_default_queue_dev == dev)
        return g_mlx_default_queue;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (q == nil) return nil;
    g_mlx_default_queue = q;
    g_mlx_default_queue_dev = dev;
    return g_mlx_default_queue;
}

// ---- Shared MTLLibrary (embedded metallib) + pipeline-by-name cache ----
//
// The Phase-1a f32 matvec used a single hardcoded pipeline; Phase 4 adds a
// whole kernel surface, so we cache the loaded MTLLibrary once and build a
// MTLComputePipelineState per kernel name on first use (keyed by device to
// future-proof multi-GPU, though Apple Silicon has one GPU so each builds
// once). nil on failure latches an error so the caller falls back to CPU.
static id<MTLLibrary> g_mlx_library = nil;      // strong — keep the lib alive
static id<MTLDevice>  g_mlx_library_dev = nil;  // strong (which dev it's for)
static std::mutex g_mlx_library_mutex;

static id<MTLLibrary> mlx_library(id<MTLDevice> dev) {
    std::lock_guard<std::mutex> lk(g_mlx_library_mutex);
    if (g_mlx_library != nil && g_mlx_library_dev == dev) return g_mlx_library;
    NSError *err = nil;
    // DISPATCH_DATA_DESTRUCTOR_DEFAULT makes dispatch_data copy the bytes, so
    // the static array's lifetime does not matter after this call.
    dispatch_data_t dd = dispatch_data_create(
        rsl_mlx_metallib, (size_t)rsl_mlx_metallib_len, nullptr,
        DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id<MTLLibrary> lib = [dev newLibraryWithData:dd error:&err];
    if (lib == nil) {
        std::fprintf(stderr, "rsl_mlx: newLibraryWithData failed: %s\n",
                     err ? err.localizedDescription.UTF8String : "(nil)");
        g_rsl_mlx_errors++;
        return nil;
    }
    g_mlx_library = lib;
    g_mlx_library_dev = dev;
    return g_mlx_library;
}

static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *g_mlx_psos = nil;  // strong
static id<MTLDevice> g_mlx_psos_dev = nil;  // strong (which dev the cache is for)
static std::mutex g_mlx_psos_mutex;

// Build (once, cached) the compute pipeline named `name` for `dev` from the
// embedded metallib. nil on failure (error latched).
static id<MTLComputePipelineState> mlx_pipeline(id<MTLDevice> dev, NSString *name) {
    std::lock_guard<std::mutex> lk(g_mlx_psos_mutex);
    if (g_mlx_psos == nil || g_mlx_psos_dev != dev) {
        g_mlx_psos = [NSMutableDictionary dictionary];  // ARC retains into the strong global
        g_mlx_psos_dev = dev;
    }
    id<MTLComputePipelineState> cached = [g_mlx_psos objectForKey:name];
    if (cached != nil) return cached;
    id<MTLLibrary> lib = mlx_library(dev);
    if (lib == nil) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        std::fprintf(stderr, "rsl_mlx: kernel %s not found\n", name.UTF8String);
        g_rsl_mlx_errors++;
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        std::fprintf(stderr, "rsl_mlx: pipeline %s build failed: %s\n", name.UTF8String,
                     err ? err.localizedDescription.UTF8String : "(nil)");
        g_rsl_mlx_errors++;
        return nil;
    }
    [g_mlx_psos setObject:pso forKey:name];
    return pso;
}

// Back-compat alias for the Phase-1a host-pointer matvec path.
static id<MTLComputePipelineState> mlx_matvec_pso(id<MTLDevice> dev) {
    return mlx_pipeline(dev, @"rsl_mlx_matvec_f32_kernel");
}

// ---- Device-resident dispatch helper -----------------------------------
//
// Build a command buffer + compute encoder on the stream, let `bind` set the
// buffers/bytes (buffers resolved by the caller from the global registry),
// dispatch `grid` threadgroups of `tpg`, commit + wait (Phase-4 runs
// synchronously, like the matvec_f32 path). Returns 0 on success, -1 on a
// pipeline/encode/GPU error (latched → CPU fallback). Must be called inside
// an @autoreleasepool-able scope.
typedef void (^MlxBindBlock)(id<MTLComputeCommandEncoder>);
static int mlx_run(rsl_mlx_stream *s, NSString *name, MTLSize grid, MTLSize tpg,
                   MlxBindBlock bind) {
    if (s == nullptr) return -1;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = mlx_pipeline(s->device, name);
        if (pso == nil) return -1;  // error already latched
        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        bind(enc);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) { g_rsl_mlx_errors++; return -1; }
        return 0;
    }
}

// Shared body for the packed-quant matvecs: resolve W/x/out from the registry,
// dispatch `kernel_name` over (M rows, N cols) threadgroups of 32 lanes. K must
// be a multiple of the format's 32-wide block. N == 1 is the single case.
static int mlx_packed_matvec_align(rsl_mlx_stream *s, NSString *kernel_name,
                             const void *w, const float *x, float *out,
                             int M, int K, int N, int k_align) {
    if (s == nullptr || w == nullptr || x == nullptr || out == nullptr) return -1;
    if (M <= 0 || K <= 0 || N <= 0 || k_align <= 0 || (K % k_align) != 0) return -1;
    size_t ow = 0, ox = 0, oo = 0;
    id<MTLBuffer> bw = mlx_resolve(w, &ow);
    id<MTLBuffer> bx = mlx_resolve(x, &ox);
    id<MTLBuffer> bo = mlx_resolve(out, &oo);
    if (bw == nil || bx == nil || bo == nil) { g_rsl_mlx_errors++; return -1; }
    int kk = K, mm = M, nn = N;
    MTLSize grid = MTLSizeMake((NSUInteger)M, (NSUInteger)N, 1);
    MTLSize tpg = MTLSizeMake(32, 1, 1);
    return mlx_run(s, kernel_name, grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bw offset:ow atIndex:0];
        [enc setBuffer:bx offset:ox atIndex:1];
        [enc setBuffer:bo offset:oo atIndex:2];
        [enc setBytes:&kk length:sizeof(int) atIndex:3];
        [enc setBytes:&mm length:sizeof(int) atIndex:4];
        [enc setBytes:&nn length:sizeof(int) atIndex:5];
    });
}

// Default 32-wide-block packed matvec (Q8_0/Q4_0/Q5_0/Q4_1/Q5_1/IQ4_NL/MXFP*).
// K-quants pass 256 and NVFP4 passes 16 via mlx_packed_matvec_align directly.
static int mlx_packed_matvec(rsl_mlx_stream *s, NSString *kernel_name,
                             const void *w, const float *x, float *out,
                             int M, int K, int N) {
    return mlx_packed_matvec_align(s, kernel_name, w, x, out, M, K, N, 32);
}

// Shared body for the fused gate+up matvecs (decode): resolve both weight rows
// (gw/up), x, and both outputs (gout/uout) from the registry, dispatch
// `kernel_name` over M threadgroups of 32 lanes (1-D grid; x is a single
// column). K must be a multiple of the format's block width (k_align).
static int mlx_gate_up_fused_align(rsl_mlx_stream *s, NSString *kernel_name,
                                   const void *gw, const void *uw, const float *x,
                                   float *gout, float *uout,
                                   int M, int K, int k_align) {
    if (!s || !gw || !uw || !x || !gout || !uout) return -1;
    if (M <= 0 || K <= 0 || k_align <= 0 || (K % k_align) != 0) return -1;
    size_t ogw=0, ouw=0, ox=0, og=0, ou=0;
    id<MTLBuffer> bgw = mlx_resolve(gw,&ogw), buw = mlx_resolve(uw,&ouw),
                  bx = mlx_resolve(x,&ox), bg = mlx_resolve(gout,&og), bu = mlx_resolve(uout,&ou);
    if (bgw==nil||buw==nil||bx==nil||bg==nil||bu==nil) { g_rsl_mlx_errors++; return -1; }
    int kk=K, mm=M;
    MTLSize grid = MTLSizeMake((NSUInteger)M, 1, 1);
    MTLSize tpg  = MTLSizeMake(32, 1, 1);
    return mlx_run(s, kernel_name, grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bgw offset:ogw atIndex:0];
        [enc setBuffer:buw offset:ouw atIndex:1];
        [enc setBuffer:bx  offset:ox  atIndex:2];
        [enc setBuffer:bg  offset:og  atIndex:3];
        [enc setBuffer:bu  offset:ou  atIndex:4];
        [enc setBytes:&kk length:sizeof(int) atIndex:5];
        [enc setBytes:&mm length:sizeof(int) atIndex:6];
    });
}

// Shared gates + dispatch for the scale-free quantized-KV flash kernels
// (q4_0/nvfp4/mxfp4/6/8): F32 q/out, packed byte K/V. `k_align` = the KV block
// width head_dim must divide (16 for nvfp4, else 32). head_dim <= 256.
static int mlx_flash_kv_decode(rsl_mlx_stream *s, NSString *name, const float *q,
                               const void *k, const void *v, float *out,
                               int n_heads, int n_kv_heads, int head_dim,
                               int max_ctx, int kv_len, int window, float softcap,
                               int k_align) {
    if (!s || !q || !k || !v || !out) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || kv_len <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0 || head_dim > 256 || (head_dim % k_align) != 0) return -1;
    size_t oq = 0, ok = 0, ov = 0, oo = 0;
    id<MTLBuffer> bq = mlx_resolve(q, &oq), bk = mlx_resolve(k, &ok), bv = mlx_resolve(v, &ov), bo = mlx_resolve(out, &oo);
    if (bq == nil || bk == nil || bv == nil || bo == nil) { g_rsl_mlx_errors++; return -1; }
    int nh = n_heads, nkv = n_kv_heads, hd = head_dim, mc = max_ctx, kl = kv_len;
    int win = window; float sc = softcap;
    MTLSize grid = MTLSizeMake((NSUInteger)n_heads, 1, 1), tpg = MTLSizeMake(32, 1, 1);
    return mlx_run(s, name, grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bq offset:oq atIndex:0];
        [enc setBuffer:bk offset:ok atIndex:1];
        [enc setBuffer:bv offset:ov atIndex:2];
        [enc setBuffer:bo offset:oo atIndex:3];
        [enc setBytes:&nh length:sizeof(int) atIndex:4];
        [enc setBytes:&nkv length:sizeof(int) atIndex:5];
        [enc setBytes:&hd length:sizeof(int) atIndex:6];
        [enc setBytes:&mc length:sizeof(int) atIndex:7];
        [enc setBytes:&kl length:sizeof(int) atIndex:8];
        // SWA window + Gemma2 soft-cap (0/0 => byte-identical).
        [enc setBytes:&win length:sizeof(int) atIndex:9];
        [enc setBytes:&sc length:sizeof(float) atIndex:10];
    });
}
static int mlx_flash_kv_prefill(rsl_mlx_stream *s, NSString *name, const float *q,
                                const void *k, const void *v, float *out,
                                int n_heads, int n_kv_heads, int head_dim,
                                int max_ctx, int kv_len_base, int n_new, int window, float softcap,
                                int k_align) {
    if (!s || !q || !k || !v || !out) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || n_new <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0 || head_dim > 256 || (head_dim % k_align) != 0) return -1;
    if (kv_len_base < 0 || kv_len_base + n_new > max_ctx) return -1;
    size_t oq = 0, ok = 0, ov = 0, oo = 0;
    id<MTLBuffer> bq = mlx_resolve(q, &oq), bk = mlx_resolve(k, &ok), bv = mlx_resolve(v, &ov), bo = mlx_resolve(out, &oo);
    if (bq == nil || bk == nil || bv == nil || bo == nil) { g_rsl_mlx_errors++; return -1; }
    int nh = n_heads, nkv = n_kv_heads, hd = head_dim, mc = max_ctx, kb = kv_len_base, nn = n_new;
    int win = window; float sc = softcap;
    MTLSize grid = MTLSizeMake((NSUInteger)n_heads, (NSUInteger)n_new, 1), tpg = MTLSizeMake(32, 1, 1);
    return mlx_run(s, name, grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bq offset:oq atIndex:0];
        [enc setBuffer:bk offset:ok atIndex:1];
        [enc setBuffer:bv offset:ov atIndex:2];
        [enc setBuffer:bo offset:oo atIndex:3];
        [enc setBytes:&nh length:sizeof(int) atIndex:4];
        [enc setBytes:&nkv length:sizeof(int) atIndex:5];
        [enc setBytes:&hd length:sizeof(int) atIndex:6];
        [enc setBytes:&mc length:sizeof(int) atIndex:7];
        [enc setBytes:&kb length:sizeof(int) atIndex:8];
        [enc setBytes:&nn length:sizeof(int) atIndex:9];
        // SWA window + Gemma2 soft-cap (0/0 => byte-identical).
        [enc setBytes:&win length:sizeof(int) atIndex:10];
        [enc setBytes:&sc length:sizeof(float) atIndex:11];
    });
}
#endif  // RSL_MLX_HAVE_METAL

// ---- Device query -----------------------------------------------------

extern "C" int rsl_mlx_device_count(void) {
#if RSL_MLX_HAVE_METAL
    // On Apple Silicon this is normally 1 (the unified SoC GPU).
    return (int)mlx_devices().count;
#else
    return 0; // inert stub: no Metal device
#endif
}

extern "C" int rsl_mlx_device_info(int idx, char *name, int name_cap,
                                   unsigned long long *total_mem,
                                   unsigned long long *registry_id,
                                   unsigned char *uuid /* 16 bytes or null */) {
    (void)idx;
    if (name && name_cap > 0) name[0] = '\0';
    if (total_mem) *total_mem = 0;
    if (registry_id) *registry_id = 0;
    if (uuid) std::memset(uuid, 0, 16);
#if RSL_MLX_HAVE_METAL
    @autoreleasepool {
        id<MTLDevice> dev = mlx_device_at(idx);
        if (dev == nil) return -1;
        // Copy the device name into the caller's fixed C buffer (NUL-terminated
        // within name_cap). dev.name.UTF8String is valid for this autorelease
        // pool's lifetime, so we copy immediately.
        if (name && name_cap > 0) {
            const char *n = dev.name.UTF8String;
            if (n) {
                std::strncpy(name, n, (size_t)name_cap - 1);
                name[name_cap - 1] = '\0';
            } else {
                name[0] = '\0';
            }
        }
        // recommendedMaxWorkingSetSize is the driver's suggested usable working
        // set — the right VRAM/unified-pool budget proxy for the placement
        // layer (there is no separate "dedicated VRAM" on unified memory).
        if (total_mem) *total_mem = (unsigned long long)dev.recommendedMaxWorkingSetSize;
        // registryID is Metal's stable, driver-invariant device id (uint64 from
        // the IO registry) — the tuner's fingerprint key on Apple.
        if (registry_id) *registry_id = (unsigned long long)dev.registryID;
        // uuid: Metal has no 16-byte device UUID, and Phase 1a leaves it zeroed
        // (already memset above) — the tuner keys on registry_id here. A
        // synthesized uuid can come later if cross-backend dedup needs it.
        return 0;
    }
#else
    return -1; // inert: no device to describe
#endif
}

// ---- Host-pointer reference kernels (parity-pattern establishers) -----

extern "C" int rsl_mlx_rmsnorm_f32(const float *x, const float *w, float *y,
                                   int n_rows, int d, float eps) {
#if RSL_MLX_HAVE_METAL
    if (!x || !w || !y || n_rows <= 0 || d <= 0) return -1;
    @autoreleasepool {
        // Stream-less host-pointer reference path → GPU 0 + cached queue/pso,
        // staging x/w into fresh shared buffers and reading y straight back
        // (same shape as rsl_mlx_matvec_f32).
        id<MTLDevice> dev = mlx_device_at(0);
        if (dev == nil) { g_rsl_mlx_errors++; return -1; }
        id<MTLComputePipelineState> pso = mlx_pipeline(dev, @"rsl_mlx_rmsnorm_f32_kernel");
        if (pso == nil) return -1;  // error already latched
        id<MTLCommandQueue> q = mlx_default_queue(dev);
        if (q == nil) { g_rsl_mlx_errors++; return -1; }

        const NSUInteger xbytes = (NSUInteger)n_rows * (NSUInteger)d * sizeof(float);
        const NSUInteger wbytes = (NSUInteger)d * sizeof(float);
        id<MTLBuffer> bX = [dev newBufferWithBytes:x length:xbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW = [dev newBufferWithBytes:w length:wbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY = [dev newBufferWithLength:xbytes options:MTLResourceStorageModeShared];
        if (bX == nil || bW == nil || bY == nil) { g_rsl_mlx_errors++; return -1; }

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bW offset:0 atIndex:1];
        [enc setBuffer:bY offset:0 atIndex:2];
        int dd = d;
        float ee = eps;
        [enc setBytes:&dd length:sizeof(int) atIndex:3];
        [enc setBytes:&ee length:sizeof(float) atIndex:4];
        // One 32-lane threadgroup (== one SIMD-group) per row; lanes stride d
        // and simd_sum-reduce the sum of squares.
        MTLSize grid = MTLSizeMake((NSUInteger)n_rows, 1, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) { g_rsl_mlx_errors++; return -1; }
        std::memcpy(y, [bY contents], (size_t)xbytes);
        return 0;
    }
#else
    (void)x; (void)w; (void)y; (void)n_rows; (void)d; (void)eps;
    return -1;
#endif
}

extern "C" int rsl_mlx_matvec_f32(const float *W, const float *x, float *out,
                                  int m_rows, int k_dim) {
#if RSL_MLX_HAVE_METAL
    if (!W || !x || !out || m_rows <= 0 || k_dim <= 0) return -1;
    @autoreleasepool {
        // Stream-less host-pointer reference path → GPU 0 + the cached queue
        // and pipeline. (The hot path is the device-resident packed kernels,
        // Phase 1b; this entry is the parity/smoke establisher.)
        id<MTLDevice> dev = mlx_device_at(0);
        if (dev == nil) { g_rsl_mlx_errors++; return -1; }
        id<MTLComputePipelineState> pso = mlx_matvec_pso(dev);
        if (pso == nil) return -1;  // error already latched by mlx_matvec_pso
        id<MTLCommandQueue> q = mlx_default_queue(dev);
        if (q == nil) { g_rsl_mlx_errors++; return -1; }

        const NSUInteger wbytes = (NSUInteger)m_rows * (NSUInteger)k_dim * sizeof(float);
        const NSUInteger xbytes = (NSUInteger)k_dim * sizeof(float);
        const NSUInteger obytes = (NSUInteger)m_rows * sizeof(float);
        // Arbitrary Rust-slice host pointers are not page-aligned MTLBuffers, so
        // we stage W/x into fresh StorageModeShared buffers (on unified memory
        // that memcpy is the only copy — no separate H2D blit) and read the
        // result straight back out of the output buffer's contents.
        id<MTLBuffer> bW = [dev newBufferWithBytes:W length:wbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX = [dev newBufferWithBytes:x length:xbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bO = [dev newBufferWithLength:obytes options:MTLResourceStorageModeShared];
        if (bW == nil || bX == nil || bO == nil) { g_rsl_mlx_errors++; return -1; }

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bW offset:0 atIndex:0];
        [enc setBuffer:bX offset:0 atIndex:1];
        [enc setBuffer:bO offset:0 atIndex:2];
        int K = k_dim;
        [enc setBytes:&K length:sizeof(int) atIndex:3];
        // One 32-lane threadgroup (== one SIMD-group on Apple GPUs) per output
        // row; the kernel strides K across lanes and simd_sum-reduces. The grid
        // is exactly M threadgroups, so threadgroup_position_in_grid IS the row
        // and no bounds check is needed in the shader.
        MTLSize grid = MTLSizeMake((NSUInteger)m_rows, 1, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];  // Phase 1a runs synchronously
        if (cb.status == MTLCommandBufferStatusError) { g_rsl_mlx_errors++; return -1; }
        std::memcpy(out, [bO contents], (size_t)obytes);
        return 0;
    }
#else
    (void)W; (void)x; (void)out; (void)m_rows; (void)k_dim;
    return -1;
#endif
}

// P17: Gated-DeltaNet chunked-prefill recurrence over all V-heads (host-copy).
// WRITE-BLIND Metal mirror of the SYCL/CUDA `delta_net_chunk` kernels. Two
// compute encoders in ONE command buffer (ordered): phase 1 builds every
// (head,chunk) plan into a private scratch buffer; phase 2 threads the
// recurrent state through the chunk boundaries. Head-major host layouts; `state`
// in/out. Validated vs the CPU chunked reference by `doctor --metal-parity`.
extern "C" int rsl_mlx_delta_net_chunk_f32(const float *q, const float *k, const float *v,
                                           const float *g, const float *beta, float *state,
                                           float *out, int n_heads, int seq_len,
                                           int head_qk_dim, int head_v_dim, int chunk_len) {
#if RSL_MLX_HAVE_METAL
    if (!q || !k || !v || !g || !beta || !state || !out) return -1;
    if (n_heads <= 0 || seq_len <= 0 || head_qk_dim <= 0 || head_v_dim <= 0) return -1;
    @autoreleasepool {
        const int H = n_heads, T = seq_len, QK = head_qk_dim, VD = head_v_dim;
        const int L0 = (chunk_len <= 0) ? 64 : chunk_len;
        const int n_chunks = (T + L0 - 1) / L0;
        id<MTLDevice> dev = mlx_device_at(0);
        if (dev == nil) { g_rsl_mlx_errors++; return -1; }
        id<MTLComputePipelineState> pso1 = mlx_pipeline(dev, @"rsl_mlx_delta_net_chunk_phase1_kernel");
        id<MTLComputePipelineState> pso2 = mlx_pipeline(dev, @"rsl_mlx_delta_net_chunk_phase2_kernel");
        if (pso1 == nil || pso2 == nil) return -1; // error already latched
        id<MTLCommandQueue> cq = mlx_default_queue(dev);
        if (cq == nil) { g_rsl_mlx_errors++; return -1; }

        const size_t plan_stride = (size_t)L0 + 2u*(size_t)L0*VD + 4u*(size_t)L0*QK + 1u;
        const size_t fold_stride = (size_t)L0*VD + 3u*(size_t)VD;
        const NSUInteger nq = (NSUInteger)H*(NSUInteger)T*(NSUInteger)QK*sizeof(float);
        const NSUInteger nv = (NSUInteger)H*(NSUInteger)T*(NSUInteger)VD*sizeof(float);
        const NSUInteger ng = (NSUInteger)H*(NSUInteger)T*sizeof(float);
        const NSUInteger ns = (NSUInteger)H*(NSUInteger)QK*(NSUInteger)VD*sizeof(float);
        const NSUInteger nplans = (NSUInteger)((size_t)H*n_chunks*plan_stride)*sizeof(float);
        const NSUInteger nfold = (NSUInteger)((size_t)H*fold_stride)*sizeof(float);

        id<MTLBuffer> bQ = [dev newBufferWithBytes:q length:nq options:MTLResourceStorageModeShared];
        id<MTLBuffer> bK = [dev newBufferWithBytes:k length:nq options:MTLResourceStorageModeShared];
        id<MTLBuffer> bV = [dev newBufferWithBytes:v length:nv options:MTLResourceStorageModeShared];
        id<MTLBuffer> bG = [dev newBufferWithBytes:g length:ng options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [dev newBufferWithBytes:beta length:ng options:MTLResourceStorageModeShared];
        id<MTLBuffer> bS = [dev newBufferWithBytes:state length:ns options:MTLResourceStorageModeShared];
        id<MTLBuffer> bO = [dev newBufferWithLength:nv options:MTLResourceStorageModeShared];
        id<MTLBuffer> bP = [dev newBufferWithLength:nplans options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bF = [dev newBufferWithLength:nfold options:MTLResourceStorageModePrivate];
        if (bQ==nil||bK==nil||bV==nil||bG==nil||bB==nil||bS==nil||bO==nil||bP==nil||bF==nil) {
            g_rsl_mlx_errors++; return -1;
        }

        int H_=H,T_=T,QK_=QK,VD_=VD,L0_=L0,NC_=n_chunks;
        id<MTLCommandBuffer> cb = [cq commandBuffer];
        // Phase 1 — one thread per (head, chunk).
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso1];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bK offset:0 atIndex:1];
            [enc setBuffer:bV offset:0 atIndex:2];
            [enc setBuffer:bG offset:0 atIndex:3];
            [enc setBuffer:bB offset:0 atIndex:4];
            [enc setBuffer:bP offset:0 atIndex:5];
            [enc setBytes:&H_ length:sizeof(int) atIndex:6];
            [enc setBytes:&T_ length:sizeof(int) atIndex:7];
            [enc setBytes:&QK_ length:sizeof(int) atIndex:8];
            [enc setBytes:&VD_ length:sizeof(int) atIndex:9];
            [enc setBytes:&L0_ length:sizeof(int) atIndex:10];
            [enc setBytes:&NC_ length:sizeof(int) atIndex:11];
            NSUInteger total1 = (NSUInteger)H * (NSUInteger)n_chunks;
            NSUInteger tpg1 = total1 < 64 ? total1 : 64;
            [enc dispatchThreads:MTLSizeMake(total1,1,1) threadsPerThreadgroup:MTLSizeMake(tpg1,1,1)];
            [enc endEncoding];
        }
        // Phase 2 — one thread per head; same command buffer ⇒ ordered after phase 1.
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso2];
            [enc setBuffer:bS offset:0 atIndex:0];
            [enc setBuffer:bO offset:0 atIndex:1];
            [enc setBuffer:bP offset:0 atIndex:2];
            [enc setBuffer:bF offset:0 atIndex:3];
            [enc setBytes:&H_ length:sizeof(int) atIndex:4];
            [enc setBytes:&T_ length:sizeof(int) atIndex:5];
            [enc setBytes:&QK_ length:sizeof(int) atIndex:6];
            [enc setBytes:&VD_ length:sizeof(int) atIndex:7];
            [enc setBytes:&L0_ length:sizeof(int) atIndex:8];
            [enc setBytes:&NC_ length:sizeof(int) atIndex:9];
            NSUInteger total2 = (NSUInteger)H;
            NSUInteger tpg2 = total2 < 64 ? total2 : 64;
            [enc dispatchThreads:MTLSizeMake(total2,1,1) threadsPerThreadgroup:MTLSizeMake(tpg2,1,1)];
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) { g_rsl_mlx_errors++; return -1; }
        std::memcpy(out, [bO contents], (size_t)nv);
        std::memcpy(state, [bS contents], (size_t)ns);
        return 0;
    }
#else
    (void)q;(void)k;(void)v;(void)g;(void)beta;(void)state;(void)out;
    (void)n_heads;(void)seq_len;(void)head_qk_dim;(void)head_v_dim;(void)chunk_len;
    return -1;
#endif
}

// ---- Stream / device-buffer lifecycle ---------------------------------
//
// A stream owns the device it is bound to + a fresh MTLCommandQueue (the MLX
// analogue of the CUDA/SYCL stream). It is driven from one owning worker
// thread (src/lib.rs marks MlxStream Send-but-not-Sync), so no per-stream
// locking is needed here. A "device buffer" is a StorageModeShared MTLBuffer
// whose `.contents` pointer is handed to Rust and tracked in the global
// registry (above) so free()/resolve() can recover the owning MTLBuffer.
// (`struct rsl_mlx_stream` itself is defined near the top of the file, ahead
// of mlx_run, its first user.)

extern "C" rsl_mlx_stream *rsl_mlx_stream_create(int device_index) {
#if RSL_MLX_HAVE_METAL
    @autoreleasepool {
        id<MTLDevice> dev = mlx_device_at(device_index);
        if (dev == nil) return nullptr;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) return nullptr;
        rsl_mlx_stream *s = new (std::nothrow) rsl_mlx_stream();
        if (s == nullptr) return nullptr;
        s->device = dev;  // ARC retains into the strong members
        s->queue = q;
        s->device_index = device_index;
        return s;
    }
#else
    (void)device_index;
    return nullptr;
#endif
}

extern "C" void rsl_mlx_stream_destroy(rsl_mlx_stream *s) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr) return;
    // Prefill buffers committed and not waited may still write memory the caller is about
    // to free (the K / V slabs a chained block was handed): let them finish first.
    if (s->pf_out != nil) {
        for (id<MTLCommandBuffer> cb in s->pf_out) [cb waitUntilCompleted];
    }
    delete s;  // dtor ARC-releases device + queue
#else
    (void)s;
#endif
}

extern "C" void *rsl_mlx_malloc_device(rsl_mlx_stream *s,
                                       unsigned long long n_bytes) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || n_bytes == 0) return nullptr;
    @autoreleasepool {
        // StorageModeShared: CPU+GPU coherent, zero-copy on Apple's unified
        // memory. `.contents` is the host-addressable base we return as the
        // "device pointer".
        id<MTLBuffer> buf = [s->device newBufferWithLength:(NSUInteger)n_bytes
                                                   options:MTLResourceStorageModeShared];
        if (buf == nil) { g_rsl_mlx_errors++; return nullptr; }
        void *base = [buf contents];
        mlx_registry_insert(base, buf, (size_t)n_bytes);
        return base;
    }
#else
    (void)s; (void)n_bytes;
    return nullptr;
#endif
}

extern "C" void *rsl_mlx_malloc_from_host(rsl_mlx_stream *s, const void *src,
                                          unsigned long long n_bytes) {
#if RSL_MLX_HAVE_METAL
    void *base = rsl_mlx_malloc_device(s, n_bytes);
    if (base == nullptr) return nullptr;
    // Shared storage → the upload is a plain memcpy into the buffer's own
    // bytes. (`src` may be NULL to leave the buffer uninitialized.)
    if (src && n_bytes) std::memcpy(base, src, (size_t)n_bytes);
    return base;
#else
    (void)s; (void)src; (void)n_bytes;
    return nullptr;
#endif
}

extern "C" void rsl_mlx_free(rsl_mlx_stream *s, void *dev_ptr) {
#if RSL_MLX_HAVE_METAL
    (void)s;  // buffers are owned by the global registry, not the stream
    if (dev_ptr == nullptr) return;
    mlx_registry_remove(dev_ptr);  // finds the owning MTLBuffer + ARC-releases it
#else
    (void)s; (void)dev_ptr;
#endif
}

// Make host bytes [ptr, ptr + len) of a mapped file [map_base, map_base + map_len)
// bindable by every kernel WITHOUT a copy: a no-copy shared MTLBuffer over the
// mapping's pages (newBufferWithBytesNoCopy — page-aligned start and length), entered
// in the registry so mlx_resolve finds ptr inside it. The whole mapping is one buffer
// where it fits the device's maxBufferLength, else a window of that length from ptr's
// page (a later weight past its end gets a window of its own; the resolver takes the
// span reaching furthest). Every copy-path weight was a second copy of the model in
// the same unified memory. `keepalive` (the mapping's owner) is ALWAYS consumed:
// `release(keepalive)` runs when the buffer is deallocated — after the last command
// buffer holding it completes, so the pages outlive every GPU read — or at once on
// failure. Returns the wrap's base (free it with rsl_mlx_free) and its length in
// *out_len, NULL on failure.
extern "C" void *rsl_mlx_wrap_host(rsl_mlx_stream *s, const void *map_base,
                                   unsigned long long map_len, const void *ptr,
                                   unsigned long long len, void *keepalive,
                                   void (*release)(void *), unsigned long long *out_len) {
#if RSL_MLX_HAVE_METAL
    auto fail = [&]() -> void * {
        if (release) release(keepalive);
        return nullptr;
    };
    if (s == nullptr || map_base == nullptr || ptr == nullptr || len == 0) return fail();
    const uintptr_t page = (uintptr_t)getpagesize();
    const uintptr_t mb = (uintptr_t)map_base & ~(page - 1);
    const uintptr_t me = ((uintptr_t)map_base + (uintptr_t)map_len + page - 1) & ~(page - 1);
    const uintptr_t p0 = (uintptr_t)ptr, p1 = p0 + (uintptr_t)len;
    if (p0 < (uintptr_t)map_base || p1 > (uintptr_t)map_base + (uintptr_t)map_len) return fail();
    const uintptr_t max_len = (uintptr_t)[s->device maxBufferLength] & ~(page - 1);
    uintptr_t w0 = mb, w1 = me;
    if (w1 - w0 > max_len) {
        w0 = p0 & ~(page - 1);
        w1 = std::min(me, w0 + max_len);
        if (p1 > w1) return fail();  // a weight longer than one buffer can be
    }
    @autoreleasepool {
        void (^dealloc)(void *, NSUInteger) = nil;
        if (release) {
            void *ka = keepalive;
            void (*rel)(void *) = release;
            dealloc = ^(void *, NSUInteger) { rel(ka); };
        }
        id<MTLBuffer> buf = [s->device newBufferWithBytesNoCopy:(void *)w0
                                                         length:(NSUInteger)(w1 - w0)
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:dealloc];
        if (buf == nil) return fail();  // no buffer: the deallocator never runs
        mlx_registry_insert((void *)w0, buf, (size_t)(w1 - w0));
        if (out_len) *out_len = (unsigned long long)(w1 - w0);
        return (void *)w0;
    }
#else
    (void)s; (void)map_base; (void)map_len; (void)ptr; (void)len; (void)out_len;
    if (release) release(keepalive);
    return nullptr;
#endif
}

// `n_bytes` of fresh anonymous pages (zero until written, resident only once touched) the
// GPU binds IN PLACE: one no-copy shared buffer over them, entered in the registry (so every
// kernel resolves a pointer into them), unmapped by its deallocator once the last command
// buffer holding it completes. The host K/V cache's slabs on unified memory: the Metal blocks
// attend over them directly where they kept f32 mirrors of their own beside them. Free with
// rsl_mlx_free. NULL off Apple or on failure.
extern "C" void *rsl_mlx_host_alloc(int device_index, unsigned long long n_bytes) {
#if RSL_MLX_HAVE_METAL
    if (n_bytes == 0) return nullptr;
    @autoreleasepool {
        id<MTLDevice> dev = mlx_device_at(device_index);
        if (dev == nil) return nullptr;
        const size_t page = (size_t)getpagesize();
        const size_t len = ((size_t)n_bytes + page - 1) & ~(page - 1);
        if (len > (size_t)[dev maxBufferLength]) return nullptr;
        void *p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) return nullptr;
        id<MTLBuffer> buf =
            [dev newBufferWithBytesNoCopy:p
                                   length:(NSUInteger)len
                                  options:MTLResourceStorageModeShared
                              deallocator:^(void *ptr, NSUInteger n) { munmap(ptr, (size_t)n); }];
        if (buf == nil) {
            munmap(p, len);
            return nullptr;
        }
        mlx_registry_insert(p, buf, len);
        return p;
    }
#else
    (void)device_index; (void)n_bytes;
    return nullptr;
#endif
}

extern "C" int rsl_mlx_memcpy_h2d(rsl_mlx_stream *s, void *dst_dev,
                                  const void *src_host,
                                  unsigned long long n_bytes) {
    (void)s;
    // On unified memory this is a plain host memcpy: dst_dev is a shared
    // MTLBuffer's contents pointer (possibly base+offset — the Rust wrapper
    // does the offset arithmetic, and because the pointer is the true host
    // address the offset is already honored, no blit or registry lookup).
    if (dst_dev && src_host && n_bytes) std::memcpy(dst_dev, src_host, (size_t)n_bytes);
    return 0;
}

extern "C" int rsl_mlx_memcpy_d2h(rsl_mlx_stream *s, void *dst_host,
                                  const void *src_dev,
                                  unsigned long long n_bytes) {
    (void)s;
    if (dst_host && src_dev && n_bytes) std::memcpy(dst_host, src_dev, (size_t)n_bytes);
    return 0;
}

// ---- Kernels ----------------------------------------------------------
//
// All kernel entry points below are Phase-1 TODO. They return -1 in Phase 0
// (never reached while device_count()==0). Phase 1 replaces each body with a
// Metal compute dispatch (or an mlx-c op) that is a byte-exact port of the
// CPU reference, matched by the parity harness. The `RSL_MLX_STUB_KERNEL`
// macro collapses the boilerplate no-op body for the many signatures.

#define RSL_MLX_STUB_KERNEL { return -1; }

// PTQ1_0 (Bonsai ternary, 128-wide) + Prism Hadamard — LIVE.
extern "C" int rsl_mlx_matvec_ptq1_0_packed_f32(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K) {
#if RSL_MLX_HAVE_METAL
    return mlx_packed_matvec_align(s, @"rsl_mlx_matvec_ptq1_0_packed_f32_kernel", w, x, out, M, K, 1, 128);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K; return -1;
#endif
}
extern "C" int rsl_mlx_matvec_ptq1_0_packed_f32_batched(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K, int N) {
#if RSL_MLX_HAVE_METAL
    return mlx_packed_matvec_align(s, @"rsl_mlx_matvec_ptq1_0_packed_f32_kernel", w, x, out, M, K, N, 128);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K;(void)N; return -1;
#endif
}
extern "C" int rsl_mlx_hadamard_forward(rsl_mlx_stream *s, const float *x,
    const float *signs, float *out, int n_elems, int block) {
#if RSL_MLX_HAVE_METAL
    if (!s || !x || !signs || !out || n_elems <= 0 || block <= 0) return -1;
    // block: power of two <= 4096 (the kernel's threadgroup slm) dividing n_elems.
    if (block > 4096 || (block & (block - 1)) != 0 || (n_elems % block) != 0) return -1;
    size_t ox = 0, osg = 0, oo = 0;
    id<MTLBuffer> bx = mlx_resolve(x, &ox);
    id<MTLBuffer> bsg = mlx_resolve(signs, &osg);
    id<MTLBuffer> bo = mlx_resolve(out, &oo);
    if (bx == nil || bsg == nil || bo == nil) { g_rsl_mlx_errors++; return -1; }
    int ne = n_elems, blk = block;
    const NSUInteger lws = block < 256 ? (NSUInteger)block : 256;
    MTLSize grid = MTLSizeMake((NSUInteger)(n_elems / block), 1, 1);
    MTLSize tpg = MTLSizeMake(lws, 1, 1);
    return mlx_run(s, @"rsl_mlx_hadamard_forward_kernel", grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bx offset:ox atIndex:0];
        [enc setBuffer:bsg offset:osg atIndex:1];
        [enc setBuffer:bo offset:oo atIndex:2];
        [enc setBytes:&ne length:sizeof(int) atIndex:3];
        [enc setBytes:&blk length:sizeof(int) atIndex:4];
    });
#else
    (void)s;(void)x;(void)signs;(void)out;(void)n_elems;(void)block; return -1;
#endif
}

// B2 (Kindi rmsfold): device-resident RMSNorm on device pointers — dispatches
// the SAME rsl_mlx_rmsnorm_f32_kernel as the host-slice rsl_mlx_rmsnorm_f32, but
// on caller-owned device buffers (no internal alloc/copy), so the result stays
// resident for the Hadamard + matvec that follow. One 32-lane threadgroup (==
// one SIMD-group) per row; lanes stride d and simd_sum the sum of squares.
extern "C" int rsl_mlx_rmsnorm_dev(rsl_mlx_stream *s, const float *x_dev,
    const float *w_dev, float *y_dev, int n_rows, int d, float eps) {
#if RSL_MLX_HAVE_METAL
    if (!s || !x_dev || !w_dev || !y_dev || n_rows <= 0 || d <= 0) return -1;
    size_t ox = 0, ow = 0, oy = 0;
    id<MTLBuffer> bx = mlx_resolve(x_dev, &ox);
    id<MTLBuffer> bw = mlx_resolve(w_dev, &ow);
    id<MTLBuffer> by = mlx_resolve(y_dev, &oy);
    if (bx == nil || bw == nil || by == nil) { g_rsl_mlx_errors++; return -1; }
    int dd = d;
    float ee = eps;
    MTLSize grid = MTLSizeMake((NSUInteger)n_rows, 1, 1);
    MTLSize tpg = MTLSizeMake(32, 1, 1);
    return mlx_run(s, @"rsl_mlx_rmsnorm_f32_kernel", grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bx offset:ox atIndex:0];
        [enc setBuffer:bw offset:ow atIndex:1];
        [enc setBuffer:by offset:oy atIndex:2];
        [enc setBytes:&dd length:sizeof(int) atIndex:3];
        [enc setBytes:&ee length:sizeof(float) atIndex:4];
    });
#else
    (void)s;(void)x_dev;(void)w_dev;(void)y_dev;(void)n_rows;(void)d;(void)eps; return -1;
#endif
}

// Packed-quant matvecs (single + batched). TODO(phase1): one Metal kernel
// per quant; the on-device dequant math ports byte-exact from the CPU
// reference (rustllama-kernels-cpu) and the SYCL/CUDA kernels. The
// codebook/grid tables the IQ quants need (IQ1S/IQ2*/IQ3* grids +
// KSIGNS/KMASK) should be staged into `.metal` constants by build.rs, the
// same way the SYCL/CUDA builds emit `iq_grids*.inl`.
#define RSL_MLX_DEFINE_PACKED(NAME)                                           \
    extern "C" int rsl_mlx_##NAME(rsl_mlx_stream *s, const void *w,           \
        const float *x, float *out, int M, int K)                             \
        { (void)s;(void)w;(void)x;(void)out;(void)M;(void)K; RSL_MLX_STUB_KERNEL } \
    extern "C" int rsl_mlx_##NAME##_batched(rsl_mlx_stream *s, const void *w, \
        const float *x, float *out, int M, int K, int N)                      \
        { (void)s;(void)w;(void)x;(void)out;(void)M;(void)K;(void)N; RSL_MLX_STUB_KERNEL }
// NOTE: the full K-quant family (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K) + Q8_0/Q4_0
// (and their batched forms) are IMPLEMENTED below (real Metal dispatch), so
// they are omitted from this inert-stub list.
// (All packed quants are now implemented below — the IQ-grid family via the
// RSL_MLX_K256 macro. This inert-stub list is intentionally empty.)
#undef RSL_MLX_DEFINE_PACKED

// --- Q8_0 / Q4_0 packed matvec: LIVE (Metal dispatch via mlx_packed_matvec) ---
// The two simplest GGUF quants (32-wide blocks, no 6-bit scale unpack / grid
// tables), ported byte-exact from rsl_matvec_{q8_0,q4_0}_packed_f32_usm. They
// establish the "dequant W's block layout in the matvec inner loop" pattern the
// remaining packed quants above specialize.
extern "C" int rsl_mlx_matvec_q8_0_packed_f32(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K) {
#if RSL_MLX_HAVE_METAL
    return mlx_packed_matvec(s, @"rsl_mlx_matvec_q8_0_packed_f32_kernel", w, x, out, M, K, 1);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K; return -1;
#endif
}
extern "C" int rsl_mlx_matvec_q8_0_packed_f32_batched(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K, int N) {
#if RSL_MLX_HAVE_METAL
    return mlx_packed_matvec(s, @"rsl_mlx_matvec_q8_0_packed_f32_kernel", w, x, out, M, K, N);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K;(void)N; return -1;
#endif
}
extern "C" int rsl_mlx_matvec_q4_0_packed_f32(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K) {
#if RSL_MLX_HAVE_METAL
    return mlx_packed_matvec(s, @"rsl_mlx_matvec_q4_0_packed_f32_kernel", w, x, out, M, K, 1);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K; return -1;
#endif
}
extern "C" int rsl_mlx_matvec_q4_0_packed_f32_batched(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K, int N) {
#if RSL_MLX_HAVE_METAL
    return mlx_packed_matvec(s, @"rsl_mlx_matvec_q4_0_packed_f32_kernel", w, x, out, M, K, N);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K;(void)N; return -1;
#endif
}

// --- Q4_K / Q6_K packed matvec: LIVE. K-quant super-blocks (256-wide), so they
// add a K % 256 guard on top of the shared mlx_packed_matvec dispatch. Ported
// byte-exact from rsl_matvec_{q4_k,q6_k}_packed_f32_usm (6-bit scale unpack /
// ql+qh 6-bit layout). ---
extern "C" int rsl_mlx_matvec_q4_k_packed_f32(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K) {
#if RSL_MLX_HAVE_METAL
    if ((K % 256) != 0) return -1;
    return mlx_packed_matvec(s, @"rsl_mlx_matvec_q4_k_packed_f32_kernel", w, x, out, M, K, 1);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K; return -1;
#endif
}
extern "C" int rsl_mlx_matvec_q4_k_packed_f32_batched(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K, int N) {
#if RSL_MLX_HAVE_METAL
    if ((K % 256) != 0) return -1;
    return mlx_packed_matvec(s, @"rsl_mlx_matvec_q4_k_packed_f32_kernel", w, x, out, M, K, N);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K;(void)N; return -1;
#endif
}
extern "C" int rsl_mlx_matvec_q6_k_packed_f32(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K) {
#if RSL_MLX_HAVE_METAL
    if ((K % 256) != 0) return -1;
    return mlx_packed_matvec(s, @"rsl_mlx_matvec_q6_k_packed_f32_kernel", w, x, out, M, K, 1);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K; return -1;
#endif
}
extern "C" int rsl_mlx_matvec_q6_k_packed_f32_batched(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K, int N) {
#if RSL_MLX_HAVE_METAL
    if ((K % 256) != 0) return -1;
    return mlx_packed_matvec(s, @"rsl_mlx_matvec_q6_k_packed_f32_kernel", w, x, out, M, K, N);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K;(void)N; return -1;
#endif
}

// --- Q5_K / Q2_K / Q3_K / Q8_K packed matvec: LIVE. Completes the K-quant
// family on Metal; same 256-wide super-block K%256 guard + shared
// mlx_packed_matvec dispatch as Q4_K/Q6_K, ported byte-exact from the
// rsl_matvec_{q5_k,q2_k,q3_k,q8_k}_packed_f32_usm SYCL refs. ---
#if RSL_MLX_HAVE_METAL
#define RSL_MLX_KQUANT(NAME, KERNEL)                                               \
    extern "C" int rsl_mlx_##NAME(rsl_mlx_stream *s, const void *w,                \
        const float *x, float *out, int M, int K) {                               \
        if ((K % 256) != 0) return -1;                                            \
        return mlx_packed_matvec(s, @KERNEL, w, x, out, M, K, 1);                  \
    }                                                                              \
    extern "C" int rsl_mlx_##NAME##_batched(rsl_mlx_stream *s, const void *w,      \
        const float *x, float *out, int M, int K, int N) {                        \
        if ((K % 256) != 0) return -1;                                            \
        return mlx_packed_matvec(s, @KERNEL, w, x, out, M, K, N);                  \
    }
#else
#define RSL_MLX_KQUANT(NAME, KERNEL)                                               \
    extern "C" int rsl_mlx_##NAME(rsl_mlx_stream *s, const void *w,                \
        const float *x, float *out, int M, int K)                                 \
        { (void)s;(void)w;(void)x;(void)out;(void)M;(void)K; return -1; }          \
    extern "C" int rsl_mlx_##NAME##_batched(rsl_mlx_stream *s, const void *w,      \
        const float *x, float *out, int M, int K, int N)                          \
        { (void)s;(void)w;(void)x;(void)out;(void)M;(void)K;(void)N; return -1; }
#endif
RSL_MLX_KQUANT(matvec_q5_k_packed_f32, "rsl_mlx_matvec_q5_k_packed_f32_kernel")
RSL_MLX_KQUANT(matvec_q2_k_packed_f32, "rsl_mlx_matvec_q2_k_packed_f32_kernel")
RSL_MLX_KQUANT(matvec_q3_k_packed_f32, "rsl_mlx_matvec_q3_k_packed_f32_kernel")
RSL_MLX_KQUANT(matvec_q8_k_packed_f32, "rsl_mlx_matvec_q8_k_packed_f32_kernel")
#undef RSL_MLX_KQUANT

// --- Q5_0 / Q4_1 / Q5_1 packed matvec: LIVE. Simple 32-wide blocks (K%32 via
// mlx_packed_matvec), ported byte-exact from the SYCL refs. The RSL_MLX_SIMPLE32
// macro is reused by other 32-wide quants (IQ4_NL, MXFP4/6/8) as they land. ---
#if RSL_MLX_HAVE_METAL
#define RSL_MLX_SIMPLE32(NAME, KERNEL)                                             \
    extern "C" int rsl_mlx_##NAME(rsl_mlx_stream *s, const void *w,                \
        const float *x, float *out, int M, int K)                                 \
        { return mlx_packed_matvec(s, @KERNEL, w, x, out, M, K, 1); }              \
    extern "C" int rsl_mlx_##NAME##_batched(rsl_mlx_stream *s, const void *w,      \
        const float *x, float *out, int M, int K, int N)                          \
        { return mlx_packed_matvec(s, @KERNEL, w, x, out, M, K, N); }
#else
#define RSL_MLX_SIMPLE32(NAME, KERNEL)                                             \
    extern "C" int rsl_mlx_##NAME(rsl_mlx_stream *s, const void *w,                \
        const float *x, float *out, int M, int K)                                 \
        { (void)s;(void)w;(void)x;(void)out;(void)M;(void)K; return -1; }          \
    extern "C" int rsl_mlx_##NAME##_batched(rsl_mlx_stream *s, const void *w,      \
        const float *x, float *out, int M, int K, int N)                          \
        { (void)s;(void)w;(void)x;(void)out;(void)M;(void)K;(void)N; return -1; }
#endif
RSL_MLX_SIMPLE32(matvec_q5_0_packed_f32, "rsl_mlx_matvec_q5_0_packed_f32_kernel")
RSL_MLX_SIMPLE32(matvec_q4_1_packed_f32, "rsl_mlx_matvec_q4_1_packed_f32_kernel")
RSL_MLX_SIMPLE32(matvec_q5_1_packed_f32, "rsl_mlx_matvec_q5_1_packed_f32_kernel")
// IQ4_NL is a 32-wide codebook quant → the same simple path; IQ4_XS is 256-wide
// (below).
RSL_MLX_SIMPLE32(matvec_iq4_nl_packed_f32, "rsl_mlx_matvec_iq4_nl_packed_f32_kernel")

// IQ4_XS: 256-wide codebook quant — K % 256 guard + shared dispatch.
extern "C" int rsl_mlx_matvec_iq4_xs_packed_f32(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K) {
#if RSL_MLX_HAVE_METAL
    if ((K % 256) != 0) return -1;
    return mlx_packed_matvec(s, @"rsl_mlx_matvec_iq4_xs_packed_f32_kernel", w, x, out, M, K, 1);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K; return -1;
#endif
}
extern "C" int rsl_mlx_matvec_iq4_xs_packed_f32_batched(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K, int N) {
#if RSL_MLX_HAVE_METAL
    if ((K % 256) != 0) return -1;
    return mlx_packed_matvec(s, @"rsl_mlx_matvec_iq4_xs_packed_f32_kernel", w, x, out, M, K, N);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K;(void)N; return -1;
#endif
}

// --- MXFP4/6/8 (32-wide, E8M0 scale) via SIMPLE32; NVFP4 (16-wide, E4M3 scale)
// needs K%16 so it uses mlx_packed_matvec_align(…, 16). Ported byte-exact from
// the rsl_matvec_{mxfp4,mxfp6,mxfp8,nvfp4}_packed_f32_usm SYCL refs. ---
RSL_MLX_SIMPLE32(matvec_mxfp4_packed_f32, "rsl_mlx_matvec_mxfp4_packed_f32_kernel")
RSL_MLX_SIMPLE32(matvec_mxfp6_packed_f32, "rsl_mlx_matvec_mxfp6_packed_f32_kernel")
RSL_MLX_SIMPLE32(matvec_mxfp8_packed_f32, "rsl_mlx_matvec_mxfp8_packed_f32_kernel")

extern "C" int rsl_mlx_matvec_nvfp4_packed_f32(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K) {
#if RSL_MLX_HAVE_METAL
    return mlx_packed_matvec_align(s, @"rsl_mlx_matvec_nvfp4_packed_f32_kernel", w, x, out, M, K, 1, 16);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K; return -1;
#endif
}
extern "C" int rsl_mlx_matvec_nvfp4_packed_f32_batched(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K, int N) {
#if RSL_MLX_HAVE_METAL
    return mlx_packed_matvec_align(s, @"rsl_mlx_matvec_nvfp4_packed_f32_kernel", w, x, out, M, K, N, 16);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K;(void)N; return -1;
#endif
}

// PQ2_0 (PrismML Bonsai 2-bit): 128-wide super-block, K % 128.
extern "C" int rsl_mlx_matvec_pq2_0_packed_f32(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K) {
#if RSL_MLX_HAVE_METAL
    return mlx_packed_matvec_align(s, @"rsl_mlx_matvec_pq2_0_packed_f32_kernel", w, x, out, M, K, 1, 128);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K; return -1;
#endif
}
extern "C" int rsl_mlx_matvec_pq2_0_packed_f32_batched(rsl_mlx_stream *s, const void *w,
    const float *x, float *out, int M, int K, int N) {
#if RSL_MLX_HAVE_METAL
    return mlx_packed_matvec_align(s, @"rsl_mlx_matvec_pq2_0_packed_f32_kernel", w, x, out, M, K, N, 128);
#else
    (void)s;(void)w;(void)x;(void)out;(void)M;(void)K;(void)N; return -1;
#endif
}

// --- IQ-grid quants (IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S): LIVE.
// All 256-wide codebook quants using the build.rs-staged IQ grids + KSIGNS/
// KMASK Metal constants; ported byte-exact from the SYCL refs. K%256. ---
#if RSL_MLX_HAVE_METAL
#define RSL_MLX_K256(NAME, KERNEL)                                                \
    extern "C" int rsl_mlx_##NAME(rsl_mlx_stream *s, const void *w,                \
        const float *x, float *out, int M, int K)                                 \
        { return mlx_packed_matvec_align(s, @KERNEL, w, x, out, M, K, 1, 256); }   \
    extern "C" int rsl_mlx_##NAME##_batched(rsl_mlx_stream *s, const void *w,      \
        const float *x, float *out, int M, int K, int N)                          \
        { return mlx_packed_matvec_align(s, @KERNEL, w, x, out, M, K, N, 256); }
#else
#define RSL_MLX_K256(NAME, KERNEL)                                                \
    extern "C" int rsl_mlx_##NAME(rsl_mlx_stream *s, const void *w,                \
        const float *x, float *out, int M, int K)                                 \
        { (void)s;(void)w;(void)x;(void)out;(void)M;(void)K; return -1; }          \
    extern "C" int rsl_mlx_##NAME##_batched(rsl_mlx_stream *s, const void *w,      \
        const float *x, float *out, int M, int K, int N)                          \
        { (void)s;(void)w;(void)x;(void)out;(void)M;(void)K;(void)N; return -1; }
#endif
RSL_MLX_K256(matvec_iq2_xxs_packed_f32, "rsl_mlx_matvec_iq2_xxs_packed_f32_kernel")
RSL_MLX_K256(matvec_iq2_xs_packed_f32, "rsl_mlx_matvec_iq2_xs_packed_f32_kernel")
RSL_MLX_K256(matvec_iq2_s_packed_f32, "rsl_mlx_matvec_iq2_s_packed_f32_kernel")
RSL_MLX_K256(matvec_iq3_xxs_packed_f32, "rsl_mlx_matvec_iq3_xxs_packed_f32_kernel")
RSL_MLX_K256(matvec_iq3_s_packed_f32, "rsl_mlx_matvec_iq3_s_packed_f32_kernel")
RSL_MLX_K256(matvec_iq1_s_packed_f32, "rsl_mlx_matvec_iq1_s_packed_f32_kernel")
RSL_MLX_K256(matvec_iq1_m_packed_f32, "rsl_mlx_matvec_iq1_m_packed_f32_kernel")
#undef RSL_MLX_K256

// --- MLX affine formats MA2..MA8 (group 64, one templated kernel): LIVE. K%64. ---
#if RSL_MLX_HAVE_METAL
#define RSL_MLX_K64(NAME, KERNEL)                                                 \
    extern "C" int rsl_mlx_##NAME(rsl_mlx_stream *s, const void *w,                \
        const float *x, float *out, int M, int K)                                 \
        { return mlx_packed_matvec_align(s, @KERNEL, w, x, out, M, K, 1, 64); }    \
    extern "C" int rsl_mlx_##NAME##_batched(rsl_mlx_stream *s, const void *w,      \
        const float *x, float *out, int M, int K, int N)                          \
        { return mlx_packed_matvec_align(s, @KERNEL, w, x, out, M, K, N, 64); }
#else
#define RSL_MLX_K64(NAME, KERNEL)                                                 \
    extern "C" int rsl_mlx_##NAME(rsl_mlx_stream *s, const void *w,                \
        const float *x, float *out, int M, int K)                                 \
        { (void)s;(void)w;(void)x;(void)out;(void)M;(void)K; return -1; }          \
    extern "C" int rsl_mlx_##NAME##_batched(rsl_mlx_stream *s, const void *w,      \
        const float *x, float *out, int M, int K, int N)                          \
        { (void)s;(void)w;(void)x;(void)out;(void)M;(void)K;(void)N; return -1; }
#endif
RSL_MLX_K64(matvec_ma2_packed_f32, "rsl_mlx_matvec_ma2_packed_f32_kernel")
RSL_MLX_K64(matvec_ma3_packed_f32, "rsl_mlx_matvec_ma3_packed_f32_kernel")
RSL_MLX_K64(matvec_ma4_packed_f32, "rsl_mlx_matvec_ma4_packed_f32_kernel")
RSL_MLX_K64(matvec_ma5_packed_f32, "rsl_mlx_matvec_ma5_packed_f32_kernel")
RSL_MLX_K64(matvec_ma6_packed_f32, "rsl_mlx_matvec_ma6_packed_f32_kernel")
RSL_MLX_K64(matvec_ma8_packed_f32, "rsl_mlx_matvec_ma8_packed_f32_kernel")
#undef RSL_MLX_K64

// --- Fused gate+up matvec (decode): LIVE. One dispatch computes BOTH FFN
// projections for a single x column (gate_w·x -> gout, up_w·x -> uout),
// reusing each format's single-matvec dequant (bit-exact). K_ALIGN is the
// format's block width (32 for q8_0/iq4_nl, 128 for ptq1_0, else 256).
// Same per-function #if RSL_MLX_HAVE_METAL real / #else inert-stub structure
// as the RSL_MLX_KQUANT/K256/SIMPLE32 matvec macros above. ---
#if RSL_MLX_HAVE_METAL
#define RSL_MLX_GATE_UP_FUSED(FMT, KERNEL, KALIGN)                                 \
    extern "C" int rsl_mlx_matvec_##FMT##_packed_f32_gate_up_fused(rsl_mlx_stream *s,         \
        const void *gw, const void *uw, const float *x, float *gout, float *uout, \
        int M, int K) {                                                           \
        return mlx_gate_up_fused_align(s, @KERNEL, gw, uw, x, gout, uout,          \
                                       M, K, KALIGN);                              \
    }
#else
#define RSL_MLX_GATE_UP_FUSED(FMT, KERNEL, KALIGN)                                 \
    extern "C" int rsl_mlx_matvec_##FMT##_packed_f32_gate_up_fused(rsl_mlx_stream *s,         \
        const void *gw, const void *uw, const float *x, float *gout, float *uout, \
        int M, int K)                                                             \
        { (void)s;(void)gw;(void)uw;(void)x;(void)gout;(void)uout;(void)M;(void)K; \
          return -1; }
#endif
RSL_MLX_GATE_UP_FUSED(q8_0, "rsl_mlx_matvec_q8_0_gate_up_fused_kernel", 32)
RSL_MLX_GATE_UP_FUSED(q4_k, "rsl_mlx_matvec_q4_k_gate_up_fused_kernel", 256)
RSL_MLX_GATE_UP_FUSED(q6_k, "rsl_mlx_matvec_q6_k_gate_up_fused_kernel", 256)
RSL_MLX_GATE_UP_FUSED(q5_k, "rsl_mlx_matvec_q5_k_gate_up_fused_kernel", 256)
RSL_MLX_GATE_UP_FUSED(iq4_nl, "rsl_mlx_matvec_iq4_nl_gate_up_fused_kernel", 32)
RSL_MLX_GATE_UP_FUSED(iq4_xs, "rsl_mlx_matvec_iq4_xs_gate_up_fused_kernel", 256)
RSL_MLX_GATE_UP_FUSED(iq1_s, "rsl_mlx_matvec_iq1_s_gate_up_fused_kernel", 256)
RSL_MLX_GATE_UP_FUSED(iq1_m, "rsl_mlx_matvec_iq1_m_gate_up_fused_kernel", 256)
RSL_MLX_GATE_UP_FUSED(iq2_xxs, "rsl_mlx_matvec_iq2_xxs_gate_up_fused_kernel", 256)
RSL_MLX_GATE_UP_FUSED(iq2_xs, "rsl_mlx_matvec_iq2_xs_gate_up_fused_kernel", 256)
RSL_MLX_GATE_UP_FUSED(iq2_s, "rsl_mlx_matvec_iq2_s_gate_up_fused_kernel", 256)
RSL_MLX_GATE_UP_FUSED(iq3_xxs, "rsl_mlx_matvec_iq3_xxs_gate_up_fused_kernel", 256)
RSL_MLX_GATE_UP_FUSED(iq3_s, "rsl_mlx_matvec_iq3_s_gate_up_fused_kernel", 256)
RSL_MLX_GATE_UP_FUSED(ptq1_0, "rsl_mlx_matvec_ptq1_0_gate_up_fused_kernel", 128)
#undef RSL_MLX_GATE_UP_FUSED

// Forward-pass primitives — LIVE (device-resident Metal dispatch).
extern "C" int rsl_mlx_add_rmsnorm_f32(rsl_mlx_stream *s, float *hidden,
    const float *branch, const float *w, float *y_norm, int n_rows, int d, float eps) {
#if RSL_MLX_HAVE_METAL
    if (!s || !hidden || !branch || !w || !y_norm || n_rows <= 0 || d <= 0) return -1;
    size_t oh = 0, ob = 0, ow = 0, oy = 0;
    id<MTLBuffer> bh = mlx_resolve(hidden, &oh);
    id<MTLBuffer> bb = mlx_resolve(branch, &ob);
    id<MTLBuffer> bw = mlx_resolve(w, &ow);
    id<MTLBuffer> by = mlx_resolve(y_norm, &oy);
    if (bh == nil || bb == nil || bw == nil || by == nil) { g_rsl_mlx_errors++; return -1; }
    int dd = d;
    float ee = eps;
    MTLSize grid = MTLSizeMake((NSUInteger)n_rows, 1, 1);
    MTLSize tpg = MTLSizeMake(32, 1, 1);
    return mlx_run(s, @"rsl_mlx_add_rmsnorm_f32_kernel", grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bh offset:oh atIndex:0];
        [enc setBuffer:bb offset:ob atIndex:1];
        [enc setBuffer:bw offset:ow atIndex:2];
        [enc setBuffer:by offset:oy atIndex:3];
        [enc setBytes:&dd length:sizeof(int) atIndex:4];
        [enc setBytes:&ee length:sizeof(float) atIndex:5];
    });
#else
    (void)s;(void)hidden;(void)branch;(void)w;(void)y_norm;(void)n_rows;(void)d;(void)eps; RSL_MLX_STUB_KERNEL
#endif
}
extern "C" int rsl_mlx_rope_f32(rsl_mlx_stream *s, float *qk, int n_heads,
    int head_dim, int pos, const float *inv_freq) {
#if RSL_MLX_HAVE_METAL
    if (!s || !qk || !inv_freq || n_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0) return -1;
    size_t oq = 0, of = 0;
    id<MTLBuffer> bq = mlx_resolve(qk, &oq);
    id<MTLBuffer> bf = mlx_resolve(inv_freq, &of);
    if (bq == nil || bf == nil) { g_rsl_mlx_errors++; return -1; }
    int nh = n_heads, hd = head_dim, pp = pos, il = 0;
    const NSUInteger total = (NSUInteger)n_heads * (NSUInteger)(head_dim / 2);
    const NSUInteger tg = 256;
    MTLSize grid = MTLSizeMake((total + tg - 1) / tg, 1, 1);
    MTLSize tpg = MTLSizeMake(tg, 1, 1);
    return mlx_run(s, @"rsl_mlx_rope_f32_kernel", grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bq offset:oq atIndex:0];
        [enc setBuffer:bf offset:of atIndex:1];
        [enc setBytes:&nh length:sizeof(int) atIndex:2];
        [enc setBytes:&hd length:sizeof(int) atIndex:3];
        [enc setBytes:&pp length:sizeof(int) atIndex:4];
        [enc setBytes:&il length:sizeof(int) atIndex:5];
    });
#else
    (void)s;(void)qk;(void)n_heads;(void)head_dim;(void)pos;(void)inv_freq; RSL_MLX_STUB_KERNEL
#endif
}
extern "C" int rsl_mlx_silu_mul_f32(rsl_mlx_stream *s, const float *x,
    const float *y, float *out, int n) {
#if RSL_MLX_HAVE_METAL
    if (!s || !x || !y || !out || n <= 0) return -1;
    size_t ox = 0, oy = 0, oo = 0;
    id<MTLBuffer> bx = mlx_resolve(x, &ox);
    id<MTLBuffer> by = mlx_resolve(y, &oy);
    id<MTLBuffer> bo = mlx_resolve(out, &oo);
    if (bx == nil || by == nil || bo == nil) { g_rsl_mlx_errors++; return -1; }
    int nn = n;
    const NSUInteger tg = 256;
    MTLSize grid = MTLSizeMake(((NSUInteger)n + tg - 1) / tg, 1, 1);
    MTLSize tpg = MTLSizeMake(tg, 1, 1);
    return mlx_run(s, @"rsl_mlx_silu_mul_f32_kernel", grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bx offset:ox atIndex:0];
        [enc setBuffer:by offset:oy atIndex:1];
        [enc setBuffer:bo offset:oo atIndex:2];
        [enc setBytes:&nn length:sizeof(int) atIndex:3];
    });
#else
    (void)s;(void)x;(void)y;(void)out;(void)n; RSL_MLX_STUB_KERNEL
#endif
}
// P6-fusions (write-blind mirror of the SYCL rsl_rmsnorm_matvec_f32_usm).
extern "C" int rsl_mlx_rmsnorm_matvec_f32(rsl_mlx_stream *s, const float *x,
    const float *wnorm, const float *wmat, float *y, int n_rows, int k, int m,
    float eps) {
#if RSL_MLX_HAVE_METAL
    if (!s || !x || !wnorm || !wmat || !y || n_rows <= 0 || k <= 0 || m <= 0) return -1;
    size_t ox = 0, own = 0, owm = 0, oy = 0;
    id<MTLBuffer> bx  = mlx_resolve(x, &ox);
    id<MTLBuffer> bwn = mlx_resolve(wnorm, &own);
    id<MTLBuffer> bwm = mlx_resolve(wmat, &owm);
    id<MTLBuffer> by  = mlx_resolve(y, &oy);
    if (bx == nil || bwn == nil || bwm == nil || by == nil) { g_rsl_mlx_errors++; return -1; }
    int kk = k, mm = m, nr = n_rows;
    float ee = eps;
    const unsigned long long total = (unsigned long long)n_rows * (unsigned long long)m;
    const NSUInteger tg = 256;
    MTLSize grid = MTLSizeMake((NSUInteger)((total + tg - 1) / tg), 1, 1);
    MTLSize tpg = MTLSizeMake(tg, 1, 1);
    return mlx_run(s, @"rsl_mlx_rmsnorm_matvec_f32_kernel", grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bx  offset:ox  atIndex:0];
        [enc setBuffer:bwn offset:own atIndex:1];
        [enc setBuffer:bwm offset:owm atIndex:2];
        [enc setBuffer:by  offset:oy  atIndex:3];
        [enc setBytes:&kk length:sizeof(int) atIndex:4];
        [enc setBytes:&mm length:sizeof(int) atIndex:5];
        [enc setBytes:&ee length:sizeof(float) atIndex:6];
        [enc setBytes:&nr length:sizeof(int) atIndex:7];
    });
#else
    (void)s;(void)x;(void)wnorm;(void)wmat;(void)y;(void)n_rows;(void)k;(void)m;(void)eps; RSL_MLX_STUB_KERNEL
#endif
}
// P6-fusions (write-blind mirror of the SYCL rsl_down_residual_f32_usm).
extern "C" int rsl_mlx_down_residual_f32(rsl_mlx_stream *s, const float *ff,
    const float *wmat, const float *resid, float *y, int n_rows, int k, int m) {
#if RSL_MLX_HAVE_METAL
    if (!s || !ff || !wmat || !resid || !y || n_rows <= 0 || k <= 0 || m <= 0) return -1;
    size_t of = 0, owm = 0, orr = 0, oy = 0;
    id<MTLBuffer> bf  = mlx_resolve(ff, &of);
    id<MTLBuffer> bwm = mlx_resolve(wmat, &owm);
    id<MTLBuffer> br  = mlx_resolve(resid, &orr);
    id<MTLBuffer> by  = mlx_resolve(y, &oy);
    if (bf == nil || bwm == nil || br == nil || by == nil) { g_rsl_mlx_errors++; return -1; }
    int kk = k, mm = m, nr = n_rows;
    const unsigned long long total = (unsigned long long)n_rows * (unsigned long long)m;
    const NSUInteger tg = 256;
    MTLSize grid = MTLSizeMake((NSUInteger)((total + tg - 1) / tg), 1, 1);
    MTLSize tpg = MTLSizeMake(tg, 1, 1);
    return mlx_run(s, @"rsl_mlx_down_residual_f32_kernel", grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bf  offset:of  atIndex:0];
        [enc setBuffer:bwm offset:owm atIndex:1];
        [enc setBuffer:br  offset:orr atIndex:2];
        [enc setBuffer:by  offset:oy  atIndex:3];
        [enc setBytes:&kk length:sizeof(int) atIndex:4];
        [enc setBytes:&mm length:sizeof(int) atIndex:5];
        [enc setBytes:&nr length:sizeof(int) atIndex:6];
    });
#else
    (void)s;(void)ff;(void)wmat;(void)resid;(void)y;(void)n_rows;(void)k;(void)m; RSL_MLX_STUB_KERNEL
#endif
}
extern "C" int rsl_mlx_embedding_lookup_f32(rsl_mlx_stream *s, const float *table,
    const int *ids, float *out, int n_ids, int d) {
#if RSL_MLX_HAVE_METAL
    if (!s || !table || !ids || !out || n_ids <= 0 || d <= 0) return -1;
    size_t ot = 0, oi = 0, oo = 0;
    id<MTLBuffer> bt = mlx_resolve(table, &ot);
    id<MTLBuffer> bi = mlx_resolve(ids, &oi);   // ids is a DEVICE pointer here
    id<MTLBuffer> bo = mlx_resolve(out, &oo);
    if (bt == nil || bi == nil || bo == nil) { g_rsl_mlx_errors++; return -1; }
    int ni = n_ids, dd = d;
    const unsigned long long total = (unsigned long long)n_ids * (unsigned long long)d;
    const NSUInteger tg = 256;
    MTLSize grid = MTLSizeMake((NSUInteger)((total + tg - 1) / tg), 1, 1);
    MTLSize tpg = MTLSizeMake(tg, 1, 1);
    return mlx_run(s, @"rsl_mlx_embedding_lookup_f32_kernel", grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bt offset:ot atIndex:0];
        [enc setBuffer:bi offset:oi atIndex:1];
        [enc setBuffer:bo offset:oo atIndex:2];
        [enc setBytes:&ni length:sizeof(int) atIndex:3];
        [enc setBytes:&dd length:sizeof(int) atIndex:4];
    });
#else
    (void)s;(void)table;(void)ids;(void)out;(void)n_ids;(void)d; RSL_MLX_STUB_KERNEL
#endif
}

// FlashAttention (F32 K/V) — LIVE. GQA online-softmax: one 32-lane group per
// query (decode) / per (head, q_pos) (prefill); head_dim capped at 256 (the
// shader's threadgroup accumulator). Ports rsl_flash_attn_{decode,prefill}_usm.
// `window` (0 = full causal) + `softcap` (0 = off): SWA / Gemma2 support,
// threaded into the Metal kernel as two extra constants (byte-identical at 0/0).
extern "C" int rsl_mlx_flash_attn_decode_f32(rsl_mlx_stream *s, const float *q,
    const float *k, const float *v, float *out, int n_heads, int n_kv_heads,
    int head_dim, int max_ctx, int kv_len, int window, float softcap) {
#if RSL_MLX_HAVE_METAL
    if (!s || !q || !k || !v || !out) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || kv_len <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0 || head_dim > 256) return -1;
    size_t oq = 0, ok = 0, ov = 0, oo = 0;
    id<MTLBuffer> bq = mlx_resolve(q, &oq);
    id<MTLBuffer> bk = mlx_resolve(k, &ok);
    id<MTLBuffer> bv = mlx_resolve(v, &ov);
    id<MTLBuffer> bo = mlx_resolve(out, &oo);
    if (bq == nil || bk == nil || bv == nil || bo == nil) { g_rsl_mlx_errors++; return -1; }
    int nh = n_heads, nkv = n_kv_heads, hd = head_dim, mc = max_ctx, kl = kv_len, win = window;
    float sc = softcap;
    MTLSize grid = MTLSizeMake((NSUInteger)n_heads, 1, 1);
    MTLSize tpg = MTLSizeMake(32, 1, 1);
    return mlx_run(s, @"rsl_mlx_flash_attn_decode_f32_kernel", grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bq offset:oq atIndex:0];
        [enc setBuffer:bk offset:ok atIndex:1];
        [enc setBuffer:bv offset:ov atIndex:2];
        [enc setBuffer:bo offset:oo atIndex:3];
        [enc setBytes:&nh length:sizeof(int) atIndex:4];
        [enc setBytes:&nkv length:sizeof(int) atIndex:5];
        [enc setBytes:&hd length:sizeof(int) atIndex:6];
        [enc setBytes:&mc length:sizeof(int) atIndex:7];
        [enc setBytes:&kl length:sizeof(int) atIndex:8];
        [enc setBytes:&win length:sizeof(int) atIndex:9];
        [enc setBytes:&sc length:sizeof(float) atIndex:10];
    });
#else
    (void)s;(void)q;(void)k;(void)v;(void)out;(void)n_heads;(void)n_kv_heads;(void)head_dim;(void)max_ctx;(void)kv_len;(void)window;(void)softcap; RSL_MLX_STUB_KERNEL
#endif
}
// GPU paged attention (Phase F): block-table flash-decode against the whole-pool
// F32 device mirror. `kv_pool` = the mirror slab (byte-identical geometry to the
// host PagedKvStore); `block_table` = [ceil(kv_len/page_size)] i32 (logical block
// -> physical page id). `window`/`softcap` passthrough as above.
extern "C" int rsl_mlx_flash_attn_decode_paged_f32(rsl_mlx_stream *s, const float *q,
    const float *kv_pool, const int *block_table, float *out, int n_heads, int n_kv_heads,
    int head_dim, int layer_idx, int n_layers, int page_size, int kv_len, int window, float softcap) {
#if RSL_MLX_HAVE_METAL
    if (!s || !q || !kv_pool || !block_table || !out) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || page_size <= 0 ||
        n_layers <= 0 || layer_idx < 0 || layer_idx >= n_layers || kv_len <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0 || head_dim > 256) return -1;
    size_t oq = 0, op = 0, obt = 0, oo = 0;
    id<MTLBuffer> bq = mlx_resolve(q, &oq);
    id<MTLBuffer> bp = mlx_resolve(kv_pool, &op);
    id<MTLBuffer> bbt = mlx_resolve(block_table, &obt);
    id<MTLBuffer> bo = mlx_resolve(out, &oo);
    if (bq == nil || bp == nil || bbt == nil || bo == nil) { g_rsl_mlx_errors++; return -1; }
    int nh = n_heads, nkv = n_kv_heads, hd = head_dim, li = layer_idx, nl = n_layers,
        ps = page_size, kl = kv_len, win = window;
    float sc = softcap;
    MTLSize grid = MTLSizeMake((NSUInteger)n_heads, 1, 1);
    MTLSize tpg = MTLSizeMake(32, 1, 1);
    return mlx_run(s, @"rsl_mlx_flash_attn_decode_paged_f32_kernel", grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bq offset:oq atIndex:0];
        [enc setBuffer:bp offset:op atIndex:1];
        [enc setBuffer:bbt offset:obt atIndex:2];
        [enc setBuffer:bo offset:oo atIndex:3];
        [enc setBytes:&nh length:sizeof(int) atIndex:4];
        [enc setBytes:&nkv length:sizeof(int) atIndex:5];
        [enc setBytes:&hd length:sizeof(int) atIndex:6];
        [enc setBytes:&li length:sizeof(int) atIndex:7];
        [enc setBytes:&nl length:sizeof(int) atIndex:8];
        [enc setBytes:&ps length:sizeof(int) atIndex:9];
        [enc setBytes:&kl length:sizeof(int) atIndex:10];
        [enc setBytes:&win length:sizeof(int) atIndex:11];
        [enc setBytes:&sc length:sizeof(float) atIndex:12];
    });
#else
    (void)s;(void)q;(void)kv_pool;(void)block_table;(void)out;(void)n_heads;(void)n_kv_heads;(void)head_dim;(void)layer_idx;(void)n_layers;(void)page_size;(void)kv_len;(void)window;(void)softcap; RSL_MLX_STUB_KERNEL
#endif
}
#if RSL_MLX_HAVE_METAL
// The f16-K/V twin of an f32-mirror kernel's name (`kvh`): `_f32` -> `_h` (rsl_mlx.metal
// instantiates every mirror reader and writer for both: the blocks attend over the host's
// f16 K/V slabs in place where those are the mirror — unified memory).
static NSString *mlx_kvn(NSString *name, bool kvh) {
    return kvh ? [name stringByReplacingOccurrencesOfString:@"_f32" withString:@"_h"] : name;
}
// An f16 mirror element on the host (IEEE half -> float, exact; no __fp16 on every target).
static float mlx_h2f(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF, bits;
    if (e == 0x1F) {
        bits = sign | 0x7F800000u | (m << 13);
    } else if (e != 0) {
        bits = sign | ((e + 112) << 23) | (m << 13);
    } else if (m == 0) {
        bits = sign;
    } else {
        // Subnormal: normalize the mantissa.
        e = 113;
        while ((m & 0x400) == 0) {
            m <<= 1;
            --e;
        }
        bits = sign | (e << 23) | ((m & 0x3FF) << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// A tiled flash prefill launch: its threads (0 = not tiled) and rows (head x position) a
// threadgroup.
struct MlxFlashTile {
    int threads = 0;
    int rows = 0;
};

// The causal flash prefill's pipeline: a tiled kernel (16-byte-aligned operands;
// RUSTLLAMA_MLX_PREFILL_TILED=0 off) where it builds and takes its threads (`*tiled`) — head
// width 64 rsl_mlx_flash_prefill_tiled_* (128 threads, 32 rows), 128 the pair-split
// rsl_mlx_flash_prefill_pair_* (256, 32; RUSTLLAMA_MLX_PREFILL_PAIR=0 the 128-thread tiled
// one), 256 the quad-split rsl_mlx_flash_prefill_quad_* (256, 16) — else the
// simdgroup-a-(head, query) kernel. `kvh`: the K / V caches are f16. Over f16 caches at width
// 128 a call of at least 96 new rows a head — or 32 after 512 positions, where every row's
// keys are many — takes the 64-row rsl_mlx_flash_prefill_r64_h_d128 (256 threads;
// RUSTLLAMA_MLX_PREFILL_ROWS64=0 the pair kernel): below that its fewer threadgroups lose.
static id<MTLComputePipelineState> mlx_flash_prefill_pso(id<MTLDevice> dev, int head_dim,
                                                         bool aligned, MlxFlashTile *tiled,
                                                         bool kvh = false, int n_new = 0,
                                                         int kv_len_base = 0) {
    static const bool tiled_off = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_PREFILL_TILED");
        return e != nullptr && e[0] == '0';
    }();
    static const bool pair_off = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_PREFILL_PAIR");
        return e != nullptr && e[0] == '0';
    }();
    static const bool r64_off = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_PREFILL_ROWS64");
        return e != nullptr && e[0] == '0';
    }();
    *tiled = MlxFlashTile{};
    if (!tiled_off && !r64_off && aligned && kvh && head_dim == 128
        && (n_new >= 96 || (n_new >= 32 && kv_len_base >= 512))) {
        id<MTLComputePipelineState> p = mlx_pipeline(dev, @"rsl_mlx_flash_prefill_r64_h_d128");
        if (p != nil && p.maxTotalThreadsPerThreadgroup >= 256) {
            *tiled = MlxFlashTile{256, 64};
            return p;
        }
    }
    if (!tiled_off && aligned && ((head_dim == 128 && !pair_off) || head_dim == 256)) {
        id<MTLComputePipelineState> p = mlx_pipeline(
            dev, mlx_kvn(head_dim == 128 ? @"rsl_mlx_flash_prefill_pair_f32_d128"
                                         : @"rsl_mlx_flash_prefill_quad_f32_d256",
                         kvh));
        if (p != nil && p.maxTotalThreadsPerThreadgroup >= 256) {
            *tiled = MlxFlashTile{256, head_dim == 256 ? 16 : 32};
            return p;
        }
    }
    if (!tiled_off && aligned && (head_dim == 64 || head_dim == 128)) {
        id<MTLComputePipelineState> p = mlx_pipeline(
            dev, mlx_kvn(head_dim == 64 ? @"rsl_mlx_flash_prefill_tiled_f32_d64"
                                        : @"rsl_mlx_flash_prefill_tiled_f32_d128",
                         kvh));
        if (p != nil && p.maxTotalThreadsPerThreadgroup >= 128) {
            *tiled = MlxFlashTile{128, 32};
            return p;
        }
    }
    return mlx_pipeline(dev, mlx_kvn(@"rsl_mlx_flash_attn_prefill_f32_kernel", kvh));
}

// Encode the causal flash prefill of `pso` (from mlx_flash_prefill_pso): q / out [n_new]
// [n_heads][head_dim], K / V the caches [n_kv][max_ctx][head_dim]. A tiled threadgroup is
// `tiled.rows` rows = hb heads of one kv group x rows / hb positions (hb = the group size up
// to 8, else 1).
static void mlx_encode_flash_prefill_f32(id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso, MlxFlashTile tiled, id<MTLBuffer> bq, size_t oq,
    id<MTLBuffer> bk, size_t ok, id<MTLBuffer> bv, size_t ov, id<MTLBuffer> bo, size_t oo,
    int n_heads, int n_kv_heads, int head_dim, int max_ctx, int kv_len_base, int n_new,
    int window, float softcap) {
    const int nh = n_heads, nkv = n_kv_heads, hd = head_dim, mc = max_ctx, kb = kv_len_base;
    const int nn = n_new, win = window;
    const float sc = softcap;
    [enc setComputePipelineState:pso];
    [enc setBuffer:bq offset:oq atIndex:0];
    [enc setBuffer:bk offset:ok atIndex:1];
    [enc setBuffer:bv offset:ov atIndex:2];
    [enc setBuffer:bo offset:oo atIndex:3];
    [enc setBytes:&nh length:sizeof(int) atIndex:4];
    [enc setBytes:&nkv length:sizeof(int) atIndex:5];
    if (tiled.threads) {
        const int gqa = n_heads / n_kv_heads;
        const int hbv = gqa <= 8 ? gqa : 1;
        const int per = tiled.rows / hbv;
        [enc setBytes:&mc length:sizeof(int) atIndex:6];
        [enc setBytes:&kb length:sizeof(int) atIndex:7];
        [enc setBytes:&nn length:sizeof(int) atIndex:8];
        [enc setBytes:&win length:sizeof(int) atIndex:9];
        [enc setBytes:&sc length:sizeof(float) atIndex:10];
        [enc setBytes:&hbv length:sizeof(int) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(n_kv_heads * (gqa / hbv)),
                                              (NSUInteger)((n_new + per - 1) / per), 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tiled.threads, 1, 1)];
        return;
    }
    [enc setBytes:&hd length:sizeof(int) atIndex:6];
    [enc setBytes:&mc length:sizeof(int) atIndex:7];
    [enc setBytes:&kb length:sizeof(int) atIndex:8];
    [enc setBytes:&nn length:sizeof(int) atIndex:9];
    [enc setBytes:&win length:sizeof(int) atIndex:10];
    [enc setBytes:&sc length:sizeof(float) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, (NSUInteger)n_new, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}
#endif

#if RSL_MLX_HAVE_METAL
// The standalone flash prefill over f32 (`kvh` false) or f16 K / V caches.
static int mlx_flash_attn_prefill_call(rsl_mlx_stream *s, const float *q, const void *k,
    const void *v, float *out, int n_heads, int n_kv_heads, int head_dim, int max_ctx,
    int kv_len_base, int n_new, int window, float softcap, bool kvh) {
    if (!s || !q || !k || !v || !out) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || n_new <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0 || head_dim > 256) return -1;
    if (kv_len_base < 0 || kv_len_base + n_new > max_ctx) return -1;
    size_t oq = 0, ok = 0, ov = 0, oo = 0;
    id<MTLBuffer> bq = mlx_resolve(q, &oq);
    id<MTLBuffer> bk = mlx_resolve(k, &ok);
    id<MTLBuffer> bv = mlx_resolve(v, &ov);
    id<MTLBuffer> bo = mlx_resolve(out, &oo);
    if (bq == nil || bk == nil || bv == nil || bo == nil) { g_rsl_mlx_errors++; return -1; }
    @autoreleasepool {
        MlxFlashTile tiled;
        id<MTLComputePipelineState> pso =
            mlx_flash_prefill_pso(s->device, head_dim, ((oq | ok | ov | oo) & 15) == 0, &tiled,
                                  kvh, n_new, kv_len_base);
        if (pso == nil) return -1;  // error already latched
        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        mlx_encode_flash_prefill_f32(enc, pso, tiled, bq, oq, bk, ok, bv, ov, bo, oo, n_heads,
                                     n_kv_heads, head_dim, max_ctx, kv_len_base, n_new, window,
                                     softcap);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) { g_rsl_mlx_errors++; return -1; }
        return 0;
    }
}
#endif

// The same over f16 K / V caches (the unified f16 host slabs: `k` / `v` IEEE halves).
extern "C" int rsl_mlx_flash_attn_prefill_f16kv(rsl_mlx_stream *s, const float *q,
    const void *k, const void *v, float *out, int n_heads, int n_kv_heads,
    int head_dim, int max_ctx, int kv_len_base, int n_new, int window, float softcap) {
#if RSL_MLX_HAVE_METAL
    return mlx_flash_attn_prefill_call(s, q, k, v, out, n_heads, n_kv_heads, head_dim, max_ctx,
                                       kv_len_base, n_new, window, softcap, true);
#else
    (void)s;(void)q;(void)k;(void)v;(void)out;(void)n_heads;(void)n_kv_heads;(void)head_dim;(void)max_ctx;(void)kv_len_base;(void)n_new;(void)window;(void)softcap; RSL_MLX_STUB_KERNEL
#endif
}

// `window` / `softcap` as above; see the CPU `gqa_attention_flash_prefill_capped_windowed`.
extern "C" int rsl_mlx_flash_attn_prefill_f32(rsl_mlx_stream *s, const float *q,
    const float *k, const float *v, float *out, int n_heads, int n_kv_heads,
    int head_dim, int max_ctx, int kv_len_base, int n_new, int window, float softcap) {
#if RSL_MLX_HAVE_METAL
    return mlx_flash_attn_prefill_call(s, q, k, v, out, n_heads, n_kv_heads, head_dim, max_ctx,
                                       kv_len_base, n_new, window, softcap, false);
#else
    (void)s;(void)q;(void)k;(void)v;(void)out;(void)n_heads;(void)n_kv_heads;(void)head_dim;(void)max_ctx;(void)kv_len_base;(void)n_new;(void)window;(void)softcap; RSL_MLX_STUB_KERNEL
#endif
}

// Quantized-KV flash (scale-free formats) — LIVE. Real Metal dispatch via the
// mlx_flash_kv_{decode,prefill} helpers; KALIGN = the KV block width.
#if RSL_MLX_HAVE_METAL
#define RSL_MLX_FLASH_KV(SUFFIX, KALIGN)                                           \
    extern "C" int rsl_mlx_flash_attn_decode_##SUFFIX(rsl_mlx_stream *s,           \
        const float *q, const void *k_packed, const void *v_packed, float *out,   \
        int n_heads, int n_kv_heads, int head_dim, int max_ctx, int kv_len,        \
        int window, float softcap)                                                 \
        { return mlx_flash_kv_decode(s, @"rsl_mlx_flash_attn_decode_" #SUFFIX "_kernel", \
            q, k_packed, v_packed, out, n_heads, n_kv_heads, head_dim, max_ctx, kv_len, window, softcap, KALIGN); } \
    extern "C" int rsl_mlx_flash_attn_prefill_##SUFFIX(rsl_mlx_stream *s,          \
        const float *q, const void *k_packed, const void *v_packed, float *out,   \
        int n_heads, int n_kv_heads, int head_dim, int max_ctx, int kv_len_base, int n_new, \
        int window, float softcap)                                                 \
        { return mlx_flash_kv_prefill(s, @"rsl_mlx_flash_attn_prefill_" #SUFFIX "_kernel", \
            q, k_packed, v_packed, out, n_heads, n_kv_heads, head_dim, max_ctx, kv_len_base, n_new, window, softcap, KALIGN); }
#else
#define RSL_MLX_FLASH_KV(SUFFIX, KALIGN)                                           \
    extern "C" int rsl_mlx_flash_attn_decode_##SUFFIX(rsl_mlx_stream *s,           \
        const float *q, const void *k_packed, const void *v_packed, float *out,   \
        int n_heads, int n_kv_heads, int head_dim, int max_ctx, int kv_len,        \
        int window, float softcap)                                                 \
        { (void)s;(void)q;(void)k_packed;(void)v_packed;(void)out;(void)n_heads;(void)n_kv_heads;(void)head_dim;(void)max_ctx;(void)kv_len;(void)window;(void)softcap; return -1; } \
    extern "C" int rsl_mlx_flash_attn_prefill_##SUFFIX(rsl_mlx_stream *s,          \
        const float *q, const void *k_packed, const void *v_packed, float *out,   \
        int n_heads, int n_kv_heads, int head_dim, int max_ctx, int kv_len_base, int n_new, \
        int window, float softcap)                                                 \
        { (void)s;(void)q;(void)k_packed;(void)v_packed;(void)out;(void)n_heads;(void)n_kv_heads;(void)head_dim;(void)max_ctx;(void)kv_len_base;(void)n_new;(void)window;(void)softcap; return -1; }
#endif
RSL_MLX_FLASH_KV(q4_0, 32)
RSL_MLX_FLASH_KV(nvfp4, 16)
RSL_MLX_FLASH_KV(mxfp4, 32)
RSL_MLX_FLASH_KV(mxfp6, 32)
RSL_MLX_FLASH_KV(mxfp8, 32)
#undef RSL_MLX_FLASH_KV

// TurboQuant KV flash carries per-row f32 scales + a `bits` selector, so it
// has its own signature (not the macro above).
// TurboQuant-KV flash — LIVE. 6 device buffers (q/k/v/k_scales/v_scales/out) +
// `bits` + dims; head_dim a power of two <= 256 (the in-kernel inverse-WHT).
extern "C" int rsl_mlx_flash_attn_decode_tq(rsl_mlx_stream *s, const float *q,
    const void *k_packed, const void *v_packed, const float *k_scales,
    const float *v_scales, int bits, float *out, int n_heads, int n_kv_heads,
    int head_dim, int max_ctx, int kv_len, int window, float softcap) {
#if RSL_MLX_HAVE_METAL
    if (!s || !q || !k_packed || !v_packed || !k_scales || !v_scales || !out) return -1;
    if (bits != 1 && bits != 2 && bits != 4 && bits != 8) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || kv_len <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0 || head_dim > 256 || (head_dim & (head_dim - 1)) != 0) return -1;
    size_t oq=0,ok=0,ov=0,oks=0,ovs=0,oo=0;
    id<MTLBuffer> bq=mlx_resolve(q,&oq), bk=mlx_resolve(k_packed,&ok), bv=mlx_resolve(v_packed,&ov),
        bks=mlx_resolve(k_scales,&oks), bvs=mlx_resolve(v_scales,&ovs), bo=mlx_resolve(out,&oo);
    if(bq==nil||bk==nil||bv==nil||bks==nil||bvs==nil||bo==nil){g_rsl_mlx_errors++;return -1;}
    int bb=bits,nh=n_heads,nkv=n_kv_heads,hd=head_dim,mc=max_ctx,kl=kv_len;
    int win=window; float sc=softcap;
    MTLSize grid=MTLSizeMake((NSUInteger)n_heads,1,1), tpg=MTLSizeMake(32,1,1);
    return mlx_run(s,@"rsl_mlx_flash_attn_decode_tq_kernel",grid,tpg,^(id<MTLComputeCommandEncoder> enc){
        [enc setBuffer:bq offset:oq atIndex:0];
        [enc setBuffer:bk offset:ok atIndex:1];
        [enc setBuffer:bv offset:ov atIndex:2];
        [enc setBuffer:bks offset:oks atIndex:3];
        [enc setBuffer:bvs offset:ovs atIndex:4];
        [enc setBytes:&bb length:sizeof(int) atIndex:5];
        [enc setBuffer:bo offset:oo atIndex:6];
        [enc setBytes:&nh length:sizeof(int) atIndex:7];
        [enc setBytes:&nkv length:sizeof(int) atIndex:8];
        [enc setBytes:&hd length:sizeof(int) atIndex:9];
        [enc setBytes:&mc length:sizeof(int) atIndex:10];
        [enc setBytes:&kl length:sizeof(int) atIndex:11];
        // SWA window + Gemma2 soft-cap (0/0 => byte-identical).
        [enc setBytes:&win length:sizeof(int) atIndex:12];
        [enc setBytes:&sc length:sizeof(float) atIndex:13];
    });
#else
    (void)s;(void)q;(void)k_packed;(void)v_packed;(void)k_scales;(void)v_scales;(void)bits;(void)out;(void)n_heads;(void)n_kv_heads;(void)head_dim;(void)max_ctx;(void)kv_len;(void)window;(void)softcap; return -1;
#endif
}
extern "C" int rsl_mlx_flash_attn_prefill_tq(rsl_mlx_stream *s, const float *q,
    const void *k_packed, const void *v_packed, const float *k_scales,
    const float *v_scales, int bits, float *out, int n_heads, int n_kv_heads,
    int head_dim, int max_ctx, int kv_len_base, int n_new, int window, float softcap) {
#if RSL_MLX_HAVE_METAL
    if (!s || !q || !k_packed || !v_packed || !k_scales || !v_scales || !out) return -1;
    if (bits != 1 && bits != 2 && bits != 4 && bits != 8) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || n_new <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0 || head_dim > 256 || (head_dim & (head_dim - 1)) != 0) return -1;
    if (kv_len_base < 0 || kv_len_base + n_new > max_ctx) return -1;
    size_t oq=0,ok=0,ov=0,oks=0,ovs=0,oo=0;
    id<MTLBuffer> bq=mlx_resolve(q,&oq), bk=mlx_resolve(k_packed,&ok), bv=mlx_resolve(v_packed,&ov),
        bks=mlx_resolve(k_scales,&oks), bvs=mlx_resolve(v_scales,&ovs), bo=mlx_resolve(out,&oo);
    if(bq==nil||bk==nil||bv==nil||bks==nil||bvs==nil||bo==nil){g_rsl_mlx_errors++;return -1;}
    int bb=bits,nh=n_heads,nkv=n_kv_heads,hd=head_dim,mc=max_ctx,kb=kv_len_base,nn=n_new;
    int win=window; float sc=softcap;
    MTLSize grid=MTLSizeMake((NSUInteger)n_heads,(NSUInteger)n_new,1), tpg=MTLSizeMake(32,1,1);
    return mlx_run(s,@"rsl_mlx_flash_attn_prefill_tq_kernel",grid,tpg,^(id<MTLComputeCommandEncoder> enc){
        [enc setBuffer:bq offset:oq atIndex:0];
        [enc setBuffer:bk offset:ok atIndex:1];
        [enc setBuffer:bv offset:ov atIndex:2];
        [enc setBuffer:bks offset:oks atIndex:3];
        [enc setBuffer:bvs offset:ovs atIndex:4];
        [enc setBytes:&bb length:sizeof(int) atIndex:5];
        [enc setBuffer:bo offset:oo atIndex:6];
        [enc setBytes:&nh length:sizeof(int) atIndex:7];
        [enc setBytes:&nkv length:sizeof(int) atIndex:8];
        [enc setBytes:&hd length:sizeof(int) atIndex:9];
        [enc setBytes:&mc length:sizeof(int) atIndex:10];
        [enc setBytes:&kb length:sizeof(int) atIndex:11];
        [enc setBytes:&nn length:sizeof(int) atIndex:12];
        // SWA window + Gemma2 soft-cap (0/0 => byte-identical).
        [enc setBytes:&win length:sizeof(int) atIndex:13];
        [enc setBytes:&sc length:sizeof(float) atIndex:14];
    });
#else
    (void)s;(void)q;(void)k_packed;(void)v_packed;(void)k_scales;(void)v_scales;(void)bits;(void)out;(void)n_heads;(void)n_kv_heads;(void)head_dim;(void)max_ctx;(void)kv_len_base;(void)n_new;(void)window;(void)softcap; return -1;
#endif
}

// Q8_0 KV flash: i8 slab + per-row f32 scale (its own signature too).
// Q8_0-KV flash — LIVE. i8 slab K/V + per-row f32 scales; 6 device buffers.
extern "C" int rsl_mlx_flash_attn_decode_q8_0(rsl_mlx_stream *s, const float *q,
    const void *k_packed, const void *v_packed, const float *k_scales,
    const float *v_scales, float *out, int n_heads, int n_kv_heads,
    int head_dim, int max_ctx, int kv_len, int window, float softcap) {
#if RSL_MLX_HAVE_METAL
    if (!s || !q || !k_packed || !v_packed || !k_scales || !v_scales || !out) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || kv_len <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0 || head_dim > 256) return -1;
    size_t oq=0,ok=0,ov=0,oks=0,ovs=0,oo=0;
    id<MTLBuffer> bq=mlx_resolve(q,&oq), bk=mlx_resolve(k_packed,&ok), bv=mlx_resolve(v_packed,&ov),
        bks=mlx_resolve(k_scales,&oks), bvs=mlx_resolve(v_scales,&ovs), bo=mlx_resolve(out,&oo);
    if(bq==nil||bk==nil||bv==nil||bks==nil||bvs==nil||bo==nil){g_rsl_mlx_errors++;return -1;}
    int nh=n_heads,nkv=n_kv_heads,hd=head_dim,mc=max_ctx,kl=kv_len;
    int win=window; float sc=softcap;
    MTLSize grid=MTLSizeMake((NSUInteger)n_heads,1,1), tpg=MTLSizeMake(32,1,1);
    return mlx_run(s,@"rsl_mlx_flash_attn_decode_q8_0_kernel",grid,tpg,^(id<MTLComputeCommandEncoder> enc){
        [enc setBuffer:bq offset:oq atIndex:0];
        [enc setBuffer:bk offset:ok atIndex:1];
        [enc setBuffer:bv offset:ov atIndex:2];
        [enc setBuffer:bks offset:oks atIndex:3];
        [enc setBuffer:bvs offset:ovs atIndex:4];
        [enc setBuffer:bo offset:oo atIndex:5];
        [enc setBytes:&nh length:sizeof(int) atIndex:6];
        [enc setBytes:&nkv length:sizeof(int) atIndex:7];
        [enc setBytes:&hd length:sizeof(int) atIndex:8];
        [enc setBytes:&mc length:sizeof(int) atIndex:9];
        [enc setBytes:&kl length:sizeof(int) atIndex:10];
        // SWA window + Gemma2 soft-cap (0/0 => byte-identical).
        [enc setBytes:&win length:sizeof(int) atIndex:11];
        [enc setBytes:&sc length:sizeof(float) atIndex:12];
    });
#else
    (void)s;(void)q;(void)k_packed;(void)v_packed;(void)k_scales;(void)v_scales;(void)out;(void)n_heads;(void)n_kv_heads;(void)head_dim;(void)max_ctx;(void)kv_len;(void)window;(void)softcap; return -1;
#endif
}
extern "C" int rsl_mlx_flash_attn_prefill_q8_0(rsl_mlx_stream *s, const float *q,
    const void *k_packed, const void *v_packed, const float *k_scales,
    const float *v_scales, float *out, int n_heads, int n_kv_heads,
    int head_dim, int max_ctx, int kv_len_base, int n_new, int window, float softcap) {
#if RSL_MLX_HAVE_METAL
    if (!s || !q || !k_packed || !v_packed || !k_scales || !v_scales || !out) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || n_new <= 0) return -1;
    if ((n_heads % n_kv_heads) != 0 || head_dim > 256) return -1;
    if (kv_len_base < 0 || kv_len_base + n_new > max_ctx) return -1;
    size_t oq=0,ok=0,ov=0,oks=0,ovs=0,oo=0;
    id<MTLBuffer> bq=mlx_resolve(q,&oq), bk=mlx_resolve(k_packed,&ok), bv=mlx_resolve(v_packed,&ov),
        bks=mlx_resolve(k_scales,&oks), bvs=mlx_resolve(v_scales,&ovs), bo=mlx_resolve(out,&oo);
    if(bq==nil||bk==nil||bv==nil||bks==nil||bvs==nil||bo==nil){g_rsl_mlx_errors++;return -1;}
    int nh=n_heads,nkv=n_kv_heads,hd=head_dim,mc=max_ctx,kb=kv_len_base,nn=n_new;
    int win=window; float sc=softcap;
    MTLSize grid=MTLSizeMake((NSUInteger)n_heads,(NSUInteger)n_new,1), tpg=MTLSizeMake(32,1,1);
    return mlx_run(s,@"rsl_mlx_flash_attn_prefill_q8_0_kernel",grid,tpg,^(id<MTLComputeCommandEncoder> enc){
        [enc setBuffer:bq offset:oq atIndex:0];
        [enc setBuffer:bk offset:ok atIndex:1];
        [enc setBuffer:bv offset:ov atIndex:2];
        [enc setBuffer:bks offset:oks atIndex:3];
        [enc setBuffer:bvs offset:ovs atIndex:4];
        [enc setBuffer:bo offset:oo atIndex:5];
        [enc setBytes:&nh length:sizeof(int) atIndex:6];
        [enc setBytes:&nkv length:sizeof(int) atIndex:7];
        [enc setBytes:&hd length:sizeof(int) atIndex:8];
        [enc setBytes:&mc length:sizeof(int) atIndex:9];
        [enc setBytes:&kb length:sizeof(int) atIndex:10];
        [enc setBytes:&nn length:sizeof(int) atIndex:11];
        // SWA window + Gemma2 soft-cap (0/0 => byte-identical).
        [enc setBytes:&win length:sizeof(int) atIndex:12];
        [enc setBytes:&sc length:sizeof(float) atIndex:13];
    });
#else
    (void)s;(void)q;(void)k_packed;(void)v_packed;(void)k_scales;(void)v_scales;(void)out;(void)n_heads;(void)n_kv_heads;(void)head_dim;(void)max_ctx;(void)kv_len_base;(void)n_new;(void)window;(void)softcap; return -1;
#endif
}

// Sampling — LIVE. Single threadgroup argmax (lowest index on ties).
extern "C" int rsl_mlx_argmax_f32(rsl_mlx_stream *s, const float *logits,
    int vocab, int *out_idx) {
#if RSL_MLX_HAVE_METAL
    if (!s || !logits || !out_idx || vocab <= 0) return -1;
    size_t ol = 0, oo = 0;
    id<MTLBuffer> bl = mlx_resolve(logits, &ol);
    id<MTLBuffer> bo = mlx_resolve(out_idx, &oo);
    if (bl == nil || bo == nil) { g_rsl_mlx_errors++; return -1; }
    int vv = vocab;
    // One threadgroup of 256 (power of two for the tree reduction); the kernel
    // threadgroup arrays are sized 256 to match.
    MTLSize grid = MTLSizeMake(1, 1, 1);
    MTLSize tpg = MTLSizeMake(256, 1, 1);
    return mlx_run(s, @"rsl_mlx_argmax_f32_kernel", grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:bl offset:ol atIndex:0];
        [enc setBuffer:bo offset:oo atIndex:1];
        [enc setBytes:&vv length:sizeof(int) atIndex:2];
    });
#else
    (void)s;(void)logits;(void)vocab;(void)out_idx; RSL_MLX_STUB_KERNEL
#endif
}

#undef RSL_MLX_STUB_KERNEL

// ===========================================================================
// Feature 1c: Apple-Metal / MLX device-resident DECODE attention block
//             (rsl_mlx_decode_attn_block_f32)
// ===========================================================================
//
// WHY: the per-op MLX decode path pays, PER OP, a full `[cb commit]` +
// `[cb waitUntilCompleted]` round-trip (see mlx_run) — one for the rmsnorm, one
// for each of the three qkv matvecs, one per RoPE, the KV-mirror writes, the
// flash-decode, the o-proj matvec, and the residual+norm. Each commit/wait hands
// the GPU one tiny kernel then blocks the host until it finishes, so the whole
// per-layer attention chain is a flood of serialized submit+sync stalls. This
// entry encodes the WHOLE per-layer chain into ONE command buffer with ONE
// compute encoder and syncs ONCE at the end — the Metal analogue of the CUDA
// `decode_attn_block_f32` and the SYCL `rsl_decode_attn_block_usm`. The
// activations stay resident in a single StorageModeShared MTLBuffer ("slab")
// across every op; the weights + KV mirror stay resident in their own device
// buffers (resolved from the registry); nothing round-trips to the host until
// the single final wait.
//
// ORDERING / HAZARDS: a default `[cb computeCommandEncoder]` is a SERIAL encoder
// (MTLDispatchTypeSerial). On Apple Silicon every buffer here is
// StorageModeShared with the default MTLHazardTrackingModeTracked, so the serial
// encoder AUTOMATICALLY inserts the memory barriers between successive
// `dispatchThreadgroups` calls that read/write the same tracked resource (the
// slab, the mirror). That is exactly the op-to-op dependency chain we need
// (rmsnorm writes hnorm → the qkv matvecs read it → RoPE rewrites q/k → the
// KV-write reads k → flash reads the mirror → the o matvec reads attn →
// add_rmsnorm reads o), so no explicit barrier is required and the result is
// identical to running each op in its own committed buffer — just without the
// per-op host sync. (This is the documented Metal behavior for tracked resources
// on a serial compute encoder.)
//
// PRECISION: the whole block runs in f32 END TO END, including the KV mirror
// (the MLX flash-decode kernel reads F32 K/V, unlike the SYCL block's f16
// mirror) — so it is bit-exact to the CPU reference up to float reduction order,
// with no f16 round-trip anywhere. Correctness is validated by
// `doctor --metal-parity` (`attn:dev_resident_block_mlx`); this is a PERF-gated
// path (`attn:dev_resident_block_mlx` verdict), fail-closed off otherwise.
//
// OPTIONAL fused dense SwiGLU FFN (matching the CUDA + SYCL blocks): when the
// caller supplies the gate/up/down weights + `d_ff > 0`, the block continues
// device-resident past the attention residual with gate/up = W·h_norm2,
// act = silu(gate)⊙up, ffn_out = W_down·act, hidden += ffn_out — all encoded
// into the SAME command buffer (no extra commit/wait), so a whole DENSE layer's
// decode is one committed buffer. `*ffn_ran` is then 1 and the Rust caller skips
// the host FFN (`hidden` already carries the FFN residual); `h_norm2` is the
// unread FFN input and is NOT copied back. When no FFN weights are supplied
// (d_ff<=0 / any null pointer — a MoE or hybrid layer), the block stays
// ATTENTION-ONLY: `h_norm2` holds the post-attn RMSNorm (the FFN input) and the
// Rust caller runs the host FFN exactly as for the attention-only path. q/k/v
// biases and the Qwen3 q/k head RMSNorm run in the block too (bias, head norm, then
// RoPE — the host order; the norm is rsl_mlx_rmsnorm_f32_kernel in place, a row a
// head).
//
// !!! WRITE-BLIND — authored on a non-Apple host, NEVER compiled (`xcrun metal`
// / clang ObjC++ only exist on macOS) or run on a GPU. The first Mac build is
// expected to need fixes; it is PERF-gated off until `tune --dev-attn` measures
// it a win AND `doctor --metal-parity` grades it OK vs the CPU reference. On a
// non-Apple host this whole function is the inert stub below (returns 0).

#if RSL_MLX_HAVE_METAL
// Map a device-resident-block weight format code to its packed-matvec kernel +
// K alignment. Every base packed matvec has the same bindings (w 0, x 1, out 2, K 3,
// M 4, N 5) and dispatch ((M, N) threadgroups of 32 lanes, `mlx_packed_matvec_align`),
// so the block takes any GGUF block format: a Q4_K_M model's Q6_K attn_v / ffn_down
// layers, Q5_K_M, the legacy and IQ formats. The codes are rsl_formats.h's (one
// numbering for every backend, rustllama-kernels-common's BlockFmt, which
// `mlx_block_weight_kind` in accel.rs maps a weight to); an unknown code ⇒ nil ⇒ decline.
static NSString *mlx_block_matvec_kernel(int code, int *k_align) {
    const char *name = nullptr;
    int align = 256;
    switch (code) {
        case RSL_FMT_Q4_K: name = "rsl_mlx_matvec_q4_k_packed_f32_kernel"; break;
        case RSL_FMT_Q8_0: name = "rsl_mlx_matvec_q8_0_packed_f32_kernel"; align = 32; break;
        case RSL_FMT_Q6_K: name = "rsl_mlx_matvec_q6_k_packed_f32_kernel"; break;
        case RSL_FMT_Q4_0: name = "rsl_mlx_matvec_q4_0_packed_f32_kernel"; align = 32; break;
        case RSL_FMT_Q4_1: name = "rsl_mlx_matvec_q4_1_packed_f32_kernel"; align = 32; break;
        case RSL_FMT_Q5_0: name = "rsl_mlx_matvec_q5_0_packed_f32_kernel"; align = 32; break;
        case RSL_FMT_Q5_1: name = "rsl_mlx_matvec_q5_1_packed_f32_kernel"; align = 32; break;
        case RSL_FMT_IQ4_NL: name = "rsl_mlx_matvec_iq4_nl_packed_f32_kernel"; align = 32; break;
        case RSL_FMT_IQ4_XS: name = "rsl_mlx_matvec_iq4_xs_packed_f32_kernel"; break;
        case RSL_FMT_Q5_K: name = "rsl_mlx_matvec_q5_k_packed_f32_kernel"; break;
        case RSL_FMT_Q3_K: name = "rsl_mlx_matvec_q3_k_packed_f32_kernel"; break;
        case RSL_FMT_Q2_K: name = "rsl_mlx_matvec_q2_k_packed_f32_kernel"; break;
        case RSL_FMT_IQ3_S: name = "rsl_mlx_matvec_iq3_s_packed_f32_kernel"; break;
        case RSL_FMT_IQ3_XXS: name = "rsl_mlx_matvec_iq3_xxs_packed_f32_kernel"; break;
        case RSL_FMT_IQ2_XXS: name = "rsl_mlx_matvec_iq2_xxs_packed_f32_kernel"; break;
        case RSL_FMT_IQ2_XS: name = "rsl_mlx_matvec_iq2_xs_packed_f32_kernel"; break;
        case RSL_FMT_IQ2_S: name = "rsl_mlx_matvec_iq2_s_packed_f32_kernel"; break;
        case RSL_FMT_IQ1_S: name = "rsl_mlx_matvec_iq1_s_packed_f32_kernel"; break;
        case RSL_FMT_IQ1_M: name = "rsl_mlx_matvec_iq1_m_packed_f32_kernel"; break;
        case RSL_FMT_MA2: name = "rsl_mlx_matvec_ma2_packed_f32_kernel"; align = 64; break;
        case RSL_FMT_MA3: name = "rsl_mlx_matvec_ma3_packed_f32_kernel"; align = 64; break;
        case RSL_FMT_MA4: name = "rsl_mlx_matvec_ma4_packed_f32_kernel"; align = 64; break;
        case RSL_FMT_MA5: name = "rsl_mlx_matvec_ma5_packed_f32_kernel"; align = 64; break;
        case RSL_FMT_MA6: name = "rsl_mlx_matvec_ma6_packed_f32_kernel"; align = 64; break;
        case RSL_FMT_MA8: name = "rsl_mlx_matvec_ma8_packed_f32_kernel"; align = 64; break;
        default: break;
    }
    if (name == nullptr) {
        if (k_align) *k_align = 0;
        return nil;
    }
    if (k_align) *k_align = align;
    return [NSString stringWithUTF8String:name];
}
#endif

// Bit f: format f's 64-token prefill GEMM runs over bf16 tiles (rsl_mlxf_gemm64b_*, LOSSY;
// the forward pass sets it from the `gemm:mlx_bf16:<fmt>` verdicts) — where its f32 GEMM's bit
// is on too and the bf16 pipeline built.
static std::atomic<int> g_mlxf_bf16_mask{0};
extern "C" void rsl_mlx_fast_set_bf16_mask(int mask) { g_mlxf_bf16_mask.store(mask); }
extern "C" int rsl_mlx_fast_get_bf16_mask(void) { return g_mlxf_bf16_mask.load(); }

// BX: a bf16-tile 64-token GEMM whose caller has its input as bf16 too (the prefill block's
// producers write that copy beside their f32 rows, rsl_mlx_fast.metal's `_bx` kernels) reads
// it (rsl_mlxf_gemm64x_*) instead of converting the f32 rows as it stages them: the same
// value rounded the same way, so the same bits. RUSTLLAMA_MLX_GEMM_BX=0 off; -1 = not yet
// read from the environment; rsl_mlx_fast_set_bx overrides (the parity probe).
static std::atomic<int> g_mlxf_bx{-1};
static bool mlxf_bx_on() {
    int v = g_mlxf_bx.load();
    if (v < 0) {
        const char *e = std::getenv("RUSTLLAMA_MLX_GEMM_BX");
        int expect = -1;
        g_mlxf_bx.compare_exchange_strong(expect, (e && *e == '0') ? 0 : 1);
        v = g_mlxf_bx.load();
    }
    return v != 0;
}
extern "C" void rsl_mlx_fast_set_bx(int on) { g_mlxf_bx.store(on ? 1 : 0); }
extern "C" int rsl_mlx_fast_get_bx(void) { return mlxf_bx_on() ? 1 : 0; }

#if RSL_MLX_HAVE_METAL
// ---- Fast kernels (mlx/rsl_mlx_fast.metal, their own metallib) ----------------------
//
// Optional: build.rs embeds an EMPTY library where rsl_mlx_fast.metal did not compile,
// and a kernel whose pipeline does not build is simply not used — every caller then runs
// the base kernel. Which fast kernels run is the mask (`rsl_mlx_fast_set_mask`, set by
// the Rust side from the `matvec:mlx_fast:<fmt>` / `gemm:mlx_simd:<fmt>` verdicts): bit
// f = the decode matvec of format f, bit 32 + f = the prefill GEMM (a 64-bit mask). Formats:
// 0 Q4_K, 1 Q6_K, 2 Q8_0, 3 Q4_0, 4 Q5_0, 5 Q5_1, 6 Q4_1, 7 IQ4_NL, 8 Q5_K, 9 Q3_K, 10 Q2_K,
// 11 IQ4_XS, 12 IQ3_S, 13 IQ3_XXS, 14 IQ2_XXS, 15 IQ2_XS, 16 IQ2_S, 17 IQ1_S, 18 IQ1_M,
// 19..24 the MLX affine formats MA2 / MA3 / MA4 / MA5 / MA6 / MA8.
// Nothing here latches an error for "not available": only a failed command buffer does.
// An optional metallib of its own (the fast kernels; the hybrid forward's, rsl_mlx_hyb.metal):
// build.rs compiles each TOLERANTLY, so its bytes may be empty or fail to load — then
// `pipeline` returns nil and every caller runs without it. Pipelines are cached per device; a
// name whose pipeline did not build is remembered and never retried.
struct MlxOptLib {
    const unsigned char *bytes;
    unsigned long len;
    const char *what;
    id<MTLLibrary> library;  // strong
    id<MTLDevice> dev;       // strong (which device the library / pipelines are for)
    bool failed;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *psos;
    NSMutableSet<NSString *> *bad;
    std::mutex mu;

    MlxOptLib(const unsigned char *b, unsigned long n, const char *w)
        : bytes(b), len(n), what(w), library(nil), dev(nil), failed(false), psos(nil), bad(nil) {}

    id<MTLComputePipelineState> pipeline(id<MTLDevice> d, NSString *name) {
        std::lock_guard<std::mutex> lk(mu);
        if (len == 0 || d == nil || name == nil) return nil;
        if (dev != d) {
            dev = d;
            library = nil;
            failed = false;
            psos = [NSMutableDictionary dictionary];
            bad = [NSMutableSet set];
        }
        if (failed) return nil;
        if (library == nil) {
            NSError *err = nil;
            dispatch_data_t dd =
                dispatch_data_create(bytes, (size_t)len, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            library = [d newLibraryWithData:dd error:&err];
            if (library == nil) {
                std::fprintf(stderr, "rsl_mlx: %s library failed to load: %s\n", what,
                             err ? err.localizedDescription.UTF8String : "(nil)");
                failed = true;
                return nil;
            }
        }
        id<MTLComputePipelineState> cached = [psos objectForKey:name];
        if (cached != nil) return cached;
        if ([bad containsObject:name]) return nil;
        id<MTLFunction> fn = [library newFunctionWithName:name];
        NSError *err = nil;
        id<MTLComputePipelineState> pso =
            fn == nil ? nil : [d newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            std::fprintf(stderr, "rsl_mlx: %s kernel %s unavailable: %s\n", what,
                         name.UTF8String, err ? err.localizedDescription.UTF8String
                                              : "(not in library)");
            [bad addObject:name];
            return nil;
        }
        [psos setObject:pso forKey:name];
        return pso;
    }
};

static MlxOptLib g_mlxf_lib(rsl_mlx_fast_metallib, rsl_mlx_fast_metallib_len, "fast-kernel");

static id<MTLComputePipelineState> mlxf_pipeline(id<MTLDevice> dev, NSString *name) {
    return g_mlxf_lib.pipeline(dev, name);
}

static NSString *mlxf_name(int fmt, bool gemm) {
    switch (fmt) {
        case 0: return gemm ? @"rsl_mlxf_gemm_q4_k" : @"rsl_mlxf_mv_q4_k";
        case 1: return gemm ? @"rsl_mlxf_gemm_q6_k" : @"rsl_mlxf_mv_q6_k";
        case 2: return gemm ? @"rsl_mlxf_gemm_q8_0" : @"rsl_mlxf_mv_q8_0";
        case 3: return gemm ? @"rsl_mlxf_gemm_q4_0" : @"rsl_mlxf_mv_q4_0";
        case 4: return gemm ? @"rsl_mlxf_gemm_q5_0" : @"rsl_mlxf_mv_q5_0";
        case 5: return gemm ? @"rsl_mlxf_gemm_q5_1" : @"rsl_mlxf_mv_q5_1";
        case 6: return gemm ? @"rsl_mlxf_gemm_q4_1" : @"rsl_mlxf_mv_q4_1";
        case 7: return gemm ? @"rsl_mlxf_gemm_iq4_nl" : @"rsl_mlxf_mv_iq4_nl";
        case 8: return gemm ? @"rsl_mlxf_gemm_q5_k" : @"rsl_mlxf_mv_q5_k";
        case 9: return gemm ? @"rsl_mlxf_gemm_q3_k" : @"rsl_mlxf_mv_q3_k";
        case 10: return gemm ? @"rsl_mlxf_gemm_q2_k" : @"rsl_mlxf_mv_q2_k";
        case 11: return gemm ? @"rsl_mlxf_gemm_iq4_xs" : @"rsl_mlxf_mv_iq4_xs";
        case 12: return gemm ? @"rsl_mlxf_gemm_iq3_s" : @"rsl_mlxf_mv_iq3_s";
        case 13: return gemm ? @"rsl_mlxf_gemm_iq3_xxs" : @"rsl_mlxf_mv_iq3_xxs";
        case 14: return gemm ? @"rsl_mlxf_gemm_iq2_xxs" : @"rsl_mlxf_mv_iq2_xxs";
        case 15: return gemm ? @"rsl_mlxf_gemm_iq2_xs" : @"rsl_mlxf_mv_iq2_xs";
        case 16: return gemm ? @"rsl_mlxf_gemm_iq2_s" : @"rsl_mlxf_mv_iq2_s";
        case 17: return gemm ? @"rsl_mlxf_gemm_iq1_s" : @"rsl_mlxf_mv_iq1_s";
        case 18: return gemm ? @"rsl_mlxf_gemm_iq1_m" : @"rsl_mlxf_mv_iq1_m";
        case 19: return gemm ? @"rsl_mlxf_gemm_ma2" : @"rsl_mlxf_mv_ma2";
        case 20: return gemm ? @"rsl_mlxf_gemm_ma3" : @"rsl_mlxf_mv_ma3";
        case 21: return gemm ? @"rsl_mlxf_gemm_ma4" : @"rsl_mlxf_mv_ma4";
        case 22: return gemm ? @"rsl_mlxf_gemm_ma5" : @"rsl_mlxf_mv_ma5";
        case 23: return gemm ? @"rsl_mlxf_gemm_ma6" : @"rsl_mlxf_mv_ma6";
        case 24: return gemm ? @"rsl_mlxf_gemm_ma8" : @"rsl_mlxf_mv_ma8";
        default: return nil;
    }
}
// The prefill GEMM's pipeline (64 rows x 32 tokens a threadgroup of 128 threads); nil where
// it did not build or takes fewer threads.
static id<MTLComputePipelineState> mlxf_gemm_pso(id<MTLDevice> dev, int fmt) {
    id<MTLComputePipelineState> p = mlxf_pipeline(dev, mlxf_name(fmt, true));
    return (p != nil && p.maxTotalThreadsPerThreadgroup >= 128) ? p : nil;
}
// RUSTLLAMA_MLX_GEMM64=0: every batch on the 32-token GEMM again (default: past 32 tokens the
// 64-token tile, rsl_mlxf_gemm64_*, where it built — the same values, ~13% faster).
static bool mlxf_gemm64_on() {
    static const bool on = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_GEMM64");
        return !(e && *e == '0');
    }();
    return on;
}
// How the fast GEMM runs N tokens of format `fmt` (its mask bit already checked): the 64-token
// tile over the first n64 tokens — the whole 64 x 64 tiles, where M % 64 == 0 and its pipeline
// built — and the 32-token kernel over the tokens past them (all of them where n64 == 0). The
// 64-token kernel takes whole tiles only: an edge path in it cost its main loop ~25% (see
// rsl_mlx_fast.metal). Measured on an M4 it won or tied from 64 tokens at every shape tried
// (2048x2048 at 128 tokens 0.88 -> 0.46 ms), so no grid-size threshold.
struct MlxfGemmPlan {
    id<MTLComputePipelineState> p64 = nil, p32 = nil;
    int n64 = 0;
    bool xh = false;  // p64 reads the bf16 copy of x (rsl_mlxf_gemm64x_*)
};
// `xh`: the caller has x as bf16 too ([N][K] bfloat, 16-byte aligned), so the bf16-tile kernel
// may read that copy.
static bool mlxf_gemm_plan(id<MTLDevice> dev, int fmt, int M, int N, MlxfGemmPlan *plan,
                           bool xh = false) {
    plan->p64 = nil;
    plan->n64 = 0;
    plan->xh = false;
    if (N >= 64 && (M % 64) == 0 && mlxf_gemm64_on()) {
        NSString *n32 = mlxf_name(fmt, true);
        NSString *n64 = n32 == nil ? nil
                                   : [n32 stringByReplacingOccurrencesOfString:@"rsl_mlxf_gemm_"
                                                                    withString:@"rsl_mlxf_gemm64_"];
        // The bf16-tile kernel where its bit is on and it built (reading the bf16 copy of x
        // where there is one), else the f32 one.
        id<MTLComputePipelineState> p = nil;
        if (n32 != nil && ((g_mlxf_bf16_mask.load() >> fmt) & 1) != 0) {
            if (xh && mlxf_bx_on()) {
                p = mlxf_pipeline(dev, [n32 stringByReplacingOccurrencesOfString:@"rsl_mlxf_gemm_"
                                                                      withString:@"rsl_mlxf_gemm64x_"]);
                if (p != nil && p.maxTotalThreadsPerThreadgroup >= 128) plan->xh = true;
                else p = nil;
            }
            if (p == nil)
                p = mlxf_pipeline(dev, [n32 stringByReplacingOccurrencesOfString:@"rsl_mlxf_gemm_"
                                                                      withString:@"rsl_mlxf_gemm64b_"]);
        }
        if (p == nil && n64 != nil) p = mlxf_pipeline(dev, n64);
        if (p != nil && p.maxTotalThreadsPerThreadgroup >= 128) {
            plan->p64 = p;
            plan->n64 = (N / 64) * 64;
        }
    }
    plan->p32 = plan->n64 < N ? mlxf_gemm_pso(dev, fmt) : nil;
    return plan->n64 == N || plan->p32 != nil;
}
// Encode a plan's dispatches (out[N][M] = W x^T, x [N][K]). They write disjoint tokens and read
// the same inputs, so they need no barrier between them on a concurrent encoder.
static void mlxf_enc_gemm(id<MTLComputeCommandEncoder> enc, const MlxfGemmPlan &plan,
                          id<MTLBuffer> bw, size_t ow, id<MTLBuffer> bx, size_t ox,
                          id<MTLBuffer> bo, size_t oo, int M, int K, int N,
                          id<MTLBuffer> bxh = nil, size_t oxh = 0) {
    const int kk = K, mm = M;
    if (plan.n64 > 0) {
        const int nn = plan.n64;
        [enc setComputePipelineState:plan.p64];
        [enc setBuffer:bw offset:ow atIndex:0];
        if (plan.xh) [enc setBuffer:bxh offset:oxh atIndex:1];
        else [enc setBuffer:bx offset:ox atIndex:1];
        [enc setBuffer:bo offset:oo atIndex:2];
        [enc setBytes:&kk length:sizeof(int) atIndex:3];
        [enc setBytes:&mm length:sizeof(int) atIndex:4];
        [enc setBytes:&nn length:sizeof(int) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(M / 64), (NSUInteger)(nn / 64), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    if (plan.n64 < N) {
        // The tail as a GEMM of its own: x and out advanced by n64 tokens (16-byte aligned:
        // K is a multiple of 32).
        const int nn = N - plan.n64;
        [enc setComputePipelineState:plan.p32];
        [enc setBuffer:bw offset:ow atIndex:0];
        [enc setBuffer:bx offset:ox + (size_t)plan.n64 * (size_t)K * sizeof(float) atIndex:1];
        [enc setBuffer:bo offset:oo + (size_t)plan.n64 * (size_t)M * sizeof(float) atIndex:2];
        [enc setBytes:&kk length:sizeof(int) atIndex:3];
        [enc setBytes:&mm length:sizeof(int) atIndex:4];
        [enc setBytes:&nn length:sizeof(int) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((M + 63) / 64), (NSUInteger)((nn + 31) / 32), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}
// K multiple (super-block / block width: the MA formats' 64) and weight-offset alignment the
// kernels load with (Q4_K / Q5_K / Q2_K / IQ4_XS and the MA formats 4-byte words — their blocks
// are multiples of 4 bytes; the other blocks, the IQ grid formats' too, are 2-byte aligned only).
static int mlxf_k_align(int fmt) {
    return fmt >= 19 ? 64 : (fmt <= 1 || fmt >= 8) ? 256 : 32;
}
static size_t mlxf_w_align(int fmt) {
    return (fmt == 0 || fmt == 8 || fmt == 10 || fmt == 11 || fmt >= 19) ? 4 : 2;
}
// The fast formats (rsl_mlx_fast.metal's RSL_MLXF_*; the mask's bit f / 32 + f) and the
// block-format code (rsl_formats.h) each is.
static constexpr int kMlxfFormats = 25;
// The mask's first GEMM bit (decode bits 0..31, GEMM bits 32..63).
static constexpr int kMlxfGemmBit = 32;
static int mlxf_fmt_of(int code) {
    switch (code) {
        case RSL_FMT_Q4_K: return 0;
        case RSL_FMT_Q6_K: return 1;
        case RSL_FMT_Q8_0: return 2;
        case RSL_FMT_Q4_0: return 3;
        case RSL_FMT_Q5_0: return 4;
        case RSL_FMT_Q5_1: return 5;
        case RSL_FMT_Q4_1: return 6;
        case RSL_FMT_IQ4_NL: return 7;
        case RSL_FMT_Q5_K: return 8;
        case RSL_FMT_Q3_K: return 9;
        case RSL_FMT_Q2_K: return 10;
        case RSL_FMT_IQ4_XS: return 11;
        case RSL_FMT_IQ3_S: return 12;
        case RSL_FMT_IQ3_XXS: return 13;
        case RSL_FMT_IQ2_XXS: return 14;
        case RSL_FMT_IQ2_XS: return 15;
        case RSL_FMT_IQ2_S: return 16;
        case RSL_FMT_IQ1_S: return 17;
        case RSL_FMT_IQ1_M: return 18;
        case RSL_FMT_MA2: return 19;
        case RSL_FMT_MA3: return 20;
        case RSL_FMT_MA4: return 21;
        case RSL_FMT_MA5: return 22;
        case RSL_FMT_MA6: return 23;
        case RSL_FMT_MA8: return 24;
        default: return -1;
    }
}
// Rows a fast decode-matvec threadgroup covers (rsl_mlx_fast.metal's MV_NSG * MV_R).
static constexpr int kMlxfMvRows = 8;
#endif

static std::atomic<long long> g_mlxf_mask{0};

extern "C" void rsl_mlx_fast_set_mask(long long mask) { g_mlxf_mask.store(mask); }
extern "C" long long rsl_mlx_fast_get_mask(void) { return g_mlxf_mask.load(); }

// Which fast pipelines build on `s`'s device (bit f the decode matvec of format f, 32 + f its
// GEMM; 0 where the library is empty, failed to load, or off Apple Silicon).
extern "C" long long rsl_mlx_fast_available(rsl_mlx_stream *s) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr) return 0;
    long long bits = 0;
    @autoreleasepool {
        for (int f = 0; f < kMlxfFormats; ++f)
            for (int g = 0; g < 2; ++g)
                if (mlxf_pipeline(s->device, mlxf_name(f, g != 0)) != nil)
                    bits |= 1LL << (f + kMlxfGemmBit * g);
    }
    return bits;
#else
    (void)s;
    return 0;
#endif
}

// Which bf16-tile 64-token GEMMs build on `s`'s device (bit f format f; 0 where the Metal
// toolchain had no bfloat, or off Apple Silicon).
extern "C" int rsl_mlx_fast_bf16_available(rsl_mlx_stream *s) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr) return 0;
    int bits = 0;
    @autoreleasepool {
        for (int f = 0; f < kMlxfFormats; ++f) {
            NSString *n = mlxf_name(f, true);
            if (n == nil) continue;
            id<MTLComputePipelineState> p = mlxf_pipeline(
                s->device, [n stringByReplacingOccurrencesOfString:@"rsl_mlxf_gemm_"
                                                        withString:@"rsl_mlxf_gemm64b_"]);
            if (p != nil && p.maxTotalThreadsPerThreadgroup >= 128) bits |= 1 << f;
        }
    }
    return bits;
#else
    (void)s;
    return 0;
#endif
}

// out[N, M] = W[M, K] . x[N, K]^T on the fast kernels: N == 1 the decode matvec, N > 1
// the simdgroup GEMM. 0 = ran; 1 = not taken (mask off, no pipeline, shape or alignment
// it does not handle — the caller runs the base kernel); -1 = the GPU failed (latched).
extern "C" int rsl_mlx_fast_matvec(rsl_mlx_stream *s, int fmt, const void *w, const float *x,
                                   float *out, int M, int K, int N) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || w == nullptr || x == nullptr || out == nullptr) return 1;
    if (fmt < 0 || fmt >= kMlxfFormats || M <= 0 || K <= 0 || N <= 0) return 1;
    const bool gemm = N > 1;
    if (((g_mlxf_mask.load() >> (gemm ? kMlxfGemmBit + fmt : fmt)) & 1) == 0) return 1;
    if ((K % mlxf_k_align(fmt)) != 0) return 1;
    size_t ow = 0, ox = 0, oo = 0;
    id<MTLBuffer> bw = mlx_resolve(w, &ow);
    id<MTLBuffer> bx = mlx_resolve(x, &ox);
    id<MTLBuffer> bo = mlx_resolve(out, &oo);
    if (bw == nil || bx == nil || bo == nil) return 1;
    if ((ow % mlxf_w_align(fmt)) != 0 || (ox % 16) != 0 || (oo % 4) != 0) return 1;
    @autoreleasepool {
        MlxfGemmPlan plan;
        id<MTLComputePipelineState> pso = nil;
        if (gemm) {
            if (!mlxf_gemm_plan(s->device, fmt, M, N, &plan)) return 1;
        } else {
            pso = mlxf_pipeline(s->device, mlxf_name(fmt, false));
            if (pso == nil || pso.maxTotalThreadsPerThreadgroup < 64) return 1;
        }
        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (gemm) {
            mlxf_enc_gemm(enc, plan, bw, ow, bx, ox, bo, oo, M, K, N);
        } else {
            const int kk = K, mm = M;
            [enc setComputePipelineState:pso];
            [enc setBuffer:bw offset:ow atIndex:0];
            [enc setBuffer:bx offset:ox atIndex:1];
            [enc setBuffer:bo offset:oo atIndex:2];
            [enc setBytes:&kk length:sizeof(int) atIndex:3];
            [enc setBytes:&mm length:sizeof(int) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((M + kMlxfMvRows - 1) / kMlxfMvRows), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) { g_rsl_mlx_errors++; return -1; }
        return 0;
    }
#else
    (void)s; (void)fmt; (void)w; (void)x; (void)out; (void)M; (void)K; (void)N;
    return 1;
#endif
}

#if RSL_MLX_HAVE_METAL
// The decode block's matvecs: the fast decode kernel where the format has one
// (`mlxf_fmt_of`), its mask bit is on, its pipeline built and the weight / activation
// offsets suit its loads, else the base kernel.
static id<MTLComputePipelineState> mlx_block_fast_pso(id<MTLDevice> dev, int code, size_t ow) {
    const int fmt = mlxf_fmt_of(code);
    if (fmt < 0 || ((g_mlxf_mask.load() >> fmt) & 1) == 0 || (ow % mlxf_w_align(fmt)) != 0)
        return nil;
    id<MTLComputePipelineState> pso = mlxf_pipeline(dev, mlxf_name(fmt, false));
    return (pso != nil && pso.maxTotalThreadsPerThreadgroup >= 64) ? pso : nil;
}

// Whether mlx_enc_mm runs a `code` weight's N-token product (N > 1) on the fast GEMM: its mask
// bit on, K and the offsets as its loads need. `fmt` = mlxf_fmt_of(code).
static bool mlx_mm_fast_gemm_ok(int fmt, int K, size_t ow, size_t ox, size_t oy) {
    return fmt >= 0 && ((g_mlxf_mask.load() >> (kMlxfGemmBit + fmt)) & 1) != 0
           && (K % mlxf_k_align(fmt)) == 0 && (ow % mlxf_w_align(fmt)) == 0 && (ox % 16) == 0
           && (oy % 4) == 0;
}

// How many leading tokens of mlx_enc_mm's product of a `code` weight (at offset ow) over x
// [N][K] at ox read ONLY a bf16 copy of x (the 64-token bf16-tile kernel with BX on and built,
// given a copy): 0 where none does. Where it is > 0 the producer of x writes the copy, and where
// every GEMM of a group reads it for its 64-token region the producer skips those f32 rows.
static int mlx_mm_bx_tokens(id<MTLDevice> dev, int code, size_t ow, size_t ox, size_t oy, int M,
                            int K, int N) {
    if (N <= 1 || !mlxf_bx_on()) return 0;
    int align = 0;
    if (mlx_block_matvec_kernel(code, &align) == nil || align <= 0 || (K % align) != 0) return 0;
    const int fmt = mlxf_fmt_of(code);
    if (!mlx_mm_fast_gemm_ok(fmt, K, ow, ox, oy)) return 0;
    MlxfGemmPlan plan;
    if (!mlxf_gemm_plan(dev, fmt, M, N, &plan, true)) return 0;
    return plan.xh ? plan.n64 : 0;
}

// Encode y[N][M] = W x into `enc` — W a block-format weight (rsl_formats.h `code`) at (bw,
// ow), x [N][K] at (bx, ox), y at (by, oy): one row the decode matvec (the fast kernel where
// its mask bit is on and the offsets suit it), more the fast simdgroup GEMM where its bit is
// on, else the base packed kernel over (M, N) threadgroups. false (nothing encoded) for a
// format or K it does not take or a pipeline that did not build. The hybrid forward's mm and
// the prefill block share it. (bxh, oxh), where given: the same x as bf16 [N][K], which the
// 64-token bf16-tile GEMM reads instead of converting x as it stages it (the same bits).
static bool mlx_enc_mm(id<MTLComputeCommandEncoder> enc, id<MTLDevice> dev, int code,
                       id<MTLBuffer> bw, size_t ow, id<MTLBuffer> bx, size_t ox,
                       id<MTLBuffer> by, size_t oy, int M, int K, int N,
                       id<MTLBuffer> bxh = nil, size_t oxh = 0) {
    if (enc == nil || M <= 0 || K <= 0 || N <= 0) return false;
    int align = 0;
    NSString *base = mlx_block_matvec_kernel(code, &align);
    if (base == nil || align <= 0 || (K % align) != 0) return false;
    const int fmt = mlxf_fmt_of(code);
    id<MTLComputePipelineState> pso = nil;
    MTLSize grid = MTLSizeMake((NSUInteger)M, (NSUInteger)N, 1);
    NSUInteger tpg = 32;
    bool bind_n = true;
    if (N == 1) {
        id<MTLComputePipelineState> fast = mlx_block_fast_pso(dev, code, ow);
        if (fast != nil && (ox % 16) == 0 && (oy % 4) == 0) {
            pso = fast;
            grid = MTLSizeMake((NSUInteger)((M + kMlxfMvRows - 1) / kMlxfMvRows), 1, 1);
            tpg = 64;
            bind_n = false;
        }
    } else if (mlx_mm_fast_gemm_ok(fmt, K, ow, ox, oy)) {
        MlxfGemmPlan plan;
        if (mlxf_gemm_plan(dev, fmt, M, N, &plan, bxh != nil && (oxh % 16) == 0)) {
            mlxf_enc_gemm(enc, plan, bw, ow, bx, ox, by, oy, M, K, N, bxh, oxh);
            return true;
        }
    }
    if (pso == nil) {
        pso = mlx_pipeline(dev, base);
        if (pso == nil || pso.maxTotalThreadsPerThreadgroup < 32) return false;
    }
    const int kk = K, mm = M, nn = N;
    [enc setComputePipelineState:pso];
    [enc setBuffer:bw offset:ow atIndex:0];
    [enc setBuffer:bx offset:ox atIndex:1];
    [enc setBuffer:by offset:oy atIndex:2];
    [enc setBytes:&kk length:sizeof(int) atIndex:3];
    [enc setBytes:&mm length:sizeof(int) atIndex:4];
    if (bind_n) [enc setBytes:&nn length:sizeof(int) atIndex:5];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    return true;
}

// RSL_MLX_PROF=1: the decode block's host wall and GPU time (cb.GPUStart/EndTime), summed
// and printed to stderr every 256 calls. Diagnostic only.
static bool mlx_prof_on() {
    static const bool on = [] { const char *e = std::getenv("RSL_MLX_PROF"); return e && *e == '1'; }();
    return on;
}
struct MlxProf { double host_s = 0, gpu_s = 0, enc_s = 0; long n = 0; };
static void mlx_prof_add(MlxProf &p, const char *what, double host_s, double enc_s, double gpu_s) {
    p.host_s += host_s; p.enc_s += enc_s; p.gpu_s += gpu_s;
    if (++p.n % 256 == 0) {
        std::fprintf(stderr, "[mlx-prof] %s: %ld calls, per call: wall %.1f us, encode %.1f us, gpu %.1f us\n",
                     what, p.n, 1e6 * p.host_s / p.n, 1e6 * p.enc_s / p.n, 1e6 * p.gpu_s / p.n);
    }
}
static double mlx_now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// The host clock of a command buffer's GPUStartTime / GPUEndTime (mach_absolute_time, in
// seconds), for the profiler's idle breakdown.
static double mlx_host_s() {
#if RSL_MLX_HAVE_METAL
    static mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t t;
        mach_timebase_info(&t);
        return t;
    }();
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
#else
    return mlx_now_s();
#endif
}

// Layers a decode chain's command buffer holds before it is committed (the first layer is
// always committed alone, so the GPU starts at once): RUSTLLAMA_MLX_CHAIN_COMMIT=<n>,
// default 4; 0 = one command buffer a token, committed by the drain.
static int mlx_chain_commit_every() {
    static const int n = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_CHAIN_COMMIT");
        return e ? std::max(0, std::atoi(e)) : 4;
    }();
    return n;
}
// Wait for the chain's already-committed command buffers (in order) and forget them;
// false where one reported an error.
static bool mlx_chain_wait_sent(rsl_mlx_stream *s) {
    bool ok = true;
    if (s->chain_sent == nil) return ok;
    for (id<MTLCommandBuffer> c in s->chain_sent) {
        [c waitUntilCompleted];
        if (c.status == MTLCommandBufferStatusError) ok = false;
    }
    [s->chain_sent removeAllObjects];
    return ok;
}
// The decode block's slab for chain position `i` (0 outside a chain): kept and reused, grown
// as needed. Its previous user has completed (see rsl_mlx_stream::slabs).
static id<MTLBuffer> mlx_block_slab(rsl_mlx_stream *s, int i, NSUInteger bytes) {
    if (s->slabs == nil) s->slabs = [NSMutableArray array];
    while ((int)s->slabs.count <= i) [s->slabs addObject:[NSNull null]];
    id cur = s->slabs[(NSUInteger)i];
    if (cur == (id)[NSNull null] || [(id<MTLBuffer>)cur length] < bytes) {
        id<MTLBuffer> b = [s->device newBufferWithLength:bytes
                                                 options:MTLResourceStorageModeShared];
        if (b == nil) return nil;
        s->slabs[(NSUInteger)i] = b;
        return b;
    }
    return (id<MTLBuffer>)cur;
}
// RUSTLLAMA_MLX_DEFER_ADD=0: every chained layer adds its FFN output into the residual
// itself again (default: the next layer's first norm does, as add + RMSNorm).
static bool mlx_defer_add() {
    static const bool on = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_DEFER_ADD");
        return !(e && *e == '0');
    }();
    return on;
}
// RUSTLLAMA_MLX_DECODE_POST=0: the decode block's q / k / v biases, head norms, RoPE and
// mirror writes as their own launches again (default: the prefill block's fused post, one
// launch, n = 1).
static bool mlx_decode_post() {
    static const bool on = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_DECODE_POST");
        return !(e && *e == '0');
    }();
    return on;
}
// RSL_MLX_NOBAR=1: no memory barriers in the decode block — WRONG results; timing only
// (what the barriers cost).
static bool mlx_nobar() {
    static const bool on = [] {
        const char *e = std::getenv("RSL_MLX_NOBAR");
        return e && *e == '1';
    }();
    return on;
}
// RSL_MLX_NOBAR_MASK=<n>: skip the decode block's barrier sites whose bit is set (bit i = the
// layer's i-th barrier) — WRONG results; timing only (what each site costs). On an M4, Qwen3
// 0.6B at depth 512, each of the ten sites a dense layer has was worth ~3.5 us a layer
// (decode 199 -> 201-205 tok/s with any one dropped); none stood out. Resource-scoped barriers
// over the buffers the block writes, and untracked slabs, measured the same as buffer-scope.
static unsigned long mlx_nobar_mask() {
    static const unsigned long m = [] {
        const char *e = std::getenv("RSL_MLX_NOBAR_MASK");
        return e ? std::strtoul(e, nullptr, 0) : 0ul;
    }();
    return m;
}
// hidden += the chain's pending FFN output, encoded into `enc` (a barrier first); false
// where the pipeline is missing.
static bool mlx_apply_pending_add(rsl_mlx_stream *s, id<MTLComputeCommandEncoder> enc) {
    if (s->chain_pend == nil) return true;
    id<MTLComputePipelineState> pso = mlx_pipeline(s->device, @"rsl_mlx_add_f32_kernel");
    if (pso == nil) return false;
    const int n = s->chain_pend_n;
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:pso];
    [enc setBuffer:s->chain_hid offset:0 atIndex:0];
    [enc setBuffer:s->chain_pend offset:s->chain_pend_off atIndex:1];
    [enc setBytes:&n length:sizeof(int) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 255) / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    s->chain_pend = nil;
    return true;
}

// Split-KV flash decode (rsl_mlx_flash_decode_split_f32_d{64,128,256} + the combine):
// most splits a call, and the floats of its partials scratch.
static constexpr int kMlxFdMaxSplits = 32;
static size_t mlx_fd_part_elems(int n_heads, int head_dim) {
    return (size_t)n_heads * kMlxFdMaxSplits * (size_t)(head_dim + 2);
}

// Encode the decode attention over an F32 mirror [n_kv_heads, max_ctx, head_dim] into
// `enc`: the split-KV GQA-shared kernel where the width has an instantiation (64 / 128 /
// 256) and a group fits a threadgroup (<= 8 q heads a kv head), else the one-simdgroup-a-
// head kernel. ~64 visible keys a split, at most kMlxFdMaxSplits; `part` holds
// mlx_fd_part_elems floats. Returns false where a pipeline is missing (error latched).
static bool mlx_encode_flash_decode_f32(id<MTLComputeCommandEncoder> enc, id<MTLDevice> dev,
                                        id<MTLBuffer> bq, size_t oq, id<MTLBuffer> bk,
                                        size_t ok, id<MTLBuffer> bv, size_t ov,
                                        id<MTLBuffer> bo, size_t oo, id<MTLBuffer> bp,
                                        size_t op, int n_heads, int n_kv_heads, int head_dim,
                                        int max_ctx, int kv_len, int window, float softcap,
                                        bool concurrent, bool kvh = false, int sets_mode = -1) {
    const int n_gqa = n_heads / n_kv_heads;
    // The sets kernel (rsl_mlx.metal) where its 16-byte K loads are aligned;
    // RUSTLLAMA_MLX_DECODE_SETS=0 the one-set kernel and its split counts.
    static const bool sets_off = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_DECODE_SETS");
        return e && *e == '0';
    }();
    const bool sets = (sets_mode < 0 ? !sets_off : sets_mode != 0) && ok % 16 == 0 && ov % 16 == 0;
    NSString *name = head_dim == 64    ? @"rsl_mlx_flash_decode_split_f32_d64"
                     : head_dim == 128 ? @"rsl_mlx_flash_decode_split_f32_d128"
                     : head_dim == 256 ? @"rsl_mlx_flash_decode_split_f32_d256"
                                       : nil;
    if (name != nil && sets)
        name = [name stringByReplacingOccurrencesOfString:@"_split_" withString:@"_sets_"];
    if (name != nil) name = mlx_kvn(name, kvh);
    static const bool split_off = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_DECODE_SPLIT");
        return e && *e == '0';
    }();
    if (name != nil && n_gqa <= 8 && bp != nil && !split_off) {
        id<MTLComputePipelineState> pso = mlx_pipeline(dev, name);
        id<MTLComputePipelineState> comb =
            mlx_pipeline(dev, @"rsl_mlx_flash_decode_combine_f32_kernel");
        if (pso == nil || comb == nil) return false;
        const int t_lo = (window > 0 && kv_len > window) ? (kv_len - window) : 0;
        const int len = kv_len - t_lo;
        // Splits of at least RUSTLLAMA_MLX_DECODE_SPLIT_POS keys (a multiple of 32, default
        // 64), and at most RUSTLLAMA_MLX_DECODE_SPLIT_TG threadgroups (kv heads x splits) a
        // call: default 8 for the sets kernel (each threadgroup up to 8 tiles in flight;
        // on an M4 8 of them ran fastest for 1, 2 and 8 kv heads alike, 10-16 a little
        // slower), 32 for the one-set kernel. That one on an M4 (10 cores): 32 to 64
        // threadgroups decoded fastest at every depth measured, 512 to 8192, with one kv head
        // or eight. Uncapped, eight kv heads at depth 2048 ran 128 (splits of 128 keys) or
        // 256 (of 64) threadgroups: Granite 3.1 3B-A800M 104.9 -> 108.9 tok/s, Qwen3-0.6B
        // 98.5 -> 103.2 (from 128), Llama-3.2-3B 41.7 -> 42.6 (from 256); at depth 8192 128
        // and 256 ran slower than 64 (0.6B 59.4 / 57.7 vs 61.0).
        static const int split_pos = [] {
            const char *e = std::getenv("RUSTLLAMA_MLX_DECODE_SPLIT_POS");
            const int n = e ? std::atoi(e) : 0;
            return n > 0 ? (n + 31) / 32 * 32 : 64;
        }();
        static const int split_tg_env = [] {
            const char *e = std::getenv("RUSTLLAMA_MLX_DECODE_SPLIT_TG");
            const int n = e ? std::atoi(e) : 0;
            return n > 0 ? n : 0;
        }();
        const int split_tg = split_tg_env > 0 ? split_tg_env : sets ? 8 : 32;
        // Sets: up to 8 of the group's simdgroups (the merge's threadgroup memory holds 32,
        // 16 at width 256), within the pipeline's thread limit.
        int n_sets = 1;
        if (sets) {
            const int max_sg = std::min<int>(head_dim == 256 ? 16 : 32,
                                             (int)(pso.maxTotalThreadsPerThreadgroup / 32));
            n_sets = std::max(1, std::min(8, max_sg / n_gqa));
        }
        int n_splits = (len + split_pos - 1) / split_pos;
        const int tg_cap = (split_tg + n_kv_heads - 1) / n_kv_heads;
        if (n_splits > tg_cap) n_splits = tg_cap;
        n_splits = n_splits < 1 ? 1 : n_splits > kMlxFdMaxSplits ? kMlxFdMaxSplits : n_splits;
        int chunk = (len + n_splits - 1) / n_splits;
        chunk = (chunk + 31) / 32 * 32;
        n_splits = (len + chunk - 1) / chunk;  // no split left empty by the rounding
        [enc setComputePipelineState:pso];
        [enc setBuffer:bq offset:oq atIndex:0];
        [enc setBuffer:bk offset:ok atIndex:1];
        [enc setBuffer:bv offset:ov atIndex:2];
        [enc setBuffer:bo offset:oo atIndex:3];
        [enc setBuffer:bp offset:op atIndex:4];
        [enc setBytes:&n_heads length:sizeof(int) atIndex:5];
        [enc setBytes:&n_kv_heads length:sizeof(int) atIndex:6];
        [enc setBytes:&max_ctx length:sizeof(int) atIndex:7];
        [enc setBytes:&kv_len length:sizeof(int) atIndex:8];
        [enc setBytes:&window length:sizeof(int) atIndex:9];
        [enc setBytes:&softcap length:sizeof(float) atIndex:10];
        [enc setBytes:&chunk length:sizeof(int) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_kv_heads, (NSUInteger)n_splits, 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)(32 * n_gqa * n_sets), 1, 1)];
        if (n_splits > 1) {
            // A concurrent encoder orders nothing by itself: the combine reads the partials.
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:comb];
            [enc setBuffer:bp offset:op atIndex:0];
            [enc setBuffer:bo offset:oo atIndex:1];
            [enc setBytes:&head_dim length:sizeof(int) atIndex:2];
            [enc setBytes:&n_splits length:sizeof(int) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        return true;
    }
    id<MTLComputePipelineState> pso =
        mlx_pipeline(dev, mlx_kvn(@"rsl_mlx_flash_attn_decode_f32_kernel", kvh));
    if (pso == nil) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:bq offset:oq atIndex:0];
    [enc setBuffer:bk offset:ok atIndex:1];
    [enc setBuffer:bv offset:ov atIndex:2];
    [enc setBuffer:bo offset:oo atIndex:3];
    [enc setBytes:&n_heads length:sizeof(int) atIndex:4];
    [enc setBytes:&n_kv_heads length:sizeof(int) atIndex:5];
    [enc setBytes:&head_dim length:sizeof(int) atIndex:6];
    [enc setBytes:&max_ctx length:sizeof(int) atIndex:7];
    [enc setBytes:&kv_len length:sizeof(int) atIndex:8];
    [enc setBytes:&window length:sizeof(int) atIndex:9];
    [enc setBytes:&softcap length:sizeof(float) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return true;
}

// Build every pipeline mlx_encode_flash_decode_f32 may pick for this width, so a caller can
// decline before encoding anything (pipelines are cached; the error is latched on a miss).
static bool mlx_fd_prepare(id<MTLDevice> dev, int head_dim, bool kvh = false) {
    if (mlx_pipeline(dev, mlx_kvn(@"rsl_mlx_flash_attn_decode_f32_kernel", kvh)) == nil)
        return false;
    NSString *name = head_dim == 64    ? @"rsl_mlx_flash_decode_split_f32_d64"
                     : head_dim == 128 ? @"rsl_mlx_flash_decode_split_f32_d128"
                     : head_dim == 256 ? @"rsl_mlx_flash_decode_split_f32_d256"
                                       : nil;
    if (name == nil) return true;
    NSString *sets = [name stringByReplacingOccurrencesOfString:@"_split_" withString:@"_sets_"];
    return mlx_pipeline(dev, mlx_kvn(name, kvh)) != nil
           && mlx_pipeline(dev, mlx_kvn(sets, kvh)) != nil
           && mlx_pipeline(dev, @"rsl_mlx_flash_decode_combine_f32_kernel") != nil;
}

// The fused q / k / v post's operands (rsl_mlx.metal's RslPfPost; the prefill block's
// step, and the decode block's as one row).
struct RslPfPost {
    int nh, nkv, hd, max_ctx, base, il;
    int has_bq, has_bk, has_bv, has_qn, has_kn;
    float eps;
};

static void mlx_block_mv(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> base,
                         id<MTLComputePipelineState> fast, id<MTLBuffer> bw, size_t ow,
                         id<MTLBuffer> slab, size_t x_off, size_t out_off, int K, int M) {
    const bool f = fast != nil && (x_off % 16) == 0;
    const int one = 1;
    [enc setComputePipelineState:(f ? fast : base)];
    [enc setBuffer:bw offset:ow atIndex:0];
    [enc setBuffer:slab offset:x_off atIndex:1];
    [enc setBuffer:slab offset:out_off atIndex:2];
    [enc setBytes:&K length:sizeof(int) atIndex:3];
    [enc setBytes:&M length:sizeof(int) atIndex:4];
    if (f) {
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((M + kMlxfMvRows - 1) / kMlxfMvRows), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        [enc setBytes:&one length:sizeof(int) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}
#endif

// GPU nanoseconds of `iters` back-to-back y[N][M] = W x dispatches of block format `code`
// on device pointers w / x / y, as the forward pass encodes them (mlx_enc_mm under the
// current fast mask), in ONE command buffer on a serial encoder, from its GPU timestamps:
// the kernels alone, without the ~0.3 ms host round trip of a matvec call, which is longer
// than a decode matvec and decided the probes' A/Bs. -1 = not encoded (format, shape or
// pipeline), -2 = the GPU failed (latched).
extern "C" long long rsl_mlx_bench_mm(rsl_mlx_stream *s, int code, const void *w, const float *x,
                                      float *y, int M, int K, int N, int iters) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || w == nullptr || x == nullptr || y == nullptr || iters <= 0) return -1;
    size_t ow = 0, ox = 0, oy = 0;
    id<MTLBuffer> bw = mlx_resolve(w, &ow);
    id<MTLBuffer> bx = mlx_resolve(x, &ox);
    id<MTLBuffer> by = mlx_resolve(y, &oy);
    if (bw == nil || bx == nil || by == nil) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < iters; ++i) {
            if (!mlx_enc_mm(enc, s->device, code, bw, ow, bx, ox, by, oy, M, K, N)) {
                [enc endEncoding];
                return -1;
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            g_rsl_mlx_errors++;
            return -2;
        }
        const double ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
        return ns > 0.0 ? (long long)ns : 1;
    }
#else
    (void)s; (void)code; (void)w; (void)x; (void)y; (void)M; (void)K; (void)N; (void)iters;
    return -1;
#endif
}

// The decode blocks' attention (mlx_encode_flash_decode_f32: the split-KV kernels and their
// combine) as one call — the parity probe's entry. k / v f32, or (kvh) IEEE halves, laid out
// [n_kv_heads][max_ctx][head_dim]; sets: 0 the one-set kernel, 1 the sets kernel (where its
// alignment holds), -1 the default.
extern "C" int rsl_mlx_flash_decode_split(rsl_mlx_stream *s, const float *q, const void *k,
    const void *v, float *out, int n_heads, int n_kv_heads, int head_dim, int max_ctx,
    int kv_len, int window, float softcap, int kvh, int sets) {
#if RSL_MLX_HAVE_METAL
    if (!s || !q || !k || !v || !out) return -1;
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0 || kv_len <= 0
        || kv_len > max_ctx || (n_heads % n_kv_heads) != 0 || head_dim > 256)
        return -1;
    size_t oq = 0, ok = 0, ov = 0, oo = 0;
    id<MTLBuffer> bq = mlx_resolve(q, &oq);
    id<MTLBuffer> bk = mlx_resolve(k, &ok);
    id<MTLBuffer> bv = mlx_resolve(v, &ov);
    id<MTLBuffer> bo = mlx_resolve(out, &oo);
    if (bq == nil || bk == nil || bv == nil || bo == nil) { g_rsl_mlx_errors++; return -1; }
    @autoreleasepool {
        if (!mlx_fd_prepare(s->device, head_dim, kvh != 0)) return -1;
        id<MTLBuffer> bp = [s->device
            newBufferWithLength:(NSUInteger)(mlx_fd_part_elems(n_heads, head_dim) * sizeof(float))
                        options:MTLResourceStorageModeShared];
        if (bp == nil) { g_rsl_mlx_errors++; return -1; }
        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        const bool ok_enc = mlx_encode_flash_decode_f32(
            enc, s->device, bq, oq, bk, ok, bv, ov, bo, oo, bp, 0, n_heads, n_kv_heads,
            head_dim, max_ctx, kv_len, window, softcap, false, kvh != 0, sets);
        [enc endEncoding];
        if (!ok_enc) return -1;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) { g_rsl_mlx_errors++; return -1; }
        return 0;
    }
#else
    (void)s;(void)q;(void)k;(void)v;(void)out;(void)n_heads;(void)n_kv_heads;(void)head_dim;(void)max_ctx;(void)kv_len;(void)window;(void)softcap;(void)kvh;(void)sets;
    return -1;
#endif
}

extern "C" int rsl_mlx_decode_attn_block_f32(
    rsl_mlx_stream *s,
    // q/k/v/o weights: DEVICE pointers (registry-resolvable) to the packed bytes
    // + a format code each (0=Q4_K, 1=Q8_0). The Rust caller uploaded + cached
    // them (one device buffer per weight, keyed by host byte-address).
    const void *wq_dev, int kq,
    const void *wk_dev, int kk,
    const void *wv_dev, int kv_kind,
    const void *wo_dev, int ko,
    // Optional dense-FFN weights (gate/up/down): DEVICE pointers + a format code
    // each, plus `d_ff`. All-null + d_ff<=0 ⇒ attention-only. `ffn_ran` (nullable)
    // receives 1 when the device FFN ran so the Rust caller skips the host FFN.
    const void *wg_dev, int kg,
    const void *wu_dev, int ku,
    const void *wd_dev, int kd,
    int d_ff,
    int *ffn_ran,
    // Norms + inv_freq as HOST f32 (staged into the slab here — tiny O(d_model)
    // vectors, unlike the big cached weights).
    const float *attn_norm, const float *ffn_norm, const float *inv_freq,
    // Optional (nullable) HOST f32: the Qwen3 per-head q / k RMSNorm weights (head_dim
    // each) and the q / k / v biases (Qwen1.5 / 2 / 2.5; d_q, d_kv, d_kv) — applied as
    // the host forward does: bias, then head norm, then RoPE.
    const float *q_norm, const float *k_norm,
    const float *bq, const float *bk, const float *bv,
    // Optional (nullable) HOST f32 SANDWICH norms, d_model each (Gemma 2 / 3, GLM-4): the o
    // projection normed by `post_attn_norm` before its residual add, the FFN's down
    // projection by `post_ffn_norm`. `act` bit 0: GeGLU (gelu-tanh) for SwiGLU's SiLU; bit
    // 1: the FFN must run here. Any of them set and the FFN not runnable: the block declines.
    const float *post_attn_norm, const float *post_ffn_norm, int act,
    // hidden: HOST f32, in (pre-attn residual) AND out (post-attn [+ FFN]
    // residual).
    float *hidden,
    // h_norm2: HOST f32 out — the post-attn RMSNorm == the FFN input. Copied back
    // only when the device FFN did NOT run (else an unread intermediate).
    float *h_norm2,
    // k_row / v_row: HOST f32 out — this token's post-RoPE K / plain V
    // (head-major), for the caller to append to the host KV cache.
    float *k_row, float *v_row,
    // KV MIRROR: the layer's persistent F32 device-resident K/V buffers
    // (DEVICE pointers, registry-resolvable), already seeded with the prefill
    // history rows [0, pos) by the caller.
    void *k_mirror, void *v_mirror,
    int n_heads, int n_kv_heads, int head_dim, int d_model,
    int pos, int max_ctx, int kv_len, float rms_eps,
    // Per-layer SWA window (0 = full causal) + Gemma2 attention-logit soft-cap
    // (0 = off) for THIS layer's internal flash-decode. Passthrough no-ops at 0,
    // so a non-SWA / non-Gemma2 layer is byte-identical to the pre-feature block.
    int window, float softcap,
    // Non-zero: q / k (and their biases / head norms) are stored with INTERLEAVED
    // rotation pairs (2j, 2j+1), the llama family's GGUF layout; RoPE turns those.
    int rope_il,
    // CHAIN: `chain_in` — the residual is in the stream's chain buffer, left there by the
    // previous layer's block (`hidden` is not read), whose command buffer is still open;
    // `chain_out` — encode into that open command buffer (or open one) and return
    // without committing: the residual stays in the chain buffer and `hidden`, `h_norm2`,
    // `k_row`, `v_row` are NOT written (this layer's K / V rows are in the mirrors at
    // `pos`). Only a layer whose FFN runs here chains (`*chained` = 1);
    // rsl_mlx_decode_block_drain completes the chain.
    int chain_in, int chain_out, int *chained) {
#if RSL_MLX_HAVE_METAL
    if (ffn_ran) *ffn_ran = 0;
    if (chained) *chained = 0;
    // A device-routed MoE FFN follows this block (rsl_mlx_decode_block_next_moe): an
    // attention-only layer chains too, leaving its FFN input for that FFN.
    const bool moe_next = s != nullptr && s->chain_moe_next != 0;
    if (s != nullptr) {
        s->chain_moe_next = 0;
        s->moe_in_buf = nil;
    }
    if (chain_in && (s == nullptr || s->chain_cb == nil || s->chain_hid == nil
                     || s->chain_hid.length < (NSUInteger)d_model * sizeof(float))) {
        return 0;  // no open chain to continue (the caller drains and runs it unchained)
    }
    // Outside a chain nothing is pending (every chain is drained before an unchained call).
    if (!chain_in && s != nullptr) s->chain_pend = nil;
    if (!s || !wq_dev || !wk_dev || !wv_dev || !wo_dev || !attn_norm || !ffn_norm
        || !inv_freq || !hidden || !h_norm2 || !k_row || !v_row || !k_mirror
        || !v_mirror) {
        return 0;
    }
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || d_model <= 0
        || (head_dim % 2) != 0 || (n_heads % n_kv_heads) != 0
        || kv_len <= 0 || kv_len > max_ctx || pos < 0 || pos >= max_ctx) {
        return 0;
    }
    const int d_q = n_heads * head_dim;
    const int d_kv = n_kv_heads * head_dim;
    const int half = head_dim / 2;
    // Per-weight matvec kernel + K alignment (fail-closed on an unknown code or
    // a non-K-aligned dim — q/k/v consume K=d_model, o consumes K=d_q).
    int aq = 0, ak = 0, av = 0, ao = 0;
    NSString *mvq_name = mlx_block_matvec_kernel(kq, &aq);
    NSString *mvk_name = mlx_block_matvec_kernel(kk, &ak);
    NSString *mvv_name = mlx_block_matvec_kernel(kv_kind, &av);
    NSString *mvo_name = mlx_block_matvec_kernel(ko, &ao);
    if (mvq_name == nil || mvk_name == nil || mvv_name == nil || mvo_name == nil) return 0;
    if ((d_model % aq) != 0 || (d_model % ak) != 0 || (d_model % av) != 0 || (d_q % ao) != 0) {
        return 0;
    }
    // Dense-FFN gate (fail-closed, mirroring the SYCL/CUDA blocks): run the fused
    // FFN only when d_ff>0, all three weight pointers are non-null, and each FFN
    // matvec format is supported + K-aligned (gate/up consume K=d_model, down
    // consumes K=d_ff). Any miss ⇒ attention-only (the caller runs the host FFN).
    int ag = 0, au = 0, ad = 0;
    NSString *mvg_name = nil, *mvu_name = nil, *mvd_name = nil;
    bool do_ffn = (d_ff > 0 && wg_dev && wu_dev && wd_dev);
    if (do_ffn) {
        mvg_name = mlx_block_matvec_kernel(kg, &ag);
        mvu_name = mlx_block_matvec_kernel(ku, &au);
        mvd_name = mlx_block_matvec_kernel(kd, &ad);
        if (mvg_name == nil || mvu_name == nil || mvd_name == nil
            || (d_model % ag) != 0 || (d_model % au) != 0 || (d_ff % ad) != 0) {
            do_ffn = false;  // unsupported FFN format ⇒ attention-only, caller host-FFN
        }
    }
    const int dff = do_ffn ? d_ff : 0;
    const double t_start = mlx_prof_on() ? mlx_now_s() : 0.0;
    @autoreleasepool {
        id<MTLDevice> dev = s->device;
        // Resolve weights + KV mirrors to (buffer, offset). All were allocated
        // through rsl_mlx_malloc_* so they are in the registry; a miss ⇒ decline.
        size_t owq=0, owk=0, owv=0, owo=0, okm=0, ovm=0;
        id<MTLBuffer> bwq = mlx_resolve(wq_dev, &owq);
        id<MTLBuffer> bwk = mlx_resolve(wk_dev, &owk);
        id<MTLBuffer> bwv = mlx_resolve(wv_dev, &owv);
        id<MTLBuffer> bwo = mlx_resolve(wo_dev, &owo);
        id<MTLBuffer> bkm = mlx_resolve(k_mirror, &okm);
        id<MTLBuffer> bvm = mlx_resolve(v_mirror, &ovm);
        if (bwq==nil||bwk==nil||bwv==nil||bwo==nil||bkm==nil||bvm==nil) { g_rsl_mlx_errors++; return 0; }
        // Dense-FFN weights (only when do_ffn). A resolve miss ⇒ drop to
        // attention-only rather than failing the block (the attention still runs
        // device-resident; the caller runs the host FFN).
        size_t owg=0, owu=0, owd=0;
        id<MTLBuffer> bwg = nil, bwu = nil, bwd = nil;
        if (do_ffn) {
            bwg = mlx_resolve(wg_dev, &owg);
            bwu = mlx_resolve(wu_dev, &owu);
            bwd = mlx_resolve(wd_dev, &owd);
            if (bwg==nil||bwu==nil||bwd==nil) do_ffn = false;
        }
        // Build every pipeline up front so a missing/failed kernel declines
        // BEFORE we encode anything (error latched by mlx_pipeline).
        id<MTLComputePipelineState> pso_rms = mlx_pipeline(dev, @"rsl_mlx_rmsnorm_f32_kernel");
        // The one-row norms' float4 forms (used where the rows are 16-byte aligned).
        id<MTLComputePipelineState> pso_rms4 = mlx_pipeline(dev, @"rsl_mlx_rmsnorm_v4_f32_kernel");
        id<MTLComputePipelineState> pso_add4 = mlx_pipeline(dev, @"rsl_mlx_add_rmsnorm_v4_f32_kernel");
        id<MTLComputePipelineState> pso_mvq = mlx_pipeline(dev, mvq_name);
        id<MTLComputePipelineState> pso_mvk = mlx_pipeline(dev, mvk_name);
        id<MTLComputePipelineState> pso_mvv = mlx_pipeline(dev, mvv_name);
        id<MTLComputePipelineState> pso_rope = mlx_pipeline(dev, @"rsl_mlx_rope_f32_kernel");
        // `act` bit 2: the K / V mirrors are f16 (the host's unified f16 slabs).
        const bool kvh = (act & 4) != 0;
        id<MTLComputePipelineState> pso_kvw =
            mlx_pipeline(dev, mlx_kvn(@"rsl_mlx_kv_write_f32_kernel", kvh));
        id<MTLComputePipelineState> pso_flash =
            mlx_pipeline(dev, mlx_kvn(@"rsl_mlx_flash_attn_decode_f32_kernel", kvh));
        id<MTLComputePipelineState> pso_mvo = mlx_pipeline(dev, mvo_name);
        id<MTLComputePipelineState> pso_add = mlx_pipeline(dev, @"rsl_mlx_add_rmsnorm_f32_kernel");
        // The fused q / k / v post (the prefill block's kernel, one row): head widths to 256.
        id<MTLComputePipelineState> pso_post =
            (mlx_decode_post() && head_dim <= 256)
                ? mlx_pipeline(dev, mlx_kvn(@"rsl_mlx_prefill_qkv_post_f32", kvh)) : nil;
        // Bias adds (rsl_mlx_add_f32_kernel) only where a bias is given; the head norms
        // reuse pso_rms (it indexes rows by threadgroup: one row a head, in place).
        const bool any_bias = bq != nullptr || bk != nullptr || bv != nullptr;
        id<MTLComputePipelineState> pso_bias =
            any_bias ? mlx_pipeline(dev, @"rsl_mlx_add_f32_kernel") : nil;
        if (any_bias && pso_bias == nil) return 0;  // error already latched
        // Fast decode matvecs where enabled (nil = the base kernel).
        id<MTLComputePipelineState> fst_q = mlx_block_fast_pso(dev, kq, owq);
        id<MTLComputePipelineState> fst_k = mlx_block_fast_pso(dev, kk, owk);
        id<MTLComputePipelineState> fst_v = mlx_block_fast_pso(dev, kv_kind, owv);
        id<MTLComputePipelineState> fst_o = mlx_block_fast_pso(dev, ko, owo);
        if (pso_rms==nil||pso_mvq==nil||pso_mvk==nil||pso_mvv==nil||pso_rope==nil
            ||pso_kvw==nil||pso_flash==nil||pso_mvo==nil||pso_add==nil||pso_rms4==nil
            ||pso_add4==nil) {
            return 0;  // error already latched
        }
        // FFN pipelines (gate/up/down matvecs + silu_mul + add). Built only when
        // do_ffn; a nil pipeline drops to attention-only (fail-closed).
        id<MTLComputePipelineState> pso_mvg = nil, pso_mvu = nil, pso_mvd = nil;
        id<MTLComputePipelineState> pso_silu = nil, pso_addf = nil;
        id<MTLComputePipelineState> fst_g = nil, fst_u = nil, fst_d = nil;
        if (do_ffn) {
            pso_mvg  = mlx_pipeline(dev, mvg_name);
            pso_mvu  = mlx_pipeline(dev, mvu_name);
            pso_mvd  = mlx_pipeline(dev, mvd_name);
            pso_silu = mlx_pipeline(dev, (act & 1) ? @"rsl_mlx_gelu_mul_f32_kernel"
                                                  : @"rsl_mlx_silu_mul_f32_kernel");
            fst_g = mlx_block_fast_pso(dev, kg, owg);
            fst_u = mlx_block_fast_pso(dev, ku, owu);
            fst_d = mlx_block_fast_pso(dev, kd, owd);
            pso_addf = mlx_pipeline(dev, @"rsl_mlx_add_f32_kernel");
            // A nil FFN pipeline drops to attention-only (the attention still
            // runs device-resident; the caller runs the host FFN) — strictly
            // better than declining the whole layer, and fail-closed.
            if (pso_mvg==nil||pso_mvu==nil||pso_mvd==nil||pso_silu==nil||pso_addf==nil) {
                do_ffn = false;
            }
        }
        // The generic forward's extras (sandwich norms, GeGLU) need the whole layer here:
        // the host FFN an attention-only block leaves would apply neither.
        const bool sandwich = post_attn_norm != nullptr || post_ffn_norm != nullptr;
        if ((sandwich || (act & 3) != 0) && !do_ffn) return 0;
        id<MTLComputePipelineState> pso_nadd =
            sandwich ? mlx_pipeline(dev, @"rsl_mlx_norm_add_rmsnorm_v4_f32_kernel") : nil;
        if (sandwich && pso_nadd == nil) return 0;  // error already latched
        // ONE slab for every intermediate activation + the tiny norm/inv_freq
        // host copies. StorageModeShared ⇒ `.contents` is host-addressable, so
        // host inputs stage in and host outputs read back with plain memcpy (no
        // explicit H2D/D2H). Single alloc + single free per call; the WIN is
        // collapsing the ~10 commit+wait pairs into one, not avoiding this slab.
        //   layout: hidden | hnorm | q | k | v | attn | o | hnorm2 | an | fn | if
        //           [ | gate | up | act ]   (bracketed FFN region only when
        //           do_ffn; dff==0 collapses it). ffn_out reuses `o` — free once
        //           step 7's residual+norm consumed it — like the CUDA/SYCL blocks.
        const size_t off_hidden = 0;
        const size_t off_hnorm  = off_hidden + (size_t)d_model;
        const size_t off_q      = off_hnorm  + (size_t)d_model;
        const size_t off_k      = off_q      + (size_t)d_q;
        const size_t off_v      = off_k      + (size_t)d_kv;
        const size_t off_attn   = off_v      + (size_t)d_kv;
        const size_t off_o      = off_attn   + (size_t)d_q;
        const size_t off_hnorm2 = off_o      + (size_t)d_model;
        const size_t off_an     = off_hnorm2 + (size_t)d_model;
        const size_t off_fn     = off_an     + (size_t)d_model;
        const size_t off_if     = off_fn     + (size_t)d_model;
        const size_t off_gate   = off_if     + (size_t)half;
        const size_t off_up     = off_gate   + (size_t)dff;
        const size_t off_act    = off_up     + (size_t)dff;
        // Optional head-norm weights + biases (zero-length when absent).
        const size_t off_qn     = off_act    + (size_t)dff;
        const size_t off_kn     = off_qn     + (q_norm ? (size_t)head_dim : 0);
        const size_t off_bq     = off_kn     + (k_norm ? (size_t)head_dim : 0);
        const size_t off_bk     = off_bq     + (bq ? (size_t)d_q : 0);
        const size_t off_bv     = off_bk     + (bk ? (size_t)d_kv : 0);
        // Split-KV flash decode partials.
        const size_t off_part   = off_bv     + (bv ? (size_t)d_kv : 0);
        // The sandwich norms (16-byte aligned: the float4 kernel reads them).
        auto r4 = [](size_t x) { return (x + 3) & ~(size_t)3; };
        const size_t off_pan    = r4(off_part + mlx_fd_part_elems(n_heads, head_dim));
        const size_t off_pfn    = off_pan    + (post_attn_norm ? r4((size_t)d_model) : 0);
        const size_t slab_elems = off_pfn    + (post_ffn_norm ? (size_t)d_model : 0);
        id<MTLBuffer> slab = mlx_block_slab(s, s->slab_base + (chain_in ? s->chain_n : 0),
                                            (NSUInteger)(slab_elems * sizeof(float)));
        if (slab == nil) { g_rsl_mlx_errors++; return 0; }
        float *sb = (float *)[slab contents];
        // The residual: the slab's `hidden` region, or — in a chain — the stream's chain
        // buffer, which outlives this call's slab (the next chained layer reads it).
        // Only a layer whose FFN runs here chains (its residual is complete on return).
        // Timing splits (RSL_MLX_PROF=12) never chain.
        const bool prof_split_env = mlx_prof_on() && std::getenv("RSL_MLX_PROF")[1] == '2';
        const bool chain_o = chain_out != 0 && (do_ffn || moe_next) && !prof_split_env;
        const bool use_chain_hid = chain_in != 0 || chain_o;
        if (use_chain_hid && !chain_in
            && (s->chain_hid == nil || s->chain_hid.length < (NSUInteger)d_model * sizeof(float))) {
            s->chain_hid = [dev newBufferWithLength:(NSUInteger)d_model * sizeof(float)
                                            options:MTLResourceStorageModeShared];
            if (s->chain_hid == nil) { g_rsl_mlx_errors++; return 0; }
        }
        id<MTLBuffer> hb = use_chain_hid ? s->chain_hid : slab;
        const size_t hoff = use_chain_hid ? 0 : off_hidden * sizeof(float);
        float *hp = (float *)((char *)[hb contents] + hoff);
        // Every pipeline the flash decode will use, before anything is encoded (a chained
        // layer must not leave a half-encoded layer in the open command buffer).
        if (!mlx_fd_prepare(dev, head_dim, kvh)) return 0;
        // Stage host inputs into the slab (the residual only outside a chain: inside one,
        // the previous layer's queued kernels write it).
        if (!chain_in) std::memcpy(hp, hidden, (size_t)d_model * sizeof(float));
        std::memcpy(sb + off_an,     attn_norm, (size_t)d_model * sizeof(float));
        std::memcpy(sb + off_fn,     ffn_norm,  (size_t)d_model * sizeof(float));
        std::memcpy(sb + off_if,     inv_freq,  (size_t)half    * sizeof(float));
        if (q_norm) std::memcpy(sb + off_qn, q_norm, (size_t)head_dim * sizeof(float));
        if (k_norm) std::memcpy(sb + off_kn, k_norm, (size_t)head_dim * sizeof(float));
        if (bq) std::memcpy(sb + off_bq, bq, (size_t)d_q  * sizeof(float));
        if (bk) std::memcpy(sb + off_bk, bk, (size_t)d_kv * sizeof(float));
        if (bv) std::memcpy(sb + off_bv, bv, (size_t)d_kv * sizeof(float));
        if (post_attn_norm)
            std::memcpy(sb + off_pan, post_attn_norm, (size_t)d_model * sizeof(float));
        if (post_ffn_norm)
            std::memcpy(sb + off_pfn, post_ffn_norm, (size_t)d_model * sizeof(float));

        // Scalar args (setBytes copies immediately, so locals may be reused /
        // reassigned after each call). Byte offsets into the slab are element
        // offsets * 4 — 4-byte aligned, which is the only requirement for a
        // `device`-address-space binding on Apple-family GPUs (the one HW this
        // real path runs on).
        const int dm = d_model, nh = n_heads, nkv = n_kv_heads, hd = head_dim;
        const int pp = pos, mc = max_ctx, kl = kv_len, one = 1, ril = rope_il != 0;
        // Per-layer SWA window + Gemma2 soft-cap for the fused flash-decode step.
        const int win = window;
        const float sc = softcap;
        const float eps = rms_eps;

        // A chained layer continues the open command buffer; else a fresh one (which a
        // chain_out layer then leaves open).
        id<MTLCommandBuffer> cb = chain_in ? s->chain_cb : [s->queue commandBuffer];
        // A CONCURRENT encoder: the GPU may overlap dispatches up to the next memory barrier,
        // so the independent ones (q / k / v, gate / up, the two K / V writes) run side by
        // side, and a barrier is encoded only where a stage reads what an earlier one wrote
        // (a serial encoder drains the GPU between every pair of dispatches touching the
        // slab, ~14 a layer). The same kernels and inputs: the same bits.
        static const bool serial_enc = [] {
            const char *e = std::getenv("RUSTLLAMA_MLX_CONCURRENT");
            return e && *e == '0';
        }();
        auto new_enc = [&](id<MTLCommandBuffer> c) -> id<MTLComputeCommandEncoder> {
            return serial_enc ? [c computeCommandEncoder]
                              : [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        };
        id<MTLComputeCommandEncoder> enc = chain_in ? s->chain_enc : new_enc(cb);
        if (cb == nil || enc == nil) { g_rsl_mlx_errors++; return 0; }
        const bool nobar = mlx_nobar();
        const unsigned long nobar_mask = mlx_nobar_mask();
        int bar_i = 0;
        auto bar = [&]() {
            const int i = bar_i++;
            if (serial_enc || nobar || ((nobar_mask >> i) & 1ul)) return;
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        // A continued chain: the previous layer's last dispatch wrote the residual.
        if (chain_in) bar();
        // RSL_MLX_PROF=12: commit + wait at each stage boundary and sum each stage's GPU
        // time (timing only: the serial encoder already orders the stages).
        static double stage_gpu[8] = {0};
        static long stage_n = 0;
        const bool split_prof = mlx_prof_on() && std::getenv("RSL_MLX_PROF")[0] == '1'
                                && std::getenv("RSL_MLX_PROF")[1] == '2';
        auto split = [&](int st) {
            if (!split_prof) return;
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            stage_gpu[st] += cb.GPUEndTime - cb.GPUStartTime;
            cb = [s->queue commandBuffer];
            enc = new_enc(cb);
        };

        // The one-row norms (steps 1 and 7) as float4 threadgroups where every row they
        // touch is 16-byte aligned; else one 32-lane group.
        const bool norm_v4 = (d_model % 4) == 0 && (hoff % 16) == 0 && (off_an % 4) == 0
                             && (off_hnorm % 4) == 0 && (off_fn % 4) == 0
                             && (off_hnorm2 % 4) == 0 && (off_o % 4) == 0;
        auto norm_tpg = [&](id<MTLComputePipelineState> p) -> NSUInteger {
            NSUInteger t = ((NSUInteger)(d_model / 4) + 31) / 32 * 32;
            NSUInteger cap = p.maxTotalThreadsPerThreadgroup / 32 * 32;
            if (cap > 1024) cap = 1024;
            return t < 32 ? 32 : t > cap ? cap : t;
        };
        // The sandwich kernel is float4 only. (Only a barrier is encoded yet.)
        if (sandwich && !norm_v4) {
            if (!chain_in) [enc endEncoding];
            return 0;
        }
        // --- 1. h_norm = rmsnorm(hidden) * attn_norm ---
        // In a chain the previous layer may have left its FFN output pending: added here, by
        // the add + RMSNorm kernel (the float4 one: the same sum and the same norm as the
        // add and the norm launched apart).
        if (chain_in && s->chain_pend != nil && norm_v4) {
            [enc setComputePipelineState:pso_add4];
            [enc setBuffer:hb offset:hoff atIndex:0];
            [enc setBuffer:s->chain_pend offset:s->chain_pend_off atIndex:1];
            [enc setBuffer:slab offset:off_an     * sizeof(float) atIndex:2];
            [enc setBuffer:slab offset:off_hnorm  * sizeof(float) atIndex:3];
            [enc setBytes:&dm length:sizeof(int) atIndex:4];
            [enc setBytes:&eps length:sizeof(float) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(norm_tpg(pso_add4), 1, 1)];
            s->chain_pend = nil;
        } else {
            if (chain_in && s->chain_pend != nil) {
                // (Only a barrier is encoded yet: nothing half-done is left on a failure.)
                if (!mlx_apply_pending_add(s, enc)) return 0;
                bar();
            }
            [enc setComputePipelineState:(norm_v4 ? pso_rms4 : pso_rms)];
            [enc setBuffer:hb offset:hoff atIndex:0];
            [enc setBuffer:slab offset:off_an     * sizeof(float) atIndex:1];
            [enc setBuffer:slab offset:off_hnorm  * sizeof(float) atIndex:2];
            [enc setBytes:&dm length:sizeof(int) atIndex:3];
            [enc setBytes:&eps length:sizeof(float) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(norm_v4 ? norm_tpg(pso_rms4) : 32, 1, 1)];
        }
        bar();

        // --- 2. q = Wq @ h_norm ; k = Wk @ h_norm ; v = Wv @ h_norm ---
        // Each: one 32-lane group per output row; W at index 0, x (h_norm) at 1,
        // out at 2, then K/M/N scalars. K = d_model for all three.
        mlx_block_mv(enc, pso_mvq, fst_q, bwq, owq, slab, off_hnorm * sizeof(float),
                     off_q * sizeof(float), d_model, d_q);
        mlx_block_mv(enc, pso_mvk, fst_k, bwk, owk, slab, off_hnorm * sizeof(float),
                     off_k * sizeof(float), d_model, d_kv);
        mlx_block_mv(enc, pso_mvv, fst_v, bwv, owv, slab, off_hnorm * sizeof(float),
                     off_v * sizeof(float), d_model, d_kv);
        bar();

        split(0);
        if (pso_post != nil) {
            // --- 2b-4. One launch (the prefill block's post, one row at `pos`): the biases,
            //     the q / k head norms, RoPE — q in place, k into the K mirror — and v (+ its
            //     bias) into the V mirror. The slab's k / v stay pre-RoPE / unbiased: an
            //     unchained call reads its K / V rows back from the mirrors.
            const RslPfPost pq = {n_heads, n_kv_heads, head_dim, max_ctx, pos,
                                  rope_il != 0, bq != nullptr, bk != nullptr, bv != nullptr,
                                  q_norm != nullptr, k_norm != nullptr, rms_eps};
            auto B = [](size_t e) { return (NSUInteger)(e * sizeof(float)); };
            [enc setComputePipelineState:pso_post];
            [enc setBuffer:slab offset:B(off_q) atIndex:0];
            [enc setBuffer:slab offset:B(off_k) atIndex:1];
            [enc setBuffer:slab offset:B(off_v) atIndex:2];
            [enc setBuffer:bkm offset:okm atIndex:3];
            [enc setBuffer:bvm offset:ovm atIndex:4];
            // An absent tensor binds the slab (never read: its has_* flag is 0).
            [enc setBuffer:slab offset:B(bq ? off_bq : 0) atIndex:5];
            [enc setBuffer:slab offset:B(bk ? off_bk : 0) atIndex:6];
            [enc setBuffer:slab offset:B(bv ? off_bv : 0) atIndex:7];
            [enc setBuffer:slab offset:B(q_norm ? off_qn : 0) atIndex:8];
            [enc setBuffer:slab offset:B(k_norm ? off_kn : 0) atIndex:9];
            [enc setBuffer:slab offset:B(off_if) atIndex:10];
            [enc setBytes:&pq length:sizeof(pq) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(n_heads + 2 * n_kv_heads), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            // --- 2b. q/k/v biases, then the per-head q / k RMSNorm (the host order) ---
            { struct { const float *b; size_t off_b, off_x; int n; } B[3] = {
                  {bq, off_bq, off_q, d_q}, {bk, off_bk, off_k, d_kv}, {bv, off_bv, off_v, d_kv}};
              for (int i = 0; i < 3; ++i) {
                  if (B[i].b == nullptr) continue;
                  const int n = B[i].n;
                  const size_t ox = B[i].off_x * sizeof(float), ob = B[i].off_b * sizeof(float);
                  [enc setComputePipelineState:pso_bias];
                  [enc setBuffer:slab offset:ox atIndex:0];
                  [enc setBuffer:slab offset:ob atIndex:1];
                  [enc setBytes:&n length:sizeof(int) atIndex:2];
                  [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 255) / 256, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              }
              if (any_bias) bar(); }
            { struct { const float *w; size_t off_w, off_x; int rows; } H[2] = {
                  {q_norm, off_qn, off_q, n_heads}, {k_norm, off_kn, off_k, n_kv_heads}};
              for (int i = 0; i < 2; ++i) {
                  if (H[i].w == nullptr) continue;
                  // In place: each lane reads its own elements, simd_sum, then writes them.
                  const size_t ox = H[i].off_x * sizeof(float), ow = H[i].off_w * sizeof(float);
                  const NSUInteger rows = (NSUInteger)H[i].rows;
                  [enc setComputePipelineState:pso_rms];
                  [enc setBuffer:slab offset:ox atIndex:0];
                  [enc setBuffer:slab offset:ow atIndex:1];
                  [enc setBuffer:slab offset:ox atIndex:2];
                  [enc setBytes:&hd length:sizeof(int) atIndex:3];
                  [enc setBytes:&eps length:sizeof(float) atIndex:4];
                  [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
              }
              if (q_norm != nullptr || k_norm != nullptr) bar(); }

            // --- 3. RoPE q (n_heads) + RoPE k (n_kv_heads), in place ---
            { const NSUInteger total = (NSUInteger)n_heads * (NSUInteger)half;
              const NSUInteger tg = 256;
              [enc setComputePipelineState:pso_rope];
              [enc setBuffer:slab offset:off_q  * sizeof(float) atIndex:0];
              [enc setBuffer:slab offset:off_if * sizeof(float) atIndex:1];
              [enc setBytes:&nh length:sizeof(int) atIndex:2];
              [enc setBytes:&hd length:sizeof(int) atIndex:3];
              [enc setBytes:&pp length:sizeof(int) atIndex:4];
              [enc setBytes:&ril length:sizeof(int) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake((total + tg - 1) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)]; }
            { const NSUInteger total = (NSUInteger)n_kv_heads * (NSUInteger)half;
              const NSUInteger tg = 256;
              [enc setComputePipelineState:pso_rope];
              [enc setBuffer:slab offset:off_k  * sizeof(float) atIndex:0];
              [enc setBuffer:slab offset:off_if * sizeof(float) atIndex:1];
              [enc setBytes:&nkv length:sizeof(int) atIndex:2];
              [enc setBytes:&hd length:sizeof(int) atIndex:3];
              [enc setBytes:&pp length:sizeof(int) atIndex:4];
              [enc setBytes:&ril length:sizeof(int) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake((total + tg - 1) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)]; }

            bar();
            // --- 4. Scatter post-RoPE k / plain v into the F32 mirror at `pos` ---
            { const NSUInteger total = (NSUInteger)n_kv_heads * (NSUInteger)head_dim;
              const NSUInteger tg = 256;
              [enc setComputePipelineState:pso_kvw];
              [enc setBuffer:slab offset:off_k * sizeof(float) atIndex:0];
              [enc setBuffer:bkm offset:okm atIndex:1];
              [enc setBytes:&nkv length:sizeof(int) atIndex:2];
              [enc setBytes:&hd length:sizeof(int) atIndex:3];
              [enc setBytes:&pp length:sizeof(int) atIndex:4];
              [enc setBytes:&mc length:sizeof(int) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake((total + tg - 1) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
              [enc setComputePipelineState:pso_kvw];
              [enc setBuffer:slab offset:off_v * sizeof(float) atIndex:0];
              [enc setBuffer:bvm offset:ovm atIndex:1];
              [enc setBytes:&nkv length:sizeof(int) atIndex:2];
              [enc setBytes:&hd length:sizeof(int) atIndex:3];
              [enc setBytes:&pp length:sizeof(int) atIndex:4];
              [enc setBytes:&mc length:sizeof(int) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake((total + tg - 1) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)]; }
        }

        bar();
        split(1);
        // --- 5. FlashAttention decode over the mirror [0, kv_len) → attn.
        //     `win`/`sc` apply this layer's SWA window + Gemma2 soft-cap (0/0 ⇒
        //     byte-identical to the pre-feature block). ---
        if (!mlx_encode_flash_decode_f32(enc, dev, slab, off_q * sizeof(float), bkm, okm, bvm,
                                         ovm, slab, off_attn * sizeof(float), slab,
                                         off_part * sizeof(float), nh, nkv, hd, mc, kl, win,
                                         sc, !serial_enc, kvh)) {
            // (mlx_fd_prepare built every pipeline, so this is not reached.) A continued
            // chain's encoder belongs to the drain, which reports the chain lost.
            if (chain_in) s->chain_failed = 1;
            else [enc endEncoding];
            return 0;  // error already latched
        }
        bar();

        split(2);
        // --- 6. o = Wo @ attn (K = d_q, M = d_model) ---
        mlx_block_mv(enc, pso_mvo, fst_o, bwo, owo, slab, off_attn * sizeof(float),
                     off_o * sizeof(float), d_q, d_model);
        bar();

        // --- 7. hidden += o ; h_norm2 = rmsnorm(hidden) * ffn_norm ---
        //     (sandwich: hidden += rmsnorm(o) * post_attn_norm, the same launch.)
        if (post_attn_norm) {
            [enc setComputePipelineState:pso_nadd];
            [enc setBuffer:hb offset:hoff atIndex:0];
            [enc setBuffer:slab offset:off_o      * sizeof(float) atIndex:1];
            [enc setBuffer:slab offset:off_pan    * sizeof(float) atIndex:2];
            [enc setBuffer:slab offset:off_fn     * sizeof(float) atIndex:3];
            [enc setBuffer:slab offset:off_hnorm2 * sizeof(float) atIndex:4];
            [enc setBytes:&dm length:sizeof(int) atIndex:5];
            [enc setBytes:&eps length:sizeof(float) atIndex:6];
            [enc setBytes:&one length:sizeof(int) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(norm_tpg(pso_nadd), 1, 1)];
        } else {
            [enc setComputePipelineState:(norm_v4 ? pso_add4 : pso_add)];
            [enc setBuffer:hb offset:hoff atIndex:0];
            [enc setBuffer:slab offset:off_o      * sizeof(float) atIndex:1];
            [enc setBuffer:slab offset:off_fn     * sizeof(float) atIndex:2];
            [enc setBuffer:slab offset:off_hnorm2 * sizeof(float) atIndex:3];
            [enc setBytes:&dm length:sizeof(int) atIndex:4];
            [enc setBytes:&eps length:sizeof(float) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(norm_v4 ? norm_tpg(pso_add4) : 32, 1, 1)];
        }
        bar();

        split(3);
        // --- 8. optional fused dense SwiGLU FFN, encoded into the SAME encoder
        //     (no extra commit/wait): gate = Wg@h_norm2 ; up = Wu@h_norm2 ;
        //     act = silu(gate)⊙up ; o = Wd@act (REUSES `o`, free after step 7) ;
        //     hidden += o. The serial compute encoder's automatic barriers on the
        //     tracked slab give the gate/up→silu→down→add dependency chain for
        //     free (same as the attention legs). All f32 → bit-exact to the CPU
        //     SwiGLU reference up to reduction order. ---
        if (do_ffn) {
            // gate = Wg @ h_norm2 (K = d_model, M = d_ff, N = 1).
            mlx_block_mv(enc, pso_mvg, fst_g, bwg, owg, slab, off_hnorm2 * sizeof(float),
                         off_gate * sizeof(float), d_model, d_ff);
            // up = Wu @ h_norm2 (K = d_model, M = d_ff, N = 1).
            mlx_block_mv(enc, pso_mvu, fst_u, bwu, owu, slab, off_hnorm2 * sizeof(float),
                         off_up * sizeof(float), d_model, d_ff);
            bar();
            split(4);
            // act = silu(gate) ⊙ up (flat grid over d_ff elements).
            { const NSUInteger total = (NSUInteger)d_ff;
              const NSUInteger tg = 256;
              [enc setComputePipelineState:pso_silu];
              [enc setBuffer:slab offset:off_gate * sizeof(float) atIndex:0];
              [enc setBuffer:slab offset:off_up   * sizeof(float) atIndex:1];
              [enc setBuffer:slab offset:off_act  * sizeof(float) atIndex:2];
              [enc setBytes:&dff length:sizeof(int) atIndex:3];
              [enc dispatchThreadgroups:MTLSizeMake((total + tg - 1) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)]; }
            bar();
            // o = Wd @ act (K = d_ff, M = d_model, N = 1) — reuses the `o` slot.
            mlx_block_mv(enc, pso_mvd, fst_d, bwd, owd, slab, off_act * sizeof(float),
                         off_o * sizeof(float), d_ff, d_model);
            bar();
            // hidden += o (flat grid over d_model elements) — or, in a chain, left pending
            // for the next layer's first norm (or the drain) to add.
            if (post_ffn_norm) {
                // hidden += rmsnorm(down) * post_ffn_norm — the sandwich's second half (not
                // deferred: the next layer's add + RMSNorm takes a plain branch).
                const int zero = 0;
                [enc setComputePipelineState:pso_nadd];
                [enc setBuffer:hb offset:hoff atIndex:0];
                [enc setBuffer:slab offset:off_o   * sizeof(float) atIndex:1];
                [enc setBuffer:slab offset:off_pfn * sizeof(float) atIndex:2];
                [enc setBuffer:slab offset:off_pfn * sizeof(float) atIndex:3];
                [enc setBuffer:slab offset:off_o   * sizeof(float) atIndex:4];  // unwritten
                [enc setBytes:&dm length:sizeof(int) atIndex:5];
                [enc setBytes:&eps length:sizeof(float) atIndex:6];
                [enc setBytes:&zero length:sizeof(int) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(norm_tpg(pso_nadd), 1, 1)];
            } else if (chain_o && norm_v4 && mlx_defer_add()) {
                s->chain_pend = slab;
                s->chain_pend_off = off_o * sizeof(float);
                s->chain_pend_n = d_model;
            } else {
              const NSUInteger total = (NSUInteger)d_model;
              const NSUInteger tg = 256;
              [enc setComputePipelineState:pso_addf];
              [enc setBuffer:hb offset:hoff atIndex:0];
              [enc setBuffer:slab offset:off_o      * sizeof(float) atIndex:1];
              [enc setBytes:&dm length:sizeof(int) atIndex:2];
              [enc dispatchThreadgroups:MTLSizeMake((total + tg - 1) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)]; }
        }

        if (chain_o && !do_ffn) {
            // Attention only: the device-routed MoE FFN reads the post-attention norm.
            s->moe_in_buf = slab;
            s->moe_in_off = off_hnorm2 * sizeof(float);
        }
        if (chain_o) {
            // Leave the command buffer open for the next layer; the residual stays in the
            // chain buffer, this layer's K / V rows in the mirrors (the slab lives as long
            // as the command buffer, which retains what it binds). Every
            // mlx_chain_commit_every() layers the buffer is committed (not waited) and a
            // new one opened, so the GPU starts on the first layers while the host is still
            // encoding the rest of the token; the queue runs them in order and the drain
            // waits for all of them.
            if (!chain_in) {
                s->chain_n = 0;
                s->chain_t0 = mlx_prof_on() ? mlx_now_s() : 0.0;
            }
            s->chain_n++;
            const int every = mlx_chain_commit_every();
            if (every > 0 && (s->chain_n == 1 || s->chain_n % every == 0)) {
                [enc endEncoding];
                [cb commit];
                if (s->chain_sent == nil) s->chain_sent = [NSMutableArray array];
                [s->chain_sent addObject:cb];
                cb = [s->queue commandBuffer];
                enc = cb != nil ? new_enc(cb) : nil;
                if (cb == nil || enc == nil) {
                    // This layer is committed (it ran); the chain just cannot continue: the
                    // next layer's chain_in call finds no open buffer and the caller
                    // drains (waiting for these) and runs it unchained.
                    s->chain_cb = nil;
                    s->chain_enc = nil;
                    if (ffn_ran) *ffn_ran = do_ffn ? 1 : 0;
                    if (chained) *chained = 1;
                    return 1;
                }
            }
            s->chain_cb = cb;
            s->chain_enc = enc;
            if (ffn_ran) *ffn_ran = do_ffn ? 1 : 0;
            if (chained) *chained = 1;
            return 1;
        }
        s->chain_cb = nil;
        s->chain_enc = nil;
        // ONE commit + ONE wait for the whole layer's chain (with chain_in: the chained
        // layers' too).
        [enc endEncoding];
        const double t_enc = mlx_prof_on() ? mlx_now_s() : 0.0;
        [cb commit];
        [cb waitUntilCompleted];
        const bool sent_ok = mlx_chain_wait_sent(s);
        s->chain_n = 0;
        if (cb.status == MTLCommandBufferStatusError || !sent_ok) {
            g_rsl_mlx_errors++;
            if (chain_in) s->chain_failed = 1;
            return 0;
        }
        if (split_prof) {
            stage_gpu[5] += cb.GPUEndTime - cb.GPUStartTime;
            if (++stage_n % 256 == 0) {
                std::fprintf(stderr, "[mlx-prof] stages us/call: rms+qkv %.1f | bias/norm/rope/kvw %.1f | flash %.1f | o+add_norm %.1f | gate+up %.1f | silu+down+add %.1f\n",
                             1e6 * stage_gpu[0] / stage_n, 1e6 * stage_gpu[1] / stage_n, 1e6 * stage_gpu[2] / stage_n,
                             1e6 * stage_gpu[3] / stage_n, 1e6 * stage_gpu[4] / stage_n, 1e6 * stage_gpu[5] / stage_n);
            }
        }
        if (mlx_prof_on()) {
            static MlxProf prof;
            const double now = mlx_now_s();
            mlx_prof_add(prof, "decode block", now - t_start, t_enc - t_start,
                         cb.GPUEndTime - cb.GPUStartTime);
        }

        // Slab is host-addressable; read the results back. When the device FFN
        // ran, `hidden` already carries the FFN residual and `h_norm2` is an
        // unread intermediate (the caller skips the host FFN) — so skip its copy,
        // mirroring the CUDA/SYCL blocks, and report it via `ffn_ran`.
        std::memcpy(hidden,  hp,              (size_t)d_model * sizeof(float));
        if (!do_ffn)
            std::memcpy(h_norm2, sb + off_hnorm2, (size_t)d_model * sizeof(float));
        if (pso_post != nil && kvh) {
            // f16 mirrors (the unified host K/V): the rows widened. They were copied as f32
            // rows at f32 offsets — kv head h's row read 2x as far in, past the slab's end
            // for the last heads (a SIGSEGV wherever the next page was unmapped).
            const uint16_t *km = (const uint16_t *)((const char *)[bkm contents] + okm);
            const uint16_t *vm = (const uint16_t *)((const char *)[bvm contents] + ovm);
            for (int h = 0; h < n_kv_heads; ++h) {
                const size_t src = ((size_t)h * (size_t)max_ctx + (size_t)pos) * (size_t)head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    k_row[(size_t)h * head_dim + d] = mlx_h2f(km[src + d]);
                    v_row[(size_t)h * head_dim + d] = mlx_h2f(vm[src + d]);
                }
            }
        } else if (pso_post != nil) {
            // The fused post wrote the rotated K / biased V rows only into the mirrors
            // (shared memory: host-visible), [n_kv_heads][max_ctx][head_dim].
            const float *km = (const float *)((const char *)[bkm contents] + okm);
            const float *vm = (const float *)((const char *)[bvm contents] + ovm);
            for (int h = 0; h < n_kv_heads; ++h) {
                const size_t src = ((size_t)h * (size_t)max_ctx + (size_t)pos) * (size_t)head_dim;
                std::memcpy(k_row + (size_t)h * head_dim, km + src, (size_t)head_dim * sizeof(float));
                std::memcpy(v_row + (size_t)h * head_dim, vm + src, (size_t)head_dim * sizeof(float));
            }
        } else {
            std::memcpy(k_row, sb + off_k, (size_t)d_kv * sizeof(float));
            std::memcpy(v_row, sb + off_v, (size_t)d_kv * sizeof(float));
        }
        if (ffn_ran) *ffn_ran = do_ffn ? 1 : 0;
        return 1;
    }
#else
    (void)s; (void)wq_dev; (void)kq; (void)wk_dev; (void)kk; (void)wv_dev;
    (void)kv_kind; (void)wo_dev; (void)ko; (void)wg_dev; (void)kg; (void)wu_dev;
    (void)ku; (void)wd_dev; (void)kd; (void)d_ff; (void)ffn_ran;
    (void)attn_norm; (void)ffn_norm;
    (void)inv_freq; (void)hidden; (void)h_norm2; (void)k_row; (void)v_row;
    (void)k_mirror; (void)v_mirror; (void)n_heads; (void)n_kv_heads;
    (void)head_dim; (void)d_model; (void)pos; (void)max_ctx; (void)kv_len;
    (void)rms_eps; (void)window; (void)softcap; (void)rope_il;
    (void)q_norm; (void)k_norm; (void)bq; (void)bk; (void)bv;
    (void)post_attn_norm; (void)post_ffn_norm; (void)act;
    (void)chain_in; (void)chain_out;
    if (ffn_ran) *ffn_ran = 0;
    if (chained) *chained = 0;
    return 0;  // inert off Apple Silicon — the caller runs the per-op/CPU ladder
#endif
}

// Complete a decode-block chain: commit the open command buffer (if any), wait, and copy
// the residual into `hidden` (nullable: a caller abandoning the chain's result passes
// null). Returns 1 on success or when no chain was open, 0 when the GPU reported an error.
#if RSL_MLX_HAVE_METAL
// Finish a decode chain: `tail` (the in-chain LM head, or nil — it may take the last
// layer's pending add itself) and then any pending add into the chain's last buffer,
// commit, wait for it and every buffer the chain sent, and copy the residual into `hidden`.
// 1 = ok, 0 = the chained layers failed; `*tail_ok` whether the tail was encoded.
static int mlx_chain_finish(rsl_mlx_stream *s, float *hidden, int d_model,
                            bool (^tail)(id<MTLComputeCommandEncoder>), bool *tail_ok) {
    if (tail_ok != nullptr) *tail_ok = false;
    int ok = 1;
    if (s->chain_failed) {
        s->chain_failed = 0;
        ok = 0;
    }
    if (s->chain_cb != nil || (s->chain_sent != nil && s->chain_sent.count > 0)
        || s->chain_pend != nil) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = s->chain_cb;
            const double t_drain = mlx_prof_on() ? mlx_now_s() : 0.0;
            const bool sent = s->chain_sent != nil && s->chain_sent.count > 0;
            NSArray *sent_all = (mlx_prof_on() && sent) ? [s->chain_sent copy] : nil;
            if ((s->chain_pend != nil || tail != nil) && cb == nil) {
                // The chain's buffer could not be reopened after a commit (or its last commit
                // was the last layer): the pending add / the tail get a buffer of their own.
                cb = [s->queue commandBuffer];
                s->chain_enc = cb != nil ? [cb computeCommandEncoder] : nil;
                if (s->chain_enc == nil) {
                    cb = nil;
                    s->chain_pend = nil;
                    ok = 0;
                }
            }
            if (tail != nil && cb != nil && tail(s->chain_enc) && tail_ok != nullptr) {
                *tail_ok = true;
            }
            if (s->chain_pend != nil && !mlx_apply_pending_add(s, s->chain_enc)) {
                s->chain_pend = nil;
                ok = 0;
            }
            if (cb != nil) {
                [s->chain_enc endEncoding];
                s->chain_enc = nil;
                s->chain_cb = nil;
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) {
                    g_rsl_mlx_errors++;
                    ok = 0;
                }
            }
            if (!mlx_chain_wait_sent(s)) ok = 0;
            if (mlx_prof_on()) {
                // wall: chain open -> drained; encode: chain open -> drain call; gpu: the
                // buffers' summed GPU spans (an empty buffer reports none).
                double gpu = 0.0;
                for (id<MTLCommandBuffer> c in sent_all) gpu += c.GPUEndTime - c.GPUStartTime;
                if (cb != nil) gpu += cb.GPUEndTime - cb.GPUStartTime;
                static MlxProf prof;
                mlx_prof_add(prof, "decode chain", mlx_now_s() - s->chain_t0,
                             t_drain - s->chain_t0, gpu);
                // Where the GPU sat idle (host clock = the GPU timestamps' domain): from the
                // chain's open to its first buffer's start (layer 0's encode + the commit's
                // latency), between consecutive buffers, from the last buffer's end to the
                // drain's return, and from the previous chain's drain to this chain's open
                // (the host's sampling + embedding between tokens; a gap over 20 ms — a
                // prefill, the next request — is left out).
                {
                    NSMutableArray *all = [NSMutableArray arrayWithArray:(sent_all ?: @[])];
                    if (cb != nil) [all addObject:cb];
                    const double now_h = mlx_host_s();
                    const double t0_h = now_h - (mlx_now_s() - s->chain_t0);
                    static double idle[4] = {0}, prev_end_h = 0.0;
                    static long idle_n = 0, host_n = 0;
                    if (all.count > 0) {
                        id<MTLCommandBuffer> c0 = all[0], cl = all[all.count - 1];
                        idle[0] += c0.GPUStartTime - t0_h;
                        for (NSUInteger i = 1; i < all.count; ++i) {
                            const double g = ((id<MTLCommandBuffer>)all[i]).GPUStartTime
                                             - ((id<MTLCommandBuffer>)all[i - 1]).GPUEndTime;
                            if (g > 0) idle[1] += g;
                        }
                        idle[2] += now_h - cl.GPUEndTime;
                        if (prev_end_h > 0 && t0_h - prev_end_h < 0.02) {
                            idle[3] += t0_h - prev_end_h;
                            host_n++;
                        }
                        prev_end_h = now_h;
                        if (++idle_n % 256 == 0)
                            std::fprintf(stderr, "[mlx-prof] decode chain idle us/token: start %.1f | between buffers %.1f | drain wake %.1f | host between chains %.1f (%lu buffers)\n",
                                         1e6 * idle[0] / idle_n, 1e6 * idle[1] / idle_n,
                                         1e6 * idle[2] / idle_n,
                                         host_n > 0 ? 1e6 * idle[3] / host_n : 0.0,
                                         (unsigned long)all.count);
                    }
                }
            }
            s->chain_n = 0;
        }
        if (ok && hidden != nullptr && d_model > 0 && s->chain_hid != nil
            && s->chain_hid.length >= (NSUInteger)d_model * sizeof(float)) {
            std::memcpy(hidden, [s->chain_hid contents], (size_t)d_model * sizeof(float));
        }
    }
    return ok;
}
#endif

extern "C" int rsl_mlx_decode_block_drain(rsl_mlx_stream *s, float *hidden, int d_model) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr) return 1;
    return mlx_chain_finish(s, hidden, d_model, nil, nullptr);
#else
    (void)s; (void)hidden; (void)d_model;
    return 1;
#endif
}

#if RSL_MLX_HAVE_METAL
// Whether the output norm + LM head can be encoded into a chain (mlx_enc_norm_head): checked
// up front, so the tail never fails half-encoded — mlx_enc_mm declines only for a format / K
// / base pipeline it lacks.
static bool mlx_head_ok(id<MTLDevice> dev, int code, int d_model) {
    int align = 0;
    NSString *base = mlx_block_matvec_kernel(code, &align);
    if (base == nil || align <= 0 || (d_model % align) != 0 || mlx_pipeline(dev, base) == nil) {
        return false;
    }
    const bool v4 = (d_model % 4) == 0;
    return mlx_pipeline(dev, v4 ? @"rsl_mlx_rmsnorm_v4_f32_kernel" : @"rsl_mlx_rmsnorm_f32_kernel") != nil
           && (v4 ? mlx_pipeline(dev, @"rsl_mlx_add_rmsnorm_v4_f32_kernel") != nil
                  : mlx_pipeline(dev, @"rsl_mlx_add_f32_kernel") != nil);
}
// A head buffer `hb` laid out [norm weights | normed row | logits], each 16-byte aligned:
// the byte offsets of the normed row and the logits.
static size_t mlx_head_off_n(int d_model) {
    return ((size_t)d_model * sizeof(float) + 15) / 16 * 16;
}
static size_t mlx_head_off_l(int d_model) { return 2 * mlx_head_off_n(d_model); }
// The model's output RMSNorm of the chain's residual — the last layer's pending FFN output
// added by the norm's own launch — and the LM head (block format `code`, buffer `bw` at
// `ow`) into `hb`'s logits, encoded into `enc` (mlx_head_ok checked first).
static bool mlx_enc_norm_head(rsl_mlx_stream *s, id<MTLComputeCommandEncoder> enc,
                              id<MTLDevice> dev, id<MTLBuffer> hb, int d_model, float eps,
                              int code, id<MTLBuffer> bw, size_t ow, int vocab) {
    const bool v4 = (d_model % 4) == 0;
    id<MTLComputePipelineState> pso_norm =
        mlx_pipeline(dev, v4 ? @"rsl_mlx_rmsnorm_v4_f32_kernel" : @"rsl_mlx_rmsnorm_f32_kernel");
    id<MTLComputePipelineState> pso_add4 =
        v4 ? mlx_pipeline(dev, @"rsl_mlx_add_rmsnorm_v4_f32_kernel") : nil;
    if (pso_norm == nil || (v4 && pso_add4 == nil)) return false;
    const size_t off_w = 0, off_n = mlx_head_off_n(d_model), off_l = mlx_head_off_l(d_model);
    const int dm = d_model;
    const float e = eps;
    NSUInteger tpg = 32;
    if (v4) {
        NSUInteger t = ((NSUInteger)(d_model / 4) + 31) / 32 * 32;
        NSUInteger cap = pso_norm.maxTotalThreadsPerThreadgroup / 32 * 32;
        if (pso_add4.maxTotalThreadsPerThreadgroup / 32 * 32 < cap) {
            cap = pso_add4.maxTotalThreadsPerThreadgroup / 32 * 32;
        }
        if (cap > 1024) cap = 1024;
        tpg = t < 32 ? 32 : t > cap ? cap : t;
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    if (v4 && s->chain_pend != nil) {
        // The last layer's pending FFN output added by the norm's own launch.
        [enc setComputePipelineState:pso_add4];
        [enc setBuffer:s->chain_hid offset:0 atIndex:0];
        [enc setBuffer:s->chain_pend offset:s->chain_pend_off atIndex:1];
        [enc setBuffer:hb offset:off_w atIndex:2];
        [enc setBuffer:hb offset:off_n atIndex:3];
        [enc setBytes:&dm length:sizeof(int) atIndex:4];
        [enc setBytes:&e length:sizeof(float) atIndex:5];
        s->chain_pend = nil;
    } else {
        if (s->chain_pend != nil) {
            mlx_apply_pending_add(s, enc);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc setComputePipelineState:pso_norm];
        [enc setBuffer:s->chain_hid offset:0 atIndex:0];
        [enc setBuffer:hb offset:off_w atIndex:1];
        [enc setBuffer:hb offset:off_n atIndex:2];
        [enc setBytes:&dm length:sizeof(int) atIndex:3];
        [enc setBytes:&e length:sizeof(float) atIndex:4];
    }
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return mlx_enc_mm(enc, dev, code, bw, ow, hb, off_n, hb, off_l, vocab, d_model, 1);
}
// A head buffer of `d_model` / `vocab`, grown as needed (nil on allocation failure).
static id<MTLBuffer> mlx_head_buf(id<MTLDevice> dev, id<MTLBuffer> __strong *slot, int d_model,
                                  int vocab) {
    const size_t need = mlx_head_off_l(d_model) + (size_t)vocab * sizeof(float);
    if (*slot == nil || (*slot).length < need) {
        *slot = [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    }
    return *slot;
}
#endif

// Finish the token's decode chain WITH the model's output RMSNorm and LM head encoded into
// its last command buffer: the head's GPU time starts as the last layer ends, with no
// buffer of its own, no host norm and no second commit + wait. `norm_w` [d_model] the
// output norm, `head_w` the head (block format `code`, [vocab][d_model], a registered
// device pointer) — through mlx_enc_mm, so the fast decode matvec where its verdict is on.
// 1 = drained, `hidden` and `logits` written; 0 = not taken, nothing done (no chain open,
// the head does not resolve, a pipeline missing — drain as usual; also the off-Apple
// stub's answer); 2 = drained, `hidden` written, no logits (the caller computes the head);
// -1 = the chained layers failed.
extern "C" int rsl_mlx_decode_chain_head(rsl_mlx_stream *s, float *hidden, int d_model,
                                         const float *norm_w, float eps, int code,
                                         const void *head_w, int vocab, float *logits) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || hidden == nullptr || norm_w == nullptr || head_w == nullptr
        || logits == nullptr || d_model <= 0 || vocab <= 0) {
        return 0;
    }
    const bool open = s->chain_cb != nil || (s->chain_sent != nil && s->chain_sent.count > 0)
                      || s->chain_pend != nil;
    if (!open || s->chain_failed || s->chain_hid == nil
        || s->chain_hid.length < (NSUInteger)d_model * sizeof(float)) {
        return 0;
    }
    id<MTLDevice> dev = s->device;
    if (!mlx_head_ok(dev, code, d_model)) return 0;
    size_t ow = 0;
    id<MTLBuffer> bw = mlx_resolve(head_w, &ow);
    if (bw == nil) return 0;
    id<MTLBuffer> hb = mlx_head_buf(dev, &s->head_buf, d_model, vocab);
    if (hb == nil) return 0;
    std::memcpy([hb contents], norm_w, (size_t)d_model * sizeof(float));
    bool (^tail)(id<MTLComputeCommandEncoder>) = ^bool(id<MTLComputeCommandEncoder> enc) {
        return mlx_enc_norm_head(s, enc, dev, hb, d_model, eps, code, bw, ow, vocab);
    };
    bool head_ok = false;
    const int ok = mlx_chain_finish(s, hidden, d_model, tail, &head_ok);
    if (!ok) return -1;
    if (!head_ok) return 2;
    std::memcpy(logits, (const char *)[hb contents] + mlx_head_off_l(d_model),
                (size_t)vocab * sizeof(float));
    return 1;
#else
    (void)s; (void)hidden; (void)d_model; (void)norm_w; (void)eps; (void)code; (void)head_w;
    (void)vocab; (void)logits;
    return 0;
#endif
}

// ===== The PIPELINED decode =====
// A decode step whose sampled token stays on the GPU (the engine's PipelinedDecode, through
// accel::pipe_*): its chain OPENS with the embedding row of a token in a `pipe_tok` slot —
// the previous step's device argmax wrote it, or the host — and CLOSES with the output norm,
// the LM head and the device argmax into another slot, committed and not waited. The host
// encodes step t + 1 while step t runs and reads token t after: the GPU no longer idles
// through each token's drain, sampling, embedding and first-layer encode.
#if RSL_MLX_HAVE_METAL
static constexpr int kPipeBank = 256;  // slab index offset of an odd step's blocks
static constexpr int kPipeAmPer = 2048;  // logits an argmax pass-1 threadgroup scans
static constexpr int kPipeAmMaxPart = 256;
static bool mlx_pipe_bufs(rsl_mlx_stream *s) {
    if (s->pipe_tok == nil) {
        s->pipe_tok = [s->device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    }
    if (s->pipe_part == nil) {
        s->pipe_part = [s->device newBufferWithLength:(NSUInteger)kPipeAmMaxPart * 8
                                              options:MTLResourceStorageModeShared];
    }
    return s->pipe_tok != nil && s->pipe_part != nil;
}
static id<MTLComputeCommandEncoder> mlx_chain_new_enc(id<MTLCommandBuffer> cb) {
    // The decode block's encoder type (RUSTLLAMA_MLX_CONCURRENT=0: serial).
    static const bool serial = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_CONCURRENT");
        return e && *e == '0';
    }();
    if (cb == nil) return nil;
    return serial ? [cb computeCommandEncoder]
                  : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}
// The device argmax of `n` logits (`scale` x each) in `x` at `xoff` into `tok` at `toff`:
// pass 1 a threadgroup per kPipeAmPer logits, pass 2 one threadgroup over their partials.
static bool mlx_enc_argmax(rsl_mlx_stream *s, id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> x, size_t xoff, int n, float scale, id<MTLBuffer> tok,
                           size_t toff) {
    id<MTLComputePipelineState> p1 = mlxf_pipeline(s->device, @"rsl_mlxf_argmax_part");
    id<MTLComputePipelineState> p2 = mlxf_pipeline(s->device, @"rsl_mlxf_argmax_final");
    if (p1 == nil || p2 == nil || p1.maxTotalThreadsPerThreadgroup < 256
        || p2.maxTotalThreadsPerThreadgroup < 256 || !mlx_pipe_bufs(s)) {
        return false;
    }
    int per = kPipeAmPer;
    int parts = (n + per - 1) / per;
    if (parts > kPipeAmMaxPart) {
        per = (n + kPipeAmMaxPart - 1) / kPipeAmMaxPart;
        parts = (n + per - 1) / per;
    }
    const float sc = scale;
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:p1];
    [enc setBuffer:x offset:xoff atIndex:0];
    [enc setBuffer:s->pipe_part offset:0 atIndex:1];
    [enc setBytes:&n length:sizeof(int) atIndex:2];
    [enc setBytes:&per length:sizeof(int) atIndex:3];
    [enc setBytes:&sc length:sizeof(float) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)parts, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:p2];
    [enc setBuffer:s->pipe_part offset:0 atIndex:0];
    [enc setBuffer:tok offset:toff atIndex:1];
    [enc setBytes:&parts length:sizeof(int) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}
static constexpr int kPipeTopKMax = 64;  // the sampled pick's largest top-k (RSL_TK_MAX)
// Whether the sampled pick's pipelines built on `dev`.
static bool mlx_sample_ok(id<MTLDevice> dev) {
    id<MTLComputePipelineState> p1 = mlxf_pipeline(dev, @"rsl_mlxf_topk_part");
    id<MTLComputePipelineState> p2 = mlxf_pipeline(dev, @"rsl_mlxf_sample_final");
    id<MTLComputePipelineState> p0 = mlxf_pipeline(dev, @"rsl_mlxf_penalize");
    return p1 != nil && p2 != nil && p0 != nil && p1.maxTotalThreadsPerThreadgroup >= 256
           && p2.maxTotalThreadsPerThreadgroup >= 256 && p0.maxTotalThreadsPerThreadgroup >= 64;
}
// The Metal twin of the penalize kernel's arguments (RslPenArgs).
struct mlx_pen_args {
    float scale, repeat, freq, pres;
    int n, in_slot, vocab, pad;
    uint32_t win[64];
};
// Whether draw `a` penalizes anything.
static bool mlx_sample_pen(const rsl_mlx_pipe_sample_args *a) {
    return (a->repeat != 1.0f || a->freq != 0.0f || a->pres != 0.0f)
           && (a->pen_n > 0 || a->in_slot >= 0);
}
// The device draw of a token from `n` logits (`scale` x each) in `x` at `xoff` into `tok` at
// `toff`, as the engine's sampler would from `a->u`: the penalties first (rsl_mlxf_penalize,
// the overwritten raw logits into `save` at `soff`), pass 1 a top-K list per kPipeAmPer
// logits, pass 2 one threadgroup merging them and drawing (K = a->top_k, 1..=64).
// Whether `a` is a draw mlx_enc_sample takes, its pipelines built and its buffers allocated.
static bool mlx_sample_ready(rsl_mlx_stream *s, const rsl_mlx_pipe_sample_args *a) {
    if (a == nullptr || a->top_k < 1 || a->top_k > kPipeTopKMax || !(a->inv_temp > 0.0f)
        || !(a->u >= 0.0f && a->u < 1.0f) || a->pen_n < 0 || a->pen_n > 64 || a->in_slot < -1
        || a->in_slot > 3 || a->pen_n + (a->in_slot >= 0 ? 1 : 0) > 64
        || !mlx_sample_ok(s->device) || !mlx_pipe_bufs(s)) {
        return false;
    }
    if (s->pipe_kpart == nil) {
        s->pipe_kpart = [s->device newBufferWithLength:(NSUInteger)kPipeAmMaxPart * kPipeTopKMax * 8
                                               options:MTLResourceStorageModePrivate];
    }
    if (s->pipe_pen_save == nil) {
        s->pipe_pen_save = [s->device newBufferWithLength:2 * 64 * 8
                                                  options:MTLResourceStorageModeShared];
    }
    return s->pipe_kpart != nil && s->pipe_pen_save != nil;
}
static bool mlx_enc_sample(rsl_mlx_stream *s, id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> x, size_t xoff, int n, float scale,
                           const rsl_mlx_pipe_sample_args *a, id<MTLBuffer> tok, size_t toff,
                           id<MTLBuffer> save, size_t soff) {
    if (!mlx_sample_ready(s, a)) return false;
    int per = kPipeAmPer;
    int parts = (n + per - 1) / per;
    if (parts > kPipeAmMaxPart) {
        per = (n + kPipeAmMaxPart - 1) / kPipeAmMaxPart;
        parts = (n + per - 1) / per;
    }
    const float sc = scale;
    const int K = a->top_k;
    if (mlx_sample_pen(a)) {
        mlx_pen_args pa;
        pa.scale = scale;
        pa.repeat = a->repeat;
        pa.freq = a->freq;
        pa.pres = a->pres;
        pa.n = a->pen_n;
        pa.in_slot = a->in_slot;
        pa.vocab = n;
        pa.pad = 0;
        std::memcpy(pa.win, a->win, sizeof(pa.win));
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:mlxf_pipeline(s->device, @"rsl_mlxf_penalize")];
        [enc setBuffer:x offset:xoff atIndex:0];
        [enc setBuffer:save offset:soff atIndex:1];
        [enc setBuffer:s->pipe_tok offset:0 atIndex:2];
        [enc setBytes:&pa length:sizeof(pa) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:mlxf_pipeline(s->device, @"rsl_mlxf_topk_part")];
    [enc setBuffer:x offset:xoff atIndex:0];
    [enc setBuffer:s->pipe_kpart offset:0 atIndex:1];
    [enc setBytes:&n length:sizeof(int) atIndex:2];
    [enc setBytes:&per length:sizeof(int) atIndex:3];
    [enc setBytes:&sc length:sizeof(float) atIndex:4];
    [enc setBytes:&K length:sizeof(int) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)parts, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:mlxf_pipeline(s->device, @"rsl_mlxf_sample_final")];
    [enc setBuffer:s->pipe_kpart offset:0 atIndex:0];
    [enc setBuffer:tok offset:toff atIndex:1];
    [enc setBytes:&parts length:sizeof(int) atIndex:2];
    [enc setBytes:&K length:sizeof(int) atIndex:3];
    [enc setBytes:a length:sizeof(rsl_mlx_pipe_sample_args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}
#endif

// Open a decode chain with the input row of a step: `pipe_tok[slot]` (written first from the
// host where `tok >= 0`) looked up in the embedding `table` (block format `code`,
// [vocab][d_model], a registered device pointer), times `scale`, into the chain buffer — the
// first decode block then continues the chain (`chain_in`). `bank`: the step's slab bank
// (set even where the call declines). 1 = opened; 0 = not (the format has no gather, a chain
// is already open, ...: the caller looks the row up on the host).
extern "C" int rsl_mlx_pipe_embed(rsl_mlx_stream *s, int code, const void *table, int vocab,
                                  int d_model, float scale, int slot, int tok, int bank) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr) return 0;
    s->slab_base = bank ? kPipeBank : 0;
    if (table == nullptr || vocab <= 0 || d_model <= 0 || (d_model % 16) != 0 || slot < 0
        || slot > 3) {
        return 0;
    }
    if (s->chain_cb != nil || (s->chain_sent != nil && s->chain_sent.count > 0)
        || s->chain_pend != nil) {
        return 0;
    }
    const int fmt = mlxf_fmt_of(code);
    int align = 0;
    if (fmt < 0 || mlx_block_matvec_kernel(code, &align) == nil || align <= 0
        || (d_model % align) != 0) {
        return 0;
    }
    @autoreleasepool {
        id<MTLDevice> dev = s->device;
        NSString *name = [mlxf_name(fmt, false) stringByReplacingOccurrencesOfString:@"_mv_"
                                                                          withString:@"_gather_"];
        id<MTLComputePipelineState> pso = mlxf_pipeline(dev, name);
        if (pso == nil || pso.maxTotalThreadsPerThreadgroup < 64 || !mlx_pipe_bufs(s)) return 0;
        size_t ow = 0;
        id<MTLBuffer> bw = mlx_resolve(table, &ow);
        if (bw == nil || (ow % 4) != 0) return 0;
        if (s->chain_hid == nil || s->chain_hid.length < (NSUInteger)d_model * sizeof(float)) {
            s->chain_hid = [dev newBufferWithLength:(NSUInteger)d_model * sizeof(float)
                                            options:MTLResourceStorageModeShared];
            if (s->chain_hid == nil) return 0;
        }
        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = mlx_chain_new_enc(cb);
        if (enc == nil) return 0;
        if (tok >= 0) ((uint32_t *)[s->pipe_tok contents])[slot] = (uint32_t)tok;
        const int K = d_model, M = vocab;
        const float sc = scale;
        [enc setComputePipelineState:pso];
        [enc setBuffer:bw offset:ow atIndex:0];
        [enc setBuffer:s->pipe_tok offset:(NSUInteger)slot * 4 atIndex:1];
        [enc setBuffer:s->chain_hid offset:0 atIndex:2];
        [enc setBytes:&K length:sizeof(int) atIndex:3];
        [enc setBytes:&M length:sizeof(int) atIndex:4];
        [enc setBytes:&sc length:sizeof(float) atIndex:5];
        const NSUInteger nt = (NSUInteger)(d_model / 16);
        [enc dispatchThreadgroups:MTLSizeMake((nt + 63) / 64, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        s->chain_cb = cb;
        s->chain_enc = enc;
        s->chain_n = 0;
        s->chain_t0 = mlx_prof_on() ? mlx_now_s() : 0.0;
        return 1;
    }
#else
    (void)s; (void)code; (void)table; (void)vocab; (void)d_model; (void)scale; (void)slot;
    (void)tok; (void)bank;
    return 0;
#endif
}

// Close the open decode chain with the output norm, the LM head and the device pick from its
// logits (`logit_scale` x each, as the host's finalize: the argmax, or the draw `samp` asks
// for) into `pipe_tok[out_slot]`; commit every buffer and DO NOT wait: they are step
// `handle`'s (rsl_mlx_pipe_wait). The logits stay in head buffer `handle & 1`
// (rsl_mlx_pipe_logits). 1 = submitted; 0 = not taken, nothing done (drain and compute the
// head as usual); 2 = the chain completed, its residual in `hidden` (d_model floats), no head;
// -1 = the chained layers failed.
extern "C" int rsl_mlx_pipe_head(rsl_mlx_stream *s, float *hidden, const float *norm_w,
                                 float eps, int code, const void *head_w, int vocab,
                                 int d_model, float logit_scale, int out_slot, int handle,
                                 const rsl_mlx_pipe_sample_args *samp) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || hidden == nullptr || norm_w == nullptr || head_w == nullptr
        || d_model <= 0 || vocab <= 0 || out_slot < 0 || out_slot > 3 || handle < 0) {
        return 0;
    }
    const bool open = s->chain_cb != nil || (s->chain_sent != nil && s->chain_sent.count > 0)
                      || s->chain_pend != nil;
    if (!open || s->chain_failed || s->chain_hid == nil
        || s->chain_hid.length < (NSUInteger)d_model * sizeof(float)
        || s->pipe_steps[handle & 3] != nil) {
        return 0;
    }
    @autoreleasepool {
        id<MTLDevice> dev = s->device;
        if (!mlx_head_ok(dev, code, d_model) || !mlx_pipe_bufs(s)
            || (samp != nullptr ? !mlx_sample_ready(s, samp)
                                : (mlxf_pipeline(dev, @"rsl_mlxf_argmax_part") == nil
                                   || mlxf_pipeline(dev, @"rsl_mlxf_argmax_final") == nil))) {
            return 0;
        }
        size_t ow = 0;
        id<MTLBuffer> bw = mlx_resolve(head_w, &ow);
        if (bw == nil) return 0;
        id<MTLBuffer> hb = mlx_head_buf(dev, &s->pipe_head[handle & 1], d_model, vocab);
        if (hb == nil) return 0;
        id<MTLCommandBuffer> cb = s->chain_cb;
        id<MTLComputeCommandEncoder> enc = s->chain_enc;
        if (cb == nil) {
            // The chain's last commit closed its buffer: the head gets one of its own.
            cb = [s->queue commandBuffer];
            enc = mlx_chain_new_enc(cb);
            if (enc == nil) return 0;
        }
        std::memcpy([hb contents], norm_w, (size_t)d_model * sizeof(float));
        const bool enc_ok =
            mlx_enc_norm_head(s, enc, dev, hb, d_model, eps, code, bw, ow, vocab)
            && (samp != nullptr
                    ? mlx_enc_sample(s, enc, hb, mlx_head_off_l(d_model), vocab, logit_scale,
                                     samp, s->pipe_tok, (size_t)out_slot * 4,
                                     s->pipe_pen_save, (size_t)(handle & 1) * 512)
                    : mlx_enc_argmax(s, enc, hb, mlx_head_off_l(d_model), vocab, logit_scale,
                                     s->pipe_tok, (size_t)out_slot * 4));
        [enc endEncoding];
        [cb commit];
        NSMutableArray *steps = [NSMutableArray array];
        if (s->chain_sent != nil) {
            [steps addObjectsFromArray:s->chain_sent];
            [s->chain_sent removeAllObjects];
        }
        [steps addObject:cb];
        s->chain_cb = nil;
        s->chain_enc = nil;
        s->chain_pend = nil;
        s->chain_n = 0;
        if (!enc_ok) {
            // (Not reached: both were checked above.) Complete the chain as a drain does: the
            // residual into `hidden`, no head.
            bool ok = true;
            for (id<MTLCommandBuffer> c in steps) {
                [c waitUntilCompleted];
                if (c.status == MTLCommandBufferStatusError) ok = false;
            }
            if (!ok) {
                g_rsl_mlx_errors++;
                return -1;
            }
            std::memcpy(hidden, [s->chain_hid contents], (size_t)d_model * sizeof(float));
            return 2;
        }
        s->pipe_steps[handle & 3] = steps;
        s->pipe_pen[handle & 1] = samp != nullptr && mlx_sample_pen(samp);
        return 1;
    }
#else
    (void)s; (void)hidden; (void)norm_w; (void)eps; (void)code; (void)head_w; (void)vocab;
    (void)d_model; (void)logit_scale; (void)out_slot; (void)handle; (void)samp;
    return 0;
#endif
}

// Wait for step `handle` (every command buffer rsl_mlx_pipe_head committed for it) and read
// `pipe_tok[slot]` into `*tok` (slot < 0: just wait). 1 = done; 0 = the GPU reported an error.
extern "C" int rsl_mlx_pipe_wait(rsl_mlx_stream *s, int handle, int slot, unsigned *tok) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || handle < 0) return 0;
    NSMutableArray *steps = s->pipe_steps[handle & 3];
    s->pipe_steps[handle & 3] = nil;
    bool ok = true;
    for (id<MTLCommandBuffer> c in steps) {
        [c waitUntilCompleted];
        if (c.status == MTLCommandBufferStatusError) ok = false;
    }
    if (!ok) {
        g_rsl_mlx_errors++;
        return 0;
    }
    if (slot >= 0 && slot <= 3 && tok != nullptr && s->pipe_tok != nil) {
        *tok = ((const uint32_t *)[s->pipe_tok contents])[slot];
    }
    return 1;
#else
    (void)s; (void)handle; (void)slot; (void)tok;
    return 0;
#endif
}

// The logits a waited step `handle` left (`vocab` floats of a `d_model` model): 1 = copied.
extern "C" int rsl_mlx_pipe_logits(rsl_mlx_stream *s, int handle, int d_model, int vocab,
                                   float *out) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || handle < 0 || out == nullptr || d_model <= 0 || vocab <= 0
        || s->pipe_steps[handle & 3] != nil) {
        return 0;
    }
    id<MTLBuffer> hb = s->pipe_head[handle & 1];
    const size_t off = mlx_head_off_l(d_model);
    if (hb == nil || hb.length < off + (size_t)vocab * sizeof(float)) return 0;
    std::memcpy(out, (const char *)[hb contents] + off, (size_t)vocab * sizeof(float));
    if (s->pipe_pen[handle & 1] && s->pipe_pen_save != nil) {
        // The penalized pick overwrote these logits: put the head's back.
        const uint32_t *sv = (const uint32_t *)[s->pipe_pen_save contents] + (handle & 1) * 128;
        for (int i = 0; i < 64; ++i) {
            const uint32_t id = sv[2 * i];
            if (id < (uint32_t)vocab) std::memcpy(&out[id], &sv[2 * i + 1], sizeof(float));
        }
    }
    return 1;
#else
    (void)s; (void)handle; (void)d_model; (void)vocab; (void)out;
    return 0;
#endif
}

// The device argmax alone, over HOST logits (the parity probe): 1 = `*out` written.
extern "C" int rsl_mlx_pipe_argmax(rsl_mlx_stream *s, const float *x, int n, float scale,
                                   unsigned *out) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || x == nullptr || n <= 0 || out == nullptr) return 0;
    @autoreleasepool {
        id<MTLBuffer> bx = [s->device newBufferWithBytes:x
                                                  length:(NSUInteger)n * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bt = [s->device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = mlx_chain_new_enc(cb);
        if (bx == nil || bt == nil || enc == nil) return 0;
        if (!mlx_enc_argmax(s, enc, bx, 0, n, scale, bt, 0)) {
            [enc endEncoding];
            return 0;
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) return 0;
        *out = ((const uint32_t *)[bt contents])[0];
        return 1;
    }
#else
    (void)s; (void)x; (void)n; (void)scale; (void)out;
    return 0;
#endif
}

// The device draw alone, over HOST logits (the parity probe): 1 = `*out` written.
extern "C" int rsl_mlx_pipe_sample(rsl_mlx_stream *s, const float *x, int n, float scale,
                                   const rsl_mlx_pipe_sample_args *samp, unsigned *out) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || x == nullptr || n <= 0 || out == nullptr || samp == nullptr) return 0;
    @autoreleasepool {
        id<MTLBuffer> bx = [s->device newBufferWithBytes:x
                                                  length:(NSUInteger)n * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bt = [s->device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [s->device newBufferWithLength:512 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = mlx_chain_new_enc(cb);
        if (bx == nil || bt == nil || bs == nil || enc == nil) return 0;
        if (!mlx_enc_sample(s, enc, bx, 0, n, scale, samp, bt, 0, bs, 0)) {
            [enc endEncoding];
            return 0;
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) return 0;
        *out = ((const uint32_t *)[bt contents])[0];
        return 1;
    }
#else
    (void)s; (void)x; (void)n; (void)scale; (void)samp; (void)out;
    return 0;
#endif
}

// The next decode block may chain with its attention alone: a device-routed MoE FFN
// (rsl_mlx_moe_ffn_routed_f32) encodes after it. One block only.
extern "C" void rsl_mlx_decode_block_next_moe(rsl_mlx_stream *s) {
#if RSL_MLX_HAVE_METAL
    if (s != nullptr) s->chain_moe_next = 1;
#else
    (void)s;
#endif
}

// The FFN input (`n` floats) an attention-only chained block left — for the host FFN when
// the routed FFN after it could not be encoded. Call after the drain (the GPU wrote it).
// 1 = copied, 0 = none.
extern "C" int rsl_mlx_decode_block_fetch_ffn_in(rsl_mlx_stream *s, float *out, int n) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || out == nullptr || n <= 0 || s->moe_in_buf == nil
        || s->moe_in_off + (size_t)n * sizeof(float) > s->moe_in_buf.length) {
        return 0;
    }
    std::memcpy(out, (const char *)[s->moe_in_buf contents] + s->moe_in_off,
                (size_t)n * sizeof(float));
    return 1;
#else
    (void)s; (void)out; (void)n;
    return 0;
#endif
}

#if RSL_MLX_HAVE_METAL
static id<MTLBuffer> mlx_moe_slab(rsl_mlx_stream *s, int i, NSUInteger bytes) {
    if (s->moe_slabs == nil) s->moe_slabs = [NSMutableArray array];
    while ((int)s->moe_slabs.count <= i) [s->moe_slabs addObject:[NSNull null]];
    id cur = s->moe_slabs[(NSUInteger)i];
    if (cur == (id)[NSNull null] || [(id<MTLBuffer>)cur length] < bytes) {
        id<MTLBuffer> b = [s->device newBufferWithLength:bytes
                                                 options:MTLResourceStorageModeShared];
        if (b == nil) return nil;
        s->moe_slabs[(NSUInteger)i] = b;
        return b;
    }
    return (id<MTLBuffer>)cur;
}
// The expert-indexed fast decode matvec of block format `code` (rsl_mlx_fast.metal's
// NAME_id), nil where the format has none or it did not build.
static id<MTLComputePipelineState> mlxf_id_pso(id<MTLDevice> dev, int code) {
    const int fmt = mlxf_fmt_of(code);
    if (fmt < 0) return nil;
    NSString *n = [mlxf_name(fmt, false) stringByAppendingString:@"_id"];
    id<MTLComputePipelineState> p = mlxf_pipeline(dev, n);
    return (p != nil && p.maxTotalThreadsPerThreadgroup >= 64) ? p : nil;
}
struct RslMvIdHost {
    uint64_t w_stride;
    int32_t x_stride;
    int32_t o_stride;
};
struct RslMoeRouteHost {
    int d, n_exp, top_k, sigmoid, norm_topk, has_bias, router_f16, has_sh, sh_f16;
    float scale;
    int lg_split;
};
// A routed MoE call's router / shared-gate kind (`router_f16` / `shgate_f16` arguments):
// 0 = f32 rows, 1 = f16 rows (the route kernels' own loads), 2 + c = block format c, run
// through that format's matvec / GEMM (mlx_enc_mm: f32 activations) — an MLX directory's
// router is MA-quantized. -1 = rows (0 / 1) or not a block format.
static int mlx_route_block_code(int kind) { return kind >= 2 ? kind - 2 : -1; }
#endif

// A MoE layer's decode FFN with the ROUTER ON THE DEVICE, encoded into the decode chain an
// attention-only block left open (rsl_mlx_decode_block_next_moe, then the block with
// chain_out): one threadgroup computes the router logits from that block's FFN input, the
// scores (softmax / sigmoid), the top_k by score + `sel_bias` (ties to the lower index) and
// their weights (renormalized where `norm_topk`, times `w_scale`) — the CPU router's
// semantics; then every picked expert's gate and up as ONE expert-indexed dispatch each
// (stacked expert tensors: expert e at `wg + e * stride_gu`), one SiLU · up over their rows,
// their downs as one dispatch, and the combine adding sum_j w_j · down_j into the chain's
// residual — the shared expert (its own width `sh_d_ff`, weight sigmoid(w_shgate · x) where
// given, else 1) beside them. No host sync: the next layer's block continues the chain.
// The host-routed rsl_mlx_moe_ffn_f32 waited for the attention and routed on the host.
// Router rows f32 or f16 (`router_f16` 0 / 1), or a block format (2 + its code: the router's
// and the shared gate's logits through their formats' matvecs, then the wide router's pick
// kernel over them — mlx_route_block_code); `shgate_f16` likewise. `sel_bias` / the shared
// gate host vectors staged each call. `dry_run` = 1: check every format, shape, pointer and
// pipeline without the chain (the caller asks before letting the block chain); 1 = ok /
// encoded, 0 = declined with nothing encoded.
extern "C" int rsl_mlx_moe_ffn_routed_f32(
    rsl_mlx_stream *s, int d_model, int n_exp, int top_k, const void *w_router,
    int router_f16, const float *sel_bias, int gating_sigmoid, int norm_topk, float w_scale,
    int d_ff, const void *wg, const void *wu, int kgu, unsigned long long stride_gu,
    const void *wd, int kd, unsigned long long stride_d, int sh_d_ff, const void *wg_s,
    const void *wu_s, int kgu_s, const void *wd_s, int kd_s, const void *w_shgate,
    int shgate_f16, int act, int dry_run) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || d_model <= 0 || (d_model % 4) != 0 || n_exp <= 0 || n_exp > 512
        || top_k <= 0 || top_k > 16 || top_k > n_exp || d_ff <= 0 || w_router == nullptr
        || wg == nullptr || wu == nullptr || wd == nullptr || stride_gu == 0 || stride_d == 0) {
        return 0;
    }
    const bool shared = sh_d_ff > 0;
    if (shared && (wg_s == nullptr || wu_s == nullptr || wd_s == nullptr)) return 0;
    if (!dry_run && (s->chain_cb == nil || s->chain_enc == nil || s->moe_in_buf == nil
                     || s->chain_hid == nil || (s->moe_in_off % 16) != 0)) {
        return 0;
    }
    id<MTLDevice> dev = s->device;
    // The routed experts: the expert-indexed fast matvecs (every expert at one stride).
    const int fgu = mlxf_fmt_of(kgu), fd = mlxf_fmt_of(kd);
    if (fgu < 0 || fd < 0 || (d_ff % 4) != 0 || (d_model % mlxf_k_align(fgu)) != 0
        || (d_ff % mlxf_k_align(fd)) != 0)
        return 0;
    id<MTLComputePipelineState> pg = mlxf_id_pso(dev, kgu);
    id<MTLComputePipelineState> pd = mlxf_id_pso(dev, kd);
    // The shared expert: the plain matvecs (mlx_enc_mm cannot fail past this check).
    auto takes = [&](int code, int K) {
        int align = 0;
        NSString *n = mlx_block_matvec_kernel(code, &align);
        return n != nil && align > 0 && (K % align) == 0 && mlx_pipeline(dev, n) != nil;
    };
    if (shared && (!takes(kgu_s, d_model) || !takes(kd_s, sh_d_ff))) return 0;
    id<MTLComputePipelineState> pso_route = mlx_pipeline(dev, @"rsl_mlx_moe_route_kernel");
    id<MTLComputePipelineState> pso_act = mlx_pipeline(
        dev, (act & 1) ? @"rsl_mlx_gelu_mul_f32_kernel" : @"rsl_mlx_silu_mul_f32_kernel");
    id<MTLComputePipelineState> pso_comb = mlx_pipeline(dev, @"rsl_mlx_moe_combine_f32_kernel");
    if (pg == nil || pd == nil || pso_route == nil || pso_act == nil || pso_comb == nil
        || pso_route.maxTotalThreadsPerThreadgroup < 256) {
        return 0;
    }
    // The router's logits over many threadgroups, then the picks (the prefill router's pick
    // kernel at one token): RUSTLLAMA_MLX_MOE_ROUTE_WIDE=0 = the one-threadgroup kernel.
    static const bool route_wide = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_MOE_ROUTE_WIDE");
        return !(e && *e == '0');
    }();
    id<MTLComputePipelineState> pso_rwl =
        route_wide ? mlx_pipeline(dev, @"rsl_mlx_moe_route_wide_logits_kernel") : nil;
    id<MTLComputePipelineState> pso_rpk =
        route_wide ? mlx_pipeline(dev, @"rsl_mlx_moe_route_pick_rows_kernel") : nil;
    const bool wide = pso_rwl != nil && pso_rpk != nil && pso_rwl.maxTotalThreadsPerThreadgroup >= 128;
    // A block-format router / shared gate: through its matvec into the split logits layout,
    // then the wide router's pick kernel (the one-threadgroup kernel reads rows only).
    const int rcode = mlx_route_block_code(router_f16);
    const int scode = w_shgate != nullptr ? mlx_route_block_code(shgate_f16) : -1;
    const bool blk_route = rcode >= 0 || scode >= 0;
    if (blk_route && (!wide || (rcode >= 0 && !takes(rcode, d_model))
                      || (scode >= 0 && !takes(scode, d_model)))) {
        return 0;
    }
    size_t ogu = 0, ou = 0, od = 0, orr = 0, osh = 0;
    id<MTLBuffer> bg = mlx_resolve(wg, &ogu);
    id<MTLBuffer> bu = mlx_resolve(wu, &ou);
    id<MTLBuffer> bd = mlx_resolve(wd, &od);
    id<MTLBuffer> br = mlx_resolve(w_router, &orr);
    id<MTLBuffer> bsh = w_shgate != nullptr ? mlx_resolve(w_shgate, &osh) : nil;
    if (bg == nil || bu == nil || bd == nil || br == nil || (w_shgate != nullptr && bsh == nil))
        return 0;
    // Every expert inside its buffer; offsets / strides the fast kernels' loads take.
    const uint64_t n_e = (uint64_t)n_exp;
    if (ogu + n_e * stride_gu > bg.length || ou + n_e * stride_gu > bu.length
        || od + n_e * stride_d > bd.length) {
        return 0;
    }
    const size_t wag = mlxf_w_align(fgu), wad = mlxf_w_align(fd);
    if ((ogu % wag) != 0 || (ou % wag) != 0 || (stride_gu % wag) != 0 || (od % wad) != 0
        || (stride_d % wad) != 0 || (orr % 4) != 0) {
        return 0;
    }
    size_t osgu = 0, osu = 0, osd = 0;
    id<MTLBuffer> bsg = nil, bsu = nil, bsd = nil;
    if (shared) {
        bsg = mlx_resolve(wg_s, &osgu);
        bsu = mlx_resolve(wu_s, &osu);
        bsd = mlx_resolve(wd_s, &osd);
        if (bsg == nil || bsu == nil || bsd == nil) return 0;
    }
    if (dry_run) return 1;
    @autoreleasepool {
        // Slab (floats): bias | ids | w | gate | up | act | downs — the routed experts' rows
        // first, the shared expert's after them (one act / combine launch covers all).
        auto r4 = [](size_t v) { return (v + 3) & ~(size_t)3; };
        const int n_tot = top_k + (shared ? 1 : 0);
        const size_t ff_all = (size_t)top_k * (size_t)d_ff + (shared ? (size_t)sh_d_ff : 0);
        const size_t off_b = 0;
        const size_t off_id = r4(off_b + (size_t)n_exp);
        const size_t off_w = r4(off_id + (size_t)n_tot);
        const size_t off_g = r4(off_w + (size_t)n_tot);
        const size_t off_u = r4(off_g + ff_all);
        const size_t off_a = r4(off_u + ff_all);
        const size_t off_d = r4(off_a + ff_all);
        const size_t off_l = r4(off_d + (size_t)n_tot * (size_t)d_model);  // wide router's logits
        const size_t elems = off_l + (size_t)n_exp + 1;
        id<MTLBuffer> slab =
            mlx_moe_slab(s, s->slab_base + s->chain_n, (NSUInteger)(elems * sizeof(float)));
        if (slab == nil) { g_rsl_mlx_errors++; return 0; }
        float *sb = (float *)[slab contents];
        if (sel_bias) std::memcpy(sb + off_b, sel_bias, (size_t)n_exp * sizeof(float));
        // A shared expert with no gate weighs 1 (the route kernel writes a gated one's).
        if (shared && w_shgate == nullptr) sb[off_w + (size_t)top_k] = 1.0f;
        id<MTLComputeCommandEncoder> enc = s->chain_enc;
        // (The attention-only block consumed any pending FFN add; apply one regardless.)
        if (s->chain_pend != nil && !mlx_apply_pending_add(s, enc)) return 0;
        static const bool serial_enc = [] {
            const char *e = std::getenv("RUSTLLAMA_MLX_CONCURRENT");
            return e && *e == '0';
        }();
        auto bar = [&]() {
            if (!serial_enc && !mlx_nobar()) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        auto B = [](size_t e) { return (size_t)(e * sizeof(float)); };
        id<MTLBuffer> xb = s->moe_in_buf;
        const size_t xo = s->moe_in_off;
        bar();  // the block's norm wrote the FFN input
        // route: ids / weights
        {
            RslMoeRouteHost rp = {d_model, n_exp, top_k, gating_sigmoid ? 1 : 0,
                                  norm_topk ? 1 : 0, sel_bias ? 1 : 0, router_f16 == 1 ? 1 : 0,
                                  w_shgate ? 1 : 0, shgate_f16 == 1 ? 1 : 0, w_scale, 0};
            if (blk_route) {
                // Split logits (one token: the router's n_exp, then the shared gate's): each
                // through its format's matvec, or the wide kernel over its rows alone.
                rp.lg_split = 1;
                auto rows_logits = [&](id<MTLBuffer> bw, size_t ow, int rows, int f16, size_t o) {
                    RslMoeRouteHost rq = rp;
                    rq.n_exp = rows;
                    rq.has_sh = 0;
                    rq.router_f16 = f16;
                    [enc setComputePipelineState:pso_rwl];
                    [enc setBuffer:xb offset:xo atIndex:0];
                    [enc setBuffer:bw offset:ow atIndex:1];
                    [enc setBuffer:bw offset:ow atIndex:2];
                    [enc setBuffer:slab offset:B(o) atIndex:3];
                    [enc setBytes:&rq length:sizeof(rq) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows + 3) / 4), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                };
                if (rcode >= 0)
                    mlx_enc_mm(enc, dev, rcode, br, orr, xb, xo, slab, B(off_l), n_exp, d_model, 1);
                else
                    rows_logits(br, orr, n_exp, rp.router_f16, off_l);
                if (bsh != nil) {
                    const size_t o_sh = off_l + (size_t)n_exp;
                    if (scode >= 0)
                        mlx_enc_mm(enc, dev, scode, bsh, osh, xb, xo, slab, B(o_sh), 1, d_model, 1);
                    else
                        rows_logits(bsh, osh, 1, rp.sh_f16, o_sh);
                }
                bar();
                const int nt = 1;
                [enc setComputePipelineState:pso_rpk];
                [enc setBuffer:slab offset:B(off_l) atIndex:0];
                [enc setBuffer:slab offset:B(off_b) atIndex:1];
                [enc setBuffer:slab offset:B(off_id) atIndex:2];
                [enc setBuffer:slab offset:B(off_w) atIndex:3];
                [enc setBuffer:slab offset:B(off_w + (size_t)top_k) atIndex:4];
                [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc setBytes:&nt length:sizeof(int) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else if (wide) {
                // A simdgroup a router row (the shared expert's gate the last), then the picks.
                const int nr = n_exp + (w_shgate ? 1 : 0);
                [enc setComputePipelineState:pso_rwl];
                [enc setBuffer:xb offset:xo atIndex:0];
                [enc setBuffer:br offset:orr atIndex:1];
                [enc setBuffer:(bsh != nil ? bsh : br) offset:(bsh != nil ? osh : orr) atIndex:2];
                [enc setBuffer:slab offset:B(off_l) atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nr + 3) / 4), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                bar();
                const int nt = 1;
                [enc setComputePipelineState:pso_rpk];
                [enc setBuffer:slab offset:B(off_l) atIndex:0];
                [enc setBuffer:slab offset:B(off_b) atIndex:1];
                [enc setBuffer:slab offset:B(off_id) atIndex:2];
                [enc setBuffer:slab offset:B(off_w) atIndex:3];
                [enc setBuffer:slab offset:B(off_w + (size_t)top_k) atIndex:4];
                [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc setBytes:&nt length:sizeof(int) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_route];
                [enc setBuffer:xb offset:xo atIndex:0];
                [enc setBuffer:br offset:orr atIndex:1];
                [enc setBuffer:slab offset:B(off_b) atIndex:2];
                [enc setBuffer:(bsh != nil ? bsh : br) offset:(bsh != nil ? osh : orr) atIndex:3];
                [enc setBuffer:slab offset:B(off_id) atIndex:4];
                [enc setBuffer:slab offset:B(off_w) atIndex:5];
                [enc setBytes:&rp length:sizeof(rp) atIndex:6];
                const NSUInteger tpg =
                    std::min<NSUInteger>(1024, pso_route.maxTotalThreadsPerThreadgroup) & ~(NSUInteger)31;
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
            }
        }
        // The shared expert's gate / up need only x: alongside the router.
        if (shared) {
            mlx_enc_mm(enc, dev, kgu_s, bsg, osgu, xb, xo, slab,
                       B(off_g + (size_t)top_k * (size_t)d_ff), sh_d_ff, d_model, 1);
            mlx_enc_mm(enc, dev, kgu_s, bsu, osu, xb, xo, slab,
                       B(off_u + (size_t)top_k * (size_t)d_ff), sh_d_ff, d_model, 1);
        }
        bar();
        // gate_j / up_j = W_{ids[j]} x: one dispatch each, threadgroup row y = slot j
        auto enc_id = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> bw, size_t ow,
                          uint64_t stride, id<MTLBuffer> bx, size_t ox, int x_stride,
                          size_t oo, int o_stride, int M, int K) {
            const RslMvIdHost a = {stride, x_stride, o_stride};
            const int kk = K, mm = M;
            [enc setComputePipelineState:pso];
            [enc setBuffer:bw offset:ow atIndex:0];
            [enc setBuffer:bx offset:ox atIndex:1];
            [enc setBuffer:slab offset:oo atIndex:2];
            [enc setBytes:&kk length:sizeof(int) atIndex:3];
            [enc setBytes:&mm length:sizeof(int) atIndex:4];
            [enc setBuffer:slab offset:B(off_id) atIndex:5];
            [enc setBytes:&a length:sizeof(a) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((M + kMlxfMvRows - 1) / kMlxfMvRows),
                                                  (NSUInteger)top_k, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        };
        enc_id(pg, bg, ogu, stride_gu, xb, xo, 0, B(off_g), d_ff, d_ff, d_model);
        enc_id(pg, bu, ou, stride_gu, xb, xo, 0, B(off_u), d_ff, d_ff, d_model);
        bar();
        // act = silu(gate) · up (GeGLU: gelu_tanh) over every expert's rows
        {
            const int n = (int)ff_all;
            [enc setComputePipelineState:pso_act];
            [enc setBuffer:slab offset:B(off_g) atIndex:0];
            [enc setBuffer:slab offset:B(off_u) atIndex:1];
            [enc setBuffer:slab offset:B(off_a) atIndex:2];
            [enc setBytes:&n length:sizeof(int) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar();
        // down_j = Wd_{ids[j]} act_j ; the shared expert's down
        enc_id(pd, bd, od, stride_d, slab, B(off_a), d_ff, B(off_d), d_model, d_model, d_ff);
        if (shared) {
            mlx_enc_mm(enc, dev, kd_s, bsd, osd, slab, B(off_a + (size_t)top_k * (size_t)d_ff),
                       slab, B(off_d + (size_t)top_k * (size_t)d_model), d_model, sh_d_ff, 1);
        }
        bar();
        // hidden += sum_j w_j down_j (+ the shared expert's, at its weight)
        {
            const int dm = d_model;
            [enc setComputePipelineState:pso_comb];
            [enc setBuffer:s->chain_hid offset:0 atIndex:0];
            [enc setBuffer:slab offset:B(off_d) atIndex:1];
            [enc setBuffer:slab offset:B(off_w) atIndex:2];
            [enc setBytes:&dm length:sizeof(int) atIndex:3];
            [enc setBytes:&n_tot length:sizeof(int) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)dm + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        s->moe_in_buf = nil;
        return 1;
    }
#else
    (void)s; (void)d_model; (void)n_exp; (void)top_k; (void)w_router; (void)router_f16;
    (void)sel_bias; (void)gating_sigmoid; (void)norm_topk; (void)w_scale; (void)d_ff; (void)wg;
    (void)wu; (void)kgu; (void)stride_gu; (void)wd; (void)kd; (void)stride_d; (void)sh_d_ff;
    (void)wg_s; (void)wu_s; (void)kgu_s; (void)wd_s; (void)kd_s; (void)w_shgate;
    (void)shgate_f16; (void)act; (void)dry_run;
    return 0;
#endif
}

// A MoE layer's decode FFN, OPENING a decode chain (the SYCL twin is rsl_moe_ffn_usm): after
// an attention-only decode block returned the post-attention residual `hidden` and the FFN
// input `x` (HOST, d_model each; the host routed on x), every picked expert's gate and up
// (concurrent), one SiLU · up launch over all their rows, their downs, and one combine adding
// sum_e w_e · down_e into the residual — the shared expert, where given, one more expert of
// its own width (`sh_d_ff` > 0) and weight. The residual stays in the chain buffer and the
// command buffer open: the next layer's decode block continues it (chain_in),
// rsl_mlx_decode_block_drain completes it. Weights: DEVICE pointers (registry-resolvable),
// one block format code for the routed gates / ups, one for their downs, the shared expert's
// own. Returns 1 = encoded, 0 = declined with nothing encoded (a chain already open, a format
// / K the matvecs do not take, a buffer or pipeline missing).
extern "C" int rsl_mlx_moe_ffn_f32(rsl_mlx_stream *s, const float *x, const float *hidden,
                                   int d_model, int n_routed, int d_ff,
                                   const void *const *wg, const void *const *wu, int kgu,
                                   const void *const *wd, int kd, const float *w_routed,
                                   int sh_d_ff, const void *wg_s, const void *wu_s, int kgu_s,
                                   const void *wd_s, int kd_s, float w_shared, int act) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || x == nullptr || hidden == nullptr || d_model <= 0 || n_routed <= 0
        || n_routed > 64 || d_ff <= 0 || wg == nullptr || wu == nullptr || wd == nullptr
        || w_routed == nullptr) {
        return 0;
    }
    // Only a fresh chain: the attention-only block before this committed and waited for
    // everything (a chain still open holds a residual this call would not see).
    if (s->chain_cb != nil || s->chain_pend != nil
        || (s->chain_sent != nil && s->chain_sent.count > 0)) {
        return 0;
    }
    const bool shared = sh_d_ff > 0;
    if (shared && (wg_s == nullptr || wu_s == nullptr || wd_s == nullptr)) return 0;
    id<MTLDevice> dev = s->device;
    // Every format / K and base pipeline before anything is encoded (mlx_enc_mm then cannot
    // fail: the fast kernel where it applies, else this base pipeline).
    auto takes = [&](int code, int K) {
        int align = 0;
        NSString *n = mlx_block_matvec_kernel(code, &align);
        return n != nil && align > 0 && (K % align) == 0 && mlx_pipeline(dev, n) != nil;
    };
    if (!takes(kgu, d_model) || !takes(kd, d_ff)) return 0;
    if (shared && (!takes(kgu_s, d_model) || !takes(kd_s, sh_d_ff))) return 0;
    id<MTLComputePipelineState> pso_act = mlx_pipeline(
        dev, (act & 1) ? @"rsl_mlx_gelu_mul_f32_kernel" : @"rsl_mlx_silu_mul_f32_kernel");
    id<MTLComputePipelineState> pso_comb = mlx_pipeline(dev, @"rsl_mlx_moe_combine_f32_kernel");
    if (pso_act == nil || pso_comb == nil) return 0;  // error latched
    const int n_tot = n_routed + (shared ? 1 : 0);
    @autoreleasepool {
        // Unretained: the registry owns every weight buffer (they outlive this call).
        struct W { __unsafe_unretained id<MTLBuffer> b; size_t o; };
        std::vector<W> g((size_t)n_tot), u((size_t)n_tot), dn((size_t)n_tot);
        for (int e = 0; e < n_tot; ++e) {
            const bool sh = e == n_routed;
            g[e].b = mlx_resolve(sh ? wg_s : wg[e], &g[e].o);
            u[e].b = mlx_resolve(sh ? wu_s : wu[e], &u[e].o);
            dn[e].b = mlx_resolve(sh ? wd_s : wd[e], &dn[e].o);
            if (g[e].b == nil || u[e].b == nil || dn[e].b == nil) {
                g_rsl_mlx_errors++;
                return 0;
            }
        }
        // Slab (floats): x | w | gate | up | act | downs — gate / up / act hold every routed
        // expert's d_ff rows and then the shared expert's, so one launch covers them all.
        auto r4 = [](size_t v) { return (v + 3) & ~(size_t)3; };
        const size_t ff_all = (size_t)n_routed * (size_t)d_ff + (shared ? (size_t)sh_d_ff : 0);
        const size_t off_x = 0;
        const size_t off_w = r4(off_x + (size_t)d_model);
        const size_t off_g = r4(off_w + (size_t)n_tot);
        const size_t off_u = r4(off_g + ff_all);
        const size_t off_a = r4(off_u + ff_all);
        const size_t off_d = r4(off_a + ff_all);
        const size_t elems = off_d + (size_t)n_tot * (size_t)d_model;
        // A new chain: slab 0, whose last user (an unchained block) has completed.
        id<MTLBuffer> slab =
            mlx_block_slab(s, s->slab_base, (NSUInteger)(elems * sizeof(float)));
        if (slab == nil) { g_rsl_mlx_errors++; return 0; }
        if (s->chain_hid == nil || s->chain_hid.length < (NSUInteger)d_model * sizeof(float)) {
            s->chain_hid = [dev newBufferWithLength:(NSUInteger)d_model * sizeof(float)
                                            options:MTLResourceStorageModeShared];
            if (s->chain_hid == nil) { g_rsl_mlx_errors++; return 0; }
        }
        float *sb = (float *)[slab contents];
        std::memcpy(sb + off_x, x, (size_t)d_model * sizeof(float));
        std::memcpy(sb + off_w, w_routed, (size_t)n_routed * sizeof(float));
        if (shared) sb[off_w + n_routed] = w_shared;
        std::memcpy([s->chain_hid contents], hidden, (size_t)d_model * sizeof(float));

        static const bool serial_enc = [] {
            const char *e = std::getenv("RUSTLLAMA_MLX_CONCURRENT");
            return e && *e == '0';
        }();
        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb == nil ? nil
            : serial_enc ? [cb computeCommandEncoder]
                         : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (cb == nil || enc == nil) { g_rsl_mlx_errors++; return 0; }
        auto bar = [&]() {
            if (!serial_enc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        auto B = [](size_t e) { return (size_t)(e * sizeof(float)); };
        auto ff_of = [&](int e) { return e == n_routed ? sh_d_ff : d_ff; };
        auto row0 = [&](int e) { return (size_t)e * (size_t)d_ff; };  // shared: n_routed * d_ff
        // gate_e = Wg_e x ; up_e = Wu_e x
        for (int e = 0; e < n_tot; ++e) {
            const int code = e == n_routed ? kgu_s : kgu;
            mlx_enc_mm(enc, dev, code, g[e].b, g[e].o, slab, B(off_x), slab, B(off_g + row0(e)),
                       ff_of(e), d_model, 1);
            mlx_enc_mm(enc, dev, code, u[e].b, u[e].o, slab, B(off_x), slab, B(off_u + row0(e)),
                       ff_of(e), d_model, 1);
        }
        bar();
        // act = silu(gate) · up (GeGLU: gelu_tanh) over every expert's rows
        {
            const int n = (int)ff_all;
            [enc setComputePipelineState:pso_act];
            [enc setBuffer:slab offset:B(off_g) atIndex:0];
            [enc setBuffer:slab offset:B(off_u) atIndex:1];
            [enc setBuffer:slab offset:B(off_a) atIndex:2];
            [enc setBytes:&n length:sizeof(int) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar();
        // down_e = Wd_e act_e
        for (int e = 0; e < n_tot; ++e) {
            mlx_enc_mm(enc, dev, e == n_routed ? kd_s : kd, dn[e].b, dn[e].o, slab,
                       B(off_a + row0(e)), slab, B(off_d + (size_t)e * (size_t)d_model), d_model,
                       ff_of(e), 1);
        }
        bar();
        // hidden += sum_e w_e down_e
        {
            const int dm = d_model;
            [enc setComputePipelineState:pso_comb];
            [enc setBuffer:s->chain_hid offset:0 atIndex:0];
            [enc setBuffer:slab offset:B(off_d) atIndex:1];
            [enc setBuffer:slab offset:B(off_w) atIndex:2];
            [enc setBytes:&dm length:sizeof(int) atIndex:3];
            [enc setBytes:&n_tot length:sizeof(int) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)dm + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // The chain's first layer: committed at once (the GPU starts while the host encodes
        // the next layer), a fresh buffer left open for it — as a chained decode block does.
        s->chain_n = 1;
        s->chain_t0 = mlx_prof_on() ? mlx_now_s() : 0.0;
        s->chain_failed = 0;
        if (mlx_chain_commit_every() > 0) {
            [enc endEncoding];
            [cb commit];
            if (s->chain_sent == nil) s->chain_sent = [NSMutableArray array];
            [s->chain_sent addObject:cb];
            cb = [s->queue commandBuffer];
            enc = cb == nil ? nil
                  : serial_enc ? [cb computeCommandEncoder]
                               : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (cb == nil || enc == nil) {
                // Committed (it runs); the chain just cannot continue: the next block finds no
                // open buffer and the caller drains, which waits for it.
                s->chain_cb = nil;
                s->chain_enc = nil;
                return 1;
            }
        }
        s->chain_cb = cb;
        s->chain_enc = enc;
        return 1;
    }
#else
    (void)s; (void)x; (void)hidden; (void)d_model; (void)n_routed; (void)d_ff; (void)wg;
    (void)wu; (void)kgu; (void)wd; (void)kd; (void)w_routed; (void)sh_d_ff; (void)wg_s;
    (void)wu_s; (void)kgu_s; (void)wd_s; (void)kd_s; (void)w_shared; (void)act;
    return 0;
#endif
}

#if RSL_MLX_HAVE_METAL
// RUSTLLAMA_MLX_CONCURRENT=0: the blocks' encoders serial (the GPU drains between every pair
// of dispatches) instead of concurrent with explicit barriers. Diagnostic.
static bool mlx_serial_enc() {
    static const bool on = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_CONCURRENT");
        return e && *e == '0';
    }();
    return on;
}

// `*buf` (shared storage) holding at least `bytes`, reallocated where it is smaller; false
// where the allocation failed (the old buffer is then gone).
static bool mlx_grow_shared(id<MTLDevice> dev, id<MTLBuffer> __strong *buf, size_t bytes) {
    if (*buf != nil && (*buf).length >= bytes) return true;
    *buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    return *buf != nil;
}

// Wait for the prefill command buffers committed and not waited (`pf_out`), if any. 0 =
// none or they all ran; -1 = one failed (latched; the kept residual and FFN input are lost).
static int mlx_pf_settle(rsl_mlx_stream *s) {
    bool failed = s->pf_failed != 0;
    s->pf_failed = 0;
    if (s->pf_out != nil) {
        for (id<MTLCommandBuffer> cb in s->pf_out) {
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) failed = true;
        }
        [s->pf_out removeAllObjects];
    }
    if (failed) {
        g_rsl_mlx_errors++;
        s->pf_hid_elems = 0;
        s->pf_ffn_elems = 0;
        return -1;
    }
    return 0;
}

static bool mlx_pf_pending(const rsl_mlx_stream *s) {
    return s->pf_out != nil && s->pf_out.count > 0;
}

// Record a committed prefill command buffer that is not waited here: the next settle waits
// for it. Buffers already finished are dropped from the front first (a failure among them
// kept in `pf_failed`), so a long chunk does not hold every layer's.
static void mlx_pf_defer(rsl_mlx_stream *s, id<MTLCommandBuffer> cb) {
    if (s->pf_out == nil) s->pf_out = [NSMutableArray array];
    while (s->pf_out.count > 0) {
        id<MTLCommandBuffer> f = s->pf_out[0];
        const MTLCommandBufferStatus st = f.status;
        if (st < MTLCommandBufferStatusCompleted) break;
        if (st == MTLCommandBufferStatusError) s->pf_failed = 1;
        [s->pf_out removeObjectAtIndex:0];
    }
    [s->pf_out addObject:cb];
}

// RUSTLLAMA_MLX_PREFILL_CHAIN=0: a prefill block asked to chain (`act` bit 3) waits for its
// command buffer as before.
static bool mlx_pf_chain_on() {
    static const bool on = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_PREFILL_CHAIN");
        return !(e && *e == '0');
    }();
    return on;
}

// RUSTLLAMA_MLX_MOE_NOWAIT=0: rsl_mlx_moe_prefill_f32 waits for its command buffer again.
static bool mlx_moe_nowait() {
    static const bool on = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_MOE_NOWAIT");
        return !(e && *e == '0');
    }();
    return on;
}

#endif

// The device-resident PREFILL block: one DENSE layer (attention + SwiGLU FFN) over an
// n_new-row chunk, ONE command buffer a layer — the prefill twin of the decode block above
// (and of the CUDA / SYCL prefill blocks). Row RMSNorm -> q / k / v GEMMs -> one fused post
// (biases, q / k head norms, RoPE, the chunk's K / V rows into the f32 mirrors at
// kv_len_base..) -> the tiled flash prefill over the mirrors -> o GEMM -> residual add +
// RMSNorm -> gate / up GEMMs -> SiLU product -> down GEMM -> residual add. The GEMMs are
// mlx_enc_mm's (the fast simdgroup GEMM where its mask bit is on, else the base batched
// kernel), the norms / adds / SiLU the decode block's kernels a row a threadgroup. The host
// forward this replaces ran every op as its own commit + wait (seven a layer) with the norms,
// RoPE and the K / V copies on the CPU, and copied q, the mirrors' valid rows and the
// attention output through host memory every layer.
//
// The residual lives in the stream's `pf_hid` [n_new][d_model]: copied in from `hidden`
// unless `hidden_resident` (the previous layer's call left it there with `keep_hidden`),
// copied back out unless `keep_hidden` (rsl_mlx_prefill_block_fetch reads it later). The
// chunk's K / V rows are left in the mirrors (rows kv_len_base .. + n_new) — the caller
// copies them to its host cache. 1 = ran; 0 = declined, nothing run (a resident residual is
// intact); -1 = the GPU failed (latched; the residual is lost).
extern "C" int rsl_mlx_prefill_block_f32(
    rsl_mlx_stream *s, const void *wq_dev, int kq, const void *wk_dev, int kk,
    const void *wv_dev, int kv_kind, const void *wo_dev, int ko, const void *wg_dev, int kg,
    const void *wu_dev, int ku, const void *wd_dev, int kd, int d_ff, const float *attn_norm,
    const float *ffn_norm, const float *inv_freq, const float *q_norm, const float *k_norm,
    const float *bq, const float *bk, const float *bv, const float *post_attn_norm,
    const float *post_ffn_norm, int act, float *hidden, void *k_mirror, void *v_mirror,
    int n_heads, int n_kv_heads, int head_dim, int d_model, int kv_len_base,
    int n_new, int max_ctx, float rms_eps, int window, float softcap, int rope_il,
    int hidden_resident, int keep_hidden) {
#if RSL_MLX_HAVE_METAL
    // d_ff 0: ATTENTION ONLY (a MoE layer, whose experts rsl_mlx_moe_prefill_f32 runs) —
    // the residual add + post-attention norm is the last stage, its output kept in the
    // slab for the router (rsl_mlx_prefill_block_fetch_ffn_in).
    const bool attn_only = d_ff == 0;
    if (s == nullptr || !wq_dev || !wk_dev || !wv_dev || !wo_dev
        || (!attn_only && (!wg_dev || !wu_dev || !wd_dev)) || !attn_norm || !ffn_norm
        || !inv_freq || !hidden || !k_mirror || !v_mirror) {
        return 0;
    }
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || d_model <= 0 || n_new <= 0
        || d_ff < 0 || (head_dim % 2) != 0 || head_dim > 256 || (n_heads % n_kv_heads) != 0
        || (d_model % 4) != 0 || kv_len_base < 0 || max_ctx <= 0
        || kv_len_base + n_new > max_ctx || (long)n_new * (long)d_ff > 0x7fffffffL
        || (long)n_new * (long)d_model > 0x7fffffffL) {
        return 0;
    }
    // A decode chain open on this stream belongs to its own forward.
    if (s->chain_cb != nil) return 0;
    const size_t hid_elems = (size_t)n_new * (size_t)d_model;
    if (hidden_resident && (s->pf_hid == nil || s->pf_hid_elems != hid_elems)) return 0;
    const size_t n = (size_t)n_new;
    const size_t d = (size_t)d_model;
    const size_t d_q = (size_t)n_heads * (size_t)head_dim;
    const size_t d_kv = (size_t)n_kv_heads * (size_t)head_dim;
    const size_t dff = (size_t)d_ff;
    const size_t half = (size_t)head_dim / 2;
    auto r4 = [](size_t x) { return (x + 3) & ~(size_t)3; };
    // Slab (floats; every region 16-byte aligned): region A holds hnorm | q | k | v | attn
    // through the attention, then gate | up (dead by then: the o GEMM has read attn); then
    // o (the o projection, later the down projection), hnorm2. The layer's small tensors
    // (offsets from off_an) go into a ring slot of their own, `pf_sm`.
    const size_t off_hnorm = 0;
    const size_t off_q = off_hnorm + r4(n * d);
    const size_t off_k = off_q + r4(n * d_q);
    const size_t off_v = off_k + r4(n * d_kv);
    const size_t off_attn = off_v + r4(n * d_kv);
    const size_t end_attn = off_attn + r4(n * d_q);
    const size_t off_gate = 0;
    const size_t off_up = r4(n * dff);
    const size_t end_ffn = off_up + r4(n * dff);
    const size_t off_o = end_attn > end_ffn ? end_attn : end_ffn;
    const size_t off_hn2 = off_o + r4(n * d);
    const size_t off_an = off_hn2 + r4(n * d);
    const size_t off_fn = off_an + r4(d);
    const size_t off_if = off_fn + r4(d);
    const size_t off_qn = off_if + r4(half);
    const size_t off_kn = off_qn + (q_norm ? r4((size_t)head_dim) : 0);
    const size_t off_bq = off_kn + (k_norm ? r4((size_t)head_dim) : 0);
    const size_t off_bk = off_bq + (bq ? r4(d_q) : 0);
    const size_t off_bv = off_bk + (bk ? r4(d_kv) : 0);
    const size_t off_pan = off_bv + (bv ? r4(d_kv) : 0);
    const size_t off_pfn = off_pan + (post_attn_norm ? r4(d) : 0);
    const size_t sm_end = off_pfn + (post_ffn_norm ? r4(d) : 0);
    const size_t slab_elems = off_an;
    // `act` bit 3: CHAIN — commit and return without waiting (the caller copies nothing out
    // of the K / V it passed, and keeps the residual on the device); settled by the next
    // fetch, a block that copies a residual in, or the MoE prefill. Not while profiling.
    const char *pe = std::getenv("RSL_MLX_PROF");
    const bool psplit = pe != nullptr && pe[0] == '1' && pe[1] == '2';
    const bool chain =
        (act & 8) != 0 && keep_hidden && mlx_pf_chain_on() && !psplit && !mlx_prof_on();
    const double t_start = mlx_prof_on() ? mlx_now_s() : 0.0;
    @autoreleasepool {
        id<MTLDevice> dev = s->device;
        size_t owq = 0, owk = 0, owv = 0, owo = 0, owg = 0, owu = 0, owd = 0, okm = 0, ovm = 0;
        id<MTLBuffer> bwq = mlx_resolve(wq_dev, &owq);
        id<MTLBuffer> bwk = mlx_resolve(wk_dev, &owk);
        id<MTLBuffer> bwv = mlx_resolve(wv_dev, &owv);
        id<MTLBuffer> bwo = mlx_resolve(wo_dev, &owo);
        id<MTLBuffer> bwg = attn_only ? nil : mlx_resolve(wg_dev, &owg);
        id<MTLBuffer> bwu = attn_only ? nil : mlx_resolve(wu_dev, &owu);
        id<MTLBuffer> bwd = attn_only ? nil : mlx_resolve(wd_dev, &owd);
        id<MTLBuffer> bkm = mlx_resolve(k_mirror, &okm);
        id<MTLBuffer> bvm = mlx_resolve(v_mirror, &ovm);
        if (bwq == nil || bwk == nil || bwv == nil || bwo == nil
            || (!attn_only && (bwg == nil || bwu == nil || bwd == nil)) || bkm == nil
            || bvm == nil) {
            return 0;
        }
        id<MTLComputePipelineState> pso_rms4 = mlx_pipeline(dev, @"rsl_mlx_rmsnorm_v4_f32_kernel");
        id<MTLComputePipelineState> pso_add4 = mlx_pipeline(dev, @"rsl_mlx_add_rmsnorm_v4_f32_kernel");
        // `act` bit 2: the K / V mirrors are f16 (the host's unified f16 slabs).
        const bool kvh = (act & 4) != 0;
        id<MTLComputePipelineState> pso_post =
            mlx_pipeline(dev, mlx_kvn(@"rsl_mlx_prefill_qkv_post_f32", kvh));
        id<MTLComputePipelineState> pso_silu = mlx_pipeline(
            dev, (act & 1) ? @"rsl_mlx_gelu_mul_f32_kernel" : @"rsl_mlx_silu_mul_f32_kernel");
        // The generic forward's sandwich norms (Gemma 2 / 3, GLM-4).
        const bool sandwich = post_attn_norm != nullptr || post_ffn_norm != nullptr;
        id<MTLComputePipelineState> pso_nadd =
            sandwich ? mlx_pipeline(dev, @"rsl_mlx_norm_add_rmsnorm_v4_f32_kernel") : nil;
        id<MTLComputePipelineState> pso_add = mlx_pipeline(dev, @"rsl_mlx_add_f32_kernel");
        MlxFlashTile tiled;
        id<MTLComputePipelineState> pso_flash = mlx_flash_prefill_pso(
            dev, head_dim, (off_q % 4) == 0 && (okm % 16) == 0 && (ovm % 16) == 0, &tiled, kvh,
            n_new, kv_len_base);
        if (pso_rms4 == nil || pso_add4 == nil || pso_post == nil || pso_silu == nil
            || (sandwich && pso_nadd == nil)
            || pso_add == nil || pso_flash == nil) {
            return 0;  // error already latched
        }
        // BX: the norm / activation launch feeding a GEMM group also writes its output as
        // bf16 where a GEMM of the group reads that (mlx_mm_bx_tokens), into `pf_slab_h` —
        // and its f32 output only past the tokens EVERY GEMM of the group reads as bf16
        // (`*_f32`: a row / element index). Not after the sandwich's attention norm (no bf16
        // form of that launch).
        auto Bo = [](size_t off) { return off * sizeof(float); };
        const int bxq = mlx_mm_bx_tokens(dev, kq, owq, Bo(off_hnorm), Bo(off_q), (int)d_q, d_model, n_new);
        const int bxk = mlx_mm_bx_tokens(dev, kk, owk, Bo(off_hnorm), Bo(off_k), (int)d_kv, d_model, n_new);
        const int bxv = mlx_mm_bx_tokens(dev, kv_kind, owv, Bo(off_hnorm), Bo(off_v), (int)d_kv, d_model, n_new);
        const int bxg = attn_only ? 0 : mlx_mm_bx_tokens(dev, kg, owg, Bo(off_hn2), Bo(off_gate), d_ff, d_model, n_new);
        const int bxu = attn_only ? 0 : mlx_mm_bx_tokens(dev, ku, owu, Bo(off_hn2), Bo(off_up), d_ff, d_model, n_new);
        const int bxd = attn_only ? 0 : mlx_mm_bx_tokens(dev, kd, owd, Bo(off_gate), Bo(off_o), d_model, d_ff, n_new);
        id<MTLComputePipelineState> pso_rms4x = nil, pso_add4x = nil, pso_actx = nil;
        if (bxq > 0 || bxk > 0 || bxv > 0) pso_rms4x = mlxf_pipeline(dev, @"rsl_mlxf_rmsnorm_bx");
        if (!attn_only && !post_attn_norm && (bxg > 0 || bxu > 0))
            pso_add4x = mlxf_pipeline(dev, @"rsl_mlxf_add_rmsnorm_bx");
        if (bxd > 0)
            pso_actx = mlxf_pipeline(
                dev, (act & 1) ? @"rsl_mlxf_gelu_mul_bx" : @"rsl_mlxf_silu_mul_bx");
        const bool bx_any = pso_rms4x != nil || pso_add4x != nil || pso_actx != nil;
        const int rms_f32 = std::min(bxq, std::min(bxk, bxv));
        const int add_f32 = std::min(bxg, bxu);
        const int act_f32 = (int)((size_t)bxd * dff);  // <= cnt below
        // The slab is rewritten below: an FFN input kept in it is gone. Pending command
        // buffers (a MoE call's, chained blocks') are settled first where the host is about
        // to write what they touch: the residual, copied in. The slab itself is only
        // written by the GPU, in queue order; a grown slab is a new buffer (theirs is
        // retained by them).
        s->pf_ffn_elems = 0;
        if (mlx_pf_pending(s) && !hidden_resident) mlx_pf_settle(s);
        // The small tensors' ring slot: free once the buffer that last read it is done.
        const int si = s->pf_sm_i;
        if (s->pf_sm_cb[si] != nil) {
            [s->pf_sm_cb[si] waitUntilCompleted];  // a failure surfaces through pf_out
            s->pf_sm_cb[si] = nil;
        }
        if (!mlx_grow_shared(dev, &s->pf_slab, slab_elems * sizeof(float))
            || !mlx_grow_shared(dev, &s->pf_sm[si], (sm_end - off_an) * sizeof(float))
            || (bx_any
                && !mlx_grow_shared(dev, &s->pf_slab_h, n * (dff > d ? dff : d) * 2))) {
            g_rsl_mlx_errors++;
            return 0;
        }
        id<MTLBuffer> slabh = bx_any ? s->pf_slab_h : nil;
        if (!hidden_resident) {
            s->pf_hid_elems = 0;
            if (!mlx_grow_shared(dev, &s->pf_hid, hid_elems * sizeof(float))) {
                g_rsl_mlx_errors++;
                return 0;
            }
            std::memcpy([s->pf_hid contents], hidden, hid_elems * sizeof(float));
        }
        id<MTLBuffer> slab = s->pf_slab;
        id<MTLBuffer> hb = s->pf_hid;
        id<MTLBuffer> smb = s->pf_sm[si];
        float *sb = (float *)[smb contents] - off_an;  // indexed by the layout's offsets
        std::memcpy(sb + off_an, attn_norm, d * sizeof(float));
        std::memcpy(sb + off_fn, ffn_norm, d * sizeof(float));
        std::memcpy(sb + off_if, inv_freq, half * sizeof(float));
        if (q_norm) std::memcpy(sb + off_qn, q_norm, (size_t)head_dim * sizeof(float));
        if (k_norm) std::memcpy(sb + off_kn, k_norm, (size_t)head_dim * sizeof(float));
        if (bq) std::memcpy(sb + off_bq, bq, d_q * sizeof(float));
        if (bk) std::memcpy(sb + off_bk, bk, d_kv * sizeof(float));
        if (bv) std::memcpy(sb + off_bv, bv, d_kv * sizeof(float));
        if (post_attn_norm) std::memcpy(sb + off_pan, post_attn_norm, d * sizeof(float));
        if (post_ffn_norm) std::memcpy(sb + off_pfn, post_ffn_norm, d * sizeof(float));

        const bool serial = mlx_serial_enc();
        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            serial ? [cb computeCommandEncoder]
                   : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (cb == nil || enc == nil) { g_rsl_mlx_errors++; return 0; }
        auto bar = [&]() {
            if (!serial) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        // RSL_MLX_PROF=12: commit + wait at each stage boundary and sum each stage's GPU
        // time (timing only — as the decode block's RSL_MLX_PROF=12).
        static double pst[8] = {0};
        static long pst_n = 0;
        auto psp = [&](int st) {
            if (!psplit) return;
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            pst[st] += cb.GPUEndTime - cb.GPUStartTime;
            cb = [s->queue commandBuffer];
            enc = serial ? [cb computeCommandEncoder]
                         : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        };
        // Nothing is committed until the end: a stage that cannot be encoded ends the
        // encoder and drops the command buffer, so the layer never ran.
        auto decline = [&]() -> int {
            [enc endEncoding];
            return 0;
        };
        auto B = [](size_t off) { return off * sizeof(float); };
        // A small tensor's byte offset in its ring slot.
        auto S = [&](size_t off) { return (off - off_an) * sizeof(float); };
        const int dm = d_model;
        const float eps = rms_eps;
        auto norm_tpg = [&](id<MTLComputePipelineState> p) -> NSUInteger {
            NSUInteger t = ((NSUInteger)(d_model / 4) + 31) / 32 * 32;
            NSUInteger cap = p.maxTotalThreadsPerThreadgroup / 32 * 32;
            if (cap > 1024) cap = 1024;
            return t < 32 ? 32 : t > cap ? cap : t;
        };
        auto flat = [&](id<MTLComputePipelineState> p, size_t total) {
            const NSUInteger tg = 256;
            (void)p;
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)total + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        };

        // 1. hnorm = rmsnorm(hidden) * attn_norm, a threadgroup a row (BX: + its bf16 copy).
        {
            id<MTLComputePipelineState> p = pso_rms4x != nil ? pso_rms4x : pso_rms4;
            [enc setComputePipelineState:p];
            [enc setBuffer:hb offset:0 atIndex:0];
            [enc setBuffer:smb offset:S(off_an) atIndex:1];
            [enc setBuffer:slab offset:B(off_hnorm) atIndex:2];
            [enc setBytes:&dm length:sizeof(int) atIndex:3];
            [enc setBytes:&eps length:sizeof(float) atIndex:4];
            if (pso_rms4x != nil) {
                [enc setBuffer:slabh offset:0 atIndex:5];
                [enc setBytes:&rms_f32 length:sizeof(int) atIndex:6];
            }
            [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(norm_tpg(p), 1, 1)];
        }
        bar();
        // 2. q / k / v = W hnorm.
        if (!mlx_enc_mm(enc, dev, kq, bwq, owq, slab, B(off_hnorm), slab, B(off_q),
                        (int)d_q, d_model, n_new, pso_rms4x != nil ? slabh : nil, 0)
            || !mlx_enc_mm(enc, dev, kk, bwk, owk, slab, B(off_hnorm), slab, B(off_k),
                           (int)d_kv, d_model, n_new, pso_rms4x != nil ? slabh : nil, 0)
            || !mlx_enc_mm(enc, dev, kv_kind, bwv, owv, slab, B(off_hnorm), slab, B(off_v),
                           (int)d_kv, d_model, n_new, pso_rms4x != nil ? slabh : nil, 0)) {
            return decline();
        }
        bar();
        psp(0);
        // 3. Biases, head norms, RoPE; q in place, the K / V rows into the mirrors.
        {
            const RslPfPost pp = {n_heads, n_kv_heads, head_dim, max_ctx, kv_len_base,
                                  rope_il != 0, bq != nullptr, bk != nullptr, bv != nullptr,
                                  q_norm != nullptr, k_norm != nullptr, rms_eps};
            [enc setComputePipelineState:pso_post];
            [enc setBuffer:slab offset:B(off_q) atIndex:0];
            [enc setBuffer:slab offset:B(off_k) atIndex:1];
            [enc setBuffer:slab offset:B(off_v) atIndex:2];
            [enc setBuffer:bkm offset:okm atIndex:3];
            [enc setBuffer:bvm offset:ovm atIndex:4];
            // An absent tensor binds the slot's start (never read: its has_* flag is 0).
            [enc setBuffer:smb offset:S(bq ? off_bq : off_an) atIndex:5];
            [enc setBuffer:smb offset:S(bk ? off_bk : off_an) atIndex:6];
            [enc setBuffer:smb offset:S(bv ? off_bv : off_an) atIndex:7];
            [enc setBuffer:smb offset:S(q_norm ? off_qn : off_an) atIndex:8];
            [enc setBuffer:smb offset:S(k_norm ? off_kn : off_an) atIndex:9];
            [enc setBuffer:smb offset:S(off_if) atIndex:10];
            [enc setBytes:&pp length:sizeof(pp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(n_heads + 2 * n_kv_heads), n, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        bar();
        psp(1);
        // 4. Causal flash attention over mirror rows [0, kv_len_base + n_new).
        mlx_encode_flash_prefill_f32(enc, pso_flash, tiled, slab, B(off_q), bkm, okm, bvm, ovm,
                                     slab, B(off_attn), n_heads, n_kv_heads, head_dim, max_ctx,
                                     kv_len_base, n_new, window, softcap);
        bar();
        psp(2);
        // 5. o = Wo attn.
        if (!mlx_enc_mm(enc, dev, ko, bwo, owo, slab, B(off_attn), slab, B(off_o), d_model,
                        (int)d_q, n_new)) {
            return decline();
        }
        bar();
        // 6. hidden += o; hnorm2 = rmsnorm(hidden) * ffn_norm. (Sandwich: hidden +=
        //    rmsnorm(o) * post_attn_norm, the same launch.)
        auto norm_add = [&](size_t w1, size_t w2, size_t y, int has2) {
            [enc setComputePipelineState:pso_nadd];
            [enc setBuffer:hb offset:0 atIndex:0];
            [enc setBuffer:slab offset:B(off_o) atIndex:1];
            [enc setBuffer:smb offset:S(w1) atIndex:2];
            [enc setBuffer:smb offset:S(w2) atIndex:3];
            [enc setBuffer:slab offset:B(y) atIndex:4];
            [enc setBytes:&dm length:sizeof(int) atIndex:5];
            [enc setBytes:&eps length:sizeof(float) atIndex:6];
            [enc setBytes:&has2 length:sizeof(int) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(norm_tpg(pso_nadd), 1, 1)];
        };
        if (post_attn_norm) {
            norm_add(off_pan, off_fn, off_hn2, 1);
        } else {
            // (BX: + the bf16 copy of hnorm2; the q / k / v GEMMs that read the bf16 hnorm
            // are behind the barriers before the o GEMM.)
            id<MTLComputePipelineState> p = pso_add4x != nil ? pso_add4x : pso_add4;
            [enc setComputePipelineState:p];
            [enc setBuffer:hb offset:0 atIndex:0];
            [enc setBuffer:slab offset:B(off_o) atIndex:1];
            [enc setBuffer:smb offset:S(off_fn) atIndex:2];
            [enc setBuffer:slab offset:B(off_hn2) atIndex:3];
            [enc setBytes:&dm length:sizeof(int) atIndex:4];
            [enc setBytes:&eps length:sizeof(float) atIndex:5];
            if (pso_add4x != nil) {
                [enc setBuffer:slabh offset:0 atIndex:6];
                [enc setBytes:&add_f32 length:sizeof(int) atIndex:7];
            }
            [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(norm_tpg(p), 1, 1)];
        }
        if (!attn_only) {
            bar();
            psp(3);
            // 7. gate / up = W hnorm2 (over the attention's dead region).
            id<MTLBuffer> gux = pso_add4x != nil ? slabh : nil;
            if (!mlx_enc_mm(enc, dev, kg, bwg, owg, slab, B(off_hn2), slab, B(off_gate), d_ff,
                            d_model, n_new, gux, 0)
                || !mlx_enc_mm(enc, dev, ku, bwu, owu, slab, B(off_hn2), slab, B(off_up),
                               d_ff, d_model, n_new, gux, 0)) {
                return decline();
            }
            bar();
            psp(4);
            // 8. gate = silu(gate) * up (GeGLU: gelu_tanh), in place (BX: + its bf16 copy).
            {
                const int cnt = (int)(n * dff);
                id<MTLComputePipelineState> p = pso_actx != nil ? pso_actx : pso_silu;
                [enc setComputePipelineState:p];
                [enc setBuffer:slab offset:B(off_gate) atIndex:0];
                [enc setBuffer:slab offset:B(off_up) atIndex:1];
                [enc setBuffer:slab offset:B(off_gate) atIndex:2];
                [enc setBytes:&cnt length:sizeof(int) atIndex:3];
                if (pso_actx != nil) {
                    [enc setBuffer:slabh offset:0 atIndex:4];
                    [enc setBytes:&act_f32 length:sizeof(int) atIndex:5];
                }
                flat(p, (size_t)cnt);
            }
            bar();
            psp(5);
            // 9. o = Wd act.
            if (!mlx_enc_mm(enc, dev, kd, bwd, owd, slab, B(off_gate), slab, B(off_o),
                            d_model, d_ff, n_new, pso_actx != nil ? slabh : nil, 0)) {
                return decline();
            }
            bar();
            // 10. hidden += o (sandwich: rmsnorm(o) * post_ffn_norm).
            if (post_ffn_norm) {
                norm_add(off_pfn, off_pfn, off_o, 0);
            } else {
                const int cnt = (int)(n * d);
                [enc setComputePipelineState:pso_add];
                [enc setBuffer:hb offset:0 atIndex:0];
                [enc setBuffer:slab offset:B(off_o) atIndex:1];
                [enc setBytes:&cnt length:sizeof(int) atIndex:2];
                flat(pso_add, (size_t)cnt);
            }
        }
        [enc endEncoding];
        const double t_enc = mlx_prof_on() ? mlx_now_s() : 0.0;
        [cb commit];
        if (chain) {
            // Not waited: the next layer encodes while this one runs. Its slot is read until
            // the buffer is done; a failure surfaces at the next settle.
            mlx_pf_defer(s, cb);
            s->pf_sm_cb[si] = cb;
            s->pf_sm_i = (si + 1) % 3;
            s->pf_hid_elems = hid_elems;
            if (attn_only) {
                s->pf_ffn_off = off_hn2;
                s->pf_ffn_elems = hid_elems;
            }
            return 1;
        }
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            g_rsl_mlx_errors++;
            mlx_pf_settle(s);
            s->pf_hid_elems = 0;
            return -1;
        }
        // Pending buffers ran before this one (one queue): they are done; a failure of one
        // means this layer read a lost residual.
        if (mlx_pf_settle(s) < 0) return -1;
        if (psplit) {
            pst[6] += cb.GPUEndTime - cb.GPUStartTime;
            if (++pst_n % 64 == 0) {
                std::fprintf(stderr, "[mlx-prof] prefill stages us/call: rms+qkv %.0f | post %.0f | flash %.0f | o+add_norm %.0f | gate+up %.0f | silu %.0f | down+add %.0f\n",
                             1e6 * pst[0] / pst_n, 1e6 * pst[1] / pst_n, 1e6 * pst[2] / pst_n,
                             1e6 * pst[3] / pst_n, 1e6 * pst[4] / pst_n, 1e6 * pst[5] / pst_n,
                             1e6 * pst[6] / pst_n);
            }
        }
        if (mlx_prof_on()) {
            static MlxProf prof;
            mlx_prof_add(prof, "prefill block", mlx_now_s() - t_start, t_enc - t_start,
                         cb.GPUEndTime - cb.GPUStartTime);
        }
        s->pf_hid_elems = hid_elems;
        if (attn_only) {
            s->pf_ffn_off = off_hn2;
            s->pf_ffn_elems = hid_elems;
        }
        if (!keep_hidden) std::memcpy(hidden, [hb contents], hid_elems * sizeof(float));
        return 1;
    }
#else
    (void)s; (void)wq_dev; (void)kq; (void)wk_dev; (void)kk; (void)wv_dev; (void)kv_kind;
    (void)wo_dev; (void)ko; (void)wg_dev; (void)kg; (void)wu_dev; (void)ku; (void)wd_dev;
    (void)kd; (void)d_ff; (void)attn_norm; (void)ffn_norm; (void)inv_freq; (void)q_norm;
    (void)k_norm; (void)bq; (void)bk; (void)bv; (void)hidden; (void)k_mirror; (void)v_mirror;
    (void)post_attn_norm; (void)post_ffn_norm; (void)act;
    (void)n_heads; (void)n_kv_heads; (void)head_dim; (void)d_model; (void)kv_len_base;
    (void)n_new; (void)max_ctx; (void)rms_eps; (void)window; (void)softcap; (void)rope_il;
    (void)hidden_resident; (void)keep_hidden;
    return 0;
#endif
}

// Copy the residual the prefill block kept on the device (`keep_hidden`) into `hidden`
// (`n_elems` floats: the kept chunk's n_new x d_model). 1 = copied; 0 = no kept residual
// of that size.
extern "C" int rsl_mlx_prefill_block_fetch(rsl_mlx_stream *s, float *hidden, long n_elems) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || hidden == nullptr || n_elems <= 0 || s->pf_hid == nil
        || mlx_pf_settle(s) < 0 || s->pf_hid_elems != (size_t)n_elems) {
        return 0;
    }
    std::memcpy(hidden, [s->pf_hid contents], (size_t)n_elems * sizeof(float));
    return 1;
#else
    (void)s; (void)hidden; (void)n_elems;
    return 0;
#endif
}

// Wait for every prefill command buffer committed and not waited on this stream (chained
// blocks, the MoE prefill): before the host reads or frees what they write — the K / V
// slabs a chained block wrote, the memory it read. 1 = none pending or all ran; 0 = one
// failed (latched; the kept residual is lost).
extern "C" int rsl_mlx_prefill_settle(rsl_mlx_stream *s) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr) return 1;
    return mlx_pf_settle(s) < 0 ? 0 : 1;
#else
    (void)s;
    return 1;
#endif
}

// Copy the FFN input an attention-only rsl_mlx_prefill_block_f32 call (d_ff 0) left — the
// chunk's post-attention norm, n_new x d_model — into `out` (`n_elems` floats), for the
// router. 1 = copied; 0 = none of that size.
extern "C" int rsl_mlx_prefill_block_fetch_ffn_in(rsl_mlx_stream *s, float *out,
                                                  long n_elems) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || out == nullptr || n_elems <= 0 || s->pf_slab == nil
        || mlx_pf_settle(s) < 0 || s->pf_ffn_elems != (size_t)n_elems) {
        return 0;
    }
    std::memcpy(out, (const float *)[s->pf_slab contents] + s->pf_ffn_off,
                (size_t)n_elems * sizeof(float));
    return 1;
#else
    (void)s; (void)out; (void)n_elems;
    return 0;
#endif
}

// A MoE layer's routed + shared experts over an n_tok-row prefill chunk, after an
// attention-only rsl_mlx_prefill_block_f32 call kept the residual (`pf_hid`) and left the
// FFN input in its slab — the Metal twin of the SYCL / CUDA grouped MoE prefill, ONE command
// buffer: the input's rows gathered into expert order (`perm`: sorted row -> token), each
// expert's gate / up GEMM over its run of rows (group i: rows g_first[i] .. + g_rows[i],
// weights wg[i] / wu[i] / wd[i] — device pointers, one format code for the gates / ups, one
// for the downs), one SiLU (GeGLU: act bit 0) over all of them, each expert's down GEMM, the
// shared expert (sh_d_ff > 0) over the unsorted rows, and one combine adding every token's
// picks (`combine[t * top_k + j]`: the sorted row of token t's pick j, `wts` its weight) and
// its shared expert (times shared_scale[t]; null = 1) into the residual, which stays resident
// for the next layer's block. The host path ran every expert's three GEMMs as their own
// command buffer and wait. The buffer is committed and NOT waited (`pf_out`, settled by
// the next call that touches its memory from the host — the next block's own wait, a fetch):
// waited here, the GPU sat idle while the host woke and encoded the next layer's attention.
// 1 = committed (a GPU failure surfaces at the settle, as that call's -1 / 0); 0 = declined,
// nothing run (the residual intact); -1 = the GPU failed (latched; the residual is lost).
#if RSL_MLX_HAVE_METAL
// The grouped MoE prefill (see rsl_mlx_moe_prefill_f32): the stacked weights' buffers, the
// grouped pipelines (index NJ - 1: 64 x 8NJ tiles), the PADDED layout — each expert's sorted
// rows padded to a multiple of 8 (Rp rows in all; a pad row gathers a copy of its expert's
// last real row, and nothing reads its output), `perm` / `combine` re-expressed in it — and
// the tile table: n[j] records of 8(j + 1) rows after first[j], each (expert, first padded
// row, 8(j + 1), 0).
struct MlxMoeGrouped {
    __unsafe_unretained id<MTLBuffer> bg = nil, bu = nil, bd = nil;
    size_t og = 0, ou = 0, od = 0;
    // gate / up (rsl_mlxf_gemmg<NJ>_*: the unsorted input's rows through the padded perm)
    // and down (rsl_mlxf_gemmgs<NJ>_*: the sorted rows).
    __unsafe_unretained id<MTLComputePipelineState> p_gu[8] = {}, p_d[8] = {};
    int n[8] = {}, first[8] = {};
    size_t Rp = 0;
    std::vector<int> perm, combine, tab;
};
static bool mlx_moe_grouped_on() {
    static const bool on = [] {
        const char *e = std::getenv("RUSTLLAMA_MLX_MOE_GROUPED");
        return !(e && *e == '0');
    }();
    return on;
}
// A grouped expert GEMM of fast format `f`: `kind` "gemmg" (gate / up, rows through the
// padded perm) or "gemmgs" (down, the sorted rows), NJ 8-token fragments a simdgroup. nil
// where it did not build. The whole 64-row tiles (nj 8) take the bf16-tile kernel where the
// format's bf16 bit is on and it built — as mlxf_gemm_plan does for the per-expert launches'
// 64-token tiles, so grouped stays their bits.
static id<MTLComputePipelineState> mlxf_grouped_pso(id<MTLDevice> dev, int f, const char *kind,
                                                     int nj) {
    NSString *n32 = mlxf_name(f, true);
    if (n32 == nil) return nil;
    id<MTLComputePipelineState> p = nil;
    if (nj == 8 && ((g_mlxf_bf16_mask.load() >> f) & 1) != 0) {
        p = mlxf_pipeline(
            dev, [n32 stringByReplacingOccurrencesOfString:@"rsl_mlxf_gemm_"
                                                withString:[NSString stringWithFormat:
                                                                @"rsl_mlxf_%sb8_", kind]]);
        if (p != nil && p.maxTotalThreadsPerThreadgroup < 128) p = nil;
    }
    if (p == nil) {
        p = mlxf_pipeline(
            dev, [n32 stringByReplacingOccurrencesOfString:@"rsl_mlxf_gemm_"
                                                withString:[NSString stringWithFormat:
                                                                @"rsl_mlxf_%s%d_", kind, nj]]);
    }
    return (p != nil && p.maxTotalThreadsPerThreadgroup >= 128) ? p : nil;
}
// false = run a launch per expert (no stacked weights, a fast GEMM off or not built, a row
// count that is not whole 64-row tiles, an offset its loads do not take, an expert out of
// range).
static bool mlx_moe_grouped_plan(id<MTLDevice> dev, int kgu, int kd, int d_model, int d_ff,
                                 int n_tok, int top_k, const int *perm, const int *combine,
                                 int n_groups, const int *g_first, const int *g_rows,
                                 const void *wg_base, const void *wu_base, const void *wd_base,
                                 unsigned long long stride_gu, unsigned long long stride_d,
                                 const int *g_exp, int n_exp, MlxMoeGrouped *gp) {
    if (!mlx_moe_grouped_on() || wg_base == nullptr || wu_base == nullptr
        || wd_base == nullptr || g_exp == nullptr || n_exp <= 0 || stride_gu == 0
        || stride_d == 0 || (d_ff % 64) != 0 || (d_model % 64) != 0 || !mlxf_gemm64_on()) {
        return false;
    }
    const int fgu = mlxf_fmt_of(kgu), fd = mlxf_fmt_of(kd);
    const long long mask = g_mlxf_mask.load();
    auto gemm_on = [&](int f) { return f >= 0 && ((mask >> (kMlxfGemmBit + f)) & 1) != 0; };
    if (!gemm_on(fgu) || !gemm_on(fd) || (d_model % mlxf_k_align(fgu)) != 0
        || (d_ff % mlxf_k_align(fd)) != 0) {
        return false;
    }
    gp->bg = mlx_resolve(wg_base, &gp->og);
    gp->bu = mlx_resolve(wu_base, &gp->ou);
    gp->bd = mlx_resolve(wd_base, &gp->od);
    if (gp->bg == nil || gp->bu == nil || gp->bd == nil) return false;
    const size_t wag = mlxf_w_align(fgu), wad = mlxf_w_align(fd);
    if ((gp->og % wag) != 0 || (gp->ou % wag) != 0 || (stride_gu % wag) != 0
        || (gp->od % wad) != 0 || (stride_d % wad) != 0) {
        return false;
    }
    const uint64_t ne = (uint64_t)n_exp;
    if (gp->og + ne * stride_gu > gp->bg.length || gp->ou + ne * stride_gu > gp->bu.length
        || gp->od + ne * stride_d > gp->bd.length) {
        return false;
    }
    // The tiles: an expert's 8-row fragments f as f / 8 tiles of 64 rows and one of the
    // remaining f % 8 fragments' width.
    std::vector<int> bucket[8];
    std::vector<int> pmap((size_t)n_tok * (size_t)top_k);
    gp->perm.clear();
    size_t rp = 0;
    for (int i = 0; i < n_groups; ++i) {
        const int e = g_exp[i], f0 = g_first[i], c = g_rows[i];
        if (e < 0 || e >= n_exp) return false;
        const int frags = (c + 7) / 8;
        for (int r = 0; r < c; ++r) pmap[(size_t)(f0 + r)] = (int)rp + r;
        for (int r = 0; r < 8 * frags; ++r) gp->perm.push_back(perm[f0 + (r < c ? r : c - 1)]);
        int at = 0;
        for (int t = 0; t < frags / 8; ++t, at += 64)
            bucket[7].insert(bucket[7].end(), {e, (int)rp + at, 64, 0});
        if (frags % 8 != 0)
            bucket[frags % 8 - 1].insert(bucket[frags % 8 - 1].end(),
                                         {e, (int)rp + at, 8 * (frags % 8), 0});
        rp += (size_t)(8 * frags);
    }
    gp->Rp = rp;
    gp->combine.resize((size_t)n_tok * (size_t)top_k);
    for (size_t q = 0; q < gp->combine.size(); ++q) gp->combine[q] = pmap[(size_t)combine[q]];
    gp->tab.clear();
    for (int j = 0; j < 8; ++j) {
        gp->first[j] = (int)(gp->tab.size() / 4);
        gp->n[j] = (int)(bucket[j].size() / 4);
        if (gp->n[j] == 0) continue;
        gp->p_gu[j] = mlxf_grouped_pso(dev, fgu, "gemmg", j + 1);
        gp->p_d[j] = mlxf_grouped_pso(dev, fd, "gemmgs", j + 1);
        if (gp->p_gu[j] == nil || gp->p_d[j] == nil) return false;
        gp->tab.insert(gp->tab.end(), bucket[j].begin(), bucket[j].end());
    }
    return true;
}
#endif

extern "C" int rsl_mlx_moe_prefill_f32(
    rsl_mlx_stream *s, int n_tok, int d_model, int d_ff, int top_k, const int *perm,
    const int *combine, const float *wts, int n_groups, const int *g_first,
    const int *g_rows, const void *const *wg, const void *const *wu, int kgu,
    const void *const *wd, int kd, int sh_d_ff, const void *wg_s, const void *wu_s,
    int kgu_s, const void *wd_s, int kd_s, const float *shared_scale, int act,
    const void *wg_base, const void *wu_base, const void *wd_base,
    unsigned long long stride_gu, unsigned long long stride_d, const int *g_exp, int n_exp) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || n_tok <= 0 || d_model <= 0 || (d_model % 4) != 0 || d_ff <= 0
        || top_k <= 0 || perm == nullptr || combine == nullptr || wts == nullptr
        || n_groups <= 0 || g_first == nullptr || g_rows == nullptr || wg == nullptr
        || wu == nullptr || wd == nullptr) {
        return 0;
    }
    const size_t n = (size_t)n_tok;
    const size_t d = (size_t)d_model;
    const size_t dff = (size_t)d_ff;
    const size_t R = n * (size_t)top_k;
    const size_t hid_elems = n * d;
    const bool shared = sh_d_ff > 0;
    const size_t sff = shared ? (size_t)sh_d_ff : 0;
    // A decode chain open on this stream belongs to its own forward; the residual and the
    // FFN input must be the attention-only block's of this chunk. (An earlier call's buffer
    // is settled first: this one rewrites its slab.)
    if (s->chain_cb != nil || mlx_pf_settle(s) < 0 || s->pf_hid == nil
        || s->pf_hid_elems != hid_elems
        || s->pf_slab == nil || s->pf_ffn_elems != hid_elems) {
        return 0;
    }
    if ((long)R * (long)d > 0x7fffffffL || (long)R * (long)dff > 0x7fffffffL
        || (long)n * (long)sff > 0x7fffffffL) {
        return 0;
    }
    if (shared && (wg_s == nullptr || wu_s == nullptr || wd_s == nullptr)) return 0;
    // The groups tile the sorted rows [0, R) in order.
    {
        long next = 0;
        for (int i = 0; i < n_groups; ++i) {
            if (g_first[i] != next || g_rows[i] <= 0) return 0;
            next += g_rows[i];
        }
        if (next != (long)R) return 0;
    }
    id<MTLDevice> dev = s->device;
    // Every format / K and base pipeline before anything is encoded (mlx_enc_mm then cannot
    // fail: the fast GEMM where it applies, else this base pipeline).
    auto takes = [&](int code, int K) {
        int align = 0;
        NSString *nm = mlx_block_matvec_kernel(code, &align);
        return nm != nil && align > 0 && (K % align) == 0 && mlx_pipeline(dev, nm) != nil;
    };
    if (!takes(kgu, d_model) || !takes(kd, d_ff)) return 0;
    if (shared && (!takes(kgu_s, d_model) || !takes(kd_s, sh_d_ff))) return 0;
    id<MTLComputePipelineState> pso_act = mlx_pipeline(
        dev, (act & 1) ? @"rsl_mlx_gelu_mul_f32_kernel" : @"rsl_mlx_silu_mul_f32_kernel");
    id<MTLComputePipelineState> pso_gat = mlx_pipeline(dev, @"rsl_mlx_gather_rows_f32_kernel");
    id<MTLComputePipelineState> pso_comb =
        mlx_pipeline(dev, @"rsl_mlx_moe_combine_rows_f32_kernel");
    if (pso_act == nil || pso_gat == nil || pso_comb == nil) return 0;  // error latched
    const double t_start = mlx_prof_on() ? mlx_now_s() : 0.0;
    @autoreleasepool {
        // Unretained: the registry owns every weight buffer (they outlive this call).
        struct W { __unsafe_unretained id<MTLBuffer> b; size_t o; };
        std::vector<W> g((size_t)n_groups), u((size_t)n_groups), dn((size_t)n_groups);
        for (int i = 0; i < n_groups; ++i) {
            g[i].b = mlx_resolve(wg[i], &g[i].o);
            u[i].b = mlx_resolve(wu[i], &u[i].o);
            dn[i].b = mlx_resolve(wd[i], &dn[i].o);
            if (g[i].b == nil || u[i].b == nil || dn[i].b == nil) {
                g_rsl_mlx_errors++;
                return 0;
            }
        }
        W sg{nil, 0}, su{nil, 0}, sd{nil, 0};
        if (shared) {
            sg.b = mlx_resolve(wg_s, &sg.o);
            su.b = mlx_resolve(wu_s, &su.o);
            sd.b = mlx_resolve(wd_s, &sd.o);
            if (sg.b == nil || su.b == nil || sd.b == nil) {
                g_rsl_mlx_errors++;
                return 0;
            }
        }
        // GROUPED: where the routed experts come stacked (every expert of a tensor at one
        // stride inside one buffer) and both GEMMs' fast kernels are on, every expert's gate
        // and up run as ONE launch per tile width, the downs likewise (rsl_mlxf_gemmg<NJ>_*
        // over each expert's rows padded to a multiple of 8: whole 64 x 8NJ tiles, no row
        // masked; each output the per-expert launches' bits). RUSTLLAMA_MLX_MOE_GROUPED=0: a
        // launch per expert and matrix again.
        MlxMoeGrouped gp;
        const bool grouped = mlx_moe_grouped_plan(
            dev, kgu, kd, d_model, d_ff, n_tok, top_k, perm, combine, n_groups, g_first,
            g_rows, wg_base, wu_base, wd_base, stride_gu, stride_d, g_exp, n_exp, &gp);
        // The sorted rows' count: the padded layout's where grouped.
        const size_t Rs = grouped ? gp.Rp : R;
        if ((long)Rs * (long)d > 0x7fffffffL || (long)Rs * (long)dff > 0x7fffffffL) return 0;
        // Slab (floats; every region 16-byte aligned): X [Rs][d] — the gathered input (not
        // grouped: the grouped gate / up read the unsorted input through perm), then (dead
        // once gate / up have read it) the downs — | G, U [Rs][d_ff] | the shared expert's
        // SG, SU [n][sh_d_ff] and SD [n][d] | perm [Rs], combine (ints), wts [R] |
        // shared_scale [n] | the grouped tile table.
        auto r4 = [](size_t v) { return (v + 3) & ~(size_t)3; };
        const size_t off_x = 0;
        const size_t off_g = off_x + r4(Rs * d);
        const size_t off_u = off_g + r4(Rs * dff);
        const size_t off_sg = off_u + r4(Rs * dff);
        const size_t off_su = off_sg + r4(n * sff);
        const size_t off_sd = off_su + r4(n * sff);
        const size_t off_perm = off_sd + (shared ? r4(n * d) : 0);
        const size_t off_comb = off_perm + r4(Rs);
        const size_t off_wts = off_comb + r4(R);
        const size_t off_ss = off_wts + r4(R);
        const bool has_ss = shared && shared_scale != nullptr;
        // The grouped tile table (int4 records, 16-byte aligned: every offset is r4'd).
        const size_t off_tab = off_ss + (has_ss ? r4(n) : 0);
        const size_t elems = off_tab + (grouped ? gp.tab.size() : 0);
        if (!mlx_grow_shared(dev, &s->pf_moe, elems * sizeof(float))) {
            g_rsl_mlx_errors++;
            return 0;
        }
        id<MTLBuffer> mo = s->pf_moe;
        id<MTLBuffer> fin = s->pf_slab;
        const size_t off_in = s->pf_ffn_off;
        float *mb = (float *)[mo contents];
        std::memcpy(mb + off_perm, grouped ? gp.perm.data() : perm, Rs * sizeof(int));
        std::memcpy(mb + off_comb, grouped ? gp.combine.data() : combine, R * sizeof(int));
        std::memcpy(mb + off_wts, wts, R * sizeof(float));
        if (has_ss) std::memcpy(mb + off_ss, shared_scale, n * sizeof(float));
        if (grouped) std::memcpy(mb + off_tab, gp.tab.data(), gp.tab.size() * sizeof(int));

        const bool serial = mlx_serial_enc();
        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb == nil ? nil
            : serial  ? [cb computeCommandEncoder]
                      : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (cb == nil || enc == nil) { g_rsl_mlx_errors++; return 0; }
        auto bar = [&]() {
            if (!serial) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        // RSL_MLX_PROF=12: commit + wait at each stage boundary and sum each stage's GPU time
        // (timing only — the prefill block's split).
        static double pst[4] = {0};
        static long pst_n = 0;
        const char *pe = std::getenv("RSL_MLX_PROF");
        const bool psplit = pe != nullptr && pe[0] == '1' && pe[1] == '2';
        auto psp = [&](int st) {
            if (!psplit) return;
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            pst[st] += cb.GPUEndTime - cb.GPUStartTime;
            cb = [s->queue commandBuffer];
            enc = serial ? [cb computeCommandEncoder]
                         : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        };
        // Nothing is committed until the end: a GEMM that cannot be encoded ends the encoder
        // and drops the command buffer (the residual untouched).
        auto decline = [&]() -> int {
            [enc endEncoding];
            return 0;
        };
        auto B = [](size_t off) { return off * sizeof(float); };
        auto act_pass = [&](size_t og, size_t ou, size_t cnt) {
            const int c = (int)cnt;
            [enc setComputePipelineState:pso_act];
            [enc setBuffer:mo offset:B(og) atIndex:0];
            [enc setBuffer:mo offset:B(ou) atIndex:1];
            [enc setBuffer:mo offset:B(og) atIndex:2];
            [enc setBytes:&c length:sizeof(int) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((cnt + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        // A grouped stage: a launch per tile width present (records first[j] .., n[j] of them),
        // z = 0 / 1 the two matrices (w0 / w1 into o0 / o1); `aux` the gate / up's row index
        // (the padded perm; unread by the down). The widths' launches touch different rows: no
        // barrier between them.
        auto enc_grouped = [&](id<MTLComputePipelineState> const *ps, id<MTLBuffer> bw0,
                               size_t ow0, id<MTLBuffer> bw1, size_t ow1, uint64_t stride,
                               id<MTLBuffer> bx, size_t ox, size_t oo0, size_t oo1,
                               size_t oaux, int M, int K, int nz) {
            const int kk = K, mm = M;
            for (int j = 0; j < 8; ++j) {
                if (gp.n[j] == 0) continue;
                [enc setComputePipelineState:ps[j]];
                [enc setBuffer:bw0 offset:ow0 atIndex:0];
                [enc setBuffer:bx offset:B(ox) atIndex:1];
                [enc setBuffer:mo offset:B(oo0) atIndex:2];
                [enc setBytes:&kk length:sizeof(int) atIndex:3];
                [enc setBytes:&mm length:sizeof(int) atIndex:4];
                [enc setBuffer:mo offset:B(off_tab + 4 * (size_t)gp.first[j]) atIndex:5];
                [enc setBuffer:bw1 offset:ow1 atIndex:6];
                [enc setBuffer:mo offset:B(oo1) atIndex:7];
                [enc setBytes:&stride length:sizeof(stride) atIndex:8];
                [enc setBuffer:mo offset:B(oaux) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(M / 64), (NSUInteger)gp.n[j],
                                                      (NSUInteger)nz)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        };
        if (grouped) {
            // 1. Each expert's gate / up over its padded rows, read through perm from the
            //    unsorted input; the shared expert's over every row.
            enc_grouped(gp.p_gu, gp.bg, gp.og, gp.bu, gp.ou, stride_gu, fin, off_in, off_g,
                        off_u, off_perm, d_ff, d_model, 2);
        } else {
            // 1. X = the FFN input's rows in expert order.
            const int d4 = d_model / 4;
            [enc setComputePipelineState:pso_gat];
            [enc setBuffer:fin offset:B(off_in) atIndex:0];
            [enc setBuffer:mo offset:B(off_perm) atIndex:1];
            [enc setBuffer:mo offset:B(off_x) atIndex:2];
            [enc setBytes:&d4 length:sizeof(int) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)d4 + 63) / 64, Rs, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            bar();
            // 2. Each expert's gate / up over its rows; the shared expert's over every row
            //    (it reads the unsorted input).
            for (int i = 0; i < n_groups; ++i) {
                const size_t f = (size_t)g_first[i];
                if (!mlx_enc_mm(enc, dev, kgu, g[i].b, g[i].o, mo, B(off_x + f * d), mo,
                                B(off_g + f * dff), d_ff, d_model, g_rows[i])
                    || !mlx_enc_mm(enc, dev, kgu, u[i].b, u[i].o, mo, B(off_x + f * d), mo,
                                   B(off_u + f * dff), d_ff, d_model, g_rows[i])) {
                    return decline();
                }
            }
        }
        if (shared
            && (!mlx_enc_mm(enc, dev, kgu_s, sg.b, sg.o, fin, B(off_in), mo, B(off_sg),
                            sh_d_ff, d_model, n_tok)
                || !mlx_enc_mm(enc, dev, kgu_s, su.b, su.o, fin, B(off_in), mo, B(off_su),
                               sh_d_ff, d_model, n_tok))) {
            return decline();
        }
        bar();
        psp(0);
        // 3. G = silu(G) * U (GeGLU: gelu_tanh), in place; the shared expert's likewise. (Applied
        //    as the grouped down staged its input instead, it LOST: see rsl_mlx_fast.metal.)
        act_pass(off_g, off_u, Rs * dff);
        if (shared) act_pass(off_sg, off_su, n * sff);
        bar();
        // 4. Each expert's down over its rows, into X's rows (X is dead); the shared
        //    expert's into SD.
        if (grouped) {
            enc_grouped(gp.p_d, gp.bd, gp.od, gp.bd, gp.od, stride_d, mo, off_g, off_x, off_x,
                        0, d_model, d_ff, 1);
        } else {
            for (int i = 0; i < n_groups; ++i) {
                const size_t f = (size_t)g_first[i];
                if (!mlx_enc_mm(enc, dev, kd, dn[i].b, dn[i].o, mo, B(off_g + f * dff), mo,
                                B(off_x + f * d), d_model, d_ff, g_rows[i])) {
                    return decline();
                }
            }
        }
        if (shared && !mlx_enc_mm(enc, dev, kd_s, sd.b, sd.o, mo, B(off_sg), mo, B(off_sd),
                                  d_model, sh_d_ff, n_tok)) {
            return decline();
        }
        bar();
        psp(1);
        // 5. residual += sum_j w_j down_j (+ the gated shared expert).
        {
            struct { int d, top_k, has_shared, has_ss; } p = {d_model, top_k, shared ? 1 : 0,
                                                             has_ss ? 1 : 0};
            [enc setComputePipelineState:pso_comb];
            [enc setBuffer:s->pf_hid offset:0 atIndex:0];
            [enc setBuffer:mo offset:B(off_x) atIndex:1];
            [enc setBuffer:mo offset:B(off_comb) atIndex:2];
            [enc setBuffer:mo offset:B(off_wts) atIndex:3];
            // An absent shared expert / scale binds the slab (never read).
            [enc setBuffer:mo offset:B(shared ? off_sd : 0) atIndex:4];
            [enc setBuffer:mo offset:B(has_ss ? off_ss : 0) atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)d_model + 255) / 256, n, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        const double t_enc = mlx_prof_on() ? mlx_now_s() : 0.0;
        [cb commit];
        s->pf_ffn_elems = 0;
        if (psplit) {
            [cb waitUntilCompleted];
            pst[2] += cb.GPUEndTime - cb.GPUStartTime;
            if (++pst_n % 64 == 0) {
                std::fprintf(stderr, "[mlx-prof] moe prefill stages us/call: gate+up %.0f | "
                             "act+down %.0f | combine %.0f\n", 1e6 * pst[0] / pst_n,
                             1e6 * pst[1] / pst_n, 1e6 * pst[2] / pst_n);
            }
        }
        // Not waited (pf_out): the next layer's block follows it on the queue. Profiling
        // waits, for the GPU time.
        if (mlx_moe_nowait() && !mlx_prof_on()) {
            mlx_pf_defer(s, cb);
            return 1;
        }
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            g_rsl_mlx_errors++;
            s->pf_hid_elems = 0;
            return -1;
        }
        if (mlx_prof_on()) {
            static MlxProf prof;
            mlx_prof_add(prof, "moe prefill", mlx_now_s() - t_start, t_enc - t_start,
                         cb.GPUEndTime - cb.GPUStartTime);
        }
        return 1;
    }
#else
    (void)s; (void)n_tok; (void)d_model; (void)d_ff; (void)top_k; (void)perm; (void)combine;
    (void)wts; (void)n_groups; (void)g_first; (void)g_rows; (void)wg; (void)wu; (void)kgu;
    (void)wd; (void)kd; (void)sh_d_ff; (void)wg_s; (void)wu_s; (void)kgu_s; (void)wd_s;
    (void)kd_s; (void)shared_scale; (void)act; (void)wg_base; (void)wu_base; (void)wd_base;
    (void)stride_gu; (void)stride_d; (void)g_exp; (void)n_exp;
    return 0;
#endif
}

// A MoE layer's PREFILL FFN with the ROUTER AND THE SORT ON THE DEVICE, after an
// attention-only prefill block (d_ff 0) left the chunk's FFN input and the residual on the
// stream: the router logits of every token (rsl_mlx_moe_route_logits_kernel), its picks and
// weights — the decode router's selection code, the CPU router's semantics — and the shared
// gate's sigmoid (rsl_mlx_moe_route_pick_rows_kernel), the rows sorted by expert into the
// grouped path's PADDED layout and its tile table (rsl_mlx_moe_sort_plan_kernel /
// _scatter_kernel: counts, padded starts, the records of each tile width in a fixed region,
// the INDIRECT dispatch arguments), then the grouped expert GEMMs as rsl_mlx_moe_prefill_f32
// runs them — every launch's tile count read off the GPU's own table — the shared expert, one
// SiLU (GeGLU: act bit 0), the combine into the resident residual. Nothing is written by the
// host, so nothing waits: the command buffer is committed and deferred (pf_out) and the next
// layer's block follows it on the queue. The host-routed form fetched the FFN input (a wait
// for the attention), routed and sorted on the CPU and copied the tables in.
// Router rows f32 / f16 (`router_f16` 0 / 1, DEVICE) or a block format (2 + its code: its GEMM
// into the split logits layout, as the decode's; `shgate_f16` likewise); `sel_bias` a DEVICE
// f32 vector (n_exp; null = none); the experts STACKED (expert e at `wg + e * stride_gu`, ...), the grouped GEMMs' fast
// formats; the shared expert as in rsl_mlx_moe_ffn_routed_f32. `dry_run`: check everything
// without the stream's state (nothing encoded). 1 = committed / ok, 0 = declined (nothing
// encoded: the residual and the FFN input intact), -1 = the GPU failed (profiling waits).
extern "C" int rsl_mlx_moe_prefill_routed_f32(
    rsl_mlx_stream *s, int n_tok, int d_model, int n_exp, int top_k, const void *w_router,
    int router_f16, const void *sel_bias, int gating_sigmoid, int norm_topk, float w_scale,
    int d_ff, const void *wg, const void *wu, int kgu, unsigned long long stride_gu,
    const void *wd, int kd, unsigned long long stride_d, int sh_d_ff, const void *wg_s,
    const void *wu_s, int kgu_s, const void *wd_s, int kd_s, const void *w_shgate,
    int shgate_f16, int act, int dry_run) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || n_tok <= 0 || d_model <= 0 || (d_model % 64) != 0 || n_exp <= 0
        || n_exp > 512 || top_k <= 0 || top_k > 16 || top_k > n_exp || d_ff <= 0
        || (d_ff % 64) != 0 || w_router == nullptr || wg == nullptr || wu == nullptr
        || wd == nullptr || stride_gu == 0 || stride_d == 0 || !mlx_moe_grouped_on()
        || !mlxf_gemm64_on()) {
        return 0;
    }
    const bool shared = sh_d_ff > 0;
    if (shared && (wg_s == nullptr || wu_s == nullptr || wd_s == nullptr)) return 0;
    const size_t n = (size_t)n_tok;
    const size_t d = (size_t)d_model;
    const size_t dff = (size_t)d_ff;
    const size_t R = n * (size_t)top_k;
    // Each expert's run pads at most 7 rows.
    const size_t Rs = R + 7 * (size_t)n_exp;
    const size_t sff = shared ? (size_t)sh_d_ff : 0;
    if ((long)Rs * (long)d > 0x7fffffffL || (long)Rs * (long)dff > 0x7fffffffL
        || (long)n * (long)sff > 0x7fffffffL || (long)n * (long)d > 0x7fffffffL) {
        return 0;
    }
    if (!dry_run && (s->chain_cb != nil || s->pf_hid == nil || s->pf_hid_elems != n * d
                     || s->pf_slab == nil || s->pf_ffn_elems != n * d
                     || (s->pf_ffn_off % 4) != 0)) {
        return 0;
    }
    id<MTLDevice> dev = s->device;
    const int fgu = mlxf_fmt_of(kgu), fd = mlxf_fmt_of(kd);
    const long long mask = g_mlxf_mask.load();
    auto gemm_on = [&](int f) { return f >= 0 && ((mask >> (kMlxfGemmBit + f)) & 1) != 0; };
    if (!gemm_on(fgu) || !gemm_on(fd) || (d_model % mlxf_k_align(fgu)) != 0
        || (d_ff % mlxf_k_align(fd)) != 0) {
        return 0;
    }
    // Every tile width's GEMMs: which widths a chunk has is known only on the GPU.
    id<MTLComputePipelineState> p_gu[8], p_d[8];
    for (int j = 0; j < 8; ++j) {
        p_gu[j] = mlxf_grouped_pso(dev, fgu, "gemmg", j + 1);
        p_d[j] = mlxf_grouped_pso(dev, fd, "gemmgs", j + 1);
        if (p_gu[j] == nil || p_d[j] == nil) return 0;
    }
    auto takes = [&](int code, int K) {
        int align = 0;
        NSString *nm = mlx_block_matvec_kernel(code, &align);
        return nm != nil && align > 0 && (K % align) == 0 && mlx_pipeline(dev, nm) != nil;
    };
    if (shared && (!takes(kgu_s, d_model) || !takes(kd_s, sh_d_ff))) return 0;
    const int rcode = mlx_route_block_code(router_f16);
    const int scode = w_shgate != nullptr ? mlx_route_block_code(shgate_f16) : -1;
    const bool blk_route = rcode >= 0 || scode >= 0;
    if ((rcode >= 0 && !takes(rcode, d_model)) || (scode >= 0 && !takes(scode, d_model))) return 0;
    id<MTLComputePipelineState> pso_lg = mlx_pipeline(dev, @"rsl_mlx_moe_route_logits_kernel");
    id<MTLComputePipelineState> pso_pick =
        mlx_pipeline(dev, @"rsl_mlx_moe_route_pick_rows_kernel");
    id<MTLComputePipelineState> pso_plan = mlx_pipeline(dev, @"rsl_mlx_moe_sort_plan_kernel");
    id<MTLComputePipelineState> pso_scat =
        mlx_pipeline(dev, @"rsl_mlx_moe_sort_scatter_kernel");
    id<MTLComputePipelineState> pso_act = mlx_pipeline(
        dev, (act & 1) ? @"rsl_mlx_gelu_mul_f32_kernel" : @"rsl_mlx_silu_mul_f32_kernel");
    id<MTLComputePipelineState> pso_comb =
        mlx_pipeline(dev, @"rsl_mlx_moe_combine_rows_f32_kernel");
    if (pso_lg == nil || pso_pick == nil || pso_plan == nil || pso_scat == nil
        || pso_act == nil || pso_comb == nil || pso_lg.maxTotalThreadsPerThreadgroup < 256
        || pso_pick.maxTotalThreadsPerThreadgroup < 128
        || pso_scat.maxTotalThreadsPerThreadgroup < 256
        || pso_plan.maxTotalThreadsPerThreadgroup < 32) {
        return 0;
    }
    size_t ogu = 0, ou = 0, od = 0, orr = 0, osh = 0, ob = 0;
    id<MTLBuffer> bg = mlx_resolve(wg, &ogu);
    id<MTLBuffer> bu = mlx_resolve(wu, &ou);
    id<MTLBuffer> bd = mlx_resolve(wd, &od);
    id<MTLBuffer> br = mlx_resolve(w_router, &orr);
    id<MTLBuffer> bsh = w_shgate != nullptr ? mlx_resolve(w_shgate, &osh) : nil;
    id<MTLBuffer> bb = sel_bias != nullptr ? mlx_resolve(sel_bias, &ob) : nil;
    if (bg == nil || bu == nil || bd == nil || br == nil || (w_shgate != nullptr && bsh == nil)
        || (sel_bias != nullptr && bb == nil)) {
        return 0;
    }
    const uint64_t ne = (uint64_t)n_exp;
    // (A block-format router's / shared gate's bytes: its matvec reads them as the caller sized.)
    const size_t rbytes = rcode >= 0 ? 0 : d * (router_f16 == 1 ? 2 : 4);
    const size_t shbytes = scode >= 0 ? 0 : d * (shgate_f16 == 1 ? 2 : 4);
    if (ogu + ne * stride_gu > bg.length || ou + ne * stride_gu > bu.length
        || od + ne * stride_d > bd.length || orr + ne * rbytes > br.length
        || (bsh != nil && osh + shbytes > bsh.length)
        || (bb != nil && ob + ne * sizeof(float) > bb.length)) {
        return 0;
    }
    const size_t wag = mlxf_w_align(fgu), wad = mlxf_w_align(fd);
    // The router's float4 / half4 loads: 16-byte rows (d % 64) from a 16-byte base.
    if ((ogu % wag) != 0 || (ou % wag) != 0 || (stride_gu % wag) != 0 || (od % wad) != 0
        || (stride_d % wad) != 0 || (rcode < 0 && (orr % 16) != 0)
        || (bsh != nil && scode < 0 && (osh % 16) != 0) || (ob % 4) != 0) {
        return 0;
    }
    size_t osgu = 0, osu = 0, osd = 0;
    id<MTLBuffer> bsg = nil, bsu = nil, bsd = nil;
    if (shared) {
        bsg = mlx_resolve(wg_s, &osgu);
        bsu = mlx_resolve(wu_s, &osu);
        bsd = mlx_resolve(wd_s, &osd);
        if (bsg == nil || bsu == nil || bsd == nil) return 0;
    }
    if (dry_run) return 1;
    const double t_start = mlx_prof_on() ? mlx_now_s() : 0.0;
    @autoreleasepool {
        // Slab (floats / ints; every region 16-byte aligned): X [Rs][d] (the downs) | G, U
        // [Rs][d_ff] | the shared expert's SG, SU [n][sh_d_ff], SD [n][d] | logits [n][n_exp +
        // has_sh] | ids, wts [R] | ss [n] | perm [Rs] | comb [R] | start [2 n_exp] | the tile
        // records (cap8 width-8 ones, then n_exp of each other width) | the indirect args.
        auto r4 = [](size_t v) { return (v + 3) & ~(size_t)3; };
        const int has_sh = w_shgate != nullptr ? 1 : 0;
        const size_t nr = (size_t)n_exp + (size_t)has_sh;
        const int cap8 = (int)(Rs / 64 + 1);
        const size_t off_x = 0;
        const size_t off_g = off_x + r4(Rs * d);
        const size_t off_u = off_g + r4(Rs * dff);
        const size_t off_sg = off_u + r4(Rs * dff);
        const size_t off_su = off_sg + r4(n * sff);
        const size_t off_sd = off_su + r4(n * sff);
        const size_t off_lg = off_sd + (shared ? r4(n * d) : 0);
        const size_t off_ids = off_lg + r4(n * nr);
        const size_t off_wts = off_ids + r4(R);
        const size_t off_ss = off_wts + r4(R);
        const size_t off_perm = off_ss + r4(n);
        const size_t off_comb = off_perm + r4(Rs);
        const size_t off_st = off_comb + r4(R);
        const size_t off_tab = off_st + r4(2 * (size_t)n_exp);
        const size_t off_args = off_tab + 4 * ((size_t)cap8 + 7 * (size_t)n_exp);
        const size_t elems = off_args + 52;
        if (!mlx_grow_shared(dev, &s->pf_moe, elems * sizeof(float))) {
            g_rsl_mlx_errors++;
            return 0;
        }
        id<MTLBuffer> mo = s->pf_moe;
        id<MTLBuffer> fin = s->pf_slab;
        const size_t off_in = s->pf_ffn_off;
        auto B = [](size_t off) { return off * sizeof(float); };
        const bool serial = mlx_serial_enc();
        id<MTLCommandBuffer> cb = [s->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb == nil ? nil
            : serial  ? [cb computeCommandEncoder]
                      : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (cb == nil || enc == nil) { g_rsl_mlx_errors++; return 0; }
        auto bar = [&]() {
            if (!serial) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        auto decline = [&]() -> int {
            [enc endEncoding];
            return 0;
        };
        // 1. The router's logits; the shared expert's gate / up (they need only the input).
        struct RslRouteRowsHost { int d, n_rows, n_exp, router_f16, sh_f16, n_tok; };
        auto rows_logits = [&](id<MTLBuffer> bw, size_t ow, id<MTLBuffer> bs, size_t os,
                               const RslRouteRowsHost &rr, size_t o) {
            [enc setComputePipelineState:pso_lg];
            [enc setBuffer:fin offset:B(off_in) atIndex:0];
            [enc setBuffer:bw offset:ow atIndex:1];
            [enc setBuffer:bs offset:os atIndex:2];
            [enc setBuffer:mo offset:B(o) atIndex:3];
            [enc setBytes:&rr length:sizeof(rr) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((n + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        if (!blk_route) {
            const RslRouteRowsHost rr = {d_model, (int)nr, n_exp, router_f16 == 1 ? 1 : 0,
                                         shgate_f16 == 1 ? 1 : 0, n_tok};
            rows_logits(br, orr, bsh != nil ? bsh : br, bsh != nil ? osh : orr, rr, off_lg);
        } else {
            // The SPLIT layout: the router's [n][n_exp], then the shared gate's [n] — each
            // through its format's GEMM, or the rows kernel over its rows alone.
            if (rcode >= 0) {
                mlx_enc_mm(enc, dev, rcode, br, orr, fin, B(off_in), mo, B(off_lg), n_exp,
                           d_model, n_tok);
            } else {
                const RslRouteRowsHost rr = {d_model, n_exp, n_exp, router_f16 == 1 ? 1 : 0, 0,
                                             n_tok};
                rows_logits(br, orr, br, orr, rr, off_lg);
            }
            if (bsh != nil) {
                const size_t o_sh = off_lg + n * (size_t)n_exp;
                if (scode >= 0) {
                    mlx_enc_mm(enc, dev, scode, bsh, osh, fin, B(off_in), mo, B(o_sh), 1,
                               d_model, n_tok);
                } else {
                    const RslRouteRowsHost rr = {d_model, 1, 1, shgate_f16 == 1 ? 1 : 0, 0,
                                                 n_tok};
                    rows_logits(bsh, osh, bsh, osh, rr, o_sh);
                }
            }
        }
        if (shared
            && (!mlx_enc_mm(enc, dev, kgu_s, bsg, osgu, fin, B(off_in), mo, B(off_sg), sh_d_ff,
                            d_model, n_tok)
                || !mlx_enc_mm(enc, dev, kgu_s, bsu, osu, fin, B(off_in), mo, B(off_su),
                               sh_d_ff, d_model, n_tok))) {
            return decline();
        }
        bar();
        // 2. The picks, their weights and the shared expert's.
        {
            RslMoeRouteHost rp = {d_model, n_exp, top_k, gating_sigmoid ? 1 : 0,
                                  norm_topk ? 1 : 0, bb != nil ? 1 : 0, router_f16 == 1 ? 1 : 0,
                                  has_sh, shgate_f16 == 1 ? 1 : 0, w_scale, blk_route ? 1 : 0};
            const int nt = n_tok;
            [enc setComputePipelineState:pso_pick];
            [enc setBuffer:mo offset:B(off_lg) atIndex:0];
            [enc setBuffer:(bb != nil ? bb : mo) offset:(bb != nil ? ob : 0) atIndex:1];
            [enc setBuffer:mo offset:B(off_ids) atIndex:2];
            [enc setBuffer:mo offset:B(off_wts) atIndex:3];
            [enc setBuffer:mo offset:B(off_ss) atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc setBytes:&nt length:sizeof(int) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((n + 3) / 4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        bar();
        // 3. The sort's plan, then its scatter.
        struct { int n_exp, R, cap8, m_gu, m_d, dff; } sp = {
            n_exp, (int)R, cap8, d_ff / 64, d_model / 64, d_ff};
        {
            [enc setComputePipelineState:pso_plan];
            [enc setBuffer:mo offset:B(off_ids) atIndex:0];
            [enc setBuffer:mo offset:B(off_st) atIndex:1];
            [enc setBuffer:mo offset:B(off_tab) atIndex:2];
            [enc setBuffer:mo offset:B(off_args) atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            const NSUInteger tpg =
                std::min<NSUInteger>(1024, pso_plan.maxTotalThreadsPerThreadgroup) & ~(NSUInteger)31;
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        }
        bar();
        {
            const int tk = top_k;
            [enc setComputePipelineState:pso_scat];
            [enc setBuffer:mo offset:B(off_ids) atIndex:0];
            [enc setBuffer:mo offset:B(off_st) atIndex:1];
            [enc setBuffer:mo offset:B(off_perm) atIndex:2];
            [enc setBuffer:mo offset:B(off_comb) atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc setBytes:&tk length:sizeof(int) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_exp + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // A new encoder: the launches below read their grid sizes from the args the plan
        // wrote (an encoder boundary orders the indirect-argument reads after those writes).
        [enc endEncoding];
        enc = serial ? [cb computeCommandEncoder]
                     : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (enc == nil) { g_rsl_mlx_errors++; return 0; }
        // A grouped stage: a launch per tile width, its threadgroups read off the plan's args
        // (`args_base` + 3 (NJ - 1)); records of width NJ from region `first(NJ)`.
        auto region = [&](int j) -> size_t {
            return j == 7 ? 0 : (size_t)cap8 + (size_t)j * (size_t)n_exp;
        };
        auto enc_grouped = [&](id<MTLComputePipelineState> const *ps, id<MTLBuffer> bw0,
                               size_t ow0, id<MTLBuffer> bw1, size_t ow1, uint64_t stride,
                               id<MTLBuffer> bx, size_t ox, size_t oo0, size_t oo1,
                               size_t oaux, int M, int K, size_t args_base) {
            const int kk = K, mm = M;
            for (int j = 0; j < 8; ++j) {
                [enc setComputePipelineState:ps[j]];
                [enc setBuffer:bw0 offset:ow0 atIndex:0];
                [enc setBuffer:bx offset:B(ox) atIndex:1];
                [enc setBuffer:mo offset:B(oo0) atIndex:2];
                [enc setBytes:&kk length:sizeof(int) atIndex:3];
                [enc setBytes:&mm length:sizeof(int) atIndex:4];
                [enc setBuffer:mo offset:B(off_tab + 4 * region(j)) atIndex:5];
                [enc setBuffer:bw1 offset:ow1 atIndex:6];
                [enc setBuffer:mo offset:B(oo1) atIndex:7];
                [enc setBytes:&stride length:sizeof(stride) atIndex:8];
                [enc setBuffer:mo offset:B(oaux) atIndex:9];
                [enc dispatchThreadgroupsWithIndirectBuffer:mo
                                       indirectBufferOffset:B(off_args + args_base + 3 * (size_t)j)
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        };
        // 4. Every expert's gate / up over its padded rows, read through perm from the
        //    unsorted input.
        enc_grouped(p_gu, bg, ogu, bu, ou, stride_gu, fin, off_in, off_g, off_u, off_perm,
                    d_ff, d_model, 0);
        bar();
        // 5. G = act(G) * U over the padded rows (the plan's count); the shared expert's.
        {
            const int c = (int)(Rs * dff);
            [enc setComputePipelineState:pso_act];
            [enc setBuffer:mo offset:B(off_g) atIndex:0];
            [enc setBuffer:mo offset:B(off_u) atIndex:1];
            [enc setBuffer:mo offset:B(off_g) atIndex:2];
            [enc setBytes:&c length:sizeof(int) atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:mo
                                   indirectBufferOffset:B(off_args + 48)
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (shared) {
                const int cs = (int)(n * sff);
                [enc setBuffer:mo offset:B(off_sg) atIndex:0];
                [enc setBuffer:mo offset:B(off_su) atIndex:1];
                [enc setBuffer:mo offset:B(off_sg) atIndex:2];
                [enc setBytes:&cs length:sizeof(int) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cs + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        bar();
        // 6. Every expert's down over its rows, into X; the shared expert's into SD.
        enc_grouped(p_d, bd, od, bd, od, stride_d, mo, off_g, off_x, off_x, 0, d_model, d_ff,
                    24);
        if (shared && !mlx_enc_mm(enc, dev, kd_s, bsd, osd, mo, B(off_sg), mo, B(off_sd),
                                  d_model, sh_d_ff, n_tok)) {
            return decline();
        }
        bar();
        // 7. residual += sum_j w_j down_j (+ the shared expert, at ss[t] where gated).
        {
            struct { int d, top_k, has_shared, has_ss; } p = {d_model, top_k, shared ? 1 : 0,
                                                             (shared && has_sh) ? 1 : 0};
            [enc setComputePipelineState:pso_comb];
            [enc setBuffer:s->pf_hid offset:0 atIndex:0];
            [enc setBuffer:mo offset:B(off_x) atIndex:1];
            [enc setBuffer:mo offset:B(off_comb) atIndex:2];
            [enc setBuffer:mo offset:B(off_wts) atIndex:3];
            [enc setBuffer:mo offset:B(shared ? off_sd : 0) atIndex:4];
            [enc setBuffer:mo offset:B(off_ss) atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)d_model + 255) / 256, n, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        const double t_enc = mlx_prof_on() ? mlx_now_s() : 0.0;
        [cb commit];
        s->pf_ffn_elems = 0;
        if (!mlx_prof_on()) {
            mlx_pf_defer(s, cb);
            return 1;
        }
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            g_rsl_mlx_errors++;
            s->pf_hid_elems = 0;
            return -1;
        }
        static MlxProf prof;
        mlx_prof_add(prof, "moe prefill routed", mlx_now_s() - t_start, t_enc - t_start,
                     cb.GPUEndTime - cb.GPUStartTime);
        return 1;
    }
#else
    (void)s; (void)n_tok; (void)d_model; (void)n_exp; (void)top_k; (void)w_router;
    (void)router_f16; (void)sel_bias; (void)gating_sigmoid; (void)norm_topk; (void)w_scale;
    (void)d_ff; (void)wg; (void)wu; (void)kgu; (void)stride_gu; (void)wd; (void)kd;
    (void)stride_d; (void)sh_d_ff; (void)wg_s; (void)wu_s; (void)kgu_s; (void)wd_s; (void)kd_s;
    (void)w_shgate; (void)shgate_f16; (void)act; (void)dry_run;
    return 0;
#endif
}

// ===========================================================================
// The hybrid (Gated DeltaNet + gated attention: qwen35) device forward's ops
// ===========================================================================
//
// rustllama-models llama_arch/hybrid_mlx.rs runs the layer sequence shared with the CUDA
// and SYCL forwards (llama_arch/hybrid_ops.rs) over these: every op of a forward is
// ENCODED into one command buffer (rsl_mlx_hyb_begin), and rsl_mlx_hyb_end commits it and
// waits once — the per-op path's commit + wait an op was the cost the decode block
// removed for dense layers. The encoder is CONCURRENT: every dispatch takes a buffer
// barrier first (mlxh_bar) but those inside a group (rsl_mlx_hyb_group: the in-proj / q-k-v
// matvecs, gate and up — one input, outputs apart). On the serial encoder each of them
// waited for the one before: Qwen3.5-4B Q4_K_S on an M4, pp512 1438 -> 1413 ms, decode
// 31.7 -> 32.0 tok/s (`RUSTLLAMA_MLX_CONCURRENT=0` = serial). The norms, adds, SwiGLU
// product and packed matvecs / GEMMs are the base library's (the fast kernels where their
// mask bits are on); the hybrid's own kernels are rsl_mlx_hyb.metal's, a library build.rs
// compiles tolerantly. Every pointer is a registered buffer's (an interior address resolves
// to buffer + offset). Each op returns 0 = encoded, -1 = declined or failed (the Rust side
// ends the forward and the host runs it). `doctor --metal-parity`'s `hyb:dev_mlx` probe
// grades these before the forward is enabled.

#if RSL_MLX_HAVE_METAL
static MlxOptLib g_mlxh_lib(rsl_mlx_hyb_metallib, rsl_mlx_hyb_metallib_len, "hybrid");

static const char *const k_mlxh_kernels[] = {
    "rsl_mlxh_conv_silu",     "rsl_mlxh_delta_rule_64", "rsl_mlxh_delta_rule_128",
    "rsl_mlxh_gated_rmsnorm", "rsl_mlxh_attn_post",     "rsl_mlxh_attn_gate",
    "rsl_mlxh_attn_f16",
};

// The operand structs of rsl_mlx_hyb.metal (the same layout there).
struct RslHybDeltaP {
    int n, n_v, n_qk, C, VD;
};
struct RslHybPostP {
    int n, nh, nkv, hd, rd, cap, pos0, sst, shs, has_qn, has_kn;
    float eps;
};
struct RslHybAttnP {
    int nh, nkv, hd, cap, pos0;
    float scale;
};

static id<MTLComputePipelineState> mlxh_pso(rsl_mlx_stream *s, const char *name) {
    return g_mlxh_lib.pipeline(s->device, [NSString stringWithUTF8String:name]);
}

// Before a dispatch into a concurrent hyb_enc: a buffer barrier (the next op reads what
// the last wrote), except between the dispatches of one group (independent matvecs off one
// input: the in-proj / q-k-v projections, gate and up).
static void mlxh_bar(rsl_mlx_stream *s) {
    if (!s->hyb_conc || s->hyb_grp == 2) return;
    if (s->hyb_grp == 1) s->hyb_grp = 2;
    [s->hyb_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

// One dispatch into the forward's open encoder; false where there is none, no pipeline,
// or the pipeline takes fewer threads a threadgroup.
static bool mlxh_dispatch(rsl_mlx_stream *s, id<MTLComputePipelineState> pso, MTLSize grid,
                          MTLSize tpg, MlxBindBlock bind) {
    if (s == nullptr || s->hyb_enc == nil || pso == nil) return false;
    if (pso.maxTotalThreadsPerThreadgroup < tpg.width * tpg.height * tpg.depth) return false;
    if (grid.width == 0 || grid.height == 0 || grid.depth == 0) return true;
    mlxh_bar(s);
    [s->hyb_enc setComputePipelineState:pso];
    bind(s->hyb_enc);
    [s->hyb_enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
    return true;
}

// `ptr`'s buffer and offset into `var` / `var_o`; -1 from the op where no registered
// buffer holds it.
#define MLXH_RES(var, ptr)                         \
    size_t var##_o = 0;                            \
    id<MTLBuffer> var = mlx_resolve((ptr), &var##_o); \
    if (var == nil) return -1;
#endif

extern "C" int rsl_mlx_hyb_available(rsl_mlx_stream *s) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr) return 0;
    @autoreleasepool {
        for (const char *k : k_mlxh_kernels)
            if (mlxh_pso(s, k) == nil) return 0;
        return 1;
    }
#else
    (void)s;
    return 0;
#endif
}

extern "C" int rsl_mlx_hyb_begin(rsl_mlx_stream *s) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || s->hyb_cb != nil) return -1;
    @autoreleasepool {
        // Concurrent unless RUSTLLAMA_MLX_CONCURRENT=0 (as the decode block): a serial
        // encoder drains the GPU between every two dispatches touching one buffer, and
        // every op here does — the in-proj group's four matvecs (two of them 32 rows) ran
        // one after another.
        static const bool serial = [] {
            const char *e = std::getenv("RUSTLLAMA_MLX_CONCURRENT");
            return e && *e == '0';
        }();
        s->hyb_cb = [s->queue commandBuffer];
        s->hyb_enc = s->hyb_cb == nil ? nil
                     : serial ? [s->hyb_cb computeCommandEncoder]
                              : [s->hyb_cb computeCommandEncoderWithDispatchType:
                                               MTLDispatchTypeConcurrent];
        s->hyb_conc = serial ? 0 : 1;
        s->hyb_grp = 0;
        if (s->hyb_enc == nil) {
            s->hyb_cb = nil;
            return -1;
        }
        return 0;
    }
#else
    (void)s;
    return -1;
#endif
}

// Commit what the forward encoded and wait for it (also after a failed op: whatever was
// encoded runs to the end before the host reads or reuses anything). 0 = it ran, -1 = the
// GPU failed (latched) or no forward was open.
extern "C" int rsl_mlx_hyb_end(rsl_mlx_stream *s) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || s->hyb_cb == nil) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = s->hyb_cb;
        [s->hyb_enc endEncoding];
        s->hyb_enc = nil;
        s->hyb_cb = nil;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            g_rsl_mlx_errors++;
            return -1;
        }
        return 0;
    }
#else
    (void)s;
    return -1;
#endif
}

// y = rmsnorm(x) w over n rows of d; with `branch`: x += branch first (y may be branch).
extern "C" int rsl_mlx_hyb_rmsnorm(rsl_mlx_stream *s, float *x, const float *branch,
                                   const float *w, float *y, int n, int d, float eps) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || x == nullptr || w == nullptr || y == nullptr || n <= 0 || d <= 0)
        return -1;
    @autoreleasepool {
        MLXH_RES(bx, x)
        MLXH_RES(bw, w)
        MLXH_RES(by, y)
        const int dd = d;
        const float ee = eps;
        const MTLSize grid = MTLSizeMake((NSUInteger)n, 1, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        // The float4 kernels (a threadgroup of up to d / 4 threads a row, as the decode and
        // prefill blocks' norms) where every row is 16-byte aligned: a 2560-wide decode row
        // on one 32-lane simdgroup was ~80 loads a lane, twice a layer.
        size_t bb_o = 0;
        id<MTLBuffer> bb = branch != nullptr ? mlx_resolve(branch, &bb_o) : nil;
        if (branch != nullptr && bb == nil) return -1;
        const bool v4 = (d % 4) == 0 && (bx_o % 16) == 0 && (bw_o % 16) == 0 &&
                        (by_o % 16) == 0 && (bb == nil || (bb_o % 16) == 0);
        if (v4) {
            id<MTLComputePipelineState> pso = mlx_pipeline(
                s->device, branch != nullptr ? @"rsl_mlx_add_rmsnorm_v4_f32_kernel"
                                             : @"rsl_mlx_rmsnorm_v4_f32_kernel");
            if (pso != nil) {
                NSUInteger t = ((NSUInteger)(d / 4) + 31) / 32 * 32;
                NSUInteger cap = pso.maxTotalThreadsPerThreadgroup / 32 * 32;
                if (cap > 1024) cap = 1024;
                tpg = MTLSizeMake(t < 32 ? 32 : t > cap ? cap : t, 1, 1);
                if (branch != nullptr) {
                    // hidden += branch; y = rmsnorm(hidden) w (y may be branch: each thread
                    // reads its elements of it before it writes them).
                    return mlxh_dispatch(s, pso, grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
                        [enc setBuffer:bx offset:bx_o atIndex:0];
                        [enc setBuffer:bb offset:bb_o atIndex:1];
                        [enc setBuffer:bw offset:bw_o atIndex:2];
                        [enc setBuffer:by offset:by_o atIndex:3];
                        [enc setBytes:&dd length:sizeof(int) atIndex:4];
                        [enc setBytes:&ee length:sizeof(float) atIndex:5];
                    }) ? 0 : -1;
                }
                return mlxh_dispatch(s, pso, grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:bx offset:bx_o atIndex:0];
                    [enc setBuffer:bw offset:bw_o atIndex:1];
                    [enc setBuffer:by offset:by_o atIndex:2];
                    [enc setBytes:&dd length:sizeof(int) atIndex:3];
                    [enc setBytes:&ee length:sizeof(float) atIndex:4];
                }) ? 0 : -1;
            }
            tpg = MTLSizeMake(32, 1, 1);
        }
        if (branch != nullptr) {
            id<MTLComputePipelineState> pso =
                mlx_pipeline(s->device, @"rsl_mlx_add_rmsnorm_f32_kernel");
            return mlxh_dispatch(s, pso, grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:bx offset:bx_o atIndex:0];
                [enc setBuffer:bb offset:bb_o atIndex:1];
                [enc setBuffer:bw offset:bw_o atIndex:2];
                [enc setBuffer:by offset:by_o atIndex:3];
                [enc setBytes:&dd length:sizeof(int) atIndex:4];
                [enc setBytes:&ee length:sizeof(float) atIndex:5];
            }) ? 0 : -1;
        }
        id<MTLComputePipelineState> pso = mlx_pipeline(s->device, @"rsl_mlx_rmsnorm_f32_kernel");
        return mlxh_dispatch(s, pso, grid, tpg, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:bx offset:bx_o atIndex:0];
            [enc setBuffer:bw offset:bw_o atIndex:1];
            [enc setBuffer:by offset:by_o atIndex:2];
            [enc setBytes:&dd length:sizeof(int) atIndex:3];
            [enc setBytes:&ee length:sizeof(float) atIndex:4];
        }) ? 0 : -1;
    }
#else
    (void)s; (void)x; (void)branch; (void)w; (void)y; (void)n; (void)d; (void)eps;
    return -1;
#endif
}

// dst += src over `len` floats.
extern "C" int rsl_mlx_hyb_add(rsl_mlx_stream *s, float *dst, const float *src, int len) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || dst == nullptr || src == nullptr || len <= 0) return -1;
    @autoreleasepool {
        MLXH_RES(bd, dst)
        MLXH_RES(bs, src)
        const int nn = len;
        id<MTLComputePipelineState> pso = mlx_pipeline(s->device, @"rsl_mlx_add_f32_kernel");
        return mlxh_dispatch(s, pso, MTLSizeMake((NSUInteger)((len + 255) / 256), 1, 1),
                             MTLSizeMake(256, 1, 1), ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:bd offset:bd_o atIndex:0];
            [enc setBuffer:bs offset:bs_o atIndex:1];
            [enc setBytes:&nn length:sizeof(int) atIndex:2];
        }) ? 0 : -1;
    }
#else
    (void)s; (void)dst; (void)src; (void)len;
    return -1;
#endif
}

// out = silu(g) * u over `len` floats (out may be g).
extern "C" int rsl_mlx_hyb_silu_mul(rsl_mlx_stream *s, const float *g, const float *u,
                                    float *out, int len) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || g == nullptr || u == nullptr || out == nullptr || len <= 0) return -1;
    @autoreleasepool {
        MLXH_RES(bg, g)
        MLXH_RES(bu, u)
        MLXH_RES(bo, out)
        const int nn = len;
        id<MTLComputePipelineState> pso = mlx_pipeline(s->device, @"rsl_mlx_silu_mul_f32_kernel");
        return mlxh_dispatch(s, pso, MTLSizeMake((NSUInteger)((len + 255) / 256), 1, 1),
                             MTLSizeMake(256, 1, 1), ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:bg offset:bg_o atIndex:0];
            [enc setBuffer:bu offset:bu_o atIndex:1];
            [enc setBuffer:bo offset:bo_o atIndex:2];
            [enc setBytes:&nn length:sizeof(int) atIndex:3];
        }) ? 0 : -1;
    }
#else
    (void)s; (void)g; (void)u; (void)out; (void)len;
    return -1;
#endif
}

// y[N][M] = W x over N rows of K: W a block-format weight (rsl_formats.h code). One row
// the decode matvec (the fast kernel where its mask bit is on and the offsets suit it),
// more the fast simdgroup GEMM where its bit is on, else the base packed kernel over (M, N)
// threadgroups. -1 for a format or K it does not take.
extern "C" int rsl_mlx_hyb_mm(rsl_mlx_stream *s, const void *w, int code, const float *x,
                              float *y, int M, int K, int N) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || s->hyb_enc == nil || w == nullptr || x == nullptr || y == nullptr)
        return -1;
    @autoreleasepool {
        MLXH_RES(bw, w)
        MLXH_RES(bx, x)
        MLXH_RES(by, y)
        mlxh_bar(s);
        return mlx_enc_mm(s->hyb_enc, s->device, code, bw, bw_o, bx, bx_o, by, by_o, M, K, N)
                   ? 0 : -1;
    }
#else
    (void)s; (void)w; (void)code; (void)x; (void)y; (void)M; (void)K; (void)N;
    return -1;
#endif
}

// Open (on != 0) / close a group: the dispatches until it closes read only what came before
// it and write apart, so no barrier is put between them (the first still takes one).
extern "C" void rsl_mlx_hyb_group(rsl_mlx_stream *s, int on) {
#if RSL_MLX_HAVE_METAL
    if (s != nullptr) s->hyb_grp = on ? 1 : 0;
#else
    (void)s; (void)on;
#endif
}

// The causal depthwise conv + SiLU over n rows of C channels, K (2..5) taps.
extern "C" int rsl_mlx_hyb_conv_silu(rsl_mlx_stream *s, const float *x, const float *w,
                                     float *state, float *out, int n, int C, int K) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || x == nullptr || w == nullptr || state == nullptr || out == nullptr ||
        n <= 0 || C <= 0 || K < 2 || K > 5)
        return -1;
    @autoreleasepool {
        MLXH_RES(bx, x)
        MLXH_RES(bw, w)
        MLXH_RES(bs, state)
        MLXH_RES(bo, out)
        const int nn = n, cc = C, kk = K;
        return mlxh_dispatch(s, mlxh_pso(s, "rsl_mlxh_conv_silu"),
                             MTLSizeMake((NSUInteger)((C + 127) / 128), (NSUInteger)((n + 31) / 32), 1),
                             MTLSizeMake(128, 1, 1), ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:bx offset:bx_o atIndex:0];
            [enc setBuffer:bw offset:bw_o atIndex:1];
            [enc setBuffer:bs offset:bs_o atIndex:2];
            [enc setBuffer:bo offset:bo_o atIndex:3];
            [enc setBytes:&nn length:sizeof(int) atIndex:4];
            [enc setBytes:&cc length:sizeof(int) atIndex:5];
            [enc setBytes:&kk length:sizeof(int) atIndex:6];
        }) ? 0 : -1;
    }
#else
    (void)s; (void)x; (void)w; (void)state; (void)out; (void)n; (void)C; (void)K;
    return -1;
#endif
}

// The gated delta rule a row at a time over n conv'd rows (QK 64 / 128, VD % 32 == 0).
extern "C" int rsl_mlx_hyb_delta_rule(rsl_mlx_stream *s, const float *qkv, const float *alpha,
                                      const float *beta, const float *ssm_a,
                                      const float *dt_bias, float *S, float *o, int n, int n_v,
                                      int n_qk, int QK, int C, int VD) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || qkv == nullptr || alpha == nullptr || beta == nullptr ||
        ssm_a == nullptr || dt_bias == nullptr || S == nullptr || o == nullptr || n <= 0 ||
        n_v <= 0 || n_qk <= 0 || (n_v % n_qk) != 0 || (QK != 64 && QK != 128) || VD <= 0 ||
        (VD % 32) != 0 || C < 2 * n_qk * QK + n_v * VD)
        return -1;
    @autoreleasepool {
        MLXH_RES(bq, qkv)
        MLXH_RES(ba, alpha)
        MLXH_RES(bb, beta)
        MLXH_RES(bA, ssm_a)
        MLXH_RES(bd, dt_bias)
        MLXH_RES(bS, S)
        MLXH_RES(bo, o)
        const RslHybDeltaP p = {n, n_v, n_qk, C, VD};
        return mlxh_dispatch(s, mlxh_pso(s, QK == 128 ? "rsl_mlxh_delta_rule_128"
                                                     : "rsl_mlxh_delta_rule_64"),
                             MTLSizeMake((NSUInteger)n_v, (NSUInteger)(VD / 32), 1),
                             MTLSizeMake(128, 1, 1), ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:bq offset:bq_o atIndex:0];
            [enc setBuffer:ba offset:ba_o atIndex:1];
            [enc setBuffer:bb offset:bb_o atIndex:2];
            [enc setBuffer:bA offset:bA_o atIndex:3];
            [enc setBuffer:bd offset:bd_o atIndex:4];
            [enc setBuffer:bS offset:bS_o atIndex:5];
            [enc setBuffer:bo offset:bo_o atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:7];
        }) ? 0 : -1;
    }
#else
    (void)s; (void)qkv; (void)alpha; (void)beta; (void)ssm_a; (void)dt_bias; (void)S;
    (void)o; (void)n; (void)n_v; (void)n_qk; (void)QK; (void)C; (void)VD;
    return -1;
#endif
}

// o[r] = rmsnorm(o[r]) w silu(z[r]) over `rows` rows of `width`.
extern "C" int rsl_mlx_hyb_gated_rmsnorm(rsl_mlx_stream *s, float *o, const float *z,
                                         const float *w, int rows, int width, float eps) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || o == nullptr || z == nullptr || w == nullptr || rows <= 0 || width <= 0)
        return -1;
    @autoreleasepool {
        MLXH_RES(bo, o)
        MLXH_RES(bz, z)
        MLXH_RES(bw, w)
        const int ww = width;
        const float ee = eps;
        return mlxh_dispatch(s, mlxh_pso(s, "rsl_mlxh_gated_rmsnorm"),
                             MTLSizeMake((NSUInteger)rows, 1, 1), MTLSizeMake(32, 1, 1),
                             ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:bo offset:bo_o atIndex:0];
            [enc setBuffer:bz offset:bz_o atIndex:1];
            [enc setBuffer:bw offset:bw_o atIndex:2];
            [enc setBytes:&ww length:sizeof(int) atIndex:3];
            [enc setBytes:&ee length:sizeof(float) atIndex:4];
        }) ? 0 : -1;
    }
#else
    (void)s; (void)o; (void)z; (void)w; (void)rows; (void)width; (void)eps;
    return -1;
#endif
}

// The gated attention's q / k / v post (see rsl_mlxh_attn_post); qn / kn may be null.
extern "C" int rsl_mlx_hyb_attn_post(rsl_mlx_stream *s, const float *qg, const float *k,
                                     const float *v, const float *qn, const float *kn,
                                     const float *inv, float *q, unsigned short *km,
                                     unsigned short *vm, float *kst, float *vst, int sst,
                                     int shs, int n, int nh, int nkv, int hd, int rd, int cap,
                                     int pos0, float eps) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || qg == nullptr || k == nullptr || v == nullptr || inv == nullptr ||
        q == nullptr || km == nullptr || vm == nullptr || kst == nullptr || vst == nullptr ||
        n <= 0 || nh <= 0 || nkv <= 0 || hd <= 0 || (hd % 32) != 0 || hd > 512 || rd < 0 ||
        rd > hd || (rd % 2) != 0 || cap < pos0 + n)
        return -1;
    @autoreleasepool {
        MLXH_RES(bqg, qg)
        MLXH_RES(bk, k)
        MLXH_RES(bv, v)
        MLXH_RES(bi, inv)
        MLXH_RES(bq, q)
        MLXH_RES(bkm, km)
        MLXH_RES(bvm, vm)
        MLXH_RES(bks, kst)
        MLXH_RES(bvs, vst)
        // A missing head norm binds `qg` in its place (never read: has_* = 0).
        MLXH_RES(bqn, qn != nullptr ? qn : qg)
        MLXH_RES(bkn, kn != nullptr ? kn : qg)
        const RslHybPostP p = {n,   nh,   nkv, hd,  rd, cap, pos0, sst, shs,
                               qn != nullptr ? 1 : 0, kn != nullptr ? 1 : 0, eps};
        return mlxh_dispatch(s, mlxh_pso(s, "rsl_mlxh_attn_post"),
                             MTLSizeMake((NSUInteger)(nh + nkv), (NSUInteger)n, 1),
                             MTLSizeMake((NSUInteger)hd, 1, 1), ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:bqg offset:bqg_o atIndex:0];
            [enc setBuffer:bk offset:bk_o atIndex:1];
            [enc setBuffer:bv offset:bv_o atIndex:2];
            [enc setBuffer:bqn offset:bqn_o atIndex:3];
            [enc setBuffer:bkn offset:bkn_o atIndex:4];
            [enc setBuffer:bi offset:bi_o atIndex:5];
            [enc setBuffer:bq offset:bq_o atIndex:6];
            [enc setBuffer:bkm offset:bkm_o atIndex:7];
            [enc setBuffer:bvm offset:bvm_o atIndex:8];
            [enc setBuffer:bks offset:bks_o atIndex:9];
            [enc setBuffer:bvs offset:bvs_o atIndex:10];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
        }) ? 0 : -1;
    }
#else
    (void)s; (void)qg; (void)k; (void)v; (void)qn; (void)kn; (void)inv; (void)q; (void)km;
    (void)vm; (void)kst; (void)vst; (void)sst; (void)shs; (void)n; (void)nh; (void)nkv;
    (void)hd; (void)rd; (void)cap; (void)pos0; (void)eps;
    return -1;
#endif
}

// Causal attention of n rows at pos0 over the f16 mirrors (see rsl_mlxh_attn_f16).
extern "C" int rsl_mlx_hyb_attn(rsl_mlx_stream *s, const float *q, const unsigned short *km,
                                const unsigned short *vm, float *out, int nh, int nkv, int hd,
                                int cap, int pos0, int n) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || q == nullptr || km == nullptr || vm == nullptr || out == nullptr ||
        n <= 0 || nh <= 0 || nkv <= 0 || (nh % nkv) != 0 || hd <= 0 || (hd % 32) != 0 ||
        hd > 512 || cap < pos0 + n)
        return -1;
    @autoreleasepool {
        MLXH_RES(bq, q)
        MLXH_RES(bkm, km)
        MLXH_RES(bvm, vm)
        MLXH_RES(bo, out)
        if ((bkm_o % 8) != 0) return -1;  // half4 loads
        // A decode row: the decode blocks' split-KV GQA kernel over the same f16 head-major
        // mirrors (~64 keys a split, a combine pass). The kernel below is a simdgroup a (q
        // head, row) walking every key: a 16-threadgroup grid in decode, ~1 ms a layer at
        // depth 512 (Qwen3.5-4B decode 30.2 tok/s at depth 16, 24.3 at 512).
        if (n == 1 && (hd == 64 || hd == 128 || hd == 256) && nh / nkv <= 8 &&
            s->hyb_enc != nil) {
            const NSUInteger need = (NSUInteger)(mlx_fd_part_elems(nh, hd) * sizeof(float));
            if (s->hyb_part == nil || s->hyb_part.length < need) {
                s->hyb_part = [s->device newBufferWithLength:need
                                                     options:MTLResourceStorageModePrivate];
                if (s->hyb_part == nil) return -1;
            }
            mlxh_bar(s);
            return mlx_encode_flash_decode_f32(s->hyb_enc, s->device, bq, bq_o, bkm, bkm_o,
                                               bvm, bvm_o, bo, bo_o, s->hyb_part, 0, nh, nkv,
                                               hd, cap, pos0 + 1, 0, 0.0f, s->hyb_conc != 0,
                                               true)
                       ? 0
                       : -1;
        }
        // Two rows or more: the prefill blocks' tiled kernels over the same mirrors (head
        // widths 64 / 128 / 256). The kernel below, a lane a key, ran a 512-row layer of
        // Qwen3.5-4B (width 256, 16 q / 4 kv heads) in 9.4 ms; the quad-split kernel 1.4.
        if (n > 1 && s->hyb_enc != nil && (hd == 64 || hd == 128 || hd == 256)) {
            MlxFlashTile tiled;
            const bool al = ((bq_o | bo_o) % 16) == 0 && ((bkm_o | bvm_o) % 8) == 0;
            id<MTLComputePipelineState> pso =
                mlx_flash_prefill_pso(s->device, hd, al, &tiled, true, n, pos0);
            if (pso != nil && tiled.threads > 0) {
                mlxh_bar(s);
                mlx_encode_flash_prefill_f32(s->hyb_enc, pso, tiled, bq, bq_o, bkm, bkm_o, bvm,
                                             bvm_o, bo, bo_o, nh, nkv, hd, cap, pos0, n, 0,
                                             0.0f);
                return 0;
            }
        }
        const RslHybAttnP p = {nh, nkv, hd, cap, pos0, 1.0f / std::sqrt((float)hd)};
        return mlxh_dispatch(s, mlxh_pso(s, "rsl_mlxh_attn_f16"),
                             MTLSizeMake((NSUInteger)nh, (NSUInteger)n, 1), MTLSizeMake(32, 1, 1),
                             ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:bq offset:bq_o atIndex:0];
            [enc setBuffer:bkm offset:bkm_o atIndex:1];
            [enc setBuffer:bvm offset:bvm_o atIndex:2];
            [enc setBuffer:bo offset:bo_o atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
        }) ? 0 : -1;
    }
#else
    (void)s; (void)q; (void)km; (void)vm; (void)out; (void)nh; (void)nkv; (void)hd; (void)cap;
    (void)pos0; (void)n;
    return -1;
#endif
}

// a *= sigmoid(gate) over n rows of nh heads of hd, the gate the second half of each `qg`
// head.
extern "C" int rsl_mlx_hyb_attn_gate(rsl_mlx_stream *s, float *a, const float *qg, int n,
                                     int nh, int hd) {
#if RSL_MLX_HAVE_METAL
    if (s == nullptr || a == nullptr || qg == nullptr || n <= 0 || nh <= 0 || hd <= 0)
        return -1;
    @autoreleasepool {
        MLXH_RES(ba, a)
        MLXH_RES(bg, qg)
        const int total = n * nh * hd, hh = hd;
        return mlxh_dispatch(s, mlxh_pso(s, "rsl_mlxh_attn_gate"),
                             MTLSizeMake((NSUInteger)((total + 255) / 256), 1, 1),
                             MTLSizeMake(256, 1, 1), ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:ba offset:ba_o atIndex:0];
            [enc setBuffer:bg offset:bg_o atIndex:1];
            [enc setBytes:&total length:sizeof(int) atIndex:2];
            [enc setBytes:&hh length:sizeof(int) atIndex:3];
        }) ? 0 : -1;
    }
#else
    (void)s; (void)a; (void)qg; (void)n; (void)nh; (void)hd;
    return -1;
#endif
}
