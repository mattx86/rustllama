/* C ABI surface for rustllama's macOS Apple-Metal / MLX kernels
 * (see mlx/rsl_mlx.mm). Mirrors the extern-"C" shim style of the CUDA
 * crate's rsl_cuda.h and the SYCL crate's rsl_kernels.h.
 *
 * DESIGN: Apple Silicon (aarch64-apple-darwin) is the only host with a
 * real Metal GPU + MLX; everywhere else (Windows, Linux, and Intel macOS
 * — which has no MLX Metal GPU path) these symbols come from a no-op stub
 * so the crate links and rsl_mlx_device_count() reports 0 devices → the
 * engine runs on CPU / SYCL / CUDA. See build.rs.
 *
 * KEEP IN SYNC with mlx/rsl_mlx.def, the `extern "C"` block in src/lib.rs,
 * and the entry points in mlx/rsl_mlx.mm. */
#ifndef RSL_MLX_H
#define RSL_MLX_H

#ifdef __cplusplus
extern "C" {
#endif

/* Number of usable Metal GPU devices exposed through MLX (0 on failure /
 * non-Apple-Silicon). On Apple Silicon this is normally 1 (the unified
 * SoC GPU); Mac Pro / eGPU multi-GPU is out of scope for v1. */
int rsl_mlx_device_count(void);

/* Fill device `idx`'s name/total-mem + Metal registryID + 16-byte UUID
 * (uuid/registry_id may be null; zeroed when unknown). Returns 0 on
 * success, -1 if the device query fails.
 *
 * Metal has no CUDA-style 16-byte device UUID; the stable driver-invariant
 * identifier is MTLDevice.registryID (a uint64_t from the IO registry).
 * Phase 1 also synthesizes a 16-byte `uuid` (e.g. registryID || name hash)
 * so rustllama_tuner::system_fingerprint() can dedup this GPU across
 * backends the same way it does SYCL/CUDA UUIDs. */
int rsl_mlx_device_info(int idx, char *name, int name_cap,
                        unsigned long long *total_mem,
                        unsigned long long *registry_id,
                        unsigned char *uuid);

/* y = x * rsqrt(mean(x^2) + eps) * w, per row of length `d`. */
int rsl_mlx_rmsnorm_f32(const float *x, const float *w, float *y,
                        int n_rows, int d, float eps);

/* out[m] = sum_k W[m*k_dim + k] * x[k]  (row-major W, m_rows x k_dim). */
int rsl_mlx_matvec_f32(const float *W, const float *x, float *out,
                       int m_rows, int k_dim);

/* P17: Gated-DeltaNet chunked-prefill recurrence over all V-heads (host-copy,
 * f32). q/k [H*T*QK], v [H*T*VD], g/beta [H*T], state [H*QK*VD] in/out,
 * out [H*T*VD]. chunk_len 0 => 64. Returns 0 on success. */
int rsl_mlx_delta_net_chunk_f32(const float *q, const float *k, const float *v,
                                const float *g, const float *beta, float *state,
                                float *out, int n_heads, int seq_len,
                                int head_qk_dim, int head_v_dim, int chunk_len);

/* ============================================================
 * Device-resident path (streams + device buffers)
 * ============================================================
 * The MLX analogue of the CUDA crate's stream model: a stream owns a
 * device + a Metal command queue (and/or an MLX stream). Because Apple
 * Silicon is UNIFIED-MEMORY, a "device buffer" is a MTLBuffer with
 * StorageModeShared that is ALSO host-addressable (unlike CUDA device
 * memory) — so on Apple the H2D/D2H copies can degenerate to no-ops /
 * zero-copy wraps in Phase 1. The surface still mirrors CUDA's so the
 * host-orchestrated dispatch (MlxMatvecCache) is identical shape. */

typedef struct rsl_mlx_stream rsl_mlx_stream;

/* Create a stream bound to device `device_index`. NULL on failure. */
rsl_mlx_stream *rsl_mlx_stream_create(int device_index);
void rsl_mlx_stream_destroy(rsl_mlx_stream *s);

/* Allocate `n_bytes` of device memory and copy from host `src`. Returns a
 * device pointer (a MTLBuffer contents pointer on Apple), or NULL on
 * failure. Free with rsl_mlx_free. `src` may be NULL to allocate
 * uninitialized. */
void *rsl_mlx_malloc_from_host(rsl_mlx_stream *s, const void *src,
                               unsigned long long n_bytes);
void *rsl_mlx_malloc_device(rsl_mlx_stream *s, unsigned long long n_bytes);
void rsl_mlx_free(rsl_mlx_stream *s, void *dev_ptr);
/* Wrap host bytes [ptr, ptr+len) of a mapped file [map_base, map_base+map_len) as a
 * no-copy device buffer (the whole mapping, or a maxBufferLength window from ptr's page).
 * `release(keepalive)` runs when the buffer is deallocated (or at once on failure).
 * Returns the wrap's base (free with rsl_mlx_free), its length in *out_len; NULL on
 * failure. */
void *rsl_mlx_wrap_host(rsl_mlx_stream *s, const void *map_base, unsigned long long map_len,
                        const void *ptr, unsigned long long len, void *keepalive,
                        void (*release)(void *), unsigned long long *out_len);

/* `n_bytes` of fresh anonymous pages bound in place as a no-copy device buffer (zero
 * until written); the host K/V slabs the Metal blocks attend over on unified memory.
 * Free with rsl_mlx_free. NULL off Apple or on failure. */
void *rsl_mlx_host_alloc(int device_index, unsigned long long n_bytes);

/* Host<->device copies on the stream (blocking). Return 0 on success.
 * On unified memory these are memcpy (or a no-op when the pointer already
 * aliases host memory). */
int rsl_mlx_memcpy_h2d(rsl_mlx_stream *s, void *dst_dev, const void *src_host,
                       unsigned long long n_bytes);
int rsl_mlx_memcpy_d2h(rsl_mlx_stream *s, void *dst_host, const void *src_dev,
                       unsigned long long n_bytes);

/* PrismML PTQ1_0 (Bonsai ternary) packed matvec. Block layout 28 B / 128
 * weights: { qs:[u8;24], qh:[u8;2], d:f16 }. K must be a multiple of 128.
 * All pointers are DEVICE pointers. `w_bytes` = M*(K/128)*28 bytes.
 * out[m] = sum_blocks d * sum_trits (trit-1)*x.  Returns 0 on success. */
int rsl_mlx_matvec_ptq1_0_packed_f32(rsl_mlx_stream *s, const void *w_bytes_dev,
                                     const float *x_dev, float *out_dev,
                                     int M, int K);
int rsl_mlx_matvec_ptq1_0_packed_f32_batched(rsl_mlx_stream *s,
                                             const void *w_bytes_dev,
                                             const float *x_dev, float *out_dev,
                                             int M, int K, int N);

/* Blockwise Prism Hadamard: out = WHT(signs*x)/sqrt(block) per block-sized
 * span. `block` a power of two <= 4096 dividing n_elems. Device pointers.
 * Returns 0 on success. */
int rsl_mlx_hadamard_forward(rsl_mlx_stream *s, const float *x_dev,
                             const float *signs_dev, float *out_dev,
                             int n_elems, int block);

/* B2 (Kindi rmsfold): device-resident RMSNorm on device pointers —
 * y[r,i] = x[r,i]*rsqrt(mean(x_row^2)+eps)*w[i]. Reuses the rmsnorm kernel but
 * on caller buffers (no alloc/copy) so the result stays resident. Returns 0. */
int rsl_mlx_rmsnorm_dev(rsl_mlx_stream *s, const float *x_dev,
                        const float *w_dev, float *y_dev,
                        int n_rows, int d, float eps);

/* Packed-quant matvecs (device pointers; byte-exact ports of the CPU
 * reference impls, matched by doctor parity harnesses). Single: `x`=[K],
 * `out`=[M]; batched: `x`=[N,K], `out`=[N,M]. Return 0 on success. K must
 * be a multiple of the format's block width:
 *   Q5_K,Q2_K,Q8_K,Q3_K,IQ4_XS,IQ2_xxs/xs/s,IQ3_xxs/s,IQ1_s/m: 256
 *   Q4_K,Q6_K: 256; Q8_0/Q4_0/Q5_0/Q4_1/Q5_1/IQ4_NL/MXFP4/6/8: 32
 *   NVFP4: 16; PTQ1_0/PQ2_0: 128
 * Block bytes/super-block: Q8_0 34, Q4_K 144, Q6_K 210, Q5_K 176, Q2_K 84,
 *   Q8_K 292, Q4_0 18, Q5_0 22, Q4_1 20, Q5_1 24, IQ4_NL 18, IQ4_XS 136,
 *   IQ2_XXS 66, IQ2_XS 74, IQ2_S 82, IQ3_XXS 98, IQ3_S 110, IQ1_S 50,
 *   IQ1_M 56, NVFP4 9, MXFP4 17, MXFP6 25, MXFP8 33, Q3_K 110, PQ2_0 34. */
#define RSL_MLX_DECL_PACKED(NAME)                                             \
    int rsl_mlx_##NAME(rsl_mlx_stream *s, const void *w_bytes,               \
                       const float *x, float *out, int M, int K);            \
    int rsl_mlx_##NAME##_batched(rsl_mlx_stream *s, const void *w_bytes,     \
                                 const float *x, float *out, int M, int K,   \
                                 int N);
RSL_MLX_DECL_PACKED(matvec_q8_0_packed_f32)
RSL_MLX_DECL_PACKED(matvec_q4_k_packed_f32)
RSL_MLX_DECL_PACKED(matvec_q6_k_packed_f32)
RSL_MLX_DECL_PACKED(matvec_q5_k_packed_f32)
RSL_MLX_DECL_PACKED(matvec_q2_k_packed_f32)
RSL_MLX_DECL_PACKED(matvec_q8_k_packed_f32)
RSL_MLX_DECL_PACKED(matvec_q4_0_packed_f32)
RSL_MLX_DECL_PACKED(matvec_q5_0_packed_f32)
RSL_MLX_DECL_PACKED(matvec_q4_1_packed_f32)
RSL_MLX_DECL_PACKED(matvec_q5_1_packed_f32)
RSL_MLX_DECL_PACKED(matvec_iq4_nl_packed_f32)
RSL_MLX_DECL_PACKED(matvec_iq4_xs_packed_f32)
RSL_MLX_DECL_PACKED(matvec_iq2_xxs_packed_f32)
RSL_MLX_DECL_PACKED(matvec_iq2_xs_packed_f32)
RSL_MLX_DECL_PACKED(matvec_iq2_s_packed_f32)
RSL_MLX_DECL_PACKED(matvec_iq3_xxs_packed_f32)
RSL_MLX_DECL_PACKED(matvec_iq3_s_packed_f32)
RSL_MLX_DECL_PACKED(matvec_iq1_s_packed_f32)
RSL_MLX_DECL_PACKED(matvec_iq1_m_packed_f32)
RSL_MLX_DECL_PACKED(matvec_ma2_packed_f32)
RSL_MLX_DECL_PACKED(matvec_ma3_packed_f32)
RSL_MLX_DECL_PACKED(matvec_ma4_packed_f32)
RSL_MLX_DECL_PACKED(matvec_ma5_packed_f32)
RSL_MLX_DECL_PACKED(matvec_ma6_packed_f32)
RSL_MLX_DECL_PACKED(matvec_ma8_packed_f32)
RSL_MLX_DECL_PACKED(matvec_nvfp4_packed_f32)
RSL_MLX_DECL_PACKED(matvec_mxfp4_packed_f32)
RSL_MLX_DECL_PACKED(matvec_mxfp6_packed_f32)
RSL_MLX_DECL_PACKED(matvec_mxfp8_packed_f32)
RSL_MLX_DECL_PACKED(matvec_q3_k_packed_f32)
RSL_MLX_DECL_PACKED(matvec_pq2_0_packed_f32)
#undef RSL_MLX_DECL_PACKED

/* Fused gate+up matvec (decode): one dispatch computes gate_out + up_out for
 * the FFN. gw/uw = packed gate/up weights [M,K]; gout/uout = [M] device ptrs.
 * Reuses the format's single-matvec dequant (bit-exact). Return 0 on success. */
#define RSL_MLX_DECL_GATE_UP_FUSED(NAME)                                       \
    int rsl_mlx_##NAME##_gate_up_fused(rsl_mlx_stream *s, const void *gw,      \
                                       const void *uw, const float *x,         \
                                       float *gout, float *uout, int M, int K);
RSL_MLX_DECL_GATE_UP_FUSED(matvec_q8_0_packed_f32)
RSL_MLX_DECL_GATE_UP_FUSED(matvec_q4_k_packed_f32)
RSL_MLX_DECL_GATE_UP_FUSED(matvec_q6_k_packed_f32)
RSL_MLX_DECL_GATE_UP_FUSED(matvec_q5_k_packed_f32)
RSL_MLX_DECL_GATE_UP_FUSED(matvec_iq4_nl_packed_f32)
RSL_MLX_DECL_GATE_UP_FUSED(matvec_iq4_xs_packed_f32)
RSL_MLX_DECL_GATE_UP_FUSED(matvec_iq1_s_packed_f32)
RSL_MLX_DECL_GATE_UP_FUSED(matvec_iq1_m_packed_f32)
RSL_MLX_DECL_GATE_UP_FUSED(matvec_iq2_xxs_packed_f32)
RSL_MLX_DECL_GATE_UP_FUSED(matvec_iq2_xs_packed_f32)
RSL_MLX_DECL_GATE_UP_FUSED(matvec_iq2_s_packed_f32)
RSL_MLX_DECL_GATE_UP_FUSED(matvec_iq3_xxs_packed_f32)
RSL_MLX_DECL_GATE_UP_FUSED(matvec_iq3_s_packed_f32)
RSL_MLX_DECL_GATE_UP_FUSED(matvec_ptq1_0_packed_f32)
#undef RSL_MLX_DECL_GATE_UP_FUSED

/* ============================================================
 * Forward-pass primitives (device-resident, F32). Ports of the CUDA/SYCL
 * kernels; all pointers are DEVICE pointers on the stream's device.
 * Return 0 on success, negative on bad args / launch failure.
 * ============================================================ */

/* hidden[i] += branch[i] (in place); y_norm[i] = rmsnorm(hidden_row)[i]*w[i].
 * Rows of length `d`. */
int rsl_mlx_add_rmsnorm_f32(rsl_mlx_stream *s, float *hidden,
                            const float *branch, const float *w,
                            float *y_norm, int n_rows, int d, float eps);

/* Rotate the (j, j+head_dim/2) pair of each head by pos*inv_freq[j].
 * qk = [n_heads, head_dim]; inv_freq = [head_dim/2]. head_dim even. */
int rsl_mlx_rope_f32(rsl_mlx_stream *s, float *qk, int n_heads, int head_dim,
                     int pos, const float *inv_freq);

/* out[i] = silu(x[i]) * y[i], over n elements. */
int rsl_mlx_silu_mul_f32(rsl_mlx_stream *s, const float *x, const float *y,
                         float *out, int n);

/* P6-fusions: RMSNorm-of-input fused into the following matvec (f32 weight
 * [m,k] out-major): y[r,o] = Σ_i (x[r,i]·rms_scale(x_row)·wnorm[i])·wmat[o,i]. */
int rsl_mlx_rmsnorm_matvec_f32(rsl_mlx_stream *s, const float *x,
                               const float *wnorm, const float *wmat, float *y,
                               int n_rows, int k, int m, float eps);

/* P6-fusions: FFN down-proj fused with residual add (f32 weight [m,k]
 * out-major): y[r,o] = resid[r,o] + Σ_i ff[r,i]·wmat[o,i]. */
int rsl_mlx_down_residual_f32(rsl_mlx_stream *s, const float *ff,
                              const float *wmat, const float *resid, float *y,
                              int n_rows, int k, int m);

/* out[i,:] = table[ids[i],:] (d elems); ids[i] < 0 -> zero row. `ids` is a
 * DEVICE pointer. */
int rsl_mlx_embedding_lookup_f32(rsl_mlx_stream *s, const float *table,
                                 const int *ids, float *out, int n_ids, int d);

/* FlashAttention decode (single query per head):
 *   q=[n_heads,head_dim], k/v=[n_kv_heads,max_ctx,head_dim],
 *   out=[n_heads,head_dim]. GQA via n_heads%n_kv_heads==0. */
int rsl_mlx_flash_attn_decode_f32(rsl_mlx_stream *s, const float *q,
                                  const float *k, const float *v, float *out,
                                  int n_heads, int n_kv_heads, int head_dim,
                                  int max_ctx, int kv_len,
                                  int window, float softcap);

/* GPU paged attention (Phase F): block-table flash-decode against the whole-pool
 * F32 device mirror. K/V read from `kv_pool` (byte-identical geometry to the host
 * PagedKvStore) via `block_table` (logical block -> physical page id) for ONE
 * sequence at `layer_idx`; q/out are F32 so this is BIT-EXACT to
 * `gqa_attention_flash_decode_capped_windowed`. `block_table` =
 * [ceil(kv_len/page_size)] i32. head_dim capped at 256; returns -1 on
 * mis-shaped input so the caller falls back to CPU. 0 on success. */
int rsl_mlx_flash_attn_decode_paged_f32(rsl_mlx_stream *s, const float *q,
                                        const float *kv_pool,
                                        const int *block_table, float *out,
                                        int n_heads, int n_kv_heads, int head_dim,
                                        int layer_idx, int n_layers, int page_size,
                                        int kv_len, int window, float softcap);

/* FlashAttention prefill (causal, n_new queries):
 *   q/out=[n_new,n_heads,head_dim], k/v=[n_kv_heads,max_ctx,head_dim].
 *   query q_pos attends absolute [0, kv_len_base+q_pos]. */
int rsl_mlx_flash_attn_prefill_f32(rsl_mlx_stream *s, const float *q,
                                   const float *k, const float *v, float *out,
                                   int n_heads, int n_kv_heads, int head_dim,
                                   int max_ctx, int kv_len_base, int n_new,
                                  int window, float softcap);
/* The same over f16 K / V caches (IEEE halves, the unified f16 host slabs). */
int rsl_mlx_flash_attn_prefill_f16kv(rsl_mlx_stream *s, const float *q,
                                     const void *k, const void *v, float *out,
                                     int n_heads, int n_kv_heads, int head_dim,
                                     int max_ctx, int kv_len_base, int n_new,
                                     int window, float softcap);
/* The decode blocks' split-KV flash decode (+ combine) as one call; kvh: f16 K / V;
 * sets: 0 the one-set kernel, 1 the sets kernel, -1 the default. */
int rsl_mlx_flash_decode_split(rsl_mlx_stream *s, const float *q, const void *k,
                               const void *v, float *out, int n_heads, int n_kv_heads,
                               int head_dim, int max_ctx, int kv_len, int window,
                               float softcap, int kvh, int sets);

/* Quantized-KV FlashAttention: F32 Q / F32 out, packed K/V dequantized on
 * the fly (byte-exact ports of the CPU reference kernels). Same shapes as
 * the F32 flash entries; k/v packed as [n_kv_heads, max_ctx, bytes_per_row]:
 *   Q4_0-KV : bytes_per_row = (head_dim/32)*18, head_dim % 32 == 0
 *   NVFP4-KV: bytes_per_row = (head_dim/16)*9,  head_dim % 16 == 0
 *   MXFP4/6/8-KV: (head_dim/32)*{17,25,33}, head_dim % 32 == 0
 *   TQ-KV   : bytes_per_row = ceil(head_dim*bits/8), head_dim a power of
 *             two, bits in {1,2,4,8}; per-row f32 scales in k_scales/
 *             v_scales = [n_kv_heads*max_ctx] (indexed kv_h*max_ctx + t)
 *   Q8_0-KV : PLAIN i8 slab [n_kv_heads, max_ctx, head_dim] + per-row f32
 *             scale (NOT the 34B/32 GGUF block layout)
 * head_dim is capped at 256; the launcher returns -1 on larger / mis-shaped
 * inputs so the caller falls back to the CPU kernel. Return 0 on success. */
int rsl_mlx_flash_attn_decode_q4_0(rsl_mlx_stream *s, const float *q,
                                   const void *k_packed, const void *v_packed,
                                   float *out, int n_heads, int n_kv_heads,
                                   int head_dim, int max_ctx, int kv_len,
                                  int window, float softcap);
int rsl_mlx_flash_attn_prefill_q4_0(rsl_mlx_stream *s, const float *q,
                                    const void *k_packed, const void *v_packed,
                                    float *out, int n_heads, int n_kv_heads,
                                    int head_dim, int max_ctx,
                                    int kv_len_base, int n_new,
                                  int window, float softcap);
int rsl_mlx_flash_attn_decode_nvfp4(rsl_mlx_stream *s, const float *q,
                                    const void *k_packed, const void *v_packed,
                                    float *out, int n_heads, int n_kv_heads,
                                    int head_dim, int max_ctx, int kv_len,
                                  int window, float softcap);
int rsl_mlx_flash_attn_prefill_nvfp4(rsl_mlx_stream *s, const float *q,
                                     const void *k_packed, const void *v_packed,
                                     float *out, int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx,
                                     int kv_len_base, int n_new,
                                  int window, float softcap);
int rsl_mlx_flash_attn_decode_mxfp4(rsl_mlx_stream *s, const float *q,
                                    const void *k_packed, const void *v_packed,
                                    float *out, int n_heads, int n_kv_heads,
                                    int head_dim, int max_ctx, int kv_len,
                                  int window, float softcap);
int rsl_mlx_flash_attn_prefill_mxfp4(rsl_mlx_stream *s, const float *q,
                                     const void *k_packed, const void *v_packed,
                                     float *out, int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx,
                                     int kv_len_base, int n_new,
                                  int window, float softcap);
int rsl_mlx_flash_attn_decode_mxfp6(rsl_mlx_stream *s, const float *q,
                                    const void *k_packed, const void *v_packed,
                                    float *out, int n_heads, int n_kv_heads,
                                    int head_dim, int max_ctx, int kv_len,
                                  int window, float softcap);
int rsl_mlx_flash_attn_prefill_mxfp6(rsl_mlx_stream *s, const float *q,
                                     const void *k_packed, const void *v_packed,
                                     float *out, int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx,
                                     int kv_len_base, int n_new,
                                  int window, float softcap);
int rsl_mlx_flash_attn_decode_mxfp8(rsl_mlx_stream *s, const float *q,
                                    const void *k_packed, const void *v_packed,
                                    float *out, int n_heads, int n_kv_heads,
                                    int head_dim, int max_ctx, int kv_len,
                                  int window, float softcap);
int rsl_mlx_flash_attn_prefill_mxfp8(rsl_mlx_stream *s, const float *q,
                                     const void *k_packed, const void *v_packed,
                                     float *out, int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx,
                                     int kv_len_base, int n_new,
                                  int window, float softcap);
int rsl_mlx_flash_attn_decode_tq(rsl_mlx_stream *s, const float *q,
                                 const void *k_packed, const void *v_packed,
                                 const float *k_scales, const float *v_scales,
                                 int bits, float *out, int n_heads,
                                 int n_kv_heads, int head_dim, int max_ctx,
                                 int kv_len,
                                  int window, float softcap);
int rsl_mlx_flash_attn_prefill_tq(rsl_mlx_stream *s, const float *q,
                                  const void *k_packed, const void *v_packed,
                                  const float *k_scales, const float *v_scales,
                                  int bits, float *out, int n_heads,
                                  int n_kv_heads, int head_dim, int max_ctx,
                                  int kv_len_base, int n_new,
                                  int window, float softcap);
int rsl_mlx_flash_attn_decode_q8_0(rsl_mlx_stream *s, const float *q,
                                   const void *k_packed, const void *v_packed,
                                   const float *k_scales, const float *v_scales,
                                   float *out, int n_heads, int n_kv_heads,
                                   int head_dim, int max_ctx, int kv_len,
                                  int window, float softcap);
int rsl_mlx_flash_attn_prefill_q8_0(rsl_mlx_stream *s, const float *q,
                                    const void *k_packed, const void *v_packed,
                                    const float *k_scales, const float *v_scales,
                                    float *out, int n_heads, int n_kv_heads,
                                    int head_dim, int max_ctx,
                                    int kv_len_base, int n_new,
                                  int window, float softcap);

/* Greedy argmax over `vocab` F32 logits; writes chosen index to out_idx[0]
 * (lowest index on ties). */
int rsl_mlx_argmax_f32(rsl_mlx_stream *s, const float *logits, int vocab,
                       int *out_idx);

/* Feature 1c: device-resident DECODE attention block — the WHOLE per-layer
 * decode attention chain (rmsnorm -> q/k/v matvec -> rope -> KV-mirror write ->
 * flash-decode -> o-proj -> residual + rmsnorm) encoded into ONE command buffer
 * with ONE compute encoder, committed with a SINGLE waitUntilCompleted (instead
 * of the per-op commit+wait flood). The Metal analogue of the CUDA
 * decode_attn_block_f32 / SYCL rsl_decode_attn_block_usm. See the big comment in
 * rsl_mlx.mm. Returns 1 on full success (hidden/h_norm2/k_row/v_row written), 0
 * on any bad shape / alloc / unsupported matvec code / GPU error — on 0 the Rust
 * caller falls back to the per-op MLX/CPU ladder with the host buffers unchanged.
 * Optional fused dense SwiGLU FFN (gate/up/down + d_ff): when supplied (non-null
 * + d_ff>0) the whole DENSE layer's decode runs in the ONE command buffer and
 * *ffn_ran is set to 1 (caller skips the host FFN); otherwise attention-only
 * (the caller runs the host FFN). F32 KV mirror only. q_norm/k_norm (Qwen3 per-head
 * RMSNorm, head_dim each) and bq/bk/bv (q/k/v biases) are optional HOST f32 (null =
 * absent), applied bias -> head norm -> RoPE. wq/wk/wv/wo + wg/wu/wd +
 * k_mirror/v_mirror are DEVICE pointers; attn_norm/ffn_norm/inv_freq +
 * hidden/h_norm2/k_row/v_row are HOST f32. kq/kk/kv_kind/ko + kg/ku/kd are weight
 * format codes (mlx_block_matvec_kernel: 0 Q4_K, 1 Q8_0, 2 Q6_K, 3 Q4_0, 4 Q5_K, 5 Q5_0,
 * 6 Q4_1, 7 Q5_1, 8 Q2_K, 9 Q3_K, 10 IQ4_NL, 11 IQ4_XS, 12 IQ3_S, 13 IQ3_XXS,
 * 14 IQ2_XXS, 15 IQ2_XS, 16 IQ2_S, 17 IQ1_S, 18 IQ1_M).
 * k_mirror/v_mirror are the layer's persistent F32 KV buffers, seeded with rows
 * [0, pos). ffn_ran may be null. post_attn_norm / post_ffn_norm (nullable, d_model): the
 * sandwich norms; act bit 0 = GeGLU, bit 1 = decline unless the FFN runs here. */
int rsl_mlx_decode_attn_block_f32(rsl_mlx_stream *s,
                                  const void *wq_dev, int kq,
                                  const void *wk_dev, int kk,
                                  const void *wv_dev, int kv_kind,
                                  const void *wo_dev, int ko,
                                  const void *wg_dev, int kg,
                                  const void *wu_dev, int ku,
                                  const void *wd_dev, int kd,
                                  int d_ff, int *ffn_ran,
                                  const float *attn_norm, const float *ffn_norm,
                                  const float *inv_freq,
                                  const float *q_norm, const float *k_norm,
                                  const float *bq, const float *bk, const float *bv,
                                  const float *post_attn_norm,
                                  const float *post_ffn_norm, int act,
                                  float *hidden,
                                  float *h_norm2, float *k_row, float *v_row,
                                  void *k_mirror, void *v_mirror,
                                  int n_heads, int n_kv_heads, int head_dim,
                                  int d_model, int pos, int max_ctx, int kv_len,
                                  float rms_eps, int window, float softcap,
                                  int rope_il, int chain_in, int chain_out,
                                  int *chained);

/* Complete the decode block's chain: commit + wait for the chained layers' command
 * buffer, then copy the residual they left into `hidden` (nullable; d_model floats).
 * 1 = done (also with nothing chained), 0 = a GPU error (the residual is lost). */
int rsl_mlx_decode_block_drain(rsl_mlx_stream *s, float *hidden, int d_model);

/* rsl_mlx_decode_block_drain with the output RMSNorm (`norm_w`, d_model floats, HOST) and the
 * LM head (block format `code`, [vocab][d_model], a device pointer) encoded into the chain's
 * last command buffer; `logits` (HOST, vocab floats). 1 = drained + logits written; 0 = not
 * taken, nothing done (drain as usual); 2 = drained, no logits; -1 = the chain failed. */
int rsl_mlx_decode_chain_head(rsl_mlx_stream *s, float *hidden, int d_model,
                              const float *norm_w, float eps, int code,
                              const void *head_w, int vocab, float *logits);

/* The PIPELINED decode: a step's chain opens with the embedding row of the token in token
 * slot `slot` (written first from the host where tok >= 0; else the previous step's device
 * argmax wrote it) of `table` (block format `code`, [vocab][d_model], a device pointer), times
 * `scale`; `bank` 0 / 1 alternates the steps' slabs. 1 = opened, 0 = declined (host lookup). */
int rsl_mlx_pipe_embed(rsl_mlx_stream *s, int code, const void *table, int vocab, int d_model,
                       float scale, int slot, int tok, int bank);
/* A sampled pick (rsl_mlx_pipe_head / rsl_mlx_pipe_sample): the host's uniform `u`, 1 /
 * temperature, top-p (1 = off), min-p (0 = off) and top-k (1..=64); first the penalties
 * (repeat 1 / freq 0 / pres 0 = none) over the window win[0..pen_n] plus the token in slot
 * `in_slot` (-1: none), each distinct token once (pen_n + the slot <= 64). */
typedef struct rsl_mlx_pipe_sample_args {
    float u;
    float inv_temp;
    float top_p;
    float min_p;
    int top_k;
    float repeat;
    float freq;
    float pres;
    int pen_n;
    int in_slot;
    unsigned win[64];
} rsl_mlx_pipe_sample_args;
/* Close the open chain with the output norm, the LM head and the device pick (logit_scale x
 * each logit; the argmax, or a draw where `samp` is not null) into token slot `out_slot`,
 * committed as step `handle` and NOT waited. 1 = submitted; 0 = not taken (drain as usual);
 * 2 = drained, the residual in `hidden`, no head; -1 = the chain failed. */
int rsl_mlx_pipe_head(rsl_mlx_stream *s, float *hidden, const float *norm_w, float eps,
                      int code, const void *head_w, int vocab, int d_model, float logit_scale,
                      int out_slot, int handle, const rsl_mlx_pipe_sample_args *samp);
/* Wait for step `handle`, then read token slot `slot` into *tok (slot < 0: wait only). 1 = ok,
 * 0 = a GPU error. */
int rsl_mlx_pipe_wait(rsl_mlx_stream *s, int handle, int slot, unsigned *tok);
/* The logits a waited step `handle` left: 1 = `vocab` floats copied into `out` (HOST). */
int rsl_mlx_pipe_logits(rsl_mlx_stream *s, int handle, int d_model, int vocab, float *out);
/* The pipelined decode's device argmax over HOST logits (the parity probe). 1 = *out written. */
int rsl_mlx_pipe_argmax(rsl_mlx_stream *s, const float *x, int n, float scale, unsigned *out);
/* The pipelined decode's device draw over HOST logits (the parity probe). 1 = *out written. */
int rsl_mlx_pipe_sample(rsl_mlx_stream *s, const float *x, int n, float scale,
                        const rsl_mlx_pipe_sample_args *samp, unsigned *out);

/* A MoE layer's decode FFN after an attention-only decode block: the picked experts' gate /
 * up, SiLU (act bit 0: GeGLU) · up, downs and a weighted combine into the residual `hidden`
 * (HOST, post-attention), opening a decode chain left open for the next block (drained by
 * rsl_mlx_decode_block_drain). x: the FFN input (HOST). Weights: device pointers, one code for
 * the routed gates / ups and one for their downs; the shared expert (sh_d_ff > 0) its own.
 * 1 = encoded, 0 = declined (nothing encoded). */
int rsl_mlx_moe_ffn_f32(rsl_mlx_stream *s, const float *x, const float *hidden, int d_model,
                        int n_routed, int d_ff, const void *const *wg, const void *const *wu,
                        int kgu, const void *const *wd, int kd, const float *w_routed,
                        int sh_d_ff, const void *wg_s, const void *wu_s, int kgu_s,
                        const void *wd_s, int kd_s, float w_shared, int act);

/* The DEVICE-ROUTED MoE decode FFN. rsl_mlx_decode_block_next_moe(s) lets the next decode
 * block chain with its attention alone (chain_out), leaving its FFN input on the device;
 * rsl_mlx_moe_ffn_routed_f32 then encodes, into that chain, the router (logits, softmax /
 * sigmoid, top_k by score + sel_bias with ties to the lower index, renormalized where
 * norm_topk, times w_scale), every picked expert's gate / up / down as one expert-indexed
 * dispatch each (stacked tensors: expert e at w + e * stride), the shared expert
 * (sh_d_ff > 0; weight sigmoid(w_shgate . x), or 1 where w_shgate is null) and one combine
 * into the chain's residual. Router / shared gate rows f32 or f16 (device pointers);
 * sel_bias HOST (n_exp floats, null = none). dry_run = 1 checks without encoding. 1 = ok /
 * encoded, 0 = declined (nothing encoded). rsl_mlx_decode_block_fetch_ffn_in copies the FFN
 * input such a block left (after a drain) into `out`: 1 = copied, 0 = none. */
void rsl_mlx_decode_block_next_moe(rsl_mlx_stream *s);
int rsl_mlx_decode_block_fetch_ffn_in(rsl_mlx_stream *s, float *out, int n);
int rsl_mlx_moe_ffn_routed_f32(
    rsl_mlx_stream *s, int d_model, int n_exp, int top_k, const void *w_router,
    int router_f16, const float *sel_bias, int gating_sigmoid, int norm_topk, float w_scale,
    int d_ff, const void *wg, const void *wu, int kgu, unsigned long long stride_gu,
    const void *wd, int kd, unsigned long long stride_d, int sh_d_ff, const void *wg_s,
    const void *wu_s, int kgu_s, const void *wd_s, int kd_s, const void *w_shgate,
    int shgate_f16, int act, int dry_run);

/* The device-resident PREFILL block: one dense layer (attention + SwiGLU FFN) over an
 * n_new-row chunk in one command buffer. Weights are device pointers + block format codes
 * (as the decode block's); norms / inv_freq / head norms / biases HOST f32 (null = absent).
 * `hidden` [n_new][d_model] HOST f32: read unless hidden_resident (the previous call kept
 * the residual with keep_hidden), written unless keep_hidden. The chunk's K / V rows are
 * written into the f32 mirrors at kv_len_base.. . `act`: bit 0 GeGLU, bit 1 the FFN must
 * run, bit 2 f16 K/V, bit 3 CHAIN (with keep_hidden: committed, not waited — settled by a
 * fetch, rsl_mlx_prefill_settle or a block that copies a residual in). 1 = ran (chained:
 * committed), 0 = declined (nothing ran), -1 = a GPU error (the residual is lost). */
int rsl_mlx_prefill_block_f32(rsl_mlx_stream *s,
                              const void *wq_dev, int kq, const void *wk_dev, int kk,
                              const void *wv_dev, int kv_kind, const void *wo_dev, int ko,
                              const void *wg_dev, int kg, const void *wu_dev, int ku,
                              const void *wd_dev, int kd, int d_ff,
                              const float *attn_norm, const float *ffn_norm,
                              const float *inv_freq, const float *q_norm,
                              const float *k_norm, const float *bq, const float *bk,
                              const float *bv, const float *post_attn_norm,
                              const float *post_ffn_norm, int act, float *hidden,
                              void *k_mirror,
                              void *v_mirror, int n_heads, int n_kv_heads, int head_dim,
                              int d_model, int kv_len_base, int n_new, int max_ctx,
                              float rms_eps, int window, float softcap, int rope_il,
                              int hidden_resident, int keep_hidden);

/* Copy the residual the prefill block kept (keep_hidden) into `hidden` (n_elems floats).
 * 1 = copied, 0 = no kept residual of that size. */
int rsl_mlx_prefill_block_fetch(rsl_mlx_stream *s, float *hidden, long n_elems);

/* Copy the FFN input an attention-only prefill block (d_ff 0) left — the chunk's
 * post-attention norm — into `out` (n_elems floats). 1 = copied, 0 = none of that size. */
int rsl_mlx_prefill_block_fetch_ffn_in(rsl_mlx_stream *s, float *out, long n_elems);

/* Wait for every prefill command buffer committed and not waited (chained blocks — act
 * bit 3 — and the MoE prefill). 1 = none pending or all ran, 0 = one failed. */
int rsl_mlx_prefill_settle(rsl_mlx_stream *s);

/* A MoE layer's routed + shared experts over an n_tok-row prefill chunk, adding into the
 * residual an attention-only prefill block kept: rows sorted by expert (perm: sorted row ->
 * token; group i = rows g_first[i] .. + g_rows[i] with weights wg[i] / wu[i] / wd[i];
 * combine[t * top_k + j] = token t's pick j's sorted row, wts its weight), the shared expert
 * (sh_d_ff > 0) gated per token by shared_scale (null = 1). One command buffer. Where the
 * routed experts are also given STACKED (wg_base / wu_base / wd_base: n_exp experts at
 * stride_gu / stride_d bytes; g_exp[i] group i's expert; null = not stacked), every expert's
 * GEMM of a stage runs as one launch per tile width. The command buffer is committed, not
 * waited: the next prefill block or fetch on the stream settles it. 1 = committed, 0 =
 * declined (nothing run), -1 = the GPU failed (the residual is lost). */
int rsl_mlx_moe_prefill_f32(rsl_mlx_stream *s, int n_tok, int d_model, int d_ff, int top_k,
                            const int *perm, const int *combine, const float *wts,
                            int n_groups, const int *g_first, const int *g_rows,
                            const void *const *wg, const void *const *wu, int kgu,
                            const void *const *wd, int kd, int sh_d_ff, const void *wg_s,
                            const void *wu_s, int kgu_s, const void *wd_s, int kd_s,
                            const float *shared_scale, int act, const void *wg_base,
                            const void *wu_base, const void *wd_base,
                            unsigned long long stride_gu, unsigned long long stride_d,
                            const int *g_exp, int n_exp);

/* A MoE layer's prefill FFN with the ROUTER AND THE SORT ON THE DEVICE, after an
 * attention-only prefill block kept the residual and the FFN input: the router logits, picks
 * and weights (the decode router's semantics), the rows sorted by expert into padded runs
 * and the grouped GEMMs' tile records (indirect dispatches), the experts, the shared expert
 * (gated by sigmoid(w_shgate . x) where given), one combine into the residual. No host write,
 * no wait: committed and deferred. Router rows / sel_bias / weights: DEVICE pointers; the
 * routed experts STACKED (expert e at wg + e * stride_gu, ...). dry_run: check only. 1 =
 * committed / ok, 0 = declined (nothing encoded), -1 = the GPU failed. */
int rsl_mlx_moe_prefill_routed_f32(
    rsl_mlx_stream *s, int n_tok, int d_model, int n_exp, int top_k, const void *w_router,
    int router_f16, const void *sel_bias, int gating_sigmoid, int norm_topk, float w_scale,
    int d_ff, const void *wg, const void *wu, int kgu, unsigned long long stride_gu,
    const void *wd, int kd, unsigned long long stride_d, int sh_d_ff, const void *wg_s,
    const void *wu_s, int kgu_s, const void *wd_s, int kd_s, const void *w_shgate,
    int shgate_f16, int act, int dry_run);

/* Consume + reset this thread's kernel error latch (mirrors the CUDA/SYCL
 * crates' per-thread error tracking so the Rust wrapper can fall back to
 * CPU on a kernel failure). Returns the count since the last consume. */
int rsl_mlx_consume_error_count(void);

/* Fast kernels (mlx/rsl_mlx_fast.metal, an optional metallib of their own). The mask (64
 * bits) picks which run: bit f = the decode matvec of format f, bit 32 + f = the prefill GEMM;
 * formats 0 Q4_K, 1 Q6_K, 2 Q8_0, 3 Q4_0, 4 Q5_0, 5 Q5_1, 6 Q4_1, 7 IQ4_NL, 8 Q5_K, 9 Q3_K,
 * 10 Q2_K, 11 IQ4_XS, 12 IQ3_S, 13 IQ3_XXS, 14 IQ2_XXS, 15 IQ2_XS, 16 IQ2_S, 17 IQ1_S,
 * 18 IQ1_M. `available` = the pipelines that build on the
 * stream's device, as a mask in the same layout. `matvec`: out[N, M] = W . x^T (N == 1 the decode
 * kernel, N > 1 the simdgroup GEMM); 0 = ran, 1 = not taken (run the base kernel),
 * -1 = GPU failure (latched). */
void rsl_mlx_fast_set_mask(long long mask);
long long rsl_mlx_fast_get_mask(void);
long long rsl_mlx_fast_available(rsl_mlx_stream *s);
/* The bf16-tile 64-token GEMMs (LOSSY): bit f runs format f's over bf16 tiles where its GEMM
 * bit is on too; `available` the ones that built. */
void rsl_mlx_fast_set_bf16_mask(int mask);
int rsl_mlx_fast_get_bf16_mask(void);
/* BX: the bf16-tile 64-token GEMM reads a bf16 copy of its input its producer wrote (the
 * prefill block), not converting the f32 rows as it stages them; the same bits. Default on
 * (RUSTLLAMA_MLX_GEMM_BX=0 off). */
void rsl_mlx_fast_set_bx(int on);
int rsl_mlx_fast_get_bx(void);
int rsl_mlx_fast_bf16_available(rsl_mlx_stream *s);
int rsl_mlx_fast_matvec(rsl_mlx_stream *s, int fmt, const void *w, const float *x,
                        float *out, int M, int K, int N);
/* GPU nanoseconds of `iters` back-to-back y[N][M] = W x dispatches of block format `code`
 * (device pointers), encoded as the forward pass encodes them under the current fast mask,
 * timed by the command buffer's GPU timestamps; -1 = not encoded, -2 = GPU failure. */
long long rsl_mlx_bench_mm(rsl_mlx_stream *s, int code, const void *w, const float *x,
                           float *y, int M, int K, int N, int iters);

/* The hybrid (qwen35) device forward (rustllama-models llama_arch/hybrid_mlx.rs; kernels in
 * mlx/rsl_mlx_hyb.metal, an optional metallib, plus the base library's). `available` = 1
 * where every hybrid pipeline builds. A forward's ops are ENCODED between `begin` and
 * `end` into one command buffer; `end` commits it and waits (0 = ran, -1 = GPU failure,
 * latched). Every op returns 0 = encoded, -1 = declined / not encoded; pointers are
 * registered device buffers (interior addresses allowed). */
int rsl_mlx_hyb_available(rsl_mlx_stream *s);
int rsl_mlx_hyb_begin(rsl_mlx_stream *s);
int rsl_mlx_hyb_end(rsl_mlx_stream *s);
int rsl_mlx_hyb_rmsnorm(rsl_mlx_stream *s, float *x, const float *branch, const float *w,
                        float *y, int n, int d, float eps);
int rsl_mlx_hyb_add(rsl_mlx_stream *s, float *dst, const float *src, int len);
int rsl_mlx_hyb_silu_mul(rsl_mlx_stream *s, const float *g, const float *u, float *out,
                         int len);
int rsl_mlx_hyb_mm(rsl_mlx_stream *s, const void *w, int code, const float *x, float *y,
                   int M, int K, int N);
/* Open (on != 0) / close a group of independent dispatches: no barrier between them. */
void rsl_mlx_hyb_group(rsl_mlx_stream *s, int on);
int rsl_mlx_hyb_conv_silu(rsl_mlx_stream *s, const float *x, const float *w, float *state,
                          float *out, int n, int C, int K);
int rsl_mlx_hyb_delta_rule(rsl_mlx_stream *s, const float *qkv, const float *alpha,
                           const float *beta, const float *ssm_a, const float *dt_bias,
                           float *S, float *o, int n, int n_v, int n_qk, int QK, int C,
                           int VD);
int rsl_mlx_hyb_gated_rmsnorm(rsl_mlx_stream *s, float *o, const float *z, const float *w,
                              int rows, int width, float eps);
int rsl_mlx_hyb_attn_post(rsl_mlx_stream *s, const float *qg, const float *k, const float *v,
                          const float *qn, const float *kn, const float *inv, float *q,
                          unsigned short *km, unsigned short *vm, float *kst, float *vst,
                          int sst, int shs, int n, int nh, int nkv, int hd, int rd, int cap,
                          int pos0, float eps);
int rsl_mlx_hyb_attn(rsl_mlx_stream *s, const float *q, const unsigned short *km,
                     const unsigned short *vm, float *out, int nh, int nkv, int hd, int cap,
                     int pos0, int n);
int rsl_mlx_hyb_attn_gate(rsl_mlx_stream *s, float *a, const float *qg, int n, int nh, int hd);

#ifdef __cplusplus
}
#endif

#endif /* RSL_MLX_H */
