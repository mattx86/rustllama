/* C ABI surface for rustllama's native CUDA kernels (see cuda/rsl_cuda.cu).
 * Mirrors the extern-"C" shim style of the SYCL crate's rsl_kernels.h. */
#ifndef RSL_CUDA_H
#define RSL_CUDA_H

#ifdef __cplusplus
extern "C" {
#endif

/* Number of visible NVIDIA CUDA devices (0 on failure). */
int rsl_cuda_device_count(void);

/* Fill device `idx`'s name/total-mem/compute-capability + 16-byte UUID
 * (uuid may be null; zeroed when unknown). Returns 0 on success, -1 if
 * the device query fails. */
int rsl_cuda_device_info(int idx, char *name, int name_cap,
                         unsigned long long *total_mem,
                         int *cc_major, int *cc_minor,
                         unsigned char *uuid);

/* y = x * rsqrt(mean(x^2) + eps) * w, per row of length `d`. */
int rsl_cuda_rmsnorm_f32(const float *x, const float *w, float *y,
                         int n_rows, int d, float eps);

/* out[m] = sum_k W[m*k_dim + k] * x[k]  (row-major W, m_rows x k_dim). */
int rsl_cuda_matvec_f32(const float *W, const float *x, float *out,
                        int m_rows, int k_dim);

/* P17: Gated-DeltaNet chunked-prefill recurrence over all V-heads (host-copy,
 * f32). q/k [H*T*QK], v [H*T*VD], g/beta [H*T], state [H*QK*VD] in/out,
 * out [H*T*VD]. Returns 0 on success. */
int rsl_cuda_delta_net_chunk_f32(const float *q, const float *k, const float *v,
                                 const float *g, const float *beta, float *state,
                                 float *out, int n_heads, int seq_len,
                                 int head_qk_dim, int head_v_dim, int chunk_len);

/* ============================================================
 * Device-resident path (streams + device buffers)
 * ============================================================
 * The CUDA analogue of the SYCL crate's USM/stream model: a stream owns a
 * device + a cudaStream_t; weights live in device memory (uploaded once);
 * the packed-quant matvecs read device pointers directly. Establishes the
 * pattern for the full kernel port (Q4_K/Q6_K/Q8_0/flash-attn follow). */

typedef struct rsl_cuda_stream rsl_cuda_stream;

/* Create a stream bound to device `device_index` (cudaSetDevice +
 * cudaStreamCreate). NULL on failure / no such device. */
rsl_cuda_stream *rsl_cuda_stream_create(int device_index);
void rsl_cuda_stream_destroy(rsl_cuda_stream *s);

/* Allocate `n_bytes` of device memory and copy from host `src` (blocking
 * H2D on the stream). Returns a device pointer, or NULL on failure. Free
 * with rsl_cuda_free. `src` may be NULL to allocate uninitialized. */
void *rsl_cuda_malloc_from_host(rsl_cuda_stream *s, const void *src,
                                unsigned long long n_bytes);
void *rsl_cuda_malloc_device(rsl_cuda_stream *s, unsigned long long n_bytes);
void rsl_cuda_free(rsl_cuda_stream *s, void *dev_ptr);

/* Weight arena: one reserved device address range, physical pages mapped as it grows (CUDA
 * VMM through cudart's driver entry-point query). Allocations are 256-byte aligned and only
 * freed together by destroy (which waits for the device). create returns NULL without VMM
 * support or with RUSTLLAMA_WEIGHT_ARENA=0. */
typedef struct rsl_cuda_varena rsl_cuda_varena;
rsl_cuda_varena *rsl_cuda_varena_create(rsl_cuda_stream *s);
void *rsl_cuda_varena_alloc(rsl_cuda_varena *a, unsigned long long n_bytes);
unsigned long long rsl_cuda_varena_used(const rsl_cuda_varena *a);
unsigned long long rsl_cuda_varena_mapped(const rsl_cuda_varena *a);
void rsl_cuda_varena_destroy(rsl_cuda_varena *a);

/* Host<->device copies on the stream (blocking). Return 0 on success. */
int rsl_cuda_memcpy_h2d(rsl_cuda_stream *s, void *dst_dev, const void *src_host,
                        unsigned long long n_bytes);
int rsl_cuda_memcpy_d2h(rsl_cuda_stream *s, void *dst_host, const void *src_dev,
                        unsigned long long n_bytes);

/* ============================================================
 * CUDA graph capture for the device-resident DECODE attention block
 * (Feature 1b). Async memcpy variants (non-synchronizing, so they can be
 * captured / batched), a stream sync, and the graph lifecycle. Every entry
 * returns a status; the Rust caller falls back to the eager block on any
 * non-zero return (fail-soft). Opaque graph/exec handles are void*.
 * ============================================================ */
int rsl_cuda_memcpy_h2d_async(rsl_cuda_stream *s, void *dst_dev,
                              const void *src_host, unsigned long long n_bytes);
int rsl_cuda_memcpy_d2h_async(rsl_cuda_stream *s, void *dst_host,
                              const void *src_dev, unsigned long long n_bytes);
int rsl_cuda_memcpy_d2d_async(rsl_cuda_stream *s, void *dst_dev,
                              const void *src_dev, unsigned long long n_bytes);
int rsl_cuda_memcpy_d2h_2d_async(rsl_cuda_stream *s, void *dst_host,
                                 unsigned long long dpitch, const void *src_dev,
                                 unsigned long long spitch,
                                 unsigned long long width_bytes,
                                 unsigned long long height);
int rsl_cuda_stream_sync(rsl_cuda_stream *s);
int rsl_cuda_graph_begin_capture(rsl_cuda_stream *s);
int rsl_cuda_graph_end_capture(rsl_cuda_stream *s, void **out_graph);
int rsl_cuda_graph_instantiate(void *graph, void **out_exec);
int rsl_cuda_graph_exec_update(void *exec, void *graph);
int rsl_cuda_graph_launch(void *exec, rsl_cuda_stream *s);
void rsl_cuda_graph_destroy(void *graph);
void rsl_cuda_graph_exec_destroy(void *exec);

/* PrismML PTQ1_0 (Bonsai ternary) packed matvec. Block layout 28 B / 128
 * weights: { qs:[u8;24], qh:[u8;2], d:f16 }. K must be a multiple of 128.
 * All pointers are DEVICE pointers. `w_bytes` = M*(K/128)*28 bytes.
 * out[m] = sum_blocks d * sum_trits (trit-1)*x.  Returns 0 on success. */
int rsl_cuda_matvec_ptq1_0_packed_f32(rsl_cuda_stream *s, const void *w_bytes_dev,
                                      const float *x_dev, float *out_dev,
                                      int M, int K);

/* Batched PTQ1_0 over N contiguous input rows: x_dev is [N,K], out_dev is
 * [N,M] (out[n,m]). Returns 0 on success. */
int rsl_cuda_matvec_ptq1_0_packed_f32_batched(rsl_cuda_stream *s,
                                              const void *w_bytes_dev,
                                              const float *x_dev, float *out_dev,
                                              int M, int K, int N);

/* Blockwise Prism Hadamard: out = WHT(signs*x)/sqrt(block) per block-sized
 * span. `block` a power of two <= 4096 dividing n_elems. Device pointers.
 * Returns 0 on success. */
int rsl_cuda_hadamard_forward(rsl_cuda_stream *s, const float *x_dev,
                              const float *signs_dev, float *out_dev,
                              int n_elems, int block);

/* K-quant packed matvecs (device pointers; one thread per output row).
 * `w_bytes` is the raw GGUF super-block layout; single-row `x`=[K], `out`=[M];
 * batched `x`=[N,K], `out`=[N,M]. Returns 0 on success.
 *   Q8_0: 34 B / 32 wts, K%32==0.  Q4_K: 144 B / 256, K%256==0.
 *   Q6_K: 210 B / 256, K%256==0. */
int rsl_cuda_matvec_q8_0_packed_f32(rsl_cuda_stream *s, const void *w_bytes,
                                    const float *x, float *out, int M, int K);
int rsl_cuda_matvec_q8_0_packed_f32_batched(rsl_cuda_stream *s, const void *w_bytes,
                                            const float *x, float *out, int M, int K, int N);
int rsl_cuda_matvec_q4_k_packed_f32(rsl_cuda_stream *s, const void *w_bytes,
                                    const float *x, float *out, int M, int K);
int rsl_cuda_matvec_q4_k_packed_f32_batched(rsl_cuda_stream *s, const void *w_bytes,
                                            const float *x, float *out, int M, int K, int N);
int rsl_cuda_matvec_q6_k_packed_f32(rsl_cuda_stream *s, const void *w_bytes,
                                    const float *x, float *out, int M, int K);
int rsl_cuda_matvec_q6_k_packed_f32_batched(rsl_cuda_stream *s, const void *w_bytes,
                                            const float *x, float *out, int M, int K, int N);

/* Additional packed matvecs (device pointers; one thread per output row;
 * byte-exact ports of the CPU reference impls, matched by doctor
 * --cuda-parity). Single: `x`=[K], `out`=[M]; batched: `x`=[N,K], `out`=[N,M].
 * Return 0 on success. K must be a multiple of the format's block width:
 *   Q5_K,Q2_K,Q8_K,IQ4_XS,IQ2_xxs/xs/s,IQ3_xxs/s,IQ1_s/m: 256 (super-block quants)
 *   Q4_0/Q5_0/Q4_1/Q5_1/IQ4_NL/MXFP4/MXFP6/MXFP8:  32
 *   NVFP4:                                    16
 * Block bytes/super-block: Q5_K 176, Q2_K 84, Q8_K 292, Q4_0 18, Q5_0 22,
 *   Q4_1 20, Q5_1 24, IQ4_NL 18, IQ4_XS 136, IQ2_XXS 66, IQ2_XS 74,
 *   IQ2_S 82, IQ3_XXS 98, IQ3_S 110, IQ1_S 50, IQ1_M 56, NVFP4 9,
 *   MXFP4 17, MXFP6 25, MXFP8 33 (all K%32==0, trailing E8M0 scale byte),
 *   Q3_K 110 (K%256==0), PQ2_0 34 (K%128==0). */
#define RSL_CUDA_DECL_PACKED(NAME)                                            \
    int rsl_cuda_##NAME(rsl_cuda_stream *s, const void *w_bytes,              \
                        const float *x, float *out, int M, int K);            \
    int rsl_cuda_##NAME##_batched(rsl_cuda_stream *s, const void *w_bytes,    \
                                  const float *x, float *out, int M, int K,   \
                                  int N);
RSL_CUDA_DECL_PACKED(matvec_q5_k_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_q2_k_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_q8_k_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_q4_0_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_q5_0_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_q4_1_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_q5_1_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_iq4_nl_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_iq4_xs_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_iq2_xxs_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_iq2_xs_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_iq2_s_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_iq3_xxs_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_iq3_s_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_iq1_s_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_iq1_m_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_nvfp4_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_mxfp4_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_mxfp6_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_mxfp8_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_q3_k_packed_f32)
RSL_CUDA_DECL_PACKED(matvec_pq2_0_packed_f32)
#undef RSL_CUDA_DECL_PACKED

/* ============================================================
 * Forward-pass primitives (device-resident, F32). Ports of the SYCL USM
 * kernels; all pointers are DEVICE pointers on the stream's device.
 * Return 0 on success, negative on bad args / launch failure.
 * ============================================================ */

/* hidden[i] += branch[i] (in place); y_norm[i] = rmsnorm(hidden_row)[i]*w[i].
 * Rows of length `d`. Mirrors rsl_add_rmsnorm_usm. */
int rsl_cuda_add_rmsnorm_f32(rsl_cuda_stream *s, float *hidden,
                             const float *branch, const float *w,
                             float *y_norm, int n_rows, int d, float eps);

/* Rotate the (j, j+head_dim/2) pair of each head — (2j, 2j+1) when `il` is non-zero
 * (interleaved) — by pos*inv_freq[j].
 * qk = [n_heads, head_dim]; inv_freq = [head_dim/2]. head_dim even. */
int rsl_cuda_rope_f32(rsl_cuda_stream *s, float *qk, int n_heads, int head_dim,
                      int pos, const float *inv_freq, int il);

/* out[i] = silu(x[i]) * y[i], over n elements. */
int rsl_cuda_silu_mul_f32(rsl_cuda_stream *s, const float *x, const float *y,
                          float *out, int n);

/* P6-fusions: RMSNorm-of-input fused into the following matvec (f32 weight
 * [m,k] out-major): y[r,o] = Σ_i (x[r,i]·rms_scale(x_row)·wnorm[i])·wmat[o,i].
 * Mirrors the SYCL rsl_rmsnorm_matvec_f32_usm. */
int rsl_cuda_rmsnorm_matvec_f32(rsl_cuda_stream *s, const float *x,
                                const float *wnorm, const float *wmat, float *y,
                                int n_rows, int k, int m, float eps);

/* P6-fusions: FFN down-proj fused with residual add (f32 weight [m,k]
 * out-major): y[r,o] = resid[r,o] + Σ_i ff[r,i]·wmat[o,i]. Mirrors the SYCL
 * rsl_down_residual_f32_usm. */
int rsl_cuda_down_residual_f32(rsl_cuda_stream *s, const float *ff,
                               const float *wmat, const float *resid, float *y,
                               int n_rows, int k, int m);

/* out[i,:] = table[ids[i],:] (d elems); ids[i] < 0 -> zero row. `ids` is a
 * DEVICE pointer (the CUDA worker uploads it). */
int rsl_cuda_embedding_lookup_f32(rsl_cuda_stream *s, const float *table,
                                  const int *ids, float *out, int n_ids, int d);

/* FlashAttention decode (single query per head):
 *   q=[n_heads,head_dim], k/v=[n_kv_heads,max_ctx,head_dim],
 *   out=[n_heads,head_dim]. GQA via n_heads%n_kv_heads==0.
 *   `window` (0 = full causal) trims the attended range to the last `window`
 *   cached positions; `softcap` (0 = off) applies the Gemma2 attention-logit
 *   soft-cap `s = c*tanh(s/c)` after the scale and before softmax. Both are
 *   byte-identical passthroughs at 0 — see the CPU
 *   `gqa_attention_flash_decode_capped_windowed`. */
int rsl_cuda_flash_attn_decode_f32(rsl_cuda_stream *s, const float *q,
                                   const float *k, const float *v, float *out,
                                   int n_heads, int n_kv_heads, int head_dim,
                                   int max_ctx, int kv_len,
                                   int window, float softcap);

/* FlashAttention prefill (causal, n_new queries):
 *   q/out=[n_new,n_heads,head_dim], k/v=[n_kv_heads,max_ctx,head_dim].
 *   query q_pos attends absolute [0, kv_len_base+q_pos].
 *   `window` (0 = full causal): a query at abs pos P attends keys
 *   `[max(0, P-window+1), P]`; `softcap` (0 = off): Gemma2 attention-logit cap
 *   after the scale, before softmax. Byte-identical passthroughs at 0 — see the
 *   CPU `gqa_attention_flash_prefill_capped_windowed`. */
int rsl_cuda_flash_attn_prefill_f32(rsl_cuda_stream *s, const float *q,
                                    const float *k, const float *v, float *out,
                                    int n_heads, int n_kv_heads, int head_dim,
                                    int max_ctx, int kv_len_base, int n_new,
                                    int window, float softcap);

/* Quantized-KV FlashAttention: F32 Q / F32 out, packed K/V dequantized
 * on the fly (byte-exact ports of the CPU reference kernels in
 * rustllama-kernels-cpu q4_0_kv.rs / nvfp4.rs / turboquant.rs). Same
 * shapes as the F32 flash entries — q/out=[..,n_heads,head_dim],
 * k/v packed as [n_kv_heads, max_ctx, bytes_per_row]:
 *   Q4_0-KV : bytes_per_row = (head_dim/32)*18, head_dim % 32 == 0
 *   NVFP4-KV: bytes_per_row = (head_dim/16)*9,  head_dim % 16 == 0
 *   TQ-KV   : bytes_per_row = ceil(head_dim*bits/8), head_dim a power
 *             of two, bits in {1,2,4,8}; per-row f32 scales in
 *             k_scales/v_scales = [n_kv_heads*max_ctx] (indexed
 *             kv_h*max_ctx + t, matching the packed row layout).
 * head_dim is capped at 256 (fixed per-thread dequant buffer); the
 * launcher returns -1 on larger / mis-shaped inputs so the caller
 * falls back to the CPU kernel. Every entry takes trailing `window`
 * (0 = full causal, else attend only the last `window` keys) + `softcap`
 * (0 = off, else the Gemma2 attention-logit cap `s = c*tanh(s/c)` after the
 * scale, before softmax) — byte-identical passthroughs at 0, mirroring the
 * CPU `*_capped_windowed` references. Return 0 on success. */
int rsl_cuda_flash_attn_decode_q4_0(rsl_cuda_stream *s, const float *q,
                                    const void *k_packed, const void *v_packed,
                                    float *out, int n_heads, int n_kv_heads,
                                    int head_dim, int max_ctx, int kv_len, int window, float softcap);
int rsl_cuda_flash_attn_prefill_q4_0(rsl_cuda_stream *s, const float *q,
                                     const void *k_packed, const void *v_packed,
                                     float *out, int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx,
                                     int kv_len_base, int n_new, int window, float softcap);
int rsl_cuda_flash_attn_decode_nvfp4(rsl_cuda_stream *s, const float *q,
                                     const void *k_packed, const void *v_packed,
                                     float *out, int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx, int kv_len, int window, float softcap);
int rsl_cuda_flash_attn_prefill_nvfp4(rsl_cuda_stream *s, const float *q,
                                      const void *k_packed, const void *v_packed,
                                      float *out, int n_heads, int n_kv_heads,
                                      int head_dim, int max_ctx,
                                      int kv_len_base, int n_new, int window, float softcap);
/* MXFP4/6/8-KV FlashAttention: F32 Q / F32 out, packed K/V dequantized on
 * the fly. Each format is 32 elems/block with a trailing E8M0 scale byte
 * (bytes_per_row = (head_dim/32)*{17,25,33} for MXFP4/6/8); head_dim % 32
 * == 0 and head_dim <= 256 (shared shape guard). Mirror the NVFP4 entries;
 * only the per-block byte layout + row-dequant differ. Return 0 on success. */
int rsl_cuda_flash_attn_decode_mxfp4(rsl_cuda_stream *s, const float *q,
                                     const void *k_packed, const void *v_packed,
                                     float *out, int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx, int kv_len, int window, float softcap);
int rsl_cuda_flash_attn_prefill_mxfp4(rsl_cuda_stream *s, const float *q,
                                      const void *k_packed, const void *v_packed,
                                      float *out, int n_heads, int n_kv_heads,
                                      int head_dim, int max_ctx,
                                      int kv_len_base, int n_new, int window, float softcap);
int rsl_cuda_flash_attn_decode_mxfp6(rsl_cuda_stream *s, const float *q,
                                     const void *k_packed, const void *v_packed,
                                     float *out, int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx, int kv_len, int window, float softcap);
int rsl_cuda_flash_attn_prefill_mxfp6(rsl_cuda_stream *s, const float *q,
                                      const void *k_packed, const void *v_packed,
                                      float *out, int n_heads, int n_kv_heads,
                                      int head_dim, int max_ctx,
                                      int kv_len_base, int n_new, int window, float softcap);
int rsl_cuda_flash_attn_decode_mxfp8(rsl_cuda_stream *s, const float *q,
                                     const void *k_packed, const void *v_packed,
                                     float *out, int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx, int kv_len, int window, float softcap);
int rsl_cuda_flash_attn_prefill_mxfp8(rsl_cuda_stream *s, const float *q,
                                      const void *k_packed, const void *v_packed,
                                      float *out, int n_heads, int n_kv_heads,
                                      int head_dim, int max_ctx,
                                      int kv_len_base, int n_new, int window, float softcap);
int rsl_cuda_flash_attn_decode_tq(rsl_cuda_stream *s, const float *q,
                                  const void *k_packed, const void *v_packed,
                                  const float *k_scales, const float *v_scales,
                                  int bits, float *out, int n_heads,
                                  int n_kv_heads, int head_dim, int max_ctx,
                                  int kv_len, int window, float softcap);
int rsl_cuda_flash_attn_prefill_tq(rsl_cuda_stream *s, const float *q,
                                   const void *k_packed, const void *v_packed,
                                   const float *k_scales, const float *v_scales,
                                   int bits, float *out, int n_heads,
                                   int n_kv_heads, int head_dim, int max_ctx,
                                   int kv_len_base, int n_new, int window, float softcap);

/* Q8_0-KV FlashAttention: F32 Q / F32 out, i8 K/V slab + per-row f32 scale.
 * Byte-exact port of the CPU gqa_attention_flash_decode_q8_0 / _prefill_q8_0.
 * K/V are PLAIN i8 slabs [n_kv_heads, max_ctx, head_dim] (one byte per element,
 * NOT the 34B/32 GGUF Q8_0 block layout); k_scales/v_scales are per-row absmax
 * f32 [n_kv_heads*max_ctx] indexed kv_h*max_ctx + t (same shape as the TQ
 * scales). The kernel dots the raw i8 codes and factors the row scale out of
 * the inner loop, matching the CPU reference. head_dim capped by the shared
 * shape guard. Trailing `window` (0 = full causal) + `softcap` (0 = off,
 * Gemma2 attention-logit cap) as the other quant-flash entries — byte-
 * identical passthroughs at 0. Return 0 on success. */
int rsl_cuda_flash_attn_decode_q8_0(rsl_cuda_stream *s, const float *q,
                                    const void *k_packed, const void *v_packed,
                                    const float *k_scales, const float *v_scales,
                                    float *out, int n_heads, int n_kv_heads,
                                    int head_dim, int max_ctx, int kv_len, int window, float softcap);
int rsl_cuda_flash_attn_prefill_q8_0(rsl_cuda_stream *s, const float *q,
                                     const void *k_packed, const void *v_packed,
                                     const float *k_scales, const float *v_scales,
                                     float *out, int n_heads, int n_kv_heads,
                                     int head_dim, int max_ctx,
                                     int kv_len_base, int n_new, int window, float softcap);

/* Greedy argmax over `vocab` F32 logits; writes chosen index to out_idx[0]
 * (lowest index on ties). */
int rsl_cuda_argmax_f32(rsl_cuda_stream *s, const float *logits, int vocab,
                        int *out_idx);

/* Consume + reset this thread's kernel error latch (mirrors the SYCL
 * crate's per-thread error tracking so the Rust wrapper can fall back to
 * CPU on a kernel failure). Returns the count since the last consume. */
int rsl_cuda_consume_error_count(void);

/* Drain + discard this thread's CUDA runtime last-error WITHOUT touching the
 * kernel latch — clears a stale cudaErrorInvalidDevice left by an out-of-range
 * enumeration probe so it isn't misattributed to a later kernel's check. */
void rsl_cuda_clear_error(void);

#ifdef __cplusplus
}
#endif

#endif /* RSL_CUDA_H */
