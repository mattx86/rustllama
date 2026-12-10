// rsl_mlx_fast.metal — the Metal backend's fast decode matvecs and prefill GEMMs for the
// common weight formats: Q4_K, Q6_K, Q8_0, Q4_0, and the other 32-weight-block formats
// (Q5_0, Q5_1, Q4_1, IQ4_NL — what a Q4_K_M model stores its tensors of a K that is not a
// multiple of 256 in: Gemma 3 1B's d_model 1152 puts q / k / v / gate / up in Q5_0).
//
// Compiled into a metallib of its OWN (build.rs): these kernels were written without a
// Mac, so a compile failure here must not take the base kernels in rsl_mlx.metal with
// it. build.rs then embeds an empty library, the .mm finds no pipeline, and every
// dispatch runs the base kernel. On a Mac, `doctor --metal-parity` grades each kernel
// against the CPU reference and `tune --validate-kernels` turns each on only where it
// matched AND ran faster than the base kernel (verdicts `matvec:mlx_fast:<fmt>`,
// `gemm:mlx_simd:<fmt>`; `rsl_mlx_fast_set_mask`).
//
// Why they exist: the base kernels give one lane a whole 32- or 256-weight block of a
// row (a Q4_K row of K = 2560 has 10 super-blocks — 22 of the 32 lanes idle), and the
// batched (prefill) form re-reads every weight once per token. Here:
//   * decode (N = 1): a threadgroup of MV_NSG simdgroups, each simdgroup MV_R rows; the
//     lanes of a simdgroup split each super-block / block (Q4_K / Q6_K: 8 lanes a
//     super-block, 32 weights a lane; Q8_0 / Q4_0: 4 lanes a block, 8 weights a lane),
//     each lane's activations loaded once as float4s and reused for all MV_R rows, the
//     offsets (Q4_K's minimum, Q6_K's -32, Q4_0's -8) folded as a scale times the
//     activation sum instead of per weight; one simd_sum a row.
//   * prefill (N >= 2): a GEMM on simdgroup_float8x8 — a 64-row x 32-token output tile a
//     threadgroup, the weights dequantized ONCE per tile into threadgroup memory (f32,
//     so the f32 reference's precision is kept), the activations staged beside them,
//     4 simdgroups each 16 rows x 32 tokens (2 x 4 accumulators). A 64-token tile (32 x
//     32 a simdgroup, 4 x 4 accumulators) ran 3x SLOWER on an M4 (2048 x 2048 x 128:
//     2294 vs 751 us), the accumulators past what a thread keeps in registers.
// Layouts are the GGUF blocks the base kernels read (see rsl_mlx.metal).

#include <metal_stdlib>
using namespace metal;

// Format codes — the .mm's RSL_MLXF_* values.
#define RSL_MLXF_Q4_K 0
#define RSL_MLXF_Q6_K 1
#define RSL_MLXF_Q8_0 2
#define RSL_MLXF_Q4_0 3
#define RSL_MLXF_Q5_0 4
#define RSL_MLXF_Q5_1 5
#define RSL_MLXF_Q4_1 6
#define RSL_MLXF_IQ4_NL 7

#define MV_NSG 2   // simdgroups a decode threadgroup
#define MV_R 4     // rows a simdgroup: each lane's activation loads serve all of them
                   // (the .mm's kMlxfMvRows = MV_NSG * MV_R)

#define GM_BM 64   // GEMM tile rows (weight rows / outputs)
#define GM_BN 32   // GEMM tile tokens
#define GM_BK 32   // GEMM K step
#define GM_LD 36   // threadgroup row stride (floats) of the W / X tiles
#define GM_LDC 68  // threadgroup row stride of the output staging tile (32 x 64)

// Every decode matvec comes as a pair: the plain kernel, and NAME_id — the device-routed MoE
// FFN's (rsl_mlx_moe_ffn_routed_f32): threadgroup row y is expert slot s, whose weight is
// expert ids[s] of a stacked expert tensor (`w_stride` bytes apart), its input
// x + s * x_stride and its output out + s * o_stride — every picked expert's matvec in one
// dispatch, the picks read on the device.
struct RslMvId {
    ulong w_stride;
    int x_stride;
    int o_stride;
};

#define RSL_MLXF_MV_PAIR(NAME, BODY)                                                   \
kernel void NAME(                                                                      \
    device const uchar *w   [[buffer(0)]],                                             \
    device const float *x   [[buffer(1)]],                                             \
    device       float *out [[buffer(2)]],                                             \
    constant int &K         [[buffer(3)]],                                             \
    constant int &M         [[buffer(4)]],                                             \
    uint tg                 [[threadgroup_position_in_grid]],                          \
    uint sg                 [[simdgroup_index_in_threadgroup]],                        \
    uint lane               [[thread_index_in_simdgroup]])                             \
{                                                                                      \
    BODY(w, x, out, K, M, tg, sg, lane);                                               \
}                                                                                      \
kernel void NAME##_id(                                                                 \
    device const uchar *w   [[buffer(0)]],                                             \
    device const float *x   [[buffer(1)]],                                             \
    device       float *out [[buffer(2)]],                                             \
    constant int &K         [[buffer(3)]],                                             \
    constant int &M         [[buffer(4)]],                                             \
    device const int *ids   [[buffer(5)]],                                             \
    constant RslMvId &a     [[buffer(6)]],                                             \
    uint2 tg                [[threadgroup_position_in_grid]],                          \
    uint sg                 [[simdgroup_index_in_threadgroup]],                        \
    uint lane               [[thread_index_in_simdgroup]])                             \
{                                                                                      \
    const uint s = tg.y;                                                               \
    BODY(w + (ulong)ids[s] * a.w_stride, x + (ulong)s * (ulong)a.x_stride,             \
         out + (ulong)s * (ulong)a.o_stride, K, M, tg.x, sg, lane);                    \
}

static inline float rsl_f16_at(device const uchar *p) {
    return (float)as_type<half>((ushort)((ushort)p[0] | ((ushort)p[1] << 8)));
}
// The same off a 2-byte-aligned address (every block's scale here): one 16-bit load.
static inline float rsl_f16_a2(device const uchar *p) {
    return (float)as_type<half>(*(device const ushort *)p);
}

// Q4_K 6-bit scale + minimum of sub-block j (0..7) from the 12 packed bytes.
static inline void rsl_q4k_sm(device const uchar *sb, int j, thread float &sc, thread float &mn) {
    if (j < 4) {
        sc = (float)(sb[j] & 63);
        mn = (float)(sb[j + 4] & 63);
    } else {
        sc = (float)((sb[j + 4] & 0x0F) | ((sb[j - 4] >> 6) << 4));
        mn = (float)((sb[j + 4] >> 4) | ((sb[j] >> 6) << 4));
    }
}

static inline float rsl_sum4(float4 v) { return v.x + v.y + v.z + v.w; }

// ---------------------------------------------------------------------------------
// Decode matvecs: out[m] = sum_k W[m,k] x[k]. Grid: ceil(M / (MV_NSG*MV_R))
// threadgroups of 32*MV_NSG threads. x 16-byte aligned (the .mm checks).
// ---------------------------------------------------------------------------------

// Q4_K: 144 bytes / 256 = { f16 d; f16 dmin; u8 scales[12]; u8 qs[128] }. Group g
// (0..3) of 64 weights is qs[32g .. 32g+32): low nibbles weights 64g + l, high nibbles
// 64g + 32 + l. Lane slot il (0..7) = group il/2, 16-byte half il%2: 16 low-nibble and
// 16 high-nibble weights. w 4-byte aligned.
static inline void rsl_mv_q4_k_body(device const uchar *w, device const float *x,
                                  device float *out, int K, int M, uint tg, uint sg,
                                  uint lane)
{
    const int nb = K / 256;
    const int row0 = ((int)tg * MV_NSG + (int)sg) * MV_R;
    const int il = (int)(lane & 7);
    const int g = il >> 1;
    const int hf = il & 1;
    float acc[MV_R];
    for (int r = 0; r < MV_R; ++r) acc[r] = 0.0f;
    for (int b = (int)(lane >> 3); b < nb; b += 4) {
        device const float4 *xl = (device const float4 *)(x + b * 256 + g * 64 + hf * 16);
        device const float4 *xh = (device const float4 *)(x + b * 256 + g * 64 + 32 + hf * 16);
        float4 xlo[4], xhi[4];
        float slo = 0.0f, shi = 0.0f;
        for (int i = 0; i < 4; ++i) {
            xlo[i] = xl[i];
            xhi[i] = xh[i];
            slo += rsl_sum4(xlo[i]);
            shi += rsl_sum4(xhi[i]);
        }
        for (int r = 0; r < MV_R; ++r) {
            const int m = row0 + r;
            if (m >= M) break;
            device const uchar *blk = w + ((ulong)m * (ulong)nb + (ulong)b) * 144ul;
            const float d = rsl_f16_a2(blk);
            const float dmin = rsl_f16_a2(blk + 2);
            float sc0, mn0, sc1, mn1;
            rsl_q4k_sm(blk + 4, 2 * g, sc0, mn0);
            rsl_q4k_sm(blk + 4, 2 * g + 1, sc1, mn1);
            device const uint *q = (device const uint *)(blk + 16 + g * 32 + hf * 16);
            float dl = 0.0f, dh = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const uint u = q[i];
                const float4 lo = float4((float)(u & 15u), (float)((u >> 8) & 15u),
                                         (float)((u >> 16) & 15u), (float)((u >> 24) & 15u));
                const float4 hi = float4((float)((u >> 4) & 15u), (float)((u >> 12) & 15u),
                                         (float)((u >> 20) & 15u), (float)(u >> 28));
                dl += dot(lo, xlo[i]);
                dh += dot(hi, xhi[i]);
            }
            acc[r] += d * (sc0 * dl + sc1 * dh) - dmin * (mn0 * slo + mn1 * shi);
        }
    }
    for (int r = 0; r < MV_R; ++r) {
        const float v = simd_sum(acc[r]);
        const int m = row0 + r;
        if (lane == 0 && m < M) out[m] = v;
    }
}
RSL_MLXF_MV_PAIR(rsl_mlxf_mv_q4_k, rsl_mv_q4_k_body)

// Q6_K: 210 bytes / 256 = { u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d }. Half n (0..1)
// of 128 weights, l in 0..32: weight n*128 + l + 32*qq (qq 0..3) is
//   ((qq & 1 ? ql[64n+32+l] : ql[64n+l]) >> (qq >= 2 ? 4 : 0) & 15
//    | ((qh[32n+l] >> 2qq) & 3) << 4) - 32,  scale scales[8n + l/16 + 2qq].
// Lane slot il (0..7) = half il/4, l in [8(il%4), +8): 32 weights. 2-byte loads (the
// 210-byte blocks are only 2-byte aligned).
static inline void rsl_mv_q6_k_body(device const uchar *w, device const float *x,
                                  device float *out, int K, int M, uint tg, uint sg,
                                  uint lane)
{
    const int nb = K / 256;
    const int row0 = ((int)tg * MV_NSG + (int)sg) * MV_R;
    const int il = (int)(lane & 7);
    const int n = il >> 2;
    const int l0 = (il & 3) * 8;
    float acc[MV_R];
    for (int r = 0; r < MV_R; ++r) acc[r] = 0.0f;
    for (int b = (int)(lane >> 3); b < nb; b += 4) {
        float4 xv[4][2];
        float xs[4];
        for (int qq = 0; qq < 4; ++qq) {
            device const float4 *xp =
                (device const float4 *)(x + b * 256 + n * 128 + qq * 32 + l0);
            xv[qq][0] = xp[0];
            xv[qq][1] = xp[1];
            xs[qq] = rsl_sum4(xv[qq][0]) + rsl_sum4(xv[qq][1]);
        }
        for (int r = 0; r < MV_R; ++r) {
            const int m = row0 + r;
            if (m >= M) break;
            device const uchar *blk = w + ((ulong)m * (ulong)nb + (ulong)b) * 210ul;
            device const ushort *qa = (device const ushort *)(blk + 64 * n + l0);
            device const ushort *qb = (device const ushort *)(blk + 64 * n + 32 + l0);
            device const ushort *qh = (device const ushort *)(blk + 128 + 32 * n + l0);
            device const char *sc6 = (device const char *)(blk + 192);
            const float d = rsl_f16_a2(blk + 208);
            const int is = 8 * n + (l0 >> 4);
            float dq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < 4; ++i) {
                const uint a = qa[i], bb = qb[i], h = qh[i];
                // two weights a step: byte 0 and byte 1 of each halfword
                for (int e = 0; e < 2; ++e) {
                    const uint ab = (a >> (8 * e)) & 0xFFu;
                    const uint bbb = (bb >> (8 * e)) & 0xFFu;
                    const uint hb = (h >> (8 * e)) & 0xFFu;
                    const int j = 2 * i + e;   // 0..7 within the lane's 8
                    const float x0 = xv[0][j >> 2][j & 3];
                    const float x1 = xv[1][j >> 2][j & 3];
                    const float x2 = xv[2][j >> 2][j & 3];
                    const float x3 = xv[3][j >> 2][j & 3];
                    dq[0] += (float)((ab & 15u) | ((hb & 3u) << 4)) * x0;
                    dq[1] += (float)((bbb & 15u) | (((hb >> 2) & 3u) << 4)) * x1;
                    dq[2] += (float)((ab >> 4) | (((hb >> 4) & 3u) << 4)) * x2;
                    dq[3] += (float)((bbb >> 4) | ((hb >> 6) << 4)) * x3;
                }
            }
            float s = 0.0f;
            for (int qq = 0; qq < 4; ++qq)
                s += (float)sc6[is + 2 * qq] * (dq[qq] - 32.0f * xs[qq]);
            acc[r] += d * s;
        }
    }
    for (int r = 0; r < MV_R; ++r) {
        const float v = simd_sum(acc[r]);
        const int m = row0 + r;
        if (lane == 0 && m < M) out[m] = v;
    }
}
RSL_MLXF_MV_PAIR(rsl_mlxf_mv_q6_k, rsl_mv_q6_k_body)

// Q8_0: 34 bytes / 32 = { f16 d; i8 qs[32] }. Lane slot il (0..3) = weights [8il, +8)
// of a block; 8 blocks a step. 2-byte loads.
static inline void rsl_mv_q8_0_body(device const uchar *w, device const float *x,
                                  device float *out, int K, int M, uint tg, uint sg,
                                  uint lane)
{
    const int nb = K / 32;
    const int row0 = ((int)tg * MV_NSG + (int)sg) * MV_R;
    const int il = (int)(lane & 3);
    float acc[MV_R];
    for (int r = 0; r < MV_R; ++r) acc[r] = 0.0f;
    for (int b = (int)(lane >> 2); b < nb; b += 8) {
        device const float4 *xp = (device const float4 *)(x + b * 32 + il * 8);
        const float4 x0 = xp[0], x1 = xp[1];
        for (int r = 0; r < MV_R; ++r) {
            const int m = row0 + r;
            if (m >= M) break;
            device const uchar *blk = w + ((ulong)m * (ulong)nb + (ulong)b) * 34ul;
            device const ushort *q = (device const ushort *)(blk + 2 + il * 8);
            const ushort q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
            const float4 a = float4((float)(char)(q0 & 0xFF), (float)(char)(q0 >> 8),
                                    (float)(char)(q1 & 0xFF), (float)(char)(q1 >> 8));
            const float4 c = float4((float)(char)(q2 & 0xFF), (float)(char)(q2 >> 8),
                                    (float)(char)(q3 & 0xFF), (float)(char)(q3 >> 8));
            acc[r] += rsl_f16_a2(blk) * (dot(a, x0) + dot(c, x1));
        }
    }
    for (int r = 0; r < MV_R; ++r) {
        const float v = simd_sum(acc[r]);
        const int m = row0 + r;
        if (lane == 0 && m < M) out[m] = v;
    }
}
RSL_MLXF_MV_PAIR(rsl_mlxf_mv_q8_0, rsl_mv_q8_0_body)

// Q4_0: 18 bytes / 32 = { f16 d; u8 qs[16] }: low nibble j = weight j, high = j + 16,
// value d * (nibble - 8). Lane slot il (0..3) = bytes [4il, +4): weights 4il..4il+3 and
// 16+4il..; 8 blocks a step. 2-byte loads.
static inline void rsl_mv_q4_0_body(device const uchar *w, device const float *x,
                                  device float *out, int K, int M, uint tg, uint sg,
                                  uint lane)
{
    const int nb = K / 32;
    const int row0 = ((int)tg * MV_NSG + (int)sg) * MV_R;
    const int il = (int)(lane & 3);
    float acc[MV_R];
    for (int r = 0; r < MV_R; ++r) acc[r] = 0.0f;
    for (int b = (int)(lane >> 2); b < nb; b += 8) {
        const float4 xl = *(device const float4 *)(x + b * 32 + il * 4);
        const float4 xh = *(device const float4 *)(x + b * 32 + 16 + il * 4);
        const float xs = rsl_sum4(xl) + rsl_sum4(xh);
        for (int r = 0; r < MV_R; ++r) {
            const int m = row0 + r;
            if (m >= M) break;
            device const uchar *blk = w + ((ulong)m * (ulong)nb + (ulong)b) * 18ul;
            device const ushort *q = (device const ushort *)(blk + 2 + il * 4);
            const uint u = (uint)q[0] | ((uint)q[1] << 16);
            const float4 lo = float4((float)(u & 15u), (float)((u >> 8) & 15u),
                                     (float)((u >> 16) & 15u), (float)((u >> 24) & 15u));
            const float4 hi = float4((float)((u >> 4) & 15u), (float)((u >> 12) & 15u),
                                     (float)((u >> 20) & 15u), (float)(u >> 28));
            acc[r] += rsl_f16_a2(blk) * (dot(lo, xl) + dot(hi, xh) - 8.0f * xs);
        }
    }
    for (int r = 0; r < MV_R; ++r) {
        const float v = simd_sum(acc[r]);
        const int m = row0 + r;
        if (lane == 0 && m < M) out[m] = v;
    }
}
RSL_MLXF_MV_PAIR(rsl_mlxf_mv_q4_0, rsl_mv_q4_0_body)

// The other 32-weight-block formats, as Q4_0's lanes: slot il (0..3) of a block is qs
// bytes [4il, +4) — weights 4il.. (low nibbles) and 16 + 4il.. (high) — 8 blocks a step,
// 2-byte loads (the blocks are 2-byte aligned only). Layouts (the GGUF blocks):
//   Q5_0   22 bytes: { f16 d; u32 qh; u8 qs[16] }        d * (q - 16), q = nibble | bit << 4
//   Q5_1   24 bytes: { f16 d; f16 m; u32 qh; u8 qs[16] } d * q + m
//   Q4_1   20 bytes: { f16 d; f16 m; u8 qs[16] }         d * nibble + m
//   IQ4_NL 18 bytes: { f16 d; u8 qs[16] }                d * KV[nibble]
// qh bit j is weight j's fifth bit. The offsets (Q5_0's -16, the minimum m) fold as a scale
// times the lane's activation sum.
constant float RSL_IQ4NL_KV[16] = {-127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f,
                                   -10.0f, 1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f,
                                   113.0f};

// Block bytes, qs offset and qh offset (-1: none) of format F (constants after folding).
#define RSL_B32_BYTES(F) ((F) == RSL_MLXF_Q5_0 ? 22 : (F) == RSL_MLXF_Q5_1 ? 24 : (F) == RSL_MLXF_Q4_1 ? 20 : 18)
#define RSL_B32_QS(F) ((F) == RSL_MLXF_Q5_0 ? 6 : (F) == RSL_MLXF_Q5_1 ? 8 : (F) == RSL_MLXF_Q4_1 ? 4 : 2)
#define RSL_B32_QH(F) ((F) == RSL_MLXF_Q5_0 ? 2 : (F) == RSL_MLXF_Q5_1 ? 4 : -1)

// Four bits b0..b3 to bit 4 of bytes 0..3 (b_i * 2^(7i) lands at bit 8i for i = j and at a
// bit the mask drops otherwise; the terms' bits are all distinct, so nothing carries).
static inline uint rsl_spread4_b4(uint b) { return ((b * 0x00204081u) & 0x01010101u) << 4; }
static inline float4 rsl_bytes_f4(uint u) {
    return float4((float)(u & 0xFFu), (float)((u >> 8) & 0xFFu), (float)((u >> 16) & 0xFFu),
                  (float)(u >> 24));
}
static inline uint rsl_u32_a2(device const uchar *p) {
    device const ushort *h = (device const ushort *)p;
    return (uint)h[0] | ((uint)h[1] << 16);
}

// Lane il's dot of its 8 weights of block `blk` with (xl, xh); xs = their activations' sum.
template <int F>
static inline float rsl_b32_lane(device const uchar *blk, int il, float4 xl, float4 xh, float xs) {
    const float d = rsl_f16_a2(blk);
    const uint u = rsl_u32_a2(blk + RSL_B32_QS(F) + 4 * il);
    if (F == RSL_MLXF_IQ4_NL) {
        const float4 lo = float4(RSL_IQ4NL_KV[u & 15u], RSL_IQ4NL_KV[(u >> 8) & 15u],
                                 RSL_IQ4NL_KV[(u >> 16) & 15u], RSL_IQ4NL_KV[(u >> 24) & 15u]);
        const float4 hi = float4(RSL_IQ4NL_KV[(u >> 4) & 15u], RSL_IQ4NL_KV[(u >> 12) & 15u],
                                 RSL_IQ4NL_KV[(u >> 20) & 15u], RSL_IQ4NL_KV[u >> 28]);
        return d * (dot(lo, xl) + dot(hi, xh));
    }
    uint lo = u & 0x0F0F0F0Fu, hi = (u >> 4) & 0x0F0F0F0Fu;
    if (RSL_B32_QH(F) >= 0) {
        const uint qh = rsl_u32_a2(blk + RSL_B32_QH(F));
        lo |= rsl_spread4_b4((qh >> (4 * il)) & 15u);
        hi |= rsl_spread4_b4((qh >> (16 + 4 * il)) & 15u);
    }
    const float s = dot(rsl_bytes_f4(lo), xl) + dot(rsl_bytes_f4(hi), xh);
    if (F == RSL_MLXF_Q5_0) return d * (s - 16.0f * xs);
    return d * s + rsl_f16_a2(blk + 2) * xs;   // Q5_1 / Q4_1: + m
}

template <int F>
static inline void rsl_mv_b32(device const uchar *w, device const float *x, device float *out,
                              int K, int M, uint tg, uint sg, uint lane) {
    const int nb = K / 32;
    const int row0 = ((int)tg * MV_NSG + (int)sg) * MV_R;
    const int il = (int)(lane & 3);
    float acc[MV_R];
    for (int r = 0; r < MV_R; ++r) acc[r] = 0.0f;
    for (int b = (int)(lane >> 2); b < nb; b += 8) {
        const float4 xl = *(device const float4 *)(x + b * 32 + il * 4);
        const float4 xh = *(device const float4 *)(x + b * 32 + 16 + il * 4);
        const float xs = rsl_sum4(xl) + rsl_sum4(xh);
        for (int r = 0; r < MV_R; ++r) {
            const int m = row0 + r;
            if (m >= M) break;
            device const uchar *blk = w + ((ulong)m * (ulong)nb + (ulong)b) * (ulong)RSL_B32_BYTES(F);
            acc[r] += rsl_b32_lane<F>(blk, il, xl, xh, xs);
        }
    }
    for (int r = 0; r < MV_R; ++r) {
        const float v = simd_sum(acc[r]);
        const int m = row0 + r;
        if (lane == 0 && m < M) out[m] = v;
    }
}

template <int F>
static inline void rsl_mv_b32_body(device const uchar *w, device const float *x,
                                   device float *out, int K, int M, uint tg, uint sg,
                                   uint lane) {
    rsl_mv_b32<F>(w, x, out, K, M, tg, sg, lane);
}
#define RSL_MLXF_MV32(NAME, F) RSL_MLXF_MV_PAIR(NAME, rsl_mv_b32_body<F>)

RSL_MLXF_MV32(rsl_mlxf_mv_q5_0, RSL_MLXF_Q5_0)
RSL_MLXF_MV32(rsl_mlxf_mv_q5_1, RSL_MLXF_Q5_1)
RSL_MLXF_MV32(rsl_mlxf_mv_q4_1, RSL_MLXF_Q4_1)
RSL_MLXF_MV32(rsl_mlxf_mv_iq4_nl, RSL_MLXF_IQ4_NL)

// ---------------------------------------------------------------------------------
// 16 consecutive weights of a row, from column k (a multiple of 16), dequantized.
// ---------------------------------------------------------------------------------

static inline void rsl_deq16_q4_k(device const uchar *row, int k, thread float *v) {
    const int b = k >> 8;
    const int kin = k & 255;
    const int g = kin >> 6;
    const int off = kin & 63;
    const int hi = off >> 5;          // 0: low nibbles (sub-block 2g), 1: high (2g+1)
    const int bo = off & 31;          // 0 or 16
    device const uchar *blk = row + (ulong)b * 144ul;
    const float d = rsl_f16_at(blk);
    const float dmin = rsl_f16_at(blk + 2);
    float sc, mn;
    rsl_q4k_sm(blk + 4, 2 * g + hi, sc, mn);
    const float ds = d * sc;
    const float dm = dmin * mn;
    device const uint *q = (device const uint *)(blk + 16 + g * 32 + bo);
    const uint sh = (uint)hi * 4u;
    for (int i = 0; i < 4; ++i) {
        const uint u = q[i] >> sh;
        v[4 * i + 0] = ds * (float)(u & 15u) - dm;
        v[4 * i + 1] = ds * (float)((u >> 8) & 15u) - dm;
        v[4 * i + 2] = ds * (float)((u >> 16) & 15u) - dm;
        v[4 * i + 3] = ds * (float)((u >> 24) & 15u) - dm;
    }
}

static inline void rsl_deq16_q6_k(device const uchar *row, int k, thread float *v) {
    const int b = k >> 8;
    const int kin = k & 255;
    const int n = kin >> 7;
    const int r = kin & 127;
    const int qq = r >> 5;
    const int l0 = r & 31;            // 0 or 16
    device const uchar *blk = row + (ulong)b * 210ul;
    device const ushort *ql = (device const ushort *)(blk + 64 * n + (qq & 1) * 32 + l0);
    device const ushort *qh = (device const ushort *)(blk + 128 + 32 * n + l0);
    const uint nsh = (uint)(qq >> 1) * 4u;
    const uint hsh = (uint)qq * 2u;
    const float ds = rsl_f16_at(blk + 208) * (float)((device const char *)(blk + 192))[8 * n + (l0 >> 4) + 2 * qq];
    for (int i = 0; i < 8; ++i) {
        const uint a = ql[i], h = qh[i];
        for (int e = 0; e < 2; ++e) {
            const uint lo = ((a >> (8 * e)) >> nsh) & 15u;
            const uint hb = (((h >> (8 * e)) & 0xFFu) >> hsh) & 3u;
            v[2 * i + e] = ds * (float)((int)(lo | (hb << 4)) - 32);
        }
    }
}

static inline void rsl_deq16_q8_0(device const uchar *row, int k, thread float *v) {
    device const uchar *blk = row + (ulong)(k >> 5) * 34ul;
    const float d = rsl_f16_at(blk);
    device const ushort *q = (device const ushort *)(blk + 2 + (k & 31));
    for (int i = 0; i < 8; ++i) {
        const ushort u = q[i];
        v[2 * i + 0] = d * (float)(char)(u & 0xFF);
        v[2 * i + 1] = d * (float)(char)(u >> 8);
    }
}

static inline void rsl_deq16_q4_0(device const uchar *row, int k, thread float *v) {
    device const uchar *blk = row + (ulong)(k >> 5) * 18ul;
    const float d = rsl_f16_at(blk);
    device const ushort *q = (device const ushort *)(blk + 2);
    const uint sh = (uint)((k & 31) >> 4) * 4u;   // weights 16..31 are the high nibbles
    for (int i = 0; i < 8; ++i) {
        const uint u = (uint)q[i] >> sh;
        v[2 * i + 0] = d * ((float)(u & 15u) - 8.0f);
        v[2 * i + 1] = d * ((float)((u >> 8) & 15u) - 8.0f);
    }
}

template <int F>
static inline void rsl_deq16_b32(device const uchar *row, int k, thread float *v) {
    device const uchar *blk = row + (ulong)(k >> 5) * (ulong)RSL_B32_BYTES(F);
    const float d = rsl_f16_a2(blk);
    const int hi = (k & 31) >> 4;     // 0: low nibbles (weights 0..15), 1: high (16..31)
    const uint sh = (uint)hi * 4u;
    device const ushort *q = (device const ushort *)(blk + RSL_B32_QS(F));
    if (F == RSL_MLXF_IQ4_NL) {
        for (int i = 0; i < 8; ++i) {
            const uint u = (uint)q[i] >> sh;
            v[2 * i + 0] = d * RSL_IQ4NL_KV[u & 15u];
            v[2 * i + 1] = d * RSL_IQ4NL_KV[(u >> 8) & 15u];
        }
        return;
    }
    uint hb = 0;
    if (RSL_B32_QH(F) >= 0) hb = rsl_u32_a2(blk + RSL_B32_QH(F)) >> (16u * (uint)hi);
    const float off = F == RSL_MLXF_Q5_0 ? -16.0f * d : (F == RSL_MLXF_Q5_1 || F == RSL_MLXF_Q4_1)
                                                            ? rsl_f16_a2(blk + 2) : 0.0f;
    for (int i = 0; i < 8; ++i) {
        const uint u = (uint)q[i] >> sh;
        const uint q0 = (u & 15u) | (((hb >> (2 * i)) & 1u) << 4);
        const uint q1 = ((u >> 8) & 15u) | (((hb >> (2 * i + 1)) & 1u) << 4);
        v[2 * i + 0] = d * (float)q0 + off;
        v[2 * i + 1] = d * (float)q1 + off;
    }
}

// ---------------------------------------------------------------------------------
// Prefill GEMM: out[n*M + m] = sum_k W[m,k] x[n*K + k], n < N. Grid: (ceil(M/64),
// ceil(N/32)) threadgroups of 128 threads (4 simdgroups). K % 32 == 0 (every format's
// block; the K-quants need K % 256 == 0, checked by the .mm). x 16-byte aligned.
// Each K step: thread t dequantizes 16 weights (row t/2, half t%2) into sW and loads 8
// activations (token t/4, part t%4) into sX; simdgroup s multiplies rows 16s..16s+15
// by all 32 tokens.
// ---------------------------------------------------------------------------------

template <int F>
static inline void rsl_gemm_body(
    device const uchar *w, device const float *x, device float *out,
    int K, int M, int N, uint2 tgp, uint tid, uint sg,
    threadgroup float *sW, threadgroup float *sX)
{
    const int m0 = (int)tgp.x * GM_BM;
    const int n0 = (int)tgp.y * GM_BN;
    ulong rb;
    if (F == RSL_MLXF_Q4_K) rb = (ulong)(K / 256) * 144ul;
    else if (F == RSL_MLXF_Q6_K) rb = (ulong)(K / 256) * 210ul;
    else if (F == RSL_MLXF_Q8_0) rb = (ulong)(K / 32) * 34ul;
    else if (F == RSL_MLXF_Q4_0) rb = (ulong)(K / 32) * 18ul;
    else rb = (ulong)(K / 32) * (ulong)RSL_B32_BYTES(F);

    simdgroup_float8x8 acc[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int wr = (int)(tid >> 1);       // W tile row this thread dequantizes
    const int wh = (int)(tid & 1) * 16;   // its 16-column half
    const int xt = (int)(tid >> 2);       // X tile token this thread loads
    const int xp = (int)(tid & 3) * 8;    // its 8 columns
    const int wm = m0 + wr;
    const int xn = n0 + xt;
    device const uchar *wrow = w + (ulong)min(wm, M - 1) * rb;
    device const float *xrow = x + (ulong)min(xn, N - 1) * (ulong)K;

    for (int k0 = 0; k0 < K; k0 += GM_BK) {
        {
            float v[16];
            if (F == RSL_MLXF_Q4_K) rsl_deq16_q4_k(wrow, k0 + wh, v);
            else if (F == RSL_MLXF_Q6_K) rsl_deq16_q6_k(wrow, k0 + wh, v);
            else if (F == RSL_MLXF_Q8_0) rsl_deq16_q8_0(wrow, k0 + wh, v);
            else if (F == RSL_MLXF_Q4_0) rsl_deq16_q4_0(wrow, k0 + wh, v);
            else rsl_deq16_b32<F>(wrow, k0 + wh, v);
            // Rows past M read row M-1 (in bounds) and store zeros — a select, not a
            // multiply by 0, which would keep a NaN.
            threadgroup float *dst = sW + wr * GM_LD + wh;
            const bool keep = wm < M;
            for (int j = 0; j < 16; ++j) dst[j] = keep ? v[j] : 0.0f;
        }
        {
            device const float4 *src = (device const float4 *)(xrow + k0 + xp);
            const bool keep = xn < N;
            const float4 a = keep ? src[0] : float4(0.0f);
            const float4 b = keep ? src[1] : float4(0.0f);
            threadgroup float *dst = sX + xt * GM_LD + xp;
            dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
            dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < GM_BK; kk += 8) {
            simdgroup_float8x8 a[2], b[4];
            for (int i = 0; i < 2; ++i)
                simdgroup_load(a[i], sW + ((int)sg * 16 + i * 8) * GM_LD + kk, GM_LD);
            for (int j = 0; j < 4; ++j)
                simdgroup_load(b[j], sX + (j * 8) * GM_LD + kk, GM_LD, ulong2(0, 0), true);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Stage the 64 x 32 tile token-major ([n][m], stride GM_LDC — sW is large enough:
    // 32 * 68 <= 64 * 36), then store it with the edge checks, consecutive threads on
    // consecutive outputs of a token.
    threadgroup float *sC = sW;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], sC + (j * 8) * GM_LDC + ((int)sg * 16 + i * 8), GM_LDC,
                            ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = (int)tid; e < GM_BN * GM_BM; e += 128) {
        const int t = e / GM_BM;
        const int mm = e - t * GM_BM;
        const int n = n0 + t;
        const int m = m0 + mm;
        if (n < N && m < M) out[(ulong)n * (ulong)M + (ulong)m] = sC[t * GM_LDC + mm];
    }
}

#define RSL_MLXF_GEMM(NAME, F)                                                         \
kernel void NAME(                                                                      \
    device const uchar *w   [[buffer(0)]],                                             \
    device const float *x   [[buffer(1)]],                                             \
    device       float *out [[buffer(2)]],                                             \
    constant int &K         [[buffer(3)]],                                             \
    constant int &M         [[buffer(4)]],                                             \
    constant int &N         [[buffer(5)]],                                             \
    uint2 tgp               [[threadgroup_position_in_grid]],                          \
    uint tid                [[thread_index_in_threadgroup]],                           \
    uint sg                 [[simdgroup_index_in_threadgroup]])                        \
{                                                                                      \
    threadgroup float sW[GM_BM * GM_LD];                                               \
    threadgroup float sX[GM_BN * GM_LD];                                               \
    rsl_gemm_body<F>(w, x, out, K, M, N, tgp, tid, sg, sW, sX);                        \
}

RSL_MLXF_GEMM(rsl_mlxf_gemm_q4_k, RSL_MLXF_Q4_K)
RSL_MLXF_GEMM(rsl_mlxf_gemm_q6_k, RSL_MLXF_Q6_K)
RSL_MLXF_GEMM(rsl_mlxf_gemm_q8_0, RSL_MLXF_Q8_0)
RSL_MLXF_GEMM(rsl_mlxf_gemm_q4_0, RSL_MLXF_Q4_0)
RSL_MLXF_GEMM(rsl_mlxf_gemm_q5_0, RSL_MLXF_Q5_0)
RSL_MLXF_GEMM(rsl_mlxf_gemm_q5_1, RSL_MLXF_Q5_1)
RSL_MLXF_GEMM(rsl_mlxf_gemm_q4_1, RSL_MLXF_Q4_1)
RSL_MLXF_GEMM(rsl_mlxf_gemm_iq4_nl, RSL_MLXF_IQ4_NL)
