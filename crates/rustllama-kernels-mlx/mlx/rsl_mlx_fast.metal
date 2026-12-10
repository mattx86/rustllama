// rsl_mlx_fast.metal — the Metal backend's fast decode matvecs and prefill GEMMs for the
// common weight formats: Q4_K, Q6_K, Q8_0, Q4_0, the other 32-weight-block formats
// (Q5_0, Q5_1, Q4_1, IQ4_NL — what a Q4_K_M model stores its tensors of a K that is not a
// multiple of 256 in: Gemma 3 1B's d_model 1152 puts q / k / v / gate / up in Q5_0), and
// the other K-quants Q5_K, Q3_K, Q2_K, IQ4_XS (the bulk of Q4_K_S / Q5_K_M / Q3_K_M / Q2_K /
// IQ4_XS models: Qwen3.5-4B Q4_K_S keeps every DeltaNet layer's ssm_out in Q5_K), and the IQ
// grid formats IQ3_S / IQ3_XXS / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ1_M (IQ3_M / IQ3_XXS / IQ2
// / IQ1 models; their tables are the generated iq_grids_metal.h every backend shares).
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
#define RSL_MLXF_Q5_K 8
#define RSL_MLXF_Q3_K 9
#define RSL_MLXF_Q2_K 10
#define RSL_MLXF_IQ4_XS 11
#define RSL_MLXF_IQ3_S 12
#define RSL_MLXF_IQ3_XXS 13
#define RSL_MLXF_IQ2_XXS 14
#define RSL_MLXF_IQ2_XS 15
#define RSL_MLXF_IQ2_S 16
#define RSL_MLXF_IQ1_S 17
#define RSL_MLXF_IQ1_M 18

// The IQ codebooks and their derived forms (IQ*_GRID_MLX, KSIGN_MASK_MLX, IQ1S_NIB_MLX), generated
// by build.rs from rustllama-gguf's tables (rustllama-kernels-common's IqTables).
#include "iq_grids_metal.h"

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

// The 6-bit scales / minimums of sub-blocks 2g and 2g + 1 (g 0..3) from the 12 packed bytes
// read as three words (4-byte aligned), branch-free: the four low ones are the words' low six
// bits, the four high ones a nibble of the third word with two bits of the first / second.
// rsl_q4k_sm's per-lane branch split a decode simdgroup's lanes (g < 2, g >= 2) into two passes
// over byte loads: the Q4_K matvec 3-7% slower (4096x4096 93.4 -> 90.3 us, 9728x2560 146.8 ->
// 136.9 on an M4).
static inline void rsl_q4k_sm2(device const uint *sb, int g, thread float &sc0, thread float &mn0,
                               thread float &sc1, thread float &mn1) {
    const uint u0 = sb[0], u1 = sb[1], u2 = sb[2];
    const bool hq = g >= 2;
    const uint scw = hq ? ((u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u)) : (u0 & 0x3f3f3f3fu);
    const uint mnw = hq ? (((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u)) : (u1 & 0x3f3f3f3fu);
    const uint s0 = (uint)((2 * g) & 3) * 8u;
    sc0 = (float)((scw >> s0) & 63u);
    sc1 = (float)((scw >> (s0 + 8u)) & 63u);
    mn0 = (float)((mnw >> s0) & 63u);
    mn1 = (float)((mnw >> (s0 + 8u)) & 63u);
}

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
            rsl_q4k_sm2((device const uint *)(blk + 4), g, sc0, mn0, sc1, mn1);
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

// Q5_K: 176 bytes / 256 = { f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] } —
// Q4_K's layout plus a fifth bit a weight: weight 64g + l (low nibble of qs[32g + l]) takes
// bit 2g of qh[l], weight 64g + 32 + l (high nibble) bit 2g + 1. Q4_K's lanes: a lane's 16
// qh bytes cover the same l as its qs bytes. w 4-byte aligned.
static inline void rsl_mv_q5_k_body(device const uchar *w, device const float *x,
                                    device float *out, int K, int M, uint tg, uint sg,
                                    uint lane)
{
    const int nb = K / 256;
    const int row0 = ((int)tg * MV_NSG + (int)sg) * MV_R;
    const int il = (int)(lane & 7);
    const int g = il >> 1;
    const int hf = il & 1;
    const uint sl = 2u * (uint)g;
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
            device const uchar *blk = w + ((ulong)m * (ulong)nb + (ulong)b) * 176ul;
            const float d = rsl_f16_a2(blk);
            const float dmin = rsl_f16_a2(blk + 2);
            float sc0, mn0, sc1, mn1;
            rsl_q4k_sm2((device const uint *)(blk + 4), g, sc0, mn0, sc1, mn1);
            device const uint *q = (device const uint *)(blk + 48 + g * 32 + hf * 16);
            device const uint *qh = (device const uint *)(blk + 16 + hf * 16);
            float dl = 0.0f, dh = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const uint u = q[i], h = qh[i];
                const uint lo = (u & 0x0F0F0F0Fu) | (((h >> sl) & 0x01010101u) << 4);
                const uint hi = ((u >> 4) & 0x0F0F0F0Fu) | (((h >> (sl + 1u)) & 0x01010101u) << 4);
                dl += dot(rsl_bytes_f4(lo), xlo[i]);
                dh += dot(rsl_bytes_f4(hi), xhi[i]);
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
RSL_MLXF_MV_PAIR(rsl_mlxf_mv_q5_k, rsl_mv_q5_k_body)

// Q3_K / Q2_K: half n (0..1) of 128 weights, shift j (0..3), l in 0..32: weight
// 128n + 32j + l is 2 bits of qs[32n + l] at 2j, its scale index 8n + 2j + l/16.
//   Q3_K 110 bytes = { u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d }: plus bit 4n + j of
//        hmask[l] as bit 2, minus 4, times d * (scale - 32) — the 16 6-bit scales packed
//        low 4 bits in byte s (s < 8) / byte s - 8's high nibble, high 2 bits in byte
//        8 + s % 4 at 2 (s / 4). 2-byte aligned.
//   Q2_K  84 bytes = { u8 scales[16]; u8 qs[64]; f16 d; f16 dmin }: d (sc & 15) q -
//        dmin (sc >> 4), sc = scales[index]. 4-byte aligned.
// Q6_K's lanes: slot il = half il/4, l in [8(il%4), +8) for all four shifts (32 weights), the
// -4 / minimum folded as a scale times the shift's activation sum.
static inline float rsl_q3k_scale(device const uchar *sc, int s) {
    const int lo = s < 8 ? (int)(sc[s] & 15) : (int)(sc[s - 8] >> 4);
    const int hi = (int)(sc[8 + (s & 3)] >> (2 * (s >> 2))) & 3;
    return (float)((lo | (hi << 4)) - 32);
}

template <int F>
static inline void rsl_mv_q32_body(device const uchar *w, device const float *x,
                                   device float *out, int K, int M, uint tg, uint sg,
                                   uint lane)
{
    const int nb = K / 256;
    const int row0 = ((int)tg * MV_NSG + (int)sg) * MV_R;
    const int il = (int)(lane & 7);
    const int n = il >> 2;
    const int l0 = (il & 3) * 8;
    const int h16 = l0 >> 4;
    const ulong bb = F == RSL_MLXF_Q3_K ? 110ul : 84ul;
    float acc[MV_R];
    for (int r = 0; r < MV_R; ++r) acc[r] = 0.0f;
    for (int b = (int)(lane >> 3); b < nb; b += 4) {
        float4 xv[4][2];
        float xs[4];
        for (int j = 0; j < 4; ++j) {
            device const float4 *xp =
                (device const float4 *)(x + b * 256 + n * 128 + j * 32 + l0);
            xv[j][0] = xp[0];
            xv[j][1] = xp[1];
            xs[j] = rsl_sum4(xv[j][0]) + rsl_sum4(xv[j][1]);
        }
        for (int r = 0; r < MV_R; ++r) {
            const int m = row0 + r;
            if (m >= M) break;
            device const uchar *blk = w + ((ulong)m * (ulong)nb + (ulong)b) * bb;
            if (F == RSL_MLXF_Q3_K) {
                const uint q0 = rsl_u32_a2(blk + 32 + 32 * n + l0);
                const uint q1 = rsl_u32_a2(blk + 32 + 32 * n + l0 + 4);
                const uint h0 = rsl_u32_a2(blk + l0);
                const uint h1 = rsl_u32_a2(blk + l0 + 4);
                float s = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const uint qs = 2u * (uint)j, hs = 4u * (uint)n + (uint)j;
                    const uint a0 = ((q0 >> qs) & 0x03030303u) | (((h0 >> hs) & 0x01010101u) << 2);
                    const uint a1 = ((q1 >> qs) & 0x03030303u) | (((h1 >> hs) & 0x01010101u) << 2);
                    const float dj = dot(rsl_bytes_f4(a0), xv[j][0])
                                     + dot(rsl_bytes_f4(a1), xv[j][1]) - 4.0f * xs[j];
                    s += rsl_q3k_scale(blk + 96, 8 * n + 2 * j + h16) * dj;
                }
                acc[r] += rsl_f16_a2(blk + 108) * s;
            } else {
                device const uint *qp = (device const uint *)(blk + 16 + 32 * n + l0);
                const uint q0 = qp[0], q1 = qp[1];
                float sd = 0.0f, sm = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const uint sc = (uint)blk[8 * n + 2 * j + h16];
                    const uint qs = 2u * (uint)j;
                    const float dj = dot(rsl_bytes_f4((q0 >> qs) & 0x03030303u), xv[j][0])
                                     + dot(rsl_bytes_f4((q1 >> qs) & 0x03030303u), xv[j][1]);
                    sd += (float)(sc & 15u) * dj;
                    sm += (float)(sc >> 4) * xs[j];
                }
                acc[r] += rsl_f16_a2(blk + 80) * sd - rsl_f16_a2(blk + 82) * sm;
            }
        }
    }
    for (int r = 0; r < MV_R; ++r) {
        const float v = simd_sum(acc[r]);
        const int m = row0 + r;
        if (lane == 0 && m < M) out[m] = v;
    }
}
RSL_MLXF_MV_PAIR(rsl_mlxf_mv_q3_k, rsl_mv_q32_body<RSL_MLXF_Q3_K>)
RSL_MLXF_MV_PAIR(rsl_mlxf_mv_q2_k, rsl_mv_q32_body<RSL_MLXF_Q2_K>)

// IQ4_XS: 136 bytes / 256 = { f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] }. Sub-block
// ib (0..7) of 32: qs[16ib + j]'s low nibble is weight 32ib + j, its high 32ib + 16 + j,
// value d (ls - 32) KV[nibble], ls = nibble ib % 2 of scales_l[ib / 2] | (scales_h >> 2ib &
// 3) << 4. Lane slot il = sub-block il (32 weights). w 4-byte aligned.
static inline float rsl_iq4xs_ls(device const uchar *blk, int ib) {
    const uint sh = (uint)*(device const ushort *)(blk + 2);
    const uint lo = ((uint)blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
    return (float)((int)(lo | (((sh >> (2 * ib)) & 3u) << 4)) - 32);
}

static inline void rsl_mv_iq4_xs_body(device const uchar *w, device const float *x,
                                      device float *out, int K, int M, uint tg, uint sg,
                                      uint lane)
{
    const int nb = K / 256;
    const int row0 = ((int)tg * MV_NSG + (int)sg) * MV_R;
    const int ib = (int)(lane & 7);
    float acc[MV_R];
    for (int r = 0; r < MV_R; ++r) acc[r] = 0.0f;
    for (int b = (int)(lane >> 3); b < nb; b += 4) {
        device const float4 *xp = (device const float4 *)(x + b * 256 + ib * 32);
        float4 xl[4], xh[4];
        for (int i = 0; i < 4; ++i) {
            xl[i] = xp[i];
            xh[i] = xp[4 + i];
        }
        for (int r = 0; r < MV_R; ++r) {
            const int m = row0 + r;
            if (m >= M) break;
            device const uchar *blk = w + ((ulong)m * (ulong)nb + (ulong)b) * 136ul;
            device const uint *q = (device const uint *)(blk + 8 + 16 * ib);
            float s = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const uint u = q[i];
                const float4 lo = float4(RSL_IQ4NL_KV[u & 15u], RSL_IQ4NL_KV[(u >> 8) & 15u],
                                         RSL_IQ4NL_KV[(u >> 16) & 15u], RSL_IQ4NL_KV[(u >> 24) & 15u]);
                const float4 hi = float4(RSL_IQ4NL_KV[(u >> 4) & 15u], RSL_IQ4NL_KV[(u >> 12) & 15u],
                                         RSL_IQ4NL_KV[(u >> 20) & 15u], RSL_IQ4NL_KV[u >> 28]);
                s += dot(lo, xl[i]) + dot(hi, xh[i]);
            }
            acc[r] += rsl_f16_a2(blk) * rsl_iq4xs_ls(blk, ib) * s;
        }
    }
    for (int r = 0; r < MV_R; ++r) {
        const float v = simd_sum(acc[r]);
        const int m = row0 + r;
        if (lane == 0 && m < M) out[m] = v;
    }
}
RSL_MLXF_MV_PAIR(rsl_mlxf_mv_iq4_xs, rsl_mv_iq4_xs_body)

// ---------------------------------------------------------------------------------
// The IQ grid formats: 256-weight super-blocks (K % 256), 2-byte aligned, every word read
// through rsl_u32_a2. Sub-block ib (0..7) is 32 weights = four 8-weight groups l:
//   IQ2_XXS  66 = { f16 d; u32 q[16] }: q[2ib] four grid indices (a byte each), q[2ib + 1]
//            four 7-bit sign indices at 7l and the scale s at 28: d (2s + 1) / 8.
//   IQ2_XS   74 = { f16 d; u16 q[32]; u8 sc[8] }: q[4ib + l] = 9-bit grid index | 7-bit sign
//            index << 9; scale nibble l / 2 of sc[ib] (per 16 weights).
//   IQ2_S    82 = { f16 d; u8 qs[32]; u8 signs[32]; u8 qh[8]; u8 sc[8] }: grid index qs[4ib + l]
//            | (qh[ib] >> 2l & 3) << 8, sign byte signs[4ib + l]; IQ2_XS's scales.
//   IQ3_XXS  98 = { f16 d; u8 qs[64]; u32 sas[8] }: grid entries (4 weights) qs[8ib + 2l], + 1;
//            sas[ib]'s 7-bit sign index at 7l, scale s at 28: d (2s + 1) / 4.
//   IQ3_S   110 = { f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 sc[4] }: 9-bit grid indices
//            (qh[ib] bit 2l / 2l + 1 the ninth), sign byte signs[4ib + l], d (2s + 1).
//   IQ1_S    50 = { f16 d; u8 qs[32]; u16 qh[8] }: index qs[4ib + l] | (qh[ib] >> 3l & 7) << 8,
//            d (2 (qh >> 12 & 7) + 1) (g + delta), delta -1/8 where qh bit 15 is set, else 1/8.
//   IQ1_M    56 = { u8 qs[32]; u8 qh[16]; u16 sc[4] }: d's 16 bits the top nibbles of sc; a
//            group's 3 high index bits and delta sign (bit 3) one nibble of qh[2ib..]; 3-bit
//            scales per 16 weights in sc[ib / 2].
// rsl_iq_dec gives a group's eight values as two words of int8 (the signs applied to the
// packed grid bytes: byte mask m = 0xFF where negative, (g ^ m) + (m & 0x01010101) — no grid
// value is 0, so no byte carries into the next), and its scale. IQ1 reads IQ1S_NIB (codes
// g + 1 as nibbles — elements 0..3 the low nibbles of the word's bytes, 4..7 the high — 8 KB
// where the u64 grid is 16) and gives the unsigned codes with off = delta - 1 (value = scale
// (code + off)), which the decode matvec takes through the group's activation sum. One
// decoder for the decode matvec (tables staged in threadgroup memory) and the GEMMs'
// dequant (the constant tables).
// ---------------------------------------------------------------------------------
#define RSL_IQ_BYTES(F)                                                                \
    ((F) == RSL_MLXF_IQ3_S ? 110 : (F) == RSL_MLXF_IQ3_XXS ? 98 : (F) == RSL_MLXF_IQ2_XXS ? 66 \
     : (F) == RSL_MLXF_IQ2_XS ? 74 : (F) == RSL_MLXF_IQ2_S ? 82 : (F) == RSL_MLXF_IQ1_S ? 50 : 56)
#define RSL_IQ_IS2(F) ((F) == RSL_MLXF_IQ2_XXS || (F) == RSL_MLXF_IQ2_XS || (F) == RSL_MLXF_IQ2_S)
#define RSL_IQ_IS1(F) ((F) == RSL_MLXF_IQ1_S || (F) == RSL_MLXF_IQ1_M)
// Entries of the IQ2 grids (the sign masks follow them in the decode's staged table).
#define RSL_IQ2_NG(F) ((F) == RSL_MLXF_IQ2_XXS ? 256 : (F) == RSL_MLXF_IQ2_XS ? 512 : 1024)

static inline uint rsl_iq_sgn(uint g, uint m) { return (g ^ m) + (m & 0x01010101u); }
// Byte j = 0xFF where bit j of the nibble is set (the bits spread to the bytes' bit 0 by
// one multiply with no carries, as rsl_spread4_b4).
static inline uint rsl_iq_nmask(uint n) { return ((n * 0x00204081u) & 0x01010101u) * 0xFFu; }
static inline float4 rsl_c4(uint u) { return float4(as_type<char4>(u)); }
static inline float4 rsl_u4(uint u) { return float4(as_type<uchar4>(u)); }

// Groups l0 .. l0 + NL - 1 of sub-block ib of block `blk`: q[i] their int8 words (IQ1: codes),
// sc[i] their scales, off[i] the IQ1 offset (0 otherwise). grid / smask: the format's grid
// (u64 for IQ2, u32 for IQ3, IQ1S_NIB for IQ1) and KSIGN_MASK, in any address space.
template <int F, int NL, typename G, typename S>
static inline void rsl_iq_dec(device const uchar *blk, int ib, int l0, G grid, S smask,
                              thread uint2 *q, thread float *sc, thread float *off)
{
    if (F == RSL_MLXF_IQ2_XXS) {
        const uint a0 = rsl_u32_a2(blk + 2 + 8 * ib), a1 = rsl_u32_a2(blk + 6 + 8 * ib);
        const float s = rsl_f16_a2(blk) * (float)(2u * (a1 >> 28) + 1u) * 0.125f;
        for (int i = 0; i < NL; ++i) {
            const uint l = (uint)(l0 + i);
            const ulong g = grid[(a0 >> (8u * l)) & 255u];
            const ulong m = smask[(a1 >> (7u * l)) & 127u];
            q[i] = uint2(rsl_iq_sgn((uint)g, (uint)m), rsl_iq_sgn((uint)(g >> 32), (uint)(m >> 32)));
            sc[i] = s;
            off[i] = 0.0f;
        }
    } else if (F == RSL_MLXF_IQ2_XS || F == RSL_MLXF_IQ2_S) {
        const float d = rsl_f16_a2(blk) * 0.125f;
        const uint scb = (uint)blk[(F == RSL_MLXF_IQ2_XS ? 66 : 74) + ib];
        uint p0, p1, qh = 0;
        if (F == RSL_MLXF_IQ2_XS) {
            p0 = rsl_u32_a2(blk + 2 + 8 * ib);
            p1 = rsl_u32_a2(blk + 6 + 8 * ib);
        } else {
            p0 = rsl_u32_a2(blk + 2 + 4 * ib);   // grid indices' low bytes
            p1 = rsl_u32_a2(blk + 34 + 4 * ib);  // sign bytes
            qh = (uint)blk[66 + ib];
        }
        for (int i = 0; i < NL; ++i) {
            const uint l = (uint)(l0 + i);
            ulong g;
            uint mlo, mhi;
            if (F == RSL_MLXF_IQ2_XS) {
                const uint qv = ((l < 2u ? p0 : p1) >> (16u * (l & 1u))) & 0xFFFFu;
                g = grid[qv & 511u];
                const ulong m = smask[qv >> 9];
                mlo = (uint)m;
                mhi = (uint)(m >> 32);
            } else {
                g = grid[((p0 >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u)];
                const uint sb = (p1 >> (8u * l)) & 255u;
                mlo = rsl_iq_nmask(sb & 15u);
                mhi = rsl_iq_nmask(sb >> 4);
            }
            q[i] = uint2(rsl_iq_sgn((uint)g, mlo), rsl_iq_sgn((uint)(g >> 32), mhi));
            sc[i] = d * (float)(2u * ((scb >> (4u * (l >> 1))) & 15u) + 1u);
            off[i] = 0.0f;
        }
    } else if (F == RSL_MLXF_IQ3_XXS || F == RSL_MLXF_IQ3_S) {
        const uint qa = rsl_u32_a2(blk + 2 + 8 * ib), qb = rsl_u32_a2(blk + 6 + 8 * ib);
        float s;
        uint aux = 0, sg = 0, qh = 0;
        if (F == RSL_MLXF_IQ3_XXS) {
            aux = rsl_u32_a2(blk + 66 + 4 * ib);
            s = rsl_f16_a2(blk) * (float)(2u * (aux >> 28) + 1u) * 0.25f;
        } else {
            qh = (uint)blk[66 + ib];
            sg = rsl_u32_a2(blk + 74 + 4 * ib);
            s = rsl_f16_a2(blk) * (float)(2u * (((uint)blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) + 1u);
        }
        for (int i = 0; i < NL; ++i) {
            const uint l = (uint)(l0 + i);
            const uint w = l < 2u ? qa : qb;
            const uint sh = 16u * (l & 1u);
            uint i1 = (w >> sh) & 255u, i2 = (w >> (sh + 8u)) & 255u, mlo, mhi;
            if (F == RSL_MLXF_IQ3_XXS) {
                const ulong m = smask[(aux >> (7u * l)) & 127u];
                mlo = (uint)m;
                mhi = (uint)(m >> 32);
            } else {
                i1 |= (qh << (8u - 2u * l)) & 256u;
                i2 |= (qh << (7u - 2u * l)) & 256u;
                const uint sb = (sg >> (8u * l)) & 255u;
                mlo = rsl_iq_nmask(sb & 15u);
                mhi = rsl_iq_nmask(sb >> 4);
            }
            q[i] = uint2(rsl_iq_sgn((uint)grid[i1], mlo), rsl_iq_sgn((uint)grid[i2], mhi));
            sc[i] = s;
            off[i] = 0.0f;
        }
    } else if (F == RSL_MLXF_IQ1_S) {
        const uint qs = rsl_u32_a2(blk + 2 + 4 * ib);
        const uint qh = (uint)*(device const ushort *)(blk + 34 + 2 * ib);
        const float s = rsl_f16_a2(blk) * (float)(2u * ((qh >> 12) & 7u) + 1u);
        const float o = ((qh & 0x8000u) ? -0.125f : 0.125f) - 1.0f;
        for (int i = 0; i < NL; ++i) {
            const uint l = (uint)(l0 + i);
            const uint u = (uint)grid[((qs >> (8u * l)) & 255u) | (((qh >> (3u * l)) & 7u) << 8)];
            q[i] = uint2(u & 0x0F0F0F0Fu, (u >> 4) & 0x0F0F0F0Fu);
            sc[i] = s;
            off[i] = o;
        }
    } else {  // IQ1_M
        const uint qs = rsl_u32_a2(blk + 4 * ib);
        const uint qh = (uint)*(device const ushort *)(blk + 32 + 2 * ib);
        const uint s01 = rsl_u32_a2(blk + 48), s23 = rsl_u32_a2(blk + 52);
        const uint db = ((s01 >> 12) & 0xFu) | ((s01 >> 24) & 0xF0u) | ((s23 >> 4) & 0xF00u)
                        | ((s23 >> 16) & 0xF000u);
        const float d = (float)as_type<half>((ushort)db);
        const uint sw = ((ib >> 1) < 2 ? s01 : s23) >> (16u * (uint)((ib >> 1) & 1));
        const uint sh0 = 6u * (uint)(ib & 1);
        const float sa = d * (float)(2u * ((sw >> sh0) & 7u) + 1u);
        const float sb = d * (float)(2u * ((sw >> (sh0 + 3u)) & 7u) + 1u);
        for (int i = 0; i < NL; ++i) {
            const uint l = (uint)(l0 + i);
            const uint nib = (qh >> (4u * l)) & 15u;
            const uint u = (uint)grid[((qs >> (8u * l)) & 255u) | ((nib & 7u) << 8)];
            q[i] = uint2(u & 0x0F0F0F0Fu, (u >> 4) & 0x0F0F0F0Fu);
            sc[i] = l < 2u ? sa : sb;
            off[i] = ((nib & 8u) ? -0.125f : 0.125f) - 1.0f;
        }
    }
}

// The decode matvec: a lane a sub-block (8 lanes a super-block, 4 super-blocks a step), its 32
// activations loaded once and used for its MV_R rows; the format's tables staged into
// threadgroup memory by the kernel (t64: an IQ2 grid then KSIGN_MASK, or IQ3_XXS's KSIGN_MASK;
// t32: an IQ3 grid or IQ1S_NIB) — a lane's grid lookups are random, one per 4 or 8 weights.
template <int F>
static inline void rsl_mv_iq_body(device const uchar *w, device const float *x,
                                  device float *out, int K, int M, uint tg, uint sg, uint lane,
                                  threadgroup const ulong *t64, threadgroup const uint *t32)
{
    const int nb = K / 256;
    const int row0 = ((int)tg * MV_NSG + (int)sg) * MV_R;
    const int ib = (int)(lane & 7);
    float acc[MV_R];
    for (int r = 0; r < MV_R; ++r) acc[r] = 0.0f;
    for (int b = (int)(lane >> 3); b < nb; b += 4) {
        device const float4 *xp = (device const float4 *)(x + b * 256 + ib * 32);
        float4 xv[8];
        for (int i = 0; i < 8; ++i) xv[i] = xp[i];
        float xs[4];
        for (int l = 0; l < 4; ++l)
            xs[l] = RSL_IQ_IS1(F) ? rsl_sum4(xv[2 * l]) + rsl_sum4(xv[2 * l + 1]) : 0.0f;
        for (int r = 0; r < MV_R; ++r) {
            const int m = row0 + r;
            if (m >= M) break;
            device const uchar *blk =
                w + ((ulong)m * (ulong)nb + (ulong)b) * (ulong)RSL_IQ_BYTES(F);
            uint2 q[4];
            float sc[4], off[4];
            if (RSL_IQ_IS2(F))
                rsl_iq_dec<F, 4>(blk, ib, 0, t64, t64 + RSL_IQ2_NG(F), q, sc, off);
            else
                rsl_iq_dec<F, 4>(blk, ib, 0, t32, t64, q, sc, off);
            float s = 0.0f;
            for (int l = 0; l < 4; ++l) {
                float v;
                if (RSL_IQ_IS1(F))
                    v = dot(rsl_u4(q[l].x), xv[2 * l]) + dot(rsl_u4(q[l].y), xv[2 * l + 1])
                        + off[l] * xs[l];
                else
                    v = dot(rsl_c4(q[l].x), xv[2 * l]) + dot(rsl_c4(q[l].y), xv[2 * l + 1]);
                s += sc[l] * v;
            }
            acc[r] += s;
        }
    }
    for (int r = 0; r < MV_R; ++r) {
        const float v = simd_sum(acc[r]);
        const int m = row0 + r;
        if (lane == 0 && m < M) out[m] = v;
    }
}

// Stage format F's tables (rsl_mv_iq_body's t64 / t32) with nt threads.
template <int F>
static inline void rsl_iq_stage(threadgroup ulong *t64, threadgroup uint *t32, uint t, uint nt) {
    if (F == RSL_MLXF_IQ2_XXS) {
        for (uint i = t; i < 256u; i += nt) t64[i] = IQ2XXS_GRID_MLX[i];
    } else if (F == RSL_MLXF_IQ2_XS) {
        for (uint i = t; i < 512u; i += nt) t64[i] = IQ2XS_GRID_MLX[i];
    } else if (F == RSL_MLXF_IQ2_S) {
        for (uint i = t; i < 1024u; i += nt) t64[i] = IQ2S_GRID_MLX[i];
    } else if (F == RSL_MLXF_IQ3_XXS) {
        for (uint i = t; i < 256u; i += nt) t32[i] = IQ3XXS_GRID_MLX[i];
    } else if (F == RSL_MLXF_IQ3_S) {
        for (uint i = t; i < 512u; i += nt) t32[i] = IQ3S_GRID_MLX[i];
    } else {
        for (uint i = t; i < 2048u; i += nt) t32[i] = IQ1S_NIB_MLX[i];
    }
    if (F == RSL_MLXF_IQ2_XXS || F == RSL_MLXF_IQ2_XS) {
        for (uint i = t; i < 128u; i += nt) t64[RSL_IQ2_NG(F) + i] = KSIGN_MASK_MLX[i];
    } else if (F == RSL_MLXF_IQ3_XXS) {
        for (uint i = t; i < 128u; i += nt) t64[i] = KSIGN_MASK_MLX[i];
    }
}

// RSL_MLXF_MV_PAIR's two kernels, the tables staged first: N64 / N32 the t64 / t32 entries.
#define RSL_MLXF_MV_IQ(NAME, F, N64, N32)                                              \
kernel void NAME(                                                                      \
    device const uchar *w   [[buffer(0)]],                                             \
    device const float *x   [[buffer(1)]],                                             \
    device       float *out [[buffer(2)]],                                             \
    constant int &K         [[buffer(3)]],                                             \
    constant int &M         [[buffer(4)]],                                             \
    uint tg                 [[threadgroup_position_in_grid]],                          \
    uint tid                [[thread_index_in_threadgroup]],                           \
    uint sg                 [[simdgroup_index_in_threadgroup]],                        \
    uint lane               [[thread_index_in_simdgroup]])                             \
{                                                                                      \
    threadgroup ulong t64[N64];                                                        \
    threadgroup uint t32[N32];                                                         \
    rsl_iq_stage<F>(t64, t32, tid, MV_NSG * 32);                                       \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
    rsl_mv_iq_body<F>(w, x, out, K, M, tg, sg, lane, t64, t32);                        \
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
    uint tid                [[thread_index_in_threadgroup]],                           \
    uint sg                 [[simdgroup_index_in_threadgroup]],                        \
    uint lane               [[thread_index_in_simdgroup]])                             \
{                                                                                      \
    threadgroup ulong t64[N64];                                                        \
    threadgroup uint t32[N32];                                                         \
    rsl_iq_stage<F>(t64, t32, tid, MV_NSG * 32);                                       \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
    const uint s = tg.y;                                                               \
    rsl_mv_iq_body<F>(w + (ulong)ids[s] * a.w_stride, x + (ulong)s * (ulong)a.x_stride, \
                      out + (ulong)s * (ulong)a.o_stride, K, M, tg.x, sg, lane, t64, t32); \
}

RSL_MLXF_MV_IQ(rsl_mlxf_mv_iq3_s, RSL_MLXF_IQ3_S, 1, 512)
RSL_MLXF_MV_IQ(rsl_mlxf_mv_iq3_xxs, RSL_MLXF_IQ3_XXS, 128, 256)
RSL_MLXF_MV_IQ(rsl_mlxf_mv_iq2_xxs, RSL_MLXF_IQ2_XXS, 384, 1)
RSL_MLXF_MV_IQ(rsl_mlxf_mv_iq2_xs, RSL_MLXF_IQ2_XS, 640, 1)
RSL_MLXF_MV_IQ(rsl_mlxf_mv_iq2_s, RSL_MLXF_IQ2_S, 1024, 1)
RSL_MLXF_MV_IQ(rsl_mlxf_mv_iq1_s, RSL_MLXF_IQ1_S, 1, 2048)
RSL_MLXF_MV_IQ(rsl_mlxf_mv_iq1_m, RSL_MLXF_IQ1_M, 1, 2048)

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

static inline void rsl_deq16_q5_k(device const uchar *row, int k, thread float *v) {
    const int b = k >> 8;
    const int kin = k & 255;
    const int g = kin >> 6;
    const int off = kin & 63;
    const int hi = off >> 5;          // 0: low nibbles (sub-block 2g), 1: high (2g+1)
    const int bo = off & 31;          // 0 or 16
    device const uchar *blk = row + (ulong)b * 176ul;
    float sc, mn;
    rsl_q4k_sm(blk + 4, 2 * g + hi, sc, mn);
    const float ds = rsl_f16_a2(blk) * sc;
    const float dm = rsl_f16_a2(blk + 2) * mn;
    device const uint *q = (device const uint *)(blk + 48 + g * 32 + bo);
    device const uint *qh = (device const uint *)(blk + 16 + bo);
    const uint sh = (uint)hi * 4u;
    const uint hs = (uint)(2 * g + hi);
    for (int i = 0; i < 4; ++i) {
        const uint u = ((q[i] >> sh) & 0x0F0F0F0Fu) | (((qh[i] >> hs) & 0x01010101u) << 4);
        v[4 * i + 0] = ds * (float)(u & 0xFFu) - dm;
        v[4 * i + 1] = ds * (float)((u >> 8) & 0xFFu) - dm;
        v[4 * i + 2] = ds * (float)((u >> 16) & 0xFFu) - dm;
        v[4 * i + 3] = ds * (float)(u >> 24) - dm;
    }
}

// Q3_K / Q2_K (layouts at rsl_mv_q32_body): 16 weights of half n, shift j, l in [l0, +16).
static inline void rsl_deq16_q3_k(device const uchar *row, int k, thread float *v) {
    const int kin = k & 255;
    const int n = kin >> 7;
    const int j = (kin & 127) >> 5;
    const int l0 = kin & 31;          // 0 or 16
    device const uchar *blk = row + (ulong)(k >> 8) * 110ul;
    const float dl = rsl_f16_a2(blk + 108) * rsl_q3k_scale(blk + 96, 8 * n + 2 * j + (l0 >> 4));
    const uint qs = 2u * (uint)j, hs = 4u * (uint)n + (uint)j;
    for (int i = 0; i < 4; ++i) {
        const uint u = rsl_u32_a2(blk + 32 + 32 * n + l0 + 4 * i);
        const uint h = rsl_u32_a2(blk + l0 + 4 * i);
        const uint a = ((u >> qs) & 0x03030303u) | (((h >> hs) & 0x01010101u) << 2);
        v[4 * i + 0] = dl * ((float)(a & 0xFFu) - 4.0f);
        v[4 * i + 1] = dl * ((float)((a >> 8) & 0xFFu) - 4.0f);
        v[4 * i + 2] = dl * ((float)((a >> 16) & 0xFFu) - 4.0f);
        v[4 * i + 3] = dl * ((float)(a >> 24) - 4.0f);
    }
}

static inline void rsl_deq16_q2_k(device const uchar *row, int k, thread float *v) {
    const int kin = k & 255;
    const int n = kin >> 7;
    const int j = (kin & 127) >> 5;
    const int l0 = kin & 31;          // 0 or 16
    device const uchar *blk = row + (ulong)(k >> 8) * 84ul;
    const uint sc = (uint)blk[8 * n + 2 * j + (l0 >> 4)];
    const float dl = rsl_f16_a2(blk + 80) * (float)(sc & 15u);
    const float ml = rsl_f16_a2(blk + 82) * (float)(sc >> 4);
    device const uint *q = (device const uint *)(blk + 16 + 32 * n + l0);
    const uint qs = 2u * (uint)j;
    for (int i = 0; i < 4; ++i) {
        const uint a = (q[i] >> qs) & 0x03030303u;
        v[4 * i + 0] = dl * (float)(a & 0xFFu) - ml;
        v[4 * i + 1] = dl * (float)((a >> 8) & 0xFFu) - ml;
        v[4 * i + 2] = dl * (float)((a >> 16) & 0xFFu) - ml;
        v[4 * i + 3] = dl * (float)(a >> 24) - ml;
    }
}

static inline void rsl_deq16_iq4_xs(device const uchar *row, int k, thread float *v) {
    const int kin = k & 255;
    const int ib = kin >> 5;
    const uint sh = (uint)((kin & 31) >> 4) * 4u;   // weights 16..31 of a sub-block: high nibbles
    device const uchar *blk = row + (ulong)(k >> 8) * 136ul;
    const float dl = rsl_f16_a2(blk) * rsl_iq4xs_ls(blk, ib);
    device const uint *q = (device const uint *)(blk + 8 + 16 * ib);
    for (int i = 0; i < 4; ++i) {
        const uint u = q[i] >> sh;
        v[4 * i + 0] = dl * RSL_IQ4NL_KV[u & 15u];
        v[4 * i + 1] = dl * RSL_IQ4NL_KV[(u >> 8) & 15u];
        v[4 * i + 2] = dl * RSL_IQ4NL_KV[(u >> 16) & 15u];
        v[4 * i + 3] = dl * RSL_IQ4NL_KV[(u >> 24) & 15u];
    }
}

// The IQ grid formats: 16 weights = groups 2h, 2h + 1 of sub-block k / 32 (h = k / 16 % 2),
// through rsl_iq_dec over the constant tables.
template <int F>
static inline void rsl_deq16_iq(device const uchar *row, int k, thread float *v) {
    const int kin = k & 255;
    device const uchar *blk = row + (ulong)(k >> 8) * (ulong)RSL_IQ_BYTES(F);
    const int ib = kin >> 5, l0 = ((kin >> 4) & 1) * 2;
    uint2 q[2];
    float sc[2], off[2];
    if (F == RSL_MLXF_IQ2_XXS)
        rsl_iq_dec<F, 2>(blk, ib, l0, IQ2XXS_GRID_MLX, KSIGN_MASK_MLX, q, sc, off);
    else if (F == RSL_MLXF_IQ2_XS)
        rsl_iq_dec<F, 2>(blk, ib, l0, IQ2XS_GRID_MLX, KSIGN_MASK_MLX, q, sc, off);
    else if (F == RSL_MLXF_IQ2_S)
        rsl_iq_dec<F, 2>(blk, ib, l0, IQ2S_GRID_MLX, KSIGN_MASK_MLX, q, sc, off);
    else if (F == RSL_MLXF_IQ3_XXS)
        rsl_iq_dec<F, 2>(blk, ib, l0, IQ3XXS_GRID_MLX, KSIGN_MASK_MLX, q, sc, off);
    else if (F == RSL_MLXF_IQ3_S)
        rsl_iq_dec<F, 2>(blk, ib, l0, IQ3S_GRID_MLX, KSIGN_MASK_MLX, q, sc, off);
    else
        rsl_iq_dec<F, 2>(blk, ib, l0, IQ1S_NIB_MLX, KSIGN_MASK_MLX, q, sc, off);
    for (int i = 0; i < 2; ++i) {
        float4 a, b;
        if (RSL_IQ_IS1(F)) {
            a = rsl_u4(q[i].x) + off[i];
            b = rsl_u4(q[i].y) + off[i];
        } else {
            a = rsl_c4(q[i].x);
            b = rsl_c4(q[i].y);
        }
        a *= sc[i];
        b *= sc[i];
        v[8 * i + 0] = a.x; v[8 * i + 1] = a.y; v[8 * i + 2] = a.z; v[8 * i + 3] = a.w;
        v[8 * i + 4] = b.x; v[8 * i + 5] = b.y; v[8 * i + 6] = b.z; v[8 * i + 7] = b.w;
    }
}

// ---------------------------------------------------------------------------------
// Prefill GEMM: out[n*M + m] = sum_k W[m,k] x[n*K + k], n < N. Grid: (ceil(M/64),
// ceil(N/32)) threadgroups of 128 threads (4 simdgroups). K % 32 == 0 (every format's
// block; the K-quants and IQ4_XS need K % 256 == 0, checked by the .mm). x 16-byte aligned.
// Each K step: thread t dequantizes 16 weights (row t/2, half t%2) into sW and loads 8
// activations (token t/4, part t%4) into sX; simdgroup s multiplies rows 16s..16s+15
// by all 32 tokens.
// ---------------------------------------------------------------------------------

// Bytes of a weight row of K.
template <int F>
static inline ulong rsl_gemm_rb(int K) {
    if (F == RSL_MLXF_Q4_K) return (ulong)(K / 256) * 144ul;
    if (F == RSL_MLXF_Q6_K) return (ulong)(K / 256) * 210ul;
    if (F == RSL_MLXF_Q8_0) return (ulong)(K / 32) * 34ul;
    if (F == RSL_MLXF_Q4_0) return (ulong)(K / 32) * 18ul;
    if (F == RSL_MLXF_Q5_K) return (ulong)(K / 256) * 176ul;
    if (F == RSL_MLXF_Q3_K) return (ulong)(K / 256) * 110ul;
    if (F == RSL_MLXF_Q2_K) return (ulong)(K / 256) * 84ul;
    if (F == RSL_MLXF_IQ4_XS) return (ulong)(K / 256) * 136ul;
    if (F >= RSL_MLXF_IQ3_S) return (ulong)(K / 256) * (ulong)RSL_IQ_BYTES(F);
    return (ulong)(K / 32) * (ulong)RSL_B32_BYTES(F);
}

// 16 weights of a row from column k (a multiple of 16), dequantized, for format F.
template <int F>
static inline void rsl_deq16(device const uchar *row, int k, thread float *v) {
    if (F == RSL_MLXF_Q4_K) rsl_deq16_q4_k(row, k, v);
    else if (F == RSL_MLXF_Q6_K) rsl_deq16_q6_k(row, k, v);
    else if (F == RSL_MLXF_Q8_0) rsl_deq16_q8_0(row, k, v);
    else if (F == RSL_MLXF_Q4_0) rsl_deq16_q4_0(row, k, v);
    else if (F == RSL_MLXF_Q5_K) rsl_deq16_q5_k(row, k, v);
    else if (F == RSL_MLXF_Q3_K) rsl_deq16_q3_k(row, k, v);
    else if (F == RSL_MLXF_Q2_K) rsl_deq16_q2_k(row, k, v);
    else if (F == RSL_MLXF_IQ4_XS) rsl_deq16_iq4_xs(row, k, v);
    else if (F >= RSL_MLXF_IQ3_S) rsl_deq16_iq<F>(row, k, v);
    else rsl_deq16_b32<F>(row, k, v);
}

template <int F>
static inline void rsl_gemm_body(
    device const uchar *w, device const float *x, device float *out,
    int K, int M, int N, uint2 tgp, uint tid, uint sg,
    threadgroup float *sW, threadgroup float *sX)
{
    const int m0 = (int)tgp.x * GM_BM;
    const int n0 = (int)tgp.y * GM_BN;
    const ulong rb = rsl_gemm_rb<F>(K);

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
            rsl_deq16<F>(wrow, k0 + wh, v);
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
RSL_MLXF_GEMM(rsl_mlxf_gemm_q5_k, RSL_MLXF_Q5_K)
RSL_MLXF_GEMM(rsl_mlxf_gemm_q3_k, RSL_MLXF_Q3_K)
RSL_MLXF_GEMM(rsl_mlxf_gemm_q2_k, RSL_MLXF_Q2_K)
RSL_MLXF_GEMM(rsl_mlxf_gemm_iq4_xs, RSL_MLXF_IQ4_XS)
RSL_MLXF_GEMM(rsl_mlxf_gemm_iq3_s, RSL_MLXF_IQ3_S)
RSL_MLXF_GEMM(rsl_mlxf_gemm_iq3_xxs, RSL_MLXF_IQ3_XXS)
RSL_MLXF_GEMM(rsl_mlxf_gemm_iq2_xxs, RSL_MLXF_IQ2_XXS)
RSL_MLXF_GEMM(rsl_mlxf_gemm_iq2_xs, RSL_MLXF_IQ2_XS)
RSL_MLXF_GEMM(rsl_mlxf_gemm_iq2_s, RSL_MLXF_IQ2_S)
RSL_MLXF_GEMM(rsl_mlxf_gemm_iq1_s, RSL_MLXF_IQ1_S)
RSL_MLXF_GEMM(rsl_mlxf_gemm_iq1_m, RSL_MLXF_IQ1_M)

// ---------------------------------------------------------------------------------
// The 64-token GEMM (the .mm runs it past 32 tokens): a 64-row x 64-token tile, BK 16, four
// simdgroups each 16 rows x 64 tokens (2 x 8 accumulators). The activations are staged
// k-major ([k][n]), so the B fragments load untransposed, and the next K step's weights
// (dequantized) and activations are in registers before this step's MMAs. Each weight is
// dequantized once per 64 tokens, not 32. Grid (M/64, N/64) of 128 threads: whole tiles only
// (M % 64 == 0; the tokens past the last whole 64 go to the 32-token kernel).
// 2 x 8 was the one 16-accumulator shape that ran well on an M4: 4 x 4 (2 x 2 simdgroups of
// 32 x 32, or 4 x 1 of 32 rows) ran at ~0.55 TFLOPS, unrolled or not, and 2 x 16 at ~0.25.
// Q4_K 9216x2560 / 2560x9216 at 256 tokens: 2.61 / 2.54 -> 2.94 / 2.84 TFLOPS, Q6_K 2.36 /
// 2.29 -> 2.74 / 2.68, Q5_K 2.57 / 2.49 -> 2.91 / 2.81. The same bits as the 32-token
// kernel's arithmetic (f32 tiles); half weight tiles gained 2-3% more, lossy, not taken.
// ---------------------------------------------------------------------------------
#define G6_BM 64
#define G6_BN 64
#define G6_BK 16
#define G6_LDW (G6_BK + 8)   // W tile [64][LDW]
#define G6_LDX (G6_BN + 8)   // X tile [16][LDX], k-major

// NJ token fragments a simdgroup: a 64-row x 8NJ-token tile (the MoE grouped GEMMs' tails;
// NJ = 8 is the 64-token kernel). NJ 4 ran as fast as 8 (Q4_K 512x1536 / 1536x512 over 2560
// tokens: 2.95 / 2.98 vs 2.88 / 2.91 TFLOPS), 3 / 5..7 at 2.6-2.9, 2 at ~2.4, 1 at ~1.5.
// IDX: the activations are rows xidx[n] of x (the MoE gate / up over the unsorted input: no
// gathered copy), else rows n0.. . (The MoE down took act(G) * U as it staged its input the
// same way — no activation pass — and LOST: each 64-row output tile re-reads its input, 24
// times at d_model 1536, and U doubled those reads; Granite 3.1's down 3.0 -> 3.5 ms a layer.)
// T: the tiles' element type — float, or bfloat (the bf16 64-token kernels below: the
// weights dequantized and the activations rounded to bf16 as they are staged, the MMAs bf16 x
// bf16 into f32 accumulators).
template <int F, int NJ, bool IDX = false, typename T = float>
static inline void rsl_gemmv_body(
    device const uchar *w, device const float *x, device float *out,
    int K, int M, uint2 tgp, uint tid, uint sg,
    threadgroup T *sW, threadgroup T *sX, device const int *xidx = nullptr)
{
    constexpr int BN = 8 * NJ;
    constexpr int NX4 = 4 * BN;               // the step's activation float4s
    constexpr int NC = (NX4 + 127) / 128;     // a thread's share of them
    const int m0 = (int)tgp.x * G6_BM;
    const int n0 = (int)tgp.y * BN;
    const ulong rb = rsl_gemm_rb<F>(K);

    simdgroup_float8x8 acc[2][NJ];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < NJ; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Threads 0..63 dequantize row tid's 16 weights a step; the threads load the step's
    // BN x 4 activation float4s (token e / 4, columns 4 (e % 4)..). Whole tiles only, so no
    // row or token is clamped or masked (dropping those selects: +3%).
    const bool deq = tid < 64;
    device const uchar *wrow = w + (ulong)(m0 + (int)tid) * rb;
    int xt[NC], xp[NC];
    bool xa[NC];
    device const float *xrow[NC];
    for (int c = 0; c < NC; ++c) {
        const int e = (int)tid + 128 * c;
        xa[c] = (NX4 % 128) == 0 || e < NX4;
        const int ee = xa[c] ? e : 0;
        xt[c] = ee >> 2;
        xp[c] = (ee & 3) * 4;
        const ulong row = IDX ? (ulong)xidx[n0 + xt[c]] : (ulong)(n0 + xt[c]);
        xrow[c] = x + row * (ulong)K;
    }
    float wv[16];
    float4 xv[NC];
    if (deq) rsl_deq16<F>(wrow, 0, wv);
    for (int c = 0; c < NC; ++c) xv[c] = *(device const float4 *)(xrow[c] + xp[c]);

    for (int k0 = 0; k0 < K; k0 += G6_BK) {
        if (deq) {
            threadgroup T *dst = sW + (int)tid * G6_LDW;
            for (int j = 0; j < 16; ++j) dst[j] = (T)wv[j];
        }
        for (int c = 0; c < NC; ++c) {
            if (!xa[c]) continue;
            const float4 v = xv[c];
            threadgroup T *d = sX + xp[c] * G6_LDX + xt[c];
            d[0] = (T)v.x;
            d[G6_LDX] = (T)v.y;
            d[2 * G6_LDX] = (T)v.z;
            d[3 * G6_LDX] = (T)v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + G6_BK < K) {
            if (deq) rsl_deq16<F>(wrow, k0 + G6_BK, wv);
            for (int c = 0; c < NC; ++c)
                xv[c] = *(device const float4 *)(xrow[c] + k0 + G6_BK + xp[c]);
        }
        for (int kk = 0; kk < G6_BK; kk += 8) {
            simdgroup_matrix<T, 8, 8> a[2], b[NJ];
            for (int i = 0; i < 2; ++i)
                simdgroup_load(a[i], sW + ((int)sg * 16 + i * 8) * G6_LDW + kk, G6_LDW);
            for (int j = 0; j < NJ; ++j) simdgroup_load(b[j], sX + kk * G6_LDX + j * 8, G6_LDX);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < NJ; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Each accumulator (8 rows x 8 tokens) is the transpose of an [n][m] block of `out`,
    // stored straight from the fragment. FULL TILES ONLY: the .mm runs this kernel over the
    // whole 64 x 64 tiles and the 32-token kernel over the rest. Any edge path here (an
    // 8 x 8 threadgroup scratch, a per-lane bounded store through thread_elements, even a
    // `continue` for blocks past M / N) dropped the main loop from 2.9 to ~2.1 TFLOPS on an
    // M4 though it never ran. The MMA order matters as much: each a fragment over 8
    // consecutive MMAs (i outer) ran pure MMAs at 3.8 TFLOPS, the same 16 with j outer at 0.7.
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < NJ; ++j) {
            const int m = m0 + (int)sg * 16 + i * 8;
            const int n = n0 + j * 8;
            simdgroup_store(acc[i][j], out + (ulong)n * (ulong)M + (ulong)m, (ulong)M,
                            ulong2(0, 0), true);
        }
}

#define RSL_MLXF_GEMM64(NAME, F)                                                       \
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
    threadgroup float sW[G6_BM * G6_LDW];                                              \
    threadgroup float sX[G6_BK * G6_LDX];                                              \
    rsl_gemmv_body<F, 8>(w, x, out, K, M, tgp, tid, sg, sW, sX);                       \
}

RSL_MLXF_GEMM64(rsl_mlxf_gemm64_q4_k, RSL_MLXF_Q4_K)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_q6_k, RSL_MLXF_Q6_K)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_q8_0, RSL_MLXF_Q8_0)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_q4_0, RSL_MLXF_Q4_0)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_q5_0, RSL_MLXF_Q5_0)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_q5_1, RSL_MLXF_Q5_1)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_q4_1, RSL_MLXF_Q4_1)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_iq4_nl, RSL_MLXF_IQ4_NL)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_q5_k, RSL_MLXF_Q5_K)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_q3_k, RSL_MLXF_Q3_K)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_q2_k, RSL_MLXF_Q2_K)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_iq4_xs, RSL_MLXF_IQ4_XS)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_iq3_s, RSL_MLXF_IQ3_S)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_iq3_xxs, RSL_MLXF_IQ3_XXS)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_iq2_xxs, RSL_MLXF_IQ2_XXS)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_iq2_xs, RSL_MLXF_IQ2_XS)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_iq2_s, RSL_MLXF_IQ2_S)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_iq1_s, RSL_MLXF_IQ1_S)
RSL_MLXF_GEMM64(rsl_mlxf_gemm64_iq1_m, RSL_MLXF_IQ1_M)

// The 64-token GEMM over bf16 tiles (rsl_mlxf_gemm64b_*; LOSSY: the .mm runs format f's where
// bit f of the bf16 mask is on — its `gemm:mlx_bf16:<fmt>` verdict, graded within bf16's
// rounding and faster than the f32 tiles). Half the threadgroup memory staged and read a step:
// on an M4, pp512 Qwen3-0.6B Q8_0 184 -> 176 ms, Qwen3-4B Q4_K_M 1340 -> 1286 (llama.cpp 169 /
// 1214); half tiles ran the same, error vs the output's scale 3e-4 (bf16: 2-3e-3), but half
// overflows past 65504, which an FFN's input can reach, and bfloat keeps f32's range.
// Where its time goes (Qwen3-4B pp512 1290 ms, the Q4_K tensors' GEMMs changed, timing-only
// builds): without re-dequantizing the weights each step 1192, without reloading the
// activations 1221, neither 1152, without the second barrier 1271, without the tile stores
// too 1136. Yet amortizing those over a bigger tile of the same 16 x 64 simdgroups LOST: 64 x
// 128 (8 simdgroups) 1323, 128 x 64 1320, 128 x 128 (16) 1591 ms; Llama-3.2-3B 998 -> 1032 /
// 1031 / 1253 — fewer, larger threadgroups a core hide less.
#define RSL_MLXF_GEMM64T(NAME, F, T)                                                   \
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
    threadgroup T sW[G6_BM * G6_LDW];                                                  \
    threadgroup T sX[G6_BK * G6_LDX];                                                  \
    rsl_gemmv_body<F, 8, false, T>(w, x, out, K, M, tgp, tid, sg, sW, sX);             \
}
#if __METAL_VERSION__ >= 310
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_q4_k, RSL_MLXF_Q4_K, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_q6_k, RSL_MLXF_Q6_K, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_q8_0, RSL_MLXF_Q8_0, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_q4_0, RSL_MLXF_Q4_0, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_q5_0, RSL_MLXF_Q5_0, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_q5_1, RSL_MLXF_Q5_1, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_q4_1, RSL_MLXF_Q4_1, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_iq4_nl, RSL_MLXF_IQ4_NL, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_q5_k, RSL_MLXF_Q5_K, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_q3_k, RSL_MLXF_Q3_K, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_q2_k, RSL_MLXF_Q2_K, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_iq4_xs, RSL_MLXF_IQ4_XS, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_iq3_s, RSL_MLXF_IQ3_S, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_iq3_xxs, RSL_MLXF_IQ3_XXS, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_iq2_xxs, RSL_MLXF_IQ2_XXS, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_iq2_xs, RSL_MLXF_IQ2_XS, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_iq2_s, RSL_MLXF_IQ2_S, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_iq1_s, RSL_MLXF_IQ1_S, bfloat)
RSL_MLXF_GEMM64T(rsl_mlxf_gemm64b_iq1_m, RSL_MLXF_IQ1_M, bfloat)
#endif

// ---------------------------------------------------------------------------------
// A MoE prefill's routed experts, every expert in a few dispatches (rsl_mlx_moe_prefill_f32's
// grouped path). The chunk's (token, pick) rows are sorted by expert and each expert's run
// padded to a multiple of 8 rows (a pad row a copy of a real one, its output never read);
// tab[y] = (expert e, the tile's first padded row, 8NJ, 0) is one tile of them.
// rsl_mlxf_gemmg<NJ>_*: 64 x 8NJ tiles — an expert's run is its whole 64-token tiles and one of
// the rest's width, every tile whole. Expert e's matrix is w_z + e * stride (the stacked expert
// tensor, bound once); grid z picks one of two matrices of one shape (gate, up).
// rsl_mlxf_gemmg<NJ>_* (gate / up) read the UNSORTED input's rows idx[r] (the padded sort's
// row -> token: no gathered copy); rsl_mlxf_gemmgs<NJ>_* (down) the sorted rows themselves.
// Each expert's GEMM had been its own launch — at Granite 3.1's 512 x 1536, 8 or 16
// threadgroups, never enough to fill the GPU (a 100-row expert ran at 0.4-0.8 TFLOPS alone) —
// its tail on the 32-token kernel (2.5 TFLOPS) with up to 31 of its 32 tokens masked.
// ---------------------------------------------------------------------------------
#define RSL_MLXF_GEMMGV(NAME, F, NJ, IDX, T)                                           \
kernel void NAME(                                                                      \
    device const uchar *w0  [[buffer(0)]],                                             \
    device const float *x   [[buffer(1)]],                                             \
    device       float *o0  [[buffer(2)]],                                             \
    constant int &K         [[buffer(3)]],                                             \
    constant int &M         [[buffer(4)]],                                             \
    device const int4 *tab  [[buffer(5)]],                                             \
    device const uchar *w1  [[buffer(6)]],                                             \
    device       float *o1  [[buffer(7)]],                                             \
    constant ulong &stride  [[buffer(8)]],                                             \
    device const int *idx   [[buffer(9)]],                                             \
    uint3 tgp               [[threadgroup_position_in_grid]],                          \
    uint tid                [[thread_index_in_threadgroup]],                           \
    uint sg                 [[simdgroup_index_in_threadgroup]])                        \
{                                                                                      \
    threadgroup T sW[G6_BM * G6_LDW];                                                  \
    threadgroup T sX[G6_BK * G6_LDX];                                                  \
    const int4 t = tab[tgp.y];                                                         \
    device const uchar *w = (tgp.z != 0 ? w1 : w0) + (ulong)t.x * stride;              \
    device float *o = (tgp.z != 0 ? o1 : o0) + (ulong)t.y * (ulong)M;                  \
    rsl_gemmv_body<F, NJ, IDX, T>(w, IDX ? x : x + (ulong)t.y * (ulong)K, o, K, M,     \
                                  uint2(tgp.x, 0), tid, sg, sW, sX, idx + t.y);        \
}
#define RSL_MLXF_GEMMG_NJ(SUF, F, NJ)                                                  \
    RSL_MLXF_GEMMGV(rsl_mlxf_gemmg##NJ##_##SUF, F, NJ, true, float)                    \
    RSL_MLXF_GEMMGV(rsl_mlxf_gemmgs##NJ##_##SUF, F, NJ, false, float)
#define RSL_MLXF_GEMMG_SET(SUF, F)                                                     \
    RSL_MLXF_GEMMG_NJ(SUF, F, 1) RSL_MLXF_GEMMG_NJ(SUF, F, 2)                          \
    RSL_MLXF_GEMMG_NJ(SUF, F, 3) RSL_MLXF_GEMMG_NJ(SUF, F, 4)                          \
    RSL_MLXF_GEMMG_NJ(SUF, F, 5) RSL_MLXF_GEMMG_NJ(SUF, F, 6)                          \
    RSL_MLXF_GEMMG_NJ(SUF, F, 7) RSL_MLXF_GEMMG_NJ(SUF, F, 8)

RSL_MLXF_GEMMG_SET(q4_k, RSL_MLXF_Q4_K)
RSL_MLXF_GEMMG_SET(q6_k, RSL_MLXF_Q6_K)
RSL_MLXF_GEMMG_SET(q8_0, RSL_MLXF_Q8_0)
RSL_MLXF_GEMMG_SET(q4_0, RSL_MLXF_Q4_0)
RSL_MLXF_GEMMG_SET(q5_0, RSL_MLXF_Q5_0)
RSL_MLXF_GEMMG_SET(q5_1, RSL_MLXF_Q5_1)
RSL_MLXF_GEMMG_SET(q4_1, RSL_MLXF_Q4_1)
RSL_MLXF_GEMMG_SET(iq4_nl, RSL_MLXF_IQ4_NL)
RSL_MLXF_GEMMG_SET(q5_k, RSL_MLXF_Q5_K)
RSL_MLXF_GEMMG_SET(q3_k, RSL_MLXF_Q3_K)
RSL_MLXF_GEMMG_SET(q2_k, RSL_MLXF_Q2_K)
RSL_MLXF_GEMMG_SET(iq4_xs, RSL_MLXF_IQ4_XS)
RSL_MLXF_GEMMG_SET(iq3_s, RSL_MLXF_IQ3_S)
RSL_MLXF_GEMMG_SET(iq3_xxs, RSL_MLXF_IQ3_XXS)
RSL_MLXF_GEMMG_SET(iq2_xxs, RSL_MLXF_IQ2_XXS)
RSL_MLXF_GEMMG_SET(iq2_xs, RSL_MLXF_IQ2_XS)
RSL_MLXF_GEMMG_SET(iq2_s, RSL_MLXF_IQ2_S)
RSL_MLXF_GEMMG_SET(iq1_s, RSL_MLXF_IQ1_S)
RSL_MLXF_GEMMG_SET(iq1_m, RSL_MLXF_IQ1_M)

// The whole 64-row tiles over bf16 tiles (rsl_mlxf_gemmgb8_* / rsl_mlxf_gemmgsb8_*), where the
// format's bf16 bit is on: the per-expert launches' 64-token tiles then run rsl_mlxf_gemm64b_*
// (the same body and tile type) and the tails stay f32 in both, so grouped is still the
// per-expert launches' bits.
#if __METAL_VERSION__ >= 310
#define RSL_MLXF_GEMMGB(SUF, F)                                                        \
    RSL_MLXF_GEMMGV(rsl_mlxf_gemmgb8_##SUF, F, 8, true, bfloat)                        \
    RSL_MLXF_GEMMGV(rsl_mlxf_gemmgsb8_##SUF, F, 8, false, bfloat)
RSL_MLXF_GEMMGB(q4_k, RSL_MLXF_Q4_K)
RSL_MLXF_GEMMGB(q6_k, RSL_MLXF_Q6_K)
RSL_MLXF_GEMMGB(q8_0, RSL_MLXF_Q8_0)
RSL_MLXF_GEMMGB(q4_0, RSL_MLXF_Q4_0)
RSL_MLXF_GEMMGB(q5_0, RSL_MLXF_Q5_0)
RSL_MLXF_GEMMGB(q5_1, RSL_MLXF_Q5_1)
RSL_MLXF_GEMMGB(q4_1, RSL_MLXF_Q4_1)
RSL_MLXF_GEMMGB(iq4_nl, RSL_MLXF_IQ4_NL)
RSL_MLXF_GEMMGB(q5_k, RSL_MLXF_Q5_K)
RSL_MLXF_GEMMGB(q3_k, RSL_MLXF_Q3_K)
RSL_MLXF_GEMMGB(q2_k, RSL_MLXF_Q2_K)
RSL_MLXF_GEMMGB(iq4_xs, RSL_MLXF_IQ4_XS)
RSL_MLXF_GEMMGB(iq3_s, RSL_MLXF_IQ3_S)
RSL_MLXF_GEMMGB(iq3_xxs, RSL_MLXF_IQ3_XXS)
RSL_MLXF_GEMMGB(iq2_xxs, RSL_MLXF_IQ2_XXS)
RSL_MLXF_GEMMGB(iq2_xs, RSL_MLXF_IQ2_XS)
RSL_MLXF_GEMMGB(iq2_s, RSL_MLXF_IQ2_S)
RSL_MLXF_GEMMGB(iq1_s, RSL_MLXF_IQ1_S)
RSL_MLXF_GEMMGB(iq1_m, RSL_MLXF_IQ1_M)
#endif
