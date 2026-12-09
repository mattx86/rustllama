// The hybrid (Gated DeltaNet + gated attention: qwen35) forward's own Metal kernels — the
// Metal twins of rsl_kernels.cpp's rsl_hyb_* (SYCL) and rsl_cuda.cu's hyb_* kernels, the
// host hybrid forward the reference for each. rsl_mlx.mm encodes them, with the base
// library's norms, adds, SwiGLU product and packed matvecs, into ONE command buffer a
// forward (rsl_mlx_hyb_begin .. rsl_mlx_hyb_end); the layer sequence is the shared one in
// rustllama-models llama_arch/hybrid_ops.rs.
//
// A library of its own, compiled TOLERANTLY by build.rs (as rsl_mlx_fast.metal): written
// without a Mac, so a compile failure here must not take the base kernels down — the .mm
// then finds no hybrid pipeline and the hybrid forward stays on the host.
//
// !!! WRITE-BLIND — authored on a non-Apple host, never compiled or run. `doctor
// --metal-parity`'s `hyb:dev_mlx` probe grades every kernel against a CPU reference of the
// host arithmetic before the forward is enabled (verdict `hyb:dev_mlx`).

#include <metal_stdlib>
using namespace metal;

// ---- Causal depthwise conv + SiLU ------------------------------------------------------
// `n` rows of `C` channels, `K` (2..5) taps, carrying the K-1 input rows before the chunk in
// `state` ([K-1][C], oldest first). A thread a channel and a run of 32 rows (threadgroups
// (ceil(C / 128), runs) of 128); the first run's threads alone read the old state (32 >=
// K-1) and leave the chunk's last K-1 input rows there.
kernel void rsl_mlxh_conv_silu(
    device const float *x     [[buffer(0)]],
    device const float *w     [[buffer(1)]],
    device       float *state [[buffer(2)]],
    device       float *out   [[buffer(3)]],
    constant int &n           [[buffer(4)]],
    constant int &C           [[buffer(5)]],
    constant int &K           [[buffer(6)]],
    uint2 tg                  [[threadgroup_position_in_grid]],
    uint2 tid_v                  [[thread_position_in_threadgroup]])
{
    const uint tid = tid_v.x;
    const int c = (int)tg.x * 128 + (int)tid;
    if (c >= C) return;
    const int t0 = (int)tg.y * 32;
    const int t1 = min(t0 + 32, n);
    float win[4];
    float wk[5];
    for (int k = 0; k < 4; ++k) {
        win[k] = 0.0f;
        if (k < K - 1) {
            const int tt = t0 - (K - 1) + k;
            win[k] = tt >= 0 ? x[(ulong)tt * (ulong)C + (ulong)c]
                             : state[(ulong)(K - 1 + tt) * (ulong)C + (ulong)c];
        }
    }
    for (int k = 0; k < 5; ++k) wk[k] = k < K ? w[(ulong)c * (ulong)K + (ulong)k] : 0.0f;
    for (int t = t0; t < t1; ++t) {
        const float xt = x[(ulong)t * (ulong)C + (ulong)c];
        float acc = 0.0f;
        for (int k = 0; k < K - 1; ++k) acc += wk[k] * win[k];
        acc += wk[K - 1] * xt;
        out[(ulong)t * (ulong)C + (ulong)c] = acc / (1.0f + exp(-acc));
        for (int k = 0; k + 1 < K - 1; ++k) win[k] = win[k + 1];
        win[K - 2] = xt;
    }
    if (t0 == 0) {
        for (int k = 0; k < K - 1; ++k)
            state[(ulong)k * (ulong)C + (ulong)c] =
                t1 == n ? win[k] : x[(ulong)(n - (K - 1) + k) * (ulong)C + (ulong)c];
    }
}

// ---- The gated delta rule a row at a time ----------------------------------------------
// A threadgroup a (v head h, 32 state columns), four simdgroups of 32: simdgroup s holds
// state rows [s QK/4, (s+1) QK/4) of the 32 columns (a lane a column) in registers for the
// whole launch, so the state ([QK][VD] a head) is read and written once however many rows.
// Per row, as the host's Ssm arm: q, k = the conv'd rows of key head h % n_qk, l2-normed
// (eps 1e-6), q times 1/sqrt(QK); g = exp(ssm_a[h] softplus(alpha + dt_bias[h])); b =
// sigmoid(beta); S *= g, vt = (v - S^T k) b; S += k vt^T, o = S^T q — the two column sums
// over the simdgroups' partials in threadgroup memory. Threadgroups (n_v, VD / 32) of 128.
struct RslHybDeltaP {
    int n, n_v, n_qk, C, VD;
};

template <int QK>
static void rsl_mlxh_delta_body(device const float *qkv, device const float *alpha,
                                device const float *beta, device const float *ssm_a,
                                device const float *dt_bias, device float *S, device float *o,
                                constant RslHybDeltaP &p, uint2 tg, uint tid,
                                threadgroup float *QS, threadgroup float *KS,
                                threadgroup float *PA, threadgroup float *PB,
                                threadgroup float *RED)
{
    constexpr int NT = 128, NSG = 4, RPS = QK / NSG;
    const int hv = (int)tg.x;
    const int sgi = (int)tid / 32, lane = (int)tid % 32;
    const int j = (int)tg.y * 32 + lane;
    const int kh = hv % p.n_qk;
    const int qb = p.n_qk * QK;
    const int r0 = sgi * RPS;
    float s[RPS];
    device float *Sh = S + (ulong)hv * (ulong)QK * (ulong)p.VD + (ulong)j;
    for (int i = 0; i < RPS; ++i) s[i] = Sh[(ulong)(r0 + i) * (ulong)p.VD];
    const float a_h = ssm_a[hv], dt = dt_bias[hv];
    const float q_scale = 1.0f / sqrt((float)QK);
    for (int t = 0; t < p.n; ++t) {
        device const float *row = qkv + (ulong)t * (ulong)p.C;
        float qv = 0.0f, kv = 0.0f;
        if ((int)tid < QK) {
            qv = row[kh * QK + (int)tid];
            kv = row[qb + kh * QK + (int)tid];
        }
        const float pq = simd_sum(qv * qv), pk = simd_sum(kv * kv);
        if (lane == 0) {
            RED[sgi] = pq;
            RED[NSG + sgi] = pk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sq = 0.0f, sk = 0.0f;
        for (int w = 0; w < NSG; ++w) {
            sq += RED[w];
            sk += RED[NSG + w];
        }
        const float qi = 1.0f / sqrt(sq + 1e-6f);
        const float ki = 1.0f / sqrt(sk + 1e-6f);
        if ((int)tid < QK) {
            QS[tid] = qv * qi * q_scale;
            KS[tid] = kv * ki;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float av = alpha[(ulong)t * (ulong)p.n_v + (ulong)hv] + dt;
        const float sp = av > 20.0f ? av : (av < -20.0f ? exp(av) : log(1.0f + exp(av)));
        const float g = exp(a_h * sp);
        const float bv = beta[(ulong)t * (ulong)p.n_v + (ulong)hv];
        const float b = bv >= 0.0f ? 1.0f / (1.0f + exp(-bv)) : exp(bv) / (1.0f + exp(bv));
        const float vj = row[2 * qb + hv * p.VD + j];
        float a = 0.0f;
        for (int i = 0; i < RPS; ++i) {
            s[i] *= g;
            a += s[i] * KS[r0 + i];
        }
        PA[tid] = a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int w = 0; w < NSG; ++w) tot += PA[w * 32 + lane];
        const float vt = (vj - tot) * b;
        float oo = 0.0f;
        for (int i = 0; i < RPS; ++i) {
            s[i] += KS[r0 + i] * vt;
            oo += QS[r0 + i] * s[i];
        }
        PB[tid] = oo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0) {
            float ot = 0.0f;
            for (int w = 0; w < NSG; ++w) ot += PB[w * 32 + lane];
            o[(ulong)t * (ulong)p.n_v * (ulong)p.VD + (ulong)hv * (ulong)p.VD + (ulong)j] = ot;
        }
        // The next row's q / k, norms and partials overwrite what this row read.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < RPS; ++i) Sh[(ulong)(r0 + i) * (ulong)p.VD] = s[i];
    (void)NT;
}

#define RSL_MLXH_DELTA(QK)                                                                  \
kernel void rsl_mlxh_delta_rule_##QK(                                                       \
    device const float *qkv     [[buffer(0)]],                                              \
    device const float *alpha   [[buffer(1)]],                                              \
    device const float *beta    [[buffer(2)]],                                              \
    device const float *ssm_a   [[buffer(3)]],                                              \
    device const float *dt_bias [[buffer(4)]],                                              \
    device       float *S       [[buffer(5)]],                                              \
    device       float *o       [[buffer(6)]],                                              \
    constant RslHybDeltaP &p    [[buffer(7)]],                                              \
    uint2 tg                    [[threadgroup_position_in_grid]],                           \
    uint2 tid_v                 [[thread_position_in_threadgroup]])                         \
{                                                                                           \
    const uint tid = tid_v.x;                                                               \
    threadgroup float QS[QK];                                                               \
    threadgroup float KS[QK];                                                               \
    threadgroup float PA[128];                                                              \
    threadgroup float PB[128];                                                              \
    threadgroup float RED[8];                                                               \
    rsl_mlxh_delta_body<QK>(qkv, alpha, beta, ssm_a, dt_bias, S, o, p, tg, tid, QS, KS, PA, \
                            PB, RED);                                                       \
}
RSL_MLXH_DELTA(64)
RSL_MLXH_DELTA(128)
#undef RSL_MLXH_DELTA

// ---- o[r] = rmsnorm(o[r]) * w * silu(z[r]) ----------------------------------------------
// A simdgroup a row (threadgroups of 32, one a row).
kernel void rsl_mlxh_gated_rmsnorm(
    device       float *o   [[buffer(0)]],
    device const float *z   [[buffer(1)]],
    device const float *w   [[buffer(2)]],
    constant int &width     [[buffer(3)]],
    constant float &eps     [[buffer(4)]],
    uint row                [[threadgroup_position_in_grid]],
    uint lane               [[thread_position_in_threadgroup]])
{
    device float *x = o + (ulong)row * (ulong)width;
    device const float *gz = z + (ulong)row * (ulong)width;
    float ss = 0.0f;
    for (int i = (int)lane; i < width; i += 32) ss += x[i] * x[i];
    ss = simd_sum(ss);
    const float inv = 1.0f / sqrt(ss / (float)width + eps);
    for (int i = (int)lane; i < width; i += 32) {
        const float gv = gz[i];
        x[i] = x[i] * inv * w[i] * (gv / (1.0f + exp(-gv)));
    }
}

// ---- The gated attention's q / k / v post ----------------------------------------------
// `n` rows at positions pos0..: each q head's half of `qg` ([n][nh][2 hd]: q | gate) and
// each k head RMSNormed (qn / kn where has_qn / has_kn) and turned by the PARTIAL RoPE
// (pairs (i, i + rd/2) for i < rd/2 at angle pos inv[i]; dims past rd pass through); q into
// `qo` ([n][nh][hd]); k and v into the f16 mirrors (head-major, `cap` positions a head) and,
// as f32, into `kst` / `vst` for the host K/V cache (row r of head j at r sst + j shs).
// Threadgroups (nh + nkv, n) of hd threads (hd % 32 == 0, <= 512): slots below nh are q
// heads, the rest k / v heads.
struct RslHybPostP {
    int n, nh, nkv, hd, rd, cap, pos0, sst, shs, has_qn, has_kn;
    float eps;
};

kernel void rsl_mlxh_attn_post(
    device const float *qg  [[buffer(0)]],
    device const float *k   [[buffer(1)]],
    device const float *v   [[buffer(2)]],
    device const float *qn  [[buffer(3)]],
    device const float *kn  [[buffer(4)]],
    device const float *inv [[buffer(5)]],
    device       float *qo  [[buffer(6)]],
    device       half  *km  [[buffer(7)]],
    device       half  *vm  [[buffer(8)]],
    device       float *kst [[buffer(9)]],
    device       float *vst [[buffer(10)]],
    constant RslHybPostP &p [[buffer(11)]],
    uint2 tg                [[threadgroup_position_in_grid]],
    uint2 tid_v                [[thread_position_in_threadgroup]])
{
    const uint tid = tid_v.x;
    threadgroup float sh[512];
    threadgroup float red[16];
    const int slot = (int)tg.x, r = (int)tg.y, t = (int)tid;
    const int hd = p.hd;
    const int pos = p.pos0 + r;
    const bool isq = slot < p.nh;
    const int jh = isq ? slot : slot - p.nh;
    device const float *src = isq ? qg + ((ulong)r * (ulong)p.nh + (ulong)jh) * 2ul * (ulong)hd
                                  : k + ((ulong)r * (ulong)p.nkv + (ulong)jh) * (ulong)hd;
    const bool norm = isq ? p.has_qn != 0 : p.has_kn != 0;
    device const float *nw = isq ? qn : kn;
    float x = src[t];
    if (norm) {
        const float part = simd_sum(x * x);
        if (t % 32 == 0) red[t / 32] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int w = 0; w < hd / 32; ++w) tot += red[w];
        x = x * (1.0f / sqrt(tot / (float)hd + p.eps)) * nw[t];
    }
    sh[t] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int half_rd = p.rd >> 1;
    float y = x;
    if (t < p.rd) {
        const int i = t < half_rd ? t : t - half_rd;
        const float ang = (float)pos * inv[i];
        const float sn = sin(ang), cs = cos(ang);
        y = t < half_rd ? sh[t] * cs - sh[t + half_rd] * sn : sh[t - half_rd] * sn + sh[t] * cs;
    }
    if (isq) {
        qo[((ulong)r * (ulong)p.nh + (ulong)jh) * (ulong)hd + (ulong)t] = y;
    } else {
        const ulong mo = ((ulong)jh * (ulong)p.cap + (ulong)pos) * (ulong)hd + (ulong)t;
        const float vv = v[((ulong)r * (ulong)p.nkv + (ulong)jh) * (ulong)hd + (ulong)t];
        const ulong so = (ulong)r * (ulong)p.sst + (ulong)jh * (ulong)p.shs + (ulong)t;
        km[mo] = (half)y;
        vm[mo] = (half)vv;
        kst[so] = y;
        vst[so] = vv;
    }
}

// ---- a[r][h][i] *= sigmoid(qg[r][h][hd + i]): the gated attention's output gate --------
kernel void rsl_mlxh_attn_gate(
    device       float *a  [[buffer(0)]],
    device const float *qg [[buffer(1)]],
    constant int &total    [[buffer(2)]],
    constant int &hd       [[buffer(3)]],
    uint gid               [[thread_position_in_grid]])
{
    const int e = (int)gid;
    if (e >= total) return;
    const int rh = e / hd;
    const int i = e - rh * hd;
    const float g = qg[(ulong)rh * 2ul * (ulong)hd + (ulong)hd + (ulong)i];
    const float sg = g >= 0.0f ? 1.0f / (1.0f + exp(-g)) : exp(g) / (1.0f + exp(g));
    a[e] *= sg;
}

// ---- Causal attention over the f16 mirrors ---------------------------------------------
// Query row r (position pos0 + r) of q head h attends keys 0..pos0 + r of kv head h / G in
// the head-major mirrors ([nkv][cap][hd]). A threadgroup (one simdgroup) a (q head, row):
// the scaled query in threadgroup memory; keys 32 at a time, a lane a key's dot product,
// the online softmax over the simdgroup (no infinities: Metal compiles with fast math), then
// each lane accumulates its hd / 32 output dims over the tile's keys (the weights broadcast
// by simd_shuffle). hd % 32 == 0, hd <= 512. Threadgroups (nh, n) of 32.
struct RslHybAttnP {
    int nh, nkv, hd, cap, pos0;
    float scale;
};

kernel void rsl_mlxh_attn_f16(
    device const float *q   [[buffer(0)]],
    device const half  *km  [[buffer(1)]],
    device const half  *vm  [[buffer(2)]],
    device       float *out [[buffer(3)]],
    constant RslHybAttnP &p [[buffer(4)]],
    uint2 tg                [[threadgroup_position_in_grid]],
    uint lane               [[thread_index_in_simdgroup]])
{
    threadgroup float qs[512];
    const int h = (int)tg.x, r = (int)tg.y;
    const int hd = p.hd, dpl = hd / 32;
    const int kvh = h / (p.nh / p.nkv);
    const int nk = p.pos0 + r + 1;
    device const float *qr = q + ((ulong)r * (ulong)p.nh + (ulong)h) * (ulong)hd;
    for (int d = (int)lane; d < hd; d += 32) qs[d] = qr[d] * p.scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half *kb = km + (ulong)kvh * (ulong)p.cap * (ulong)hd;
    device const half *vb = vm + (ulong)kvh * (ulong)p.cap * (ulong)hd;
    float acc[16];
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    float m = -1e30f, l = 0.0f;
    for (int t0 = 0; t0 < nk; t0 += 32) {
        const int t = t0 + (int)lane;
        float sc = -1e30f;
        if (t < nk) {
            device const half4 *kr = (device const half4 *)(kb + (ulong)t * (ulong)hd);
            float dot = 0.0f;
            for (int d4 = 0; d4 < hd / 4; ++d4) {
                const float4 kv = float4(kr[d4]);
                dot += qs[4 * d4] * kv.x + qs[4 * d4 + 1] * kv.y + qs[4 * d4 + 2] * kv.z +
                       qs[4 * d4 + 3] * kv.w;
            }
            sc = dot;
        }
        const float m_new = max(m, simd_max(sc));
        const float rescale = exp(m - m_new);
        const float pe = t < nk ? exp(sc - m_new) : 0.0f;
        l = l * rescale + simd_sum(pe);
        for (int i = 0; i < 16; ++i)
            if (i < dpl) acc[i] *= rescale;
        const int cnt = min(32, nk - t0);
        for (int jj = 0; jj < cnt; ++jj) {
            const float pj = simd_shuffle(pe, (ushort)jj);
            device const half *vr = vb + (ulong)(t0 + jj) * (ulong)hd + (ulong)lane;
            for (int i = 0; i < 16; ++i)
                if (i < dpl) acc[i] += pj * (float)vr[32 * i];
        }
        m = m_new;
    }
    const float il = l > 0.0f ? 1.0f / l : 0.0f;
    device float *orow = out + ((ulong)r * (ulong)p.nh + (ulong)h) * (ulong)hd + (ulong)lane;
    for (int i = 0; i < 16; ++i)
        if (i < dpl) orow[32 * i] = acc[i] * il;
}
