/* ibench (DRAFTER track, tp8 loop 19.11.2026 round 19) -- one card, the TRUNK indexer's index_score at decode heights as served
 * (libr4d r4d_rad_ds41_index_score: the decode band's scalar kernel ds41_index_score_kernel<HS> at <= 48 rows, bf16 keys, no keep,
 * ix_ni as BEST sets it = 0: every position in [reach, C) of a row gets -inf). Why: the follower's 48-row lane step carries
 * 3 x <2> + 1 x <4> = 465 us of index_score (lq180 stamps, 130 us a <2> call), ~8x the f32 FMA floor of its dots (A).
 *
 * usage: ibench [--seqs 16] [--rpr 3] [--ctx 3000] [--width 0 (= ctx / ratio + 1 + rpr)] [--heads 32] [--ratio 4] [--iters 100]
 *        [--ni 0] (rows = seqs x rpr; each sequence's rows at positions ctx .. ctx + rpr - 1) */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <functional>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "r4d_ds41_sparse.hip"   /* whole: the stock decode-band kernel's helpers for the exact variants below */

const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_cap = 0;
int r4d_dispatch_n = 0;
unsigned int* r4d_8a8_split_ctr(RadStream, const void*) { return nullptr; }
int r4d_f32dec_rgs_form(int) { return 0; }


/* lever IXQ (round 19, bench only): the stock decode-band kernel with q widened to f32 ONCE (a launch before), so the dots' q operands
 * come from scalar loads as the f32 values the stock form converts in its loop (the same values, the same fmaf chain in d order, the
 * same roundings and head-order sum = the stock bytes); NH heads a pass (stock 4). */
namespace ix {
__global__ void widen_kernel(const uint16_t* q, float* qf, long n) {
    const long i = (long)blockIdx.x * 256 + threadIdx.x;
    if (i < n) qf[i] = __uint_as_float((uint32_t)q[i] << 16);
}
template <int HS, int NH>
__device__ __forceinline__ float score_entry_f(const DsScoreArgs& a, const float* qf, long m, const uint16_t* kp, float* part,
                                               int e, int sub, int h0, int h1) {
    constexpr int DM = 128, EPB = 256 / HS;
    float acc = 0.0f;
    if (kp) {
        float k[DM];
#pragma unroll
        for (int c = 0; c < DM / 8; ++c) {
            const uint4 v = *(const uint4*)(kp + c * 8);
            k[c * 8 + 0] = bf16w_lo(v.x); k[c * 8 + 1] = bf16w_hi(v.x);
            k[c * 8 + 2] = bf16w_lo(v.y); k[c * 8 + 3] = bf16w_hi(v.y);
            k[c * 8 + 4] = bf16w_lo(v.z); k[c * 8 + 5] = bf16w_hi(v.z);
            k[c * 8 + 6] = bf16w_lo(v.w); k[c * 8 + 7] = bf16w_hi(v.w);
        }
        const float* qrow = qf + m * (long)a.H * DM;
        const uint16_t* wrow = a.w + m * a.wr;
        for (int h = h0; h < h1; h += NH) {
            const float* qh[NH];
#pragma unroll
            for (int u = 0; u < NH; ++u) qh[u] = qrow + (long)(h + u < h1 ? h + u : h) * DM;
            float dd[NH];
#pragma unroll
            for (int u = 0; u < NH; ++u) dd[u] = 0.0f;
#pragma unroll
            for (int d = 0; d < DM; ++d)
#pragma unroll
                for (int u = 0; u < NH; ++u) dd[u] = __builtin_fmaf(qh[u][d], k[d], dd[u]);
#pragma unroll
            for (int u = 0; u < NH; ++u) {
                if (h + u >= h1) break;
                const int hh = h + u;
                const float dot = ds_round_bf16(dd[u]);
                const float wh = ds_round_bf16(ds_bf(wrow[(long)hh * a.wc]) * a.wscale);
                const float c = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh);
                if (HS == 1) acc = acc + c;
                else part[hh * EPB + e] = c;
            }
        }
    }
    if (HS > 1) {
        __syncthreads();
        if (sub == 0 && kp) {
            acc = 0.0f;
            for (int hh = 0; hh < a.H; ++hh) acc = acc + part[hh * EPB + e];
        }
        __syncthreads();
    }
    return acc;
}
/* lever IXS (round 19, bench only): the STOCK entry code byte for byte (bf16 q words through scalar loads, 4 heads a pass, the same
 * fmaf order) with __builtin_amdgcn_sched_barrier(0) every G steps of the unrolled d loop: the compiler cannot hoist all 256 scalar q
 * loads of a 4-head pass ahead (the stock kernel's 225 SGPR spills, -Rpass-analysis); scheduling only, the same operations. */
template <int HS, int G>
__device__ __forceinline__ float score_entry_s(const DsScoreArgs& a, long m, const uint16_t* kp, float* part, int e, int sub, int h0, int h1) {
    constexpr int DM = 128, EPB = 256 / HS;
    float acc = 0.0f;
    if (kp) {
        float k[DM];
#pragma unroll
        for (int c = 0; c < DM / 8; ++c) {
            const uint4 v = *(const uint4*)(kp + c * 8);
            k[c * 8 + 0] = bf16w_lo(v.x); k[c * 8 + 1] = bf16w_hi(v.x);
            k[c * 8 + 2] = bf16w_lo(v.y); k[c * 8 + 3] = bf16w_hi(v.y);
            k[c * 8 + 4] = bf16w_lo(v.z); k[c * 8 + 5] = bf16w_hi(v.z);
            k[c * 8 + 6] = bf16w_lo(v.w); k[c * 8 + 7] = bf16w_hi(v.w);
        }
        const uint32_t* qrow = (const uint32_t*)(a.q + m * a.qr);
        const uint16_t* wrow = a.w + m * a.wr;
        for (int h = h0; h < h1; h += 4) {
            const int nh = min(4, h1 - h);
            const uint32_t* q0 = qrow + (long)h * (DM / 2);
            const uint32_t* q1 = qrow + (long)(nh > 1 ? h + 1 : h) * (DM / 2);
            const uint32_t* q2 = qrow + (long)(nh > 2 ? h + 2 : h) * (DM / 2);
            const uint32_t* q3 = qrow + (long)(nh > 3 ? h + 3 : h) * (DM / 2);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int i = 0; i < DM / 2; ++i) {
                const uint32_t w0 = q0[i], w1 = q1[i], w2 = q2[i], w3 = q3[i];
                d0 = __builtin_fmaf(bf16w_lo(w0), k[2 * i], d0);
                d1 = __builtin_fmaf(bf16w_lo(w1), k[2 * i], d1);
                d2 = __builtin_fmaf(bf16w_lo(w2), k[2 * i], d2);
                d3 = __builtin_fmaf(bf16w_lo(w3), k[2 * i], d3);
                d0 = __builtin_fmaf(bf16w_hi(w0), k[2 * i + 1], d0);
                d1 = __builtin_fmaf(bf16w_hi(w1), k[2 * i + 1], d1);
                d2 = __builtin_fmaf(bf16w_hi(w2), k[2 * i + 1], d2);
                d3 = __builtin_fmaf(bf16w_hi(w3), k[2 * i + 1], d3);
                if constexpr (G > 0) { if (i % G == G - 1) __builtin_amdgcn_sched_barrier(0); }
            }
            const float dd[4] = { d0, d1, d2, d3 };
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (u >= nh) break;
                const int hh = h + u;
                const float dot = ds_round_bf16(dd[u]);
                const float wh = ds_round_bf16(ds_bf(wrow[(long)hh * a.wc]) * a.wscale);
                const float c = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh);
                if (HS == 1) acc = acc + c;
                else part[hh * EPB + e] = c;
            }
        }
    }
    if (HS > 1) {
        __syncthreads();
        if (sub == 0 && kp) {
            acc = 0.0f;
            for (int hh = 0; hh < a.H; ++hh) acc = acc + part[hh * EPB + e];
        }
        __syncthreads();
    }
    return acc;
}
/* lever IXL (round 19, bench only): the row's q parked in LDS as f32 once a block (the values the stock form converts in its loop),
 * read by every lane at one address (an LDS broadcast, 16 bytes = 4 d-steps a read) instead of 256 scalar loads a 4-head pass (the
 * stock kernel's 225 SGPR spills); the same fmaf chain in d order per (entry, head), the same roundings, the same head-order sum. */
template <int HS>
__device__ __forceinline__ float score_entry_l(const DsScoreArgs& a, const float* qs, long m, const uint16_t* kp, float* part,
                                               int e, int sub, int h0, int h1) {
    constexpr int DM = 128, EPB = 256 / HS;
    float acc = 0.0f;
    if (kp) {
        float k[DM];
#pragma unroll
        for (int c = 0; c < DM / 8; ++c) {
            const uint4 v = *(const uint4*)(kp + c * 8);
            k[c * 8 + 0] = bf16w_lo(v.x); k[c * 8 + 1] = bf16w_hi(v.x);
            k[c * 8 + 2] = bf16w_lo(v.y); k[c * 8 + 3] = bf16w_hi(v.y);
            k[c * 8 + 4] = bf16w_lo(v.z); k[c * 8 + 5] = bf16w_hi(v.z);
            k[c * 8 + 6] = bf16w_lo(v.w); k[c * 8 + 7] = bf16w_hi(v.w);
        }
        const uint16_t* wrow = a.w + m * a.wr;
        for (int h = h0; h < h1; h += 4) {
            const int nh = min(4, h1 - h);
            const float4* qa[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) qa[u] = (const float4*)(qs + (long)(u < nh ? h + u : h) * DM);
            float dd[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int i4 = 0; i4 < DM / 4; ++i4) {
                float4 qv[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) qv[u] = qa[u][i4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    dd[u] = __builtin_fmaf(qv[u].x, k[4 * i4 + 0], dd[u]);
                    dd[u] = __builtin_fmaf(qv[u].y, k[4 * i4 + 1], dd[u]);
                    dd[u] = __builtin_fmaf(qv[u].z, k[4 * i4 + 2], dd[u]);
                    dd[u] = __builtin_fmaf(qv[u].w, k[4 * i4 + 3], dd[u]);
                }
                if (i4 % 2 == 1) __builtin_amdgcn_sched_barrier(0);   /* scheduling only: no hoisting of all 128 LDS reads */
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (u >= nh) break;
                const int hh = h + u;
                const float dot = ds_round_bf16(dd[u]);
                const float wh = ds_round_bf16(ds_bf(wrow[(long)hh * a.wc]) * a.wscale);
                const float c = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh);
                if (HS == 1) acc = acc + c;
                else part[hh * EPB + e] = c;
            }
        }
    }
    if (HS > 1) {
        __syncthreads();
        if (sub == 0 && kp) {
            acc = 0.0f;
            for (int hh = 0; hh < a.H; ++hh) acc = acc + part[hh * EPB + e];
        }
        __syncthreads();
    }
    return acc;
}
/* dynamic LDS: [part H x EPB (HS > 1)] then [q H x 128 f32] */
template <int HS>
__global__ __launch_bounds__(256) void score_l_kernel(DsScoreArgs a) {
    constexpr int EPB = 256 / HS;
    float* part = (float*)r4d_ds41_sparse_dyn;
    float* qs = part + (HS > 1 ? a.H * EPB : 0);
    const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const int grp = wave / HS, sub = wave % HS;
    const int e = grp * 32 + lane;
    const long jb = (long)blockIdx.x * EPB, j = jb + e;
    const int hp = (a.H + HS - 1) / HS, h0 = sub * hp, h1 = min(a.H, h0 + hp);
    for (long m = blockIdx.y; m < a.M; m += gridDim.y) {
        float* srow = a.sc + m * a.sr;
        const long reach = m < a.Mv ? ((long)a.pos[m * a.ps] + 1) / a.ratio : 0;
        if (jb >= reach) {
            if (sub == 0 && j < a.C && !a.ni) srow[j * a.scs] = -kDsInf;
            continue;
        }
        {   /* park the row's q as f32 */
            const uint32_t* qrow = (const uint32_t*)(a.q + m * a.qr);
            for (int t = threadIdx.x; t < a.H * 64; t += 256) {
                const uint32_t w = qrow[t];
                qs[2 * t] = bf16w_lo(w);
                qs[2 * t + 1] = bf16w_hi(w);
            }
            lds_barrier();
        }
        const int s = ds_seq_of_row(a.cu, a.cs, a.S, a.row0 + m);
        const uint16_t* kp = ds_entry_key(a, s, j, reach);
        const float acc = score_entry_l<HS>(a, qs, m, kp, part, e, sub, h0, h1);
        if (sub == 0 && j < a.C && !(a.ni && j >= reach)) srow[j * a.scs] = kp ? ds_round_bf16(acc) : -kDsInf;
        lds_barrier();   /* qs reused by the next row of this block */
    }
}
template <int HS, int NH>
__global__ __launch_bounds__(256) void score_f_kernel(DsScoreArgs a, const float* qf) {
    constexpr int EPB = 256 / HS;
    float* part = (float*)r4d_ds41_sparse_dyn;
    const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const int grp = wave / HS, sub = wave % HS;
    const int e = grp * 32 + lane;
    const long jb = (long)blockIdx.x * EPB, j = jb + e;
    const int hp = (a.H + HS - 1) / HS, h0 = sub * hp, h1 = min(a.H, h0 + hp);
    for (long m = blockIdx.y; m < a.M; m += gridDim.y) {
        float* srow = a.sc + m * a.sr;
        const long reach = m < a.Mv ? ((long)a.pos[m * a.ps] + 1) / a.ratio : 0;
        if (jb >= reach) {
            if (sub == 0 && j < a.C && !a.ni) srow[j * a.scs] = -kDsInf;
            continue;
        }
        const int s = ds_seq_of_row(a.cu, a.cs, a.S, a.row0 + m);
        const uint16_t* kp = ds_entry_key(a, s, j, reach);
        float acc;
        if constexpr (NH >= 100) acc = score_entry_s<HS, NH - 100>(a, m, kp, part, e, sub, h0, h1);   /* IXS: G = NH - 100 */
        else acc = score_entry_f<HS, NH>(a, qf, m, kp, part, e, sub, h0, h1);
        if (sub == 0 && j < a.C && !(a.ni && j >= reach)) srow[j * a.scs] = kp ? ds_round_bf16(acc) : -kDsInf;
    }
}
}  // namespace ix

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

static RadTensor T(void* d, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t; std::memset(&t, 0, sizeof(t));
    t.data = d; t.dtype = dt; t.rank = (uint32_t)shape.size();
    int64_t acc = 1;
    for (size_t i = 0; i < shape.size(); ++i) t.shape[i] = shape[i];
    for (int i = (int)shape.size() - 1; i >= 0; --i) { t.stride[i] = acc; acc *= shape[i]; }
    return t;
}
static RadParam PI(const char* k, long long v) { RadParam p; std::memset(&p, 0, sizeof(p)); p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
static RadParam PS(const char* k, const char* v) { RadParam p; std::memset(&p, 0, sizeof(p)); p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }
static RadParam PF(const char* k, double v) { RadParam p; std::memset(&p, 0, sizeof(p)); p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }
static uint16_t h_to_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static uint64_t g_rs = 0x9e3779b97f4a7c15ull;
static uint64_t xr() { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17; return g_rs; }
static float frand() { return (float)((xr() >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; }

__global__ void flush_read(const uint4* p, size_t n, unsigned* sink) {
    uint32_t acc = 0;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) { const uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x9e3779b9u) sink[0] = acc;
}

int main(int argc, char** argv) {
    int seqs = 16, rpr = 3, ctx = 3000, width = 0, H = 32, ratio = 4, iters = 100, ni = 0;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto nx = [&]() { return i + 1 < argc ? argv[++i] : (char*)""; };
        if (k == "--seqs") seqs = std::atoi(nx());
        else if (k == "--rpr") rpr = std::atoi(nx());
        else if (k == "--ctx") ctx = std::atoi(nx());
        else if (k == "--width") width = std::atoi(nx());
        else if (k == "--heads") H = std::atoi(nx());
        else if (k == "--ratio") ratio = std::atoi(nx());
        else if (k == "--iters") iters = std::atoi(nx());
        else if (k == "--ni") ni = std::atoi(nx());
        else { std::fprintf(stderr, "unknown %s\n", k.c_str()); return 1; }
    }
    const int D = 128, cbs = 64, slot = D / ratio;
    const int S = seqs, M = S * rpr, C = width > 0 ? width : (ctx + rpr) / ratio + 1;
    const int nbt = (C * ratio + cbs - 1) / cbs + 1, nblk = S * nbt + 8;
    std::vector<uint16_t> hq((size_t)M * H * D), hw((size_t)M * H), hk((size_t)nblk * cbs * slot);
    for (auto& v : hq) v = h_to_bf16(frand() * 0.5f);
    for (auto& v : hw) v = h_to_bf16(frand());
    for (auto& v : hk) v = h_to_bf16(frand());
    std::vector<int32_t> bt((size_t)S * nbt), pos(M), cu(S + 1);
    std::vector<int32_t> perm(nblk); for (int i = 0; i < nblk; ++i) perm[i] = i;
    for (int i = nblk - 1; i > 0; --i) std::swap(perm[i], perm[(int)(xr() % (uint64_t)(i + 1))]);
    for (int s = 0; s < S; ++s) {
        for (int j = 0; j < nbt; ++j) bt[(size_t)s * nbt + j] = perm[(size_t)s * nbt + j];
        cu[s] = s * rpr;
        for (int r = 0; r < rpr; ++r) pos[(size_t)s * rpr + r] = ctx + r;
    }
    cu[S] = M;
    void *dq, *dw, *dk, *dbt, *dpos, *dcu, *dsc, *dcold, *dsink;
    const size_t scb = (size_t)M * C * 4;
    CK(hipMalloc(&dq, hq.size() * 2)); CK(hipMalloc(&dw, hw.size() * 2)); CK(hipMalloc(&dk, hk.size() * 2)); CK(hipMalloc(&dbt, bt.size() * 4));
    CK(hipMalloc(&dpos, pos.size() * 4)); CK(hipMalloc(&dcu, cu.size() * 4)); CK(hipMalloc(&dsc, scb)); CK(hipMalloc(&dsink, 64));
    CK(hipMalloc(&dcold, (size_t)256 << 20)); CK(hipMemset(dcold, 1, (size_t)256 << 20));
    CK(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice)); CK(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dk, hk.data(), hk.size() * 2, hipMemcpyHostToDevice)); CK(hipMemcpy(dbt, bt.data(), bt.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dpos, pos.data(), pos.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dcu, cu.data(), cu.size() * 4, hipMemcpyHostToDevice));
    hipStream_t st; CK(hipStreamCreate(&st));
    std::vector<RadTensor> t = { T(dq, RAD_BF16, { M, (int64_t)H * D }), T(dw, RAD_BF16, { M, H }), T(dk, RAD_BF16, { nblk, 1, cbs, slot }),
                                 T(dbt, RAD_I32, { S, nbt }), T(dpos, RAD_I32, { M }), T(dcu, RAD_I32, { S + 1 }), T(dsc, RAD_F32, { M, C }) };
    std::vector<RadParam> p = { PI("M", M), PI("heads", H), PI("dim", D), PI("ratio", ratio), PI("width", C),
                                PF("wscale", 1.0 / std::sqrt((double)D * H)), PS("dtype", "bf16"), PI("row_part", 0) };
    RadArgs a; std::memset(&a, 0, sizeof(a)); a.t = t.data(); a.n_t = (int)t.size(); a.p = p.data(); a.n_p = (int)p.size(); a.world_size = 1; a.wgp_count = 32;
    r4d_ix_ni_set(ni);
    auto run = [&]() { const int rc = r4d_rad_ds41_index_score(&a, (RadStream)st); if (rc != 0) { std::fprintf(stderr, "op rc %d\n", rc); std::exit(3); } };
    const int reach = (ctx + 1) / ratio;
    const int hs = [&]() { long cw = C; int h = 1; while (h < 8 && h * 2 <= H && (cw * h * 2 + 255) / 256 * M <= 1024 && (long)H * (256 / (h * 2)) * 4 <= 32768) h *= 2; return h; }();
    const double fma = (double)M * reach * H * D;
    std::printf("ibench: rows %d (%d x %d), heads %d x %d, ratio %d, ctx %d (reach ~%d entries), width C %d, HS %d, ix_ni %d; dots %.1f M fma, "
                "-inf plane %.2f MB, keys read %.2f MB\n", M, S, rpr, H, D, ratio, ctx, reach, C, hs, ni, fma / 1e6,
                ni ? 0.0 : (double)M * (C - reach) * 4 / 1e6, (double)M * reach * D * 2 / 1e6);
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    for (int i = 0; i < 5; ++i) run();
    CK(hipStreamSynchronize(st));
    CK(hipEventRecord(e0, st));
    for (int i = 0; i < iters; ++i) run();
    CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
    const double warm = ms * 1000.0 / iters;
    std::vector<double> c;
    for (int i = 0; i < 40; ++i) {
        hipLaunchKernelGGL(flush_read, dim3(2048), dim3(256), 0, st, (const uint4*)dcold, ((size_t)256 << 20) / 16, (unsigned*)dsink);
        CK(hipEventRecord(e0, st)); run(); CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
        CK(hipEventElapsedTime(&ms, e0, e1)); c.push_back(ms * 1000.0);
    }
    std::sort(c.begin(), c.end());
    std::printf("  index_score warm %.2f us, cold %.2f us; f32 fma floor at 24 TFLOPS %.2f us\n", warm, c[c.size() / 2], fma * 2 / 24e12 * 1e6);
    /* lever IXQ: the same op (no keep, bf16 keys, part 0) through the variant, bytes vs the stock plane */
    std::vector<float> ref((size_t)M * C), got((size_t)M * C);
    CK(hipMemset(dsc, 0x5A, scb)); run(); CK(hipStreamSynchronize(st)); CK(hipMemcpy(ref.data(), dsc, scb, hipMemcpyDeviceToHost));
    float* dqf; CK(hipMalloc(&dqf, (size_t)M * H * D * 4));
    DsScoreArgs s{};
    s.q = (const uint16_t*)dq; s.w = (const uint16_t*)dw; s.kc = (const uint16_t*)dk; s.bt = (const int*)dbt; s.pos = (const int*)dpos;
    s.cu = (const int*)dcu; s.sc = (float*)dsc; s.keep = nullptr; s.qr = (long)H * D; s.wr = H; s.wc = 1; s.btr = nbt; s.btc = 1; s.nblk = nblk;
    s.ps = 1; s.cs = 1; s.sr = C; s.scs = 1; s.row0 = 0; s.kr = 0; s.kcs = 0; s.nbt = nbt; s.S = S; s.M = M; s.Mv = M; s.C = C; s.H = H;
    s.ratio = ratio; s.cbs = cbs; s.slot = slot; s.block = 1; s.bshift = 0; s.kmx = 0; s.wscale = (float)(1.0 / std::sqrt((double)D * H)); s.ni = ni;
    const int epb = 256 / hs;
    const dim3 grid((unsigned)((C + epb - 1) / epb), (unsigned)M);
    const uint32_t lds = hs > 1 ? (uint32_t)(H * epb * 4) : 0u;
    const long nq = (long)M * H * D;
    int widen = 1;
    auto variant = [&](auto kern) {
        return [&, kern]() {
            if (widen) hipLaunchKernelGGL(ix::widen_kernel, dim3((unsigned)((nq + 255) / 256)), dim3(256), 0, st, (const uint16_t*)dq, dqf, nq);
            hipLaunchKernelGGL(kern, grid, dim3(256), lds, st, s, (const float*)dqf);
        };
    };
#define IXP(N) switch (hs) { case 1: return ix::score_f_kernel<1, N>; case 2: return ix::score_f_kernel<2, N>; case 4: return ix::score_f_kernel<4, N>; default: return ix::score_f_kernel<8, N>; }
    auto pick = [&](int nh) -> void (*)(DsScoreArgs, const float*) {
        if (nh == 102) { IXP(102) }
        if (nh == 104) { IXP(104) }
        if (nh == 108) { IXP(108) }
        if (nh == 116) { IXP(116) }
        if (nh == 132) { IXP(132) }
        if (nh == 100) { IXP(100) }
        if (nh == 164) { IXP(164) }
        IXP(4)
    };
    /* control: the stock kernel symbol itself launched directly (no R4D_EMIT), the same grid / LDS */
    auto stockd = [&]() -> void (*)(DsScoreArgs) { switch (hs) { case 1: return ds41_index_score_kernel<1>; case 2: return ds41_index_score_kernel<2>;
        case 4: return ds41_index_score_kernel<4>; default: return ds41_index_score_kernel<8>; } }();
    auto lkern = [&]() -> void (*)(DsScoreArgs) { switch (hs) { case 1: return ix::score_l_kernel<1>; case 2: return ix::score_l_kernel<2>;
        case 4: return ix::score_l_kernel<4>; default: return ix::score_l_kernel<8>; } }();
    const uint32_t llds = lds + (uint32_t)(H * 128 * 4);
    for (int nh : { -1, -2, 100, -1, -2 }) {
        widen = nh >= 0 && nh < 100;
        std::function<void()> f;
        if (nh == -1) f = [&]() { hipLaunchKernelGGL(stockd, grid, dim3(256), lds, st, s); };
        else if (nh == -2) f = [&]() { hipLaunchKernelGGL(lkern, grid, dim3(256), llds, st, s); };
        else f = variant(pick(nh));
        CK(hipMemset(dsc, 0x5A, scb)); f(); CK(hipStreamSynchronize(st)); CK(hipMemcpy(got.data(), dsc, scb, hipMemcpyDeviceToHost));
        const long nd = [&]() { long n = 0; for (size_t i = 0; i < ref.size(); ++i) n += std::memcmp(&ref[i], &got[i], 4) != 0; return n; }();
        for (int i = 0; i < 5; ++i) f();
        CK(hipStreamSynchronize(st)); CK(hipEventRecord(e0, st));
        for (int i = 0; i < iters; ++i) f();
        CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1)); CK(hipEventElapsedTime(&ms, e0, e1));
        const double vw = ms * 1000.0 / iters;
        std::vector<double> vc;
        for (int i = 0; i < 40; ++i) {
            hipLaunchKernelGGL(flush_read, dim3(2048), dim3(256), 0, st, (const uint4*)dcold, ((size_t)256 << 20) / 16, (unsigned*)dsink);
            CK(hipEventRecord(e0, st)); f(); CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
            CK(hipEventElapsedTime(&ms, e0, e1)); vc.push_back(ms * 1000.0);
        }
        std::sort(vc.begin(), vc.end());
        if (nh == -2) std::printf("  IXL (q parked in LDS as f32, broadcast reads) warm %.2f us, cold %.2f us [plane vs stock: %ld of %zu differ]\n", vw, vc[vc.size() / 2], nd, ref.size());
        else if (nh < 0) std::printf("  stock kernel launched directly warm %.2f us, cold %.2f us [plane vs stock: %ld of %zu differ]\n", vw, vc[vc.size() / 2], nd, ref.size());
        else if (nh >= 100) std::printf("  IXS (stock code, sched barrier every %d d-steps) warm %.2f us, cold %.2f us [plane vs stock: %ld of %zu differ]\n",
                                   nh - 100, vw, vc[vc.size() / 2], nd, ref.size());
        else std::printf("  IXQ (q widened once + the scored kernel, %d heads a pass) warm %.2f us, cold %.2f us [plane vs stock: %ld of %zu differ]\n",
                         nh, vw, vc[vc.size() / 2], nd, ref.size());
    }
    return 0;
}
