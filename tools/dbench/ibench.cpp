/* ibench (DRAFTER track, tp8 loop 19.11.2026 round 19) -- one card, the TRUNK indexer's index_score at decode heights as served
 * (libr4d r4d_rad_ds41_index_score: the decode band's scalar kernel ds41_index_score_kernel<HS> at <= 48 rows, bf16 keys, no keep,
 * ix_ni as BEST sets it = 0: every position in [reach, C) of a row gets -inf). Why: the follower's 48-row lane step carries
 * 3 x <2> + 1 x <4> = 465 us of index_score (lq180 stamps, 130 us a <2> call), ~8x the f32 FMA floor of its dots (A).
 *
 * usage: ibench [--seqs 16] [--rpr 3] [--ctx 3000] [--width 0 (= ctx / ratio + 1 + rpr)] [--heads 32] [--ratio 4] [--iters 100]
 *        [--ni 0] (rows = seqs x rpr; each sequence's rows at positions ctx .. ctx + rpr - 1) */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "rad_abi.h"

const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_cap = 0;
int r4d_dispatch_n = 0;
unsigned int* r4d_8a8_split_ctr(RadStream, const void*) { return nullptr; }
int r4d_f32dec_rgs_form(int) { return 0; }

extern "C" int r4d_rad_ds41_index_score(const RadArgs* a, RadStream s);
void r4d_ix_ni_set(int v);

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
    return 0;
}
