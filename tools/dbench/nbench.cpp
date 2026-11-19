/* nbench (DRAFTER track 19.11.2026 round 20) -- one card, two streams: a trunk layer's q_b (gemm_nt_ggml with lever K1 fold a,
 * q5_K 8192 x 1280, the part-order WMMA form r4d_gg_wk_run under a launch code: 70724 = BEST's, 52499524 = D27's four-tile G2)
 * on stream A and the window key's fold c (rmsnorm_rope_roundtrip_kv_store, n 512, rot 64, f32 gains, bf16 cache) on stream B
 * in the decode band's pieces of <= 32 rows (deepseek41 kBiNorm), as one layer of a 48-row lane step issues them side by side
 * (lq180: the fold's calls run BESIDE q_b; under D27's G2 their duration doubles). Lever NRV (r4d_nrv_pin 0 / 256 / 512): the
 * fold's 1024-thread launches on fewer real threads with the 1024-wide sum order.
 * Per (code, nrv): us of q_b alone, the fold's pieces alone, and both from one start to the later end (median of iters, each
 * iteration behind a 256 MiB read on both streams = read-cold, TESTING.md rule 2); the fold's y + cache bytes vs nrv 0.
 * usage: nbench [--rows 48] [--iters 200] [--codes 70724,52499524] [--nrv 0,256,512] */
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
#include "r4d_ds41_wmk.h"

const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_cap = 0;
int r4d_dispatch_n = 0;

extern "C" int r4d_rad_rmsnorm_rope_roundtrip_kv_store(const RadArgs* a, RadStream s);
extern "C" void r4d_nrv_pin(int v);
/* the elem unit's other entries reach these (router, indexer bench hook, mix counters); the bench issues none of them */
int r4d_f32dec_rgs_form(int) { return 0; }
extern "C" void r4d_ix_mutate(int) {}
unsigned int* r4d_8a8_split_ctr(RadStream, const void*) { return nullptr; }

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
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; std::memcpy(&u, &h, 2); return u; }
static uint64_t g_rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd() { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17; return g_rs; }
static float frand() { return (float)((rnd() >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; }
struct Call { std::vector<RadTensor> t; std::vector<RadParam> p; RadArgs a; void fix() { std::memset(&a, 0, sizeof(a)); a.t = t.data(); a.n_t = (int)t.size(); a.p = p.data(); a.n_p = (int)p.size(); a.world_size = 1; a.wgp_count = 32; } };

__global__ void flush_read_kernel(const uint4* __restrict__ p, size_t n, unsigned* sink) {
    uint32_t acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) atomicAdd(sink, 1u);
}

static std::vector<long long> parse(const char* s) {
    std::vector<long long> v; std::string t(s); size_t a = 0;
    while (a <= t.size()) { size_t b = t.find(',', a); if (b == std::string::npos) b = t.size(); v.push_back(std::atoll(t.substr(a, b - a).c_str())); a = b + 1; }
    return v;
}
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; }

int main(int argc, char** argv) {
    int rows = 48, iters = 200, bchk = 0;
    std::vector<long long> codes = { 70724, 52499524 }, nrvs = { 0, 256, 512 };
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto nx = [&]() { return i + 1 < argc ? argv[++i] : (char*)"0"; };
        if (k == "--rows") rows = std::atoi(nx());
        else if (k == "--iters") iters = std::atoi(nx());
        else if (k == "--codes") codes = parse(nx());
        else if (k == "--nrv") nrvs = parse(nx());
        else if (k == "--bchk") bchk = std::atoi(nx());
    }
    const int M = rows, KQ = 1280, NQ = 8192, NK = 512, ROT = 64, CTX = 8192, BS = 64, NB = 256;
    hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0));
    std::printf("nbench: %s, %d CUs; rows %d (fold pieces of <= 32), iters %d, read-cold 256 MiB\n", pr.name, pr.multiProcessorCount, M, iters);
    /* q_b: x [M, 1280] bf16, fold a's gains f32, h [M, 1280], w q5_K 8192 rows x 5 blocks x 176 B, y [M, 8192] */
    const long long wld = (KQ / 256) * 176;
    std::vector<uint16_t> hx((size_t)M * KQ), hkx((size_t)M * NK);
    std::vector<float> hg(KQ), hkg(NK), hcs((size_t)CTX * ROT);
    std::vector<uint8_t> hw((size_t)NQ * wld);
    for (auto& v : hx) v = f2bf(frand() * 2.0f);
    for (auto& v : hkx) v = f2bf(frand() * 2.0f);
    for (auto& v : hg) v = 1.0f + 0.1f * frand();
    for (auto& v : hkg) v = 1.0f + 0.1f * frand();
    for (int p = 0; p < CTX; ++p)
        for (int i = 0; i < ROT / 2; ++i) {
            const double th = p * std::pow(10000.0, -2.0 * i / ROT);
            hcs[(size_t)p * ROT + i] = (float)std::cos(th); hcs[(size_t)p * ROT + ROT / 2 + i] = (float)std::sin(th);
        }
    for (size_t b = 0; b < hw.size(); b += 176) {
        for (int j = 0; j < 176; ++j) hw[b + j] = (uint8_t)rnd();
        const uint16_t d = f2h(0.002f + 0.001f * frand()), dm = f2h(0.001f + 0.0005f * frand());
        std::memcpy(&hw[b], &d, 2); std::memcpy(&hw[b + 2], &dm, 2);
    }
    uint16_t *dx, *dh, *dy, *dkx, *dky, *dkc; float *dg, *dkg, *dcs; uint8_t* dw; int32_t *dpos, *dslot;
    CK(hipMalloc(&dx, hx.size() * 2)); CK(hipMalloc(&dh, hx.size() * 2)); CK(hipMalloc(&dy, (size_t)M * NQ * 2));
    CK(hipMalloc(&dg, KQ * 4)); CK(hipMalloc(&dw, hw.size()));
    CK(hipMalloc(&dkx, hkx.size() * 2)); CK(hipMalloc(&dky, hkx.size() * 2)); CK(hipMalloc(&dkg, NK * 4));
    CK(hipMalloc(&dcs, hcs.size() * 4)); CK(hipMalloc(&dpos, M * 4)); CK(hipMalloc(&dslot, M * 4));
    const size_t kcb = (size_t)NB * BS * NK * 2;
    CK(hipMalloc(&dkc, kcb));
    CK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dg, hg.data(), KQ * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dkx, hkx.data(), hkx.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dkg, hkg.data(), NK * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dcs, hcs.data(), hcs.size() * 4, hipMemcpyHostToDevice));
    std::vector<int32_t> hp(M), hs(M);
    for (int i = 0; i < M; ++i) { hp[i] = 3000 + 97 * i % 5000; hs[i] = (i * 37) % (NB * BS); }
    CK(hipMemcpy(dpos, hp.data(), M * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dslot, hs.data(), M * 4, hipMemcpyHostToDevice));
    const size_t fl = (size_t)256 << 20;
    uint4* dfl; unsigned* dsink; CK(hipMalloc(&dfl, fl)); CK(hipMalloc(&dsink, 4)); CK(hipMemset(dfl, 1, fl));
    hipStream_t sa, sb; CK(hipStreamCreateWithFlags(&sa, hipStreamNonBlocking)); CK(hipStreamCreateWithFlags(&sb, hipStreamNonBlocking));
    hipEvent_t e0, ea, eb, f0; CK(hipEventCreate(&e0)); CK(hipEventCreate(&ea)); CK(hipEventCreate(&eb)); CK(hipEventCreate(&f0));

    /* the fold's pieces (kBiNorm 32), each its own RadArgs on row slices */
    std::vector<Call> fold;
    for (int r0 = 0; r0 < M; r0 += 32) {
        const int n = std::min(32, M - r0);
        Call c;
        c.t = { T(dkx + (size_t)r0 * NK, RAD_BF16, { n, NK }), T(dkg, RAD_F32, { NK }), T(dky + (size_t)r0 * NK, RAD_BF16, { n, NK }),
                T(dcs, RAD_F32, { CTX, ROT }), T(dpos + r0, RAD_I32, { n }), T(dslot + r0, RAD_I32, { n }),
                T(dkc, RAD_BF16, { NB, 1, BS, NK }) };
        c.p = { PI("M", 32), PI("n", NK), PF("eps", 1e-6), PI("n_head", 1), PI("head_dim", NK), PI("rot", ROT), PI("off", NK - ROT),
                PS("mode", "gptj"), PI("inverse", 0), PI("block", 32), PS("format", "fp8_e4m3"), PS("scale", "ue8m0"),
                PS("dtype", "bf16"), PI("block_size", BS), PS("kv_dtype", "bf16") };
        fold.push_back(std::move(c));
    }
    for (auto& c : fold) c.fix();
    auto run_fold = [&](hipStream_t s) {
        for (auto& c : fold) {
            const int rc = r4d_rad_rmsnorm_rope_roundtrip_kv_store(&c.a, (RadStream)s);
            if (rc != 0) { std::fprintf(stderr, "fold rc %d\n", rc); std::exit(3); }
        }
    };
    auto run_qb = [&](hipStream_t s, int code) {
        GgWkFold fo{}; fo.pro = 1; fo.g = dg; fo.eps = 1e-6f; fo.wadd = 0.0f; fo.mult = 1.0f; fo.nw = (M <= 32 ? 1024 : 512) / 32;
        fo.h = dh; fo.h_ld = KQ; fo.h_al = 1;
        const uint16_t* xd = dx; const long long xl = KQ; const int xal = 1; const uint8_t* wd = dw; void* yd = dy;
        const long long yl = NQ, Nv = NQ;
        const int rc = r4d_gg_wk_run((RadStream)s, code, 1 /* GG_Q5_K */, false, 1, &xd, &xl, &xal, &wd, wld, &yd, &yl, &Nv, M, KQ, &fo);
        if (rc != 0) { std::fprintf(stderr, "q_b code %d rc %d\n", code, rc); std::exit(4); }
    };
    auto flush = [&]() {
        flush_read_kernel<<<1024, 256, 0, sa>>>(dfl, fl / 16, dsink);
        CK(hipEventRecord(f0, sa)); CK(hipStreamWaitEvent(sb, f0, 0));
    };

    /* bytes: the fold at nrv 0 is the reference */
    std::vector<uint16_t> ry(hkx.size()), rc((size_t)kcb / 2), ty(hkx.size()), tc((size_t)kcb / 2);
    for (long long nv : nrvs) {
        r4d_nrv_pin((int)nv);
        CK(hipMemset(dkc, 0, kcb)); CK(hipMemset(dky, 0x77, hkx.size() * 2)); CK(hipDeviceSynchronize());   /* sb is non-blocking: no implicit order with the null stream's memsets */
        run_fold(sb); CK(hipStreamSynchronize(sb)); CK(hipGetLastError());
        CK(hipMemcpy(ty.data(), dky, ty.size() * 2, hipMemcpyDeviceToHost)); CK(hipMemcpy(tc.data(), dkc, kcb, hipMemcpyDeviceToHost));
        if (nv == nrvs[0]) { ry = ty; rc = tc; }
        size_t dyn = 0, dcn = 0;
        for (size_t i = 0; i < ty.size(); ++i) dyn += ty[i] != ry[i];
        for (size_t i = 0; i < tc.size(); ++i) dcn += tc[i] != rc[i];
        std::printf("bytes nrv %lld vs nrv %lld: y %zu of %zu differ, cache %zu of %zu differ\n", nv, nrvs[0], dyn, ty.size(), dcn, tc.size());
        { int rowsd = 0; for (int r = 0; r < M; ++r) { bool d = false; for (int i = 0; i < NK; ++i) d |= ty[(size_t)r * NK + i] != ry[(size_t)r * NK + i]; rowsd += d; }
          std::printf("   rows differing %d; row 0: %04x %04x %04x %04x | ref %04x %04x %04x %04x; row 40: %04x %04x | ref %04x %04x\n", rowsd,
                      ty[0], ty[1], ty[2], ty[3], ry[0], ry[1], ry[2], ry[3], ty[40 * NK], ty[40 * NK + 1], ry[40 * NK], ry[40 * NK + 1]); }
    }
    if (bchk > 0) {   /* fresh random rows (wider value ranges: tiny and large squares mixed) through every nrv */
        std::vector<size_t> dsum(nrvs.size(), 0);
        for (int rep = 0; rep < bchk; ++rep) {
            for (auto& v : hkx) { const float sc = std::ldexp(1.0f, (int)(rnd() % 24) - 12); v = f2bf(frand() * sc); }
            CK(hipMemcpy(dkx, hkx.data(), hkx.size() * 2, hipMemcpyHostToDevice));
            for (size_t j = 0; j < nrvs.size(); ++j) {
                r4d_nrv_pin((int)nrvs[j]);
                CK(hipMemset(dky, 0x77, hkx.size() * 2)); CK(hipDeviceSynchronize());
                run_fold(sb); CK(hipStreamSynchronize(sb));
                CK(hipMemcpy(ty.data(), dky, ty.size() * 2, hipMemcpyDeviceToHost));
                if (j == 0) ry = ty;
                for (size_t i = 0; i < ty.size(); ++i) dsum[j] += ty[i] != ry[i];
            }
        }
        for (size_t j = 0; j < nrvs.size(); ++j)
            std::printf("bchk %d x %d rows: nrv %lld vs nrv %lld: %zu of %zu y elements differ\n", bchk, M, nrvs[j], nrvs[0], dsum[j], (size_t)bchk * ty.size());
        r4d_nrv_pin(0);
        CK(hipMemcpy(dkx, hkx.data(), hkx.size() * 2, hipMemcpyHostToDevice));
    }
    /* the fold's repeat (determinism) and q_b's bytes per code (both codes are the same part order: equal expected) */
    std::vector<uint16_t> qref((size_t)M * NQ), qt((size_t)M * NQ);
    for (size_t ci = 0; ci < codes.size(); ++ci) {
        CK(hipMemset(dy, 0, qt.size() * 2)); CK(hipDeviceSynchronize()); run_qb(sa, (int)codes[ci]); CK(hipStreamSynchronize(sa));
        CK(hipMemcpy(qt.data(), dy, qt.size() * 2, hipMemcpyDeviceToHost));
        if (ci == 0) qref = qt;
        size_t d = 0; for (size_t i = 0; i < qt.size(); ++i) d += qt[i] != qref[i];
        std::printf("bytes q_b code %lld vs code %lld: %zu of %zu differ\n", codes[ci], codes[0], d, qt.size());
    }

    std::printf("%-10s %-5s %10s %10s %10s %10s %10s\n", "code", "nrv", "qb_alone", "fold_alone", "both_end", "qb_beside", "fold_beside");
    for (long long code : codes)
        for (long long nv : nrvs) {
            r4d_nrv_pin((int)nv);
            std::vector<double> qa, fa, bo, qbs, fbs;
            for (int it = 0; it < iters + 5; ++it) {
                float t1 = 0, t2 = 0;
                /* q_b alone */
                flush(); CK(hipEventRecord(e0, sa)); run_qb(sa, (int)code); CK(hipEventRecord(ea, sa)); CK(hipEventSynchronize(ea));
                CK(hipEventElapsedTime(&t1, e0, ea));
                /* fold alone */
                flush(); CK(hipEventRecord(e0, sb)); run_fold(sb); CK(hipEventRecord(eb, sb)); CK(hipEventSynchronize(eb));
                CK(hipEventElapsedTime(&t2, e0, eb));
                /* both: one start (e0 on A, B waits on it), q_b on A, the fold's pieces on B */
                float u1 = 0, u2 = 0;
                flush(); CK(hipEventRecord(e0, sa)); CK(hipStreamWaitEvent(sb, e0, 0));
                run_qb(sa, (int)code); run_fold(sb);
                CK(hipEventRecord(ea, sa)); CK(hipEventRecord(eb, sb)); CK(hipEventSynchronize(ea)); CK(hipEventSynchronize(eb));
                CK(hipEventElapsedTime(&u1, e0, ea)); CK(hipEventElapsedTime(&u2, e0, eb));
                if (it < 5) continue;
                qa.push_back(t1 * 1e3); fa.push_back(t2 * 1e3); bo.push_back(std::max(u1, u2) * 1e3); qbs.push_back(u1 * 1e3); fbs.push_back(u2 * 1e3);
            }
            std::printf("%-10lld %-5lld %10.1f %10.1f %10.1f %10.1f %10.1f\n", code, nv, med(qa), med(fa), med(bo), med(qbs), med(fbs));
        }
    r4d_nrv_pin(0);
    return 0;
}
