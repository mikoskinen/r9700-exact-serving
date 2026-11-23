/* tools/dbench/dpc.cpp (DRAFTER track 23.11.2026 round 152, lever DPC) -- one card, through libr4d's own exported entries
 * (dlopen'd): the DSpark query pass's stage-0 prologue as served on the fp8 wire (lever ARF 2 keeps DPR / DPR-E off):
 *   today  pre0 = r4d_rad_fill [T, hc] 0, pre1 = r4d_rad_fill [T, 1] 1 (pre_f one-hot on stream 0), col_a =
 *          r4d_rad_mhc_collapse (h0, pre_f -> x), norm_a = r4d_rad_rmsnorm (x, attn_norm -> xn)
 *   DPC    ONE r4d_rad_mhc_collapse_rmsnorm (h0, pre_c -> x, xn) over a PERSISTENT one-hot pre_c (uploaded once)
 *
 *  A  bytes: x and xn of both forms at every row count the drafter runs (blocks 2 / 3 / 5 x 1..32 sequences + edges), h0 =
 *     hc copies of a row set (what EMG's gather writes), three input kinds (typical, magnitudes 2^-60..2^60 a row, specials
 *     -0.0 / +-inf / NaN / subnormals / zero rows); also pre_c == the fills' pre_f.
 *  B  time back to back on one stream (HIP launch path, event-timed, p50 of 7 x ITERS): the four launches vs the one.
 *  D  (round 153, lever CNL) the served DPC (a) form's two launches col_a over pre_c + norm_a vs ONE
 *     r4d_rad_mhc_collapse_rmsnorm_l256 over pre_c (the norm's sum in rmsnorm's 256-lane partition): x and xn byte for byte at
 *     the 32 row counts x 3 kinds, + row invariance (rows of an M = T launch vs the same rows of the M = 160 launch), + time.
 *     Skipped when the library has no _l256 entry.
 * Usage: dpc LIBR4D [ITERS] */
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "rad_abi.h"

using Entry = int (*)(const RadArgs*, RadStream);

static void hc(hipError_t e, const char* w) {
    if (e != hipSuccess) { std::fprintf(stderr, "HIP %s: %s\n", w, hipGetErrorString(e)); std::exit(2); }
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t r32() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }
static float uni(float lo, float hi) { return lo + (hi - lo) * (float)(r32() & 0xffffff) / 16777216.0f; }
static uint16_t h_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static RadTensor T2(void* d, uint32_t dt, int64_t r, int64_t c, int64_t ld) {
    RadTensor t; std::memset(&t, 0, sizeof(t));
    t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r; t.shape[1] = c; t.stride[0] = ld; t.stride[1] = 1;
    return t;
}
static RadTensor T1(void* d, uint32_t dt, int64_t n) {
    RadTensor t; std::memset(&t, 0, sizeof(t));
    t.data = d; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1;
    return t;
}
static RadParam PI(const char* k, long long v) { RadParam p; std::memset(&p, 0, sizeof(p)); p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
static RadParam PS(const char* k, const char* v) { RadParam p; std::memset(&p, 0, sizeof(p)); p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }
static RadParam PF(const char* k, double v) { RadParam p; std::memset(&p, 0, sizeof(p)); p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }
struct Call {
    std::vector<RadTensor> t;
    std::vector<RadParam> p;
    RadArgs a{};
    void fix() { a.t = t.data(); a.n_t = (int)t.size(); a.p = p.data(); a.n_p = (int)p.size(); a.world_size = 1; }
};
static double p50(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: dpc LIBR4D [ITERS]\n"); return 2; }
    const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
    void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    auto fill = (Entry)dlsym(lib, "r4d_rad_fill");
    auto col = (Entry)dlsym(lib, "r4d_rad_mhc_collapse");
    auto nrm = (Entry)dlsym(lib, "r4d_rad_rmsnorm");
    auto cn = (Entry)dlsym(lib, "r4d_rad_mhc_collapse_rmsnorm");
    if (!fill || !col || !nrm || !cn) {
        std::fprintf(stderr, "symbols missing (%p %p %p %p)\n", (void*)fill, (void*)col, (void*)nrm, (void*)cn);
        return 2;
    }
    std::printf("dpc: %s\n", argv[1]);
    const int D = 5120, HC = 4, MAXM = 160;
    const double eps = 1e-20;   /* the model's rms_norm_eps (config.json) = what deepseek41 passes as m.c.eps */
    hipStream_t st; hc(hipStreamCreate(&st), "stream");
    hipEvent_t e0, e1; hc(hipEventCreate(&e0), "ev"); hc(hipEventCreate(&e1), "ev");
    const size_t nx = (size_t)MAXM * D, nh = nx * HC;
    uint16_t *dh, *dX[2], *dY[2];
    float *dpf, *dpc, *dw;
    hc(hipMalloc(&dh, nh * 2), "m");
    hc(hipMalloc(&dpf, (size_t)MAXM * HC * 4), "m"); hc(hipMalloc(&dpc, (size_t)MAXM * HC * 4), "m"); hc(hipMalloc(&dw, (size_t)D * 4), "m");
    for (int i = 0; i < 2; ++i) { hc(hipMalloc(&dX[i], nx * 2), "m"); hc(hipMalloc(&dY[i], nx * 2), "m"); }
    {   /* pre_c: the persistent one-hot rows, uploaded once (as deepseek41 does beside EMA's planes) */
        std::vector<float> hp((size_t)MAXM * HC, 0.0f);
        for (int m = 0; m < MAXM; ++m) hp[(size_t)m * HC] = 1.0f;
        hc(hipMemcpy(dpc, hp.data(), hp.size() * 4, hipMemcpyHostToDevice), "cp");
    }
    auto fill_inputs = [&](int kind) {
        std::vector<uint16_t> hx(nx), hh(nh);
        std::vector<float> hw(D);
        for (int m = 0; m < MAXM; ++m) {
            const float sc = kind == 1 ? std::ldexp(1.0f, (int)(r32() % 121) - 60) : 1.0f;
            for (int i = 0; i < D; ++i) hx[(size_t)m * D + i] = h_bf16(uni(-0.05f, 0.05f) * sc);
        }
        if (kind == 2) {
            const uint16_t sp[] = { 0x8000, 0x0000, 0x7f80, 0xff80, 0x7fc1, 0x0001, 0x8001, 0x7f7f, 0xff7f, 0x0080 };
            for (size_t i = 0; i < nx; i += 61) hx[i] = sp[r32() % 10];
            for (int m = 3; m < MAXM; m += 11)
                for (int i = 0; i < D; ++i) hx[(size_t)m * D + i] = (m % 2) ? 0x8000 : 0x0000;   /* zero rows (+0 / -0) */
        }
        for (int m = 0; m < MAXM; ++m)   /* h0 = hc copies of the row (EMG's gather / the expand casts) */
            for (int k = 0; k < HC; ++k) std::memcpy(&hh[((size_t)m * HC + k) * D], &hx[(size_t)m * D], (size_t)D * 2);
        for (int i = 0; i < D; ++i) hw[i] = uni(0.5f, 1.5f);
        hc(hipMemcpy(dh, hh.data(), nh * 2, hipMemcpyHostToDevice), "cp");
        hc(hipMemcpy(dw, hw.data(), (size_t)D * 4, hipMemcpyHostToDevice), "cp");
    };
    /* today's four launches over T rows into set 0; DPC's one into set 1 */
    auto mk_today = [&](int T, Call& f0, Call& f1, Call& cc, Call& nn) {
        f0.t = { T2(dpf, RAD_F32, T, HC, HC) }; f0.p = { PI("M", T), PI("n", HC), PS("dtype", "f32"), PF("value", 0.0) }; f0.fix();
        f1.t = { T2(dpf, RAD_F32, T, 1, HC) }; f1.p = { PI("M", T), PI("n", 1), PS("dtype", "f32"), PF("value", 1.0) }; f1.fix();
        cc.t = { T2(dh, RAD_BF16, T, (int64_t)HC * D, (int64_t)HC * D), T2(dpf, RAD_F32, T, HC, HC), T2(dX[0], RAD_BF16, T, D, D) };
        cc.p = { PI("M", T), PI("n", D), PI("hc", HC), PS("dtype", "bf16") }; cc.fix();
        nn.t = { T2(dX[0], RAD_BF16, T, D, D), T1(dw, RAD_F32, D), T2(dY[0], RAD_BF16, T, D, D) };
        nn.p = { PI("M", T), PI("n", D), PF("eps", eps), PS("dtype", "bf16") }; nn.fix();
    };
    auto mk_dpc = [&](int T, Call& c) {
        c.t = { T2(dh, RAD_BF16, T, (int64_t)HC * D, (int64_t)HC * D), T2(dpc, RAD_F32, T, HC, HC), T2(dX[1], RAD_BF16, T, D, D),
                T1(dw, RAD_F32, D), T2(dY[1], RAD_BF16, T, D, D) };
        c.p = { PI("M", T), PI("n", D), PI("hc", HC), PF("eps", eps), PS("dtype", "bf16") }; c.fix();
    };
    auto get = [&](const void* d, size_t bytes) { std::vector<uint8_t> v(bytes); hc(hipMemcpy(v.data(), d, bytes, hipMemcpyDeviceToHost), "cp"); return v; };
    auto ndiff16 = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
        long k = 0; for (size_t i = 0; i + 1 < a.size(); i += 2) k += (a[i] != b[i] || a[i + 1] != b[i + 1]); return k; };
    const int rows[] = { 1, 2, 3, 4, 5, 6, 8, 10, 15, 16, 17, 20, 24, 25, 30, 32, 33, 35, 40, 45, 48, 49, 50, 55, 60, 64, 65, 80, 96, 120, 128, 160 };
    int fails = 0, cells = 0, pre_bad = 0;
    long tot = 0;
    for (int kind = 0; kind < 3; ++kind) {
        fill_inputs(kind);
        int fk = 0;
        for (int T : rows) {
            for (int o = 0; o < 2; ++o) { hc(hipMemset(dX[o], 0xa5, nx * 2), "ms"); hc(hipMemset(dY[o], 0xa5, nx * 2), "ms"); }
            hc(hipMemset(dpf, 0x5a, (size_t)MAXM * HC * 4), "ms");
            Call f0, f1, cc, nn, c1;
            mk_today(T, f0, f1, cc, nn); mk_dpc(T, c1);
            int rc = fill(&f0.a, (RadStream)st) | fill(&f1.a, (RadStream)st) | col(&cc.a, (RadStream)st) | nrm(&nn.a, (RadStream)st);
            rc |= cn(&c1.a, (RadStream)st);
            hc(hipStreamSynchronize(st), "sync");
            const size_t b = (size_t)T * D * 2;
            const long dx = ndiff16(get(dX[0], b), get(dX[1], b)), dy = ndiff16(get(dY[0], b), get(dY[1], b));
            const auto pf = get(dpf, (size_t)T * HC * 4), pc = get(dpc, (size_t)T * HC * 4);
            const bool pre_eq = pf == pc;
            pre_bad += !pre_eq;
            const bool ok = !dx && !dy && !rc && pre_eq;
            fk += !ok; ++cells; tot += 2L * T * D;
            if (!ok || (kind == 0 && (T == 20 || T == 40 || T == 48)))
                std::printf("A  kind %d T %3d rc %d: x %ld / xn %ld of %d values differ, pre_f %s pre_c -> %s\n", kind, T, rc, dx, dy, T * D,
                            pre_eq ? "==" : "!=", ok ? "IDENTICAL" : "DIFFER");
        }
        std::printf("A  kind %d (%s): %d of %d row counts differ\n", kind,
                    kind == 0 ? "typical" : kind == 1 ? "magnitudes 2^-60 .. 2^60 a row" : "specials + zero rows", fk, (int)(sizeof rows / sizeof rows[0]));
        fails += fk;
    }
    std::printf("A  %d cells, %ld values (x + xn) compared: %d cells differ (pre_c != pre_f in %d) -> %s\n", cells, tot, fails, pre_bad,
                fails ? "FAIL" : "PASS");
    /* C (the served form of lever DPC (a)): col_a over pre_c, then norm_a, vs the fills + col_a + norm_a -- x and xn */
    int cfails = 0, ccells = 0;
    for (int kind = 0; kind < 3; ++kind) {
        fill_inputs(kind);
        for (int T : rows) {
            for (int o = 0; o < 2; ++o) { hc(hipMemset(dX[o], 0xa5, nx * 2), "ms"); hc(hipMemset(dY[o], 0xa5, nx * 2), "ms"); }
            hc(hipMemset(dpf, 0x5a, (size_t)MAXM * HC * 4), "ms");
            Call f0, f1, cc, nn;
            mk_today(T, f0, f1, cc, nn);
            Call c2, n2;
            c2.t = { T2(dh, RAD_BF16, T, (int64_t)HC * D, (int64_t)HC * D), T2(dpc, RAD_F32, T, HC, HC), T2(dX[1], RAD_BF16, T, D, D) };
            c2.p = { PI("M", T), PI("n", D), PI("hc", HC), PS("dtype", "bf16") }; c2.fix();
            n2.t = { T2(dX[1], RAD_BF16, T, D, D), T1(dw, RAD_F32, D), T2(dY[1], RAD_BF16, T, D, D) };
            n2.p = { PI("M", T), PI("n", D), PF("eps", eps), PS("dtype", "bf16") }; n2.fix();
            int rc = fill(&f0.a, (RadStream)st) | fill(&f1.a, (RadStream)st) | col(&cc.a, (RadStream)st) | nrm(&nn.a, (RadStream)st);
            rc |= col(&c2.a, (RadStream)st) | nrm(&n2.a, (RadStream)st);
            hc(hipStreamSynchronize(st), "sync");
            const size_t b = (size_t)T * D * 2;
            const long dx = ndiff16(get(dX[0], b), get(dX[1], b)), dy = ndiff16(get(dY[0], b), get(dY[1], b));
            const bool ok = !dx && !dy && !rc;
            cfails += !ok; ++ccells;
            if (!ok) std::printf("C  kind %d T %3d rc %d: x %ld / xn %ld differ -> DIFFER\n", kind, T, rc, dx, dy);
        }
    }
    std::printf("C  served DPC (a) = col_a over pre_c + norm_a vs fills + col_a + norm_a: %d of %d cells differ -> %s\n", cfails, ccells,
                cfails ? "FAIL" : "PASS");
    fails = cfails;   /* the verdict this bench reports = the served form's; A documents why the one-launch fold is NOT taken */
    /* D (lever CNL): col_a over pre_c + norm_a (set 0) vs ONE mhc_collapse_rmsnorm_l256 over pre_c (set 1) */
    auto cnl = (Entry)dlsym(lib, "r4d_rad_mhc_collapse_rmsnorm_l256");
    if (cnl) {
        int dfails = 0, dcells = 0, dinv = 0;
        long dtot = 0;
        for (int kind = 0; kind < 3; ++kind) {
            fill_inputs(kind);
            std::vector<uint8_t> refx, refy;   /* the M = 160 launch of the one-launch form: row invariance */
            {
                hc(hipMemset(dX[1], 0xa5, nx * 2), "ms"); hc(hipMemset(dY[1], 0xa5, nx * 2), "ms");
                Call c1; mk_dpc(MAXM, c1);
                if (cnl(&c1.a, (RadStream)st)) { std::printf("D  _l256 at M %d refused\n", MAXM); ++dfails; }
                hc(hipStreamSynchronize(st), "sync");
                refx = get(dX[1], nx * 2); refy = get(dY[1], nx * 2);
            }
            int fk = 0;
            for (int T : rows) {
                for (int o = 0; o < 2; ++o) { hc(hipMemset(dX[o], 0xa5, nx * 2), "ms"); hc(hipMemset(dY[o], 0xa5, nx * 2), "ms"); }
                Call c2, n2, c1;
                c2.t = { T2(dh, RAD_BF16, T, (int64_t)HC * D, (int64_t)HC * D), T2(dpc, RAD_F32, T, HC, HC), T2(dX[0], RAD_BF16, T, D, D) };
                c2.p = { PI("M", T), PI("n", D), PI("hc", HC), PS("dtype", "bf16") }; c2.fix();
                n2.t = { T2(dX[0], RAD_BF16, T, D, D), T1(dw, RAD_F32, D), T2(dY[0], RAD_BF16, T, D, D) };
                n2.p = { PI("M", T), PI("n", D), PF("eps", eps), PS("dtype", "bf16") }; n2.fix();
                mk_dpc(T, c1);
                int rc = col(&c2.a, (RadStream)st) | nrm(&n2.a, (RadStream)st);
                rc |= cnl(&c1.a, (RadStream)st);
                hc(hipStreamSynchronize(st), "sync");
                const size_t b = (size_t)T * D * 2;
                const auto x1 = get(dX[1], b), y1 = get(dY[1], b);
                const long dx = ndiff16(get(dX[0], b), x1), dy = ndiff16(get(dY[0], b), y1);
                const bool inv = std::equal(x1.begin(), x1.end(), refx.begin()) && std::equal(y1.begin(), y1.end(), refy.begin());
                dinv += !inv;
                const bool ok = !dx && !dy && !rc && inv;
                fk += !ok; ++dcells; dtot += 2L * T * D;
                if (!ok || (kind == 0 && (T == 20 || T == 40 || T == 48)))
                    std::printf("D  kind %d T %3d rc %d: x %ld / xn %ld of %d values differ, rows %s the M %d launch's -> %s\n", kind, T, rc, dx,
                                dy, T * D, inv ? "==" : "!=", MAXM, ok ? "IDENTICAL" : "DIFFER");
            }
            std::printf("D  kind %d: %d of %d row counts differ\n", kind, fk, (int)(sizeof rows / sizeof rows[0]));
            dfails += fk;
        }
        std::printf("D  lever CNL: _l256 one launch vs col_a over pre_c + norm_a: %d cells, %ld values (x + xn): %d cells differ (rows != the M %d "
                    "launch's in %d) -> %s\n", dcells, dtot, dfails, MAXM, dinv, dfails ? "FAIL" : "PASS");
        fails += dfails;
    } else {
        std::printf("D  skipped: no r4d_rad_mhc_collapse_rmsnorm_l256 in this library\n");
    }

    fill_inputs(0);
    for (int T : { 5, 10, 15, 20, 32, 40, 48, 64 }) {
        auto timed = [&](auto&& body) {
            std::vector<double> v;
            for (int r = 0; r < 7; ++r) {
                body(); hc(hipStreamSynchronize(st), "s");
                hc(hipEventRecord(e0, st), "e");
                for (int i = 0; i < iters; ++i) body();
                hc(hipEventRecord(e1, st), "e"); hc(hipEventSynchronize(e1), "e");
                float ms = 0; hc(hipEventElapsedTime(&ms, e0, e1), "el");
                v.push_back(1000.0 * ms / iters);
            }
            return p50(v);
        };
        Call f0, f1, cc, nn, c1;
        mk_today(T, f0, f1, cc, nn); mk_dpc(T, c1);
        const double t4 = timed([&] { fill(&f0.a, (RadStream)st); fill(&f1.a, (RadStream)st); col(&cc.a, (RadStream)st); nrm(&nn.a, (RadStream)st); });
        const double tcn = timed([&] { col(&cc.a, (RadStream)st); nrm(&nn.a, (RadStream)st); });
        const double t1 = timed([&] { cn(&c1.a, (RadStream)st); });
        Call cpc, npc; /* the served DPC (a) form: col_a over pre_c + norm_a */
        cpc.t = { T2(dh, RAD_BF16, T, (int64_t)HC * D, (int64_t)HC * D), T2(dpc, RAD_F32, T, HC, HC), T2(dX[0], RAD_BF16, T, D, D) };
        cpc.p = { PI("M", T), PI("n", D), PI("hc", HC), PS("dtype", "bf16") }; cpc.fix();
        npc.t = { T2(dX[0], RAD_BF16, T, D, D), T1(dw, RAD_F32, D), T2(dY[0], RAD_BF16, T, D, D) };
        npc.p = { PI("M", T), PI("n", D), PF("eps", eps), PS("dtype", "bf16") }; npc.fix();
        const double tpc = timed([&] { col(&cpc.a, (RadStream)st); nrm(&npc.a, (RadStream)st); });
        const double tl = cnl ? timed([&] { cnl(&c1.a, (RadStream)st); }) : 0.0;
        std::printf("B  T %3d: us back to back (p50 of 7 x %d): fills + collapse + rmsnorm %.2f, collapse + rmsnorm %.2f -> DPC one launch %.2f "
                    "(%+.2f vs the four); D: col_a(pre_c) + norm_a %.2f -> CNL _l256 %.2f (%+.2f)\n", T, iters, t4, tcn, t1, t1 - t4, tpc, tl,
                    tl - tpc);
    }
    std::printf("dpc: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
