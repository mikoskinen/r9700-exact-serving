/* tests/r4d_emu: the DRAFTER's lever GSE (round 91) on the host SIMT emulator -- moe_gemm_mxil_glu's kernel
 * (r4d_mx_mr_moe_il_glu: lever WCN's IL gate_up, xm_wm_kernel GLU 1, with swiglu_clamped in its epilogue) against the
 * pair it replaces on the served path: the IL gate_up as drafter_mx 7 serves it (r4d_mx_mr_moe_il, y [T, N]) followed by
 * libr4d's swiglu_clamped entry (r4d_rad_swiglu_clamped, the op MoeFP8's gate quantiser issues for a bf16 drafter,
 * n = N / 2), byte for byte over every element of y [T, N / 2] (rule A). The host twin of the DRAFTER's dbench --glu.
 * What it covers: the GLU lane map (8 gate rows and their 8 up rows a wave, each lane reading ITS row's IL tile slot,
 * row % 16 -- N / 2 off a 16-row tile: N 48 / 144 / 272), the up sums taken by DPP row_xmask 8, the bf16 rounding of
 * gate and up before the clamp, items past N / 2 (N 272: three 128-row groups, the last one partly dead), dead rows
 * (a dropped tail: 0, as swiglu_clamped(0, 0)), rows past AR, stacked experts and a table, a_order token / sorted, the
 * K paths inside WCN (2048 pipeline, 2176 PD-aligned, 2080 guarded) and two limits (10: the model's swiglu_limit, as the
 * drafter's declare carries it; 1.5: most values clamped). The GLU entry ignores drafter_mx (lever WCN's kernel whatever the switch): it runs at 7, 0 and 8. A
 * negative control (the GLU at half the limit) must differ where any value is clamped. Device-side expf lowering is the
 * same in both units on a card only if their flags match: that part is the DRAFTER's dbench on the card, not this test.
 *   r4d_emu_ds41glu [quick] */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "r4d_ds41_mxfp4_mr.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" void r4d_mx_mr_pin(int on, int h, int r, int mt, int wn, int grid);
extern "C" const char* r4d_mx_mr_last();
/* lever GSE's serving entry (r4d_ds41_mxfp4_mr.hip; declared in r4d_ds41_mxfp4.hip, not in the header) */
int r4d_mx_mr_moe_il_glu(RadStream s, const R4dMxMrCall& c, float limit);

namespace {
uint64_t g_rs = 0x9E3779B97F4A7C15ULL;
uint64_t rnd() { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17; return g_rs; }
uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
uint16_t rx() {
    const uint32_t c = (uint32_t)(rnd() % 1000);
    if (c < 5) return 0x0000;
    if (c < 10) return 0x8000;
    if (c < 15) return (uint16_t)((rnd() & 1 ? 0x8000 : 0) | (rnd() % 0x7f + 1));
    return f2bf((float)((int)(rnd() % 20001) - 10000) / 2500.0f);
}
int g_fail = 0, g_cases = 0;

/* the IL layout (test_ds41wcn.cpp's, = r4d_selftest --mxilcheck's host interleave of the native blocks) */
void to_il(const uint8_t* nat, uint8_t* il, int N, int nb) {
    for (int g = 0; g < N / 16; ++g)
        for (int b = 0; b < nb; ++b)
            for (int r = 0; r < 16; ++r) {
                const uint8_t* q = nat + ((long long)(16 * g + r) * nb + b) * 17;
                uint8_t* t = il + ((long long)g * nb + b) * 272;
                for (int hh = 0; hh < 2; ++hh)
                    for (int i = 0; i < 4; ++i) { t[8 * (r + 16 * hh) + i] = q[1 + 4 * hh + i]; t[8 * (r + 16 * hh) + 4 + i] = q[9 + 4 * hh + i]; }
                t[256 + r] = q[0];
            }
}

/* the served pair's second op: libr4d's swiglu_clamped entry over gu [T, N] -> y [T, N / 2] */
int swiglu(const std::vector<uint16_t>& gu, std::vector<uint16_t>& y, int T, int N, float lim) {
    RadTensor t[2]{};
    t[0].data = const_cast<uint16_t*>(gu.data()); t[0].dtype = RAD_BF16; t[0].rank = 2;
    t[0].shape[0] = T; t[0].shape[1] = N; t[0].stride[0] = N; t[0].stride[1] = 1;
    t[1].data = y.data(); t[1].dtype = RAD_BF16; t[1].rank = 2;
    t[1].shape[0] = T; t[1].shape[1] = N / 2; t[1].stride[0] = N / 2; t[1].stride[1] = 1;
    RadParam p[4]{};
    p[0] = { "M", RAD_P_INT, T, 0, nullptr, 0.0 };
    p[1] = { "n", RAD_P_INT, N / 2, 0, nullptr, 0.0 };
    p[2] = { "limit", RAD_P_F64, 0, 0, nullptr, (double)lim };
    p[3] = { "dtype", RAD_P_STR, 0, 0, "bf16", 0.0 };
    RadArgs a{}; a.t = t; a.n_t = 2; a.p = p; a.n_p = 4;
    return r4d_rad_swiglu_clamped(&a, nullptr);
}

void run(bool quick) {
    const int E = 8, EG = 32, top_k = 3;
    struct Sh { int N, K; bool srt; const char* path; };
    const Sh shapes[] = { { 32, 2048, false, "N/2 16 on a tile, UK 64 pipeline" }, { 48, 2176, true, "N/2 24 off a tile, UK 68 PD-aligned" },
                          { 144, 2080, false, "N/2 72 off a tile, UK 65 guarded" }, { 272, 2048, true, "N/2 136, three row groups" } };
    const std::vector<int> toks = quick ? std::vector<int>{ 1, 6, 17, 40 } : std::vector<int>{ 1, 2, 5, 6, 8, 16, 17, 24, 33, 40, 48 };
    for (const Sh& sh : shapes) {
        const int nb = sh.K / 32, NH = sh.N / 2;
        const long long rb = (long long)nb * 17, es = (long long)sh.N * rb;
        std::vector<uint8_t> w((size_t)(E * es)), wi((size_t)(E * es));
        for (size_t b = 0; b < w.size(); b += 17) {
            w[b] = (uint8_t)(118 + rnd() % 14);
            for (int i = 1; i < 17 && b + i < w.size(); ++i) w[b + i] = (uint8_t)rnd();
        }
        for (int e = 0; e < E; ++e) to_il(w.data() + e * es, wi.data() + e * es, sh.N, nb);
        std::vector<const uint8_t*> tabi((size_t)E);
        for (int e = 0; e < E; ++e) tabi[(size_t)e] = wi.data() + e * es;
        int sc = 0, sf = 0, neg = 0, negd = 0;
        for (int tk : toks)
            for (int variant = 0; variant < 16; ++variant) {
                const bool tail = variant & 1, table = variant & 2, al = variant & 4, short_ar = variant & 8;
                if (quick && (variant & 8) && tk != 17) continue;
                std::vector<std::vector<int32_t>> by((size_t)EG);
                std::vector<int> pool(4);
                for (int t = 0; t < tk; ++t) {
                    if (t % 5 == 0) for (auto& p : pool) p = (int)(rnd() % EG);
                    int pick[3] = { -1, -1, -1 };
                    for (int j = 0; j < top_k; ++j) {
                        int e, guard = 0;
                        do { e = rnd() % 10 < 7 ? pool[rnd() % 4] : (int)(rnd() % EG); } while ((e == pick[0] || e == pick[1] || e == pick[2]) && ++guard < 64);
                        pick[j] = e;
                        by[(size_t)e].push_back(t * top_k + j);
                    }
                }
                std::vector<int32_t> off((size_t)(E + 1), 0), sorted;
                const int rank = tk % 4;
                for (int e = 0; e < E; ++e) {
                    const auto& v = by[(size_t)(rank * E + e)];
                    off[(size_t)(e + 1)] = off[(size_t)e] + (int32_t)v.size();
                    sorted.insert(sorted.end(), v.begin(), v.end());
                }
                if (tail) sorted.resize((size_t)(tk * top_k), -1);
                const int T = (int)sorted.size();
                if (T == 0) continue;
                int AR = sh.srt ? T : tk;
                if (short_ar) AR = AR > 1 ? AR - AR / 3 : AR;   /* rows past AR: zeros */
                std::vector<uint16_t> x((size_t)(sh.srt ? T : tk) * sh.K);
                for (auto& v : x) v = rx();
                const float lim = (tk + variant) % 3 == 0 ? 1.5f : 10.0f;
                /* the pair: the served IL gate_up (drafter_mx 7) into gu [T, N], then swiglu_clamped into ref [T, N / 2] */
                std::vector<uint16_t> gu((size_t)T * sh.N, 0xA5A5), ref((size_t)T * NH, 0xA5A5), got((size_t)T * NH);
                R4dMxMrCall c{ x.data(), (long long)sh.K, al ? 1 : 0, AR, table ? nullptr : wi.data(), table ? tabi.data() : nullptr, rb, es,
                               gu.data(), (long long)sh.N, sorted.data(), off.data(), T, sh.N, sh.K, E, top_k, sh.srt ? 1 : 0, tk, false };
                r4d_mx_mr_set(7);
                const int rp = r4d_mx_mr_moe_il(nullptr, c);
                const std::string fp = r4d_mx_mr_last();
                r4d_mx_mr_set(0);
                const int rs = rp == 0 ? swiglu(gu, ref, T, sh.N, lim) : -1;
                if (rp != 0 || rs != RAD_OK) {
                    std::printf("FAIL %dx%d tokens %d: reference rc %d / swiglu rc %d\n", sh.N, sh.K, tk, rp, rs);
                    ++g_fail; ++sf; continue;
                }
                R4dMxMrCall cg = c;
                cg.y = got.data();
                cg.y_ld = NH;
                for (int mx : { 7, 0, 8 }) {
                    std::fill(got.begin(), got.end(), 0x5A5A);
                    r4d_mx_mr_set(mx);
                    const int rc = r4d_mx_mr_moe_il_glu(nullptr, cg, lim);
                    r4d_mx_mr_set(0);
                    ++g_cases; ++sc;
                    if (rc != 0) { std::printf("FAIL %dx%d tokens %d mx %d: GLU rc %d\n", sh.N, sh.K, tk, mx, rc); ++g_fail; ++sf; continue; }
                    if (got != ref) {
                        size_t bad = 0, first = 0;
                        for (size_t e = 0; e < got.size(); ++e) if (got[e] != ref[e]) { if (!bad) first = e; ++bad; }
                        std::printf("FAIL %dx%d tokens %d%s%s%s%s mx %d limit %g (%s | pair %s): %zu of %zu differ, first row %zu col %zu (%04x vs %04x)\n",
                                    sh.N, sh.K, tk, tail ? " tail" : "", table ? " table" : "", al ? " x_al" : "", short_ar ? " short AR" : "", mx,
                                    (double)lim, r4d_mx_mr_last(), fp.c_str(), bad, got.size(), first / (size_t)NH, first % (size_t)NH,
                                    got[first], ref[first]);
                        ++g_fail; ++sf;
                    }
                }
                /* negative control: half the limit must change the bytes wherever the pair clamped a value */
                if (variant == 0 && tk >= 16) {
                    bool clamped = false;
                    for (int r = 0; r < T && !clamped; ++r)
                        for (int j = 0; j < NH && !clamped; ++j) {
                            uint32_t ug = (uint32_t)gu[(size_t)r * sh.N + j] << 16, uu = (uint32_t)gu[(size_t)r * sh.N + NH + j] << 16;
                            float g, u; std::memcpy(&g, &ug, 4); std::memcpy(&u, &uu, 4);
                            clamped = g > 0.5f * lim || std::fabs(u) > 0.5f * lim;
                        }
                    if (clamped) {
                        ++neg;
                        std::fill(got.begin(), got.end(), 0x5A5A);
                        r4d_mx_mr_moe_il_glu(nullptr, cg, 0.5f * lim);
                        if (got == ref) { std::printf("FAIL %dx%d tokens %d: the negative control (limit / 2) is IDENTICAL\n", sh.N, sh.K, tk); ++g_fail; ++sf; }
                        else ++negd;
                    }
                }
            }
        std::printf("GLU %dx%d (%s): %d cases, %d failures; negative controls %d of %d differ\n", sh.N, sh.K, sh.path, sc, sf, negd, neg);
        std::fflush(stdout);
    }
}
}  // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && !std::strcmp(argv[1], "quick");
    run(quick);
    std::printf("%s: %d cases, %d failures\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
