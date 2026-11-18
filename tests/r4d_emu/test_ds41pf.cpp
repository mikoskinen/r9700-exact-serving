/* tests/r4d_emu: lever GPF's prefill WMMA forms (r4d_ds41_ggml_pf.hip, gg_pf_kernel at every built (MT, NT, WN))
 * against the stock WMMA kernel (gg_wm_kernel, the same unit's copy of r4d_ds41_ggml.hip's source) on the host
 * SIMT emulator, byte for byte.
 *
 * q5_K / q6_K / q8_0 (and q6_K with the head's f32 output), K 256 / 768 / 1280, N 300 (a partial 16-column tile
 * and a partial block at every block width 128 / 256 / 512), M 49 / 64 / 97 / 111 (partial 16-row tiles and blocks
 * at every block height 32 / 48 / 64). Weights: random quant bytes, scales random finite f16 (normal, subnormal,
 * near the f16 top); activations: random bf16 with zeros of both signs, subnormals, huge values (products and sums
 * that overflow to inf, inf - inf NaNs) and infinities.
 *
 * Lever GPF-b (r4d_ds41_f32pf.hip): every tiled gemm_nt_f32 form against the stock gemm_nt_f32 (r4d_glm.hip's
 * launcher with the switch off, the form it picks at that M) at the real K 5120 and N 96 (router, a quarter of 384),
 * 384 and 1024 (compressor kv | gate), M 49 / 64 / 97 / 130, for f32 weights and for bf16 weights (the
 * RADIANCE_DS41_ROUTER_BF16 storage), pitches past the widths; tail columns of the output pitch must stay untouched.
 *
 * Lever A11 (GPF-1k, ds41-nc): the table's row-ranged entries ("type:NxK@LO-HI=form", form 0 = the stock kernel) --
 * parsed (malformed ones skipped), taken under gg_pf 2 / pin -2 only and only for LO <= M <= HI, gg_pf 1 the plain
 * entries alone (int12's rule) -- and the launches they pick byte-identical to the stock kernel. Runs first: the table is
 * read once, at the first rule.
 *
 *   r4d_emu_ds41pf [quick]      quick: one K, two M (and fewer f32 cases) */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_ds41_ggml_pf.h"
#include "r4d_plugin.h"
#include "r4d_wkpf_table.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int r4d_gg_pf_emu_stock(const R4dGgPfCall& c);
extern "C" void r4d_gg_pf_pin(int code);
extern "C" const char* r4d_gg_pf_last();
extern "C" int r4d_gg_pf_forms(int* out, int cap);
extern "C" void r4d_f32pf_pin(int code);
extern "C" const char* r4d_f32pf_last();
extern "C" int r4d_f32pf_forms(int* out, int cap);
extern "C" int r4d_gg_pf_rule(int ty, int N, int K, int M, int ranged);

namespace {

enum { Q8_0 = 0, Q5_K = 1, Q6_K = 2 };   /* gg_gemm's GG_* codes */

uint64_t g_rs = 0x9E3779B97F4A7C15ull;
uint64_t rnd() { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17; return g_rs; }

uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
uint16_t rnd_f16() {
    const uint32_t k = (uint32_t)(rnd() % 100);
    const uint16_t sign = (uint16_t)((rnd() & 1) << 15);
    uint16_t e;
    if (k < 8) e = 0;
    else if (k < 12) e = (uint16_t)(28 + rnd() % 3);
    else e = (uint16_t)(5 + rnd() % 8);
    return (uint16_t)(sign | (e << 10) | (uint16_t)(rnd() & 0x3ff));
}
void fill_row(uint16_t* x, int K, int mode) {
    for (int k = 0; k < K; ++k) {
        const uint32_t c = (uint32_t)(rnd() % 1000);
        if (c < 5) x[k] = 0x0000;
        else if (c < 10) x[k] = 0x8000;
        else if (c < 15) x[k] = (uint16_t)((rnd() & 1 ? 0x8000 : 0) | (rnd() % 0x7f + 1));
        else x[k] = f2bf((float)((int)(rnd() % 20001) - 10000) / 2500.0f);
    }
    if (mode == 1) x[rnd() % K] = (uint16_t)((rnd() & 1 ? 0x8000 : 0) | 0x7f80);
    if (mode == 2)
        for (int e = 0; e < 3; ++e)
            x[rnd() % K] = f2bf((rnd() & 1 ? -1.0f : 1.0f) * std::ldexp(1.0f + (float)(rnd() % 1000) / 1000.0f, 110 + (int)(rnd() % 17)));
}

int g_fail = 0, g_cases = 0;
long long g_fin = 0, g_inf = 0, g_nan = 0;

struct Ty { int ty; const char* name; int qk, bb; };
const Ty kTypes[] = { { Q5_K, "q5_K", 256, 176 }, { Q6_K, "q6_K", 256, 210 }, { Q8_0, "q8_0", 32, 34 } };

std::vector<uint8_t> make_w(const Ty& t, int N, int K) {
    const long long rb = (long long)K / t.qk * t.bb;
    std::vector<uint8_t> w((size_t)(N * rb));
    for (auto& b : w) b = (uint8_t)rnd();
    for (int n = 0; n < N; ++n)
        for (int b = 0; b < K / t.qk; ++b) {
            uint8_t* blk = w.data() + n * rb + (long long)b * t.bb;
            const uint16_t d = rnd_f16(), dm = rnd_f16();
            if (t.ty == Q6_K) std::memcpy(blk + 208, &d, 2);
            else { std::memcpy(blk, &d, 2); if (t.ty == Q5_K) std::memcpy(blk + 2, &dm, 2); }
        }
    return w;
}

/* Lever A11: the ranged table's rule and its launches (before anything reads the table). */
void a11_check() {
    setenv("RADIANCE_DS41_GG_PF_TABLE",
           "q6_K:300x768=426,q6_K:300x768@60-100=222,q6_K:300x768@101-120=0,q8_0:300x768@49-200=321,"
           "q6_K:300x768@40-50=222,q6_K:300x768@70-60=222,q6_K:300x768@60-90=999,q6_K:300x768@60-90=222x,bad", 1);
    struct Want { int ty, M, ranged, code; };
    const Want ws[] = { { Q6_K, 64, 0, 426 }, { Q6_K, 64, 1, 222 }, { Q6_K, 60, 1, 222 }, { Q6_K, 100, 1, 222 },
                        { Q6_K, 101, 1, 0 }, { Q6_K, 120, 1, 0 }, { Q6_K, 121, 1, 426 }, { Q6_K, 59, 1, 426 },
                        { Q6_K, 110, 0, 426 }, { Q8_0, 64, 0, 0 }, { Q8_0, 64, 1, 321 }, { Q8_0, 201, 1, 0 },
                        { Q5_K, 64, 1, 0 }, { Q5_K, 64, 0, 0 } };
    int bad = 0;
    for (const Want& w : ws) {
        const int got = r4d_gg_pf_rule(w.ty, 300, 768, w.M, w.ranged);
        ++g_cases;
        if (got != w.code) {
            std::printf("FAIL A11 rule ty %d M=%d ranged %d: form %d, want %d\n", w.ty, w.M, w.ranged, got, w.code);
            ++bad;
        }
    }
    /* the switch: gg_pf 1 / 2 / pin -2 through r4d_gg_pf_gemm, each launch against the stock kernel's bytes */
    const Ty& t = kTypes[1];   /* q6_K */
    const int N = 300, K = 768;
    const std::vector<uint8_t> w = make_w(t, N, K);
    const long long w_ld = (long long)K / t.qk * t.bb;
    struct Case { int sw, pin, M, rc; const char* last; };
    const Case cs[] = { { 1, 0, 64, 0, "form 426" }, { 2, 0, 64, 0, "form 222" }, { 2, 0, 111, 1, nullptr },
                        { 2, 0, 130, 0, "form 426" }, { 0, -2, 64, 0, "form 222" }, { 0, -1, 64, 0, "form 426" },
                        { 0, 0, 64, 1, nullptr } };
    for (const Case& k : cs) {
        std::vector<uint16_t> x((size_t)k.M * K);
        for (int m = 0; m < k.M; ++m) fill_row(x.data() + (size_t)m * K, K, m % 7 == 0 ? 1 : 0);
        std::vector<uint8_t> ref((size_t)k.M * N * 2, 0xA5), got((size_t)k.M * N * 2, 0xC3);
        R4dGgPfCall c{ t.ty, false, x.data(), (long long)K, w.data(), w_ld, ref.data(), (long long)N, k.M, N, K };
        if (r4d_gg_pf_emu_stock(c) != 0) { std::printf("FAIL A11 stock launch M=%d\n", k.M); ++bad; continue; }
        c.y = got.data();
        if (r4d_gg_pf_set(k.sw) != 1) { std::printf("FAIL A11 gg_pf %d refused\n", k.sw); ++bad; continue; }
        r4d_gg_pf_pin(k.pin);
        const int rc = r4d_gg_pf_gemm(nullptr, c);
        r4d_gg_pf_pin(0);
        r4d_gg_pf_set(0);
        ++g_cases;
        const bool last_ok = !k.last || !std::strcmp(r4d_gg_pf_last(), k.last);
        if (rc != k.rc || !last_ok || (rc == 0 && got != ref)) {
            std::printf("FAIL A11 gg_pf %d pin %d M=%d: rc %d (want %d), last '%s' (want '%s'), bytes %s\n", k.sw, k.pin, k.M,
                        rc, k.rc, r4d_gg_pf_last(), k.last ? k.last : "-", rc == 0 ? (got == ref ? "identical" : "DIFFER") : "-");
            ++bad;
        }
    }
    if (r4d_gg_pf_known(2) != 1 || r4d_gg_pf_known(3) != 0) { std::printf("FAIL A11 gg_pf 2 / 3 known %d / %d\n", r4d_gg_pf_known(2), r4d_gg_pf_known(3)); ++bad; }
    ++g_cases;
    g_fail += bad;
    std::printf("A11 ranged table: %s (%d failures)\n", bad ? "FAIL" : "ok", bad);
    std::fflush(stdout);
}

/* tp8 loop A5c: RADIANCE_DS41_WKPF_TABLE's parse (malformed entries and unknown forms skipped, every one named) and its pick
 * (shape + range, shape, type + range, type, else the shipped table: -1), on r4d_wkpf_table.h itself. */
void a5c_check() {
    auto known = [](int c) { return c == 0 || c == 326 || c == 334 || c == 350 || c == 366 || c == 414 || c == 9411; };
    std::vector<std::string> skipped;
    const auto t = r4d_wkpf::parse(
        "q6_K:8192x1280=366,q6_K:8192x1280@49-1024=334,q6_K=350,q6_K@1025-2048=0,q8_0:1024x5120@49-96=9411,"
        "q8_0=414,q6_K:8192x1280=999,q6_K:8192x1280@100-50=334,q6_K:8192=334,q4_K=326,q6_K:8192x1280@0-10=334,"
        "q6_K:8192x1280=334x,=326,q6_K,,q5_K:1x1=326",
        known, &skipped);
    int bad = 0;
    const size_t want_ok = 7, want_skip = 9;
    if (t.size() != want_ok || skipped.size() != want_skip) {
        std::printf("FAIL A5c parse: %zu entries (want %zu), %zu skipped (want %zu)\n", t.size(), want_ok, skipped.size(), want_skip);
        for (const auto& s : skipped) std::printf("  skipped %s\n", s.c_str());
        ++bad;
    }
    struct Want { int ty; long long N, K, M; int form; };   /* form -1: the shipped table */
    const Want ws[] = {
        { Q6_K, 8192, 1280, 1100, 366 },   /* the shape's plain entry (its range 49-1024 does not hold 1100) */
        { Q6_K, 8192, 1280, 500, 334 },    /* the shape's ranged entry first */
        { Q6_K, 8192, 1280, 1024, 334 }, { Q6_K, 8192, 1280, 1025, 366 },
        { Q6_K, 512, 5120, 1100, 0 },      /* another shape: the type's ranged entry (1025-2048) */
        { Q6_K, 512, 5120, 700, 350 },     /* ... outside it: the type's plain entry */
        { Q6_K, 512, 5120, 4096, 350 },
        { Q8_0, 1024, 5120, 64, 9411 }, { Q8_0, 1024, 5120, 97, 414 }, { Q8_0, 1536, 5120, 64, 414 },
        { Q5_K, 1, 1, 64, 326 }, { Q5_K, 1280, 5120, 1100, -1 },   /* q5_K: only its 1x1 entry, the rest shipped */
    };
    for (const Want& w : ws) {
        const int i = r4d_wkpf::pick(t, w.ty, w.N, w.K, w.M);
        const int got = i < 0 ? -1 : t[(size_t)i].form;
        ++g_cases;
        if (got != w.form) {
            std::printf("FAIL A5c pick %s %lldx%lld M=%lld: form %d, want %d\n", r4d_wkpf::type_name(w.ty), w.N, w.K, w.M, got, w.form);
            ++bad;
        }
    }
    if (!r4d_wkpf::parse(nullptr, known, nullptr).empty() || !r4d_wkpf::parse("", known, nullptr).empty()) {
        std::printf("FAIL A5c: an unset / empty table has entries\n");
        ++bad;
    }
    ++g_cases;
    g_fail += bad;
    std::printf("A5c WKPF table: %s (%d failures)\n", bad ? "FAIL" : "ok", bad);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && !std::strcmp(argv[1], "quick");
    a11_check();
    a5c_check();
    const std::vector<int> Ks = quick ? std::vector<int>{ 768 } : std::vector<int>{ 256, 768, 1280 };
    const std::vector<int> Ms = quick ? std::vector<int>{ 49, 111 } : std::vector<int>{ 49, 64, 97, 111 };
    int fbuf[64];
    const int nf = r4d_gg_pf_forms(fbuf, 64);
    std::vector<int> forms;
    for (int i = 0; i < nf && i < 64; ++i)
        if (fbuf[i] < 1000) forms.push_back(fbuf[i]);   /* the ablations differ by design: card timing only */
    std::printf("lever GPF emulator check: %zu forms vs gg_wm_kernel\n", forms.size());
    const int N = 300;
    for (const Ty& t : kTypes) {
        for (int K : Ks) {
            if (K % t.qk) continue;
            const std::vector<uint8_t> w = make_w(t, N, K);
            const long long w_ld = (long long)K / t.qk * t.bb;
            for (int M : Ms) {
                std::vector<uint16_t> x((size_t)M * K);
                for (int m = 0; m < M; ++m) { const int r8 = (int)(rnd() % 8); fill_row(x.data() + (size_t)m * K, K, r8 == 0 ? 1 : r8 == 1 ? 2 : 0); }
                for (int f32 = 0; f32 < 2; ++f32) {
                    if (f32 && t.ty != Q6_K) continue;
                    const size_t ob = f32 ? 4 : 2;
                    std::vector<uint8_t> ref((size_t)M * N * ob, 0xA5), got((size_t)M * N * ob);
                    R4dGgPfCall c{ t.ty, f32 != 0, x.data(), (long long)K, w.data(), w_ld, ref.data(), (long long)N, M, N, K };
                    if (r4d_gg_pf_emu_stock(c) != 0) { std::printf("FAIL stock launch %s K=%d M=%d\n", t.name, K, M); ++g_fail; continue; }
                    for (size_t e = 0; e < ref.size(); e += ob) {
                        float v;
                        if (f32) std::memcpy(&v, &ref[e], 4);
                        else { const uint32_t u = (uint32_t)(ref[e] | (ref[e + 1] << 8)) << 16; std::memcpy(&v, &u, 4); }
                        ++(std::isnan(v) ? g_nan : std::isinf(v) ? g_inf : g_fin);
                    }
                    for (int code : forms) {
                        std::fill(got.begin(), got.end(), 0xC3);
                        c.y = got.data();
                        r4d_gg_pf_pin(code);
                        const int rc = r4d_gg_pf_gemm(nullptr, c);
                        r4d_gg_pf_pin(0);
                        ++g_cases;
                        if (rc != 0) { std::printf("FAIL %s K=%d M=%d form %d: rc %d\n", t.name, K, M, code, rc); ++g_fail; continue; }
                        if (got != ref) {
                            size_t bad = 0, first = 0;
                            for (size_t e = 0; e < got.size(); e += ob)
                                if (std::memcmp(&got[e], &ref[e], ob)) { if (!bad) first = e / ob; ++bad; }
                            std::printf("FAIL %s%s K=%d M=%d form %d (%s): %zu of %zu outputs differ, first m=%zu n=%zu\n",
                                        t.name, f32 ? " f32" : "", K, M, code, r4d_gg_pf_last(), bad, got.size() / ob,
                                        first / N, first % N);
                            ++g_fail;
                        }
                    }
                }
            }
            std::printf("%s K=%d: done (%d cases, %d failures so far)\n", t.name, K, g_cases, g_fail);
            std::fflush(stdout);
        }
    }
    std::printf("INFO stock reference outputs: %lld finite, %lld inf, %lld NaN\n", g_fin, g_inf, g_nan);
    /* ---- lever GPF-b: gemm_nt_f32's tiled form vs the stock launcher */
    {
        const int nfb = r4d_f32pf_forms(fbuf, 64);
        struct F32Shape { int N, K; };
        const std::vector<F32Shape> fsh = quick ? std::vector<F32Shape>{ { 96, 5120 } }
                                                : std::vector<F32Shape>{ { 96, 5120 }, { 384, 5120 }, { 1024, 5120 } };
        const std::vector<int> fM = quick ? std::vector<int>{ 49, 97 } : std::vector<int>{ 49, 64, 97, 130 };
        int fcases = 0, ffails = 0;
        for (const F32Shape& sh : fsh) {
            const int N = sh.N, K = sh.K;
            for (int M : fM) {
                if (N >= 1024 && M > 64) continue;   /* emulator time */
                const int xp = K + 8, yp = N + 3;
                std::vector<uint16_t> x((size_t)M * xp);
                for (int m = 0; m < M; ++m) { const int r8 = (int)(rnd() % 8); fill_row(x.data() + (size_t)m * xp, K, r8 == 0 ? 1 : r8 == 1 ? 2 : 0); }
                for (int bf = 0; bf < 2; ++bf) {
                    /* weights: random bf16-representable values (zeros, subnormals, a few huge), as f32 or as bf16 */
                    std::vector<uint16_t> wb((size_t)N * K);
                    for (int c = 0; c < N; ++c) fill_row(wb.data() + (size_t)c * K, K, (c % 13) == 0 ? 2 : 0);
                    /* f32 storage: full-precision values (products inexact, so the fma's single rounding shows), with the
                     * bf16 rows' zeros / subnormals / huge values kept; bf16 storage: the bf16 values themselves */
                    std::vector<float> wf((size_t)N * K);
                    for (size_t e = 0; e < wb.size(); ++e) {
                        uint32_t u = (uint32_t)wb[e] << 16;
                        if ((u & 0x7f800000u) != 0 && (u & 0x7f800000u) != 0x7f800000u) u |= (uint32_t)(rnd() & 0xffffu);
                        std::memcpy(&wf[e], &u, 4);
                    }
                    RadTensor t[3]{};
                    t[0].data = x.data(); t[0].dtype = RAD_BF16; t[0].rank = 2; t[0].shape[0] = M; t[0].shape[1] = K; t[0].stride[0] = xp; t[0].stride[1] = 1;
                    t[1].data = bf ? (void*)wb.data() : (void*)wf.data(); t[1].dtype = bf ? RAD_BF16 : RAD_F32; t[1].rank = 2;
                    t[1].shape[0] = N; t[1].shape[1] = K; t[1].stride[0] = K; t[1].stride[1] = 1;
                    t[2].dtype = RAD_F32; t[2].rank = 2; t[2].shape[0] = M; t[2].shape[1] = N; t[2].stride[0] = yp; t[2].stride[1] = 1;
                    RadParam p[4]{};
                    p[0] = { "M", RAD_P_INT, M };
                    p[1] = { "N", RAD_P_INT, N };
                    p[2] = { "K", RAD_P_INT, K };
                    p[3].key = "dtype"; p[3].kind = RAD_P_STR; p[3].sval = "bf16";
                    RadArgs a{};
                    a.t = t; a.n_t = 3; a.p = p; a.n_p = 4;
                    std::vector<float> ref((size_t)M * yp, -7.25f), got((size_t)M * yp);
                    t[2].data = ref.data();
                    r4d_f32pf_pin(0);
                    if (r4d_rad_gemm_nt_f32(&a, nullptr) != RAD_OK) { std::printf("FAIL f32 stock rc N=%d M=%d\n", N, M); ++ffails; continue; }
                    for (int i = 0; i < nfb; ++i) {
                        std::fill(got.begin(), got.end(), -7.25f);
                        t[2].data = got.data();
                        r4d_f32pf_pin(fbuf[i]);
                        const int rc = r4d_rad_gemm_nt_f32(&a, nullptr);
                        r4d_f32pf_pin(0);
                        ++fcases;
                        if (rc != RAD_OK || std::memcmp(got.data(), ref.data(), got.size() * 4)) {
                            size_t bad = 0, first = 0;
                            for (size_t e = 0; e < got.size(); ++e)
                                if (std::memcmp(&got[e], &ref[e], 4)) { if (!bad) first = e; ++bad; }
                            std::printf("FAIL f32 %s N=%d K=%d M=%d form %d (%s): rc %d, %zu words differ, first m=%zu n=%zu\n", bf ? "bf16-w" : "f32-w",
                                        N, K, M, fbuf[i], r4d_f32pf_last(), rc, bad, first / yp, first % yp);
                            ++ffails;
                        }
                    }
                }
            }
            std::printf("f32 N=%d K=%d: done (%d cases, %d failures so far)\n", N, K, fcases, ffails);
            std::fflush(stdout);
        }
        g_cases += fcases;
        g_fail += ffails;
    }
    std::printf("%s: %d cases, %d failures\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
