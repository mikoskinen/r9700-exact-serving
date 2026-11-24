/* tests/r4d_emu: IDEAS track lever CRW (24.11.2026; ~/gpu/ds41/tp8/ideas/STATE.md item 8, HYPERFLARE-IDEAS row 7 'chained launch
 * chosen per kernel in layer context') on the host SIMT emulator:
 *   1. the rule (libr4d/r4d_chain.h): r4d_chain_rows_ok(rows, family) and r4d_chain_gather_ok(rows) for the mask's families,
 *      bit 5 (the gather's twin) and bits 6-7 (the band's lower edge); mask 0 = today's 32-row rule for every family and no
 *      chained gather at any height;
 *   2. the MoE gather's chained twin (r4dchain_gather_wide, new with CRW) through the plugin entry r4d_rad_moe_gather_inv at
 *      Qwen's decode shape (n 2048, top 10, the shared arm with its sigmoid gate) at M 64 / 96 / 128: the twin's bytes = the
 *      plain kernel's (guard tail included), and which form ran (emu_last_kernel) follows the row's `chain` and the mask.
 * NEGATIVE CONTROLS: one changed expert-output element changes the compared bytes (the compare sees a difference); the band
 * edge at 97 rows keeps M 96 on the plain kernel; a row without `chain` never takes the twin under any mask.
 *
 *   r4d_emu_crw */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_chain.h"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" int r4d_rad_moe_gather_inv(const RadArgs*, RadStream);
extern const char* emu_last_kernel;

namespace {

int g_cases = 0, g_fail = 0;
std::string fmt(const char* f, ...) {
    char b[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(b, sizeof(b), f, ap);
    va_end(ap);
    return b;
}
void check(bool ok, const std::string& what, const std::string& why = "") {
    ++g_cases;
    if (!ok) ++g_fail;
    std::printf("  %s  %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), ok || why.empty() ? "" : ": ", ok ? "" : why.c_str());
}
uint64_t g_rs = 0x9E3779B97F4A7C15ull;
uint64_t rnd() { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17; return g_rs; }
double uni() { return (double)(rnd() >> 11) * (1.0 / 9007199254740992.0); }
uint16_t bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
RadTensor tens(const void* p, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t{};
    t.data = const_cast<void*>(p);
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.stride[i] = st;
        st *= shape[i];
    }
    return t;
}
RadParam pint(const char* k, long long v) { return { k, RAD_P_INT, v, 0, nullptr, 0.0 }; }
RadParam pstr(const char* k, const char* v) { return { k, RAD_P_STR, 0, 0, v, 0.0 }; }

constexpr int64_t N = 2048, TK = 10, TAIL = 16;

struct In {
    int64_t M = 0;
    std::vector<uint16_t> ye, ew, sh, sg;
    std::vector<int32_t> inv;
};
In make(int64_t M) {
    In d;
    d.M = M;
    const int64_t T = M * TK;
    d.ye.resize((size_t)(T * N));
    for (auto& v : d.ye) v = bf((float)((uni() * 2.0 - 1.0) * 1.5));
    d.ew.resize((size_t)T);
    for (auto& v : d.ew) v = bf((float)(uni() * 0.3));
    d.sh.resize((size_t)(M * N));
    for (auto& v : d.sh) v = bf((float)((uni() * 2.0 - 1.0) * 0.8));
    d.sg.resize((size_t)M);
    for (auto& v : d.sg) v = bf((float)((uni() * 2.0 - 1.0) * 3.0));
    /* the inverse slot table: a permutation of the T expert-output rows, a few slots unclaimed (-1) */
    d.inv.resize((size_t)T);
    for (int64_t i = 0; i < T; ++i) d.inv[(size_t)i] = (int32_t)i;
    for (int64_t i = T - 1; i > 0; --i) std::swap(d.inv[(size_t)i], d.inv[(size_t)(rnd() % (uint64_t)(i + 1))]);
    for (int64_t i = 0; i < T; i += 37) d.inv[(size_t)i] = -1;
    return d;
}
/* one launch; `chain` < 0 leaves the param out; returns the rc, the output (guard tail poisoned) and the kernel that ran */
int run(const In& d, int chain, std::vector<uint16_t>& y, std::string& kern) {
    y.assign((size_t)(d.M * N + TAIL), 0x5a5a);
    const int64_t T = d.M * TK;
    std::vector<RadTensor> t = { tens(d.ye.data(), RAD_BF16, { T, N }), tens(d.ew.data(), RAD_BF16, { d.M, TK }),
                                 tens(d.inv.data(), RAD_I32, { T }), tens(d.sh.data(), RAD_BF16, { d.M, N }),
                                 tens(d.sg.data(), RAD_BF16, { d.M, 1 }), tens(y.data(), RAD_BF16, { d.M, N }) };
    std::vector<RadParam> p = { pint("n", N), pint("top_k", TK), pstr("act", "sigmoid") };
    if (chain >= 0) p.push_back(pint("chain", chain));
    RadArgs a{};
    a.t = t.data();
    a.n_t = (int)t.size();
    a.p = p.data();
    a.n_p = (int)p.size();
    a.world_size = 1;
    emu_last_kernel = "";
    const int rc = r4d_rad_moe_gather_inv(&a, nullptr);
    kern = emu_last_kernel ? emu_last_kernel : "";
    return rc;
}
long long ndiff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    long long d = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) d += a[i] != b[i];
    return d + (long long)(a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
}
bool chained(const std::string& k) { return k.find("r4dchain_gather_wide") != std::string::npos; }
bool plain(const std::string& k) { return k.find("gather_wide_kernel") != std::string::npos; }

void rule() {
    std::printf("the rule (r4d_chain.h)\n");
    auto set = [](int m) { r4d_chain_rows_mask().store(m); };
    const int fams[] = { kChainFamAr, kChainFamMoe, kChainFamQkn, kChainFamHcWrite, kChainFamHcRead };
    set(0);
    bool today = true;
    for (int f : fams)
        for (long long r : { 1LL, 16LL, 32LL, 33LL, 64LL, 128LL, 160LL, 257LL })
            today = today && r4d_chain_rows_ok(r, f) == (r <= 32);
    for (long long r : { 1LL, 32LL, 33LL, 128LL }) today = today && !r4d_chain_gather_ok(r);
    check(today, "mask 0: every family chains at <= 32 rows only (today), the gather never");
    set(kChainFamHcWrite);
    check(r4d_chain_rows_ok(33, kChainFamHcWrite) && r4d_chain_rows_ok(128, kChainFamHcWrite) &&
              r4d_chain_rows_ok(160, kChainFamHcWrite) && r4d_chain_rows_ok(256, kChainFamHcWrite) &&
              !r4d_chain_rows_ok(257, kChainFamHcWrite) && !r4d_chain_rows_ok(33, kChainFamMoe) &&
              !r4d_chain_rows_ok(64, kChainFamAr) && r4d_chain_rows_ok(32, kChainFamMoe) && !r4d_chain_rows_ok(64, 0),
          "mask 8: hc write lifted to 33..256 rows, the other families and family 0 keep the 32-row rule");
    set(kChainFamHcWrite | (1 << 6));
    check(!r4d_chain_rows_ok(33, kChainFamHcWrite) && !r4d_chain_rows_ok(64, kChainFamHcWrite) &&
              r4d_chain_rows_ok(65, kChainFamHcWrite) && r4d_chain_rows_ok(128, kChainFamHcWrite) &&
              r4d_chain_rows_ok(32, kChainFamHcWrite),
          "mask 8 + band code 1: 33..64 rows plain, 65..256 chained, <= 32 as today");
    set(kChainFamMoe | kChainFamQkn | (3 << 6));
    check(!r4d_chain_rows_ok(127, kChainFamMoe) && r4d_chain_rows_ok(128, kChainFamMoe) && r4d_chain_rows_ok(160, kChainFamMoe) &&
              r4d_chain_rows_ok(128, kChainFamQkn) && !r4d_chain_rows_ok(128, kChainFamHcWrite),
          "mask 2|4 + band code 3: 128..256 rows only, only those families");
    set(kChainGather);
    check(r4d_chain_gather_ok(1) && r4d_chain_gather_ok(32) && r4d_chain_gather_ok(64) && r4d_chain_gather_ok(128) &&
              r4d_chain_gather_ok(256) && !r4d_chain_gather_ok(257) && !r4d_chain_rows_ok(64, kChainFamMoe),
          "mask 32: the gather's twin at <= 256 rows; no family lifted");
    set(kChainGather | (2 << 6));
    check(r4d_chain_gather_ok(32) && !r4d_chain_gather_ok(33) && !r4d_chain_gather_ok(96) && r4d_chain_gather_ok(97) &&
              r4d_chain_gather_ok(128) && r4d_chain_gather_ok(160),
          "mask 32 + band code 2: the gather's twin at <= 32 and 97..256 rows");
    set(0);
}

void gather() {
    std::printf("the MoE gather's chained twin (r4d_rad_moe_gather_inv, n %lld, top %lld, shared arm)\n", (long long)N, (long long)TK);
    for (int64_t M : { 64, 96, 128 }) {
        const In d = make(M);
        std::vector<uint16_t> y0, y1, y2, y3;
        std::string k0, k1, k2, k3;
        r4d_chain_rows_mask().store(0);
        const int r0 = run(d, -1, y0, k0);   /* today: no chain param */
        const int r1 = run(d, 1, y1, k1);    /* chain on, mask 0: today */
        r4d_chain_rows_mask().store(kChainGather);
        const int r2 = run(d, 1, y2, k2);    /* the twin */
        const int r3 = run(d, -1, y3, k3);   /* no chain param under the mask: plain */
        check(r0 == 0 && r1 == 0 && r2 == 0 && r3 == 0, fmt("M %lld: four launches rc 0", (long long)M),
              fmt("rc %d %d %d %d", r0, r1, r2, r3));
        check(plain(k0) && plain(k1) && chained(k2) && plain(k3),
              fmt("M %lld: forms: no chain -> plain, chain + mask 0 -> plain, chain + mask 32 -> twin, no chain + mask 32 -> plain",
                  (long long)M),
              k0 + " | " + k1 + " | " + k2 + " | " + k3);
        long long guard = 0;
        for (int64_t i = 0; i < TAIL; ++i) guard += y2[(size_t)(M * N + i)] != 0x5a5a;
        check(ndiff(y0, y1) == 0 && ndiff(y0, y2) == 0 && ndiff(y0, y3) == 0 && guard == 0,
              fmt("M %lld: the twin's bytes = the plain kernel's (%lld values + guard tail)", (long long)M, (long long)(M * N)),
              fmt("differ %lld / %lld / %lld, guard %lld", ndiff(y0, y1), ndiff(y0, y2), ndiff(y0, y3), guard));
        if (M == 96) {   /* NEGATIVE CONTROL: the band edge at 97 rows keeps M 96 plain */
            r4d_chain_rows_mask().store(kChainGather | (2 << 6));
            std::vector<uint16_t> y4;
            std::string k4;
            run(d, 1, y4, k4);
            check(plain(k4) && ndiff(y0, y4) == 0, "M 96, mask 32 + band code 2 (97..256): plain (negative control)", k4);
        }
        if (M == 128) {   /* NEGATIVE CONTROL: one expert-output element changed -> the compare sees it */
            In e = d;
            int32_t slot = -1;
            for (int64_t j = 0; j < TK && slot < 0; ++j) slot = e.inv[(size_t)j];
            e.ye[(size_t)slot * N + 5] = bf(37.0f);
            std::vector<uint16_t> y5;
            std::string k5;
            r4d_chain_rows_mask().store(kChainGather);
            run(e, 1, y5, k5);
            check(chained(k5) && ndiff(y0, y5) > 0, "M 128: one changed expert row element -> bytes differ (negative control)",
                  fmt("differ %lld", ndiff(y0, y5)));
        }
        r4d_chain_rows_mask().store(0);
    }
}

}  // namespace

int main() {
    rule();
    gather();
    std::printf("%d check(s), %d FAIL\n", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
