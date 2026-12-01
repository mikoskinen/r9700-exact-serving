/* tests/r4d_emu: qwen-amd lever QCG-X (01.12.2026) -- the delta-net in-projection's own int8 quantiser (quant_act_i8g, libr4d
 * r4d_quant_act_fp8.hip quant_act_fp8_body<false, true>) run by the OWNER on its quarter of a piece writes, byte for byte, the codes and
 * scales the step's quantiser writes for those rows over the whole piece (row-local: a block a row, an amax a (row, 128)); the gathered
 * quarters then equal the whole launch's planes. Qwen's width (2,560) at 64 / 2,048 rows, quarters of 16 / 512, activation-like rows with
 * zero groups and outliers. CONTROL (must differ): the quarter quantised from rows one off (its first row skipped), and the whole launch
 * at group 64 instead of 128.   r4d_emu_qcgx */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "rad_abi.h"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" int r4d_rad_quant_act_i8g(const RadArgs*, RadStream);

namespace {
int g_cases = 0, g_fail = 0;
void check(bool ok, const std::string& what, const std::string& d = "") {
    ++g_cases; if (!ok) ++g_fail;
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), d.empty() ? "" : " -- ", d.c_str()); std::fflush(stdout);
}
uint16_t f2b(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
void mat(RadTensor& t, void* d, uint32_t dt, long long r, long long c, long long pitch) {
    std::memset(&t, 0, sizeof t); t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r; t.shape[1] = c; t.stride[0] = pitch; t.stride[1] = 1;
}
int quant(int M, int n, int group, const uint16_t* x, uint8_t* q, float* s) {
    RadTensor t[3];
    mat(t[0], (void*)x, RAD_BF16, M, n, n); mat(t[1], q, RAD_I8, M, n, n); mat(t[2], s, RAD_F32, M, n / group, n / group);
    RadParam p[4]{};
    p[0] = { "M", RAD_P_INT, M }; p[1] = { "n", RAD_P_INT, n }; p[2] = { "group", RAD_P_INT, group };
    p[3].key = "dtype"; p[3].kind = RAD_P_STR; p[3].sval = "bf16";
    RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 4;
    return r4d_rad_quant_act_i8g(&a, nullptr);
}
}  // namespace

int main() {
    std::mt19937 rng(0x5EED);
    std::normal_distribution<float> g(0, 1);
    const int n = 2560;
    for (int M : { 64, 2048 }) {
        std::vector<uint16_t> x((size_t)M * n);
        for (int r = 0; r < M; ++r) {
            const float sc = std::ldexp(1.0f, (int)(rng() % 9) - 4);
            for (int c = 0; c < n; ++c) {
                float v = g(rng) * sc;
                if (c / 128 == (r % 20)) v = 0.0f;          /* a zero group */
                if (c == (r * 37) % n) v *= 300.0f;          /* an outlier */
                x[(size_t)r * n + c] = f2b(v);
            }
        }
        std::vector<uint8_t> q((size_t)M * n, 0xAB); std::vector<float> s((size_t)M * (n / 128), -1.0f);
        check(quant(M, n, 128, x.data(), q.data(), s.data()) == 0, "the whole piece quantised (M " + std::to_string(M) + ")");
        const int Q = M / 4;
        for (int rk = 0; rk < 4; ++rk) {
            std::vector<uint8_t> qq((size_t)Q * n, 0xCD); std::vector<float> sq((size_t)Q * (n / 128), -2.0f);
            const int rc = quant(Q, n, 128, x.data() + (size_t)rk * Q * n, qq.data(), sq.data());
            const bool same = rc == 0 && std::memcmp(qq.data(), q.data() + (size_t)rk * Q * n, qq.size()) == 0 &&
                              std::memcmp(sq.data(), s.data() + (size_t)rk * Q * (n / 128), sq.size() * 4) == 0;
            check(same, "M " + std::to_string(M) + ", rank " + std::to_string(rk) + "'s quarter (" + std::to_string(Q) +
                        " rows) quantised alone == the whole launch's rows, codes and scales byte for byte");
        }
        /* controls */
        {
            std::vector<uint8_t> qq((size_t)Q * n); std::vector<float> sq((size_t)Q * (n / 128));
            (void)quant(Q, n, 128, x.data() + (size_t)Q * n + n, qq.data(), sq.data());   /* one row off */
            const bool same = std::memcmp(qq.data(), q.data() + (size_t)Q * n, qq.size()) == 0;
            check(!same, "CONTROL: the quarter quantised one row off differs (the comparison sees a wrong row)");
            std::vector<uint8_t> q64((size_t)M * n); std::vector<float> s64((size_t)M * (n / 64));
            (void)quant(M, n, 64, x.data(), q64.data(), s64.data());
            check(std::memcmp(q64.data(), q.data(), q.size()) != 0, "CONTROL: the whole launch at group 64 differs from group 128's codes");
        }
    }
    std::printf("%s: %d cases, %d failures\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
