/* tests/r4d_emu: VRAM audit track R (26.11.2026) -- rope_table_at_row (r4d_qk_norm_rope_gate.hip) against rope_table, on the
 * host SIMT emulator, bit for bit.
 *
 * For each case: positions (in range, duplicated, -1 / -7, exactly `limit`, past it, the last row before it, near 1,048,576),
 * rope_table into a [limit, rot] plane (every row a sentinel first) and rope_table_at_row into a [base + M, rot] plane (a
 * sentinel too) at an offset view of base rows... checked: row m of the at-row plane == row positions[m] of rope_table's,
 * every bit, where 0 <= positions[m] < limit; rows[m] == m there and -1 elsewhere, and such a row of the at-row plane keeps
 * its sentinel (nothing written). Geometries: DeepSeek-V4.1's two (rot 64: the window rope at theta 10000; the compressed rope
 * at its theta with YaRN), f32 and bf16 planes, i32 and i64 positions, the `head` ladder, a scale; M 1 .. 4160 (the step's
 * rows at --max-num-batched-tokens 4160) at limit 1,048,576 (the 1M plane: 256 MiB here). Refusals: a plane shorter than
 * M, limit < 1, odd rot. The rows operand absent: the plane alone, the same bits. */
#include "rad_abi.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" int r4d_rad_rope_table(const RadArgs*, RadStream);
extern "C" int r4d_rad_rope_table_at_row(const RadArgs*, RadStream);

namespace {

RadTensor tens(void* p, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t{};
    t.data = p;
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
RadParam pf64(const char* k, double v) { return { k, RAD_P_F64, 0, 0, nullptr, v }; }
RadParam pstr(const char* k, const char* v) { return { k, RAD_P_STR, 0, 0, v, 0.0 }; }
int launch(int (*fn)(const RadArgs*, RadStream), RadTensor* t, int nt, const std::vector<RadParam>& p) {
    RadArgs a{};
    a.t = t;
    a.n_t = nt;
    a.p = p.data();
    a.n_p = (int)p.size();
    return fn(&a, nullptr);
}
int g_fail = 0, g_check = 0;
void expect(bool ok, const std::string& name, const char* what, long long a = 0, long long b = 0) {
    ++g_check;
    if (ok) return;
    ++g_fail;
    std::printf("FAIL %s: %s (%lld, %lld)\n", name.c_str(), what, a, b);
}

struct Geo {
    const char* name;
    int64_t rot;
    double theta, scale;
    bool yarn, bf16, i64, head;
    double yf, ylo, yhi, ymag;
};

/* positions: in range, duplicates, negatives, limit itself, past it, limit - 1, a few near the top */
std::vector<int64_t> make_pos(std::mt19937& rng, int64_t M, int64_t limit) {
    std::uniform_int_distribution<int64_t> any(0, limit - 1);
    std::uniform_int_distribution<int> pct(0, 99);
    std::vector<int64_t> p((size_t)M);
    for (int64_t m = 0; m < M; ++m) {
        const int k = pct(rng);
        p[(size_t)m] = k < 4 ? -1 : k < 6 ? -7 : k < 8 ? limit : k < 10 ? limit + 3 : k < 12 ? limit - 1
                     : k < 16 && m > 0 ? p[(size_t)(m - 1)] : k < 30 ? std::max<int64_t>(0, limit - 1 - (int64_t)pct(rng))
                     : any(rng);
    }
    if (M >= 3) { p[0] = 0; p[1] = limit - 1; p[2] = -1; }
    return p;
}

void tab_case(const Geo& g, int64_t M, int64_t limit, uint32_t seed, bool with_rows = true) {
    const std::string name = std::string(g.name) + ", M " + std::to_string(M) + ", limit " + std::to_string(limit) +
                             (with_rows ? "" : ", no rows operand");
    std::mt19937 rng(seed);
    const std::vector<int64_t> p64 = make_pos(rng, M, limit);
    std::vector<int32_t> p32(p64.begin(), p64.end());
    void* pos = g.i64 ? (void*)p64.data() : (void*)p32.data();
    const uint32_t pdt = g.i64 ? RAD_I64 : RAD_I32;
    const size_t es = g.bf16 ? 2 : 4;
    const uint32_t cdt = g.bf16 ? RAD_BF16 : RAD_F32;
    std::vector<unsigned char> full((size_t)(limit * g.rot) * es, 0xA5);
    const int64_t base = 5;   /* the at-row plane is [base + M + 2, rot]; issued from row 0 (the step's rows) */
    std::vector<unsigned char> rows_plane((size_t)((base + M + 2) * g.rot) * es, 0x5A);
    std::vector<int32_t> rows((size_t)M + 2, 0x11111111);
    std::vector<RadParam> ps = { pint("M", M), pint("rot", g.rot), pf64("theta", g.theta), pf64("scale", g.scale),
                                 pstr("dtype", g.bf16 ? "bf16" : "f32") };
    if (g.yarn) {
        ps.push_back(pf64("yarn_factor", g.yf));
        ps.push_back(pf64("yarn_low", g.ylo));
        ps.push_back(pf64("yarn_high", g.yhi));
        ps.push_back(pf64("yarn_magnitude", g.ymag));
    }
    if (g.head) {
        ps.push_back(pint("head_dim", 2 * g.rot));
        ps.push_back(pstr("ladder", "head"));
    }
    {
        RadTensor t[2] = { tens(pos, pdt, { M }), tens(full.data(), cdt, { limit, g.rot }) };
        expect(launch(r4d_rad_rope_table, t, 2, ps) == RAD_OK, name, "rope_table");
    }
    std::vector<RadParam> pa = ps;
    pa.push_back(pint("limit", limit));
    {
        /* the plane's rows [0, M + 2 + base) -- written from row 0; the tail past M must stay untouched */
        RadTensor t[3] = { tens(pos, pdt, { M }), tens(rows_plane.data(), cdt, { base + M + 2, g.rot }),
                           with_rows ? tens(rows.data(), RAD_I32, { M }) : RadTensor{} };
        expect(launch(r4d_rad_rope_table_at_row, t, with_rows ? 3 : 2, pa) == RAD_OK, name, "rope_table_at_row");
    }
    const size_t rb = (size_t)g.rot * es;
    long long bad_rows = 0, bad_ix = 0, bad_skip = 0, in = 0;
    for (int64_t m = 0; m < M; ++m) {
        const int64_t pp = p64[(size_t)m];
        const bool v = pp >= 0 && pp < limit;
        in += v;
        if (with_rows && rows[(size_t)m] != (v ? (int32_t)m : -1)) ++bad_ix;
        const unsigned char* r = rows_plane.data() + (size_t)m * rb;
        if (v) {
            if (std::memcmp(r, full.data() + (size_t)pp * rb, rb) != 0) ++bad_rows;
        } else {
            for (size_t i = 0; i < rb; ++i) if (r[i] != 0x5A) { ++bad_skip; break; }
        }
    }
    long long tail = 0;
    for (size_t i = (size_t)M * rb; i < rows_plane.size(); ++i) tail += rows_plane[i] != 0x5A;
    if (with_rows) expect(rows[(size_t)M] == 0x11111111 && rows[(size_t)M + 1] == 0x11111111, name, "rows written past M");
    expect(bad_rows == 0, name, "a row's angles differ from rope_table's at its position", bad_rows, in);
    expect(bad_ix == 0, name, "rows operand wrong", bad_ix, M);
    expect(bad_skip == 0, name, "an off-plane position wrote its row", bad_skip, M - in);
    expect(tail == 0, name, "bytes past row M - 1 written", tail, 0);
    expect(in > 0 && in < M + (M < 3), name, "the case has no in-range / off-plane rows", in, M);
    std::printf("tab  %-78s rows %lld in range, %lld off the plane: %lld row(s) differ, %lld rows-operand error(s)\n",
                name.c_str(), in, (long long)M - in, bad_rows, bad_ix);
}

}  // namespace

int main() {
    /* DeepSeek-V4.1's two ropes (deepseek41.cpp rope_a / rope_b_step / c_tab: rot 64, theta / comp_theta with YaRN) and others */
    const Geo win = { "window rope, f32, theta 10000", 64, 10000.0, 1.0, false, false, false, false, 0, 0, 0, 1 };
    const Geo comp = { "compressed rope, f32, theta 160000, YaRN 16 (32 .. 1)", 64, 160000.0, 1.0, true, false, false, false,
                       16.0, 1.0, 32.0, 1.0 };
    const Geo compm = { "compressed rope, YaRN magnitude 1.25, i64 positions", 64, 160000.0, 1.0, true, false, true, false,
                        16.0, 4.0, 24.0, 1.25 };
    const Geo bf = { "bf16 plane, theta 1e6, rot 128", 128, 1e6, 1.0, false, true, false, false, 0, 0, 0, 1 };
    const Geo hd = { "head ladder (head_dim 2 rot), scale 4", 32, 10000.0, 4.0, false, false, false, true, 0, 0, 0, 1 };
    uint32_t seed = 1;
    for (int64_t M : { 1, 2, 7, 48, 64, 300 }) {
        tab_case(win, M, 70000, seed++);
        tab_case(comp, M, 70000, seed++);
    }
    tab_case(compm, 130, 50000, seed++);
    tab_case(bf, 33, 9000, seed++);
    tab_case(hd, 17, 4096, seed++);
    tab_case(win, 40, 70000, seed++, false);
    /* the 1M plane, a full 4160-row step and a decode step */
    tab_case(win, 4160, 1048576, seed++);
    tab_case(comp, 4160, 1048576, seed++);
    tab_case(comp, 48, 1048576, seed++);
    /* refusals */
    {
        std::vector<int32_t> p(8, 1), rows(8);
        std::vector<float> pl(7 * 64);
        RadTensor t[3] = { tens(p.data(), RAD_I32, { 8 }), tens(pl.data(), RAD_F32, { 7, 64 }), tens(rows.data(), RAD_I32, { 8 }) };
        std::vector<RadParam> ps = { pint("M", 8), pint("rot", 64), pf64("theta", 1e4), pf64("scale", 1.0), pstr("dtype", "f32"),
                                     pint("limit", 100) };
        expect(launch(r4d_rad_rope_table_at_row, t, 3, ps) != RAD_OK, "refusal", "a plane of 7 rows for 8 taken");
        ps.back() = pint("limit", 0);
        RadTensor t2[3] = { tens(p.data(), RAD_I32, { 7 }), tens(pl.data(), RAD_F32, { 7, 64 }), tens(rows.data(), RAD_I32, { 7 }) };
        expect(launch(r4d_rad_rope_table_at_row, t2, 3, ps) != RAD_OK, "refusal", "limit 0 taken");
        ps.back() = pint("limit", 100);
        ps[1] = pint("rot", 63);
        expect(launch(r4d_rad_rope_table_at_row, t2, 3, ps) != RAD_OK, "refusal", "odd rot taken");
    }
    std::printf("track R rope_table_at_row: %d checks, %d failure(s)\n", g_check, g_fail);
    return g_fail ? 1 : 0;
}
