/* tests/r4d_emu: qwen-amd lever P2M (30.11.2026) -- the MXF2 chain's split-invariance for QWEN's served MXF form, exercised on the host
 * SIMT emulator (the DeepSeek layered track's test_mxflay idea, dev1130 layered, at Qwen's shapes). Lever P2M runs ONE routed-MoE
 * pass over two prefill pieces of a pipelined step (P2S's joint pass, MoeFP8::pair_routed_at's MXF form) instead of one pass a piece;
 * so every output row of the served chain -- moe_mxf_quant_items (FWHT-128 of the routed input + E4M3 + the 64-row work list), the
 * fused gate_up (w4nl codebook under E8M0 a 32, SwiGLU, the h rotation, E4M3 quant) and down (w4nl) -- over the JOINED tokens must
 * equal, byte for byte, that row of the chain over the PIECE that holds the token, alone: the routed input's codes and scales (per
 * token), the gate_up's h codes and (row, 128) scales and the down's bf16 rows, each (token, choice) found at its sorted position in
 * each call (expert-major, token order inside an expert). Qwen's form: dtype mxf2nl4 for both projections (route a'0), rot 1
 * (/fwht128), the 8-bit d plane (R4D_MXF_D3 unset, as served), 640-wide experts in both parity classes (gate_up N 1280, down K 640 =
 * five 128-groups), top 10, an ODD quantised count (EP4's 127: even table (n + 1) / 2, odd n / 2) and an even one, rows past the
 * quantised experts' offsets (a protected bf16 expert: the MXF ops leave them to moe_gemm). The routed input is 256 wide (2,560 served:
 * the K loop is per 64-K bundle, so the length does not enter a row's sequence; kept short for the emulator). Cases: even and uneven
 * splits (PSP's partial last piece), an expert whose rows span several 64-row items joined and fewer a piece (item edges move), the
 * decode form's edge (pieces at the decode form, the joined call at the prefill form), a larger call. CONTROLS that must fail: (a) the
 * joined call's rows read at the WRONG token (shifted by one); (b) the joined call with ONE expert's gate_up codes changed: exactly
 * that expert's rows must differ and every other row must still match. Build / run: amd-mxfp4/scripts/emu-p2m.sh. */
#include "r4d_moe_mxf.hip"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern const char* emu_last_kernel;

namespace {

int g_check = 0, g_fail = 0;
void expect(bool ok, const std::string& nm, const char* what, long long v) {
    ++g_check;
    if (!ok) {
        ++g_fail;
        if (g_fail <= 40) std::printf("FAIL %s: %s (%lld)\n", nm.c_str(), what, v);
    }
}

constexpr int kTopK = 10, kD = 256, kF = 640;   /* Qwen: top 10, expert width 640 (gate_up 1280 x D, down D x 640) */
constexpr int kForm = 1, kRot = 1;               /* mxf2nl4 + /fwht128 (route a'0) */

size_t al(size_t v, size_t a) { return (v + a - 1) / a * a; }
uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }

/* one expert's projection in the engine's stored w4nl form: code records (r4d_mxf_relayout_host d 0, bundle-major as served) + the
 * 8-bit d plane of the codebook form (r4d_mxf_relayout_dnl_host form 1) */
struct Part { std::vector<uint8_t> codes, d; };
Part make_part(std::mt19937& rng, int N, int K) {
    Part p;
    std::vector<uint8_t> nat((size_t)N * K / 2), e8((size_t)N * K / 32);
    for (auto& b : nat) b = (uint8_t)(rng() & 0xffu);          /* every nibble is a w4nl index */
    for (auto& b : e8) b = (uint8_t)(117 + rng() % 9);         /* span <= 8 <= w4nl's d range 10; Wref >= 4 */
    p.codes.resize((size_t)N * K / 2);
    p.d.resize((size_t)N * K / 32);
    long long br = -1; int bs = 0;
    if (r4d_mxf_relayout_host(nat.data(), N, K, 0, mxf_bmaj_env(), p.codes.data(), &br, &bs) != RAD_OK ||
        r4d_mxf_relayout_dnl_host(e8.data(), N, K, kForm, p.d.data(), &br, &bs) != RAD_OK) {
        std::printf("FAIL relayout (row %lld span %d)\n", br, bs);
        std::exit(2);
    }
    return p;
}

struct World {
    int ne = 0;                  /* quantised experts (the MXF ops' n_expert) */
    std::vector<Part> part[2];   /* [gate_up | down][expert] */
    std::vector<void*> dev[2][2];   /* [part][codes | d] device copies a expert */
};

World make_world(int ne, uint32_t seed) {
    World w;
    w.ne = ne;
    std::mt19937 rng(seed);
    for (int e = 0; e < ne; ++e) {
        w.part[0].push_back(make_part(rng, 2 * kF, kD));
        w.part[1].push_back(make_part(rng, kD, kF));
    }
    for (int p = 0; p < 2; ++p)
        for (int e = 0; e < ne; ++e) {
            void *c = nullptr, *d = nullptr;
            (void)hipMalloc(&c, al(w.part[p][e].codes.size(), 4096));
            (void)hipMalloc(&d, al(w.part[p][e].d.size(), 4096));
            std::memcpy(c, w.part[p][e].codes.data(), w.part[p][e].codes.size());
            std::memcpy(d, w.part[p][e].d.data(), w.part[p][e].d.size());
            w.dev[p][0].push_back(c);
            w.dev[p][1].push_back(d);
        }
    return w;
}

/* the parity tables of a call: [part][codes even, codes odd, d even, d odd]; place e at entry e >> 1 of table e & 1 -- even (ne + 1) / 2
 * entries, odd ne / 2 (the engine's RAD_WTAB runs since the EP4 fix). `alt` (control b): expert alt_e's gate_up codes replaced. */
struct Tables { void** t[2][4]; };
Tables tables(const World& w, int alt_e = -1, void* alt_codes = nullptr) {
    Tables T;
    for (int p = 0; p < 2; ++p)
        for (int j = 0; j < 4; ++j) {
            const int q = j & 1, n = q ? w.ne / 2 : (w.ne + 1) / 2;
            (void)hipMalloc((void**)&T.t[p][j], (size_t)n * 8);
            for (int i = 0; i < n; ++i) {
                const int e = 2 * i + q;
                T.t[p][j][i] = j < 2 ? (p == 0 && e == alt_e ? alt_codes : w.dev[p][0][(size_t)e]) : w.dev[p][1][(size_t)e];
            }
        }
    return T;
}

/* routing over ne_all = ne + n_prot experts (the protected ones last: the sort's trailing offsets, rows the MXF ops never touch);
 * sorted by expert (counting sort, token order inside an expert) */
struct Route { int M = 0, TR = 0, ne_all = 0; std::vector<int> sorted, off; };
Route route(const std::vector<std::vector<int>>& pick, int ne_all) {
    Route r;
    r.M = (int)pick.size(); r.TR = r.M * kTopK; r.ne_all = ne_all;
    std::vector<std::vector<int>> by((size_t)ne_all);
    for (int t = 0; t < r.M; ++t)
        for (int j = 0; j < kTopK; ++j) by[(size_t)pick[(size_t)t][(size_t)j]].push_back(t * kTopK + j);
    r.off.assign((size_t)ne_all + 1, 0);
    for (int e = 0; e < ne_all; ++e) { r.off[(size_t)e + 1] = r.off[(size_t)e] + (int)by[(size_t)e].size(); for (int v : by[(size_t)e]) r.sorted.push_back(v); }
    return r;
}

struct Out { std::vector<uint8_t> aq, as, hq, hs, yd; std::string kg, kd; int items = 0; };

struct Bufs {
    uint16_t* x; uint8_t* aq; float* as; int* items; int* sorted; int* off; uint8_t* hq; float* hs; uint16_t* yg; uint16_t* yd; int cap;
};
Bufs bufs(const Route& r, int ne) {
    Bufs b;
    (void)hipMalloc((void**)&b.x, (size_t)r.M * kD * 2);
    (void)hipMalloc((void**)&b.aq, (size_t)r.M * kD);
    (void)hipMalloc((void**)&b.as, (size_t)r.M * (kD / 128) * 4);
    b.cap = mxf_cap(ne, r.TR);
    (void)hipMalloc((void**)&b.items, (size_t)(2 + 2 * b.cap) * 4);
    (void)hipMalloc((void**)&b.sorted, (size_t)r.TR * 4);
    (void)hipMalloc((void**)&b.off, (size_t)(r.ne_all + 1) * 4);
    std::memcpy(b.sorted, r.sorted.data(), (size_t)r.TR * 4);
    std::memcpy(b.off, r.off.data(), (size_t)(r.ne_all + 1) * 4);
    (void)hipMalloc((void**)&b.hq, (size_t)r.TR * kF);
    (void)hipMalloc((void**)&b.hs, (size_t)r.TR * (kF / 128) * 4);
    (void)hipMalloc((void**)&b.yg, (size_t)r.TR * 2 * kF * 2);
    (void)hipMalloc((void**)&b.yd, (size_t)r.TR * kD * 2);
    return b;
}

/* one MoE call as the engine's three launches issue it (pass() / pair_routed_at's MXF form): quant + items, fused gate_up, down */
Out run(const Route& r, Bufs& b, const Tables& T, int ne) {
    std::memset(b.aq, 0x5a, (size_t)r.M * kD);
    std::memset(b.as, 0x5a, (size_t)r.M * (kD / 128) * 4);
    std::memset(b.hq, 0x5a, (size_t)r.TR * kF);
    std::memset(b.hs, 0x5a, (size_t)r.TR * (kF / 128) * 4);
    std::memset(b.yd, 0x5a, (size_t)r.TR * kD * 2);
    std::memset(b.items, 0, (size_t)(2 + 2 * b.cap) * 4);
    Out o;
    (void)r4d_mxf_eng_quant_items_rot(b.x, b.aq, b.as, r.M, kD, b.off, ne, kTopK, b.items, kRot, 0);
    (void)r4d_mxf_eng_gemm_nl(b.aq, b.as, kD, kD / 128, (const void* const*)T.t[0][0], (const void* const*)T.t[0][1], (const void* const*)T.t[0][2],
                              (const void* const*)T.t[0][3], b.sorted, b.off, b.items, r.TR, ne, kTopK, b.yg, 2 * kF, 2 * kF, 2 * kF, kD, kD, 1,
                              b.hq, b.hs, kF, kF / 128, HUGE_VALF, kForm, kRot, 0);
    o.kg = emu_last_kernel;
    (void)r4d_mxf_eng_gemm_nl(b.hq, b.hs, kF, kF / 128, (const void* const*)T.t[1][0], (const void* const*)T.t[1][1], (const void* const*)T.t[1][2],
                              (const void* const*)T.t[1][3], b.sorted, b.off, b.items, r.TR, ne, kTopK, b.yd, kD, kD, kD, kF, kF, 0,
                              nullptr, nullptr, 0, 0, HUGE_VALF, kForm, 0, 0);
    o.kd = emu_last_kernel;
    o.items = b.items[0];
    o.aq.assign(b.aq, b.aq + (size_t)r.M * kD);
    o.as.assign((uint8_t*)b.as, (uint8_t*)b.as + (size_t)r.M * (kD / 128) * 4);
    o.hq.assign(b.hq, b.hq + (size_t)r.TR * kF);
    o.hs.assign((uint8_t*)b.hs, (uint8_t*)b.hs + (size_t)r.TR * (kF / 128) * 4);
    o.yd.assign((uint8_t*)b.yd, (uint8_t*)b.yd + (size_t)r.TR * kD * 2);
    return o;
}

/* the sorted position of row id v (token t's choice j = t topK + j) in a route */
std::vector<int> pos_of(const Route& r) {
    std::vector<int> p((size_t)r.TR, -1);
    for (int i = 0; i < r.TR; ++i) p[(size_t)r.sorted[(size_t)i]] = i;
    return p;
}

struct PairCase {
    const char* name;
    int ne, n_prot;   /* quantised experts (odd = EP4's 127 form), protected (bf16) experts after them */
    int M, nA;        /* joined tokens, piece A's (piece B = M - nA) */
    int skew;         /* 1: every token's first choice is expert 4 (its run spans several 64-row items joined) */
};

/* control: 0 none, 1 shifted token, 2 expert 4's gate_up codes changed in the joined call */
void pair_case(const World& w, const PairCase& c, uint32_t seed, int control) {
    std::mt19937 rng(seed);
    const int ne_all = c.ne + c.n_prot;
    std::vector<std::vector<int>> pick((size_t)c.M);
    for (int t = 0; t < c.M; ++t) {
        std::vector<int>& v = pick[(size_t)t];
        if (c.skew) v.push_back(4);
        while ((int)v.size() < kTopK) {
            /* a protected expert a twentieth of the time, else a quantised one */
            const int e = c.n_prot && rng() % 20 == 0 ? c.ne + (int)(rng() % (unsigned)c.n_prot) : (int)(rng() % (unsigned)c.ne);
            if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
        }
    }
    const std::vector<std::vector<int>> pa(pick.begin(), pick.begin() + c.nA), pb(pick.begin() + c.nA, pick.end());
    const Route rj = route(pick, ne_all), ra = route(pa, ne_all), rb = route(pb, ne_all);
    void* alt = nullptr;
    if (control == 2) {   /* expert 4's gate_up codes, one byte of every 512-byte record flipped */
        std::vector<uint8_t> cc = w.part[0][4].codes;
        for (size_t i = 0; i < cc.size(); i += 512) cc[i] ^= 0x11u;
        (void)hipMalloc(&alt, al(cc.size(), 4096));
        std::memcpy(alt, cc.data(), cc.size());
    }
    const Tables T = tables(w), Tj = control == 2 ? tables(w, 4, alt) : T;
    /* the same token rows in each call: the joined call's x, the pieces' x its rows [0, nA) and [nA, M) */
    Bufs bj = bufs(rj, c.ne), ba = bufs(ra, c.ne), bb = bufs(rb, c.ne);
    {
        std::mt19937 rx(seed * 7 + 1);
        std::uniform_real_distribution<float> U(-2.f, 2.f);
        for (size_t i = 0; i < (size_t)c.M * kD; ++i) bj.x[i] = f2bf(U(rx) * ((i % kD) % 97 == 3 ? 8.f : 1.f));
    }
    std::memcpy(ba.x, bj.x, (size_t)c.nA * kD * 2);
    std::memcpy(bb.x, bj.x + (size_t)c.nA * kD, (size_t)(c.M - c.nA) * kD * 2);
    const Out oj = run(rj, bj, Tj, c.ne), oa = run(ra, ba, T, c.ne), ob = run(rb, bb, T, c.ne);
    const std::vector<int> pj = pos_of(rj), qa = pos_of(ra), qb = pos_of(rb);
    long long da = 0, dh = 0, ds = 0, dy = 0, rows = 0, prow = 0, dprot = 0, d4 = 0, n4 = 0, dother = 0;
    for (int t = 0; t < c.M; ++t) {
        const int tj = control == 1 ? (t + 1) % c.M : t;   /* control a: the joined row of the NEXT token */
        const bool inA = t < c.nA;
        const int tp = inA ? t : t - c.nA;
        const Out& op = inA ? oa : ob;
        /* the routed input's E4M3 codes and scales: per token */
        da += std::memcmp(&oj.aq[(size_t)tj * kD], &op.aq[(size_t)tp * kD], kD) ||
              std::memcmp(&oj.as[(size_t)tj * (kD / 128) * 4], &op.as[(size_t)tp * (kD / 128) * 4], (kD / 128) * 4);
        for (int j = 0; j < kTopK; ++j) {
            const int iJ = pj[(size_t)(tj * kTopK + j)];
            const int iP = inA ? qa[(size_t)(t * kTopK + j)] : qb[(size_t)((t - c.nA) * kTopK + j)];
            const int e = pick[(size_t)t][(size_t)j];
            const bool h_diff = std::memcmp(&oj.hq[(size_t)iJ * kF], &op.hq[(size_t)iP * kF], kF) != 0;
            const bool s_diff = std::memcmp(&oj.hs[(size_t)iJ * (kF / 128) * 4], &op.hs[(size_t)iP * (kF / 128) * 4], (kF / 128) * 4) != 0;
            const bool y_diff = std::memcmp(&oj.yd[(size_t)iJ * kD * 2], &op.yd[(size_t)iP * kD * 2], (size_t)kD * 2) != 0;
            if (e >= c.ne) { ++prow; dprot += h_diff || s_diff || y_diff; continue; }   /* a protected expert's row: left alone in both */
            dh += h_diff; ds += s_diff; dy += y_diff; ++rows;
            if (e == 4) { ++n4; d4 += y_diff; } else dother += h_diff || s_diff || y_diff;
        }
    }
    const std::string nm = std::string(c.name) + (control == 1 ? " [CONTROL a: shifted token]" : control == 2 ? " [CONTROL b: expert 4 changed]" : "");
    if (control == 0) {
        expect(da == 0, nm, "the routed input's codes / scales of a joined token differ from its piece's", da);
        expect(dh == 0, nm, "gate_up's h codes of a joined row differ from its piece's", dh);
        expect(ds == 0, nm, "gate_up's h scales of a joined row differ from its piece's", ds);
        expect(dy == 0, nm, "down's bf16 row of a joined row differs from its piece's", dy);
        expect(dprot == 0, nm, "a protected expert's row (past the MXF offsets) differs between the calls", dprot);
        expect(rows > 0 && rows + prow == (long long)c.M * kTopK, nm, "rows compared", rows);
    } else if (control == 1) {
        expect(da + dh + ds + dy > 0, nm, "the control (rows of another token) found no difference", 0);
    } else {
        expect(n4 > 0 && d4 == n4, nm, "control b: not every row of the changed expert differs", n4 - d4);
        expect(dother == 0, nm, "control b: a row of an unchanged expert differs", dother);
    }
    std::printf("%-78s ne %3d (+%d prot, tables %d + %d) M %3d = %3d + %3d (TR %4d %s; pieces %s / %s), items %3d vs %3d + %3d: rows %lld (+%lld prot), "
                "differ in %lld h %lld s %lld y %lld prot %lld | e4 rows %lld differ %lld, others differ %lld\n",
                nm.c_str(), c.ne, c.n_prot, (c.ne + 1) / 2, c.ne / 2, c.M, c.nA, c.M - c.nA, rj.TR, rj.TR <= 2 * c.ne ? "decode" : "prefill",
                ra.TR <= 2 * c.ne ? "decode" : "prefill", rb.TR <= 2 * c.ne ? "decode" : "prefill", oj.items, oa.items, ob.items, rows, prow,
                da, dh, ds, dy, dprot, n4, d4, dother);
    std::fflush(stdout);
}

}  // namespace

int main() {
    if (mxf_d3_env() != 0) { std::printf("FAIL: R4D_MXF_D3 set (the codebook forms take the 8-bit d plane only)\n"); return 2; }
    std::printf("qwen-amd lever P2M: MXF2 (mxf2nl4, rot 1, 8-bit d plane, R4D_MXF_BMAJ %d) joined pieces vs each piece alone; kernels "
                "gate_up / down per call named below\n", mxf_bmaj_env());
    const World w33 = make_world(33, 0x50324d33u), w32 = make_world(32, 0x50324d32u);
    const std::vector<std::pair<const World*, PairCase>> cs = {
        { &w33, { "256 = 128 + 128, odd count 33 + 1 protected", 33, 1, 256, 128, 0 } },
        { &w32, { "256 = 128 + 128, even count 32", 32, 0, 256, 128, 0 } },
        { &w33, { "200 = 128 + 72 (PSP's partial last piece), odd 33 + 1 protected", 33, 1, 200, 128, 0 } },
        { &w33, { "136 = 72 + 64 (uneven, odd item edges), odd 33", 33, 0, 136, 72, 0 } },
        { &w33, { "160 = 80 + 80, expert 4 in every token (3 items joined, 2 a piece), odd 33", 33, 0, 160, 80, 1 } },
        { &w33, { "12 = 6 + 6 (joined prefill form, pieces at the decode form's edge), odd 33", 33, 0, 12, 6, 0 } },
        { &w32, { "512 = 256 + 256, even 32 + 2 protected", 32, 2, 512, 256, 0 } },
    };
    uint32_t seed = 401;
    for (const auto& [wp, c] : cs) pair_case(*wp, c, seed++, 0);
    pair_case(w33, cs[0].second, 999, 1);
    pair_case(w33, cs[4].second, 998, 2);
    std::printf("lever P2M (qwen-amd): the Qwen MXF2 chain over joined pieces vs each piece alone: %d checks, %d failure(s)\n", g_check, g_fail);
    return g_fail ? 1 : 0;
}
