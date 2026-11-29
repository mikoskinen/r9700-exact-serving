/* tests/r4d_emu: lever XSP (libr4d r4d_moe_mxf.hip; DRAFTER round 284, dev1129 XPF round 2) on the host SIMT emulator.
 * With R4D_MXF_XSP=S on a card bound with its pinned pools' range (r4d_mxf_xsp_bind), an MXF engine call of >= R4D_MXF_XSP_ROWS
 * tokens runs as launch A (R4D_MXF_XSP_XB copy blocks that stage the first S POOLED live experts in expert order into the
 * library's slots, + the served blocks minus the planned experts' items) and launch B (the planned items on the slot tables).
 * RULE A: every output byte (gate_up's fused h codes + scales, down's bf16 rows, and every Y byte either part leaves) must be the
 * served one-launch call's, with the slots poisoned before every XSP call; and the plan must be the host's restatement: the
 * first S candidates in expert order (rows > 0, the code entry inside a pooled range, codes + d plane fit a slot), each with its
 * first work item and item count; a planned slot must hold the expert's code records (+ its d plane at the next 256 B when that
 * plane is pooled); a call below the row gate, an unbound card or an XSP-off switch must issue the served launch only. Cases:
 * the decode form (TR <= 2 n_expert) and the prefill form, both parity classes (different widths), 0 / some / more pooled than
 * slots, a pooled expert with no rows, a pooled expert whose d plane is resident, an expert of > 64 rows (two items), a slot too
 * small for the gate_up part (its pooled units read in place, the down part staged), the row gate, determinism (XSP twice).
 * The unit is included whole so the test reads the bind's plan and ring (r4d_moe_mxf.hip's anonymous namespace). */
#include "r4d_moe_mxf.hip"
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

constexpr int kNe = 48, kTopK = 2, kD = 256, kW[2] = { 256, 128 }, kWmax = 256;
constexpr float kLimit = 10.0f;

size_t al(size_t v, size_t a) { return (v + a - 1) / a * a; }
uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }

/* one expert's part in the engine's stored form: code records (bundle-major as R4D_MXF_BMAJ's default) + the compact d plane */
struct Part { std::vector<uint8_t> codes, d; };
Part make_part(std::mt19937& rng, int N, int K) {
    Part p;
    std::vector<uint8_t> nat((size_t)N * K / 2), e8((size_t)N * K / 32);
    for (auto& b : nat) b = (uint8_t)(rng() & 0xffu);
    for (auto& b : e8) b = (uint8_t)(120 + rng() % 8);   /* span <= 7 (the compact plane's exact range) */
    p.codes.resize((size_t)N * K / 2);
    /* the d weight in the form R4D_MXF_D3 names (the relayout hook's): 2 the compact unit (3-bit plane + f32 channel scales), 1 the
     * same padded to the release's N K / 32 bytes, 0 the 8-bit plane with Wref in its low bits */
    const long long nq = (K / 64 + 9) / 10;
    const int d3 = mxf_d3_env();
    p.d.resize(d3 == 2 ? (size_t)N * (8 * nq + 4) : (size_t)N * K / 32);
    long long br = -1; int bs = 0;
    if (r4d_mxf_relayout_host(nat.data(), N, K, 0, mxf_bmaj_env(), p.codes.data(), &br, &bs) != RAD_OK ||
        r4d_mxf_relayout_host(e8.data(), N, K, d3 == 2 ? 4 : d3 == 1 ? 3 : 1, 0, p.d.data(), &br, &bs) != RAD_OK) {
        std::printf("FAIL relayout (row %lld span %d)\n", br, bs);
        std::exit(2);
    }
    return p;
}

struct World {
    std::vector<Part> part[2];   /* [gate_up | down][expert] */
    uint8_t* vram = nullptr;     /* resident units */
    uint8_t* pool = nullptr;     /* the "pinned host pool": the range XSP is bound with */
    size_t vram_bytes = 0, pool_bytes = 0, unit_max[2] = { 0, 0 };
};

World make_world(uint32_t seed) {
    World w;
    std::mt19937 rng(seed);
    for (int e = 0; e < kNe; ++e) {
        const int c = e & 1;
        w.part[0].push_back(make_part(rng, 2 * kW[c], kD));
        w.part[1].push_back(make_part(rng, kD, kW[c]));
    }
    for (int p = 0; p < 2; ++p)
        for (int e = 0; e < kNe; ++e) w.unit_max[p] = std::max(w.unit_max[p], al(w.part[p][e].codes.size(), 256) + w.part[p][e].d.size());
    w.vram_bytes = w.pool_bytes = (size_t)kNe * 2 * al(w.unit_max[0] + w.unit_max[1] + 8192, 4096);
    (void)hipMalloc((void**)&w.vram, w.vram_bytes);
    (void)hipMalloc((void**)&w.pool, w.pool_bytes);
    return w;
}

/* a call's placement: pooled[e] = codes (and d unless dres[e]) in the pool */
struct Place { std::vector<char> pooled, dres; };

struct Tables { void** t[2][4]; };   /* [part][codes even, codes odd, d even, d odd] */
Tables place(World& w, const Place& pl, std::vector<const void*> (&cptr)[2], std::vector<const void*> (&dptr)[2]) {
    Tables T;
    size_t vo = 0, po = 0;
    for (int p = 0; p < 2; ++p) {
        cptr[p].assign(kNe, nullptr); dptr[p].assign(kNe, nullptr);
        for (int e = 0; e < kNe; ++e) {
            const Part& u = w.part[p][e];
            const bool pc = pl.pooled[e] != 0, pd = pc && !pl.dres[e];
            uint8_t* cp = pc ? w.pool + po : w.vram + vo;
            (pc ? po : vo) += al(u.codes.size(), 4096);
            uint8_t* dp = pd ? w.pool + po : w.vram + vo;
            (pd ? po : vo) += al(u.d.size(), 4096);
            std::memcpy(cp, u.codes.data(), u.codes.size());
            std::memcpy(dp, u.d.data(), u.d.size());
            cptr[p][e] = cp; dptr[p][e] = dp;
        }
        for (int j = 0; j < 4; ++j) {
            (void)hipMalloc((void**)&T.t[p][j], (size_t)(kNe / 2) * 8);
            for (int i = 0; i < kNe / 2; ++i) T.t[p][j][i] = (void*)(j < 2 ? cptr[p][2 * i + j] : dptr[p][2 * i + (j - 2)]);
        }
    }
    if (vo > w.vram_bytes || po > w.pool_bytes) { std::printf("FAIL arena sizes\n"); std::exit(2); }
    return T;
}

/* routing: token t's topk experts (distinct), sorted by expert (counting sort, token order inside an expert) */
struct Route { int M = 0, TR = 0; std::vector<int> sorted, off; };
Route route(const std::vector<std::vector<int>>& pick) {
    Route r;
    r.M = (int)pick.size(); r.TR = r.M * kTopK;
    std::vector<std::vector<int>> by(kNe);
    for (int t = 0; t < r.M; ++t)
        for (int j = 0; j < kTopK; ++j) by[(size_t)pick[(size_t)t][(size_t)j]].push_back(t * kTopK + j);
    r.off.assign(kNe + 1, 0);
    for (int e = 0; e < kNe; ++e) { r.off[e + 1] = r.off[e] + (int)by[e].size(); for (int v : by[e]) r.sorted.push_back(v); }
    return r;
}

struct Out { std::vector<uint8_t> hq, hs, yg, yd; std::string kg, kd; };

struct Bufs {
    uint16_t* x; uint8_t* aq; float* as; int* items; int* sorted; int* off;
    uint8_t* hq; float* hs; uint16_t* yg; uint16_t* yd; int cap;
};
Bufs bufs(const Route& r, uint32_t seed) {
    Bufs b;
    std::mt19937 rng(seed);
    (void)hipMalloc((void**)&b.x, (size_t)r.M * kD * 2);
    std::uniform_real_distribution<float> U(-2.f, 2.f);
    for (size_t i = 0; i < (size_t)r.M * kD; ++i) b.x[i] = f2bf(U(rng));
    (void)hipMalloc((void**)&b.aq, (size_t)r.M * kD);
    (void)hipMalloc((void**)&b.as, (size_t)r.M * (kD / 128) * 4);
    b.cap = mxf_cap(kNe, r.TR);
    (void)hipMalloc((void**)&b.items, (size_t)(2 + 2 * b.cap) * 4);
    (void)hipMalloc((void**)&b.sorted, (size_t)r.TR * 4);
    (void)hipMalloc((void**)&b.off, (size_t)(kNe + 1) * 4);
    std::memcpy(b.sorted, r.sorted.data(), (size_t)r.TR * 4);
    std::memcpy(b.off, r.off.data(), (size_t)(kNe + 1) * 4);
    (void)hipMalloc((void**)&b.hq, (size_t)r.TR * kWmax);
    (void)hipMalloc((void**)&b.hs, (size_t)r.TR * (kWmax / 128) * 4);
    (void)hipMalloc((void**)&b.yg, (size_t)r.TR * 2 * kWmax * 2);
    (void)hipMalloc((void**)&b.yd, (size_t)r.TR * kD * 2);
    return b;
}

/* one MoE call (quant + items, gate_up with the fused SwiGLU + quant, down); `mid` runs between the parts (the gate_up's plan and
 * slots are read before the down call reuses the ring) */
template <class Mid>
Out run(const Route& r, Bufs& b, const Tables& T, Mid mid) {
    std::memset(b.hq, 0x5a, (size_t)r.TR * kWmax);
    std::memset(b.hs, 0x5a, (size_t)r.TR * (kWmax / 128) * 4);
    std::memset(b.yg, 0x5a, (size_t)r.TR * 2 * kWmax * 2);
    std::memset(b.yd, 0x5a, (size_t)r.TR * kD * 2);
    std::memset(b.items, 0, (size_t)(2 + 2 * b.cap) * 4);
    Out o;
    (void)r4d_mxf_eng_quant_items(b.x, b.aq, b.as, r.M, kD, b.off, kNe, kTopK, b.items, 0);
    (void)r4d_mxf_eng_gemm(b.aq, b.as, kD, kD / 128, (const void* const*)T.t[0][0], (const void* const*)T.t[0][1], (const void* const*)T.t[0][2],
                           (const void* const*)T.t[0][3], b.sorted, b.off, b.items, r.TR, kNe, kTopK, b.yg, 2 * kWmax, 2 * kW[0], 2 * kW[1], kD, kD, 1,
                           b.hq, b.hs, kWmax, kWmax / 128, kLimit, 0);
    o.kg = emu_last_kernel;
    mid();
    (void)r4d_mxf_eng_gemm(b.hq, b.hs, kWmax, kWmax / 128, (const void* const*)T.t[1][0], (const void* const*)T.t[1][1], (const void* const*)T.t[1][2],
                           (const void* const*)T.t[1][3], b.sorted, b.off, b.items, r.TR, kNe, kTopK, b.yd, kD, kD, kD, kW[0], kW[1], 0,
                           nullptr, nullptr, 0, 0, kLimit, 0);
    o.kd = emu_last_kernel;
    o.hq.assign(b.hq, b.hq + (size_t)r.TR * kWmax);
    o.hs.assign((uint8_t*)b.hs, (uint8_t*)b.hs + (size_t)r.TR * (kWmax / 128) * 4);
    o.yg.assign((uint8_t*)b.yg, (uint8_t*)b.yg + (size_t)r.TR * 2 * kWmax * 2);
    o.yd.assign((uint8_t*)b.yd, (uint8_t*)b.yd + (size_t)r.TR * kD * 2);
    return o;
}

long long ndiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size()) return -1;
    long long n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}

/* the d bytes a slot takes for expert e's part p (the plane + channel scales the kernel reads; XspArgs::db): N (8 ceil(K / 640) + 4)
 * under R4D_MXF_D3 1 / 2, N K / 32 under 0 */
size_t dcopy(int p, int e) {
    const int c = e & 1;
    const long long N = p ? kD : 2 * kW[c], K = p ? kW[c] : kD;
    return (size_t)(mxf_d3_env() ? N * (8 * ((K / 64 + 9) / 10) + 4) : N * (K / 32));
}
/* the host's restatement of the plan of part p: the first S candidates in expert order */
struct Plan { int ns = 0; int e[kXspMaxS], i0[kXspMaxS], ni[kXspMaxS]; };
Plan host_plan(const World& w, const Route& r, const std::vector<int>& items, int p, const std::vector<const void*>& cptr,
               uint64_t lo, uint64_t hi, uint64_t sb, int S) {
    Plan P;
    for (int e = 0; e < kNe && P.ns < S; ++e) {
        const int cnt = r.off[e + 1] - r.off[e];
        const uint64_t a = (uint64_t)(uintptr_t)cptr[(size_t)e];
        const Part& u = w.part[p][e];
        if (cnt <= 0 || a < lo || a >= hi || al(u.codes.size(), 256) + dcopy(p, e) > sb) continue;
        int i0 = 0x7fffffff, ni = 0;
        for (int i = 0; i < items[0]; ++i)
            if (items[(size_t)(2 + 2 * i)] == e) { i0 = std::min(i0, i); ++ni; }
        P.e[P.ns] = e; P.i0[P.ns] = i0; P.ni[P.ns] = ni; ++P.ns;
    }
    return P;
}

/* the plan the library wrote for part p (its bind's plan words) and the slots' bytes against the planned experts' */
void check_plan(const std::string& nm, const World& w, const Route& r, const Bufs& b, int p, const std::vector<const void*> (&cptr)[2],
                const std::vector<const void*> (&dptr)[2], uint64_t lo, uint64_t hi, bool staged_expected) {
    const XspBind& B = g_xsp_bind[0];
    std::vector<int> items((size_t)(2 + 2 * b.cap));
    std::memcpy(items.data(), b.items, items.size() * 4);
    const Plan H = host_plan(w, r, items, p, cptr[p], lo, hi, B.sb, B.S);
    const int32_t* pl = B.plan + (size_t)p * 64;
    const std::string n2 = nm + (p ? " down" : " gate_up");
    if (!staged_expected) return;
    expect(pl[0] == H.ns, n2, "the plan's count is not the host's", pl[0] * 100 + H.ns);
    for (int s = 0; s < H.ns && s < pl[0]; ++s) {
        expect(pl[1 + s] == H.e[s], n2, "a planned expert is not the host's", s);
        expect(pl[1 + kXspMaxS + s] == H.i0[s], n2, "a planned expert's first item is not the host's", s);
        expect(pl[1 + 2 * kXspMaxS + s] == H.ni[s], n2, "a planned expert's item count is not the host's", s);
        const int e = H.e[s];
        const Part& u = w.part[p][e];
        const uint8_t* slot = B.ring + (size_t)s * B.sb;
        expect(std::memcmp(slot, u.codes.data(), u.codes.size()) == 0, n2, "a slot does not hold its expert's code records", e);
        const uint64_t da = (uint64_t)(uintptr_t)dptr[p][(size_t)e];
        if (da >= lo && da < hi)
            expect(std::memcmp(slot + al(u.codes.size(), 256), u.d.data(), dcopy(p, e)) == 0, n2, "a slot does not hold its expert's pooled d plane", e);
        /* the slot tables: the planned expert's entries name the slot (or its resident d plane), every other entry is null */
    }
    long long tbad = 0;
    void** st = B.stab + (size_t)p * 4 * kXspTab;
    for (int e = 0; e < kNe; ++e) {
        int s = -1;
        for (int k = 0; k < H.ns; ++k) s = H.e[k] == e ? k : s;
        const int c = e & 1;
        void* cw = st[c * kXspTab + (e >> 1)];
        void* cd = st[(2 + c) * kXspTab + (e >> 1)];
        if (s < 0) { tbad += cw != nullptr || cd != nullptr; continue; }
        const uint8_t* slot = B.ring + (size_t)s * B.sb;
        const uint64_t da = (uint64_t)(uintptr_t)dptr[p][(size_t)e];
        tbad += cw != (void*)slot;
        tbad += cd != ((da >= lo && da < hi) ? (void*)(slot + al(w.part[p][e].codes.size(), 256)) : (void*)dptr[p][(size_t)e]);
    }
    expect(tbad == 0, n2, "the slot tables are not the plan's", tbad);
}

struct Case {
    const char* name;
    int M;                      /* tokens */
    std::vector<int> pooled;    /* experts placed in the pool */
    std::vector<int> dres;      /* of those, with the d plane resident */
    int skew;                   /* 1: every token's first choice is expert 4 (an expert of M rows: > 64 = two items) */
    bool small_slot;            /* bind with a slot too small for the gate_up part (its pooled units in place; the down part staged) */
};

void run_case(World& w, const Case& c, uint32_t seed) {
    /* routing: a token's experts drawn from the first 40 experts (so pooled experts >= 40 have no rows), distinct */
    std::mt19937 rng(seed);
    std::vector<std::vector<int>> pick((size_t)c.M);
    for (int t = 0; t < c.M; ++t) {
        std::vector<int>& v = pick[(size_t)t];
        if (c.skew) v.push_back(4);
        while ((int)v.size() < kTopK) {
            const int e = (int)(rng() % 40);
            if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
        }
    }
    const Route r = route(pick);
    Place pl;
    pl.pooled.assign(kNe, 0); pl.dres.assign(kNe, 0);
    for (int e : c.pooled) pl.pooled[(size_t)e] = 1;
    for (int e : c.dres) pl.dres[(size_t)e] = 1;
    std::vector<const void*> cptr[2], dptr[2];
    const Tables T = place(w, pl, cptr, dptr);
    Bufs b = bufs(r, seed * 7 + 1);
    const uint64_t lo = (uint64_t)(uintptr_t)w.pool, hi = lo + w.pool_bytes;
    /* the bind: slot = the largest unit (gate_up), or one too small for it but large enough for the down part */
    const uint64_t stride = c.small_slot ? al(w.unit_max[1], 4096) : al(w.unit_max[0], 4096);
    const int brc = r4d_mxf_xsp_bind(-1, &lo, &hi, &stride, 1);
    const int S = mxf_xsp_env();
    const bool gate = r.M >= mxf_xsp_rows_env() && S > 0;
    const std::string nm = std::string(c.name) + " (S " + std::to_string(S) + ", XB " + std::to_string(mxf_xsp_xb_env()) + ")";
    expect(S <= 0 || brc == RAD_OK, nm, "the bind refused", brc);
    (void)r4d_mxf_xsp_set(0);
    const Out o0 = run(r, b, T, [] {});
    expect(o0.kg.find("xsp") == std::string::npos && o0.kd.find("xsp") == std::string::npos, nm, "XSP off issued an XSP launch", 0);
    /* XSP on, the slots poisoned; then again (determinism) with another poison byte */
    Out o1, o2;
    for (int rep = 0; rep < 2; ++rep) {
        (void)r4d_mxf_xsp_set(1);
        (void)r4d_mxf_xsp_poison(rep ? 0x11 : 0xee, 0);
        Out& o = rep ? o2 : o1;
        o = run(r, b, T, [&] { check_plan(nm, w, r, b, 0, cptr, dptr, lo, hi, gate && rep == 0); });
        if (gate && rep == 0) check_plan(nm, w, r, b, 1, cptr, dptr, lo, hi, true);
        (void)r4d_mxf_xsp_set(0);
    }
    const bool xg = o1.kg.find("xspb") != std::string::npos, xd = o1.kd.find("xspb") != std::string::npos;
    expect(xg == gate && xd == gate, nm, gate ? "a call at the row gate did not take XSP's two launches" : "a call below the row gate took XSP",
           (xg ? 1 : 0) + (xd ? 2 : 0));
    const long long d1 = ndiff(o0.hq, o1.hq) + ndiff(o0.hs, o1.hs) + ndiff(o0.yg, o1.yg), d2 = ndiff(o0.yd, o1.yd);
    const long long d3 = ndiff(o1.hq, o2.hq) + ndiff(o1.hs, o2.hs) + ndiff(o1.yg, o2.yg) + ndiff(o1.yd, o2.yd);
    expect(d1 == 0, nm, "gate_up's bytes (h codes, h scales, Y) differ from the served call's", d1);
    expect(d2 == 0, nm, "down's rows differ from the served call's", d2);
    expect(d3 == 0, nm, "XSP twice differs", d3);
    int live_pooled = 0;
    for (int e : c.pooled) live_pooled += r.off[(size_t)e + 1] > r.off[(size_t)e];
    std::vector<int> items((size_t)(2 + 2 * b.cap));
    std::memcpy(items.data(), b.items, items.size() * 4);
    std::printf("%-62s TR %3d (%s form), items %2d, pooled %2zu (%2d live): planned gate_up %d / down %d; vs served %lld + %lld bytes, twice %lld\n",
                nm.c_str(), r.TR, r.TR <= 2 * kNe ? "decode" : "prefill", items[0], c.pooled.size(), live_pooled,
                gate ? g_xsp_bind[0].plan[0] : 0, gate ? g_xsp_bind[0].plan[64] : 0, d1, d2, d3);
}

}  // namespace

int main() {
    /* the served unit form of the AgentX start (s19's env): the compact d plane, no 4-KiB padding */
    if (!std::getenv("R4D_MXF_D3")) setenv("R4D_MXF_D3", "2", 1);
    if (!std::getenv("R4D_MXF_PAD4K")) setenv("R4D_MXF_PAD4K", "0", 1);
    World w = make_world(0x58535031u);
    std::vector<Case> cs = {
        { "40 tokens, nothing pooled", 40, {}, {}, 0, false },
        { "40 tokens, 3 pooled", 40, { 1, 6, 11 }, {}, 0, false },
        { "64 tokens, 5 pooled (one d resident, one rowless)", 64, { 2, 3, 9, 20, 44 }, { 9 }, 0, false },
        { "40 tokens, 12 pooled (more than the slots)", 40, { 0, 1, 2, 3, 5, 7, 8, 13, 17, 21, 30, 39 }, { 7 }, 0, false },
        { "32 tokens (below the row gate), 3 pooled", 32, { 1, 6, 11 }, {}, 0, false },
        { "72 tokens, expert 4 of 72 rows (two items) pooled + 3", 72, { 4, 5, 10, 33 }, {}, 1, false },
        { "40 tokens, 4 pooled, slot too small for gate_up", 40, { 2, 5, 8, 12 }, {}, 0, true },
        { "48 tokens, the decode form's edge (TR 96), 6 pooled", 48, { 0, 3, 6, 9, 12, 15 }, { 3 }, 0, false },
    };
    uint32_t seed = 101;
    for (const Case& c : cs) run_case(w, c, seed++);
    std::printf("lever XSP (MXF engine, staged pooled experts) vs the served call: %d checks, %d failure(s)\n", g_check, g_fail);
    return g_fail ? 1 : 0;
}
