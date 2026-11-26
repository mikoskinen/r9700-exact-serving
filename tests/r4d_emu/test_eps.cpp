/* tests/r4d_emu: qfn-on-ds lever EPS (Qwen loop round 98, QUEUE Q179's expert-parallel form) on the host SIMT emulator --
 * the scatter family's `swap` list (r4d_moe_sort.h swap_of / ep_swap): pairs of MODEL expert ids that trade places before
 * the rank's slice is taken, so under expert parallelism expert b is served at a's rank and local index and the reverse.
 *
 * The contract, three ways:
 *   (1) the small sort (moe_scatter / moe_scatter_inv's one-workgroup kernel) over ids with `swap` S = the same kernel with
 *       no list over S(ids), every output byte (sorted, offsets, counts, inverse) with guard tails, and = a host model of
 *       moe_scatter's contract over S(ids); Qwen's tp4 rank shape (512 experts, top 10, a 128-expert slice) at ranks 0 / 1 /
 *       3 with a protected local expert, pairs crossing into the slice, inside it and outside it;
 *   (2) router_topk_scatter (selection + sort, one launch) over logits L with `swap` S = the same op with no list over the
 *       logits with columns permuted by S (column x = L's column S(x)): sorted / offsets / counts / weights equal, and the
 *       written ids are S of the permuted run's (the router's numbering is kept: every slot still names its own expert);
 *   (3) router_gemm_topk_scatter_inv (the served decode router) the same, with the router weight's rows permuted by S.
 * NEGATIVE CONTROLS: a list crossing the slice moves sorted / counts against no list (the compare sees it); a list whose
 * pairs all lie outside the slice and do not cross it leaves every output as no list; an empty list = no list; refused
 * lists (a:a, an id twice, 17 pairs, a malformed pair, an id past 65535) are RAD_E_SHAPE at the op.
 *
 *   r4d_emu_eps */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "r4d_moe_sort.h"

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

extern "C" int r4d_rad_router_gemm_topk_scatter_inv(const RadArgs*, RadStream);
extern "C" int r4d_rad_router_gemm_topk_scatter_init(const RadParam*, int, int, int, void**);
extern "C" void r4d_rad_router_gemm_topk_scatter_fini(void*);
extern "C" int r4d_rad_router_topk_scatter(const RadArgs*, RadStream);

namespace {

int g_cases = 0, g_fail = 0;
std::string fmt(const char* f, ...) {
    char b[768];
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
uint16_t bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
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

constexpr int64_t TAIL = 16;
constexpr int32_t kPoison = 0x5a5a5a5a;

using Pairs = std::vector<std::pair<int, int>>;
std::string list_of(const Pairs& s) {
    std::string r;
    for (const auto& [a, b] : s) r += (r.empty() ? "" : ",") + std::to_string(a) + ":" + std::to_string(b);
    return r;
}
int32_t sw(int32_t id, const Pairs& s) {
    for (const auto& [a, b] : s) {
        if (id == a) return b;
        if (id == b) return a;
    }
    return id;
}
template <class V>
long long ndiff(const std::vector<V>& a, const std::vector<V>& b) {
    long long d = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) d += std::memcmp(&a[i], &b[i], sizeof(V)) != 0;
    return d + (long long)(a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
}

/* ---------------------------------------------------------------- (1) the small sort */
struct Sort {
    int rc = RAD_OK;
    std::vector<int32_t> so, of, cn, inv;
};
Sort small(const std::vector<int32_t>& ids, int nl, int base, const char* protect, const char* swap, bool with_inv) {
    const int T = (int)ids.size();
    Sort s;
    s.so.assign((size_t)(T + TAIL), kPoison);
    s.of.assign((size_t)(nl + 1 + TAIL), kPoison);
    s.cn.assign((size_t)(nl + TAIL), kPoison);
    s.inv.assign((size_t)(T + TAIL), kPoison);
    std::vector<RadParam> p;
    if (protect) p.push_back(pstr("protect", protect));
    if (swap) p.push_back(pstr("swap", swap));
    RadArgs pa{};
    pa.p = p.data();
    pa.n_p = (int)p.size();
    r4d_moesort::Protect prot;
    s.rc = r4d_moesort::protect_of(&pa, nl, &prot);
    if (s.rc != RAD_OK) return s;
    if (with_inv)
        R4D_EMIT(nullptr, (r4d_moesort::scatter_small_kernel<true>), dim3(1), dim3(256), 0, ids.data(), s.so.data(),
                 s.of.data(), s.cn.data(), (uint32_t)T, (uint32_t)nl, (int32_t)base, prot, s.inv.data());
    else
        R4D_EMIT(nullptr, (r4d_moesort::scatter_small_kernel<false>), dim3(1), dim3(256), 0, ids.data(), s.so.data(),
                 s.of.data(), s.cn.data(), (uint32_t)T, (uint32_t)nl, (int32_t)base, prot, (int32_t*)nullptr);
    return s;
}
/* moe_scatter's contract on the host: slot i to its expert's run in ascending i, protected last in list order, an
 * expert outside the slice dropped, rows past the live count -1 */
Sort model(const std::vector<int32_t>& ids, int nl, int base, const std::vector<int>& prot) {
    const int T = (int)ids.size();
    Sort s;
    s.so.assign((size_t)(T + TAIL), kPoison);
    s.of.assign((size_t)(nl + 1 + TAIL), kPoison);
    s.cn.assign((size_t)(nl + TAIL), kPoison);
    s.inv.assign((size_t)(T + TAIL), kPoison);
    std::vector<int32_t> place((size_t)T, -1);
    for (int e = 0; e < nl; ++e) s.cn[(size_t)e] = 0;
    for (int i = 0; i < T; ++i) {
        const int32_t e = ids[(size_t)i] - base;
        if (e < 0 || e >= nl) continue;
        int32_t below = 0, pl = -1;
        for (size_t j = 0; j < prot.size(); ++j) {
            if (prot[j] == e) pl = nl - (int32_t)prot.size() + (int32_t)j;
            below += prot[j] < e;
        }
        place[(size_t)i] = pl >= 0 ? pl : e - below;
        ++s.cn[(size_t)place[(size_t)i]];
    }
    s.of[0] = 0;
    for (int e = 0; e < nl; ++e) s.of[(size_t)e + 1] = s.of[(size_t)e] + s.cn[(size_t)e];
    for (int i = 0; i < T; ++i) s.so[(size_t)i] = -1;
    std::vector<int32_t> seen((size_t)nl, 0);
    for (int i = 0; i < T; ++i) {
        s.inv[(size_t)i] = -1;
        if (place[(size_t)i] < 0) continue;
        const int32_t at = s.of[(size_t)place[(size_t)i]] + seen[(size_t)place[(size_t)i]]++;
        s.so[(size_t)at] = i;
        s.inv[(size_t)i] = at;
    }
    return s;
}
std::string cmp(const Sort& a, const Sort& b, bool inv) {
    std::string r;
    if (a.rc != b.rc) r += fmt("rc %d vs %d; ", a.rc, b.rc);
    const long long d0 = ndiff(a.so, b.so), d1 = ndiff(a.of, b.of), d2 = ndiff(a.cn, b.cn), d3 = inv ? ndiff(a.inv, b.inv) : 0;
    if (d0) r += fmt("sorted %lld; ", d0);
    if (d1) r += fmt("offsets %lld; ", d1);
    if (d2) r += fmt("counts %lld; ", d2);
    if (d3) r += fmt("inverse %lld; ", d3);
    return r;
}

/* ---------------------------------------------------------------- (2) / (3) the routers */
struct ROut {
    int rc = RAD_OK;
    std::vector<uint16_t> lg, w;
    std::vector<int32_t> id, so, of, cn, inv;
};
struct RShape { int64_t ne, K, tk, nl, base; const char* protect; };

ROut topk_scatter(const RShape& s, int64_t M, const std::vector<uint16_t>& lg, const char* swap) {
    ROut o;
    const int64_t T = M * s.tk;
    o.w.assign((size_t)(T + TAIL), 0x5a5a);
    o.id.assign((size_t)(T + TAIL), kPoison);
    o.so.assign((size_t)(T + TAIL), kPoison);
    o.of.assign((size_t)(s.nl + 1 + TAIL), kPoison);
    o.cn.assign((size_t)(s.nl + TAIL), kPoison);
    std::vector<RadTensor> t = { tens(lg.data(), RAD_BF16, { M, s.ne }), tens(o.id.data(), RAD_I32, { M, s.tk }),
                                 tens(o.w.data(), RAD_BF16, { M, s.tk }), tens(o.so.data(), RAD_I32, { T }),
                                 tens(o.of.data(), RAD_I32, { s.nl + 1 }), tens(o.cn.data(), RAD_I32, { s.nl }) };
    std::vector<RadParam> p = { pint("M", M), pint("n_expert", s.ne), pint("n_local", s.nl), pint("top_k", s.tk),
                                pint("norm", 1), pstr("dtype", "bf16"), pint("expert_base", s.base) };
    if (s.protect) p.push_back(pstr("protect", s.protect));
    if (swap) p.push_back(pstr("swap", swap));
    RadArgs a{};
    a.t = t.data();
    a.n_t = (int)t.size();
    a.p = p.data();
    a.n_p = (int)p.size();
    a.world_size = 1;
    o.rc = r4d_rad_router_topk_scatter(&a, nullptr);
    return o;
}

ROut gemm_topk_scatter(const RShape& s, int64_t M, const std::vector<uint16_t>& x, const std::vector<uint16_t>& wr,
                       void* inst, const char* swap) {
    ROut o;
    const int64_t T = M * s.tk;
    o.lg.assign((size_t)(M * s.ne + TAIL), 0x5a5a);
    o.w.assign((size_t)(T + TAIL), 0x5a5a);
    o.id.assign((size_t)(T + TAIL), kPoison);
    o.so.assign((size_t)(T + TAIL), kPoison);
    o.of.assign((size_t)(s.nl + 1 + TAIL), kPoison);
    o.cn.assign((size_t)(s.nl + TAIL), kPoison);
    o.inv.assign((size_t)(T + TAIL), kPoison);
    std::vector<RadTensor> t = { tens(x.data(), RAD_BF16, { M, s.K }), tens(wr.data(), RAD_BF16, { s.ne, s.K }), RadTensor{},
                                 tens(o.lg.data(), RAD_BF16, { M, s.ne }), tens(o.id.data(), RAD_I32, { M, s.tk }),
                                 tens(o.w.data(), RAD_BF16, { M, s.tk }), tens(o.so.data(), RAD_I32, { T }),
                                 tens(o.of.data(), RAD_I32, { s.nl + 1 }), tens(o.cn.data(), RAD_I32, { s.nl }), RadTensor{},
                                 tens(o.inv.data(), RAD_I32, { T }) };
    std::vector<RadParam> p = { pint("M", M), pint("K", s.K), pint("n_expert", s.ne), pint("n_local", s.nl),
                                pint("top_k", s.tk), pint("norm", 1), pstr("dtype", "bf16"), pint("expert_base", s.base) };
    if (s.protect) p.push_back(pstr("protect", s.protect));
    if (swap) p.push_back(pstr("swap", swap));
    RadArgs a{};
    a.t = t.data();
    a.n_t = (int)t.size();
    a.p = p.data();
    a.n_p = (int)p.size();
    a.world_size = 1;
    a.instance = inst;
    o.rc = r4d_rad_router_gemm_topk_scatter_inv(&a, nullptr);
    return o;
}

/* A swapped run (A, router numbering kept) against the no-list run over S-permuted columns (B): every sort output and
 * the weights equal, A's ids = S(B's ids), and (with logits) A's column S(x) = B's column x. */
std::string cmp_r(const ROut& A, const ROut& B, const Pairs& S, int64_t M, int64_t ne, int64_t T) {
    std::string r;
    if (A.rc != RAD_OK || B.rc != RAD_OK) r += fmt("rc %d / %d; ", A.rc, B.rc);
    if (long long d = ndiff(A.so, B.so)) r += fmt("sorted %lld; ", d);
    if (long long d = ndiff(A.of, B.of)) r += fmt("offsets %lld; ", d);
    if (long long d = ndiff(A.cn, B.cn)) r += fmt("counts %lld; ", d);
    if (long long d = ndiff(A.w, B.w)) r += fmt("weights %lld; ", d);
    if (long long d = ndiff(A.inv, B.inv)) r += fmt("inverse %lld; ", d);
    long long di = 0;
    for (int64_t i = 0; i < T; ++i) di += A.id[(size_t)i] != sw(B.id[(size_t)i], S);
    for (int64_t i = T; i < T + TAIL; ++i) di += A.id[(size_t)i] != B.id[(size_t)i];
    if (di) r += fmt("ids (as S of the permuted run's) %lld; ", di);
    if (!A.lg.empty()) {
        long long dl = 0;
        for (int64_t m = 0; m < M; ++m)
            for (int64_t x = 0; x < ne; ++x) dl += A.lg[(size_t)(m * ne + sw((int32_t)x, S))] != B.lg[(size_t)(m * ne + x)];
        if (dl) r += fmt("logits (column-permuted) %lld; ", dl);
    }
    return r;
}

}  // namespace

int main() {
    std::printf("r4d_emu_eps: lever EPS (the scatter family's `swap`: model experts trading places before the slice)\n");

    /* the list's parse: accepted forms and refusals at the op's own reader */
    {
        auto rc_of = [](const char* swap) {
            RadParam p = pstr("swap", swap);
            RadArgs a{};
            a.p = &p;
            a.n_p = 1;
            r4d_moesort::Protect pr;
            const int rc = r4d_moesort::protect_of(&a, 128, &pr);
            return std::make_pair(rc, (int)pr.ns);
        };
        std::string sixteen, seventeen;
        for (int j = 0; j < 17; ++j) {
            std::string pr = std::to_string(2 * j) + ":" + std::to_string(2 * j + 1);
            if (j < 16) sixteen += (j ? "," : "") + pr;
            seventeen += (j ? "," : "") + pr;
        }
        const auto a = rc_of("3:200,17:400"), b = rc_of(""), c = rc_of(sixteen.c_str()), d = rc_of(seventeen.c_str()),
                   e = rc_of("3:3"), f = rc_of("1:2,2:5"), g = rc_of("1-2"), h = rc_of("70000:1"), i = rc_of("1:2,"),
                   j = rc_of("4:9,9:4");
        check(a.first == RAD_OK && a.second == 2 && b.first == RAD_OK && b.second == 0 && c.first == RAD_OK && c.second == 16,
              "swap list: '3:200,17:400' 2 pairs, '' none, 16 pairs taken",
              fmt("%d/%d %d/%d %d/%d", a.first, a.second, b.first, b.second, c.first, c.second));
        check(d.first == RAD_E_SHAPE && e.first == RAD_E_SHAPE && f.first == RAD_E_SHAPE && g.first == RAD_E_SHAPE &&
                  h.first == RAD_E_SHAPE && j.first == RAD_E_SHAPE && i.first == RAD_OK && i.second == 1,
              "swap list refused: 17 pairs, a:a, an id twice (2 / 4,9), 'a-b', an id past 65535; a trailing comma ends the list",
              fmt("%d %d %d %d %d %d %d/%d", d.first, e.first, f.first, g.first, h.first, j.first, i.first, i.second));
    }

    /* (1) the small sort at Qwen's tp4 rank shape */
    {
        const int NE = 512, NL = 128, K = 10;
        /* pairs: two crossing into rank 1's slice [128, 256) from rank 0 and rank 3, one inside it, one crossing between
         * ranks 2 and 3 (outside rank 1's slice), one touching the protected local expert's id (128 + 7) */
        const Pairs S = { { 3, 140 }, { 500, 200 }, { 130, 250 }, { 300, 420 }, { 135, 60 } };
        const std::string sl = list_of(S);
        for (const int base : { 0, 128, 384 })
            for (const int M : { 1, 4, 32, 102 }) {
                const int T = M * K;
                std::vector<int32_t> ids((size_t)T), sids((size_t)T);
                for (int i = 0; i < T; ++i) {
                    /* half the slots on the swapped ids, so every pair is exercised */
                    const int32_t v = (rnd() & 1) ? (int32_t)(rnd() % NE)
                                                   : (int32_t)(std::initializer_list<int>{ 3, 140, 500, 200, 130, 250, 300,
                                                                                         420, 135, 60 }.begin()[rnd() % 10]);
                    ids[(size_t)i] = v;
                    sids[(size_t)i] = sw(v, S);
                }
                for (const bool inv : { false, true }) {
                    const Sort A = small(ids, NL, base, "7", sl.c_str(), inv), B = small(sids, NL, base, "7", nullptr, inv),
                               C = small(ids, NL, base, "7", nullptr, inv);
                    const Sort Mo = model(sids, NL, base, { 7 });
                    const std::string ab = cmp(A, B, inv), am = cmp(A, Mo, inv), ac = cmp(A, C, inv);
                    check(A.rc == RAD_OK && ab.empty() && am.empty(),
                          fmt("small sort base %d M %d%s: swap S over ids = no list over S(ids) = the host model, every "
                              "output with guard tails", base, M, inv ? " (inverse)" : ""),
                          fmt("rc %d; vs S(ids): %s vs model: %s", A.rc, ab.c_str(), am.c_str()));
                    if (M == 32)   /* NEGATIVE CONTROL: every base here holds a crossing pair's expert */
                        check(!ac.empty(), fmt("negative control base %d M 32%s: the list moves the sort against no list", base,
                                               inv ? " (inverse)" : ""), "no difference seen");
                }
            }
        /* NEGATIVE CONTROL: pairs outside rank 1's slice that do not cross it -> no list; and an empty list -> no list */
        {
            const Pairs O = { { 3, 60 }, { 300, 420 }, { 500, 11 } };
            const std::string ol = list_of(O);
            std::vector<int32_t> ids(320);
            for (auto& v : ids) v = (int32_t)(rnd() % NE);
            ids[5] = 3; ids[6] = 60; ids[7] = 300; ids[8] = 420;
            const Sort A = small(ids, NL, 128, "7", ol.c_str(), true), B = small(ids, NL, 128, "7", nullptr, true),
                       E = small(ids, NL, 128, "7", "", true);
            check(cmp(A, B, true).empty() && cmp(E, B, true).empty(),
                  "negative control: pairs outside the slice that do not cross it, and an empty list, leave the sort as no list",
                  cmp(A, B, true) + " / " + cmp(E, B, true));
        }
    }

    /* (2) router_topk_scatter and (3) router_gemm_topk_scatter_inv at Qwen's tp4 rank shape */
    const RShape shapes[] = { { 512, 128, 10, 128, 128, "7" }, { 512, 128, 10, 128, 0, nullptr } };
    const Pairs S = { { 3, 140 }, { 500, 200 }, { 130, 250 }, { 300, 420 }, { 135, 60 }, { 7, 255 } };
    const std::string sl = list_of(S);
    void* inst = nullptr;
    const int irc = r4d_rad_router_gemm_topk_scatter_init(nullptr, 0, 0, 1, &inst);
    check(irc == RAD_OK && inst, "router_gemm_topk_scatter: init takes an instance");
    for (const RShape& s : shapes) {
        std::printf("rank shape: 512 experts, top 10, slice 128 at base %lld%s\n", (long long)s.base,
                    s.protect ? ", protect 7" : "");
        for (const int64_t M : { 1, 4, 33, 100 }) {
            const int64_t T = M * s.tk;
            /* distinct logits a row (no ties: a tie's lower id would differ under a permutation, by design) */
            std::vector<uint16_t> lg((size_t)(M * s.ne)), plg((size_t)(M * s.ne));
            for (int64_t m = 0; m < M; ++m) {
                std::vector<int> perm((size_t)s.ne);
                std::iota(perm.begin(), perm.end(), 0);
                for (int64_t x = s.ne - 1; x > 0; --x) std::swap(perm[(size_t)x], perm[(size_t)(rnd() % (uint64_t)(x + 1))]);
                for (int64_t x = 0; x < s.ne; ++x) lg[(size_t)(m * s.ne + x)] = bf((float)(perm[(size_t)x] - 256) / 64.0f);
                /* half the rows put the swapped ids on top */
                if (m % 2) {   /* distinct values above every random one (those are k / 64 in [-4, 4)): no tie */
                    int j = 0;
                    for (const auto& [a, b] : S) {
                        lg[(size_t)(m * s.ne + a)] = bf(6.0f + 0.25f * (float)j);
                        lg[(size_t)(m * s.ne + b)] = bf(4.5f + 0.125f * (float)j);
                        ++j;
                    }
                }
                for (int64_t x = 0; x < s.ne; ++x) plg[(size_t)(m * s.ne + x)] = lg[(size_t)(m * s.ne + sw((int32_t)x, S))];
            }
            const ROut A = topk_scatter(s, M, lg, sl.c_str()), B = topk_scatter(s, M, plg, nullptr),
                       C = topk_scatter(s, M, lg, nullptr);
            const std::string d = cmp_r(A, B, S, M, s.ne, T);
            check(d.empty(), fmt("router_topk_scatter M %lld: swap S = no list over S-permuted logits (ids in the router's "
                                 "numbering)", (long long)M), d);
            if (M == 33)
                check(ndiff(A.so, C.so) + ndiff(A.cn, C.cn) > 0 && ndiff(A.id, C.id) == 0,
                      "negative control M 33: the list moves sorted / counts against no list; the ids are the router's",
                      fmt("sorted+counts differ %lld, ids differ %lld", ndiff(A.so, C.so) + ndiff(A.cn, C.cn), ndiff(A.id, C.id)));
            /* (3): the router weight's rows permuted by S (row x = row S(x)) */
            if (!inst) continue;
            /* exact, distinct logits a row (so no tie at the top-k edge): row m of x is one-hot at column m % K, and each
             * column of the router weight holds the 512 distinct values k / 64, k in [-256, 256), in a random order */
            std::vector<uint16_t> x((size_t)(M * s.K), 0), wr((size_t)(s.ne * s.K)), pwr((size_t)(s.ne * s.K));
            for (int64_t m = 0; m < M; ++m) x[(size_t)(m * s.K + m % s.K)] = bf(1.0f);
            for (int64_t k = 0; k < s.K; ++k) {
                std::vector<int> perm((size_t)s.ne);
                std::iota(perm.begin(), perm.end(), 0);
                for (int64_t q = s.ne - 1; q > 0; --q) std::swap(perm[(size_t)q], perm[(size_t)(rnd() % (uint64_t)(q + 1))]);
                for (int64_t r = 0; r < s.ne; ++r) wr[(size_t)(r * s.K + k)] = bf((float)(perm[(size_t)r] - 256) / 64.0f);
            }
            for (int64_t r = 0; r < s.ne; ++r)
                std::memcpy(&pwr[(size_t)(r * s.K)], &wr[(size_t)(sw((int32_t)r, S) * s.K)], (size_t)s.K * 2);
            const ROut G = gemm_topk_scatter(s, M, x, wr, inst, sl.c_str()), H = gemm_topk_scatter(s, M, x, pwr, inst, nullptr),
                       G2 = gemm_topk_scatter(s, M, x, wr, inst, sl.c_str());
            const std::string dg = cmp_r(G, H, S, M, s.ne, T);
            check(dg.empty() && ndiff(G.so, G2.so) + ndiff(G.id, G2.id) + ndiff(G.inv, G2.inv) == 0,
                  fmt("router_gemm_topk_scatter_inv M %lld: swap S = no list over S-permuted router rows; again = the first",
                      (long long)M), dg);
        }
    }
    if (inst) r4d_rad_router_gemm_topk_scatter_fini(inst);
    std::printf("r4d_emu_eps: %d check(s), %d failed\n", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
