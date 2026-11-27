/* r4d_ar_share_test.cpp -- lever ARS (tp8 loop D189, DECODE round 141): libr4d's all-reduce family under ONE shared
 * instance a four-rank world (libr4d/r4d_ar_share.h; R4D_AR_SHARE=N, start-time only), host arithmetic only.
 *
 * What a card start cannot show cheaply and this checks:
 *   Keys     unset / 0 / junk = every key as today; on: a four-rank P2P bf16 key of bound < N takes N, = N and > N stay,
 *            fp16 / host-mailbox / world 2, 3, 8 / f32 outside the gather stay; ar_gather_4rank's f32 key of 2 x bound
 *            <= N takes {bf16, N}, a larger one stays f32.
 *   Order    the served declares' collective keys (deepseek41 at --pp-cut 10,31, m7's form, from the host declares
 *            tp8/dev/r139/host dg-fsw-fol / dg-fsw-lead: every all_reduce / all_gather / *_rows / moe_gather_all_reduce
 *            op in declare order with its init's key) replayed on four ranks through one cache each: the same builds in
 *            the same order on every rank (the rendezvous is keyed on arrival order), with the share on and off.
 *   Bytes    the instances' device bytes (r4d_ar_inst_bytes = build()'s sizing) before / after on both nodes.
 *   View     an f32 gather on the shared bf16 instance (r4d_ar_gather_call_view + r4d_ar_gather_admit, as
 *            ar_gather_wide_setup runs them) admits exactly what its own f32 instance admits, with the same pitches,
 *            and hands the kernel the same 16-byte words, row words and pitch words (r4d_ar_gather_Nrank.hip converts by
 *            `dtype` only) for every served gather shape and every row count up to its bound; the slot (in words) is
 *            at least the f32 instance's. Controls that must differ: the call WITHOUT the view (the bf16 instance's
 *            element size for an f32 call) moves half the words; the view off a non-shared instance changes nothing.
 * The fused all-reduce + norm rows (ar_mhc_post_collapse_*, the hc writes) are not in the host declare (libref declares
 * the unfused pair); their key is {bf16, M x n} through ar_mn_acquire, which the Keys cases cover by value.
 */
#include "rad_test.h"

#include "r4d_ar_gather_admit.h"
#include "r4d_ar_share.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr long long kN = 4160LL * 5120;   /* the served all-reduce bound: max_tok 4160 x 5120 */
constexpr int kMaxb = 64;                  /* R4D_AR_WIDE_MAX_BLOCKS: the wide family's flag capacity */

struct Key {
    int dtype;          /* libr4d code: 0 bf16, 1 fp16, 2 f32 */
    long long numel;
    bool operator<(const Key& o) const { return std::tie(dtype, numel) < std::tie(o.dtype, o.numel); }
    bool operator==(const Key& o) const { return dtype == o.dtype && numel == o.numel; }
};

/* One declared collective: its init's key today and whether its init is ar_gather_4rank's. */
struct Op {
    const char* what;
    int dtype;
    long long bound;
    int gather;
    int count;
};

/* The follower's collectives at --pp-cut 10,31 (dg-fsw-fol: 44,329 graph lines, sorted md5 1ccef84b), each with the key
 * its libr4d init builds: all_reduce {dt, numel hi}; moe_gather_all_reduce {bf16, M hi x n} (ARGATHER_MAX 64 -> 64 rows);
 * all_gather {dt, numel}; *_rows {dt, bound or numel hi}, the f32 rows gather {bf16, 2 x bound}. In declare order of
 * first appearance (a layer repeats the same keys). */
const std::vector<Op> kFollower = {
    { "reduce_scatter_rows bf16 row 5120", 0, kN, 0, 2 },
    { "all_gather_rows bf16 row 5120", 0, kN, 0, 2 },
    { "all_reduce bf16 (40)", 0, kN, 0, 40 },
    { "moe_gather_all_reduce bf16 M<=64 n 5120 (20)", 0, 64LL * 5120, 0, 20 },
    { "all_gather f32 row 96 (20)", 2, 399360, 1, 20 },
    { "all_gather_rows bf16 row 20480 bound kN", 0, kN, 0, 1 },
    { "all_gather_rows bf16 row 1280 bound kN", 0, kN, 0, 1 },
    { "all_gather_rows bf16 row 512 bound kN", 0, kN, 0, 1 },
    { "all_gather_rows bf16 row 32 bound kN", 0, kN, 0, 1 },
    { "all_gather_rows f32 row 1024 bound kN/2 (-> bf16 kN)", 0, kN, 0, 1 },
    { "all_gather bf16 row 6400 (Engram E2)", 0, 307200, 1, 1 },
    { "all_gather f32 sel (indexer split)", 2, 540672, 1, 1 },
    { "all_gather f32 keep (candidate split)", 2, 4329600, 1, 1 },
    { "all_gather f32 row 2048 (sampler pairs)", 2, 393216, 1, 1 },
    { "all_gather f32 row 44 (logprobs)", 2, 8448, 1, 1 },
};
/* The leader's (dg-fsw-lead: 47,277 lines, af964c7c): the same trunk forms + the DSpark drafter's all-reduces (wire 1,
 * bound 819,200 and kN), its MoE gather, the walk's / sampler's gathers. */
const std::vector<Op> kLeader = {
    { "reduce_scatter_rows bf16 row 5120", 0, kN, 0, 2 },
    { "all_gather_rows bf16 row 5120", 0, kN, 0, 2 },
    { "all_reduce bf16 (41)", 0, kN, 0, 41 },
    { "moe_gather_all_reduce bf16 M<=64 n 5120 (23)", 0, 64LL * 5120, 0, 23 },
    { "all_gather f32 row 96 (20)", 2, 399360, 1, 20 },
    { "all_gather_rows bf16 row 20480 bound kN", 0, kN, 0, 1 },
    { "all_gather_rows bf16 row 1280 bound kN", 0, kN, 0, 1 },
    { "all_gather_rows bf16 row 512 bound kN", 0, kN, 0, 1 },
    { "all_gather_rows bf16 row 32 bound kN", 0, kN, 0, 1 },
    { "all_gather_rows f32 row 1024 bound kN/2 (-> bf16 kN)", 0, kN, 0, 1 },
    { "all_gather bf16 row 6400 (Engram E2)", 0, 307200, 1, 1 },
    { "all_gather f32 sel (indexer split)", 2, 540672, 1, 1 },
    { "all_reduce bf16 wire 1 (drafter, 5)", 0, 819200, 0, 5 },
    { "all_reduce bf16 wire 1 (drafter, 3)", 0, kN, 0, 3 },
    { "all_gather bf16 row 1280 (FCS part)", 0, 61440, 1, 1 },
    { "all_gather f32 row 32 (walk keys, 3)", 2, 5120, 1, 3 },
    { "all_gather f32 row 2048 (sampler pairs)", 2, 393216, 1, 1 },
    { "all_gather f32 row 44 (logprobs)", 2, 8448, 1, 1 },
    { "all_gather f32 row 4", 2, 128, 1, 1 },
    { "all_gather f32 row 64", 2, 10240, 1, 1 },
    /* the walk's step ops gather on r4d_rad_ar_init's f32 key of the walk's bound (today the all_gather's instance):
     * not the gather's init, so under the share they keep {f32, 5120} and build it themselves */
    { "dspark_walk_step(_w8) f32 walk bound (8 + 5)", 2, 5120, 0, 13 },
};

/* One rank's cache replay: the builds in order (as acquire() makes them). */
std::vector<Key> replay(const std::vector<Op>& ops, long long N) {
    std::vector<Key> built;
    std::map<Key, int> cache;
    for (const Op& o : ops)
        for (int i = 0; i < o.count; ++i) {
            int dt = o.dtype;
            long long n = o.bound;
            r4d_ar_share_map(N, 4, 0, o.gather, &dt, &n);
            const Key k{ dt, n };
            if (!cache.count(k)) built.push_back(k);
            ++cache[k];
        }
    return built;
}

double mib(const std::vector<Key>& ks) {
    long long b = 0;
    for (const Key& k : ks) b += r4d_ar_inst_bytes(4, k.dtype, k.numel, kMaxb);
    return (double)b / 1048576.0;
}

RadTensor mat(void* p, uint32_t dt, int64_t rows, int64_t cols, int64_t pitch) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = rows;
    t.shape[1] = cols;
    t.stride[0] = pitch;
    t.stride[1] = 1;
    return t;
}
RadTensor vec(void* p, uint32_t dt, int64_t n) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 1;
    t.shape[0] = n;
    t.stride[0] = 1;
    return t;
}

/* The kernel's word geometry, as ar_gather_wide_launch derives it from (n_elem, dtype, row, pitches). */
struct Words { long n16, row16, dp16, sp16; };
Words words(long n, int dtype, long long row, long long dp, long long sp, int ws) {
    const int es = dtype == 2 ? 4 : 2;
    Words w{};
    w.n16 = n * es / 16;
    w.row16 = row > 0 ? row * es / 16 : 0;
    w.dp16 = dp > 0 ? dp * es / 16 : ws * w.row16;
    w.sp16 = sp > 0 ? sp * es / 16 : w.row16;
    return w;
}

}  // namespace

TEST(keys_unset_zero_and_junk_change_nothing) {
    CHECK(r4d_ar_share_parse(nullptr) == 0);
    CHECK(r4d_ar_share_parse("") == 0);
    CHECK(r4d_ar_share_parse("0") == 0);
    CHECK(r4d_ar_share_parse("abc") == 0);
    CHECK(r4d_ar_share_parse("21299200x") == 0);
    CHECK(r4d_ar_share_parse("8") == 0);
    CHECK(r4d_ar_share_parse("21299200") == kN);
    for (int dt : { 0, 1, 2 })
        for (long long n : { 128LL, 327680LL, 4329600LL, kN, 4 * kN })
            for (int g : { 0, 1 }) {
                int d = dt;
                long long m = n;
                CHECK(r4d_ar_share_map(0, 4, 0, g, &d, &m) == 0);
                CHECK(d == dt && m == n);
            }
}

TEST(keys_on_move_only_the_four_rank_p2p_bf16_and_gather_f32) {
    struct C { int world, host, gather, dt; long long n; int want_dt; long long want_n; };
    const C cs[] = {
        { 4, 0, 0, 0, 327680, 0, kN },          /* the MoE gather's bf16 key: moves */
        { 4, 0, 0, 0, 819200, 0, kN },          /* the drafter's all-reduce: moves */
        { 4, 0, 1, 0, 61440, 0, kN },           /* a bf16 gather: moves */
        { 4, 0, 0, 0, kN, 0, kN },              /* the key itself */
        { 4, 0, 0, 0, kN + 16, 0, kN + 16 },    /* larger: its own, as today */
        { 4, 0, 0, 0, 4 * kN, 0, 4 * kN },
        { 4, 0, 0, 1, 327680, 1, 327680 },      /* fp16 stays */
        { 4, 0, 0, 2, 399360, 2, 399360 },      /* f32 outside the gather (the walk's init, any all_reduce) stays */
        { 4, 0, 1, 2, 399360, 0, kN },          /* the gather's f32: moves */
        { 4, 0, 1, 2, 4329600, 0, kN },         /* the keep gather: moves */
        { 4, 0, 1, 2, kN / 2, 0, kN },          /* exactly the slot */
        { 4, 0, 1, 2, kN / 2 + 4, 2, kN / 2 + 4 },  /* past the slot: stays f32 */
        { 4, 1, 0, 0, 327680, 0, 327680 },      /* host mailbox stays */
        { 4, 1, 1, 2, 399360, 2, 399360 },
        { 2, 0, 0, 0, 327680, 0, 327680 },      /* other widths stay */
        { 3, 0, 1, 2, 399360, 2, 399360 },
        { 8, 0, 0, 0, 327680, 0, 327680 },
    };
    for (const C& c : cs) {
        int d = c.dt;
        long long n = c.n;
        const int moved = r4d_ar_share_map(kN, c.world, c.host, c.gather, &d, &n);
        CHECK(d == c.want_dt);
        CHECK(n == c.want_n);
        CHECK(moved == (d != c.dt || n != c.n));
    }
}

TEST(served_declares_build_the_same_on_every_rank_and_free_the_small_instances) {
    for (int node = 0; node < 2; ++node) {
        const std::vector<Op>& ops = node ? kLeader : kFollower;
        const std::vector<Key> off = replay(ops, 0), on = replay(ops, kN);
        /* four ranks, one cache each, the same declare: the same builds in the same order */
        for (int r = 1; r < 4; ++r) {
            CHECK(replay(ops, 0) == off);
            CHECK(replay(ops, kN) == on);
        }
        CHECK(on.size() == (node ? 2u : 1u));   /* the leader keeps the walk's own f32 instance (0.2 MiB) */
        CHECK(on[0] == (Key{ 0, kN }));
        if (node) CHECK(on[1] == (Key{ 2, 5120 }));
        CHECK(off.size() > 1);
        CHECK(off[0] == (Key{ 0, kN }));   /* the shared instance is today's first build: nothing is sized up */
        const double a = mib(off), b = mib(on);
        std::printf("  %s: today %zu instances %.1f MiB a rank, R4D_AR_SHARE=%lld %zu instance(s) %.1f MiB (%.1f MiB freed a card)\n",
                    node ? "leader  " : "follower", off.size(), a, kN, on.size(), b, a - b);
        for (const Key& k : off)
            std::printf("      today: %s bound %lld = %.1f MiB\n", k.dtype == 2 ? "f32 " : "bf16", k.numel,
                        r4d_ar_inst_bytes(4, k.dtype, k.numel, kMaxb) / 1048576.0);
        CHECK(b < a);
        CHECK(b > 347.0 && b < 349.0);   /* 8 x 42,598,400 B + the packed copy + flags / seq (+ the walk's 0.2 MiB) */
    }
}

TEST(an_f32_gather_on_the_shared_instance_moves_the_words_of_its_own) {
    struct G { const char* what; long long bound, row; };
    const G gs[] = {
        { "sel (indexer split)", 540672, 0 },
        { "keep (candidate split)", 4329600, 0 },
        { "row 96", 399360, 96 },
        { "sampler pairs row 2048", 393216, 2048 },
        { "logprobs row 44", 8448, 44 },
        { "walk keys row 32", 5120, 32 },
        { "row 4", 128, 4 },
        { "row 64", 10240, 64 },
    };
    const long shared_max = (long)kN;      /* the shared instance: bf16, esize 2, bound kN */
    const long shared_slot16 = (long)((kN * 2 + 15) / 16);
    long calls = 0, refused_same = 0, ctl_diff = 0, ctl_view_off_same = 0;
    std::vector<uint32_t> xb((size_t)(4329600 + 64)), yb((size_t)(4 * 4329600 + 256));
    for (const G& g : gs) {
        int d = 2;
        long long n = g.bound;
        CHECK(r4d_ar_share_map(kN, 4, 0, 1, &d, &n) == 1);
        CHECK(d == 0 && n == kN);
        const long own_slot16 = (long)((g.bound * 4 + 15) / 16);
        CHECK(shared_slot16 >= own_slot16);
        const long step = g.row > 0 ? g.row : 4;
        const long nstep = g.bound / step > 600 ? g.bound / step / 600 * step : step;   /* <= ~600 sizes a shape */
        for (long m = step; m <= g.bound; m += nstep) {
            for (int pitched = 0; pitched < (g.row > 0 ? 2 : 1); ++pitched) {
                RadTensor x, y;
                if (g.row > 0) {
                    const int64_t rows = m / g.row;
                    if (rows * (int64_t)g.row * 4 + 64 > (int64_t)xb.size() * 4) continue;
                    x = mat(xb.data(), RAD_F32, rows, g.row, g.row);
                    const int64_t yp = pitched ? 4 * g.row + 4 : 4 * g.row;   /* a wider output buffer, whole words */
                    if (rows * yp > (int64_t)yb.size()) continue;
                    y = mat(yb.data(), RAD_F32, rows, 4 * g.row, yp);
                } else {
                    x = vec(xb.data(), RAD_F32, m);
                    y = vec(yb.data(), RAD_F32, 4 * m);
                }
                ++calls;
                /* its own f32 instance (today) */
                long long dp0 = -1, sp0 = -1;
                const int rc0 = r4d_ar_gather_admit(&x, &y, 4, (long)g.bound, 4, g.row, &dp0, &sp0);
                /* the shared bf16 instance through the call view (ar_gather_wide_setup under R4D_AR_SHARE) */
                int ves = 0, vdt = 0;
                long vmax = 0;
                r4d_ar_gather_call_view(1, 2, 0, shared_max, 4, &ves, &vdt, &vmax);
                long long dp1 = -1, sp1 = -1;
                const int rc1 = r4d_ar_gather_admit(&x, &y, 4, vmax, ves, g.row, &dp1, &sp1);
                if (rc0 != rc1 || (rc0 == RAD_OK && (dp0 != dp1 || sp0 != sp1))) ++refused_same;
                if (rc0 == RAD_OK) {
                    const Words w0 = words((long)r4d_numel(&x), 2, g.row, dp0, sp0, 4);
                    const Words w1 = words((long)r4d_numel(&x), vdt, g.row, dp1, sp1, 4);
                    if (w0.n16 != w1.n16 || w0.row16 != w1.row16 || w0.dp16 != w1.dp16 || w0.sp16 != w1.sp16) ++refused_same;
                    if (w1.n16 > shared_slot16) ++refused_same;
                    /* control: the call without the view (the instance's bf16 element size) moves other words */
                    const Words wc = words((long)r4d_numel(&x), 0, g.row, dp0, sp0, 4);
                    if (wc.n16 != w0.n16) ++ctl_diff;
                }
                /* control: the view off a non-shared (f32) instance, or with the share off, is the instance's own */
                int e2 = 0, d2 = 0;
                long m2 = 0;
                r4d_ar_gather_call_view(0, 2, 0, shared_max, 4, &e2, &d2, &m2);
                int e3 = 0, d3 = 0;
                long m3 = 0;
                r4d_ar_gather_call_view(1, 4, 2, (long)g.bound, 4, &e3, &d3, &m3);
                if (e2 == 2 && d2 == 0 && m2 == shared_max && e3 == 4 && d3 == 2 && m3 == (long)g.bound) ++ctl_view_off_same;
            }
        }
    }
    std::printf("  %ld gather calls over 8 served f32 shapes: %ld differ from their own instance's admission / words "
                "(want 0); controls: %ld calls without the view move other words (want all admitted), %ld view-off "
                "cases keep the instance's own view\n",
                calls, refused_same, ctl_diff, ctl_view_off_same);
    CHECK(calls > 1000);
    CHECK(refused_same == 0);
    CHECK(ctl_diff > 0);
    CHECK(ctl_view_off_same == calls);
}

TEST(a_bf16_gather_keeps_the_instance_view) {
    /* the Engram E2 / FCS-part gathers are bf16 calls: on the shared instance they keep esize 2 and the bound kN */
    int e = 0, d = 0;
    long m = 0;
    r4d_ar_gather_call_view(1, 2, 0, (long)kN, 2, &e, &d, &m);
    CHECK(e == 2 && d == 0 && m == (long)kN);
}

RAD_TEST_MAIN()
