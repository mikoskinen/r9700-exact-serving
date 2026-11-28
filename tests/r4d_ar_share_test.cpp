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
 * The fused all-reduce + norm rows are not in the host declare (libref declares the unfused pair); the tables below add
 * them at the cards' bands (mx167-c31m's resolve_bands: ar_mhc_post_collapse_rmsnorm M <= 192, its _w1k form M <= 64 =
 * the MoE gather's key; the Engram E2 / FCS-part gathers at 64 rows under CP64).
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
    { "all_gather bf16 row 6400 (Engram E2, 64 rows under CP64: the cards' band)", 0, 409600, 1, 1 },
    { "ar_mhc_post_collapse_rmsnorm M<=192 n 5120 (21; the cards' fused form, not in the host declare)", 0, 192LL * 5120, 0, 21 },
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
    { "all_gather bf16 row 6400 (Engram E2, 64 rows under CP64: the cards' band)", 0, 409600, 1, 1 },
    { "ar_mhc_post_collapse_rmsnorm M<=192 n 5120 (19; the cards' fused form, not in the host declare)", 0, 192LL * 5120, 0, 19 },
    { "all_gather f32 sel (indexer split)", 2, 540672, 1, 1 },
    { "all_reduce bf16 wire 1 (drafter, 5)", 0, 819200, 0, 5 },
    { "all_reduce bf16 wire 1 (drafter, 3)", 0, kN, 0, 3 },
    { "all_gather bf16 row 1280 (FCS part, 64 rows under CP64)", 0, 81920, 1, 1 },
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

/* ---- lever ARS2 (tp8 loop D190): the shared instance at half a message a slot, the streams gather in pieces ---------- */
namespace {

constexpr int kG = 32;   /* TI8_GROUP: the rows kernels' 32-element groups */

/* The raw rows gather on four ranks as r4d_ar_sp_rows.hip's r4d_ar_ag_rows_kernel<T, 4, true> moves it, at the kernel's own
 * index math (sp_shard, r4d_ar_shard_piece, the block partition over the launch's sg groups, 4 x 16-byte words a group):
 * push my piece into every peer's slot [parity][me] from its start, then pull every peer's piece from my slot [parity][it].
 * Words are uint32 stand-ins (a 16-byte word = 4 of them). Returns false if any access leaves a slot. */
bool gather_model(std::vector<std::vector<uint32_t>>& buf, int n_rows, int rg, long slot_words16, int nb, int p_lo, int p_n,
                  int parity) {
    const int q = (n_rows + 3) / 4;
    const int sg = p_n > 0 ? p_n : q * rg;
    const int gpb = (sg + nb - 1) / nb;
    std::vector<std::vector<uint32_t>> slot(4 * 8, std::vector<uint32_t>((size_t)slot_words16 * 4, 0xDEADBEEFu));
    auto shard = [&](int r, long& g0, int& ng) {
        const int lo = r * q < n_rows ? r * q : n_rows, hi = lo + q < n_rows ? lo + q : n_rows;
        long g0s = (long)lo * rg; int ngs = (hi - lo) * rg;
        r4d_ar_shard_piece(g0s, ngs, p_n > 0 ? p_lo : 0, p_n, &g0, &ng);
    };
    for (int me = 0; me < 4; ++me)
        for (int b = 0; b < nb; ++b) {
            const int gA = b * gpb, gB = gA + gpb < sg ? gA + gpb : sg;
            long g0; int ng; shard(me, g0, ng);
            const int gM = gB < ng ? gB : ng;
            for (int k = 4 * gA; k < 4 * gM; ++k)
                for (int peer = 0; peer < 4; ++peer) {
                    if (peer == me) continue;
                    if ((long)k >= slot_words16) return false;
                    std::vector<uint32_t>& sl = slot[(size_t)peer * 8 + (size_t)parity * 4 + (size_t)me];
                    for (int w = 0; w < 4; ++w) sl[(size_t)k * 4 + w] = buf[(size_t)me][(size_t)((g0 * 4 + k) * 4 + w)];
                }
        }
    for (int me = 0; me < 4; ++me)
        for (int b = 0; b < nb; ++b) {
            const int gA = b * gpb, gB = gA + gpb < sg ? gA + gpb : sg;
            for (int owner = 0; owner < 4; ++owner) {
                if (owner == me) continue;
                long g0; int ng; shard(owner, g0, ng);
                const int gE = gB < ng ? gB : ng;
                const std::vector<uint32_t>& sl = slot[(size_t)me * 8 + (size_t)parity * 4 + (size_t)owner];
                for (int k = 4 * gA; k < 4 * gE; ++k) {
                    if ((long)k >= slot_words16) return false;
                    for (int w = 0; w < 4; ++w) buf[(size_t)me][(size_t)((g0 * 4 + k) * 4 + w)] = sl[(size_t)k * 4 + w];
                }
            }
        }
    return true;
}

std::vector<std::vector<uint32_t>> rank_bufs(int n_rows, int rg) {
    /* rank r holds its own shard's words (its id in the top byte) and junk elsewhere, as before a gather */
    const int q = (n_rows + 3) / 4;
    std::vector<std::vector<uint32_t>> b(4, std::vector<uint32_t>((size_t)n_rows * rg * 16, 0));
    for (int r = 0; r < 4; ++r)
        for (size_t i = 0; i < b[(size_t)r].size(); ++i) {
            const int rowi = (int)(i / ((size_t)rg * 16));
            b[(size_t)r][i] = (rowi / q == r) ? (uint32_t)(0x01000000u * (r + 1) + i) : (uint32_t)(0xA5000000u + 7919u * i + r);
        }
    return b;
}

}  // namespace

TEST(ars2_slot_switch_and_sizes) {
    CHECK(r4d_ar_share_slot_parse(nullptr) == 1);
    CHECK(r4d_ar_share_slot_parse("") == 1);
    CHECK(r4d_ar_share_slot_parse("1") == 1);
    CHECK(r4d_ar_share_slot_parse("22") == 1);
    CHECK(r4d_ar_share_slot_parse("2") == 2);
    CHECK(r4d_ar_slot_bytes(kN, 2, 1) == 42598400);
    CHECK(r4d_ar_slot_bytes(kN, 2, 2) == 21299200);
    /* what the half slot frees a card (8 slots + the packed copy's slot / 2 + slot / 16) */
    const double full = 8.0 * 42598400 + 42598400 / 2 + 42598400 / 16, half = 8.0 * 21299200 + 21299200 / 2 + 21299200 / 16;
    std::printf("  ARS2: the shared instance %.1f -> %.1f MiB a card (%.1f MiB freed, both nodes)\n", full / 1048576, half / 1048576,
                (full - half) / 1048576);
    CHECK(full - half > 170.0 * 1048576);
}

TEST(ars2_every_served_op_fits_the_half_slot_but_the_streams_gather_which_pieces) {
    const long slot = r4d_ar_slot_bytes(kN, 2, 2);
    int pieced = 0, cases = 0;
    for (int rows = 4; rows <= 4160; ++rows) {
        const long q = (rows + 3) / 4;
        /* the exact two-shot all-reduce of rows x 5120 bf16 (ar_setup: 2 x message / world) */
        CHECK(2L * rows * 5120 * 2 / 4 <= slot);
        /* the rows reduce-scatter / gathers at row 5120 / 1280 / 512 / 32, the f32 compressor gather (row 1024 f32 = 2048 words) */
        for (long row : { 5120L, 1280L, 512L, 32L, 2048L }) CHECK(q * row * 2 <= slot);
        /* the streams gather, row 20480 */
        const long sg = q * (20480 / kG), need = sg * kG * 2;
        long gp = 0;
        const int np = r4d_ar_rows_pieces(sg, slot, &gp);
        ++cases;
        CHECK(np >= 1);
        CHECK(gp * kG * 2 <= slot);
        CHECK((long)np * gp >= sg && (long)(np - 1) * gp < sg);
        if (need <= slot) CHECK(np == 1);
        else { CHECK(np == 2); ++pieced; }
    }
    std::printf("  ARS2: %d row counts 4..4160: the streams gather pieces into 2 at %d of them (rows > 2080), every other op fits\n",
                cases, pieced);
    CHECK(pieced == 4160 - 2080);
}

TEST(ars2_the_pieced_raw_gather_moves_the_whole_gathers_words) {
    int runs = 0, bad = 0, oob = 0, ctl = 0;
    for (int rows : { 4, 5, 7, 8, 13, 64, 100, 129, 257 })
        for (int rg : { 1, 4, 16, 640 }) {
            const int q = (rows + 3) / 4;
            const long sg = (long)q * rg;
            const long full16 = sg * 4;                          /* a full shard's 16-byte words */
            const long half16 = (sg + 1) / 2 * 4;              /* half the groups, rounded up: a slot holds >= 1 group */
            for (int nb : { 1, 3, 16, 64 }) {
                std::vector<std::vector<uint32_t>> a = rank_bufs(rows, rg), b = a, want = a;
                for (int r = 0; r < 4; ++r) want[(size_t)r] = a[(size_t)r];
                /* the reference: every rank's own shard copied into every rank's buffer */
                for (int r = 0; r < 4; ++r)
                    for (int o = 0; o < 4; ++o)
                        for (int i = o * q * rg * 16; i < std::min(rows, (o + 1) * q) * rg * 16; ++i)
                            want[(size_t)r][(size_t)i] = a[(size_t)o][(size_t)i];
                const bool okw = gather_model(a, rows, rg, full16, nb, 0, 0, runs & 1);
                long gp = 0;
                const int np = r4d_ar_rows_pieces(sg, half16 * 16, &gp);
                bool okp = np >= 1;
                for (int i = 0; okp && i < np; ++i) {
                    const long lo = (long)i * gp, n = lo + gp < sg ? gp : sg - lo;
                    okp = gather_model(b, rows, rg, half16, nb, (int)lo, (int)n, (runs + i) & 1);
                }
                ++runs;
                if (!okw || !okp) ++oob;
                if (a != want || b != want) ++bad;
                /* control: the whole gather on the half slot must leave it (the guard the launcher's throw is) */
                if (sg * 4 > half16) {
                    std::vector<std::vector<uint32_t>> c = rank_bufs(rows, rg);
                    if (!gather_model(c, rows, rg, half16, nb, 0, 0, 0)) ++ctl;
                }
            }
        }
    std::printf("  ARS2: %d gathers (rows 4..257, 1..640 groups a row, 1..64 blocks): whole on a full slot and pieced on a half slot "
                "= the reference on every rank: %d differ, %d left a slot (want 0 / 0); control: the unpieced gather leaves the half "
                "slot in %d runs\n", runs, bad, oob, ctl);
    CHECK(runs > 100);
    CHECK(bad == 0);
    CHECK(oob == 0);
    CHECK(ctl > 0);
}

/* tp8 loop D193 (DECODE round 142): R4D_AR_TRACE's level, and the 2-MiB-unit arithmetic its build summary uses, held to
 * the two card readings that set the item: mx182-ars (ARS, a full slot) moved the first build's card free by -496 MiB,
 * mx183-ars (ARS + ARS2, a half slot) by -322, on every card of both nodes. */
TEST(d193_trace_level_and_the_first_builds_fixed_part) {
    /* level 1 exactly where ARS's trace was on (e[0] == '1'), level 2 on '2', else off */
    CHECK(r4d_ar_trace_parse(nullptr) == 0);
    CHECK(r4d_ar_trace_parse("") == 0);
    CHECK(r4d_ar_trace_parse("0") == 0);
    CHECK(r4d_ar_trace_parse("1") == 1);
    CHECK(r4d_ar_trace_parse("12") == 1);
    CHECK(r4d_ar_trace_parse("2") == 2);
    CHECK(r4d_ar_trace_parse("3") == 0);
    CHECK(r4d_ar_trace_parse("on") == 0);
    CHECK(r4d_ar_units_2m(0) == 0);
    CHECK(r4d_ar_units_2m(1) == (2LL << 20));
    CHECK(r4d_ar_units_2m(2LL << 20) == (2LL << 20));
    CHECK(r4d_ar_units_2m((2LL << 20) + 1) == (4LL << 20));
    /* the shared instance's four buffers as build() sizes them (flags / seq at the wide family's 64 blocks) */
    const double M = 1048576.0;
    double fixed[2] = { 0, 0 };
    const double moved[2] = { -496.0, -322.0 };   /* M: the cards' first-build moves, full slot / half slot */
    for (int div = 1; div <= 2; ++div) {
        const long slot = r4d_ar_slot_bytes(kN, 2, div);
        const long long sc = 8LL * slot, fl = (64LL * 4 + 2LL * 64) * 4, sq = (2LL * 64 + 32) * 4;
        const long long lp = slot / 2 + slot / 16 + 4096;
        const long long units = r4d_ar_units_2m(sc) + r4d_ar_units_2m(fl) + r4d_ar_units_2m(sq) + r4d_ar_units_2m(lp);
        if (div == 1) CHECK(sc + fl + sq + lp == r4d_ar_inst_bytes(4, 0, kN, 64));   /* the sizing ARS's test holds */
        fixed[div - 1] = moved[div - 1] + units / M;
        std::printf("  D193: slot / %d: buffers %.1f MiB = %.0f MiB in 2-MiB units; the card moved %.0f -> beyond the buffers %.0f MiB\n",
                    div, (sc + fl + sq + lp) / M, units / M, moved[div - 1], fixed[div - 1]);
    }
    CHECK(fixed[0] == -142.0);
    CHECK(fixed[1] == -142.0);   /* the same fixed part at both slot sizes: not a share of the scratch */
}

RAD_TEST_MAIN()
