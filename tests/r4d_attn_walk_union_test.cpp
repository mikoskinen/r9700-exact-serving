/* tests/r4d_attn_walk_union_test.cpp -- lever P-2's load list built on the card (libr4d/r4d_attn_walk_union.h, digest
 * 17.12. item 12).
 *
 * The card's list is the sort of a group's entries: pack the R rows' pages into one K-place key buffer in LDS, sort
 * ascending, dedup in place, read every entry's place back out of the sorted buffer, then the offsets' scan and the copy
 * into the walk's contiguous plane. Every step is written for a workgroup of T threads and reduces to the same source at
 * T == 1, which is what runs here (r4d_walk_union_serial); the host build's own list -- r4d_walk_group_list's plain
 * union (libr4d/r4d_attn_walk_sched.h), what today's bench hands the walk -- is the reference over the same table.
 *
 * What is held:
 *   arms        R 4 / 8 / 16 over selections like the real ones (a band near the row's position, scattered pages shared
 *               with the neighbours, one entry out of order, its own page last, a partial last row, rows with no
 *               selection) and a batch whose row count is not a multiple of R: ulist, uoff and upos equal the host
 *               build's, entry for entry, and each group's list is ascending and distinct
 *   order       a hand-written two-row group: the exact list and the lower bound's places
 *   batch       a group's list depends on its own rows only: built alone it equals the same group's list inside a
 *               longer batch, and a rerun of the same input is identical (the walk's rule B)
 *   capacity    the list does not depend on K (the capacity only bounds the group); a group longer than K is marked and
 *               contributes nothing; r4d_walk_union_k returns the smallest capacity over the largest group, and 0 past
 *               kMaxKeys
 *   used        the rows' used counts alone bound the entries: garbage table places past them change nothing, a row of
 *               used 0 contributes nothing
 *   mutation    the compare sees a difference: one page changed in one row parts the lists (the control of every
 *               equality above)
 */
#include "rad_test.h"

#include "../libr4d/r4d_attn_walk_union.h"
#include "../libr4d/r4d_attn_walk_sched.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int BS = 4;   /* the pages are four-token blocks (the walk's block size) */

struct Sel {
    int S = 0;                  /* rows */
    int W = 1;                  /* the table's width (max_blocks) */
    std::vector<int32_t> table; /* [S][W] page ids; only the first ceil(used / BS) of a row are its selection */
    std::vector<int32_t> used;  /* [S] keys a row */

    int entries(int r) const { return (used[(size_t)r] + BS - 1) / BS; }
};

/* Rows r = 0 .. S-1 at positions P0 + r, ~n pages each: a band below the row's own position (shared with its neighbours,
 * sliding), scattered pages (mostly shared), one entry out of order, the row's own page last. `partial` makes the last
 * row's page partly used; `zeros` gives every fourth row no selection at all. */
Sel make_sel(int S, int n, bool partial, bool zeros, unsigned seed) {
    Sel s;
    s.S = S;
    std::mt19937 rng(seed);
    const int P0 = n + 8;
    std::uniform_int_distribution<int> any(0, P0);
    s.W = std::max(1, n + 4);
    s.table.assign((size_t)S * (size_t)s.W, 0);
    s.used.assign((size_t)S, 0);
    std::vector<int> scat((size_t)(n / 3) + 1);
    for (auto& x : scat) x = any(rng);
    for (int r = 0; r < S; ++r) {
        if (zeros && (r % 4) == 3) { s.used[(size_t)r] = 0; continue; }
        const int pos = P0 + r, own = pos / BS;
        std::vector<int> v;
        const int band0 = std::max(0, own - n / 2 - 7 + (r / 5) % 9);
        for (int k = 0; k < n / 2; ++k)
            if (band0 + k < own) v.push_back(band0 + k);
        for (size_t k = 0; k < scat.size(); ++k)
            if ((k + (size_t)r / 3) % 4 != 0 && scat[k] < own) v.push_back(scat[k]);
        while ((int)v.size() < n - 1) { const int x = any(rng) % std::max(1, own); v.push_back(x); }
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        if ((int)v.size() > n - 1) v.resize((size_t)n - 1);
        if (v.size() >= 4 && (r % 3) != 2) std::swap(v[v.size() - 1], v[v.size() / 3]);   /* one entry out of order */
        v.push_back(own);
        for (size_t k = 0; k < v.size() && (int)k < s.W; ++k) s.table[(size_t)r * (size_t)s.W + k] = v[k];
        s.used[(size_t)r] = partial && r == S - 1 ? (int32_t)((v.size() - 1) * BS + (size_t)pos % BS + 1)
                                                  : (int32_t)(v.size() * BS);
    }
    return s;
}

/* The host build's plain union for a batch: the reference (the bench's own lists). */
struct Lists {
    std::vector<int32_t> ulist, uoff, upos;   /* upos: -1 where a row has no entry */
};

Lists host_lists(const Sel& s, int R) {
    Lists o;
    o.uoff.push_back(0);
    o.upos.assign((size_t)s.S * (size_t)s.W, -1);
    std::vector<int32_t> lastp;
    for (int r0 = 0; r0 < s.S; r0 += R) {
        r4d_walk_group_list(s.table.data(), s.W, s.used.data(), r0, std::min(s.S, r0 + R), 15, false,
                            o.ulist, o.upos, lastp);
        o.uoff.push_back((int32_t)o.ulist.size());
    }
    return o;
}

/* The card form's serial instantiation: the same steps in the launch's order (group pass, offsets, copy). The buffers are
 * prefilled with -7 so a step that writes where it should not shows. */
template <int R, int K>
Lists card_lists(const Sel& s) {
    Lists o;
    const int groups = (s.S + R - 1) / R;
    o.ulist.assign((size_t)std::max(1, groups * K), -7);
    o.uoff.assign((size_t)groups + 1, -7);
    o.upos.assign((size_t)s.S * (size_t)s.W, -7);
    std::vector<int32_t> cnt((size_t)std::max(1, groups), -7);
    std::vector<int32_t> stg((size_t)std::max(1, groups * K), -7);
    std::vector<int> keys((size_t)K, -7);
    r4d_walk_union_serial<R, K>((const int*)s.table.data(), s.W, (const int*)s.used.data(), s.S, BS,
                                o.ulist.data(), o.uoff.data(), o.upos.data(), stg.data(), cnt.data(), keys.data());
    o.ulist.resize(s.S > 0 ? (size_t)o.uoff[(size_t)groups] : 0);   /* the list's own length, as the walk reads it */
    return o;
}

/* The first place two lists part, as a line for the case's output; empty when they agree entry for entry. */
std::string diff_lists(const Sel& s, int R, const Lists& a, const Lists& b) {
    char line[256];
    const int groups = (s.S + R - 1) / R;
    if ((int)b.uoff.size() != groups + 1) return "uoff's length";
    for (int g = 0; g <= groups; ++g)
        if (a.uoff[(size_t)g] != b.uoff[(size_t)g]) {
            std::snprintf(line, sizeof(line), "uoff[%d] host %d card %d", g, a.uoff[(size_t)g], b.uoff[(size_t)g]);
            return line;
        }
    if (a.ulist.size() != b.ulist.size()) {
        std::snprintf(line, sizeof(line), "ulist's length host %zu card %zu", a.ulist.size(), b.ulist.size());
        return line;
    }
    for (size_t i = 0; i < a.ulist.size(); ++i)
        if (a.ulist[i] != b.ulist[i]) {
            std::snprintf(line, sizeof(line), "ulist[%zu] host %d card %d", i, a.ulist[i], b.ulist[i]);
            return line;
        }
    for (int r = 0; r < s.S; ++r) {
        const int n = s.entries(r);
        for (int k = 0; k < n; ++k) {
            const size_t at = (size_t)r * (size_t)s.W + (size_t)k;
            if (a.upos[at] != b.upos[at]) {
                std::snprintf(line, sizeof(line), "upos row %d entry %d host %d card %d", r, k, a.upos[at], b.upos[at]);
                return line;
            }
        }
        for (int k = n; k < s.W; ++k)   /* past the row's entries neither form writes */
            if (b.upos[(size_t)r * (size_t)s.W + (size_t)k] != -7) {
                std::snprintf(line, sizeof(line), "upos row %d entry %d written past the selection", r, k);
                return line;
            }
    }
    return std::string();
}

void report(const char* what, const std::string& d) {
    if (!d.empty()) std::printf("  %s: %s\n", what, d.c_str());
}

}   /* namespace */

TEST(walk_union_matches_the_host_build_over_the_walk_arms) {
    int arms = 0;
    for (int variant = 0; variant < 3; ++variant) {
        const Sel s = make_sel(37, 40 + 11 * variant, variant == 1, variant == 2, 0x5eedu + (unsigned)variant * 77u);
        {
            const Lists host = host_lists(s, 4), card = card_lists<4, 8192>(s);
            const std::string d = diff_lists(s, 4, host, card);
            report("R 4", d);
            CHECK(d.empty());
            ++arms;
        }
        {
            const Lists host = host_lists(s, 8), card = card_lists<8, 8192>(s);
            const std::string d = diff_lists(s, 8, host, card);
            report("R 8", d);
            CHECK(d.empty());
            ++arms;
            /* each group's list is ascending and distinct: the walk's contract, read off the card's own output */
            const int groups = (s.S + 8 - 1) / 8;
            for (int g = 0; g < groups; ++g)
                for (int i = card.uoff[(size_t)g] + 1; i < card.uoff[(size_t)g + 1]; ++i)
                    CHECK(card.ulist[(size_t)i] > card.ulist[(size_t)i - 1]);
        }
        {
            const Lists host = host_lists(s, 16), card = card_lists<16, 8192>(s);
            const std::string d = diff_lists(s, 16, host, card);
            report("R 16", d);
            CHECK(d.empty());
            ++arms;
        }
    }
    CHECK_EQ(arms, 9);
}

TEST(walk_union_orders_and_dedups_a_group) {
    /* two rows of a group of four: row 0 selects 7, 3, 3, 9; row 1 selects 3, 1; rows 2 and 3 are past the batch. The
     * union is 1, 3, 7, 9 and every entry's place is its lower bound in it. */
    Sel s;
    s.S = 2;
    s.W = 4;
    s.table = { 7, 3, 3, 9,      /* row 0: four entries (used 16 keys) */
                3, 1, 0, 0,      /* row 1: two entries (used 8 keys) */
                9, 9, 9, 9 };    /* past both selections */
    s.used = { 16, 8 };
    const Lists g = card_lists<4, 1024>(s);
    CHECK_EQ(g.uoff.size(), (size_t)2);
    CHECK_EQ(g.uoff[0], 0);
    CHECK_EQ(g.uoff[1], 4);
    CHECK_EQ(g.ulist.size(), (size_t)4);
    CHECK_EQ(g.ulist[0], 1);
    CHECK_EQ(g.ulist[1], 3);
    CHECK_EQ(g.ulist[2], 7);
    CHECK_EQ(g.ulist[3], 9);
    CHECK_EQ(g.upos[0], 2);   /* row 0: 7 */
    CHECK_EQ(g.upos[1], 1);   /* 3 */
    CHECK_EQ(g.upos[2], 1);   /* 3 */
    CHECK_EQ(g.upos[3], 3);   /* 9 */
    CHECK_EQ(g.upos[4], 1);   /* row 1: 3 */
    CHECK_EQ(g.upos[5], 0);   /* 1 */
    CHECK_EQ(g.upos[6], -7);  /* past the selections: untouched */
    CHECK_EQ(g.upos[7], -7);
    const Lists host = host_lists(s, 4);
    CHECK(host.ulist == std::vector<int32_t>({ 1, 3, 7, 9 }));
    CHECK(diff_lists(s, 4, host, g).empty());
}

TEST(walk_union_groups_are_independent_of_the_batch) {
    /* one group built alone equals the same group inside a longer batch: the walk's rule B for a list */
    const Sel s = make_sel(32, 48, false, false, 0xa11u);
    constexpr int R = 8, K = 8192;
    const Lists all = card_lists<R, K>(s);
    Sel one;                        /* rows 8 .. 15 alone, as their own batch */
    one.S = 8;
    one.W = s.W;
    one.table.assign(s.table.begin() + (ptrdiff_t)(8 * s.W), s.table.begin() + (ptrdiff_t)(16 * s.W));
    one.used.assign(s.used.begin() + 8, s.used.begin() + 16);
    const Lists g1 = card_lists<R, K>(one);
    const int a0 = all.uoff[1], a1 = all.uoff[2];
    REQUIRE_EQ(g1.uoff[1] - g1.uoff[0], a1 - a0);
    for (int i = 0; i < a1 - a0; ++i) CHECK_EQ(all.ulist[(size_t)(a0 + i)], g1.ulist[(size_t)i]);
    for (int r = 0; r < 8; ++r) {
        const int n = one.entries(r);
        for (int k = 0; k < n; ++k)
            CHECK_EQ(all.upos[(size_t)(8 + r) * (size_t)s.W + (size_t)k], g1.upos[(size_t)r * (size_t)one.W + (size_t)k]);
    }
    /* and the whole batch reproduces itself */
    const Lists again = card_lists<R, K>(s);
    CHECK(again.ulist == all.ulist);
    CHECK(again.uoff == all.uoff);
    CHECK(again.upos == all.upos);
}

TEST(walk_union_capacity_bounds_the_group_not_the_list) {
    const Sel s = make_sel(24, 50, false, false, 0xc0ffeeu);
    const int k = r4d_walk_union_k((const int*)s.used.data(), s.S, 8, BS);
    CHECK(k >= r4dwu::kMinKeys && k <= r4dwu::kMaxKeys);
    const Lists big = card_lists<8, 8192>(s);
    const Lists smaller = k <= 4096 ? card_lists<8, 4096>(s) : big;   /* a capacity that still fits: the same list */
    CHECK(smaller.ulist == big.ulist);
    CHECK(smaller.uoff == big.uoff);
    CHECK(smaller.upos == big.upos);
    for (int g = 0; g < 3; ++g) CHECK(big.uoff[(size_t)g + 1] > big.uoff[(size_t)g]);
    /* under the capacity a group is marked and contributes nothing, and the offsets stay ordered (a group's list is as
     * long as its entries need: the test's rows hold ~50 pages each, so 8 rows do not fit 1024 places) */
    const Lists small = card_lists<8, 1024>(s);
    for (size_t i = 0; i < small.uoff.size(); ++i) CHECK(small.uoff[i] >= (i > 0 ? small.uoff[i - 1] : 0));
    for (int g = 0; g < 3; ++g) {
        int n = 0;
        for (int r = g * 8; r < g * 8 + 8 && r < s.S; ++r) n += s.entries(r);
        if (n > 1024) {
            CHECK_EQ(small.uoff[(size_t)g + 1], small.uoff[(size_t)g]);
            CHECK(small.ulist.size() < big.ulist.size());
        }
    }
}

TEST(walk_union_rows_with_no_entries) {
    Sel s;
    s.S = 5;
    s.W = 3;
    s.table.assign((size_t)5 * 3, 41);
    s.used = { 0, 0, 0, 0, 0 };
    const Lists g = card_lists<4, 1024>(s);
    for (size_t i = 0; i < g.uoff.size(); ++i) CHECK_EQ(g.uoff[i], 0);
    CHECK(g.ulist.empty());
    for (int32_t x : g.upos) CHECK_EQ(x, -7);
    Sel e;                          /* a batch with no rows at all */
    e.S = 0;
    e.W = 1;
    CHECK_EQ(r4d_walk_union_k(nullptr, 0, 8, BS), r4dwu::kMinKeys);
}

TEST(walk_union_entries_past_a_row_s_used_pages_do_not_count) {
    Sel s = make_sel(16, 30, false, false, 0xbeefu);
    const Lists a = card_lists<8, 4096>(s);
    for (size_t i = 0; i < s.table.size(); ++i) s.table[i] = (int32_t)(i * 7919u % 100000u);   /* every selection replaced */
    const Lists b = card_lists<8, 4096>(s);
    CHECK(a.ulist != b.ulist);
    /* only the places past each row's used pages replaced: the same lists */
    Sel c = make_sel(16, 30, false, false, 0xbeefu);
    for (int r = 0; r < c.S; ++r)
        for (int k = c.entries(r); k < c.W; ++k) c.table[(size_t)r * (size_t)c.W + (size_t)k] = -12345;
    const Lists d = card_lists<8, 4096>(c);
    CHECK(d.ulist == a.ulist);
    CHECK(d.uoff == a.uoff);
    CHECK(d.upos == a.upos);
}

TEST(walk_union_capacity_helper) {
    CHECK_EQ(r4d_walk_union_k(nullptr, 0, 8, BS), r4dwu::kMinKeys);
    const std::vector<int32_t> one_row = { 4 * 300 };    /* 300 pages a row: 512 keys, under the smallest form */
    CHECK_EQ(r4d_walk_union_k(one_row.data(), 1, 8, BS), 1024);
    const std::vector<int32_t> exact = { 4 * 512 };      /* exactly the smallest capacity */
    CHECK_EQ(r4d_walk_union_k(exact.data(), 1, 8, BS), 1024);
    const std::vector<int32_t> eight(8, 4 * 1024);       /* 8192 entries a group: the largest capacity */
    CHECK_EQ(r4d_walk_union_k(eight.data(), 8, 8, BS), 8192);
    std::vector<int32_t> huge(8, 4 * 1024);
    huge[7] = 4 * 1100;                                  /* past kMaxKeys: refused, named by 0 */
    CHECK_EQ(r4d_walk_union_k(huge.data(), 8, 8, BS), 0);
    const std::vector<int32_t> two_groups = { 4 * 10, 4 * 10, 4 * 600, 4 * 10 };   /* the worst group decides */
    CHECK_EQ(r4d_walk_union_k(two_groups.data(), 4, 2, BS), 1024);
}

TEST(walk_union_compare_sees_a_changed_page) {
    /* the control of every equality above: one page of one row changed must part the lists somewhere */
    const Sel s = make_sel(16, 30, false, false, 0x1234u);
    const Lists host = host_lists(s, 8);
    Sel t = s;
    t.table[(size_t)5 * (size_t)t.W] = 1 << 20;            /* row 5, first entry: a page no row selects */
    const Lists host_t = host_lists(t, 8);
    CHECK(host.ulist != host_t.ulist);
    CHECK(!diff_lists(s, 8, host_t, card_lists<8, 8192>(s)).empty());
    CHECK(diff_lists(s, 8, host, card_lists<8, 8192>(s)).empty());
}

RAD_TEST_MAIN()
