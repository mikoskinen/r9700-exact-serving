/* tests/ds41_chain_test.cpp -- P3 (twelve cards, 26.11.2026): a chain of hops (--pp-stages) in deepseek41
 * (arch/deepseek41/ds41_layers.h chain_crossings / chain_segment_crossing / chain_binds), host arithmetic only, on
 * DeepSeek-V4.1-Flash 1017's geometry (40 layers; ratios 0 0 2x18 1x20; kv sources 2 8 14 20; index layers 2 8 14 20 24 28 32
 * 36; candidate layer 20; Engram 1 14; DSpark taps 37 38 39).
 *
 *   looped     the owner's layout leader 0-6+35-39 / S1 7-13+21-27 / S2 14-20+28-34: each crossing's parts by name (source 2 into
 *              S1 at 7, nothing foreign into S2 at 14, source 20 + selections + keep into S1 at 21 stored there, keep + source 20
 *              carried on into its owner S2 at 28 without a store, source 20 + 32's selections + keep into the leader at 35
 *              stored there); the second pricing's layouts and the A15 variant legal; the contiguous 9,23,37 / 10,23,37 legal;
 *   simulate   an independent model of what every node's planes hold (each crossing sets them, every hop between two of a node's
 *              hops is another lane's, so nothing else survives): over a sweep of looped and contiguous three-stage layouts,
 *              every legal chain gives every layer what it reads and every crossing what it ships; a refused one names why;
 *   two nodes  a chain of two nodes (leader / follower / leader) is W(h, t): chain_crossings legal exactly where crossings() is,
 *              with the same parts, and its segments equal segment_crossing's;
 *   binds      a looped stage binds its own sources and the copies it stores (S1: 8 own, 2 and 20 copies; S2: 14 and 20 own). */
#include "rad_test.h"

#include "../arch/deepseek41/ds41_layers.h"

#include <algorithm>
#include <string>
#include <vector>

namespace {

using namespace rad::arch::ds41layers;

Geo flash1017() {
    Geo g;
    g.n_layer = 40;
    g.ratio.assign(40, 0);
    for (int l = 2; l < 20; ++l) g.ratio[(size_t)l] = 2;
    for (int l = 20; l < 40; ++l) g.ratio[(size_t)l] = 1;
    g.is_src.assign(40, 0);
    g.is_idx.assign(40, 0);
    for (int l : { 2, 8, 14, 20 }) g.is_src[(size_t)l] = 1;
    for (int l : { 2, 8, 14, 20, 24, 28, 32, 36 }) g.is_idx[(size_t)l] = 1;
    g.src_of.assign(40, -1);
    g.idx_of.assign(40, -1);
    int s = -1, x = -1;
    for (int l = 0; l < 40; ++l) {
        if (g.is_src[(size_t)l]) s = l;
        if (g.is_idx[(size_t)l]) x = l;
        if (g.ratio[(size_t)l] <= 0) continue;
        g.src_of[(size_t)l] = s;
        g.idx_of[(size_t)l] = x;
    }
    g.cand = 20;
    g.ple = { 1, 14 };
    g.taps = { 37, 38, 39 };
    return g;
}

/* stages "a:b+c:d/..." (hi exclusive) -> hops in layer order */
std::vector<Hop> hops_of(const std::vector<std::vector<std::pair<int, int>>>& st) {
    std::vector<Hop> h;
    for (size_t k = 0; k < st.size(); ++k)
        for (const auto& r : st[k]) h.push_back(Hop{ (int)k, r.first, r.second });
    std::sort(h.begin(), h.end(), [](const Hop& a, const Hop& b) { return a.lo < b.lo; });
    return h;
}

/* The independent check: run the chain's hops over a model of each node's planes. A crossing into node R sets R's planes to
 * what it carries (anything not carried is another lane's: -2); a layer reads the selection / keep planes and its source's
 * cache (owned and computed this step, or a copy that stored this step's entries); an index layer writes the selection plane
 * (the candidate layer also the keep plane), a source the entry planes and its owner's cache. At each crossing out, what it
 * carries must be what the sender's planes hold. Returns "" when every read and every send holds. */
std::string simulate(const Geo& g, const std::vector<Hop>& hops, const std::vector<ChainX>& xs) {
    const int n = g.n_layer;
    std::vector<int> owner((size_t)n, -1);
    for (const Hop& h : hops)
        for (int l = h.lo; l < h.hi; ++l) owner[(size_t)l] = h.node;
    struct Planes { int sel = -2, keep = -2, src = -2; bool lat = false, idx = false; };
    std::vector<Planes> pl(8);
    /* this step's entries in each node's cache / copy of each source (latent, index keys) */
    std::vector<std::vector<char>> have_lat(8, std::vector<char>((size_t)n, 0)), have_idx(8, std::vector<char>((size_t)n, 0));
    for (size_t j = 0; j < hops.size(); ++j) {
        const Hop& h = hops[j];
        Planes& p = pl[(size_t)h.node];
        if (j > 0) {
            const ChainX& c = xs[j - 1];
            if (c.at != h.lo || c.to != h.node) return "crossing " + std::to_string(j) + " names another hop";
            p = Planes{};
            p.sel = c.cx.sel >= 0 ? c.cx.sel : -2;
            p.keep = c.cx.keep >= 0 ? c.cx.keep : -2;
            if (c.cx.src >= 0) {
                p.src = c.cx.src;
                p.lat = c.cx.latent;
                p.idx = c.cx.index;
                if (c.store_lat) {
                    if (!c.cx.latent) return "a latent store without the latent";
                    have_lat[(size_t)h.node][(size_t)c.cx.src] = 1;
                }
                if (c.store_idx) {
                    if (!c.cx.index) return "an index-key store without the index keys";
                    have_idx[(size_t)h.node][(size_t)c.cx.src] = 1;
                }
                if ((c.store_lat || c.store_idx) && owner[(size_t)c.cx.src] == h.node) return "a copy store into the source's owner";
            }
        } else {
            p = Planes{};
        }
        for (int l = h.lo; l < h.hi; ++l) {
            if (g.ratio[(size_t)l] > 0) {
                const int s = g.src_of[(size_t)l];
                if (s >= 0 && s != l) {
                    if (!have_lat[(size_t)h.node][(size_t)s])
                        return "layer " + std::to_string(l) + " (node " + std::to_string(h.node) + ") reads source " + std::to_string(s) +
                               "'s latent, which its cache does not hold this step";
                    if (g.is_idx[(size_t)l] && !have_idx[(size_t)h.node][(size_t)s])
                        return "layer " + std::to_string(l) + " reads source " + std::to_string(s) + "'s index keys, not there";
                }
                if (g.is_idx[(size_t)l]) {
                    if (g.cand >= 0 && g.cand < l && g.ratio[(size_t)g.cand] == g.ratio[(size_t)l] && p.keep != g.cand)
                        return "layer " + std::to_string(l) + " reads the keep words, its node's plane holds " + std::to_string(p.keep);
                } else if (g.idx_of[(size_t)l] >= 0 && p.sel != g.idx_of[(size_t)l]) {
                    return "layer " + std::to_string(l) + " reads layer " + std::to_string(g.idx_of[(size_t)l]) +
                           "'s selections, its node's plane holds " + std::to_string(p.sel);
                }
            }
            if (g.is_idx[(size_t)l]) p.sel = l;
            if (l == g.cand) p.keep = l;
            if (g.is_src[(size_t)l] && g.ratio[(size_t)l] > 0) {
                p.src = l;
                p.lat = p.idx = true;
                have_lat[(size_t)h.node][(size_t)l] = have_idx[(size_t)h.node][(size_t)l] = 1;
            }
        }
        if (j + 1 < hops.size()) {
            const ChainX& c = xs[j];
            if (c.from != h.node) return "crossing " + std::to_string(j + 1) + " names another sender";
            if (c.cx.sel >= 0 && p.sel != c.cx.sel) return "crossing into " + std::to_string(c.at) + " ships selections its sender's plane lacks";
            if (c.cx.keep >= 0 && p.keep != c.cx.keep) return "crossing into " + std::to_string(c.at) + " ships keep words its sender's plane lacks";
            if (c.cx.src >= 0 && (p.src != c.cx.src || (c.cx.latent && !p.lat) || (c.cx.index && !p.idx)))
                return "crossing into " + std::to_string(c.at) + " ships source " + std::to_string(c.cx.src) + "'s entries, its sender's planes hold " +
                       std::to_string(p.src) + "'s";
        }
    }
    /* the drafter reads its taps on the leader after the tail */
    for (int t : g.taps)
        if (owner[(size_t)t] != 0) return "a tap off the leader";
    return "";
}

}  // namespace

TEST(chain_looped_layout_carries_each_crossings_parts) {
    const Geo g = flash1017();
    const std::vector<Hop> h = hops_of({ { { 0, 7 }, { 35, 40 } }, { { 7, 14 }, { 21, 28 } }, { { 14, 21 }, { 28, 35 } } });
    REQUIRE_EQ(h.size(), (size_t)6);
    std::vector<ChainX> x;
    std::string err;
    const int rc = chain_crossings(g, h, &x, &err);
    if (rc) fprintf(stderr, "    %s\n", err.c_str());
    REQUIRE_EQ(rc, 0);
    REQUIRE_EQ(x.size(), (size_t)5);
    /* into S1 at 7: source 2's latent (+ its pages: ratio 2), layer 2's selections; stored (S1's copy of 2) */
    CHECK_EQ(x[0].at, 7); CHECK_EQ(x[0].from, 0); CHECK_EQ(x[0].to, 1);
    CHECK_EQ(x[0].cx.src, 2); CHECK(x[0].cx.latent); CHECK(!x[0].cx.index); CHECK_EQ(x[0].cx.sel, 2); CHECK_EQ(x[0].cx.keep, -1);
    CHECK(x[0].store_lat); CHECK(!x[0].store_idx);
    /* into S2 at 14: the residual alone */
    CHECK_EQ(x[1].at, 14); CHECK_EQ(x[1].cx.src, -1); CHECK_EQ(x[1].cx.sel, -1); CHECK_EQ(x[1].cx.keep, -1);
    /* into S1 at 21: source 20's latent + index keys (stored: S1's copy), 20's selections, the keep words */
    CHECK_EQ(x[2].at, 21); CHECK_EQ(x[2].from, 2); CHECK_EQ(x[2].to, 1);
    CHECK_EQ(x[2].cx.src, 20); CHECK(x[2].cx.latent); CHECK(x[2].cx.index); CHECK_EQ(x[2].cx.sel, 20); CHECK_EQ(x[2].cx.keep, 20);
    CHECK(x[2].store_lat); CHECK(x[2].store_idx);
    /* into S2 at 28: the keep words (its index layers 28 and 32) and source 20's entries carried on to the leader, no store
     * (S2 owns 20); no selections (28 is an index layer) */
    CHECK_EQ(x[3].at, 28); CHECK_EQ(x[3].cx.src, 20); CHECK(x[3].cx.latent); CHECK(x[3].cx.index); CHECK_EQ(x[3].cx.keep, 20);
    CHECK_EQ(x[3].cx.sel, -1); CHECK(!x[3].store_lat); CHECK(!x[3].store_idx);
    /* into the leader at 35: = W(7,35)'s X2 -- source 20 (stored: the leader's copy), 32's selections, the keep words */
    CHECK_EQ(x[4].at, 35); CHECK_EQ(x[4].to, 0); CHECK_EQ(x[4].cx.ring, 1);
    CHECK_EQ(x[4].cx.src, 20); CHECK(x[4].cx.latent); CHECK(x[4].cx.index); CHECK_EQ(x[4].cx.sel, 32); CHECK_EQ(x[4].cx.keep, 20);
    CHECK(x[4].store_lat); CHECK(x[4].store_idx);
    CHECK_EQ(simulate(g, h, x), std::string());
    /* segments inside S1's second range at 23 / 25: the residual, 20's selections (23 only) + 24's after it, the keep words, and
     * source 20's entries the range ships on at 28 */
    Crossing sc;
    CHECK_EQ(chain_segment_crossing(g, 21, 23, 28, x[3].cx, &sc, &err), 0);
    CHECK_EQ(sc.sel, 20); CHECK_EQ(sc.keep, 20); CHECK_EQ(sc.src, 20); CHECK(sc.latent && sc.index);
    CHECK_EQ(chain_segment_crossing(g, 21, 25, 28, x[3].cx, &sc, &err), 0);
    CHECK_EQ(sc.sel, 24); CHECK_EQ(sc.src, 20);
    /* S2's first range at 16: what 16..20 read below 16 (source 14 is S2's own: no entries saved) */
    CHECK_EQ(chain_segment_crossing(g, 14, 16, 21, x[2].cx, &sc, &err), 0);
    CHECK_EQ(sc.src, -1); CHECK_EQ(sc.sel, 14);
    /* binds: S1 its source 8, copies of 2 (latent) and 20 (latent + index keys); S2 sources 14, 20 and no copy */
    std::string e;
    Spec s1, s2;
    REQUIRE_EQ(parse("7:14,21:28", "strict", 40, &s1, &e), 0);
    REQUIRE_EQ(parse("14:21,28:35", "strict", 40, &s2, &e), 0);
    const Binds b1 = chain_binds(g, s1, { x[0], x[2] });
    CHECK(b1.comp[8] && b1.index[8] && b1.comp[2] && !b1.index[2] && b1.comp[20] && b1.index[20] && !b1.comp[14]);
    const Binds b2 = chain_binds(g, s2, { x[1], x[3] });
    CHECK(b2.comp[14] && b2.comp[20] && b2.index[20] && !b2.comp[2] && !b2.comp[8]);
}

TEST(chain_the_pricings_layouts_and_the_contiguous_cuts_are_legal) {
    const Geo g = flash1017();
    struct L { const char* name; std::vector<std::vector<std::pair<int, int>>> st; };
    const std::vector<L> legal = {
        { "pricing b cap 14: 0-5+34-39 / 6-12+21-27 / 13-20+28-33", { { { 0, 6 }, { 34, 40 } }, { { 6, 13 }, { 21, 28 } }, { { 13, 21 }, { 28, 34 } } } },
        { "A15: 0-5+36-39 / 6-12+21-28 / 13-20+29-35", { { { 0, 6 }, { 36, 40 } }, { { 6, 13 }, { 21, 29 } }, { { 13, 21 }, { 29, 36 } } } },
        { "contiguous 9,23,37", { { { 0, 9 }, { 37, 40 } }, { { 9, 23 } }, { { 23, 37 } } } },
        { "contiguous 10,23,37", { { { 0, 10 }, { 37, 40 } }, { { 10, 23 } }, { { 23, 37 } } } },
        { "two nodes 12,32", { { { 0, 12 }, { 32, 40 } }, { { 12, 32 } } } },
    };
    for (const L& l : legal) {
        const std::vector<Hop> h = hops_of(l.st);
        std::vector<ChainX> x;
        std::string err;
        const int rc = chain_crossings(g, h, &x, &err);
        if (rc) fprintf(stderr, "    %s: %s\n", l.name, err.c_str());
        CHECK_EQ(rc, 0);
        const std::string why = rc ? "" : simulate(g, h, x);
        if (!why.empty()) fprintf(stderr, "    %s: %s\n", l.name, why.c_str());
        CHECK(why.empty());
    }
    /* refused: a tap on a follower stage (contiguous t 38), the leader between the others */
    std::vector<ChainX> x;
    std::string err;
    CHECK(chain_crossings(g, hops_of({ { { 0, 9 }, { 38, 40 } }, { { 9, 23 } }, { { 23, 38 } } }), &x, &err) < 0);
    CHECK(err.find("DSpark") != std::string::npos);
    std::vector<Hop> bad = { { 0, 0, 7 }, { 1, 7, 14 }, { 0, 14, 21 }, { 2, 21, 35 }, { 0, 35, 40 } };
    CHECK(chain_crossings(g, bad, &x, &err) < 0);
}

/* Every looped and contiguous three-stage layout on a grid: legal or refused with a reason; every legal one passes the plane
 * simulation. */
TEST(chain_sweep_of_three_stage_layouts_every_legal_one_simulates) {
    const Geo g = flash1017();
    int legal = 0, refused = 0, bad = 0, looped_legal = 0;
    std::string first_bad;
    /* looped: leader [0, a) + [b, 40), S1 [a, c) + [d, e), S2 [c, d) + [e, b) */
    for (int a = 2; a <= 12; ++a)
        for (int c = a + 2; c <= 22; c += 1)
            for (int d = c + 2; d <= 30; d += 1)
                for (int e = d + 2; e <= 34; e += 2)
                    for (int b = e + 2; b <= 38; b += 2) {
                        const std::vector<Hop> h = { { 0, 0, a }, { 1, a, c }, { 2, c, d }, { 1, d, e }, { 2, e, b }, { 0, b, 40 } };
                        std::vector<ChainX> x;
                        std::string err;
                        if (chain_crossings(g, h, &x, &err) < 0) {
                            if (err.empty()) ++bad;
                            ++refused;
                            continue;
                        }
                        ++legal;
                        ++looped_legal;
                        const std::string why = simulate(g, h, x);
                        if (!why.empty()) {
                            if (first_bad.empty())
                                first_bad = std::to_string(a) + "," + std::to_string(c) + "," + std::to_string(d) + "," + std::to_string(e) + "," +
                                            std::to_string(b) + ": " + why;
                            ++bad;
                        }
                    }
    /* contiguous: leader [0, a) + [b, 40), S1 [a, c), S2 [c, b) */
    for (int a = 1; a <= 20; ++a)
        for (int c = a + 1; c <= 36; ++c)
            for (int b = c + 1; b <= 39; ++b) {
                const std::vector<Hop> h = { { 0, 0, a }, { 1, a, c }, { 2, c, b }, { 0, b, 40 } };
                std::vector<ChainX> x;
                std::string err;
                if (chain_crossings(g, h, &x, &err) < 0) {
                    if (err.empty()) ++bad;
                    ++refused;
                    continue;
                }
                ++legal;
                const std::string why = simulate(g, h, x);
                if (!why.empty()) {
                    if (first_bad.empty()) first_bad = "contiguous " + std::to_string(a) + "," + std::to_string(c) + "," + std::to_string(b) + ": " + why;
                    ++bad;
                }
            }
    fprintf(stderr, "    %d legal (%d looped), %d refused, %d failing the simulation%s%s\n", legal, looped_legal, refused, bad,
            first_bad.empty() ? "" : "; first: ", first_bad.c_str());
    CHECK(looped_legal > 1000);
    CHECK_EQ(bad, 0);
}

/* A chain of two nodes is W(h, t): legal exactly where crossings() is, the same parts; its segments are segment_crossing's. */
TEST(chain_of_two_nodes_is_the_two_node_cut) {
    const Geo g = flash1017();
    int same = 0, both_refused = 0, differ = 0, seg_same = 0, seg_differ = 0;
    for (int h = 1; h < 39; ++h)
        for (int t = h + 1; t < 40; ++t) {
            if (!head_tail_reads(g, h, t).empty()) continue;   /* refused with lanes; a chain carries them on (its leader would not) */
            Crossing w[2];
            std::string e1, e2;
            const bool w_ok = crossings(g, h, t, w, &e1) == 0;
            std::vector<ChainX> x;
            const bool c_ok = chain_crossings(g, { { 0, 0, h }, { 1, h, t }, { 0, t, 40 } }, &x, &e2) == 0;
            if (!w_ok && !c_ok) { ++both_refused; continue; }
            if (w_ok != c_ok) {
                if (differ++ < 3) fprintf(stderr, "    W(%d,%d): crossings %s, chain %s (%s%s)\n", h, t, w_ok ? "legal" : "refused",
                                          c_ok ? "legal" : "refused", e1.c_str(), e2.c_str());
                continue;
            }
            bool eq = true;
            for (int k = 0; k < 2; ++k) {
                const Crossing &a = w[k], &b = x[(size_t)k].cx;
                eq = eq && a.residual == b.residual && a.sel == b.sel && a.keep == b.keep && a.src == b.src && a.latent == b.latent &&
                     a.index == b.index && a.at == b.at && a.ring == b.ring;
            }
            if (eq) ++same;
            else ++differ;
            for (int s = h + 1; s < t; ++s) {
                Crossing s1, s2;
                std::string f1, f2;
                const int r1 = segment_crossing(g, h, s, t, &s1, &f1), r2 = chain_segment_crossing(g, h, s, t, x[1].cx, &s2, &f2);
                if (r1 != r2 || (r1 == 0 && !(s1.sel == s2.sel && s1.keep == s2.keep && s1.src == s2.src && s1.latent == s2.latent &&
                                              s1.index == s2.index && s1.residual == s2.residual)))
                    ++seg_differ;
                else
                    ++seg_same;
            }
        }
    fprintf(stderr, "    two-node cuts: %d the same parts, %d refused by both, %d differ; segments %d the same, %d differ\n", same,
            both_refused, differ, seg_same, seg_differ);
    CHECK(same > 300);
    CHECK_EQ(differ, 0);
    CHECK_EQ(seg_differ, 0);
}

RAD_TEST_MAIN()
