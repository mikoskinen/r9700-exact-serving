/* draft_conf_test.cpp -- the confidence gate's rule and the tracker (core/sched/draft_conf.h): the
 * dspark_conf values, the longest confident prefix, the calibration counts, and the shadow tree held
 * to the tokens the target emits across verifies. */
#include "rad_test.h"

#include "runtime/fn4_switch.h"
#include "sched/draft_conf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace rad;

TEST(policy_values) {
    dconf::Policy p = dconf::policy_of(0);
    CHECK_EQ(p.mode, 0);
    p = dconf::policy_of(1);
    CHECK_EQ(p.mode, 1);
    CHECK(p.replace);
    CHECK_NEAR(p.thr, 0.5, 1e-12);
    CHECK_NEAR(p.logit, 0.0f, 1e-6f);
    p = dconf::policy_of(30);
    CHECK_EQ(p.mode, 1);
    CHECK(p.replace);
    CHECK_NEAR(p.logit, std::log(0.3 / 0.7), 1e-6);
    p = dconf::policy_of(101);
    CHECK_EQ(p.mode, 1);
    CHECK(!p.replace);
    CHECK_NEAR(p.thr, 0.5, 1e-12);
    p = dconf::policy_of(170);
    CHECK(!p.replace);
    CHECK_NEAR(p.thr, 0.7, 1e-12);
    CHECK_EQ(dconf::policy_of(2).mode, 2);
    /* values outside the switch's set read as off */
    CHECK_EQ(dconf::policy_of(3).mode, 0);
    CHECK_EQ(dconf::policy_of(100).mode, 0);
    CHECK_EQ(dconf::policy_of(196).mode, 0);
    for (int v : { 0, 1, 2, 5, 50, 95, 101, 105, 150, 195 }) CHECK(fn4::dspark_conf_value_ok(v));
    for (int v : { -1, 3, 4, 96, 100, 102, 104, 196, 200 }) CHECK(!fn4::dspark_conf_value_ok(v));
    /* lever VLV form 2 (DRAFTER round 117): 300..399 = a fixed budget of (v - 300) / 10 drafts a row */
    p = dconf::policy_of(310);
    CHECK_EQ(p.mode, 3);
    CHECK(p.replace);
    CHECK(p.cuts());
    CHECK_EQ(p.budget10, 10);
    CHECK_EQ(dconf::policy_of(300).budget10, 0);
    CHECK_EQ(dconf::policy_of(300).mode, 3);
    CHECK_EQ(dconf::policy_of(399).budget10, 99);
    CHECK_EQ(dconf::policy_of(299).mode, 0);
    CHECK_EQ(dconf::policy_of(400).mode, 0);
    CHECK(dconf::policy_of(1).cuts());
    CHECK(dconf::policy_of(150).cuts());
    CHECK(!dconf::policy_of(2).cuts());
    CHECK(!dconf::policy_of(0).cuts());
    for (int v : { 300, 305, 310, 315, 399 }) CHECK(fn4::dspark_conf_value_ok(v));
    for (int v : { 299, 400, 1000 }) CHECK(!fn4::dspark_conf_value_ok(v));
}

TEST(prefix_is_the_longest_confident_run) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float a[5] = { 1.0f, 0.5f, -0.1f, 2.0f, 3.0f };
    CHECK_EQ(dconf::prefix_len(a, 5, dconf::policy_of(1)), 2);    /* sigmoid >= 0.5: logit >= 0 */
    CHECK_EQ(dconf::prefix_len(a, 5, dconf::policy_of(40)), 5);   /* logit >= -0.405 */
    CHECK_EQ(dconf::prefix_len(a, 5, dconf::policy_of(80)), 0);   /* logit >= 1.386 */
    CHECK_EQ(dconf::prefix_len(a, 1, dconf::policy_of(1)), 1);
    CHECK_EQ(dconf::prefix_len(a, 0, dconf::policy_of(1)), 0);
    const float b[3] = { 4.0f, nan, 4.0f };
    CHECK_EQ(dconf::prefix_len(b, 3, dconf::policy_of(1)), 1);    /* a NaN stops the prefix */
}

/* Lever VF1 (DRAFTER round 223): 401..499 = the longest prefix whose CUMULATIVE confidence clears (v - 400) / 100. */
TEST(vf1_cuts_at_the_cumulative_confidence) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    /* sigmoid .8808 .7311 .5 .2689 .9526 -> P .8808 .6439 .3220 .0866 .0825 */
    const float a[5] = { 2.0f, 1.0f, 0.0f, -1.0f, 3.0f };
    CHECK_EQ(dconf::policy_of(417).mode, 4);
    CHECK(dconf::policy_of(417).cuts());
    CHECK(dconf::policy_of(417).replace);
    CHECK_EQ(dconf::policy_of(400).mode, 0);
    CHECK_EQ(dconf::policy_of(500).mode, 0);
    CHECK_EQ(dconf::cum_prefix_len(a, 5, dconf::policy_of(417)), 3);   /* .3220 >= .17 > .0866 */
    CHECK_EQ(dconf::cum_prefix_len(a, 5, dconf::policy_of(450)), 2);   /* .6439 >= .5 > .3220 */
    CHECK_EQ(dconf::cum_prefix_len(a, 5, dconf::policy_of(490)), 0);   /* .8808 < .9 */
    CHECK_EQ(dconf::cum_prefix_len(a, 5, dconf::policy_of(408)), 5);   /* .0825 >= .08 */
    CHECK_EQ(dconf::cum_prefix_len(a, 5, dconf::policy_of(409)), 3);   /* .0866 < .09 */
    CHECK_EQ(dconf::cum_prefix_len(a, 2, dconf::policy_of(401)), 2);
    CHECK_EQ(dconf::cum_prefix_len(a, 0, dconf::policy_of(401)), 0);
    const float b[3] = { 4.0f, nan, 4.0f };
    CHECK_EQ(dconf::cum_prefix_len(b, 3, dconf::policy_of(401)), 1);   /* a NaN ends the prefix */
    /* the gate at the same threshold on the same logits differs: per-position .5 keeps 3, cumulative .5 keeps 2 */
    CHECK_EQ(dconf::prefix_len(a, 5, dconf::policy_of(50)), 3);
    /* one row's VF1 prefix = the budget form's share of that row at the budget = the count of P_j >= thr */
    int k[1] = { -1 };
    double pn[1];
    for (int v : { 401, 408, 409, 417, 450, 490 }) {
        const int n = dconf::cum_prefix_len(a, 5, dconf::policy_of(v));
        CHECK_EQ(dconf::budget_counts(a, 1, 5, 5, n, k, pn), n);
        CHECK_EQ(k[0], n);
    }
    for (int v : { 401, 417, 450, 499 }) CHECK(fn4::dspark_conf_value_ok(v));
    for (int v : { 400, 500, 2000000417, 2000000450 }) CHECK(!fn4::dspark_conf_value_ok(v));
    CHECK(fn4::dspark_conf_value_ok(1000000417));   /* lever FAC's form of a cutting value */
}

/* Lever VLV form 2 (DRAFTER round 117): the budget goes to the highest cumulative confidences, as a
 * prefix of each row; ties to the earlier position, then the earlier row; a NaN ends its row. */
TEST(budget_counts_take_the_highest_cumulative_confidence) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    /* P: row 0 .881 .776 | row 1 .500 .476 | row 2 .269 .267 */
    const float a[6] = { 2.0f, 2.0f, 0.0f, 3.0f, -1.0f, 5.0f };
    int k[3];
    double pn[3];
    CHECK_EQ(dconf::budget_counts(a, 3, 2, 2, 3, k, pn), 3);
    CHECK(k[0] == 2 && k[1] == 1 && k[2] == 0);
    CHECK_EQ(dconf::budget_counts(a, 3, 2, 2, 4, k, pn), 4);
    CHECK(k[0] == 2 && k[1] == 2 && k[2] == 0);
    CHECK_EQ(dconf::budget_counts(a, 3, 2, 2, 10, k, pn), 6);   /* more budget than candidates */
    CHECK(k[0] == 2 && k[1] == 2 && k[2] == 2);
    CHECK_EQ(dconf::budget_counts(a, 3, 2, 2, 0, k, pn), 0);
    CHECK(k[0] == 0 && k[1] == 0 && k[2] == 0);
    CHECK_EQ(dconf::budget_counts(a, 3, 2, 1, 2, k, pn), 2);    /* one step: row 0 then row 1 */
    CHECK(k[0] == 1 && k[1] == 1 && k[2] == 0);
    CHECK_EQ(dconf::budget_counts(a, 3, 2, 0, 2, k, pn), 0);    /* no steps: nothing to verify */
    /* pitch wider than the steps read */
    const float w[8] = { 0.0f, 0.0f, 9.0f, 9.0f, 1.0f, 1.0f, 9.0f, 9.0f };
    CHECK_EQ(dconf::budget_counts(w, 2, 4, 2, 2, k, pn), 2);
    CHECK(k[0] == 0 && k[1] == 2);
    /* ties: equal rows -> position first, then the earlier row */
    const float t[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    CHECK_EQ(dconf::budget_counts(t, 2, 2, 2, 1, k, pn), 1);
    CHECK(k[0] == 1 && k[1] == 0);
    CHECK_EQ(dconf::budget_counts(t, 2, 2, 2, 3, k, pn), 3);
    CHECK(k[0] == 2 && k[1] == 1);
    /* sigmoid 1.0 in double (logit 40): P equal along the row, still a prefix */
    const float s1[4] = { 40.0f, 40.0f, 40.0f, 40.0f };
    CHECK_EQ(dconf::budget_counts(s1, 2, 2, 2, 3, k, pn), 3);
    CHECK(k[0] == 2 && k[1] == 1);
    /* NaN: row 0 stops after its first position, row 1 at none */
    const float n[4] = { 5.0f, nan, nan, 5.0f };
    CHECK_EQ(dconf::budget_counts(n, 2, 2, 2, 4, k, pn), 1);
    CHECK(k[0] == 1 && k[1] == 0);
    /* -inf: P 0, still a candidate after every positive one */
    const float m[4] = { -std::numeric_limits<float>::infinity(), 0.0f, 0.0f, 0.0f };
    CHECK_EQ(dconf::budget_counts(m, 2, 2, 2, 3, k, pn), 3);
    CHECK(k[0] == 1 && k[1] == 2);
}

/* budget_counts = a sort of every candidate by (P desc, position, row) and its first `budget`, on
 * random planes (rows 1..40, steps 1..6, budgets 0..all + 2); and its host time at served shapes. */
TEST(budget_counts_equal_the_sorted_candidates) {
    uint64_t h = 0x243F6A8885A308D3ull;
    auto rnd = [&]() { h ^= h << 13; h ^= h >> 7; h ^= h << 17; return h; };
    int64_t planes = 0;
    for (int trial = 0; trial < 3000; ++trial) {
        const int rows = 1 + (int)(rnd() % 40), steps = 1 + (int)(rnd() % 6);
        const int64_t pitch = steps + (int64_t)(rnd() % 3);
        std::vector<float> L((size_t)(rows * pitch));
        for (float& x : L) {
            const uint64_t r = rnd() % 1000;
            /* coarse logits so ties happen; a few NaN / large ones */
            x = r < 5 ? std::numeric_limits<float>::quiet_NaN() : r < 15 ? 40.0f : (float)((int)(r % 61) - 30) / 6.0f;
        }
        struct E { double p; int pos, row; };
        std::vector<E> all;
        for (int i = 0; i < rows; ++i) {
            double pj = 1.0;
            for (int j = 0; j < steps; ++j) {
                const float x = L[(size_t)(i * pitch + j)];
                if (std::isnan(x)) break;
                pj *= 1.0 / (1.0 + std::exp(-(double)x));
                all.push_back({ pj, j, i });
            }
        }
        std::sort(all.begin(), all.end(), [](const E& a, const E& b) {
            if (a.p != b.p) return a.p > b.p;
            if (a.pos != b.pos) return a.pos < b.pos;
            return a.row < b.row;
        });
        const int budget = (int)(rnd() % (uint64_t)(rows * steps + 3));
        std::vector<int> want((size_t)rows, 0), k((size_t)rows, -1);
        std::vector<double> pn((size_t)rows);
        for (int e = 0; e < budget && e < (int)all.size(); ++e) ++want[(size_t)all[(size_t)e].row];
        const int got = dconf::budget_counts(L.data(), rows, pitch, steps, budget, k.data(), pn.data());
        CHECK_EQ(got, std::min(budget, (int)all.size()));
        bool same = true, prefix = true;
        for (int i = 0; i < rows; ++i) same = same && k[(size_t)i] == want[(size_t)i];
        /* a prefix: every selected entry's earlier positions are selected (sorted order holds them earlier) */
        for (int e = 0; e < budget && e < (int)all.size(); ++e) prefix = prefix && all[(size_t)e].pos < k[(size_t)all[(size_t)e].row];
        CHECK(same);
        CHECK(prefix);
        ++planes;
    }
    CHECK_EQ(planes, (int64_t)3000);
    /* host time a gate at served shapes (rows x steps, budget = rows): the step path's added cost */
    static const int shapes[5][2] = { { 16, 2 }, { 16, 1 }, { 8, 4 }, { 32, 2 }, { 64, 4 } };
    for (const auto& sh : shapes) {
        const int rows = sh[0], steps = sh[1];
        std::vector<float> L((size_t)(rows * steps));
        for (float& x : L) x = (float)((int)(rnd() % 601) - 300) / 100.0f;
        std::vector<int> k((size_t)rows);
        std::vector<double> pn((size_t)rows);
        const int reps = 20000;
        int64_t sink = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) sink += dconf::budget_counts(L.data(), rows, steps, steps, rows, k.data(), pn.data());
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / reps;
        fprintf(stderr, "    budget_counts %d rows x %d steps, budget %d: %.0f ns a gate (%lld)\n", rows, steps, rows, ns,
                (long long)sink);
        CHECK(ns < 50000.0);
    }
}

/* The JSON's numbers in order after a key, for the checks below. */
static std::string after(const std::string& j, const std::string& key) {
    const size_t at = j.find("\"" + key + "\": ");
    if (at == std::string::npos) return "";
    const size_t s = at + key.size() + 4;
    size_t e = s;
    int depth = 0;
    for (; e < j.size(); ++e) {
        if (j[e] == '[') ++depth;
        if (j[e] == ']') { if (--depth == 0) { ++e; break; } }
        if (depth == 0 && (j[e] == ',' || j[e] == '}')) break;
    }
    return j.substr(s, e - s);
}

TEST(tracker_shadow_follows_the_emitted_tokens) {
    dconf::Tracker t;
    const int32_t alt1[10] = { 10, 11, 12, 13, 14,   20, 21, 22, 23, 24 };
    /* Verify 1: the chain's first draft rejected, the target emitted 20 = branch 1's first token. */
    t.proposed(7, 1, nullptr, 0, alt1, 2, 5, -1);
    const int32_t e1[1] = { 20 };
    t.verified(7, 2, 3, 0, e1, 1);
    /* Verify 2 (a new proposal, its chain took two drafts): 21, 22 continue branch 1, 99 ends it. */
    const int32_t alt2[10] = { 50, 51, 52, 53, 54,   60, 61, 62, 63, 64 };
    t.proposed(7, 2, nullptr, 0, alt2, 2, 5, -1);
    const int32_t e2[3] = { 21, 22, 99 };
    t.verified(7, 3, 3, 2, e2, 3);
    /* Another sequence: the chain took nothing and no branch starts with the target's token. */
    t.proposed(8, 2, nullptr, 0, alt2, 2, 5, -1);
    const int32_t e3[1] = { 77 };
    t.verified(8, 3, 1, 0, e3, 1);
    /* A third: branch 0 matches all five, across two later verifies. */
    t.proposed(9, 3, nullptr, 0, alt1, 2, 5, -1);
    const int32_t e4[1] = { 10 };
    t.verified(9, 4, 2, 0, e4, 1);
    const int32_t e5[2] = { 11, 12 };
    t.verified(9, 5, 0, 0, e5, 2);
    const int32_t e6[3] = { 13, 14, 15 };
    t.verified(9, 6, 0, 0, e6, 3);
    /* A verify that carried no draft: counted apart, no shadow. */
    t.proposed(10, 6, nullptr, 0, alt1, 2, 5, 0);
    const int32_t e7[1] = { 10 };
    t.verified(10, 7, 0, 0, e7, 1);
    const std::string j = t.json();
    CHECK_EQ(after(j, "verifies"), std::string("4"));
    CHECK_EQ(after(j, "chain_accepted"), std::string("2"));
    CHECK_EQ(after(j, "p1_miss"), std::string("3"));
    CHECK_EQ(after(j, "zero_draft"), std::string("1"));
    CHECK_EQ(after(j, "alt_hit"), std::string("[1, 1]"));
    /* branch 1 matched 3 (counts with 2 branches only), branch 0 matched 5 (with 1 or 2) */
    CHECK_EQ(after(j, "gain"), std::string("[[1, 2, 3, 4, 5], [2, 4, 6, 7, 8]]"));
    if (after(j, "gain") != "[[1, 2, 3, 4, 5], [2, 4, 6, 7, 8]]") fprintf(stderr, "    %s\n", j.c_str());
}

TEST(tracker_closes_an_open_branch_when_its_sequence_goes_quiet) {
    dconf::Tracker t;
    const int32_t alt[5] = { 5, 6, 7, 8, 9 };
    t.proposed(3, 10, nullptr, 0, alt, 1, 5, -1);
    const int32_t e[1] = { 5 };
    t.verified(3, 11, 1, 0, e, 1);
    t.purge(11 + 10, 64);
    CHECK_EQ(after(t.json(), "gain"), std::string("[[0, 0, 0, 0, 0]]"));
    t.purge(11 + 65, 64);   /* the request ended: the branch closes where it stood (1 token) */
    CHECK_EQ(after(t.json(), "gain"), std::string("[[1, 1, 1, 1, 1]]"));
}

TEST(tracker_calibration_and_cuts) {
    dconf::Tracker t;
    const float lg[5] = { 2.0f, -1.0f, 0.0f, 3.0f, 3.0f };   /* sigmoid deciles 8, 2, 5, 9, 9 */
    t.proposed(1, 1, lg, 5, nullptr, 0, 0, 3);
    const int32_t e[2] = { 40, 41 };
    t.verified(1, 2, 3, 1, e, 2);   /* position 0 taken, 1 rejected, 2 never reached */
    const std::string j = t.json();
    CHECK_EQ(after(j, "cuts"), std::string("1"));
    CHECK_EQ(after(j, "cut_drafts"), std::string("3"));
    CHECK_EQ(after(j, "cut_hist"), std::string("[0, 0, 0, 1]"));
    CHECK_EQ(after(j, "calib"),
             std::string("[[[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [1, 1], [0, 0]], "
                         "[[0, 0], [0, 0], [1, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]]]"));
    /* a verify with no proposal pending changes nothing */
    t.verified(1, 3, 2, 2, e, 2);
    CHECK_EQ(after(t.json(), "calib"), after(j, "calib"));
}

/* DRAFTER round 116: the joint counts -- every proposed position by its cumulative confidence in twentieths:
 * verified positions (also past the first rejection) with whether the verify took them, then the positions
 * the verify did not carry. */
static std::string joint_of(const int (*e)[4], int n, int deep) {   /* e: {position, twentieth, field 0..2, count} */
    std::string o = "[";
    for (int j = 0; j < deep; ++j) {
        o += j ? ", [" : "[";
        for (int b = 0; b < 20; ++b) {
            long long v[3] = { 0, 0, 0 };
            for (int k = 0; k < n; ++k)
                if (e[k][0] == j && e[k][1] == b) v[e[k][2]] += e[k][3];
            o += (b ? ", [" : "[") + std::to_string(v[0]) + ", " + std::to_string(v[1]) + ", " + std::to_string(v[2]) + "]";
        }
        o += "]";
    }
    return o + "]";
}

TEST(tracker_joint_counts_every_proposed_position) {
    dconf::Tracker t;
    /* sigmoids 0.881, 0.269, 0.5, 0.953, 0.953 -> P 0.881 (17), 0.237 (4), 0.118 (2), 0.113 (2), 0.107 (2) */
    const float lg[5] = { 2.0f, -1.0f, 0.0f, 3.0f, 3.0f };
    t.proposed(1, 1, lg, 5, nullptr, 0, 0, -1);
    const int32_t e[2] = { 40, 41 };
    t.verified(1, 2, 3, 1, e, 2);   /* 3 verified: position 0 taken, 1 and 2 not; 3 and 4 proposed, not verified */
    const int ex1[6][4] = { { 0, 17, 0, 1 }, { 0, 17, 1, 1 }, { 1, 4, 0, 1 }, { 2, 2, 0, 1 }, { 3, 2, 2, 1 }, { 4, 2, 2, 1 } };
    CHECK_EQ(after(t.json(), "joint"), joint_of(ex1, 6, 5));
    /* a verify with no proposal pending changes nothing */
    t.verified(1, 3, 2, 2, e, 2);
    CHECK_EQ(after(t.json(), "joint"), joint_of(ex1, 6, 5));
    /* a second sequence: every draft taken; a NaN logit counts in the lowest twentieth from there on */
    const float lg2[3] = { 4.0f, std::numeric_limits<float>::quiet_NaN(), 4.0f };   /* P 0.982 (19), NaN (0), NaN (0) */
    t.proposed(2, 1, lg2, 3, nullptr, 0, 0, -1);
    const int32_t e2[3] = { 50, 51, 52 };
    t.verified(2, 2, 2, 2, e2, 3);
    const int ex2[11][4] = { { 0, 17, 0, 1 }, { 0, 17, 1, 1 }, { 1, 4, 0, 1 }, { 2, 2, 0, 1 }, { 3, 2, 2, 1 }, { 4, 2, 2, 1 },
                             { 0, 19, 0, 1 }, { 0, 19, 1, 1 }, { 1, 0, 0, 1 }, { 1, 0, 1, 1 }, { 2, 0, 2, 1 } };
    CHECK_EQ(after(t.json(), "joint"), joint_of(ex2, 11, 5));
    /* no logits (the plane off): nothing counted */
    dconf::Tracker u;
    u.proposed(3, 1, nullptr, 0, nullptr, 0, 0, -1);
    u.verified(3, 2, 2, 1, e, 2);
    CHECK_EQ(after(u.json(), "joint"), std::string("[]"));
    /* the calibration beside it is unchanged by the joint counts (tracker_calibration_and_cuts' numbers) */
    CHECK_EQ(after(t.json(), "calib").substr(0, 4), std::string("[[[0"));
}

/* ds41-small: dspark_conf_rows' counts -- a cycle without a bound is not counted. */
TEST(tracker_counts_the_load_gate) {
    dconf::Tracker t;
    t.load_gate(false, false);
    t.load_gate(true, false);
    t.load_gate(true, true);
    t.load_gate(true, true);
    const std::string j = t.json();
    CHECK_EQ(after(j, "rows_bounded"), std::string("3"));
    CHECK_EQ(after(j, "rows_gated"), std::string("2"));
}

/* Lever VLH (DRAFTER round 126): a load-split value 1000 x N + V -- the budget V from N decoded sequences, the reference
 * gate 1 below; any other value is itself; the tracker counts the split cycles and their budget side. */
TEST(load_split_values_and_counts) {
    CHECK(dconf::split_ok(12320));
    CHECK(dconf::split_ok(2300));
    CHECK(dconf::split_ok(64399));
    CHECK(!dconf::split_ok(1320));    /* N 1: no split below one sequence */
    CHECK(!dconf::split_ok(65320));   /* N > 64 */
    CHECK(!dconf::split_ok(12400));   /* V outside 300..399 */
    CHECK(!dconf::split_ok(12299));
    CHECK(!dconf::split_ok(320));
    CHECK(!dconf::split_ok(1));
    bool hi = true;
    CHECK_EQ(dconf::effective(12320, 16, &hi), 320);
    CHECK(hi);
    CHECK_EQ(dconf::effective(12320, 12, &hi), 320);
    CHECK(hi);
    CHECK_EQ(dconf::effective(12320, 11, &hi), 1);
    CHECK(!hi);
    CHECK_EQ(dconf::effective(12320, 1, &hi), 1);
    CHECK(!hi);
    CHECK_EQ(dconf::effective(320, 16, &hi), 320);
    CHECK(!hi);
    CHECK_EQ(dconf::effective(2, 1, &hi), 2);
    CHECK(!hi);
    CHECK_EQ(dconf::effective(0, 16, nullptr), 0);
    CHECK_EQ(dconf::policy_of(dconf::effective(12325, 13, nullptr)).budget10, 25);
    CHECK_EQ(dconf::policy_of(dconf::effective(12325, 3, nullptr)).mode, 1);
    CHECK_EQ(dconf::policy_of(12320).mode, 0);   /* never read raw: the engine resolves it first */
    dconf::Tracker t;
    t.load_split(false, false);
    t.load_split(true, false);
    t.load_split(true, true);
    const std::string j = t.json();
    CHECK_EQ(after(j, "split_cycles"), std::string("2"));
    CHECK_EQ(after(j, "split_hi"), std::string("1"));
}

/* Lever VLH2 (DRAFTER round 128): the two-tier value 10^7 x N2 + 10^5 x (V2 - 300) + 1000 x N1 + V1 -- V2 from N2 decoded
 * sequences, V1 from N1 to N2 - 1, the reference gate 1 below N1; the one-tier forms keep their meaning. */
TEST(load_split_two_tiers) {
    CHECK(dconf::split_ok(122006330));    /* 2.0 from 12, 3.0 from 6 */
    CHECK(dconf::split_ok(30002300));     /* N2 3, V2 300, N1 2, V1 300 */
    CHECK(dconf::split_ok(649963399));    /* the largest: N2 64, V2 399, N1 63, V1 399 */
    CHECK(!dconf::split_ok(122012330));   /* N1 = N2 */
    CHECK(!dconf::split_ok(122013330));   /* N1 > N2 */
    CHECK(!dconf::split_ok(122001330));   /* N1 1 */
    CHECK(!dconf::split_ok(122006400));   /* V1 outside 300..399 */
    CHECK(!dconf::split_ok(122006299));
    CHECK(!dconf::split_ok(652006330));   /* N2 65 */
    CHECK(!dconf::split_ok(20002300));    /* N2 2 leaves no N1 */
    CHECK(!dconf::split_ok(10000000));
    bool hi = false;
    CHECK_EQ(dconf::effective(122006330, 16, &hi), 320);
    CHECK(hi);
    CHECK_EQ(dconf::effective(122006330, 12, &hi), 320);
    CHECK(hi);
    CHECK_EQ(dconf::effective(122006330, 11, &hi), 330);
    CHECK(hi);
    CHECK_EQ(dconf::effective(122006330, 8, &hi), 330);
    CHECK(hi);
    CHECK_EQ(dconf::effective(122006330, 6, &hi), 330);
    CHECK(hi);
    CHECK_EQ(dconf::effective(122006330, 5, &hi), 1);
    CHECK(!hi);
    CHECK_EQ(dconf::effective(122006330, 1, &hi), 1);
    CHECK(!hi);
    CHECK_EQ(dconf::effective(122006330, 0, &hi), 1);
    CHECK(!hi);
    CHECK_EQ(dconf::policy_of(dconf::effective(649963399, 64, nullptr)).budget10, 99);
    CHECK_EQ(dconf::policy_of(dconf::effective(649963399, 63, nullptr)).budget10, 99);
    CHECK_EQ(dconf::policy_of(dconf::effective(30002300, 2, nullptr)).budget10, 0);
    CHECK_EQ(dconf::policy_of(dconf::effective(122006330, 9, nullptr)).mode, 3);
    CHECK_EQ(dconf::policy_of(122006330).mode, 0);   /* never read raw: the engine resolves it first */
    /* the one-tier VLH values keep their meaning */
    CHECK_EQ(dconf::effective(12320, 11, &hi), 1);
    CHECK_EQ(dconf::effective(6330, 8, &hi), 330);
    CHECK(hi);
}

/* Lever VF1L (DRAFTER round 237): dspark_conf_rows = N + 1000 x T -- the low side of a split runs VF1 at T / 100 (dspark_conf
 * 400 + T), the tiers above are unchanged, a value that is not a split ignores it, N keeps its bound; T 0 = today (the gate). */
TEST(vf1l_runs_vf1_on_a_splits_low_side) {
    CHECK(dconf::rows_ok(0));
    CHECK(dconf::rows_ok(64));
    CHECK(dconf::rows_ok(17000));
    CHECK(dconf::rows_ok(17005));
    CHECK(dconf::rows_ok(99064));
    CHECK(!dconf::rows_ok(65));
    CHECK(!dconf::rows_ok(17065));
    CHECK(!dconf::rows_ok(100000));
    CHECK(!dconf::rows_ok(-1));
    CHECK_EQ(dconf::rows_cap(0), 0);
    CHECK_EQ(dconf::rows_cap(5), 5);
    CHECK_EQ(dconf::rows_cap(17000), 0);
    CHECK_EQ(dconf::rows_cap(17005), 5);
    CHECK_EQ(dconf::rows_lo(0), 1);
    CHECK_EQ(dconf::rows_lo(64), 1);
    CHECK_EQ(dconf::rows_lo(17000), 417);
    CHECK_EQ(dconf::rows_lo(17005), 417);
    CHECK_EQ(dconf::rows_lo(99000), 499);
    bool hi = true;
    /* the served two-tier value: VF1 0.17 below 6, 3.0 from 6 to 11, 2.0 from 12 */
    for (int d = 0; d <= 5; ++d) {
        CHECK_EQ(dconf::effective(122006330, d, &hi, dconf::rows_lo(17000)), 417);
        CHECK(!hi);
        CHECK_EQ(dconf::policy_of(dconf::effective(122006330, d, nullptr, 417)).mode, 4);
        /* T 0 = today's gate, byte for byte */
        CHECK_EQ(dconf::effective(122006330, d, &hi, dconf::rows_lo(0)), dconf::effective(122006330, d, &hi));
    }
    for (int d = 6; d <= 11; ++d) {
        CHECK_EQ(dconf::effective(122006330, d, &hi, 417), 330);
        CHECK(hi);
    }
    for (int d = 12; d <= 64; ++d) CHECK_EQ(dconf::effective(122006330, d, &hi, 417), 320);
    CHECK_NEAR(dconf::policy_of(417).thr, 0.17, 1e-12);
    /* the one-tier split */
    CHECK_EQ(dconf::effective(12320, 11, &hi, 425), 425);
    CHECK(!hi);
    CHECK_EQ(dconf::effective(12320, 12, &hi, 425), 320);
    CHECK(hi);
    /* not a split: T does nothing */
    for (int v : { 0, 1, 2, 50, 320, 417 }) CHECK_EQ(dconf::effective(v, 3, &hi, 425), v);
    /* the counter: only low-side VF1 cycles of a split */
    dconf::Tracker t;
    t.load_split(true, false, true);
    t.load_split(true, false, false);
    t.load_split(true, true, true);    /* the budget side: not a VF1 cycle */
    t.load_split(false, false, true);  /* not a split: not counted at all */
    const std::string j = t.json();
    CHECK(j.find("\"split_cycles\": 3") != std::string::npos);
    CHECK(j.find("\"split_hi\": 1") != std::string::npos);
    CHECK(j.find("\"split_vf1\": 1") != std::string::npos);
}

/* Lever FAC (DRAFTER round 189): a cutting value + 10^9 is accepted and stripped to the base value; 0 / 2 + 10^9 and
 * 10^9 + an unknown value are refused. */
TEST(fac_values_strip_to_their_base) {
    for (int v : { 1, 50, 150, 320, 6330, 122006330 }) {
        CHECK(fn4::dspark_conf_value_ok(dconf::kFac + v));
        bool fac = false;
        CHECK_EQ(dconf::fac_strip(dconf::kFac + v, &fac), v);
        CHECK(fac);
        CHECK_EQ(dconf::fac_strip(v, &fac), v);
        CHECK(!fac);
    }
    for (int v : { 0, 2, 3, 400, 999999 }) CHECK(!fn4::dspark_conf_value_ok(dconf::kFac + v));
    CHECK_EQ(dconf::fac_strip(0, nullptr), 0);
    /* the stripped VLH2 value resolves as the plain one */
    CHECK_EQ(dconf::effective(dconf::fac_strip(dconf::kFac + 122006330, nullptr), 16, nullptr), 320);
}

/* Lever FAC: the forced table's logits are the same on every row, so the budget takes whole positions in turn (the
 * even spread a concave table pays most for) and the gate keeps every position whose conditional clears it. Table =
 * the DS golden curve the AgentX starts force (1:1.81, 2:2.43, 3:2.90, 4:3.26, 5:3.51). */
TEST(fac_logits_spread_a_budget_evenly) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const double m[6] = { 0.0, 0.81, 1.43, 1.90, 2.26, 2.51 };
    float l[5];
    dconf::fac_logits(m, 5, l);
    /* the cumulative key along a row = the gain of that draft: .81 .62 .47 .36 .25 */
    double cum = 1.0;
    const double g[5] = { 0.81, 0.62, 0.47, 0.36, 0.25 };
    for (int j = 0; j < 5; ++j) {
        cum *= 1.0 / (1.0 + std::exp(-(double)l[j]));
        CHECK(std::fabs(cum - g[j]) < 1e-6);
    }
    /* 4 rows x 5 positions, pitch 5 */
    std::vector<float> a(20);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 5; ++j) a[(size_t)(i * 5 + j)] = l[j];
    int k[4];
    double pn[4];
    CHECK_EQ(dconf::budget_counts(a.data(), 4, 5, 5, 8, k, pn), 8);
    CHECK(k[0] == 2 && k[1] == 2 && k[2] == 2 && k[3] == 2);
    CHECK(dconf::fac_even(k, 4));
    CHECK_EQ(dconf::budget_counts(a.data(), 4, 5, 5, 10, k, pn), 10);
    CHECK(k[0] == 3 && k[1] == 3 && k[2] == 2 && k[3] == 2);   /* the earlier rows take the odd drafts */
    CHECK(dconf::fac_even(k, 4));
    CHECK_EQ(dconf::budget_counts(a.data(), 4, 5, 5, 30, k, pn), 20);
    CHECK(k[0] == 5 && k[1] == 5 && k[2] == 5 && k[3] == 5);
    /* a row with fewer candidates (NaN at its 2nd position) keeps 1; the rest spread over the others */
    a[(size_t)(1 * 5 + 1)] = nan;
    CHECK_EQ(dconf::budget_counts(a.data(), 4, 5, 5, 10, k, pn), 10);
    CHECK(k[1] == 1 && k[0] + k[2] + k[3] == 9 && k[0] == 3 && k[2] == 3 && k[3] == 3);
    /* the gate: conditionals .81 .765 .758 .766 .694 -> 0.5 keeps all five, 0.75 the first four, 0.8 the first */
    CHECK_EQ(dconf::prefix_len(l, 5, dconf::policy_of(1)), 5);
    CHECK_EQ(dconf::prefix_len(l, 5, dconf::policy_of(75)), 4);
    CHECK_EQ(dconf::prefix_len(l, 5, dconf::policy_of(80)), 1);
    /* a table that is not concave keeps the key flat (positions still in turn); one that stops growing ranks last */
    const double f[4] = { 0.0, 0.5, 1.2, 1.2 };
    float lf[3];
    dconf::fac_logits(f, 3, lf);
    CHECK(lf[1] > 10.0f);    /* g 0.7 >= g 0.5: sigmoid held just under 1 */
    CHECK(lf[2] < -10.0f);   /* g 0: held just above 0 */
    std::vector<float> b(6);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j) b[(size_t)(i * 3 + j)] = lf[j];
    int k2[2];
    double pn2[2];
    CHECK_EQ(dconf::budget_counts(b.data(), 2, 3, 3, 4, k2, pn2), 4);
    CHECK(k2[0] == 2 && k2[1] == 2);
    CHECK_EQ(dconf::budget_counts(b.data(), 2, 3, 3, 5, k2, pn2), 5);
    CHECK(k2[0] == 3 && k2[1] == 2);
    const int u[3] = { 1, 3, 2 };
    CHECK(!dconf::fac_even(u, 3));
}

/* Lever FAC where no plane is read: the rows' adaptive windows re-spread evenly with the same sum (earlier rows take
 * the remainder); a row the scheduler does not hold (-1) is left alone. */
TEST(fac_spread_keeps_the_sum_of_the_windows) {
    int k[5];
    const int w[5] = { 5, 1, 4, 2, 3 };   /* 15 over 5 */
    CHECK_EQ(dconf::fac_spread(w, 5, k), 4);
    CHECK(k[0] == 3 && k[1] == 3 && k[2] == 3 && k[3] == 3 && k[4] == 3);
    const int v[4] = { 5, 5, 0, 3 };      /* 13 over 4 -> 4 3 3 3: the last row keeps its 3 */
    CHECK_EQ(dconf::fac_spread(v, 4, k), 3);
    CHECK(k[0] == 4 && k[1] == 3 && k[2] == 3 && k[3] == 3);
    const int x[4] = { 3, -1, 5, 1 };     /* 9 over the 3 held -> 3 _ 3 3 */
    CHECK_EQ(dconf::fac_spread(x, 4, k), 2);
    CHECK(k[0] == 3 && k[1] == -1 && k[2] == 3 && k[3] == 3);
    const int y[3] = { 2, 2, 3 };         /* already even: 7 -> 3 2 2, two rows move but the sum stays */
    CHECK_EQ(dconf::fac_spread(y, 3, k), 2);
    CHECK(k[0] + k[1] + k[2] == 7 && dconf::fac_even(k, 3));
    const int z[2] = { -1, -1 };
    CHECK_EQ(dconf::fac_spread(z, 2, k), 0);
    CHECK(k[0] == -1 && k[1] == -1);
}

/* Lever VLR (DRAFTER round 217): a BUDGET value + 2 x 10^9 is accepted and strips to its base (before FAC's strip);
 * a gate / observe value + 2 x 10^9 and VLR + FAC are refused. */
TEST(vlr_values_strip_to_their_budget) {
    for (int v : { 300, 320, 399, 6330, 12320, 122006330, 120506330 }) {
        CHECK(fn4::dspark_conf_value_ok(dconf::kReq + v));
        bool req = false, fac = true;
        const int b = dconf::fac_strip(dconf::req_strip(dconf::kReq + v, &req), &fac);
        CHECK_EQ(b, v);
        CHECK(req);
        CHECK(!fac);
        CHECK_EQ(dconf::req_strip(v, &req), v);
        CHECK(!req);
    }
    for (int v : { 0, 1, 2, 50, 101, 150, 400, 999999 }) CHECK(!fn4::dspark_conf_value_ok(dconf::kReq + v));
    CHECK(!fn4::dspark_conf_value_ok(dconf::kReq + 100000000 + 320));   /* not a budget value */
    /* the FAC values keep their meaning (below 2 x 10^9) */
    CHECK(fn4::dspark_conf_value_ok(dconf::kFac + 122006330));
    bool req = true;
    CHECK_EQ(dconf::req_strip(dconf::kFac + 122006330, &req), (int)dconf::kFac + 122006330);
    CHECK(!req);
    /* the stripped VLH2 value resolves as the plain one: 2.0 a sequence from 12 decoded, 3.0 from 6 */
    CHECK_EQ(dconf::effective(dconf::fac_strip(dconf::req_strip(dconf::kReq + 122006330, nullptr), nullptr), 16, nullptr), 320);
    CHECK_EQ(dconf::effective(dconf::fac_strip(dconf::req_strip(dconf::kReq + 122006330, nullptr), nullptr), 8, nullptr), 330);
    CHECK_EQ(dconf::req_bin(0.5), 0);
    CHECK_EQ(dconf::req_bin(0.70), 1);
    CHECK_EQ(dconf::req_bin(1.0), 5);
    CHECK_EQ(dconf::req_bin(1.019), 5);
    CHECK_EQ(dconf::req_bin(1.02), 6);
    CHECK_EQ(dconf::req_bin(9.0), dconf::kReqBins - 1);
}

/* Lever VLR: budget_counts with per-row scales = a sort of every candidate by (P x scale desc, position, row); scale
 * 1.0 everywhere = the plain order; each row's share stays a prefix (random planes as the plain test). */
TEST(vlr_budget_counts_equal_the_scaled_sorted_candidates) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() { h ^= h << 13; h ^= h >> 7; h ^= h << 17; return h; };
    int64_t planes = 0, moved = 0;
    for (int trial = 0; trial < 3000; ++trial) {
        const int rows = 1 + (int)(rnd() % 40), steps = 1 + (int)(rnd() % 6);
        const int64_t pitch = steps + (int64_t)(rnd() % 3);
        std::vector<float> L((size_t)(rows * pitch));
        for (float& x : L) {
            const uint64_t r = rnd() % 1000;
            x = r < 5 ? std::numeric_limits<float>::quiet_NaN() : r < 15 ? 40.0f : (float)((int)(r % 61) - 30) / 6.0f;
        }
        std::vector<double> sc((size_t)rows), one((size_t)rows, 1.0);
        for (double& s : sc) s = dconf::kReqLo + (dconf::kReqHi - dconf::kReqLo) * (double)(rnd() % 9) / 8.0;
        struct E { double p; int pos, row; };
        std::vector<E> all;
        for (int i = 0; i < rows; ++i) {
            double pj = 1.0;
            for (int j = 0; j < steps; ++j) {
                const float x = L[(size_t)(i * pitch + j)];
                if (std::isnan(x)) break;
                pj *= 1.0 / (1.0 + std::exp(-(double)x));
                all.push_back({ pj * sc[(size_t)i], j, i });
            }
        }
        std::sort(all.begin(), all.end(), [](const E& a, const E& b) {
            if (a.p != b.p) return a.p > b.p;
            if (a.pos != b.pos) return a.pos < b.pos;
            return a.row < b.row;
        });
        const int budget = (int)(rnd() % (uint64_t)(rows * steps + 3));
        std::vector<int> want((size_t)rows, 0), k((size_t)rows, -1), k0((size_t)rows, -1), k1((size_t)rows, -1);
        std::vector<double> pn((size_t)rows);
        for (int e = 0; e < budget && e < (int)all.size(); ++e) ++want[(size_t)all[(size_t)e].row];
        const int got = dconf::budget_counts(L.data(), rows, pitch, steps, budget, k.data(), pn.data(), sc.data());
        CHECK_EQ(got, std::min(budget, (int)all.size()));
        bool same = true, prefix = true, plain = true;
        for (int i = 0; i < rows; ++i) same = same && k[(size_t)i] == want[(size_t)i];
        for (int e = 0; e < budget && e < (int)all.size(); ++e) prefix = prefix && all[(size_t)e].pos < k[(size_t)all[(size_t)e].row];
        dconf::budget_counts(L.data(), rows, pitch, steps, budget, k0.data(), pn.data());
        dconf::budget_counts(L.data(), rows, pitch, steps, budget, k1.data(), pn.data(), one.data());
        for (int i = 0; i < rows; ++i) {
            plain = plain && k0[(size_t)i] == k1[(size_t)i];
            if (k[(size_t)i] > k0[(size_t)i]) moved += k[(size_t)i] - k0[(size_t)i];
        }
        CHECK(same);
        CHECK(prefix);
        CHECK(plain);
        ++planes;
    }
    CHECK_EQ(planes, (int64_t)3000);
    CHECK(moved > 0);   /* the scales do move drafts across rows */
    /* a worked case: two rows, P 0.881 / 0.731 at position 0; budget 1 -> row 0 plain, row 1 when row 1's ratio is
     * 1.25 and row 0's 0.9 (0.914 > 0.793) */
    const float a[2] = { 2.0f, 1.0f };
    int kk[2];
    double pp[2];
    const double s[2] = { 0.9, 1.25 };
    CHECK_EQ(dconf::budget_counts(a, 2, 1, 1, 1, kk, pp), 1);
    CHECK(kk[0] == 1 && kk[1] == 0);
    CHECK_EQ(dconf::budget_counts(a, 2, 1, 1, 1, kk, pp, s), 1);
    CHECK(kk[0] == 0 && kk[1] == 1);
}

/* Lever VLR's instrument and ratios: a sequence's rho = (decayed taken + 2) / (decayed sum of P_j on its verified
 * positions + 2); its verifies are counted by its rho class BEFORE the verify; req_ratios clamps; an unknown sequence
 * is 1.0; the json carries jreq. */
TEST(vlr_tracker_ratio_and_instrument) {
    dconf::Tracker t;
    const float lg[2] = { 0.0f, 0.0f };   /* sigmoid 0.5 -> P 0.5 (10), 0.25 (5) */
    const int32_t e[3] = { 7, 8, 9 };
    double r[3];
    const uint64_t ids[3] = { 1, 2, 99 };
    t.proposed(1, 1, lg, 2, nullptr, 0, 0, -1);
    t.verified(1, 2, 2, 2, e, 3);   /* both taken: class of rho (0 + 2) / (0 + 2) = 1.0 -> 5; then t 2, p 0.75 */
    t.req_ratios(ids, 3, r);
    CHECK_EQ(r[0], dconf::kReqHi);   /* 1.4545 clamps to 1.4 */
    CHECK_EQ(r[1], 1.0);             /* no record */
    CHECK_EQ(r[2], 1.0);
    t.proposed(1, 3, lg, 2, nullptr, 0, 0, -1);
    t.verified(1, 4, 1, 0, e, 1);   /* class of 1.4545 -> 10; 1 verified (not taken), 1 not verified */
    /* rho now (0.95 x 2 + 2) / (0.95 x 0.75 + 0.5 + 2) = 3.9 / 3.2125 */
    t.req_ratios(ids, 1, r);
    CHECK(std::fabs(r[0] - 3.9 / 3.2125) < 1e-12);
    /* a sequence the head over-promises: every draft refused, P 0.982 -> rho falls, clamps at 0.6 */
    const float hi[1] = { 4.0f };
    for (int s = 0; s < 40; ++s) {
        t.proposed(2, 10 + 2 * s, hi, 1, nullptr, 0, 0, -1);
        t.verified(2, 11 + 2 * s, 1, 0, e, 1);
    }
    t.req_ratios(ids, 2, r);
    CHECK_EQ(r[1], dconf::kReqLo);
    const std::string j = t.json();
    CHECK(j.find("\"jreq\": {\"decay\": 0.95, \"prior\": 2, \"lo\": 0.6, \"hi\": 1.4, \"cycles\": 0, \"moved\": 0") !=
          std::string::npos);
    /* class 5 (rho 1.0): seq 1's first verify (twentieths 10, 5 taken) + seq 2's first (19, refused); class 10 (rho
     * 1.45): seq 1's second (10 verified refused, 5 not verified); class 0: seq 2's other 39 (rho 0.67, 0.51, ...) */
    std::string want = "[";
    for (int cl = 0; cl < dconf::kReqBins; ++cl) {
        want += cl ? ", [" : "[";
        for (int b = 0; b < 20; ++b) {
            long long v[3] = { 0, 0, 0 };
            if (cl == 5 && (b == 10 || b == 5)) { v[0] = 1; v[1] = 1; }
            if (cl == 5 && b == 19) v[0] = 1;
            if (cl == 10 && b == 10) v[0] = 1;
            if (cl == 10 && b == 5) v[2] = 1;
            if (cl == 0 && b == 19) v[0] = 39;
            want += (b ? ", [" : "[") + std::to_string(v[0]) + ", " + std::to_string(v[1]) + ", " + std::to_string(v[2]) + "]";
        }
        want += "]";
    }
    CHECK_EQ(after(j, "c"), want + "]");
    t.req_cycle(3);
    t.req_cycle(0);
    CHECK(t.json().find("\"cycles\": 2, \"moved\": 3") != std::string::npos);
    /* host time of a VLR budget cycle at served shapes (engine_draft conf_gate: req_ratios over the rows, the plain order
     * counted, the scaled order, req_cycle) against the plain cycle alone; a tracker holding 64 sequences */
    {
        dconf::Tracker u;
        for (uint64_t s = 1; s <= 64; ++s) {
            u.proposed(s, 1, lg, 2, nullptr, 0, 0, -1);
            u.verified(s, 2, 2, (int)(s % 3), e, 3);
        }
        uint64_t hh = 0x2545F4914F6CDD1Dull;
        static const int shapes[3][2] = { { 16, 2 }, { 32, 2 }, { 8, 4 } };
        for (const auto& sh : shapes) {
            const int rows = sh[0], steps = sh[1];
            std::vector<float> L((size_t)(rows * steps));
            for (float& x : L) { hh ^= hh << 13; hh ^= hh >> 7; hh ^= hh << 17; x = (float)((int)(hh % 601) - 300) / 100.0f; }
            std::vector<uint64_t> id((size_t)rows);
            for (int i = 0; i < rows; ++i) id[(size_t)i] = 1 + (uint64_t)i * 2;
            std::vector<int> k((size_t)rows), k0((size_t)rows);
            std::vector<double> pn((size_t)rows), sc((size_t)rows);
            const int reps = 20000;
            int64_t sink = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) sink += dconf::budget_counts(L.data(), rows, steps, steps, rows * 2, k.data(), pn.data());
            auto t1 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                u.req_ratios(id.data(), rows, sc.data());
                dconf::budget_counts(L.data(), rows, steps, steps, rows * 2, k0.data(), pn.data());
                sink += dconf::budget_counts(L.data(), rows, steps, steps, rows * 2, k.data(), pn.data(), sc.data());
                u.req_cycle(0);
            }
            auto t2 = std::chrono::steady_clock::now();
            const double a = std::chrono::duration<double, std::nano>(t1 - t0).count() / reps;
            const double b = std::chrono::duration<double, std::nano>(t2 - t1).count() / reps;
            fprintf(stderr, "    VLR cycle %d rows x %d steps, budget %d: plain %.0f ns, VLR %.0f ns (+%.0f ns) (%lld)\n", rows,
                    steps, rows * 2, a, b, b - a, (long long)sink);
        }
    }
    /* the joint beside it is unchanged by the instrument: seq 1's positions as tracker_joint counts them */
    CHECK_EQ(after(t.json(), "joint").substr(0, 2), std::string("[["));
}

/* Levers VLP / VLX (DRAFTER round 218): dspark_vl = M + 100 x R reads as its parts. */
TEST(vl_values_read_as_their_parts) {
    CHECK(!dconf::vl_mode(0).vlp && !dconf::vl_mode(0).vlx);
    CHECK(!dconf::vl_mode(-1).vlp);
    CHECK(dconf::vl_mode(1).vlp && !dconf::vl_mode(1).vlx && dconf::vl_mode(1).rows_cap == 0);
    CHECK(!dconf::vl_mode(2).vlp && dconf::vl_mode(2).vlx && dconf::vl_mode(2).rows_cap == 0);
    CHECK(dconf::vl_mode(4803).vlp && dconf::vl_mode(4803).vlx && dconf::vl_mode(4803).rows_cap == 48);
    CHECK(!dconf::vl_mode(3202).vlp && dconf::vl_mode(3202).rows_cap == 32);
    /* lever MXD (DRAFTER round 225): + 10^6 x T */
    CHECK(dconf::vl_mode(4803).mxd == 0 && dconf::vl_mode(0).mxd == 0);
    CHECK(dconf::vl_mode(15000000).mxd == 15 && !dconf::vl_mode(15000000).vlp && !dconf::vl_mode(15000000).vlx &&
          dconf::vl_mode(15000000).rows_cap == 0);
    CHECK(dconf::vl_mode(15004803).mxd == 15 && dconf::vl_mode(15004803).vlp && dconf::vl_mode(15004803).vlx &&
          dconf::vl_mode(15004803).rows_cap == 48);
    CHECK(dconf::vl_mode(99000001).mxd == 99 && dconf::vl_mode(99000001).vlp && !dconf::vl_mode(99000001).vlx);
}

/* budget_keys without a table = budget_counts' own products: budget_counts_keys over them gives budget_counts' counts on
 * 3,000 random planes (NaN ends, scales or none); with the EMPTY tracker's table (the twentieths' midpoints) the order is
 * the plain one too (c_j(P) = P + the tie term), and every key plane is non-increasing along its row. */
TEST(vl_keys_equal_the_plain_merge) {
    uint64_t h = 0x243F6A8885A308D3ull;
    auto rnd = [&]() { h ^= h << 13; h ^= h >> 7; h ^= h << 17; return h; };
    dconf::Tracker t0;
    std::vector<double> mid(6 * 20);
    t0.vlp_table(6, mid.data());
    for (int b = 0; b < 20; ++b) CHECK(std::fabs(mid[(size_t)b] - (b + 0.5) / 20.0) < 1e-15);
    int64_t planes = 0, diff_plain = 0, diff_mid = 0, rising = 0;
    for (int trial = 0; trial < 3000; ++trial) {
        const int rows = 1 + (int)(rnd() % 40), steps = 1 + (int)(rnd() % 6);
        const int64_t pitch = steps + (int64_t)(rnd() % 3);
        std::vector<float> L((size_t)(rows * pitch));
        for (float& x : L) {
            const uint64_t r = rnd() % 1000;
            x = r < 5 ? std::numeric_limits<float>::quiet_NaN() : r < 15 ? 40.0f : (float)((int)(r % 61) - 30) / 6.0f;
        }
        std::vector<double> sc((size_t)rows);
        for (double& v : sc) v = dconf::kReqLo + (dconf::kReqHi - dconf::kReqLo) * (double)(rnd() % 9) / 8.0;
        const bool use_sc = trial % 2 == 1;
        const int budget = (int)(rnd() % (uint64_t)(rows * steps + 3));
        std::vector<int> k0((size_t)rows), k1((size_t)rows), k2((size_t)rows);
        std::vector<double> pn((size_t)rows), keys((size_t)(rows * steps)), keym((size_t)(rows * steps));
        const int g0 = dconf::budget_counts(L.data(), rows, pitch, steps, budget, k0.data(), pn.data(), use_sc ? sc.data() : nullptr);
        dconf::budget_keys(L.data(), rows, pitch, steps, use_sc ? sc.data() : nullptr, nullptr, keys.data());
        const int g1 = dconf::budget_counts_keys(keys.data(), rows, steps, budget, k1.data(), pn.data());
        dconf::budget_keys(L.data(), rows, pitch, steps, use_sc ? sc.data() : nullptr, mid.data(), keym.data());
        const int g2 = dconf::budget_counts_keys(keym.data(), rows, steps, budget, k2.data(), pn.data());
        CHECK_EQ(g0, g1);
        CHECK_EQ(g0, g2);
        for (int i = 0; i < rows; ++i) {
            diff_plain += k0[(size_t)i] != k1[(size_t)i];
            diff_mid += k0[(size_t)i] != k2[(size_t)i];
            for (int j = 1; j < steps; ++j) {
                const double a = keym[(size_t)(i * steps + j - 1)], b = keym[(size_t)(i * steps + j)];
                if (b >= 0.0 && b > a) ++rising;
            }
        }
        ++planes;
    }
    CHECK_EQ(planes, (int64_t)3000);
    CHECK_EQ(diff_plain, (int64_t)0);
    /* the midpoints' table: the same order but where two products sit within a few ulps (the interpolation may merge them
     * into a tie, broken by position then row) */
    fprintf(stderr, "    VLP on the empty table: %lld of the planes' rows differ from the plain order\n", (long long)diff_mid);
    CHECK(diff_mid * 1000 <= planes * 20);
    CHECK_EQ(rising, (int64_t)0);
    /* cal_key: the midpoints' table is the identity (+ the tie term); a table's flat stretch keeps the order by p */
    CHECK(std::fabs(dconf::cal_key(mid.data(), 0.4) - 0.4 * (1.0 + dconf::kVlTie)) < 1e-12);
    CHECK(std::fabs(dconf::cal_key(mid.data(), 0.01) - 0.01 * (1.0 + dconf::kVlTie)) < 1e-12);
    CHECK(dconf::cal_key(mid.data(), 0.99) > dconf::cal_key(mid.data(), 0.98));
    CHECK_EQ(dconf::cal_key(mid.data(), 0.0), 0.0);
}

/* Lever VLP: the table follows a position's own acceptance -- position 1 (the second draft) taken MORE often than its P_j
 * says (the deep positions' pessimism, vlrecal.py: taken / sum P 1.11-1.19 at positions 4-5) lifts its table above the
 * midpoints, position 0 taken LESS often lowers it; the table never falls along P_j (isotonic); a budget then moves a draft to
 * the under-promised position; the counts halve every kVlpHalf verified positions; the json carries the table. */
TEST(vlp_table_follows_each_positions_acceptance) {
    dconf::Tracker t;
    const int32_t e[3] = { 7, 8, 9 };
    /* logits 0, 0: P_0 = 0.5 (twentieth 10), P_1 = 0.25 (twentieth 5). Seq s verifies both: position 0 taken 40 %, position 1
     * taken whenever 0 was (100 % of those: 40 % of all) -> c_0(0.5) ~ 0.4 < 0.5, c_1(0.25) ~ 0.4 > 0.25 */
    const float lg[2] = { 0.0f, 0.0f };
    for (int s = 0; s < 2000; ++s) {
        t.proposed(1 + (uint64_t)s, 1, lg, 2, nullptr, 0, 0, -1);
        t.verified(1 + (uint64_t)s, 2, 2, s % 5 < 2 ? 2 : 0, e, 3);
    }
    std::vector<double> tab(2 * 20);
    t.vlp_table(2, tab.data());
    for (int j = 0; j < 2; ++j)
        for (int b = 1; b < 20; ++b) CHECK(tab[(size_t)(j * 20 + b)] >= tab[(size_t)(j * 20 + b - 1)]);
    /* at the twentieths' midpoints: position 0's twentieth 10 measured 0.40 (pooled with 8-9, isotonic), position 1's
     * twentieth 5 measured 0.40 (pooled with 6-7) */
    const double c0 = dconf::cal_key(tab.data(), 0.525), c1 = dconf::cal_key(tab.data() + 20, 0.275);
    fprintf(stderr, "    VLP table: c_0(0.525) %.4f, c_1(0.275) %.4f\n", c0, c1);
    CHECK(c0 < 0.45 && c0 > 0.35);
    CHECK(c1 > 0.35 && c1 < 0.45);
    /* a draft MOVES to the under-promised position: row A (2.0, -0.79) = P 0.881, 0.275; row B (-0.62, 0) = P 0.350, 0.175.
     * Budget 2, plain: A's 0.881, then B's 0.350 over A's 0.275 -> {1, 1}; calibrated: A's c_1(0.275) ~ 0.397 over B's
     * c_0(0.350) = 0.350 (position 0's table is the midpoints there) -> {2, 0} */
    const float two[4] = { 2.0f, -0.79f, -0.62f, 0.0f };
    int k[2];
    double pn[2], keys[4];
    CHECK_EQ(dconf::budget_counts(two, 2, 2, 2, 2, k, pn), 2);
    CHECK(k[0] == 1 && k[1] == 1);
    dconf::budget_keys(two, 2, 2, 2, nullptr, tab.data(), keys);
    CHECK(keys[1] <= keys[0] && keys[3] <= keys[2]);
    fprintf(stderr, "    VLP keys: A %.4f %.4f, B %.4f %.4f\n", keys[0], keys[1], keys[2], keys[3]);
    CHECK_EQ(dconf::budget_counts_keys(keys, 2, 2, 2, k, pn), 2);
    CHECK(k[0] == 2 && k[1] == 0);
    const std::string j = t.json();
    CHECK(j.find("\"vl\": {\"prior\": 32, \"half\": 65536, \"halvings\": 0, \"ver\": [2000, 2000]") != std::string::npos);
    /* the halving: 65,536 added positions -> every count x 0.5 (the table's rates unchanged, its weight halved) */
    for (int s = 0; s < 32000; ++s) {
        t.proposed(5000 + (uint64_t)s, 3, lg, 2, nullptr, 0, 0, -1);
        t.verified(5000 + (uint64_t)s, 4, 2, s % 5 < 2 ? 2 : 0, e, 3);
    }
    /* 4,000 + 2 x 30,768 = 65,536 added -> 32,768 halved to 16,384, then 1,232 more verifies -> 17,616 */
    CHECK(t.json().find("\"halvings\": 1, \"ver\": [1.762e+04, 1.762e+04]") != std::string::npos);
}

/* Lever VLX: the pooled threshold -- the first kVlxWarm rows run the plain budget; then a cycle takes the candidates over ONE
 * threshold pooled over the recent cycles, V drafts a row on the mean (the realised mean fed back), more where its keys are
 * high, fewer where they are low; the cap holds; the json counts it. */
TEST(vlx_pools_one_threshold_over_the_cycles) {
    dconf::Tracker t;
    uint64_t h = 0x13198A2E03707344ull;
    auto rnd = [&]() { h ^= h << 13; h ^= h >> 7; h ^= h << 17; return h; };
    const int rows = 8, steps = 5;
    const double v = 3.0;
    const int plain = (int)(rows * v);
    std::vector<double> keys((size_t)(rows * steps));
    int64_t warm = 0, drafts = 0, cycles = 0, over = 0, under = 0, capped_seen = 0, rows_sum = 0, cdrafts = 0, crows = 0;
    for (int c = 0; c < 4000; ++c) {
        /* a cycle's level: some cycles confident (P_0 ~ 0.95), some not (~0.5); each row's keys fall along it */
        const double lvl = c % 3 == 0 ? 0.95 : c % 3 == 1 ? 0.75 : 0.5;
        for (int i = 0; i < rows; ++i) {
            double p = lvl * (0.9 + 0.1 * (double)(rnd() % 100) / 100.0);
            for (int j = 0; j < steps; ++j) {
                keys[(size_t)(i * steps + j)] = p;
                p *= lvl * (0.85 + 0.15 * (double)(rnd() % 100) / 100.0);
            }
        }
        const int cap = c >= 3000 ? 28 : rows * steps;   /* the last 1,000 cycles: R = 36 rows -> 28 drafts */
        const int b = t.vlx_budget(keys.data(), rows, steps, v, cap, plain);
        CHECK(b <= cap);
        if (c < 32) {   /* 8 rows a cycle: the first 32 cycles pool 256 rows (decayed: a few more) */
            if (b == plain) ++warm;
            continue;
        }
        if (c >= 500 && c < 3000) {
            drafts += b;
            rows_sum += rows;
            ++cycles;
            if (c % 3 == 0 && b > plain) ++over;
            if (c % 3 == 2 && b < plain) ++under;
        }
        if (c >= 3000 && b == cap) ++capped_seen;
        if (c >= 3300) { cdrafts += b; crows += rows; }
    }
    const double mean = (double)drafts / (double)rows_sum, cmean = (double)cdrafts / (double)crows;
    fprintf(stderr, "    VLX: warm-up cycles at the plain budget %lld of 32, mean %.3f drafts a row (V 3.0) over %lld cycles, "
            "confident cycles over the plain %lld, weak under %lld, cap-bound %lld of 1000, mean under the cap %.3f\n", (long long)warm,
            mean, (long long)cycles, (long long)over, (long long)under, (long long)capped_seen, cmean);
    CHECK_EQ(warm, (int64_t)32);
    CHECK(std::fabs(mean - v) < 0.05 * v);
    CHECK(over > 700);
    CHECK(under > 700);
    CHECK(capped_seen > 0);
    /* the integral keeps V on the mean where the cap binds (a proportional feedback left 2.17 at V 2.5 under a 24-draft cap) */
    CHECK(std::fabs(cmean - v) < 0.03 * v);
    const std::string j = t.json();
    CHECK(j.find("\"vlx\": {\"decay\": 0.99, \"bins\": 1024, \"cycles\": 4000") != std::string::npos);
    t.vl_cycle(true, true, 5, 30, 24);
    t.vl_cycle(true, false, 1, 24, 24);
    const std::string j2 = t.json();
    CHECK(j2.find("\"vlp_cycles\": 2, \"vlx_cycles\": 1, \"moved\": 6, \"drafts\": 54, \"plain\": 48") != std::string::npos);
    CHECK(j2.find("\"dhist\": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]") != std::string::npos);
    /* host time of a VLP + VLX budget cycle at served shapes (engine_draft conf_gate: plain counts, the table, the keys, the
     * pooled budget, the merge, vl_cycle) against the plain cycle alone */
    {
        uint64_t hh = 0x2545F4914F6CDD1Dull;
        static const int shapes[3][2] = { { 16, 2 }, { 32, 2 }, { 8, 4 } };
        for (const auto& sh : shapes) {
            const int r = sh[0], st = sh[1];
            std::vector<float> L((size_t)(r * st));
            for (float& x : L) { hh ^= hh << 13; hh ^= hh >> 7; hh ^= hh << 17; x = (float)((int)(hh % 601) - 300) / 100.0f; }
            std::vector<int> k((size_t)r), k0((size_t)r);
            std::vector<double> pn((size_t)r), kk((size_t)(r * st)), cal((size_t)(st * 20));
            const int reps = 20000;
            int64_t sink = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (int q = 0; q < reps; ++q) sink += dconf::budget_counts(L.data(), r, st, st, r * 2, k.data(), pn.data());
            auto t1 = std::chrono::steady_clock::now();
            for (int q = 0; q < reps; ++q) {
                dconf::budget_counts(L.data(), r, st, st, r * 2, k0.data(), pn.data());
                t.vlp_table(st, cal.data());
                dconf::budget_keys(L.data(), r, st, st, nullptr, cal.data(), kk.data());
                const int b = t.vlx_budget(kk.data(), r, st, 2.0, r * st, r * 2);
                sink += dconf::budget_counts_keys(kk.data(), r, st, b, k.data(), pn.data());
                t.vl_cycle(true, true, 0, b, r * 2);
            }
            auto t2 = std::chrono::steady_clock::now();
            const double a = std::chrono::duration<double, std::nano>(t1 - t0).count() / reps;
            const double b = std::chrono::duration<double, std::nano>(t2 - t1).count() / reps;
            fprintf(stderr, "    VLP + VLX cycle %d rows x %d steps: plain %.0f ns, VLP + VLX %.0f ns (+%.0f ns) (%lld)\n", r, st,
                    a, b, b - a, (long long)sink);
        }
    }
}

RAD_TEST_MAIN()
