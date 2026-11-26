/* tests/ds41_pmm_test.cpp -- tp8 loop D149 (DECODE round 121): the routed-MoE passes of deepseek41's segmented step
 * (arch/deepseek41/ds41_pmm_plan.h), host arithmetic only.
 *
 *   1. Without lever PMT the plan is the loop step_bi ran before (copied below as `old_loop`, ds41-m1xo2-arch f5aa8d89): the same
 *      passes, rows and twin rows for ds41_bi 2 / 4 / 6 (pieces), 5 (whole decode) and 7 (PMM) over random segment lists.
 *   2. With PMT (ds41_bi 7 + 16) the passes are PMM's wherever the joined segments share one twin decision, and every prompt row
 *      gets the shared arm's twin exactly when its segment alone (ds41_bi 6) would, in the same GEMM band: a joined pass's rows
 *      run the twin's tiled band (> kTwinNarrowM rows), as each of its segments alone does (each >= kPmmMin = 128). That is what
 *      makes PMT exact against ds41_bi 6 (rule A): gemm_i8a8_tiled is row-invariant over any sub-range and quant_act_i8g works
 *      per (row, 128 columns) (r4d_emu test_ds41tw); decode rows are never joined and keep their pieces.
 *   3. Controls that must fail: a plan that joins segments of different twin decisions (the row floor above one of them), and
 *      PMM's old joined pass (pf 0) read as PMT's -- both make a prompt row's twin decision depend on its company.
 *   4. The cells the D149 hand-over names: three ~1k newcomers of a batched BG step = ONE pass (2 joins) under 7 and 23, three
 *      passes under 6; a cold chunk alone = one pass under every value; a decode segment beside them keeps its pieces. */
#include "rad_test.h"

#include "../arch/deepseek41/ds41_pmm_plan.h"
#include "../arch/deepseek41/ds41_psk_cone.h"

#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kPmmMin = 128, kBiMoe = 16, kWhole = (int64_t)1 << 40;

/* step_bi's loop before D149, word for word but for the names (deepseek41.cpp, ds41-m1xo2-arch f5aa8d89) */
void old_loop(const std::vector<ds41pmm::Seg>& sg, int64_t piece, bool pmm, std::vector<std::pair<int64_t, int64_t>>& passes,
              std::vector<int64_t>& pass_pf, int64_t* merged_out) {
    passes.clear();
    pass_pf.clear();
    bool prev_pf = false;
    int64_t merged = 0;
    for (const ds41pmm::Seg& s : sg) {
        const bool pf = !s.dec && s.n >= kPmmMin;
        if (pmm && pf && prev_pf && passes.back().first + passes.back().second == s.r0) {
            passes.back().second += s.n;
            pass_pf.back() = 0;
            ++merged;
            continue;
        }
        prev_pf = pf;
        if (!s.dec || s.n <= piece) {
            passes.emplace_back(s.r0, s.n);
            pass_pf.push_back(s.dec ? 0 : s.n);
            continue;
        }
        for (int64_t a = 0; a < s.n; a += piece) {
            passes.emplace_back(s.r0 + a, std::min(piece, s.n - a));
            pass_pf.push_back(0);
        }
    }
    *merged_out = merged;
}

/* a step's segments: decode rows and prompts in a random order, consecutive or with gaps (a PSK-cut layer's cone rows) */
std::vector<ds41pmm::Seg> random_step(std::mt19937& g, bool gaps) {
    std::vector<ds41pmm::Seg> sg;
    const int n = 1 + (int)(g() % 6);
    int64_t r = 0;
    for (int i = 0; i < n; ++i) {
        ds41pmm::Seg s;
        s.dec = g() % 3 == 0;
        const int64_t sizes[] = { 1, 7, 16, 17, 48, 63, 64, 65, 127, 128, 129, 160, 300, 1036, 1441, 2048, 4096 };
        s.n = sizes[g() % (sizeof sizes / sizeof sizes[0])];
        if (gaps && g() % 3 == 0) r += 1 + (int64_t)(g() % 200);
        s.r0 = r;
        r += s.n;
        sg.push_back(s);
    }
    return sg;
}

/* the twin decision a prompt segment gets alone (ds41_bi 6: its own pass, TwinScope(true, n)) and its GEMM band */
struct TwinUse {
    bool twin = false;
    int band = -1;
};
TwinUse alone(const ds41pmm::Seg& s, int64_t twin_rows) {
    TwinUse u;
    if (s.dec) return u;
    u.twin = s.n >= twin_rows;
    u.band = ds41cone::twin_band(s.n);
    return u;
}
/* what a row of segment `s` gets in plan `ps` (the pass holding its rows): TwinScope(pf > 0, pf), the launch's rows = pass n */
TwinUse in_plan(const std::vector<ds41pmm::Pass>& ps, const ds41pmm::Seg& s, int64_t twin_rows) {
    TwinUse u;
    for (const ds41pmm::Pass& p : ps)
        if (s.r0 >= p.r0 && s.r0 < p.r0 + p.n) {
            u.twin = p.pf > 0 && p.pf >= twin_rows;
            u.band = ds41cone::twin_band(p.n);
            return u;
        }
    return u;
}

TEST(pmm_plan_without_pmt_is_the_old_loop_for_every_ds41_bi_value) {
    std::mt19937 g(149);
    int steps = 0, joins = 0;
    for (int it = 0; it < 20000; ++it) {
        const auto sg = random_step(g, it % 2 == 1);
        for (int v : { 2, 4, 5, 6, 7 }) {
            const int64_t piece = (v == 2 || v == 4 || v == 6 || v == 7) ? kBiMoe : kWhole;
            const bool pmm = v == 7;
            std::vector<std::pair<int64_t, int64_t>> op;
            std::vector<int64_t> opf;
            int64_t om = 0;
            old_loop(sg, piece, pmm, op, opf, &om);
            for (int64_t tr : { (int64_t)1, (int64_t)160, (int64_t)1000 }) {
                std::vector<ds41pmm::Pass> np;
                const int64_t nm = ds41pmm::plan(sg, piece, pmm, false, kPmmMin, tr, np);
                CHECK_EQ(nm, om);
                CHECK_EQ(np.size(), op.size());
                for (size_t i = 0; i < std::min(np.size(), op.size()); ++i) {
                    CHECK_EQ(np[i].r0, op[i].first);
                    CHECK_EQ(np[i].n, op[i].second);
                    CHECK_EQ(np[i].pf, opf[i]);
                }
            }
            ++steps;
            joins += (int)om;
        }
    }
    CHECK(joins > 1000);   /* the random steps exercise PMM's joins */
    std::printf("  %d plans, %d PMM joins: the plan without PMT = the old loop\n", steps, joins);
}

TEST(pmt_keeps_every_prompt_rows_twin_decision_and_band_of_its_segment_alone) {
    std::mt19937 g(1490);
    int steps = 0, joined = 0, joined_twin = 0, split_by_floor = 0;
    for (int it = 0; it < 20000; ++it) {
        const auto sg = random_step(g, it % 2 == 1);
        for (int64_t tr : { (int64_t)1, (int64_t)64, (int64_t)160, (int64_t)1000, (int64_t)5000 }) {
            std::vector<ds41pmm::Pass> pmm, pmt;
            const int64_t m7 = ds41pmm::plan(sg, kBiMoe, true, false, kPmmMin, tr, pmm);
            const int64_t m23 = ds41pmm::plan(sg, kBiMoe, true, true, kPmmMin, tr, pmt);
            CHECK(m23 <= m7);
            if (m23 < m7) ++split_by_floor;
            /* every row in exactly one pass, in issue order, the same rows as PMM's */
            int64_t rows7 = 0, rows23 = 0;
            for (const auto& p : pmm) rows7 += p.n;
            for (const auto& p : pmt) rows23 += p.n;
            CHECK_EQ(rows23, rows7);
            for (size_t i = 1; i < pmt.size(); ++i) CHECK(pmt[i].r0 >= pmt[i - 1].r0 + pmt[i - 1].n);
            for (const ds41pmm::Seg& s : sg) {
                if (s.dec) {   /* decode rows: never joined, never a twin */
                    const TwinUse u = in_plan(pmt, s, tr);
                    CHECK(!u.twin);
                    for (const auto& p : pmt)
                        if (s.r0 >= p.r0 && s.r0 < p.r0 + p.n) {
                            CHECK_EQ(p.segs, 1);
                            CHECK(p.n <= kBiMoe || p.n == s.n);
                        }
                    continue;
                }
                const TwinUse a = alone(s, tr), j = in_plan(pmt, s, tr);
                CHECK_EQ(j.twin, a.twin);
                if (a.twin) CHECK_EQ(j.band, a.band);   /* the twin's bytes: the same band (tiled: rows are their own) */
            }
            for (const auto& p : pmt)
                if (p.segs > 1) {
                    ++joined;
                    CHECK(p.pf >= kPmmMin);
                    CHECK(p.n > ds41cone::kTwinNarrowM);
                    if (p.pf >= tr) ++joined_twin;
                }
            ++steps;
        }
    }
    CHECK(joined > 1000);
    CHECK(joined_twin > 1000);
    CHECK(split_by_floor > 0);   /* the row floor between two joined sizes splits the join */
    std::printf("  %d plans: %d joined passes (%d with the twin), %d plans where the floor split a join; every prompt row's "
                "twin decision and band = its segment alone\n", steps, joined, joined_twin, split_by_floor);
}

TEST(pmt_controls_that_must_fail) {
    /* (a) PMM's joined pass read as PMT's: pf 0 drops a twin the segments alone take */
    {
        const std::vector<ds41pmm::Seg> sg{ { 0, 1036, false }, { 1036, 914, false } };
        std::vector<ds41pmm::Pass> p;
        ds41pmm::plan(sg, kBiMoe, true, false, kPmmMin, 1, p);
        CHECK_EQ(p.size(), (size_t)1);
        int differ = 0;
        for (const auto& s : sg) differ += in_plan(p, s, 1).twin != alone(s, 1).twin;
        CHECK_EQ(differ, 2);   /* the control fails: both rows lose the twin they take alone */
    }
    /* (b) a join across the row floor (the plan without PMT's same-decision rule, floor 1000): one segment alone takes the
     *     twin, the other not -- a joined pass cannot give both */
    {
        const std::vector<ds41pmm::Seg> sg{ { 0, 1441, false }, { 1441, 300, false } };
        std::vector<ds41pmm::Pass> joined{ { 0, 1741, 300, 2 } }, keep;
        int differ = 0;
        for (const auto& s : sg) differ += in_plan(joined, s, 1000).twin != alone(s, 1000).twin;
        CHECK_EQ(differ, 1);
        ds41pmm::plan(sg, kBiMoe, true, true, kPmmMin, 1000, keep);
        CHECK_EQ(keep.size(), (size_t)2);   /* PMT does not join them */
        int ok = 0;
        for (const auto& s : sg) ok += in_plan(keep, s, 1000).twin == alone(s, 1000).twin;
        CHECK_EQ(ok, 2);
    }
}

TEST(pmt_the_hand_over_cells) {
    /* a batched BG step of three newcomers (START 39's c32-g: 3 newcomers, 3,105-3,656 rows) */
    const std::vector<ds41pmm::Seg> bg{ { 0, 1036, false }, { 1036, 1091, false }, { 2127, 1018, false } };
    std::vector<ds41pmm::Pass> p6, p7, p23;
    CHECK_EQ(ds41pmm::plan(bg, kBiMoe, false, false, kPmmMin, 1, p6), 0);
    CHECK_EQ(p6.size(), (size_t)3);
    CHECK_EQ(ds41pmm::plan(bg, kBiMoe, true, false, kPmmMin, 1, p7), 2);
    CHECK_EQ(p7.size(), (size_t)1);
    CHECK_EQ(p7[0].pf, 0);   /* PMM: the joined pass takes no twin (and 7 holds the shared twin off everywhere) */
    CHECK_EQ(ds41pmm::plan(bg, kBiMoe, true, true, kPmmMin, 1, p23), 2);
    CHECK_EQ(p23.size(), (size_t)1);
    CHECK_EQ(p23[0].n, 3145);
    CHECK_EQ(p23[0].pf, 1018);   /* PMT: the twin, rows 3,145 in the tiled band */
    CHECK_EQ(p23[0].segs, 3);
    /* a cold prompt's chunk alone: one pass, its rows, the twin -- under every value */
    const std::vector<ds41pmm::Seg> cold{ { 0, 4096, false } };
    for (bool pmm : { false, true })
        for (bool keep : { false, true }) {
            std::vector<ds41pmm::Pass> p;
            CHECK_EQ(ds41pmm::plan(cold, kBiMoe, pmm, keep, kPmmMin, 1, p), 0);
            CHECK_EQ(p.size(), (size_t)1);
            CHECK_EQ(p[0].pf, 4096);
        }
    /* a mixed step: 24 decode rows (pieces of 16), then two prompts of 160 and 1,441 rows (joined), then a short prompt of 48
     * rows (alone: below kPmmMin) */
    const std::vector<ds41pmm::Seg> mix{ { 0, 24, true }, { 24, 160, false }, { 184, 1441, false }, { 1625, 48, false } };
    std::vector<ds41pmm::Pass> pm;
    CHECK_EQ(ds41pmm::plan(mix, kBiMoe, true, true, kPmmMin, 1, pm), 1);
    CHECK_EQ(pm.size(), (size_t)4);
    if (pm.size() == 4) {
        CHECK_EQ(pm[0].n, 16);
        CHECK_EQ(pm[0].pf, 0);
        CHECK_EQ(pm[1].n, 8);
        CHECK_EQ(pm[2].r0, 24);
        CHECK_EQ(pm[2].n, 1601);
        CHECK_EQ(pm[2].pf, 160);
        CHECK_EQ(pm[3].n, 48);
        CHECK_EQ(pm[3].pf, 48);
    }
}

TEST(spm_takes_only_several_whole_prompts_over_the_step_with_one_twin_decision) {
    /* tp8 loop D150 (lever SPM): the steps that may plan sequence-parallel as one prompt */
    int64_t mn = -1;
    const std::vector<ds41pmm::Seg> three{ { 0, 1036, false }, { 1036, 1091, false }, { 2127, 1018, false } };
    CHECK(ds41pmm::spm_ok(three, 3145, kPmmMin, 1, &mn));
    CHECK_EQ(mn, 1018);
    CHECK(!ds41pmm::spm_ok(three, 3146, kPmmMin, 1, &mn));               /* rows past the prompts (a decode tail) */
    CHECK(!ds41pmm::spm_ok({ { 0, 2048, false } }, 2048, kPmmMin, 1, &mn));   /* a lone prompt: the existing SP rule */
    CHECK(!ds41pmm::spm_ok({ { 0, 24, true }, { 24, 1036, false } }, 1060, kPmmMin, 1, &mn));   /* a decode segment */
    CHECK(!ds41pmm::spm_ok({ { 0, 1036, false }, { 1036, 100, false } }, 1136, kPmmMin, 1, &mn));   /* below kPmmMin */
    CHECK(!ds41pmm::spm_ok({ { 0, 1036, false }, { 1100, 900, false } }, 2000, kPmmMin, 1, &mn));   /* a gap */
    CHECK(!ds41pmm::spm_ok(three, 3145, kPmmMin, 1030, &mn));            /* the twin floor between them */
    CHECK(ds41pmm::spm_ok(three, 3145, kPmmMin, 2000, &mn));             /* none takes the twin: one decision */
    /* every step spm_ok takes is one PMT pass covering [0, T) with the twin decision of each prompt alone */
    std::mt19937 g(150);
    int taken = 0;
    for (int it = 0; it < 50000; ++it) {
        const auto sg = random_step(g, it % 2 == 1);
        int64_t T = 0;
        for (const auto& s : sg) T = std::max(T, s.r0 + s.n);
        for (int64_t tr : { (int64_t)1, (int64_t)300, (int64_t)2000 }) {
            int64_t m2 = -1;
            if (!ds41pmm::spm_ok(sg, T, kPmmMin, tr, &m2)) continue;
            ++taken;
            std::vector<ds41pmm::Pass> p;
            ds41pmm::plan(sg, kBiMoe, true, true, kPmmMin, tr, p);
            CHECK_EQ(p.size(), (size_t)1);
            if (p.size() == 1) {
                CHECK_EQ(p[0].r0, 0);
                CHECK_EQ(p[0].n, T);
                CHECK_EQ(p[0].pf, m2);
                for (const auto& s : sg) CHECK_EQ(p[0].pf >= tr, alone(s, tr).twin);
            }
        }
    }
    CHECK(taken > 100);
    std::printf("  %d random steps taken by SPM: each one PMT pass over [0, T), every prompt's twin decision its own\n", taken);
}

/* tp8 loop D153 (DECODE round 123): lever MX1 in process = fn4 ds41_bi + 64. (1) ds41pmm::bi_value_ok takes every value the plugin's
 * validator took before with the same answer (that expression copied below, word for word but for the names), for every bi_ok /
 * biw_ok; (2) + 64 is taken exactly on a taken PIECES value (low bits 2 / 4 / 6 / 7) and refused elsewhere (0, 1, 3, 5, 8 alone,
 * values never taken, 128); (3) mx1_piece: the start's rows win, else the bit's band, only in a pieces mode at an MXFP4 a8 layer
 * that is not PSK-cut; (4) the plan: a decode segment of 17 .. 48 rows is ONE pass under MX1 and ceil(n / 16) passes without, its
 * prompt segments' passes (PMM / PMT joins, twin rows) unchanged. */
bool old_bi_ok(int value, bool ok, bool wok) {   /* deepseek41.cpp's ds41_bi validator at 11a60a4a */
    return value == 0 || (value >= 1 && value <= 7 && ok) || (value >= 9 && value <= 15 && ok && wok) || (value == 7 + 16 && ok) ||
           (value == 7 + 8 + 16 && ok && wok) || (value == 7 + 16 + 32 && ok) || (value == 7 + 8 + 16 + 32 && ok && wok);
}

TEST(mx1_bit_keeps_every_old_ds41_bi_value_and_rides_only_pieces_values) {
    int taken_mx1 = 0;
    for (int ok = 0; ok < 2; ++ok)
        for (int wok = 0; wok < 2; ++wok)
            for (int v = -8; v <= 300; ++v) {
                if (v < 0 || !(v & ds41pmm::kBiMx1)) {
                    CHECK_EQ(ds41pmm::bi_value_ok(v, ok, wok), old_bi_ok(v, ok, wok));
                    continue;
                }
                const int b = v & ~ds41pmm::kBiMx1, lo = b & 7;
                const bool want = b > 0 && (lo == 2 || lo == 4 || lo == 6 || lo == 7) && old_bi_ok(b, ok, wok);
                CHECK_EQ(ds41pmm::bi_value_ok(v, ok, wok), want);
                taken_mx1 += want;
            }
    /* the values the hand-over names */
    for (int v : { 66, 68, 70, 71, 87, 119 }) CHECK(ds41pmm::bi_value_ok(v, true, false));
    for (int v : { 79, 95, 127 }) { CHECK(ds41pmm::bi_value_ok(v, true, true)); CHECK(!ds41pmm::bi_value_ok(v, true, false)); }
    for (int v : { 64, 65, 67, 69, 72, 80, 96, 112, 128, 134, 192 }) CHECK(!ds41pmm::bi_value_ok(v, true, true));
    for (int v : { 66, 70, 87, 119 }) CHECK(!ds41pmm::bi_value_ok(v, false, true));   /* lever BI not declared */
    CHECK(taken_mx1 > 10);
    std::printf("  ds41_bi -8 .. 300: the old values' rule unchanged, %d (value, bi_ok, biw_ok) taken with + 64\n", taken_mx1);
}

TEST(mx1_piece_rows_and_the_plan_of_a_decode_segment) {
    const int64_t band = 48;
    CHECK_EQ(ds41pmm::mx1_piece(kBiMoe, true, 0, 6, true, false, band), kBiMoe);            /* off: today's pieces */
    CHECK_EQ(ds41pmm::mx1_piece(kBiMoe, true, 0, 6 + 64, true, false, band), band);         /* the bit: the band */
    CHECK_EQ(ds41pmm::mx1_piece(kBiMoe, true, 0, 23 + 64, true, false, band), band);        /* under PMT */
    CHECK_EQ(ds41pmm::mx1_piece(kBiMoe, true, 24, 6, true, false, band), 24);               /* the start's rows */
    CHECK_EQ(ds41pmm::mx1_piece(kBiMoe, true, 24, 6 + 64, true, false, band), 24);          /* the start's rows win */
    CHECK_EQ(ds41pmm::mx1_piece(kBiMoe, true, 0, 6 + 64, false, false, band), kBiMoe);      /* not an MXFP4 a8 layer */
    CHECK_EQ(ds41pmm::mx1_piece(kBiMoe, true, 0, 6 + 64, true, true, band), kBiMoe);        /* a PSK-cut layer */
    CHECK_EQ(ds41pmm::mx1_piece(kWhole, false, 0, 5 + 64, true, false, band), kWhole);      /* not a pieces mode */
    CHECK_EQ(ds41pmm::mx1_piece(kBiMoe, true, 0, -1, true, false, band), kBiMoe);
    std::mt19937 rng(153);
    int checked = 0;
    for (int it = 0; it < 20000; ++it) {
        /* a decode segment of 1 .. 48 rows first (step_bi's order), then 0 .. 3 prompt segments of 1 .. 3,000 rows */
        std::vector<ds41pmm::Seg> sg;
        int64_t r = 0;
        const int64_t nd = 1 + (int64_t)(rng() % 48);
        sg.push_back({ r, nd, true }); r += nd;
        for (int k = (int)(rng() % 4); k > 0; --k) { const int64_t n = 1 + (int64_t)(rng() % 3000); sg.push_back({ r, n, false }); r += n; }
        const bool pmm = rng() & 1, keep = pmm && (rng() & 1);
        const int64_t tr = 64 + (int64_t)(rng() % 1024);
        std::vector<ds41pmm::Pass> a, b;
        ds41pmm::plan(sg, kBiMoe, pmm, keep, kPmmMin, tr, a);
        ds41pmm::plan(sg, ds41pmm::mx1_piece(kBiMoe, true, 0, 6 + 64, true, false, band), pmm, keep, kPmmMin, tr, b);
        const size_t da = (size_t)((nd + kBiMoe - 1) / kBiMoe), db = 1;
        CHECK_EQ(a.size() - da, b.size() - db);   /* the prompt passes are the same */
        bool same = a.size() - da == b.size() - db;
        for (size_t i = 0; same && i < b.size() - db; ++i) {
            const auto& x = a[da + i]; const auto& y = b[db + i];
            same = x.r0 == y.r0 && x.n == y.n && x.pf == y.pf && x.segs == y.segs;
        }
        CHECK(same);
        if (!b.empty()) { CHECK_EQ(b[0].r0, 0); CHECK_EQ(b[0].n, nd); CHECK_EQ(b[0].pf, 0); }   /* the decode segment: one pass, no twin */
        int64_t cov = 0;
        for (size_t i = 0; i < da && i < a.size(); ++i) { CHECK(a[i].n <= kBiMoe); CHECK_EQ(a[i].pf, 0); cov += a[i].n; }
        CHECK_EQ(cov, nd);
        ++checked;
    }
    std::printf("  %d random steps: the decode segment one pass under MX1 (ceil(n / 16) without), every prompt pass unchanged\n", checked);
}

}   // namespace

RAD_TEST_MAIN()
