/* r4d_selftest_i11.inc -- ds41-int11's byte checks on one card (included by r4d_selftest.cpp before device_phase; called
 * from it), each new form held to the stock form it replaces BYTE FOR BYTE, stock / new times as info lines:
 *
 *   --case mix_wv (= the row mhc_mix_bf16): lever 1U-MX, mhc_mix under libr4d's fn4 ds41_mix_wv 12 / 16 / 24 vs 0 at the
 *       decode heights M 1 / 2 / 3 / 6 / 8 (the split launch's R 1 form) and M 9 (above them: the switch must not act) --
 *       the partials in the scratch, pre, post and comb. The control: the same launch with the scratch's partials read
 *       before the finish must agree too (a wave that formed another dot's partial would show there first). */

namespace i11 {

static uint64_t g_rs = 0x2545F4914F6CDD1Dull;
static uint64_t rnd() {
    uint64_t z = (g_rs += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static double uni() { return (double)(rnd() >> 11) * (1.0 / 9007199254740992.0); }
static double gauss() {
    double u1 = uni(), u2 = uni();
    if (u1 < 1e-300) u1 = 1e-300;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}
static uint16_t bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
template <class V>
static void* up(const std::vector<V>& v) {
    void* d = dalloc(v.size() * sizeof(V));
    if (d) st_memcpy(d, v.data(), v.size() * sizeof(V), hipMemcpyHostToDevice);
    return d;
}
template <class V>
static std::vector<V> down(const void* d, size_t n) {
    std::vector<V> v(n);
    st_memcpy(v.data(), d, n * sizeof(V), hipMemcpyDeviceToHost);
    return v;
}
static long long diff32(const void* a, const void* b, size_t bytes) {
    std::vector<uint32_t> x = down<uint32_t>(a, bytes / 4), y = down<uint32_t>(b, bytes / 4);
    long long d = 0;
    for (size_t i = 0; i < x.size(); ++i) d += x[i] != y[i];
    return d;
}
static RadArgs args(std::vector<RadTensor>& ts, std::vector<RadParam>& ps, void* sc = nullptr, int64_t sb = 0) {
    RadArgs a;
    std::memset(&a, 0, sizeof(a));
    a.t = ts.data();
    a.n_t = (int)ts.size();
    a.p = ps.data();
    a.n_p = (int)ps.size();
    a.world_size = 1;
    a.scratch = sc;
    a.scratch_bytes = sb;
    return a;
}
static int run(const RadKernelInfo* r, std::vector<RadTensor>& ts, std::vector<RadParam>& ps, void* sc = nullptr,
               int64_t sb = 0) {
    RadArgs a = args(ts, ps, sc, sb);
    const int rc = r->launch(&a, (RadStream) nullptr);
    st_stream_sync(nullptr);
    return rc;
}
static void info(const std::string& s) { std::printf("  info  %s\n", s.c_str()); }

/* ======================================================================= lever 1U-MX */
static void mx_case(const Plugin& pl) {
    const RadKernelInfo* rmix = find(pl, "mhc_mix_bf16");
    auto sw = (int (*)(const char*, int))dlsym(pl.h, "rad_fn4_switch");
    auto stats = (int (*)(long long*, int))dlsym(pl.h, "rad_mx_stats");
    if (!rmix || !sw || !stats) {
        ok("mix_wv rows", false, "mhc_mix_bf16 / rad_fn4_switch / rad_mx_stats absent");
        return;
    }
    if (sw("ds41_mix_wv", 12) != 1 || sw("ds41_mix_wv", 0) != 1 || sw("ds41_mix_wv", 13) >= 0) {
        ok("ds41_mix_wv switch", false, "12 / 0 not taken or 13 not refused");
        return;
    }
    constexpr int64_t n = 5120, hc = 4, W = hc * n, MIX = hc * (hc + 2), S = MIX + 1, iters = 20;
    const int64_t chunks = (W + 1023) / 1024;
    g_rs = 0x5EED0011ull;
    std::vector<float> fn((size_t)(MIX * W)), base(MIX), scale(3);
    for (auto& x : fn) x = (float)(gauss() * 0.01);
    for (auto& x : base) x = (float)(gauss() * 0.5);
    for (auto& x : scale) x = (float)(gauss() * 0.1 + 0.5);
    void *dfn = up(fn), *dbase = up(base), *dscale = up(scale);
    for (int64_t M : { 1, 2, 3, 6, 8, 9 }) {
        std::vector<uint16_t> h((size_t)(M * W));
        for (int64_t r = 0; r < M; ++r) {
            const double rs = std::ldexp(1.0, (int)(rnd() % 5) - 2);
            for (int64_t i = 0; i < W; ++i) h[(size_t)(r * W + i)] = bf((float)(gauss() * rs));
        }
        void* dh = up(h);
        const size_t bp = (size_t)(M * hc * 4), bc = (size_t)(M * hc * hc * 4), bs = (size_t)(M * S * chunks * 4);
        struct Out { void *pre, *post, *comb, *scr; };
        auto mk = [&]() { return Out{ dalloc(bp), dalloc(bp), dalloc(bc), dalloc(bs + 4096) }; };
        Out R = mk();
        if (!dfn || !dh || !R.scr) { ok("mix_wv alloc", false, "hipMalloc failed"); dfree_all(); return; }
        std::vector<RadParam> ps = { PI("M", M), PI("n", n), PI("hc", hc), PI("iterations", iters), PF("eps", 1e-6),
                                     PF("hc_eps", 1e-6), PS("dtype", "bf16") };
        auto ts = [&](Out& o) {
            return std::vector<RadTensor>{ T(dh, RAD_BF16, { M, W }), T(dfn, RAD_F32, { MIX, W }), T(dscale, RAD_F32, { 3 }),
                                           T(dbase, RAD_F32, { MIX }), T(o.pre, RAD_F32, { M, hc }),
                                           T(o.post, RAD_F32, { M, hc }), T(o.comb, RAD_F32, { M, hc * hc }) };
        };
        auto go = [&](Out& o, int wv) {
            st_memset(o.pre, 0xA5, bp);
            st_memset(o.post, 0xA5, bp);
            st_memset(o.comb, 0xA5, bc);
            st_memset(o.scr, 0x5A, bs + 4096);
            sw("ds41_mix_wv", wv);
            std::vector<RadTensor> t = ts(o);
            return run(rmix, t, ps, o.scr, (int64_t)bs + 4096);
        };
        const int rc0 = go(R, 0);
        for (int wv : { 12, 16, 24 }) {
            Out F = mk();
            long long s0[2] = { 0, 0 }, s1[2] = { 0, 0 };
            stats(s0, 2);
            const int rc1 = go(F, wv);
            stats(s1, 2);
            if (rc0 != RAD_OK || rc1 != RAD_OK) {
                ok(fmt("mix_wv %d M=%lld launches", wv, (long long)M).c_str(), false, fmt("rc stock %d wide %d", rc0, rc1));
                continue;
            }
            const long long dp = diff32(R.scr, F.scr, bs), dpre = diff32(R.pre, F.pre, bp), dpo = diff32(R.post, F.post, bp),
                            dcb = diff32(R.comb, F.comb, bc);
            const bool took = s1[0] > s0[0];
            ok(fmt("mhc_mix ds41_mix_wv %d byte for byte vs 0, M=%lld (partials, pre, post, comb; wide form %s)", wv,
                   (long long)M, took ? "taken" : "not taken").c_str(),
               dp + dpre + dpo + dcb == 0 && took == (M <= 8),
               fmt("differing words: partials %lld pre %lld post %lld comb %lld; wide launches +%lld (want %s)", dp, dpre,
                   dpo, dcb, s1[0] - s0[0], M <= 8 ? "> 0" : "0"));
            if (M == 1 || M == 6) {
                std::vector<RadTensor> t0 = ts(R), t1 = ts(F);
                RadArgs a0 = args(t0, ps, R.scr, (int64_t)bs + 4096), a1 = args(t1, ps, F.scr, (int64_t)bs + 4096);
                sw("ds41_mix_wv", 0);
                const double u0 = st_time_us([&](int) { rmix->launch(&a0, nullptr); }, 200, nullptr);
                sw("ds41_mix_wv", wv);
                const double u1 = st_time_us([&](int) { rmix->launch(&a1, nullptr); }, 200, nullptr);
                info(fmt("mhc_mix M=%lld: WV 8 %.2f us, WV %d %.2f us (%+.1f %%)", (long long)M, u0, wv, u1,
                         100.0 * (u1 - u0) / u0));
            }
        }
        sw("ds41_mix_wv", 0);
    }
    dfree_all();
}

/* ======================================================================= tp8 loop X8 step 0 (DECODE round 19)
 * --case mix_perf: the SERVED mhc_mix (ds41_mix_wv 0, ds41_mix_fin as set: the split + finish launches) alone on one card at
 * the decode heights M 1 / 8 / 16 / 24 / 32 / 40 / 48 / 56 / 64 (n 5120, hc 4: the trunk's shape), warm (repeated launches) or
 * cold with --cold MIB (each launch after a flush), us a call as info lines; plus each M's run checked byte for byte against a
 * second launch (a sanity check of the bench, not of a new form). In serving (lq150 lanecmp, D1 stamps) mix_split runs ~44 us a
 * call at 48 rows on both nodes (follower 1.95 ms a 48-row lane step = 4.7 % of its busy time): this case says whether that is
 * the kernel alone (a kernel lever) or what runs beside it / the dispatch window (not one). */
static void mix_perf_case(const Plugin& pl) {
    const RadKernelInfo* rmix = find(pl, "mhc_mix_bf16");
    auto sw = (int (*)(const char*, int))dlsym(pl.h, "rad_fn4_switch");
    if (!rmix) {
        ok("mix_perf", false, "mhc_mix_bf16 absent");
        return;
    }
    if (sw) sw("ds41_mix_wv", 0);
    constexpr int64_t n = 5120, hc = 4, W = hc * n, MIX = hc * (hc + 2), S = MIX + 1, iters = 20;
    const int64_t chunks = (W + 1023) / 1024;
    g_rs = 0x5EED0012ull;
    std::vector<float> fn((size_t)(MIX * W)), base(MIX), scale(3);
    for (auto& x : fn) x = (float)(gauss() * 0.01);
    for (auto& x : base) x = (float)(gauss() * 0.5);
    for (auto& x : scale) x = (float)(gauss() * 0.1 + 0.5);
    void *dfn = up(fn), *dbase = up(base), *dscale = up(scale);
    std::string line, xl[7];
    for (int64_t M : { 1, 8, 16, 24, 32, 40, 48, 56, 64 }) {
        std::vector<uint16_t> h((size_t)(M * W));
        for (int64_t r = 0; r < M; ++r) {
            const double rs = std::ldexp(1.0, (int)(rnd() % 5) - 2);
            for (int64_t i = 0; i < W; ++i) h[(size_t)(r * W + i)] = bf((float)(gauss() * rs));
        }
        void* dh = up(h);
        const size_t bp = (size_t)(M * hc * 4), bc = (size_t)(M * hc * hc * 4), bs = (size_t)(M * S * chunks * 4);
        void *pre0 = dalloc(bp), *post0 = dalloc(bp), *comb0 = dalloc(bc), *scr = dalloc(bs + 4096);
        void *pre1 = dalloc(bp), *post1 = dalloc(bp), *comb1 = dalloc(bc);
        if (!dfn || !dh || !scr || !pre1) { ok("mix_perf alloc", false, "hipMalloc failed"); dfree_all(); return; }
        std::vector<RadParam> ps = { PI("M", M), PI("n", n), PI("hc", hc), PI("iterations", iters), PF("eps", 1e-6),
                                     PF("hc_eps", 1e-6), PS("dtype", "bf16") };
        auto ts = [&](void* pre, void* post, void* comb) {
            return std::vector<RadTensor>{ T(dh, RAD_BF16, { M, W }), T(dfn, RAD_F32, { MIX, W }), T(dscale, RAD_F32, { 3 }),
                                           T(dbase, RAD_F32, { MIX }), T(pre, RAD_F32, { M, hc }),
                                           T(post, RAD_F32, { M, hc }), T(comb, RAD_F32, { M, hc * hc }) };
        };
        std::vector<RadTensor> t0 = ts(pre0, post0, comb0), t1 = ts(pre1, post1, comb1);
        const int rc0 = run(rmix, t0, ps, scr, (int64_t)bs + 4096), rc1 = run(rmix, t1, ps, scr, (int64_t)bs + 4096);
        const long long d = diff32(pre0, pre1, bp) + diff32(post0, post1, bp) + diff32(comb0, comb1, bc);
        ok(fmt("mix_perf M=%lld: two launches agree (bench sanity)", (long long)M).c_str(), rc0 == RAD_OK && rc1 == RAD_OK && d == 0,
           fmt("rc %d / %d, %lld differing words", rc0, rc1, d));
        RadArgs a0 = args(t0, ps, scr, (int64_t)bs + 4096);
        const double u = st_time_us([&](int) { rmix->launch(&a0, nullptr); }, 200, nullptr);
        info(fmt("mix_perf mhc_mix M=%lld (n %lld, hc %lld, %lld chunks, served launch form): %.2f us a call%s", (long long)M,
                 (long long)n, (long long)hc, (long long)chunks, u, g_cold > 0 ? fmt(" (cold %lld MiB)", (long long)(g_cold >> 20)).c_str() : " (warm)"));
        line += fmt("%s%lld:%.1f", line.empty() ? "" : " ", (long long)M, u);
        /* X8 step 1: the 9 .. 64-row forms (ds41_mix_wv 100 x H) byte for byte vs the served one (partials, pre, post, comb), the
         * launch counted as a wide form, and their times */
        auto stats = (int (*)(long long*, int))dlsym(pl.h, "rad_mx_stats");
        if (M > 8 && sw && stats) {
            void* scr1 = dalloc(bs + 4096);
            for (int H = 1; H <= 6; ++H) {   /* 6 = lever MXS (DRAFTER round 130): the served split, activations staged in LDS */
                if (sw("ds41_mix_wv", 100 * H) != 1) { ok(fmt("mix_perf ds41_mix_wv %d taken", 100 * H).c_str(), false, "refused"); continue; }
                st_memset(pre1, 0xA5, bp);
                st_memset(post1, 0xA5, bp);
                st_memset(comb1, 0xA5, bc);
                st_memset(scr1, 0x5A, bs + 4096);
                long long q0[2] = { 0, 0 }, q1[2] = { 0, 0 };
                stats(q0, 2);
                const int rch = run(rmix, t1, ps, scr1, (int64_t)bs + 4096);
                stats(q1, 2);
                const long long dpart = diff32(scr, scr1, bs), dd = diff32(pre0, pre1, bp) + diff32(post0, post1, bp) + diff32(comb0, comb1, bc);
                ok(fmt("mix_perf ds41_mix_wv %d (X8 form %d) byte for byte vs the served form, M=%lld (partials, pre, post, comb)", 100 * H,
                       H, (long long)M).c_str(),
                   rch == RAD_OK && dpart == 0 && dd == 0 && q1[0] > q0[0],
                   fmt("rc %d, differing words partials %lld outputs %lld, wide launches +%lld", rch, dpart, dd, q1[0] - q0[0]));
                RadArgs a1 = args(t1, ps, scr1, (int64_t)bs + 4096);
                const double uh = st_time_us([&](int) { rmix->launch(&a1, nullptr); }, 200, nullptr);
                xl[H] += fmt("%s%lld:%.1f", xl[H].empty() ? "" : " ", (long long)M, uh);
                info(fmt("mix_perf mhc_mix M=%lld X8 form %d: %.2f us a call (%+.1f %% vs served)", (long long)M, H, uh,
                         100.0 * (uh - u) / u));
            }
            sw("ds41_mix_wv", 0);
        }
        dfree_all();
        dfn = up(fn); dbase = up(base); dscale = up(scale);
    }
    std::printf("MIXPERF %s us a call by M (%s)\n", line.c_str(), g_cold > 0 ? "cold" : "warm");
    for (int H = 1; H <= 6; ++H)
        if (!xl[H].empty())
            std::printf("MIXPERF-X8-%d %s us a call by M (%s; ds41_mix_wv %d)\n", H, xl[H].c_str(), g_cold > 0 ? "cold" : "warm", 100 * H);
    dfree_all();
}

/* ======================================================================= lever PCV (DRAFTER round 132)
 * --case pcn_perf: mhc_post_collapse_rmsnorm (stock / _w1k / _l256 rows) under ds41_mix_wv 1000 (pcn_vec_kernel) vs 0 on one
 * card at n 5120, hc 4 (the trunk's and the DSpark stages' shape), w f32 (+ bf16 at three M), M 1 / 8 / 16 / 24 / 28 / 32 /
 * 40 / 48 / 56 / 64 / 130: out, xc and y byte for byte, the PCV launch counter (rad_mx_stats out[3]) moved by the launch, us
 * a call of both (warm, or --cold MIB: a flush before each launch). PCNPERF lines: stock and PCV us by M. */
static void pcn_perf_case(const Plugin& pl) {
    const char* names[3] = { "mhc_post_collapse_rmsnorm_bf16", "mhc_post_collapse_rmsnorm_w1k_bf16", "mhc_post_collapse_rmsnorm_l256_bf16" };
    auto sw = (int (*)(const char*, int))dlsym(pl.h, "rad_fn4_switch");
    auto stats = (int (*)(long long*, int))dlsym(pl.h, "rad_mx_stats");
    if (!sw || !stats || sw("ds41_mix_wv", 1000) != 1 || sw("ds41_mix_wv", 0) != 1) {
        ok("pcn_perf", false, "rad_fn4_switch / rad_mx_stats absent or ds41_mix_wv 1000 refused");
        return;
    }
    constexpr int64_t n = 5120, hc = 4, W = hc * n;
    for (int f = 0; f < 3; ++f) {
        const RadKernelInfo* r = find(pl, names[f]);
        if (!r) { ok(fmt("pcn_perf %s", names[f]).c_str(), false, "row absent"); continue; }
        std::string l0, l1;
        for (int64_t M : { 1, 8, 16, 24, 28, 32, 40, 48, 56, 64, 130 }) {
            for (int wb = 0; wb < 2; ++wb) {
                if (wb && M != 8 && M != 32 && M != 48) continue;
                g_rs = 0x5EED0132ull + (uint64_t)(M * 7 + f * 3 + wb);
                std::vector<uint16_t> xin((size_t)(M * n)), h((size_t)(M * W)), wbv((size_t)n);
                std::vector<float> post((size_t)(M * hc)), comb((size_t)(M * hc * hc)), pre((size_t)(M * hc)), wf((size_t)n);
                for (int64_t q = 0; q < M; ++q) {
                    const double rs = std::ldexp(1.0, (int)(rnd() % 7) - 3);
                    for (int64_t i = 0; i < W; ++i) h[(size_t)(q * W + i)] = bf((float)(gauss() * rs));
                    for (int64_t i = 0; i < n; ++i) xin[(size_t)(q * n + i)] = bf((float)(gauss() * 0.3 * rs));
                    for (int64_t k = 0; k < hc; ++k) {
                        post[(size_t)(q * hc + k)] = (float)(0.5 + 0.2 * gauss());
                        pre[(size_t)(q * hc + k)] = (float)(0.1 + 0.9 * uni());
                        for (int64_t j = 0; j < hc; ++j) comb[(size_t)(q * hc * hc + j * hc + k)] = (float)(0.3 * gauss());
                    }
                }
                for (int64_t i = 0; i < n; ++i) { wf[(size_t)i] = (float)(1.0 + 0.2 * gauss()); wbv[(size_t)i] = bf(wf[(size_t)i]); }
                void *dx = up(xin), *dh = up(h), *dpo = up(post), *dcb = up(comb), *dpr = up(pre), *dw = wb ? up(wbv) : up(wf);
                const size_t bo = (size_t)(M * W * 2), bx = (size_t)(M * n * 2);
                void *o0 = dalloc(bo), *x0 = dalloc(bx), *y0 = dalloc(bx), *o1 = dalloc(bo), *x1 = dalloc(bx), *y1 = dalloc(bx);
                if (!dx || !dh || !dw || !y1) { ok("pcn_perf alloc", false, "hipMalloc failed"); dfree_all(); return; }
                std::vector<RadParam> ps = { PI("M", M), PI("n", n), PI("hc", hc), PF("eps", 1e-6), PS("dtype", "bf16") };
                auto ts = [&](void* o, void* x, void* y) {
                    return std::vector<RadTensor>{ T(dx, RAD_BF16, { M, n }), T(dh, RAD_BF16, { M, W }), T(dpo, RAD_F32, { M, hc }),
                                                   T(dcb, RAD_F32, { M, hc * hc }), T(o, RAD_BF16, { M, W }), T(dpr, RAD_F32, { M, hc }),
                                                   T(x, RAD_BF16, { M, n }), T(dw, wb ? RAD_BF16 : RAD_F32, { n }), T(y, RAD_BF16, { M, n }) };
                };
                std::vector<RadTensor> t0 = ts(o0, x0, y0), t1 = ts(o1, x1, y1);
                st_memset(o0, 0xA5, bo); st_memset(x0, 0xA5, bx); st_memset(y0, 0xA5, bx);
                st_memset(o1, 0x5A, bo); st_memset(x1, 0x5A, bx); st_memset(y1, 0x5A, bx);
                sw("ds41_mix_wv", 0);
                long long q0[4] = { 0, 0, 0, 0 }, q1[4] = { 0, 0, 0, 0 }, q2[4] = { 0, 0, 0, 0 };
                stats(q0, 4);
                const int rc0 = run(r, t0, ps);
                stats(q1, 4);
                sw("ds41_mix_wv", 1000);
                const int rc1 = run(r, t1, ps);
                stats(q2, 4);
                const long long d = diff32(o0, o1, bo) + diff32(x0, x1, bx) + diff32(y0, y1, bx);
                ok(fmt("pcn_perf %s ds41_mix_wv 1000 (lever PCV) byte for byte vs 0, M=%lld, w %s (out, xc, y)", names[f], (long long)M,
                       wb ? "bf16" : "f32").c_str(),
                   rc0 == RAD_OK && rc1 == RAD_OK && d == 0 && q1[3] == q0[3] && q2[3] == q1[3] + 1,
                   fmt("rc %d / %d, %lld differing words, PCV launches %lld -> %lld -> %lld", rc0, rc1, d, q0[3], q1[3], q2[3]));
                if (!wb) {
                    RadArgs a0 = args(t0, ps), a1 = args(t1, ps);
                    sw("ds41_mix_wv", 0);
                    const double u0 = st_time_us([&](int) { r->launch(&a0, nullptr); }, 200, nullptr);
                    sw("ds41_mix_wv", 1000);
                    const double u1 = st_time_us([&](int) { r->launch(&a1, nullptr); }, 200, nullptr);
                    info(fmt("pcn_perf %s M=%lld: stock %.2f us, PCV %.2f us a call (%+.1f %%)%s", names[f], (long long)M, u0, u1,
                             100.0 * (u1 - u0) / u0, g_cold > 0 ? " (cold)" : " (warm)"));
                    l0 += fmt("%s%lld:%.2f", l0.empty() ? "" : " ", (long long)M, u0);
                    l1 += fmt("%s%lld:%.2f", l1.empty() ? "" : " ", (long long)M, u1);
                }
                sw("ds41_mix_wv", 0);
                dfree_all();
            }
        }
        std::printf("PCNPERF %s stock %s us a call by M (%s)\n", names[f], l0.c_str(), g_cold > 0 ? "cold" : "warm");
        std::printf("PCNPERF %s PCV   %s us a call by M (%s)\n", names[f], l1.c_str(), g_cold > 0 ? "cold" : "warm");
    }
    sw("ds41_mix_wv", 0);
}

/* ======================================================================= lever ARPN (DRAFTER round 135)
 * --case arpn_rd: the reader of a no-assemble two-shot (r4d_ds41_pcn_rd -> pcn_vec_rd_kernel) on one card over a stand-in
 * instance: a fine-grained scratch of 2 x 4 slots (region B at sh_max) holding the three peer shards of the reduced message
 * at parity P (the parity word P + 2 k), x holding this rank's shard and junk elsewhere (the in-place two-shot's own
 * contribution). Checks at n 5120, hc 4, w f32, M 7 / 8 / 16 / 20 / 24 / 28 / 32 / 40 / 48 / 64 (ranks 0..3 in turn, parity M % 2):
 * x after the reader = the message, out / xc / y = the stock mhc_post_collapse_rmsnorm (ds41_mix_wv 0) over the message byte
 * for byte, the ARPN counter (rad_mx_stats out[4]) moved, and a control (the reader at the other parity differs). us a call:
 * stock, PCV (ds41_mix_wv 1000) over the message, the reader with x stored back (xw 1, served) and without (xw 0). ARPNPERF
 * lines by M. The all-reduce side (the assemble the reader replaces) needs four cards: drafter/kit/mes/asmb.hip r133a. */
static void arpn_rd_case(const Plugin& pl) {
    auto sw = (int (*)(const char*, int))dlsym(pl.h, "rad_fn4_switch");
    auto stats = (int (*)(long long*, int))dlsym(pl.h, "rad_mx_stats");
    auto rd = (int (*)(const RadArgs*, RadStream, const void*, const unsigned*, long, const int*, int, int, int))dlsym(
        pl.h, "r4d_ds41_pcn_rd");
    const RadKernelInfo* r = find(pl, "mhc_post_collapse_rmsnorm_bf16");
    if (!sw || !stats || !rd || !r || sw("ds41_mix_wv", 3000) != 1 || sw("ds41_mix_wv", 0) != 1) {
        ok("arpn_rd", false, "rad_fn4_switch / rad_mx_stats / r4d_ds41_pcn_rd / the row absent, or ds41_mix_wv 3000 refused");
        return;
    }
    constexpr int64_t n = 5120, hc = 4, W = hc * n, kMaxM = 64;
    const long slot16 = 2L * (kMaxM * n / 8 / 4);
    void* sc = nullptr;
    if (hipExtMallocWithFlags(&sc, (size_t)(8 * slot16 * 16), hipDeviceMallocFinegrained) != hipSuccess) {
        ok("arpn_rd fine-grained scratch", false, "hipExtMallocWithFlags failed");
        return;
    }
    std::string l0, l1, l2, l3;
    int ci = 0;
    for (int64_t M : { 7, 8, 16, 20, 24, 28, 32, 40, 48, 64 }) {
        const int rank = ci++ % 4;
        const unsigned parw = 2u * 7u + (unsigned)(M % 2);   /* the parity word after some launches: parity = M % 2 */
        const int P = (int)(parw & 1u);
        g_rs = 0x5EED0135ull + (uint64_t)M;
        std::vector<uint16_t> want((size_t)(M * n)), h((size_t)(M * W));
        std::vector<float> post((size_t)(M * hc)), comb((size_t)(M * hc * hc)), pre((size_t)(M * hc)), wf((size_t)n);
        for (int64_t q = 0; q < M; ++q) {
            const double rs = std::ldexp(1.0, (int)(rnd() % 7) - 3);
            for (int64_t i = 0; i < W; ++i) h[(size_t)(q * W + i)] = bf((float)(gauss() * rs));
            for (int64_t i = 0; i < n; ++i) want[(size_t)(q * n + i)] = bf((float)(gauss() * 0.3 * rs));
            for (int64_t k = 0; k < hc; ++k) {
                post[(size_t)(q * hc + k)] = (float)(0.5 + 0.2 * gauss());
                pre[(size_t)(q * hc + k)] = (float)(0.1 + 0.9 * uni());
                for (int64_t j = 0; j < hc; ++j) comb[(size_t)(q * hc * hc + j * hc + k)] = (float)(0.3 * gauss());
            }
        }
        for (int64_t i = 0; i < n; ++i) wf[(size_t)i] = (float)(1.0 + 0.2 * gauss());
        /* the launch's shard table (even: words16 % 4 == 0 at n 5120) */
        const long w16 = M * n / 8, L = w16 / 4;
        int off5[5];
        for (int k = 0; k <= 4; ++k) off5[k] = (int)(k * L);
        /* x: own shard = the message's, elsewhere junk; region B [P][o] = o's shard */
        std::vector<uint16_t> xr(want.size());
        for (size_t i = 0; i < xr.size(); ++i) xr[i] = bf((float)(gauss() * 0.1));
        std::memcpy(xr.data() + (size_t)off5[rank] * 8, want.data() + (size_t)off5[rank] * 8, (size_t)L * 16);
        st_memset(sc, 0x7f, (size_t)(8 * slot16 * 16));
        for (int o = 0; o < 4; ++o)
            if (o != rank)
                st_memcpy((char*)sc + ((size_t)(P * 4 + o) * slot16 + (size_t)L) * 16, want.data() + (size_t)off5[o] * 8,
                          (size_t)L * 16, hipMemcpyHostToDevice);
        std::vector<unsigned> pw = { parw, parw ^ 1u };
        void *dpar = up(pw), *dxr = up(xr), *dxw = up(want), *dxb = up(xr), *dh = up(h), *dpo = up(post), *dcb = up(comb),
             *dpr = up(pre), *dw = up(wf);
        const size_t bo = (size_t)(M * W * 2), bx = (size_t)(M * n * 2);
        void *o0 = dalloc(bo), *x0 = dalloc(bx), *y0 = dalloc(bx), *o1 = dalloc(bo), *x1 = dalloc(bx), *y1 = dalloc(bx);
        void *o2 = dalloc(bo), *x2 = dalloc(bx), *y2 = dalloc(bx);
        if (!dpar || !dxr || !dw || !y2) { ok("arpn_rd alloc", false, "hipMalloc failed"); break; }
        std::vector<RadParam> ps = { PI("M", M), PI("n", n), PI("hc", hc), PF("eps", 1e-6), PS("dtype", "bf16") };
        auto ts = [&](void* xm, void* o, void* x, void* y) {
            return std::vector<RadTensor>{ T(xm, RAD_BF16, { M, n }), T(dh, RAD_BF16, { M, W }), T(dpo, RAD_F32, { M, hc }),
                                           T(dcb, RAD_F32, { M, hc * hc }), T(o, RAD_BF16, { M, W }), T(dpr, RAD_F32, { M, hc }),
                                           T(x, RAD_BF16, { M, n }), T(dw, RAD_F32, { n }), T(y, RAD_BF16, { M, n }) };
        };
        std::vector<RadTensor> t0 = ts(dxw, o0, x0, y0), t1 = ts(dxr, o1, x1, y1), t2 = ts(dxb, o2, x2, y2);
        RadArgs a0 = args(t0, ps), a1 = args(t1, ps), a2 = args(t2, ps);
        sw("ds41_mix_wv", 0);
        const int rc0 = r->launch(&a0, nullptr);
        long long q0[5] = { 0, 0, 0, 0, 0 }, q1[5] = { 0, 0, 0, 0, 0 };
        stats(q0, 5);
        const int rc1 = rd(&a1, nullptr, sc, (const unsigned*)dpar, slot16, off5, (int)L, rank, 1);
        stats(q1, 5);
        const int rc2 = rd(&a2, nullptr, sc, (const unsigned*)dpar + 1, slot16, off5, (int)L, rank, 1);   /* other parity */
        (void)hipDeviceSynchronize();
        const long long d = diff32(o0, o1, bo) + diff32(x0, x1, bx) + diff32(y0, y1, bx), dx = diff32(dxr, dxw, bx);
        const long long dc = diff32(o0, o2, bo) + diff32(x0, x2, bx) + diff32(y0, y2, bx) + diff32(dxb, dxw, bx);
        ok(fmt("arpn_rd M=%lld rank %d parity %d: x after the reader = the message, out / xc / y = the stock op over it", (long long)M,
               rank, P).c_str(),
           rc0 == RAD_OK && rc1 == RAD_OK && d == 0 && dx == 0 && q1[4] == q0[4] + 1,
           fmt("rc %d / %d, %lld differing words (out / xc / y), x %lld, ARPN launches %lld -> %lld", rc0, rc1, d, dx, q0[4], q1[4]));
        ok(fmt("arpn_rd M=%lld control: the reader at the other parity differs", (long long)M).c_str(), rc2 == RAD_OK && dc > 0,
           fmt("rc %d, %lld differing words", rc2, dc));
        /* us a call */
        sw("ds41_mix_wv", 0);
        const double u0 = st_time_us([&](int) { r->launch(&a0, nullptr); }, 200, nullptr);
        sw("ds41_mix_wv", 1000);
        const double u1 = st_time_us([&](int) { r->launch(&a0, nullptr); }, 200, nullptr);
        sw("ds41_mix_wv", 0);
        const double u2 = st_time_us([&](int) { rd(&a1, nullptr, sc, (const unsigned*)dpar, slot16, off5, (int)L, rank, 1); },
                                     200, nullptr);
        const double u3 = st_time_us([&](int) { rd(&a1, nullptr, sc, (const unsigned*)dpar, slot16, off5, (int)L, rank, 0); },
                                     200, nullptr);
        info(fmt("arpn_rd M=%lld: stock %.2f, PCV %.2f, reader xw 1 %.2f, reader xw 0 %.2f us a call%s", (long long)M, u0, u1, u2, u3,
                 g_cold > 0 ? " (cold)" : " (warm)"));
        l0 += fmt("%s%lld:%.2f", l0.empty() ? "" : " ", (long long)M, u0);
        l1 += fmt("%s%lld:%.2f", l1.empty() ? "" : " ", (long long)M, u1);
        l2 += fmt("%s%lld:%.2f", l2.empty() ? "" : " ", (long long)M, u2);
        l3 += fmt("%s%lld:%.2f", l3.empty() ? "" : " ", (long long)M, u3);
        dfree_all();
    }
    std::printf("ARPNPERF stock    %s us a call by M (%s)\n", l0.c_str(), g_cold > 0 ? "cold" : "warm");
    std::printf("ARPNPERF PCV      %s us a call by M (%s)\n", l1.c_str(), g_cold > 0 ? "cold" : "warm");
    std::printf("ARPNPERF reader1  %s us a call by M (%s; x stored back)\n", l2.c_str(), g_cold > 0 ? "cold" : "warm");
    std::printf("ARPNPERF reader0  %s us a call by M (%s; x not stored)\n", l3.c_str(), g_cold > 0 ? "cold" : "warm");
    sw("ds41_mix_wv", 0);
    (void)hipFree(sc);
}

}  // namespace i11

static void i11_cases(const Plugin& pl) {
    if (sel("mix_wv") || sel("mhc_mix_bf16")) i11::mx_case(pl);
    if (sel("mix_perf")) i11::mix_perf_case(pl);
    if (sel("pcn_perf")) i11::pcn_perf_case(pl);
    if (sel("arpn_rd")) i11::arpn_rd_case(pl);
}
