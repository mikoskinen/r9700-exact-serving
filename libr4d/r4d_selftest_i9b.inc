/* r4d_selftest_i9b.inc -- ds41-int9b's byte checks on one card (included by r4d_selftest.cpp before device_phase; called
 * from it). The kbench2 checks (12.11.2026, queue-ar/dsmain/kb/bench) ported to the plugin's own rows, each new form held
 * to the stock form it replaces BYTE FOR BYTE, with mutation controls (r4d_i9b_mutate: a deliberately NOT exact variant
 * that a check must catch) and the stock / new form times as info lines:
 *
 *   --case mhc_pcn_mix (= the row mhc_post_collapse_rmsnorm_mix_bf16): lever M1, mhc_post_collapse_rmsnorm_mix vs
 *       mhc_post_collapse_rmsnorm + mhc_mix (the engine's buffers: post / comb read by the first, written by the second)
 *       at M 1 .. 4096 -- out, xc, y, pre, post, comb; mutations 1 (K1's slabs reversed) and 2 (K2's thread count).
 *   --case ix_lds (= ds41_index_score_d128_bf16): lever IX-LDSR2, index_score under fn4 ix_lds 1 vs 0 -- the whole
 *       [M, C] plane -- at 16k / 64k / 136k x ratio 1 / 2 (a 256-row run, MXFP4 keys, 32 heads), a run across two
 *       sequences with padded rows (the mixed-workgroup path); mutation 3 (the WMMA chain reversed).
 *   --case ix_ni (= ds41_index_candidates): lever IX-NI, under fn4 ix_ni 1 vs 0 -- index_score's [0, reach) of every row
 *       (WMMA, WMMA with keep, the scalar decode form with and without keep, padded rows), the dead region left as it
 *       was (poisoned beforehand), index_topk's selections and index_candidates' keep words over the two planes;
 *       mutations 4 (the last live entry unwritten) and 5 (candidates reading the full width of an ix_ni plane).
 *   --case ixw: lever IXW (DRAFTER track round 21), fn4 ix_lds 2 (bit 1) -- a decode run's rows (<= 48) byte for byte = the same rows
 *       inside a 64-row run at ix_lds 0 (the WMMA form by height), at 16 x 3 / 8 x 5 / 16 x 1 rows; control: the scalar decode form
 *       (ix_lds 0 at the decode height) differs from them somewhere (the check sees the form).
 *   --case ixbfr: lever BFR (tp8 loop P38), fn4 ix_lds 6 (bit 2) vs 2 -- the WMMA forms' roundings as selects, byte for byte at the
 *       served shapes (bf16 keys, 16k / 64k / 128k, keep, the decode band, MXFP4), special values + mutation 6; times A B A B. */

namespace i9b {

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
/* Words that differ between two device regions of `bytes` (a multiple of 2). */
static long long diff16(const void* a, const void* b, size_t bytes) {
    std::vector<uint16_t> x = down<uint16_t>(a, bytes / 2), y = down<uint16_t>(b, bytes / 2);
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
/* One launch, synchronised; its rc. */
static int run(const RadKernelInfo* r, std::vector<RadTensor>& ts, std::vector<RadParam>& ps, void* sc = nullptr,
               int64_t sb = 0) {
    RadArgs a = args(ts, ps, sc, sb);
    const int rc = r->launch(&a, (RadStream) nullptr);
    st_stream_sync(nullptr);
    return rc;
}
static void* scratch_for(const RadKernelInfo* r, std::vector<RadTensor>& ts, std::vector<RadParam>& ps, int64_t* sb) {
    *sb = 0;
    if (!r->scratch) return nullptr;
    RadArgs a = args(ts, ps);
    *sb = r->scratch(&a);
    return *sb > 0 ? dalloc((size_t)*sb) : nullptr;
}
static void info(const std::string& s) { std::printf("  info  %s\n", s.c_str()); }

/* ======================================================================= lever M1 */
static void m1_case(const Plugin& pl) {
    const RadKernelInfo* rmix = find(pl, "mhc_mix_bf16");
    const RadKernelInfo* rpcn = find(pl, "mhc_post_collapse_rmsnorm_bf16");
    const RadKernelInfo* rfus = find(pl, "mhc_post_collapse_rmsnorm_mix_bf16");
    auto mutate = (void (*)(int))dlsym(pl.h, "r4d_i9b_mutate");
    if (!rmix || !rpcn || !rfus || !mutate) {
        ok("mhc_post_collapse_rmsnorm_mix rows", false, "a row or r4d_i9b_mutate absent");
        return;
    }
    constexpr int64_t n = 5120, hc = 4, W = hc * n, MIX = hc * (hc + 2), iters = 20;
    const double eps = 1e-6, heps = 1e-6;
    g_rs = 0x5EED0001ull;
    auto fill = [&](std::vector<float>& v, size_t cnt, double sc, double off) {
        v.resize(cnt);
        for (auto& x : v) x = (float)(gauss() * sc + off);
    };
    std::vector<float> fn9, base9, scale9, fn10, base10, scale10, norm10;
    fill(fn9, (size_t)MIX * W, 0.01, 0);
    fill(base9, MIX, 0.5, 0);
    fill(scale9, 3, 0.1, 0.5);
    fill(fn10, (size_t)MIX * W, 0.01, 0);
    fill(base10, MIX, 0.5, 0);
    fill(scale10, 3, 0.1, 0.5);
    fill(norm10, n, 0.2, 1.0);
    const int64_t Ms[] = { 1, 8, 33, 130, 512, 1000, 4096 };
    for (int64_t M : Ms) {
        void *dfn9 = up(fn9), *dbase9 = up(base9), *dscale9 = up(scale9);
        void *dfn10 = up(fn10), *dbase10 = up(base10), *dscale10 = up(scale10), *dnorm = up(norm10);
        std::vector<uint16_t> h1((size_t)(M * W)), xin((size_t)(M * n));
        for (int64_t r = 0; r < M; ++r) {
            const double rs = std::ldexp(1.0, (int)(rnd() % 3) - 1);
            for (int64_t i = 0; i < W; ++i) h1[(size_t)(r * W + i)] = bf((float)(gauss() * rs));
            for (int64_t i = 0; i < n; ++i) xin[(size_t)(r * n + i)] = bf((float)(gauss() * 0.3));
        }
        void *dh1 = up(h1), *dxin = up(xin);
        void *pre_f = dalloc(M * hc * 4), *post = dalloc(M * hc * 4), *comb = dalloc(M * hc * hc * 4);
        if (!dfn9 || !dh1 || !pre_f || !post || !comb) { ok("mhc_pcn_mix alloc", false, "hipMalloc failed"); dfree_all(); return; }
        auto mix_ts = [&](void* h, void* fn, void* sc, void* bs, void* pre, void* po, void* cb) {
            return std::vector<RadTensor>{ T(h, RAD_BF16, { M, W }), T(fn, RAD_F32, { MIX, W }), T(sc, RAD_F32, { 3 }),
                                           T(bs, RAD_F32, { MIX }), T(pre, RAD_F32, { M, hc }), T(po, RAD_F32, { M, hc }),
                                           T(cb, RAD_F32, { M, hc * hc }) };
        };
        std::vector<RadParam> mps = { PI("M", M), PI("n", n), PI("hc", hc), PI("iterations", iters), PF("eps", eps),
                                      PF("hc_eps", heps), PS("dtype", "bf16") };
        /* the previous connection's gates (pcn's inputs): the stock mhc_mix over h1 with "blk.9"'s weights */
        std::vector<RadTensor> t9 = mix_ts(dh1, dfn9, dscale9, dbase9, pre_f, post, comb);
        int64_t sb9 = 0;
        void* scr = scratch_for(rmix, t9, mps, &sb9);
        if (run(rmix, t9, mps, scr, sb9) != RAD_OK) { ok("mhc_pcn_mix inputs (mhc_mix)", false, "rc"); dfree_all(); return; }
        const size_t bh = (size_t)(M * W * 2), bx = (size_t)(M * n * 2), bp = (size_t)(M * hc * 4), bc = (size_t)(M * hc * hc * 4);
        /* the two forms' outputs: R (the stock pair) and F (the fused op); post / comb start as the inputs in both */
        void *h0R = dalloc(bh), *xcR = dalloc(bx), *yR = dalloc(bx), *preR = dalloc(bp), *postR = dalloc(bp), *combR = dalloc(bc);
        void *h0F = dalloc(bh), *xcF = dalloc(bx), *yF = dalloc(bx), *preF = dalloc(bp), *postF = dalloc(bp), *combF = dalloc(bc);
        if (!combF) { ok("mhc_pcn_mix alloc", false, "hipMalloc failed"); dfree_all(); return; }
        auto pcn_ts = [&](void* po, void* cb, void* h0, void* xc, void* y) {
            return std::vector<RadTensor>{ T(dxin, RAD_BF16, { M, n }), T(dh1, RAD_BF16, { M, W }), T(po, RAD_F32, { M, hc }),
                                           T(cb, RAD_F32, { M, hc * hc }), T(h0, RAD_BF16, { M, W }), T(pre_f, RAD_F32, { M, hc }),
                                           T(xc, RAD_BF16, { M, n }), T(dnorm, RAD_F32, { n }), T(y, RAD_BF16, { M, n }) };
        };
        std::vector<RadParam> pps = { PI("M", M), PI("n", n), PI("hc", hc), PF("eps", eps), PS("dtype", "bf16") };
        std::vector<RadParam> fps = { PI("M", M), PI("n", n), PI("hc", hc), PI("iterations", iters), PF("eps", eps),
                                      PF("hc_eps", heps), PS("dtype", "bf16") };
        std::vector<RadTensor> tp = pcn_ts(postR, combR, h0R, xcR, yR);
        std::vector<RadTensor> tm = mix_ts(h0R, dfn10, dscale10, dbase10, preR, postR, combR);
        std::vector<RadTensor> tf = pcn_ts(postF, combF, h0F, xcF, yF);
        tf.push_back(T(dfn10, RAD_F32, { MIX, W }));
        tf.push_back(T(dscale10, RAD_F32, { 3 }));
        tf.push_back(T(dbase10, RAD_F32, { MIX }));
        tf.push_back(T(preF, RAD_F32, { M, hc }));
        int64_t sbf = 0;
        void* scf = scratch_for(rfus, tf, fps, &sbf);
        auto reset = [&](bool fused) {   /* post / comb back to the inputs, the outputs poisoned */
            void* po = fused ? postF : postR;
            void* cb = fused ? combF : combR;
            st_memcpy(po, post, bp, hipMemcpyDeviceToDevice);
            st_memcpy(cb, comb, bc, hipMemcpyDeviceToDevice);
            st_memset(fused ? h0F : h0R, 0xA5, bh);
            st_memset(fused ? xcF : xcR, 0xA5, bx);
            st_memset(fused ? yF : yR, 0xA5, bx);
            st_memset(fused ? preF : preR, 0xA5, bp);
        };
        reset(false);
        const int rc1 = run(rpcn, tp, pps), rc2 = run(rmix, tm, mps, scr, sb9);
        reset(true);
        const int rc3 = run(rfus, tf, fps, scf, sbf);
        if (rc1 != RAD_OK || rc2 != RAD_OK || rc3 != RAD_OK) {
            ok(fmt("mhc_post_collapse_rmsnorm_mix M=%lld launches", (long long)M).c_str(), false,
               fmt("rc pcn %d mix %d fused %d", rc1, rc2, rc3));
            dfree_all();
            continue;
        }
        const long long d_h0 = diff16(h0R, h0F, bh), d_xc = diff16(xcR, xcF, bx), d_y = diff16(yR, yF, bx);
        const long long d_pre = diff16(preR, preF, bp), d_po = diff16(postR, postF, bp), d_cb = diff16(combR, combF, bc);
        ok(fmt("mhc_post_collapse_rmsnorm_mix byte for byte vs mhc_post_collapse_rmsnorm + mhc_mix, M=%lld (out, xc, y, "
               "pre, post, comb)", (long long)M).c_str(),
           d_h0 + d_xc + d_y + d_pre + d_po + d_cb == 0,
           fmt("differing 16-bit words: out %lld xc %lld y %lld pre %lld post %lld comb %lld", d_h0, d_xc, d_y, d_pre, d_po,
               d_cb));
        if (M == 1000) {   /* mutation controls: each must be caught */
            mutate(1);
            reset(true);
            run(rfus, tf, fps, scf, sbf);
            const long long m1 = diff16(preR, preF, bp) + diff16(postR, postF, bp) + diff16(combR, combF, bc);
            mutate(2);
            reset(true);
            run(rfus, tf, fps, scf, sbf);
            const long long m2 = diff16(yR, yF, bx);
            mutate(0);
            ok(fmt("mutation 1 (K1's slabs in reverse order: the mix's partial order) caught, M=%lld", (long long)M).c_str(),
               m1 > 0, "pre/post/comb identical: the check would not see a reordered projection");
            ok(fmt("mutation 2 (K2 at another virtual-thread count: the norm's order) caught, M=%lld", (long long)M).c_str(),
               m2 > 0, "y identical: the check would not see a reordered norm");
        }
        if (M >= 512) {
            const int it = M >= 4096 ? 20 : 50;
            RadArgs ap = args(tp, pps), am = args(tm, mps, scr, sb9), af = args(tf, fps, scf, sbf);
            const double tpair = st_time_us([&](int) { rpcn->launch(&ap, nullptr); rmix->launch(&am, nullptr); }, it, nullptr);
            const double tfus = st_time_us([&](int) { rfus->launch(&af, nullptr); }, it, nullptr);
            info(fmt("mhc_pcn_mix M=%lld: pair (mhc_post_collapse_rmsnorm + mhc_mix) %.1f us, fused %.1f us (%+.1f %%)",
                     (long long)M, tpair, tfus, 100.0 * (tfus - tpair) / tpair));
        }
        dfree_all();
    }
}

/* ======================================================================= levers IX-LDSR2 / IX-NI */
constexpr int64_t kH = 32, kD = 128, kKeyB = 80;   /* heads, dim, MXFP4 key bytes */

struct IxSeq {
    int64_t rows, pos0, ctx;   /* its rows in the run, the first row's position, the entries mapped (>= reach) */
};
/* One indexer pass on the card: a run of R plane rows over a step of T (= sum of rows) rows of one or more sequences,
 * their keys in an MXFP4 cache (an entry a block, block size = ratio), ~1 % of the entries unmapped. */
struct IxCase {
    int64_t R = 0, T = 0, C = 0, ratio = 1, S = 0, nblk = 0, nbt = 0;
    void *q = nullptr, *w = nullptr, *kc = nullptr, *bt = nullptr, *pos = nullptr, *cu = nullptr;
    std::vector<int32_t> hpos;
    bool kbf = false;   /* tp8 loop P38: bf16 keys (key_format unset: the served index caches, 256 bytes an entry) */
    /* bf16keys: the cache as bf16 values over 30 binades; specials: the non-finite path (some rows' q huge -> dots overflow
     * to +-inf, NaN words with payloads in q / w, +-inf and signed-zero weights) -- tp8 loop P38's byte checks */
    bool build(int64_t R_, int64_t ratio_, const std::vector<IxSeq>& sq, bool bf16keys = false, bool specials = false) {
        kbf = bf16keys;
        R = R_;
        ratio = ratio_;
        S = (int64_t)sq.size();
        T = 0;
        int64_t maxreach = 0;
        nbt = 0;
        for (const IxSeq& s : sq) {
            T += s.rows;
            const int64_t reach = (s.pos0 + s.rows) / ratio;
            maxreach = std::max(maxreach, reach);
            nbt = std::max(nbt, std::max(s.ctx, reach) + 8);
        }
        /* the plane's width: the step's live bound, ~3 % of bucket slack past its furthest reach (deepseek41 `live`) */
        C = maxreach + maxreach / 32 + 2048 / ratio + 1;
        std::vector<int32_t> cuv((size_t)S + 1, 0), btv((size_t)(S * nbt), -1);
        hpos.assign((size_t)T, 0);
        int64_t r0 = 0, b0 = 0;
        for (int64_t si = 0; si < S; ++si) {
            const IxSeq& s = sq[(size_t)si];
            for (int64_t m = 0; m < s.rows; ++m) hpos[(size_t)(r0 + m)] = (int32_t)(s.pos0 + m);
            r0 += s.rows;
            cuv[(size_t)si + 1] = (int32_t)r0;
            for (int64_t j = 0; j < nbt; ++j)
                btv[(size_t)(si * nbt + j)] = j < s.ctx && rnd() % 97 != 5 ? (int32_t)(b0 + j) : -1;
            b0 += s.ctx;
        }
        nblk = b0;
        /* the block table points into a shuffled cache: entry j of sequence s -> block (b0 + j) * 7919 % nblk */
        for (auto& v : btv)
            if (v >= 0) v = (int32_t)(((int64_t)v * 7919) % nblk);
        std::vector<uint8_t> kb((size_t)(nblk * (kbf ? kD * 2 : kKeyB)), 0);
        if (kbf) {
            uint16_t* k16 = (uint16_t*)kb.data();
            for (int64_t i = 0; i < nblk * kD; ++i) k16[i] = bf((float)(gauss() * std::ldexp(1.0, (int)(rnd() % 30) - 15)));
        } else
            for (int64_t e = 0; e < nblk; ++e) {
                uint8_t* p = &kb[(size_t)(e * kKeyB)];
                for (int i = 0; i < 64; ++i) p[i] = (uint8_t)rnd();
                for (int i = 0; i < 4; ++i) p[64 + i] = (uint8_t)(110 + rnd() % 31);   /* 2^-17 .. 2^13: sums that round */
            }
        std::vector<uint16_t> qv((size_t)(T * kH * kD)), wv((size_t)(T * kH));
        /* q: full bf16 mantissas over a few binades (stress, as kbench2's: the engine's q is the fp4 round trip's grid, whose
         * dots against MXFP4 keys are nearly always exact in f32 whatever the order -- data on which a reordered dot would
         * pass; these round, so the mutation control below must see a reordered chain) */
        for (auto& x : qv) x = bf((float)(gauss() * std::ldexp(1.0, (int)(rnd() % 7) - 3)));
        for (auto& x : wv) x = bf((float)(gauss() * 0.5));
        if (specials)
            for (int64_t m = 0; m < T; ++m) {
                const uint64_t r = rnd() % 5;
                uint16_t* qm = &qv[(size_t)(m * kH * kD)];
                if (r == 1)
                    for (int64_t i = 0; i < kH * kD; i += 1 + (int64_t)(rnd() % 3))
                        qm[i] = (uint16_t)((0x7e00u + rnd() % 0x80u) | (rnd() & 1 ? 0x8000u : 0u));
                if (r == 2) qm[rnd() % (uint64_t)(kH * kD)] = (uint16_t)(0x7f81u + rnd() % 0x7eu);
                uint16_t* wm = &wv[(size_t)(m * kH)];
                for (int64_t h = 0; h < kH; ++h) {
                    const uint64_t x = rnd() % 16;
                    if (x == 0) wm[h] = 0x7f80u;
                    if (x == 1) wm[h] = 0xff80u;
                    if (x == 2) wm[h] = (uint16_t)(rnd() & 1 ? 0x8000u : 0u);
                    if (x == 3 && r == 3) wm[h] = 0x7fc1u;
                }
            }
        q = up(qv);
        w = up(wv);
        kc = up(kb);
        bt = up(btv);
        pos = up(hpos);
        cu = up(cuv);
        return q && w && kc && bt && pos && cu;
    }
    int64_t reach(int64_t m) const { return m < T && m < R ? ((int64_t)hpos[(size_t)m] + 1) / ratio : 0; }
    std::vector<RadTensor> score_ts(void* sc, void* keep, int64_t kw) const {
        std::vector<RadTensor> t = { T_(q, RAD_BF16, { T, kH * kD }), T_(w, RAD_BF16, { T, kH }),
                                     T_(kc, RAD_BF16, { nblk, 1, ratio, (kbf ? kD : kKeyB / 2) / ratio }), T_(bt, RAD_I32, { S, nbt }),
                                     T_(pos, RAD_I32, { T }), T_(cu, RAD_I32, { S + 1 }), T_(sc, RAD_F32, { R, C }) };
        if (keep) t.push_back(T_(keep, RAD_I32, { R, kw }));
        return t;
    }
    std::vector<RadParam> score_ps(int64_t block) const {
        std::vector<RadParam> p = { PI("M", R), PI("heads", kH), PI("dim", kD), PI("ratio", ratio), PI("width", C),
                                    PF("wscale", 1.0 / std::sqrt((double)kD * (double)kH)), PS("dtype", "bf16"),
                                    PI("row_part", 0) };
        if (!kbf) p.push_back(PS("key_format", "mxfp4"));
        if (block > 0) p.push_back(PI("block", block));
        return p;
    }
    static RadTensor T_(void* d, uint32_t dt, std::vector<int64_t> s) { return ::T(d, dt, std::move(s)); }
};
static int64_t kwords(int64_t C, int64_t block) { return ((C + block - 1) / block + 31) / 32; }

struct IxHooks {
    int (*sw)(const char*, int) = nullptr;
    void (*mutate)(int) = nullptr;
    const RadKernelInfo *score = nullptr, *cand = nullptr, *topk = nullptr;
    bool get(const Plugin& pl) {
        sw = (int (*)(const char*, int))dlsym(pl.h, "rad_fn4_switch");
        mutate = (void (*)(int))dlsym(pl.h, "r4d_i9b_mutate");
        score = find(pl, "ds41_index_score_d128_bf16");
        cand = find(pl, "ds41_index_candidates");
        topk = find(pl, "ds41_index_topk");
        return sw && mutate && score && cand && topk;
    }
};

static void lds_case(const Plugin& pl) {
    IxHooks hk;
    if (!hk.get(pl)) { ok("ix_lds hooks", false, "rad_fn4_switch / r4d_i9b_mutate / an index row absent"); return; }
    if (hk.sw("ix_lds", 1) != 1 || hk.sw("ix_lds", 0) != 1) { ok("ix_lds switch", false, "ix_lds not taken"); return; }
    hk.sw("ix_ni", 0);
    g_rs = 0x5EED0002ull;
    struct LC { const char* what; int64_t ratio; std::vector<IxSeq> sq; int64_t R; bool timed; };
    auto run7 = [](int64_t ctx, int64_t ratio) {   /* run 7 of a 4096-row prefill chunk ending at ctx (kbench2's) */
        return std::vector<IxSeq>{ { 256, ctx - 4096 + 7 * 256, ctx / ratio + 16 } };
    };
    const LC cases[] = {
        { "ctx 16384, ratio 1", 1, run7(16384, 1), 256, true },  { "ctx 16384, ratio 2", 2, run7(16384, 2), 256, true },
        { "ctx 65536, ratio 1", 1, run7(65536, 1), 256, true },  { "ctx 65536, ratio 2", 2, run7(65536, 2), 256, true },
        { "ctx 139264, ratio 1", 1, run7(139264, 1), 256, true }, { "ctx 139264, ratio 2", 2, run7(139264, 2), 256, true },
        { "two sequences in a run (rows 0-99 at ctx ~30k, 100-199 at ~9k), 56 padded rows, ratio 1", 1,
          { { 100, 30000, 30200 }, { 100, 9000, 9200 } }, 256, false },
    };
    for (const LC& lc : cases) {
        IxCase c;
        if (!c.build(lc.R, lc.ratio, lc.sq)) { ok("ix_lds alloc", false, "hipMalloc failed"); dfree_all(); return; }
        const size_t bytes = (size_t)(c.R * c.C * 4);
        void *s0 = dalloc(bytes), *s1 = dalloc(bytes);
        if (!s0 || !s1) { ok("ix_lds alloc", false, "hipMalloc failed"); dfree_all(); return; }
        std::vector<RadTensor> t0 = c.score_ts(s0, nullptr, 0), t1 = c.score_ts(s1, nullptr, 0);
        std::vector<RadParam> ps = c.score_ps(0);
        st_memset(s0, 0x7F, bytes);
        st_memset(s1, 0x7F, bytes);
        hk.sw("ix_lds", 0);
        const int rc0 = run(hk.score, t0, ps);
        hk.sw("ix_lds", 1);
        const int rc1 = run(hk.score, t1, ps);
        const long long d = diff16(s0, s1, bytes);
        ok(fmt("index_score ix_lds byte for byte vs the stock WMMA form, %s (the whole %lld x %lld plane)", lc.what,
               (long long)c.R, (long long)c.C).c_str(),
           rc0 == RAD_OK && rc1 == RAD_OK && d == 0, fmt("rc %d / %d, differing 16-bit words %lld", rc0, rc1, d));
        if (lc.ratio == 1 && lc.sq[0].pos0 == 65536 - 4096 + 7 * 256) {   /* the mutation control at 64k */
            hk.mutate(3);
            st_memset(s1, 0x7F, bytes);
            run(hk.score, t1, ps);
            hk.mutate(0);
            const long long dm = diff16(s0, s1, bytes);
            ok("mutation 3 (the LDS form's WMMA chain in reverse order) caught, ctx 65536 ratio 1", dm > 0,
               "the plane identical: the check would not see another dot order");
        }
        if (lc.timed) {
            RadArgs a0 = args(t0, ps), a1 = args(t1, ps);
            hk.sw("ix_lds", 0);
            const double u0 = st_time_us([&](int) { hk.score->launch(&a0, nullptr); }, 10, nullptr);
            hk.sw("ix_lds", 1);
            const double u1 = st_time_us([&](int) { hk.score->launch(&a1, nullptr); }, 10, nullptr);
            info(fmt("index_score %s, 256-row run: stock %.0f us, ix_lds %.0f us (%+.1f %%)", lc.what, u0, u1,
                     100.0 * (u1 - u0) / u0));
        }
        hk.sw("ix_lds", 0);
        dfree_all();
    }
}

/* Every row's [0, min(reach, C)) of two planes byte for byte, and how many words past it differ from the poison. */
static void ni_compare(const IxCase& c, int64_t rows, const void* s0, const void* s1, uint32_t poison, long long* live_diff,
                       long long* dead_written) {
    std::vector<uint32_t> a = down<uint32_t>(s0, (size_t)(c.R * c.C)), b = down<uint32_t>(s1, (size_t)(c.R * c.C));
    *live_diff = 0;
    *dead_written = 0;
    for (int64_t m = 0; m < rows; ++m) {
        const int64_t r = std::min(c.reach(m), c.C);
        for (int64_t j = 0; j < c.C; ++j) {
            const size_t i = (size_t)(m * c.C + j);
            if (j < r) *live_diff += a[i] != b[i];
            else *dead_written += b[i] != poison;
        }
    }
}

static void ni_case(const Plugin& pl) {
    IxHooks hk;
    if (!hk.get(pl)) { ok("ix_ni hooks", false, "rad_fn4_switch / r4d_i9b_mutate / an index row absent"); return; }
    if (hk.sw("ix_ni", 1) != 1 || hk.sw("ix_ni", 0) != 1) { ok("ix_ni switch", false, "ix_ni not taken"); return; }
    hk.sw("ix_lds", 0);
    g_rs = 0x5EED0003ull;
    const uint32_t poison = 0x7F000000u;   /* 1.7e38: a dead word read as a score would win every selection */
    const int64_t topk = 512, block = 8, kblocks = 64;
    struct NC { const char* what; int64_t ratio, R; std::vector<IxSeq> sq; bool keep, cand, mut; };
    auto run7 = [](int64_t ctx, int64_t ratio) { return std::vector<IxSeq>{ { 256, ctx - 4096 + 7 * 256, ctx / ratio + 16 } }; };
    std::vector<IxSeq> dec;   /* 8 decode rows of 8 sequences at 3k .. 60k */
    for (int i = 0; i < 8; ++i) dec.push_back({ 1, 3000 + 8000 * i + (int64_t)(rnd() % 997), (3000 + 8000 * i + 1000) });
    const NC cases[] = {
        { "WMMA form, ctx 16384, ratio 1", 1, 256, run7(16384, 1), false, true, true },
        { "WMMA form, ctx 16384, ratio 2", 2, 256, run7(16384, 2), false, false, false },
        { "WMMA form, ctx 65536, ratio 1", 1, 256, run7(65536, 1), false, true, false },
        { "WMMA form, ctx 65536, ratio 2", 2, 256, run7(65536, 2), false, false, false },
        { "WMMA form with keep, ctx 65536, ratio 1", 1, 256, run7(65536, 1), true, false, false },
        { "the scalar decode form, 8 rows of 8 sequences at 3k .. 60k, ratio 1", 1, 8, dec, false, true, false },
        { "the scalar decode form with keep, 8 rows, ratio 1", 1, 8, dec, true, false, false },
        { "a run of 200 rows padded to 256 (rows past the step), ratio 2", 2, 256, { { 200, 20000, 10200 } }, false, true,
          false },
    };
    for (const NC& nc : cases) {
        IxCase c;
        if (!c.build(nc.R, nc.ratio, nc.sq)) { ok("ix_ni alloc", false, "hipMalloc failed"); dfree_all(); return; }
        const int64_t rows = std::min(c.T, c.R), kw = kwords(c.C, block);
        const size_t bytes = (size_t)(c.R * c.C * 4);
        void *s0 = dalloc(bytes), *s1 = dalloc(bytes);
        void* keep = nc.keep ? dalloc((size_t)(c.R * kw * 4)) : nullptr;
        void *sel0 = dalloc((size_t)(rows * topk * 4)), *sel1 = dalloc((size_t)(rows * topk * 4));
        void *k0 = dalloc((size_t)(rows * kw * 4)), *k1 = dalloc((size_t)(rows * kw * 4));
        if (!s0 || !s1 || !sel0 || !sel1 || !k0 || !k1 || (nc.keep && !keep)) {
            ok("ix_ni alloc", false, "hipMalloc failed");
            dfree_all();
            return;
        }
        auto fillp = [&](void* p) {
            std::vector<uint32_t> v((size_t)(c.R * c.C), poison);
            st_memcpy(p, v.data(), bytes, hipMemcpyHostToDevice);
        };
        if (nc.keep) {   /* the candidate layer's keep: random blocks below reach, the newest pinned */
            std::vector<int32_t> kv((size_t)(c.R * kw), 0);
            for (int64_t m = 0; m < rows; ++m) {
                const int64_t nb = (c.reach(m) + block - 1) / block;
                for (int64_t b = 0; b < nb; ++b)
                    if (rnd() % 4 == 0 || b == nb - 1) kv[(size_t)(m * kw + b / 32)] |= (int32_t)(1u << (b % 32));
            }
            st_memcpy(keep, kv.data(), kv.size() * 4, hipMemcpyHostToDevice);
        }
        std::vector<RadTensor> t0 = c.score_ts(s0, keep, kw), t1 = c.score_ts(s1, keep, kw);
        std::vector<RadParam> ps = c.score_ps(nc.keep ? block : 0);
        fillp(s0);
        fillp(s1);
        hk.sw("ix_ni", 0);
        const int rc0 = run(hk.score, t0, ps);
        hk.sw("ix_ni", 1);
        const int rc1 = run(hk.score, t1, ps);
        long long ld = 0, dw = 0;
        ni_compare(c, c.R, s0, s1, poison, &ld, &dw);
        ok(fmt("index_score ix_ni byte for byte below every row's reach vs the stock op, %s", nc.what).c_str(),
           rc0 == RAD_OK && rc1 == RAD_OK && ld == 0, fmt("rc %d / %d, differing words below reach %lld", rc0, rc1, ld));
        ok(fmt("index_score ix_ni writes nothing past a row's reach, %s", nc.what).c_str(), dw == 0,
           fmt("%lld dead words written", dw));
        /* index_topk over the two planes (its rows: the step's), the keep where the layer reads one */
        auto topk_on = [&](void* sc, void* sel) {
            std::vector<RadTensor> t = { T(sc, RAD_F32, { rows, c.C }), T(keep, RAD_I32, { rows, kw }),
                                         T(c.pos, RAD_I32, { rows }), T(sel, RAD_I32, { rows, topk }) };
            if (!keep) absent(t[1]);
            t[0].stride[0] = c.C;
            std::vector<RadParam> p = { PI("M", rows), PI("width", c.C), PI("topk", topk), PI("ratio", c.ratio) };
            if (keep) p.push_back(PI("block", block));
            int64_t sb = 0;
            void* scr = scratch_for(hk.topk, t, p, &sb);
            return run(hk.topk, t, p, scr, sb);
        };
        hk.sw("ix_ni", 0);
        const int rt0 = topk_on(s0, sel0);
        hk.sw("ix_ni", 1);
        const int rt1 = topk_on(s1, sel1);
        const long long dsel = diff16(sel0, sel1, (size_t)(rows * topk * 4));
        ok(fmt("index_topk's selection byte for byte over the ix_ni plane, %s", nc.what).c_str(),
           rt0 == RAD_OK && rt1 == RAD_OK && dsel == 0, fmt("rc %d / %d, differing words %lld", rt0, rt1, dsel));
        auto cand_on = [&](void* sc, void* kout) {
            std::vector<RadTensor> t = { T(sc, RAD_F32, { rows, c.C }), T(c.pos, RAD_I32, { rows }),
                                         T(kout, RAD_I32, { rows, kw }) };
            std::vector<RadParam> p = { PI("M", rows), PI("width", c.C), PI("block", block), PI("topk_blocks", kblocks),
                                        PI("ratio", c.ratio) };
            return run(hk.cand, t, p);
        };
        if (nc.cand) {
            st_memset(k0, 0x55, (size_t)(rows * kw * 4));
            st_memset(k1, 0x55, (size_t)(rows * kw * 4));
            hk.sw("ix_ni", 0);
            const int rk0 = cand_on(s0, k0);
            hk.sw("ix_ni", 1);
            const int rk1 = cand_on(s1, k1);
            const long long dk = diff16(k0, k1, (size_t)(rows * kw * 4));
            ok(fmt("index_candidates' keep words byte for byte over the ix_ni plane (read below reach), %s", nc.what).c_str(),
               rk0 == RAD_OK && rk1 == RAD_OK && dk == 0, fmt("rc %d / %d, differing words %lld", rk0, rk1, dk));
        }
        if (nc.mut) {   /* mutation controls on the first case */
            hk.mutate(4);
            fillp(s1);
            run(hk.score, t1, ps);
            hk.mutate(0);
            long long ld4 = 0, dw4 = 0;
            ni_compare(c, c.R, s0, s1, poison, &ld4, &dw4);
            ok(fmt("mutation 4 (ix_ni leaving each row's last live entry unwritten) caught, %s", nc.what).c_str(), ld4 > 0,
               "below reach identical: the check would not see a lost entry");
            fillp(s1);
            run(hk.score, t1, ps);   /* the ix_ni plane again */
            hk.mutate(5);
            st_memset(k1, 0x55, (size_t)(rows * kw * 4));
            cand_on(s1, k1);
            hk.mutate(0);
            st_memset(k0, 0x55, (size_t)(rows * kw * 4));
            hk.sw("ix_ni", 0);
            cand_on(s0, k0);
            hk.sw("ix_ni", 1);
            const long long dk5 = diff16(k0, k1, (size_t)(rows * kw * 4));
            ok(fmt("mutation 5 (index_candidates reading the full width of an ix_ni plane) caught, %s", nc.what).c_str(),
               dk5 > 0, "keep identical: the check would not see dead words read");
        }
        if (nc.R == 256 && !nc.keep && c.T == c.R) {
            RadArgs a0 = args(t0, ps), a1 = args(t1, ps);
            hk.sw("ix_ni", 0);
            const double u0 = st_time_us([&](int) { hk.score->launch(&a0, nullptr); }, 10, nullptr);
            hk.sw("ix_ni", 1);
            const double u1 = st_time_us([&](int) { hk.score->launch(&a1, nullptr); }, 10, nullptr);
            info(fmt("index_score %s (plane width %lld = the step's live bound), 256-row run: stock %.0f us, ix_ni %.0f us "
                     "(%+.1f %%)", nc.what, (long long)c.C, u0, u1, 100.0 * (u1 - u0) / u0));
        }
        hk.sw("ix_ni", 0);
        dfree_all();
    }
}

/* lever IXW (DRAFTER track round 21): index_score's decode band on the WMMA form under fn4 ix_lds 2 -- a row's score the same at every
 * pass height (rule B against its own reference). The decode run (R = T rows) and a 64-row run of the same step (rows from T on past
 * the step) are built from one seed, so their operands are the same bytes; the first T rows of the two planes are compared. */
static void ixw_case(const Plugin& pl) {
    IxHooks hk;
    if (!hk.get(pl)) { ok("ixw hooks", false, "rad_fn4_switch / r4d_i9b_mutate / an index row absent"); return; }
    if (hk.sw("ix_lds", 2) != 1 || hk.sw("ix_lds", 0) != 1) { ok("ixw switch", false, "ix_lds 2 not taken (a libr4d before lever IXW)"); return; }
    hk.sw("ix_ni", 0);
    g_rs = 0x5EED0021ull;
    std::vector<IxSeq> d16x3, d8x5, d16x1;
    for (int i = 0; i < 16; ++i) { const int64_t p = 2000 + 3700 * i + (int64_t)(rnd() % 997); d16x3.push_back({ 3, p, p + 1000 }); }
    for (int i = 0; i < 8; ++i) { const int64_t p = 4000 + 7000 * i + (int64_t)(rnd() % 997); d8x5.push_back({ 5, p, p + 1000 }); }
    for (int i = 0; i < 16; ++i) { const int64_t p = 1000 + 9000 * i + (int64_t)(rnd() % 997); d16x1.push_back({ 1, p, p + 1000 }); }
    struct WC { const char* what; int64_t ratio; const std::vector<IxSeq>* sq; };
    const WC cases[] = { { "16 x 3 decode rows at 2k .. 58k, ratio 1", 1, &d16x3 }, { "8 x 5 decode rows at 4k .. 53k, ratio 2", 2, &d8x5 },
                         { "16 x 1 decode rows at 1k .. 136k, ratio 1", 1, &d16x1 } };
    for (const WC& wc : cases) {
        int64_t T = 0;
        for (const IxSeq& q : *wc.sq) T += q.rows;
        IxCase cd, ct;
        g_rs = 0x5EED0022ull;
        const bool bd = cd.build(T, wc.ratio, *wc.sq);
        g_rs = 0x5EED0022ull;
        const bool bt = ct.build(64, wc.ratio, *wc.sq);
        if (!bd || !bt || cd.C != ct.C) { ok("ixw alloc", false, "hipMalloc failed or planes differ in width"); dfree_all(); return; }
        const size_t bd_ = (size_t)(T * cd.C * 4), bt_ = (size_t)(64 * ct.C * 4);
        void *sw = dalloc(bd_), *ss = dalloc(bd_), *stl = dalloc(bt_);
        if (!sw || !ss || !stl) { ok("ixw alloc", false, "hipMalloc failed"); dfree_all(); return; }
        std::vector<RadTensor> tw = cd.score_ts(sw, nullptr, 0), ts = cd.score_ts(ss, nullptr, 0), tt = ct.score_ts(stl, nullptr, 0);
        std::vector<RadParam> pd = cd.score_ps(0), pt = ct.score_ps(0);
        st_memset(sw, 0x7F, bd_);
        st_memset(ss, 0x7F, bd_);
        st_memset(stl, 0x7F, bt_);
        hk.sw("ix_lds", 2);
        const int rcw = run(hk.score, tw, pd);
        hk.sw("ix_lds", 0);
        const int rcs = run(hk.score, ts, pd), rct = run(hk.score, tt, pt);
        const long long d = diff16(sw, stl, bd_), dc = diff16(ss, sw, bd_);
        ok(fmt("index_score ix_lds 2, %s: byte for byte the same rows in a 64-row WMMA run at ix_lds 0 (%lld x %lld)", wc.what, (long long)T,
               (long long)cd.C).c_str(),
           rcw == RAD_OK && rcs == RAD_OK && rct == RAD_OK && d == 0, fmt("rc %d / %d / %d, differing 16-bit words %lld", rcw, rcs, rct, d));
        ok(fmt("control: the scalar decode form (ix_lds 0) differs from them, %s", wc.what).c_str(), dc > 0,
           "identical: the check could not see which form ran");
        RadArgs aw = args(tw, pd), as = args(ts, pd);
        hk.sw("ix_lds", 0);
        const double u0 = st_time_us([&](int) { hk.score->launch(&as, nullptr); }, 10, nullptr);
        hk.sw("ix_lds", 2);
        const double u1 = st_time_us([&](int) { hk.score->launch(&aw, nullptr); }, 10, nullptr);
        info(fmt("index_score %s: scalar decode form %.0f us, ix_lds 2 %.0f us (%+.1f %%); %lld of %lld 16-bit words differ from the scalar form",
                 wc.what, u0, u1, 100.0 * (u1 - u0) / u0, dc, (long long)(bd_ / 2)));
        /* with keep (the candidate restriction, live >= RADIANCE_DS41_KEEP_MIN_LIVE in serving): a quarter of the blocks below reach
         * + the newest, block 16; ix_lds 2's keep form at the decode height = the same rows of a 64-row keep run at ix_lds 0 */
        {
            const int64_t block = 16, kw = kwords(cd.C, block);
            std::vector<int32_t> kv((size_t)(64 * kw), 0);
            for (int64_t m = 0; m < T; ++m) {
                const int64_t nb = (cd.reach(m) + block - 1) / block;
                for (int64_t b = 0; b < nb; ++b)
                    if (rnd() % 4 == 0 || b == nb - 1) kv[(size_t)(m * kw + b / 32)] |= (int32_t)(1u << (b % 32));
            }
            void *kd = dalloc((size_t)(T * kw * 4)), *kt = dalloc(kv.size() * 4);
            if (!kd || !kt) { ok("ixw alloc", false, "hipMalloc failed"); dfree_all(); return; }
            st_memcpy(kd, kv.data(), (size_t)(T * kw * 4), hipMemcpyHostToDevice);
            st_memcpy(kt, kv.data(), kv.size() * 4, hipMemcpyHostToDevice);
            std::vector<RadTensor> kw2 = cd.score_ts(sw, kd, kw), ks0 = cd.score_ts(ss, kd, kw), kt0 = ct.score_ts(stl, kt, kw);
            std::vector<RadParam> pdk = cd.score_ps(block), ptk = ct.score_ps(block);
            st_memset(sw, 0x7F, bd_);
            st_memset(ss, 0x7F, bd_);
            st_memset(stl, 0x7F, bt_);
            hk.sw("ix_lds", 2);
            const int r2 = run(hk.score, kw2, pdk);
            hk.sw("ix_lds", 0);
            const int r0 = run(hk.score, ks0, pdk), rt = run(hk.score, kt0, ptk);
            const long long dk = diff16(sw, stl, bd_), dkc = diff16(ss, sw, bd_);
            ok(fmt("index_score ix_lds 2 WITH keep, %s: byte for byte the same rows in a 64-row WMMA keep run at ix_lds 0", wc.what).c_str(),
               r2 == RAD_OK && r0 == RAD_OK && rt == RAD_OK && dk == 0, fmt("rc %d / %d / %d, differing 16-bit words %lld", r2, r0, rt, dk));
            RadArgs ak2 = args(kw2, pdk), ak0 = args(ks0, pdk);
            hk.sw("ix_lds", 0);
            const double v0 = st_time_us([&](int) { hk.score->launch(&ak0, nullptr); }, 10, nullptr);
            hk.sw("ix_lds", 2);
            const double v1 = st_time_us([&](int) { hk.score->launch(&ak2, nullptr); }, 10, nullptr);
            info(fmt("index_score WITH keep (1/4 of the 16-blocks), %s: scalar kept form %.0f us, ix_lds 2 keep form %.0f us (%+.1f %%); %lld words differ "
                     "from the scalar kept form", wc.what, v0, v1, 100.0 * (v1 - v0) / v0, dkc));
        }
        hk.sw("ix_lds", 0);
        dfree_all();
    }
}

/* tp8 loop P38 (lever BFR): fn4 ix_lds bit 2 -- index_score's WMMA forms with every rounding a select (ds_round_bf16_sel) --
 * byte for byte against ix_lds 2 (BEST's: IXW) on the whole plane, at the served shapes: 256-row runs of a 4,096-row chunk at
 * 16k / 64k / 128k, bf16 keys, ratio 2 (layers 2 / 8 / 14) and ratio 1 with keep (24 .. 36), the decode band (IXW, 16 x 3
 * rows), MXFP4 keys; and index_topk's selections over both planes. Special values (the non-finite path): every finite and
 * infinite score byte for byte and a NaN a NaN in both (WHICH NaN is the f32 add's / multiply's operand order, clang's per
 * instantiation: the host emulator keeps another payload / sign in 2-43 % of the NaN words; no reader tells NaNs apart, so
 * the selections stay byte for byte), with mutation 6 (an infinity rounded as a NaN) caught as a non-NaN difference; the
 * stock / BFR times as info lines (us a launch, A B A B). */
static void nan_cmp(const void* a, const void* b, size_t words, long long* other, long long* nanpay) {
    std::vector<uint32_t> x = down<uint32_t>(a, words), y = down<uint32_t>(b, words);
    *other = *nanpay = 0;
    for (size_t i = 0; i < words; ++i)
        if (x[i] != y[i]) {
            if ((x[i] & 0x7fffffffu) > 0x7f800000u && (y[i] & 0x7fffffffu) > 0x7f800000u) ++*nanpay;
            else ++*other;
        }
}
static void bfr_case(const Plugin& pl) {
    IxHooks hk;
    if (!hk.get(pl)) { ok("ixbfr hooks", false, "rad_fn4_switch / r4d_i9b_mutate / an index row absent"); return; }
    if (hk.sw("ix_lds", 6) != 1 || hk.sw("ix_lds", 2) != 1) { ok("ixbfr switch", false, "ix_lds 6 not taken (a libr4d before lever BFR)"); return; }
    hk.sw("ix_ni", 0);
    g_rs = 0x5EED0038ull;
    struct BC { const char* what; int64_t ratio, R; std::vector<IxSeq> sq; bool kbf, keep, sp, mut, timed; };
    auto run7 = [](int64_t ctx, int64_t ratio) { return std::vector<IxSeq>{ { 256, ctx - 4096 + 7 * 256, ctx / ratio + 16 } }; };
    std::vector<IxSeq> dec;   /* 16 sequences x 3 rows at ~2.4k positions: IXW's decode band on the WMMA form */
    for (int i = 0; i < 16; ++i) dec.push_back({ 3, 2300 + (int64_t)(rnd() % 200), 2600 });
    const BC cases[] = {
        { "bf16 keys, ctx 16384, ratio 2", 2, 256, run7(16384, 2), true, false, false, false, true },
        { "bf16 keys, ctx 65536, ratio 2", 2, 256, run7(65536, 2), true, false, false, false, true },
        { "bf16 keys, ctx 131072, ratio 2", 2, 256, run7(131072, 2), true, false, false, false, true },
        { "bf16 keys WITH keep (1/4 of the 8-blocks), ctx 131072, ratio 1", 1, 256, run7(131072, 1), true, true, false, false, true },
        { "bf16 keys, ctx 65536, ratio 2, special values", 2, 256, run7(65536, 2), true, false, true, true, false },
        { "bf16 keys WITH keep, ctx 65536, ratio 1, special values", 1, 256, run7(65536, 1), true, true, true, true, false },
        { "the decode band on the WMMA form (IXW), 16 x 3 rows at ~2.4k, bf16 keys", 1, 48, dec, true, false, false, false, true },
        { "MXFP4 keys, ctx 65536, ratio 2", 2, 256, run7(65536, 2), false, false, false, false, true },
    };
    for (const BC& bc : cases) {
        IxCase c;
        if (!c.build(bc.R, bc.ratio, bc.sq, bc.kbf, bc.sp)) { ok("ixbfr alloc", false, "hipMalloc failed"); dfree_all(); return; }
        const int64_t block = 8, kw = kwords(c.C, block), rows = std::min(c.T, c.R);
        void* kp = nullptr;
        if (bc.keep) {
            std::vector<int32_t> kv((size_t)(c.R * kw), 0);
            for (int64_t m = 0; m < rows; ++m) {
                const int64_t nb = (c.reach(m) + block - 1) / block;
                for (int64_t b = 0; b < nb; ++b)
                    if (rnd() % 4 == 0 || b == nb - 1) kv[(size_t)(m * kw + b / 32)] |= (int32_t)(1u << (b % 32));
            }
            kp = up(kv);
        }
        const size_t bytes = (size_t)(c.R * c.C * 4);
        const int64_t topk = 512;
        void *s0 = dalloc(bytes), *s1 = dalloc(bytes);
        void *e0 = dalloc((size_t)(rows * topk * 4)), *e1 = dalloc((size_t)(rows * topk * 4));
        if (!s0 || !s1 || !e0 || !e1 || (bc.keep && !kp)) { ok("ixbfr alloc", false, "hipMalloc failed"); dfree_all(); return; }
        std::vector<RadTensor> t0 = c.score_ts(s0, kp, kw), t1 = c.score_ts(s1, kp, kw);
        std::vector<RadParam> ps = c.score_ps(bc.keep ? block : 0);
        st_memset(s0, 0x7F, bytes);
        st_memset(s1, 0x7F, bytes);
        hk.sw("ix_lds", 2);
        const int rc0 = run(hk.score, t0, ps);
        hk.sw("ix_lds", 6);
        const int rc1 = run(hk.score, t1, ps);
        long long other = 0, nanpay = 0;
        nan_cmp(s0, s1, (size_t)(c.R * c.C), &other, &nanpay);
        ok(fmt("index_score ix_lds 6 (BFR) vs 2, %s: %s (the whole %lld x %lld plane)", bc.what,
               bc.sp ? "every non-NaN score byte for byte, a NaN a NaN in both" : "byte for byte", (long long)c.R, (long long)c.C).c_str(),
           rc0 == RAD_OK && rc1 == RAD_OK && other == 0 && (bc.sp || nanpay == 0),
           fmt("rc %d / %d, differing words %lld; NaN words of another payload / sign %lld", rc0, rc1, other, nanpay));
        if (bc.sp) info(fmt("index_score %s: NaN words of another payload / sign between the forms %lld (0 = the card picks the same NaN)",
                            bc.what, nanpay));
        auto topk_on = [&](void* sc, void* sel) {
            std::vector<RadTensor> t = { T(sc, RAD_F32, { rows, c.C }), T(kp, RAD_I32, { rows, kw }), T(c.pos, RAD_I32, { rows }),
                                         T(sel, RAD_I32, { rows, topk }) };
            if (!kp) absent(t[1]);
            t[0].stride[0] = c.C;
            std::vector<RadParam> p = { PI("M", rows), PI("width", c.C), PI("topk", topk), PI("ratio", c.ratio) };
            if (kp) p.push_back(PI("block", block));
            int64_t sb = 0;
            void* scr = scratch_for(hk.topk, t, p, &sb);
            return run(hk.topk, t, p, scr, sb);
        };
        const int rt0 = topk_on(s0, e0), rt1 = topk_on(s1, e1);
        const long long dsel = diff16(e0, e1, (size_t)(rows * topk * 4));
        ok(fmt("index_topk's selections byte for byte over both planes, %s", bc.what).c_str(),
           rt0 == RAD_OK && rt1 == RAD_OK && dsel == 0, fmt("rc %d / %d, differing words %lld", rt0, rt1, dsel));
        if (bc.mut) {
            hk.mutate(6);
            st_memset(s1, 0x7F, bytes);
            run(hk.score, t1, ps);
            hk.mutate(0);
            long long mo = 0, mn = 0;
            nan_cmp(s0, s1, (size_t)(c.R * c.C), &mo, &mn);
            ok(fmt("mutation 6 (an infinity rounded as a NaN) caught as a non-NaN difference, %s", bc.what).c_str(), mo > 0,
               "no non-NaN difference: the special values do not reach the non-finite path");
        }
        if (bc.timed) {
            RadArgs a0 = args(t0, ps), a1 = args(t1, ps);
            hk.sw("ix_lds", 2);
            const double u0 = st_time_us([&](int) { hk.score->launch(&a0, nullptr); }, 10, nullptr);
            hk.sw("ix_lds", 6);
            const double u1 = st_time_us([&](int) { hk.score->launch(&a1, nullptr); }, 10, nullptr);
            hk.sw("ix_lds", 2);
            const double v0 = st_time_us([&](int) { hk.score->launch(&a0, nullptr); }, 10, nullptr);
            hk.sw("ix_lds", 6);
            const double v1 = st_time_us([&](int) { hk.score->launch(&a1, nullptr); }, 10, nullptr);
            info(fmt("index_score %s, %lld-row run: ix_lds 2 %.1f / %.1f us, ix_lds 6 (BFR) %.1f / %.1f us (A B A B; %+.1f %%)", bc.what,
                     (long long)c.R, u0, v0, u1, v1, 100.0 * ((u1 + v1) - (u0 + v0)) / (u0 + v0)));
        }
        hk.sw("ix_lds", 2);
        dfree_all();
    }
    hk.sw("ix_lds", 0);
}

/* tp8 loop D87 (lever DSPLIT, deepseek41 idx_split v >= 2): --case ixd87 (only when named; INFO + byte checks) -- what the
 * short-step split buys ONE rank at the served decode shapes, on one card: a decode step of T rows (c1 1 x 3, c8 4 seqs 5 / 6 /
 * 4 / 6 = 21, c16 8 x 4 = 32, c32 16 seqs = 44) at ~16k / 64k / 128k, BEST's form (bf16 keys, fn4 ix_lds 6), at the three
 * index-layer kinds (ratio 2 = layers 2 / 8 / 14; ratio 1 = 20; ratio 1 with keep = the reindex layers 24-36 from 32k): the one
 * run every rank scores today (M = T) vs a rank's run under D87 (R = ceil(T / 4) rows at row_part p, its own index_topk at R
 * rows), timed (us a launch, 10 iterations after a ramp). tp8 loop LC4: every cell twice, bf16 keys (BEST's) then MXFP4 keys
 * (RADIANCE_DS41_IDXKEY=mxfp4: the decode form unpacks each 16-entry tile a row; 80 instead of 256 bytes an entry). Byte checks: every dealt run's plane rows and selections = the one
 * run's rows. The info line is the price of D87's kernel side a layer and rank; the gather it adds (an all_gather of R x 512
 * words) is not timed here. tp8 loop LC5 (a): every MXFP4 cell once more at ix_lds 14 (lever MXU: the branch-free unpack) on the
 * same buffers -- byte check against ix_lds 6's plane, and its own time beside 6's (the 'ixd87 mxfp4 keys MXU' lines). */
static void d87_case(const Plugin& pl) {
    IxHooks hk;
    if (!hk.get(pl)) { ok("ixd87 hooks", false, "rad_fn4_switch / r4d_i9b_mutate / an index row absent"); return; }
    if (hk.sw("ix_lds", 6) != 1) { ok("ixd87 switch", false, "ix_lds 6 not taken (a libr4d before lever BFR)"); return; }
    hk.sw("ix_ni", 0);
    /* tp8 loop LC5 (a): lever MXU's arm runs where the library accepts ix_lds 14 (rad_fn4_switch stores an unknown value as 0) */
    const auto accepts = (int (*)(const char*, int))dlsym(pl.h, "rad_fn4_accepts");
    const bool mxu_ok = accepts && accepts("ix_lds", 14) == 1;
    g_rs = 0x5EED0087ull;
    const int64_t block = 8, topk = 512;
    struct Shape { const char* what; std::vector<int64_t> rows; };
    /* tp8 loop D112 (DECODE round 102; R4D_IXD87_DEEP=1, unset = the cells above as before): the AgentX / Claude Code decode shapes at
     * its depths -- a lane of 13 sequences x 4 verify rows and of 16 x 3, every sequence at ~256k / 512k / 896k context, MXFP4 keys only
     * (RADIANCE_DS41_IDXKEY=mxfp4: ix_lds 6's unpack as the byte reference, then 14 = the AgentX starts' MXU) and, where the library
     * takes it, ix_lds 30 (PREFILL's lever IX-LDSM: a workgroup's keys staged once in LDS for its rows) on the same buffers, byte-checked
     * against 6's plane: what the decode indexer costs a rank and a layer at the depth term D112 measured (7-11 ms of a 45-52 ms clean
     * lane step at 8-13 M row-tokens), and whether IX-LDSM moves it at decode heights. */
    const char* deep_env = std::getenv("R4D_IXD87_DEEP");
    const bool deep = deep_env && *deep_env && *deep_env != '0';
    const bool ldsm_ok = deep && accepts && accepts("ix_lds", 30) == 1;
    if (deep) info(fmt("ixd87 deep (R4D_IXD87_DEEP, tp8 loop D112): AgentX shapes at 256k / 512k / 896k, MXFP4 keys; IX-LDSM (ix_lds 30) %s",
                       ldsm_ok ? "taken by this library" : "not taken by this library: its arm is skipped"));
    const Shape shapes_now[] = { { "c1 (1 x 3)", { 3 } }, { "c8 lane (5 / 6 / 4 / 6)", { 5, 6, 4, 6 } },
                             { "c16 lane (8 x 4)", { 4, 4, 4, 4, 4, 4, 4, 4 } },
                             { "c32 lane (16 seqs, 44 rows)", { 3, 3, 2, 3, 3, 2, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3 } } };
    struct Kind { const char* what; int64_t ratio; bool keep; };
    const Kind kinds[] = { { "ratio 2", 2, false }, { "ratio 1", 1, false }, { "ratio 1 + keep", 1, true } };
    /* tp8 loop LC4 (DECODE round 85): the same shapes over MXFP4 keys (deepseek41 RADIANCE_DS41_IDXKEY=mxfp4, 80 bytes an entry)
     * after the bf16 ones (BEST's, 256 bytes): the decode form's unpack cost against its key bytes at D87's run heights */
    const Shape shapes_deep[] = { { "AgentX lane (13 x 4)", std::vector<int64_t>(13, 4) }, { "AgentX lane (16 x 3)", std::vector<int64_t>(16, 3) } };
    const std::vector<Shape> shapes = deep ? std::vector<Shape>(std::begin(shapes_deep), std::end(shapes_deep))
                                           : std::vector<Shape>(std::begin(shapes_now), std::end(shapes_now));
    const std::vector<bool> kforms = deep ? std::vector<bool>{ false } : std::vector<bool>{ true, false };
    const std::vector<int64_t> ctxs = deep ? std::vector<int64_t>{ 262144, 524288, 917504 } : std::vector<int64_t>{ 16384, 65536, 131072 };
    for (const bool kbf : kforms)
    for (int64_t ctx : ctxs)
        for (const Kind& kd : kinds) {
            if (kd.keep && ctx < 32768) continue;   /* deepseek41 restricts the reindex layers from 32,768 positions */
            const char* kn = kbf ? "bf16 keys" : "mxfp4 keys";
            for (const Shape& sh : shapes) {
                std::vector<IxSeq> sq;
                int64_t Tn = 0;
                for (size_t i = 0; i < sh.rows.size(); ++i) {
                    const int64_t p0 = ctx - 64 * (int64_t)i - (int64_t)(rnd() % 50) - sh.rows[i];
                    sq.push_back({ sh.rows[i], p0, (p0 + sh.rows[i]) / kd.ratio + 16 });
                    Tn += sh.rows[i];
                }
                IxCase c;
                if (!c.build(Tn, kd.ratio, sq, kbf, false)) { ok("ixd87 alloc", false, "hipMalloc failed"); dfree_all(); return; }
                const int64_t kw = kwords(c.C, block), R = (Tn + 3) / 4, n = (Tn + R - 1) / R;
                void* kp = nullptr;
                if (kd.keep) {   /* the candidate layer's keep: a quarter of the 8-blocks below reach, the newest pinned */
                    std::vector<int32_t> kv((size_t)(Tn * kw), 0);
                    for (int64_t m = 0; m < Tn; ++m) {
                        const int64_t nb = (c.reach(m) + block - 1) / block;
                        for (int64_t b = 0; b < nb; ++b)
                            if (rnd() % 4 == 0 || b == nb - 1) kv[(size_t)(m * kw + b / 32)] |= (int32_t)(1u << (b % 32));
                    }
                    kp = up(kv);
                }
                void* s1 = dalloc((size_t)(Tn * c.C * 4));
                void* sR = dalloc((size_t)(R * c.C * 4));
                void *e1 = dalloc((size_t)(Tn * topk * 4)), *eR = dalloc((size_t)(R * topk * 4));
                if (!s1 || !sR || !e1 || !eR || (kd.keep && !kp)) { ok("ixd87 alloc", false, "hipMalloc failed"); dfree_all(); return; }
                /* the one run (M = Tn rows, row_part 0) */
                std::vector<RadTensor> t1 = c.score_ts(s1, kp, kw);
                std::vector<RadParam> p1 = c.score_ps(kd.keep ? block : 0);
                st_memset(s1, 0x7F, (size_t)(Tn * c.C * 4));
                const int rc1 = run(hk.score, t1, p1);
                /* a dealt run p: plane R rows, row_part p (q / w / pos read from row p R), keep rows from p R */
                auto dealt = [&](int64_t p, std::vector<RadTensor>* t, std::vector<RadParam>* ps) {
                    *t = c.score_ts(sR, kp ? (void*)((int32_t*)kp + p * R * kw) : nullptr, kw);
                    (*t)[6].shape[0] = R;
                    if (kp) (*t)[7].shape[0] = R;
                    *ps = c.score_ps(kd.keep ? block : 0);
                    for (RadParam& x : *ps) {
                        if (!std::strcmp(x.key, "M")) x.ival = R;
                        if (!std::strcmp(x.key, "row_part")) x.ival = p;
                    }
                };
                auto topk_on = [&](void* sc, int64_t r0, int64_t rows, void* sel) {
                    std::vector<RadTensor> t = { T(sc, RAD_F32, { rows, c.C }),
                                                 T(kp ? (void*)((int32_t*)kp + r0 * kw) : nullptr, RAD_I32, { rows, kw }),
                                                 T((void*)((int32_t*)c.pos + r0), RAD_I32, { rows }), T(sel, RAD_I32, { rows, topk }) };
                    if (!kp) absent(t[1]);
                    t[0].stride[0] = c.C;
                    std::vector<RadParam> p = { PI("M", rows), PI("width", c.C), PI("topk", topk), PI("ratio", c.ratio) };
                    if (kp) p.push_back(PI("block", block));
                    int64_t sb = 0;
                    void* scr = scratch_for(hk.topk, t, p, &sb);
                    RadArgs a = args(t, p);
                    a.scratch = scr;
                    a.scratch_bytes = sb;
                    const int rc = hk.topk->launch(&a, nullptr);
                    st_stream_sync(nullptr);
                    if (rc != RAD_OK) return std::make_pair(rc, 0.0);
                    const double us = st_time_us([&](int) { hk.topk->launch(&a, nullptr); }, 10, nullptr);
                    return std::make_pair(rc, us);
                };
                const auto tk1 = topk_on(s1, 0, Tn, e1);
                std::vector<int32_t> one = down<int32_t>(s1, (size_t)(Tn * c.C)), sel1 = down<int32_t>(e1, (size_t)(Tn * topk));
                long long dplane = 0, dsel = 0;
                int rcs = RAD_OK;
                std::pair<int, double> tkR{ RAD_OK, 0.0 };
                double uR = 0.0;
                for (int64_t p = 0; p < n; ++p) {
                    std::vector<RadTensor> tR;
                    std::vector<RadParam> pR;
                    dealt(p, &tR, &pR);
                    st_memset(sR, 0x7F, (size_t)(R * c.C * 4));
                    const int rc = run(hk.score, tR, pR);
                    if (rc != RAD_OK) rcs = rc;
                    const int64_t rows = std::min(R, Tn - p * R);
                    const auto tk = topk_on(sR, p * R, rows, eR);
                    if (tk.first != RAD_OK) rcs = tk.first;
                    std::vector<int32_t> pl = down<int32_t>(sR, (size_t)(R * c.C)), se = down<int32_t>(eR, (size_t)(rows * topk));
                    for (int64_t m = 0; m < rows; ++m) {
                        for (int64_t j = 0; j < c.C; ++j) dplane += pl[(size_t)(m * c.C + j)] != one[(size_t)((p * R + m) * c.C + j)];
                        for (int64_t j = 0; j < topk; ++j) dsel += se[(size_t)(m * topk + j)] != sel1[(size_t)((p * R + m) * topk + j)];
                    }
                    if (p == 0) {   /* the dealt run every rank but the last runs: R rows */
                        RadArgs a = args(tR, pR);
                        uR = st_time_us([&](int) { hk.score->launch(&a, nullptr); }, 10, nullptr);
                        tkR = tk;
                    }
                }
                ok(fmt("ixd87 %s ctx %lld %s, %s: %lld runs of %lld rows = the one %lld-row run (plane rows + selections)", kn,
                       (long long)ctx, kd.what, sh.what, (long long)n, (long long)R, (long long)Tn).c_str(),
                   rc1 == RAD_OK && tk1.first == RAD_OK && rcs == RAD_OK && dplane == 0 && dsel == 0,
                   fmt("rc %d / %d / %d, differing plane words %lld, selection words %lld", rc1, tk1.first, rcs, dplane, dsel));
                RadArgs a1 = args(t1, p1);
                const double u1 = st_time_us([&](int) { hk.score->launch(&a1, nullptr); }, 10, nullptr);
                info(fmt("ixd87 %s ctx %lld %s, %s: index_score one run of %lld rows %.1f us, a rank's %lld-row run %.1f us (%+.1f %%); "
                         "index_topk %lld rows %.1f us, %lld rows %.1f us (%+.1f %%); a rank's indexer %.1f -> %.1f us", kn,
                         (long long)ctx, kd.what, sh.what, (long long)Tn, u1, (long long)R, uR, 100.0 * (uR - u1) / u1, (long long)Tn,
                         tk1.second, (long long)R, tkR.second, tk1.second > 0 ? 100.0 * (tkR.second - tk1.second) / tk1.second : 0.0,
                         u1 + tk1.second, uR + tkR.second));
                /* tp8 loop LC5 (a), lever MXU (fn4 ix_lds bit 3: 14 = BEST's 6 + the branch-free MXFP4 unpack): the same cell's
                 * one run and every dealt run again on the SAME buffers -- every plane word = ix_lds 6's (the same bf16 keys, so the
                 * same scores), timed the same way; a libr4d before MXU refuses 14 (one info line, no check). */
                if (!kbf && !mxu_ok) {
                    info(fmt("ixd87 mxfp4 keys MXU: ix_lds 14 not accepted (a libr4d before lever MXU) -- skipped"));
                } else if (!kbf && hk.sw("ix_lds", 14) == 1) {
                    st_memset(s1, 0x7F, (size_t)(Tn * c.C * 4));
                    const int rm1 = run(hk.score, t1, p1);
                    std::vector<int32_t> oneM = down<int32_t>(s1, (size_t)(Tn * c.C));
                    long long dM = 0;
                    for (size_t i = 0; i < oneM.size(); ++i) dM += oneM[i] != one[i];
                    int rcm = RAD_OK;
                    double uRM = 0.0;
                    for (int64_t p = 0; p < n; ++p) {
                        std::vector<RadTensor> tR;
                        std::vector<RadParam> pR;
                        dealt(p, &tR, &pR);
                        st_memset(sR, 0x7F, (size_t)(R * c.C * 4));
                        const int rc = run(hk.score, tR, pR);
                        if (rc != RAD_OK) rcm = rc;
                        const int64_t rows = std::min(R, Tn - p * R);
                        std::vector<int32_t> pl = down<int32_t>(sR, (size_t)(R * c.C));
                        for (int64_t m = 0; m < rows; ++m)
                            for (int64_t j = 0; j < c.C; ++j) dM += pl[(size_t)(m * c.C + j)] != one[(size_t)((p * R + m) * c.C + j)];
                        if (p == 0) {
                            RadArgs a = args(tR, pR);
                            uRM = st_time_us([&](int) { hk.score->launch(&a, nullptr); }, 10, nullptr);
                        }
                    }
                    ok(fmt("ixd87 mxfp4 keys MXU ctx %lld %s, %s: ix_lds 14's one run and %lld dealt runs = ix_lds 6's plane words",
                           (long long)ctx, kd.what, sh.what, (long long)n).c_str(),
                       rm1 == RAD_OK && rcm == RAD_OK && dM == 0, fmt("rc %d / %d, differing plane words %lld", rm1, rcm, dM));
                    RadArgs aM = args(t1, p1);
                    const double u1M = st_time_us([&](int) { hk.score->launch(&aM, nullptr); }, 10, nullptr);
                    info(fmt("ixd87 mxfp4 keys MXU ctx %lld %s, %s: index_score one run of %lld rows %.1f us (ix_lds 6 %.1f, %+.1f %%), "
                             "a rank's %lld-row run %.1f us (ix_lds 6 %.1f, %+.1f %%); a rank's indexer %.1f -> %.1f us",
                             (long long)ctx, kd.what, sh.what, (long long)Tn, u1M, u1, 100.0 * (u1M - u1) / u1, (long long)R, uRM, uR,
                             uR > 0 ? 100.0 * (uRM - uR) / uR : 0.0, u1M + tk1.second, uRM + tkR.second));
                    /* tp8 loop D112: IX-LDSM at the AgentX decode shapes (deep only, where the library takes 30): the same one run and
                     * dealt runs, byte-checked against ix_lds 6's plane, timed beside 14's */
                    if (ldsm_ok && hk.sw("ix_lds", 30) == 1) {
                        st_memset(s1, 0x7F, (size_t)(Tn * c.C * 4));
                        const int rl1 = run(hk.score, t1, p1);
                        std::vector<int32_t> oneL = down<int32_t>(s1, (size_t)(Tn * c.C));
                        long long dL = 0;
                        for (size_t i = 0; i < oneL.size(); ++i) dL += oneL[i] != one[i];
                        int rcl = RAD_OK;
                        double uRL = 0.0;
                        for (int64_t p = 0; p < n; ++p) {
                            std::vector<RadTensor> tR;
                            std::vector<RadParam> pR;
                            dealt(p, &tR, &pR);
                            st_memset(sR, 0x7F, (size_t)(R * c.C * 4));
                            const int rc = run(hk.score, tR, pR);
                            if (rc != RAD_OK) rcl = rc;
                            const int64_t rows = std::min(R, Tn - p * R);
                            std::vector<int32_t> pl = down<int32_t>(sR, (size_t)(R * c.C));
                            for (int64_t m = 0; m < rows; ++m)
                                for (int64_t j = 0; j < c.C; ++j) dL += pl[(size_t)(m * c.C + j)] != one[(size_t)((p * R + m) * c.C + j)];
                            if (p == 0) {
                                RadArgs a = args(tR, pR);
                                uRL = st_time_us([&](int) { hk.score->launch(&a, nullptr); }, 10, nullptr);
                            }
                        }
                        ok(fmt("ixd87 deep mxfp4 keys IX-LDSM ctx %lld %s, %s: ix_lds 30's one run and %lld dealt runs = ix_lds 6's plane words",
                               (long long)ctx, kd.what, sh.what, (long long)n).c_str(),
                           rl1 == RAD_OK && rcl == RAD_OK && dL == 0, fmt("rc %d / %d, differing plane words %lld", rl1, rcl, dL));
                        RadArgs aL = args(t1, p1);
                        const double u1L = st_time_us([&](int) { hk.score->launch(&aL, nullptr); }, 10, nullptr);
                        info(fmt("ixd87 deep mxfp4 keys IX-LDSM ctx %lld %s, %s: index_score one run of %lld rows %.1f us (MXU 14 %.1f, %+.1f %%), "
                                 "a rank's %lld-row run %.1f us (MXU 14 %.1f, %+.1f %%)", (long long)ctx, kd.what, sh.what, (long long)Tn, u1L,
                                 u1M, u1M > 0 ? 100.0 * (u1L - u1M) / u1M : 0.0, (long long)R, uRL, uRM, uRM > 0 ? 100.0 * (uRL - uRM) / uRM : 0.0));
                    }
                    hk.sw("ix_lds", 6);
                }
                dfree_all();
            }
        }
    hk.sw("ix_lds", 0);
}

/* tp8 loop P95 (PREFILL round 89): --case ixdeep (only when named; INFO + byte checks, ~2-4 min) -- the indexer's PREFILL score PAST 128k
 * on one card, the part of a cold / lost-prefix prompt's card time that grows with depth (FINDINGS / QUEUE P95: lq241b's leader i =
 * 0.70 + 4.35 ms a 1k rows per 100k of depth). A run of R rows (256 = the served run of a 4,096-row chunk; 1,024 = a rank's quarter of
 * it) ending at ctx 131,072 / 262,144 / 524,288 / 917,504, at the ratio-2 source layers' kind (2 / 8 / 14: ctx / 2 entries a row), no
 * keep, timed (us a launch, 5 iterations after a ramp) in each served form: bf16 keys (BEST's index cache) at ix_lds 6 (IXW + BFR: the
 * one-row-a-wave WMMA form); MXFP4 keys (RADIANCE_DS41_IDXKEY=mxfp4) at ix_lds 14 (+ MXU: each wave unpacks each tile for its own row),
 * 15 (+ IX-LDSR2: a workgroup's 128 entries unpacked ONCE into LDS for its 16 rows) and 6 (the old unpack); with TFLOPS (2 x 32 x 128
 * MAC a row-entry below reach) and index_topk (512) over the plane. Byte checks: 15's and 6's planes = 14's over the same MXFP4 keys
 * (the forms' 'same bits' at depth). The numbers price QUEUE P95's forms; nothing here runs in a server.
 * Round 94 (QUEUE R94 (a), lever IX-LDSM, ix_lds bit 4): + ctx 16,384 / 65,536, and the LDS form of the served WMMA forms --
 * MXFP4 keys at 30 / 62 (128- / 64-entry spans) against 14, bf16 keys at 22 / 54 against 6: each plane byte for byte against
 * its served form's (the whole plane, these keys hold no special values) and timed beside it. + P95 step 2's ablations of the served
 * bf16 form (round 90's WIP abf0da13, folded): no epilogue / no key + block-table read / no WMMA, timed only.
 * Round 95 (QUEUE P99, lever TK2, ix_lds bit 6): index_topk under 70 (= 6 + 64) over the same bf16-key plane, its selection
 * byte for byte against 6's, timed beside it, with the kernel's row counters (which rows compacted at 11 / 22 bits). */
static void deep_case(const Plugin& pl) {
    IxHooks hk;
    if (!hk.get(pl)) { ok("ixdeep hooks", false, "rad_fn4_switch / r4d_i9b_mutate / an index row absent"); return; }
    const auto accepts = (int (*)(const char*, int))dlsym(pl.h, "rad_fn4_accepts");
    const bool mxu_ok = accepts && accepts("ix_lds", 14) == 1 && accepts("ix_lds", 15) == 1;
    const bool ldsm_ok = accepts && accepts("ix_lds", 30) == 1 && accepts("ix_lds", 62) == 1;   /* tp8 loop R94 (lever IX-LDSM) */
    /* tp8 loop P99 (lever TK2, ix_lds bit 6): index_topk's rows past 8,192 keys in 2 / 3 plane reads; its row counters */
    const auto tk2_rows = (int (*)(unsigned long long*, int, int))dlsym(pl.h, "rad_ix_tk2_rows");
    const auto tk2_count = (void (*)(int))dlsym(pl.h, "rad_ix_tk2_count");
    const bool tk2_ok = accepts && accepts("ix_lds", 70) == 1 && tk2_rows && tk2_count;
    if (hk.sw("ix_lds", 6) != 1) { ok("ixdeep switch", false, "ix_lds 6 not taken (a libr4d before lever BFR)"); return; }
    hk.sw("ix_ni", 0);
    g_rs = 0x5EED0095ull;
    const int64_t ratio = 2, topk = 512;
    for (const int64_t R : { (int64_t)256, (int64_t)1024 })
        for (const int64_t ctx : { (int64_t)16384, (int64_t)65536, (int64_t)131072, (int64_t)262144, (int64_t)524288, (int64_t)917504 }) {
            const std::vector<IxSeq> sq = { { R, ctx - R, ctx / ratio + 16 } };
            double us_bf = 0.0, us14 = 0.0, us15 = 0.0, us6 = 0.0, us_tk = 0.0;
            double us_b22 = 0.0, us_b54 = 0.0, us30 = 0.0, us62 = 0.0;   /* tp8 loop R94: lever IX-LDSM */
            double us_tk2 = 0.0;                                           /* tp8 loop P99: lever TK2 */
            unsigned long long tkp[5] = { 0, 0, 0, 0, 0 };
            double flop = 0.0;
            for (int64_t m = 0; m < R; ++m) flop += 2.0 * (double)kH * (double)kD * (double)((ctx - R + m + 1) / ratio);
            auto tf = [&](double us) { return us > 0.0 ? flop / (us * 1e-6) / 1e12 : 0.0; };
            /* bf16 keys, BEST's form */
            {
                IxCase c;
                if (!c.build(R, ratio, sq, true, false)) { ok("ixdeep alloc", false, "hipMalloc failed"); dfree_all(); return; }
                const size_t bytes = (size_t)(c.R * c.C * 4);
                void* s0 = dalloc(bytes);
                void* sel = dalloc((size_t)(R * topk * 4));
                void* sb2 = ldsm_ok ? dalloc(bytes) : nullptr;
                if (!s0 || !sel || (ldsm_ok && !sb2)) { ok("ixdeep alloc", false, "hipMalloc failed"); dfree_all(); return; }
                std::vector<RadTensor> t0 = c.score_ts(s0, nullptr, 0);
                std::vector<RadParam> ps = c.score_ps(0);
                st_memset(s0, 0x7F, bytes);
                hk.sw("ix_lds", 6);
                const int rc = run(hk.score, t0, ps);
                ok(fmt("ixdeep bf16 keys ix_lds 6 ctx %lld, %lld rows: index_score runs", (long long)ctx, (long long)R).c_str(),
                   rc == RAD_OK, fmt("rc %d", rc));
                RadArgs a0 = args(t0, ps);
                us_bf = st_time_us([&](int) { hk.score->launch(&a0, nullptr); }, 5, nullptr);
                /* tp8 loop P95 step 2 (PREFILL round 90, folded round 94): the served form's limiter by ablation (r4d_i9b_mutate 41 / 42 /
                 * 43 in libr4d: NOT exact, timed only) -- no epilogue, no key / block-table read, no WMMA */
                /* DRAFTER round 213 (fix of the defect FINDINGS 07:37 / 08:05 name): the ablations write a SCRATCH plane, so s0 keeps
                 * ix_lds 6's bytes for the IX-LDSM 22 / 54 checks and TK2's index_topk input below (before: mutation 43's plane) */
                void* sab = dalloc(bytes);
                if (!sab) { ok("ixdeep alloc", false, "hipMalloc failed"); dfree_all(); return; }
                std::vector<RadTensor> tab = c.score_ts(sab, nullptr, 0);
                RadArgs aab = args(tab, ps);
                double ab[3] = { 0.0, 0.0, 0.0 };
                for (int v = 0; v < 3; ++v) {
                    hk.mutate(41 + v);
                    const int ra = run(hk.score, tab, ps);
                    if (ra == RAD_OK) ab[v] = st_time_us([&](int) { hk.score->launch(&aab, nullptr); }, 5, nullptr);
                    hk.mutate(0);
                }
                {   /* s0 untouched by the ablations: one more ix_lds 6 run into the scratch plane = s0 (determinism of 6 itself) */
                    st_memset(sab, 0x7F, bytes);
                    const int rr = run(hk.score, tab, ps);
                    const long long d6 = diff16(s0, sab, bytes);
                    ok(fmt("ixdeep bf16 keys ctx %lld, %lld rows: ix_lds 6 run twice = the same plane (s0 kept past the ablations)",
                           (long long)ctx, (long long)R).c_str(), rc == RAD_OK && rr == RAD_OK && d6 == 0,
                       fmt("rc %d / %d, differing 16-bit words %lld", rc, rr, d6));
                }
                info(fmt("ixdeep ablations, bf16 keys ix_lds 6, ratio 2 ctx %lld, %lld rows (us; %% vs served %.1f): no epilogue %.1f (%+.1f %%), "
                         "no key / block-table read %.1f (%+.1f %%), no WMMA %.1f (%+.1f %%)",
                         (long long)ctx, (long long)R, us_bf, ab[0], us_bf > 0.0 ? 100.0 * (ab[0] - us_bf) / us_bf : 0.0, ab[1],
                         us_bf > 0.0 ? 100.0 * (ab[1] - us_bf) / us_bf : 0.0, ab[2], us_bf > 0.0 ? 100.0 * (ab[2] - us_bf) / us_bf : 0.0));
                if (ldsm_ok) {   /* tp8 loop R94: lever IX-LDSM over bf16 keys (22 = 6 + 16, 54 = + 64-entry spans) */
                    std::vector<RadTensor> t2 = c.score_ts(sb2, nullptr, 0);
                    RadArgs a2 = args(t2, ps);
                    for (const int v : { 22, 54 }) {
                        st_memset(sb2, 0x7F, bytes);
                        hk.sw("ix_lds", v);
                        const int r2 = run(hk.score, t2, ps);
                        const long long d = diff16(s0, sb2, bytes);
                        ok(fmt("ixdeep bf16 keys ctx %lld, %lld rows: ix_lds %d's plane = ix_lds 6's (the whole %lld x %lld plane)",
                               (long long)ctx, (long long)R, v, (long long)c.R, (long long)c.C).c_str(),
                           rc == RAD_OK && r2 == RAD_OK && d == 0, fmt("rc %d / %d, differing 16-bit words %lld", rc, r2, d));
                        (v == 22 ? us_b22 : us_b54) = st_time_us([&](int) { hk.score->launch(&a2, nullptr); }, 5, nullptr);
                    }
                    hk.sw("ix_lds", 6);
                }
                std::vector<RadTensor> tt = { T(s0, RAD_F32, { R, c.C }), T(nullptr, RAD_I32, { R, 1 }), T(c.pos, RAD_I32, { R }),
                                              T(sel, RAD_I32, { R, topk }) };
                absent(tt[1]);
                tt[0].stride[0] = c.C;
                std::vector<RadParam> tp = { PI("M", R), PI("width", c.C), PI("topk", topk), PI("ratio", c.ratio) };
                int64_t sb = 0;
                void* scr = scratch_for(hk.topk, tt, tp, &sb);
                RadArgs at = args(tt, tp);
                at.scratch = scr;
                at.scratch_bytes = sb;
                const int rk = hk.topk->launch(&at, nullptr);
                st_stream_sync(nullptr);
                if (rk == RAD_OK) us_tk = st_time_us([&](int) { hk.topk->launch(&at, nullptr); }, 5, nullptr);
                if (tk2_ok) {   /* tp8 loop P99: lever TK2 (70 = 6 + 64) over the same plane, byte-checked against 6's selection */
                    void* sel2 = dalloc((size_t)(R * topk * 4));
                    if (sel2) {
                        st_memset(sel2, 0x5A, (size_t)(R * topk * 4));
                        std::vector<RadTensor> t2 = tt;
                        t2[3] = T(sel2, RAD_I32, { R, topk });
                        RadArgs a2 = args(t2, tp);
                        a2.scratch = scr;
                        a2.scratch_bytes = sb;
                        hk.sw("ix_lds", 70);
                        tk2_count(1);
                        unsigned long long z[5];
                        tk2_rows(z, 5, 1);
                        const int r2 = hk.topk->launch(&a2, nullptr);
                        st_stream_sync(nullptr);
                        tk2_rows(tkp, 5, 1);
                        tk2_count(0);
                        const long long d = diff16(sel, sel2, (size_t)(R * topk * 4));
                        ok(fmt("ixdeep TK2 ctx %lld, %lld rows: index_topk %lld under ix_lds 70 = under 6 (every selection word)",
                               (long long)ctx, (long long)R, (long long)topk).c_str(),
                           rk == RAD_OK && r2 == RAD_OK && d == 0, fmt("rc %d / %d, differing 16-bit words %lld", rk, r2, d));
                        if (r2 == RAD_OK) us_tk2 = st_time_us([&](int) { hk.topk->launch(&a2, nullptr); }, 5, nullptr);
                        hk.sw("ix_lds", 6);
                    }
                }
                dfree_all();
            }
            /* MXFP4 keys: 14 (MXU), 15 (+ IX-LDSR2), 6 (the old unpack) on the same buffers */
            if (mxu_ok) {
                IxCase c;
                if (!c.build(R, ratio, sq, false, false)) { ok("ixdeep alloc", false, "hipMalloc failed"); dfree_all(); return; }
                const size_t bytes = (size_t)(c.R * c.C * 4);
                void *s14 = dalloc(bytes), *sx = dalloc(bytes);
                if (!s14 || !sx) { ok("ixdeep alloc", false, "hipMalloc failed"); dfree_all(); return; }
                std::vector<RadTensor> t14 = c.score_ts(s14, nullptr, 0), tx = c.score_ts(sx, nullptr, 0);
                std::vector<RadParam> ps = c.score_ps(0);
                st_memset(s14, 0x7F, bytes);
                hk.sw("ix_lds", 14);
                const int r14 = run(hk.score, t14, ps);
                RadArgs a14 = args(t14, ps), ax = args(tx, ps);
                us14 = st_time_us([&](int) { hk.score->launch(&a14, nullptr); }, 5, nullptr);
                std::vector<int> vs = { 15, 6 };
                if (ldsm_ok) vs.insert(vs.end(), { 30, 62 });   /* tp8 loop R94: lever IX-LDSM (30 = 14 + 16, 62 = + 64-entry spans) */
                for (const int v : vs) {
                    st_memset(sx, 0x7F, bytes);
                    hk.sw("ix_lds", v);
                    const int rx = run(hk.score, tx, ps);
                    const long long d = diff16(s14, sx, bytes);
                    ok(fmt("ixdeep mxfp4 keys ctx %lld, %lld rows: ix_lds %d's plane = ix_lds 14's (the whole %lld x %lld plane)",
                           (long long)ctx, (long long)R, v, (long long)c.R, (long long)c.C).c_str(),
                       r14 == RAD_OK && rx == RAD_OK && d == 0, fmt("rc %d / %d, differing 16-bit words %lld", r14, rx, d));
                    const double us = st_time_us([&](int) { hk.score->launch(&ax, nullptr); }, 5, nullptr);
                    (v == 15 ? us15 : v == 6 ? us6 : v == 30 ? us30 : us62) = us;
                }
                dfree_all();
            }
            info(fmt("ixdeep ratio 2 ctx %lld, a run of %lld rows (%.0f GFLOP): bf16 keys ix_lds 6 %.1f us (%.1f TFLOPS); "
                     "mxfp4 keys ix_lds 14 %.1f us (%.1f TFLOPS, %+.1f %% vs bf16), 15 %.1f us (%+.1f %% vs 14), 6 %.1f us (%+.1f %% vs 14); "
                     "index_topk %lld over the bf16 plane %.1f us",
                     (long long)ctx, (long long)R, flop / 1e9, us_bf, tf(us_bf), us14, tf(us14),
                     us_bf > 0.0 && us14 > 0.0 ? 100.0 * (us14 - us_bf) / us_bf : 0.0, us15,
                     us14 > 0.0 && us15 > 0.0 ? 100.0 * (us15 - us14) / us14 : 0.0, us6,
                     us14 > 0.0 && us6 > 0.0 ? 100.0 * (us6 - us14) / us14 : 0.0, (long long)topk, us_tk));
            if (tk2_ok)   /* tp8 loop P99: lever TK2, the price line (QUEUE P99); the paths are this synthetic plane's */
                info(fmt("ixdeep TK2 ratio 2 ctx %lld, a run of %lld rows: index_topk %lld ix_lds 70 %.1f us (%+.1f %% vs 6's %.1f); rows "
                         "compacted at 11 bits %llu (2 plane reads), at 22 bits %llu (3), not fitting %llu (4), every candidate %llu, "
                         "<= 8,192 keys %llu (this selftest's random plane, not a served one)",
                         (long long)ctx, (long long)R, (long long)topk, us_tk2,
                         us_tk > 0.0 && us_tk2 > 0.0 ? 100.0 * (us_tk2 - us_tk) / us_tk : 0.0, us_tk, tkp[0], tkp[1], tkp[2], tkp[3],
                         tkp[4]));
            if (ldsm_ok)   /* tp8 loop R94: lever IX-LDSM, the price line (QUEUE R94 (a)) */
                info(fmt("ixdeep IX-LDSM ratio 2 ctx %lld, a run of %lld rows: mxfp4 keys ix_lds 30 %.1f us (%.1f TFLOPS, %+.1f %% vs 14's %.1f), "
                         "62 %.1f us (%.1f TFLOPS, %+.1f %% vs 14); bf16 keys ix_lds 22 %.1f us (%.1f TFLOPS, %+.1f %% vs 6's %.1f), 54 %.1f us "
                         "(%+.1f %% vs 6)",
                         (long long)ctx, (long long)R, us30, tf(us30), us14 > 0.0 && us30 > 0.0 ? 100.0 * (us30 - us14) / us14 : 0.0, us14,
                         us62, tf(us62), us14 > 0.0 && us62 > 0.0 ? 100.0 * (us62 - us14) / us14 : 0.0, us_b22, tf(us_b22),
                         us_bf > 0.0 && us_b22 > 0.0 ? 100.0 * (us_b22 - us_bf) / us_bf : 0.0, us_bf, us_b54,
                         us_bf > 0.0 && us_b54 > 0.0 ? 100.0 * (us_b54 - us_bf) / us_bf : 0.0));
        }
    hk.sw("ix_lds", 0);
}

}  // namespace i9b

static void i9b_cases(const Plugin& pl) {
    if (g_case && sel("ixd87")) i9b::d87_case(pl);   /* tp8 loop D87: only when named (a timed price, ~1-2 min) */
    if (g_case && sel("ixdeep")) i9b::deep_case(pl);   /* tp8 loop P95: only when named (the prefill score past 128k, ~2-4 min) */
    if (sel("ixw")) i9b::ixw_case(pl);
    if (sel("ixbfr")) i9b::bfr_case(pl);
    if (sel("mhc_pcn_mix") || sel("mhc_post_collapse_rmsnorm_mix_bf16")) i9b::m1_case(pl);
    if (sel("ix_lds") || sel("ds41_index_score_d128_bf16")) i9b::lds_case(pl);
    if (sel("ix_ni") || sel("ds41_index_candidates")) i9b::ni_case(pl);
}
