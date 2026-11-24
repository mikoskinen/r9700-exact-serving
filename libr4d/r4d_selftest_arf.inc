/* r4d_selftest_arf.inc -- lever DAR b (DRAFTER track 21.11.2026 round 58) on FOUR cards (included by r4d_selftest.cpp after
 * r4d_selftest_arc.inc; called beside arc_cases):
 *
 *   --case ar_fp8: the row ar_twoshot_4rank_exact (the DSpark drafter's [rows, 5120] bf16 reductions) through its own entry,
 *       launch parameter `wire` 0 (the exact wire) and 1 (the fp8 wire, r4d_ar_fp8.h: E4M3 + an E8M0 scale a 16-byte word,
 *       both pushes), rows 1 / 2 / 8 / 16 / 24 / 32 / 40 / 48 / 64, in place, activation-like values that are a function of
 *       (rank, row, column) only. wire 0 == the fp32 ascending-rank fold rounded once, bit for bit; wire 1 == the host fold
 *       of the fp8 wire (r4d_arf_sw_*: dequant(quant(sum of dequant(quant(x_r))))) bit for bit on EVERY rank at every row
 *       count (so batch-invariant: a row's bits do not depend on the rows beside it), the four ranks' hashes equal, and
 *       rad_arf_calls counts one fp8 launch a rank a size. INFO: the fp8 values' distance from the exact ones; back-to-back
 *       in-place times at 16 / 32 / 40 rows (the c32 / c16 drafter heights), the slowest rank's mean, exact at the served
 *       decode grid vs fp8 at wire_nb x wire_nt 2 x 1024 / 4 x 1024 / 4 x 256 / 8 x 256 / 8 x 512 / 16 x 256. */
#include <chrono>
#include "r4d_ar_fp8.h"   /* the host codec (the reference) */

namespace arf {

constexpr int64_t kW = 5120;

static float act(int rank, int64_t row, int64_t col) {
    uint64_t h = ((uint64_t)row * 0x9E3779B97F4A7C15ull + (uint64_t)col * 0xC2B2AE3D27D4EB4Full) ^ ((uint64_t)rank + 7) * 0xD1B54A32D192ED03ull;
    h ^= h >> 31; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 29;
    uint64_t r = (uint64_t)row * 0x94D049BB133111EBull + (uint64_t)rank * 0x2545F4914F6CDD1Dull;
    r ^= r >> 31;
    if ((h >> 60) == 0) return 0.0f;
    double s = 0.0;
    for (int k = 0; k < 4; ++k) s += (double)((h >> (13 * k)) & 0x1fff) / 4096.0 - 1.0;
    return (float)std::ldexp(s, (int)(r % 8) - 4);
}

struct Job {
    const RadKernelInfo* row = nullptr;
    int rank = 0, dev = 0;
    std::vector<int64_t> rows;
    int wire = 0, nb = 16, nt = 256;
    std::vector<int64_t> trows;
    int iters = 200;
    void* inst = nullptr;
    int rc_init = RAD_E_STATE, rc_launch = RAD_OK;
    std::vector<int64_t> bad;
    std::vector<uint64_t> hash;
    std::vector<double> us;
    std::vector<uint16_t> last;   /* the largest size's output (the distance INFO) */
};

static void worker(Job* t) {
    int64_t most = 64;
    for (int64_t T : t->trows) most = std::max(most, T);
    std::vector<RadParam> ps = { PI("world_size", 4), PI("numel", most * kW), PS("dtype", "bf16"), PI("exact", 1) };
    void* buf = nullptr;
    hipStream_t st = nullptr;   /* round 174: a non-blocking stream a rank (R4D_SELFTEST_ONE_CARD: the four ranks share a card) */
    if (st_set_device(t->dev) != hipSuccess || hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess)
        t->rc_init = RAD_E_DEVICE;
    else t->rc_init = t->row->init(ps.data(), (int)ps.size(), t->rank, 4, &t->inst);
    if (t->rc_init == RAD_OK && hipMalloc(&buf, (size_t)most * kW * 2) != hipSuccess) t->rc_launch = RAD_E_NOMEM;
    std::vector<RadParam> lp = ps;
    lp.push_back(PI("wire", t->wire)); lp.push_back(PI("wire_nb", t->nb)); lp.push_back(PI("wire_nt", t->nt));
    auto launch = [&](int64_t nr) {
        RadTensor ts[1] = { T(buf, RAD_BF16, { nr, kW }) };
        RadArgs a;
        std::memset(&a, 0, sizeof(a));
        a.t = ts; a.n_t = 1;
        a.p = lp.data(); a.n_p = (int)lp.size();
        a.instance = t->inst; a.rank = t->rank; a.world_size = 4;
        return t->row->launch(&a, (RadStream)st);
    };
    std::vector<uint16_t> h((size_t)most * kW), ref((size_t)most * kW);
    for (size_t k = 0; t->rc_init == RAD_OK && t->rc_launch == RAD_OK && k < t->rows.size(); ++k) {
        const int64_t T = t->rows[k], n = T * kW;
        for (int64_t i = 0; i < n; ++i) h[(size_t)i] = h_to_bf16(act(t->rank, i / kW, i % kW));
        st_memcpy(buf, h.data(), (size_t)n * 2, hipMemcpyHostToDevice);
        const int rc = launch(T);
        if (rc != RAD_OK && rc != RAD_LINK_ENDED) { t->rc_launch = rc; break; }
        st_stream_sync(st);
        st_memcpy(h.data(), buf, (size_t)n * 2, hipMemcpyDeviceToHost);
        int64_t bad = 0;
        uint64_t fnv = 1469598103934665603ull;
        for (int64_t g = 0; g < n / 8; ++g) {
            float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            for (int r = 0; r < 4; ++r) {
                float v[8];
                for (int l = 0; l < 8; ++l) v[l] = h_bf16(h_to_bf16(act(r, (g * 8 + l) / kW, (g * 8 + l) % kW)));
                if (t->wire == 1) { unsigned char c[8], s; r4d_arf_sw_enc8(v, c, s); r4d_arf_sw_dec8(c, s, v); }
                for (int l = 0; l < 8; ++l) acc[l] += v[l];
            }
            if (t->wire == 1) { unsigned char c[8], s; r4d_arf_sw_enc8(acc, c, s); r4d_arf_sw_dec8(c, s, acc); }
            for (int l = 0; l < 8; ++l) {
                const int64_t i = g * 8 + l;
                if (h[(size_t)i] != h_to_bf16(acc[l])) ++bad;
                fnv = (fnv ^ h[(size_t)i]) * 1099511628211ull;
            }
        }
        t->bad.push_back(bad); t->hash.push_back(fnv);
        if (k + 1 == t->rows.size()) t->last.assign(h.begin(), h.begin() + n);
    }
    for (size_t k = 0; t->rc_init == RAD_OK && t->rc_launch == RAD_OK && k < t->trows.size(); ++k) {
        const int64_t T = t->trows[k], n = T * kW;
        for (int64_t i = 0; i < n; ++i) h[(size_t)i] = h_to_bf16(act(t->rank, i / kW, i % kW));
        st_memcpy(buf, h.data(), (size_t)n * 2, hipMemcpyHostToDevice);
        for (int w = 0; w < 5 && (t->rc_launch == RAD_OK || t->rc_launch == RAD_LINK_ENDED); ++w) t->rc_launch = launch(T);
        st_stream_sync(st);
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < t->iters && (t->rc_launch == RAD_OK || t->rc_launch == RAD_LINK_ENDED); ++it) t->rc_launch = launch(T);
        st_stream_sync(st);
        const auto t1 = std::chrono::steady_clock::now();
        if (t->rc_launch == RAD_LINK_ENDED) t->rc_launch = RAD_OK;
        t->us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / t->iters);
    }
    if (t->rc_launch == RAD_LINK_ENDED) t->rc_launch = RAD_OK;
    if (buf) st_free(buf);
    if (st) hipStreamDestroy(st);
}

static bool run(const RadKernelInfo* row, const std::vector<int>& devs, int wire, int nb, int nt, const std::vector<int64_t>& rows,
                const std::vector<int64_t>& trows, std::vector<Job>* jobs, std::string* why) {
    jobs->assign(4, Job());
    std::vector<std::thread> th;
    for (int r = 0; r < 4; ++r) {
        Job& j = (*jobs)[(size_t)r];
        j.row = row; j.rank = r; j.dev = devs[(size_t)r]; j.rows = rows; j.trows = trows; j.wire = wire; j.nb = nb; j.nt = nt;
    }
    for (int r = 0; r < 4; ++r) th.emplace_back(worker, &(*jobs)[(size_t)r]);
    for (std::thread& x : th) x.join();
    std::string rcs;
    bool up = true;
    for (Job& j : *jobs) {
        up = up && j.rc_init == RAD_OK && j.rc_launch == RAD_OK;
        rcs += fmt("%d/%d ", j.rc_init, j.rc_launch);
        if (row->fini && j.inst) row->fini(j.inst);
        j.inst = nullptr;
    }
    if (!up) *why = "init/launch rc " + rcs;
    return up;
}

static void aro_gather_case(const Plugin& pl, const std::vector<int>& d4);   /* lever ARO (round 174), below */
static void arf_case(const Plugin& pl, const std::vector<int>& devs) {
    const char* name = "ar_fp8";
    const RadKernelInfo* row = find(pl, "ar_twoshot_4rank_exact");
    if (!row) { ok(name, false, "row ar_twoshot_4rank_exact absent"); return; }
    std::vector<int> d4;
    if ((int)devs.size() >= 4 && ar_peer_path_ok(devs, 4)) d4.assign(devs.begin(), devs.begin() + 4);
    else if (st_one_card() && !devs.empty()) {   /* round 174 */
        std::printf("  ar_fp8: four ranks on device %d (R4D_SELFTEST_ONE_CARD): the bits are checked as on four cards; the times are "
                    "not a board's (no link: the ranks' pushes are VRAM stores)\n", devs[0]);
        d4.assign(4, devs[0]);
    } else { skip(name, "needs 4 peer-connected gfx1201 cards, or R4D_SELFTEST_ONE_CARD=1"); return; }
    long (*calls)() = (long (*)())dlsym(pl.h, "rad_arf_calls");
    if (!calls) { ok("ar_fp8 hooks", false, "rad_arf_calls absent"); return; }
    const std::vector<int64_t> rows = { 1, 2, 8, 16, 24, 32, 40, 48, 64 };
    std::vector<Job> x, f;
    std::string wx, wf;
    const long c0 = calls();
    const bool rx = run(row, d4, 0, 2, 1024, rows, {}, &x, &wx);
    const long c1 = calls();
    const bool rf = rx && run(row, d4, 1, 16, 256, rows, {}, &f, &wf);
    const long c2 = calls();
    ok("ar_fp8: init (peer rendezvous) and launches, wire 0 then wire 1 (16 x 256)", rx && rf, rx ? wf : wx);
    if (!rx || !rf) return;
    for (size_t k = 0; k < rows.size(); ++k) {
        int64_t bx = 0, bf = 0;
        int hx = 0, hf = 0;
        for (int r = 0; r < 4; ++r) {
            bx += x[(size_t)r].bad[k]; bf += f[(size_t)r].bad[k];
            hx += x[(size_t)r].hash[k] != x[0].hash[k]; hf += f[(size_t)r].hash[k] != f[0].hash[k];
        }
        ok(fmt("ar_fp8 T %lld x 5120: wire 0 == the exact fold, wire 1 == the fp8 wire's host fold, on every rank bit for bit; "
               "the ranks' hashes equal", (long long)rows[k]).c_str(),
           bx == 0 && bf == 0 && hx == 0 && hf == 0,
           fmt("wire 0 %lld wrong, wire 1 %lld wrong, rank hashes differing %d / %d", (long long)bx, (long long)bf, hx, hf));
    }
    ok(fmt("ar_fp8 counter: wire 0 no fp8 launch, wire 1 one a rank a size (%d)", (int)(4 * rows.size())).c_str(),
       c1 - c0 == 0 && c2 - c1 == (long)(4 * rows.size()), fmt("wire 0 %ld, wire 1 %ld", c1 - c0, c2 - c1));
    /* round 59 (DAR b DEFECT fix): the row a small message selects in serving, ar_oneshot_4rank_exact, takes the fp8 form at
     * EVERY size under `wire` 1 (round 58's entry took it only from ts_min = 32,768 elements: T 1 / 2 here reduced exact,
     * so a drafter row's bits depended on its pass's row count) */
    if (const RadKernelInfo* r1 = find(pl, "ar_oneshot_4rank_exact")) {
        std::vector<Job> f1;
        std::string w1;
        const long d0 = calls();
        const bool ro = run(r1, d4, 1, 16, 256, rows, {}, &f1, &w1);
        const long d1 = calls();
        ok("ar_fp8: the one-shot row (ar_oneshot_4rank_exact) at wire 1: init and launches", ro, w1);
        if (ro) {
            for (size_t k = 0; k < rows.size(); ++k) {
                int64_t bf = 0;
                int hf = 0, same = 0;
                for (int r = 0; r < 4; ++r) {
                    bf += f1[(size_t)r].bad[k];
                    hf += f1[(size_t)r].hash[k] != f1[0].hash[k];
                    same += f1[(size_t)r].hash[k] == f[(size_t)r].hash[k];
                }
                ok(fmt("ar_fp8 one-shot row T %lld x 5120, wire 1: == the fp8 wire's host fold on every rank, = the two-shot row's "
                       "bytes (one form at every size: batch-invariant)", (long long)rows[k]).c_str(),
                   bf == 0 && hf == 0 && same == 4,
                   fmt("%lld wrong, rank hashes differing %d, ranks equal to the two-shot row %d of 4", (long long)bf, hf, same));
            }
            ok(fmt("ar_fp8 one-shot row counter: one fp8 launch a rank a size (%d)", (int)(4 * rows.size())).c_str(),
               d1 - d0 == (long)(4 * rows.size()), fmt("%ld", d1 - d0));
        }
    } else {
        ok(name, false, "row ar_oneshot_4rank_exact absent");
    }
    /* lever ARO (round 174): the fp8 wire's one-shot form under the in-process bound (r4d_arf_os_set = libr4d fn4 drafter_bf
     * + 1000 x rows) = the host fold and the two-shot's bytes on every rank, at every size its slot takes */
    {
        void (*os_set)(int) = (void (*)(int))dlsym(pl.h, "r4d_arf_os_set");
        int (*os_get)() = (int (*)())dlsym(pl.h, "r4d_arf_os_get");
        long (*os_calls)() = (long (*)())dlsym(pl.h, "rad_arf_os_calls");
        if (!os_set || !os_get || !os_calls) ok("ar_fp8 one-shot (lever ARO) hooks", false, "r4d_arf_os_set / _get / rad_arf_os_calls absent");
        else {
            const int keep = os_get();
            os_set(64);
            std::vector<Job> o;
            std::string wo;
            const long e0 = os_calls();
            const bool ro = run(row, d4, 1, 8, 256, rows, {}, &o, &wo);
            const long e1 = os_calls();
            ok("ar_fp8 one-shot (lever ARO, bound 64 rows, 8 x 256): init and launches", ro, wo);
            if (ro) {
                int64_t taken = 0;
                for (size_t k = 0; k < rows.size(); ++k) {
                    int64_t bf = 0;
                    int hf = 0, same = 0;
                    for (int r = 0; r < 4; ++r) {
                        bf += o[(size_t)r].bad[k];
                        hf += o[(size_t)r].hash[k] != o[0].hash[k];
                        same += o[(size_t)r].hash[k] == f[(size_t)r].hash[k];
                    }
                    ok(fmt("ar_fp8 one-shot (ARO) T %lld x 5120: == the fp8 wire's host fold on every rank, = the two-shot's bytes",
                           (long long)rows[k]).c_str(), bf == 0 && hf == 0 && same == 4,
                       fmt("%lld wrong, rank hashes differing %d, ranks equal to the two-shot %d of 4", (long long)bf, hf, same));
                    taken += rows[k] <= 64;
                }
                std::printf("  info  ar_fp8 one-shot (ARO): %ld of %lld launches took the one-shot (the rest: the slot holds no "
                            "whole coded message)\n", e1 - e0, (long long)(4 * taken));
                ok("ar_fp8 one-shot (ARO) counter: the one-shot taken (> 0)", e1 - e0 > 0, fmt("%ld", e1 - e0));
            }
            /* times, both forms at the served grid (8 x 256), back to back in place; one card = no link (INFO only) */
            const std::vector<int64_t> to = { 1, 2, 5, 8, 10, 16, 20, 24 };
            for (int os : { 0, 64 }) {
                os_set(os);
                std::vector<Job> j;
                std::string w;
                if (!run(row, d4, 1, 8, 256, {}, to, &j, &w)) { std::printf("  info  ar_fp8 ARO timing not run: %s\n", w.c_str()); continue; }
                std::printf("  info  ar_fp8 time 8 x 256, %s, %d launches, the slowest rank's mean:", os ? "ONE-SHOT (ARO)" : "two-shot",
                            j[0].iters);
                for (size_t k = 0; k < to.size(); ++k) {
                    double u = 0.0;
                    for (int r = 0; r < 4; ++r) if (j[(size_t)r].us.size() > k) u = std::max(u, j[(size_t)r].us[k]);
                    std::printf("  T %lld %.1f us", (long long)to[k], u);
                }
                std::printf("\n");
            }
            os_set(keep);
        }
    }
    {
        double se = 0, sx = 0, mx = 0;
        const std::vector<uint16_t>&a = x[0].last, &b = f[0].last;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
            const double u = h_bf16(a[i]), v = h_bf16(b[i]);
            se += (v - u) * (v - u); sx += u * u; mx = std::max(mx, std::fabs(v - u));
        }
        std::printf("  info  ar_fp8 values at 64 rows: rms(fp8 - exact) / rms(exact) %.5f, max |d| %.4g\n", sx > 0 ? std::sqrt(se / sx) : 0.0, mx);
    }
    const std::vector<int64_t> tr = { 16, 32, 40 };
    struct G { int wire, nb, nt; };
    const G gs[] = { { 0, 0, 1024 }, { 1, 2, 1024 }, { 1, 4, 1024 }, { 1, 4, 256 }, { 1, 8, 256 }, { 1, 8, 512 }, { 1, 16, 256 } };
    for (const G& g : gs) {
        std::vector<Job> j;
        std::string w;
        if (!run(row, d4, g.wire, g.nb, g.nt, {}, tr, &j, &w)) { std::printf("  info  ar_fp8 timing wire %d not run: %s\n", g.wire, w.c_str()); continue; }
        std::printf("  info  ar_fp8 time, back to back in place, %d launches, the slowest rank's mean: %s", j[0].iters,
                    g.wire ? fmt("fp8 %d x %d", g.nb, g.nt).c_str() : "exact (served decode grid)");
        for (size_t k = 0; k < tr.size(); ++k) {
            double u = 0.0;
            for (int r = 0; r < 4; ++r) if (j[(size_t)r].us.size() > k) u = std::max(u, j[(size_t)r].us[k]);
            std::printf("  T %lld %.1f us", (long long)tr[k], u);
        }
        std::printf("\n");
    }
    aro_gather_case(pl, d4);   /* lever ARO (round 174) */
}


/* lever ARO (round 174): the gather row at wire 1 through its own init and entry, one-shot vs two-shot, one card or four */
struct GJob {
    const RadKernelInfo* row = nullptr;
    int rank = 0, dev = 0;
    int64_t M = 0, n = kW, k = 3;
    std::vector<uint16_t> ye, sh, sg;
    std::vector<float> ewf;
    std::vector<int32_t> sorted;
    int reps = 0, rc_init = RAD_E_STATE, rc_launch = RAD_OK;
    void* inst = nullptr;
    std::vector<uint16_t> y_out;
    double us = 0.0;
};
static void gjob_worker(GJob* t) {
    hipStream_t st = nullptr;
    if (st_set_device(t->dev) != hipSuccess || hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess) {
        t->rc_init = RAD_E_DEVICE; return;
    }
    const int64_t Tn = t->M * t->k;
    std::vector<RadParam> ps = { PI("world_size", 4), PI("M", t->M), PI("n", t->n), PI("top_k", t->k), PS("dtype", "bf16"),
                                 PS("act", "none"), PI("wire", 1), PI("wire_nb", 8), PI("wire_nt", 256) };
    t->rc_init = t->row->init(ps.data(), (int)ps.size(), t->rank, 4, &t->inst);
    if (t->rc_init != RAD_OK) { hipStreamDestroy(st); return; }
    void *ye = nullptr, *ew = nullptr, *so = nullptr, *sh = nullptr, *sg = nullptr, *y = nullptr;
    const size_t yb = (size_t)(t->M * t->n * 2);
    const bool mem = hipMalloc(&y, yb) == hipSuccess && hipMalloc(&ye, (size_t)(Tn * t->n * 2)) == hipSuccess &&
                     hipMalloc(&ew, (size_t)(Tn * 4)) == hipSuccess && hipMalloc(&so, (size_t)(Tn * 4)) == hipSuccess &&
                     hipMalloc(&sh, yb) == hipSuccess && hipMalloc(&sg, (size_t)(t->M * 2)) == hipSuccess;
    if (!mem) t->rc_launch = RAD_E_NOMEM;
    else {
        st_memcpy(ye, t->ye.data(), (size_t)(Tn * t->n * 2), hipMemcpyHostToDevice);
        st_memcpy(ew, t->ewf.data(), (size_t)(Tn * 4), hipMemcpyHostToDevice);
        st_memcpy(so, t->sorted.data(), (size_t)(Tn * 4), hipMemcpyHostToDevice);
        st_memcpy(sh, t->sh.data(), yb, hipMemcpyHostToDevice);
        st_memcpy(sg, t->sg.data(), (size_t)(t->M * 2), hipMemcpyHostToDevice);
        std::vector<RadTensor> ts = { T(ye, RAD_BF16, { Tn, t->n }), T(ew, RAD_F32, { t->M, t->k }), T(so, RAD_I32, { Tn }),
                                      T(sh, RAD_BF16, { t->M, t->n }), T(sg, RAD_BF16, { t->M, 1 }), T(y, RAD_BF16, { t->M, t->n }) };
        RadArgs a;
        std::memset(&a, 0, sizeof(a));
        a.t = ts.data(); a.n_t = (int)ts.size(); a.p = ps.data(); a.n_p = (int)ps.size();
        a.instance = t->inst; a.rank = t->rank; a.world_size = 4;
        for (int li = 0; li < 2 && t->rc_launch == RAD_OK; ++li) {   /* two launches: both scratch parities */
            hip_ck(hipMemsetAsync(y, 0x7f, yb, st), "hipMemsetAsync", __LINE__);   /* on the rank's stream: a null-stream memset races it */
            const int rc = t->row->launch(&a, (RadStream)st);
            st_stream_sync(st);
            if (rc != RAD_OK && rc != RAD_LINK_ENDED) { t->rc_launch = rc; break; }
            std::vector<uint16_t> o((size_t)(t->M * t->n));
            st_memcpy(o.data(), y, yb, hipMemcpyDeviceToHost);
            if (li == 0) t->y_out = o;
            else if (o != t->y_out) t->rc_launch = RAD_E_STATE;   /* the two parities' launches must agree */
        }
        if (t->reps > 0 && t->rc_launch == RAD_OK) {
            for (int w = 0; w < 5; ++w) t->row->launch(&a, (RadStream)st);
            st_stream_sync(st);
            const auto c0 = std::chrono::steady_clock::now();
            for (int w = 0; w < t->reps; ++w) t->row->launch(&a, (RadStream)st);
            st_stream_sync(st);
            t->us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count() / t->reps;
        }
    }
    for (void* q : { y, ye, ew, so, sh, sg }) if (q) st_free(q);
    hipStreamDestroy(st);
}
/* one shape: four ranks' operands (fal2 round 143's generator), the launches, the host oracle; bad = words != oracle summed */
static bool gjob_run(const RadKernelInfo* row, const std::vector<int>& d4, int64_t M, int64_t k, int reps, int64_t* bad_out,
                     std::vector<std::vector<uint16_t>>* outs, double* us_out, std::string* why) {
    const int64_t n = kW, T = M * k, E = 384, El = E / 4;
    uint64_t rs = 0x9E3779B97F4A7C15ull ^ ((uint64_t)M * 1315423911ull) ^ ((uint64_t)n * 2654435761ull) ^ (uint64_t)k;
    auto rnd = [&]() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; };
    std::vector<int32_t> ex((size_t)T, -1);
    for (int64_t tok = 0; tok < M; ++tok)
        for (int64_t j = 0; j < k; ++j) {
            if (rnd() % 31 == 0) continue;
            int32_t e = 0;
            bool dup = true;
            while (dup) {
                e = (int32_t)(rnd() % (uint64_t)E);
                dup = false;
                for (int64_t q = 0; q < j; ++q) dup = dup || ex[(size_t)(tok * k + q)] == e;
            }
            ex[(size_t)(tok * k + j)] = e;
        }
    std::vector<float> ewf((size_t)T);
    for (int64_t i = 0; i < T; ++i) ewf[(size_t)i] = (float)(rnd() % 100000 + 1) / 40000.0f;
    std::vector<GJob> t(4);
    std::vector<std::vector<int32_t>> inv(4, std::vector<int32_t>((size_t)T, -1));
    std::vector<std::thread> th;
    for (int r = 0; r < 4; ++r) {
        GJob& x = t[(size_t)r];
        x.row = row; x.rank = r; x.dev = d4[(size_t)r]; x.M = M; x.k = k; x.reps = reps;
        x.sorted.assign((size_t)T, -1);
        int64_t pos = 0;
        for (int32_t e = (int32_t)(r * El); e < (int32_t)((r + 1) * El); ++e)
            for (int64_t i = 0; i < T; ++i)
                if (ex[(size_t)i] == e) x.sorted[(size_t)pos++] = (int32_t)i;
        for (int64_t i = 0; i < pos; ++i) inv[(size_t)r][(size_t)x.sorted[(size_t)i]] = (int32_t)i;
        uint64_t rr = 0xD1B54A32D192ED03ull ^ ((uint64_t)(r + 1) * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)M * 1315423911ull) ^
                      ((uint64_t)n * 2654435761ull);
        auto rn = [&]() { rr ^= rr << 13; rr ^= rr >> 7; rr ^= rr << 17; return rr; };
        x.ye.resize((size_t)(T * n));
        for (auto& v : x.ye) v = h_to_bf16(((int64_t)(rn() % 4001) - 2000) / 512.0f);
        x.ewf = ewf;
        x.sh.resize((size_t)(M * n));
        x.sg.assign((size_t)M, h_to_bf16(1.0f));
        for (auto& v : x.sh) v = h_to_bf16(((int64_t)(rn() % 4001) - 2000) / 256.0f);
    }
    for (int r = 0; r < 4; ++r) th.emplace_back(gjob_worker, &t[(size_t)r]);
    for (std::thread& x : th) x.join();
    bool up = true;
    std::string rcs;
    for (const GJob& x : t) {
        up = up && x.rc_init == RAD_OK && x.rc_launch == RAD_OK && !x.y_out.empty();
        rcs += std::to_string(x.rc_init) + "/" + std::to_string(x.rc_launch) + " ";
    }
    if (row->fini) for (GJob& x : t) if (x.inst) row->fini(x.inst);
    if (!up) { *why = "init/launch rc " + rcs; return false; }
    if (us_out) { double u = 0.0; for (const GJob& x : t) u = std::max(u, x.us); *us_out = u; }
    std::vector<std::vector<uint16_t>> part(4, std::vector<uint16_t>((size_t)(M * n)));
    for (int r = 0; r < 4; ++r) {
        const GJob& x = t[(size_t)r];
        for (int64_t tok = 0; tok < M; ++tok)
            for (int64_t e = 0; e < n; ++e) {
                float acc = 0.0f;
                for (int64_t j = 0; j < k; ++j) {
                    const int32_t idx = inv[(size_t)r][(size_t)(tok * k + j)];
                    if (idx < 0) continue;
                    acc = std::fmaf(x.ewf[(size_t)(tok * k + j)], h_bf16(x.ye[(size_t)(idx * n + e)]), acc);
                }
                uint16_t out = h_to_bf16(acc);
                const uint16_t pr = h_to_bf16(h_bf16(x.sh[(size_t)(tok * n + e)]) * h_bf16(x.sg[(size_t)tok]));
                out = h_to_bf16(h_bf16(pr) + h_bf16(out));
                part[(size_t)r][(size_t)(tok * n + e)] = out;
            }
    }
    int64_t bad = 0;
    for (int64_t g = 0; g < M * n / 8; ++g) {
        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (int r = 0; r < 4; ++r) {
            float v[8];
            for (int l = 0; l < 8; ++l) v[l] = h_bf16(part[(size_t)r][(size_t)(g * 8 + l)]);
            unsigned char c[8], sc; r4d_arf_sw_enc8(v, c, sc); r4d_arf_sw_dec8(c, sc, v);
            for (int l = 0; l < 8; ++l) acc[l] += v[l];
        }
        unsigned char c[8], sc; r4d_arf_sw_enc8(acc, c, sc); r4d_arf_sw_dec8(c, sc, acc);
        for (int l = 0; l < 8; ++l) {
            const uint16_t want = h_to_bf16(acc[l]);
            for (const GJob& x : t) bad += x.y_out[(size_t)(g * 8 + l)] != want;
        }
    }
    *bad_out = bad;
    if (outs) { outs->clear(); for (const GJob& x : t) outs->push_back(x.y_out); }
    return true;
}
static void aro_gather_case(const Plugin& pl, const std::vector<int>& d4) {
    const RadKernelInfo* row = find(pl, "moe_gather_all_reduce_4rank");
    void (*os_set)(int) = (void (*)(int))dlsym(pl.h, "r4d_arf_os_set");
    int (*os_get)() = (int (*)())dlsym(pl.h, "r4d_arf_os_get");
    long (*os_calls)() = (long (*)())dlsym(pl.h, "rad_arf_os_calls");
    if (!row || !os_set || !os_get || !os_calls) { ok("ar_fp8 ARO gather", false, "row moe_gather_all_reduce_4rank or the ARO hooks absent"); return; }
    const int keep = os_get();
    std::vector<std::pair<int64_t, int64_t>> shapes;
    for (int64_t M : { 1, 2, 3, 5, 8, 10, 15, 16, 20, 24, 32, 48 }) shapes.push_back({ M, 3 });
    for (int64_t M : { 1, 5, 16 }) shapes.push_back({ M, 6 });
    int64_t nbad = 0, ndiff = 0;
    long taken = 0;
    std::string first;
    for (const auto& sh : shapes) {
        std::vector<std::vector<uint16_t>> o2, o1;
        int64_t b2 = 0, b1 = 0;
        std::string why;
        os_set(0);
        if (!gjob_run(row, d4, sh.first, sh.second, 0, &b2, &o2, nullptr, &why)) {
            ok(fmt("ar_fp8 ARO gather M=%lld top_k %lld two-shot: init + launches", (long long)sh.first, (long long)sh.second).c_str(), false, why);
            os_set(keep); return;
        }
        os_set(64);
        const long c0 = os_calls();
        if (!gjob_run(row, d4, sh.first, sh.second, 0, &b1, &o1, nullptr, &why)) {
            ok(fmt("ar_fp8 ARO gather M=%lld top_k %lld one-shot: init + launches", (long long)sh.first, (long long)sh.second).c_str(), false, why);
            os_set(keep); return;
        }
        taken += os_calls() - c0;
        const bool same = o1 == o2;
        if (b2 || b1 || !same) {
            ++nbad; ndiff += !same;
            if (first.empty()) first = fmt("M=%lld top_k %lld: two-shot %lld / one-shot %lld words != the host fold, outputs %s", (long long)sh.first,
                                           (long long)sh.second, (long long)b2, (long long)b1, same ? "equal" : "DIFFER");
        }
    }
    ok(fmt("ar_fp8 ARO gather row (moe_gather_all_reduce_4rank, wire 1, 8 x 256), %d shapes (top_k 3 at M 1..48, top_k 6 at M 1 / 5 / 16), "
           "two launches each: one-shot (bound 64) and two-shot (bound 0) == the fp8 wire's host fold on every rank, = each other bit for bit",
           (int)shapes.size()).c_str(), nbad == 0, fmt("%lld shapes bad (%lld with one-shot != two-shot); first %s", (long long)nbad, (long long)ndiff, first.c_str()));
    std::printf("  info  ar_fp8 ARO gather: %ld one-shot launches (of %d: 2 a rank a shape where the slot holds the whole coded message)\n",
                taken, (int)(shapes.size() * 8));
    ok("ar_fp8 ARO gather counter: the one-shot taken (> 0)", taken > 0, fmt("%ld", taken));
    for (int os : { 0, 64 }) {
        os_set(os);
        std::string line;
        for (int64_t M : { 1, 5, 10, 16, 20, 24 }) {
            int64_t bad = 0;
            double us = 0.0;
            std::string why;
            if (!gjob_run(row, d4, M, 3, 200, &bad, nullptr, &us, &why)) { line += fmt("  M %lld not run (%s)", (long long)M, why.c_str()); continue; }
            line += fmt("  M %lld %.1f us%s", (long long)M, us, bad ? " (BYTES WRONG)" : "");
        }
        std::printf("  info  ar_fp8 ARO gather time 8 x 256, %s, 200 back to back, the slowest rank's mean:%s\n", os ? "ONE-SHOT" : "two-shot", line.c_str());
    }
    /* round 186 (ARO's split bound, COORD 17:43 (2)): plain bound 8, gather bound 16 = drafter_bf + 8000 + 1600000: the gather takes
     * the one-shot at M <= 16 (and the two-shot above), the same bytes as bound 0; the fn4 word round-trips */
    void (*osg_set)(int) = (void (*)(int))dlsym(pl.h, "r4d_arf_osg_set");
    int (*osg_get)() = (int (*)())dlsym(pl.h, "r4d_arf_osg_get");
    if (!osg_set || !osg_get) { ok("ar_fp8 ARO split bound hooks", false, "r4d_arf_osg_set / _get absent"); os_set(keep); return; }
    const int keepg = osg_get();
    int64_t sbad = 0;
    std::string sfirst, staken;
    for (int64_t M : { 5, 8, 10, 16, 20 }) {
        std::vector<std::vector<uint16_t>> o2, o1;
        int64_t b2 = 0, b1 = 0;
        std::string why;
        os_set(0); osg_set(0);
        if (!gjob_run(row, d4, M, 3, 0, &b2, &o2, nullptr, &why)) { ok("ar_fp8 ARO split bound: two-shot launches", false, why); break; }
        os_set(8); osg_set(16);
        const long c0 = os_calls();
        if (!gjob_run(row, d4, M, 3, 0, &b1, &o1, nullptr, &why)) { ok("ar_fp8 ARO split bound: launches", false, why); break; }
        const long n1 = os_calls() - c0;
        staken += fmt(" M %lld: %ld", (long long)M, n1);
        const bool want = M <= 16;
        if (b2 || b1 || o1 != o2 || (want ? n1 <= 0 : n1 != 0)) {
            ++sbad;
            if (sfirst.empty()) sfirst = fmt("M=%lld: one-shot launches %ld (want %s), bytes %s", (long long)M, n1, want ? "> 0" : "0", o1 == o2 ? "equal" : "DIFFER");
        }
    }
    std::printf("  info  ar_fp8 ARO split bound (plain 8, gather 16): one-shot gather launches by M:%s\n", staken.c_str());
    ok("ar_fp8 ARO split bound (plain 8 / gather 16): the gather's one-shot exactly at M <= 16, = the two-shot's bytes", sbad == 0, sfirst);
    /* the fn4 word: drafter_bf 1608120 = pf 0, walk 2 / 1, plain 8, gather 16; read back whole; 64 / 65 at the gather digit */
    int (*fa)(const char*, int) = (int (*)(const char*, int))dlsym(pl.h, "rad_fn4_accepts");
    int (*fs)(const char*, int) = (int (*)(const char*, int))dlsym(pl.h, "rad_fn4_switch");
    int (*fv)(const char*, int*) = (int (*)(const char*, int*))dlsym(pl.h, "rad_fn4_value");
    if (fa && fs && fv) {
        int before = 0;
        fv("drafter_bf", &before);
        int back = -1;
        const bool set = fs("drafter_bf", 1608120) == 1 && fv("drafter_bf", &back) == 1;
        const bool word = set && back == 1608120 && os_get() == 8 && osg_get() == 16;
        const bool range = fa("drafter_bf", 6408120) == 1 && fa("drafter_bf", 6508120) == -1 && fa("drafter_bf", 1665120) == -1;
        ok("ar_fp8 ARO split bound: fn4 drafter_bf 1608120 sets plain 8 / gather 16 and reads back; gather 64 accepted, 65 and plain 65 refused",
           word && range, fmt("read back %d (plain %d gather %d), range %s", back, os_get(), osg_get(), range ? "ok" : "WRONG"));
        fs("drafter_bf", before);
    } else {
        ok("ar_fp8 ARO split bound: fn4 hooks", false, "rad_fn4_accepts / _switch / _value absent");
    }
    osg_set(keepg);
    os_set(keep);
}

}  // namespace arf

static void arf_cases(const Plugin& pl, const std::vector<int>& devs) {
    if (!sel("ar_fp8")) return;
    if (!g_case) std::printf("\ncross-rank, lever DAR b (the fp8 wire of the drafter's all-reduces)\n");
    std::printf("  ar_fp8\n");
    arf::arf_case(pl, devs);
}
