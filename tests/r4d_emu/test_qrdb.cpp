/* tests/r4d_emu: qwen-amd lane L3 lever QRD-B (02.12.2026; core/sched/qrdb.h, start word RADIANCE_SCHED_QRDB=4) on the host SIMT
 * emulator, through libr4d's OP ENTRIES (r4d_rad_qsa_score -> qsa_score_mx, r4d_rad_qsa_select): the decode step's entries REORDERED
 * by qrdb_order and then split by lever QRD's contiguous row slices (rank r: rows [r q, r q + mine), q = ceil(T / 16) x 4, at the
 * batch's cu less r q, positions + r q; the slices gathered rank-major) must give every ORIGINAL row the same sel / nsel / sequ bytes
 * as today's whole-step launch (and as QRD on today's order), over RAGGED decode batches:
 *   c32-like: 32 sequences x 4 rows, histories 1,200..11,000 tokens falling along the batch (AgentX's trend: the first rows carry the
 *     longest histories) with noise; c29: 29 x 4 = 116 rows (QRD's 32 / 32 / 32 / 20 remainder); ragged: 30 sequences x 3..5 rows,
 *     histories shuffled; c16: 16 x 4 rows, two very long sequences among short ones.
 * The permuted step is the original's sequences in qrdb_order's order: their query rows, positions, cu, block-table rows and complete-
 * block counts move together; pages (sel's values) are the sequences' own, so a row's selection is the same page ids.
 * MODELLED BALANCE: qrdb_order's slice work (rows x (ctx + rows)) today vs QRD-B, max / mean.
 * CONTROLS (must DIFFER): QRD-B's gathered rows read in the permuted order (not mapped back); the permuted step with the block-table
 * rows NOT permuted (sequences read another's pages).
 * Build / run: lanes-1202/L3/emu-qrdb.sh. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "qrdb.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" int r4d_rad_qsa_score(const RadArgs* a, RadStream stream);
extern "C" int r4d_rad_qsa_select(const RadArgs* a, RadStream stream);
extern "C" int64_t r4d_rad_qsa_select_scratch(const RadArgs* a);
extern const char* emu_last_kernel;

namespace {
constexpr int kH = 4, kN = 128, kTopk = 512, kRatio = 4;
uint64_t g_x = 1;
uint64_t rnd() { g_x ^= g_x << 13; g_x ^= g_x >> 7; g_x ^= g_x << 17; return g_x; }
uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }   /* exact: the values are short */

RadTensor tens(void* p, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t{}; t.data = p; t.dtype = dt; t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) { t.shape[i] = shape[i]; t.stride[i] = st; st *= shape[i]; }
    return t;
}

struct Step {
    std::string name;
    int S = 1, T = 0, nb = 0, pages = 0;
    std::vector<int> rows, hist;
    std::vector<uint16_t> q, bk;           /* [T][kH * kN], [pages][kN] */
    std::vector<int32_t> bt, nc, pos, cu;  /* [S][nb], [S], [T], [S + 1] */
};
Step make(const std::string& name, const std::vector<int>& rows, const std::vector<int>& hist, int grid, uint64_t seed) {
    Step s; s.name = name; s.S = (int)rows.size(); s.rows = rows; s.hist = hist; g_x = seed * 0x9E3779B97F4A7C15ull + 1;
    for (int i = 0; i < 8; ++i) rnd();
    s.cu.push_back(0);
    for (int r : rows) { s.T += r; s.cu.push_back(s.T); }
    int maxnc = 0;
    for (int i = 0; i < s.S; ++i) { s.nc.push_back((hist[(size_t)i] + rows[(size_t)i]) / kRatio); maxnc = std::max(maxnc, s.nc.back()); }
    s.nb = maxnc + 8;
    s.pages = s.S * s.nb + 64;
    for (int i = 0; i < s.S; ++i)
        for (int j = 0; j < rows[(size_t)i]; ++j) s.pos.push_back(hist[(size_t)i] + j);
    s.bt.assign((size_t)s.S * s.nb, -1);
    for (int i = 0; i < s.S; ++i)
        for (int b = 0; b <= s.nc[(size_t)i] && b < s.nb; ++b)
            s.bt[(size_t)i * s.nb + b] = rnd() % 23 == 5 ? -1 : (int32_t)((i * s.nb + b) * 7919 % s.pages);
    auto val = [&]() { return (float)((int)(rnd() % (uint64_t)grid) - grid / 2) * 0.125f; };
    s.q.resize((size_t)s.T * kH * kN); for (auto& v : s.q) v = bf(val());
    s.bk.resize((size_t)s.pages * kN); for (auto& v : s.bk) v = bf(val());
    return s;
}
/* the step with its sequences in `perm` order (perm[i] = original sequence of new sequence i); bt_too = false: the control */
Step permute(const Step& s, const std::vector<int32_t>& perm, bool bt_too, std::vector<int>* row_of) {
    Step p = s; p.name = s.name + " (QRD-B order)";
    p.rows.clear(); p.hist.clear(); p.q.clear(); p.pos.clear(); p.nc.clear(); p.cu.assign(1, 0); p.T = 0;
    row_of->clear();
    for (int i = 0; i < s.S; ++i) {
        const int o = perm[(size_t)i];
        p.rows.push_back(s.rows[(size_t)o]); p.hist.push_back(s.hist[(size_t)o]); p.nc.push_back(s.nc[(size_t)o]);
        for (int j = 0; j < s.rows[(size_t)o]; ++j) {
            const int orow = s.cu[(size_t)o] + j;
            row_of->push_back(orow);
            p.pos.push_back(s.pos[(size_t)orow]);
            p.q.insert(p.q.end(), s.q.begin() + (size_t)orow * kH * kN, s.q.begin() + (size_t)(orow + 1) * kH * kN);
        }
        p.T += s.rows[(size_t)o]; p.cu.push_back(p.T);
        if (bt_too) std::memcpy(&p.bt[(size_t)i * s.nb], &s.bt[(size_t)o * s.nb], (size_t)s.nb * 4);
    }
    return p;
}

struct Sel { std::vector<int32_t> sel, nsel, sequ; void init(int rows) { sel.assign((size_t)rows * (kTopk + 1), 0x55555555); nsel.assign((size_t)rows, 0x55555555); sequ.assign((size_t)rows, 0x55555555); } };

int launch(const Step& s, int q0, int M, std::vector<int32_t> cu, int p0, Sel& out, int o0, int* nlaunch, std::string* kinds) {
    std::vector<float> plane((size_t)M * s.nb, 7.0f);
    const int ncu = (int)cu.size() - 1;
    RadTensor ts[6] = {
        tens((void*)(s.q.data() + (size_t)q0 * kH * kN), RAD_BF16, { M, kH * kN }), tens((void*)s.bk.data(), RAD_BF16, { s.pages, kN }),
        tens((void*)s.bt.data(), RAD_I32, { s.S, s.nb }), tens(cu.data(), RAD_I32, { ncu + 1 }),
        tens((void*)s.nc.data(), RAD_I32, { s.S }), tens(plane.data(), RAD_F32, { M, s.nb }) };
    RadParam ps[2]{}; ps[0] = { "n", RAD_P_INT, kN }; ps[1] = { "heads", RAD_P_INT, kH };
    RadArgs a{}; a.t = ts; a.n_t = 6; a.p = ps; a.n_p = 2;
    int rc = r4d_rad_qsa_score(&a, nullptr);
    if (rc != RAD_OK) { std::printf("FAIL score launch rc %d\n", rc); return 1; }
    const std::string sk(emu_last_kernel ? emu_last_kernel : "");
    RadTensor tt[8] = {
        tens(plane.data(), RAD_F32, { M, s.nb }), tens((void*)s.bt.data(), RAD_I32, { s.S, s.nb }),
        tens((void*)s.nc.data(), RAD_I32, { s.S }), tens((void*)(s.pos.data() + p0), RAD_I32, { M }),
        tens(cu.data(), RAD_I32, { ncu + 1 }),
        tens(out.sel.data() + (size_t)o0 * (kTopk + 1), RAD_I32, { M, kTopk + 1 }),
        tens(out.nsel.data() + o0, RAD_I32, { M }), tens(out.sequ.data() + o0, RAD_I32, { M }) };
    RadParam p[5]{};
    p[0] = { "M", RAD_P_INT, M }; p[1] = { "blocks", RAD_P_INT, s.nb }; p[2] = { "topk", RAD_P_INT, kTopk };
    p[3] = { "ratio", RAD_P_INT, kRatio }; p[4] = { "seqs", RAD_P_INT, ncu };
    RadArgs b{}; b.t = tt; b.n_t = 8; b.p = p; b.n_p = 5;
    const int64_t need = r4d_rad_qsa_select_scratch(&b);
    std::vector<uint32_t> scratch((size_t)(need / 4 + 1), 0xA5A5A5A5u);
    b.scratch = scratch.data(); b.scratch_bytes = need;
    rc = r4d_rad_qsa_select(&b, nullptr);
    if (rc != RAD_OK) { std::printf("FAIL select launch rc %d\n", rc); return 1; }
    const std::string ek(emu_last_kernel ? emu_last_kernel : "");
    if (kinds && kinds->find(sk + "+" + ek) == std::string::npos) *kinds += (kinds->empty() ? "" : ", ") + sk + "+" + ek;
    ++*nlaunch;
    return 0;
}
int whole(const Step& s, Sel& out, int* nl, std::string* k) { out.init(s.T + 16); return launch(s, 0, s.T, s.cu, 0, out, 0, nl, k); }
/* lever QRD: rank r's rows [r q, r q + mine) at the bounds less r q, positions + r q, gathered rank-major into rows [0, T) */
int qrd(const Step& s, Sel& out, int* nl, std::string* k) {
    out.init(s.T + 16);
    const int q = ((s.T + 15) / 16) * 4;
    int bad = 0;
    for (int r = 0; r < 4; ++r) {
        const int base = r * q, mine = std::min(q, s.T - base);
        if (mine <= 0) { std::printf("FAIL QRD: rank %d holds no row\n", r); return 1; }
        std::vector<int32_t> cu = s.cu;
        for (auto& c : cu) c -= base;
        Sel slot; slot.init(q);
        bad += launch(s, base, mine, cu, base, slot, 0, nl, k);
        for (int i = 0; i < mine; ++i) {
            const int row = base + i;
            std::memcpy(&out.sel[(size_t)row * (kTopk + 1)], &slot.sel[(size_t)i * (kTopk + 1)], (kTopk + 1) * 4);
            out.nsel[(size_t)row] = slot.nsel[(size_t)i]; out.sequ[(size_t)row] = slot.sequ[(size_t)i];
        }
    }
    return bad;
}
/* the permuted step's rows back at their original rows (mapped = false: the control, left in the permuted order) */
void unpermute(const Sel& in, const std::vector<int>& row_of, int T, Sel& out, bool mapped) {
    out.init(T + 16);
    for (int j = 0; j < T; ++j) {
        const int o = mapped ? row_of[(size_t)j] : j;
        std::memcpy(&out.sel[(size_t)o * (kTopk + 1)], &in.sel[(size_t)j * (kTopk + 1)], (kTopk + 1) * 4);
        out.nsel[(size_t)o] = in.nsel[(size_t)j]; out.sequ[(size_t)o] = in.sequ[(size_t)j];
    }
}
int differ(int T, const Sel& a, const Sel& b) {
    int n = 0;
    for (int r = 0; r < T; ++r)
        if (std::memcmp(&a.sel[(size_t)r * (kTopk + 1)], &b.sel[(size_t)r * (kTopk + 1)], (kTopk + 1) * 4) || a.nsel[(size_t)r] != b.nsel[(size_t)r] ||
            a.sequ[(size_t)r] != b.sequ[(size_t)r]) ++n;
    return n;
}
double imbalance(const std::vector<int64_t>& w, int off) {
    double mx = 0, sum = 0;
    for (int r = 0; r < 4; ++r) { mx = std::max(mx, (double)w[(size_t)(off + r)]); sum += (double)w[(size_t)(off + r)]; }
    return sum > 0 ? mx / (sum / 4) : 0;
}
}  // namespace

int main() {
    int fails = 0, checks = 0, nl = 0;
    std::vector<Step> steps;
    {   /* c32: falling histories with noise */
        std::vector<int> rows(32, 4), hist(32);
        g_x = 77; for (int i = 0; i < 32; ++i) hist[(size_t)i] = 11000 - i * 300 + (int)(rnd() % 900);
        steps.push_back(make("c32: 32 x 4 rows, histories 1,200..11,900 falling + noise", rows, hist, 9, 11));
    }
    {   /* c29: QRD's 32 / 32 / 32 / 20 */
        std::vector<int> rows(29, 4), hist(29);
        g_x = 78; for (int i = 0; i < 29; ++i) hist[(size_t)i] = 10000 - i * 300 + (int)(rnd() % 700);
        steps.push_back(make("c29: 29 x 4 = 116 rows (32 / 32 / 32 / 20), falling", rows, hist, 61, 12));
    }
    {   /* ragged rows 3..5, shuffled histories */
        std::vector<int> rows(30), hist(30);
        g_x = 79; for (int i = 0; i < 30; ++i) { rows[(size_t)i] = 3 + (int)(rnd() % 3); hist[(size_t)i] = 800 + (int)(rnd() % 10000); }
        steps.push_back(make("ragged: 30 seqs x 3..5 rows, histories shuffled 800..10,800", rows, hist, 9, 13));
    }
    {   /* c16: two very long sequences among short ones */
        std::vector<int> rows(16, 4), hist(16, 600);
        hist[3] = 11500; hist[4] = 10900; hist[0] = 2500;
        steps.push_back(make("c16: 16 x 4 rows, two long (11,500 / 10,900) among short", rows, hist, 61, 14));
    }
    for (const Step& s : steps) {
        std::string kinds;
        Sel ref; fails += whole(s, ref, &nl, &kinds);
        Sel a; fails += qrd(s, a, &nl, &kinds);
        const int da = differ(s.T, ref, a); ++checks;
        std::vector<int64_t> ctx; for (int i = 0; i < s.S; ++i) ctx.push_back(s.hist[(size_t)i]);
        std::vector<int32_t> rows32(s.rows.begin(), s.rows.end()), perm;
        std::vector<int64_t> work;
        const bool moved = rad::qrdb_order(s.S, rows32.data(), ctx.data(), 4, &perm, &work);
        std::vector<int> row_of;
        const Step p = permute(s, perm, true, &row_of);
        Sel pb; fails += qrd(p, pb, &nl, &kinds);
        Sel b; unpermute(pb, row_of, s.T, b, true);
        const int db = differ(s.T, ref, b); ++checks;
        Sel c1; unpermute(pb, row_of, s.T, c1, false);
        const int dc1 = differ(s.T, ref, c1); ++checks;
        std::vector<int> row_of2;
        const Step p2 = permute(s, perm, false, &row_of2);
        Sel pc; fails += qrd(p2, pc, &nl, &kinds);
        Sel c2; unpermute(pc, row_of2, s.T, c2, true);
        const int dc2 = differ(s.T, ref, c2); ++checks;
        int nperm = 0; for (int i = 0; i < s.S; ++i) nperm += perm[(size_t)i] != i;
        std::printf("%-64s T %d | QRD (today's order) vs whole: %s (%d rows) | QRD-B (%d of %d sequences moved) vs whole: %s (%d rows) | "
                    "CONTROLS: not mapped back %s (%d), tables not permuted %s (%d) | modelled slice work max / mean: today %.3f, QRD-B %.3f "
                    "(slices today %lld / %lld / %lld / %lld, QRD-B %lld / %lld / %lld / %lld) | kernels %s\n",
                    s.name.c_str(), s.T, da ? "DIFFERENT" : "IDENTICAL", da, nperm, s.S, db ? "DIFFERENT" : "IDENTICAL", db,
                    dc1 ? "DIFFERENT" : "IDENTICAL", dc1, dc2 ? "DIFFERENT" : "IDENTICAL", dc2,
                    work.empty() ? 0.0 : imbalance(work, 0), work.empty() ? 0.0 : imbalance(work, 4),
                    work.empty() ? 0LL : (long long)work[0], work.empty() ? 0LL : (long long)work[1], work.empty() ? 0LL : (long long)work[2],
                    work.empty() ? 0LL : (long long)work[3], work.empty() ? 0LL : (long long)work[4], work.empty() ? 0LL : (long long)work[5],
                    work.empty() ? 0LL : (long long)work[6], work.empty() ? 0LL : (long long)work[7], kinds.c_str());
        if (da || db) ++fails;
        if (!moved || !dc1 || !dc2) ++fails;
        if (!work.empty() && imbalance(work, 4) > imbalance(work, 0) + 1e-9) { std::printf("FAIL: QRD-B's modelled balance is worse than today's\n"); ++fails; }
        std::fflush(stdout);
    }
    std::printf("QRD-B EMU: %zu steps, %d comparisons, %d launches, %d failure(s)\n", steps.size(), checks, nl, fails);
    return fails ? 1 : 0;
}
