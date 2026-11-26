/* tests/r4d_emu: tp8 loop P108 round 104 (lever RSA, the row-sharded encoder attention) -- DeepSeek-V4.1's attn_sparse_sink
 * (r4d_ds41_sparse.hip) over ONE QUARTER of a prompt chunk's rows, as deepseek41's RSA issue launches it on a rank, against the
 * whole chunk's launch, on the host SIMT emulator:
 *
 *   quarter  rank r of 4 launches rows [r q, r q + n) (q = ceil(M / 4)): the q / sel / out row views at the quarter, the positions
 *            from the quarter's first row, the WHOLE segment's cu view {0, M} (the kernel clamps the sequence's last row to the
 *            launch's M - 1) and the quarter's window count wused' = wused - (pos[M - 1] - pos[r q + n - 1]) -- the two sub_i32
 *            launches of the issue, done here on the host -- so first = last + 1 - wused' is the segment's first window slot. Every
 *            output bit of every quarter must be the whole launch's at those rows, in the forms a quarter takes: the WMMA prefill
 *            form (quarters of 64 / 96 rows, 16 heads a rank, ratios 1 and 4, the bf16 and the packed nvfp4 latent, a window table
 *            that starts mid-sequence) and the scalar kernel (a q pitch the WMMA form refuses);
 *   cu       the quarter's own cu view {0, n} gives the same bytes (the kernel reads cu only for the row's sequence and its last
 *            row);
 *   mutant   the quarter with the WHOLE segment's wused (round 103's review finding): ranks 0..2's rows read the wrong window
 *            slots and differ; rank 3's (no rows after it) are the whole launch's.
 *   fold4    tp8 loop P108c: add_fold4 (r4d_ds41_elem.hip) over four bf16 partials = the exact reduce-scatter's per-element fold
 *            (acc = 0.f, += each rank's word in ascending rank, (__hip_bfloat16) once: r4d_ar_sp_rows.hip) bit for bit -- random
 *            rows, rounding ties, cancellations to +-0, four -0 partials (+0, the fold's start), infinities, subnormals, NaNs --
 *            at row pitches wider than n and with y aliasing the first partial; and = round 104's composite (fill, widen, add f32
 *            four times, narrow RNE) on every non-NaN value. A mutant fold that starts from the first partial (no +0) is caught on
 *            the four -0 partials.
 */
#include "rad_abi.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <hip/hip_bf16.h>

extern "C" int r4d_rad_ds41_attn_sparse_sink(const RadArgs*, RadStream);
extern "C" int r4d_ds41_entry_store_nv4(const RadArgs*, RadStream);
extern "C" int r4d_rad_add_fold4(const RadArgs*, RadStream);
extern "C" int r4d_rad_ds41_latent_unpack(const RadArgs*, RadStream);
extern "C" int r4d_rad_ds41_attn_sparse_sink_unpacked(const RadArgs*, RadStream);

namespace {

constexpr int kD = 512, kSlots = 144;

RadTensor tens(const void* p, uint32_t dt, std::vector<int64_t> shape, int64_t row_stride = 0) {
    RadTensor t{};
    t.data = const_cast<void*>(p);
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.stride[i] = st;
        st *= shape[i];
    }
    if (row_stride && t.rank == 2) t.stride[0] = row_stride;
    return t;
}
RadParam pint(const char* k, long long v) { return { k, RAD_P_INT, v, 0, nullptr, 0.0 }; }
RadParam pf64(const char* k, double v) { return { k, RAD_P_F64, 0, 0, nullptr, v }; }
RadParam pstr(const char* k, const char* v) { return { k, RAD_P_STR, 0, 0, v, 0.0 }; }

int g_fail = 0, g_check = 0;
void expect(bool ok, const char* name, const char* what, long long a = 0, long long b = 0) {
    ++g_check;
    if (ok) return;
    ++g_fail;
    std::printf("FAIL %s: %s (%lld, %lld)\n", name, what, a, b);
}

/* quant_roundtrip(fp4_e2m1, e4m3, 16) on one block of 16, in place (libref's rule; test_ds41attn's port) */
void roundtrip16(uint16_t* v) {
    static const float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(rad_bf16_to_f32(v[i])));
    amax = std::max(amax, 6.0f * 0x1p-9f);
    const float scale = rad_fp8e4m3_to_f32(rad_f32_to_fp8e4m3(amax / 6.0f));
    for (int i = 0; i < 16; ++i) {
        const float x = std::clamp(rad_bf16_to_f32(v[i]) / scale, -6.0f, 6.0f), ax = std::fabs(x);
        unsigned best = 0;
        for (unsigned c = 1; c < 8; ++c) {
            const float d = std::fabs(kMag[c] - ax), db = std::fabs(kMag[best] - ax);
            if (d < db || (d == db && (c & 1u) == 0u)) best = c;
        }
        v[i] = rad_f32_to_bf16((std::signbit(x) ? -1.0f : 1.0f) * kMag[best] * scale);
    }
}

/* One sequence's prompt chunk of M rows ending at position `last`: the window cache (its table from position `first0`, so
 * wused = last + 1 - first0), the compressed latent at `ratio` (bf16; packed below), selections, sinks. */
struct Fix {
    int H = 16, ratio = 1, win = 128, topk = 64, M = 0;
    int64_t nwblk = 0, ncblk = 0, nwbt = 0, ncbt = 0, first0 = 0;
    const int bs = 16;
    std::vector<uint16_t> q, wc, cc, pk;
    std::vector<int32_t> wbt, wused, cbt, sel, pos;
    std::vector<float> sink;
};

Fix make(uint32_t seed, int ratio, int M, int last, int first0) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> pct(0, 99);
    Fix f;
    f.ratio = ratio;
    f.M = M;
    f.first0 = first0;
    for (int i = 0; i < M; ++i) f.pos.push_back(last - M + 1 + i);
    auto bf = [&](float sc) { return rad_f32_to_bf16(nd(rng) * sc); };
    f.q.resize((size_t)M * f.H * kD);
    for (auto& x : f.q) x = bf(0.05f);
    const int64_t span = (int64_t)last + 1 - first0;   /* the window table's slots: positions first0 .. last */
    f.nwbt = (span + f.bs - 1) / f.bs + 1;
    f.nwblk = f.nwbt + 5;
    std::vector<int32_t> perm((size_t)f.nwblk);
    for (int64_t i = 0; i < f.nwblk; ++i) perm[(size_t)i] = (int32_t)i;
    std::shuffle(perm.begin(), perm.end(), rng);
    f.wbt.assign((size_t)f.nwbt, -1);
    for (int64_t b = 0; b < f.nwbt; ++b) f.wbt[(size_t)b] = perm[(size_t)b];
    f.wc.resize((size_t)(f.nwblk * f.bs * kD));
    for (auto& x : f.wc) x = bf(1.0f);
    f.wused.push_back((int32_t)span);
    const int64_t nent = ((int64_t)last + 1) / ratio + 1;
    f.ncbt = nent + 1;
    f.ncblk = f.ncbt + 5;
    std::vector<int32_t> cperm((size_t)f.ncblk);
    for (int64_t i = 0; i < f.ncblk; ++i) cperm[(size_t)i] = (int32_t)i;
    std::shuffle(cperm.begin(), cperm.end(), rng);
    f.cbt.assign((size_t)f.ncbt, -1);
    for (int64_t c = 0; c < f.ncbt; ++c) f.cbt[(size_t)c] = pct(rng) < 2 ? -1 : cperm[(size_t)c];
    f.cc.resize((size_t)(f.ncblk * kD));
    for (int64_t e = 0; e < f.ncblk; ++e)
        for (int b = 0; b < kD / 16; ++b) {
            const int k = pct(rng);
            const float sc = k < 8 ? 1e-3f : k < 16 ? 0.02f : k < 18 ? 0.0f : 1.0f;
            uint16_t* v = &f.cc[(size_t)(e * kD + b * 16)];
            for (int i = 0; i < 16; ++i) v[i] = bf(sc);
            roundtrip16(v);
        }
    f.sel.resize((size_t)M * f.topk);
    for (int m = 0; m < M; ++m) {
        const int64_t reach = ((int64_t)f.pos[(size_t)m] + 1) / ratio;
        std::uniform_int_distribution<int64_t> any(0, std::max<int64_t>(0, reach - 1));
        for (int t = 0; t < f.topk; ++t)
            f.sel[(size_t)(m * f.topk + t)] = (reach > 0 && pct(rng) < 95) ? (int32_t)any(rng) : -1;
    }
    f.sink.resize((size_t)f.H);
    for (auto& x : f.sink) x = nd(rng);
    /* the packed latent (entry_store nvfp4, the kernel's own) */
    f.pk.assign((size_t)(f.ncblk * kSlots), 0x7777);
    std::vector<int32_t> page((size_t)f.ncblk);
    for (int64_t i = 0; i < f.ncblk; ++i) page[(size_t)i] = (int32_t)i;
    RadTensor t[3] = { tens(f.cc.data(), RAD_BF16, { f.ncblk, kD }), tens(page.data(), RAD_I32, { f.ncblk }),
                       tens(f.pk.data(), RAD_BF16, { f.ncblk, 1, f.ratio, kSlots / f.ratio }) };
    RadParam p[5] = { pint("M", f.ncblk), pint("n", kD), pint("block_size", f.ratio), pstr("dtype", "bf16"),
                      pstr("format", "nvfp4") };
    RadArgs a{};
    a.t = t;
    a.n_t = 3;
    a.p = p;
    a.n_p = 5;
    if (r4d_ds41_entry_store_nv4(&a, nullptr) != RAD_OK) std::printf("note: entry_store nvfp4 refused the fixture\n");
    return f;
}

/* attn_sparse_sink over rows [r0, r0 + n) of the fixture: q (pitch qp, the whole buffer's), sel, pos and out from row r0; cu and
 * wused as given (one sequence) */
int attn(const Fix& f, bool packed, int64_t r0, int64_t n, const int32_t* cu, const int32_t* wused, const uint16_t* q,
         int64_t qp, uint16_t* out) {
    RadTensor t[11] = {
        tens(q + r0 * qp, RAD_BF16, { n, (int64_t)f.H * kD }, qp),
        tens(f.wc.data(), RAD_BF16, { f.nwblk, 1, f.bs, kD }),
        tens(f.wbt.data(), RAD_I32, { 1, f.nwbt }),
        tens(wused, RAD_I32, { 1 }),
        packed ? tens(f.pk.data(), RAD_BF16, { f.ncblk, 1, f.ratio, kSlots / f.ratio })
               : tens(f.cc.data(), RAD_BF16, { f.ncblk, 1, f.ratio, kD / f.ratio }),
        tens(f.cbt.data(), RAD_I32, { 1, f.ncbt }),
        tens(f.sel.data() + r0 * f.topk, RAD_I32, { n, f.topk }),
        tens(f.pos.data() + r0, RAD_I32, { n }),
        tens(cu, RAD_I32, { 2 }),
        tens(f.sink.data(), RAD_F32, { f.H }),
        tens(out + r0 * (int64_t)f.H * kD, RAD_BF16, { n, (int64_t)f.H * kD }),
    };
    std::vector<RadParam> p = { pint("M", n), pint("heads", f.H), pint("dim", kD), pint("window", f.win), pint("ratio", f.ratio),
                                pint("topk", f.topk), pf64("scale", 1.0 / std::sqrt((double)kD)), pstr("dtype", "bf16") };
    if (packed) p.push_back(pstr("latent_format", "nvfp4"));
    RadArgs a{};
    a.t = t;
    a.n_t = 11;
    a.p = p.data();
    a.n_p = (int)p.size();
    return r4d_rad_ds41_attn_sparse_sink(&a, nullptr);
}

/* RSA PORT 26.11. (START 47's finding): a compressed layer's quarter over lever DKV-U's plan, as the corrected issue runs it --
 * ONE latent_unpack over the quarter (M = n, the quarter's positions, the segment's cu view, the plan buffer's whole capacity
 * `rows` x `per` entries), then attn_sparse_sink_unpacked over the quarter with those operands (+ plan_full 0 / 1) */
int unpack_q(const Fix& f, int64_t r0, int64_t n, const int32_t* cu, uint16_t* u, int64_t rows, int64_t w) {
    RadTensor t[5] = { tens(f.pk.data(), RAD_BF16, { f.ncblk, 1, f.ratio, kSlots / f.ratio }), tens(f.cbt.data(), RAD_I32, { 1, f.ncbt }),
                       tens(f.pos.data() + r0, RAD_I32, { n }), tens(cu, RAD_I32, { 2 }), tens(u, RAD_BF16, { rows, w }) };
    RadParam p[4] = { pint("M", n), pint("dim", kD), pint("ratio", f.ratio), pstr("latent_format", "nvfp4") };
    RadArgs a{};
    a.t = t;
    a.n_t = 5;
    a.p = p;
    a.n_p = 4;
    return r4d_rad_ds41_latent_unpack(&a, nullptr);
}
int attn_u(const Fix& f, int64_t r0, int64_t n, const int32_t* cu, const int32_t* wused, const uint16_t* q, int64_t qp,
           uint16_t* out, const uint16_t* u, int64_t rows, int64_t w, bool plan_full) {
    RadTensor t[12] = {
        tens(q + r0 * qp, RAD_BF16, { n, (int64_t)f.H * kD }, qp),
        tens(f.wc.data(), RAD_BF16, { f.nwblk, 1, f.bs, kD }),
        tens(f.wbt.data(), RAD_I32, { 1, f.nwbt }),
        tens(wused, RAD_I32, { 1 }),
        tens(f.pk.data(), RAD_BF16, { f.ncblk, 1, f.ratio, kSlots / f.ratio }),
        tens(f.cbt.data(), RAD_I32, { 1, f.ncbt }),
        tens(f.sel.data() + r0 * f.topk, RAD_I32, { n, f.topk }),
        tens(f.pos.data() + r0, RAD_I32, { n }),
        tens(cu, RAD_I32, { 2 }),
        tens(f.sink.data(), RAD_F32, { f.H }),
        tens(out + r0 * (int64_t)f.H * kD, RAD_BF16, { n, (int64_t)f.H * kD }),
        tens(u, RAD_BF16, { rows, w }),
    };
    std::vector<RadParam> p = { pint("M", n), pint("heads", f.H), pint("dim", kD), pint("window", f.win), pint("ratio", f.ratio),
                                pint("topk", f.topk), pf64("scale", 1.0 / std::sqrt((double)kD)), pstr("dtype", "bf16"),
                                pstr("latent_format", "nvfp4") };
    if (plan_full) p.push_back(pint("plan_full", 1));
    RadArgs a{};
    a.t = t;
    a.n_t = 12;
    a.p = p.data();
    a.n_p = (int)p.size();
    return r4d_rad_ds41_attn_sparse_sink_unpacked(&a, nullptr);
}
/* index_topk's order (ascending, then -1): the DKV-U tiles are runs of the sorted selections, as on cards */
Fix sorted_sel(Fix f) {
    for (int m = 0; m < f.M; ++m) {
        int32_t* r = &f.sel[(size_t)(m * f.topk)];
        std::sort(r, r + f.topk, [](int32_t x, int32_t y) { return (x < 0) != (y < 0) ? y < 0 : x < y; });
    }
    return f;
}
void quarter_unpacked_case(const char* name, const Fix& f, int64_t per) {
    const int64_t row = (int64_t)f.H * kD;
    const size_t no = (size_t)f.M * row;
    const int32_t cu_whole[2] = { 0, f.M };
    std::vector<uint16_t> whole(no, 0x5555);
    expect(attn(f, true, 0, f.M, cu_whole, f.wused.data(), f.q.data(), row, whole.data()) == RAD_OK, name, "whole launch (plain, packed)");
    const int64_t q = (f.M + 3) / 4, rows = f.M, w = per * kD;
    for (int pf = 0; pf < 2; ++pf) {
        std::vector<uint16_t> rsa(no, 0x3333);
        for (int r = 0; r < 4; ++r) {
            const int64_t r0 = std::min<int64_t>(r * q, f.M), n = std::max<int64_t>(0, std::min<int64_t>(q, f.M - r0));
            if (n == 0) continue;
            const int32_t t = f.pos[(size_t)f.M - 1] - f.pos[(size_t)(r0 + n - 1)];
            const int32_t wq[1] = { f.wused[0] - t };
            std::vector<uint16_t> ub((size_t)(rows * w + 8), 0x4444);
            uint16_t* u = (uint16_t*)(((uintptr_t)ub.data() + 15) & ~(uintptr_t)15);
            for (int64_t i = 0; i < rows * w; ++i) u[i] = 0x4444;
            expect(unpack_q(f, r0, n, cu_whole, u, rows, w) == RAD_OK, name, "quarter latent_unpack");
            expect(attn_u(f, r0, n, cu_whole, wq, f.q.data(), row, rsa.data(), u, rows, w, pf != 0) == RAD_OK, name,
                   "quarter attn_sparse_sink_unpacked");
            int64_t d = 0;
            for (int64_t i = r0 * row; i < (r0 + n) * row; ++i) d += rsa[(size_t)i] != whole[(size_t)i];
            char what[200];
            std::snprintf(what, sizeof what, "quarter %d over DKV-U's quarter plan (%lld x %lld entries, plan_full %d): bits differ "
                          "from the whole plain launch's", r, (long long)rows, (long long)per, pf);
            expect(d == 0, name, what, d, n * row);
        }
    }
    if (per == 1) {   /* MUTANT: the plan unpacked over the WHOLE segment's rows (its last position) read by quarter 0: the
                       * truncated plan's span differs from the one quarter 0 computes, so its rows are read at the wrong entries */
        const int32_t t = f.pos[(size_t)f.M - 1] - f.pos[(size_t)(q - 1)];
        const int32_t wq[1] = { f.wused[0] - t };
        std::vector<uint16_t> ub((size_t)(rows * w + 8), 0x4444), mut(no, 0x1111);
        uint16_t* u = (uint16_t*)(((uintptr_t)ub.data() + 15) & ~(uintptr_t)15);
        expect(unpack_q(f, 0, f.M, cu_whole, u, rows, w) == RAD_OK, name, "mutant: whole-segment latent_unpack");
        expect(attn_u(f, 0, q, cu_whole, wq, f.q.data(), row, mut.data(), u, rows, w, false) == RAD_OK, name, "mutant launch");
        int64_t dm = 0;
        for (int64_t i = 0; i < q * row; ++i) dm += mut[(size_t)i] != whole[(size_t)i];
        expect(dm > 0, name, "MUTANT (quarter 0 over the whole segment's truncated plan) was not caught", dm, 0);
    }
}

void quarter_case(const char* name, const Fix& f, bool packed, int64_t q_pitch) {
    const int64_t qp = q_pitch ? q_pitch : (int64_t)f.H * kD, row = (int64_t)f.H * kD;
    std::vector<uint16_t> qv((size_t)(f.M * qp), 0);
    for (int m = 0; m < f.M; ++m) std::memcpy(&qv[(size_t)(m * qp)], &f.q[(size_t)m * row], (size_t)row * 2);
    const size_t no = (size_t)f.M * row;
    const int32_t cu_whole[2] = { 0, f.M };
    std::vector<uint16_t> whole(no, 0x5555);
    expect(attn(f, packed, 0, f.M, cu_whole, f.wused.data(), qv.data(), qp, whole.data()) == RAD_OK, name, "whole launch");
    int64_t nz = 0;
    for (size_t i = 0; i < no; ++i) nz += (whole[i] & 0x7fffu) != 0;
    expect(nz > (int64_t)no / 2, name, "the whole launch's output is mostly zero (the fixture did not reach the keys)", nz, (long long)no);
    const int64_t q = (f.M + 3) / 4;
    std::vector<uint16_t> rsa(no, 0x3333), own(no, 0x2222), mut(no, 0x1111);
    for (int r = 0; r < 4; ++r) {
        const int64_t r0 = std::min<int64_t>(r * q, f.M), n = std::max<int64_t>(0, std::min<int64_t>(q, f.M - r0));
        if (n == 0) continue;
        /* the issue's two sub_i32 launches: t = pos[M - 1] - pos[q_last]; wused' = wused - t */
        const int32_t t = f.pos[(size_t)f.M - 1] - f.pos[(size_t)(r0 + n - 1)];
        const int32_t wq[1] = { f.wused[0] - t };
        const int32_t cu_q[2] = { 0, (int32_t)n };
        expect(attn(f, packed, r0, n, cu_whole, wq, qv.data(), qp, rsa.data()) == RAD_OK, name, "quarter launch");
        expect(attn(f, packed, r0, n, cu_q, wq, qv.data(), qp, own.data()) == RAD_OK, name, "quarter launch, own cu");
        expect(attn(f, packed, r0, n, cu_whole, f.wused.data(), qv.data(), qp, mut.data()) == RAD_OK, name, "mutant launch");
        int64_t d = 0, dc = 0, dm = 0;
        for (int64_t i = r0 * row; i < (r0 + n) * row; ++i) {
            d += rsa[(size_t)i] != whole[(size_t)i];
            dc += own[(size_t)i] != whole[(size_t)i];
            dm += mut[(size_t)i] != whole[(size_t)i];
        }
        char what[160];
        std::snprintf(what, sizeof what, "quarter %d (rows %lld..%lld): bits differ from the whole launch's", r, (long long)r0,
                      (long long)(r0 + n - 1));
        expect(d == 0, name, what, d, n * row);
        std::snprintf(what, sizeof what, "quarter %d with its own cu view: bits differ from the whole launch's", r);
        expect(dc == 0, name, what, dc, n * row);
        if (r < 3 && t > 0) {
            std::snprintf(what, sizeof what, "MUTANT quarter %d (the segment's wused) was not caught", r);
            expect(dm > 0, name, what, dm, 0);
        } else {
            std::snprintf(what, sizeof what, "quarter %d (no rows after it) with the segment's wused differs", r);
            expect(dm == 0, name, what, dm, 0);
        }
    }
    /* no quarter wrote outside its rows: the four quarters together are the whole launch */
    int64_t dall = 0;
    for (size_t i = 0; i < no; ++i) dall += rsa[i] != whole[i];
    expect(dall == 0, name, "the four quarters together differ from the whole launch", dall, (long long)no);
}


/* tp8 loop P108c: the fold of four partials */
uint16_t rs_fold(const uint16_t* v) {   /* r4d_ar_sp_rows.hip's per-element arithmetic */
    float acc = 0.f;
    for (int k = 0; k < 4; ++k) acc += rad_bf16_to_f32(v[k]);
    const __hip_bfloat16 o = (__hip_bfloat16)acc;
    uint16_t u;
    std::memcpy(&u, &o, 2);
    return u;
}
uint16_t composite(const uint16_t* v) {   /* round 104's fill / widen / add f32 / narrow (r4d_common.h f32_to_bf16) */
    float acc = 0.f;
    for (int k = 0; k < 4; ++k) acc = acc + rad_bf16_to_f32(v[k]);
    uint32_t u;
    std::memcpy(&u, &acc, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
uint16_t no_zero_start(const uint16_t* v) {   /* MUTANT: the fold from the first partial */
    float acc = rad_bf16_to_f32(v[0]);
    for (int k = 1; k < 4; ++k) acc += rad_bf16_to_f32(v[k]);
    const __hip_bfloat16 o = (__hip_bfloat16)acc;
    uint16_t u;
    std::memcpy(&u, &o, 2);
    return u;
}
bool is_nan16(uint16_t h) { return (h & 0x7fffu) > 0x7f80u; }

void fold4_case(const char* name, uint32_t seed, int64_t M, int64_t n, int64_t pitch, bool alias) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> pct(0, 99);
    std::vector<std::vector<uint16_t>> p(4, std::vector<uint16_t>((size_t)(M * pitch), 0x7e7e));
    for (int64_t m = 0; m < M; ++m)
        for (int64_t i = 0; i < n; ++i) {
            const int kind = pct(rng);
            for (int k = 0; k < 4; ++k) {
                float v = nd(rng) * (kind < 5 ? 1e-38f : kind < 10 ? 3e38f : 1.0f);
                uint16_t h = rad_f32_to_bf16(v);
                if (kind >= 10 && kind < 15) h = 0x8000u;                                   /* four -0 */
                if (kind >= 15 && kind < 18) h = k == 0 ? 0x7f80u : h;                      /* +inf in one */
                if (kind == 18) h = k == 1 ? 0xffc1u : h;                                   /* a NaN */
                if (kind == 19) h = (k & 1) ? (uint16_t)(p[0][(size_t)(m * pitch + i)] ^ 0x8000u) : p[0][(size_t)(m * pitch + i)];   /* cancels */
                if (kind >= 20 && kind < 25) h = (uint16_t)(0x3f80u + (pct(rng) & 7));    /* near 1: ties */
                p[(size_t)k][(size_t)(m * pitch + i)] = h;
            }
        }
    std::vector<uint16_t> want((size_t)(M * n)), comp((size_t)(M * n)), mut((size_t)(M * n));
    for (int64_t m = 0; m < M; ++m)
        for (int64_t i = 0; i < n; ++i) {
            const uint16_t v[4] = { p[0][(size_t)(m * pitch + i)], p[1][(size_t)(m * pitch + i)], p[2][(size_t)(m * pitch + i)],
                                    p[3][(size_t)(m * pitch + i)] };
            want[(size_t)(m * n + i)] = rs_fold(v);
            comp[(size_t)(m * n + i)] = composite(v);
            mut[(size_t)(m * n + i)] = no_zero_start(v);
        }
    std::vector<uint16_t> y((size_t)(M * pitch), 0x5555);
    uint16_t* yp = alias ? p[0].data() : y.data();
    RadTensor t[5] = { tens(p[0].data(), RAD_BF16, { M, n }, pitch), tens(p[1].data(), RAD_BF16, { M, n }, pitch),
                       tens(p[2].data(), RAD_BF16, { M, n }, pitch), tens(p[3].data(), RAD_BF16, { M, n }, pitch),
                       tens(yp, RAD_BF16, { M, n }, pitch) };
    RadParam pr[3] = { pint("M", M), pint("n", n), pstr("dtype", "bf16") };
    RadArgs a{};
    a.t = t;
    a.n_t = 5;
    a.p = pr;
    a.n_p = 3;
    expect(r4d_rad_add_fold4(&a, nullptr) == RAD_OK, name, "add_fold4 launch");
    int64_t d = 0, dc = 0, nn = 0, dm = 0, pad = 0;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t i = 0; i < n; ++i) {
            const uint16_t g = yp[(size_t)(m * pitch + i)], w = want[(size_t)(m * n + i)];
            d += g != w;
            if (!is_nan16(w)) dc += comp[(size_t)(m * n + i)] != w;
            else ++nn;
            dm += mut[(size_t)(m * n + i)] != w;
        }
        if (!alias)
            for (int64_t i = n; i < pitch; ++i) pad += y[(size_t)(m * pitch + i)] != 0x5555;
    }
    expect(d == 0, name, "add_fold4 differs from the reduce-scatter's fold", d, M * n);
    expect(dc == 0, name, "the composite differs from the reduce-scatter's fold on a non-NaN value", dc, M * n - nn);
    expect(nn > 0, name, "the fixture holds no NaN fold", nn, 0);
    expect(dm > 0, name, "MUTANT (the fold from the first partial) not caught", dm, 0);
    expect(pad == 0, name, "add_fold4 wrote past n in a row", pad, 0);
}

}  // namespace

int main() {
    /* the WMMA prefill form: quarters of 64 rows (M 256) and 96 / 96 / 96 / 92 (M 380), 16 heads a rank (TP4), ratio 4 (the
     * model's compressed layers) and 1, the bf16 and packed latent; window tables from position 0 and from mid-sequence */
    {
        const Fix f = make(101, 4, 256, 3071, 0);
        quarter_case("WMMA, 256 rows (4 x 64), ratio 4, bf16 latent", f, false, 0);
        quarter_case("WMMA, 256 rows (4 x 64), ratio 4, nvfp4 latent", f, true, 0);
    }
    {
        const Fix f = make(102, 4, 380, 5000, 4500);
        quarter_case("WMMA, 380 rows (96 x 3 + 92), ratio 4, nvfp4 latent, window table from position 4500", f, true, 0);
    }
    {
        const Fix f = make(103, 1, 256, 2047, 1200);
        quarter_case("WMMA, 256 rows, ratio 1, bf16 latent, window table from position 1200", f, false, 0);
    }
    /* RSA PORT 26.11.: the compressed layers' quarters over lever DKV-U's plan (the corrected issue), a plan that holds every
     * entry (8 a row) and one that holds only part (1 a row: the attention unpacks the rest itself; plan_full wrong = exact too) */
    {
        const Fix f = make(105, 4, 256, 3071, 0);
        quarter_unpacked_case("DKV-U quarters, 256 rows, ratio 4, plan 8 a row", sorted_sel(f), 8);
        quarter_unpacked_case("DKV-U quarters, 256 rows, ratio 4, plan 1 a row", sorted_sel(f), 1);
    }
    {
        const Fix f = make(106, 4, 380, 5000, 4500);
        quarter_unpacked_case("DKV-U quarters, 380 rows, ratio 4, window table from position 4500, plan 4 a row", sorted_sel(f), 4);
        quarter_unpacked_case("DKV-U quarters, 380 rows, ratio 4, window table from position 4500, plan 1 a row", sorted_sel(f), 1);
    }
    /* the scalar kernel: a q pitch the WMMA form refuses (H D + 2), 4 x 50 rows */
    {
        const Fix f = make(104, 4, 200, 2999, 0);
        quarter_case("scalar kernel, 200 rows (4 x 50), ratio 4", f, false, (int64_t)f.H * kD + 2);
    }
    /* tp8 loop P108c: the fold of four partials (rows of 5120 at pitch 5120 / wider, y aliasing the first partial) */
    fold4_case("add_fold4, 64 x 5120", 201, 64, 5120, 5120, false);
    fold4_case("add_fold4, 33 x 1000 at pitch 1040", 202, 33, 1000, 1040, false);
    fold4_case("add_fold4, 64 x 5120, y = a", 203, 64, 5120, 5120, true);
    std::printf("ds41 RSA quarter attention + fold: %d checks, %d failure(s)\n", g_check, g_fail);
    return g_fail ? 1 : 0;
}
