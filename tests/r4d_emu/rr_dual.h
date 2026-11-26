/* tests/r4d_emu: VRAM audit track R (26.11.2026) -- the dual run a rope reader takes under RADIANCE_DS41_ROPE_ROWS.
 *
 * deepseek41 hands every rope reader, in place of the [max_ctx, rot] cos_sin plane and the rows' positions, a plane at
 * the pass's rows (rope_table_at_row: row r holds positions[r]'s angles) and that op's `rows` operand (r, or -1 where the
 * position is outside [0, max_ctx)). rr_dual runs a reader's launch as the test issued it (the position-indexed plane at
 * the positions) and again with that substitution, from the same starting bytes of every operand, and counts every byte
 * of every operand that differs after the two runs (the planes and the row operands excepted). The substitute plane is
 * [kRrBase + M, rot]: its first kRrBase rows and every row whose position is off the plane hold a NaN sentinel, so a
 * reader that indexed it by anything but the rows operand, or read a row it should skip, would change its output; the
 * rows operand is kRrBase + m (an issue's slice of the step's rows starts past row 0 in deepseek41 too).
 *
 * The plane's rows are copied from the test's plane (rope_table's values would do the same: test_ds41rr_tab checks that
 * rope_table_at_row writes rope_table's bits). `pos_idx` is the reader's positions operand, `cs_idx` its plane;
 * `rows_idx` < 0 puts the rows operand in place of the positions (every reader but the fold d forms), else appends it at
 * operand rows_idx (the fold d forms' trailing rope_rows: the positions stay the attention's). */
#pragma once
#include "rad_abi.h"
#include "rad_plugin.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace rr {

constexpr int64_t kRrBase = 3;
inline long long g_calls = 0, g_fail = 0, g_rows_off = 0, g_rows = 0;

/* bytes from t.data to one past its last element (strided, rank <= 4); 0 for a null tensor */
inline size_t extent(const RadTensor& t) {
    if (!t.data || t.rank == 0) return 0;
    const int bits = rad_dtype_bits(t.dtype);
    if (bits <= 0) return 0;
    int64_t last = 0;
    for (uint32_t d = 0; d < t.rank; ++d) {
        if (t.shape[d] <= 0) return 0;
        last += (t.shape[d] - 1) * t.stride[d];
    }
    return (size_t)(((last + 1) * bits + 7) / 8);
}

inline int dual(int (*real)(const RadArgs*, RadStream), const char* name, const RadArgs* a, RadStream s, int cs_idx,
                int pos_idx, int rows_idx) {
    ++g_calls;
    const RadTensor& cs = a->t[cs_idx];
    const RadTensor& po = a->t[pos_idx];
    if (!cs.data || !po.data || cs.rank != 2 || po.dtype != RAD_I32) return real(a, s);   /* not a rope issue: as is */
    const int64_t M = (int64_t)(rad_tensor_numel(&po)), rot = cs.shape[1], tab = cs.shape[0];
    /* every operand's starting bytes */
    const int n = a->n_t;
    std::vector<std::vector<unsigned char>> before((size_t)n), after1((size_t)n);
    for (int i = 0; i < n; ++i) {
        const size_t e = extent(a->t[i]);
        before[(size_t)i].assign((const unsigned char*)a->t[i].data, (const unsigned char*)a->t[i].data + e);
    }
    const int rc1 = real(a, s);
    for (int i = 0; i < n; ++i) {
        const size_t e = extent(a->t[i]);
        after1[(size_t)i].assign((const unsigned char*)a->t[i].data, (const unsigned char*)a->t[i].data + e);
        if (e) std::memcpy(a->t[i].data, before[(size_t)i].data(), e);
    }
    /* the plane at the rows and the rows operand */
    const int64_t prs = po.rank ? po.stride[po.rank - 1] : 1;
    std::vector<float> plane((size_t)((kRrBase + M) * rot));
    const uint32_t nan_bits = 0x7fc0dead;
    for (auto& v : plane) std::memcpy(&v, &nan_bits, 4);
    std::vector<int32_t> rows((size_t)M);
    for (int64_t m = 0; m < M; ++m) {
        const int32_t p = ((const int32_t*)po.data)[m * prs];
        const bool in = p >= 0 && p < tab;
        rows[(size_t)m] = in ? (int32_t)(kRrBase + m) : -1;
        g_rows += 1;
        g_rows_off += in ? 0 : 1;
        if (in)
            for (int64_t i = 0; i < rot; ++i)
                plane[(size_t)((kRrBase + m) * rot + i)] =
                    ((const float*)cs.data)[p * cs.stride[0] + i * cs.stride[1]];
    }
    std::vector<RadTensor> t2(a->t, a->t + n);
    RadTensor pt{};
    pt.data = plane.data();
    pt.dtype = RAD_F32;
    pt.rank = 2;
    pt.shape[0] = kRrBase + M;
    pt.shape[1] = rot;
    pt.stride[0] = rot;
    pt.stride[1] = 1;
    t2[(size_t)cs_idx] = pt;
    RadTensor rt{};
    rt.data = rows.data();
    rt.dtype = RAD_I32;
    rt.rank = 1;
    rt.shape[0] = M;
    rt.stride[0] = 1;
    if (rows_idx < 0) {
        t2[(size_t)pos_idx] = rt;
    } else {
        while ((int)t2.size() < rows_idx) t2.push_back(RadTensor{});
        if ((int)t2.size() == rows_idx) t2.push_back(rt);
        else t2[(size_t)rows_idx] = rt;
    }
    RadArgs a2 = *a;
    a2.t = t2.data();
    a2.n_t = (int)t2.size();
    const int rc2 = real(&a2, s);
    long long d = 0;
    for (int i = 0; i < n; ++i) {
        if (i == cs_idx || (rows_idx < 0 && i == pos_idx)) continue;
        const size_t e = extent(a->t[i]);
        if (e) d += std::memcmp(a->t[i].data, after1[(size_t)i].data(), e) != 0
                        ? (long long)[&] { long long k = 0; for (size_t j = 0; j < e; ++j)
                                               k += ((const unsigned char*)a->t[i].data)[j] != after1[(size_t)i][j];
                                           return k; }()
                        : 0;
    }
    if (rc1 != rc2 || d) {
        ++g_fail;
        std::printf("FAIL track R dual %s: rc %d vs %d, %lld bytes differ (M %lld, plane %lld rows)\n", name, rc1, rc2, d,
                    (long long)M, (long long)tab);
    }
    return rc1;
}

inline void report(const char* what) {
    std::printf("track R dual runs (%s): %lld calls, %lld rows (%lld off the plane: rows -1), %lld failure(s)\n", what,
                g_calls, g_rows, g_rows_off, g_fail);
}

}  // namespace rr
