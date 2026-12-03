/* core/sched/qrdb.h -- qwen-amd lane L3 lever QRD-B (02.12.2026): the decode entries of a pure decode step ORDERED so that lever QRD's
 * contiguous row slices (arch/common/rad_qsa.h: rank r scores and selects rows [r q, r q + q), q = ceil(T / 16) x 4, over each row's
 * sequence's whole history) carry about equal indexer work. Today the step's order is the scheduler's running order, and under AgentX's
 * ragged contexts the first rows carry the longest histories: card 0 is the last to reach the QSA gather in 73 % of attention layers
 * (direction round 02.12. §1c: score 137.8 / 124.3 / 95.0 / 65.3 us a launch by rank; 0.67 ms a c32 step, 0.58 systematic).
 *
 * The order changes no row's bytes: a row's score and selection read only its own query, position and its sequence's block keys /
 * table / count (QRD's construction), and every other op of the step is batch-invariant (the exact form's 78 gates: a row's bytes do
 * not depend on its co-batched rows or its place among them). Only which rank scores which sequence moves.
 *
 * The assignment: work of an entry = rows x (context + rows) (the score and the selection walk the sequence's whole history a row);
 * entries by work descending (ties: the scheduler's order), each into the rank slice with the least work that still has room for its
 * rows (slice r holds min(q, T - r q) rows), else the slice with the most room left (it then straddles into the next slice: the bytes
 * stay today's, only the balance is approximate). Slices are laid out in rank order, entries inside a slice in the scheduler's order.
 * Deterministic from host values; the same on every rank (one scheduler). Header only: the scheduler and its tests share it. */
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace rad {

/* the start word: RADIANCE_SCHED_QRDB=<ranks> (2..16; 4 on the tp4 node); 0 / unset = today's order. Read once. */
inline int qrdb_ranks() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_SCHED_QRDB");
        const int r = e && *e ? std::atoi(e) : 0;
        return (r >= 2 && r <= 16) ? r : 0;
    }();
    return v;
}

/* the QRD slice height of a T-row step (rad_qsa.h qrd_takes' q) */
inline int64_t qrdb_q(int64_t T) { return ((T + 15) / 16) * 4; }

/* perm[i] = the original index of the i-th entry of the new order. Returns false (perm = identity) when there is nothing to do:
 * fewer entries than ranks, a step QRD would not split (every rank a row: ranks * q must cover T and 3 q < T at 4 ranks). work_out,
 * when given, receives each slice's modelled work under today's order [0, ranks) and under the new one [ranks, 2 ranks). */
inline bool qrdb_order(int n, const int32_t* rows, const int64_t* ctx, int ranks, std::vector<int32_t>* perm,
                       std::vector<int64_t>* work_out = nullptr) {
    perm->resize((size_t)(n > 0 ? n : 0));
    for (int i = 0; i < n; ++i) (*perm)[(size_t)i] = i;
    if (n < ranks || ranks < 2) return false;
    int64_t T = 0;
    for (int i = 0; i < n; ++i) T += rows[i];
    const int64_t q = qrdb_q(T);
    if (q * (ranks - 1) >= T || q * ranks < T) return false;
    std::vector<int64_t> w((size_t)n);
    for (int i = 0; i < n; ++i) w[(size_t)i] = (int64_t)rows[i] * (ctx[i] + rows[i]);
    /* today's modelled slice work: rows split at multiples of q, each row its entry's per-row work */
    auto slice_work = [&](const std::vector<int32_t>& order, std::vector<int64_t>& out) {
        out.assign((size_t)ranks, 0);
        int64_t row = 0;
        for (int32_t e : order)
            for (int32_t j = 0; j < rows[e]; ++j, ++row) out[(size_t)std::min<int64_t>(row / q, ranks - 1)] += ctx[e] + rows[e];
    };
    std::vector<int32_t> by((size_t)n);
    for (int i = 0; i < n; ++i) by[(size_t)i] = i;
    std::stable_sort(by.begin(), by.end(), [&](int32_t a, int32_t b) { return w[(size_t)a] > w[(size_t)b]; });
    std::vector<int64_t> room((size_t)ranks), load((size_t)ranks, 0);
    for (int r = 0; r < ranks; ++r) room[(size_t)r] = std::max<int64_t>(0, std::min<int64_t>(q, T - (int64_t)r * q));
    std::vector<int32_t> bin((size_t)n, 0);
    for (int32_t e : by) {
        int best = -1;
        for (int r = 0; r < ranks; ++r)
            if (room[(size_t)r] >= rows[e] && (best < 0 || load[(size_t)r] < load[(size_t)best])) best = r;
        if (best < 0)
            for (int r = 0; r < ranks; ++r)
                if (best < 0 || room[(size_t)r] > room[(size_t)best]) best = r;
        bin[(size_t)e] = best;
        room[(size_t)best] -= rows[e];
        load[(size_t)best] += w[(size_t)e];
    }
    int k = 0;
    for (int r = 0; r < ranks; ++r)
        for (int i = 0; i < n; ++i)
            if (bin[(size_t)i] == r) (*perm)[(size_t)k++] = i;
    if (work_out) {
        std::vector<int32_t> id((size_t)n);
        for (int i = 0; i < n; ++i) id[(size_t)i] = i;
        std::vector<int64_t> a, b;
        slice_work(id, a);
        slice_work(*perm, b);
        work_out->assign(a.begin(), a.end());
        work_out->insert(work_out->end(), b.begin(), b.end());
    }
    for (int i = 0; i < n; ++i) if ((*perm)[(size_t)i] != i) return true;
    return false;
}

}  /* namespace rad */
