/* r4d_attn_walk_union.h -- lever P-2's load list built on the card (digest 17.12. item 12; exllamav3 aa9c430e).
 *
 * The q-tiled union walk (r4d_attn_walk.h) takes, for a group of R consecutive rows, the ascending UNION of the pages
 * their QSA selection names (`ulist`: page ids at [uoff[g], uoff[g + 1))), and every entry's place in that union
 * (`upos` [rows][max_blocks]). Today those two planes are built on the HOST (r4d_attn_walk_sched.h), so the walk's
 * measured time leaves the list's own price out, and the engine form could only run with a host copy of the selection.
 * A group of R rows needs the same thing the card already does for a pair of requests in the MLA matrix (r4d_mla.hip,
 * UNION): the distinct pages of R rows, ascending, and where each entry sits. This header builds them on the card.
 *
 * The list is a SORT: the group's entries are packed into one key buffer of K places in LDS, sorted ascending, deduped
 * in place, and every entry's place is read back out of the sorted buffer. The workspace is K ints of LDS (32 KiB at
 * the largest capacity) -- fixed by the geometry of a group, never by the context: there is no table, bitmap or hash
 * over the cache's pages, which is the context-sized prepare the source commit removes (its per-group budget is
 * L = G * (k_sel + 1), i.e. the selection's own entries). The output planes, offsets and places are the caller's walk
 * buffers, so the list costs no allocation at all when its K serves the group.
 *
 * The steps are the union walk's contract, arithmetic for arithmetic:
 *   - a row's entries are its table's first ceil(used[row] / block_size) page ids, the row's own order (the host
 *     build's r4d_walk_group_list reads the same entries); a row past the batch contributes nothing;
 *   - the list is ascending and distinct (the host build's std::sort + std::unique on signed ids: a negative entry,
 *     which no served step has, sorts first in both);
 *   - upos[row * max_blocks + b] is the entry's lower-bound place in the group's list, written for the row's valid
 *     entries only (past them the walk reads nothing, as the host build leaves them);
 *   - uoff[g] / uoff[g + 1] bracket the group's list, in a plane contiguous over the groups (the walk's `ulist[u0 + p]`).
 * The sort, the dedup (one thread scans the sorted buffer) and the binary search are free of atomics and of any
 * order-dependent write, so a run repeats itself and a group's list depends only on its own rows -- group g reads rows
 * [g R, g R + R) and nothing else, which is the batch invariance the walk's rule B asks of a list.
 *
 * One source, two instantiations: each step below is written for a workgroup of T threads (loops strided by T, a
 * barrier between steps, every concurrent write to a place of its own), so T == 1 runs the very same source serially --
 * r4d_walk_union_serial, which tests/r4d_attn_walk_union_test.cpp holds to the host build over the same table. The
 * kernel instantiates it at kThreads; a comparator pair (i, i ^ j) of the bitonic sort is touched by one thread, which
 * is what makes the serial form equal to the workgroup's.
 *
 * Capacity: a group's entries must fit K (a power of two, at most kMaxKeys). r4d_walk_union_k picks it from the rows'
 * used counts; a group whose entries do not fit is marked in cnt[g] (negative) and contributes an empty list, and the
 * caller refuses rather than serving lists it could not build.
 */
#pragma once

#include <stddef.h>

#ifdef R4D_EMU_HOST
/* tests/r4d_emu: __device__ and __host__ are empty there, __syncthreads is the emulator's block barrier */
#define R4D_WU_DEV
#define R4D_WU_SYNC() __syncthreads()
#define R4D_WU_CARD   1
#elif defined(__HIPCC__) || defined(__HIP__)
#define R4D_WU_DEV    __device__
#define R4D_WU_SYNC() __syncthreads()
#define R4D_WU_UNROLL _Pragma("unroll")
#define R4D_WU_CARD   1
#else
/* the host test: the same source with the workgroup of one thread, so no barrier is ever needed */
#define R4D_WU_DEV
#define R4D_WU_SYNC() ((void)0)
#endif
/* a fixed-size loop's unroll hint on the card; the host form leaves a small loop to the compiler, and g++ would only warn
 * about the pragma */
#ifndef R4D_WU_UNROLL
#define R4D_WU_UNROLL
#endif

namespace r4dwu {

/* The sort's largest capacity in keys (32 KiB of LDS); the smallest is 1024 (4 KiB). */
constexpr int kMaxKeys = 8192;
constexpr int kMinKeys = 1024;
/* A workgroup a group: eight waves, as the walk's own workgroup count. */
constexpr int kThreads = 256;
/* The padding key: above every page id a table can name (a page id is an int of the cache's pages). */
constexpr int kPad = 0x7fffffff;

/* The smallest power of two >= n (n >= 1): a bitonic sort's length. */
R4D_WU_DEV int pow2_up(int n) {
    int m = 1;
    while (m < n) m <<= 1;
    return m;
}

/* The bitonic sort of a[0 .. n) in LDS, n a power of two, ascending. Thread `tid` of T takes the comparator pairs
 * whose lower index it owns (i, i ^ j), so the pair set of a stage is disjoint and a serial run touches each pair
 * once, in the same order. The loop variables are runtime (not unrolled stages) so one body serves every K. */
R4D_WU_DEV void sort_keys(int* a, int n, int tid, int T) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n; i += T) {
                const int ixj = i ^ j;
                if (ixj <= i) continue;
                const int x = a[i], y = a[ixj];
                if ((i & k) == 0 ? (x > y) : (x < y)) { a[i] = y; a[ixj] = x; }
            }
            R4D_WU_SYNC();
        }
    }
}

/* In place: the distinct values of the sorted a[0 .. n) move to its front (thread 0 scans, so the order is the sorted
 * one and no write can race a read); returns the distinct count, which only thread 0's call holds. n excludes the
 * padding, which sorts last. */
R4D_WU_DEV int dedup_keys(int* a, int n, int tid) {
    if (tid != 0) return 0;
    int w = 0;
    for (int i = 0; i < n; ++i)
        if (i == 0 || a[i] != a[i - 1]) a[w++] = a[i];
    return w;
}

/* `v`'s place in the ascending distinct a[0 .. u) -- the host build's lower_bound. Every entry's page is one of the
 * list's values, so the search lands on its equality. */
R4D_WU_DEV int place_of(const int* a, int u, int v) {
    int lo = 0, hi = u - 1, ans = 0;
    while (lo <= hi) {
        const int mid = (lo + hi) >> 1;
        if (a[mid] < v) lo = mid + 1; else { ans = mid; hi = mid - 1; }
    }
    return ans;
}

/* One group of R rows (rows grp R .. grp R + R - 1):
 *   `keys`  LDS, K ints, the step's only workspace
 *   `stg`   the caller's staging, K places a group (grp K .. grp K + u): the group's list before the offsets are known
 *   `cnt`   cnt[grp] = the list's length, or a negative value for a group whose entries do not fit K
 *   `upos`  the walk's places, [rows][W]
 * A row's entry count is ceil(used / bs); the list is the union of the group's entries. Barriers separate the fill, the
 * sort, the dedup, the staging write and the place pass, so every thread's writes land before any thread reads them. */
template <int R, int K, int T>
R4D_WU_DEV void group_body(const int* table, int W, const int* used, int num_rows, int bs, int grp,
                           int* keys, int* stg, int* cnt, int* upos, int tid) {
    const int r0 = grp * R;
    int pre[R + 1];
    pre[0] = 0;
    R4D_WU_UNROLL
    for (int r = 0; r < R; ++r) {
        const int q = r0 + r;
        pre[r + 1] = pre[r] + (q < num_rows ? (used[q] + bs - 1) / bs : 0);
    }
    const int N = pre[R];
    if (N > K) {                                   /* the group is longer than this form's LDS: marked, not written */
        if (tid == 0) cnt[grp] = -1;
        return;
    }
    R4D_WU_UNROLL
    for (int r = 0; r < R; ++r) {
        const int q = r0 + r;
        if (q >= num_rows) continue;
        const int* row = table + (size_t)q * W;
        for (int b = tid; b < pre[r + 1] - pre[r]; b += T) keys[pre[r] + b] = row[b];
    }
    const int full = pow2_up(N > 0 ? N : 1);
    for (int i = N + tid; i < full; i += T) keys[i] = kPad;
    R4D_WU_SYNC();
    sort_keys(keys, full, tid, T);
    const int d = dedup_keys(keys, N, tid);
    if (tid == 0) cnt[grp] = d;
    R4D_WU_SYNC();
    const int u = cnt[grp];                        /* thread 0's dedup count, through the barrier (uniform read) */
    for (int i = tid; i < u; i += T) stg[(size_t)grp * K + i] = keys[i];
    R4D_WU_UNROLL
    for (int r = 0; r < R; ++r) {
        const int q = r0 + r;
        if (q >= num_rows) continue;
        const int* row = table + (size_t)q * W;
        for (int b = tid; b < pre[r + 1] - pre[r]; b += T) upos[(size_t)q * W + b] = place_of(keys, u, row[b]);
    }
}

/* uoff[g] = the sum of the groups' list lengths before g (uoff[G] = the total). One workgroup, T groups a chunk: the
 * chunk's inclusive scan pings between two T-int LDS rows, the chunk's total is carried. A group marked negative (its
 * list was not built) contributes nothing, so the offsets stay ordered and the caller sees the marker. */
template <int T>
R4D_WU_DEV void offsets_body(const int* cnt, int* uoff, int G, int* lds, int tid) {
    int* scan = lds;
    int* ping = lds + T;
    int carry = 0;
    for (int base = 0; base < G; base += T) {
        const int i = base + tid;
        const int own = (i < G && cnt[i] > 0) ? cnt[i] : 0;
        scan[tid] = own;
        R4D_WU_SYNC();
        for (int d = 1; d < T; d <<= 1) {
            const int v = scan[tid];
            const int w = tid >= d ? scan[tid - d] : 0;
            ping[tid] = v + w;
            R4D_WU_SYNC();
            int* t2 = scan; scan = ping; ping = t2;
            R4D_WU_SYNC();
        }
        const int incl = scan[tid];
        const int total = scan[T - 1];
        if (i < G) uoff[i] = carry + incl - own;
        carry += total;
        R4D_WU_SYNC();                             /* the chunk's carry is uniform before the next chunk reuses scan */
    }
    if (tid == 0) uoff[G] = carry;
}

/* The group's staged list into the contiguous plane the walk reads (`ulist[uoff[grp] + p]`). K is the staging stride
 * the group pass wrote with. */
R4D_WU_DEV void copy_body(const int* stg, const int* cnt, const int* uoff, int* ulist, int K, int grp, int tid, int T) {
    const int n = cnt[grp] > 0 ? cnt[grp] : 0;
    const int o = uoff[grp];
    const int* src = stg + (size_t)grp * K;
    for (int i = tid; i < n; i += T) ulist[o + i] = src[i];
}

}   /* namespace r4dwu */

#ifdef R4D_WU_CARD
/* ---- the kernels (the card's and the emulator's build) ------------------------------------------------------------ */

template <int R, int K, int T>
__global__ __launch_bounds__(T) void union_kernel(const int* table, int W, const int* used, int num_rows, int bs,
                                                  int* stg, int* cnt, int* upos) {
    __shared__ int keys[K];
    r4dwu::group_body<R, K, T>(table, W, used, num_rows, bs, blockIdx.x, keys, stg, cnt, upos, threadIdx.x);
}

template <int T>
__global__ __launch_bounds__(T) void offsets_kernel(const int* cnt, int* uoff, int G) {
    __shared__ int lds[2 * T];
    r4dwu::offsets_body<T>(cnt, uoff, G, lds, threadIdx.x);
}

template <int T>
__global__ __launch_bounds__(T) void copy_kernel(const int* stg, const int* cnt, const int* uoff, int* ulist, int K) {
    r4dwu::copy_body(stg, cnt, uoff, ulist, K, blockIdx.x, threadIdx.x, T);
}

/* The bench entry (r4d_selftest --perfatwalk): build the walk's three planes for groups of R consecutive rows on the
 * card, from the same RadArgs the walk bench takes. `stg` is scratch of groups * K ints (K the capacity the caller
 * chose with r4d_walk_union_k), `cnt` groups ints. `ulist` must hold the total list, `uoff` groups + 1 ints, `upos`
 * num_seqs * max_blocks ints. Returns RAD_OK, a refusal (a geometry it does not serve, an R or K it was not built for)
 * or -100 - hipError_t; a group marked negative in cnt was longer than K. */
extern "C" int r4d_attn_walk_union_build(const RadArgs* a, RadStream stream, int R, int K,
                                         int* ulist, int* uoff, int* upos, int* stg, int* cnt) {
    if (!a || !ulist || !uoff || !upos || !stg || !cnt) return R4D_NO(RAD_E_INVAL);
    R4DArgs r;
    const int rc = fill_paged_row(a, &r, 256, 2LL * 256);
    if (rc != RAD_OK) return rc;
    if (!r.block_table || !r.seqused_k || r.block_size <= 0 || r.max_blocks <= 0 || r.num_seqs <= 0)
        return R4D_NO(RAD_E_SHAPE);
    const int groups = (r.num_seqs + R - 1) / R;
    int emit_rc = RAD_OK;
#define WU_CHK() do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; } while (0)
#define WU_SORT(RR, KK) emit_rc = R4D_EMIT(stream, (union_kernel<RR, KK, r4dwu::kThreads>), dim3(groups, 1, 1), \
                                           dim3(r4dwu::kThreads), 0, (const int*)r.block_table, r.max_blocks, \
                                           (const int*)r.seqused_k, r.num_seqs, r.block_size, stg, cnt, upos)
    if      (R == 4  && K == 1024) WU_SORT(4, 1024);
    else if (R == 4  && K == 2048) WU_SORT(4, 2048);
    else if (R == 4  && K == 4096) WU_SORT(4, 4096);
    else if (R == 4  && K == 8192) WU_SORT(4, 8192);
    else if (R == 8  && K == 1024) WU_SORT(8, 1024);
    else if (R == 8  && K == 2048) WU_SORT(8, 2048);
    else if (R == 8  && K == 4096) WU_SORT(8, 4096);
    else if (R == 8  && K == 8192) WU_SORT(8, 8192);
    else if (R == 16 && K == 1024) WU_SORT(16, 1024);
    else if (R == 16 && K == 2048) WU_SORT(16, 2048);
    else if (R == 16 && K == 4096) WU_SORT(16, 4096);
    else if (R == 16 && K == 8192) WU_SORT(16, 8192);
    else return R4D_NO(RAD_E_UNSUPPORTED);
#undef WU_SORT
    if (emit_rc != RAD_OK) return -5;
    WU_CHK();
    emit_rc = R4D_EMIT(stream, (offsets_kernel<r4dwu::kThreads>), dim3(1, 1, 1), dim3(r4dwu::kThreads), 0,
                       (const int*)cnt, uoff, groups);
    if (emit_rc != RAD_OK) return -5;
    WU_CHK();
    emit_rc = R4D_EMIT(stream, (copy_kernel<r4dwu::kThreads>), dim3(groups, 1, 1), dim3(r4dwu::kThreads), 0,
                       (const int*)stg, (const int*)cnt, (const int*)uoff, ulist, K);
    if (emit_rc != RAD_OK) return -5;
    WU_CHK();
#undef WU_CHK
    return RAD_OK;
}
#endif  /* R4D_WU_CARD */

#ifndef R4D_WU_CARD
/* The capacity a launch needs: the smallest supported capacity (kMinKeys 1024 up to kMaxKeys 8192, powers of two) >= the
 * largest group's entry count (rows R a group), or 0 when that is past kMaxKeys (the caller refuses, naming it). `used`
 * is the batch's per-row key counts (the arg plane). */
inline int r4d_walk_union_k(const int* used, int num_rows, int R, int bs) {
    int worst = 0;
    for (int g = 0; g * R < num_rows; ++g) {
        int n = 0;
        for (int r = g * R; r < g * R + R && r < num_rows; ++r) n += (used[r] + bs - 1) / bs;
        if (n > worst) worst = n;
    }
    int k = r4dwu::kMinKeys;
    while (k < worst) k <<= 1;
    return k > r4dwu::kMaxKeys ? 0 : k;
}

/* The serial instantiation (T == 1) of the three steps, in the launch's order -- group pass, offsets, copy -- for the
 * host test and for a host-side caller that wants the list without a card. `keys` is the caller's K-int workspace (the
 * kernel keeps it in LDS), `stg` groups * K ints, `cnt` groups ints. */
template <int R, int K>
inline void r4d_walk_union_serial(const int* table, int W, const int* used, int num_rows, int bs, int* ulist, int* uoff,
                                  int* upos, int* stg, int* cnt, int* keys) {
    const int groups = (num_rows + R - 1) / R;
    for (int g = 0; g < groups; ++g)
        r4dwu::group_body<R, K, 1>(table, W, used, num_rows, bs, g, keys, stg, cnt, upos, 0);
    r4dwu::offsets_body<1>(cnt, uoff, groups, keys, 0);
    for (int g = 0; g < groups; ++g) r4dwu::copy_body(stg, cnt, uoff, ulist, K, g, 0, 1);
}
#endif  /* !R4D_WU_CARD */
