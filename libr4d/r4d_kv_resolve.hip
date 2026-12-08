// kv_resolve: turn a streamed KV group's selected block ids into the ring slots that hold them,
// copy a block in from the pinned host mirror when it is absent, and rewrite the selection in place
// (docs/OPS.md "kv_resolve", docs/KV-STREAMING.md §3.4). `sel` is the only place the sparse path
// names KV storage, so after this op the attention reads ring slots unchanged.
//
// libref/ref_kvstream.cpp is the contract and its seven steps are kept, so both place the same
// blocks in the same slots. Here:
//
//   1. the epoch is bumped;
//   2. one lookup per entry below nsel[q]. A hit stamps its slot with the epoch; the thread whose
//      exchange stamps it first bumps its heat counter and counts it into the union. A miss claims
//      its map entry once (atomicCAS -1 -> -2) and appends the block to the claim list, so the CAS
//      count is the distinct-claim count. The value read is kept for step 7 (the entry cache);
//   3. the claim list is sorted ascending (bitonic, in LDS), so atomic claim order never reaches
//      the placement;
//   4. one victim per miss from the hand: the block's own slot when free, else a free slot, else
//      CLOCK over the heat counter. Phase 3b counts the free slots once in parallel, so a full ring
//      goes straight to CLOCK;
//   5. both maps are re-pointed as each victim is taken;
//   6. each placed block is copied, one warp a miss, so every miss's host read is in flight at once;
//   7. every valid entry is rewritten as its slot.
//
// Overflow: unplaced claims revert to -1, ctl[3] latches, and their entries are rewritten as slot 0
// (the id would be an address past the ring, which attn_paged dereferences unchecked). The row is
// stateful, so it is not in r4d_rows.cpp's concurrent list; it is recordable, since the maps, ring
// and mirror never move.
//
// Cost. A decode step issues this once per QSA layer, so a launch's cost is its misses (tens a
// launch at 16K-160K of history), and nothing it does is sized by `blocks`: the claim list comes
// out of the lookup pass, the union is counted on first stamps, and the copies run in parallel.
// What remains is the host read, PCIe transactions on mirror pages the card has not touched. The
// sweep visits about one slot a miss, since each launch halves the counters it passes.
//
// The claim list. A call claims at most `M * sel_pitch` blocks (in fact at most `lookups`), so the
// list is `next_pow2(min(M * sel_pitch, LDS room))` ids of dynamic LDS (kv_claim_cap): 4096 for
// four sequences at `sel_pitch` 513. Only the first `slots` claims can be placed. A launch wider
// than the list (28 rows or more at pitch 513) gathers its claims from the selection into the row's
// scratch, padded to a power of two, and sorts them there: still `lookups` entries, never `blocks`.
// Only a call claiming more blocks than the ring holds, which has overflowed, walks the map to put
// the smallest `slots` claims in order. ctl[12] records the largest claim count.
//
// The entry cache. Steps 2 and 7 both read `res[b]` for every entry, scattered over the map. A
// hit's slot cannot move during the call, because the sweep never takes a slot stamped with this
// call's epoch, so step 2 keeps what it read (one int an entry, dynamic LDS after the claim list,
// when it fits) and step 7 reads the map again only for entries that were absent. Same entry index,
// same thread, so no barrier between them.
//
// Scratch: `next_pow2(slots)` block ids, then `slots` slots. State faults: libref refuses them
// before writing; a kernel cannot return a status, so here an out-of-range hand starts at 0, a map
// value outside its domain addresses nothing, an out-of-range id stays in `sel` and nsel is clamped
// to `sel_pitch`. A legal call is bit-identical to the reference.
//
// The shim takes the row count, row pitch and ring depth from the operands (`sel`, `slot_block`),
// with the ranged `M`, `sel_pitch` and `slots` as ceilings (arch/common/rad_arch.h, "step-sized
// operands"), and addresses the byte planes by row pitch, so one kernel serves every cache layout.
// It returns a RAD status rather than throwing, for the reason given in r4d_gemm_fp8a8.hip.

#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_launch.h"

#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace {

constexpr int kThreads = 1024;
/* fn4 kvs_vic (qwen/KV-STREAM-EXACT.md): the free list is built when more slots than this are occupied (below it the
 * serial scan skips little). The switch (rad_fn4_switch("kvs_vic"), RADIANCE_FN4_KVS_VIC at start; 0 = today's serial
 * victim search) is the launch's `vic`. */
constexpr int kVicListMin = 256;

/* A 16-byte vector as a builtin type: `uint4` copies through a memcpy call, which keeps a load and
 * its store adjacent, and the miss copy needs its four loads issued first (step 6). */
typedef unsigned int kv_v16 __attribute__((ext_vector_type(4)));

/* The next power of two at or above `n`, clamped to what an i32 can index: the sort pads to one and
 * the row's scratch is sized from the same expression. */
static long long kv_pow2ceil(long long n) {
    long long p = 1;
    while (p < n && p <= (1LL << 30)) p <<= 1;
    return p;
}

/* The claim list's capacity in ids, from the launch's operands and the device's LDS room (header,
 * "The claim list"); 0 when a workgroup has no room, which the shim refuses. `*room_out` is the
 * dynamic LDS room in ints, for the entry cache. */
static int kv_claim_cap(long long M, long long pitch, int* room_out) {
    /* Static LDS: the two reduction arrays and the scalars. Everything else is dynamic. */
    const size_t stat = (size_t)kThreads * 2 * sizeof(int) + 64;
    static const int room = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return 0;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return 0;
        if (pr.sharedMemPerBlock <= stat) return 0;
        size_t r = (pr.sharedMemPerBlock - stat) / sizeof(int);
        size_t p = 1;
        while (p * 2 <= r) p *= 2;      /* a power of two: the sort pads to one, and must not pad
                                         * past the buffer */
        return (int)p;
    }();
    *room_out = room;
    if (room < 1) return 0;
    /* The largest power of two the room holds: the sort pads the list to one. */
    int top = 1;
    while (top <= room / 2) top *= 2;
    const long long bound = M * pitch;   /* the call's claim ceiling */
    int p = 1;
    while ((long long)p < bound && p < top) p <<= 1;
    return p;
}

/* The heat counter's two writes, as libref's heat_up/heat_down: a use bumps by one and saturates
 * at 3, a sweep pass halves, and a negative value (never written by a legal call) reads as cold. */
__device__ __forceinline__ int kv_heat_up(int h) { return h < 0 ? 1 : (h < 3 ? h + 1 : 3); }
__device__ __forceinline__ int kv_heat_down(int h) { return h > 0 ? (h >> 1) : 0; }

/* Sort `n` distinct claim ids ascending, padded to a power of two with INT32_MAX. The caller's
 * buffer: LDS for the claim list, the row's scratch for a launch wider than it. */
__device__ __forceinline__ void kv_sort_claims(int* list, int n, int tid) {
    int n2 = 1;
    while (n2 < n) n2 <<= 1;
    for (int i = n + tid; i < n2; i += kThreads) list[i] = INT32_MAX;
    __syncthreads();
    for (int k = 2; k <= n2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n2; i += kThreads) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int a = list[i], b = list[ixj];
                    /* Ascending overall: a pair whose lower index sits in the first half of a
                     * k-block sorts up, the other half sorts down (bitonic). */
                    const bool up = (i & k) == 0;
                    if (up ? a > b : a < b) { list[i] = b; list[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
}


/* fn4 kvs_vic: an order-keeping compaction of the ring in the hand's rotated order -- slot q = (h0 + r) mod slots for
 * r = 0 .. slots-1 -- of the slots `pred` accepts, into out[0 .. cap); returns how many it accepts (all of them, also
 * past cap), the same in every thread. Thread t owns the rotated positions [t * ch, (t + 1) * ch), so the list keeps the
 * sweep's order. `pred` must read state nothing writes during the call. s_cnt / s_off: kThreads ints each. */
template <class P>
__device__ __forceinline__ int kv_compact_rot(int h0, int slots, int* out, int cap, int tid, int* s_cnt, int* s_off,
                                              P pred) {
    const int ch = (slots + kThreads - 1) / kThreads;
    const long long lo0 = (long long)tid * ch;
    const int lo = lo0 < slots ? (int)lo0 : slots;
    const int hi = lo + ch < slots ? lo + ch : slots;
    int c = 0;
    for (int r = lo; r < hi; ++r) {
        int q = h0 + r;
        if (q >= slots) q -= slots;
        if (pred(q)) ++c;
    }
    s_cnt[tid] = c;
    s_off[tid] = c;
    __syncthreads();
    for (int step = 1; step < kThreads; step <<= 1) {
        const int v = tid >= step ? s_off[tid - step] : 0;
        __syncthreads();
        s_off[tid] += v;
        __syncthreads();
    }
    int pos = s_off[tid] - c;
    const int total = s_off[kThreads - 1];
    if (pos < cap) {
        for (int r = lo; r < hi && pos < cap; ++r) {
            int q = h0 + r;
            if (q >= slots) q -= slots;
            if (pred(q)) out[pos++] = q;
        }
    }
    __syncthreads();
    return total;
}

/* fn4 kvs_fix (Qwen loop round 54, QUEUE Q105, lever KVX): kv_compact_rot's list with an early stop and coalesced reads. The
 * rotated positions r = 0 .. slots-1 (slot q = (h0 + r) mod slots) go in windows of kThreads * kWinU, position
 * r = base + u * kThreads + tid of window `base`, so a wave reads 32 adjacent slots a load and the window's order is
 * (u, wave, lane) = r ascending; a window's accepted slots get their list positions from the waves' ballots and one prefix
 * over the window's kWinU * 32 wave counts. The first `cap` accepted slots in rotated order go to out[0 .. cap) -- the same
 * list as kv_compact_rot's -- and the walk stops after the window in which the running count reaches cap. Returns the count
 * over the windows walked, the same in every thread: the full pass's count when that is below cap, and >= cap exactly when
 * the full pass's is. Its callers read the return only as min(n, cap) and n >= cap (4b's rotations), so their outcome is
 * kv_compact_rot's while the pass stops near the hand: a CLOCK rotation that needs a few victims no longer reads the whole
 * ring twice. s_cnt / s_off: kThreads ints each (kWinU * 32 + 1 used). */
constexpr int kWinU = 4;
template <class P>
__device__ __forceinline__ int kv_compact_win(int h0, int slots, int* out, int cap, int tid, int* s_cnt, int* s_off,
                                              P pred) {
    constexpr int NW = kThreads / 32;
    const int lane = tid & 31, wv = tid >> 5;
    int total = 0;
    for (int base = 0; base < slots; base += kThreads * kWinU) {
        bool hit[kWinU];
        int qq[kWinU];
#pragma unroll
        for (int u = 0; u < kWinU; ++u) {
            const int r = base + u * kThreads + tid;
            int q = h0 + r;
            if (q >= slots) q -= slots;
            qq[u] = q;
            hit[u] = r < slots && pred(q);
        }
        unsigned bal[kWinU];
#pragma unroll
        for (int u = 0; u < kWinU; ++u) {
            bal[u] = (unsigned)__builtin_amdgcn_ballot_w32(hit[u]);
            if (lane == 0) s_cnt[u * NW + wv] = __builtin_popcount(bal[u]);
        }
        __syncthreads();
        if (tid < kWinU * NW) {
            int s = 0;
            for (int i = 0; i < tid; ++i) s += s_cnt[i];
            s_off[tid] = s;
            if (tid == kWinU * NW - 1) s_off[kWinU * NW] = s + s_cnt[tid];
        }
        __syncthreads();
        const int wt = s_off[kWinU * NW];
        if (total < cap) {
#pragma unroll
            for (int u = 0; u < kWinU; ++u)
                if (hit[u]) {
                    const int pos = total + s_off[u * NW + wv] + __builtin_popcount(bal[u] & ((1u << lane) - 1u));
                    if (pos < cap) out[pos] = qq[u];
                }
        }
        total += wt;
        __syncthreads();   /* the next window rewrites s_cnt / s_off */
        if (total >= cap) break;
    }
    return total;
}

/* lever CRF (fn4 kvs_fix 2, Qwen loop round 67; kvr2: 4b's rotations + re-point 52.6 us of a 208.9-us call at M 64 / 2 % misses,
 * the call's largest phase after lever KVM's lookups): ONE 4b CLOCK rotation as one walk -- kv_compact_win's victim list and the
 * rotation's heat halving in the same visit of each slot, instead of the list's walk and then a second sweep over its reach.
 * A slot at rotated position r is LIVE when not stamped this call; a live slot is TAKEN (pred) when it holds no block of the id
 * space or its heat is 0, else it is WARM -- exactly the slots the sweep halves (`old` in [0, blocks), heat > 0, not stamped).
 * The sweep's reach is every position before the rotation's last victim (lim, the cap-th taken slot's r) or the whole ring when
 * fewer than `cap` are taken: so every warm slot of a window walked BEFORE the window that reaches cap is halved, and in that
 * window the warm slots with r < lim. Each slot is visited once a rotation and nothing else writes a heat during it, so the
 * halved value is the sweep's (kv_heat_down of the heat it would re-read); the taken list, its order, the return value and the
 * walk's stop are kv_compact_win's. U windows of kThreads slots a walk step (U = kCrfU: more loads in flight, fewer barriers;
 * the over-read past the cap is reads only), the window's (u, wave) counts summed by ONE wave's scan (a lane U consecutive
 * counts, a 5-step shuffle scan) instead of thread t summing the t counts before it. s_lim: one shared int (the last victim's
 * r, written by the one thread that holds it). Callers stamp the victims after it returns, as with kv_compact_win. */
constexpr int kCrfU = 8;
template <int U>
__device__ __forceinline__ int kv_rot_fused(int h0, int slots, int* out, int cap, int tid, int* s_cnt, int* s_off, int* s_lim,
                                            const int32_t* __restrict__ slot_block, int32_t* __restrict__ slot_state,
                                            int sst_ld, int epoch, int blocks) {
    constexpr int NW = kThreads / 32;
    constexpr int NC = U * NW;   /* counts a window, index u * NW + wave = r ascending */
    constexpr int PL = NC / 32;  /* counts a lane of the scanning wave */
    static_assert(kThreads % 32 == 0 && NC % 32 == 0 && NC + 1 <= kThreads, "kv_rot_fused: the window's counts fit s_cnt / s_off");
    const int lane = tid & 31, wv = tid >> 5;
    int total = 0;
    for (int base = 0; base < slots; base += kThreads * U) {
        bool take[U], warm[U];
        int qq[U], hh[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int r = base + u * kThreads + tid;
            int q = h0 + r;
            if (q >= slots) q -= slots;
            qq[u] = q;
            take[u] = false;
            warm[u] = false;
            hh[u] = 0;
            if (r < slots) {
                const int sq = slot_state[(size_t)q * sst_ld];
                const int old = slot_block[q];
                const int hq = slot_state[(size_t)q * sst_ld + 1];
                const bool live = sq != epoch;
                const bool hot = old >= 0 && old < blocks && hq > 0;
                take[u] = live && !hot;
                warm[u] = live && hot;
                hh[u] = hq;
            }
        }
        unsigned bal[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            bal[u] = (unsigned)__builtin_amdgcn_ballot_w32(take[u]);
            if (lane == 0) s_cnt[u * NW + wv] = __builtin_popcount(bal[u]);
        }
        __syncthreads();
        if (tid < 32) {
            int v[PL];
            int s = 0;
#pragma unroll
            for (int j = 0; j < PL; ++j) { v[j] = s_cnt[lane * PL + j]; s += v[j]; }
            int x = s;   /* inclusive scan of the lanes' sums */
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int t = __shfl(x, lane >= d ? lane - d : lane, 32);
                if (lane >= d) x += t;
            }
            int e = x - s;
#pragma unroll
            for (int j = 0; j < PL; ++j) { s_off[lane * PL + j] = e; e += v[j]; }
            if (lane == 31) s_off[NC] = x;
        }
        __syncthreads();
        const int wt = s_off[NC];
        const bool last = total + wt >= cap;   /* the window that holds the cap-th taken slot (total < cap here) */
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (take[u]) {
                const int pos = total + s_off[u * NW + wv] + __builtin_popcount(bal[u] & ((1u << lane) - 1u));
                if (pos < cap) out[pos] = qq[u];
                if (pos == cap - 1) *s_lim = base + u * kThreads + tid;
            }
        if (last) __syncthreads();   /* uniform: every thread reads the same total and wt */
        const int lim = last ? *s_lim : slots;
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (warm[u] && base + u * kThreads + tid < lim)
                slot_state[(size_t)qq[u] * sst_ld + 1] = kv_heat_down(hh[u]);
        total += wt;
        __syncthreads();   /* the next window rewrites s_cnt / s_off; out[] and the halved heats seen by every thread */
        if (total >= cap) break;
    }
    return total;
}

/* fn4 kvs_flat (Qwen loop round 52, QUEUE Q101; rad_fn4_switch("kvs_flat"), RADIANCE_FN4_KVS_FLAT at start; 0 = today):
 * steps 2 and 7 over the flat entry space, kFlatU entries a thread in flight. The entry's block, or -1 when the entry is
 * past the launch, past its row's nsel, or names no block of the id space (the row loop's `continue`s). */
constexpr int kFlatU = 8;
__device__ __forceinline__ int kv_flat_block(const int32_t* __restrict__ sel, const int32_t* __restrict__ nsel,
                                             int e, int E, int pitch, int blocks) {
    if (e >= E) return -1;
    /* 32-bit: the shim takes this form only while M * pitch fits an int */
    const int q = (int)((unsigned)e / (unsigned)pitch), i = e - q * pitch;
    int n = nsel[q];
    if (n < 0) n = 0;
    if (n > pitch) n = pitch;
    if (i >= n) return -1;
    const int b = sel[e];
    return (unsigned)b < (unsigned)blocks ? b : -1;
}

/* Qwen loop round 53 (QUEUE Q105, bench only): Stamp = thread 0 writes wall_clock64 (100 MHz) at the phase ends into the
 * row scratch past the victim list (kv_st_base), and the call's counts after them; reachable only through r4d_kv_stamp_set
 * (r4d_selftest --perfkvres): the served instances (Stamp false) compile as before. A phase without a barrier at its end gets
 * one in the stamped instance only (KV_STB). Slots: 0 entry, 1 epoch, 2 lookups + hit count, 3 sort, 4 free count (3b),
 * 5 free list (4a), 6 serial step 4, 7 4b check pass, 8 4b rotations + batch re-point, 9 4b end, 10 revert, 11 copies,
 * 12 rewrite, 13 end; 16.. counts (claims, nmiss, placed, hits, free, kc, vser, lookups). */
#define KV_ST(k)  do { if constexpr (Stamp) { if (tid == 0) kst[(k)] = kv_now(); } } while (0)
#define KV_STB(k) do { if constexpr (Stamp) { __syncthreads(); if (tid == 0) kst[(k)] = kv_now(); } } while (0)
__device__ __forceinline__ unsigned long long kv_now() {
#ifdef R4D_EMU_HOST
    return 0ull;   /* the host SIMT emulator has no clock; the stamped instance is bench-only */
#else
    return (unsigned long long)wall_clock64();
#endif
}
__device__ __forceinline__ unsigned long long* kv_st_base(int32_t* miss_slot, int slots) {
    return (unsigned long long*)(((uintptr_t)(miss_slot + 2LL * slots) + 7u) & ~(uintptr_t)7u);
}

/* fn4 kvs_flat 2 (lever KVM, Qwen loop round 66, QUEUE Q137; RADIANCE_FN4_KVS_FLAT=2 at start sizes its scratch): step 2 -- the
 * lookups, stamps, heat bumps and claims -- in a launch of its own over the flat entry space on many workgroups
 * (kv_lookup_kernel), then the one-workgroup kernel from step 3 on (kv_resolve_kernel<true, .., .., true>) with step 7 over the
 * flat entry space. Why (agx48's stamps, kvr2): at 64 rows x 513 the ONE 1,024-thread workgroup spends 59.0 us of a 208.9-us
 * call in step 2 -- every entry a dependent selection -> map -> stamp / claim chain, 32 a thread -- and 21.5 us in step 7.
 * Every outcome is the one-workgroup kernel's: the map is the set (one CAS wins a block across the grid), a slot's first
 * stamper alone bumps its heat (atomicExch at device scope: one winner a slot a call, the only writer of that heat in step 2),
 * the claim list is sorted in step 3 so the order of claims never reaches the placement, the claim and hit counts are the
 * CAS winners and the first stampers, and the entry cache holds what each entry's lookup read (step 7 re-reads the map for
 * an entry absent then, as kvs_flat 1). The counts go through ctl[14] (claims) and ctl[15] (hits), which the one-workgroup
 * kernel reads and zeroes in step 1 (ctl ends as libref's). ctl[13] is the strict resolve's latch and nothing else; the
 * block a strict refusal names is written into the bell header past `fin` (kv_bell_refuse), never into ctl[14]. The claim list and the entry
 * cache sit in the row scratch past the stamp area: `E` ids of claims, then `E` entry values, E = M * pitch (kv_kvm_base;
 * the shim takes this form only when the scratch holds them and the launch has kKvmMinRows..kKvmMaxRows rows). */
constexpr int kKvmThreads = 256, kKvmU = 4, kKvmMinRows = 16, kKvmMaxRows = 128, kKvmCtlClaims = 14, kKvmCtlHits = 15;
/* lever KVW (kvs_flat 3): the rewrite launch from this many rows (below it the one-workgroup kernel's step 7 is ~4 us on gpu03 at 20 rows,
 * about the ordered gap a third dispatch adds in a played pass, so kvs_flat 3 runs kvs_flat 2's two launches there) */
constexpr int kKvwMinRows = 32;
__device__ __forceinline__ int32_t* kv_kvm_base(int32_t* miss_slot, int slots) {
    return (int32_t*)((char*)kv_st_base(miss_slot, slots) + 256);
}
/* lever KVE (kvs_flat 4, Qwen loop round 68; Erw = true): each entry whose lookup reads a slot (map value >= 0) is rewritten as that slot
 * here, in step 2 -- the value step 7 would write from the entry cache (a hit's slot cannot move during the call: the sweep never takes
 * a slot stamped with this call's epoch, and step 5 re-points only claimed blocks) -- so step 7 visits only the entries whose cache
 * holds no slot. Erw = false: the KVM instance as before (sel read-only). */
template <bool Erw = false>
__global__ __launch_bounds__(kKvmThreads) void kv_lookup_kernel(
    typename std::conditional<Erw, int32_t*, const int32_t*>::type __restrict__ sel, const int32_t* __restrict__ nsel,
    int32_t* __restrict__ res,
    int32_t* __restrict__ slot_state, int32_t* __restrict__ ctl, int32_t* __restrict__ miss_slot,
    int M, int blocks, int slots, int pitch, int sst_ld, int cap) {
    __shared__ int s_sum;
    const int tid = (int)threadIdx.x;
    if (tid == 0) s_sum = 0;
    __syncthreads();
    /* step 1's epoch, as the one-workgroup kernel computes it (it writes ctl[0] at its end) */
    const int epoch = ctl[0] + 1;
    const int E = M * pitch;
    int32_t* const glist = kv_kvm_base(miss_slot, slots);
    int32_t* const gent = glist + E;
    int hits = 0;
    for (int base = (int)blockIdx.x * (kKvmThreads * kKvmU) + tid; base < E;
         base += (int)gridDim.x * (kKvmThreads * kKvmU)) {
        int bb[kKvmU], ss[kKvmU], ox[kKvmU], oc[kKvmU];
#pragma unroll
        for (int u = 0; u < kKvmU; ++u) bb[u] = kv_flat_block(sel, nsel, base + u * kKvmThreads, E, pitch, blocks);
#pragma unroll
        for (int u = 0; u < kKvmU; ++u) ss[u] = bb[u] >= 0 ? res[bb[u]] : -3;
#pragma unroll
        for (int u = 0; u < kKvmU; ++u) {
            ox[u] = epoch;
            oc[u] = 0;
            if (bb[u] < 0) continue;
            const int s = ss[u];
            gent[base + u * kKvmThreads] = s;
            if constexpr (Erw) { if (s >= 0) sel[base + u * kKvmThreads] = s; }
            if (s >= 0 && s < slots) ox[u] = atomicExch(&slot_state[(size_t)s * sst_ld], epoch);
            else if (s == -1) oc[u] = atomicCAS(&res[bb[u]], -1, -2);
        }
#pragma unroll
        for (int u = 0; u < kKvmU; ++u) {
            if (bb[u] < 0) continue;
            const int s = ss[u];
            if (s >= 0 && s < slots) {
                if (ox[u] != epoch) {
                    slot_state[(size_t)s * sst_ld + 1] = kv_heat_up(slot_state[(size_t)s * sst_ld + 1]);
                    ++hits;
                }
            } else if (s == -1 && oc[u] == -1) {
                const int k = atomicAdd(&ctl[kKvmCtlClaims], 1);
                if (k < cap) glist[k] = bb[u];
            }
        }
    }
    if (hits) atomicAdd(&s_sum, hits);
    __syncthreads();
    if (tid == 0 && s_sum) atomicAdd(&ctl[kKvmCtlHits], s_sum);
}

/* fn4 kvs_flat 3 (lever KVW, Qwen loop round 68): KVM's step 7 -- the rewrite of every valid entry as the slot holding its block --
 * in a launch of its own on kv_lookup_kernel's grid, after the one-workgroup kernel, instead of that kernel's one 1,024-thread
 * workgroup walking M x pitch entries (a dependent sel -> entry cache / map -> sel chain each, 64 a thread at 128 rows: the R111
 * kit's 'rewrite' phase 59.4 of the call's 63.2 in-kernel us at M 128 / 0 % misses, Xeon GPU2). Each entry is its own thread's
 * (sel[e] read and written by one thread), every value it reads is final when the launch starts (the map after step 5, the
 * entry cache the lookup launch wrote, nsel), so the selection it writes is the one-workgroup kernel's step 7 word for word:
 * the cached slot of a hit, else the map's slot, else 0 (an overflowed claim, reverted to -1). */
__global__ __launch_bounds__(kKvmThreads) void kv_rewrite_kernel(
    int32_t* __restrict__ sel, const int32_t* __restrict__ nsel, const int32_t* __restrict__ res,
    const int32_t* __restrict__ miss_slot, int M, int blocks, int slots, int pitch) {
    const int tid = (int)threadIdx.x;
    const int E = M * pitch;
    const int32_t* const gent = kv_kvm_base(const_cast<int32_t*>(miss_slot), slots) + E;
    for (int base = (int)blockIdx.x * (kKvmThreads * kKvmU) + tid; base < E;
         base += (int)gridDim.x * (kKvmThreads * kKvmU)) {
        int bb[kKvmU], sv[kKvmU];
#pragma unroll
        for (int u = 0; u < kKvmU; ++u) bb[u] = kv_flat_block(sel, nsel, base + u * kKvmThreads, E, pitch, blocks);
#pragma unroll
        for (int u = 0; u < kKvmU; ++u) sv[u] = bb[u] >= 0 ? gent[base + u * kKvmThreads] : -1;
#pragma unroll
        for (int u = 0; u < kKvmU; ++u)
            if (bb[u] >= 0 && sv[u] < 0) sv[u] = res[bb[u]];
#pragma unroll
        for (int u = 0; u < kKvmU; ++u)
            if (bb[u] >= 0) sel[base + u * kKvmThreads] = sv[u] >= 0 ? sv[u] : 0;
    }
}

/* ================================================================== the NVMe KV tier's doorbell (S3)
 *
 * Under STRICT (op kv_resolve_rows, NOMIRROR) the tier's row plane is a CACHE: a selected FINAL block
 * may have neither a row nor a copy in a mirror, while the store holds its extent (design 1206 §4 S3;
 * core/mem/kvnvmetier.h, "the doorbell"). A launch that finds such a block rings the tier's bell -- a
 * pinned host area PAST the finality map, at fin + align_up(blocks, 64), so no extra operand is
 * declared: an old host that passes `fin` only has no bell there and the launch is today's -- and polls
 * the entry's answer:
 *
 *   header (64 B, at the aligned end of fin)    u32 n   nonzero once a launch has rung
 *                                              i32 refused  the last block refused (word 1)
 *   entry k (16 B, at header + 64)              { i32 block; u32 req; u32 ack; i32 row }
 *
 * The kernel writes block, then req = ack + 1 (a system fence between them), raises the header's n and
 * spins on ack == req. The tier's service thread (core/kvstream/nvmetier.cpp) reads the block's extent
 * -- CRC-32C and incarnation checked -- into a FREE row, publishes the row map and writes row before
 * ack; the kernel copies from that row exactly as from a row the device wrote (S5 writes an extent
 * FROM the row at the block's completion, so rule A's bytes are the same). A refusal (row < 0: no
 * extent, a refused payload, no free row) or a spin past kKvBellSpinNs keeps the strict refusal:
 * ctl[13] latches, the header's `refused` word names the block, and the engine fails the step by name
 * (the name is NOT ctl[14]: that word is kvs_flat 2/3's claim counter, read and zeroed by this op's
 * step 1 -- writing it here corrupted the next launch's claim count). Streams order the launches, so
 * an entry has one writer at a time; a launch claims its entries with one shared counter, one per miss
 * that needs one, in [0, kKvBellCap). A lossy raise of `n` only delays an entry's service, never loses
 * it: the host keeps the largest n it has seen AND sweeps the whole capacity every few passes. */
constexpr int kKvBellAlign = 64, kKvBellHeader = 64, kKvBellCap = 4096, kKvBellEntry = 16;
constexpr int kKvBellRefusedOff = 4;   /* the header's word 1: the block the last refusal named */
constexpr unsigned long long kKvBellSpinNs = 2000000000ull;   /* 2 s; the service polls at 200 us */
struct KvBellEnt {
    volatile int32_t  block;
    volatile uint32_t req;
    volatile uint32_t ack;
    volatile int32_t  row;
};
static_assert(sizeof(KvBellEnt) == (size_t)kKvBellEntry,
              "the doorbell entry is the host's layout (core/mem/kvnvmetier.h, the doorbell)");
/* Lane 0's request for block `b` in entry `slot`; the row, or -1 when nothing answered. */
__device__ __forceinline__ int kv_bell_ask(const uint8_t* fin, int blocks, int slot, int b) {
    if (!fin || slot < 0 || slot >= kKvBellCap) return -1;
    volatile uint8_t* const hdr = (volatile uint8_t*)(fin + (size_t)(((blocks + kKvBellAlign - 1) / kKvBellAlign) * kKvBellAlign));
    KvBellEnt* const ent = (KvBellEnt*)(hdr + kKvBellHeader) + slot;
    const uint32_t req = ent->ack + 1u;
    ent->block = b;
    __threadfence_system();                       /* the block id before the request that names it */
    ent->req = req;
    /* The scan bound (this launch's entry count). The raise races between warps and can lose a larger
     * value; the host therefore also sweeps the WHOLE capacity every few passes, so a lost raise only
     * delays that entry's service (the kernel's 2 s spin is the bound), never loses it. */
    if ((uint32_t)(slot + 1) > *(volatile uint32_t*)hdr) *(volatile uint32_t*)hdr = (uint32_t)(slot + 1);
    __threadfence_system();
    /* kv_now() is the kernel's clock (ns on the card; 0 in the host emulator, where the launch has no
     * card clock -- the iteration bound is the backstop there). */
    const unsigned long long t0 = kv_now();
    for (unsigned long long it = 0; ent->ack != req; ++it) {
        if (kv_now() - t0 > kKvBellSpinNs || it > 4000000ull) return -1;
    }
    /* The answer is the host's row, written before its ack (the service's release fence); this fence
     * is the matching acquire, so the row word is not read stale. */
    __threadfence_system();
    return ent->row;
}

/* Name the block a strict refusal stops on in the header's `refused` word (kKvBellRefusedOff): the
 * engine reads it back through the tier (rad_kv_nvme_refused_block). A launch with no `fin` operand
 * has no bell to name it in and keeps ctl[14]. */
__device__ __forceinline__ void kv_bell_refuse(const uint8_t* fin, int blocks, int b, int32_t* ctl) {
    if (fin) {
        volatile uint8_t* const hdr = (volatile uint8_t*)(fin + (size_t)(((blocks + kKvBellAlign - 1) / kKvBellAlign) * kKvBellAlign));
        *(volatile int32_t*)(hdr + kKvBellRefusedOff) = b;
        __threadfence_system();
        if (*(volatile uint32_t*)hdr == 0) *(volatile uint32_t*)hdr = 1u;   /* live even if no entry was claimed */
    } else {
        ctl[14] = b;
    }
}

/* fn4 kvs_fix (Qwen loop round 54, QUEUE Q105, lever KVX; Fix = true): the passes a call with a miss makes over EVERY ring slot,
 * cut to one -- (1) step 3b's free count also counts the unstamped slots and their largest heat, which step 4b's check pass
 * re-read after step 4: step 4 (kvs_vic on, 4b to follow) only stamps the slots it places, one each (identity or a free slot,
 * both unstamped), and changes no other slot, so 4b's count = 3b's - s_placed and 4b's largest heat <= 3b's; 4b keeps its
 * pass when 3b saw a heat above 3 (a state no legal call writes: kv_heat_up saturates at 3); (2) 4b's CLOCK rotations list
 * their victims with kv_compact_win (above): the same victims in the same order, the walk stopping near the hand. The same
 * placement, maps, heats, counters and rewritten selection as Fix = false in every state.
 * Lever CRF (Qwen loop round 67; Crf = true with Fix, kvs_fix 2): 4b's rotations through kv_rot_fused (above); an instance of its
 * own, so the Fix / non-Fix instances compile as before the lever (the served kvs_fix 1 code unchanged).
 *
 * Levers K3B and K4A (qwen-cstruct LOG [K3B], 02.12.2026; Kq bits 1 / 2, instances of their own: Kq 0 is today's kernel, its
 * parameter list unchanged -- the occupancy word is a trailing pack argument only the Kq != 0 instances take):
 *   K3B (Kq & 1; the shim takes it when `ctl` is longer than its 16 words: the last word is THIS LAYER's count of occupied ring
 *       slots, slot_block >= 0, kept by the core's maps -- zero at init and at every map reset -- and by every placement here):
 *       step 3b's pass over every slot (the free count; under kvs_fix also the unstamped count and their largest heat) is gone.
 *       The free count is slots - occupied: a free slot is never stamped in step 2 (a hit stamps the slot its block's map entry
 *       names, which holds that block) and no slot holds this call's epoch before it (every stamp is an earlier call's), so the
 *       walk's "free and unstamped" is "free". kvs_fix's unstamped count is slots - this call's distinct hits (step 2 stamps
 *       exactly s_hits slots, none before it), and its largest heat is at most 3 (kv_heat_up saturates at 3, kv_heat_down halves,
 *       the maps start at 0): its 4b check pass stays off as the walk would leave it. Every placement re-points a slot to a
 *       block id >= 0, so the word grows by one exactly where the slot's old value was < 0 (step 4's serial placements, 4b's
 *       batch re-point, 4b's serial sweep); nothing else here writes slot_block. Thread 0 writes the word back once a call.
 *   K4A (Kq & 2; RADIANCE_FN4_KVS_K4A=1 at start): step 4a's free list (kvs_vic) is built only up to the call's miss count, by
 *       kv_compact_win (coalesced windows, early stop) instead of kv_compact_rot's full list over every slot. The same first
 *       entries in the same order: step 4 reads at most `nmiss` of them (each read entry is taken by a miss, or skipped because
 *       an identity placement of an earlier miss of this call took that slot; so after miss k at most k + 1 are read).
 * Both leave the maps, heats, hand, counters, ring bytes and rewritten selection as Kq 0 in every legal state (libref refuses
 * the others); a garbage word is clamped to [0, slots] and step 4 never reads past the list it built. Kq 4.. (the host
 * emulator only, tests/r4d_emu/test_kvk3b.cpp): 4 = also walk 3b and build the full list, and record every disagreement in
 * r4d_kv_chk; 8 = mutation: step 4's serial placements leave the word alone; 16 = mutation: K4A's list one entry short. */
__device__ __forceinline__ int32_t* kv_occ_arg() { return nullptr; }
__device__ __forceinline__ int32_t* kv_occ_arg(int32_t* o) { return o; }
#ifdef R4D_EMU_HOST
}  // namespace
/* tests/r4d_emu/test_kvk3b.cpp: what the checking instances (Kq & 4) saw, summed over calls; `full` = room for `slots` ids the
 * test hands in for the full free list */
extern "C" {
struct R4dKvChk {
    long long calls, free_calls, free_bad, avail_bad, heat_bad, list_calls, list_bad, list_short;
    int32_t* full;
    long long full_room;
};
R4dKvChk r4d_kv_chk;
}
namespace {
#endif
template <bool Flat, bool Stamp = false, bool Fix = false, bool Pre = false, bool Crf = false, bool Kvw = false, bool Erw = false,
          int Kq = 0, class... Ox>
__global__ __launch_bounds__(kThreads) void kv_resolve_kernel(
    int32_t* __restrict__ sel, const int32_t* __restrict__ nsel,
    int32_t* __restrict__ res, int32_t* __restrict__ slot_block,
    int32_t* __restrict__ slot_state, int32_t* __restrict__ ctl,
    const uint8_t* __restrict__ host, uint8_t* __restrict__ cache,
    int32_t* __restrict__ miss_block, int32_t* __restrict__ miss_slot,
    int M, int blocks, int slots, int pitch, int bbytes, int sst_ld, int cap, int ecache, int vic,
    /* The NVMe KV tier (design 1206 S2, op kv_resolve_rows): `plane` is this layer's rows
     * ([rows][bbytes], core/mem/kvnvmetier.h) and `rowmap` an i32 [blocks] map of block -> row, -1
     * for a block with none. The copy step reads a row when the map names one and the mirror
     * otherwise -- today's expression otherwise, since host + b*bbytes is what a launch without the
     * tier passes (null map, rows 0). `fin` is the tier's optional finality map (u8 [blocks], 1 =
     * the block's bytes are final): under STRICT a block that is not final is a cache event -- the
     * copy is skipped and nothing latches. Nothing else in this kernel reads any of the three. */
    const uint8_t* __restrict__ plane, const int32_t* __restrict__ rowmap,
    const uint8_t* __restrict__ fin, int rows, Ox... ox) {
    static_assert(!Pre || Flat, "lever KVM: the pre-looked-up form rewrites over the flat entry space");
    static_assert(!Kvw || Pre, "lever KVW: the rewrite launch reads lever KVM's entry cache");
    static_assert(!Erw || (Pre && !Kvw), "lever KVE: the lookup launch's early rewrite, with the one-workgroup step 7 (not KVW's launch)");
    /* levers K3B / K4A (above): the instance's bits; the emulator's checking and mutation bits exist on the host only */
    constexpr bool K3 = (Kq & 1) != 0, K4 = (Kq & 2) != 0;
#ifdef R4D_EMU_HOST
    constexpr bool KC = (Kq & 4) != 0, KMP = (Kq & 8) != 0, KMS = (Kq & 16) != 0;
#else
    constexpr bool KC = false, KMP = false, KMS = false;
    static_assert(Kq >= 0 && Kq <= 3, "levers K3B / K4A: the checking instances are the host emulator's");
#endif
    static_assert(!K3 || sizeof...(Ox) == 1, "lever K3B: the occupancy word is the trailing argument");
    int32_t* const occ = kv_occ_arg(ox...);
    (void)occ;
    /* K3B: the word as the call found it and this call's placements into free slots; K3B / K4A: the free list's length */
    __shared__ int s_occ0, s_occ_add, s_nlist;

    __shared__ int s_epoch, s_lookups, s_nmiss, s_distinct, s_placed, s_overflow, s_claims, s_hits;
    __shared__ int s_free;
    __shared__ int s_bell;   /* S3: the doorbell entries this launch has claimed (one a rowless miss) */
    /* lever KVM (Pre): the lookup launch's hit count, the lookups summed a row a thread */
    __shared__ int s_hpre, s_lkp;
    /* fn4 kvs_vic: step 4's hand-off to 4b */
    __shared__ int s_kc, s_hand, s_vovf, s_vser, s_vavail, s_vheat;
    static_assert(!Crf || Fix, "lever CRF: kvs_fix 2 is kvs_fix 1's instance with 4b's rotations fused");
    __shared__ int s_cnt[kThreads], s_off[kThreads];
    /* The claim list, `cap` ids of dynamic LDS (kv_claim_cap), in LDS because the sort reads every
     * element from every thread; the placed miss list stays in the row's scratch. The entry cache
     * follows it (header, "The entry cache"). */
    R4D_DYN_LDS(int, s_dyn);
    int* const s_list = s_dyn;
    int* const s_ent = s_dyn + cap;
    /* The claim gather's fill counter. */
    __shared__ int s_wc;

    const int tid = (int)threadIdx.x;
    unsigned long long* const kst = Stamp ? kv_st_base(miss_slot, slots) : nullptr;
    (void)kst;
    KV_ST(0);

    /* ---- 1. the epoch ---- */
    if (tid == 0) {
        s_epoch = ctl[0] + 1;
        s_lookups = 0;
        s_claims = 0;
        s_hits = 0;
        s_distinct = 0;
        s_nmiss = 0;
        s_placed = 0;
        s_overflow = 0;
        s_free = 0;
        s_bell = 0;
        /* This call's miss count, cleared here: a call that claims nothing returns before the sweep. */
        ctl[2] = 0;
        /* kvs_fix: step 3b's pass sums 4b's unstamped count and largest heat here */
        if constexpr (Fix) { s_vavail = 0; s_vheat = 0; }
        /* lever KVM: the lookup launch's claim and hit counts, zeroed for the next call (ctl ends as libref's) */
        s_hpre = 0;
        s_lkp = 0;
        if constexpr (Pre) {
            s_claims = ctl[kKvmCtlClaims];
            s_hpre = ctl[kKvmCtlHits];
            ctl[kKvmCtlClaims] = 0;
            ctl[kKvmCtlHits] = 0;
        }
        /* levers K3B / K4A */
        if constexpr (K3) { s_occ0 = *occ; s_occ_add = 0; }
        if constexpr (K3 || K4) s_nlist = 0;
#ifdef R4D_EMU_HOST
        if constexpr (KC) ++r4d_kv_chk.calls;
#endif
    }
    __syncthreads();
    const int epoch = s_epoch;
    KV_ST(1);

    /* ---- 2. one lookup per entry; the map is its own set ---- */
    int lookups = 0, hits = 0;
    if constexpr (Pre) {
        /* lever KVM: kv_lookup_kernel ran step 2; its claims (those under `cap`) go to the LDS list step 3 sorts */
        const int32_t* const glist = kv_kvm_base(miss_slot, slots);
        const int nl = s_claims < cap ? s_claims : cap;
        for (int i = tid; i < nl; i += kThreads) s_list[i] = glist[i];
        /* the lookup count: one row a thread into s_lkp (zeroed in step 1), read by thread 0 below -- not thread 0 alone
         * walking M rows' nsel one dependent load after another (the flat form's loop) */
        for (int q = tid; q < M; q += kThreads) {
            int n = nsel[q];
            if (n < 0) n = 0;
            if (n > pitch) n = pitch;
            if (n) atomicAdd(&s_lkp, n);
        }
    } else
    if constexpr (Flat) {
        /* fn4 kvs_flat (Qwen loop round 52): the same lookups over the flat entry space e = q * pitch + i, every thread
         * busy and kFlatU entries a thread in flight -- their selection loads, then their map loads, then their stamps /
         * claims, then the heat bumps and list appends. Today's loop runs row by row, one entry a thread a row, so at 64
         * rows x 513 only 513 of 1,024 threads work and each walks 64 dependent load -> atomic chains. Every outcome is
         * the row loop's: the map is the set (one CAS wins a block), a slot's first stamper alone bumps its heat (two
         * entries of one thread on one slot: its atomics to one address land in program order), and the claim list is
         * sorted in step 3, so the order of claims never reaches the placement. An entry cache value read before a
         * same-thread claim reads -1 where the row loop read -2; step 7 reads the map for both. */
        const int E = M * pitch;
        for (int base = tid; base < E; base += kThreads * kFlatU) {
            int bb[kFlatU], ss[kFlatU], ox[kFlatU], oc[kFlatU];
#pragma unroll
            for (int u = 0; u < kFlatU; ++u) bb[u] = kv_flat_block(sel, nsel, base + u * kThreads, E, pitch, blocks);
#pragma unroll
            for (int u = 0; u < kFlatU; ++u) ss[u] = bb[u] >= 0 ? res[bb[u]] : -3;
#pragma unroll
            for (int u = 0; u < kFlatU; ++u) {
                ox[u] = epoch;
                oc[u] = 0;
                if (bb[u] < 0) continue;
                const int s = ss[u];
                if (ecache > 0) s_ent[base + u * kThreads] = s;
                if (s >= 0 && s < slots) ox[u] = atomicExch(&slot_state[(size_t)s * sst_ld], epoch);
                else if (s == -1) oc[u] = atomicCAS(&res[bb[u]], -1, -2);
            }
#pragma unroll
            for (int u = 0; u < kFlatU; ++u) {
                if (bb[u] < 0) continue;
                const int s = ss[u];
                if (s >= 0 && s < slots) {
                    if (ox[u] != epoch) {
                        slot_state[(size_t)s * sst_ld + 1] = kv_heat_up(slot_state[(size_t)s * sst_ld + 1]);
                        ++hits;
                    }
                } else if (s == -1 && oc[u] == -1) {
                    const int k = atomicAdd(&s_claims, 1);
                    if (k < cap) s_list[k] = bb[u];
                }
            }
        }
        if (tid == 0)
            for (int q = 0; q < M; ++q) {
                int n = nsel[q];
                if (n < 0) n = 0;
                if (n > pitch) n = pitch;
                lookups += n;
            }
    } else
    for (int q = 0; q < M; ++q) {
        int n = nsel[q];
        if (n < 0) n = 0;
        if (n > pitch) n = pitch;
        lookups += n;
        for (int i = tid; i < n; i += kThreads) {
            const size_t e = (size_t)q * pitch + i;
            const int b = sel[e];
            if ((unsigned)b >= (unsigned)blocks) continue;
            const int s = res[b];
            /* The value this lookup saw, for step 7 (header, "The entry cache"). */
            if (ecache > 0) s_ent[e] = s;
            if (s >= 0 && s < slots) {
                /* The first thread to stamp the slot counts it into the union. */
                if (atomicExch(&slot_state[(size_t)s * sst_ld], epoch) != epoch) {
                    /* One heat bump a slot a call, by the first stamper. */
                    slot_state[(size_t)s * sst_ld + 1] =
                        kv_heat_up(slot_state[(size_t)s * sst_ld + 1]);
                    ++hits;
                }
            } else if (s == -1) {
                /* One CAS wins per block: the distinct-claim count and the list's fill, without a map walk. */
                if (atomicCAS(&res[b], -1, -2) == -1) {
                    const int k = atomicAdd(&s_claims, 1);
                    if (k < cap) s_list[k] = b;
                }
            }
        }
    }
    /* The launch's hit count: per-thread totals, then the warp-first reduction the union uses. */
    s_cnt[tid] = hits;
    __syncthreads();
    if (tid < 32) {
        int t = 0;
        for (int i = tid; i < kThreads; i += 32) t += s_cnt[i];
        s_off[tid] = t;
    }
    __syncthreads();
    if (tid == 0) {
        int used = 0;
        for (int t = 0; t < 32; ++t) used += s_off[t];
        s_hits = used + s_hpre;   /* lever KVM: the lookup launch's (0 otherwise) */
        s_lookups = Pre ? s_lkp : lookups;
        s_distinct = s_claims;
    }
    __syncthreads();
    KV_ST(2);

    /* ---- 3. the canonical miss order: ascending block id ---- */
    const int claims = s_distinct;
    const int want = claims < slots ? claims : slots;
    if (claims > 0) {
        if (claims <= cap) {
            kv_sort_claims(s_list, claims, tid);
            for (int i = tid; i < want; i += kThreads) miss_block[i] = s_list[i];
        } else {
            /* Above the list (header, "The claim list"): the claims are gathered from the selection
             * into the row's scratch and sorted there. A call with more claims than slots keeps
             * the map walk below, since the smallest `slots` claims need the whole claim set. */
            if (claims <= slots) {
                if (tid == 0) s_wc = 0;
                __syncthreads();
                for (int q = 0; q < M; ++q) {
                    int n = nsel[q];
                    if (n < 0) n = 0;
                    if (n > pitch) n = pitch;
                    for (int i = tid; i < n; i += kThreads) {
                        const int b = sel[(size_t)q * pitch + i];
                        if ((unsigned)b >= (unsigned)blocks) continue;
                        /* The map is the set: -3 marks a block already collected, restored below. */
                        if (atomicCAS(&res[b], -2, -3) == -2) {
                            const int k = atomicAdd(&s_wc, 1);
                            if (k < slots) miss_block[k] = b;
                        }
                    }
                }
                __syncthreads();
                for (int q = 0; q < M; ++q) {
                    int n = nsel[q];
                    if (n < 0) n = 0;
                    if (n > pitch) n = pitch;
                    for (int i = tid; i < n; i += kThreads) {
                        const int b = sel[(size_t)q * pitch + i];
                        if ((unsigned)b >= (unsigned)blocks) continue;
                        if (res[b] == -3) res[b] = -2;
                    }
                }
                __syncthreads();
                /* Padded to a power of two, as the row's scratch is sized (r4d_rad_kv_resolve_scratch). */
                kv_sort_claims(miss_block, claims, tid);
            } else {
                /* More claims than slots: the call has overflowed, the sweep stops at its first
                 * unplaceable miss and ctl[3] latches. The ascending order of the whole claim set
                 * is the contract and nothing can hold it, so the map is walked. A call the ring can
                 * hold never comes here. */
                const int chunk = (blocks + kThreads - 1) / kThreads;
                const int lo = (int)((long long)tid * chunk);
                const int hi = lo + chunk < blocks ? lo + chunk : blocks;
                const bool vec4 = (lo & 3) == 0 && (hi & 3) == 0 && ((uintptr_t)res & 15u) == 0;
                int c = 0;
                if (vec4) {
                    const int4* const r4 = (const int4*)res;
                    for (int i = lo / 4; i < hi / 4; ++i) {
                        const int4 v = r4[i];
                        c += (v.x == -2) + (v.y == -2) + (v.z == -2) + (v.w == -2);
                    }
                } else {
                    for (int b = lo; b < hi; ++b) c += (res[b] == -2);
                }
                s_cnt[tid] = c;
                s_off[tid] = c;
                __syncthreads();
                for (int step = 1; step < kThreads; step <<= 1) {
                    const int v = tid >= step ? s_off[tid - step] : 0;
                    __syncthreads();
                    s_off[tid] += v;
                    __syncthreads();
                }
                __syncthreads();
                int pos = s_off[tid] - s_cnt[tid];
                if (vec4) {
                    const int4* const r4 = (const int4*)res;
                    for (int i = lo / 4; i < hi / 4; ++i) {
                        const int4 v = r4[i];
                        if (v.x == -2 && pos < slots) miss_block[pos++] = 4 * i;
                        if (v.y == -2 && pos < slots) miss_block[pos++] = 4 * i + 1;
                        if (v.z == -2 && pos < slots) miss_block[pos++] = 4 * i + 2;
                        if (v.w == -2 && pos < slots) miss_block[pos++] = 4 * i + 3;
                    }
                } else {
                    for (int b = lo; b < hi; ++b)
                        if (res[b] == -2 && pos < slots) miss_block[pos++] = b;
                }
                __syncthreads();
            }
        }
        if (tid == 0) {
            s_nmiss = want;
            s_overflow = claims > slots;
            s_placed = 0;
        }
        __syncthreads();
    }

    KV_STB(3);
    /* ---- 3b. how many slots are free ---- */
    /* Free slots are taken before any resident block is evicted (step 4). One coalesced pass over
     * the slot maps counts them, so a full ring goes straight to CLOCK instead of scanning a turn
     * per miss. A slot this call stamped is not free: it is the call's own. */
    /* fn4 kvs_vic: every thread's copy of the hand, read before the barrier below (thread 0 rewrites ctl[1]) */
    int hand0 = ctl[1];
    if (hand0 < 0 || hand0 >= slots) hand0 = 0;
    if (claims > 0) {
        if constexpr (K3 && !KC) {
            /* lever K3B: the counts the walk below would give, from the occupancy word and this call's hits (header) */
            if (tid == 0) {
                const int f = slots - s_occ0;
                s_free = f < 0 ? 0 : f > slots ? slots : f;
                if constexpr (Fix) { s_vavail = slots - s_hits; s_vheat = 0; }
            }
        } else {
        int nf = 0;
        if constexpr (Fix) {
            /* kvs_fix: the free count, the unstamped count and their largest heat in one pass (the three words of a slot
             * read together); 4b's check pass reads the last two from here */
            int av = 0, hm = 0;
#pragma unroll 4
            for (int s = tid; s < slots; s += kThreads) {
                const int sb = slot_block[s];
                const int sq = slot_state[(size_t)s * sst_ld];
                const int hq = slot_state[(size_t)s * sst_ld + 1];
                if (sq != epoch) {
                    ++av;
                    if (hq > hm) hm = hq;
                    if (sb < 0) ++nf;
                }
            }
            if (av) atomicAdd(&s_vavail, av);
            if (hm) atomicMax(&s_vheat, hm);
        } else {
        for (int s = tid; s < slots; s += kThreads)
            if (slot_block[s] < 0 && slot_state[(size_t)s * sst_ld] != epoch) ++nf;
        }
        if (nf != 0) atomicAdd(&s_free, nf);
        }
    }
    __syncthreads();
#ifdef R4D_EMU_HOST
    if constexpr (KC && K3) {
        /* the emulator's checking instance: the walk ran; its counts against the kept ones, then the kept ones stand */
        if (tid == 0 && claims > 0) {
            const int f0 = slots - s_occ0, f = f0 < 0 ? 0 : f0 > slots ? slots : f0;
            ++r4d_kv_chk.free_calls;
            if (s_free != f) ++r4d_kv_chk.free_bad;
            s_free = f;
            if constexpr (Fix) {
                if (s_vavail != slots - s_hits) ++r4d_kv_chk.avail_bad;
                if (s_vheat > 3) ++r4d_kv_chk.heat_bad;
                s_vavail = slots - s_hits;
                s_vheat = 0;
            }
        }
        __syncthreads();
    }
#endif
    KV_ST(4);

    /* fn4 kvs_vic (16.11.2026, qwen/KV-STREAM-EXACT.md): the victims of step 4 without thread 0
     * walking the ring. Thread 0 alone scanned for a free slot (skipping every occupied one) and swept
     * CLOCK one slot at a time, a global load or two a slot: a ring that is kept warm (fn4 kvs_apart)
     * and fills paid hundreds of serial loads a miss. Here the same victims, in the same order, come
     * out of order-keeping compactions of the ring in the hand's rotated order:
     *   4a  the free slots after the hand (one list, built when more than kVicListMin slots are
     *       occupied; below that the serial scan skips little), taken in list order by thread 0, an
     *       entry stamped or filled meanwhile (an identity placement) skipped -- the scan's choice;
     *   4b  the misses left when no free slot remains go to CLOCK in at most three rotations, each one
     *       compaction of the slots a sweep would take on this pass (unstamped, heat 0 or no block);
     *       a full rotation halves every other unstamped slot's heat, the last one only the slots
     *       before its last victim -- what the serial sweep halves on its way.
     * The serial code below stays for what 4b does not model: a call with more claims than slots
     * (overflow), a heat above 3, an identity placement left at the CLOCK phase (unreachable with
     * consistent maps: it needs a free unstamped slot), or fewer unstamped slots than misses. */
    int* const vlist = miss_slot + slots;   /* the row scratch's third part: `slots` slot ids */
    const int nmiss0 = claims > 0 ? s_nmiss : 0;
    const bool vlist_on = vic && claims > 0 && !s_overflow && s_free > 0 && slots - s_free > kVicListMin;
    if (vlist_on) {
        if constexpr (K4) {
            auto vfree = [&](int q) { return slot_block[q] < 0 && slot_state[(size_t)q * sst_ld] != epoch; };
            /* lever K4A: the list's first nmiss entries only (header), windowed and stopping there */
            int cap4 = nmiss0;
            if constexpr (KMS) cap4 = nmiss0 - 1;   /* the emulator's mutation: one entry short */
#ifdef R4D_EMU_HOST
            if constexpr (KC) {
                /* the checking instance: a stale entry must not pass for a listed one */
                for (int i = tid; i < nmiss0; i += kThreads) vlist[i] = -9;
                __syncthreads();
            }
#endif
            const int n = kv_compact_win(hand0, slots, vlist, cap4, tid, s_cnt, s_off, vfree);
            if (tid == 0) s_nlist = n < cap4 ? n : cap4;
#ifdef R4D_EMU_HOST
            if constexpr (KC) {
                /* the full list (kv_compact_rot, today's) into the test's buffer; its first min(count, nmiss) entries must be
                 * the windowed list's */
                const int nfull = r4d_kv_chk.full && r4d_kv_chk.full_room >= slots
                                      ? kv_compact_rot(hand0, slots, r4d_kv_chk.full, slots, tid, s_cnt, s_off, vfree) : -1;
                if (tid == 0) {
                    ++r4d_kv_chk.list_calls;
                    if (nfull < 0) ++r4d_kv_chk.list_bad;
                    const int want = nfull < nmiss0 ? nfull : nmiss0;
                    for (int i = 0; i < want; ++i)
                        if (vlist[i] != r4d_kv_chk.full[i]) { ++r4d_kv_chk.list_bad; break; }
                }
                __syncthreads();
            }
#endif
        } else {
        const int nfree = kv_compact_rot(hand0, slots, vlist, slots, tid, s_cnt, s_off,
            [&](int q) { return slot_block[q] < 0 && slot_state[(size_t)q * sst_ld] != epoch; });
        (void)nfree;   /* = s_free: the same predicate over the same state */
        /* lever K3B: step 4 reads the entries the list holds (= s_free in a legal state) */
        if constexpr (K3) { if (tid == 0) s_nlist = nfree < slots ? nfree : slots; }
        }
    }
    KV_STB(5);

    /* ---- 4. one victim per miss: the block's own slot first, else a free slot, else CLOCK ---- */
    /* Identity first: a block whose id fits the ring and whose own slot is free goes there, so a
     * context shorter than the ring has res[b] = b and the attention's run of adjacent ids walks
     * one stripe in order. It never evicts and leaves the hand alone, so the fallback (free slot,
     * then CLOCK) is unchanged. The free scan changes nothing when it finds nothing, and
     * `free_left` (step 3b) only falls during the call, so a full ring pays the count once.
     * kvs_vic: thread 0 stops at the first miss that needs CLOCK (s_kc) when 4b can take the rest. */
    if (tid == 0 && claims > 0) {
        int hand = hand0;
        int placed = 0;
        bool overflow = s_overflow;
        int free_left = s_free;
        const int nmiss = s_nmiss;
        int fp = 0;
        int kc = nmiss;
        int oadd = 0;   /* lever K3B: placements into free slots */
        (void)oadd;
        for (int k = 0; k < nmiss; ++k) {
            const int b = miss_block[k];
            int victim = -1;
            /* Identity, if the id fits and the slot is free or already holds it. */
            if (b < slots) {
                const int want = b;
                if (slot_state[(size_t)want * sst_ld] != epoch &&
                    (slot_block[want] < 0 || slot_block[want] == b))
                    victim = want;
            }
            /* Free slots first, in CLOCK's hand order; a slot stamped this call is never taken. */
            if (victim < 0 && free_left > 0) {
                if (vlist_on) {
                    /* kvs_vic 4a: the scan's first free unstamped slot from the hand is the list's
                     * next entry that is still free and unstamped (levers K3B / K4A: of the entries the list holds) */
                    while (fp < ((K3 || K4) ? s_nlist : s_free)) {
                        const int s = vlist[fp++];
                        if (slot_state[(size_t)s * sst_ld] == epoch) continue;
                        if (slot_block[s] >= 0) continue;
                        victim = s;
                        hand = s + 1 == slots ? 0 : s + 1;
                        break;
                    }
                    /* the checking instance: K4A's list ran out where the full one had more */
#ifdef R4D_EMU_HOST
                    if constexpr (KC && K4) { if (victim < 0 && s_nlist < s_free) ++r4d_kv_chk.list_short; }
#endif
                } else {
                    int h = hand;
                    for (int scanned = 0; scanned < slots; ++scanned) {
                        const int s = h;
                        h = h + 1 == slots ? 0 : h + 1;
                        if (slot_state[(size_t)s * sst_ld] == epoch) continue;  /* used by this call */
                        if (slot_block[s] >= 0) continue;                       /* holds a block */
                        victim = s;
                        hand = h;
                        break;
                    }
                }
                if (victim < 0) free_left = 0;
            }
            if (victim < 0 && !overflow && vic) {
                /* kvs_vic 4b takes this miss and the rest (all threads, below) */
                kc = k;
                break;
            }
            if (victim < 0) {
                for (long long scanned = 0; scanned < 3LL * slots; ++scanned) {
                    const int s = hand;
                    hand = hand + 1 == slots ? 0 : hand + 1;
                    if (slot_state[(size_t)s * sst_ld] == epoch) continue;  /* used by this call */
                    const int old = slot_block[s];
                    if (old >= 0 && old < blocks &&
                        slot_state[(size_t)s * sst_ld + 1] > 0) {            /* second chance */
                        slot_state[(size_t)s * sst_ld + 1] =
                            kv_heat_down(slot_state[(size_t)s * sst_ld + 1]);
                        continue;
                    }
                    victim = s;
                    break;
                }
            }
            if (victim < 0) { overflow = true; break; }
            /* ---- 5. re-point both maps ---- */
            const int s = victim;
            const int old = slot_block[s];
            if (old < 0 && free_left > 0) --free_left;   /* a free slot the sweep just filled */
            if constexpr (K3 && !KMP) { if (old < 0) ++oadd; }   /* lever K3B (KMP: the emulator's mutation) */
            if (old >= 0 && old < blocks) res[old] = -1;
            slot_block[s] = b;
            slot_state[(size_t)s * sst_ld] = epoch;
            slot_state[(size_t)s * sst_ld + 1] =
                kv_heat_up(slot_state[(size_t)s * sst_ld + 1]);
            res[b] = s;
            miss_slot[k] = s;
            ++placed;
        }
        s_kc = kc;
        s_hand = hand;
        s_placed = placed;
        s_vovf = overflow ? 1 : 0;
        if constexpr (K3) s_occ_add = oadd;
        if (kc == nmiss) {
            ctl[1] = hand;
            ctl[2] = placed;
            if (overflow) ctl[3] = 1;
        }
    }
    __syncthreads();
    KV_ST(6);

    /* ---- 4b. kvs_vic: CLOCK for misses kc .. nmiss-1, in rotations of the ring from the hand ---- */
    if (claims > 0 && s_kc < nmiss0) {
        const int kc = s_kc, nc = nmiss0 - kc, hc = s_hand;
        /* What the model needs: every remaining miss non-identity (consistent maps), heats in 0..3,
         * and at least nc unstamped slots. Else thread 0 runs the serial sweep (s_vser). */
        /* kvs_fix: 3b's sums stand unless 3b saw a heat above 3 (then the pass, as today) */
        bool vchk = true;
        if constexpr (Fix) {
            vchk = s_vheat > 3;
            __syncthreads();   /* every thread has read s_vheat before thread 0 rewrites it */
        }
        if (tid == 0) {
            s_vser = 0;
            if (vchk) { s_vavail = 0; s_vheat = 0; }
            else s_vavail -= s_placed;   /* kvs_fix: step 4 stamped one unstamped slot a placement, nothing else */
        }
        __syncthreads();
        {
            int av = 0, hm = 0;
            if (vchk)
            for (int q = tid; q < slots; q += kThreads) {
                if (slot_state[(size_t)q * sst_ld] == epoch) continue;
                ++av;
                const int hq = slot_state[(size_t)q * sst_ld + 1];
                if (hq > hm) hm = hq;
            }
            if (av) atomicAdd(&s_vavail, av);
            if (hm) atomicMax(&s_vheat, hm);
            for (int k = kc + tid; k < nmiss0; k += kThreads) {
                const int b = miss_block[k];
                if (b < slots && slot_state[(size_t)b * sst_ld] != epoch &&
                    (slot_block[b] < 0 || slot_block[b] == b))
                    atomicExch(&s_vser, 1);
            }
        }
        __syncthreads();
        if (s_vavail < nc || s_vheat > 3) { if (tid == 0) s_vser = 1; }
        __syncthreads();
        KV_ST(7);
        if (!s_vser) {
            int got = 0, hand = hc;
            for (int rot = 0; rot < 3 && got < nc; ++rot) {
                const int want_n = nc - got;
                int* const out = miss_slot + kc + got;
                int n;
                bool fused = false;
                if constexpr (Crf) {
                    /* lever CRF (kvs_fix 2): the list and this rotation's halving in one walk (kv_rot_fused); s_crf_lim = the
                     * rotation's last victim position */
                    __shared__ int s_crf_lim;
                    n = kv_rot_fused<kCrfU>(hc, slots, out, want_n, tid, s_cnt, s_off, &s_crf_lim, slot_block, slot_state,
                                            sst_ld, epoch, blocks);
                    fused = true;
                } else if constexpr (Fix) {
                    /* kvs_fix: the same list, stopping near the hand; the slot's three words loaded together */
                    n = kv_compact_win(hc, slots, out, want_n, tid, s_cnt, s_off, [&](int q) {
                        const int sq = slot_state[(size_t)q * sst_ld];
                        const int old = slot_block[q];
                        const int hq = slot_state[(size_t)q * sst_ld + 1];
                        return sq != epoch && !(old >= 0 && old < blocks && hq > 0);
                    });
                } else
                n = kv_compact_rot(hc, slots, out, want_n, tid, s_cnt, s_off, [&](int q) {
                    if (slot_state[(size_t)q * sst_ld] == epoch) return false;
                    const int old = slot_block[q];
                    return !(old >= 0 && old < blocks && slot_state[(size_t)q * sst_ld + 1] > 0);
                });
                const int take = n < want_n ? n : want_n;
                /* the sweep's reach this rotation: all of it, or up to (not including) its last victim */
                const int lim = fused ? 0 : n >= want_n ? (out[take - 1] - hc + slots) % slots : slots;   /* CRF: halved in its walk */
                for (int r = tid; r < lim; r += kThreads) {
                    int q = hc + r;
                    if (q >= slots) q -= slots;
                    if (slot_state[(size_t)q * sst_ld] == epoch) continue;
                    const int old = slot_block[q];
                    const int hq = slot_state[(size_t)q * sst_ld + 1];
                    if (old >= 0 && old < blocks && hq > 0)
                        slot_state[(size_t)q * sst_ld + 1] = kv_heat_down(hq);
                }
                __syncthreads();
                /* this rotation's victims are the call's now: a later rotation skips them */
                for (int i = tid; i < take; i += kThreads) slot_state[(size_t)out[i] * sst_ld] = epoch;
                __syncthreads();
                if (n >= want_n) hand = out[take - 1] + 1 == slots ? 0 : out[take - 1] + 1;
                got += take;
            }
            /* ---- 5. re-point both maps, every CLOCK victim at once (distinct slots and blocks) ---- */
            for (int i = tid; i < nc; i += kThreads) {
                const int k = kc + i, q = miss_slot[k], b = miss_block[k];
                const int old = slot_block[q];
                if constexpr (K3) { if (old < 0) atomicAdd(&s_occ_add, 1); }   /* lever K3B */
                if (old >= 0 && old < blocks) res[old] = -1;
                slot_block[q] = b;
                slot_state[(size_t)q * sst_ld] = epoch;
                slot_state[(size_t)q * sst_ld + 1] = kv_heat_up(slot_state[(size_t)q * sst_ld + 1]);
                res[b] = q;
            }
            __syncthreads();
            KV_ST(8);
            if (tid == 0) {
                const int placed = s_placed + nc;
                ctl[1] = hand;
                ctl[2] = placed;
                if (s_vovf) ctl[3] = 1;
                s_placed = placed;
            }
        } else if (tid == 0) {
            /* the serial sweep, as step 4 runs it, for misses kc .. nmiss-1 */
            int hand = hc, placed = s_placed;
            bool overflow = s_vovf != 0;
            for (int k = kc; k < nmiss0; ++k) {
                const int b = miss_block[k];
                int victim = -1;
                if (b < slots) {
                    if (slot_state[(size_t)b * sst_ld] != epoch &&
                        (slot_block[b] < 0 || slot_block[b] == b))
                        victim = b;
                }
                if (victim < 0) {
                    for (long long scanned = 0; scanned < 3LL * slots; ++scanned) {
                        const int q = hand;
                        hand = hand + 1 == slots ? 0 : hand + 1;
                        if (slot_state[(size_t)q * sst_ld] == epoch) continue;
                        const int old = slot_block[q];
                        if (old >= 0 && old < blocks && slot_state[(size_t)q * sst_ld + 1] > 0) {
                            slot_state[(size_t)q * sst_ld + 1] = kv_heat_down(slot_state[(size_t)q * sst_ld + 1]);
                            continue;
                        }
                        victim = q;
                        break;
                    }
                }
                if (victim < 0) { overflow = true; break; }
                const int q = victim;
                const int old = slot_block[q];
                if constexpr (K3) { if (old < 0) ++s_occ_add; }   /* lever K3B (thread 0 alone here) */
                if (old >= 0 && old < blocks) res[old] = -1;
                slot_block[q] = b;
                slot_state[(size_t)q * sst_ld] = epoch;
                slot_state[(size_t)q * sst_ld + 1] = kv_heat_up(slot_state[(size_t)q * sst_ld + 1]);
                res[b] = q;
                miss_slot[k] = q;
                ++placed;
            }
            ctl[1] = hand;
            ctl[2] = placed;
            if (overflow) ctl[3] = 1;
            s_placed = placed;
        }
    }
    __syncthreads();
    KV_ST(9);

    /* Unplaced claims (still -2) revert to -1 so a later call may claim them. Every claim is named
     * by a selection entry, so the selection reaches all of them; the list is the shorter pass when
     * it holds every claim. */
    if (claims > 0) {
        if (s_distinct <= slots) {
            for (int k = tid; k < s_distinct; k += kThreads)
                if (res[miss_block[k]] == -2) res[miss_block[k]] = -1;
        } else {
            for (int q = 0; q < M; ++q) {
                int n = nsel[q];
                if (n < 0) n = 0;
                if (n > pitch) n = pitch;
                for (int i = tid; i < n; i += kThreads) {
                    const int b = sel[(size_t)q * pitch + i];
                    if ((unsigned)b >= (unsigned)blocks) continue;
                    if (res[b] == -2) res[b] = -1;
                }
            }
        }
    }
    __syncthreads();
    KV_ST(10);

    /* ---- 6. the copies, one block each, in miss order, in this launch ---- */
    /* One warp a miss, so every miss's host read is in flight at once: a 2 KiB copy from the
     * mirror is PCIe transactions at about 1 us each, and a decode launch has tens of misses.
     *
     * Four loads per thread before any store. A wave issues in order and a store waits on its
     * load, so `dst[i] = src[i]` at a stride of 32 would pay the read latency once per iteration;
     * the trip count is runtime, so the compiler cannot unroll it. A 2 KiB block is one full turn
     * of the group (128 vectors), so the common path never takes the tail. Four more VGPRs
     * (32 -> 36, no spill); the kernel runs one workgroup. `kv_v16` rather than `uint4` keeps
     * the loads apart from their stores. */
    const int placed = s_placed;
    const int lane = tid & 31;
    /* The NVMe KV tier (op kv_resolve_rows): a block's source is its row when the map names one. The
     * row's plane is layer-major by rows, so a row is `row * bbytes` into this layer's plane -- the
     * same expression as the mirror's block, one index apart. A launch without the tier passes a
     * null map, so this is today's address.
     *
     * STRICT (declared `strict` 1, the NOMIRROR form): a NEGATIVE `rows` says the mirror is not the
     * authority. A FINAL block with no row is then RUNG on the tier's doorbell (this file's "the NVMe
     * KV tier's doorbell"): the service thread fetches the block's extent into a free row and the copy
     * reads it, so the row is a cache entry, not a requirement. A miss the service cannot answer -- no
     * extent, a refused payload, no free row, or no answer within its bound -- keeps the old refusal:
     * the copy is skipped and ctl[13] latches (the bell header's word 1 naming the block), so the
     * engine fails the step by name instead of serving bytes the store does not hold.
     *
     * NOT FINAL (the optional `fin` map, u8 [blocks]): a ROW ALWAYS WINS -- a block the map names a
     * row for is copied from it exactly as today, final or not (the step's own partial tail block is
     * reserved and stored into its row every step, and its bytes are the freshest there). Finality
     * decides ONLY a block with NO row under STRICT: NOT FINAL -> the block this step never
     * completed, its bytes belong to the ring and the pass's mask (the tier's ensure() answers a
     * cache event), so the copy is skipped and nothing latches; FINAL -> the strict refusal. Without
     * `fin` (an older host, or the mirror) the launch is today's, byte for byte. */
    const int  rn = rows < 0 ? -rows : rows;
    const bool strict = rows < 0;
    /* One branch a placed block; reads one host byte (the tier's pinned map). */
    const bool has_fin = strict && fin != nullptr;
    auto kv_not_final = [&](int b) -> bool { return has_fin && fin[b] == 0; };
    auto kv_src = [&](int b) -> const uint8_t* {
        const int r = rowmap ? rowmap[b] : -1;
        if (r >= 0 && r < rn) return plane + (size_t)r * bbytes;
        return strict ? nullptr : host + (size_t)b * bbytes;
    };
    /* S3: STRICT and no row -- ring the tier's doorbell for a FINAL block (lane 0 asks, the warp
     * takes the answer) and use the row the service filled; -1 keeps the strict refusal. */
    auto kv_bell_row = [&](int b) -> int {
        int row = -1;
        if (lane == 0) {
            const int slot = atomicAdd(&s_bell, 1);
            row = kv_bell_ask(fin, blocks, slot, b);
        }
        return __shfl(row, 0, 32);
    };
    if (bbytes >= 16 && bbytes % 16 == 0) {
        const int vec = bbytes / 16;
        for (int k = tid >> 5; k < placed; k += kThreads / 32) {
            const int b = miss_block[k];
            const uint8_t* s8 = kv_src(b);
            if (!s8) {                       /* STRICT and no row */
                if (kv_not_final(b)) continue;   /* NOT FINAL: the ring's bytes, no copy, no latch */
                const int row = kv_bell_row(b);  /* S3: the service fetches the extent into a row */
                if (row < 0) {                   /* no extent / refused / no room / no answer */
                    if (lane == 0) { kv_bell_refuse(fin, blocks, b, ctl); ctl[13] = 1; }   /* FINAL: the strict refusal */
                    continue;
                }
                s8 = plane + (size_t)row * bbytes;
            }
            const kv_v16* __restrict__ const src = (const kv_v16*)s8;
            kv_v16* __restrict__ const dst = (kv_v16*)cache + (size_t)miss_slot[k] * vec;
            int i = lane;
            for (; i + 96 < vec; i += 128) {
                const kv_v16 a = src[i], b = src[i + 32], c = src[i + 64], d = src[i + 96];
                dst[i] = a;
                dst[i + 32] = b;
                dst[i + 64] = c;
                dst[i + 96] = d;
            }
            /* A block that is not a whole number of four-wide turns finishes one vector at a time. */
            for (; i < vec; i += 32) dst[i] = src[i];
        }
    } else {
        for (int k = tid >> 5; k < placed; k += kThreads / 32) {
            const int b = miss_block[k];
            const uint8_t* src = kv_src(b);
            if (!src) {                      /* STRICT and no row */
                if (kv_not_final(b)) continue;   /* NOT FINAL: the ring's bytes, no copy, no latch */
                const int row = kv_bell_row(b);  /* S3: the service fetches the extent into a row */
                if (row < 0) {                   /* no extent / refused / no room / no answer */
                    if (lane == 0) { kv_bell_refuse(fin, blocks, b, ctl); ctl[13] = 1; }   /* FINAL: the strict refusal */
                    continue;
                }
                src = plane + (size_t)row * bbytes;
            }
            uint8_t* const dst = cache + (size_t)miss_slot[k] * bbytes;
            for (int i = lane; i < bbytes; i += 32) dst[i] = src[i];
        }
    }

    KV_STB(11);
    /* ---- 7. the rewrite: every valid entry becomes the slot holding its block ---- */
    /* lever KVW (Kvw): kv_rewrite_kernel runs it, in a launch of its own after this one */
    if constexpr (Kvw) {
    } else
    if constexpr (Erw) {
        /* lever KVE: the lookup launch rewrote every entry whose lookup read a slot (its cache value >= 0); here only the entries of
         * a row's valid range whose cache holds no slot -- an absent / claimed block (the map's slot now, or 0 for an overflowed
         * claim) or an id outside the id space (its cache value is not this call's: the lookup skipped it, and so does this) */
        const int E = M * pitch;
        const int32_t* const gent = kv_kvm_base(miss_slot, slots) + E;
        for (int base = tid; base < E; base += kThreads * kFlatU) {
            int gv[kFlatU];
#pragma unroll
            for (int u = 0; u < kFlatU; ++u) {
                const int e = base + u * kThreads;
                gv[u] = 0;
                if (e >= E) continue;
                const int q = (int)((unsigned)e / (unsigned)pitch), i = e - q * pitch;
                int n = nsel[q];
                if (n < 0) n = 0;
                if (n > pitch) n = pitch;
                gv[u] = i < n ? gent[e] : 0;
            }
#pragma unroll
            for (int u = 0; u < kFlatU; ++u) {
                if (gv[u] >= 0) continue;
                const int e = base + u * kThreads;
                const int b = sel[e];
                if ((unsigned)b >= (unsigned)blocks) continue;
                const int sv = res[b];
                sel[e] = sv >= 0 ? sv : 0;
            }
        }
    } else
    if constexpr (Flat) {
        /* fn4 kvs_flat: the same rewrite over the flat entry space, kFlatU entries a thread in flight (each entry is its own
         * thread's: sel[e] is read and written by one thread, as below). */
        const int E = M * pitch;
        /* lever KVM: the entry cache the lookup launch wrote (kv_kvm_base: past its claim list) */
        const int32_t* const gent = Pre ? kv_kvm_base(miss_slot, slots) + E : nullptr;
        for (int base = tid; base < E; base += kThreads * kFlatU) {
            int bb[kFlatU], sv[kFlatU];
#pragma unroll
            for (int u = 0; u < kFlatU; ++u) bb[u] = kv_flat_block(sel, nsel, base + u * kThreads, E, pitch, blocks);
#pragma unroll
            for (int u = 0; u < kFlatU; ++u) {
                sv[u] = -1;
                if (bb[u] < 0) continue;
                int s = Pre ? gent[base + u * kThreads] : ecache > 0 ? s_ent[base + u * kThreads] : -1;
                if (s < 0) s = res[bb[u]];
                sv[u] = s;
            }
#pragma unroll
            for (int u = 0; u < kFlatU; ++u)
                if (bb[u] >= 0) sel[base + u * kThreads] = sv[u] >= 0 ? sv[u] : 0;
        }
    } else {
    for (int q = 0; q < M; ++q) {
        int n = nsel[q];
        if (n < 0) n = 0;
        if (n > pitch) n = pitch;
        for (int i = tid; i < n; i += kThreads) {
            const size_t e = (size_t)q * pitch + i;
            const int b = sel[e];
            if ((unsigned)b >= (unsigned)blocks) continue;
            /* A hit's slot is the one step 2 read; for an entry absent then, only the map knows where the
             * sweep placed it. */
            int s = ecache > 0 ? s_ent[e] : -1;
            if (s < 0) s = res[b];
            sel[e] = s >= 0 ? s : 0;
        }
    }
    }

    KV_STB(12);
    /* The union: the distinct slots this call hit or filled, plus the claims it could not place. */
    if (tid == 0) {
        const int placed = s_placed;
        const int uni = s_hits + s_distinct;
        if (uni > ctl[10]) ctl[10] = uni;
        if (placed > ctl[11]) ctl[11] = placed;
        /* The depth the claim list had to hold. */
        if (s_distinct > ctl[12]) ctl[12] = s_distinct;
        uint64_t* const ctr = (uint64_t*)(ctl + 4);
        ctr[0] += (uint64_t)placed;
        ctr[1] += (uint64_t)s_lookups;
        ctr[2] += 1u;
        ctl[0] = epoch;
        /* lever K3B: the layer's occupied slots after this call's placements */
        if constexpr (K3) { if (s_occ_add != 0) *occ = s_occ0 + s_occ_add; }
        if constexpr (Stamp) {
            kst[13] = kv_now();
            kst[16] = (unsigned long long)s_distinct; kst[17] = (unsigned long long)s_nmiss;
            kst[18] = (unsigned long long)s_placed;   kst[19] = (unsigned long long)s_hits;
            kst[20] = (unsigned long long)s_free;     kst[21] = (unsigned long long)s_kc;
            kst[22] = (unsigned long long)s_vser;     kst[23] = (unsigned long long)s_lookups;
        }
    }
}
#undef KV_ST
#undef KV_STB

}  // namespace

/* `sel`         [M][sel_pitch]     i32, block ids in, ring slots out
 * `nsel`        [M]                i32, valid entries of each row
 * `res`         [blocks]           i32, block -> slot, -1 absent, -2 claimed by this call
 * `slot_block`  [slots]            i32, slot -> block, -1 free
 * `slot_state`  [slots][sst_ld]    i32, [s][0] epoch of last use, [s][1] two-bit heat counter
 * `ctl`         [16]               i32, [0] epoch, [1] hand, [2] placed, [3] overflow, u64 from [4]; lever K3B: [16 + layer + 1],
 *                                  the last word this layer's occupied slots (the shim passes its address as `occ`)
 * `host`        [blocks][bbytes]   u8, the layer's host mirror
 * `cache`       [slots][bbytes]    u8, the layer's device ring
 * `miss_block`, `miss_slot`        the row scratch, `next_pow2(slots)` ids then `slots` slots
 * `cap`                            the claim list's capacity, from kv_claim_cap
 * `ecache`                         the entry cache's capacity in ints: `M * sel_pitch`, or 0 when
 *                                  the claim list leaves no room for it (header, "the entry cache")
 *
 * The two planes are addressed by `bbytes` alone, so the shim has already checked that each
 * block's row pitch in bytes is exactly `block_bytes` and that its trailing extents fill it. */
/* Qwen loop round 53 (QUEUE Q105, bench only): r4d_kv_stamp_set(1) = the stamped instances (kv_resolve_kernel<.., true>),
 * which write 24 u64 past the row scratch's victim list (the caller's scratch must hold r4d_rad_kv_resolve_scratch + 256 B). */
static std::atomic<int> g_kv_stamp{0};
extern "C" int r4d_kv_stamp_set(int on) {
    if (on < 0 || on > 1) return -1;
    g_kv_stamp.store(on, std::memory_order_relaxed);
    return 1;
}

/* One instance of kv_resolve_kernel<Flat, Stamp, Fix, Pre, Crf, Kvw> on the shim's operands. Pre (lever KVM): kv_lookup_kernel
 * first, on enough workgroups for kKvmU entries a thread, then the one-workgroup kernel without its LDS entry cache. Kvw (lever
 * KVW, with Pre): then kv_rewrite_kernel on the lookup launch's grid (step 7). Erw (lever KVE, with Pre): kv_lookup_kernel<true> rewrites
 * the entries that read a slot, the one-workgroup kernel's step 7 the rest. */
template <bool Flat, bool Stamp, bool Fix, bool Pre = false, bool Crf = false, bool Kvw = false, bool Erw = false, int Kq = 0>
static int kv_resolve_emit_t(long sel, long nsel, long res, long slot_block, long slot_state, long ctl, long host, long cache,
                             long miss_block, long miss_slot, int M, int blocks, int slots, int pitch, int bbytes, int sst_ld,
                             int cap, int ecache, int vic, int32_t* occ, long plane, long rowmap, long fin,
                             int rows, RadStream stream) {
    long long g = 1;
    if constexpr (Pre) {
        const long long E = (long long)M * pitch;
        g = (E + (long long)kKvmThreads * kKvmU - 1) / ((long long)kKvmThreads * kKvmU);
        if (g < 1) g = 1;
        if (g > 1024) g = 1024;
        typedef typename std::conditional<Erw, int32_t*, const int32_t*>::type sel_t;
        const int rc = R4D_EMIT(stream, kv_lookup_kernel<Erw>, dim3((unsigned)g), dim3(kKvmThreads), 0,
                                (sel_t)sel, (const int32_t*)nsel, (int32_t*)res, (int32_t*)slot_state,
                                (int32_t*)ctl, (int32_t*)miss_slot, M, blocks, slots, pitch, sst_ld, cap);
        if (rc != RAD_OK) return rc;
        ecache = 0;
    }
    int rc;
    if constexpr (Kq == 0) {
    (void)occ;
    rc = R4D_EMIT(stream, (kv_resolve_kernel<Flat, Stamp, Fix, Pre, Crf, Kvw, Erw>), dim3(1), dim3(kThreads),
                            (uint32_t)(cap + ecache) * sizeof(int),
                            (int32_t*)sel, (const int32_t*)nsel, (int32_t*)res, (int32_t*)slot_block,
                            (int32_t*)slot_state, (int32_t*)ctl, (const uint8_t*)host, (uint8_t*)cache,
                            (int32_t*)miss_block, (int32_t*)miss_slot, M, blocks, slots, pitch,
                            bbytes, sst_ld, cap, ecache, vic, (const uint8_t*)plane, (const int32_t*)rowmap,
                            (const uint8_t*)fin, rows);
    } else {
    /* levers K3B / K4A: their instance, the occupancy word (K3B; null under K4A alone) as the trailing argument */
    rc = R4D_EMIT(stream, (kv_resolve_kernel<Flat, Stamp, Fix, Pre, Crf, Kvw, Erw, Kq, int32_t*>), dim3(1), dim3(kThreads),
                  (uint32_t)(cap + ecache) * sizeof(int),
                  (int32_t*)sel, (const int32_t*)nsel, (int32_t*)res, (int32_t*)slot_block,
                  (int32_t*)slot_state, (int32_t*)ctl, (const uint8_t*)host, (uint8_t*)cache,
                  (int32_t*)miss_block, (int32_t*)miss_slot, M, blocks, slots, pitch,
                  bbytes, sst_ld, cap, ecache, vic, (const uint8_t*)plane, (const int32_t*)rowmap,
                  (const uint8_t*)fin, rows, occ);
    }
    if constexpr (Kvw) {
        if (rc != RAD_OK) return rc;
        return R4D_EMIT(stream, kv_rewrite_kernel, dim3((unsigned)g), dim3(kKvmThreads), 0,
                        (int32_t*)sel, (const int32_t*)nsel, (const int32_t*)res, (const int32_t*)miss_slot,
                        M, blocks, slots, pitch);
    }
    return rc;
}

template <int Kq>
static int r4d_kv_resolve_emit_k(long sel, long nsel, long res, long slot_block, long slot_state,
                               long ctl, long host, long cache, long miss_block, long miss_slot,
                               int M, int blocks, int slots, int pitch, int bbytes, int sst_ld,
                               int vic, int flat, int fix, bool kvm, bool kvw, bool erw, int32_t* occ,
                               long plane, long rowmap, long fin, int rows, RadStream stream) {
    if (!sel || !nsel || !res || !slot_block || !slot_state || !ctl || !host || !cache ||
        !miss_block || !miss_slot)
        return R4D_NO(RAD_E_INVAL);
    if (M <= 0 || blocks <= 0 || slots <= 0 || pitch <= 0 || bbytes <= 0 || sst_ld < 2)
        return R4D_NO(RAD_E_SHAPE);
    /* A workgroup with no LDS room for one id cannot run the op: a shape the caller cannot satisfy,
     * so refuse. */
    int room = 0;
    const int cap = kv_claim_cap(M, pitch, &room);
    if (cap < 1) return R4D_NO(RAD_E_SHAPE);
    /* The entry cache, one int an entry, while it fits beside the claim list: a decode launch caches
     * its 513, a wide prefill does not and step 7 reads the map. */
    const long long entries = (long long)M * pitch;
    const int ecache = entries <= (long long)(room - cap) ? (int)entries : 0;
    /* fn4 kvs_flat: steps 2 and 7 over the flat entry space (the kernel's note at kv_flat_block), 32-bit entry indices:
     * a launch whose M * pitch passes them keeps the row loops (none does: max_tok x 513) */
    const bool fl = flat && entries + (long long)kThreads * kFlatU <= (long long)INT32_MAX;
    const bool stamp = g_kv_stamp.load(std::memory_order_relaxed) != 0;
    /* fn4 kvs_fix (lever KVX): kv_resolve_kernel<.., .., true>; 2 (lever CRF) = <.., .., true, .., true> (4b's rotations as one
     * walk each, kv_rot_fused) -- only where 4b runs at all (kvs_vic on; elsewhere kvs_fix 1's instance, which 2 equals there) */
    const bool fx = fix != 0;
    const bool cr = fix >= 2 && vic != 0;
#define KV_EMIT_(F, S, X, C) return kv_resolve_emit_t<F, S, X, false, C, false, false, Kq>(sel, nsel, res, slot_block, slot_state, \
                                                                       ctl, host, \
                                                                       cache, miss_block, miss_slot, M, blocks, slots, pitch, \
                                                                       bbytes, sst_ld, cap, ecache, vic, occ, plane, rowmap, fin, \
                                                                       rows, stream)
#define KV_EMIT_KVM_(S, X, C, W) return kv_resolve_emit_t<true, S, X, true, C, W, false, Kq>(sel, nsel, res, slot_block, \
                                                                               slot_state, ctl, \
                                                                               host, cache, miss_block, miss_slot, M, blocks, \
                                                                               slots, pitch, bbytes, sst_ld, cap, ecache, vic, \
                                                                               occ, plane, rowmap, fin, rows, stream)
    /* lever KVM (kvs_flat 2; the shim checked its rows and scratch): the lookup launch, then the one-workgroup kernel; lever KVW
     * (kvs_flat 3 on KVM's launches): + the rewrite launch, the one-workgroup kernel without step 7; lever KVE (kvs_flat 4): the
     * lookup launch rewrites the entries that read a slot, the one-workgroup kernel's step 7 the rest */
#define KV_EMIT_KVE_(S, X, C) return kv_resolve_emit_t<true, S, X, true, C, false, true, Kq>(sel, nsel, res, slot_block, \
                                                                                 slot_state, ctl, \
                                                                                 host, cache, miss_block, miss_slot, M, blocks, \
                                                                                 slots, pitch, bbytes, sst_ld, cap, ecache, vic, \
                                                                                 occ, plane, rowmap, fin, rows, stream)
    if (kvm && fl && erw) {
        if (stamp) {
            if (cr) KV_EMIT_KVE_(true, true, true);
            if (fx) KV_EMIT_KVE_(true, true, false);
            KV_EMIT_KVE_(true, false, false);
        }
        if (cr) KV_EMIT_KVE_(false, true, true);
        if (fx) KV_EMIT_KVE_(false, true, false);
        KV_EMIT_KVE_(false, false, false);
    }
#undef KV_EMIT_KVE_
    if (kvm && fl && kvw) {
        if (stamp) {
            if (cr) KV_EMIT_KVM_(true, true, true, true);
            if (fx) KV_EMIT_KVM_(true, true, false, true);
            KV_EMIT_KVM_(true, false, false, true);
        }
        if (cr) KV_EMIT_KVM_(false, true, true, true);
        if (fx) KV_EMIT_KVM_(false, true, false, true);
        KV_EMIT_KVM_(false, false, false, true);
    }
    if (kvm && fl) {
        if (stamp) {
            if (cr) KV_EMIT_KVM_(true, true, true, false);
            if (fx) KV_EMIT_KVM_(true, true, false, false);
            KV_EMIT_KVM_(true, false, false, false);
        }
        if (cr) KV_EMIT_KVM_(false, true, true, false);
        if (fx) KV_EMIT_KVM_(false, true, false, false);
        KV_EMIT_KVM_(false, false, false, false);
    }
#undef KV_EMIT_KVM_
    if (stamp) {
        if (cr) { if (fl) KV_EMIT_(true, true, true, true); KV_EMIT_(false, true, true, true); }
        if (fx) { if (fl) KV_EMIT_(true, true, true, false); KV_EMIT_(false, true, true, false); }
        if (fl) KV_EMIT_(true, true, false, false);
        KV_EMIT_(false, true, false, false);
    }
    if (cr) { if (fl) KV_EMIT_(true, false, true, true); KV_EMIT_(false, false, true, true); }
    if (fx) { if (fl) KV_EMIT_(true, false, true, false); KV_EMIT_(false, false, true, false); }
    if (fl) KV_EMIT_(true, false, false, false);
    KV_EMIT_(false, false, false, false);
#undef KV_EMIT_
}

/* levers K3B / K4A: `kq` picks the instance set (r4d_kv_resolve_emit_k<0> is today's); the host emulator's checking and mutation
 * sets (4 | ...) exist only there */
static int r4d_kv_resolve_emit(long sel, long nsel, long res, long slot_block, long slot_state,
                               long ctl, long host, long cache, long miss_block, long miss_slot,
                               int M, int blocks, int slots, int pitch, int bbytes, int sst_ld,
                               int vic, int flat, int fix, bool kvm, bool kvw, bool erw, int kq, int32_t* occ,
                               long plane, long rowmap, long fin, int rows, RadStream stream) {
#define KV_EMIT_K_(K) return r4d_kv_resolve_emit_k<K>(sel, nsel, res, slot_block, slot_state, ctl, host, cache, miss_block, \
                                                      miss_slot, M, blocks, slots, pitch, bbytes, sst_ld, vic, flat, fix, kvm, \
                                                      kvw, erw, occ, plane, rowmap, fin, rows, stream)
    switch (kq) {
    case 0: KV_EMIT_K_(0);
    case 1: KV_EMIT_K_(1);
    case 2: KV_EMIT_K_(2);
    case 3: KV_EMIT_K_(3);
#ifdef R4D_EMU_HOST
    case 5: KV_EMIT_K_(5);
    case 6: KV_EMIT_K_(6);
    case 7: KV_EMIT_K_(7);
    case 13: KV_EMIT_K_(13);
    case 15: KV_EMIT_K_(15);
    case 22: KV_EMIT_K_(22);
    case 23: KV_EMIT_K_(23);
#endif
    default: return R4D_NO(RAD_E_INVAL);
    }
#undef KV_EMIT_K_
}

/* ============================================================== the plugin ABI entry point */

enum { KR_SEL = 0, KR_NSEL = 1, KR_RES = 2, KR_SBLK = 3, KR_SST = 4, KR_CTL = 5, KR_HOST = 6,
       KR_CACHE = 7 };

/* Fan a byte extent into the shape's trailing elements: one block a row, dense, so the row pitch
 * in bytes and the product of the trailing extents' element bytes both equal `block_bytes`. */
static int r4d_kv_block_row_bytes(const RadTensor* t, long long* out) {
    long long acc = 1;
    for (unsigned d = 1; d < t->rank; ++d) acc *= t->shape[d];
    *out = acc * (long long)rad_dtype_bytes(t->dtype, 1);
    return t->stride[0] * (long long)rad_dtype_bytes(t->dtype, 1) == *out ? RAD_OK : RAD_E_STRIDE;
}

/* fn4 kvs_vic (16.11.2026, qwen/KV-STREAM-EXACT.md; RADIANCE_FN4_KVS_VIC, rad_fn4_switch("kvs_vic")): 1 = step 4's victims
 * by compaction (4a / 4b), 0 = thread 0's serial scan and sweep. The same victims either way (the placement is libref's).
 * A launch parameter `vic` overrides it (r4d_selftest). -1 until the environment is read. */
static std::atomic<int> g_kv_vic{-1};
static int kv_vic(const RadArgs* a) {
    int v = g_kv_vic.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_KVS_VIC");
        const int on = (e && *e && std::atoi(e) > 0) ? 1 : 0;
        int want = -1;
        g_kv_vic.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_kv_vic.load(std::memory_order_relaxed);
    }
    return (int)r4d_geti_or(a, "vic", v) ? 1 : 0;
}
extern "C" int r4d_kv_vic_set(int on) {
    if (on < 0 || on > 1) return -1;
    g_kv_vic.store(on, std::memory_order_relaxed);
    return 1;
}

/* fn4 kvs_flat (Qwen loop round 52, QUEUE Q101; RADIANCE_FN4_KVS_FLAT, rad_fn4_switch("kvs_flat")): 1 = steps 2 and 7 over
 * the flat entry space (kv_resolve_kernel<true>), 0 = today's row loops. The same placement, maps, counters and rewritten
 * selection either way (libref's). A launch parameter `flat` overrides it (the host emulator's tests). */
/* Lever KVM (Qwen loop round 66): 2 = kvs_flat 1's form with step 2 in a launch of its own on many workgroups
 * (kv_lookup_kernel), where the row scratch holds its claim list and entry cache -- r4d_rad_kv_resolve_scratch sizes them when
 * the value at declare is 2 (RADIANCE_FN4_KVS_FLAT=2, or the launch parameter) -- and the launch has kKvmMinRows..kKvmMaxRows
 * rows; elsewhere 2 runs kvs_flat 1's form. Env and launch values above 2 read as 2 (they read as 1 before round 66).
 * Lever KVW (Qwen loop round 68): 3 = 2 with step 7 in a launch of its own on the lookup launch's grid (kv_rewrite_kernel) at
 * kKvwMinRows rows or more (`kvw_min`, a test-only launch parameter, lowers it), 2's two launches below; the same scratch as 2
 * (RADIANCE_FN4_KVS_FLAT=3 at declare sizes it too); where 2 runs kvs_flat 1's form, so does 3.
 * Lever KVE (Qwen loop round 68): 4 = 2 with the lookup launch (kv_lookup_kernel<true>) rewriting each entry whose lookup read a slot,
 * and the one-workgroup kernel's step 7 only the others (at a call with few misses: one cache read an entry instead of the dependent
 * sel -> cache / map -> sel chain); the same scratch as 2; where 2 runs kvs_flat 1's form, so does 4. Env and launch values above 4
 * read as 4 (they read as 2 before round 68). */
static std::atomic<int> g_kv_flat{-1};
static int kv_flat(const RadArgs* a) {
    int v = g_kv_flat.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_KVS_FLAT");
        const int x = (e && *e) ? std::atoi(e) : 0;
        const int on = x <= 0 ? 0 : x >= 4 ? 4 : x;
        int want = -1;
        g_kv_flat.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_kv_flat.load(std::memory_order_relaxed);
    }
    const long long f = r4d_geti_or(a, "flat", v);
    return f <= 0 ? 0 : f >= 4 ? 4 : (int)f;
}
extern "C" int r4d_kv_flat_set(int on) {
    if (on < 0 || on > 4) return -1;
    g_kv_flat.store(on, std::memory_order_relaxed);
    return 1;
}

/* fn4 kvs_fix (Qwen loop round 54, QUEUE Q105, lever KVX; RADIANCE_FN4_KVS_FIX, rad_fn4_switch("kvs_fix")): 1 = the passes over
 * every ring slot cut to one (kv_resolve_kernel<.., .., true>: 3b's pass also counts 4b's unstamped slots and largest heat; 4b's
 * CLOCK rotations stop near the hand), 0 = today. The same placement, maps, counters and rewritten selection either way. A launch
 * parameter `fix` overrides it (the host emulator's tests). Lever CRF (Qwen loop round 67): 2 = 1 with each 4b rotation's list
 * and heat halving in one walk (kv_rot_fused); env and launch values above 2 read as 2 (they read as 1 before round 67). */
static std::atomic<int> g_kv_fix{-1};
static int kv_fix(const RadArgs* a) {
    int v = g_kv_fix.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_KVS_FIX");
        const int x = (e && *e) ? std::atoi(e) : 0;
        const int on = x <= 0 ? 0 : x >= 2 ? 2 : 1;
        int want = -1;
        g_kv_fix.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_kv_fix.load(std::memory_order_relaxed);
    }
    const long long f = r4d_geti_or(a, "fix", v);
    return f <= 0 ? 0 : f >= 2 ? 2 : 1;
}
extern "C" int r4d_kv_fix_set(int on) {
    if (on < 0 || on > 2) return -1;
    g_kv_fix.store(on, std::memory_order_relaxed);
    return 1;
}

/* Lever K4A (qwen-cstruct LOG [K3B], 02.12.2026; RADIANCE_FN4_KVS_K4A=1 at start, a start-time knob; unset / 0 = today, byte for
 * byte): kvs_vic's step 4a free list only up to the call's miss count (kv_resolve_kernel's header, "Levers K3B and K4A"). A
 * launch parameter `k4a` overrides it (the host emulator's tests). -1 until the environment is read. Lever K3B has no switch of
 * its own here: the shim takes it when the plugin hands `ctl` with the layer's occupancy word (RADIANCE_FN4_KVS_K3B=1 at start
 * makes the core keep the words and the plugin pass them). */
static std::atomic<int> g_kv_k4a{-1};
static int kv_k4a(const RadArgs* a) {
    int v = g_kv_k4a.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_KVS_K4A");
        const int on = (e && *e && std::atoi(e) > 0) ? 1 : 0;
        int want = -1;
        g_kv_k4a.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_kv_k4a.load(std::memory_order_relaxed);
    }
    return r4d_geti_or(a, "k4a", v) > 0 ? 1 : 0;
}

/* The shared body of the two resolve forms: today's operands and validation, plus the NVMe KV tier's
 * row plane (a byte operand of `plane_rows` rows, this layer's), its i32 row map and its optional u8
 * finality map -- 0 / 0 / 0 / 0 when there is no tier, which is a launch whose copy reads the host
 * mirror as today. */
static int kv_resolve_entry(const RadArgs* a, RadStream stream, long plane, long rowmap, long fin,
                            int plane_rows) {
    /* `strict` 1 (the NOMIRROR rows form, arch/common/rad_arch.h): a block with no row is refused
     * (ctl[13]) instead of copied from a mirror that may not exist. Passed to the kernel as a
     * NEGATIVE plane_rows (see kv_resolve_kernel's kv_src), and it relaxes the `host` operand's
     * shape check: under strict that operand is never read, and a start without a mirror passes the
     * row plane there instead of an id-space mirror. */
    const bool strict = r4d_geti_or(a, "strict", 0) > 0;
    const RadTensor* se = r4d_opt(a, KR_SEL);
    const RadTensor* ns = r4d_opt(a, KR_NSEL);
    const RadTensor* re = r4d_opt(a, KR_RES);
    const RadTensor* sb = r4d_opt(a, KR_SBLK);
    const RadTensor* st = r4d_opt(a, KR_SST);
    const RadTensor* ct = r4d_opt(a, KR_CTL);
    const RadTensor* ho = r4d_opt(a, KR_HOST);
    const RadTensor* ca = r4d_opt(a, KR_CACHE);
    if (!se || !ns || !re || !sb || !st || !ct || !ho || !ca)
        return R4D_NO(RAD_E_INVAL);

    /* `M` is ranged, so the geometry carries the band's ceiling (max_tok), not this launch's rows: the
     * row count is `sel`'s extent, and `M` the ceiling it may not pass. */
    const long long band  = r4d_geti_or(a, "M", 0);
    const long long M     = se->shape[0];
    const long long blocks = r4d_geti_or(a, "blocks", 0);
    /* The ring depth is `slot_block`'s: the pool is planned after declare, so a ring --kv-resident
     * sized smaller arrives shorter than the declared `slots`, its ceiling. */
    const long long slots_decl = r4d_geti_or(a, "slots", 0);
    const long long slots = sb->shape[0];
    /* The row pitch is `sel`'s too: one different from the geometry would rewrite a row into its
     * neighbour. */
    const long long declared_pitch = r4d_geti_or(a, "sel_pitch", 0);
    const long long pitch = r4d_row_pitch(se);
    const long long bbytes = r4d_geti_or(a, "block_bytes", 0);
    if (M <= 0 || blocks <= 0 || slots <= 0 || slots > slots_decl || pitch <= 0 || bbytes <= 0)
        return R4D_NO(RAD_E_SHAPE);
    if (M > INT32_MAX || blocks > INT32_MAX || slots > INT32_MAX || pitch > INT32_MAX ||
        bbytes > INT32_MAX)
        return R4D_NO(RAD_E_SHAPE);
    /* A launch above the band was resolved against constraints it does not satisfy. */
    if (band > 0 && M > band) return R4D_NO(RAD_E_SHAPE);
    if (declared_pitch > 0 && pitch != declared_pitch) return R4D_NO(RAD_E_STRIDE);

    /* The maps and counts are one format: i32, dense. */
    const RadTensor* state[] = { se, ns, re, sb, st, ct };
    for (const RadTensor* t : state)
        if (t->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    if (se->rank != 2 || st->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (se->stride[1] != 1) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(ns) < M || ns->stride[0] != 1) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(re) < blocks || re->stride[0] != 1) return R4D_NO(RAD_E_SHAPE);
    if (sb->stride[0] != 1) return R4D_NO(RAD_E_SHAPE);
    if (st->shape[0] < slots || st->stride[1] != 1 || st->stride[0] < 2)
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(ct) < 16 || ct->stride[0] != 1) return R4D_NO(RAD_E_SHAPE);
    if (ho->rank < 2 || ca->rank < 2) return R4D_NO(RAD_E_SHAPE);
    /* STRICT: `host` is not the mirror and is never read; the row plane is the copy's source and its
     * length is what the launch checks against `rows`. */
    if (strict) { if (!plane || plane_rows <= 0) return R4D_NO(RAD_E_SHAPE); }
    else if (ho->shape[0] < blocks) return R4D_NO(RAD_E_SHAPE);
    if (ca->shape[0] < slots) return R4D_NO(RAD_E_SHAPE);

    /* The mirror's row and the pool's slot are both `block_bytes`. The pool is a KV group's cache, so
     * its dtype is the cache layout's; only its byte pitch is fixed. */
    long long hdense = 0, pdense = 0;
    if (r4d_kv_block_row_bytes(ho, &hdense) != RAD_OK || hdense != bbytes)
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_kv_block_row_bytes(ca, &pdense) != RAD_OK || pdense != bbytes)
        return R4D_NO(RAD_E_STRIDE);
    /* The counters are read as u64 in an i32 block. */
    if (((uintptr_t)ct->data & 7u) != 0) return R4D_NO(RAD_E_STRIDE);

    /* The row's scratch: `nlist` ids (the miss list, a power of two when a wide launch sorts there),
     * then `slots` slots. */
    const int64_t nlist = kv_pow2ceil(slots);
    /* + `slots` ids for fn4 kvs_vic's victim lists (the third part, after miss_slot) */
    const long long need = (nlist + 2LL * slots) * 4;
    if (!a->scratch || a->scratch_bytes < need) return R4D_NO(RAD_E_INVAL);
    int32_t* const miss_block = (int32_t*)a->scratch;
    int32_t* const miss_slot = (int32_t*)((char*)a->scratch + nlist * 4);

    /* lever KVM (kvs_flat 2; lever KVW = 3 on the same launches): its rows, and its claim list + entry cache (2 x M x pitch ids) in the scratch past the stamp
     * area -- the address kv_kvm_base computes on the card from miss_slot */
    const int fl = kv_flat(a);
    bool kvm = false;
    /* `kvm_min`: a launch parameter only the host emulator's fixtures pass (their calls have a few rows) */
    const long long kmin = r4d_geti_or(a, "kvm_min", kKvmMinRows);
    if (fl >= 2 && M >= kmin && M <= kKvmMaxRows && M * pitch <= (long long)INT32_MAX / 4) {
        const uintptr_t st0 = ((uintptr_t)(miss_slot + 2LL * slots) + 7u) & ~(uintptr_t)7u;
        const uintptr_t end = st0 + 256 + (uintptr_t)(2LL * M * pitch * 4);
        kvm = end <= (uintptr_t)a->scratch + (uintptr_t)a->scratch_bytes;
    }

    /* lever K3B: `ctl` longer than its 16 words carries this layer's occupancy word as its LAST word (arch/common/rad_arch.h
     * kv_resolve_issue passes 16 + layer + 1 words when the core keeps them, core/kvstream/mirror.h); 16 words = today */
    const long long ctn = r4d_numel(ct);
    int32_t* const occ = ctn > 16 ? (int32_t*)(uintptr_t)r4d_addr(ct) + (ctn - 1) : nullptr;
    int kq = (occ ? 1 : 0) | (kv_k4a(a) ? 2 : 0);
#ifdef R4D_EMU_HOST
    /* tests/r4d_emu/test_kvk3b.cpp: 4 = the checking instance, 8 / 16 = its mutations (r4d_kv_resolve_emit's list) */
    kq |= (int)r4d_geti_or(a, "kvchk", 0);
#endif
    /* `plane`, `rowmap`, `fin` and `plane_rows` are the tier's form's operands: 0 from
     * r4d_rad_kv_resolve (today's source, the host mirror), the row plane, row map and optional
     * finality map from r4d_rad_kv_resolve_rows. */
    return r4d_kv_resolve_emit(r4d_addr(se), r4d_addr(ns), r4d_addr(re), r4d_addr(sb),
                               r4d_addr(st), r4d_addr(ct), r4d_addr(ho), r4d_addr(ca),
                               (long)(uintptr_t)miss_block, (long)(uintptr_t)miss_slot,
                               (int)M, (int)blocks, (int)slots, (int)pitch, (int)bbytes,
                               (int)st->stride[0], kv_vic(a), fl, kv_fix(a), kvm,
                               kvm && fl == 3 && M >= r4d_geti_or(a, "kvw_min", kKvwMinRows), kvm && fl == 4, kq, occ,
                               plane, rowmap, fin, strict ? -plane_rows : plane_rows, stream);
}

extern "C" int r4d_rad_kv_resolve(const RadArgs* a, RadStream stream) {
    return kv_resolve_entry(a, stream, 0, 0, 0, 0);
}

/* The tier's form (design 1206 S2, op kv_resolve_rows): `kv_resolve` with a block's bytes read from
 * its ROW when the row map names one (core/mem/kvnvmetier.h lays a layer's rows out block to block,
 * so the row's address is today's expression with the row in place of the block id) and from the host
 * mirror otherwise. Placement, maps, counters and the rewritten selection are the same launch's.
 * `final` (optional, u8 [blocks], 1 = the block's bytes are final) is the tier's finality map: under
 * STRICT a placed block with no row is refused only when it is FINAL; a block that is not final is a
 * cache event (the ring holds the pass's own bytes), so its copy is skipped and nothing latches.
 * Absent: the launch is today's, byte for byte. */
enum { KR_PLANE = 8, KR_ROWMAP = 9, KR_FINAL = 10 };

extern "C" int r4d_rad_kv_resolve_rows(const RadArgs* a, RadStream stream) {
    const RadTensor* pl = r4d_opt(a, KR_PLANE);
    const RadTensor* rm = r4d_opt(a, KR_ROWMAP);
    if (!pl || !rm) return R4D_NO(RAD_E_INVAL);
    const long long bbytes = r4d_geti_or(a, "block_bytes", 0);
    const long long blocks = r4d_geti_or(a, "blocks", 0);
    if (bbytes <= 0 || blocks <= 0) return R4D_NO(RAD_E_SHAPE);
    /* The map is the id space's: i32, dense, at least `blocks` long. A shorter one would read past it
     * for a selection this launch is allowed to make. */
    if (rm->dtype != RAD_I32 || r4d_numel(rm) < blocks || rm->stride[0] != 1)
        return R4D_NO(RAD_E_SHAPE);
    /* The finality map (optional): one byte a block over the same id space, dense -- a shorter one
     * would be read past for the same selection. */
    const RadTensor* fm = r4d_opt(a, KR_FINAL);
    if (fm && (fm->dtype != RAD_U8 || r4d_numel(fm) < blocks || fm->stride[0] != 1))
        return R4D_NO(RAD_E_SHAPE);
    /* The plane: one row a block of this layer, dense, as the mirror is -- the row's pitch in bytes is
     * `block_bytes` and its trailing extents fill it. */
    long long pdense = 0;
    if (pl->rank < 2 || r4d_kv_block_row_bytes(pl, &pdense) != RAD_OK || (long long)pdense != bbytes)
        return R4D_NO(RAD_E_STRIDE);
    if (pl->shape[0] <= 0 || pl->shape[0] > INT32_MAX) return R4D_NO(RAD_E_SHAPE);
    return kv_resolve_entry(a, stream, r4d_addr(pl), r4d_addr(rm),
                            fm ? r4d_addr(fm) : 0, (int)pl->shape[0]);
}

/* `next_pow2(slots)` block ids (a wide launch sorts its claims here), then `slots` slots, then `slots` ids of victim
 * list (fn4 kvs_vic). Lever KVM (kvs_flat 2 or 3 at declare): + the stamp area (256 B, 8-aligned) and 2 x min(M, kKvmMaxRows) x
 * sel_pitch ids for kv_lookup_kernel's claim list and entry cache; any other value: today's size. */
extern "C" int64_t r4d_rad_kv_resolve_scratch(const RadArgs* a) {
    const long long slots = r4d_geti_or(a, "slots", 0);
    if (slots <= 0 || slots > INT32_MAX) return 0;
    const long long base = (kv_pow2ceil(slots) + 2LL * slots) * 4;   /* + fn4 kvs_vic's victim list */
    if (kv_flat(a) < 2) return base;   /* lever KVM (2), KVW (3) and KVE (4): the same area */
    long long m = r4d_geti_or(a, "M", 0);
    const long long pitch = r4d_geti_or(a, "sel_pitch", 0);
    if (m > kKvmMaxRows) m = kKvmMaxRows;
    if (m < r4d_geti_or(a, "kvm_min", kKvmMinRows) || pitch <= 0 || m * pitch > (long long)INT32_MAX / 4) return base;
    return ((base + 7) / 8) * 8 + 256 + 2LL * m * pitch * 4;
}
