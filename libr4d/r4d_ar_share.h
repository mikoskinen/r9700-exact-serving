/* r4d_ar_share.h -- lever ARS (tp8 loop D189): the all-reduce family's instance keys under ONE shared bound, and the
 * all-gather's call view on such an instance. Host-only arithmetic (no HIP), so tests/r4d_ar_share_test.cpp holds the
 * served declares to it without a card.
 *
 * Today (r4d_ar_entry.hip, the cache) an instance is keyed {rank, world, dtype, bound} and owns 2 x world slots of its
 * largest message + flags + sequence counters + (not f32) a packed-wire copy; on the two-node DeepSeek form a rank holds
 * the 4,160 x 5,120 bf16 instance (~348 MiB) beside a handful of smaller ones (the MoE gather's, the drafter's
 * all-reduce, the indexer / candidate / sampler gathers in f32: the candidate layer's keep gather alone ~132 MiB).
 *
 * R4D_AR_SHARE=N (elements, start-time only; unset / 0 = today's keys): on a four-rank P2P world
 *   - a bf16 key of bound <= N takes the key {bf16, N};
 *   - an all_gather's f32 key of bound <= N / 2 (ar_gather_4rank's init only: the gather moves 16-byte words and its
 *     `dtype` only converts n_elem to bytes, r4d_ar_gather_Nrank.hip) takes {bf16, N}, its launches converting their
 *     element counts at the call (r4d_ar_gather_call_view);
 *   so every op it covers rides ONE instance (its slots, flags, sequence counters), which is what ops of one key do today:
 *   every collective rides one lane in program order on every rank (core/runtime/ctx.h, Ctx::lane1_ rule 1) and the
 *   parity is the launch's on the instance (r4d_ar_seq.h), so the double-buffer argument of the cache's comment holds
 *   across them. Other keys (world 2 / 3 / 8, host mailbox, fp16, f32 outside the gather) are untouched.
 *
 * Exact (rule A): the same kernels at the same grids fold the same words; only the scratch addresses and the slot stride
 * differ. Every launch decision that reads the slot (the two-shot's, the coded / fp8 forms' fit, the gather two-shot's
 * slot list) is a "fits" test that a slot of the op's own bound already passed for every message within that bound, so a
 * larger slot takes the same branch (R: r4d_ar_entry.hip ar_setup / plain_ar / sp_rows / moe_gather, r4d_ar_fp8.h).
 */
#ifndef R4D_AR_SHARE_H
#define R4D_AR_SHARE_H

#include <cstdlib>

/* The shared bound in elements of bf16, or 0 (off). Parsed once by the caller. */
static inline long long r4d_ar_share_parse(const char* e) {
    if (!e || !*e) return 0;
    char* end = nullptr;
    const long long v = std::strtoll(e, &end, 10);
    if (!end || *end != '\0' || v < 16) return 0;   /* a bound below one 16-byte word a rank is no bound */
    return v;
}

/* The key the cache uses for an op's {world, dtype, bound, host} under the shared bound N (0 = off): returns 1 when the
 * key moved. `gather` = the op is ar_gather_4rank's (its launches convert an f32 call on a bf16 instance). */
static inline int r4d_ar_share_map(long long N, int world, int host, int gather, int* dtype, long long* numel) {
    if (N <= 0 || host || world != 4 || !dtype || !numel || *numel <= 0) return 0;
    if (*dtype == 0 && *numel < N) { *numel = N; return 1; }
    if (*dtype == 0) return 0;                                 /* == N: already the key; > N: its own, as today */
    if (gather && *dtype == 2 && 2 * *numel <= N) { *dtype = 0; *numel = N; return 1; }
    return 0;
}

/* An all-gather call's view of its instance: element size, kernel dtype code and the bound in the CALL's elements. Today
 * (share off, or the call's elements are the instance's) it is the instance's own; a 4-byte call on a bf16 instance
 * (only R4D_AR_SHARE puts one there) counts 4-byte elements against the slot's bytes. */
static inline void r4d_ar_gather_call_view(int share_on, int inst_esize, int inst_dtype, long inst_max_numel, int x_bytes,
                                           int* esize, int* dtype, long* max_numel) {
    *esize = inst_esize;
    *dtype = inst_dtype;
    *max_numel = inst_max_numel;
    if (share_on && x_bytes == 4 && inst_esize == 2) {
        *esize = 4;
        *dtype = 2;
        *max_numel = inst_max_numel / 2;
    }
}

/* One instance's device bytes as build() allocates them (r4d_ar_entry.hip): 2 x world slots (2 at world 2) of the bound
 * rounded to 16 bytes, flags (one word per block and source rank at width + 2 x blocks), the sequence counters (2 x blocks
 * + 32 words) and, unless f32, the packed-wire copy (slot / 2 + slot / 16 + 4096). maxb = the flag array's capacity. */
static inline long long r4d_ar_inst_bytes(int world, int dtype, long long numel, int maxb) {
    const long long es = dtype == 2 ? 4 : 2;
    const long long slot = (numel * es + 15) / 16 * 16;
    const long long nslots = world == 2 ? 2 : 2LL * world;
    const long long flags = ((long long)maxb * (world == 2 ? 1 : world) + 2LL * maxb) * 4;
    const long long seq = (2LL * maxb + 32) * 4;
    const long long lp = dtype != 2 ? slot / 2 + slot / 16 + 4096 : 0;
    return nslots * slot + flags + seq + lp;
}


/* ---- lever ARS2 (tp8 loop D190): the shared instance at HALF a message a slot -------------------------------------------
 * R4D_AR_SHARE_SLOT=2 (with R4D_AR_SHARE): the shared bf16 instance's slot holds half of its bound's message. On the served
 * form every op on it needs at most that (the exact two-shot 2 x msg / 4, the rows reduce-scatter / gathers msg / 4 or less,
 * the f32 gathers <= 4,329,600 x 4 B) except mHC's streams gather (row 4 x 5120: a shard of ceil(rows / 4) x 20480 = the
 * whole message), which then runs as pieces of each rank's shard, one launch a piece (r4d_ar_rows_pieces). A raw gather moves
 * words: the same bytes land in the same places whatever the pieces. Unset / any other value: a full message a slot. */
static inline int r4d_ar_share_slot_parse(const char* e) { return (e && e[0] == '2' && e[1] == '\0') ? 2 : 1; }

/* build()'s slot bytes for `numel` elements of `esize` bytes at divisor `div` (1 or 2), 16-byte aligned. */
static inline long r4d_ar_slot_bytes(long long numel, int esize, int div) {
    long long b = numel * esize;
    if (div == 2) b = (b + 1) / 2;
    return (long)((b + 15) / 16 * 16);
}

/* A raw rows gather of `sg` 32-element groups a shard (2-byte elements: 64 B a group) on a slot of `slot_bytes`: the
 * fewest pieces that each fit, as even as whole groups allow; returns the piece count (0: not even one group fits) and
 * puts the groups a piece in *gp (the last piece may be shorter). */
static inline int r4d_ar_rows_pieces(long sg, long slot_bytes, long* gp) {
    const long gmax = slot_bytes / 64;
    if (sg <= 0 || gmax <= 0) { *gp = 0; return 0; }
    const long np = (sg + gmax - 1) / gmax;
    *gp = (sg + np - 1) / np;
    return (int)np;
}

/* ---- tp8 loop D193: R4D_AR_TRACE's level -----------------------------------------------------------------------------
 * '1...' = 1 (lever ARS's lines: one a build, one an op key the share moved, as since ea080915); '2...' = 2 (those + one
 * line a STEP of every build: each allocation split into the allocation, its zero fill + sync and its IPC export, the
 * publish barrier, each peer enable and the last barrier, with the card's free VRAM (hipMemGetInfo) after each and its
 * microseconds, + a summary that names the build's free-VRAM move by step); anything else = 0 (no line, no free read). */
static inline int r4d_ar_trace_parse(const char* e) {
    if (!e) return 0;
    return e[0] == '1' ? 1 : e[0] == '2' ? 2 : 0;
}

/* The free-VRAM move a device buffer of `bytes` makes when the reading counts whole 2-MiB units a buffer (ASSUMED of
 * hipMemGetInfo on amdgpu / KFD: its available figure subtracts each buffer's size aligned up to 2 MiB). D193's summary
 * sets the build's measured move against the sum of these over its buffers; the rest is what the build cost beyond them. */
static inline long long r4d_ar_units_2m(long long bytes) {
    const long long u = 2LL << 20;
    return bytes <= 0 ? 0 : (bytes + u - 1) / u * u;
}

#if defined(__HIPCC__) || defined(__HIP__)
#define R4D_ARS_HD __host__ __device__
#else
#define R4D_ARS_HD
#endif
/* A shard of groups [g0, g0 + ng) cut to its piece [lo, lo + n) of the shard's own groups (clamped to the shard); the
 * whole shard is lo 0, n >= ng. r4d_ar_sp_rows.hip's gather kernel and the host test share it. */
R4D_ARS_HD static inline void r4d_ar_shard_piece(long g0, int ng, int lo, int n, long* pg0, int* png) {
    const int a = lo < ng ? lo : ng;
    const int b = (n > 0 && lo + n < ng) ? lo + n : ng;
    *pg0 = g0 + a;
    *png = b > a ? b - a : 0;
}

#endif
