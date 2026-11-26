/* ref_collective.cpp -- all_reduce and all_gather on the host backend.
 *
 * At world_size 1 all_reduce is a no-op (inout) and all_gather a copy. Above 1 they rely on the
 * engine's shape: one process, one thread per rank, one address space (spec §1). A peer's buffer is
 * a pointer, so a collective is a rendezvous, a read of every rank's pointer, and a second
 * rendezvous before anyone overwrites theirs.
 *
 * This makes the host backend a fake multi-device backend, so tensor-parallel paths (sharded
 * declare, collective placement, distributed top-k) can run without an accelerator. It does not
 * test a device all-reduce's numerics.
 *
 * Reduction order is ascending rank, in f32, on every rank (libr4d's rule). Tensor-parallel ranks
 * hold replicated state that must stay bit-identical; different summation orders would drift apart
 * over a generation. -ffp-contract=off is part of the same rule (docs/OPS.md).
 *
 * exact=0 (caller accepts a lossy quantised wire) also gets the exact sum, since there is no wire;
 * the constraint only forbids handing a lossy result to a caller that asked for exact. `hops` is
 * ignored: one-shot and two-shot are the same walk when peers are pointers.
 */
#include "ref_common.h"
#include "ref_ops.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <cstring>

using namespace ref;

namespace {

enum { REF_MAX_RANKS = 8 };

/* One group per process. A process has one world size and the rank threads run the same graph in
 * lockstep, so every rank issues the same sequence of collectives and one generation-counting
 * barrier pairs them. A per-op group would need a key the ABI does not carry: init() cannot tell
 * two ops apart from two ranks of one op. */
struct Group {
    std::mutex              m;
    std::condition_variable cv;
    int          world   = 0;
    int          members = 0;   /* initialised instances not yet finalised (see join) */
    int          arrived = 0;
    unsigned     gen     = 0;
    const void*  slot[REF_MAX_RANKS] = {};
    int64_t      nel [REF_MAX_RANKS] = {};
    uint32_t     dt  [REF_MAX_RANKS] = {};
};

/* tp8 loop M6F: a second group for the core's second collective instance set (geometry `ar_set` 1): the passes issued on
 * a rank's second stream pair among themselves, in their own order, never with a first-stream collective. Set 0 is the
 * group every collective used before; an op reaches its set's group through its instance (null: set 0). */
enum { REF_SETS = 2 };
static Group& group(int set = 0) { static Group g[REF_SETS]; return g[set > 0 && set < REF_SETS ? set : 0]; }
static Group& group_of(const RadArgs* a) { return a && a->instance ? *(Group*)a->instance : group(); }

/* How long a rank waits for its peers. A collective must block, but an unbounded wait would turn a
 * mismatched call sequence into a silent hang; the engine exits non-zero instead (spec §17). 30 s is
 * far longer than any correct step and shorter than a CI timeout. ref_collective_timeout_ms sets it
 * for a test. */
static std::atomic<int> g_timeout_ms{ 30000 };

/* Returns false on timeout. A rank that gives up withdraws its arrival, so the group's count is
 * again that of the ranks still waiting and the next collective pairs from a clean start. */
static bool barrier(Group& g) {
    std::unique_lock<std::mutex> lk(g.m);
    const unsigned mygen = g.gen;
    if (++g.arrived == g.world) {
        g.arrived = 0;
        ++g.gen;
        g.cv.notify_all();
        return true;
    }
    const bool met = g.cv.wait_for(lk, std::chrono::milliseconds(g_timeout_ms.load()),
                                   [&] { return g.gen != mygen; });
    if (!met) --g.arrived;
    return met;
}

/* The world size is fixed while it is in use: while an initialised instance is alive or a rank is
 * mid-collective. Otherwise the next join may state another one, so a process can run one group
 * after another (a re-initialised engine, a test). `member` counts an init, which fini releases. */
static int join(Group& g, int rank, int world, bool member) {
    if (world <= 0 || world > REF_MAX_RANKS) return RAD_E_UNSUPPORTED;
    if (rank < 0 || rank >= world) return RAD_E_INVAL;
    std::lock_guard<std::mutex> lk(g.m);
    if (g.world == 0 || (g.members == 0 && g.arrived == 0)) g.world = world;
    else if (g.world != world) return RAD_E_INVAL;
    if (member) ++g.members;
    return RAD_OK;
}

/* Publishes this rank's input and waits until every rank has published a matching one. Peers read
 * each other's input as `nel` contiguous elements, since only the pointer is published. */
static int publish(Group& g, int rank, int world, const RadTensor* x, int64_t nel) {
    if (!rad_tensor_is_contiguous(x)) return RAD_E_STRIDE;
    RAD_REF_TRY(join(g, rank, world, false));
    {
        std::lock_guard<std::mutex> lk(g.m);
        g.slot[rank] = x->data;
        g.nel [rank] = nel;
        g.dt  [rank] = x->dtype;
    }
    if (!barrier(g)) return RAD_E_DEVICE;
    for (int r = 0; r < world; ++r) {
        if (!g.slot[r] || g.nel[r] != nel) return RAD_E_SHAPE;
        if (g.dt[r] != x->dtype) return RAD_E_DTYPE;
    }
    return RAD_OK;
}

/* Staging, so a rank does not overwrite its buffer while a peer still reads it. Uses the arena's
 * scratch when large enough, else the per-thread workspace (for direct callers that pass none). */
static float* staging(const RadArgs* a, int64_t nel) {
    if (a->scratch && a->scratch_bytes >= nel * (int64_t)sizeof(float))
        return (float*)a->scratch;
    return ws_get((size_t)nel);
}

}  /* namespace */

int ref_collective_init(const RadParam* p, int n_p, int rank, int world_size,
                        void** out) {
    /* The geometry's world size wins: declare states it and RadBuildCtx divided the model by it
     * (spec §9). */
    int ws = world_size;
    for (int i = 0; i < n_p; ++i)
        if (p[i].key && std::strcmp(p[i].key, "world_size") == 0 && p[i].kind == RAD_P_INT)
            ws = (int)p[i].ival;
    int set = 0;
    for (int i = 0; i < n_p; ++i)
        if (p[i].key && std::strcmp(p[i].key, "ar_set") == 0 && p[i].kind == RAD_P_INT) set = (int)p[i].ival;
    if (set < 0 || set >= REF_SETS) return RAD_E_INVAL;
    if (out) *out = nullptr;
    if (ws <= 1) return RAD_OK;
    RAD_REF_TRY(join(group(set), rank, ws, true));
    if (out) *out = &group(set);
    return RAD_OK;
}

/* Pairs with an init that joined (its instance is the group); one that did not has none. */
void ref_collective_fini(void* inst) {
    if (!inst) return;
    Group& g = *(Group*)inst;
    std::lock_guard<std::mutex> lk(g.m);
    if (g.members > 0) --g.members;
}

/* Test hook, exported beside the ABI entry points: how long a rank waits for its peers before
 * the collective returns RAD_E_DEVICE. A non-positive value restores the default. */
extern "C" void ref_collective_timeout_ms(int ms) { g_timeout_ms.store(ms > 0 ? ms : 30000); }

int64_t ref_all_reduce_scratch(const RadArgs* a) {
    const int64_t ws = p_int(a, "world_size", a->world_size > 0 ? a->world_size : 1);
    if (ws <= 1) return 0;
    const int64_t nel = p_int(a, "numel", a->n_t > 0 ? numel(&a->t[0]) : 0);
    return nel * (int64_t)sizeof(float);
}

/* ------------------------------------------------------------------ all_reduce */
/* `y` is optional; absent means in place (docs/OPS.md's form, all the one-shot kernels need).
 * libr4d's two-shot rows are not safe in place, since a rank gathers into the output while its
 * input is still read for the scatter, so a separate destination must be expressible. */
int ref_all_reduce(const RadArgs* a, RadStream) {
    if (!have(a, 1)) return RAD_E_INVAL;
    const RadTensor* x = &a->t[0];
    const RadTensor* y = t_in(a, 1);
    /* The message is the operand; `numel` is the band. See band_rows in ref_common.h. */
    const int64_t nel = band_rows(numel(x), p_int(a, "numel", 0));
    if (nel <= 0) return RAD_E_SHAPE;
    if (y && numel(y) < nel) return RAD_E_SHAPE;
    const RadTensor* dst = y ? y : x;

    const int world = (int)p_int(a, "world_size", a->world_size > 0 ? a->world_size : 1);
    if (world <= 1) {
        /* x already holds the answer; copy it to a separate destination if one was given. */
        if (y) for (int64_t i = 0; i < nel; ++i) stt(y, offlin(y, i), ldt(x, offlin(x, i)));
        return RAD_OK;
    }
    Group& g = group_of(a);
    RAD_REF_TRY(publish(g, a->rank, world, x, nel));
    float* acc = staging(a, nel);
    for (int64_t i = 0; i < nel; ++i) {
        float s = 0.0f;
        for (int r = 0; r < world; ++r) s += ld_dt(g.dt[r], g.slot[r], i);
        acc[i] = s;
    }

    /* Every rank finishes reading before any writes; otherwise a fast rank overwrites input a
     * slower peer has not consumed, giving rank-dependent answers under load. */
    if (!barrier(g)) return RAD_E_DEVICE;
    for (int64_t i = 0; i < nel; ++i) stt(dst, offlin(dst, i), acc[i]);
    return RAD_OK;
}

/* ------------------------------------------------------------------ all_gather */
/* y is [world_size * numel] with rank r's contribution at offset r * numel.
 *
 * A gather moves bytes, not numbers. The vocab-parallel candidate merge gathers (id, score) pairs
 * as an opaque u32 payload of i32 ids and f32 bit patterns. Through float, the -1 empty-candidate
 * id (0xFFFFFFFF) becomes 4294967296.0f, which stores back as zero (undefined), and ids above 2^24
 * round. */
int ref_all_gather(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor *x = &a->t[0], *y = &a->t[1];
    /* The contribution is the operand; `numel` is the band. See band_rows in ref_common.h. */
    const int64_t nel = band_rows(numel(x), p_int(a, "numel", 0));
    const int world = (int)p_int(a, "world_size", a->world_size > 0 ? a->world_size : 1);
    if (nel <= 0 || numel(y) < nel * world) return RAD_E_SHAPE;
    /* A byte copy needs whole-byte elements; sub-byte codes are refused (no caller gathers packed
     * weights). */
    const int64_t esz = rad_dtype_bytes(x->dtype, 1);
    if (esz <= 0 || y->dtype != x->dtype) return RAD_E_DTYPE;

    if (world <= 1) {
        for (int64_t i = 0; i < nel; ++i)
            std::memcpy((char*)y->data + offlin(y, i) * esz,
                        (const char*)x->data + offlin(x, i) * esz, (size_t)esz);
        return RAD_OK;
    }

    Group& g = group_of(a);
    RAD_REF_TRY(publish(g, a->rank, world, x, nel));
    /* Placement. `row` absent (or the whole message) is plain concatenation; present, it is
     * row-interleaved, x [rows][row] into y [rows][world][row], the form the vocab-parallel
     * candidate merge reads (one row of candidates per sampled position at one stride). */
    const int64_t row = p_int(a, "row", 0);
    if (row < 0 || (row > 0 && nel % row)) return RAD_E_SHAPE;
    for (int r = 0; r < world; ++r)
        for (int64_t i = 0; i < nel; ++i) {
            const int64_t o = (row > 0 && row < nel)
                                  ? (i / row) * (world * row) + (int64_t)r * row + (i % row)
                                  : (int64_t)r * nel + i;
            std::memcpy((char*)y->data + offlin(y, o) * esz,
                        (const char*)g.slot[r] + i * esz, (size_t)esz);
        }

    /* y is separate from x, but ranks must not start the next collective while a peer still reads
     * this one's input; the barrier also keeps call sequences paired. */
    if (!barrier(g)) return RAD_E_DEVICE;
    return RAD_OK;
}

/* ------------------------------------------------------------------ tp8 loop P20: the two-shot's halves
 * reduce_scatter_rows / all_gather_rows (docs/OPS.md): x [rows][row] in place (`y` absent or x; a separate y gets x's
 * words first and the op runs in place on it); rank r owns the whole
 * rows [r q, (r + 1) q), q = ceil(rows / world_size). The reduce-scatter leaves on each rank the ascending-rank f32 sum
 * of its own rows -- all_reduce's walk over those rows, so a reduce-scatter followed by the all-gather holds
 * all_reduce's bytes -- and the other rows as they were; the all-gather copies every owner's rows into the others' x,
 * word for word. There is no wire on the host: `raw` 0 is served as 1 (as all_reduce serves exact 0), `overlap` is
 * accepted and ignored. */
namespace {
static int rows_args(const RadArgs* a, const RadTensor** x, int64_t* nel, int64_t* rows, int64_t* row, int* world) {
    if (!have(a, 1)) return RAD_E_INVAL;
    const RadTensor* in = &a->t[0];
    const RadTensor* y = t_in(a, 1);
    *nel = band_rows(numel(in), p_int(a, "numel", 0));
    *row = p_int(a, "row", 0);
    *world = (int)p_int(a, "world_size", a->world_size > 0 ? a->world_size : 1);
    if (*nel <= 0 || *row <= 0 || *nel % *row) return RAD_E_SHAPE;
    *rows = *nel / *row;
    if (*world > 1 && *rows < *world) return RAD_E_SHAPE;
    *x = in;
    if (y && y->data != in->data) {
        /* a separate `y` (a generic caller's): the input copied into it, the op then in place on y -- every rank
         * publishes the buffer that holds its input rows, so the peers read the same words either way */
        const int64_t esz = rad_dtype_bytes(in->dtype, 1);
        if (esz <= 0 || y->dtype != in->dtype) return RAD_E_DTYPE;
        if (numel(y) < *nel) return RAD_E_SHAPE;
        if (!rad_tensor_is_contiguous(in) || !rad_tensor_is_contiguous(y)) return RAD_E_STRIDE;
        std::memcpy(y->data, in->data, (size_t)(*nel * esz));
        *x = y;
    }
    return RAD_OK;
}
static void shard_of(int r, int64_t rows, int world, int64_t* lo, int64_t* hi) {
    const int64_t q = (rows + world - 1) / world;
    *lo = std::min<int64_t>((int64_t)r * q, rows);
    *hi = std::min<int64_t>(*lo + q, rows);
}
}  /* namespace */

int ref_reduce_scatter_rows(const RadArgs* a, RadStream) {
    const RadTensor* x = nullptr;
    int64_t nel = 0, rows = 0, row = 0;
    int world = 1;
    if (p_int(a, "pieces", 0) != 0) return RAD_E_INVAL;   /* lever GTO's transpose form is the gather's only */
    RAD_REF_TRY(rows_args(a, &x, &nel, &rows, &row, &world));
    if (world <= 1) return RAD_OK;
    Group& g = group_of(a);
    RAD_REF_TRY(publish(g, a->rank, world, x, nel));
    int64_t lo = 0, hi = 0;
    shard_of(a->rank, rows, world, &lo, &hi);
    const int64_t i0 = lo * row, n = (hi - lo) * row;
    float* acc = staging(a, n > 0 ? n : 1);
    for (int64_t i = 0; i < n; ++i) {
        float s = 0.0f;
        for (int r = 0; r < world; ++r) s += ld_dt(g.dt[r], g.slot[r], i0 + i);
        acc[i] = s;
    }
    /* every rank has read every peer's shard rows before any rank writes its own */
    if (!barrier(g)) return RAD_E_DEVICE;
    for (int64_t i = 0; i < n; ++i) stt(x, offlin(x, i0 + i), acc[i]);
    return RAD_OK;
}

int ref_all_gather_rows(const RadArgs* a, RadStream) {
    const RadTensor* x = nullptr;
    int64_t nel = 0, rows = 0, row = 0;
    int world = 1;
    RAD_REF_TRY(rows_args(a, &x, &nel, &rows, &row, &world));
    if (world <= 1) return RAD_OK;
    const int64_t esz = rad_dtype_bytes(x->dtype, 1);
    if (esz <= 0) return RAD_E_DTYPE;
    /* qfn-on-ds lever GTO (Qwen loop round 94): pieces = world_size, the transpose form -- rank r copies each peer s's quarter
     * of piece r (rows r P + [s q, (s + 1) q), q = ceil(P / world)) and nothing else */
    const int64_t pieces = p_int(a, "pieces", 0);
    if (pieces != 0 && (pieces != world || rows % world != 0 || rows / world < world)) return RAD_E_SHAPE;
    Group& g = group_of(a);
    RAD_REF_TRY(publish(g, a->rank, world, x, nel));
    if (pieces) {
        const int64_t P = rows / world;
        for (int r = 0; r < world; ++r) {
            if (r == a->rank) continue;
            int64_t lo = 0, hi = 0;
            shard_of(r, P, world, &lo, &hi);
            for (int64_t i = ((int64_t)a->rank * P + lo) * row; i < ((int64_t)a->rank * P + hi) * row; ++i)
                std::memcpy((char*)x->data + offlin(x, i) * esz, (const char*)g.slot[r] + i * esz, (size_t)esz);
        }
        if (!barrier(g)) return RAD_E_DEVICE;
        return RAD_OK;
    }
    /* rank r writes only its peers' rows of its own x, which no peer reads (each reads only the owner's rows) */
    for (int r = 0; r < world; ++r) {
        if (r == a->rank) continue;
        int64_t lo = 0, hi = 0;
        shard_of(r, rows, world, &lo, &hi);
        for (int64_t i = lo * row; i < hi * row; ++i)
            std::memcpy((char*)x->data + offlin(x, i) * esz, (const char*)g.slot[r] + i * esz, (size_t)esz);
    }
    if (!barrier(g)) return RAD_E_DEVICE;
    return RAD_OK;
}

int64_t ref_reduce_scatter_rows_scratch(const RadArgs* a) {
    const int64_t ws = p_int(a, "world_size", a->world_size > 0 ? a->world_size : 1);
    if (ws <= 1) return 0;
    const int64_t nel = p_int(a, "numel", a->n_t > 0 ? numel(&a->t[0]) : 0);
    return (nel / ws + p_int(a, "row", 0)) * (int64_t)sizeof(float);   /* the longest shard */
}
