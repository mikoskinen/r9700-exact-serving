/* mirror.h -- a streamed group's host mirror and residency maps (docs/KV-STREAMING.md §4.1).
 *
 * A streamed group's device pool backs a resident window, not its context. Every block lives in a
 * pinned host mirror laid out layer-major and block-indexed like the pool, and a device residency
 * map gives each block's ring slot (-1 when absent). KVStreamStore owns the window caps, the
 * mirrors, the maps and their sizing, so mem/kv.{h,cpp} keeps one member and one call per method.
 * Only init() touches a device: it fills the maps on the stream it is given.
 */
#pragma once
#include "mem/pools.h"

#include <atomic>
#include <cstdint>
#include <vector>

namespace rad {

struct KVGroupPlan;

/* What the streamed groups need, before anything is taken: `host_bytes` of pinned mirror (each rank
 * its own shard) and `map_bytes` of residency map, reverse map, slot state and control block, all
 * taken from the KV pool itself and budgeted with it. Valid between plan_groups() and carve(). */
struct KVStreamCost {
    int64_t groups     = 0;
    int64_t host_bytes = 0;
    int64_t map_bytes  = 0;
    /* lever HSHARE (kvstream/hshare.h): host bytes this rank reads from another rank's copy instead of pinning them (not in
     * host_bytes); 0 unless RADIANCE_FN4_KVS_HSHARE shares something with this rank */
    int64_t shared_bytes = 0;
    /* lever BKS: its host copy's bytes on this rank (counted in host_bytes, or in shared_bytes when read from another rank) */
    int64_t bks_bytes = 0;
};

/* The resolve's counters for the metrics; zeros on a server that does not stream. */
struct KVStreamStats {
    int64_t  resident_blocks = 0;
    uint64_t misses = 0;        /* blocks placed in the ring by resolve launches */
    uint64_t bytes_in = 0;      /* bytes those placements copied from the host mirror */
};

/* lever BKS (kvstream/bks.h): a dense-read group's pinned host copy, laid out like the pool over the whole id space (the
 * streamed group's mirror's rule): layer l's row of block id b at host + l * layer_stride + b * (bytes a block a layer). It
 * holds a block's bytes from the block's write-back on, while the block is off its slot or clean. Each rank its own. */
struct KVBksHost {
    uint8_t* host = nullptr;
    int64_t  blocks = 0;         /* the id space */
    int64_t  layer_stride = 0;   /* blocks * one layer's block bytes */
    int64_t  bytes = 0;          /* blocks * every layer's block bytes */
    bool     owned = true;       /* lever HSHARE L3d: false on a rank that reads another rank's copy (never freed here) */
};

class KVStreamStore;

/* lever HSHARE (RADIANCE_FN4_KVS_HSHARE, kvstream/plan.h + kvstream/hshare.h): the host copies a rank reads from a LOWER rank's
 * store instead of pinning its own. Set on a rank's store before cost() and alloc() (the owners allocate first: ranks allocate in
 * index order); null = its own, as today. */
struct KVHostShare {
    const KVStreamStore* mirror = nullptr;   /* L3c: every streamed group's host mirror (the rank holding the same KV head span) */
    int                  mirror_rank = -1;
    const KVStreamStore* bks = nullptr;      /* L3d: lever BKS's host copy (every rank the same block keys) */
    int                  bks_rank = -1;
};

/* Bytes of one streamed group's maps: the residency map (one entry a block, per layer), the
 * ring's reverse map and slot state (per layer), and the shared control block (lever K3B,
 * RADIANCE_FN4_KVS_K3B=1: + one occupancy word a layer after it, kvstream/plan.h kvstream_k3b). */
int64_t kvstream_map_bytes(int64_t blocks, int64_t slots, int64_t layers);

/* Lever K3B: zero the `layers` occupancy words of a group's maps (ctl + 16 ..), as the maps are filled or reset (every slot
 * free); RAD_OK and nothing written without the lever. */
int kvstream_occ_reset(const RadKVStream* m, int64_t layers, RadStream s);

/* The streamed groups' state by group handle: window caps, mirrors, maps and the resolve's
 * counters. A group's Map is the ABI's RadKVStream, so the run phase reads the fields alloc()
 * fills. Empty on a manager that does not stream. */
class KVStreamStore {
public:
    using Map = RadKVStream;

    /* The tokens of `group`'s context its device pool backs; 0 (the default) is all of it. Only the
     * named group: its neighbours (an indexer's block keys, read over the whole history) stay
     * resident. */
    void cap(int32_t group, int64_t tokens);

    /* Whether cap() narrowed `group` to a window: its block ids run over the context and only
     * `n_slots` of them are in device memory. */
    bool windowed(int32_t group) const;

    /* The window in whole blocks; at least one, since a pool that holds nothing cannot run. */
    int64_t resident_blocks(const KVGroupPlan& p) const;

    /* Blocks the group's context addresses (kv_context_blocks). The block table is already pitched
     * for them, whether the pool backs them or not. */
    int64_t context_blocks(const KVGroupPlan& p, int64_t max_ctx, int64_t max_seqs) const;

    void set_map(int32_t group, const Map& m);
    const Map* map(int32_t group) const;

    /* The ABI view of a streamed group, or null for a resident one. Its addresses are fixed from
     * bring-up, which lets a recorded pass that reads it replay. */
    const RadKVStream* view(const KVGroupPlan* p, int32_t group) const;

    KVStreamCost  cost(const std::vector<KVGroupPlan>& plans, int64_t max_ctx, int64_t max_seqs) const;

    /* Take the mirror and the maps for every streamed group. Call after plan_groups() and before
     * carve(), which refuses a streamed group with no map and whose paged split must see the maps'
     * bytes gone. The mirror is zeroed: a block nothing has written yet is still read on a miss.
     * The maps are filled by init() after the carve backs the pool. On failure the mirrors taken
     * so far are released. */
    int  alloc(const std::vector<KVGroupPlan>& plans, int64_t max_ctx, int64_t max_seqs,
               MemAllocator& host_alloc, Pool& kv_pool);

    /* Fill the maps as a resolve expects them: `res` and `slot_block` -1, `slot_state` and `ctl`
     * zero. Call after carve(), then sync `s` before the first pass. */
    int  init(const std::vector<KVGroupPlan>& plans, RadStream s);

    /* Free the mirrors; the maps go with the KV pool. Safe twice and after a failed bring-up. */
    void release(MemAllocator& host_alloc);

    /* lever BKS: a dense-read group's host copy (alloc() takes it beside the mirrors, cost() counts it); null when the group
     * has none (the lever off, or slots covering the id space). */
    const KVBksHost* bks_host(int32_t group) const;

    /* lever HSHARE: read these copies from another rank's store (before cost() / alloc(); KVHostShare{} = own copies). cost()
     * then counts them as shared_bytes, not host_bytes, and alloc() takes the owner's rows instead of pinning: it refuses
     * (RAD_E_STATE) when the owner holds no copy of that group or one of another shape. release() frees only owned copies. */
    void share(const KVHostShare& s) { share_ = s; }
    const KVHostShare& shared() const { return share_; }
    /* Whether this rank pinned `group`'s mirror itself (false: it reads the share's). */
    bool mirror_owned(int32_t group) const {
        return group >= 0 && (size_t)group < mirror_owned_.size() && mirror_owned_[(size_t)group] != 0;
    }

    KVStreamStats stats(const std::vector<KVGroupPlan>& plans) const;

    /* Charged by the engine, which reads the resolve's counters where a step has drained. Atomic
     * (relaxed): stats() is also read by the dashboard's snapshot on an HTTP thread while a step
     * may be in flight; only the values carry meaning, not their order. */
    void note_traffic(int64_t misses, int64_t bytes) {
        if (misses > 0) misses_.fetch_add((uint64_t)misses, std::memory_order_relaxed);
        if (bytes  > 0) bytes_in_.fetch_add((uint64_t)bytes, std::memory_order_relaxed);
    }

private:
    std::vector<int64_t> resident_tokens_;   /* by group handle: its pool's depth in tokens */
    std::vector<Map>     maps_;              /* set_map(), by group handle */
    std::vector<KVBksHost> bks_;             /* lever BKS, by group handle */
    KVHostShare          share_;             /* lever HSHARE */
    std::vector<uint8_t> mirror_owned_;      /* by group handle: 1 = pinned here (free in release) */
    std::atomic<uint64_t> misses_{0};        /* note_traffic() */
    std::atomic<uint64_t> bytes_in_{0};
};

}  /* namespace rad */
