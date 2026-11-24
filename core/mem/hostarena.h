/* hostarena.h -- fixed-size slots of pinned host memory.
 *
 * Backs two stores: the KV tiers' block arena (core/mem/kvtier.h, one slot per cache entry) and
 * the linear-state snapshot store (KVManager::set_checkpoint_store, one slot per snapshot). Under
 * tensor parallelism a slot holds every rank's shard of its object, each at its own offset, so
 * one slot id (handed out by rank 0) names the object on every rank.
 *
 * Pinned, because every byte is a PCIe transfer endpoint: the driver stages async copies to
 * pageable memory through its own buffer and may synchronise. Every object in a store has the same
 * size for a given model, so a bitmap is the whole allocator.
 *
 * Transfers are per run: with 4-token blocks a 200K-token conversation is 50K entries, and one
 * copy per entry makes the driver call rate the cost of a restore. Slots allocated together get
 * consecutive ids where possible, so a batch crosses the link as one strided copy per run. */
#pragma once
#include "rad_core.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace rad {

class HostArena {
public:
    ~HostArena();
    int  open(int64_t slot_bytes, int64_t cap_bytes);
    /* IDEAS track lever HSL (~/gpu/ds41/tp8/ideas/STATE.md item 3; HYPERFLARE-IDEAS row 11 "one physical budget"): the
     * same store, pinned a CHUNK at a time instead of all at open. open_lazy pins the first chunk only; when the free
     * slots of the chunks held fall under a quarter of a chunk, a background thread asks `may_pin` (the host's own rule:
     * spare memory with the reserve held free, the driver's pin cap) and pins one more, which the next alloc adopts --
     * so the store holds what its snapshots fill, up to `cap_bytes`, out of what the KV mirror, the tier and the pools
     * left, and a large --checkpoint-slots starts at once. A chunk is `chunk_bytes` rounded down to whole slots (one at
     * least); a run of consecutive slots never crosses a chunk's end (each chunk is its own allocation). Until a chunk
     * lands, a full store is full: the owner evicts as with open(). Slot ids and the bytes of a slot are open()'s. */
    int  open_lazy(int64_t slot_bytes, int64_t cap_bytes, int64_t chunk_bytes, std::function<bool(int64_t)> may_pin);
    void close();
    bool enabled() const { return base_ != nullptr || !chunks_.empty(); }
    bool lazy() const { return chunk_slots_ > 0; }
    /* lever HSL: slots of the chunks pinned so far (= capacity() unless lazy), chunks, and pins refused by may_pin */
    int64_t ready_slots() const { return lazy() ? ready_ : cap_slots_; }
    int64_t chunks() const { return (int64_t)chunks_.size(); }
    int64_t grow_refused() const { return refused_; }
    /* lever HSL: adopt a chunk the grower pinned (the owner's thread; alloc_run calls it too). True if one was adopted. */
    bool    poll();

    /* Not thread-safe: the owner serialises every call (IdleTiers under its mutex, the snapshot
     * store on the engine thread). */
    int64_t slot_bytes() const { return slot_bytes_; }
    int64_t capacity()   const { return cap_slots_; }   /* fixed at open */
    int64_t used_slots() const { return used_; }
    int64_t cap_bytes()  const { return slot_bytes_ * capacity(); }
    int64_t free_slots() const { return ready_slots() - used_; }

    /* alloc: -1 when full. The caller evicts and retries; victim policy belongs to the store's
     * owner, not the allocator. */
    bool    full() const { return used_ >= ready_slots(); }
    int32_t alloc() { int32_t got = 0; return alloc_run(1, &got); }
    /* Up to `want` consecutive slots: the first free run at or after the cursor. `*got` is the
     * count; the caller asks again for the rest. -1 when full. */
    int32_t alloc_run(int32_t want, int32_t* got);
    void    free(int32_t slot);
    /* tp8 F2: marks slot `slot` in use (no-op if it is), for a store that mirrors another's ids -- a pipeline
     * follower's snapshot store, indexed by the leader's slot ids. False when the slot is outside the store. */
    bool    take(int32_t slot) {
        if (!enabled() || slot < 0 || slot >= ready_slots()) return false;
        if (!is_used(slot)) {
            bits_[(size_t)(slot >> 6)] |= 1ull << (slot & 63);
            ++used_;
        }
        return true;
    }
    bool    in_use(int32_t slot) const { return slot >= 0 && slot < ready_slots() && is_used(slot); }
    void*   at(int32_t slot) const;

private:
    bool    is_used(int64_t s) const { return (bits_[(size_t)(s >> 6)] >> (s & 63)) & 1ull; }
    void*   base_ = nullptr;
    int64_t slot_bytes_ = 0;
    int64_t used_ = 0;
    int64_t cap_slots_ = 0;
    int64_t cursor_ = 0;
    std::vector<uint64_t> bits_;
    /* lever HSL */
    std::vector<void*> chunks_;
    int64_t chunk_slots_ = 0, ready_ = 0, refused_ = 0, refuse_until_ = 0, attempts_ = 0;
    bool    refusal_counted_ = false;
    std::function<bool(int64_t)> may_pin_;
    std::thread grower_;
    std::atomic<int>   grow_state_{0};          /* 0 idle, 1 pinning, 2 a chunk waits in pending_, 3 refused */
    std::atomic<void*> pending_{nullptr};
    void    grow_maybe();
};

}  /* namespace rad */
