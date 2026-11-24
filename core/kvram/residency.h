/* residency.h -- KVRAM: which blocks of the host-backed groups sit in the card's slot cache (kvram.h).
 *
 * One manager a node, fed by rank 0's KV manager (the block ids every rank and both nodes share):
 * plan_step() turns a step's entries into per-group records (block, slot): slot >= 0 promotes the
 * block into that slot (copy its mirror rows, then name it in `res`), -1 clears the block's entry.
 * The engine issues the records on every rank before the step's pass (exec.h) and, on a pipeline,
 * ships them to the follower in the step frame, which applies them before its pass.
 *
 * Policy (the design's, tp8/kvram/DESIGN.md):
 *   - a sequence with prompt rows in the step is made fully resident (mandatory): its whole table,
 *     evicting others when the free slots do not reach;
 *   - every other sequence of the step keeps its slots; its blocks past its watermark join every
 *     `tail` blocks, and a sequence not yet resident takes free (or orphaned) slots within
 *     `dec_bytes` a step -- never by evicting another;
 *   - victims, in order: blocks of a freed id (cleared at once), slots no running sequence owns
 *     (orphans: their sequence ended and the prefix cache keeps the block), then the sequences not
 *     in the step, least recently stepped first, then the step's decode sequences the same way;
 *     a sequence is evicted whole. A step's mandatory sequences are never victims.
 * A slot has one owner (a sequence, or none); a shared block keeps the owner that promoted it unless
 * a mandatory sequence takes it over. None of this changes a byte any reader sees (kvram.h).
 */
#pragma once
#include "kvram/kvram.h"

#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace rad {

class KVManager;

/* One step entry as the manager needs it. */
struct KvramEntry {
    uint64_t seq = 0;
    bool     prompt = false;    /* prompt rows this step: prefill, MIXED home rows, a lent piece */
    int32_t  rows = 0;          /* query rows this step (decode rows count toward the host-row share) */
};

/* A step's records for one host-backed group: pairs (block, slot), slot -1 = clear. */
struct KvramList {
    int32_t g = -1;
    std::vector<int32_t> rec;
};

struct KvramStats {
    int64_t steps = 0, applies = 0;
    int64_t promoted = 0, cleared = 0, evictions = 0, freed = 0, orphaned = 0;
    int64_t promoted_bytes = 0;            /* a rank's bytes copied mirror -> slots */
    int64_t mandatory_short = 0;           /* blocks a mandatory sequence left in place (no slot to be had) */
    int64_t dec_rows = 0, dec_rows_host = 0;   /* decode rows, and those whose sequence was not fully resident */
    int64_t resident_blocks = 0, slots = 0;
};

class KvramResidency {
public:
    /* From rank 0's manager after the carve. False (and nothing done later) when no group is
     * host-backed there. */
    bool configure(const KVManager& kv0);
    bool on() const { return !g_.empty(); }

    /* The step's records, appended to `out` (one list a group that has any). Under the scheduler's
     * lock: it reads rank 0's tables and drains its freed lists. */
    int plan_step(KVManager& kv0, const std::vector<KvramEntry>& step, std::vector<KvramList>* out);

    /* The bookkeeping's own invariants (tests): slot_of / blk_of agree, owners valid, free list
     * exact. "" when they hold. */
    std::string check() const;
    /* Whether block b of group handle g is resident (tests). */
    int32_t slot_of(int32_t g, int32_t b) const;
    const KvramStats& stats() const { return st_; }
    std::string stats_text() const;

private:
    static constexpr int32_t kNone = -1;     /* free slot */
    static constexpr int32_t kOrphan = -2;   /* resident, no running owner */
    struct G {
        int32_t g = -1;
        int64_t n_blocks = 0, n_slots = 0, block_bytes = 0;   /* block_bytes: every layer, one rank */
        std::vector<int32_t> slot_of;   /* block -> slot / -1 */
        std::vector<int32_t> blk_of;    /* slot -> block / -1 */
        std::vector<int32_t> owner;     /* slot -> sequence index / kNone / kOrphan */
        std::vector<int32_t> free;      /* free slots (a stack) */
        std::deque<int32_t>  orphans;   /* slots made orphans, oldest first (entries may be stale) */
        uint64_t demote_epoch = 0;      /* bumped by every eviction of a resident block */
    };
    struct S {
        int32_t  idx = -1;
        int64_t  last = -1;                  /* the last step it was in */
        std::vector<int64_t>  wm;            /* per group: table entries [0, wm) were all resident at epoch */
        std::vector<uint64_t> wm_epoch;
        std::vector<std::vector<int32_t>> owned;   /* per group: slots it took (stale entries allowed) */
    };
    std::vector<G> g_;
    std::unordered_map<uint64_t, S> seqs_;
    std::vector<uint64_t> idx_seq_;          /* sequence index -> id (0 = free index) */
    std::vector<int32_t>  idx_free_;
    int64_t step_ = 0;
    KvramStats st_;

    int32_t seq_index(uint64_t seq);
    void    drop_seq(uint64_t seq, S& s);
    void    emit(std::vector<KvramList>* out, size_t gi, int32_t blk, int32_t slot);
    /* A slot for group gi, evicting if `may_evict`; -1 when none can be had. `keep`: sequence
     * indices that are never victims (the step's mandatory ones). */
    int32_t take_slot(size_t gi, bool may_evict, const std::vector<char>& keep,
                      const std::vector<char>& in_step, std::vector<KvramList>* out);
    void    evict_seq(int32_t idx, std::vector<KvramList>* out);
    /* Promote table entries [from, ...) of a sequence in group gi; returns the entries walked to. */
    int64_t promote_walk(size_t gi, S& s, const std::vector<int32_t>& table, int64_t from, bool mandatory,
                         bool may_evict, int64_t* budget, const std::vector<char>& keep,
                         const std::vector<char>& in_step, std::vector<KvramList>* out);
};

}  /* namespace rad */
