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
 *
 * KVIX (tp8 loop, 28.11.2026; rad_kv_group_host_backed_all, the STRICT class: DeepSeek's index keys, read over a sequence's
 * whole history every step): every sequence of the step -- decode rows too -- is made wholly resident before the pass. A slot of
 * a strict group is PINNED once by every live sequence whose table it covers (`readers`); a pinned slot is never a victim. A
 * sequence keeps its pins while it lives (other lanes' steps leave them alone), so a decode step promotes only its new blocks.
 * Victims, in order: free slots, resident slots no one pins (a sequence ended, the prefix cache keeps the block; least recently
 * released first -- a resumed session finds its prefix still resident while nobody needed the room), then the pins of live
 * sequences NOT in the step, least recently stepped first (their next step walks their table again). Past that a row is left
 * in place (counted; the reader still reads the mirror's bytes). The two classes never evict each other: each has its own slots
 * (RADIANCE_KVIX_SLOT_TOKENS) and its own victims. None of this changes a byte any reader sees.
 *
 * Lever KSL (RADIANCE_KVRAM_LEND=1, tp8 loop D138; configure(kv0, true)): the slot cache lends its free TOP slots to the
 * expert slab, as the KV cache lends its unheld blocks (engine.cpp loan_tick). The loan is in tokens from the top, the
 * same count in every group (floor(T / block_size) slots of each); free slots are taken lowest first (a min-heap instead
 * of the stack), so the occupied slots stay at the bottom; no slot at or above the live mark (n_slots - the loan's
 * slots) is ever promoted into, and a loan grows only over slots that hold nothing. A prompt that finds no free slot
 * below the mark and no orphan takes lent slots back first (the reclaim hook: every rank's slab drained to the smaller
 * loan before it returns) and evicts only when nothing is lent. Readers never see a lent slot: `res` names only slots
 * below the mark.
 *
 * Lever PSR (RADIANCE_KVRAM_PSR=1, dev1129 KVS track 29.11.2026; set_psr): the latent class serves prompt steps only -- step 4
 * as above, step 5 promotes nothing (a decode sequence's blocks past what its prompt steps left resident stay in the mirror and
 * are read in place), and take_slot's victims after the orphans are ranked (prompt done, in the step, last stepped): sequences
 * whose last step was a decode step first, a sequence still prefilling (its last step had prompt rows) only when no other is
 * left. The strict class (KVIX) is untouched. Stats: the largest step's mandatory need (tokens, the latent groups), the steps
 * whose need passed a group's live slots, the victims by class.
 *
 * VRAM audit 26.11. (track K: lever KSL on a two-node pipeline, RADIANCE_KVRAM_LEND_PAIR=1 with RADIANCE_KVRAM_LEND=1 on both
 * nodes): the leader's manager plans as above (lend mode) and lends its own ranks' free top slots; the FOLLOWER's manager is
 * configured in FOLLOW mode (configure(kv0, true, true)): it plans nothing, it mirrors the leader's records (follow(), in the
 * device's order: a list's clears, then its promotions) so it knows which of its slots hold a block, and its ranks lend the
 * free run above the highest occupied slot (spare_tokens / set_lend, as in lend mode). Before a list is applied,
 * follow_need() gives the largest loan under which every promotion of the list lands below the live mark; the engine drains
 * its slabs to it first (Engine::kvram_apply_words). The leader's lowest-first order keeps the occupied slots at the bottom
 * on both nodes, which is what makes the follower's free top large.
 */
#pragma once
#include "kvram/kvram.h"

#include <cstdint>
#include <deque>
#include <functional>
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
    int64_t lend_max_tokens = 0, lend_reclaims = 0, lend_sets = 0;   /* lever KSL */
    int64_t orphans_dropped = 0;           /* VRAM audit 26.11. (track K): RADIANCE_KVRAM_ORPHAN_DROP=1 */
    /* KVIX (the strict class) */
    int64_t ix_slots = 0, ix_promoted = 0, ix_promoted_bytes = 0, ix_cleared = 0;
    int64_t ix_short = 0;                  /* table entries of step sequences left in place (no slot to be had) */
    int64_t ix_unpins = 0;                 /* live sequences not in the step whose pins were released for room */
    int64_t ix_rows = 0, ix_rows_host = 0; /* step rows, and those of a sequence not wholly resident in the strict class */
    int64_t ix_rewalks = 0;                /* a pinned prefix that no longer matched its table (released, walked again) */
    int64_t ix_freed_pinned = 0;           /* a freed block still pinned (its pins released later; never expected) */
    int64_t ix_pinned_now = 0, ix_pinned_max = 0;   /* lever PSR's sizing stat: strict slots with a pin now / at most (check() holds it) */
    /* lever PSR (dev1129 KVS) */
    int64_t psr_need_max = 0;              /* the largest step's mandatory need: tokens of its prompt sequences (latent class) */
    int64_t psr_need_steps = 0;            /* steps with a mandatory sequence */
    int64_t psr_over = 0;                  /* of them, steps whose need passed a latent group's live slots */
    int64_t psr_victims_done = 0;          /* evictions of a sequence whose last step was a decode step */
    int64_t psr_victims_pf = 0;            /* evictions of a sequence still prefilling (its next chunk promotes it again) */
    int64_t psr_dec_skipped = 0;           /* decode-sequence walks step 5 did not take (rows read in place instead) */
    int64_t psr_need_over[5] = { 0, 0, 0, 0, 0 };   /* steps whose need passed 512k / 1M / 1.5M / 2M / 3M tokens (the cache's sizing) */
    int64_t psr_over_multi = 0;            /* of psr_over, steps with two or more prompt sequences (lever PSG keeps it at 0) */
    int64_t psr_prompt_seqs_max = 0;       /* the most prompt sequences a step had */
};

class KvramResidency {
public:
    /* From rank 0's manager after the carve. False (and nothing done later) when no group is
     * host-backed there. */
    bool configure(KVManager& kv0, bool lend = false, bool follow = false);
    bool on() const { return !g_.empty(); }

    /* ---- VRAM audit 26.11. (track K): FOLLOW mode, a pipeline follower's view of the leader's records ---- */
    bool    follow_mode() const { return follow_ && on(); }
    /* Mirrors one step's records (the leader's lists, as the follower applies them): clears, then promotions, a list at a time. */
    void    follow(const std::vector<KvramList>& lists);
    /* The largest loan (tokens) under which every promotion of `lists` names a slot below the live mark; INT64_MAX when the
     * lists promote nothing. */
    int64_t follow_need(const std::vector<KvramList>& lists) const;
    /* Blocks of group handle g whose followed slot differs from `res` (the card's map, one int32 a block): 0 = the follower's
     * view is the device's. */
    int64_t follow_differs(int32_t g, const std::vector<int32_t>& res) const;
    /* The engine drained the slabs before a list (the follower's reclaim): counted in the stop line's KSL part. */
    void    note_reclaim() { ++st_.lend_reclaims; }
    /* VRAM audit 26.11. (track K): RADIANCE_KVRAM_ORPHAN_DROP's policy (configure reads the switch; tests set it after) */
    void    set_orphan_drop(bool on) { orphan_drop_ = on && !follow_; }
    /* lever PSR (dev1129 KVS): RADIANCE_KVRAM_PSR's policy (configure reads the switch; tests set it after) */
    void    set_psr(bool on) { psr_ = on && !follow_; }
    bool    psr() const { return psr_; }

    /* ---- lever KSL: the slot cache's loan to the expert slab (lend mode only; tokens from the top) ---- */
    bool    lend_on() const { return lend_ && on(); }
    int64_t lend_tokens() const { return lend_tok_; }
    /* Every slot of every group, in loan tokens (the smallest group's). */
    int64_t lend_ceiling() const;
    /* Tokens every group holds free above its highest occupied slot, less `keep`; never negative. */
    int64_t spare_tokens(int64_t keep);
    /* Moves the mark. Growing past a slot that holds a block is refused (RAD_E_STATE); shrinking always succeeds -- the
     * caller has moved the slab out of those slots first (Engine::loan_tick, the reclaim hook). */
    int     set_lend(int64_t tokens);
    /* The prompt path's synchronous recall: drain every rank's slab to `tokens` before returning (RAD_OK), or fail. */
    void    set_reclaim(std::function<int(int64_t tokens)> f) { reclaim_ = std::move(f); }
    /* Tokens a reclaim gives back at least (the engine sets two prefill chunks). */
    void    set_lend_step(int64_t tokens) { lend_step_ = tokens > 0 ? tokens : 1; }
    /* Tests only: 1 = take_slot ignores the live mark (a lent slot promoted into: a negative control). */
    void    set_lend_test_mut(int m) { lend_mut_ = m; }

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
        std::vector<int32_t> free;      /* free slots (a stack; lever KSL: a min-heap, lowest slot first) */
        int64_t bs = 1;                 /* block size (tokens a slot) */
        int32_t hi = -1;                /* lever KSL: no slot above this holds a block (lowered lazily) */
        std::deque<int32_t>  orphans;   /* slots made orphans, oldest first (entries may be stale) */
        uint64_t demote_epoch = 0;      /* bumped by every eviction of a resident block */
        bool all = false;               /* KVIX: the strict class */
        std::vector<int32_t> readers;   /* KVIX: slot -> live sequences pinning it */
        std::deque<int32_t>  idle;      /* KVIX: resident slots no one pins, oldest release first (entries may be stale) */
    };
    struct S {
        int32_t  idx = -1;
        int64_t  last = -1;                  /* the last step it was in */
        int64_t  last_prompt = -1;           /* lever PSR: the last step it had prompt rows in */
        std::vector<int64_t>  wm;            /* per group: table entries [0, wm) were all resident at epoch */
        std::vector<uint64_t> wm_epoch;
        std::vector<std::vector<int32_t>> owned;   /* per group: slots it took (stale entries allowed) */
        /* KVIX, per group (strict ones): table entries [0, cov.size()) are covered -- (block, slot), each slot pinned once by
         * this sequence (slot -1: an id out of range, nothing pinned) */
        std::vector<std::vector<std::pair<int32_t, int32_t>>> cov;
    };
    std::vector<G> g_;
    std::unordered_map<uint64_t, S> seqs_;
    std::vector<uint64_t> idx_seq_;          /* sequence index -> id (0 = free index) */
    std::vector<int32_t>  idx_free_;
    int64_t step_ = 0;
    KvramStats st_;
    bool    lend_ = false;           /* lever KSL */
    int64_t lend_tok_ = 0;
    int64_t lend_step_ = 1;
    int64_t need_hint_ = 0;          /* lever KSL: tokens the mandatory walk in progress still needs (one reclaim, not one a step) */
    int     lend_mut_ = 0;
    bool    follow_ = false;         /* VRAM audit 26.11. (track K): FOLLOW mode */
    bool    orphan_drop_ = false;    /* VRAM audit 26.11. (track K): RADIANCE_KVRAM_ORPHAN_DROP=1 */
    bool    psr_ = false;            /* lever PSR (dev1129 KVS): RADIANCE_KVRAM_PSR=1 */
    std::function<int(int64_t)> reclaim_;

    int64_t live_slots(const G& g) const {
        const int64_t l = lend_tok_ / (g.bs > 0 ? g.bs : 1);
        return g.n_slots - (l < g.n_slots ? l : g.n_slots);
    }
    void    free_push(G& g, int32_t s);
    int32_t free_pop(G& g);         /* -1 when no free slot below the live mark (lend mode) or none at all */
    void    note_used(G& g, int32_t s) { if (s > g.hi) g.hi = s; }

    int32_t seq_index(uint64_t seq);
    void    drop_seq(uint64_t seq, S& s, std::vector<KvramList>* out = nullptr);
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
    /* ---- KVIX: the strict class ---- */
    bool    any_all_ = false;
    void    ix_release(size_t gi, S& s, size_t from);   /* unpin cov entries [from, ...) */
    void    ix_check(size_t gi, S& s, const std::vector<int32_t>& table);   /* drop a cov suffix the table no longer has */
    int32_t ix_take(size_t gi, const std::vector<char>& in_step, std::vector<KvramList>* out);
    /* Cover the table from cov.size() on; false when a slot could not be had (the rest left in place). */
    bool    ix_walk(size_t gi, S& s, const std::vector<int32_t>& table, const std::vector<char>& in_step,
                    std::vector<KvramList>* out);
};

}  /* namespace rad */
