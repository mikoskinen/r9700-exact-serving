/* bks.h -- Qwen KV-capacity step L3, lever BKS (RADIANCE_FN4_KVS_BKS=<tokens>, kvstream/plan.h; qwen-cstruct LOG [KV-L3]):
 * the QSA block keys (a dense-read group beside a streamed sibling: kv_qsa_bkey beside kv_attn) resident for the ACTIVE set
 * only. The group keeps its id space (the sibling's, RADIANCE_FN4_KVS_CTX: what the allocator, refcounts, block tables and
 * the prefix cache count -- none of them changes), but its device pool backs `n_slots` blocks (the start's <tokens>), every
 * layer, and each block id that has a slot is RESIDENT there:
 *
 *   - a block a SEQUENCE holds (its references less the prefix cache's mark: refcount - cached) is PINNED: resident, and its
 *     slot never changes while it is held, so a block-table row the card holds stays valid (the builder restages a row only
 *     where the manager's table changed, BtMirror);
 *   - a block only the prefix cache holds keeps its slot until a pin needs one (least recently unpinned first); its bytes then
 *     go to the group's pinned host copy (KVBksHost: the id space, layer-major, each rank its own) unless the copy already
 *     holds them (a block loaded from it: whole cached blocks are never written again), and the block is off the card;
 *   - a cached block a sequence adopts again (a prefix hit, a rejoin) is pinned into a slot and its bytes copied back;
 *   - a block that is freed gives its slot back (nothing is copied: no one reads it again);
 *   - a freshly handed-out block takes a slot with nothing copied (its sequence writes it before anything reads it).
 *
 * The manager (rank 0's: it hands out every rank's ids) reports every reference change (note()); the decisions queue copies:
 * WRITE-BACKS (a slot's bytes to the host copy at the evicted id's row) and LOADS (the host copy's row to the slot). The
 * batch builder issues them on every rank's compute stream at the next build, before its upload (issue(): one copy list of
 * the write-backs, then one of the loads that are still current, each list stream-ordered by the device: a list starts after
 * everything before it on the stream and the stream waits for it). Every pass that read an evicted slot was issued before
 * that build, and every pass that reads a loaded slot after it. The builder translates the group's block-table entries and
 * flat slots: id -> slot (translate_row / slot_of).
 *
 * Exactness (rule A): the kernels that read or write the group address it only through its block table (qsa_work's page =
 * the table entry, qsa_block_key writes the page, qsa_score / qsa_score_part read the pages of a sequence's complete blocks;
 * a page < 0 is "none"), so a table naming slot s(b) where today's names id b gives every kernel the same bytes at another
 * address, in the same order, with the same launches: the slot holds b's bytes because b was written there (a sequence's own
 * block) or copied there from the host copy that holds b's bytes since its write-back (a copy of every layer, in stream
 * order before the pass), and no other block shares the slot while b is pinned. The pool's layer stride is n_slots blocks
 * (the binding's shape and stride follow the plan). Only the addresses differ.
 *
 * Lever BKSR (RADIANCE_FN4_BKS_RANGES=1 at start, qamd-bksr 03.12.2026; off = today's blits): the SAME two lists as ONE ranged copy
 * a list a rank (rad_memcpy_ranges_async: the card's copy kernel, one workgroup a range, the range list read from pinned host memory
 * when the kernel runs). Today each (run, layer) is its own rad_memcpy_async blit on the compute stream, issued rank after rank before
 * the build's upload: a returning session's prefix reloaded into scattered slots is ~10^5 blits (FX1F4 AgentX: 56,672 blocks in
 * 108,290 segments held 21-32 decoding sequences 3.16 s; ~20-30 us a segment). The ranged form copies the same bytes to the same
 * addresses (ranges = the runs of lists(), cut into pieces of <= 4 KiB, as offsets from the rank's two bases: every rank's layer
 * strides are rank 0's), on the same stream, write-backs (one dispatch) before loads (one dispatch), so every pass that read an
 * evicted slot still runs before its write-back is overwritten and every pass that reads a loaded slot after the load (rule A:
 * only the copy's launch shape changes). Within one list no two ranges write the same bytes (a host row is written back once a
 * build: a block loaded from its host copy is clean and never written back; a slot is loaded once a build: lists()'s "once a
 * slot") and no range reads what its own list writes (write-backs read slots, write host rows; loads the reverse), so the kernel's
 * unordered workgroups give the list-order result. The range lists live in two pinned buffers (double-buffered, an event a rank
 * each): a buffer is refilled only after every rank passed the copies that read it.
 *
 * Capacity: the pinned blocks never exceed n_slots: the manager's room (n_slots - pinned) bounds what ensure() hands out
 * (available_blocks), and adopt() / rejoin() refuse (RAD_E_FULL) a hit whose blocks would not fit, before any reference
 * moves; the scheduler then waits or re-plans as for a full pool. Size <tokens> above the running set's context.
 *
 * qwen4-bksh lever BKSH (RADIANCE_FN4_BKSH, kvstream/plan.h; set_shard): the slots fall in `parts` CLASSES (slot s is class s % parts,
 * held by rank s % parts alone, at its compact row s / parts) and block j of a sequence -- its position in the group's table -- is
 * class (j / 16) % parts (the architecture's owner rule, libr4d r4d_qsa_part.h). The manager names a block's position when it hands
 * the block out (set_class: kept while the block lives, so a cached block that comes back pins into its own class again); a pin
 * takes a free slot of the block's class, else evicts the least recently unpinned slot OF THAT CLASS; each rank's copy lists carry
 * only its class's (slot, id) pairs at its compact rows (mode 1), or today's lists at today's rows plus its class's loads at the
 * compact rows (mode 3, both stores: write-backs from today's rows). Rule A: every rank holds the same bytes at the same rows for the
 * blocks its kernels read -- the shard ops read only the rank's class (a block's slot is its owner's) -- and today's argument holds
 * class by class (a pinned block never moves; a load is current; write-backs before loads). Room: per class (n_slots / parts less
 * that class's pins); room() is the smallest class's, times parts, less a margin of kShardSlack blocks a class (a request's new
 * blocks at consecutive positions put at most n / parts + 33 in one class), and fits() checks a hit's blocks class by class. */
#pragma once
#include "device/device.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>

namespace rad {

/* One rank's addresses for the copies. */
struct KVBksRank {
    int       device = 0;
    RadStream stream = nullptr;           /* the rank's compute stream (the builder's upload stream) */
    uint8_t*  dev = nullptr;              /* the group's pool base (layer 0, slot 0) */
    int64_t   dev_layer_stride = 0;       /* n_slots * layer block bytes */
    uint8_t*  host = nullptr;             /* KVBksHost::host */
    int64_t   host_layer_stride = 0;      /* n_ids * layer block bytes */
};

class KVBks {
public:
    /* Configure for `group` (n_ids ids, n_slots slots, n_layers layers of `layer_bytes` a block, `block_size` tokens a block).
     * Every slot free, every id off the card. */
    int configure(int32_t group, int64_t n_ids, int64_t n_slots, int64_t n_layers, int64_t layer_bytes, int64_t block_size);
    void set_ranks(const std::vector<KVBksRank>& r) { ranks_ = r; }
    /* Off (tests). */
    void reset();
    /* lever BKSH: shard the slots over `parts` classes (n_slots a multiple of parts), `mode` 1 = the compact rows only, 3 = today's rows
     * and the compact rows after them (kvstream/plan.h). parts 1 = today. Call after configure(), before any note(). */
    int set_shard(int parts, int mode);
    int parts() const { return parts_; }
    int shard_mode() const { return smode_; }
    /* lever BKSH: the class of block `id`, handed out at position `pos` of its sequence's table (the manager, before the block's
     * first pin): (pos / 16) % parts; pos < 0 = unknown (its pin then refuses). Ignored at parts 1. */
    void set_class(int32_t id, int64_t pos);
    int class_of(int32_t id) const { return parts_ > 1 && id >= 0 && (size_t)id < cls_.size() ? (int)cls_[(size_t)id] : 0; }
    /* lever BKSH: whether a hit's blocks, those not pinned now, fit their classes' room (today: their count <= room()) */
    bool fits(const std::vector<int32_t>& blocks) const;
    /* lever BKSH: a class's room (slots not pinned) */
    int64_t class_room(int c) const;
    static constexpr int64_t kShardSlack = 48;

    int32_t group() const { return group_; }
    int64_t n_ids() const { return n_ids_; }
    int64_t n_slots() const { return n_slots_; }
    int64_t n_layers() const { return n_layers_; }
    int64_t layer_bytes() const { return lbb_; }
    int64_t block_size() const { return bs_; }

    /* The manager's report: block `id` now has `rc` references, `held` of them sequences' (rc less the cache's mark). Makes
     * the block resident and pinned (held > 0), evictable (rc > 0, held 0) or gone (rc 0). RAD_E_FULL when a block must be
     * pinned and every slot is pinned (the callers check room() first: an engine bug; logged). */
    int note(int32_t id, int32_t rc, int32_t held);
    /* Slots a new pin may take (n_slots less the pinned; lever BKSH: the smallest class's, times parts, less the margin) */
    int64_t room() const {
        if (parts_ <= 1) return n_slots_ - pinned_;
        int64_t m = INT64_MAX;
        for (int c = 0; c < parts_; ++c) m = std::min<int64_t>(m, class_room(c));
        return m > kShardSlack ? (m - kShardSlack) * parts_ : 0;
    }
    int64_t pinned_count() const { return pinned_; }
    bool pinned(int32_t id) const { return id >= 0 && id < (int32_t)st_.size() && (st_[(size_t)id] & kPinned); }
    /* The block's slot, -1 when it is not on the card. */
    int32_t slot_of(int32_t id) const {
        return id >= 0 && (size_t)id < slot_.size() ? slot_[(size_t)id] : -1;
    }
    /* The builder's translation of `n` table entries in place: an id >= 0 becomes its slot. False (nothing defined) when an
     * entry names a block that is not pinned: a held block is always pinned, so a table naming another is an engine bug. */
    bool translate_row(int32_t* w, int64_t n) const;
    /* One flat slot: `flat` = id * block_size + offset (KVGeom::slot) -> slot * block_size + offset; -1 stays -1; -2 when
     * the block is not resident (an engine bug). */
    int32_t translate_flat(int32_t flat) const;

    /* The copies queued since the last issue(), as one rank's two lists (write-backs, then the loads still current). Pure:
     * the queue is kept. Lever BKSH: rank `ri`'s (its class's pairs at its compact rows; under mode 3 today's lists and its
     * class's loads at the compact rows); ri < 0 = today's (every pair at today's rows). */
    void lists(const KVBksRank& r, std::vector<RadCopySeg>* wb, std::vector<RadCopySeg>* ld, int ri = -1) const;
    /* lever BKSH: rank ri's lists as ranges of its two bases (as ranges()); *segs the segments its lists() would give, *wsegs those of
     * its write-backs */
    void ranges_rank(int ri, std::vector<RadCopyRange>* wb, std::vector<RadCopyRange>* ld, int64_t cut, int64_t* segs = nullptr,
                     int64_t* wsegs = nullptr) const;
    /* lever BKSR: the queued copies as ranges of a rank's two bases (src / dst offsets from `dev` / `host`), the runs of lists()
     * cut into pieces of at most `cut` bytes; *segs gets the segment count lists() would give a rank (runs x layers). Pure. */
    void ranges(std::vector<RadCopyRange>* wb, std::vector<RadCopyRange>* ld, int64_t cut, int64_t* segs = nullptr) const;
    /* The form issue() takes: 1 = ranged (RADIANCE_FN4_BKS_RANGES=1 at start), 0 = today's blits. Tests store it. */
    static std::atomic<int>& ranged_form();
    /* lever BKSR's launch split (qwen4-prelim-core-bksr, 04.12.2026): the most ranges ONE rad_memcpy_ranges_async carries. The copy
     * kernel runs a 256-thread workgroup a range and an AQL dispatch counts its grid in 32-bit work-items, so one launch must stay
     * under 2^32 / 256 = 16,777,216 ranges (a 1M session's scattered reload is ~2.9 M ranges a list; several in one build can pass
     * it). A longer list goes as several launches of at most range_chunk() ranges, in list order, on the same stream: a list's
     * ranges write disjoint bytes and read none of the bytes their own list writes, so any split gives the list's bytes (rule A).
     * Default kRangeChunk; tests store a small value (a value above kRangeChunk is capped there). */
    static constexpr int64_t kRangeChunk = (int64_t)1 << 23;
    static std::atomic<int64_t>& range_chunk();
    /* Issue the queued copies on every rank's stream (two lists a rank, write-backs first), then clear the queue. RAD_OK with
     * nothing queued. */
    int issue();
    /* Drop the queue (tests that executed lists() themselves). */
    void clear_queue();
    bool queued() const { return !wb_.empty() || !ld_.empty(); }

    /* Counters (rank 0's decisions). */
    struct Stats {
        int64_t pins = 0, fresh = 0, loads = 0, writebacks = 0, clean_evictions = 0, evictions = 0, frees = 0;
        int64_t issues = 0, wb_segs = 0, ld_segs = 0, max_wb = 0, max_ld = 0, max_pinned = 0, refused = 0, full = 0;
        /* lever BKSR: ranged builds, dispatches (a list a rank), ranges (a rank), bytes (a rank), the most ranges in one build */
        int64_t rng_issues = 0, rng_dispatches = 0, rng_ranges = 0, rng_bytes = 0, max_rng = 0;
    };
    const Stats& stats() const { return stats_; }
    void note_refused() { ++stats_.refused; }

    /* Tests: break one rule (0 none; 1 a load not queued, 2 a write-back not queued, 3 a pinned block put in the evictable
     * list too (a pin taking a held block's slot), 4 the loads issued before the write-backs, 5 a clean block's host copy
     * trusted after a fresh re-use of its id (the clean mark kept on a free); lever BKSH: 6 a block's position ignored (every
     * block class 0), 7 a rank's lists carrying every class's pairs). A mutation the byte model does not catch is a missing
     * test. */
    static std::atomic<int>& test_mutation();

private:
    static constexpr uint8_t kLive = 1, kPinned = 2, kClean = 4;
    int32_t take_slot(int c = 0);        /* a free slot (of class c), else the least recently unpinned block's (evicted); -1 none */
    void lru_push(int32_t s);
    void lru_drop(int32_t s);
    /* lever BKSH */
    int parts_ = 1, smode_ = 0;
    std::vector<int8_t> cls_;                     /* id -> its class, -1 unknown (parts > 1 only) */
    std::vector<std::vector<int32_t>> cfree_;     /* a class's free slots, a min-heap (parts > 1; free_ otherwise) */
    std::vector<int32_t> chead_, ctail_;          /* a class's evictable slots, least recently unpinned first */
    std::vector<int64_t> cpinned_;
    int  issue_shard();
    int  issue_ranged_shard();
    /* the (pair, rows) runs of a rank: today's rows (ri < 0) or rank ri's compact rows; `wb` the write-backs' pairs */
    template <class F> void runs_of(const std::vector<std::pair<int32_t, int32_t>>& q, bool wb, int ri, F&& emit) const;
    void loads_current(std::vector<std::pair<int32_t, int32_t>>* cur) const;

    int32_t group_ = -1;
    int64_t n_ids_ = 0, n_slots_ = 0, n_layers_ = 0, lbb_ = 0, bs_ = 0;
    std::vector<int32_t> slot_;          /* id -> slot, -1 off the card */
    std::vector<int32_t> id_;            /* slot -> id, -1 free */
    std::vector<uint8_t> st_;            /* id: kLive | kPinned | kClean */
    std::vector<int32_t> free_;          /* free slots, a min-heap */
    std::vector<int32_t> prev_, next_;   /* the evictable slots, least recently unpinned first */
    std::vector<uint8_t> in_lru_;
    int32_t head_ = -1, tail_ = -1;
    int64_t pinned_ = 0;
    std::vector<std::pair<int32_t, int32_t>> wb_;   /* (slot, id): the slot's bytes to the id's host row */
    std::vector<std::pair<int32_t, int32_t>> ld_;   /* (id, slot): the id's host row to the slot */
    std::vector<KVBksRank> ranks_;
    Stats stats_;
    /* issue()'s scratch */
    mutable std::vector<uint32_t> stamp_;
    mutable uint32_t cur_ = 0;
    /* lever BKSR: the two pinned range buffers (each with an event a rank, pending until every rank passed its copies) */
    struct RangeBuf {
        RadCopyRange*         host = nullptr;
        int64_t               cap = 0;
        std::vector<RadEvent> ev;
        bool                  pending = false;
    };
    RangeBuf rbuf_[2];
    int      rbuf_cur_ = 0;
    std::vector<RadCopyRange> rwb_, rld_;
    int  issue_ranged();
    void free_ranged();
};

/* The engine's one instance (null group = the lever is off). */
KVBks& kvbks();
inline bool kvbks_on() { return kvbks().group() >= 0; }

}  /* namespace rad */
