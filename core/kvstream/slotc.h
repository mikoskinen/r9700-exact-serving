/* slotc.h -- Qwen build lane, lever KVSC (RADIANCE_FN4_KVS_SLOT, kvstream/plan.h): a streamed group's prefill stage as a
 * SLOT CACHE of whole blocks, host-authoritative, kept across a prompt's pieces.
 *
 * Today (stage.h) every staged pass copies, for each bound layer, its sequences' whole history from the host mirror into a
 * one-layer stage at block-id identity, so a prompt's n-th piece moves its history again (the AgentX pieces' context term:
 * ~0.45 ms a 1k of context a piece). Here the same allocation (the stage funded beside the ring, kvs_apart) holds EVERY bound
 * layer of `S` whole blocks; a block keeps its slot from pass to pass, and a pass copies only what it does not hold.
 *
 * What a slot holds (the exactness argument):
 *   - the mirror is the only copy that counts, as today; a slot is VALID when it holds the mirror's bytes of its block, which
 *     only a DMA copy from the mirror (a promotion) makes it;
 *   - every block a pass of any kind may write is marked invalid at that pass's build: a slot-view build marks its sequences'
 *     blocks from floor(ctx / block) to the table's end (the identity store writes them in the pass, the sequence's decode and
 *     drafts later), any other build marks each of its sequences' blocks from floor(lower bound of its write position / block);
 *     a freed block id drops its slot; a pass on today's stage view (it writes the whole allocation) drops every slot;
 *   - a slot-view pass reads its history only from VALID slots (every invalid or absent block it names is promoted before its
 *     first reader), and its own tokens from the identity store, exactly the bytes today's stage gives it.
 * So a slot-view pass reads the bytes today's stage copy would have brought, at other addresses: the kernels, the operation
 * order and the arithmetic are today's. qsa_select ranks by block INDEX and only looks page ids up (libref ref_qsa.cpp), so
 * the slots in place of ids select the same blocks in the same order.
 *
 * Which passes: a build whose pass takes the stage view (kv_pass_view) and holds no decode rows (a lone prefill step's trunk
 * pass and its MTP history pass) and whose sequences' blocks all fit `S`. Every other staged build (a MIXED / ridden pass, one
 * that does not fit) takes today's one-layer stage view word for word. Ring passes are untouched.
 *
 * Addressing: a slot-view build hands the architecture a block table whose entries are slots (`slot_table`, this rank's,
 * past the slots in the stage allocation) in place of the slab's; the slab's real table is left for the advance kernels. The
 * identity store takes the translated flat slots from rad_kv_stage_slots(); the streamed store keeps the real ones (mirror and
 * ring). The pass key reads the block table's address, so a slot-view pass is never played as a stage-view one.
 *
 * Copies: at the build, per rank, one DMA list a bound layer (the promoted runs of that layer), the event of each armed in
 * stream order; form 1 takes one ride for the first list (they start behind every pass already on the stream), form 2 (AHEAD)
 * starts them at once on host-armed fresh signals when every block they read was last marked by a completed step and every
 * slot they overwrite was last used by one (else form 1). Each layer's store waits for its own list (kvstage_run).
 *
 * Eviction: free slots first, then occupied slots no sequence of the build names, by (pinned, last use): a block of a
 * sequence that still has prompt to prefill is pinned for kPinSteps steps from its last piece.
 */
#pragma once
#include <atomic>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "rad_device.h"
#include "rad_runtime.h"

namespace rad {


/* One build as the slot cache sees it (BatchBuilder::build hands it over after its upload is issued). */
struct KVSlotSeq {
    uint64_t       seq = 0;
    int32_t        ctx = 0;          /* the first position this build writes for the sequence */
    int32_t        n = 0;            /* its rows */
    bool           dev = false;      /* ctx is only an upper bound (advance.h); the cache uses its own lower bound */
    bool           more_prompt = false;   /* prompt tokens left after this build (a pinned history) */
    const std::vector<int32_t>* table = nullptr;   /* the KV manager's table of the streamed group */
};
struct KVSlotBuild {
    int      step = 0;
    int      phase = 0;
    int64_t  n_tok = 0, n_seq = 0;
    int      n_spec = 0;
    int      draft_pass = 0;
    int64_t  n_seq_decode = 0;
    int64_t  pitch = 0;                    /* the build's block-table pitch (entries a row) */
    const int32_t* slot_h = nullptr;       /* [n_tok] the build's real flat slots (host staging) */
    std::vector<KVSlotSeq> seqs;
};

/* Per rank: what a build hands back for that rank's batch (the device pointers stay fixed for the engine's life). */
struct KVPoolBinding;
struct KVSlotRankIO {
    int        device = 0;
    RadStream  stream = nullptr;
    KVPoolBinding* kb = nullptr;           /* the rank's binding of the group (its slot view, arrays, events) */
    const RadKVStream* mirror = nullptr;   /* the rank's own mirror */
};

class KVSlotCache {
public:
    /* `group`: the streamed group; `blocks`: its id space; `layers`: bound layers; `bb`: one layer's block bytes; `bs`:
     * tokens a block; `slots`: S; `max_rows` / `max_blocks` / `max_tok`: the translated arrays' bounds. */
    int  configure(int group, int64_t blocks, int layers, int64_t bb, int64_t bs, int64_t slots, int64_t max_rows,
                   int64_t max_blocks, int64_t max_tok, int mode, const std::vector<KVSlotRankIO>& ranks);
    void fini();
    bool on() const { return mode_ > 0; }
    int  group() const { return group_; }
    int64_t slots() const { return S_; }

    /* After a build's upload: decide its view, promote, translate. Returns 1 when the build takes the slot view (its
     * batches then name `slot_table`), 0 when not, < 0 on a failure (the build fails). */
    int  on_build(const KVSlotBuild& b);
    /* A block id the KV manager freed (refcount 0): it loses its slot. */
    void freed(int32_t group, int32_t block);
    /* Rank r's translated block table on the card (fixed for the engine's life). */
    int32_t* table_dev(int r) const { return r >= 0 && (size_t)r < d_table_.size() ? d_table_[(size_t)r] : nullptr; }

    /* Counters for the startup / periodic line and the tests. */
    struct Stats {
        int64_t slot_builds = 0, stage_builds = 0, wipes = 0, promoted_blocks = 0, kept_blocks = 0, fresh_blocks = 0,
                evicted_blocks = 0, ahead_builds = 0, ordered_builds = 0, unfit_builds = 0, lists = 0, ranges = 0;
        int64_t bytes = 0;   /* bytes copied, every rank */
    };
    const Stats& stats() const { return st_; }

    /* Host test access (core/kvstream tests): the residency and validity of a block, the slot's block. */
    int32_t slot_of(int32_t block) const { return block >= 0 && (size_t)block < res_.size() ? res_[(size_t)block] : -1; }
    bool    valid(int32_t slot) const { return slot >= 0 && slot < S_ && valid_[(size_t)slot] != 0; }
    int32_t block_of(int32_t slot) const { return slot >= 0 && slot < S_ ? blk_[(size_t)slot] : -1; }
    /* Tests: what the last slot-view build promoted (block, slot) in copy order, and its translated arrays (host). */
    const std::vector<std::pair<int32_t, int32_t>>& last_promotions() const { return last_prom_; }
    const std::vector<int32_t>& last_table() const { return h_table_; }
    const std::vector<int32_t>& last_flat() const { return h_flat_; }
    /* Tests: break one rule (0 none; 1 skip the invalidation of a slot-view build's written blocks, 2 skip the free hook,
     * 3 skip the wipe of a stage-view build, 4 skip promotions of invalid resident blocks, 5 skip the other builds'
     * invalidation). A mutation the model test does not catch is a missing test. */
    static std::atomic<int>& test_mutation();

    static constexpr int kPinSteps = 64;

private:
    int  ensure(const KVSlotBuild& b);
    void mark_written(const KVSlotBuild& b, bool slot_view);
    void wipe();
    int  issue(const KVSlotBuild& b, bool ahead);
    int  translate_and_upload(const KVSlotBuild& b);
    void report(const KVSlotBuild& b, int64_t promoted, bool ahead);
    void evict_slot(int32_t s);
    int32_t take_free();

    int     mode_ = 0, group_ = -1, L_ = 0;
    int64_t nb_ = 0, bb_ = 0, bs_ = 0, S_ = 0;
    int64_t max_rows_ = 0, max_blocks_ = 0, max_tok_ = 0;
    std::vector<KVSlotRankIO> ranks_;
    std::vector<int32_t> res_;        /* block -> slot, -1 */
    std::vector<int32_t> blk_;        /* slot -> block, -1 */
    std::vector<uint8_t> valid_;      /* slot holds its block's mirror bytes */
    std::vector<int32_t> last_use_;   /* slot: step of the last slot-view build naming it */
    std::vector<int32_t> pin_until_;  /* slot: pinned while step <= this */
    std::vector<int32_t> dirty_step_; /* block: the build (seq number) that last marked it invalid */
    std::vector<int32_t> need_;       /* slot: stamp of the build that needs it */
    std::vector<int32_t> prom_stamp_; /* slot: stamp of the build that copies into it */
    int32_t              stamp_ = 0;
    std::vector<int32_t> free_;       /* free slots, a stack (pops the lowest first after a wipe) */
    int32_t stage_view_step_ = -1;    /* last build (seq) on today's stage view (it wrote the whole allocation) */
    int32_t last_slot_step_ = -1;     /* last slot-view build (seq): its passes read and write slots */
    /* form 2's completion watermark: an event a rank recorded at every build (every pass of every earlier build is issued
     * by then: the rank threads are parked while a build runs); done_seq_ = the newest build whose events have completed,
     * so every pass of a build < done_seq_ has run */
    int32_t build_seq_ = 0, done_seq_ = 0;
    std::vector<std::vector<RadEvent>> mark_ev_;   /* [kMarks][rank] */
    std::vector<int32_t> mark_seq_;                /* [kMarks]: the build seq that recorded it, -1 none */
    static constexpr int kMarks = 64;
    void note_build_mark();
    int32_t trunk_step_ = -1;         /* the step whose trunk build took the slot view, and its sequences */
    std::vector<uint64_t> trunk_seqs_;
    std::vector<std::pair<int32_t, int32_t>> prom_, last_prom_;   /* (block, slot) to copy this build */
    std::vector<int32_t> h_table_, h_flat_;
    std::vector<int32_t*> d_table_, d_flat_;   /* per rank */
    int     buf_at_ = 0;
    Stats   st_;
    /* the sequences' lower bounds of their write positions (the smallest ctx a non-device row of theirs had) */
    struct Lo { int32_t lo; int32_t step; };
    std::unordered_map<uint64_t, Lo> lo_;
    int32_t lo_of(uint64_t seq, int32_t ctx, bool dev, int step);
};

/* The engine's one instance (null when the lever is off). */
KVSlotCache* kvslot();
void         kvslot_set(KVSlotCache* c);

/* What the batch builder and the KV manager call, as plain function pointers set by kvslot_set: they reach the cache without
 * linking it (a test binary linking the scheduler but not the cache keeps its weak device fakes: tests/CMakeLists.txt,
 * RAD_TEST_CORE). All null while the lever is off. */
struct KVSlotHooks {
    void*    self = nullptr;
    int      group = -1;
    int      (*on_build)(void* self, const KVSlotBuild& b) = nullptr;
    void     (*freed)(void* self, int32_t group, int32_t block) = nullptr;
    int32_t* (*table_dev)(void* self, int rank) = nullptr;
};
inline KVSlotHooks& kvslot_hooks() {
    static KVSlotHooks h;
    return h;
}

}  /* namespace rad */
