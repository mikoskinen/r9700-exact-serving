/* cst.h -- Qwen CORUN-STRUCT lane, lever CST (RADIANCE_FN4_KVS_CST=<tokens>, kvstream/plan.h; QAMD-KVCST): the one-layer
 * prefill stage of a streamed group at a FIXED capacity, addressed through TRANSLATED slots.
 *
 * Today (stage.h) the stage is the group's whole id space one layer deep, block b at b * block_bytes, so its VRAM grows with
 * RADIANCE_FN4_KVS_CTX (512 B a token a card on Flash-Next). Here it is `cap` blocks one layer deep whatever the id space,
 * and every staged pass reaches it through slots its build assigns:
 *
 *   - the build's STAGED sequences: every sequence of the pass, except the decode sequences of a pass that rides (lever
 *     RIDE, kvstream_ride_step: a trunk MIXED pass whose decode rows resolve and attend on the ring) -- exactly the
 *     sequences whose blocks today's stage copies for that pass (kvstream_step_runs / kvstream_enter);
 *   - their blocks get dense slots 0, 1, 2, ... in row order, table order; a block two sequences share gets one slot;
 *   - the architecture's block table (the build's `cst_table`) holds the slot of each staged row's block and the real id of
 *     every other row's (a riding decode row: its ring resolve maps real ids);
 *   - the identity store's flat slots (`cst_flat`) are the translated slot of each staged token's block (+ its offset in
 *     the block); -1 for a token of a row that is not staged (the store skips it: no reader); a row whose position the card
 *     sets (a history pass's verified rows) gets its translated slot from the advance, which computes it through a twin of
 *     the group (advance.h AdvGroup) whose table is `cst_table` and whose slots are `cst_flat`;
 *   - each layer's DMA list copies mirror block b to stage slot s(b), runs of consecutive (b, s) pairs (KVStageRun::dst).
 *
 * The exactness argument (rule A) is KVSC's (slotc.h): a translated pass reads, at other addresses, exactly the bytes today's
 * identity stage gives it -- the mirror's for every block its table names (copied whole, the same partial-block rule), its
 * own tokens from the identity store -- with today's kernels, operation order and launch shapes (the stage keeps depth 1
 * and stage.h's ordering rules 1-4: the same events and rides, only the list's destinations differ). qsa_select ranks by
 * block INDEX and only looks page ids up (and tests them for < 0), so slots in place of ids select the same blocks in the
 * same order. The pass key reads the block table's address, so a translated pass (cst_table) is never played as a pass on
 * the slab's table.
 *
 * Capacity: the staged blocks of one build must fit `cap`. A build that does not is never run on the stage: the scheduler
 * leaves a last piece out of BI5's decode turn when the turn's sequences would not fit (lever TLR's gate, kvcst_fits), and
 * any other build over the capacity is REFUSED by the builder (it fails, loudly, naming the union and the capacity).
 * The engine refuses the lever when the capacity is under one full table (a lone prompt must always fit).
 *
 * NOTE (the history pass): a staged pass that is not ridden stages EVERY sequence of the pass: the MTP head's history pass
 * of a MIXED step (draft_pass < 0, never ridden) and a MIXED pass whose decode depths differ copy every decode sequence's
 * whole history (FINDINGS 24.11. 11:06, 'the MTP history pass staged the full set as designed'). With CST such a step fits
 * only when the whole step's union fits `cap`; TLR's gate counts every sequence of the turn for that reason.
 */
#pragma once
#include "runtime/ctx.h"

#include <atomic>
#include <cstdint>
#include <vector>

namespace rad {

/* One row (sequence) of a build. */
struct KVCstRow {
    const std::vector<int32_t>* table = nullptr;   /* the KV manager's table of the streamed group */
    bool    staged = false;    /* its blocks are staged and its row translated; false: a riding decode row (real ids) */
    bool    dev = false;       /* its positions are the card's: the advance writes its flat slots (through the twin) */
    int64_t tok0 = 0;          /* its first token in the build's flat arrays */
    int64_t n_tok = 0;
};

struct KVCstBuild {
    int64_t pitch = 0;               /* the build's block-table pitch */
    int64_t bs = 0;                  /* tokens a block */
    int64_t bb = 0;                  /* one layer's block bytes (a block's pitch in a mirror row and in the stage) */
    int64_t cap = 0;                 /* stage slots, in blocks */
    int64_t n_blocks = 0;            /* the id space */
    const int32_t* slot = nullptr;   /* [n_tok] the build's real flat slots (host) */
    int64_t n_tok = 0;
    /* fill a riding row's table row with its ids (the model, tests); the builder leaves it (its card copies the slab's real
     * rows), so a MIXED build costs its staged rows only */
    bool    fill_riding = true;
    std::vector<KVCstRow> rows;
};

struct KVCstOut {
    std::vector<int32_t> table;      /* [rows x pitch]: a staged row's slots, another row's ids (fill_riding; else stale), -1
                                      * past a table */
    std::vector<int32_t> flat;       /* [n_tok]: a staged row's translated flat slots, -1 elsewhere */
    std::vector<KVStageRun> runs;    /* mirror offset -> stage offset (dst), consecutive (block, slot) pairs joined */
    std::vector<std::pair<int32_t, int32_t>> pairs;   /* (block, slot) in assignment order (tests) */
    int64_t blocks = 0;              /* distinct staged blocks = slots used */
    int64_t staged_rows = 0;
};

/* The translation of one build. translate() returns 0, 1 when the staged blocks exceed `cap` (`blocks` then says how many;
 * nothing else is filled), or < 0 for a build it cannot translate (a block id outside the id space, a table wider than
 * the pitch, a staged token whose block its table does not name). Its scratch is the object's, kept between builds. */
class KVCstMap {
public:
    int translate(const KVCstBuild& b, KVCstOut* out);
    /* Tests: break one rule (0 none; 1 a wrong translated entry, 2 a run missing from the DMA list, 3 a riding decode row
     * translated, 4 the store's flat slots left untranslated, 5 no capacity check). A mutation the byte model does not catch
     * is a missing test. */
    static std::atomic<int>& test_mutation();

private:
    std::vector<int32_t>  slot_of_;   /* block -> slot, valid where stamp_ == cur_ */
    std::vector<uint32_t> stamp_;
    uint32_t              cur_ = 0;
};

/* The engine's lever state, one per process (null config = the lever is off). The builder publishes each translated build's
 * DMA ranges here; kvstream_enter hands them to the staged pass that runs next on every rank (the ranks are parked while a
 * build runs and issue its pass before the next build, the invariant the step slab itself rests on). */
struct KVCstState {
    int     group = -1;              /* the streamed group; -1 off */
    int64_t cap = 0;                 /* stage slots (blocks) */
    int64_t bs = 0;                  /* tokens a block */
    int64_t bb = 0;                  /* one layer's block bytes */
    std::vector<KVStageRun> runs;    /* the last translated build's ranges */
    int64_t runs_build = -1;         /* its serial */
    bool    ride = false;            /* it rides (its decode rows kept their ids): the pass must ride too */
    /* counters (rank 0's view of the builds) */
    int64_t builds = 0, ridden = 0, dev_rows = 0, blocks = 0, max_blocks = 0, ranges = 0, refused = 0, cut = 0;
};
KVCstState& kvcst();
bool kvcst_on();

/* The scheduler's gate (lever TLR): whether a step whose sequences' tables hold `blocks` blocks (summed: a shared block counts
 * once per sequence, an upper bound of the union) fits the stage. Always true with the lever off. */
bool kvcst_fits(int64_t blocks);

}  /* namespace rad */
