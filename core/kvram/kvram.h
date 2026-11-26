/* kvram.h -- KVRAM: paged KV groups whose bytes live in host RAM (24.11.2026, DeepSeek's latent).
 *
 * A group the architecture declares host-backed (rad_kv_group_host_backed) keeps every block in a
 * pinned host mirror -- per rank, layer-major, block-id addressed, the same address on host and
 * card -- and the card holds a SLOT POOL that caches whole blocks, with a residency map `res`
 * (device, one int32 a block: its slot, or -1). Readers take the slot when `res` names one and the
 * mirror row in place over the link otherwise; writers write the mirror always and the slot when
 * resident (write-through), so the mirror is always complete and a slot never stale. The engine
 * moves blocks between the two only between passes, with one kernel (kvram_apply) on the rank's
 * compute stream: promote = copy the mirror rows into a slot, then name it in `res`; clear = -1.
 * A reader therefore sees either map, and both name the same bytes: outputs are bit-identical to
 * the same start without KVRAM.
 *
 * What fills the slots (residency.h): a sequence with prompt rows in a step is made fully resident
 * before the pass; decode sequences keep their slots while there is room and read the rest in place;
 * a resident sequence's new blocks join in batches; victims are blocks no running sequence owns,
 * then sequences not in the step, then decode sequences of the step, least recently used first.
 * The leader decides for both nodes of a pipeline and ships the lists in the step frame.
 *
 * Switches (read once; unset = KVRAM off, today's program):
 *   RADIANCE_KVRAM=1            take host-backed declarations (both nodes)
 *   RADIANCE_KVRAM_SLOTS=P      the slot cache's share of the paged KV pool, percent (default 50, 0..95)
 *   RADIANCE_KVRAM_SLOT_TOKENS=N  the slot cache in tokens instead (tests: tiny pools force churn)
 *   RADIANCE_KVRAM_TOKENS=N     cap the paged token count (and so the mirror) at N tokens
 *   RADIANCE_KVRAM_TAIL=B       a resident sequence's new blocks join every B blocks (default 64)
 *   RADIANCE_KVRAM_DEC_MB=M     promotions for decode sequences, MiB a step a rank (default 8)
 *   RADIANCE_KVRAM_VERIFY=N     debug: every N steps, every resident slot compared with its mirror rows
 *   RADIANCE_KVRAM_LEND=1       lever KSL (tp8 loop D138): the slot cache lends its free top slots to the expert slab as the
 *                               KV cache lends its unheld blocks (one process only: a pipeline node lends no KV); slots are
 *                               taken lowest first, a live mark keeps the residency below the loan, and a prompt that needs a
 *                               lent slot takes it back synchronously before anything is evicted. Unset = today's program.
 *   RADIANCE_KVRAM_LEND_KEEP=N  lever KSL: tokens of free slots the slot cache keeps in hand below the loan (default 0 = two
 *                               prefill chunks)
 *   RADIANCE_KVRAM_TEST_MUT=K   tests only: 1 skip a promotion's copy, 2 skip the clear of freed
 *                               blocks, 3 the writer skips the mirror (libref), 4 the follower skips
 *                               the leader's records, 5 each step frame carries only its own lane's
 *                               records and a held frame (leader head segments) takes them when made,
 *                               not when sent -- the order before tp8 loop D143 (negative controls)
 */
#pragma once
#include <cstdint>

namespace rad {

struct KvramKnobs {
    bool    on = false;
    int     slot_pct = 50;
    int64_t slot_tokens = 0;    /* > 0: overrides slot_pct */
    int64_t tokens_cap = 0;
    int64_t tail_blocks = 64;
    int64_t dec_bytes = 8ll << 20;
    int64_t verify_every = 0;
    int     test_mut = 0;
    bool    lend = false;          /* lever KSL: RADIANCE_KVRAM_LEND=1 */
    int64_t lend_keep = 0;         /* lever KSL: RADIANCE_KVRAM_LEND_KEEP tokens (0: two prefill chunks) */
};

/* Read once from the environment. */
const KvramKnobs& kvram_knobs();

}  /* namespace rad */
