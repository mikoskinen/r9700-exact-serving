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
 *   RADIANCE_KVRAM_ORPHAN_DROP=1  VRAM audit 26.11. (track K): a sequence's resident blocks are cleared when it ends instead of
 *                               kept in their slots as orphans (the prefix cache may still hold the blocks: a hit promotes
 *                               them again from the mirror), so the slots go back free -- under lever KSL to the loan's spare.
 *                               The leader / one process decides (the follower follows the records). Unset = orphans, today.
 *   RADIANCE_KVRAM_LEND_PAIR=1  VRAM audit 26.11. (track K): lever KSL on a two-node pipeline too (both nodes, with
 *                               RADIANCE_KVRAM_LEND=1; the rendezvous compares it): the leader plans lowest first and lends its
 *                               ranks' free top slots as one process does; the follower mirrors the leader's records
 *                               (residency.h FOLLOW mode), lends its ranks' free top slots and drains its slabs below every
 *                               slot a list promotes into before applying it. No KV block moves; unset = today (refused on a
 *                               pipeline with a warning).
 *   RADIANCE_KVIX_SLOT_TOKENS=N KVIX (tp8 loop, 28.11.2026): the slot cache of the STRICT class in tokens (the groups the
 *                               architecture declares rad_kv_group_host_backed_all: DeepSeek's index keys under RADIANCE_KVIX=1,
 *                               read over a sequence's whole history every step). Every sequence of a step is made wholly
 *                               resident in that class before the pass; a slot is pinned while a live sequence reads it, and
 *                               pinned slots are never victims; unpinned ones (a sequence ended, the prefix cache keeps the block)
 *                               are reused least recently released first; when the free and unpinned slots do not reach, the
 *                               live sequences NOT in the step are unpinned least recently stepped first, and only past that is
 *                               a row read in place (counted: 'in place'). Unset = the latent's slot tokens.
 *   RADIANCE_KVRAM_PSR=1        lever PSR (dev1129 KVS track, 29.11.2026; the leader / one process plans, a follower applies its
 *                               records as before): the latent slot cache serves PROMPT STEPS only -- a sequence with prompt rows
 *                               in a step is made wholly resident as before, but no decode sequence is promoted (no tail batches,
 *                               no RADIANCE_KVRAM_DEC_MB budget): decode rows read what is not resident in place, as libr4d's
 *                               decode-band gather reads it today (latent_gather: the selected entries once a (row, selection)
 *                               an index-source group). Victims: orphans first (as before), then sequences whose prompt is done
 *                               (their last step was a decode step) least recently stepped first, and only then sequences
 *                               still prefilling (a mid-prompt sequence evicted re-promotes its whole history at its next
 *                               chunk). So the cache can be sized for one step's prompt sequences (RADIANCE_KVRAM_SLOT_TOKENS)
 *                               instead of the sessions' working set. The stop line's PSR part: the largest step's mandatory
 *                               need (tokens), steps whose need passed the cache, victims by class. Which copy a reader takes
 *                               changes, never a byte it reads (exact by construction). Unset = today's policy word for word.
 *   RADIANCE_KVRAM_TEST_MUT=K   tests only: 1 skip a promotion's copy, 2 skip the clear of freed
 *                               blocks, 3 the writer skips the mirror (libref), 4 the follower skips
 *                               the leader's records (negative controls); 5 (VRAM audit 26.11. track K) the follower
 *                               skips its slab drain before a list under RADIANCE_KVRAM_LEND_PAIR=1; 6 (tp8 loop D143; 5 on
 *                               ds41-pp-dev, renumbered on this MXFP4 branch) each step frame carries only its own lane's
 *                               records and a held frame (leader head segments) takes them when made, not when sent -- the
 *                               order before D143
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
    bool    lend_pair = false;     /* VRAM audit 26.11. (track K): RADIANCE_KVRAM_LEND_PAIR=1 */
    bool    orphan_drop = false;   /* VRAM audit 26.11. (track K): RADIANCE_KVRAM_ORPHAN_DROP=1 */
    int64_t ix_slot_tokens = 0;    /* KVIX: RADIANCE_KVIX_SLOT_TOKENS (0 = the latent's) */
    bool    psr = false;           /* lever PSR (dev1129 KVS): RADIANCE_KVRAM_PSR=1 */
    bool    psr_guard = false;     /* lever PSG (dev1129 KVS round 2): RADIANCE_KVRAM_PSR_GUARD=1 (with PSR only) */
};

/* Read once from the environment. */
const KvramKnobs& kvram_knobs();

/* Lever PSG (dev1129 KVS round 2, 29.11.2026; RADIANCE_KVRAM_PSR_GUARD=1 beside RADIANCE_KVRAM_PSR=1): the step-composition guard.
 * The planning node's residency (KvramResidency::configure, not a follower) publishes the latent class's slot tokens (the smallest
 * latent group's slots x its block size) and its largest block size; the schedulers keep a step's prompt sequences' histories
 * inside it -- a prompt row whose sequence would take the step's need past it waits a step (before its KV, as lever SBT's rows do),
 * a lent prompt piece past it goes back to its inbox -- except the step's first prompt sequence, which always runs (a lone sequence
 * past the slots reads the rest in place, as before). 0 = off (unset, no PSR, or a follower): the schedulers' plans are the base's.
 * Composition only: rows are batch-invariant, so which prompt rows share a step moves no row's bytes. */
void    kvram_set_psg(int64_t slot_tokens, int64_t block);
int64_t kvram_psg_tokens();   /* 0 = off */
int64_t kvram_psg_block();    /* >= 1 */

}  /* namespace rad */
