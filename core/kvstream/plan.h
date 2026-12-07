/* plan.h -- the KV streaming policy, as arithmetic on a KVGroupPlan. Nothing here touches a device.
 *
 * A streamed group has two device views over one allocation (docs/KV-STREAMING.md §4.1):
 *
 *   ring   n_slots blocks deep, `n_layers` layer stripes, addressed through the residency map;
 *   stage  n_blocks blocks deep, one layer stripe, addressed by block id.
 *
 * The allocation is max(ring, stage), never the sum. The plan's `depth` is the staged view's stripe
 * count (1); the ring keeps the group's `n_layers` stripes.
 *
 * The VRAM budget is resolved from the plan's ceiling before cap_resident_tokens() runs, so
 * kvstream_cap_probe() must teach the budget probe the streamed plan first; otherwise the pool is
 * sized for the whole cache and streaming frees nothing.
 */
#pragma once
#include <atomic>
#include "mem/kv.h"

#include <cstdlib>

namespace rad {

/* fn4 kvs_apart (15.11.2026, qwen/KV-STREAM-EXACT.md; RADIANCE_FN4_KVS_APART=1 at start, a start-time knob since it
 * changes the allocation): the stage is funded beside the ring, pool = ring + stage, instead of max(ring, stage). A staged
 * pass then never overwrites the ring, so the residency maps are not reset after it and the next decode step resolves
 * only what it has not seen (today every staged pass empties the ring and the next decode step re-reads every selected
 * block of every sequence from the mirror). The stores keep the ring current in staged passes too (the cache operand's
 * ring view, RAD_KV with cols -1). */
inline bool kvstream_stage_apart() {
    static const bool on = [] { const char* e = std::getenv("RADIANCE_FN4_KVS_APART"); return e && *e && *e != '0'; }();
    return on;
}

/* Qwen loop Form A step (1), lever RIDE (24.11.2026; RADIANCE_FN4_KVS_RIDE=1 at start, with kvs_apart; unset = today): a
 * trunk MIXED pass (decode rows + a prefill piece, staged) stages only the PREFILL sequences' blocks, and its decode rows
 * resolve their selection on the ring and attend on the ring operand (valid in a staged pass only beside an apart stage).
 * Only for a step in which exactly one KV group streams (the plugin's attention is the ring's one consumer); every other
 * pass (the MTP head's history pass, drafts, prefill-only) stages as today. */
inline std::atomic<int>& kvstream_ride_test() {   /* tests: 0 / 1 in place of the environment, -1 = the environment */
    static std::atomic<int> v{-1};
    return v;
}
inline bool kvstream_ride() {
    if (const int t = kvstream_ride_test().load(std::memory_order_relaxed); t >= 0) return t != 0;
    static const bool on = [] { const char* e = std::getenv("RADIANCE_FN4_KVS_RIDE"); return e && *e && *e != '0'; }();
    return on && kvstream_stage_apart();
}
/* kvstream_ride_step's rule on a pass's shape (the batch's fields; `streamed` = its streamed groups), for a caller that has the
 * shape before the batch (the builder, lever CST); the view test (a staged pass) is the caller's. */
inline bool kvstream_ride_shape(int phase, int draft_pass, int64_t n_seq, int64_t n_seq_decode, int64_t n_tok_decode,
                                int64_t max_q_len_decode, int streamed) {
    /* the plugin's per-sequence attention (fn4 att_bi) takes decode rows of one depth only (D x qd == DT) */
    return kvstream_ride() && phase == RAD_PHASE_MIXED && draft_pass == 0 && n_seq_decode > 0 && n_seq_decode < n_seq &&
           max_q_len_decode > 0 && n_tok_decode == n_seq_decode * max_q_len_decode && streamed == 1;
}

/* Qwen build lane, lever KVSC (25.11.2026; RADIANCE_FN4_KVS_SLOT at start, a start-time knob since it re-purposes the stage's
 * allocation; unset / 0 = today in every pass): the one-layer stage beside the ring (kvs_apart) becomes a SLOT CACHE -- the
 * group's every layer for S whole blocks, filled from the mirror by block and kept across a prompt's pieces, so a staged
 * prefill pass copies only the blocks it does not already hold (core/kvstream/slotc.h). 1 = the copies of a step ride the
 * compute stream (start behind every pass before them); 2 = also promoted AHEAD (they start at once when every block they read
 * and every slot they overwrite is behind a completed step, else as 1). Needs kvs_apart; refused by name otherwise. */
inline std::atomic<int>& kvstream_slot_test() {   /* tests: 0 / 1 / 2 in place of the environment, -1 = the environment */
    static std::atomic<int> v{-1};
    return v;
}
inline int kvstream_slot_mode() {
    if (const int t = kvstream_slot_test().load(std::memory_order_relaxed); t >= 0) return t;
    static const int m = [] { const char* e = std::getenv("RADIANCE_FN4_KVS_SLOT");
                              const int v = e && *e ? std::atoi(e) : 0; return v == 1 || v == 2 ? v : 0; }();
    return m;
}

/* Qwen CORUN-STRUCT lane, lever CST (02.12.2026, QAMD-KVCST; RADIANCE_FN4_KVS_CST=<tokens> at start, a start-time knob since
 * it sizes the stage; unset / 0 = today in every pass, byte for byte): the one-layer prefill stage of a streamed group beside
 * the ring (kvs_apart) is allocated at a FIXED capacity of <tokens> (whole blocks, at most the group's id space) instead of
 * the group's whole id space (RADIANCE_FN4_KVS_CTX), and every staged pass addresses it through TRANSLATED slots: its build
 * assigns the blocks of the sequences the pass stages dense stage slots, hands the architecture a block table with those
 * slots in place of the ids (the rows of a ridden MIXED pass's decode sequences keep their ids: they attend on the ring),
 * translates the flat slots of the identity store, and the per-layer DMA list copies mirror block b to stage slot s(b)
 * (core/kvstream/cst.h). Needs kvs_apart; refused together with KVS_SLOT (both re-purpose the stage). */
inline std::atomic<int64_t>& kvstream_cst_test() {   /* tests: tokens in place of the environment (0 off), -1 = the environment */
    static std::atomic<int64_t> v{-1};
    return v;
}
inline int64_t kvstream_cst_tokens() {
    if (const int64_t t = kvstream_cst_test().load(std::memory_order_relaxed); t >= 0) return t;
    static const int64_t v = [] { const char* e = std::getenv("RADIANCE_FN4_KVS_CST");
                                  const long long t = e && *e ? std::atoll(e) : 0; return t > 0 ? (int64_t)t : (int64_t)0; }();
    return v;
}
/* The stage's depth in blocks for a group of `block_size` tokens a block whose id space is `context_blocks`: the id space
 * today, the lever's capacity (whole blocks, at most the id space) with RADIANCE_FN4_KVS_CST. */
inline int64_t kvstream_stage_blocks(int64_t block_size, int64_t context_blocks) {
    const int64_t t = kvstream_cst_tokens();
    if (t <= 0 || block_size <= 0) return context_blocks;
    const int64_t b = (t + block_size - 1) / block_size;
    return b < context_blocks ? b : context_blocks;
}

/* Qwen KV-capacity step L3, lever BKS (02.12.2026, qwen-cstruct LOG [KV-L3]; RADIANCE_FN4_KVS_BKS=<tokens> at start, a
 * start-time knob since it sizes an allocation; unset / 0 = today in every pass, byte for byte): a dense-read group beside a
 * streamed sibling (the QSA block keys, kv_qsa_bkey) keeps its id space (the sibling's: RADIANCE_FN4_KVS_CTX, which the
 * allocator, refcounts, block tables and prefix cache count) but its device pool backs only <tokens> of whole blocks
 * (SLOTS). A block a sequence holds is resident and never moves; a block only the prefix cache holds may leave its slot for
 * a pinned host copy (written back when its slot is taken) and is copied back when a sequence adopts it again. The block
 * table the architecture reads names slots (core/kvstream/bks.h). */
inline std::atomic<int64_t>& kvstream_bks_test() {   /* tests: tokens in place of the environment (0 off), -1 = the environment */
    static std::atomic<int64_t> v{-1};
    return v;
}
inline int64_t kvstream_bks_tokens() {
    if (const int64_t t = kvstream_bks_test().load(std::memory_order_relaxed); t >= 0) return t;
    static const int64_t v = [] { const char* e = std::getenv("RADIANCE_FN4_KVS_BKS");
                                  const long long t = e && *e ? std::atoll(e) : 0; return t > 0 ? (int64_t)t : (int64_t)0; }();
    return v;
}
/* The device depth in blocks of a dense-read group of `block_size` tokens a block whose id space is `context_blocks`: the
 * id space today, the lever's slots (whole blocks, at most the id space) with RADIANCE_FN4_KVS_BKS. */
inline int64_t kvstream_bks_blocks(int64_t block_size, int64_t context_blocks) {
    const int64_t t = kvstream_bks_tokens();
    if (t <= 0 || block_size <= 0) return context_blocks;
    const int64_t b = (t + block_size - 1) / block_size;
    return b < context_blocks ? b : context_blocks;
}

/* qwen4-bksh lever BKSH (05.12.2026; the 1M audit's row 1 (b); RADIANCE_FN4_BKSH at start, a start-time knob since it sizes the
 * block-key group's allocation; unset / 0 = today in every pass, byte for byte): the dense-read block keys under lever BKS SHARDED by
 * rank. Block j of a sequence belongs to rank (j / 16) % W (W = the tensor-parallel ranks; libr4d r4d_qsa_part.h): the group's slots
 * fall in W classes (slot s is class s % W), a block is pinned only into a slot of its owner's class (the manager names the block's
 * position when it hands the block out: KVBks::set_class) and rank r keeps only class r's slots, at its COMPACT row s / W. The
 * architecture reads the compact rows through the group's view RAD_KV cols -2 (core/runtime/issue.cpp) with its shard ops (the
 * qwen4exp_fp8 plugin: qsa_block_key_shard / qsa_score_shard / qsa_select_shard / qsa_merge_shard), so a rank's device bytes of the
 * group fall to 1 / W (704 -> 352 B a token a card at TP2, 176 at TP4). Values:
 *   1 = the compact rows only (the served form): a layer is n_slots / W rows;
 *   3 = both (the A-B form): today's n_slots rows by slot AND the compact rows after them (n_slots + n_slots / W a layer), every copy
 *       of lever BKS fills both, so the plugin's qsa_split bit 32 picks today's reads or the shard ones in process.
 * Needs lever BKS (the slots) and two or more ranks; the start refuses it by name otherwise, and refuses a plugin that does not
 * declare the shard store (engine_bringup.cpp). The core acknowledges it to the plugin through RADIANCE_FN4_BKSH_ACK (set at declare):
 * a plugin without that word refuses the lever, so an old core never hands its replicated store to the shard reads. */
inline std::atomic<int>& kvstream_bksh_test() {   /* tests: 0 / 1 / 3 in place of the environment, -1 = the environment */
    static std::atomic<int> v{-1};
    return v;
}
inline int kvstream_bksh_mode() {
    if (const int t = kvstream_bksh_test().load(std::memory_order_relaxed); t >= 0) return t == 1 || t == 3 ? t : 0;
    static const int v = [] { const char* e = std::getenv("RADIANCE_FN4_BKSH");
                              const int x = e && *e ? std::atoi(e) : 0; return x == 1 || x == 3 ? x : 0; }();
    return v;
}
/* the ranks the keys are sharded over: set by the engine at declare (Config::tp); tests store it; 1 = no sharding */
inline std::atomic<int>& kvstream_bksh_parts_v() {
    static std::atomic<int> v{1};
    return v;
}
inline int kvstream_bksh_parts() {
    if (kvstream_bksh_mode() == 0 || kvstream_bks_tokens() <= 0) return 1;
    const int p = kvstream_bksh_parts_v().load(std::memory_order_relaxed);
    return p >= 2 ? p : 1;
}
/* lever BKSH: the group's slots, whole classes (n_slots rounded DOWN to a multiple of W: a slot past them would be a class short) */
inline int64_t kvstream_bksh_slots(int64_t slots) {
    const int w = kvstream_bksh_parts();
    return w > 1 ? slots - slots % w : slots;
}
/* lever BKSH: a layer's device rows for `slots` slots (today `slots`; 1: slots / W; 3: slots + slots / W) */
inline int64_t kvstream_bksh_rows(int64_t slots) {
    const int w = kvstream_bksh_parts();
    if (w <= 1) return slots;
    const int64_t s = slots - slots % w;
    return kvstream_bksh_mode() == 1 ? s / w : s + s / w;
}

/* lever BKSH: a dense-read group's device rows a layer for a group of `block_size` tokens a block whose id space is `context_blocks`:
 * lever BKS's slots (kvstream_bks_blocks) as kvstream_bksh_rows lays them out when BKS engages (slots under the id space), else today's */
inline int64_t kvstream_bksh_dev_blocks(int64_t block_size, int64_t context_blocks) {
    const int64_t s = kvstream_bks_blocks(block_size, context_blocks);
    return s < context_blocks ? kvstream_bksh_rows(s) : s;
}

/* Qwen KV-capacity step L3c / L3d, lever HSHARE (02.12.2026, qwen-cstruct LOG [KV-L3c]; RADIANCE_FN4_KVS_HSHARE=<bits> at start, a
 * start-time knob since it sizes host allocations; unset / 0 = today in every pass, byte for byte): pinned host copies that hold
 * the SAME BYTES on several ranks are pinned once and shared by those ranks (threads of one process) instead of once a rank.
 *   bit 1 (L3c): a streamed group's host mirror, shared by the ranks that hold the same KV head span -- at TP4 with two KV heads
 *                ranks 0-1 hold head 0 and ranks 2-3 head 1 (arch/common/rad_arch.h geom_from replicates the heads over rank
 *                pairs), so one mirror a pair: 6.5 KiB a token a rank -> a pair;
 *   bit 2 (L3d): lever BKS's host copy of the dense-read block keys (kvstream/bks.h), the same bytes on every rank (the block-key
 *                projection is replicated): one copy for all ranks.
 * Every rank keeps WRITING its own bytes to the shared rows as today (kv_store_streamed; BKS's write-backs) and every read of a
 * row follows the reading rank's own write of it in its own stream order, so a row holds what that rank wrote whichever rank's
 * identical write lands last (kvstream/hshare.h states the argument and its premises; the start checks them). 3 = both. */
inline std::atomic<int>& kvstream_hshare_test() {   /* tests: bits in place of the environment, -1 = the environment */
    static std::atomic<int> v{-1};
    return v;
}
inline int kvstream_hshare() {
    if (const int t = kvstream_hshare_test().load(std::memory_order_relaxed); t >= 0) return t & 3;
    static const int v = [] { const char* e = std::getenv("RADIANCE_FN4_KVS_HSHARE");
                              const int b = e && *e ? std::atoi(e) : 0; return b > 0 ? (b & 3) : 0; }();
    return v;
}

/* Qwen KV-resolve lever K3B (02.12.2026, qwen-cstruct LOG [K3B]; RADIANCE_FN4_KVS_K3B=1 at start, a start-time knob since it sizes
 * the maps; unset / 0 = today in every pass, byte for byte): a streamed group's maps carry, right after its 16 control words, ONE
 * WORD A LAYER -- the count of that layer's occupied ring slots (slot_block >= 0) -- zeroed where the maps are filled (init) and
 * reset (stage.cpp), and grown by libr4d's kv_resolve by its placements into free slots. The architecture passes it as `ctl`'s
 * last word (arch/common/rad_arch.h kv_resolve_issue, once rad_kvs_occ_words() answers 1), and the resolve reads it instead of
 * walking every ring slot to count the free ones on each call with a miss (step 3b: ~15 us at 82,080 slots, twice that at
 * twice the ring). Rule A: the same counts in every legal state (libr4d r4d_kv_resolve.hip's header states why). */
inline std::atomic<int>& kvstream_k3b_test() {   /* tests: 0 / 1 in place of the environment, -1 = the environment */
    static std::atomic<int> v{-1};
    return v;
}
inline bool kvstream_k3b() {
    if (const int t = kvstream_k3b_test().load(std::memory_order_relaxed); t >= 0) return t > 0;
    static const bool v = [] { const char* e = std::getenv("RADIANCE_FN4_KVS_K3B"); return e && *e && std::atoi(e) == 1; }();
    return v;
}

/* Bytes of the ring view: `slots` blocks, every layer. Inline so that a caller that only lays out a
 * view (kvstream/bind.cpp, linked by tests with weak device fakes) need not link KVManager. */
inline int64_t kv_ring_bytes(const KVGroupPlan& p, int64_t slots) {
    return slots > 0 ? slots * p.bytes_per_block : 0;
}

/* fn4 kvs_ctx (15.11.2026, qwen/CC-SETS.md; RADIANCE_FN4_KVS_CTX=<tokens> at start, a start-time knob since it sizes
 * allocations; unset or 0 = today): a token budget for a streamed group's id space, shared by every sequence, instead of
 * `max_seqs` full contexts. The id space sizes the host mirror (6.5 KiB a token a rank on Flash-Next), the one-layer stage
 * and the dense-read floor (kv_qsa_bkey, 0.8125 KiB a token a card), so `--max-num-seqs 32 --max-model-len 524288`
 * (16.8 M tokens: a 104 GiB mirror a rank and a 13 GiB floor a card) does not fit, while 32 Claude Code sessions hold
 * ~5 M. With the budget the blocks are handed out from the free lists as in a resident pool: a sequence still reaches
 * --max-model-len (the budget is raised to one full context at least), and when the sum of the sequences' contexts and
 * the cached prefixes reaches the budget the scheduler evicts and preempts as it does for a full resident pool. Nothing
 * reads a block id as sequence x pitch: the block tables keep their --max-model-len pitch. */
inline std::atomic<int64_t>& kvstream_ctx_test() {   /* tests: tokens in place of the environment (0 off), -1 = the environment */
    static std::atomic<int64_t> v{-1};
    return v;
}
/* The kit's host fit (RADIANCE_FN4_KVS_CTX in tokens), the number the carve and the plan size
 * against: what the host-RAM fit alone admits. The store's bound (below) narrows ADMISSION, not
 * this: the id space stays exactly as the kit sized it. `kvstream_ctx_budget_tokens` is the name
 * the older callers use and answers the same. */
inline int64_t kvstream_ctx_budget_host_tokens() {
    if (const int64_t t = kvstream_ctx_test().load(std::memory_order_relaxed); t >= 0) return t;
    static const int64_t v = [] { const char* e = std::getenv("RADIANCE_FN4_KVS_CTX");
                                  const long long t = e && *e ? std::atoll(e) : 0; return t > 0 ? (int64_t)t : (int64_t)0; }();
    return v;
}
inline int64_t kvstream_ctx_budget_tokens() { return kvstream_ctx_budget_host_tokens(); }

/* The NVMe KV tier's ADMISSION bound from the store (design/NVME-KV-DESIGN-1206.md §4 S4/S5; the rule
 * is core/kvstream/tierfit.h kv_tier_admission_tokens). With the tier on and the store the read
 * authority (RADIANCE_KV_NVME + RADIANCE_KV_NVME_NOMIRROR) the ring, not the host's kernel memory,
 * is what holds the KV, so the sessions a start may admit are bounded by the store's own id space:
 *
 *     tokens_store = (RADIANCE_KV_NVME_GIB << 30) / pitch * block_tokens
 *     admit        = min(kvstream_ctx_budget_host_tokens(), tokens_store)
 *
 * The start computes it once (core/kvstream/bringup.cpp kvstream_configure, from the streamed
 * group's own pitch) and stores it here; KVManager::available_blocks subtracts the blocks above it
 * from what it hands out, so the scheduler's admission (fresh_prefill_can_fit,
 * preempted_can_prefill, ensure) decides against the store's capacity. The id space itself is left
 * as the kit sized it: a block above the store's count is simply never handed out, never carved
 * differently, so every declaration, mirror and map stay exactly as today (rule A: no byte moves).
 * 0 = no cap (the tier off, or the mirror still the authority: today, byte for byte). */
inline std::atomic<int64_t>& kvstream_store_admit_test() {   /* tests: tokens in place of a start's computation; -1 = off */
    static std::atomic<int64_t> v{-1};
    return v;
}
inline std::atomic<int64_t>& kvstream_store_admit_v() {
    static std::atomic<int64_t> v{0};
    return v;
}
inline int64_t kvstream_store_admit_tokens() {
    if (const int64_t t = kvstream_store_admit_test().load(std::memory_order_relaxed); t >= 0) return t;
    return kvstream_store_admit_v().load(std::memory_order_relaxed);
}
/* Set once at a start (or by a test scope). A non-positive value clears the cap. */
inline void kvstream_store_admit_set(int64_t tokens) {
    kvstream_store_admit_v().store(tokens > 0 ? tokens : 0, std::memory_order_relaxed);
}

/* Qwen KV-capacity step L3g, lever IDCAP (02.12.2026, qwen-cstruct LOG [KV-IDCAP]; RADIANCE_FN4_KVS_IDCAP=1 at start, a
 * start-time knob since it sizes allocations; unset / 0 = today in every pass, byte for byte): fn4 kvs_ctx's budget is the id
 * space ITSELF, not at most `max_seqs` full contexts. Today RADIANCE_FN4_KVS_CTX above max_seqs x max_ctx (32 x 262,144 =
 * 8,388,608 tokens at the served flags) buys nothing: the id space stays at the cap (GO-HSH gpu02 asked 10,747,904 and pinned
 * 8,388,608 x 13.8125 KiB). With the lever the allocator, refcounts, block tables' ids, the prefix cache's pool, the host
 * mirror, the ring's residency maps, CST's translation and BKS's id space and host copy all count KVS_CTX / block_size
 * blocks -- every consumer sizes from kv_context_blocks below -- so the prefix cache keeps more evicted prefixes; the running
 * set is still bounded by --max-num-seqs and --max-model-len. The one consumer outside the core, the architecture's
 * kv_resolve declaration (arch/common/rad_arch.h kv_resolve_declare: `blocks`, which libr4d's resolve takes as the id range
 * it resolves and evicts), is lifted to the same id space by the builder (kvstream_idcap_resolve_blocks) and checked at start.
 * Rule A: a block's bytes live at its id exactly as today (mirror row, BKS host row / slot); only more ids exist. With
 * RADIANCE_FN4_KVS_CTX unset or at most the cap the lever changes nothing. */
inline std::atomic<int>& kvstream_idcap_test() {   /* tests: 0 / 1 in place of the environment, -1 = the environment */
    static std::atomic<int> v{-1};
    return v;
}
inline bool kvstream_idcap() {
    if (const int t = kvstream_idcap_test().load(std::memory_order_relaxed); t >= 0) return t > 0;
    static const bool v = [] { const char* e = std::getenv("RADIANCE_FN4_KVS_IDCAP");
                               return e && *e && std::atoi(e) == 1; }();
    return v;
}

/* The id space's rule with the cap explicit: `max_seqs` sequences of `max_ctx` tokens, each rounded up to whole blocks;
 * with a budget (fn4 kvs_ctx) its blocks, at least one full context, and at most the max_seqs contexts unless `idcap`. */
inline int64_t kv_context_blocks_rule(int64_t block_size, int64_t max_ctx, int64_t max_seqs, int64_t budget, bool idcap) {
    if (block_size <= 0) return 0;
    const int64_t seqs = max_seqs > 0 ? max_seqs : 1;
    const int64_t ctx  = max_ctx > 0 ? max_ctx : 0;
    const int64_t one  = (ctx + block_size - 1) / block_size;
    int64_t blocks = seqs * one;
    if (budget > 0) {
        int64_t b = (budget + block_size - 1) / block_size;
        if (b < one) b = one;
        if (b < blocks || idcap) blocks = b;
    }
    return blocks;
}

/* Blocks the group's context addresses: `max_seqs` sequences of `max_ctx` tokens, each rounded up
 * to whole blocks (fn4 kvs_ctx: at most the budget's blocks, at least one full context; lever
 * IDCAP: the budget's blocks also above the max_seqs contexts). The one definition of the id
 * space, for the mirror's size and the ring decision alike. */
inline int64_t kv_context_blocks(int64_t block_size, int64_t max_ctx, int64_t max_seqs) {
    return kv_context_blocks_rule(block_size, max_ctx, max_seqs, kvstream_ctx_budget_tokens(), kvstream_idcap());
}

/* Lever IDCAP engaged: the id space kv_context_blocks gives is above the max_seqs contexts (the switch on and the budget
 * above the cap). False whenever the lever changes nothing. */
inline bool kvstream_idcap_engaged(int64_t block_size, int64_t max_ctx, int64_t max_seqs) {
    if (!kvstream_idcap() || kvstream_ctx_budget_tokens() <= 0) return false;
    return kv_context_blocks(block_size, max_ctx, max_seqs) >
           kv_context_blocks_rule(block_size, max_ctx, max_seqs, kvstream_ctx_budget_tokens(), false);
}

/* Lever IDCAP, the architecture's kv_resolve declaration (Builder::decl_op): `declared` is the `blocks` the plugin declared
 * for a resolve over a group of `block_size` tokens a block -- today's rule (arch/common/rad_arch.h kv_resolve_declare: the
 * max_seqs contexts, at most the budget's blocks) -- and the return is the id space the core carves for it (kv_context_blocks).
 * A declared value that is not today's rule is returned unchanged (the start check, kvstream_idcap_check, refuses a mismatch
 * by name). Unset / not engaged: `declared`. */
inline int64_t kvstream_idcap_resolve_blocks(int64_t declared, int64_t block_size, int64_t max_ctx, int64_t max_seqs) {
    if (!kvstream_idcap_engaged(block_size, max_ctx, max_seqs)) return declared;
    if (declared != kv_context_blocks_rule(block_size, max_ctx, max_seqs, kvstream_ctx_budget_tokens(), false)) return declared;
    return kv_context_blocks(block_size, max_ctx, max_seqs);
}

/* The group's one allocation: max(ring, stage) for `slots` resident blocks of `context_blocks`.
 * `slots >= context_blocks` is a group that does not stream: `slots` blocks of every layer. The
 * one-argument form is the carved plan's. A stateful group is its states. */
int64_t kv_pool_bytes(const KVGroupPlan& p, int64_t slots, int64_t context_blocks);
int64_t kv_pool_bytes(const KVGroupPlan& p);

/* The pool cost ceiling() sums for `blocks` blocks of context and `slots` resident blocks:
 * blocks * bytes_per_block unless the group streams. */
int64_t kv_ceiling_bytes(const KVGroupPlan& p, int64_t blocks, int64_t slots);

/* The group --kv-resident streams: the widest paged full group, not dense-read (a step reads those
 * over the whole history), for which the program declares a streamed path (kvstream_ops). -1 when
 * there is none. */
int32_t kv_stream_group(const KVManager& kv, const Program* prog);

/* The same choice from a rank's declarations, before the plans exist. With no program the
 * declared-path test is skipped. */
int32_t kv_stream_group(const std::vector<KVGroupInfo>& groups, const Program* prog = nullptr);

/* What --kv-resident makes of one group. */
struct KVStreamRing {
    int64_t ring_blocks = 0;   /* the ring: the flag in whole blocks, raised to the floors */
    int64_t raised_blocks = 0; /* the depth a floor raised the flag to; 0 when not raised */
    int64_t floor_blocks = 0;  /* kStreamFloorTokens in blocks, at most the context */
    bool by_union = false;     /* the raise was the decode-step bound, not kStreamFloorTokens */
    int64_t ctx_blocks  = 0;   /* max_seqs x ceil(ctx / block_size): the group's context */
    /* A ring that covers the context does not stream: the group keeps the resident path, with no
     * mirror, maps, stage or resolve, and a null RadKVStream. */
    bool streams() const { return ring_blocks > 0 && ring_blocks < ctx_blocks; }
};

/* The blocks one decode step's selections can name, which the ring must hold: `max_seqs x
 * (1 + n_spec)` rows of at most `sel_pitch` distinct blocks each. A decode-classified pass with
 * more rows a sequence than that (the serial drafter's history pass) takes the stage and is not
 * counted. 0 when the program declares no kv_resolve. */
int64_t kvstream_ceiling_blocks(const Config& cfg, int64_t sel_pitch);

/* The streamed ops the program declares for `group` (null: any group). A streamed group needs
 * `kv_resolve`, which rewrites `sel` from block ids to ring slots, and a store that writes the host
 * mirror (`kv_store_streamed`, or its fold into the prologue). Without the resolve the attention
 * reads block ids as ring slots, past the ring; without the store a miss copies zeros. A
 * declaration whose stated geometry (`block_bytes` on the resolve, `block_size` on the store)
 * belongs to another group does not count, nor does one that resolved to no kernel (a packed cache
 * layout has no streamed store row). */
struct KVStreamOps {
    bool    resolve   = false;   /* kv_resolve with this group's layer bytes and a sel_pitch */
    bool    store     = false;   /* kv_store_streamed */
    bool    folded    = false;   /* qk_norm_rope_gate_kv_store_streamed */
    int64_t sel_pitch = 0;       /* the blocks one selection row can name */
    bool streams() const { return resolve && (store || folded); }
    /* The first op missing, for the startup line; null when streams(). */
    const char* missing() const {
        if (!resolve) return "kv_resolve";
        if (!store && !folded) return "kv_store_streamed";
        return nullptr;
    }
};
KVStreamOps kvstream_ops(const Program& prog, const KVGroupInfo* group);

/* The depth a ring is never carved below, in tokens (at most the group's context): below it the
 * misses of a decode step cost more than the VRAM the ring gives back (docs/KV-STREAMING.md §3.9).
 * A floor, not a default: --kv-resident 0 is still off. */
constexpr int64_t kStreamFloorTokens = 32768;

/* The ring and the id space from the flag and kStreamFloorTokens alone, so a caller can tell a
 * model with no streamed path from a ring below the decode-step bound. */
KVStreamRing kvstream_ring_shape(const Config& cfg, int64_t ctx, int64_t block_size);

/* kvstream_ring_shape, then raised to kvstream_ceiling_blocks: a ring below what one decode step
 * can select would serve a selection table that no longer addresses the pool. Never refuses; the
 * caller prints the one warning. `block_size` is the group's page (1 when unknown). */
void kvstream_ring(const Config& cfg, int64_t ctx, int64_t block_size, int64_t sel_pitch,
                   KVStreamRing* out);

/* Turn the prefix cache's host tier off when a group streams: no entry holding a streamed group
 * can be demoted to it. Returns the MiB turned off, 0 when nothing changed. Call after
 * kvstream_cap_probe, before anything is sized from --prefix-cache-mib. */
int64_t kvstream_prefix_host_off(Config& cfg);

/* Teach the budget probe the streamed plan (the ring from --kv-resident, the stage from the
 * context) before probe.ceiling(ctx), and set `cfg.kv_streams` when a group streams. A model with
 * no streamed path is left exactly as without the flag. */
int kvstream_cap_probe(KVManager& probe, Config& cfg, const Program& prog, int64_t ctx);

}  /* namespace rad */
