/* kv.h -- the KV block manager (spec §7.2).
 *
 * Paged per KV group; each group has its own block geometry, pool and slot mapping. Block size
 * comes from KVGroupInfo::block_size, taken from the resolved attention kernel's constraints,
 * never from a core constant, so a kernel change needs no core edit.
 *
 * Four state kinds (hybrid models are the normal case):
 *
 *   RAD_KV_FULL    paged, per-token, growing
 *   RAD_KV_WINDOW  paged, per-token, bounded by the window; blocks below the window are recycled
 *   RAD_KV_LINEAR  per-sequence, fixed size: the GDN recurrent state
 *   RAD_KV_CONV    per-sequence, fixed size: a rolling window of conv_width-1 + n_spec entries
 *
 * A RAD_KV_RING group is a RAD_KV_WINDOW whose floor is per sequence and set at runtime (R-SWA,
 * see SeqWindow); it is planned as a WINDOW group with `runtime_win` set, so no kind of its own
 * reaches the plan.
 *
 * The two stateful kinds are also allocated, mapped and freed here, so one allocator decides what
 * a sequence owns. With two, a freed sequence's state slot could still be handed to the next
 * request by the other.
 */
#pragma once
#include "kvstream/mirror.h"
#include "mem/hostarena.h"
#include "mem/pools.h"
#include "rad_core.h"

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace rad {

/* ------------------------------------------------------------------ group sizing */
/* Layer bundling compared with vLLM. vLLM splits a hybrid model's layers into equal-sized groups
 * and pads each bundle to a multiple of that size with real memory: on a 48 linear / 16 full /
 * 5 drafter model its rule picks size 5, giving 15 groups x 5 = 75 slots for 69 layers and a
 * per-request round-up per group. A least-waste search recovers part of that.
 *
 * Here each state kind is one group with its own pool (spec §7.2), so there is no uniform page
 * size to pad to: padding is zero and the group count is minimal. This struct lets
 * `--debug-placement` print the comparison and lets a test assert it. */
struct BundleComparison {
    std::vector<int64_t> bundles;        /* layers per state kind, as declared */
    int64_t stock_group_size = 0;        /* vLLM's rule: the smallest bundle (with the 1.5x escape) */
    int64_t stock_groups = 0;
    int64_t stock_slots = 0;             /* allocated layer-slots, padding included */
    int64_t patched_group_size = 0;      /* the least-waste group size for the same rule */
    int64_t patched_groups = 0;
    int64_t patched_slots = 0;
    int64_t our_groups = 0;              /* == bundles.size() */
    int64_t our_slots = 0;               /* == sum(bundles); no padding */
    std::string report() const;
};
BundleComparison compare_bundling(const std::vector<int64_t>& bundles);

/* A RAD_KV_* kind's name, for reports and refusals. */
const char* kv_kind_name(int kind);

/* ------------------------------------------------------------------ the runtime window */
/* A sequence's per-sequence window on a RAD_KV_WINDOW group, set at runtime (R-SWA, the
 * "reference + ring" attention of Unlimited-OCR: a full causal prefill over the prompt and image
 * tokens, then a ring of W decode slots right after it, rewritten in place forever).
 *
 * A fixed sliding window (`KVGroupPlan::window_blocks`, gemma4's) keeps the last W tokens: the
 * table starts where the window begins and blocks leave from its front. A runtime window instead
 * retains the whole prefill as the reference and appends into a ring after it:
 *
 *     visible = [0, visible_lo)  U  [visible_lo, visible_lo + W)
 *
 * `visible_lo` is the sequence's own prefill length (image tokens included), so the visible set is
 * per sequence. The reference is never recycled and first_block_pos stays 0 (the table still
 * starts at position 0); only the ring's slot mapping recycles, so RoPE positions keep increasing
 * with the token's own position and a decode query sees the whole reference plus the ring.
 *
 * Blocks are whole, so the ring can start only on a block boundary: it starts at
 * `ring_pos = ceil(visible_lo / block) * block` with `ceil(W / block)` blocks, and the tokens in
 * [visible_lo, ring_pos) stay in the reference's last block (they are the oldest of the tail and
 * are never rewritten). The visible tail is therefore W .. W + block - 1 tokens when W is a block
 * multiple -- with block_size 128 = W the 128-256 token granularity of the plan, exact even when
 * the floor is not aligned -- and up to one block more otherwise, always a superset of the
 * reference implementation's last W. The ring's blocks hold the newest positions in place (no
 * block is allocated past them, so the sequence's bytes are flat once the floor is set):
 *
 *     block index = ring_pos / block + ((pos - ring_pos) / block) % ring_blocks
 *
 * A sequence with a runtime window is excluded from prefix-cache reuse, window snapshots, forking
 * and speculative rollback: all three assume the declare-time window, and the runtime length is
 * not in any cache key (see KVManager::set_window). */
struct SeqWindow {
    bool    set = false;
    int64_t window = 0;       /* W as set */
    int64_t visible_lo = 0;   /* the retained reference ends here */
    int64_t ring_pos = 0;     /* block-aligned first ring token position */
    int64_t ring_blocks = 0;  /* whole blocks the ring holds */
    int64_t ring_span(int64_t block) const { return ring_blocks * block; }
};

/* ------------------------------------------------------------------ per-group plan */
struct KVGroupPlan {
    int32_t     index = -1;            /* position in Program::kv_groups */
    std::string name;
    int         kind = RAD_KV_FULL;
    int64_t     n_layers = 0;

    int64_t     block_size = 0;        /* tokens per block, from the resolved kernel */
    int64_t     bytes_per_block = 0;   /* covers every layer bound to the group */
    int64_t     bytes_per_state = 0;   /* LINEAR/CONV: per sequence, every layer */
    int64_t     conv_slots = 0;        /* CONV: conv_width - 1 + n_spec */
    int64_t     window_blocks = 0;     /* WINDOW: the per-sequence block cap */
    /* WINDOW: sequences may be given a runtime window (declare_runtime_window). Such a group is
     * sized for the whole context plus one ring per sequence instead of being capped at
     * window_blocks, its window is not snapshotted, and a sequence armed with one is bounded by
     * its own reference + ring rather than by window_blocks. */
    bool        runtime_win = false;
    int64_t     runtime_tokens = 0;    /* the W set_window arms a sequence with */
    /* The most ring blocks one sequence needs: ceil(W / block), the reference's fraction d of
     * the ring's first block being frozen in it (see SeqWindow). */
    int64_t ring_blocks_max() const {
        return runtime_tokens > 0 && block_size > 0
                   ? (runtime_tokens + block_size - 1) / block_size : 0;
    }
    /* WINDOW: a checkpoint slot carries this group's window (has_window_snapshot), after any
     * linear state. Set for a trunk group, and for a drafter's group on a model without linear
     * state where the engine saves the snapshot behind the drafter's context pass
     * (set_drafter_window_snapshot). Elsewhere a drafter's window is recomputed by draft refill,
     * so its snapshot would not be read. */
    bool        win_snap = false;
    bool        drafter = false;           /* a drafter's group (KVGroupInfo::drafter) */

    int64_t     n_blocks = 0;          /* paged groups: blocks the group addresses (its context) */
    /* Paged groups: blocks the device pool backs, fewer than `n_blocks` when the group streams
     * (docs/KV-STREAMING.md). Block ids stay dense over `n_blocks`: the allocator, refcounts, block
     * table, prefix cache and every `id < n_blocks` guard count the context. Only addressing uses
     * this: the pool and its layer stride are `n_slots` blocks deep, and the residency map turns a
     * block into a slot. Equal to `n_blocks` otherwise. */
    int64_t     n_slots = 0;
    /* Layer stripes the staged view presents: 0 means `n_layers` (the ring, and every group that
     * does not stream), 1 means one stripe that every layer aliases. A depth rather than a
     * rewritten `layer_slot`, which is also the host mirror's row (docs/KV-STREAMING.md §3.5.1). Set
     * by carve() when the ring is smaller than the context. */
    int64_t     depth = 0;
    /* rad_kv_group_zero: this rank keeps no cache for the group. The plan keeps its position and
     * block count (one block table serves every rank); its costs are zero and nothing is carved.
     * No op on this rank names it (issue refuses a group with no pool bound). */
    bool        zero = false;
    /* rad_kv_group_dense_read: read over the whole history every step, so it cannot stream; while a
     * sibling streams its carve is a floor of max_seqs full contexts (kvstream/carve.h). */
    bool        dense_read = false;
    /* rad_kv_group_replicated: every rank holds the same bytes, so a tier slot carries this
     * group once, in a window at its front that rank 0 writes and every rank reads
     * (TierExec::slot_layout). The pool is carved as for any group. */
    bool        replicated = false;
    /* KVRAM (rad_kv_group_host_backed, RADIANCE_KVRAM=1; core/kvram/): every block's bytes live in
     * `hb_host`, a pinned host mirror laid out like the pool over the whole id space (layer l's row
     * of block b at hb_host + l * hb_host_stride + b * layer_bytes_per_block()), always complete;
     * the device pool is a slot cache `n_slots` blocks deep and `hb_res[b]` (device, one int32 a
     * block, every layer) names block b's slot or -1. `n_blocks` is the id space as for every paged
     * group (allocator, refcounts, tables, prefix cache); only addressing goes through the map. */
    bool        host_backed = false;
    /* KVIX (rad_kv_group_host_backed_all): the strict class -- every sequence of a step wholly resident before the pass; its
     * slot cache is cap_kvram_ix_slots' tokens (RADIANCE_KVIX_SLOT_TOKENS), not the latent's. */
    bool        hb_all = false;
    int32_t*    hb_res = nullptr;
    uint8_t*    hb_host = nullptr;
    int64_t     hb_host_stride = 0;
    int64_t     hb_host_bytes = 0;
    int64_t     n_states = 0;          /* LINEAR/CONV: n_seq_states * state_copies */
    /* Physical slots per logical state: 1, or 2 under speculation. A verify runs 1 + n_spec
     * tokens through the recurrence before acceptance is known; libr4d keeps the committed state
     * in copy 0 and the per-token replay factors in copy 1, and folds the accepted prefix in at
     * the next step. The factors (a few hundred floats a head, against a 128x128 state) fit in
     * one slot, so the pool grows 2x rather than (1 + n_spec)x. Copy k of logical slot s is
     * physical slot s + k * n_seq_states. */
    int64_t     state_copies = 1;
    int64_t n_seq_states() const { return state_copies > 0 ? n_states / state_copies : n_states; }
    int64_t     pool_offset = 0;
    int64_t     pool_bytes = 0;
    void*       base = nullptr;

    bool paged() const { return kind == RAD_KV_FULL || kind == RAD_KV_WINDOW; }
    bool stateful() const { return kind == RAD_KV_LINEAR || kind == RAD_KV_CONV; }
    /* Blocks of device pool this group owns: `n_slots`, which is `n_blocks` unless the group
     * streams. Every carve and stride goes through here; every allocation and guard uses
     * `n_blocks`. */
    int64_t     pool_blocks() const { return n_slots > 0 ? n_slots : n_blocks; }
    /* The pool holds fewer blocks than the group addresses; a residency map says which. */
    bool        streamed() const { return paged() && !host_backed && n_slots > 0 && n_slots < n_blocks; }
    /* KVRAM: the device pool caches slots of a host mirror (host_backed above). */
    bool        kvram() const { return paged() && host_backed && !zero && n_slots > 0; }

    /* The pool is layer-major, as the ABI requires: a RAD_OPK_KV operand carries the layer as its
     * offset and resolves to `base + layer * layer_stride` (RadOperand in rad_runtime.h,
     * KVPoolBinding in core/runtime/ctx.h), so a kernel gets one base pointer per layer and
     * indexes it with the block table and slot mapping.
     *
     * Layer i owns [base + i*layer_stride, + layer_stride): pool_blocks() blocks of
     * `bytes_per_block / n_layers` for a paged group, n_states states of
     * `bytes_per_state / n_layers` for a stateful one. */
    int64_t layer_bytes_per_block() const {
        return n_layers > 0 ? bytes_per_block / n_layers : bytes_per_block;
    }
    int64_t layer_bytes_per_state() const {
        return n_layers > 0 ? bytes_per_state / n_layers : bytes_per_state;
    }
    int64_t layer_stride() const {
        return paged() ? pool_blocks() * layer_bytes_per_block()
                       : n_states * layer_bytes_per_state();
    }
};

/* A copy the caller must execute on its copy stream before the destination block is read. The
 * manager has no stream and issues no device copies, since a memcpy on the step path would
 * synchronise (spec §5.4). */
struct BlockCopy {
    int32_t group = -1;
    int32_t src_block = -1;
    int32_t dst_block = -1;
};

/* A state slot that still holds the previous tenant's state and must be zeroed before first use.
 * The manager names the work and the engine issues it, as with BlockCopy.
 *
 * A paged sequence reads only the blocks its table names, so a recycled block is unreachable
 * until written. A recurrent slot has no table: `gdn_chunk_scan` reads `h0` from the slot and has
 * no operand for "no initial state", so an uncleared slot continues the previous sequence's
 * history. Conv slots carry `has_init` but are cleared too, so one rule covers the pool. */
struct StateClear {
    int32_t group = -1;
    int32_t slot  = -1;
};

/* ------------------------------------------------------------------ manager */
class KVManager {
public:
    /* Sizes every group out of one pool, refusing by name and shortfall if the fixed costs alone
     * do not fit. The paged groups are sized to run out at the same total token count; any other
     * split strands memory in whichever group outlasts the others.
     *
     * The budget is whatever `kv_pool` has left (vram_kv), as the budget resolver set it.
     * Linear-state snapshots live in pinned host memory (set_checkpoint_store), so the pool holds
     * only the live cache (spec §6, §7.3). */
    int configure(const std::vector<KVGroupInfo>& groups, const Config& cfg, Pool& kv_pool);

    /* configure() in two steps for the budget resolver. plan_groups() sizes every group from the
     * declaration and run configuration (no pool), and ceiling() gives the cost of a full cache
     * for `ctx` tokens on max_seqs sequences. Pools are allocated before carve(), so the KV pool
     * is sized and capped from these two alone (core/mem/vram_budget.cpp); VRAM above the ceiling
     * would never be addressed. carve() spends the pool it is given. */
    int     plan_groups(const std::vector<KVGroupInfo>& groups, const Config& cfg);
    /* Whether a drafter's WINDOW group rides in the window snapshot too (KVGroupPlan::win_snap).
     * The engine sets it, before plan_groups, where the drafter stores its context right behind
     * the trunk step and the snapshot is saved after that (a block drafter on the card's driver);
     * a snapshot taken before would hold the window without the step's rows. Kept across
     * forget(). */
    void    set_drafter_window_snapshot(bool on) { snap_drafter_ = on; }
    /* Some drafter group rides in the window snapshot (after plan_groups). */
    bool    drafter_window_snapshot() const {
        for (const auto& p : plans_) if (p.win_snap && p.drafter) return true;
        return false;
    }
    int64_t ceiling(int64_t ctx) const;
    /* The context-independent part of every ceiling: recurrent and conv state for max_seqs
     * sequences, plus alignment padding. Set by plan_groups(). */
    int64_t fixed_bytes() const { return fixed_; }
    /* The token count the paged groups settle on for `budget_bytes` of pool (carve()'s split,
     * without carving). One block table serves every rank, so all ranks must hold the same block
     * count, but under an uneven tensor-parallel split their pools differ. The engine asks every
     * rank and passes the least to cap_paged_tokens() before carve(); 0 is no cap.
     * kUnboundedTokens when every paged group on this rank is zero (rad_kv_group_zero): this rank
     * then limits nothing. */
    static constexpr int64_t kUnboundedTokens = INT64_MAX;
    int64_t paged_tokens(int64_t budget_bytes) const { return paged_split(budget_bytes, nullptr); }
    /* The same split with the host-backed groups' slot caches at `slot_tokens` instead of cap_kvram_slots' (VRAM audit 26.11.:
     * pool_mib_for_tokens on a plan whose slots are not set yet sizes them as configure_kv will, from the pool it tries). */
    int64_t paged_split_slots(int64_t budget_bytes, int64_t slot_tokens, std::vector<int64_t>* blocks) const;
    /* Inverse of paged_tokens: the least whole MiB of pool whose paged split reaches `tokens`,
     * searched up to max_mib; -1 if max_mib does not reach it. Pure arithmetic on the plan, used
     * by Engine::plan to size a cheaper rank to the token count of its dearest peer. Exact,
     * because paged_split is monotone in the budget. */
    int64_t pool_mib_for_tokens(int64_t tokens, int64_t max_mib, bool derive_slots = false) const;
    /* VRAM audit 26.11.: pool_mib_for_tokens counts every fixed share a carve takes before the context's tokens -- the
     * window groups up to their pool caps (32 windows + RADIANCE_PP_WIN_STEPS steps), the linear state, and KVRAM's slot
     * cache: on a plan whose slots are not set (the budget's throwaway probe) at the share configure_kv gives them from that
     * pool (kvram_slot_want: RADIANCE_KVRAM_SLOTS percent, or RADIANCE_KVRAM_SLOT_TOKENS). Before this, the probe charged
     * no slot cache, so one --max-model-len sequence's pool came out ~half what the carve needs (MR-a's starts, 26.11.:
     * caps of 16-27k tokens at a 262,144 context). */
    void    cap_paged_tokens(int64_t tokens) { tokens_cap_ = tokens > 0 ? tokens : 0; }

    /* ---- KVRAM (core/kvram/kvram.h): host-backed groups. Off (no group host-backed) unless the
     * program declared one AND RADIANCE_KVRAM=1; then every call below is a no-op / zero. ---- */
    bool    kvram_on() const;
    /* The slot cache's depth in TOKENS every host-backed group of this rank gets (each group
     * n_slots = tokens / block_size). The engine sets the least any rank / node can give before the
     * carve (kvram_slot_want), so one residency plan serves every rank of both nodes. */
    void    cap_kvram_slots(int64_t tokens) { kvram_slot_tokens_ = tokens > 0 ? tokens : 0; }
    int64_t kvram_slot_tokens() const { return kvram_slot_tokens_; }
    /* KVIX: the strict class's slot cache in tokens (every hb_all group, n_slots = tokens / block_size); 0 = the latent's
     * (cap_kvram_slots). Set like cap_kvram_slots, the least any rank / node gives, before the carve. */
    void    cap_kvram_ix_slots(int64_t tokens) { kvram_ix_slot_tokens_ = tokens > 0 ? tokens : 0; }
    int64_t kvram_ix_slot_tokens() const { return kvram_ix_slot_tokens_; }
    /* KVIX: whether any host-backed group of this rank's plan is of the strict class */
    bool    kvram_ix_on() const;
    /* KVIX: the strict class's slot tokens for a latent slot cache of `slot_tokens`: cap_kvram_ix_slots' when set, else
     * RADIANCE_KVIX_SLOT_TOKENS, else `slot_tokens` */
    int64_t kvram_ix_tokens_for(int64_t slot_tokens) const;
    /* What this rank would give the slot cache at the switch's share of `budget_bytes`
     * (RADIANCE_KVRAM_SLOTS percent of the pool past the fixed costs), in tokens; 0 when off. */
    int64_t kvram_slot_want(int64_t budget_bytes) const;
    /* The host mirrors of every host-backed group, after carve(): pinned RAD_MEM_HOST_MAPPED, the
     * whole id space, zeroed. */
    int     alloc_kvram(MemAllocator& host_alloc);
    void    free_kvram(MemAllocator& host_alloc);
    int64_t kvram_host_bytes() const;
    /* Host-backed blocks whose last reference went (drop_block) since the last take: the residency
     * manager clears their slots before an id is read again. Rank 0's manager only. */
    std::vector<int32_t>& kvram_freed(int32_t group);
    /* Only the manager whose frees a residency plan drains records them (rank 0 of the leader / one process). */
    void    kvram_track_frees(bool on) { kvram_track_ = on; }

    /* ---- KV streaming: KVStreamStore's state and lifecycle under the manager's names, so callers
     * need not include kvstream/mirror.h, which documents each. */
    using StreamMap   = RadKVStream;      /* the ABI's view: the mirror and the ring's maps */
    using StreamCost  = KVStreamCost;
    using StreamStats = KVStreamStats;
    void cap_resident_tokens(int32_t group, int64_t tokens) { stream_.cap(group, tokens); }
    void set_stream_map(int32_t group, const StreamMap& m) { stream_.set_map(group, m); }
    const StreamMap*  stream_map(int32_t group) const { return stream_.map(group); }
    const RadKVStream* stream_view(int32_t group) const {
        return stream_.view(plan(group), group);
    }
    StreamCost  stream_cost() const { return stream_.cost(plans_, max_ctx_, max_seqs_); }
    int  alloc_stream(MemAllocator& host_alloc, Pool& kv_pool) {
        return stream_.alloc(plans_, max_ctx_, max_seqs_, host_alloc, kv_pool);
    }
    int  init_stream(RadStream s) { return stream_.init(plans_, s); }
    void free_stream(MemAllocator& host_alloc) { stream_.release(host_alloc); }
    StreamStats stream_stats() const { return stream_.stats(plans_); }
    void note_stream_traffic(int64_t misses, int64_t bytes) {
        stream_.note_traffic(misses, bytes);
    }
    int     carve(Pool& kv_pool);

    const std::vector<KVGroupPlan>& plans() const { return plans_; }
    const KVGroupPlan* plan(int32_t group) const;
    int32_t n_groups() const { return (int32_t)plans_.size(); }
    std::string report() const;

    /* ---------------- sequences ---------------- */
    int  add_sequence(uint64_t seq);
    bool has_sequence(uint64_t seq) const;
    void free_sequence(uint64_t seq);
    /* Count of sequence frees and preemptions over the manager's life. These are the only
     * refcount drops the prefix cache cannot see, so a change tells it a block it saw shared may
     * no longer be. */
    uint64_t seq_frees() const { return seq_frees_; }
    /* tp8 loop D93 (lever FWS): refcount drops that left a block at ONE holder, over the manager's life (drop_block, every
     * caller: a sequence's free or preemption, a window's sliding drop, a copy-on-write, a rollback, the cache's own release).
     * An entry of the prefix cache that every walk found shared becomes evictable only through such a drop (its last block
     * shared falls to the cache alone) or by being listed anew, so an unchanged count tells the cache that a walk would free
     * nothing. */
    uint64_t one_holder_drops() const { return one_holder_drops_; }

    /* Grow the sequence's mapping to cover `n_tokens` in every group. Unshares a shared partial
     * block first (copy-on-write) and appends the copy request to the pending list.
     * RAD_E_FULL when a group's free list is empty -- the caller preempts and retries.
     *
     * `keep_from` is the position of the first query the coming step runs (the scheduler's
     * n_computed); -1 means the sequence's current end. A WINDOW group recycles only blocks below
     * keep_from - window + 1, not below the window of the step's end, which would drop keys the
     * first rows of a multi-block prefill chunk still read. */
    int  ensure(uint64_t seq, int64_t n_tokens, int64_t keep_from = -1);

    /* A WINDOW group's caps. A sequence holds the window behind the step's first query plus the
     * step's own tokens (at most window_blocks + ceil(max_tok / block) + 1), and one step carries
     * at most max_tok tokens in total, so the pool needs max_seqs windows plus one step. */
    int64_t window_seq_cap(const KVGroupPlan& p) const;
    int64_t window_pool_cap(const KVGroupPlan& p) const;
    /* ceil(max_tok / block): the blocks one step's tokens can fill. */
    int64_t step_blocks(const KVGroupPlan& p) const;
    /* tp8 prefill P0: the steps' tokens a WINDOW group's pool holds beside the max_seqs windows (window_pool_cap: k x
     * step_blocks). One machine and --pp-lanes 1: 1. A pipeline of N lanes holds up to 2N - 1 steps' rows of one prompt
     * uncommitted -- N lanes' steps in flight and N - 1 inboxes with a lent chunk -- each from the keep floor, so the
     * newcomer's chunks run back to back over the lanes only when the pool holds them (a lend the pool refuses is not
     * made: the walk stops, never preempts). RADIANCE_PP_WIN_STEPS=k (1 .. 2N - 1, both nodes the same) sets it;
     * default 1, today's pool. */
    static int64_t window_steps(const Config& cfg);
    int64_t win_steps() const { return win_steps_; }

    /* Recycles a committed chunk's window blocks. ensure() keeps a chunk's blocks beside the
     * window and only the next ensure() recycles them, so a prefill waiting for its next chunk
     * would hold a whole chunk of blocks; several such prefills can exhaust the pool. The
     * scheduler calls this when it advances n_computed, passing the new n_computed.
     *
     * A sequence with a runtime window retains its reference and rewrites its ring in place, so
     * nothing below the floor may be recycled and this is a no-op for it. */
    void trim_window(uint64_t seq, int64_t keep_from);
    /* tp8 S5: a two-node pipeline's lanes run pieces of one prompt in several steps at once. While
     * any is in flight its first query `pos` reads keys down to pos - window + 1, so no recycle of
     * this sequence's window groups (ensure, trim_window) may pass `pos`. -1 lifts it. */
    void set_keep_floor(uint64_t seq, int64_t pos);

    /* ---------------- the runtime window (R-SWA; see SeqWindow) ---------------- */
    /* Mark a WINDOW group as carrying per-sequence runtime windows of `window_tokens`. Call before
     * plan_groups()/configure(): it changes the plan (the group is sized for the whole context
     * plus one ring a sequence, its window is not snapshotted, and the ring joins the fixed
     * costs), so a group declared after the plan is refused. A fixed-window group is untouched.
     *
     * A group that is not marked still accepts set_window() -- the caller then sizes the pool
     * itself, e.g. by declaring the group's window as the whole context -- and each sequence's
     * capacity is checked at set_window()/ensure() against the blocks actually carved. Once any
     * group is marked, set_window() arms only marked groups: a plain fixed-window group beside a
     * declared runtime window is refused, not silently converted (its pool is carved for the
     * fixed window). */
    int declare_runtime_window(int32_t group, int64_t window_tokens);

    /* Give a sequence a runtime window with `visible_lo` (its prefill length, image tokens
     * included) as the retained reference's end and a ring of `window_tokens` after it. Every
     * paged WINDOW group of the sequence gets the same floor. Call it before the sequence's KV
     * grows past `visible_lo` -- at admission, where the scheduler knows the prompt length -- so
     * the reference is written linearly and no checkpoint can be reserved for it (a snapshot
     * would describe a window the sequence no longer has).
     *
     * RAD_E_UNSUPPORTED  no windowed group, or the fixed/runtime-window mix above;
     * RAD_E_INVAL        a negative floor or a window of 0;
     * RAD_E_STATE        the sequence already holds tokens past the floor;
     * RAD_E_FULL         the reference plus the ring exceeds what this group carved. */
    int set_window(uint64_t seq, int64_t visible_lo, int64_t window_tokens);

    /* The sequence's window in `group`, or false when it has none (a fixed-window group keeps
     * KVGroupPlan::window_blocks and first_block_pos). The step batch maps a ring position with
     * SeqWindow's rule; every other position maps as (pos - first_block_pos) / block_size. */
    bool runtime_window(uint64_t seq, int32_t group, SeqWindow* out) const;
    /* Whether any group has a runtime window set for the sequence. Prefix publish, checkpoint
     * reservation and snapshots are skipped for it (see set_window). */
    bool has_runtime_window(uint64_t seq) const;
    /* The W declare_runtime_window gave the group, 0 if it carries no runtime windows. */
    int64_t runtime_window_tokens(int32_t group) const;

    /* Adopt blocks a prefix-cache hit found. `n_tokens` must be a whole multiple of the group's
     * block size: a partial block is never shared, because the next token written into it would
     * corrupt the cache entry. Bumps each block's refcount. */
    int  adopt(uint64_t seq, int32_t group, const std::vector<int32_t>& blocks, int64_t n_tokens);

    /* The child shares every whole block of the parent and copies the partial one on first write
     * (spec §7.3). A recurrent state cannot be shared, so the child gets its own slot and the
     * caller must restore a snapshot into it. */
    int  fork(uint64_t parent, uint64_t child);

    std::vector<BlockCopy> take_pending_copies();

    /* Prefix-cache and tier access to blocks. The cache holds a reference on every block it
     * indexes, so a cached block is never in the free list and cannot be handed to another
     * sequence under a cache entry. Nothing else may call these. */
    /* Takes a free block with no sequence attached, for the idle-session tiers: a restore needs
     * somewhere to put bytes before any sequence asks for them, and the prefix cache takes the
     * reference afterwards. The holder must release_block() if the restore fails. Does not
     * recall the loan; it stops at what the cache keeps in hand. */
    int  reserve_block(int32_t group, int32_t* out);
    /* Up to `n` blocks appended to `out`; returns how many. Recalls the loan for all of them up
     * front, since a block-at-a-time recall would drain the slab one buffer at a time. */
    int64_t reserve_blocks(int32_t group, int64_t n, std::vector<int32_t>* out);
    /* Takes one particular block another rank already chose. Block ids are shared across ranks
     * (RadBatch carries one table), so under tensor parallelism rank 0 picks and the others take
     * the same id. Refuses (RAD_E_STATE) a held block or one above the live mark rather than
     * substituting, since a rank restoring into a different block would corrupt only that rank's
     * output. */
    int  reserve_specific_block(int32_t group, int32_t block);
    /* The cache's reference on a block a sequence already holds. The block is marked as the
     * cache's for cache_only_blocks(). */
    int  retain_block(int32_t group, int32_t block);
    /* A reserved block's reference handed to the cache as it stands: marked, not counted again. */
    void cache_reserved_block(int32_t group, int32_t block);
    /* Releases the cache's reference on a marked block, or a reservation's on any other. */
    void release_block(int32_t group, int32_t block);
    /* tp8 loop P97 round 91 (debug; the engine sets it under RADIANCE_DEBUG_PP_INFLIGHT on a pipeline's leader): called with
     * (group, block, the entry point that dropped it) each time a paged block's last reference goes, under the caller's lock
     * (the scheduler's). Unset = nothing called. */
    using FreeHook = void (*)(void* ctx, int32_t group, int32_t block, const char* site);
    void set_free_hook(FreeHook f, void* ctx) { free_hook_ = f; free_hook_ctx_ = ctx; }
    int32_t block_refcount(int32_t group, int32_t block) const;
    /* Blocks only the cache holds: marked, at refcount one. This is what an eviction would free.
     * Maintained at every refcount change because it is read under the scheduler's lock, where a
     * walk of the cache would stall the step. */
    int64_t cache_only_blocks(int32_t group) const;

    const std::vector<int32_t>& block_table(uint64_t seq, int32_t group) const;
    int32_t state_slot(uint64_t seq, int32_t group) const;
    int     state_index_row(uint64_t seq, int32_t group, int32_t* out, int max) const;
    int64_t state_index_width(int32_t group) const;

    /* Slots handed to a sequence since the last drain, oldest first. The engine zeroes each on the
     * compute stream before the step that first reads it and then calls clear_state_clears(). */
    const std::vector<StateClear>& state_clears() const { return clears_; }
    void clear_state_clears() { clears_.clear(); }
    int64_t seq_tokens(uint64_t seq) const;

    /* ---------------- accounting ---------------- */
    int64_t free_blocks(int32_t g) const;

    /* Blocks of a group that something holds. Use this for occupancy, not `carve - free`:
     * free_blocks() is bounded by the live mark while the cache lends, so that difference would
     * count lent blocks as occupied. */
    int64_t held_blocks(int32_t g) const;

    /* The carve: the range every block id is addressed against. live_blocks() is what the cache
     * keeps unlent. */
    int64_t total_blocks(int32_t group) const;
    /* One past the highest held block, rounded up to a `held_hist_` bucket (0 when nothing is held):
     * an upper bound on every id a block table can name, which a streamed group's stage copies up
     * to for a step whose own tables it cannot read (kvstream/stage.h, "Volume"). It counts blocks
     * the prefix cache and other sequences hold too. */
    int64_t held_top_blocks(int32_t group) const;
    int64_t free_states(int32_t group) const;

    /* Pool size in bytes, the only unit in which groups can be summed: paged and stateful groups
     * count different objects, and paged groups share one token axis.
     *
     * pool_bytes() excludes lent blocks, which the expert slab reports as its own. Used bytes
     * count held blocks, owned by a sequence or referenced only by the prefix cache; a block
     * stops counting when it reaches the free list. */
    int64_t pool_bytes(int32_t group) const;
    int64_t pool_bytes_used(int32_t group) const;
    /* Bytes the budget carved for the group; the difference from pool_bytes() is lent to the
     * expert slab. */
    int64_t pool_bytes_carved(int32_t group) const;
    int64_t blocks_for(int32_t group, int64_t n_tokens) const;

    /* Whether a sequence of this length fits an empty pool. If not, preemption cannot help and
     * the request is failed rather than deadlocking the engine (spec §17). */
    bool can_ever_fit(int64_t n_tokens) const;

    /* Whether `seq` can grow to `n_tokens` without taking blocks from another sequence. */
    bool can_grow(uint64_t seq, int64_t n_tokens) const;
    /* tp8 loop D108 (lever GUC): can_grow over the groups not in `skip` only (IKVManager::can_grow_except) */
    bool can_grow_except(uint64_t seq, int64_t n_tokens, const std::vector<int32_t>& skip) const;
    /* tp8 loop D109: a stateful group's logical slots and the free ones (-1 / -1 for a paged or unknown group); the sequences held */
    int64_t state_slots(int32_t g, int64_t* free_out) const;
    int64_t sequences() const { return (int64_t)seqs_.size(); }
    /* Drop every sequence's state slot and put back any slot neither free nor held. The
     * scheduler calls this only when nothing is running (IKVManager::release_idle_states). */
    int release_idle_states();

    /* Blocks a paged group can still hand out, including the lendable part. */
    int64_t available_blocks(int32_t group) const;

    /* ---------------- the loan ----------------
     *
     * The paged groups lend unheld blocks to the expert slab in place. The carve fixes and backs
     * every address once and nothing here unmaps it; the loan only lowers how many of a group's
     * blocks the cache may hand out (the live mark). The slab keeps expert units in the blocks
     * above the mark in every layer's stripe, so the MoE GEMM need not read them across the link.
     * No memory is allocated or freed either way, so the loan makes no driver call.
     *
     * The loan is in tokens, counted down from the top of the carve. FULL groups are sized to run
     * out at the same token count, so a loan of T tokens is the top floor(T / block_size) blocks
     * of every FULL group. WINDOW groups are sized per sequence and never lent.
     *
     * A held block (owned by a sequence or indexed by the prefix cache) is never lent, so a loan
     * evicts nothing. The min-heap free list keeps free blocks at the top, where a loan reaches
     * them.
     *
     * The buffer is the free blocks the cache keeps in hand so a request finds room without a
     * recall: the larger of one prefill chunk (the most one step consumes) and the largest recent
     * shortfall. The shortfall term decays, so an idle server settles at the floor. */
    int64_t buffer_bytes() const;

    /* True for the FULL paged groups only. */
    bool    lendable(int32_t group) const;

    /* Tokens the cache can lend now: over the lendable groups, the least distance from the top of
     * the carve down to the highest held block plus the buffer. Rank 0 only (a follower tracks no
     * held blocks). Also decays the buffer's shortfall term, so call it once per arbiter tick. */
    int64_t spare_tokens();

    /* Lends `tokens` from the top, or takes back what a smaller number no longer covers. Lending
     * past a held block is refused (RAD_E_STATE). Taking back always succeeds here; the caller
     * must have moved the slab out of those blocks first. */
    int     set_loan(int64_t tokens);
    int64_t loan_tokens() const { return loan_; }

    /* Recall hook. A request needing more blocks than the cache has in hand calls it with the
     * loan it can still afford, and the slab owner drains to that before returning, so admission
     * is decided against the whole carve. Without a hook, lent blocks are not recalled and the
     * request gets RAD_E_FULL. */
    void    set_reclaim(std::function<int(int64_t tokens)> f) { reclaim_ = std::move(f); }

    /* Copies the leader's loan onto a follower rank. Block ids are shared across ranks and only
     * rank 0 tracks sequences, so a follower takes the leader's mark instead of computing one;
     * its slab occupies the same block ids of its own pool. */
    int     follow(const KVManager& leader);

    /* Blocks of a group the cache may hand out: the carve less the loan. */
    int64_t live_blocks(int32_t group) const;

    /* ---------------- preemption by recompute (spec §7.1, §17) ---------------- */
    /* Frees the sequence's blocks and state slots and resets it to zero tokens. A recurrent
     * state that was not snapshotted cannot be resumed, so the sequence replays from its last
     * checkpoint or from zero. No "needs re-prefill" flag is kept: the scheduler's
     * `r.n_computed = 0` (preempt_back) drives the replay, and seq_tokens() == 0 reflects it. */
    int  preempt(uint64_t seq);

    /* ---------------- speculative rejection (spec §10) ---------------- */
    /* Shrinks the sequence to `n_tokens` and frees the paged blocks past it. A verify writes KV
     * for 1 + n_spec positions and the sampler accepts a prefix; `ensure` is monotone and cannot
     * undo the rest.
     *
     * Paged groups only. The linear state and conv window have already absorbed the rejected
     * tokens: the conv cache is a rolling window of conv_width-1 + n_spec entries, and the kernels
     * handle a rejection by moving the read offset (core/sample/accept.h). Freeing a state slot
     * here would destroy the state that offset points into. Unlike preempt, the sequence keeps
     * its state slots and window base. */
    int  rollback(uint64_t seq, int64_t n_tokens);

    /* The absolute token position block_table(seq, group)[0] covers: zero for a FULL group, the
     * recycled prefix for a WINDOW group. The slot mapping is (pos - first_block_pos) /
     * block_size; without the offset a sliding-window sequence writes to the wrong slot once it
     * passes its window.
     *
     * A sequence with a runtime window (set_window) keeps 0 for the group's whole life: its table
     * is [reference][ring] from position 0 and only the ring's slot index recycles (SeqWindow),
     * so the mapping above holds for the reference and SeqWindow's rule for the ring. */
    int64_t first_block_pos(uint64_t seq, int32_t group) const;

    /* The first table entry changed since the last call; entries below it are unchanged, and
     * kNoDirty means none changed. The call clears the mark, so it has one reader: the batch
     * builder, which stages only the changed tail. An unseen sequence returns 0. */
    int64_t take_table_changes(uint64_t seq, int32_t group) const;
    static constexpr int64_t kNoDirty = INT64_MAX;

    /* Free victims, in the order given, until `seq` can be extended to `n_tokens`.
     *   RAD_OK        room was made; *preempted lists who paid for it
     *   RAD_E_FULL    even an empty pool cannot serve it; fail the request, do not retry
     * The caller supplies the victim order, since priority is the scheduler's policy. */
    int  make_room(uint64_t seq, int64_t n_tokens,
                   const std::vector<uint64_t>& victims,
                   std::vector<uint64_t>* preempted);

    /* ---------------- linear-state checkpoints (spec §7.3) ----------------
     *
     * Snapshots live in pinned host memory: no kernel reads them, they are only copied back into
     * a live state slot. A save is one copy across the link after the step that produced the
     * state, a restore one copy back before the step that resumes from it (a few ms for a
     * 50-100 MiB snapshot).
     *
     * The store is owned by the engine and shared by every rank: a slot holds each rank's shard
     * at its own offset (`rank_off`). Rank 0 hands out slot ids and the other ranks use them.
     * Without a store no slot is handed out and a hybrid model's prefix hits replay their linear
     * layers from zero. `checkpoint_bytes()` is this rank's shard. */
    void    set_checkpoint_store(HostArena* store, int64_t rank_off);
    int64_t checkpoint_bytes() const { return checkpoint_bytes_; }
    int64_t checkpoint_slots() const { return ck_store_ ? ck_store_->capacity() : 0; }
    int64_t free_checkpoint_slots() const { return ck_store_ ? ck_store_->free_slots() : 0; }
    int  alloc_checkpoint(int32_t* slot_out);
    void free_checkpoint(int32_t slot);
    void* checkpoint_ptr(int32_t slot) const;
    /* The store holds `slot`: it was allocated and not given back since. */
    bool  checkpoint_held(int32_t slot) const;

    /* Snapshot and resume a sequence's whole linear state. On a hybrid model a prefix hit carries
     * the attention half in adopted blocks and the recurrent half only through these calls;
     * without them a hit resumes from whatever the slot last held, which still reads as fluent
     * text.
     *
     * The pool is layer-major, so the blob is a gather: for each stateful group in `plans()`
     * order, for each layer, `layer_bytes_per_state()` bytes. Both directions walk it the same
     * way; a checkpoint is only read back by the same build. Only copy 0 (the committed state) is
     * saved; the other copies hold replay factors for unaccepted tokens.
     *
     * Enqueued on `s`, so stream order puts a save after the step that produced the state and a
     * restore before the step that reads it. One pitched copy per stateful group. RAD_E_INVAL on
     * a bad slot or an unknown sequence.
     *
     * tp8 loop P70 (`rows`): a part of the slot -- per group handle, one byte per pool row (the group's layer slot):
     * nonzero = this call copies that row of the group's linear state and of each of its window pages, at the row's own
     * place in the blob; every other byte of the slot is left as it is. A null `rows`, a group past its end or an empty
     * entry = every row (today's call). So the rows a node's head writes can be saved behind its head and the others
     * behind its tail: the two part saves write the whole save's bytes. RAD_E_INVAL when an entry's size is not the
     * group's n_layers. */
    using RowParts = std::vector<std::vector<uint8_t>>;
    int checkpoint_save(const int32_t* state_slots, int n_slots, int32_t ck_slot, RadStream s,
                        const std::vector<int32_t>* win = nullptr, const RowParts* rows = nullptr);
    int checkpoint_restore(const int32_t* state_slots, int n_slots, int32_t ck_slot, RadStream s,
                           const std::vector<int32_t>* win = nullptr, const RowParts* rows = nullptr);
    /* Lever TI (ds41-pf2): after checkpoint_save of a snapshot whose position lies inside the step that wrote the state,
     * overwrite each CONV group's window in slot `ck_slot` -- the first `ctx` 4-byte ids of every layer's row, the
     * layout a prefill leaves (ngram_ids / ple_conv: the last conv_width - 1 ids at offset zero) -- with the `ctx` ids at
     * `ids` (device: the mapped ids of the snapshot's last ctx rows), enqueued on `s` behind the save. The rest of each
     * row is the save's (a prefill writes none of it). RAD_E_INVAL on a bad slot, a CONV group whose rows hold fewer
     * than `ctx` ids or are not 4-byte ids; RAD_OK with no CONV group. */
    int checkpoint_patch_conv(int32_t ck_slot, const void* ids, int64_t ctx, RadStream s);
    bool has_conv_state() const;

    /* ---------------- window snapshots (the sliding-window half of a prefix hit) ----------------
     * A WINDOW group keeps only the blocks its window can still read, so the prefix cache's block
     * lists do not describe it. A prompt extending a cached prefix at position P needs blocks
     * [lo, P/B), lo = max(0, P/B - (window_blocks - 1)), the floor recycle_window keeps for a
     * query at P. A checkpoint slot therefore carries, after the linear state, window_blocks pages
     * per snapshot group (every layer, layer-major rows), restored into fresh blocks seeded at
     * that floor.
     *
     * has_window_snapshot(): this rank's slot carries a window section.
     * window_rows(): from the leader's table, the block ids [lo, P/B) of every non-zero win_snap
     * group in plans() order, each padded with -1 to window_blocks; every rank addresses its own
     * pool with it, since followers keep no tables. False if the sequence no longer holds that
     * range.
     * seed_window(): gives a sequence with an empty table in each snapshot group the blocks
     * [lo, P/B) a restore will fill, before the ensure that extends it. Other WINDOW groups start
     * at the floor ensure sets. */
    bool has_window_snapshot() const { return window_ck_bytes_ > 0; }
    bool window_rows(uint64_t seq, int64_t pos, std::vector<int32_t>* out) const;
    int  seed_window(uint64_t seq, int64_t pos);
    /* The floor and end (block indices) of the window a query at `pos` reads in a group. */
    static int64_t window_lo(const KVGroupPlan& p, int64_t pos) {
        const int64_t b = pos / p.block_size - (p.window_blocks - 1);
        return b > 0 ? b : 0;
    }

    /* Byte address of a state slot, for the slot-mapping builder. Null when the group has no
     * base. */
    void*   state_ptr(int32_t group, int32_t layer, int32_t slot) const;

private:
    /* carve() wraps carve_into() and calls forget() on failure, so a carve that stops part way
     * cannot leave plans_ passing guards for block state that was never sized. plan_groups() also
     * starts from forget(). */
    int  carve_into(Pool& kv_pool);
    /* The token count at which the paged groups run out together for `budget_bytes` of pool,
     * under tokens_cap_, and each group's block count in `blocks` (by group index; a windowed
     * group capped at its window). carve_into() spends what this returns. */
    int64_t paged_split(int64_t budget_bytes, std::vector<int64_t>* blocks) const;

    /* A zero group's share of `tokens`: the block count of the shared table, capped at the window
     * for a windowed group. 0 for kUnboundedTokens, which is not a count. */
    int64_t zero_blocks(const KVGroupPlan& p, int64_t tokens) const;
    void forget();
    /* Turns a WINDOW group into a runtime-window one (declare_runtime_window). Returns false for a
     * group that is not windowed. */
    bool apply_runtime_window(KVGroupPlan& p) const;

    /* One traversal serving both checkpoint directions; see checkpoint_save. */
    int checkpoint_copy(const int32_t* state_slots, int n_slots, int32_t ck_slot, bool save,
                        RadStream s, const std::vector<int32_t>* win, const RowParts* rows);

    struct Seq {
        uint64_t id = 0;
        int64_t  n_tokens = 0;
        std::vector<std::vector<int32_t>> blocks;   /* per group */
        std::vector<int64_t> first_block_pos;       /* WINDOW: token pos of blocks[0] */
        std::vector<SeqWindow> win;                 /* per group: the runtime window, if any */
        std::vector<int32_t> state;                 /* per group, -1 when not stateful */
        /* Per group, the lowest table entry written since the batch builder last staged this
         * sequence. An append or truncation lowers it to where it touched; a shift lowers it to
         * zero; kNoDirty is unchanged. Mutable because take_table_changes() clears it. */
        mutable std::vector<int64_t> dirty_from;
        /* tp8 S5 (set_keep_floor): the lowest position a query still in flight elsewhere reads from
         * (a piece of the prompt in another lane's step); a window group keeps what it reads. -1:
         * none, always on one lane. */
        int64_t keep_floor = -1;
    };

    int  grab_block(int32_t g, int32_t* out);
    void drop_block(int32_t g, int32_t b);
    /* Increments a held block's refcount and keeps the cache-only count in step. */
    void add_ref(size_t g, int32_t b);
    int  grab_state(int32_t g, int32_t* out);
    void drop_state(int32_t g, int32_t s);
    Seq* find(uint64_t seq);
    const Seq* find(uint64_t seq) const;
    /* Recycle a WINDOW group's blocks no query at or past `keep_from` can read. A runtime window
     * (SeqWindow) is not trimmed: its reference must stay and its ring rewrites slots in place. */
    void recycle_window(Seq* s, int64_t keep_from);
    /* The table length a runtime-windowed sequence needs to hold `n_tokens`: the reference's
     * blocks, then the ring's up to its whole span. */
    static int64_t window_table_len(const KVGroupPlan& p, const SeqWindow& w, int64_t n_tokens);

    std::vector<KVGroupPlan> plans_;
    std::vector<std::vector<int32_t>> free_blocks_;   /* per group */
    std::vector<std::vector<int32_t>> refcount_;      /* per group, per block */
    /* Per group, per block: the prefix cache holds one of the references. A free block is never
     * marked. `cache_only_` is, per group, how many marked blocks are at a count of one. */
    std::vector<std::vector<uint8_t>> cached_;
    std::vector<int64_t>              cache_only_;
    std::vector<std::vector<int32_t>> free_states_;   /* per group */
    std::unordered_map<uint64_t, Seq> seqs_;
    std::vector<BlockCopy> pending_;

    HostArena* ck_store_ = nullptr;                   /* set_checkpoint_store */
    int64_t   ck_rank_off_ = 0;
    int64_t   checkpoint_bytes_ = 0;
    int64_t   window_ck_bytes_ = 0;   /* the window section of checkpoint_bytes_ */
    std::vector<StateClear> clears_;                  /* grabbed slots the engine must zero */
    void*     pool_base_ = nullptr;
    BundleComparison bundling_;
    std::string report_;
    int64_t   max_seqs_ = 0;
    int64_t   state_seqs_ = 0;   /* tp8 loop D109 (2): the stateful groups' logical slots (RADIANCE_KV_STATE_SEQS; max_seqs_ unset) */
    int64_t   max_ctx_ = 0;
    int64_t   max_tok_ = 0;      /* --max-num-batched-tokens; the buffer floor is one of these */
    int64_t   win_steps_ = 1;    /* tp8 prefill P0: window_steps(cfg) */
    bool    snap_drafter_ = false;   /* set_drafter_window_snapshot */
    /* plan_groups() computes these; carve() spends against them and ceiling() reports on them. */
    int64_t   fixed_ = 0;      /* the non-negotiable floor: states, conv slots, padding */
    int64_t   ckpts_ = 0;      /* --checkpoint-slots, kept for the warning on a model with none */
    int64_t   tokens_cap_ = 0; /* cap_paged_tokens(): the least any rank can carve; 0 is none */
    int64_t   kvram_slot_tokens_ = 0;   /* cap_kvram_slots() */
    int64_t   kvram_ix_slot_tokens_ = 0;   /* KVIX: cap_kvram_ix_slots() */
    bool      kvram_track_ = false;     /* kvram_track_frees() */
    std::vector<std::vector<int32_t>> kvram_freed_;   /* per group: see kvram_freed() */
    /* KV streaming's state by group handle (kvstream/mirror.h); empty when nothing streams. */
    KVStreamStore stream_;

    /* declare_runtime_window(): group -> W. Survives forget(), which plan_groups() calls at its
     * start: it is a declaration about the program, not about a plan. */
    std::unordered_map<int32_t, int64_t> runtime_decl_;

    /* ---- the loan (see the public block) ----
     *
     * `live_` is the carve less the loan. Every carved id stays in `free_blocks_`; ids at or
     * above live_ are just not handed out. The free list is a min-heap so the lowest free id goes
     * out first: held blocks pack at the bottom and the top, the only part a loan reaches, drains.
     * A stack would hand out the most recently freed id, often a high one. The heap also makes the
     * gate a single check: if any free id is below live_, the smallest one is.
     *
     * `held_hist_` counts held blocks per bucket, so finding the highest held block is a walk of
     * a few thousand counters, not a refcount scan. It bounds how far a loan may reach, so it is
     * maintained on the allocation path; a stale value would lend a held block. */
    /* The buffer per group, in blocks. `chunk_blocks_` is the floor (one prefill chunk, fixed at
     * plan time). `short_peak_` is the largest recent admission shortfall, raised by grow_for and
     * decayed by spare_tokens().
     *
     * Only the shortfall is recorded, never the recall: grow_for recalls shortfall plus buffer,
     * and feeding that back would grow the buffer from its own value until it reached the carve. */
    std::vector<int64_t>  chunk_blocks_;
    std::vector<int64_t>  short_peak_;
    Pool*    pool_ = nullptr;
    int64_t  loan_ = 0;                     /* tokens lent from the top of every lendable group */
    uint64_t seq_frees_ = 0;
    uint64_t one_holder_drops_ = 0;          /* tp8 loop D93: see one_holder_drops() */
    FreeHook    free_hook_ = nullptr;        /* tp8 loop P97 round 91 (debug): see set_free_hook() */
    void*       free_hook_ctx_ = nullptr;
    const char* free_site_ = nullptr;        /* the entry point dropping blocks now (free_hook_ only) */
    std::function<int(int64_t)> reclaim_;
    std::vector<int64_t>  live_;            /* per group: blocks the cache may hand out */
    std::vector<int64_t>  free_usable_;     /* per group: free ids below live_ */
    std::vector<int64_t>  bucket_blocks_;   /* per group: blocks one held_hist_ bucket covers */
    std::vector<std::vector<int32_t>> held_hist_;   /* per group, per bucket: held blocks */

    int64_t  buf_blocks(size_t i) const;
    /* KVRAM: a host-backed group's slot cache in blocks (cap_kvram_slots' tokens, at most its id
     * space once carved) and in reserved bytes. */
    int64_t  kvram_slot_blocks(const KVGroupPlan& p) const;
    int64_t  kvram_slot_bytes(const KVGroupPlan& p) const;
    /* One past the highest held block, rounded up to a bucket. */
    int64_t  held_top(size_t i) const;
    /* The blocks a loan of `tokens` takes off the top of group i. */
    int64_t  lent_blocks(size_t i, int64_t tokens) const;
    /* Moves every lendable group's mark to a loan of `tokens`, unchecked (set_loan checks). */
    void     apply_loan(int64_t tokens);
    int  grow_for(int32_t g, int64_t blocks);
    void note_held(int32_t g, int32_t b, int delta);
    bool      configured_ = false;
    static const std::vector<int32_t> kNoBlocks;
};

}  /* namespace rad */
