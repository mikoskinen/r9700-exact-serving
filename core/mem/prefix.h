/* prefix.h -- prefix caching (spec §7.3). Full and linear attention need separate mechanisms.
 *
 * Full attention: content-hashed blocks with a chained hash, so a block's identity includes its
 * whole prefix. LRU eviction and copy-on-write on fork. Multimodal spans are keyed by their
 * processed patches, not the file bytes (MMContentKey).
 *
 * Linear attention: state checkpoints. A GDN layer's recurrent state at position N depends on all
 * of 0..N and is one fixed-size object per sequence (on Qwen3.5-27B, 48 heads of 128x128 fp32 is
 * 3 MiB a layer, 144 MiB across its 48 linear layers), far too large to snapshot per 16-token
 * block. This follows vLLM's `--mamba-cache-mode align` with two changes:
 *
 *   (a) The checkpoint interval is decoupled from the attention block size. vLLM inflates the
 *       attention block to the mamba page (528 tokens for Qwen3.5, 2240 for the 35B-A3B), so
 *       shorter prompts get no attention hits either. Here the attention block stays 16 (§7.2
 *       takes it from the kernel; libr4d's paged attention is compiled for 16) and
 *       Config::checkpoint_interval is a separate, larger number. A hit between checkpoints
 *       reuses the attention blocks and replays only the linear layers from the last checkpoint:
 *       in CacheHit, `n_attn_tokens` is free, `[n_linear_tokens, n_attn_tokens)` costs a
 *       linear-layers-only pass, and the rest is ordinary prefill.
 *
 *   (b) Checkpoints are taken deliberately. vLLM writes one only when a step happens to end on a
 *       boundary. The scheduler here owns chunk boundaries (spec §7.1) and splits a chunk at the
 *       interval (next_checkpoint_after()), so a checkpoint is always written, at the cost of an
 *       occasional short chunk.
 *
 * Block sizes: an entry covers block_size() tokens, the lcm of the cached groups' block sizes, and
 * holds block_size() / B blocks of a group whose blocks are B tokens. A model whose layers keep KV
 * at different strides (a compressed group at one row per r tokens beside one per token) is cached
 * in every group; a hit is then a multiple of every group's block. The chunk quantum is a multiple
 * of every paged group's block (core/sched/geometry.cpp), so checkpoints land on entries.
 *
 * Sizing: the cache holds a KV reference on every block it indexes, so pool demand scales with
 * live sessions, not running requests. Hit rate falls off a cliff with pool utilisation: intact
 * below about 75%, half gone by about 81%, and zero once the sessions no longer fit, because each
 * turn evicts the prefixes the next one needs. Output is unaffected; TTFT grows 10-100x. A context
 * of T tokens occupies about 1.8 x T pool-tokens across the paged groups. The budget gives the
 * cache what the experts can spare (core/mem/vram_budget.h); --host-pool-mib moves that.
 *
 * Monitoring: `kv_util` (/stats, or vllm:kv_cache_usage_perc) predicts trouble and
 * `radiance:prefix_cache_evictions_total` counts it. The hit rate lags: it falls only after a
 * reusable prefix is already gone.
 */
#pragma once
#include "mem/kv.h"
#include "rad_core.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rad {

class IdleTiers;

/* ------------------------------------------------------------------ block identity */
/* 128 bits, chained: identical spans under different prefixes are different blocks. The width
 * makes a collision improbable; the token compare on lookup makes a wrong hit impossible. */
struct BlockHash {
    uint64_t hi = 0, lo = 0;
    bool operator==(const BlockHash& o) const { return hi == o.hi && lo == o.lo; }
    bool operator!=(const BlockHash& o) const { return !(*this == o); }
    bool valid() const { return hi != 0 || lo != 0; }
    std::string str() const;
};

struct BlockHashHash {
    size_t operator()(const BlockHash& h) const { return (size_t)(h.lo ^ (h.hi * 0x9e3779b97f4a7c15ull)); }
};

/* A multimodal span, keyed by content. Placeholder token ids are the same for every image, so
 * `hash` is the item's content key (core/mm: its processed patches, grid and tiling) mixed with
 * the run's row offset, by media_keys in core/sched/mem_iface.h (spec §7.3, §11). The same picture
 * at the same resolution and place hits even if the file bytes differ, and different pictures
 * never alias. Hashing the file instead would hit with stale KV whenever preprocessing changes. */
struct MMContentKey {
    int32_t  tok_begin = 0;    /* [begin, end) in prompt-token coordinates */
    int32_t  tok_end = 0;
    uint64_t hash = 0;
};

/* The chained hash of one block. `parent` is the previous block's hash (a zeroed BlockHash for
 * block 0), `block_begin` is the block's first token position. */
BlockHash chain_block_hash(const BlockHash& parent, const int32_t* toks, int32_t n,
                           const MMContentKey* mm, int32_t n_mm, int64_t block_begin);

/* ------------------------------------------------------------------ the split lookup */
struct CacheHit {
    int32_t n_attn_tokens   = 0;   /* attention KV reused directly, always a whole block multiple */
    int32_t n_linear_tokens = 0;   /* linear state reused; <= n_attn_tokens, a checkpoint multiple */
    int32_t checkpoint_slot = -1;  /* the snapshot holding that state, -1 if none */
    int32_t given_back      = 0;   /* reusable tokens a HitCap took off the whole hit */
    /* Where the prompt leaves a head at least two cached prompts already left differently (the
     * same instructions in front of different texts), or 0. One cached prompt past it is not
     * enough: the next could be the same conversation going on. A snapshot there serves every
     * request that starts with that head (Scheduler::admit_one). Uncapped by a HitCap. */
    int32_t branch_at       = 0;
};

/* Ends a hit early on purpose: at or below `tokens`, on a block and (with recurrent state) on the
 * deepest checkpoint at or below it, unless that gives back more than `max_give_back` reusable
 * tokens, in which case the whole hit stands. For a drafter whose KV the cache does not hold
 * (Scheduler::init, --draft-refill): recomputing the prompt's tail gives it context, and the
 * give-back limit stops a far-off checkpoint from turning that into a long recompute. */
struct HitCap {
    int64_t tokens = 0;
    int64_t max_give_back = 0;
};

/* ------------------------------------------------------------------ retention policy */
/* Which checkpoints a session keeps. Spec §19.1 treats geometric backoff as unmeasured, so the
 * policy is a replaceable class with two alternatives alongside it. */
class CheckpointPolicy {
public:
    virtual ~CheckpointPolicy() = default;
    virtual const char* name() const = 0;
    /* `positions` ascending, one per checkpoint the session holds; fill `keep` with the subset to
     * retain. The tip, positions.back(), must always be kept: an appending transcript resumes
     * from it. */
    virtual void select(const std::vector<int64_t>& positions, std::vector<int64_t>* keep) const = 0;
    /* The most snapshots the policy keeps for one session that grows to `ctx` tokens with a
     * checkpoint on every `interval`, retention applied after each: the session's standing share
     * of the store. The base applies select() to its own output one checkpoint at a time, which
     * is cheap only for a policy that keeps few. */
    virtual int64_t held(int64_t ctx, int64_t interval) const;
    /* Tokens before the tip a hit must be able to end at: a drafter whose KV the cache does not
     * hold recomputes that much of the prompt's tail (Scheduler::init, HitCap). 0: none. A policy
     * that would otherwise keep nothing that deep keeps one snapshot there. */
    virtual void set_floor(int64_t) {}
};

/* Keep the tip and, at every scale S = interval x 2^k, the shallowest checkpoint in the tip's
 * bucket [j*S, (j+1)*S) and in the bucket before it. Depths behind the tip grow geometrically, a
 * session keeps about log2(tip / interval) + 2 snapshots, and a turn that diverges d tokens behind
 * the tip resumes less than max(2d, 2 x interval) below the divergence (spec §7.3). Buckets are
 * fixed token ranges, so the rule applied again after more checkpoints keeps the same ladder, and
 * a snapshot it drops is never one it would select later. */
class GeometricBackoff final : public CheckpointPolicy {
public:
    /* `interval` is the resolved checkpoint interval, the smallest scale. */
    explicit GeometricBackoff(int64_t interval) : interval_(interval > 0 ? interval : 1) {}
    const char* name() const override { return "geometric-backoff"; }
    void select(const std::vector<int64_t>& positions, std::vector<int64_t>* keep) const override;

private:
    int64_t interval_;
};

/* The two ends of the trade, for comparison. tip-only under a drafter floor also keeps the deepest
 * snapshot at or below tip - floor: without it a refill-capped hit finds nothing to end on, keeps
 * the whole hit, and the request decodes with no drafts (8 sessions of 22k tokens: 5 ran
 * unspeculated, decode 424-521 t/s against 738-754 under geometric backoff). */
class KeepTipOnly final : public CheckpointPolicy {
public:
    const char* name() const override { return "tip-only"; }
    void select(const std::vector<int64_t>& positions, std::vector<int64_t>* keep) const override;
    int64_t held(int64_t, int64_t) const override { return floor_ > 0 ? 2 : 1; }
    void set_floor(int64_t tokens) override { floor_ = tokens > 0 ? tokens : 0; }
private:
    int64_t floor_ = 0;
};
class KeepAll final : public CheckpointPolicy {
public:
    const char* name() const override { return "keep-all"; }
    void select(const std::vector<int64_t>& positions, std::vector<int64_t>* keep) const override;
    int64_t held(int64_t ctx, int64_t interval) const override;
};

/* The policy --checkpoint-policy names, at the resolved checkpoint interval. config_parse admits
 * only the three names, so any other is geometric backoff. */
std::unique_ptr<CheckpointPolicy> make_checkpoint_policy(const std::string& name, int64_t interval);

/* ------------------------------------------------------------------ the store's size */
/* --checkpoint-slots auto. Every sequence --max-num-seqs admits gets its session's standing share
 * at --max-model-len (CheckpointPolicy::held) plus one slot for the checkpoint its running turn
 * writes while the previous turn's snapshots are still held. The store is pinned for the life of
 * the process, so the count is bounded by two byte budgets the engine measures: `share`, the part
 * of host memory the store may take, and `room`, what the host can pin after everything still to
 * be allocated. Under the share it never drops below kCheckpointSlotsFloor (or `want`, if fewer);
 * the room is a hard bound. */
constexpr int64_t kCheckpointSlotsFloor = 8;

/* The least --host-headroom-mib is reduced to for a store's floor (host_reserve_for_floor). */
constexpr int64_t kHostReserveFloor = (int64_t)1 << 30;

struct CheckpointSlots {
    int64_t per_seq = 0;      /* snapshots a sequence is given */
    int64_t want = 0;         /* --max-num-seqs x per_seq */
    int64_t slots = 0;        /* the store's size */
    enum class Bound { Want, Share, Room } bound = Bound::Want;
};

/* What --checkpoint-slots auto wants before any byte budget applies: the policy's hold for one
 * --max-model-len session plus one for its running turn, for each of --max-num-seqs. */
int64_t checkpoint_slots_want(const CheckpointPolicy& policy, int64_t max_seqs, int64_t ctx,
                              int64_t interval);

CheckpointSlots checkpoint_slots_auto(const CheckpointPolicy& policy, int64_t max_seqs,
                                      int64_t ctx, int64_t interval, int64_t slot_bytes,
                                      int64_t share_bytes, int64_t room_bytes);

/* The reserve to charge a store whose floor `need_bytes` must fit. `room_bytes` is what the host
 * can pin with `margin_bytes` (--host-headroom-mib) held free; it is what the engine measures, not
 * what a model or a KV encoding is assumed to cost.
 *
 * The reserve is a courtesy to the system -- the process's unpooled allocations, the load's
 * staging windows, the page cache -- and a store that turns prefix reuse on or off outranks it: a
 * store too small for one snapshot re-prefills the whole conversation on every turn, while the
 * reserve it displaced is memory the host would merely have kept. So the reserve gives back
 * exactly the shortfall, never below kHostReserveFloor, and never above the margin asked for.
 * It answers `margin_bytes` unchanged whenever the floor already fits, so a host with room to
 * spare never sees the reserve move. */
int64_t host_reserve_for_floor(int64_t need_bytes, int64_t room_bytes, int64_t margin_bytes);

/* ------------------------------------------------------------------ a release */
/* What PrefixCache::release_session took out and what it left. Blocks are left for three
 * reasons, counted apart so a caller can tell a half-shared conversation from a busy one: the
 * caller asked for them (`keep_tokens`), another stored session's chain runs through them (a
 * system prompt two conversations open with belongs to both), or a live sequence holds them. */
struct SessionRelease {
    int64_t sessions = 0;        /* rows the label or id named */
    int64_t entries = 0;         /* blocks forgotten, from VRAM or the host tier */
    int64_t tokens = 0;          /* entries x block size */
    int64_t device_bytes = 0;    /* pool bytes given back */
    int64_t host_bytes = 0;      /* host-tier slots given back */
    int64_t snapshots = 0;
    int64_t kept_tokens = 0;     /* the chain's start, as asked, whole blocks */
    int64_t kept_shared = 0;     /* blocks beyond that on another stored session's chain */
    int64_t kept_live = 0;       /* blocks a running or waiting request holds */
};

/* ------------------------------------------------------------------ the cache */
class PrefixCache {
public:
    /* `kv` must already be configured. The cache holds a KV reference on every block it indexes,
     * so an indexed block is never on the free list and cannot be handed to another sequence.
     *
     * `checkpoint_interval` is the scheduler's resolved interval, not cfg.checkpoint_interval:
     * chunk_geometry_resolve rounds the flag up to the chunk quantum. Using the raw value would
     * make reserve_checkpoint refuse every checkpoint and lookups search the wrong stride. */
    int configure(const Config& cfg, KVManager* kv, int64_t checkpoint_interval);
    bool enabled() const { return enabled_; }
    /* Tokens one entry covers: the lcm of the cached groups' block sizes. Hits, publishes and
     * checkpoint keys are whole entries. */
    int64_t block_size() const { return block_size_; }
    /* tp8 loop D110 (lever PCE): the groups' lcm, the entry RADIANCE_PREFIX_ENTRY_TOKENS replaced (= block_size() unset) */
    int64_t entry_lcm() const { return pce_lcm_ > 0 ? pce_lcm_ : block_size_; }
    /* tp8 loop D116 (fn4 pc_entry, lever PCE in process): the entry from here, `tokens` (<= 0: the groups' lcm) -- taken only on an
     * EMPTY cache (right after a reset's drop: no entry, no incremental publish state, no snapshot, no overlay, no hold) without a
     * host tier, for a multiple of the lcm <= 4096 that divides the checkpoint interval (with linear state). 1 = taken, 0 = already
     * that entry, -1 = refused with `why` (the entry stays). Rebuilds what configure() derived from the entry (per_, entry_groups_)
     * and starts a new generation, as a reset does. */
    int set_entry_tokens(int64_t tokens, std::string* why);
    int64_t checkpoint_interval() const { return interval_; }
    const std::vector<int32_t>& cached_groups() const { return groups_; }
    /* Whether the host tier can hold this cache's entries. False when a cached group streams: its
     * rows are addressed by the sequence's block ids, so entries stay in VRAM and are evicted
     * whole (docs/KV-STREAMING.md §4.1). */
    bool demotable() const { return demotable_; }
    /* Blocks of cached_groups()[i] in one entry: block_size() over that group's block size. */
    int64_t blocks_per_entry(size_t i) const { return i < per_.size() ? per_[i] : 0; }
    /* The group of each block an entry holds, in the order of its block list (Entry::blocks,
     * TierJob::blocks, rebind): cached_groups()[i] repeated blocks_per_entry(i) times. The idle
     * tiers move an entry as these blocks, one per slot. Equal to cached_groups() when every
     * cached group has the same block size. */
    const std::vector<int32_t>& entry_groups() const { return entry_groups_; }
    std::string report() const;

    /* Overrides the policy configure() installed from Config::checkpoint_policy (custom policies,
     * tests). Call after configure(), which would undo it. */
    void set_policy(std::unique_ptr<CheckpointPolicy> p);
    /* The drafter's refill window (CheckpointPolicy::set_floor), held across set_policy. */
    void set_drafter_floor(int64_t tokens);
    const CheckpointPolicy& policy() const { return *policy_; }
    /* tp8 loop P82 (lever PCK, fn4 pc_keep % 4): the retention retain() runs, chosen at run time -- 0 the policy configure() /
     * set_policy() installed, 1 geometric-backoff, 2 tip-only, 3 keep-all (made at configure, at the resolved interval, with the
     * drafter floor). Takes effect at the next retention (a reservation that finds the store full). */
    void set_policy_override(int p) { pol_over_ = (p >= 1 && p <= 3) ? p : 0; }
    /* IDEAS track lever DER (HYPERFLARE-IDEAS row 10; ~/gpu/ds41/tp8/ideas/STATE.md item 3): the full store's victim order.
     * 0 (RADIANCE_PC_RETAIN unset) = today: the least recently used snapshot, a tip like any other. 1 = CONVERSATION DEMAND
     * first: the session whose newest use is oldest gives up its snapshots, the shallowest first and its tip last. 2 = ROLE
     * first: the least recently used snapshot that is NOT its session's tip; a tip only when every remaining one is. */
    void set_retain_order(int mode) { retain_order_ = mode < 0 || mode > 2 ? 0 : mode; }
    int  retain_order() const { return retain_order_; }
    const CheckpointPolicy& active_policy() const { return pol_over_ > 0 && over_[pol_over_] ? *over_[pol_over_] : *policy_; }

    /* tp8 loop P82: prefix miss accounting (RADIANCE_PC_MISS=1 at configure; off = nothing recorded, nothing printed). Every
     * entry an eviction or a trim erases is remembered as a ghost (a direct-mapped table of 2^22 words: the key's high half
     * and the site that erased it) and every snapshot retention or a full store takes as a snapshot ghost (its position and
     * reason, the last 65,536); an admission's lookup (blocks wanted, a session) then walks its chain on through the ghosts
     * to where it WOULD have resumed, and a shortfall is printed once a request ('prefix lookup (tp8 loop P82): ...') and
     * counted by cause. The scheduler names the site of each eviction / trim it asks for (set_evict_site). */
    enum { kPmrUnknown = 0, kPmrPrewait, kPmrGate, kPmrEnsure, kPmrOverdue, kPmrGrow, kPmrNoa, kPmrTrim, kPmrSnapRetain,
           kPmrSnapFull, kPmrOther, kPmrN };
    static const char* pmr_name(int c);
    bool pmr_on() const { return pmr_on_; }
    void set_pmr(bool on);
    void set_evict_site(int site) { ev_site_ = site >= 0 && site < 8 ? site : 0; }
    struct Pmr {
        int64_t lookups = 0, resumed_tok = 0, lossy = 0, lost_tok = 0;
        int64_t n[kPmrN] = {}, tok[kPmrN] = {};
        int64_t ghosts = 0, ck_ghosts = 0;
    };
    const Pmr& pmr() const { return pmr_; }
    /* One line's body: lookups, tokens resumed, tokens lost by cause, the snapshot store's state and evictions by reason. */
    std::string pmr_summary() const;

    /* ---------------- full attention ---------------- */
    /* Longest cached prefix, in whole entries, plus the checkpoint that covers the linear state
     * for a prefix of it. `blocks_out`, when given, receives the block ids per cached group, in
     * cached_groups() order, ready for KVManager::adopt(): blocks_per_entry(i) of them an entry.
     *
     * Never returns the whole prompt: one token must remain to compute a logit from, so a full
     * hit is backed off by one entry. `cap`, when given, ends the hit early (HitCap). `session`,
     * when not 0, is the request being admitted: it takes over the snapshots on the chain it hit
     * (take_over). */
    CacheHit lookup(const std::vector<int32_t>& tokens,
                    const std::vector<MMContentKey>& mm,
                    std::vector<std::vector<int32_t>>* blocks_out = nullptr,
                    const HitCap* cap = nullptr, uint64_t session = 0) const;
    /* tp8 loop P87 (lever SRB on the pair; the Qwen line's PrefixCache::probe, qfn-on-ds a5eef820): the tokens a lookup of `tokens`
     * would let a sequence skip now (the whole entries on the card or held by the host tier -- an admission restores those before its
     * lookup --, backed off by one on a full hit; with window / recurrent state the deepest snapshot at or below) -- an ESTIMATE for the scheduler's prefill order: no LRU touch, no counter, no snapshot taken over,
     * nothing handed out, no ghost walk. */
    int64_t probe(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm) const;

    /* Publish the whole entries a sequence just filled. `blocks[i]` is the block table of
     * cached_groups()[i]. Takes a KV reference on every newly indexed block. */
    int insert(uint64_t session,
               const std::vector<int32_t>& tokens,
               const std::vector<MMContentKey>& mm,
               const std::vector<std::vector<int32_t>>& blocks,
               int64_t n_tokens,
               const std::string& label = std::string());
    /* tp8 loop P61 (lever PCI, fn4 sched_pub_inc): a RUNNING prompt's chunk-by-chunk publish (the scheduler's D55b) as the
     * same insert, done only over what changed since this session's last one. insert() redoes the whole computed prefix every
     * chunk (the chain, a map find a step for the loop, the touch, the snapshot pin and the tiers' note: ~9.9 ms a 4096-row
     * chunk at 128k on the host, ~147 ms over a 128k prompt -- the leader's 'idle before heads' 134.6 ms in lq260), so its cost
     * grows with the context. Here the entries [0, w) the last publish left holding this session's own blocks are skipped:
     * live (this sequence holds them), so no eviction, trim or republish takes them, the loop would do nothing on them and
     * their LRU place matters to nobody until the close's whole insert touches them again. What insert() would still do there
     * is done: the entries it left holding other blocks (`foreign`) get the whole step every time, the snapshot pin covers
     * [the last pass's deepest, the deepest now), the tiers' session row and take_over get the whole chain. Falls back to
     * insert() (and starts over) at the first publish, after anything that can drop an entry a live sequence holds (gen_:
     * clear, release_session, an expiry of one), when the block table moved, and with the host tier on. Exact as long as the
     * TTL outlives a prompt's prefill (an expiry would otherwise reach the older stamps first). */
    struct IncPub {
        uint64_t session = 0;
        int64_t  w = 0;                  /* entries [0, w) done by the session's last publish */
        int64_t  under_done = 0;         /* the snapshot pin has covered [0, under_done) */
        uint64_t gen = 0;                /* gen_ then */
        std::vector<BlockHash> hs;       /* the chain over [0, w) */
        std::vector<int64_t> foreign;    /* entries in [0, w) that did not hold this session's blocks, ascending */
        std::vector<int32_t> mark;       /* entry w - 1's block ids then (a moved table falls back) */
    };
    int insert_inc(uint64_t session,
                   const std::vector<int32_t>& tokens,
                   const std::vector<MMContentKey>& mm,
                   const std::vector<std::vector<int32_t>>& blocks,
                   int64_t n_tokens,
                   const std::string& label = std::string());
    /* tp8 loop P61: forget a session's incremental state (its prompt's last chunk published whole, preempted or closed) */
    void inc_forget(uint64_t session) { inc_.erase(session); }
    /* tp8 loop P61: publishes taken incrementally / whole by insert_inc, and the states held (tests, the scheduler's line) */
    int64_t inc_taken() const { return inc_n_; }
    int64_t inc_whole() const { return inc_whole_n_; }
    /* tp8 loop D110 (reads only): why insert_inc went whole, by the FIRST failing condition of its incremental test, and the
     * states the 256 bound dropped -- the leader's chunk publishes cost O(prompt) each when they go whole (lq321b: a cold 645k
     * prompt's 302 chunk publishes 18.9 s on the host, a host bench of the same 0.5 s incremental) */
    enum { kIncNoState = 0, kIncGen, kIncShorter, kIncChain, kIncHost, kIncMarkSize, kIncMoved, kIncWhyN };
    int64_t inc_why(int k) const { return k >= 0 && k < kIncWhyN ? inc_why_[k] : 0; }
    int64_t inc_bound_clears() const { return inc_bound_clears_; }
    std::string inc_summary() const;
    size_t  inc_states() const { return inc_.size(); }
    /* tp8 loop P61: every entry as text, sorted by key (key, blocks, tokens, in_lru, pinned, children) -- the host tests'
     * whole-state compare of insert and insert_inc */
    std::vector<std::string> dump_entries() const;
    /* tp8 loop P61: the entry under `h` holds these block ids (empty: no such entry) -- the host tests' LRU filter */
    std::vector<int32_t> entry_blocks(const BlockHash& h) const {
        auto it = map_.find(h);
        return it == map_.end() ? std::vector<int32_t>{} : it->second.blocks;
    }

    /* Release up to `n_entries` least recently used entries' KV references; returns how many went.
     * Entries a live sequence also holds are skipped, since releasing them frees nothing. With the
     * idle tiers on, an entry whose host copy has landed moves to the host tier instead of being
     * forgotten; only one with no host copy is lost. */
    int64_t evict_lru(int64_t n_entries);
    /* Give back up to `n_entries` entries' blocks for the scheduler's reserve without losing
     * anything a later turn could reuse. One oldest-first walk that skips entries a live sequence
     * also holds and, with the tiers on, entries whose host copy has not landed yet. Pressure
     * that cannot wait goes to evict_lru. Returns how many entries went: each gave back
     * blocks_per_entry(i) blocks of cached group i. */
    int64_t trim(int64_t n_entries);
    /* tp8 loop D93 lever FWS (RADIANCE_PC_WALK_SKIP=1 at configure; tests: set_walk_skip): after a trim / evict_lru walk
     * that visited every listed entry (no tiers, no spare set), the cache keeps the KV manager's one_holder_drops() and the
     * entries listed since; a later walk with that count unchanged checks only those entries (the rest are still shared:
     * an entry a walk found shared becomes evictable only when a block of it falls to one holder) and evicts the unshared
     * ones -- exactly what the full walk would do, since a walk that visits every entry splices each shared one to the back
     * and so leaves the list's order as it was -- or walks for real when they reach the asked count. The walk's stamps
     * (used_ns of every entry it found shared) are kept as one time (walked_ns_) that expire() and the snapshot expiry read
     * through entry_used(). Counted whatever the switch: walks / entries they visited / calls answered without one. */
    void set_walk_skip(bool on) { set_walk_skip_mode(on ? 1 : 0); }
    bool walk_skip() const { return fws_; }
    /* tp8 loop P96 lever FWT (RADIANCE_PC_WALK_SKIP=2 at configure; tests: set_walk_skip_mode(2)): FWS kept with a LIVE host tier
     * (mode 1 is off wherever the tier is on, fws_on). The record is the same claim -- every listed entry but those listed since is
     * shared -- and a walk keeps it under the tier unless a trim walk left an unshared entry in place because its host copy was
     * still in flight (that walk records nothing). A call answered from the record evicts as the calling walk would: trim drops an
     * entry whose copy has landed to the host tier (a candidate still in flight -> a real walk), evict_lru drops a landed one and
     * erases the rest; the candidates go in the list's order (Entry::lru_seq), as the walk meets them. Unset / 0 / 1 = today. */
    void set_walk_skip_mode(int m) {
        fws_ = m == 1 || m == 2;
        fwt_ = m == 2;
        fws_valid_ = false;
        fws_fresh_.clear();
    }
    int walk_skip_mode() const { return fwt_ ? 2 : fws_ ? 1 : 0; }
    struct WalkCounts {
        int64_t walks = 0, visited = 0, skips = 0, listed_checked = 0, listed_evicted = 0;
        int64_t inflight = 0;     /* tp8 loop P96: calls left to a trim walk for a candidate whose host copy was in flight */
        int64_t tier_drops = 0;   /* tp8 loop P96: of listed_evicted, entries dropped to the host tier (kept in the index) */
    };
    WalkCounts walk_counts() const { return fws_n_; }
    std::string walk_summary() const;
    /* tp8 loop D98 (RADIANCE_PREFIX_EXACT at configure, a bit set; tests: set_exact; unset / 0 = today word for word). The Qwen
     * line's gap (a) (qfn-on-ds cf24ddef lever EGN) in this cache: an entry a sealed snapshot rests on can be erased (evict_lru /
     * trim / expiry: the snapshot stays in the store) and indexed again by another publisher whose copy rounds otherwise (another
     * step shape, decode-written vs prefilled); deepest_ckpt matches the snapshot by its chain key, so a hit would resume its state
     * over bytes it was not computed from. With any bit set every entry carries the D98 clock value its bytes were indexed at
     * (born: a new entry, a republish; a host round trip keeps it) and a snapshot the value its owner's publish sealed it at.
     * Bit 4 = OBSERVE: counts only -- lookups whose snapshot rests on an entry born after its seal (and the tokens a refusal would
     * cost), and publishes whose own snapshots rest deeper than an entry the cache keeps another publisher's copy of (Qwen F72's
     * case, not refused here). Bit 1 = EGN: such a snapshot is never handed out (the lookup takes the deepest one that is not),
     * a whole publish that re-indexes the entries retires the stale ones on its chain, and a reservation at another request's
     * snapshot makes the saver its owner at the commit (unsealed until its publish). Bit 2 (the Qwen line's KOW) is not on this
     * line: the pair does not run fn4 preempt_keep. */
    void set_exact(int bits) { exact_ = bits < 0 ? 0 : bits & 5; }
    int  exact() const { return exact_; }
    struct EgnCounts {
        int64_t stale = 0, stale_tokens_lost = 0, refused = 0, retired = 0, reowned = 0, sealed = 0;
        int64_t f72_pubs = 0, f72_snaps = 0, rebirths = 0;
    };
    EgnCounts egn_counts() const { return egn_n_; }
    std::string egn_summary() const;
    /* tp8 loop D102 (RADIANCE_PREFIX_UNREST): the F72 / UNR3 counts as one line */
    std::string unrest_summary() const;
    /* Give up every VRAM copy that costs nothing to drop: host copy landed and no running sequence
     * reading it. Used when the memory has a better use (the expert slab's loan). Entries still
     * shared are retried after a sequence frees blocks. Returns how many entries left VRAM. */
    int64_t drop_clean();
    int64_t size() const { return (int64_t)map_.size(); }
    /* Entries holding blocks in the pool, as opposed to only a copy off the card. */
    int64_t resident() const { return (int64_t)lru_.size(); }
    /* Pool held by the cache alone, in tokens: blocks nothing else references, i.e. what an
     * eviction would actually free. The entry count overstates this, because entries share blocks
     * with every live sequence that hit them. */
    int64_t unshared_tokens() const;
    /* Forget every entry, in VRAM or off it, and give back whatever the tiers held for them; every
     * snapshot not handed out or reserved this step goes too (STALESNAP). */
    void    clear();
    /* Diagnostic: the LRU order, oldest first. */
    std::vector<BlockHash> lru_order() const;
    /* tp8 loop P97 (diagnostic, the KV check's block classes): `mark(id)` for every block of `group` an on-device entry (on the
     * LRU) or a UNR3 overlay holds; an off-device entry's ids name reassigned blocks and are skipped */
    template <class F> void for_each_device_block(int32_t group, F&& mark) const {
        for (const auto& kv : map_) {
            if (!kv.second.in_lru) continue;
            for (size_t k = 0; k < entry_groups_.size() && k < kv.second.blocks.size(); ++k)
                if (entry_groups_[k] == group) mark(kv.second.blocks[k]);
        }
        const size_t W = entry_groups_.size();
        for (const auto& ov : overlays_)
            for (size_t i = 0; W > 0 && i < ov.second.blocks.size(); ++i)
                if (entry_groups_[i % W] == group) mark(ov.second.blocks[i]);
    }
    /* Diagnostic: clean entries drop_clean() is waiting to recheck, each listed once. */
    size_t drop_waiting() const { return drop_wait_.size(); }

    /* ---------------- idle session tiers (core/mem/kvtier.h) ---------------- */
    /* Installed after configure() when the tiers are on. Null means a plain VRAM-only cache;
     * every use is guarded. */
    void set_tiers(IdleTiers* t) { tiers_ = t; }

    /* The off-device entries this prompt's chain would hit if restored, in order, from where
     * lookup stopped. The caller promotes them and looks up again; empty means the prefix ended
     * on a miss or token mismatch. Separate from lookup because lookup is const and has no
     * device; a promotion allocates blocks and runs a scatter between steps.
     *
     * `fit` is how many entries the pool can take. A longer chain is cut, and `*cut` set: with
     * recurrent state at the deepest snapshot the shorter prefix reaches, since the hit resumes
     * there and blocks past it would come back for nothing; without, at `fit`. */
    std::vector<BlockHash> restorable_from(const std::vector<int32_t>& tokens,
                                           const std::vector<MMContentKey>& mm,
                                           int64_t fit = INT64_MAX, bool* cut = nullptr) const;
    /* Entries a restore can place now: free blocks against the carve over the blocks an entry
     * takes in the group, the least over the cached groups. Lent blocks count, since
     * KVManager::reserve_blocks recalls the loan for them. */
    int64_t restore_room() const;
    /* Room for a restore of this prompt's chain: trim(), sparing the chain itself (its blocks
     * would only have to come back too) and every chain a waiting request holds (hold()), whose
     * next attempt would restore it again. Only entries whose host copy has landed leave VRAM,
     * so nothing is lost; with no host tier it takes nothing. In entries, as trim(). */
    int64_t trim_for(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm,
                     int64_t n_entries);

    /* The tiers lost the bytes. Erases the entry without releasing blocks: an off-device entry
     * owns none, and its recorded ids now belong to other sequences. Installed as
     * IdleTiers::set_drop_sink. */
    void drop_offdevice(const BlockHash& key);

    /* A restore finished and the entry's blocks now live at these ids, one per entry_groups()
     * slot. The restore's raw reservations (KVManager::reserve_block) become cache-held
     * references. */
    int rebind(const BlockHash& key, const std::vector<int32_t>& blocks);


    /* ---------------- the linear half of an idle session ----------------
     *
     * On a hybrid model a session also needs its recurrent state back, held in a checkpoint slot:
     * the engine's snapshot store in pinned host memory, KVManager::checkpoint_bytes() per rank,
     * --checkpoint-slots in total for the server. Without a reachable snapshot a session reuses
     * nothing: the scheduler clamps reuse to the last reachable checkpoint because RadBatch has
     * one query length for all KV groups (Scheduler::admit_one). A snapshot is restored straight
     * from its slot wherever the blocks are. There is no tier below the store; a retired snapshot
     * is gone and the session replays from an older one. */

    /* Keep a waiting request's chain on the card. An admission that restored a chain and was then
     * refused gives its hit back with clean entries; without a hold, drop_clean would drop them
     * and every retry would restore the chain again. drop_clean skips held entries until
     * release(); trim and evict_lru still take them. Idempotent per request. */
    void hold(uint64_t req, const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm);
    void release(uint64_t req);
    /* Start of a step's admissions. Snapshots the previous step's lookups handed out have been
     * read by its forward by now, and the ones it reserved have been saved into (the engine
     * issues the save before the next step is planned); until this call they keep their slots
     * against retention, reserve_checkpoint's eviction and expiry. */
    void begin_step();
    /* tp8 loop D102 (the Qwen line's F72 fix + lever UNR3, qfn-on-ds 847d5317 / 8f0a3711, ported; RADIANCE_PREFIX_UNREST at
     * construction, tests: set_unrest_mode; unset / 0 = today word for word). insert() finds the entries below this request's own
     * snapshots whose cached copy is ANOTHER publisher's (pinned under that publisher's snapshot, or one republish cannot move:
     * a live reader, a copy out, off the card): this request's snapshots deeper on the chain were computed from ITS copy, and a
     * hit resuming one of them would attend the other bytes (they round otherwise where the step shapes differ). Mode 1 = F72's
     * rule: those snapshots are retired (stat unrested). Mode 3 = UNR3: nothing is retired; the request's own blocks of every
     * such entry stay as an OVERLAY held by those snapshots (a KV reference each, released with the last snapshot: retire_ckpt);
     * a lookup that resumes one of them hands the overlay's blocks for those entries (so the hit attends the bytes its state was
     * computed from; on a two-node pipeline the follower reads its own layers' bytes at the same ids); a reservation at a
     * snapshot another request computed is refused; the overlays together hold at most RADIANCE_PREFIX_UNREST3_PCT % (default
     * 10) of the cached pool's entries -- past it the least recently used overlay's snapshots are retired, else mode 1's rule.
     * The Qwen line's mode 2 (UNR2's byte compare) is not ported: 2 is taken as 1. */
    void set_unrest_mode(int mode) { unrest_ = mode == 3 ? 3 : mode > 0 ? 1 : 0; }
    int  unrest_mode() const { return unrest_; }
    /* tp8 loop D103: a mode ran here at some point (it is on now, or its counts / overlays are left from an earlier mode) -- the
     * F72 line stays once it was printed; never set = false (today's output) */
    bool unrest_seen() const { return unrest_ != 0 || stats_.unrested > 0 || stats_.unr3_overlays > 0 || !overlays_.empty(); }
    void set_unr3_pct(int pct) { unr3_pct_ = pct < 0 ? 0 : pct > 100 ? 100 : pct; }
    /* tp8 loop P67 (lever RBG, fn4 pp_bg_restore): keep the snapshot in `slot` -- one a lookup handed out to an admission whose
     * first chunk another lane's step carries (a two-node BG lane) -- against retention, eviction, expiry, clear and
     * release_session as a hand-out is kept, but past begin_step: until unpin_snapshot (the piece's commit). Counted: a slot pinned
     * twice needs two unpins. A slot no valid snapshot holds pins nothing (false). */
    bool pin_snapshot(int32_t slot);
    void unpin_snapshot(int32_t slot);
    int64_t pinned_n() const { return (int64_t)pinned_.size(); }

    /* ---------------- expiry ----------------
     *
     * Remove everything no request has used for `ttl_ns`: VRAM entries, host-only entries and
     * snapshots, each returned to its pool. An entry is used by a hit or a publish; a snapshot by
     * a use of its prefix entry or a lookup handing it out. Nothing is demoted first.
     *
     * A hit or publish stamps every block of the chain with one clock, so a prefix is never older
     * than what follows it: conversations expire from the tip inwards and a shared system prompt
     * outlives its readers. Returns how many entries went. */
    int64_t expire(uint64_t now_ns, uint64_t ttl_ns);

    /* ---------------- release on request ----------------
     *
     * Forget one stored conversation now instead of at the TTL: a client that deleted it, or
     * replaced everything past a prefix (a compaction) and knows the rest is dead. `label` names
     * every row carrying it, `id` (nonzero) one row by its engine id (IdleTiers::SessionInfo).
     * The chain goes from the tip inwards like expire(): VRAM blocks to the pool, the host copy
     * with them, the session's snapshots on the released blocks to the store. `keep_tokens`
     * leaves the chain's first blocks standing (rounded up to whole blocks), so the prefix the
     * client kept still hits. A block another stored session's chain shares stays, as does one a
     * live sequence holds or a waiting request has restored; snapshots handed out or reserved
     * this step stay too. RAD_E_NOTFOUND when nothing matches, RAD_E_UNSUPPORTED without the
     * session table (no tiers attached). */
    int release_session(const std::string& label, uint64_t id, int64_t keep_tokens,
                        SessionRelease* out);
    /* ---------------- linear checkpoints ---------------- */
    /* The next position strictly after `pos` at which the scheduler must split a chunk so that a
     * checkpoint lands on a boundary (spec §7.1, §7.3). */
    int64_t next_checkpoint_after(int64_t pos) const;
    bool    is_checkpoint(int64_t pos) const { return interval_ > 0 && pos > 0 && pos % interval_ == 0; }

    /* Reserve a snapshot slot for `session` at `pos`. When the store is full, applies the
     * retention policy, then evicts the least recently used snapshot (a use is its reservation or
     * a lookup resuming from it), a tip like any other. A snapshot handed out this step is never
     * released, by retention or eviction: its admission restores from the slot ahead of the step.
     * Nor is one this call reserved and commit_checkpoint has not yet committed: the engine saves
     * into the slot after the step, and a later reservation in the same step must not run
     * retention over a save target (a second request reserving a snapshot a first session holds
     * below its tip). RAD_E_FULL when nothing can be given up. */
    int  reserve_checkpoint(uint64_t session, int64_t pos, const BlockHash& prefix,
                            int32_t* slot_out);
    /* The state for `prefix` is now in its slot; lookup() offers it only after this (Ckpt::valid). */
    void commit_checkpoint(const BlockHash& prefix);
    /* Every checkpoint of a session, ascending. */
    std::vector<int64_t> checkpoints(uint64_t session) const;
    /* Apply the retention policy to one session now, keeping also what a lookup resumed from
     * since the session's tip was written. Returns how many snapshots were released. A session
     * left with none is erased from the index. */
    int64_t retain(uint64_t session);

    /* Sessions in the checkpoint index. Invariant: since a session is a request id, this tracks
     * sessions holding a live snapshot, not every request served. */
    int64_t sessions_tracked() const { return (int64_t)ck_by_session_.size(); }

    struct Stats {
        int64_t lookups = 0, block_hits = 0, block_misses = 0;
        int64_t ckpt_hits = 0, ckpt_misses = 0;
        int64_t evictions = 0, ckpt_evictions = 0;
        /* ckpt_evictions by reason: released by the retention policy, or taken as the least
         * recently used of a store retention left full. `ckpt_refused` counts reservations that
         * found every slot handed out this step and went without a snapshot. */
        int64_t ckpt_retired = 0, ckpt_lru = 0, ckpt_refused = 0;
        /* Entries whose VRAM copy was given up with the host copy kept; not evictions, since
         * nothing was lost. */
        int64_t drops = 0;
        /* Entries and snapshots removed by --prefix-cache-ttl, from any tier. */
        int64_t expired = 0, ckpt_expired = 0;
        /* Entries and snapshots a client released (release_session). */
        int64_t released = 0, ckpt_released = 0;
        /* Entries whose bytes a later publisher's took over (republish): no snapshot rested on
         * the first copy, and the publisher's snapshots rest on its own. */
        int64_t republished = 0;
        /* tp8 loop D102 mode 1 (F72's rule): a publisher's own snapshots retired because an entry below them keeps another
         * publisher's bytes. Mode 3 (UNR3): overlays made, entries put into them, entries the live overlays hold now (fresh:
         * with a block only the overlay and its publisher held at the insert), snapshot attachments, lookups that resumed
         * over an overlay and the entries they took from it, reservations refused at another request's snapshot, snapshots
         * retired by the cap, inserts the cap sent to mode 1's rule. */
        int64_t unrested = 0;
        int64_t unr3_overlays = 0, unr3_entries = 0, unr3_live = 0, unr3_fresh = 0, unr3_attached = 0;
        int64_t unr3_resumed = 0, unr3_substituted = 0, unr3_refused = 0, unr3_capped = 0, unr3_fallback = 0;
    };
    const Stats& stats() const { return stats_; }

private:
    struct Entry {
        /* blocks_per_entry(i) per cached group, in groups_ order: entry_groups_[k] owns blocks[k] */
        std::vector<int32_t> blocks;
        std::vector<int32_t> tokens;    /* the entry's token ids, compared on hit */
        /* On the LRU exactly while the cache holds the blocks; `lru` is valid only then. An
         * off-device entry owns no block, so eviction must not reach it. */
        bool in_lru = false;
        bool drop_wait = false;         /* in drop_wait_: clean, but a sequence still reads it */
        /* A committed snapshot rests on these bytes: a request that published or adopted them
         * had a checkpoint deeper in a chain through this entry when it published (insert). Such
         * bytes stay. Bytes no snapshot rests on (a short prompt's one chunk, a prompt's last
         * chunk, a reply's decode steps) give way to a later publisher whose own snapshots rest
         * on its copy (republish). Never cleared: a retired snapshot only keeps the bytes. */
        bool pinned = false;
        /* Blocks ever published right after this one, saturating: the ways prompts went on from
         * this head (CacheHit::branch_at). An evicted child still counts. */
        uint8_t n_children = 0;
        /* Last hit or publish, monotonic clock. Every path that moves an entry to the LRU's back
         * stamps it, so the list is in this order and expiry stops at the first entry it keeps. */
        uint64_t used_ns = 0;
        /* tp8 loop D98: egn_clock_ when these bytes were indexed (a new entry, a republish); a restore keeps it; 0 with the bits off */
        uint64_t born = 0;
        /* tp8 loop P96 (lever FWT): lru_clock_ when the entry last went to the LRU's back (a listing, a touch, a walk's splice);
         * every path that moves an entry moves it there, so the list is in this order (lru_back) */
        uint64_t lru_seq = 0;
        std::list<BlockHash>::iterator lru;
    };
    struct Ckpt {
        uint64_t  session = 0;
        /* tp8 loop D98: the request whose step computed this state (the reserving one; take_over re-indexes `session` for retention,
         * this stays); egn_clock_ at its owner's publish (every entry under it indexed by then; 0 = not sealed, not checked); the
         * request a re-reservation by another session hands it to at its commit (0 = none) */
        uint64_t  owner = 0, sealed = 0, next_owner = 0;
        /* tp8 loop D102 UNR3: the overlay (overlays_ key) this snapshot rests on beside the cache's entries; 0 if none */
        uint64_t  overlay = 0;
        int64_t   pos = 0;
        BlockHash prefix;
        int32_t   slot = -1;
        /* `clock_` values: the last use (reservation or hand-out, the eviction order), the
         * reservation, and the last hand-out (0 if none). */
        uint64_t  used = 0, made = 0, resumed = 0;
        uint64_t  used_ns = 0;          /* reserved, or handed out by a lookup */
        /* The state has been written into the slot. Reservation happens when the chunk is
         * planned and the copy after the step that computes it; in between the slot still holds
         * the previous tenant's state and must not be handed out. */
        bool      valid = false;
    };

    std::vector<BlockHash> chain_all(const std::vector<int32_t>& tokens,
                                     const std::vector<MMContentKey>& mm,
                                     int64_t n_blocks) const;
    void touch(const BlockHash& h, uint64_t now_ns) const;
    /* trim(), leaving the entries in `spare` (when given) where they are. */
    int64_t trim_sparing(int64_t n_entries,
                         const std::unordered_set<BlockHash, BlockHashHash>* spare);
    /* A live sequence also holds one of this entry's blocks, so releasing it frees nothing. */
    bool shared_with_live(const Entry& e) const;
    /* Whether `e` holds the block_size_ token ids at `src`, so a hash collision is a miss. */
    bool same_tokens(const Entry& e, const int32_t* src) const;
    /* Whether `e`'s blocks are entry `b` of a sequence's tables `bt` (one per cached group): the
     * sequence adopted them, or published them. Only meaningful for an entry in VRAM; an
     * off-device entry's recorded ids belong to whoever the pool gave them to since. */
    bool holds_own(const Entry& e, const std::vector<std::vector<int32_t>>& bt, int64_t b) const;
    /* insert(): the publisher recomputed entry `b` (key `h`) in its own blocks and has a snapshot
     * resting on it, while the cache holds another copy no snapshot rests on. The publisher's
     * bytes take its place, so a hit restores what the publisher's snapshot was computed from.
     * False, with nothing changed, where the entry cannot move now: a live sequence reads the
     * old copy, a transfer is out, or the publisher already holds the cache's blocks. */
    bool republish(const BlockHash& h, Entry& e, const std::vector<std::vector<int32_t>>& bt,
                   int64_t b, uint64_t now_ns);
    /* Gives the entry's blocks in every group back to the KV manager. */
    void release_blocks(const Entry& e);
    /* Takes the cache's reference on the blocks of entry `b` of a sequence's tables `bt` (one per
     * cached group) into `out`, entry_groups_ order; on a refusal releases exactly what it took
     * and returns false. */
    bool retain_entry(const std::vector<std::vector<int32_t>>& bt, int64_t b,
                      std::vector<int32_t>* out);
    /* Retire one snapshot: free its slot and tell the tiers. The session index is left to the
     * caller. */
    void retire_ckpt(std::unordered_map<BlockHash, Ckpt, BlockHashHash>::iterator it);
    /* Move every snapshot on the chain `hs` at or below `upto` tokens under `session`. A
     * conversation's snapshots belong to its latest turn: sessions are request ids, so otherwise
     * each earlier turn's deepest snapshot would stay a protected tip, and a running turn would be
     * a second session beside its conversation, two ladders where retention should keep one.
     * The admission's lookup and the publish both call it. */
    void take_over(uint64_t session, const std::vector<BlockHash>& hs, int64_t upto) const;
    /* Take one key out of a session's index entry, and the entry when it empties. */
    void unindex_ckpt(uint64_t session, const BlockHash& key);
    /* For the debug lines: whether `c` is its session's deepest snapshot, and seconds since a
     * monotonic stamp. */
    bool is_tip(const Ckpt& c) const;
    /* The deepest valid snapshot on the chain `hs` at or below `limit` tokens; end() if none.
     * Checkpoints sit on any block boundary (the interval or a prompt's tail), so this walks the
     * snapshots, a few hundred, rather than the chain's blocks. */
    std::unordered_map<BlockHash, Ckpt, BlockHashHash>::iterator
    deepest_ckpt(const std::vector<BlockHash>& hs, int64_t limit) const;
    static double idle_s(uint64_t used_ns);
    /* tp8 loop D93 (lever FWS): the state above set_walk_skip() describes. fws_note(h) at every path that lists an entry or
     * gives a listed entry other blocks; fws_try answers a trim / evict_lru call from it (true: *out = entries freed) or
     * leaves it to the walk; fws_record after a walk that visited every entry. entry_used = the entry's used_ns as the
     * walks would have stamped it. */
    bool     fws_ = false, fws_valid_ = false;
    bool     fwt_ = false;   /* tp8 loop P96 (set_walk_skip_mode 2) */
    mutable uint64_t lru_clock_ = 0;   /* tp8 loop P96: Entry::lru_seq's clock (touch() is const) */
    void lru_back(Entry& e) const { e.lru_seq = ++lru_clock_; }
    uint64_t fws_drops_ = 0, walked_ns_ = 0;
    std::vector<BlockHash> fws_fresh_;
    WalkCounts fws_n_;
    static constexpr size_t kFwsFreshMax = 65536;
    void fws_note(const BlockHash& h) {
        if (!fws_valid_) return;
        if (fws_fresh_.size() >= kFwsFreshMax) { fws_valid_ = false; fws_fresh_.clear(); return; }
        fws_fresh_.push_back(h);
    }
    bool fws_on() const;
    bool fws_try(int64_t n, int64_t* out, bool trim_walk);
    void fws_record(uint64_t now_ns);
    uint64_t entry_used(const Entry& e) const {
        return fws_ && e.in_lru && walked_ns_ > e.used_ns ? walked_ns_ : e.used_ns;
    }
    /* tp8 loop D98 (set_exact): the bits, the clock born / sealed read (its own: clock_'s snapshot order is untouched), the last
     * value stamped where an indexed entry's bytes could change (an erase, a republish: before it no sealed snapshot can be
     * stale), the lookup's scratch (running maxima of born over the matched entries) and the counts */
    int      exact_ = 0;
    uint64_t egn_clock_ = 0, egn_rebirth_ = 0;
    mutable std::vector<uint64_t> egn_pm_;
    mutable EgnCounts egn_n_;
    void egn_reborn() { if (exact_) { egn_rebirth_ = ++egn_clock_; ++egn_n_.rebirths; } }
    /* whether snapshot `c` may be handed out over a chain whose first entries' running born maxima are `pm` */
    bool egn_ok(const Ckpt& c, const std::vector<uint64_t>& pm) const {
        if (c.sealed == 0 || c.sealed > egn_rebirth_) return true;
        const int64_t n = c.pos / block_size_;
        if (n <= 0) return true;
        if (n > (int64_t)pm.size()) return false;
        return pm[(size_t)n - 1] <= c.sealed;
    }
    /* the same over the chain `hs` from the index (walks the entries under `c`, stops at the first born after its seal) */
    bool egn_ok_walk(const Ckpt& c, const std::vector<BlockHash>& hs) const;
    /* deepest_ckpt with the snapshots egn_ok refuses passed over */
    std::unordered_map<BlockHash, Ckpt, BlockHashHash>::iterator
    deepest_ok(const std::vector<BlockHash>& hs, int64_t limit, const std::vector<uint64_t>& pm) const;

    KVManager*  kv_ = nullptr;
    IdleTiers*  tiers_ = nullptr;
    bool        enabled_ = false;
    int64_t     block_size_ = 0;
    int64_t     interval_ = 0;
    std::vector<int32_t> groups_;         /* paged groups this cache indexes */
    bool demotable_ = false;              /* the host tier can hold every group in an entry */
    std::vector<int32_t> per_;            /* blocks of groups_[i] an entry holds */
    std::vector<int32_t> entry_groups_;   /* the group of each of an entry's blocks */
    bool        has_linear_ = false;

    mutable std::unordered_map<BlockHash, Entry, BlockHashHash> map_;
    mutable std::list<BlockHash> lru_;    /* front = oldest; resident entries only */
    /* tp8 loop P61: insert_inc's per-session state, and the count of the paths that may drop an entry a live sequence holds */
    std::unordered_map<uint64_t, IncPub> inc_;
    uint64_t gen_ = 1;
    int64_t  inc_n_ = 0, inc_whole_n_ = 0;
    int64_t  inc_why_[kIncWhyN] = {};   /* tp8 loop D110 */
    int64_t  pce_lcm_ = 0;              /* tp8 loop D110 (lever PCE) */
    int64_t  inc_bound_clears_ = 0;     /* tp8 loop D110 */
    int insert_impl(uint64_t session, const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm,
                    const std::vector<std::vector<int32_t>>& blocks, int64_t n_tokens, const std::string& label, IncPub* st);
    /* Clean entries a sequence was still reading at drop_clean's last pass, and the pool's
     * sequence-free count then. They are rechecked only once that count moves. */
    std::vector<BlockHash> drop_wait_;
    std::vector<BlockHash> drop_scratch_;
    uint64_t    frees_seen_ = 0;
    /* hold(): keys per waiting request, and holders per key. A release also triggers a recheck
     * of drop_wait_. */
    std::unordered_map<uint64_t, std::vector<BlockHash>> holds_;
    std::unordered_map<BlockHash, int32_t, BlockHashHash> held_;
    bool        released_ = false;
    mutable std::unordered_map<BlockHash, Ckpt, BlockHashHash> ck_by_prefix_;
    mutable std::unordered_map<uint64_t, std::vector<BlockHash>> ck_by_session_;
    /* Snapshots lookup handed out since begin_step; kept in their slots until the next one. */
    mutable std::vector<BlockHash> handed_;
    /* tp8 loop P67: snapshots pin_snapshot kept past begin_step, with the slot they were pinned by (one entry a pin) */
    std::vector<std::pair<int32_t, BlockHash>> pinned_;
    bool handed(const BlockHash& h) const {
        for (const auto& p : pinned_)
            if (p.second == h) return true;
        return std::find(handed_.begin(), handed_.end(), h) != handed_.end();
    }
    /* Snapshots reserve_checkpoint reserved and commit_checkpoint has not committed: the step's
     * save targets, kept in their slots until the commit, or until the next step begins when the
     * save was skipped (its request gone). */
    mutable std::vector<BlockHash> reserved_;
    bool reserved(const BlockHash& h) const {
        return std::find(reserved_.begin(), reserved_.end(), h) != reserved_.end();
    }
    /* tp8 loop D102 (set_unrest_mode): 0 off, 1 F72's rule, 3 UNR3 */
    int unrest_ = [] { const char* e = std::getenv("RADIANCE_PREFIX_UNREST");
                       return !(e && *e && *e != '0') ? 0 : (e[0] == '3' && e[1] == 0) ? 3 : 1; }();
    /* mode 1: snapshots insert() found unrested while handed out or reserved this step: invalid from then on, retired at
     * their commit or at the next begin_step */
    std::vector<BlockHash> unrested_;
    bool unrested(const BlockHash& h) const {
        return std::find(unrested_.begin(), unrested_.end(), h) != unrested_.end();
    }
    /* mode 1: retire the snapshots `owner` computed on chain `hs` deeper than entry `kept_b`, whichever session indexes
     * them now; returns how many */
    int64_t retire_unrested(uint64_t owner, const std::vector<BlockHash>& hs, int64_t kept_b);
    /* mode 3: a publisher's own copies of entries the cache keeps another copy of. `at` = chain entry indexes, ascending;
     * `blocks` = at.size() x entry_groups_.size() ids, entry-major in entry_groups_ order, each with one KV reference of
     * the overlay's; `held_by` = the snapshots attached; `fresh` = entries with a block only the overlay and its publisher
     * held at the insert (the memory it adds, the cap's unit). */
    struct Overlay {
        std::vector<int64_t> at;
        std::vector<int32_t> blocks;
        std::vector<BlockHash> held_by;
        uint64_t owner = 0;
        int64_t  fresh = 0;
    };
    std::unordered_map<uint64_t, Overlay> overlays_;
    uint64_t next_overlay_ = 0;
    int unr3_pct_ = [] { const char* e = std::getenv("RADIANCE_PREFIX_UNREST3_PCT");
                         const int v = e && *e ? std::atoi(e) : 10; return v < 0 ? 0 : v > 100 ? 100 : v; }();
    /* attach / detach one snapshot (the last detach releases the blocks); the cap's room in entries; retire the least
     * recently used overlays' snapshots until `need` fresh entries fit (false if they cannot) */
    void unr3_attach(Ckpt& c, const BlockHash& key, uint64_t id);
    void unr3_detach(Ckpt& c, const BlockHash& key);
    int64_t unr3_cap() const;
    bool unr3_make_room(int64_t need, uint64_t keep_owner);
    mutable uint64_t clock_ = 0;
    std::unique_ptr<CheckpointPolicy> policy_;
    int         retain_order_ = [] { const char* e = std::getenv("RADIANCE_PC_RETAIN");
                                     const int v = e && *e ? std::atoi(e) : 0; return v < 0 || v > 2 ? 0 : v; }();
    int64_t drafter_floor_ = 0;
    /* tp8 loop P82 (lever PCK): the run-time retention choices (index 1..3), and the one in force (0: policy_) */
    std::unique_ptr<CheckpointPolicy> over_[4];
    int pol_over_ = 0;
    /* tp8 loop P82 (RADIANCE_PC_MISS=1): ghosts and the accounting (mutable: lookup() is const) */
    bool pmr_on_ = false;
    int  ev_site_ = 0;
    std::vector<uint64_t> ghost_;
    struct CkGhost { int64_t pos = 0; int reason = 0; };
    mutable std::unordered_map<BlockHash, CkGhost, BlockHashHash> ck_ghost_;
    mutable std::vector<BlockHash> ck_ghost_ring_;
    mutable size_t ck_ghost_at_ = 0;
    mutable std::vector<uint64_t> pmr_seen_;
    mutable size_t pmr_seen_at_ = 0;
    mutable Pmr pmr_;
    void ghost_note(const BlockHash& h, int site);
    int  ghost_site(const BlockHash& h) const;
    void ck_ghost_note(const BlockHash& h, int64_t pos, int reason) const;
    void pmr_account(const std::vector<BlockHash>& hs, int64_t n_full, int64_t m0, const CacheHit& hit, uint64_t session,
                     int64_t n_tok) const;
    mutable Stats stats_;
    std::string report_;
};

}  /* namespace rad */
