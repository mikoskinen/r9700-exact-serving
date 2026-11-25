/* prefix.cpp -- see prefix.h. */
#include "mem/prefix.h"

#include "mem/kvtier.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_set>

namespace rad {

/* ------------------------------------------------------------------ hashing */
/* A 128-bit chained mix, not a cryptographic hash: every entry stores its block's token ids and
 * compares them on a hit, so a collision is a miss, and the hash only needs to keep buckets short.
 *
 * splitmix64's finaliser is a 64-bit bijection, so folding one token cannot lose the bits of the
 * previous one (the weakness of a plain multiply-xor chain). */
static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

std::string BlockHash::str() const { return fmt("%016llx%016llx", (unsigned long long)hi,
                                                (unsigned long long)lo); }

BlockHash chain_block_hash(const BlockHash& parent, const int32_t* toks, int32_t n,
                           const MMContentKey* mm, int32_t n_mm, int64_t block_begin) {
    /* The parent seeds both lanes, so identical tokens under a different prefix hash differently. */
    BlockHash h;
    h.hi = mix64(parent.hi ^ 0x243f6a8885a308d3ull);
    h.lo = mix64(parent.lo ^ 0x13198a2e03707344ull);
    h.hi = mix64(h.hi ^ (uint64_t)block_begin);

    for (int32_t i = 0; i < n; ++i) {
        uint64_t t = (uint64_t)(uint32_t)toks[i];
        h.lo = mix64(h.lo ^ t);
        h.hi = mix64(h.hi + h.lo + t);
    }

    /* Fold in overlapping multimodal spans by content hash plus offsets, so different images
     * behind identical placeholder ids never alias (spec §11). */
    const int64_t lo_pos = block_begin, hi_pos = block_begin + n;
    for (int32_t i = 0; i < n_mm; ++i) {
        const MMContentKey& m = mm[i];
        if (m.tok_end <= lo_pos || m.tok_begin >= hi_pos) continue;
        h.lo = mix64(h.lo ^ m.hash);
        h.hi = mix64(h.hi ^ mix64(m.hash + (uint64_t)(m.tok_begin - lo_pos) * 1000003ull
                                  + (uint64_t)(m.tok_end - lo_pos)));
    }
    /* Never let a block hash to zero: a zeroed BlockHash is the chain root and must be unique. */
    if (!h.valid()) h.lo = 1;
    return h;
}

/* ------------------------------------------------------------------ retention policies */

void GeometricBackoff::select(const std::vector<int64_t>& pos, std::vector<int64_t>* keep) const {
    keep->clear();
    if (pos.empty()) return;
    const int64_t tip = pos.back();
    std::vector<char> mark(pos.size(), 0);
    mark.back() = 1;                          /* the tip is always kept */
    for (int64_t s = interval_;; s *= 2) {
        const int64_t b = tip / s;
        for (int64_t j = b > 0 ? b - 1 : 0; j <= b; ++j) {
            const auto it = std::lower_bound(pos.begin(), pos.end(), j * s);
            if (it != pos.end() && *it < (j + 1) * s) mark[(size_t)(it - pos.begin())] = 1;
        }
        /* At this scale every position is in bucket 0, and so at every larger one. */
        if (b == 0 || s > INT64_MAX / 4) break;
    }
    for (size_t i = 0; i < pos.size(); ++i) if (mark[i]) keep->push_back(pos[i]);
}

void KeepTipOnly::select(const std::vector<int64_t>& pos, std::vector<int64_t>* keep) const {
    keep->clear();
    if (pos.empty()) return;
    const int64_t tip = pos.back();
    if (floor_ > 0) {
        const auto it = std::upper_bound(pos.begin(), pos.end(), tip - floor_);
        if (it != pos.begin()) keep->push_back(*(it - 1));
    }
    keep->push_back(tip);
}

void KeepAll::select(const std::vector<int64_t>& pos, std::vector<int64_t>* keep) const {
    *keep = pos;
}

/* A session's tip is usually a prompt's tail between two interval checkpoints, so each step also
 * counts the ladder with a tail half an interval on as its tip. */
int64_t CheckpointPolicy::held(int64_t ctx, int64_t interval) const {
    if (interval <= 0 || ctx < interval) return 1;
    std::vector<int64_t> kept, keep;
    size_t most = 0;
    for (int64_t p = interval; p <= ctx; p += interval) {
        kept.push_back(p);
        select(kept, &keep);
        std::sort(keep.begin(), keep.end());
        kept.swap(keep);
        most = std::max(most, kept.size());
        if (p + interval / 2 <= ctx) {
            std::vector<int64_t> tipped = kept;
            tipped.push_back(p + interval / 2);
            select(tipped, &keep);
            most = std::max(most, keep.size());
        }
    }
    return (int64_t)most;
}

int64_t KeepAll::held(int64_t ctx, int64_t interval) const {
    return interval > 0 && ctx >= interval ? ctx / interval : 1;
}

std::unique_ptr<CheckpointPolicy> make_checkpoint_policy(const std::string& name,
                                                         int64_t interval) {
    if (name == "tip-only") return std::make_unique<KeepTipOnly>();
    if (name == "keep-all") return std::make_unique<KeepAll>();
    return std::make_unique<GeometricBackoff>(interval);
}

CheckpointSlots checkpoint_slots_auto(const CheckpointPolicy& policy, int64_t max_seqs,
                                      int64_t ctx, int64_t interval, int64_t slot_bytes,
                                      int64_t share_bytes, int64_t room_bytes) {
    CheckpointSlots c;
    c.per_seq = policy.held(ctx, interval) + 1;
    c.want = checkpoint_slots_want(policy, max_seqs, ctx, interval);
    if (slot_bytes <= 0) return c;
    const int64_t share = std::max<int64_t>(share_bytes, 0) / slot_bytes;
    const int64_t room = std::max<int64_t>(room_bytes, 0) / slot_bytes;
    c.slots = std::min(c.want, std::max(share, std::min(c.want, kCheckpointSlotsFloor)));
    if (c.slots < c.want) c.bound = CheckpointSlots::Bound::Share;
    if (room < c.slots) {
        c.slots = room;
        c.bound = CheckpointSlots::Bound::Room;
    }
    return c;
}

int64_t checkpoint_slots_want(const CheckpointPolicy& policy, int64_t max_seqs, int64_t ctx,
                              int64_t interval) {
    const int64_t per = policy.held(ctx, interval) + 1;
    const int64_t seqs = std::max<int64_t>(max_seqs, 1);
    return seqs > INT64_MAX / per ? INT64_MAX : seqs * per;
}

int64_t host_reserve_for_floor(int64_t need_bytes, int64_t room_bytes, int64_t margin_bytes) {
    if (need_bytes <= 0 || margin_bytes <= 0 || room_bytes >= need_bytes) return margin_bytes;
    /* Whole MiB, the unit --host-headroom-mib takes, and the shortfall rounding up: the reserve
     * gives back at least what the floor asked for, so the store is never a byte short of it. */
    const int64_t mib = (int64_t)1 << 20;
    const int64_t shortfall = (need_bytes - room_bytes + mib - 1) / mib;
    const int64_t margin = margin_bytes / mib;
    const int64_t keep = margin - shortfall;
    return std::min(margin, std::max(kHostReserveFloor / mib, keep)) * mib;
}

/* ------------------------------------------------------------------ configure */

int PrefixCache::configure(const Config& cfg, KVManager* kv, int64_t checkpoint_interval) {
    kv_ = kv;
    enabled_ = false;
    has_linear_ = false;
    block_size_ = 0;
    interval_ = 0;
    groups_.clear();
    per_.clear();
    entry_groups_.clear();
    map_.clear(); lru_.clear();
    ck_by_prefix_.clear(); ck_by_session_.clear();
    overlays_.clear(); unrested_.clear();   /* tp8 loop D102 */
    ++gen_; inc_.clear();   /* tp8 loop P61 */
    {   /* tp8 loop D93 (lever FWS): RADIANCE_PC_WALK_SKIP=1 -- see set_walk_skip() */
        const char* w = std::getenv("RADIANCE_PC_WALK_SKIP");
        const int wm = w ? std::atoi(w) : 0;   /* tp8 loop P96: 2 = lever FWT (FWS with a live host tier) */
        set_walk_skip_mode(wm == 1 || wm == 2 ? wm : 0);
        walked_ns_ = 0;
        fws_n_ = WalkCounts{};
        if (fws_ && !fwt_)
            RAD_INFO("prefix cache: RADIANCE_PC_WALK_SKIP=1 (tp8 loop D93, lever FWS) -- a trim / evict walk that would find every listed "
                     "entry still shared (no block fell to one holder since the last walk that visited them all) checks only the entries "
                     "listed since; the same entries go in the same order as the walk's");
        if (fwt_)
            RAD_INFO("prefix cache: RADIANCE_PC_WALK_SKIP=2 (tp8 loop P96, lever FWT = D93's FWS kept with a live host tier) -- a trim / "
                     "evict walk that would find every listed entry still shared (no block fell to one holder since the last walk that "
                     "visited them all and left no unshared entry in place for a host copy in flight) checks only the entries listed since "
                     "and evicts them as that walk would (trim: to the host tier, a copy in flight -> a real walk; evict: to the host if "
                     "landed, else erased), in the list's order");
    }
    {   /* tp8 loop D98: RADIANCE_PREFIX_EXACT -- see set_exact() */
        const char* e = std::getenv("RADIANCE_PREFIX_EXACT");
        const int v = e && *e ? std::atoi(e) : 0;
        set_exact(v);
        egn_clock_ = egn_rebirth_ = 0;
        egn_n_ = EgnCounts{};
        if (v & 2)
            RAD_WARN("prefix cache: RADIANCE_PREFIX_EXACT=%d: bit 2 (the Qwen line's KOW, fn4 preempt_keep's rejoin) is not on this line; "
                     "ignored", v);
        if (exact_)
            RAD_INFO("prefix cache: RADIANCE_PREFIX_EXACT=%d (tp8 loop D98)%s%s", v,
                     (exact_ & 1) ? " -- lever EGN: no snapshot is resumed over an entry indexed again since its owner published (erased "
                                    "under it, re-published with other bytes); a whole publish retires such snapshots on its chain" : "",
                     (exact_ & 4) ? " -- OBSERVE: lookups whose snapshot rests on an entry indexed again since its owner published, and "
                                    "publishes whose own snapshots rest on another publisher's kept copy, are counted (the lanes' line "
                                    "'prefix cache exactness (tp8 loop D98 ...)')" : "");
    }
    /* set_policy() may override this afterwards. */
    policy_ = make_checkpoint_policy(cfg.checkpoint_policy, checkpoint_interval);
    policy_->set_floor(drafter_floor_);
    /* tp8 loop P82 (lever PCK, fn4 pc_keep % 4): the three named policies at the same interval, for a run-time choice */
    over_[1] = make_checkpoint_policy("geometric-backoff", checkpoint_interval);
    over_[2] = make_checkpoint_policy("tip-only", checkpoint_interval);
    over_[3] = make_checkpoint_policy("keep-all", checkpoint_interval);
    for (int k = 1; k <= 3; ++k) over_[k]->set_floor(drafter_floor_);
    {   /* tp8 loop P82: RADIANCE_PC_MISS=1 at start (the accounting; anything else, or unset, is off) */
        const char* e = std::getenv("RADIANCE_PC_MISS");
        set_pmr(e && e[0] == '1' && !e[1]);
    }
    report_.clear();

    if (!kv) return RAD_E_INVAL;
    if (!cfg.prefix_cache) {
        report_ = "prefix cache: disabled by --no-prefix-cache\n";
        return RAD_OK;
    }

    /* Every paged group but a windowed one is cached. An entry covers the lcm of their block
     * sizes and holds lcm / B blocks of a group with B-token blocks, so a hit ends on a block of
     * every group, which adopt() needs. The chunk quantum is a multiple of every paged group's
     * block (core/sched/geometry.cpp), so the lcm divides every checkpoint position. */
    for (const auto& p : kv->plans()) {
        if (p.stateful()) has_linear_ = true;
        if (p.paged() && p.kind != RAD_KV_WINDOW && p.block_size > 0)
            block_size_ = block_size_ > 0 ? std::lcm(block_size_, p.block_size) : p.block_size;
    }
    /* With only windowed groups, nothing is indexed and a hit is a window snapshot alone, keyed
     * on the chain at the first group's block. */
    if (block_size_ == 0) {
        for (const auto& p : kv->plans()) if (p.paged()) { block_size_ = p.block_size; break; }
    }
    if (block_size_ <= 0) {
        report_ = "prefix cache: no paged KV group to cache; disabled\n";
        RAD_WARN("%s", report_.c_str());
        return RAD_OK;
    }
    /* tp8 loop D110 (lever PCE, RADIANCE_PREFIX_ENTRY_TOKENS=N at start; unset = the lcm as today): an entry of N tokens, a
     * multiple of the lcm. DeepSeek's lcm is 2 tokens, so a 645k-token conversation is 322k entries and every whole publish,
     * lookup, touch and evict walks them one hash-map entry at a time on the step thread (lq321b: a cold 645k prompt's chunk
     * publishes 18.9 s, a 700k follow-up's first publish 528 ms). A hit with linear state ends on a snapshot, and the scheduler
     * places every snapshot on its chunk quantum (16 on DeepSeek), so N dividing the quantum keeps every snapshot on the entry
     * grid: the same hits (Scheduler::init refuses an N that does not divide its quantum). Entries are N tokens of blocks:
     * evictions and the free reserve move in N-token steps. */
    pce_lcm_ = block_size_;
    if (const char* e = std::getenv("RADIANCE_PREFIX_ENTRY_TOKENS"); e && *e) {
        char* end = nullptr;
        const long long v = std::strtoll(e, &end, 10);
        if (end && !*end && v > block_size_ && v <= 4096 && v % block_size_ == 0) {
            block_size_ = (int64_t)v;
            RAD_INFO("prefix cache: RADIANCE_PREFIX_ENTRY_TOKENS=%lld (tp8 loop D110, lever PCE) -- %lld-token entries instead of the "
                     "groups' lcm %lld: %lldx fewer entries to publish, look up, touch and evict", v, (long long)block_size_,
                     (long long)pce_lcm_, (long long)(block_size_ / pce_lcm_));
        } else if (!(end && !*end && v == block_size_)) {
            RAD_WARN("prefix cache: RADIANCE_PREFIX_ENTRY_TOKENS=%s is not taken (a multiple of the groups' lcm %lld above it, at most "
                     "4096): %lld-token entries as today (tp8 loop D110)", e, (long long)block_size_, (long long)block_size_);
        }
    }
    std::string skipped, split;
    for (const auto& p : kv->plans()) {
        if (!p.paged()) continue;
        /* A window group is not prefix-cached. Its blocks below the window are recycled, adopt()
         * would overfill a table capped at window_blocks, and a hit does not set first_block_pos.
         * A checkpoint slot can carry a trunk's window instead (KVManager::has_window_snapshot);
         * a drafter or a windowed layer without one starts its cache where the hit ended. */
        if (p.kind == RAD_KV_WINDOW) {
            skipped += fmt("  group '%s' is windowed (%lld blocks): not cached%s\n",
                           p.name.c_str(), (long long)p.window_blocks,
                           p.win_snap ? "; a checkpoint slot carries its window" : "");
            continue;
        }
        groups_.push_back(p.index);
        per_.push_back((int32_t)(block_size_ / p.block_size));
        for (int64_t k = 0; k < block_size_ / p.block_size; ++k) entry_groups_.push_back(p.index);
        if (p.block_size != block_size_)
            split += fmt("  group '%s' block %lld: %lld blocks an entry\n", p.name.c_str(),
                         (long long)p.block_size, (long long)(block_size_ / p.block_size));
    }

    /* An entry can be demoted only when the host tier can hold every group in it. A streamed
     * group's rows are its pinned mirror, addressed by the block id the sequence used, so an entry
     * holding one stays in VRAM and is evicted whole (docs/KV-STREAMING.md §4.1). */
    demotable_ = true;
    for (int32_t g : groups_) {
        const KVGroupPlan* p = kv->plan(g);
        if (p && p->streamed()) demotable_ = false;
    }

    interval_ = checkpoint_interval;
    /* A window snapshot is state too: a hit is reusable only at a checkpoint, whose slot carries
     * the window behind it (KVManager::has_window_snapshot). */
    if (kv->has_window_snapshot() && interval_ > 0) has_linear_ = true;
    if (has_linear_) {
        if (interval_ <= 0) {
            RAD_ERR("checkpoint_interval is %lld but the model has linear-attention state, which "
                    "needs a checkpoint for a hit to be usable", (long long)interval_);
            return RAD_E_INVAL;
        }
        if (interval_ % block_size_ != 0) {
            /* A checkpoint is found by the chained hash at its position, which exists only on
             * block boundaries, so an interval off the block grid would never hit. */
            RAD_ERR("the checkpoint interval resolves to %lld (from --checkpoint-interval %lld, "
                    "rounded up to the chunk quantum), which is not a multiple of the cache's "
                    "%lld-token entry, so no checkpoint would ever hit (spec §7.3)",
                    (long long)interval_, (long long)cfg.checkpoint_interval,
                    (long long)block_size_);
            return RAD_E_INVAL;
        }
    }

    enabled_ = true;
    report_ = fmt("prefix cache: %zu paged group(s) in %lld-token entries; checkpoints "
                  "every %lld tokens (%lld slots of %s a rank, pinned host memory), retention "
                  "'%s'\n",
                  groups_.size(), (long long)block_size_,
                  (long long)(has_linear_ ? interval_ : 0),
                  (long long)kv->checkpoint_slots(), humanb(kv->checkpoint_bytes()).c_str(),
                  policy_->name());
    report_ += split;
    report_ += skipped;
    if (has_linear_)
        report_ += "  later publisher's bytes win where no snapshot rests on the first copy: a cached "
                   "entry is replaced by a publisher whose own snapshots rest on its copy, so a hit "
                   "restores what its snapshot was computed from\n";
    if (has_linear_ && unrest_ == 1)   /* tp8 loop D102 */
        report_ += "  RADIANCE_PREFIX_UNREST=1 (tp8 loop D102, the Qwen line's F72 rule): a publisher's own snapshots deeper than an "
                   "entry the cache keeps another publisher's copy of are retired\n";
    if (has_linear_ && unrest_ == 3)
        report_ += fmt("  RADIANCE_PREFIX_UNREST=3 (tp8 loop D102, the Qwen line's lever UNR3): where the cache keeps another "
                       "publisher's copy of an entry a request's own snapshots rest on, the request's own copy stays beside it as an "
                       "overlay of those snapshots and a hit resuming one of them adopts it; overlays capped at %d %% of the cached "
                       "pool's entries\n", unr3_pct_);
    if (!demotable_) {
        /* Stated whether or not a host tier is configured. */
        report_ += "  a streamed group is cached, so no entry can be demoted to the host tier: a "
                   "streamed group's rows are its pinned mirror, addressed by block id\n";
    }
    return RAD_OK;
}

void PrefixCache::set_policy(std::unique_ptr<CheckpointPolicy> p) {
    if (p) policy_ = std::move(p);
    if (policy_) policy_->set_floor(drafter_floor_);
}

void PrefixCache::set_drafter_floor(int64_t tokens) {
    drafter_floor_ = tokens > 0 ? tokens : 0;
    if (policy_) policy_->set_floor(drafter_floor_);
    for (int k = 1; k <= 3; ++k)
        if (over_[k]) over_[k]->set_floor(drafter_floor_);   /* tp8 loop P82 */
}

/* ------------------------------------------------------------------ tp8 loop P82: prefix miss accounting */

const char* PrefixCache::pmr_name(int c) {
    static const char* const n[kPmrN] = { "entries evicted (site not named)", "entries evicted for a preempted request's wait",
                                          "entries evicted by the room gate", "entries evicted for a chunk's blocks",
                                          "entries evicted for an overdue preempted request", "entries evicted for a decode's growth",
                                          "entries evicted for a no-alloc admission", "entries trimmed for the free reserve",
                                          "a snapshot released by retention", "a snapshot evicted from a full store",
                                          "other (a snapshot never taken or not committed)" };
    return c >= 0 && c < kPmrN ? n[c] : "?";
}

void PrefixCache::set_pmr(bool on) {
    pmr_on_ = on;
    if (on) {
        if (ghost_.empty()) ghost_.assign((size_t)1 << 22, 0);
        if (ck_ghost_ring_.empty()) ck_ghost_ring_.assign((size_t)1 << 16, BlockHash{});
        if (pmr_seen_.empty()) pmr_seen_.assign(8192, 0);
    }
}

void PrefixCache::ghost_note(const BlockHash& h, int site) {
    if (!pmr_on_ || ghost_.empty()) return;
    const int code = site >= 1 && site <= 7 ? site : 0;
    /* site 0 (not named) is stored as 8 + 0 so a ghost is never the empty word */
    ghost_[(size_t)(h.lo & (ghost_.size() - 1))] = (h.hi & ~(uint64_t)15) | (uint64_t)(code | 8);
    ++pmr_.ghosts;
}

int PrefixCache::ghost_site(const BlockHash& h) const {
    if (ghost_.empty()) return -1;
    const uint64_t g = ghost_[(size_t)(h.lo & (ghost_.size() - 1))];
    if (!(g & 8) || (g & ~(uint64_t)15) != (h.hi & ~(uint64_t)15)) return -1;
    return (int)(g & 7);
}

void PrefixCache::ck_ghost_note(const BlockHash& h, int64_t pos, int reason) const {
    if (!pmr_on_ || ck_ghost_ring_.empty()) return;
    BlockHash& slot = ck_ghost_ring_[ck_ghost_at_];
    if (slot.valid()) ck_ghost_.erase(slot);
    slot = h;
    ck_ghost_at_ = (ck_ghost_at_ + 1) % ck_ghost_ring_.size();
    ck_ghost_[h] = CkGhost{ pos, reason };
    ++pmr_.ck_ghosts;
}

void PrefixCache::pmr_account(const std::vector<BlockHash>& hs, int64_t n_full, int64_t m0, const CacheHit& hit,
                              uint64_t session, int64_t n_tok) const {
    if (!pmr_on_ || session == 0 || block_size_ <= 0) return;
    for (uint64_t x : pmr_seen_)
        if (x == session) return;   /* once a request: an admission that waits looks up again */
    pmr_seen_[pmr_seen_at_] = session;
    pmr_seen_at_ = (pmr_seen_at_ + 1) % pmr_seen_.size();
    ++pmr_.lookups;
    const int64_t actual = has_linear_ ? hit.n_linear_tokens : hit.n_attn_tokens;
    pmr_.resumed_tok += actual;
    /* the chain on past the live entries, through the ghosts */
    int64_t k = m0;
    int site = -1;
    while (k < n_full && k < (int64_t)hs.size()) {
        auto it = map_.find(hs[(size_t)k]);
        if (it != map_.end() && it->second.in_lru) { ++k; continue; }
        const int g = ghost_site(hs[(size_t)k]);
        if (g < 0) break;
        if (site < 0) site = g;
        ++k;
    }
    const int64_t top = n_tok > 0 ? ((n_tok - 1) / block_size_) * block_size_ : 0;   /* one token stays to compute a logit from */
    int64_t would = std::min(k * block_size_, top);
    int ck_reason = 0;
    if (has_linear_) {
        int64_t best = 0;
        const auto live = deepest_ckpt(hs, would);
        if (live != ck_by_prefix_.end()) best = live->second.pos;
        for (const auto& g : ck_ghost_) {
            const int64_t pos = g.second.pos;
            if (pos <= best || pos > would || pos <= 0 || pos % block_size_ != 0 || pos / block_size_ > (int64_t)hs.size()) continue;
            if (hs[(size_t)(pos / block_size_ - 1)] != g.first) continue;
            best = pos;
            ck_reason = g.second.reason;
        }
        if (live != ck_by_prefix_.end() && best == live->second.pos) ck_reason = 0;
        would = best;
    }
    int64_t lost = would - actual - (int64_t)hit.given_back;
    if (lost <= 0) return;
    int cause = kPmrOther;
    if (site >= 0 && would > m0 * block_size_) cause = site;   /* the evicted entries cut the chain below the resume point */
    else if (ck_reason) cause = ck_reason;
    ++pmr_.lossy;
    pmr_.lost_tok += lost;
    ++pmr_.n[cause];
    pmr_.tok[cause] += lost;
    RAD_INFO("prefix lookup (tp8 loop P82): request %llu's prompt of %lld tokens resumes at %lld (%lld attention tokens matched); "
             "with what was evicted it would resume at %lld: %lld tokens lost to %s",
             (unsigned long long)session, (long long)n_tok, (long long)actual, (long long)hit.n_attn_tokens, (long long)would,
             (long long)lost, pmr_name(cause));
}

std::string PrefixCache::pmr_summary() const {
    std::string by;
    for (int c = 0; c < kPmrN; ++c)
        if (pmr_.n[c] > 0) by += fmt("%s%s %lld / %lld tokens", by.empty() ? "" : ", ", pmr_name(c), (long long)pmr_.n[c],
                                     (long long)pmr_.tok[c]);
    int64_t used = 0;
    for (const auto& c : ck_by_prefix_)
        if (c.second.slot >= 0) ++used;
    return fmt("%lld admissions looked up (%lld tokens resumed), %lld of them short of what was evicted by %lld tokens%s%s; snapshot "
               "store %lld of %lld slots held by %lld session(s), retention '%s', snapshots released by retention %lld, evicted from a "
               "full store %lld, reservations refused %lld; entries evicted %lld (ghosts %lld, snapshot ghosts %lld)",
               (long long)pmr_.lookups, (long long)pmr_.resumed_tok, (long long)pmr_.lossy, (long long)pmr_.lost_tok,
               by.empty() ? "" : ": ", by.c_str(), (long long)used, (long long)(kv_ ? kv_->checkpoint_slots() : 0),
               (long long)ck_by_session_.size(), active_policy().name(), (long long)stats_.ckpt_retired, (long long)stats_.ckpt_lru,
               (long long)stats_.ckpt_refused, (long long)stats_.evictions, (long long)pmr_.ghosts, (long long)pmr_.ck_ghosts);
}

std::string PrefixCache::report() const { return report_; }

/* ------------------------------------------------------------------ full attention */

std::vector<BlockHash> PrefixCache::chain_all(const std::vector<int32_t>& tokens,
                                              const std::vector<MMContentKey>& mm,
                                              int64_t n_blocks) const {
    std::vector<BlockHash> hs;
    hs.reserve((size_t)n_blocks);
    BlockHash parent;
    for (int64_t b = 0; b < n_blocks; ++b) {
        parent = chain_block_hash(parent, tokens.data() + b * block_size_, (int32_t)block_size_,
                                  mm.data(), (int32_t)mm.size(), b * block_size_);
        hs.push_back(parent);
    }
    return hs;
}

/* A snapshot is on the chain when its key equals the chain hash at its position. */
std::unordered_map<BlockHash, PrefixCache::Ckpt, BlockHashHash>::iterator
PrefixCache::deepest_ckpt(const std::vector<BlockHash>& hs, int64_t limit) const {
    auto best = ck_by_prefix_.end();
    for (auto it = ck_by_prefix_.begin(); it != ck_by_prefix_.end(); ++it) {
        const Ckpt& c = it->second;
        if (!c.valid || c.slot < 0 || c.pos <= 0 || c.pos > limit || c.pos % block_size_ != 0 ||
            c.pos / block_size_ > (int64_t)hs.size())
            continue;
        if (best != ck_by_prefix_.end() && c.pos <= best->second.pos) continue;
        if (hs[(size_t)(c.pos / block_size_ - 1)] != it->first) continue;
        best = it;
    }
    return best;
}

/* tp8 loop D98: deepest_ckpt's choice among the snapshots egn_ok lets through */
std::unordered_map<BlockHash, PrefixCache::Ckpt, BlockHashHash>::iterator
PrefixCache::deepest_ok(const std::vector<BlockHash>& hs, int64_t limit, const std::vector<uint64_t>& pm) const {
    auto best = ck_by_prefix_.end();
    for (auto it = ck_by_prefix_.begin(); it != ck_by_prefix_.end(); ++it) {
        const Ckpt& c = it->second;
        if (!c.valid || c.slot < 0 || c.pos <= 0 || c.pos > limit || c.pos % block_size_ != 0 ||
            c.pos / block_size_ > (int64_t)hs.size())
            continue;
        if (best != ck_by_prefix_.end() && c.pos <= best->second.pos) continue;
        if (hs[(size_t)(c.pos / block_size_ - 1)] != it->first) continue;
        if (!egn_ok(c, pm)) continue;
        best = it;
    }
    return best;
}

bool PrefixCache::egn_ok_walk(const Ckpt& c, const std::vector<BlockHash>& hs) const {
    if (c.sealed == 0 || c.sealed > egn_rebirth_) return true;
    const int64_t n = c.pos / block_size_;
    if (n > (int64_t)hs.size()) return false;
    for (int64_t b = 0; b < n; ++b) {
        const auto it = map_.find(hs[(size_t)b]);
        if (it == map_.end() || it->second.born > c.sealed) return false;
    }
    return true;
}

std::string PrefixCache::unrest_summary() const {   /* tp8 loop D102 */
    const Stats& s = stats_;
    return fmt("prefix cache F72 (tp8 loop D102, RADIANCE_PREFIX_UNREST=%d: %s): %lld snapshots retired by F72's rule; UNR3: %lld overlays "
               "made (%lld entries), %lld entries live (%lld fresh, cap %lld), %lld snapshot attachments, %lld hits resumed over an "
               "overlay taking %lld entries from it, %lld reservations refused at another request's snapshot, %lld snapshots retired by "
               "the cap, %lld inserts sent to F72's rule",
               unrest_, unrest_ == 3 ? "UNR3 overlays" : unrest_ == 1 ? "F72's rule" : "off now, tp8 loop D103", (long long)s.unrested,
               (long long)s.unr3_overlays,
               (long long)s.unr3_entries, (long long)s.unr3_live, (long long)s.unr3_fresh, (long long)unr3_cap(),
               (long long)s.unr3_attached, (long long)s.unr3_resumed, (long long)s.unr3_substituted, (long long)s.unr3_refused,
               (long long)s.unr3_capped, (long long)s.unr3_fallback);
}

std::string PrefixCache::egn_summary() const {
    const EgnCounts& e = egn_n_;
    return fmt("prefix cache exactness (tp8 loop D98, RADIANCE_PREFIX_EXACT=%d: %s): %lld lookups found their deepest snapshot over an "
               "entry indexed again since its owner published (%lld tokens of resume a refusal costs; %lld refused); %lld stale "
               "snapshots retired by a re-indexing publish, %lld re-owned by a re-save, %lld seals; %lld publishes whose own %lld "
               "snapshots rest deeper than an entry the cache keeps another publisher's copy of (Qwen F72's case: counted, not "
               "refused); %lld erase / republish stamps (an evict, a trim, an expiry, a release, a reset, a republish)",
               exact_, (exact_ & 1) ? "EGN refuses" : "observe only", (long long)e.stale, (long long)e.stale_tokens_lost,
               (long long)e.refused, (long long)e.retired, (long long)e.reowned, (long long)e.sealed, (long long)e.f72_pubs,
               (long long)e.f72_snaps, (long long)e.rebirths);
}

void PrefixCache::touch(const BlockHash& h, uint64_t now_ns) const {
    auto it = map_.find(h);
    if (it == map_.end() || !it->second.in_lru) return;
    lru_.splice(lru_.end(), lru_, it->second.lru);
    it->second.used_ns = now_ns;
    lru_back(it->second);   /* tp8 loop P96 */
}

/* tp8 loop P87: lookup's walk without its effects (prefix.h) */
int64_t PrefixCache::probe(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm) const {
    if (!enabled_ || tokens.empty() || block_size_ <= 0) return 0;
    const int64_t n_full = (int64_t)tokens.size() / block_size_;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);
    /* tp8 loop D98: under EGN (bit 1) the estimate passes over the snapshots lookup() would refuse (born kept across a host trip) */
    const bool refuse = (exact_ & 1) && has_linear_;
    std::vector<uint64_t> pm;
    int64_t matched = 0;
    for (; matched < n_full; ++matched) {
        const auto it = map_.find(hs[(size_t)matched]);
        if (it == map_.end()) break;
        /* an entry the host tier holds counts as cached: the admission restores the chain before its lookup (restorable_from) */
        if (!it->second.in_lru && !(tiers_ && tiers_->resident_off_device(hs[(size_t)matched]))) break;
        if (!same_tokens(it->second, tokens.data() + matched * block_size_)) break;
        if (refuse) pm.push_back(std::max(pm.empty() ? (uint64_t)0 : pm.back(), it->second.born));
    }
    if (matched * block_size_ >= (int64_t)tokens.size() && matched > 0) --matched;
    if (!has_linear_) return matched * block_size_;
    const auto b = refuse ? deepest_ok(hs, matched * block_size_, pm) : deepest_ckpt(hs, matched * block_size_);
    return b == ck_by_prefix_.end() ? 0 : b->second.pos;
}

CacheHit PrefixCache::lookup(const std::vector<int32_t>& tokens,
                             const std::vector<MMContentKey>& mm,
                             std::vector<std::vector<int32_t>>* blocks_out,
                             const HitCap* cap, uint64_t session) const {
    CacheHit hit;
    if (blocks_out) { blocks_out->assign(groups_.size(), {}); }
    if (!enabled_ || tokens.empty()) return hit;
    ++stats_.lookups;

    const int64_t n_full = (int64_t)tokens.size() / block_size_;
    std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);

    /* tp8 loop D98: the running maxima of the matched entries' born values (egn_ok) */
    const bool egn = exact_ != 0 && has_linear_;
    std::vector<uint64_t>& pm = egn_pm_;
    pm.clear();
    int64_t matched = 0;
    bool departed = false;              /* the prompt goes on where nothing is cached */
    for (; matched < n_full; ++matched) {
        auto it = map_.find(hs[(size_t)matched]);
        if (it == map_.end()) { departed = true; break; }
        /* An off-device entry is not a hit: demotion released its blocks and its recorded ids now
         * belong to other sequences. The prefix stops here (also while a promotion is in flight);
         * the caller may promote and look up again (restorable_from). */
        if (!it->second.in_lru) break;
        if (!same_tokens(it->second, tokens.data() + matched * block_size_)) break;
        if (egn) pm.push_back(std::max(pm.empty() ? (uint64_t)0 : pm.back(), it->second.born));
    }

    if (departed && matched > 0 && map_.find(hs[(size_t)matched - 1])->second.n_children >= 2)
        hit.branch_at = (int32_t)(matched * block_size_);
    const int64_t m0 = matched;   /* tp8 loop P82: the live chain, before the full hit's back-off and a cap */
    const bool pmr_go = pmr_on_ && blocks_out && session != 0;

    /* Back a full hit off by one entry so one token remains to compute a logit from. */
    if (matched * block_size_ >= (int64_t)tokens.size() && matched > 0) --matched;

    /* tp8 loop D98: under EGN (bit 1) a snapshot over an entry indexed again since its owner published is passed over */
    const bool refuse = egn && (exact_ & 1);
    auto deepest = [&](int64_t limit) { return refuse ? deepest_ok(hs, limit, pm) : deepest_ckpt(hs, limit); };
    /* Tokens a hit of `m` blocks lets a sequence skip: all of them, or with recurrent state only
     * up to the deepest checkpoint (Scheduler::admit_one resumes there). */
    auto reusable = [&](int64_t m) -> int64_t {
        if (!has_linear_) return m * block_size_;
        const auto b = deepest(m * block_size_);
        return b == ck_by_prefix_.end() ? 0 : b->second.pos;
    };
    if (cap && matched > cap->tokens / block_size_) {
        const int64_t whole = reusable(matched);
        if (whole > cap->tokens) {
            const int64_t m = cap->tokens > 0 ? cap->tokens / block_size_ : 0;
            const int64_t lost = whole - reusable(m);
            if (lost <= cap->max_give_back) {
                matched = m;
                hit.given_back = (int32_t)lost;
            }
        }
    }

    const uint64_t now = rad_mono_ns();
    /* Deepest first, so the chain's first block is the most recent: under pressure a conversation
     * loses its end before its start, and what is left still hits. */
    for (int64_t b = matched - 1; b >= 0; --b) touch(hs[(size_t)b], now);
    if (blocks_out)
        for (int64_t b = 0; b < matched; ++b) {
            const Entry& e = map_.find(hs[(size_t)b])->second;
            for (size_t k = 0, g = 0; g < groups_.size(); ++g)
                for (int32_t j = 0; j < per_[g]; ++j, ++k)
                    (*blocks_out)[g].push_back(e.blocks[k]);
        }
    /* A hit is a use for the tiers' idle clock too; otherwise a prefix hit every turn, or one just
     * promoted for this lookup, would look idle since its publish. */
    if (tiers_ && matched > 0) tiers_->note_hits(hs.data(), matched, now);
    hit.n_attn_tokens = (int32_t)(matched * block_size_);
    stats_.block_hits += matched;
    stats_.block_misses += n_full - matched;

    /* ---- the split: how far the linear state can be reused ----
     * Recurrent state is reusable only at the deepest snapshot at or below n_attn_tokens; the
     * scheduler resumes there (Scheduler::admit_one) and recomputes the tokens in between. */
    if (!has_linear_) {
        hit.n_linear_tokens = hit.n_attn_tokens;
        if (pmr_go) pmr_account(hs, n_full, m0, hit, session, (int64_t)tokens.size());
        return hit;
    }
    auto best = deepest(hit.n_attn_tokens);
    if (egn) {   /* tp8 loop D98: today's choice, and whether its state rests on the bytes the cache holds now */
        const auto raw = refuse ? deepest_ckpt(hs, hit.n_attn_tokens) : best;
        if (raw != ck_by_prefix_.end() && !egn_ok(raw->second, pm)) {
            const auto ok = refuse ? best : deepest_ok(hs, hit.n_attn_tokens, pm);
            ++egn_n_.stale;
            egn_n_.stale_tokens_lost += raw->second.pos - (ok == ck_by_prefix_.end() ? 0 : ok->second.pos);
            if (refuse) ++egn_n_.refused;
            if (egn_n_.stale <= 8 || (egn_n_.stale & (egn_n_.stale - 1)) == 0)
                RAD_INFO("prefix cache: request %llu: the snapshot at %lld (request %llu's, sealed %llu) rests on an entry indexed again "
                         "since (born %llu): %s (tp8 loop D98; %lld so far)", (unsigned long long)session, (long long)raw->second.pos,
                         (unsigned long long)raw->second.owner, (unsigned long long)raw->second.sealed,
                         (unsigned long long)((size_t)(raw->second.pos / block_size_) <= pm.size() && raw->second.pos >= block_size_
                                                  ? pm[(size_t)(raw->second.pos / block_size_) - 1] : 0),
                         refuse ? (ok == ck_by_prefix_.end() ? "refused, no snapshot below it" : "refused, resumes deeper down")
                                : "handed out (observe)", (long long)egn_n_.stale);
        }
    }
    if (best == ck_by_prefix_.end()) {
        ++stats_.ckpt_misses;
        if (pmr_go) pmr_account(hs, n_full, m0, hit, session, (int64_t)tokens.size());
        return hit;
    }
    hit.n_linear_tokens = (int32_t)best->second.pos;
    hit.checkpoint_slot = best->second.slot;
    /* tp8 loop D102 UNR3: the snapshot rests on its publisher's own copies of entries the cache keeps another copy of -- the hit
     * adopts those (Scheduler::admit_one adopts up to the snapshot), so it attends the bytes its state was computed from */
    if (best->second.overlay != 0 && blocks_out) {
        const auto ov = overlays_.find(best->second.overlay);
        if (ov != overlays_.end()) {
            const size_t W = entry_groups_.size();
            const int64_t upto = std::min<int64_t>(best->second.pos / block_size_, matched);
            int64_t n = 0;
            for (size_t i = 0; i < ov->second.at.size(); ++i) {
                const int64_t b = ov->second.at[i];
                if (b >= upto) break;                                      /* ascending */
                for (size_t k = 0, g = 0; g < groups_.size(); ++g)
                    for (int32_t j = 0; j < per_[g]; ++j, ++k)
                        (*blocks_out)[g][(size_t)(b * per_[g] + j)] = ov->second.blocks[i * W + k];
                ++n;
            }
            if (n > 0) { ++stats_.unr3_resumed; stats_.unr3_substituted += n; }
        }
    }
    best->second.used = best->second.resumed = ++clock_;
    best->second.used_ns = now;
    handed_.push_back(best->first);
    ++stats_.ckpt_hits;
    if (session != 0) take_over(session, hs, hit.n_attn_tokens);
    if (pmr_go) pmr_account(hs, n_full, m0, hit, session, (int64_t)tokens.size());
    return hit;
}

bool PrefixCache::retain_entry(const std::vector<std::vector<int32_t>>& bt, int64_t b,
                               std::vector<int32_t>* out) {
    out->assign(entry_groups_.size(), -1);
    size_t k = 0;
    for (size_t g = 0; g < groups_.size(); ++g)
        for (int32_t j = 0; j < per_[g]; ++j, ++k) {
            const int32_t blk = bt[g][(size_t)(b * per_[g] + j)];
            if (kv_->retain_block(groups_[g], blk) >= 0) { (*out)[k] = blk; continue; }
            /* Unwind exactly what was retained: anything else leaks a block or frees one under a
             * live sequence. */
            for (size_t i = 0; i < k; ++i) kv_->release_block(entry_groups_[i], (*out)[i]);
            out->clear();
            return false;
        }
    return true;
}

int PrefixCache::insert(uint64_t session,
                        const std::vector<int32_t>& tokens,
                        const std::vector<MMContentKey>& mm,
                        const std::vector<std::vector<int32_t>>& blocks,
                        int64_t n_tokens, const std::string& label) {
    /* tp8 loop P61: a whole publish restarts the session's incremental state */
    if (!inc_.empty()) inc_.erase(session);
    return insert_impl(session, tokens, mm, blocks, n_tokens, label, nullptr);
}

/* tp8 loop P61 (prefix.h IncPub) */
int PrefixCache::insert_inc(uint64_t session,
                            const std::vector<int32_t>& tokens,
                            const std::vector<MMContentKey>& mm,
                            const std::vector<std::vector<int32_t>>& blocks,
                            int64_t n_tokens, const std::string& label) {
    if (!enabled_) return RAD_OK;
    /* bounded: a request that ends without its whole publish leaves a state; dropping them all only costs whole publishes */
    if (inc_.size() > 256 && inc_.find(session) == inc_.end()) { inc_.clear(); ++inc_bound_clears_; }   /* tp8 loop D110: counted */
    IncPub& st = inc_[session];
    const int rc = insert_impl(session, tokens, mm, blocks, n_tokens, label, &st);
    if (rc < 0) inc_.erase(session);
    return rc;
}

/* tp8 loop D110 */
std::string PrefixCache::inc_summary() const {
    if (inc_n_ + inc_whole_n_ == 0) return {};
    static const char* const why[kIncWhyN] = { "no state (its first publish, or the state dropped)", "another generation (an erase it "
                                                "cannot see)", "a shorter publish than the last", "the chain's length", "a host tier on",
                                                "the mark's size", "the table moved under its last entry" };
    std::string w;
    for (int k = 0; k < kIncWhyN; ++k)
        if (inc_why_[k] > 0) w += fmt("%s%s %lld", w.empty() ? "" : ", ", why[k], (long long)inc_why_[k]);
    return fmt("insert_inc (lever PCI): %lld publishes taken incrementally, %lld whole (%s); states dropped by the 256 bound %lld "
               "times, %zu held now", (long long)inc_n_, (long long)inc_whole_n_, w.empty() ? "none" : w.c_str(),
               (long long)inc_bound_clears_, inc_.size());
}

int PrefixCache::insert_impl(uint64_t session,
                             const std::vector<int32_t>& tokens,
                             const std::vector<MMContentKey>& mm,
                             const std::vector<std::vector<int32_t>>& blocks,
                             int64_t n_tokens, const std::string& label, IncPub* st) {
    if (!enabled_) return RAD_OK;
    if (blocks.size() != groups_.size()) return RAD_E_INVAL;
    if (n_tokens > (int64_t)tokens.size()) return RAD_E_INVAL;

    const int64_t n_full = n_tokens / block_size_;
    if (n_full <= 0) return RAD_OK;
    for (size_t g = 0; g < blocks.size(); ++g)
        if ((int64_t)blocks[g].size() < n_full * per_[g]) return RAD_E_INVAL;

    /* tp8 loop P61: incremental only over a state this session's last publish left, nothing since that may have dropped an
     * entry a live sequence holds, the same block table under entry w - 1, and no host tier (whose off-device paths it skips) */
    bool inc = st && st->w > 0 && st->w <= n_full && st->session == session && st->gen == gen_ &&
               (int64_t)st->hs.size() == st->w && !(tiers_ && tiers_->host_on()) &&
               st->mark.size() == entry_groups_.size();
    if (inc) {
        for (size_t k = 0, g = 0; inc && g < groups_.size(); ++g)
            for (int32_t j = 0; j < per_[g]; ++j, ++k)
                if (blocks[g][(size_t)((st->w - 1) * per_[g] + j)] != st->mark[k]) { inc = false; break; }
        if (!inc) ++inc_why_[kIncMoved];   /* tp8 loop D110 */
    } else if (st) {   /* tp8 loop D110: the first condition that failed (reads only) */
        const int why = !(st->w > 0) || st->session != session ? kIncNoState
                        : st->gen != gen_                       ? kIncGen
                        : !(st->w <= n_full)                    ? kIncShorter
                        : (int64_t)st->hs.size() != st->w       ? kIncChain
                        : (tiers_ && tiers_->host_on())         ? kIncHost
                                                                : kIncMarkSize;
        ++inc_why_[why];
    }
    std::vector<BlockHash> local;
    std::vector<BlockHash>& hs = st ? st->hs : local;
    int64_t from = 0;
    if (inc) {
        from = st->w;
        hs.reserve((size_t)n_full);
        BlockHash parent = hs.back();
        for (int64_t b = from; b < n_full; ++b) {
            parent = chain_block_hash(parent, tokens.data() + b * block_size_, (int32_t)block_size_, mm.data(),
                                      (int32_t)mm.size(), b * block_size_);
            hs.push_back(parent);
        }
        ++inc_n_;
    } else {
        hs = chain_all(tokens, mm, n_full);
        if (st) {
            st->foreign.clear();
            st->under_done = 0;
            ++inc_whole_n_;
        }
    }
    const uint64_t now = rad_mono_ns();
    /* Entries the deepest committed snapshot on this chain rests on: this request's own (its
     * checkpoints commit mid-request, before this publish) or the one it resumed from. */
    int64_t under = 0;
    /* tp8 loop D98: under EGN not a snapshot of another request resting on an entry indexed again since its owner published (it
     * rests on nothing here); a live request's own snapshots rest on blocks it holds, so they are not walked */
    const bool egn = exact_ != 0 && has_linear_, refuse = egn && (exact_ & 1);
    int64_t f72_b = n_full;   /* tp8 loop D98 observe: the first entry below `under` the cache keeps another publisher's copy of */
    if (has_linear_) {
        auto d = deepest_ckpt(hs, n_full * block_size_);
        if (refuse && d != ck_by_prefix_.end() && d->second.owner != session && !egn_ok_walk(d->second, hs)) {
            std::vector<uint64_t> pmw;
            pmw.reserve((size_t)n_full);
            for (int64_t b = 0; b < n_full; ++b) {
                const auto it = map_.find(hs[(size_t)b]);
                pmw.push_back(std::max(pmw.empty() ? (uint64_t)0 : pmw.back(), it == map_.end() ? UINT64_MAX : it->second.born));
            }
            d = deepest_ok(hs, n_full * block_size_, pmw);
        }
        if (d != ck_by_prefix_.end()) under = d->second.pos / block_size_;
    }
    int64_t taken = 0;
    /* tp8 loop D102 mode 1: the first entry below `under` whose cached copy is not this request's (pinned under another
     * publisher's snapshot, or one republish() cannot move: a live reader, a copy out, off the card) -- this request's snapshots
     * deeper on the chain were computed from ITS copy, so they go (retire_unrested below). Mode 3 (UNR3): how deep this
     * request's own snapshots on the chain reach (committed or reserved: each rests on its copies below it), and the entries
     * below that whose cached copy is not this request's. */
    int64_t kept_b = -1, cover = 0;
    std::vector<int64_t> ov_at;
    if (unrest_ == 3 && has_linear_)
        for (const auto& kvp : ck_by_prefix_) {
            const Ckpt& c = kvp.second;
            const int64_t p = c.pos;
            if (c.owner != session || p <= 0 || p % block_size_ != 0 || p / block_size_ > n_full ||
                hs[(size_t)(p / block_size_ - 1)] != kvp.first)
                continue;
            cover = std::max(cover, p / block_size_);
        }
    /* One entry of the publish; RAD_E_STATE when a block could not be retained. */
    auto one = [&](int64_t b) -> int {
        const BlockHash& h = hs[(size_t)b];
        auto it = map_.find(h);
        /* With snapshots (recurrent state or a sliding window) an existing entry keeps the bytes
         * it was published with, wherever it is held, once a snapshot rests on them (pinned): a
         * snapshot deeper in the chain was computed from them, and a recompute in another step
         * shape can round the KV differently. The recomputed blocks go with the request's
         * sequence; a later hit restores the tier copy.
         *
         * The reverse holds too: this request's snapshots below `under` were computed from ITS
         * bytes. Where the cache's copy came from a prefill no snapshot rests on -- every chat
         * prompt shares its first entry, and a short prompt's one chunk rounds it differently from
         * a long prompt's first full chunk -- keeping that copy would resume this chain from
         * bytes its snapshots never saw. Such an entry takes this request's bytes (republish). */
        if (it != map_.end() && (it->second.in_lru || has_linear_)) {
            if (b < under && !it->second.pinned && republish(h, it->second, blocks, b, now)) {
                ++taken;
            } else {
                if (egn && b < under && b < f72_b && it->second.in_lru && !holds_own(it->second, blocks, b))
                    f72_b = b;   /* tp8 loop D98: this request's snapshots deeper were computed from its own copy */
                /* tp8 loop D102: the cache keeps another copy of this entry */
                const bool other = !(it->second.in_lru && holds_own(it->second, blocks, b));
                if (unrest_ == 3) {
                    if (b < cover && other) ov_at.push_back(b);   /* UNR3: kept below as this request's own copy beside it */
                } else if (unrest_ && b < under && kept_b < 0 && other) {
                    kept_b = b;                                   /* F72's rule */
                }
            }
            return RAD_OK;                                                 /* touched below */
        }
        if (it != map_.end()) {
            /* Without snapshots, an off-device entry this request recomputed (a restore that did
             * not fit, or a chain cut short): its blocks become the entry's device copy and the
             * tier copy goes (IdleTiers::rebound). An entry with a promotion in flight is left
             * alone. */
            if (!tiers_ || !tiers_->resident_off_device(h)) return RAD_OK;
            std::vector<int32_t> mine;
            if (!retain_entry(blocks, b, &mine)) return RAD_E_STATE;
            Entry& e = it->second;
            e.blocks = std::move(mine);
            if (exact_) { egn_reborn(); e.born = egn_rebirth_; }   /* tp8 loop D98: other bytes */
            e.used_ns = now;
            lru_.push_back(h);
            e.lru = std::prev(lru_.end());
            e.in_lru = true;
            lru_back(e);   /* tp8 loop P96 */
            fws_note(h);   /* tp8 loop D93 */
            tiers_->rebound(h, e.blocks, now, b);
            return RAD_OK;
        }

        Entry e;
        if (!retain_entry(blocks, b, &e.blocks)) return RAD_E_STATE;
        e.tokens.assign(tokens.begin() + b * block_size_,
                        tokens.begin() + (b + 1) * block_size_);
        if (exact_) e.born = ++egn_clock_;   /* tp8 loop D98 */
        e.used_ns = now;
        lru_.push_back(h);
        e.lru = std::prev(lru_.end());
        e.in_lru = true;
        lru_back(e);   /* tp8 loop P96 */
        map_.emplace(h, std::move(e));
        fws_note(h);   /* tp8 loop D93 */
        if (b > 0) {
            auto p = map_.find(hs[(size_t)b - 1]);
            if (p != map_.end() && p->second.n_children < 255) ++p->second.n_children;
        }
        return RAD_OK;
    };
    if (!inc) {
        for (int64_t b = 0; b < n_full; ++b)
            if (const int rc = one(b); rc < 0) return rc;
    } else {
        /* the entries [0, w) that held other blocks first, ascending, then the new ones: insert()'s order on those */
        for (int64_t b : st->foreign)
            if (const int rc = one(b); rc < 0) return rc;
        for (int64_t b = from; b < n_full; ++b)
            if (const int rc = one(b); rc < 0) return rc;
    }
    /* Deepest first, as in lookup: the first block ends most recent. */
    if (!inc) {
        for (int64_t b = n_full - 1; b >= 0; --b) touch(hs[(size_t)b], now);
    } else {
        for (int64_t b = n_full - 1; b >= from; --b) touch(hs[(size_t)b], now);
        for (size_t i = st->foreign.size(); i-- > 0;) touch(hs[(size_t)st->foreign[i]], now);
    }
    /* tp8 loop D102 UNR3: this request's own blocks of those entries become an overlay its snapshots past the first of them
     * hold; a lookup resuming one of them hands these blocks (lookup). No snapshot to serve: nothing kept. Over the cap, or a
     * block that cannot be retained: F72's rule from that entry (kept_b), as mode 1. */
    if (!ov_at.empty()) {
        const size_t W = entry_groups_.size();
        std::vector<BlockHash> keys;
        for (const auto& kvp : ck_by_prefix_) {
            const Ckpt& c = kvp.second;
            const int64_t p = c.pos;
            if (c.owner != session || p <= ov_at.front() * block_size_ || p % block_size_ != 0 || p / block_size_ > n_full ||
                hs[(size_t)(p / block_size_ - 1)] != kvp.first)
                continue;
            keys.push_back(kvp.first);
        }
        /* entries with a block only this request holds now: the overlay alone keeps them once it frees (the cap's unit) */
        int64_t fresh = 0;
        for (int64_t b : ov_at) {
            bool f = false;
            for (size_t g = 0; g < groups_.size() && !f; ++g)
                for (int32_t j = 0; j < per_[g] && !f; ++j)
                    f = kv_->block_refcount(groups_[g], blocks[g][(size_t)(b * per_[g] + j)]) <= 1;
            fresh += f ? 1 : 0;
        }
        if (keys.empty()) {
            /* no snapshot of this request rests on them */
        } else if (!unr3_make_room(fresh, session)) {
            kept_b = ov_at.front();
            ++stats_.unr3_fallback;
        } else {
            Overlay o;
            o.owner = session;
            o.fresh = fresh;
            o.at.reserve(ov_at.size());
            o.blocks.reserve(ov_at.size() * W);
            for (int64_t b : ov_at) {
                std::vector<int32_t> mine;
                if (!retain_entry(blocks, b, &mine)) { kept_b = b; ++stats_.unr3_fallback; break; }
                o.at.push_back(b);
                o.blocks.insert(o.blocks.end(), mine.begin(), mine.end());
            }
            if (!o.at.empty()) {
                const uint64_t id = ++next_overlay_;
                const int64_t n_at = (int64_t)o.at.size(), first = o.at.front();
                ++stats_.unr3_overlays;
                stats_.unr3_entries += n_at;
                stats_.unr3_live += n_at;
                stats_.unr3_fresh += o.fresh;
                overlays_.emplace(id, std::move(o));
                int64_t att = 0;
                for (const BlockHash& k : keys) {
                    auto c = ck_by_prefix_.find(k);
                    if (c == ck_by_prefix_.end()) continue;
                    /* past the retained run (a refused retain above): F72's rule retires it below */
                    if (kept_b >= 0 && c->second.pos > kept_b * block_size_) continue;
                    unr3_attach(c->second, k, id);
                    ++att;
                }
                auto ov = overlays_.find(id);
                if (ov != overlays_.end() && ov->second.held_by.empty()) {   /* nothing attached: give the blocks back */
                    for (size_t i = 0; i < ov->second.blocks.size(); ++i)
                        kv_->release_block(entry_groups_[i % W], ov->second.blocks[i]);
                    stats_.unr3_live -= n_at;
                    stats_.unr3_fresh -= ov->second.fresh;
                    overlays_.erase(ov);
                }
                RAD_INFO("prefix cache: session %llu: %lld cached entries (the first at token %lld) keep another publisher's "
                         "copy; this request's own copies stay beside them for %lld of its snapshots (tp8 loop D102 UNR3 overlay, "
                         "%lld entries only it holds; the overlays hold %lld entries, %lld fresh, cap %lld; so far %lld hits resumed "
                         "over an overlay taking %lld entries from it, %lld reservations refused, %lld snapshots capped, %lld "
                         "inserts to F72's rule)",
                         (unsigned long long)session, (long long)n_at, (long long)(first * block_size_), (long long)att,
                         (long long)fresh, (long long)stats_.unr3_live, (long long)stats_.unr3_fresh, (long long)unr3_cap(),
                         (long long)stats_.unr3_resumed, (long long)stats_.unr3_substituted, (long long)stats_.unr3_refused,
                         (long long)stats_.unr3_capped, (long long)stats_.unr3_fallback);
            }
        }
        if (kept_b >= 0)
            RAD_INFO("prefix cache: session %llu: UNR3 overlay of %lld entries (%lld only it holds) not kept past token %lld "
                     "(cap %lld entries, the overlays hold %lld fresh): F72's rule from there (tp8 loop D102)",
                     (unsigned long long)session, (long long)ov_at.size(), (long long)fresh,
                     (long long)(kept_b * block_size_), (long long)unr3_cap(), (long long)stats_.unr3_fresh);
    }
    /* tp8 loop D102 (mode 1, or UNR3's fallback): no snapshot of this request stays deeper than an entry the cache holds
     * another copy of; nothing then rests on this request's copies past that entry, so they are not pinned below either. */
    if (kept_b >= 0) {
        const int64_t gone = retire_unrested(session, hs, kept_b);
        RAD_INFO("prefix cache: session %llu: entry %lld (token %lld) keeps another publisher's bytes (a snapshot rests on "
                 "them or a live sequence reads them); %lld of this request's snapshots deeper on the chain, computed from "
                 "its own copy, retired (tp8 loop D102)", (unsigned long long)session, (long long)kept_b,
                 (long long)(kept_b * block_size_), (long long)gone);
        if (under > kept_b) under = kept_b;
    }
    /* The snapshot rests on what the cache now holds wherever that is this request's own copy
     * (published, adopted or taken over above); those bytes stay from here on. */
    auto pin = [&](int64_t b) {
        auto it = map_.find(hs[(size_t)b]);
        if (it == map_.end() || it->second.pinned || !it->second.in_lru) return;
        if (holds_own(it->second, blocks, b)) it->second.pinned = true;
    };
    if (!inc) {
        for (int64_t b = 0; b < under; ++b) pin(b);
    } else {
        for (int64_t b : st->foreign)
            if (b < under && b < st->under_done) pin(b);
        for (int64_t b = st->under_done; b < under; ++b) pin(b);
    }
    if (taken > 0) {
        stats_.republished += taken;
        RAD_INFO("prefix cache: session %llu: %lld cached entries (%lld tokens) take a later "
                 "publisher's bytes, this request's, which its snapshots rest on; no snapshot "
                 "rested on the copy they replace", (unsigned long long)session, (long long)taken,
                 (long long)(taken * block_size_));
    }
    /* tp8 loop D98: this request's snapshots on the chain are sealed now (every entry under them is indexed by here); its own
     * snapshots deeper than an entry the cache keeps another publisher's copy of are counted (Qwen F72's case); under EGN a whole
     * publish retires the snapshots of other requests on its chain that rest on an entry indexed again since THEIR owner's seal
     * (erased under them, indexed now with this request's bytes): their state saw other bytes */
    if (egn) {
        const uint64_t seal = ++egn_clock_;
        int64_t f72_snaps = 0;
        std::vector<BlockHash> cand;
        for (auto& kvp : ck_by_prefix_) {
            Ckpt& c = kvp.second;
            const int64_t p = c.pos;
            if (p <= 0 || p % block_size_ != 0 || p / block_size_ > n_full || hs[(size_t)(p / block_size_ - 1)] != kvp.first)
                continue;
            if (c.owner == session) {
                c.sealed = seal;
                ++egn_n_.sealed;
                if (p > f72_b * block_size_) ++f72_snaps;
                continue;
            }
            if (c.next_owner == session) continue;   /* this request's save lands in it (its owner at the commit) */
            if (refuse && !inc && c.sealed != 0 && c.sealed <= egn_rebirth_) cand.push_back(kvp.first);
        }
        if (f72_snaps > 0) { ++egn_n_.f72_pubs; egn_n_.f72_snaps += f72_snaps; }
        if (!cand.empty()) {
            std::vector<uint64_t> pmw;
            pmw.reserve((size_t)n_full);
            for (int64_t b = 0; b < n_full; ++b) {
                const auto it = map_.find(hs[(size_t)b]);
                pmw.push_back(std::max(pmw.empty() ? (uint64_t)0 : pmw.back(), it == map_.end() ? UINT64_MAX : it->second.born));
            }
            int64_t gone = 0;
            for (const BlockHash& k : cand) {
                auto it = ck_by_prefix_.find(k);
                if (it == ck_by_prefix_.end() || egn_ok(it->second, pmw)) continue;
                if (handed(k) || reserved(k)) continue;   /* in use this step: the lookups pass over it; a later publish retires it */
                const uint64_t sess = it->second.session;
                retire_ckpt(it);
                unindex_ckpt(sess, k);
                ++gone;
            }
            if (gone > 0) {
                egn_n_.retired += gone;
                RAD_INFO("prefix cache: session %llu: %lld snapshots of other requests on this chain rest on entries indexed again "
                         "since their owners published (erased under them, this request's bytes now): retired (tp8 loop D98 EGN; %lld so "
                         "far, %lld lookups refused)", (unsigned long long)session, (long long)gone, (long long)egn_n_.retired,
                         (long long)egn_n_.refused);
            }
        }
    }

    /* The tiers learn the chain only here: insert() is the one call that knows a chain was
     * completed, and the only place every entry's block ids are in hand.
     *
     * The ids come from the map, not from `blocks`. For an entry that already existed the loop
     * above kept the cache's blocks, and `blocks` belongs to a sequence about to be freed; the
     * tiers would copy from blocks reassigned to another sequence.
     *
     * tp8 loop P61: incremental only with the host tier off, where note_used returns before it reads anything. */
    if (tiers_ && demotable_ && !inc) {
        for (int64_t b = 0; b < n_full; ++b) {
            auto it = map_.find(hs[(size_t)b]);
            if (it == map_.end()) continue;
            tiers_->note_used(hs[(size_t)b], it->second.blocks, now, b);
        }
    }
    /* The session index names no blocks, so it is kept with or without a host copy. */
    if (tiers_) tiers_->note_session(session, hs, n_tokens, now, label);

    take_over(session, hs, n_full * block_size_);

    if (st) {   /* tp8 loop P61: what the next publish may skip */
        std::vector<int64_t> keep;
        auto own_now = [&](int64_t b) {
            auto it = map_.find(hs[(size_t)b]);
            return it != map_.end() && it->second.in_lru && holds_own(it->second, blocks, b);
        };
        if (inc) {
            for (int64_t b : st->foreign)
                if (!own_now(b)) keep.push_back(b);
        }
        for (int64_t b = from; b < n_full; ++b)
            if (!own_now(b)) keep.push_back(b);
        st->foreign = std::move(keep);
        st->session = session;
        st->w = n_full;
        st->gen = gen_;
        st->under_done = inc ? std::max(st->under_done, under) : under;
        st->mark.clear();
        for (size_t g = 0; g < groups_.size(); ++g)
            for (int32_t j = 0; j < per_[g]; ++j)
                st->mark.push_back(blocks[g][(size_t)((n_full - 1) * per_[g] + j)]);
    }
    return RAD_OK;
}

void PrefixCache::take_over(uint64_t session, const std::vector<BlockHash>& hs,
                            int64_t upto) const {
    for (auto& kvp : ck_by_prefix_) {
        Ckpt& c = kvp.second;
        if (c.session == session || c.pos <= 0 || c.pos > upto || c.pos % block_size_ != 0 ||
            hs[(size_t)(c.pos / block_size_ - 1)] != kvp.first)
            continue;
        auto old = ck_by_session_.find(c.session);
        if (old != ck_by_session_.end()) {
            old->second.erase(std::remove(old->second.begin(), old->second.end(), kvp.first),
                              old->second.end());
            if (old->second.empty()) ck_by_session_.erase(old);
        }
        c.session = session;
        ck_by_session_[session].push_back(kvp.first);
    }
}


/* ------------------------------------------------------------------ idle session tiers */

std::vector<BlockHash> PrefixCache::restorable_from(const std::vector<int32_t>& tokens,
                                                    const std::vector<MMContentKey>& mm,
                                                    int64_t fit, bool* cut) const {
    std::vector<BlockHash> out;
    if (cut) *cut = false;
    if (!enabled_ || !tiers_ || tokens.empty()) return out;

    /* Only blocks a hit can use: one token must remain, so a prompt ending on a block boundary
     * never reuses its last block (lookup backs off by one). */
    const int64_t n_full = ((int64_t)tokens.size() - 1) / block_size_;
    std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);

    /* Walk as lookup does, past where it stopped, and collect every off-device block on the
     * chain, not just the first run. Stopping at the first gap would make the hit length depend on
     * how far the maintenance pass had got; the scheduler chunks the rest of the prefill against
     * that length, and greedy output is tie-level sensitive to the GEMM shapes (§19). Restoring
     * the whole chain makes the hit length a function of the prompt. */
    std::vector<int64_t> at;     /* each entry's block on the chain */
    for (int64_t b = 0; b < n_full; ++b) {
        auto it = map_.find(hs[(size_t)b]);
        if (it == map_.end()) break;
        if (!same_tokens(it->second, tokens.data() + b * block_size_)) break;
        if (!tiers_->resident_off_device(hs[(size_t)b])) continue;
        out.push_back(hs[(size_t)b]);
        at.push_back(b);
    }
    if (out.empty() || (int64_t)out.size() <= fit) return out;

    /* Restored up to `fit`, the hit ends at the first entry left behind. */
    if (cut) *cut = true;
    int64_t keep = std::max<int64_t>(0, fit);
    if (has_linear_) {
        const auto best = deepest_ckpt(hs, at[(size_t)keep] * block_size_);
        const int64_t upto = best == ck_by_prefix_.end() ? 0 : best->second.pos / block_size_;
        keep = std::lower_bound(at.begin(), at.begin() + keep, upto) - at.begin();
    }
    RAD_DEBUG("prefix cache: restore of %zu entries cut to %lld: the pool holds %lld of them, and "
              "the hit ends at token %lld", out.size(), (long long)keep,
              (long long)std::max<int64_t>(0, fit), (long long)(at[(size_t)keep] * block_size_));
    out.resize((size_t)keep);
    return out;
}

int64_t PrefixCache::restore_room() const {
    if (!kv_ || groups_.empty()) return 0;
    int64_t room = INT64_MAX;
    for (size_t i = 0; i < groups_.size(); ++i)
        room = std::min(room, (kv_->total_blocks(groups_[i]) - kv_->held_blocks(groups_[i])) /
                                  std::max<int32_t>(per_[i], 1));
    return std::max<int64_t>(0, room);
}

int64_t PrefixCache::trim_for(const std::vector<int32_t>& tokens,
                              const std::vector<MMContentKey>& mm, int64_t n_entries) {
    /* Without a host tier a trim erases, and making room for a restore must lose nothing. */
    if (!enabled_ || n_entries <= 0 || !tiers_ || !tiers_->host_on()) return 0;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, (int64_t)tokens.size() / block_size_);
    std::unordered_set<BlockHash, BlockHashHash> spare(hs.begin(), hs.end());
    for (const auto& h : held_) spare.insert(h.first);
    return trim_sparing(n_entries, &spare);
}

void PrefixCache::drop_offdevice(const BlockHash& key) {
    auto it = map_.find(key);
    if (it == map_.end()) return;
    /* No release_block: the ids name blocks the pool has reassigned (see the declaration). */
    if (it->second.in_lru) lru_.erase(it->second.lru);
    map_.erase(it);
    egn_reborn();   /* tp8 loop D98 */
    ++gen_;   /* tp8 loop P61: an erase insert_inc's skipped range does not see */
    ++stats_.evictions;
    /* A snapshot under the same key stays: no lookup reaches it past the missing block, and
     * retention or expiry retires it via retire_ckpt. It cannot be retired here because the tiers
     * call this holding their lock. */
}

int PrefixCache::rebind(const BlockHash& key, const std::vector<int32_t>& blocks) {
    auto it = map_.find(key);
    if (it == map_.end()) return RAD_E_NOTFOUND;
    if (blocks.size() != entry_groups_.size()) return RAD_E_SHAPE;
    for (int32_t b : blocks) if (b < 0) return RAD_E_INVAL;
    /* The reservation's reference becomes the cache's: KVManager::reserve_block left each block at
     * refcount one with no sequence attached, and the cache's release path frees it from now on.
     * No extra retain. */
    Entry& e = it->second;
    e.blocks = blocks;
    fws_note(key);   /* tp8 loop D93: listed below, or a listed entry's blocks changed */
    for (size_t k = 0; k < entry_groups_.size(); ++k)
        kv_->cache_reserved_block(entry_groups_[k], blocks[k]);
    if (!e.in_lru) {
        /* A restore is a use: a request is about to hit it. */
        e.used_ns = rad_mono_ns();
        lru_.push_back(key);
        e.lru = std::prev(lru_.end());
        e.in_lru = true;
        lru_back(e);   /* tp8 loop P96 */
    }
    return RAD_OK;
}

bool PrefixCache::holds_own(const Entry& e, const std::vector<std::vector<int32_t>>& bt,
                            int64_t b) const {
    if (e.blocks.size() != entry_groups_.size()) return false;
    for (size_t k = 0, g = 0; g < groups_.size(); ++g)
        for (int32_t j = 0; j < per_[g]; ++j, ++k) {
            const size_t at = (size_t)(b * per_[g] + j);
            if (at >= bt[g].size() || e.blocks[k] != bt[g][at]) return false;
        }
    return true;
}

bool PrefixCache::republish(const BlockHash& h, Entry& e,
                            const std::vector<std::vector<int32_t>>& bt, int64_t b,
                            uint64_t now_ns) {
    if (e.in_lru) {
        /* Adopted: the publisher already reads the cache's copy. */
        if (holds_own(e, bt, b)) return false;
        /* A live sequence adopted the old copy and its snapshots may rest on it. */
        if (shared_with_live(e)) return false;
        /* A copy out is reading the old blocks; they cannot go back to the pool yet. */
        if (tiers_ && tiers_->moving(h)) return false;
    } else if (!tiers_ || !tiers_->resident_off_device(h)) {
        /* Off the card with a promotion out, or nowhere the tiers know. */
        return false;
    }
    std::vector<int32_t> mine;
    if (!retain_entry(bt, b, &mine)) return false;
    if (e.in_lru) {
        release_blocks(e);
    } else {
        /* The host copy goes with the old bytes (rebound below); these blocks are the entry. */
        lru_.push_back(h);
        e.lru = std::prev(lru_.end());
        e.in_lru = true;
        lru_back(e);   /* tp8 loop P96 */
    }
    e.blocks = std::move(mine);
    if (exact_) { egn_reborn(); e.born = egn_rebirth_; }   /* tp8 loop D98: the publisher's bytes from here */
    e.used_ns = now_ns;
    fws_note(h);   /* tp8 loop D93: listed, or a listed entry's blocks changed */
    /* A host copy of the old bytes is dropped and the new blocks are queued for their own. */
    if (tiers_ && demotable_) tiers_->rebound(h, e.blocks, now_ns, b);
    return true;
}

bool PrefixCache::shared_with_live(const Entry& e) const {
    for (size_t k = 0; k < entry_groups_.size() && k < e.blocks.size(); ++k)
        if (kv_->block_refcount(entry_groups_[k], e.blocks[k]) > 1) return true;
    return false;
}

/* Token ids are compared too, so a hash collision is a miss rather than another conversation's
 * context. */
bool PrefixCache::same_tokens(const Entry& e, const int32_t* src) const {
    return (int64_t)e.tokens.size() == block_size_ &&
           std::memcmp(e.tokens.data(), src, (size_t)block_size_ * sizeof(int32_t)) == 0;
}

void PrefixCache::release_blocks(const Entry& e) {
    for (size_t k = 0; k < entry_groups_.size() && k < e.blocks.size(); ++k)
        kv_->release_block(entry_groups_[k], e.blocks[k]);
}

int64_t PrefixCache::evict_lru(int64_t n) {
    int64_t done = 0;
    const bool fws = fws_on();   /* tp8 loop D93 (lever FWS) */
    if (fws && fws_try(n, &done, false)) return done;
    /* One pass over the list as it was on entry. An entry a live sequence also holds is in use:
     * it moves to the back, stamped, so the list stays in clock order and the next call does not
     * walk the same shared run. */
    const uint64_t now = rad_mono_ns();
    ++fws_n_.walks;
    for (int64_t seen = (int64_t)lru_.size(); done < n && seen > 0 && !lru_.empty(); --seen) {
        ++fws_n_.visited;
        const BlockHash h = lru_.front();
        auto it = map_.find(h);
        if (it == map_.end()) { lru_.pop_front(); continue; }
        Entry& e = it->second;
        if (shared_with_live(e)) {
            lru_.splice(lru_.end(), lru_, lru_.begin());
            e.used_ns = now;
            lru_back(e);   /* tp8 loop P96 */
            continue;
        }
        lru_.pop_front();
        e.in_lru = false;
        release_blocks(e);
        if (tiers_) {
            /* Host copy landed: the entry leaves VRAM and stays in the index. */
            if (tiers_->droppable(h)) {
                tiers_->drop_commit(h);
                ++stats_.drops;
                ++done;
                continue;
            }
            tiers_->forget(h);
        }
        ghost_note(h, ev_site_);   /* tp8 loop P82 */
        map_.erase(it);
        egn_reborn();   /* tp8 loop D98 */
        ++done;
        ++stats_.evictions;
    }
    /* tp8 loop D93: short of n = every listed entry visited (the loop ends on seen or an empty list), each one left shared */
    if (fws) { if (done < n) fws_record(now); else if (n > 0) fws_valid_ = false; }
    return done;
}

int64_t PrefixCache::trim(int64_t n_entries) { return trim_sparing(n_entries, nullptr); }

int64_t PrefixCache::trim_sparing(int64_t n_entries,
                                  const std::unordered_set<BlockHash, BlockHashHash>* spare) {
    /* Tiers attached but off count as no tiers: no copy will ever land, so do not wait for one. */
    const bool keep = tiers_ && tiers_->host_on();
    const uint64_t now = rad_mono_ns();
    int64_t done = 0;
    const bool fws = fws_on() && !spare;   /* tp8 loop D93 (lever FWS) */
    if (fws && fws_try(n_entries, &done, true)) return done;
    bool left_inflight = false;   /* tp8 loop P96: an unshared entry left in place for its host copy -> this walk records nothing */
    ++fws_n_.walks;
    auto it = lru_.begin();
    for (int64_t seen = (int64_t)lru_.size(); it != lru_.end() && done < n_entries && seen > 0;
         --seen) {
        ++fws_n_.visited;
        const BlockHash h = *it;
        auto m = map_.find(h);
        if (m == map_.end()) { it = lru_.erase(it); continue; }
        Entry& e = m->second;
        if (spare && spare->count(h)) { ++it; continue; }
        if (shared_with_live(e)) {
            /* In use: to the back, as in evict_lru. */
            auto next = std::next(it);
            lru_.splice(lru_.end(), lru_, it);
            e.used_ns = now;
            lru_back(e);   /* tp8 loop P96 */
            it = next;
            continue;
        }
        /* Skip an entry whose copy is still in flight; one the tier cannot hold never gets a copy. */
        if (keep && demotable_ && !tiers_->droppable(h)) { left_inflight = true; ++it; continue; }
        it = lru_.erase(it);
        e.in_lru = false;
        release_blocks(e);
        if (keep && demotable_) {
            tiers_->drop_commit(h);
            ++stats_.drops;
        } else {
            if (tiers_) tiers_->forget(h);
            ghost_note(h, ev_site_);   /* tp8 loop P82 */
            map_.erase(m);
            egn_reborn();   /* tp8 loop D98 */
            ++stats_.evictions;
        }
        ++done;
    }
    /* tp8 loop D93: as evict_lru's. A spared walk changes nothing the record says (it evicts only unshared entries).
     * tp8 loop P96: a walk that left an unshared entry in place (its host copy in flight) proves nothing about the list */
    if (fws) { if (done < n_entries && !left_inflight) fws_record(now); else if (n_entries > 0) fws_valid_ = false; }
    return done;
}

/* tp8 loop D93 (lever FWS): on, and no host tier that could make an entry droppable -- the tiers are attached with zero caps
 * wherever nothing moves (engine_bringup: a pipeline node), and there droppable() is false for every entry, as without them */
bool PrefixCache::fws_on() const { return fws_ && (fwt_ || !tiers_ || !tiers_->host_on()); }   /* tp8 loop P96: fwt_ = with the tier */

/* tp8 loop D93 (lever FWS). Every entry listed when fws_record ran was shared (that walk visited them all and evicted the rest).
 * With one_holder_drops() unchanged no block fell to one holder since, so they are all shared still, wherever they moved; only
 * the entries listed (or given other blocks) since can be evictable. A full walk now would splice each shared entry to the back
 * -- a whole rotation, the order as it was -- and evict the unshared ones it meets, ending short of n when they are fewer than
 * n: so with u < n unshared among the listed, evicting those u is the walk's result exactly (the pool's free lists are heaps by
 * block id, the order of the releases leaves no trace), and the walk's stamps are walked_ns_ = now. u >= n: the walk would stop
 * part way through its rotation; it walks for real. */
bool PrefixCache::fws_try(int64_t n, int64_t* out, bool trim_walk) {
    if (!fws_valid_ || !kv_ || kv_->one_holder_drops() != fws_drops_ || n <= 0) return false;
    /* tp8 loop P96 (lever FWT): a live host tier (reached only under set_walk_skip_mode 2, fws_on) -> each candidate takes the
     * calling walk's branch; without one (mode 1) every branch below is today's (droppable() is false where nothing was copied) */
    const bool keep = tiers_ && tiers_->host_on();
    std::vector<BlockHash> ev;
    std::unordered_set<BlockHash, BlockHashHash> seen;
    for (const BlockHash& h : fws_fresh_) {
        if (!seen.insert(h).second) continue;
        ++fws_n_.listed_checked;
        auto it = map_.find(h);
        if (it == map_.end() || !it->second.in_lru || shared_with_live(it->second)) continue;
        /* tp8 loop P96: trim leaves an unshared entry whose host copy is in flight where it is -- a real walk does that */
        if (trim_walk && keep && demotable_ && !tiers_->droppable(h)) { ++fws_n_.inflight; return false; }
        ev.push_back(h);
        if ((int64_t)ev.size() >= n) return false;
    }
    /* tp8 loop P96: in the order the walk meets them (the list is in lru_seq order); mode 1 keeps D93's order (no trace there) */
    if (fwt_ && ev.size() > 1)
        std::sort(ev.begin(), ev.end(), [this](const BlockHash& a, const BlockHash& b) {
            return map_.find(a)->second.lru_seq < map_.find(b)->second.lru_seq;
        });
    for (const BlockHash& h : ev) {
        auto it = map_.find(h);
        Entry& e = it->second;
        lru_.erase(e.lru);
        e.in_lru = false;
        release_blocks(e);
        if (tiers_) {
            /* tp8 loop P96: trim drops what it takes (in flight was refused above); evict_lru drops a landed copy, erases the rest */
            if (trim_walk ? (keep && demotable_) : tiers_->droppable(h)) {
                tiers_->drop_commit(h);
                ++stats_.drops;
                ++fws_n_.tier_drops;
                continue;
            }
            tiers_->forget(h);   /* attached with no host room (a pipeline node): bookkeeping, as the walk's */
        }
        ghost_note(h, ev_site_);   /* tp8 loop P82's accounting, as the walks note an eviction (merge of D93 onto P82) */
        map_.erase(it);
        egn_reborn();   /* tp8 loop D98 */
        ++stats_.evictions;
    }
    fws_fresh_.clear();
    walked_ns_ = rad_mono_ns();
    fws_n_.listed_evicted += (int64_t)ev.size();
    ++fws_n_.skips;
    if (kv_->one_holder_drops() != fws_drops_) fws_valid_ = false;   /* not reachable: an unshared entry's blocks were at one */
    *out = (int64_t)ev.size();
    return true;
}

void PrefixCache::fws_record(uint64_t now_ns) {
    fws_valid_ = kv_ != nullptr;
    fws_drops_ = kv_ ? kv_->one_holder_drops() : 0;
    fws_fresh_.clear();
    walked_ns_ = now_ns;
}

std::string PrefixCache::walk_summary() const {
    std::string s = fmt("prefix cache LRU walks (tp8 loop D93 lever FWS, RADIANCE_PC_WALK_SKIP=%d): %lld walks visited %lld entries; "
                        "%lld calls answered without a walk (%lld entries listed since checked, %lld of them evicted)",
                        walk_skip_mode(), (long long)fws_n_.walks, (long long)fws_n_.visited, (long long)fws_n_.skips,
                        (long long)fws_n_.listed_checked, (long long)fws_n_.listed_evicted);
    if (fwt_)   /* tp8 loop P96 */
        s += fmt("; lever FWT (tp8 loop P96, with the host tier %s): %lld of those evictions dropped to the host tier, %lld calls left "
                 "to a trim walk for a host copy in flight", tiers_ && tiers_->host_on() ? "on" : "off",
                 (long long)fws_n_.tier_drops, (long long)fws_n_.inflight);
    return s;
}

int64_t PrefixCache::drop_clean() {
    if (!tiers_ || !kv_) return 0;
    drop_scratch_.clear();
    tiers_->take_clean(&drop_scratch_);
    const uint64_t frees = kv_->seq_frees();
    if (frees != frees_seen_ || released_) {
        frees_seen_ = frees;
        released_ = false;
        for (const BlockHash& h : drop_wait_) {
            auto it = map_.find(h);
            if (it != map_.end()) it->second.drop_wait = false;
        }
        drop_scratch_.insert(drop_scratch_.end(), drop_wait_.begin(), drop_wait_.end());
        drop_wait_.clear();
    }
    int64_t n = 0;
    for (const BlockHash& h : drop_scratch_) {
        auto it = map_.find(h);
        if (it == map_.end()) continue;
        Entry& e = it->second;
        if (!e.in_lru || !tiers_->droppable(h)) continue;
        /* Skip held entries and blocks a running sequence also holds: dropping would free nothing,
         * and the next lookup would restore a second copy beside the one still in VRAM. */
        if (held_.count(h) > 0 || shared_with_live(e)) {
            if (!e.drop_wait) { e.drop_wait = true; drop_wait_.push_back(h); }
            continue;
        }
        release_blocks(e);
        lru_.erase(e.lru);
        e.in_lru = false;
        ++stats_.drops;
        tiers_->drop_commit(h);
        ++n;
    }
    return n;
}

/* The KV manager tracks how many cache-held blocks are at refcount one. One group only: the paged
 * groups share a token axis and an entry is blocks_per_entry() blocks in each, so summing groups
 * would multiply the answer. Off-device entries hold no blocks and count for nothing. */
int64_t PrefixCache::unshared_tokens() const {
    if (!kv_ || groups_.empty() || block_size_ <= 0 || per_.empty() || per_[0] <= 0) return 0;
    return kv_->cache_only_blocks(groups_[0]) * (block_size_ / per_[0]);
}

void PrefixCache::clear() {
    ++gen_;   /* tp8 loop P61 */
    inc_.clear();
    for (auto& kv : map_) {
        if (kv.second.in_lru) release_blocks(kv.second);
        if (tiers_) tiers_->forget(kv.first);
        ++stats_.evictions;
    }
    map_.clear();
    egn_reborn();   /* tp8 loop D98 */
    lru_.clear();
    drop_wait_.clear();
    fws_valid_ = false; fws_fresh_.clear();   /* tp8 loop D93 */
    /* STALESNAP (14.11.2026): the snapshots go with the entries they rest on. A snapshot kept
     * through a reset is still found by its chain key, and a later chain over the same tokens
     * resumes there on whatever rows it now holds: an earlier reply's decode rows, which round
     * differently from the prefill the snapshot was taken after. As release_session: a snapshot
     * handed out or reserved this step stays (its request restores from / saves into the slot). */
    std::vector<BlockHash> keys;
    keys.reserve(ck_by_prefix_.size());
    for (const auto& kvp : ck_by_prefix_)
        if (kvp.second.valid && !handed(kvp.first) && !reserved(kvp.first)) keys.push_back(kvp.first);
    for (const BlockHash& h : keys) {
        auto ck = ck_by_prefix_.find(h);
        const uint64_t session = ck->second.session;
        retire_ckpt(ck);
        unindex_ckpt(session, h);
        ++stats_.ckpt_released;
    }
}

/* tp8 loop D116 (fn4 pc_entry, lever PCE in process; prefix.h) */
int PrefixCache::set_entry_tokens(int64_t tokens, std::string* why) {
    auto no = [&](std::string w) { if (why) *why = std::move(w); return -1; };
    if (!enabled_ || groups_.empty() || block_size_ <= 0 || !kv_) return no("the prefix cache is off");
    const int64_t lcm = entry_lcm();
    const int64_t want = tokens > 0 ? tokens : lcm;
    if (want == block_size_) return 0;
    if (want % lcm != 0 || want > 4096)
        return no(fmt("%lld tokens is not a multiple of the groups' lcm %lld at most 4096", (long long)want, (long long)lcm));
    if (has_linear_ && interval_ % want != 0)
        return no(fmt("%lld tokens does not divide the checkpoint interval %lld", (long long)want, (long long)interval_));
    if (tiers_ && tiers_->host_on()) return no("a host tier is on (its slots are sized by the start's entry)");
    if (!map_.empty() || !inc_.empty() || !ck_by_prefix_.empty() || !overlays_.empty() || !holds_.empty() || !drop_wait_.empty())
        return no(fmt("the cache is not empty after the drop (%zu entries, %zu incremental states, %zu snapshots handed out / reserved, "
                      "%zu overlays, %zu holds)", map_.size(), inc_.size(), ck_by_prefix_.size(), overlays_.size(), holds_.size()));
    std::vector<int32_t> per, eg;
    for (int32_t g : groups_) {
        const KVGroupPlan* p = kv_->plan(g);
        if (!p || p->block_size <= 0 || want % p->block_size != 0)
            return no(fmt("group %d's block does not divide %lld tokens", (int)g, (long long)want));
        per.push_back((int32_t)(want / p->block_size));
        for (int64_t k = 0; k < want / p->block_size; ++k) eg.push_back(g);
    }
    block_size_ = want;
    per_ = std::move(per);
    entry_groups_ = std::move(eg);
    ++gen_;   /* as a reset: an incremental state of an older generation is never resumed */
    fws_valid_ = false; fws_fresh_.clear();
    return 1;
}

std::vector<std::string> PrefixCache::dump_entries() const {   /* tp8 loop P61 */
    std::vector<std::string> out;
    out.reserve(map_.size());
    for (const auto& kv : map_) {
        const Entry& e = kv.second;
        std::string t = fmt("%016llx%016llx b", (unsigned long long)kv.first.hi, (unsigned long long)kv.first.lo);
        for (int32_t b : e.blocks) t += fmt(" %d", b);
        t += " t";
        for (int32_t x : e.tokens) t += fmt(" %d", x);
        t += fmt(" lru %d pin %d dw %d ch %d", (int)e.in_lru, (int)e.pinned, (int)e.drop_wait, (int)e.n_children);
        out.push_back(std::move(t));
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<BlockHash> PrefixCache::lru_order() const {
    return std::vector<BlockHash>(lru_.begin(), lru_.end());
}

/* ------------------------------------------------------------------ checkpoints */

int64_t PrefixCache::next_checkpoint_after(int64_t pos) const {
    if (interval_ <= 0) return -1;
    if (pos < 0) pos = 0;
    return (pos / interval_ + 1) * interval_;
}

std::vector<int64_t> PrefixCache::checkpoints(uint64_t session) const {
    std::vector<int64_t> out;
    auto it = ck_by_session_.find(session);
    if (it == ck_by_session_.end()) return out;
    for (const BlockHash& h : it->second) {
        auto e = ck_by_prefix_.find(h);
        if (e != ck_by_prefix_.end()) out.push_back(e->second.pos);
    }
    std::sort(out.begin(), out.end());
    return out;
}

int64_t PrefixCache::retain(uint64_t session) {
    auto it = ck_by_session_.find(session);
    if (it == ck_by_session_.end()) return 0;

    std::vector<std::pair<int64_t, BlockHash>> all;
    std::vector<BlockHash> kept;
    for (const BlockHash& h : it->second) {
        auto e = ck_by_prefix_.find(h);
        if (e == ck_by_prefix_.end()) continue;
        all.push_back({e->second.pos, h});
    }
    std::sort(all.begin(), all.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<int64_t> pos;
    for (const auto& a : all) pos.push_back(a.first);
    std::vector<int64_t> keep;
    active_policy().select(pos, &keep);   /* tp8 loop P82: fn4 pc_keep % 4 may choose another */
    /* A policy may return its keep set in any order; the lookup below needs it sorted. */
    std::sort(keep.begin(), keep.end());
    const uint64_t tip_made = all.empty() ? 0 : ck_by_prefix_.find(all.back().second)->second.made;

    int64_t freed = 0;
    for (const auto& a : all) {
        if (std::binary_search(keep.begin(), keep.end(), a.first)) { kept.push_back(a.second); continue; }
        /* Keep one handed out this step or reserved and not yet committed regardless of policy:
         * its admission restores from the slot ahead of the step, or the step's save lands in it. */
        if (handed(a.second) || reserved(a.second)) { kept.push_back(a.second); continue; }
        auto e = ck_by_prefix_.find(a.second);
        if (e == ck_by_prefix_.end()) continue;
        /* And one a lookup resumed from since the session's tip was written. The policy places
         * its ladder from the tip, but a later turn that resumed below the tip has left this
         * chain there (a rewritten last message), and its next turn most likely resumes there
         * again. */
        if (e->second.resumed > tip_made) { kept.push_back(a.second); continue; }
        RAD_DEBUG("prefix cache: snapshot at %lld of session %llu released by retention '%s' "
                  "(unused for %.1f s)", (long long)e->second.pos,
                  (unsigned long long)e->second.session, active_policy().name(),
                  idle_s(e->second.used_ns));
        ck_ghost_note(e->first, e->second.pos, kPmrSnapRetain);   /* tp8 loop P82 */
        retire_ckpt(e);
        ++freed;
        ++stats_.ckpt_evictions;
        ++stats_.ckpt_retired;
    }
    /* Erase an emptied session. Sessions are request ids, so otherwise the map grows by one key
     * per request that ever checkpointed, and reserve_checkpoint walks every key on each
     * allocation failure. */
    if (kept.empty()) { ck_by_session_.erase(it); return freed; }
    it->second = std::move(kept);
    return freed;
}

int PrefixCache::reserve_checkpoint(uint64_t session, int64_t pos, const BlockHash& prefix,
                                    int32_t* slot_out) {
    if (!enabled_ || !has_linear_) return RAD_E_UNSUPPORTED;
    if (!slot_out) return RAD_E_INVAL;
    /* The key is the chained hash of whole blocks, so `pos` must be on a block boundary. The
     * scheduler places checkpoints on its chunk quantum, a multiple of the block. */
    if (interval_ <= 0 || pos <= 0 || pos % block_size_ != 0) {
        RAD_ERR("checkpoint at %lld is not on a %lld-token block boundary, which the scheduler's "
                "chunk quantum rules out (spec §7.3)",
                (long long)pos, (long long)block_size_);
        return RAD_E_INVAL;
    }
    auto existing = ck_by_prefix_.find(prefix);
    if (existing != ck_by_prefix_.end()) {
        /* tp8 loop D102 UNR3: another request computed this snapshot, and it (with its overlay) rests on that request's copies;
         * a save of this request's state into its slot would rest on this one's. The slot keeps its state (the same chain's). */
        if (unrest_ == 3 && existing->second.owner != session) {
            ++stats_.unr3_refused;
            RAD_DEBUG("prefix cache: no snapshot at %lld for session %llu: request %llu's stays there (tp8 loop D102 UNR3)",
                      (long long)pos, (unsigned long long)session, (unsigned long long)existing->second.owner);
            return RAD_E_FULL;
        }
        /* tp8 loop D103 (fn4 pc_unrest): an overlay left on this snapshot from a UNR3 run before a reset that kept it (handed out /
         * reserved at that step) belongs to the request that computed it: another request's save into this slot leaves the slot
         * resting on the cache's copies (mode 0 / 1's), so the overlay goes now. Never set unless a mode-3 run made one. */
        if (unrest_ != 3 && existing->second.overlay != 0 && existing->second.owner != session)
            unr3_detach(existing->second, prefix);
        /* tp8 loop D98: the slot will hold this request's state (computed over its own path): it owns the snapshot from the commit
         * on, unsealed until its publish */
        if (exact_) existing->second.next_owner = existing->second.owner != session ? session : 0;
        existing->second.used = ++clock_;
        existing->second.used_ns = rad_mono_ns();
        /* Another session's snapshot, this step's save target: retention run by a later
         * reservation in this step places its ladder from THAT session's tip and may not keep
         * this position. Held until the save is committed. */
        if (!reserved(prefix)) reserved_.push_back(prefix);
        *slot_out = existing->second.slot;
        return RAD_OK;
    }

    int32_t slot = -1;
    if (kv_->alloc_checkpoint(&slot) < 0) {
        /* Run retention over every session. Iterate a copy of the keys: retain() erases sessions
         * it empties. */
        std::vector<uint64_t> sessions;
        sessions.reserve(ck_by_session_.size());
        for (const auto& s : ck_by_session_) sessions.push_back(s.first);
        for (uint64_t s : sessions) retain(s);
        if (kv_->alloc_checkpoint(&slot) < 0) {
            /* Evict the least recently used snapshot, where a use is its reservation or a lookup
             * resuming from it, and never one handed out or reserved this step (its admission
             * restores from the slot ahead of the step; the save lands in it after). A tip gets
             * no protection beyond its recency: sessions are request ids, and a client that
             * rewrites its last message leaves one tip per turn that no later turn reaches, while
             * the anchor every turn resumes from is used each turn. */
            const Ckpt* victim = nullptr;
            if (retain_order_ == 0) {
            for (const auto& kvp : ck_by_prefix_) {
                if (handed(kvp.first) || reserved(kvp.first)) continue;
                if (!victim || kvp.second.used < victim->used) victim = &kvp.second;
            }
            } else if (retain_order_ == 1) {
                /* lever DER 1: the session whose newest use is oldest (its demand epoch), then its shallowest snapshot
                 * that may go, its tip only when nothing shallower may */
                std::unordered_map<uint64_t, uint64_t> demand;
                for (const auto& kvp : ck_by_prefix_) {
                    uint64_t& d = demand[kvp.second.session];
                    d = std::max(d, kvp.second.used);
                }
                for (const auto& kvp : ck_by_prefix_) {
                    if (handed(kvp.first) || reserved(kvp.first)) continue;
                    const Ckpt& c = kvp.second;
                    if (!victim) { victim = &c; continue; }
                    const uint64_t dc = demand[c.session], dv = demand[victim->session];
                    if (dc != dv) { if (dc < dv) victim = &c; continue; }
                    if (c.session != victim->session) { if (c.session < victim->session) victim = &c; continue; }
                    if (c.pos < victim->pos) victim = &c;
                }
            } else {
                /* lever DER 2: the least recently used snapshot below its session's tip; a tip only when all left are */
                const Ckpt* tip_victim = nullptr;
                for (const auto& kvp : ck_by_prefix_) {
                    if (handed(kvp.first) || reserved(kvp.first)) continue;
                    const Ckpt& c = kvp.second;
                    const Ckpt*& v = is_tip(c) ? tip_victim : victim;
                    if (!v || c.used < v->used) v = &c;
                }
                if (!victim) victim = tip_victim;
            }
            if (!victim) {
                ++stats_.ckpt_refused;
                RAD_DEBUG("prefix cache: no snapshot at %lld for session %llu: every one of the "
                          "%lld slots was handed out this step or awaits its save", (long long)pos,
                          (unsigned long long)session, (long long)ck_by_prefix_.size());
                return RAD_E_FULL;
            }
            RAD_DEBUG("prefix cache: store full, snapshot at %lld of session %llu (%s) evicted "
                      "as the least recently used, unused for %.1f s", (long long)victim->pos,
                      (unsigned long long)victim->session,
                      is_tip(*victim) ? "its tip" : "below its tip", idle_s(victim->used_ns));
            const BlockHash vh = victim->prefix;
            const uint64_t vs = victim->session;
            ck_ghost_note(vh, victim->pos, kPmrSnapFull);   /* tp8 loop P82 */
            retire_ckpt(ck_by_prefix_.find(vh));
            ++stats_.ckpt_evictions;
            ++stats_.ckpt_lru;
            unindex_ckpt(vs, vh);
            if (kv_->alloc_checkpoint(&slot) < 0) { ++stats_.ckpt_refused; return RAD_E_FULL; }
        }
    }

    Ckpt c;
    c.session = session; c.pos = pos; c.prefix = prefix; c.slot = slot;
    c.owner = session;   /* tp8 loop D98 (read only with RADIANCE_PREFIX_EXACT set) */
    c.used = c.made = ++clock_;
    c.used_ns = rad_mono_ns();
    ck_by_prefix_.emplace(prefix, c);
    ck_by_session_[session].push_back(prefix);
    /* A save target until committed: a lookup's take_over may index it under another session
     * before the save, where retention run by a later reservation in this step would weigh it by
     * that session's ladder. */
    reserved_.push_back(prefix);
    *slot_out = slot;
    return RAD_OK;
}

void PrefixCache::commit_checkpoint(const BlockHash& prefix) {
    /* The save has landed: the slot is a snapshot like any other from here. */
    reserved_.erase(std::remove(reserved_.begin(), reserved_.end(), prefix), reserved_.end());
    auto it = ck_by_prefix_.find(prefix);
    if (it == ck_by_prefix_.end()) return;
    if (unrested(prefix)) {   /* tp8 loop D102 mode 1: its chain's bytes are another publisher's now */
        unrested_.erase(std::remove(unrested_.begin(), unrested_.end(), prefix), unrested_.end());
        const uint64_t sess = it->second.session;
        retire_ckpt(it);
        unindex_ckpt(sess, prefix);
        return;
    }
    /* One that lost its slot since the reservation holds nothing to serve. */
    if (it->second.slot < 0) return;
    if (it->second.next_owner != 0) {   /* tp8 loop D98: another request's state is in the slot now */
        it->second.owner = it->second.next_owner;
        it->second.next_owner = 0;
        it->second.sealed = 0;
        ++egn_n_.reowned;
    }
    it->second.valid = true;
    /* Tell the tiers (for the session view) only now that the slot holds this state. */
    if (tiers_) tiers_->note_snapshot(prefix, it->second.slot, it->second.pos);
}


/* ------------------------------------------------------------------ the linear half of a session */

void PrefixCache::retire_ckpt(std::unordered_map<BlockHash, Ckpt, BlockHashHash>::iterator it) {
    if (it == ck_by_prefix_.end()) return;
    /* The tiers record the slot for the session view and must stop naming it before it is reused. */
    if (tiers_) tiers_->release_snapshot(it->first);
    if (it->second.slot >= 0) kv_->free_checkpoint(it->second.slot);
    unr3_detach(it->second, it->first);   /* tp8 loop D102 UNR3: the last snapshot on an overlay releases its blocks */
    ck_by_prefix_.erase(it);
}

void PrefixCache::begin_step() {
    handed_.clear();
    reserved_.clear();
    /* tp8 loop D102 mode 1: snapshots found unrested while handed out or reserved: their step is over (read, or saved and
     * committed) */
    for (const BlockHash& h : unrested_) {
        auto it = ck_by_prefix_.find(h);
        if (it == ck_by_prefix_.end()) continue;
        if (handed(h)) continue;   /* tp8 loop P67: still pinned past this step (RBG); retired at a later begin_step */
        const uint64_t sess = it->second.session;
        retire_ckpt(it);
        unindex_ckpt(sess, h);
    }
    unrested_.erase(std::remove_if(unrested_.begin(), unrested_.end(),
                                   [&](const BlockHash& h) { return ck_by_prefix_.find(h) == ck_by_prefix_.end(); }),
                    unrested_.end());
}

int64_t PrefixCache::retire_unrested(uint64_t owner, const std::vector<BlockHash>& hs, int64_t kept_b) {
    std::vector<BlockHash> keys;
    for (const auto& kvp : ck_by_prefix_) {
        const Ckpt& c = kvp.second;
        const int64_t p = c.pos;
        if (c.owner != owner || p <= kept_b * block_size_ || p % block_size_ != 0 || p / block_size_ > (int64_t)hs.size() ||
            hs[(size_t)(p / block_size_ - 1)] != kvp.first)
            continue;
        keys.push_back(kvp.first);
    }
    int64_t n = 0;
    for (const BlockHash& k : keys) {
        auto it = ck_by_prefix_.find(k);
        if (it == ck_by_prefix_.end()) continue;
        ++n;
        ++stats_.unrested;
        if (handed(k) || reserved(k)) {   /* in use this step: invalid now, retired when its step is over */
            it->second.valid = false;
            if (!unrested(k)) unrested_.push_back(k);
            continue;
        }
        const uint64_t sess = it->second.session;   /* the index it is under now (take_over may have moved it) */
        retire_ckpt(it);
        unindex_ckpt(sess, k);
    }
    return n;
}

void PrefixCache::unr3_attach(Ckpt& c, const BlockHash& key, uint64_t id) {
    if (c.overlay == id) return;
    auto ov = overlays_.find(id);
    if (ov == overlays_.end()) return;
    unr3_detach(c, key);
    c.overlay = id;
    ov->second.held_by.push_back(key);
    ++stats_.unr3_attached;
}

void PrefixCache::unr3_detach(Ckpt& c, const BlockHash& key) {
    if (c.overlay == 0) return;
    auto ov = overlays_.find(c.overlay);
    c.overlay = 0;
    if (ov == overlays_.end()) return;
    Overlay& o = ov->second;
    o.held_by.erase(std::remove(o.held_by.begin(), o.held_by.end(), key), o.held_by.end());
    if (!o.held_by.empty()) return;
    const size_t W = entry_groups_.size();
    for (size_t i = 0; i < o.blocks.size(); ++i) kv_->release_block(entry_groups_[i % W], o.blocks[i]);
    stats_.unr3_live -= (int64_t)o.at.size();
    stats_.unr3_fresh -= o.fresh;
    overlays_.erase(ov);
}

int64_t PrefixCache::unr3_cap() const {
    if (!kv_ || groups_.empty() || unr3_pct_ <= 0) return 0;
    int64_t entries = INT64_MAX;
    for (size_t i = 0; i < groups_.size(); ++i)
        entries = std::min<int64_t>(entries, kv_->total_blocks(groups_[i]) / std::max<int32_t>(per_[i], 1));
    return entries == INT64_MAX ? 0 : entries * unr3_pct_ / 100;
}

bool PrefixCache::unr3_make_room(int64_t need, uint64_t keep_owner) {
    if (need <= 0) return true;
    const int64_t cap = unr3_cap();
    if (need > cap) return false;
    while (stats_.unr3_fresh + need > cap) {
        /* the overlay whose snapshots were used longest ago, none of them handed out or awaiting its save this step; not this
         * request's own (its snapshots take the new overlay) */
        uint64_t victim = 0, oldest = UINT64_MAX;
        for (const auto& kv : overlays_) {
            const Overlay& o = kv.second;
            if (o.owner == keep_owner || o.fresh <= 0) continue;
            uint64_t last = 0;
            bool busy = false;
            for (const BlockHash& k : o.held_by) {
                if (handed(k) || reserved(k)) { busy = true; break; }
                const auto c = ck_by_prefix_.find(k);
                if (c != ck_by_prefix_.end()) last = std::max(last, c->second.used);
            }
            if (!busy && last < oldest) { oldest = last; victim = kv.first; }
        }
        if (victim == 0) return false;
        const std::vector<BlockHash> keys = overlays_.find(victim)->second.held_by;
        for (const BlockHash& k : keys) {
            auto c = ck_by_prefix_.find(k);
            if (c == ck_by_prefix_.end()) continue;
            const uint64_t sess = c->second.session;
            retire_ckpt(c);
            unindex_ckpt(sess, k);
            ++stats_.unr3_capped;
            ++stats_.ckpt_evictions;
        }
        /* a key no longer in the index would leave the overlay standing: drop it by hand */
        auto left = overlays_.find(victim);
        if (left != overlays_.end()) {
            Ckpt none;
            const std::vector<BlockHash> rest = left->second.held_by;
            for (const BlockHash& k : rest) { none.overlay = victim; unr3_detach(none, k); }
        }
    }
    return true;
}

/* tp8 loop P67 (lever RBG): the snapshot a lookup handed out from `slot`, kept past begin_step until unpin_snapshot. Its hand-out
 * protection (handed()) is what every retirement path checks, so a pin is one more entry handed() sees. */
bool PrefixCache::pin_snapshot(int32_t slot) {
    if (slot < 0) return false;
    for (const auto& kvp : ck_by_prefix_)
        if (kvp.second.valid && kvp.second.slot == slot) {
            pinned_.emplace_back(slot, kvp.first);
            return true;
        }
    return false;
}

void PrefixCache::unpin_snapshot(int32_t slot) {
    for (size_t k = 0; k < pinned_.size(); ++k)
        if (pinned_[k].first == slot) {
            pinned_.erase(pinned_.begin() + (ptrdiff_t)k);
            return;
        }
}

bool PrefixCache::is_tip(const Ckpt& c) const {
    auto s = ck_by_session_.find(c.session);
    if (s == ck_by_session_.end()) return false;
    for (const BlockHash& h : s->second) {
        auto e = ck_by_prefix_.find(h);
        if (e != ck_by_prefix_.end() && e->second.pos > c.pos) return false;
    }
    return true;
}

double PrefixCache::idle_s(uint64_t used_ns) {
    const uint64_t now = rad_mono_ns();
    return now > used_ns ? (double)(now - used_ns) * 1e-9 : 0.0;
}

void PrefixCache::unindex_ckpt(uint64_t session, const BlockHash& key) {
    auto sit = ck_by_session_.find(session);
    if (sit == ck_by_session_.end()) return;
    sit->second.erase(std::remove(sit->second.begin(), sit->second.end(), key), sit->second.end());
    if (sit->second.empty()) ck_by_session_.erase(sit);
}

void PrefixCache::hold(uint64_t req, const std::vector<int32_t>& tokens,
                       const std::vector<MMContentKey>& mm) {
    if (!enabled_ || !tiers_ || tokens.empty() || holds_.count(req)) return;
    const int64_t n_full = ((int64_t)tokens.size() - 1) / block_size_;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);
    std::vector<BlockHash>& mine = holds_[req];
    for (int64_t b = 0; b < n_full; ++b) {
        auto it = map_.find(hs[(size_t)b]);
        if (it == map_.end()) break;
        if (!same_tokens(it->second, tokens.data() + b * block_size_)) break;
        mine.push_back(hs[(size_t)b]);
        ++held_[hs[(size_t)b]];
    }
}

void PrefixCache::release(uint64_t req) {
    auto it = holds_.find(req);
    if (it == holds_.end()) return;
    for (const BlockHash& h : it->second) {
        auto k = held_.find(h);
        if (k != held_.end() && --k->second <= 0) held_.erase(k);
    }
    holds_.erase(it);
    released_ = true;
}

/* ------------------------------------------------------------------ expiry */

int64_t PrefixCache::expire(uint64_t now_ns, uint64_t ttl_ns) {
    if (!enabled_ || ttl_ns == 0 || now_ns <= ttl_ns) return 0;
    const uint64_t cutoff = now_ns - ttl_ns;
    int64_t n = 0;

    /* ---- in VRAM: the LRU is in clock order, so stop at the first entry kept. A block a running
     * sequence also holds stays allocated; that sequence republishes it when it ends. */
    while (!lru_.empty()) {
        const BlockHash h = lru_.front();
        auto it = map_.find(h);
        if (it == map_.end()) { lru_.pop_front(); continue; }
        Entry& e = it->second;
        if (entry_used(e) >= cutoff) break;   /* tp8 loop D93: the walks' stamp */
        if (shared_with_live(e)) ++gen_;   /* tp8 loop P61: a running prompt's entry; its next incremental publish goes whole */
        lru_.pop_front();
        e.in_lru = false;
        release_blocks(e);
        /* The host copy goes with it: an expired entry is not demoted. */
        if (tiers_) tiers_->forget(h);
        map_.erase(it);
        egn_reborn();   /* tp8 loop D98 */
        ++n;
    }

    /* ---- only in host memory: the tiers keep these in clock order too. */
    if (tiers_) {
        std::vector<BlockHash> keys;
        tiers_->expired(cutoff, (size_t)-1, &keys);
        for (const BlockHash& h : keys) {
            tiers_->forget(h);
            auto it = map_.find(h);
            if (it == map_.end() || it->second.in_lru) continue;
            map_.erase(it);
            egn_reborn();   /* tp8 loop D98 */
            ++gen_;   /* tp8 loop P61 */
            ++n;
        }
    }

    /* ---- snapshots: skip uncommitted reservations, ones handed out this step and ones a save
     * is pending on. At most --checkpoint-slots of them, so walk the whole index. */
    std::vector<BlockHash> gone;
    for (const auto& kvp : ck_by_prefix_) {
        const Ckpt& c = kvp.second;
        if (!c.valid || handed(kvp.first) || reserved(kvp.first)) continue;
        auto e = map_.find(kvp.first);
        const uint64_t used = std::max(c.used_ns, e == map_.end() ? 0 : entry_used(e->second));   /* tp8 loop D93 */
        if (used < cutoff) gone.push_back(kvp.first);
    }
    for (const BlockHash& h : gone) {
        auto it = ck_by_prefix_.find(h);
        const uint64_t session = it->second.session;
        retire_ckpt(it);
        unindex_ckpt(session, h);
    }
    stats_.expired += n;
    stats_.ckpt_expired += (int64_t)gone.size();
    return n;
}

/* ------------------------------------------------------------------ release on request */

int PrefixCache::release_session(const std::string& label, uint64_t id, int64_t keep_tokens,
                                 SessionRelease* out) {
    if (!out) return RAD_E_INVAL;
    *out = SessionRelease{};
    if (!enabled_ || !tiers_ || block_size_ <= 0) return RAD_E_UNSUPPORTED;
    if (label.empty() && id == 0) return RAD_E_INVAL;
    if (keep_tokens < 0) return RAD_E_INVAL;

    std::vector<IdleTiers::SessionChain> rows;
    tiers_->find_sessions(label, id, &rows);
    if (rows.empty()) return RAD_E_NOTFOUND;
    std::vector<uint64_t> ids;
    for (const IdleTiers::SessionChain& r : rows) ids.push_back(r.id);

    /* A kept token keeps its whole block: the block holding it is what the next turn hits. */
    const int64_t keep_blocks = (keep_tokens + block_size_ - 1) / block_size_;
    int64_t entry_bytes = 0;
    for (int32_t g : entry_groups_) {
        const KVGroupPlan* p = kv_->plan(g);
        if (p) entry_bytes += p->bytes_per_block;
    }

    for (const IdleTiers::SessionChain& row : rows) {
        const int64_t n = (int64_t)row.chain.size();
        const int64_t shared = tiers_->shared_prefix_blocks(row.chain, ids);
        const int64_t floor = std::max(keep_blocks, shared);
        ++out->sessions;
        out->kept_tokens += std::min(keep_blocks, n) * block_size_;
        out->kept_shared += std::max<int64_t>(0, std::min(shared, n) - keep_blocks);

        /* Tip inwards, as expire() and the host tier's pressure do: what is left is still a
         * prefix a lookup reaches. `live_upto` is one past the deepest block a request kept:
         * the row is cut there, not at the kept prefix, so a later release reaches it. */
        int64_t live_upto = 0;
        for (int64_t b = n - 1; b >= floor; --b) {
            const BlockHash& h = row.chain[(size_t)b];
            auto it = map_.find(h);
            if (it != map_.end()) {
                Entry& e = it->second;
                /* A sequence reads it, or a waiting request restored it and holds it against
                 * drop_clean: releasing would free nothing and lose the entry under them. Its
                 * snapshot stays with it; that request most likely resumes from it. */
                if (e.in_lru && (shared_with_live(e) || held_.count(h) > 0)) {
                    ++out->kept_live;
                    if (live_upto == 0) live_upto = b + 1;
                    continue;
                }
                if (e.in_lru) {
                    lru_.erase(e.lru);
                    e.in_lru = false;
                    release_blocks(e);
                    out->device_bytes += entry_bytes;
                }
                /* The host copy goes with the entry (forget), so count it before. */
                if (tiers_->resident_off_device(h) || tiers_->droppable(h))
                    out->host_bytes += tiers_->entry_bytes();
                tiers_->forget(h);
                map_.erase(it);
                egn_reborn();   /* tp8 loop D98 */
                ++gen_;   /* tp8 loop P61 */
                ++out->entries;
            }
            auto ck = ck_by_prefix_.find(h);
            if (ck != ck_by_prefix_.end() && ck->second.valid && !handed(h) && !reserved(h)) {
                const uint64_t session = ck->second.session;
                retire_ckpt(ck);
                unindex_ckpt(session, h);
                ++out->snapshots;
            }
        }
        const int64_t cut = std::min(n, std::max(keep_blocks, live_upto));
        tiers_->cut_session(row.id, cut, cut * block_size_);
    }
    out->tokens = out->entries * block_size_;
    stats_.released += out->entries;
    stats_.ckpt_released += out->snapshots;
    return RAD_OK;
}
}  /* namespace rad */
