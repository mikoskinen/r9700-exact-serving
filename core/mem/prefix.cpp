/* prefix.cpp -- see prefix.h. */
#include "mem/prefix.h"

#include "mem/kvtier.h"
#include "runtime/fn4_switch.h"

#include <algorithm>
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
    overlays_.clear();
    /* set_policy() may override this afterwards. */
    policy_ = make_checkpoint_policy(cfg.checkpoint_policy, checkpoint_interval);
    policy_->set_floor(drafter_floor_);
    /* qwen4-pck lever PCK (fn4 pc_keep % 4, the DS line's tp8 loop P82 form): the three named policies at the same interval, for
     * a run-time choice; P 0 keeps the one above */
    over_[1] = make_checkpoint_policy("geometric-backoff", checkpoint_interval);
    over_[2] = make_checkpoint_policy("tip-only", checkpoint_interval);
    over_[3] = make_checkpoint_policy("keep-all", checkpoint_interval);
    for (int k = 1; k <= 3; ++k) over_[k]->set_floor(drafter_floor_);
    pck_last_ = 0;
    pck_ = PckStats{};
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
    /* qwen-amd lever PCE (port of tp8 loop D110, ds41-pp-dev 00e089a1; RADIANCE_PREFIX_ENTRY_TOKENS=N at start; unset = the lcm as
     * today): an entry of N tokens, a multiple of the lcm. Qwen's paged groups' lcm is 4 tokens, so a 200k-token prompt is 50k
     * entries and every lookup, touch, publish and close walks them one hash-map entry at a time on the step thread (GO-APP: the
     * host lead before a deep append's first step grows ~17 ms per 100k prompt tokens). A hit with linear state ends on a
     * snapshot, and the scheduler places every snapshot on its chunk quantum (64 on Qwen: intervals of 2,048, lever G / TIF tails
     * on 64-row grids, the resume grid 2,048 + 4,096 k), so N dividing the quantum keeps every snapshot on the entry grid: the same
     * hits (Scheduler::init refuses an N that does not divide its quantum). Evictions and the free reserve move in N-token entries. */
    pce_lcm_ = block_size_;
    if (const char* e = std::getenv("RADIANCE_PREFIX_ENTRY_TOKENS"); e && *e) {
        char* end = nullptr;
        const long long v = std::strtoll(e, &end, 10);
        if (end && !*end && v > block_size_ && v <= 4096 && v % block_size_ == 0) {
            block_size_ = (int64_t)v;
            RAD_INFO("prefix cache: RADIANCE_PREFIX_ENTRY_TOKENS=%lld (lever PCE, port of tp8 loop D110) -- %lld-token entries instead of the "
                     "groups' lcm %lld: %lldx fewer entries to publish, look up, touch and evict", v, (long long)block_size_,
                     (long long)pce_lcm_, (long long)(block_size_ / pce_lcm_));
        } else if (!(end && !*end && v == block_size_)) {
            RAD_WARN("prefix cache: RADIANCE_PREFIX_ENTRY_TOKENS=%s is not taken (a multiple of the groups' lcm %lld above it, at most "
                     "4096): %lld-token entries as today (lever PCE)", e, (long long)block_size_, (long long)block_size_);
        }
    }
    /* qwen-amd lever PCM (RADIANCE_PREFIX_CHAIN_MEMO=<chains>, 1..256; unset / 0 = off, today): chain_all's memo (prefix.h) */
    memo_.clear(); memo_tick_ = 0; memo_ctr_ = MemoCounts{}; memo_cap_ = 0;
    if (const char* e = std::getenv("RADIANCE_PREFIX_CHAIN_MEMO"); e && *e) {
        const long v = std::strtol(e, nullptr, 10);
        if (v > 0) {
            memo_cap_ = (int)std::min<long>(v, 256);
            RAD_INFO("prefix cache: RADIANCE_PREFIX_CHAIN_MEMO=%d (lever PCM) -- the last %d hash chains kept with their tokens: a call "
                     "re-hashes only past the longest equal whole-entry prefix (compared token for token)", memo_cap_, memo_cap_);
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
        if (over_[k]) over_[k]->set_floor(drafter_floor_);   /* qwen4-pck lever PCK: its policies hold the same floor */
}

std::string PrefixCache::report() const { return report_; }

/* ------------------------------------------------------------------ full attention */

std::vector<BlockHash> PrefixCache::chain_all(const std::vector<int32_t>& tokens,
                                              const std::vector<MMContentKey>& mm,
                                              int64_t n_blocks) const {
    std::vector<BlockHash> hs;
    hs.reserve((size_t)std::max<int64_t>(n_blocks, 0));
    BlockHash parent;
    int64_t from = 0;
    /* qwen-amd lever PCM: reuse the longest equal whole-entry prefix of a remembered chain (prefix.h) */
    ChainMemo* best = nullptr;
    const bool memo = memo_cap_ > 0 && mm.empty() && n_blocks > 0 && block_size_ > 0 &&
                      (int64_t)tokens.size() >= n_blocks * block_size_;
    if (memo) {
        ++memo_ctr_.calls;
        const size_t bs = (size_t)block_size_;
        for (ChainMemo& m : memo_) {
            const int64_t lim = std::min<int64_t>(n_blocks, (int64_t)m.hs.size());
            if (lim <= from) continue;
            const int32_t* a = tokens.data();
            const int32_t* b = m.toks.data();
            /* the first entry decides cheaply; then the common token prefix, in whole entries */
            if (std::memcmp(a, b, bs * sizeof(int32_t)) != 0) continue;
            const size_t n = (size_t)lim * bs;
#ifndef RAD_PCM_MUT
            const size_t eq = (size_t)(std::mismatch(a, a + n, b).first - a);
#else       /* the host test's mutation control: reuse without comparing past the first entry */
            const size_t eq = n;
#endif
            const int64_t k = (int64_t)(eq / bs);
            if (k > from) { from = k; best = &m; }
        }
        if (best) {
            hs.assign(best->hs.begin(), best->hs.begin() + from);
            parent = hs.back();
            ++memo_ctr_.hits;
            memo_ctr_.reused += from;
        }
        memo_ctr_.hashed += n_blocks - from;
    }
    for (int64_t b = from; b < n_blocks; ++b) {
        parent = chain_block_hash(parent, tokens.data() + b * block_size_, (int32_t)block_size_,
                                  mm.data(), (int32_t)mm.size(), b * block_size_);
        hs.push_back(parent);
    }
    if (memo) {
        /* remember this chain: over the chain it extended (when this one is at least as long), else in the least recently used
         * slot (or a new one under the cap) */
        ChainMemo* dst = (best && n_blocks >= (int64_t)best->hs.size()) ? best : nullptr;
        if (!dst) {
            if ((int)memo_.size() < memo_cap_) { memo_.emplace_back(); dst = &memo_.back(); }
            else {
                dst = &memo_[0];
                for (ChainMemo& m : memo_) if (m.used < dst->used) dst = &m;
            }
        }
        if (dst != best || (int64_t)dst->hs.size() < n_blocks) {
            dst->toks.assign(tokens.begin(), tokens.begin() + n_blocks * block_size_);
            dst->hs = hs;
        }
        dst->used = ++memo_tick_;
        if ((memo_ctr_.calls & 4095) == 0)
            RAD_INFO("prefix cache: lever PCM: %lld chain calls, %lld reused a remembered chain; entries reused %lld, hashed %lld (%.1f %% "
                     "hashed)", (long long)memo_ctr_.calls, (long long)memo_ctr_.hits, (long long)memo_ctr_.reused,
                     (long long)memo_ctr_.hashed,
                     100.0 * (double)memo_ctr_.hashed / (double)std::max<int64_t>(1, memo_ctr_.hashed + memo_ctr_.reused));
    }
    return hs;
}

/* A snapshot is on the chain when its key equals the chain hash at its position. */
std::unordered_map<BlockHash, PrefixCache::Ckpt, BlockHashHash>::iterator
PrefixCache::deepest_ckpt(const std::vector<BlockHash>& hs, int64_t limit,
                          const std::vector<int64_t>* at,
                          const std::vector<uint64_t>* born, const std::vector<uint64_t>* pm) const {
    auto best = ck_by_prefix_.end();
    for (auto it = ck_by_prefix_.begin(); it != ck_by_prefix_.end(); ++it) {
        const Ckpt& c = it->second;
        /* lever SDT: a disk-resident snapshot (no slot, its copy written) counts unless the caller asked for memory only */
        const bool here = c.slot >= 0 || (disk_ && !sdt_mem_only_ && c.disk >= 0 && !c.writing);
        if (!c.valid || !here || c.pos <= 0 || c.pos > limit || c.pos % block_size_ != 0 ||
            c.pos / block_size_ > (int64_t)hs.size())
            continue;
        /* fn4 resume_cold: only where this prompt's cold prefill starts a chunk (HitCap::resume_at) */
        if (at && !std::binary_search(at->begin(), at->end(), c.pos)) continue;
        if (best != ck_by_prefix_.end() && c.pos <= best->second.pos) continue;
        if (hs[(size_t)(c.pos / block_size_ - 1)] != it->first) continue;
        /* round 56 EGN: not over an entry indexed again since the snapshot's owner published (other bytes) */
        if (born && pm && !egn_ok(c, *born, *pm)) { ++stats_.egn_skipped; continue; }
        best = it;
    }
    return best;
}

/* round 56 EGN (RADIANCE_PREFIX_EXACT bit 1). An unsealed snapshot (its owner has not published since its state was
 * saved) is not checked, as today. An entry an UNR3 overlay of the snapshot supplies is read from the overlay, so its
 * cache copy's age does not matter. */
bool PrefixCache::egn_ok(const Ckpt& c, const std::vector<uint64_t>& born, const std::vector<uint64_t>& pm) const {
    if (!(exact_ & 1) || c.sealed == 0) return true;
    const int64_t n = c.pos / block_size_;
    if (n <= 0) return true;
    if (n > (int64_t)pm.size() || n > (int64_t)born.size()) return false;
    if (pm[(size_t)n - 1] <= c.sealed) return true;
    if (c.overlay == 0) return false;
    const auto ov = overlays_.find(c.overlay);
    if (ov == overlays_.end()) return false;
    const std::vector<int64_t>& oa = ov->second.at;
    for (int64_t b = 0; b < n; ++b)
        if (born[(size_t)b] > c.sealed && !std::binary_search(oa.begin(), oa.end(), b)) return false;
    return true;
}

void PrefixCache::egn_borns(const std::vector<BlockHash>& hs, int64_t n, std::vector<uint64_t>* born,
                            std::vector<uint64_t>* pm) const {
    born->clear();
    pm->clear();
    uint64_t m = 0;
    for (int64_t b = 0; b < n && b < (int64_t)hs.size(); ++b) {
        const auto it = map_.find(hs[(size_t)b]);
        const uint64_t v = it == map_.end() ? UINT64_MAX : it->second.born;
        born->push_back(v);
        m = std::max(m, v);
        pm->push_back(m);
    }
}

void PrefixCache::touch(const BlockHash& h, uint64_t now_ns) const {
    auto it = map_.find(h);
    if (it == map_.end() || !it->second.in_lru) return;
    lru_.splice(lru_.end(), lru_, it->second.lru);
    it->second.used_ns = now_ns;
}

/* ------------------------------------------------------------------ round 65 lever PCW (fn4 pc_walk) */
bool PrefixCache::walk_on() const { return walk_test_ >= 0 ? walk_test_ > 0 : fn4::pc_walk() > 0; }

/* ------------------------------------------------------------------ qwen4-pck lever PCK (fn4 pc_keep % 4) */
int PrefixCache::pck_retention() const { return pck_test_ >= 0 ? pck_test_ : fn4::pc_keep() % 4; }
const CheckpointPolicy& PrefixCache::active_policy() const {
    const int p = pck_retention();
    return p > 0 && over_[p] ? *over_[p] : *policy_;
}

void PrefixCache::touch_kept(Entry* e, uint64_t now_ns) const {
    if (!e || !e->in_lru) return;
    lru_.splice(lru_.end(), lru_, e->lru);
    e->used_ns = now_ns;
}

void PrefixCache::egn_borns_kept(const std::vector<Entry*>& ep, int64_t n, std::vector<uint64_t>* born,
                                 std::vector<uint64_t>* pm) const {
    born->clear();
    pm->clear();
    uint64_t m = 0;
    for (int64_t b = 0; b < n && b < (int64_t)ep.size(); ++b) {
        const uint64_t v = ep[(size_t)b] ? ep[(size_t)b]->born : UINT64_MAX;
        born->push_back(v);
        m = std::max(m, v);
        pm->push_back(m);
    }
}

/* qfn-on-ds lever SRB (Qwen loop round 58): lookup's walk without its effects (prefix.h). */
int64_t PrefixCache::probe(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm) const {
    if (!enabled_ || tokens.empty() || block_size_ <= 0) return 0;
    const int64_t n_full = (int64_t)tokens.size() / block_size_;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);
    int64_t matched = 0;
    for (; matched < n_full; ++matched) {
        const auto it = map_.find(hs[(size_t)matched]);
        if (it == map_.end() || !it->second.in_lru) break;
        if (!same_tokens(it->second, tokens.data() + matched * block_size_)) break;
    }
    if (matched * block_size_ >= (int64_t)tokens.size() && matched > 0) --matched;
    if (!has_linear_) return matched * block_size_;
    const auto b = deepest_ckpt(hs, matched * block_size_);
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

    /* round 56: EGN checks snapshots against the entries' born values; KOW serves a parked request's rejoin */
    const bool egn = (exact_ & 1) && has_linear_;
    const Kept* kp = nullptr;
    if ((exact_ & 2) && session != 0) {
        const auto k = kept_.find(session);
        if (k != kept_.end()) kp = &k->second;
    }
    std::vector<uint64_t>& born = egn_born_;
    std::vector<uint64_t>& pm = egn_pm_;
    born.clear();
    pm.clear();
    /* round 65 PCW (fn4 pc_walk): the walk keeps each entry it finds (nullptr: not indexed) for the touch and the blocks */
    const bool pw = walk_on();
    std::vector<Entry*>& ep = walk_ep_;
    ep.clear();
    int64_t matched = 0;
    bool departed = false;              /* the prompt goes on where nothing is cached */
    for (; matched < n_full; ++matched) {
        auto it = map_.find(hs[(size_t)matched]);
        if (pw) ep.push_back(it == map_.end() ? nullptr : &it->second);
        /* round 57 KOW (bit 2): an entry the parked request keeps its own copy of serves from that copy whether or not the
         * other publisher's entry is still indexed -- evicted, demoted or replaced while the request was parked (engine_e2e
         * round57_kow_...: B's copy evicted after B closed left A's rejoin 0 of 176 tokens and A recomputed) */
        if (kp && (it == map_.end() || !it->second.in_lru) &&
            std::binary_search(kp->at.begin(), kp->at.end(), matched)) {
            born.push_back(0);
            pm.push_back(pm.empty() ? 0 : pm.back());
            ++stats_.kow_unindexed;
            continue;
        }
        if (it == map_.end()) { departed = true; break; }
        /* An off-device entry is not a hit: demotion released its blocks and its recorded ids now
         * belong to other sequences. The prefix stops here (also while a promotion is in flight);
         * the caller may promote and look up again (restorable_from). */
        if (!it->second.in_lru) break;
        if (!same_tokens(it->second, tokens.data() + matched * block_size_)) break;
        if (egn || kp) {
            born.push_back(it->second.born);
            pm.push_back(std::max(pm.empty() ? 0 : pm.back(), it->second.born));
        }
    }

    if (departed && matched > 0) {
        const auto pb = map_.find(hs[(size_t)matched - 1]);   /* a KOW-kept entry may be unindexed (above) */
        if (pb != map_.end() && pb->second.n_children >= 2) hit.branch_at = (int32_t)(matched * block_size_);
    }

    /* KOW: the parked request's state was computed over the bytes the cache held for it at the park (its own, or its kept
     * own copy); the hit stops at the first entry indexed again since (another publisher's bytes) */
    if (kp)
        for (int64_t b = 0; b < matched; ++b) {
            if (born[(size_t)b] <= kp->sealed || std::binary_search(kp->at.begin(), kp->at.end(), b)) continue;
            ++stats_.kow_stopped;
            RAD_INFO("prefix cache: request %llu rejoins no deeper than entry %lld (token %lld): the cache indexed other "
                     "bytes there since its park (KOW)", (unsigned long long)session, (long long)b,
                     (long long)(b * block_size_));
            matched = b;
            break;
        }

    /* Back a full hit off by one entry so one token remains to compute a logit from. */
    if (matched * block_size_ >= (int64_t)tokens.size() && matched > 0) --matched;

    const std::vector<int64_t>* at = cap ? cap->resume_at : nullptr;
    auto deepest = [&](int64_t limit) { return egn ? deepest_ckpt(hs, limit, at, &born, &pm) : deepest_ckpt(hs, limit, at); };
    /* Tokens a hit of `m` blocks lets a sequence skip: all of them, or with recurrent state only
     * up to the deepest checkpoint (Scheduler::admit_one resumes there). */
    auto reusable = [&](int64_t m) -> int64_t {
        if (!has_linear_) return m * block_size_;
        const auto b = deepest(m * block_size_);
        return b == ck_by_prefix_.end() ? 0 : b->second.pos;
    };
    if (cap && cap->tokens >= 0 && matched > cap->tokens / block_size_) {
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
    if (pw) {
        for (int64_t b = matched - 1; b >= 0; --b) touch_kept(ep[(size_t)b], now);
        stats_.walk_kept += matched;
    } else {
        for (int64_t b = matched - 1; b >= 0; --b) touch(hs[(size_t)b], now);
    }
    if (blocks_out)
        for (int64_t b = 0; b < matched; ++b) {
            const Entry* fe = nullptr;
            if (pw) fe = ep[(size_t)b];
            else {
                const auto f = map_.find(hs[(size_t)b]);
                if (f != map_.end()) fe = &f->second;
            }
            if (!fe || !fe->in_lru) {
                /* round 57 KOW: an unindexed entry inside the hit is a kept one (the walk above); its own copy */
                const size_t W = entry_groups_.size();
                const size_t i = (size_t)(std::lower_bound(kp->at.begin(), kp->at.end(), b) - kp->at.begin());
                for (size_t k = 0, g = 0; g < groups_.size(); ++g)
                    for (int32_t j = 0; j < per_[g]; ++j, ++k)
                        (*blocks_out)[g].push_back(kp->blocks[i * W + k]);
                continue;
            }
            const Entry& e = *fe;
            for (size_t k = 0, g = 0; g < groups_.size(); ++g)
                for (int32_t j = 0; j < per_[g]; ++j, ++k)
                    (*blocks_out)[g].push_back(e.blocks[k]);
        }
    /* KOW: the parked request's own copies of the entries the cache keeps another copy of */
    if (kp && blocks_out) {
        const size_t W = entry_groups_.size();
        int64_t n = 0;
        for (size_t i = 0; i < kp->at.size(); ++i) {
            const int64_t b = kp->at[i];
            if (b >= matched) break;                                       /* ascending */
            for (size_t k = 0, g = 0; g < groups_.size(); ++g)
                for (int32_t j = 0; j < per_[g]; ++j, ++k)
                    (*blocks_out)[g][(size_t)(b * per_[g] + j)] = kp->blocks[i * W + k];
            ++n;
        }
        stats_.kow_substituted += n;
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
        return hit;
    }
    disk_poll();   /* lever SDT */
    auto best = deepest(hit.n_attn_tokens);
    /* lever SDT: the deepest snapshot is on disk -- read back into a slot where the read pays against the deepest in memory
     * (CkDisk::pays: read time < half the prefill time of the tokens it saves), else the deepest in memory */
    if (best != ck_by_prefix_.end() && best->second.slot < 0) {
        sdt_mem_only_ = true;
        const auto mem = deepest(hit.n_attn_tokens);
        sdt_mem_only_ = false;
        const int64_t mem_pos = mem == ck_by_prefix_.end() ? 0 : mem->second.pos;
        const BlockHash bk = best->first;
        bool got = false;
        if (disk_->pays(best->second.pos - mem_pos, sdt_pf_))
            got = const_cast<PrefixCache*>(this)->sdt_fetch(best->second, bk);
        if (!got) {
            ++stats_.sdt_declined;
            sdt_mem_only_ = true;
            best = deepest(hit.n_attn_tokens);   /* again: a fetch's eviction may have taken the memory one */
            sdt_mem_only_ = false;
        } else {
            best = ck_by_prefix_.find(bk);
        }
    }
    if (best == ck_by_prefix_.end()) {
        ++stats_.ckpt_misses;
        return hit;
    }
    hit.n_linear_tokens = (int32_t)best->second.pos;
    hit.checkpoint_slot = best->second.slot;
    /* UNR3: the snapshot rests on its publisher's own copies of entries the cache keeps another copy of -- the hit adopts
     * those (Scheduler::admit_one adopts up to the snapshot), so it attends the bytes its state was computed from */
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
    if (!enabled_) return RAD_OK;
    if (blocks.size() != groups_.size()) return RAD_E_INVAL;
    if (n_tokens > (int64_t)tokens.size()) return RAD_E_INVAL;

    const int64_t n_full = n_tokens / block_size_;
    if (n_full <= 0) return RAD_OK;
    for (size_t g = 0; g < blocks.size(); ++g)
        if ((int64_t)blocks[g].size() < n_full * per_[g]) return RAD_E_INVAL;

    std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);
    const uint64_t now = rad_mono_ns();
    /* Entries the deepest committed snapshot on this chain rests on: this request's own (its
     * checkpoints commit mid-request, before this publish) or the one it resumed from. */
    int64_t under = 0;
    /* round 56 EGN: not a snapshot resting on an entry indexed again since its owner published (it rests on nothing here) */
    const bool egn = (exact_ & 1) && has_linear_;
    std::vector<uint64_t> born, pm;
    /* round 65 PCW (fn4 pc_walk): each chain entry found once here, its Entry kept for every pass below */
    const bool pw = walk_on();
    std::vector<Entry*>& ep = walk_ep_;
    if (pw) {
        ep.assign((size_t)n_full, nullptr);
        for (int64_t b = 0; b < n_full; ++b) {
            auto f = map_.find(hs[(size_t)b]);
            if (f != map_.end()) ep[(size_t)b] = &f->second;
        }
        stats_.walk_kept += n_full;
    }
    /* the entry at chain index b: kept, or found as today */
    auto entry_at = [&](int64_t b) -> Entry* {
        if (pw) return ep[(size_t)b];
        auto f = map_.find(hs[(size_t)b]);
        return f == map_.end() ? nullptr : &f->second;
    };
    if (egn) {
        if (pw) egn_borns_kept(ep, n_full, &born, &pm);
        else egn_borns(hs, n_full, &born, &pm);
    }
    if (has_linear_) {
        const auto d = egn ? deepest_ckpt(hs, n_full * block_size_, nullptr, &born, &pm) : deepest_ckpt(hs, n_full * block_size_);
        if (d != ck_by_prefix_.end()) under = d->second.pos / block_size_;
    }
    int64_t taken = 0;
    /* qfn-on-ds F72: the first entry below `under` that keeps a copy which is not this request's -- pinned under another
     * publisher's snapshot, or one republish() cannot move (a live sequence reads it, a copy out, off the card). This
     * request's snapshots deeper on the chain were computed from ITS copy, so they go (retire_unrested below). */
    int64_t kept_b = -1;
    /* qfn-on-ds F79 (RADIANCE_PREFIX_UNREST=2): the conflicts on the card before kept_b, compared by their bytes after the
     * walk -- each one's entry, the cache's blocks and this request's, entry-major in entry_groups_ order. */
    std::vector<int64_t> cmp_b;
    std::vector<int32_t> cmp_kept, cmp_own;
    /* qfn-on-ds F81 UNR3 (RADIANCE_PREFIX_UNREST=3): how deep this request's own snapshots on the chain reach (committed or
     * reserved: each rests on its copies below it), and the entries below that whose cached copy is not this request's */
    int64_t cover = 0;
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
    for (int64_t b = 0; b < n_full; ++b) {
        const BlockHash& h = hs[(size_t)b];
        Entry* const ent = entry_at(b);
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
        if (ent && (ent->in_lru || has_linear_)) {
            if (b < under && !ent->pinned && republish(h, *ent, blocks, b, now))
                ++taken;
            else if (unrest_ == 3) {
                /* UNR3: every such entry, kept below as this request's own copy beside the cache's */
                if (b < cover && !(ent->in_lru && holds_own(*ent, blocks, b))) ov_at.push_back(b);
            } else if (unrest_ && b < under && kept_b < 0 && !(ent->in_lru && holds_own(*ent, blocks, b))) {
                /* F79: under mode 2 a copy on the card is compared below; the first one that cannot be is F72's */
                if (unrest_ == 2 && same_bytes_fn && ent->in_lru &&
                    ent->blocks.size() == entry_groups_.size()) {
                    cmp_b.push_back(b);
                    cmp_kept.insert(cmp_kept.end(), ent->blocks.begin(), ent->blocks.end());
                    for (size_t g = 0; g < groups_.size(); ++g)
                        for (int32_t j = 0; j < per_[g]; ++j) cmp_own.push_back(blocks[g][(size_t)(b * per_[g] + j)]);
                } else {
                    kept_b = b;                                            /* F72 */
                }
            }
            continue;                                                      /* touched below */
        }
        if (ent) {
            /* Without snapshots, an off-device entry this request recomputed (a restore that did
             * not fit, or a chain cut short): its blocks become the entry's device copy and the
             * tier copy goes (IdleTiers::rebound). An entry with a promotion in flight is left
             * alone. */
            if (!tiers_ || !tiers_->resident_off_device(h)) continue;
            std::vector<int32_t> mine;
            if (!retain_entry(blocks, b, &mine)) return RAD_E_STATE;
            Entry& e = *ent;
            e.blocks = std::move(mine);
            if (exact_) e.born = ++clock_;                                             /* EGN: other bytes */
            e.used_ns = now;
            lru_.push_back(h);
            e.lru = std::prev(lru_.end());
            e.in_lru = true;
            tiers_->rebound(h, e.blocks, now, b);
            continue;
        }

        Entry e;
        if (!retain_entry(blocks, b, &e.blocks)) return RAD_E_STATE;
        e.tokens.assign(tokens.begin() + b * block_size_,
                        tokens.begin() + (b + 1) * block_size_);
        if (exact_) e.born = ++clock_;                                                 /* EGN */
        e.used_ns = now;
        lru_.push_back(h);
        e.lru = std::prev(lru_.end());
        e.in_lru = true;
        const auto made = map_.emplace(h, std::move(e));
        if (pw) ep[(size_t)b] = &made.first->second;                       /* PCW: kept as it is made */
        if (b > 0) {
            Entry* const p = entry_at(b - 1);
            if (p && p->n_children < 255) ++p->n_children;
        }
    }
    /* Deepest first, as in lookup: the first block ends most recent. */
    if (pw)
        for (int64_t b = n_full - 1; b >= 0; --b) touch_kept(ep[(size_t)b], now);
    else
        for (int64_t b = n_full - 1; b >= 0; --b) touch(hs[(size_t)b], now);
    /* F79: the kept copies on the card that hold this request's bytes are no conflict; the first that differs is kept_b
     * (it lies before any uncomparable one, where the walk stopped collecting). The equal ones are pinned: this request's
     * snapshots rest on bytes equal to them, so no later publisher may replace them (republish skips a pinned entry). */
    if (!cmp_b.empty()) {
        const int64_t n = (int64_t)cmp_b.size();
        const uint64_t t0 = rad_mono_ns();
        int64_t eq = same_bytes_fn(cmp_kept, cmp_own, n);
        const double ms = (double)(rad_mono_ns() - t0) / 1e6;
        eq = std::max<int64_t>(0, std::min<int64_t>(eq, n));
        stats_.unrest_compared += n;
        stats_.unrest_equal += eq;
        if (eq < n) {
            ++stats_.unrest_differ;
            kept_b = cmp_b[(size_t)eq];
        }
        for (int64_t i = 0; i < eq; ++i) {
            auto it = map_.find(hs[(size_t)cmp_b[(size_t)i]]);
            if (it != map_.end()) it->second.pinned = true;
        }
        if (eq < n)
            RAD_INFO("prefix cache: session %llu: %lld of %lld cached entries another publisher keeps hold this request's "
                     "bytes (compared in %.1f ms); entry %lld (token %lld) differs", (unsigned long long)session,
                     (long long)eq, (long long)n, ms, (long long)kept_b, (long long)(kept_b * block_size_));
        else
            RAD_INFO("prefix cache: session %llu: all %lld cached entries another publisher keeps hold this request's "
                     "bytes (compared in %.1f ms): its snapshots stay%s", (unsigned long long)session, (long long)n, ms,
                     kept_b >= 0 ? " up to the first copy that cannot be compared" : "");
    }
    /* UNR3: this request's own blocks of those entries become an overlay its snapshots past the first of them hold; a
     * lookup resuming one of them hands these blocks (lookup). No snapshot to serve: nothing kept. Over the cap, or a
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
                         "copy; this request's own copies stay beside them for %lld of its snapshots (UNR3 overlay, %lld "
                         "entries only it holds; the overlays hold %lld entries, %lld fresh, cap %lld; so far %lld hits resumed "
                         "over an overlay taking %lld entries from it, %lld reservations refused, %lld snapshots capped, %lld "
                         "inserts to F72)",
                         (unsigned long long)session, (long long)n_at, (long long)(first * block_size_), (long long)att,
                         (long long)fresh, (long long)stats_.unr3_live, (long long)stats_.unr3_fresh, (long long)unr3_cap(),
                         (long long)stats_.unr3_resumed, (long long)stats_.unr3_substituted, (long long)stats_.unr3_refused,
                         (long long)stats_.unr3_capped, (long long)stats_.unr3_fallback);
            }
        }
        if (kept_b >= 0)
            RAD_INFO("prefix cache: session %llu: UNR3 overlay of %lld entries (%lld only it holds) not kept past token %lld "
                     "(cap %lld entries, the overlays hold %lld fresh): F72's rule from there",
                     (unsigned long long)session, (long long)ov_at.size(), (long long)fresh,
                     (long long)(kept_b * block_size_), (long long)unr3_cap(), (long long)stats_.unr3_fresh);
    }
    /* F72: no snapshot of this request stays deeper than an entry the cache holds another copy of; nothing then rests on
     * this request's copies past that entry, so they are not pinned below either. */
    if (kept_b >= 0) {
        const int64_t gone = retire_unrested(session, hs, kept_b);
        RAD_INFO("prefix cache: session %llu: entry %lld (token %lld) keeps another publisher's bytes (a snapshot rests on "
                 "them or a live sequence reads them); %lld of this request's snapshots deeper on the chain, computed from "
                 "its own copy, retired", (unsigned long long)session, (long long)kept_b,
                 (long long)(kept_b * block_size_), (long long)gone);
        if (under > kept_b) under = kept_b;
    }
    /* round 56 EGN: this request's snapshots on the chain are sealed now (every entry under them is indexed by here); a
     * snapshot of another request on the chain over an entry indexed again since ITS owner's seal (an entry evicted while
     * it rested there, indexed now by this request) is retired: its state saw other bytes */
    if (egn) {
        const uint64_t seal = ++clock_;
        if (pw) egn_borns_kept(ep, n_full, &born, &pm);   /* PCW: the walk kept every entry it found or made */
        else egn_borns(hs, n_full, &born, &pm);
        std::vector<BlockHash> stale;
        for (auto& kvp : ck_by_prefix_) {
            Ckpt& c = kvp.second;
            const int64_t p = c.pos;
            if (p <= 0 || p % block_size_ != 0 || p / block_size_ > n_full || hs[(size_t)(p / block_size_ - 1)] != kvp.first)
                continue;
            if (c.owner == session) { c.sealed = seal; continue; }
            if (c.next_owner == session) continue;   /* this request's save lands in it (owner at its commit) */
            if (!egn_ok(c, born, pm)) stale.push_back(kvp.first);
        }
        int64_t gone = 0;
        for (const BlockHash& k : stale) {
            auto it = ck_by_prefix_.find(k);
            if (it == ck_by_prefix_.end()) continue;
            ++gone;
            ++stats_.egn_retired;
            if (handed(k) || reserved(k)) {   /* in use this step: invalid now, retired when its step is over */
                it->second.valid = false;
                if (!unrested(k)) unrested_.push_back(k);
                continue;
            }
            const uint64_t sess = it->second.session;
            retire_ckpt(it);
            unindex_ckpt(sess, k);
        }
        if (gone > 0)
            RAD_INFO("prefix cache: session %llu: %lld snapshots of other requests on this chain rest on entries indexed "
                     "again since their owners published (evicted under them, this request's bytes now): retired (EGN; %lld "
                     "so far, %lld passed over by lookups)", (unsigned long long)session, (long long)gone,
                     (long long)stats_.egn_retired, (long long)stats_.egn_skipped);
    }
    /* The snapshot rests on what the cache now holds wherever that is this request's own copy
     * (published, adopted or taken over above); those bytes stay from here on. */
    for (int64_t b = 0; b < under; ++b) {
        Entry* const e = entry_at(b);
        if (!e || e->pinned || !e->in_lru) continue;
        if (holds_own(*e, blocks, b)) e->pinned = true;
    }
    if (taken > 0) {
        stats_.republished += taken;
        RAD_INFO("prefix cache: session %llu: %lld cached entries (%lld tokens) take a later "
                 "publisher's bytes, this request's, which its snapshots rest on; no snapshot "
                 "rested on the copy they replace", (unsigned long long)session, (long long)taken,
                 (long long)(taken * block_size_));
    }

    /* The tiers learn the chain only here: insert() is the one call that knows a chain was
     * completed, and the only place every entry's block ids are in hand.
     *
     * The ids come from the map, not from `blocks`. For an entry that already existed the loop
     * above kept the cache's blocks, and `blocks` belongs to a sequence about to be freed; the
     * tiers would copy from blocks reassigned to another sequence. */
    if (tiers_ && demotable_) {
        for (int64_t b = 0; b < n_full; ++b) {
            Entry* const e = entry_at(b);
            if (!e) continue;
            tiers_->note_used(hs[(size_t)b], e->blocks, now, b);
        }
    }
    /* The session index names no blocks, so it is kept with or without a host copy. */
    if (tiers_) tiers_->note_session(session, hs, n_tokens, now, label);

    take_over(session, hs, n_full * block_size_);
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
    for (size_t k = 0; k < entry_groups_.size(); ++k)
        kv_->cache_reserved_block(entry_groups_[k], blocks[k]);
    if (!e.in_lru) {
        /* A restore is a use: a request is about to hit it. */
        e.used_ns = rad_mono_ns();
        lru_.push_back(key);
        e.lru = std::prev(lru_.end());
        e.in_lru = true;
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
    }
    e.blocks = std::move(mine);
    if (exact_) e.born = ++clock_;                                                     /* EGN: the publisher's bytes from here */
    e.used_ns = now_ns;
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
    /* One pass over the list as it was on entry. An entry a live sequence also holds is in use:
     * it moves to the back, stamped, so the list stays in clock order and the next call does not
     * walk the same shared run. */
    const uint64_t now = rad_mono_ns();
    for (int64_t seen = (int64_t)lru_.size(); done < n && seen > 0 && !lru_.empty(); --seen) {
        const BlockHash h = lru_.front();
        auto it = map_.find(h);
        if (it == map_.end()) { lru_.pop_front(); continue; }
        Entry& e = it->second;
        if (shared_with_live(e)) {
            lru_.splice(lru_.end(), lru_, lru_.begin());
            e.used_ns = now;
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
        map_.erase(it);
        ++done;
        ++stats_.evictions;
    }
    return done;
}

int64_t PrefixCache::trim(int64_t n_entries) { return trim_sparing(n_entries, nullptr); }

int64_t PrefixCache::trim_sparing(int64_t n_entries,
                                  const std::unordered_set<BlockHash, BlockHashHash>* spare) {
    /* Tiers attached but off count as no tiers: no copy will ever land, so do not wait for one. */
    const bool keep = tiers_ && tiers_->host_on();
    const uint64_t now = rad_mono_ns();
    int64_t done = 0;
    auto it = lru_.begin();
    for (int64_t seen = (int64_t)lru_.size(); it != lru_.end() && done < n_entries && seen > 0;
         --seen) {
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
            it = next;
            continue;
        }
        /* Skip an entry whose copy is still in flight; one the tier cannot hold never gets a copy. */
        if (keep && demotable_ && !tiers_->droppable(h)) { ++it; continue; }
        it = lru_.erase(it);
        e.in_lru = false;
        release_blocks(e);
        if (keep && demotable_) {
            tiers_->drop_commit(h);
            ++stats_.drops;
        } else {
            if (tiers_) tiers_->forget(h);
            map_.erase(m);
            ++stats_.evictions;
        }
        ++done;
    }
    return done;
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
    for (auto& kv : map_) {
        if (kv.second.in_lru) release_blocks(kv.second);
        if (tiers_) tiers_->forget(kv.first);
        ++stats_.evictions;
    }
    map_.clear();
    lru_.clear();
    drop_wait_.clear();
    /* KOW: a parked request's kept copies go too (its rejoin then finds no hit and recomputes) */
    while (!kept_.empty()) drop_kept(kept_.begin()->first);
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
    const CheckpointPolicy& pol = active_policy();   /* qwen4-pck lever PCK: fn4 pc_keep % 4, 0 = the start's (policy_) */
    pol.select(pos, &keep);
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
                  (unsigned long long)e->second.session, pol.name(),
                  idle_s(e->second.used_ns));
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
    disk_poll();
    auto existing = ck_by_prefix_.find(prefix);
    /* lever SDT: a disk-resident record (no slot) is retired and reserved afresh; one whose slot is being written to disk
     * refuses the re-reservation (its save would change the bytes under the writer) */
    if (existing != ck_by_prefix_.end() && existing->second.slot < 0 && existing->second.disk >= 0) {
        const uint64_t sess = existing->second.session;
        retire_ckpt(existing);
        unindex_ckpt(sess, prefix);
        existing = ck_by_prefix_.end();
    }
    if (existing != ck_by_prefix_.end() && existing->second.writing) {
        ++stats_.sdt_busy;
        return RAD_E_FULL;
    }
    if (existing != ck_by_prefix_.end()) {
        /* UNR3: another request computed this snapshot, and it (with its overlay) rests on that request's copies; a save
         * of this request's state into its slot would rest on this one's. The slot keeps its state (the same chain's). */
        if (unrest_ == 3 && existing->second.owner != session) {
            ++stats_.unr3_refused;
            RAD_DEBUG("prefix cache: no snapshot at %lld for session %llu: request %llu's stays there (UNR3)",
                      (long long)pos, (unsigned long long)session, (unsigned long long)existing->second.owner);
            return RAD_E_FULL;
        }
        /* round 56 EGN: the slot will hold this request's state (computed over its own bytes): it owns the snapshot from
         * the commit on, unsealed until its publish */
        existing->second.next_owner = (exact_ & 1) && existing->second.owner != session ? session : 0;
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
        if (!evict_one_slot()) {
            ++stats_.ckpt_refused;
            RAD_DEBUG("prefix cache: no snapshot at %lld for session %llu: every one of the %lld slots was handed out "
                      "this step, awaits its save or is being written", (long long)pos, (unsigned long long)session,
                      (long long)ck_by_prefix_.size());
            return RAD_E_FULL;
        }
        if (kv_->alloc_checkpoint(&slot) < 0) { ++stats_.ckpt_refused; return RAD_E_FULL; }
    }

    Ckpt c;
    c.session = session; c.owner = session; c.pos = pos; c.prefix = prefix; c.slot = slot;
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

/* The full store's victim by the retain order (0 LRU, DER 1, DER 2) among the snapshots `may_go` admits; nullptr if none. */
template <class Ok>
const PrefixCache::Ckpt* PrefixCache::pick_victim(Ok may_go) const {
    const Ckpt* victim = nullptr;
    if (retain_order_ == 0) {
        for (const auto& kvp : ck_by_prefix_) {
            if (!may_go(kvp)) continue;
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
            if (!may_go(kvp)) continue;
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
            if (!may_go(kvp)) continue;
            const Ckpt& c = kvp.second;
            const Ckpt*& v = is_tip(c) ? tip_victim : victim;
            if (!v || c.used < v->used) v = &c;
        }
        if (!victim) victim = tip_victim;
    }
    return victim;
}

/* qwen4-pck lever PCK: one retention run at a full store under P > 0 -- its counters, the line that says the lever engaged (once a
 * change of P), and the run's line (the first 16 runs, then every 64th): sessions, snapshots before -> after, and the most one
 * session holds with its deepest tip. Host time: a walk of the sessions' lists (the run itself already sorted each). */
void PrefixCache::pck_note_run(int p, int64_t sessions, int64_t before) {
    const int64_t after = (int64_t)ck_by_prefix_.size();
    int64_t most = 0, tip = 0;
    for (const auto& s : ck_by_session_) {
        int64_t deepest = 0;
        for (const BlockHash& h : s.second) {
            auto e = ck_by_prefix_.find(h);
            if (e != ck_by_prefix_.end()) deepest = std::max(deepest, e->second.pos);
        }
        const int64_t n = (int64_t)s.second.size();
        if (n > most || (n == most && deepest > tip)) { most = n; tip = deepest; }
    }
    ++pck_.runs;
    pck_.examined += before;
    pck_.freed += std::max<int64_t>(0, before - after);
    pck_.last_held = most;
    pck_.last_tip = tip;
    if (most > pck_.most_held || (most == pck_.most_held && tip > pck_.most_tip)) { pck_.most_held = most; pck_.most_tip = tip; }
    if (p != pck_last_)
        RAD_INFO("prefix cache: lever PCK (fn4 pc_keep %% 4 = %d, the DS line's P82 retention part): a full store's retention is "
                 "'%s' (the start's '%s'); under --prefix-resume exact it moves which snapshot a hit resumes from, never an "
                 "answer's byte", p, active_policy().name(), policy_->name());
    pck_last_ = p;
    if (pck_.runs <= 16 || pck_.runs % 64 == 0)
        RAD_INFO("prefix cache: lever PCK retention run %lld ('%s' at a full store of %lld slots): %lld sessions, snapshots %lld -> "
                 "%lld; the most one session holds: %lld (tip at %lld); runs so far freed %lld of %lld examined",
                 (long long)pck_.runs, active_policy().name(), (long long)kv_->checkpoint_slots(),
                 (long long)sessions, (long long)before, (long long)after, (long long)most, (long long)tip,
                 (long long)pck_.freed, (long long)pck_.examined);
}

/* The full store's eviction (reserve_checkpoint; lever SDT's fetch too): retention over every session, then, if that freed no
 * slot, one victim by the retain order. A snapshot holding no slot (disk-resident) or whose slot is being written (lever SDT)
 * is no victim. A victim with its disk copy gives up its slot and keeps its record (lever SDT). True when a slot is free. */
bool PrefixCache::evict_one_slot() {
    {
        /* Run retention over every session. Iterate a copy of the keys: retain() erases sessions
         * it empties. */
        std::vector<uint64_t> sessions;
        sessions.reserve(ck_by_session_.size());
        for (const auto& s : ck_by_session_) sessions.push_back(s.first);
        /* qwen4-pck lever PCK: under P > 0 the run is counted and said (its own quantity: what one conversation holds at a full
         * store); P 0 counts nothing and says nothing (today's run) */
        const int pck = pck_retention();
        const int64_t before = pck > 0 ? (int64_t)ck_by_prefix_.size() : 0;
        for (uint64_t s : sessions) retain(s);
        if (pck > 0) pck_note_run(pck, (int64_t)sessions.size(), before);
        else pck_last_ = 0;
        if (kv_->free_checkpoint_slots() > 0) return true;
    }
    /* Evict the least recently used snapshot, where a use is its reservation or a lookup
     * resuming from it, and never one handed out or reserved this step (its admission
     * restores from the slot ahead of the step; the save lands in it after). A tip gets
     * no protection beyond its recency: sessions are request ids, and a client that
     * rewrites its last message leaves one tip per turn that no later turn reaches, while
     * the anchor every turn resumes from is used each turn. */
    auto may_go = [&](const std::pair<const BlockHash, Ckpt>& kvp) {
        return !handed(kvp.first) && !reserved(kvp.first) && kvp.second.slot >= 0 && !kvp.second.writing;
    };
    const Ckpt* victim = nullptr;
    /* Q156 write-back: a victim whose copy is on disk first (its slot goes, nothing is lost) */
    if (disk_ && wb_lwm_ > 0)
        victim = pick_victim([&](const std::pair<const BlockHash, Ckpt>& kvp) { return may_go(kvp) && kvp.second.disk >= 0; });
    if (!victim) victim = pick_victim(may_go);
    if (!victim) return false;
    if (disk_ && wb_lwm_ > 0 && victim->disk < 0) ++stats_.sdt_wb_late;
    RAD_DEBUG("prefix cache: store full, snapshot at %lld of session %llu (%s) evicted "
              "as the least recently used, unused for %.1f s", (long long)victim->pos,
              (unsigned long long)victim->session,
              is_tip(*victim) ? "its tip" : "below its tip", idle_s(victim->used_ns));
    const BlockHash vh = victim->prefix;
    const uint64_t vs = victim->session;
    ++stats_.ckpt_evictions;
    ++stats_.ckpt_lru;
    if (!sdt_spill(vh)) {
        retire_ckpt(ck_by_prefix_.find(vh));
        unindex_ckpt(vs, vh);
    }
    return kv_->free_checkpoint_slots() > 0;
}

/* ------------------------------------------------------------------ lever SDT (core/mem/ckdisk.h) */
int PrefixCache::open_disk_tier(const std::string& path, int64_t cap_bytes, double prefill_tok_s) {
    disk_.reset();
    sdt_by_tag_.clear();
    HostArena* a = kv_ ? kv_->checkpoint_store() : nullptr;
    if (!a || !a->enabled() || !has_linear_) return RAD_E_UNSUPPORTED;
    auto d = std::make_unique<CkDisk>();
    const int st = d->open(path, cap_bytes, a->slot_bytes());
    if (st != RAD_OK) return st;
    disk_ = std::move(d);
    if (prefill_tok_s > 0) sdt_pf_ = prefill_tok_s;
    return RAD_OK;
}

void PrefixCache::disk_poll() const {
    if (!disk_) return;
    for (const CkDisk::Done& d : disk_->done()) {
        auto t = sdt_by_tag_.find(d.tag);
        auto it = t == sdt_by_tag_.end() ? ck_by_prefix_.end() : ck_by_prefix_.find(t->second);
        if (it == ck_by_prefix_.end() || it->second.disk != d.ext || it->second.disk_tag != d.tag) {
            /* its record went while it was written: the extent is nobody's */
            if (d.ok) disk_->release(d.ext, d.tag);
            if (t != sdt_by_tag_.end()) sdt_by_tag_.erase(t);
            continue;
        }
        it->second.writing = false;
        if (d.ok) {
            ++stats_.sdt_written;
            if (wb_lwm_ > 0 ? stats_.sdt_written % 64 == 1 : stats_.sdt_written % 256 == 1)
                RAD_INFO("snapshot disk tier (lever SDT%s): %lld written, %lld spilled (slot given up, kept on disk), %lld read "
                         "back, %lld declined by the rule, %lld lost to the ring, %lld re-reservations refused while writing; "
                         "write-back: %lld started, %lld slots given up, %lld kept (used meanwhile), %lld evictions with no "
                         "disk copy", wb_lwm_ > 0 ? " write-back" : "",
                         (long long)stats_.sdt_written, (long long)stats_.sdt_spilled, (long long)stats_.sdt_fetched,
                         (long long)stats_.sdt_declined, (long long)stats_.sdt_lost, (long long)stats_.sdt_busy,
                         (long long)stats_.sdt_wb_started, (long long)stats_.sdt_wb_freed, (long long)stats_.sdt_wb_kept,
                         (long long)stats_.sdt_wb_late);
        } else {
            it->second.disk = -1;
            sdt_by_tag_.erase(t);
        }
    }
}

void PrefixCache::sdt_write(Ckpt& c, const BlockHash& key) {
    HostArena* a = kv_->checkpoint_store();
    if (!disk_ || !a || c.slot < 0 || c.writing || c.disk >= 0 || c.overlay != 0) return;
    const uint64_t tag = sdt_tag(key) ^ ((uint64_t)c.made << 1);
    uint64_t old = 0;
    const int32_t ext = disk_->claim(tag, &old);
    if (ext < 0) return;
    if (old != 0) {   /* the ring's oldest extent: its record loses its disk copy (a disk-only one goes) */
        auto t = sdt_by_tag_.find(old);
        if (t != sdt_by_tag_.end()) {
            auto it = ck_by_prefix_.find(t->second);
            sdt_by_tag_.erase(t);
            if (it != ck_by_prefix_.end() && it->second.disk_tag == old) {
                it->second.disk = -1;
                if (it->second.slot < 0) {
                    const uint64_t sess = it->second.session;
                    const BlockHash h = it->first;
                    retire_ckpt(it);
                    unindex_ckpt(sess, h);
                    ++stats_.sdt_lost;
                }
            }
        }
    }
    c.disk = ext;
    c.disk_tag = tag;
    c.writing = true;
    sdt_by_tag_[tag] = key;
    disk_->write_async(ext, tag, a->at(c.slot));
}

bool PrefixCache::sdt_spill(const BlockHash& key) {
    if (!disk_) return false;
    auto it = ck_by_prefix_.find(key);
    if (it == ck_by_prefix_.end() || it->second.disk < 0 || it->second.writing || it->second.slot < 0) return false;
    if (tiers_) tiers_->release_snapshot(key);
    kv_->free_checkpoint(it->second.slot);
    it->second.slot = -1;
    ++stats_.sdt_spilled;
    return true;
}

/* Q156 write-back. (1) Copies that landed: the snapshot gives up its slot (sdt_spill) unless it was used since its copy began
 * or is handed out / reserved now -- then it keeps the slot and the copy (the next eviction spills it at once). (2) While the
 * store's free slots plus the copies in flight are under the low-water mark: the next victim by the retain order among the
 * valid, settled snapshots that may go (not handed out or reserved this step, not being written, no UNR3 overlay); one with a
 * disk copy gives up its slot now, any other is copied to the ring behind the steps (its slot busy until the copy lands).
 * SETTLED = committed >= kWbSettle steps ago: commit_checkpoint runs when the save is ISSUED (scheduler.cpp, 'issuing the copy
 * is enough' for a restore on the same stream), so the bytes of a snapshot committed this step may still be in flight to the
 * host slot; a later step's pass on the same streams has run behind them. */
void PrefixCache::sdt_wb_step() {
    static constexpr uint64_t kWbSettle = 4;
    disk_poll();
    size_t keep = 0;
    for (size_t i = 0; i < wb_pending_.size(); ++i) {
        const BlockHash k = wb_pending_[i];
        auto it = ck_by_prefix_.find(k);
        if (it == ck_by_prefix_.end() || !it->second.wb) continue;   /* retired meanwhile (or another record now) */
        Ckpt& c = it->second;
        if (c.writing) { wb_pending_[keep++] = k; continue; }
        c.wb = false;
        if (c.disk < 0 || c.slot < 0) continue;                     /* the copy failed, or the slot went already */
        if (c.used == c.wb_used && !handed(k) && !reserved(k)) {
            if (sdt_spill(k)) ++stats_.sdt_wb_freed;
        } else {
            ++stats_.sdt_wb_kept;
        }
    }
    wb_pending_.resize(keep);
    int64_t avail = kv_->free_checkpoint_slots() + (int64_t)wb_pending_.size();
    while (avail < (int64_t)wb_lwm_) {
        const Ckpt* v = pick_victim([&](const std::pair<const BlockHash, Ckpt>& kvp) {
            const Ckpt& c = kvp.second;
            return c.slot >= 0 && !c.writing && c.valid && c.overlay == 0 && step_ >= c.commit_step + kWbSettle &&
                   !handed(kvp.first) && !reserved(kvp.first);
        });
        if (!v) break;
        const BlockHash vh = v->prefix;
        auto it = ck_by_prefix_.find(vh);
        if (it == ck_by_prefix_.end()) break;
        Ckpt& c = it->second;
        if (c.disk >= 0) {   /* its copy is on disk already (read back earlier, or kept): the slot goes now */
            if (!sdt_spill(vh)) break;
            ++stats_.sdt_wb_freed;
            ++avail;
            continue;
        }
        sdt_write(c, vh);
        if (!c.writing) break;   /* every extent is being written: the ring is busy */
        c.wb = true;
        c.wb_used = c.used;
        wb_pending_.push_back(vh);
        ++stats_.sdt_wb_started;
        ++avail;
    }
}

bool PrefixCache::sdt_fetch(Ckpt& c, const BlockHash& key) {
    HostArena* a = kv_->checkpoint_store();
    if (!disk_ || !a || c.slot >= 0 || c.disk < 0 || c.writing) return false;
    int32_t slot = -1;
    if (kv_->alloc_checkpoint(&slot) < 0) {
        if (!evict_one_slot() || kv_->alloc_checkpoint(&slot) < 0) return false;
    }
    if (!disk_->read(c.disk, c.disk_tag, a->at(slot))) {
        kv_->free_checkpoint(slot);
        return false;
    }
    c.slot = slot;
    if (tiers_) tiers_->note_snapshot(key, slot, c.pos);
    ++stats_.sdt_fetched;
    return true;
}

void PrefixCache::commit_checkpoint(const BlockHash& prefix) {
    /* The save has landed: the slot is a snapshot like any other from here. */
    reserved_.erase(std::remove(reserved_.begin(), reserved_.end(), prefix), reserved_.end());
    auto it = ck_by_prefix_.find(prefix);
    if (it == ck_by_prefix_.end()) return;
    if (unrested(prefix)) {   /* F72: its chain's bytes are another publisher's now */
        unrested_.erase(std::remove(unrested_.begin(), unrested_.end(), prefix), unrested_.end());
        const uint64_t sess = it->second.session;
        retire_ckpt(it);
        unindex_ckpt(sess, prefix);
        return;
    }
    /* One that lost its slot since the reservation holds nothing to serve. */
    if (it->second.slot < 0) return;
    if (it->second.next_owner != 0) {   /* round 56 EGN: another request's state is in the slot now */
        it->second.owner = it->second.next_owner;
        it->second.next_owner = 0;
        it->second.sealed = 0;
        ++stats_.egn_reowned;
    }
    it->second.valid = true;
    /* Tell the tiers (for the session view) only now that the slot holds this state. */
    if (tiers_) tiers_->note_snapshot(prefix, it->second.slot, it->second.pos);
    it->second.commit_step = step_;
    if (disk_) {
        /* lever SDT: the slot holds new bytes, so a disk copy of the old ones is stale -- its extent goes back to the ring
         * (Q156; before, the record forgot it while the ring still named its tag: the same tag as the next copy's) */
        if (it->second.disk >= 0 && !it->second.writing) {
            disk_->release(it->second.disk, it->second.disk_tag);
            sdt_by_tag_.erase(it->second.disk_tag);
        }
        it->second.disk = -1;
        /* written through, behind the step (the slot stays busy until the write completes); the write-back form (Q156)
         * copies it when the store lets it go (sdt_wb_step) */
        if (wb_lwm_ <= 0) sdt_write(it->second, prefix);
    }
}


/* ------------------------------------------------------------------ the linear half of a session */

void PrefixCache::begin_step() {
    disk_poll();   /* lever SDT */
    handed_.clear();
    reserved_.clear();
    /* F72: snapshots found unrested while handed out or reserved: their step is over (read, or saved and committed). */
    for (const BlockHash& h : unrested_) {
        auto it = ck_by_prefix_.find(h);
        if (it == ck_by_prefix_.end()) continue;
        const uint64_t sess = it->second.session;
        retire_ckpt(it);
        unindex_ckpt(sess, h);
    }
    unrested_.clear();
    ++step_;
    if (disk_ && wb_lwm_ > 0) sdt_wb_step();   /* Q156: after the last step's hand-outs and reservations are released */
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

void PrefixCache::retire_ckpt(std::unordered_map<BlockHash, Ckpt, BlockHashHash>::iterator it) {
    if (it == ck_by_prefix_.end()) return;
    /* The tiers record the slot for the session view and must stop naming it before it is reused. */
    if (tiers_) tiers_->release_snapshot(it->first);
    /* lever SDT: a written extent goes back to the ring (one being written goes at its completion, disk_poll) */
    if (disk_ && it->second.disk >= 0 && !it->second.writing) {
        disk_->release(it->second.disk, it->second.disk_tag);
        sdt_by_tag_.erase(it->second.disk_tag);
    }
    if (it->second.slot >= 0) kv_->free_checkpoint(it->second.slot);
    unr3_detach(it->second, it->first);   /* UNR3: the last snapshot on an overlay releases its blocks */
    ck_by_prefix_.erase(it);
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
        /* the overlay whose snapshots were used longest ago, none of them handed out or awaiting its save this step;
         * not this request's own (its snapshots take the new overlay) */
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
            none.overlay = victim;
            const std::vector<BlockHash> rest = left->second.held_by;
            for (const BlockHash& k : rest) { none.overlay = victim; unr3_detach(none, k); }
        }
    }
    return true;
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

/* ------------------------------------------------------------------ round 56 KOW: a parked request's own copies */

int64_t PrefixCache::keep_own(uint64_t req, const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm,
                              const std::vector<std::vector<int32_t>>& blocks, int64_t n_tokens) {
    if (!enabled_ || !(exact_ & 2)) return 0;
    drop_kept(req);
    if (blocks.size() != groups_.size()) return RAD_E_INVAL;
    const int64_t n_full = std::min<int64_t>(n_tokens, (int64_t)tokens.size()) / block_size_;
    for (size_t g = 0; g < blocks.size(); ++g)
        if (n_full > 0 && (int64_t)blocks[g].size() < n_full * per_[g]) return RAD_E_INVAL;
    Kept k;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, std::max<int64_t>(n_full, 0));
    for (int64_t b = 0; b < n_full; ++b) {
        const auto it = map_.find(hs[(size_t)b]);
        /* not indexed (the rejoin's hit stops there anyway), or the request's own blocks: nothing to keep */
        if (it == map_.end() || !same_tokens(it->second, tokens.data() + b * block_size_)) continue;
        if (it->second.in_lru && holds_own(it->second, blocks, b)) continue;
        std::vector<int32_t> mine;
        if (!retain_entry(blocks, b, &mine)) {
            const size_t W = entry_groups_.size();
            for (size_t i = 0; i < k.blocks.size(); ++i) kv_->release_block(entry_groups_[i % W], k.blocks[i]);
            return RAD_E_STATE;
        }
        k.at.push_back(b);
        k.blocks.insert(k.blocks.end(), mine.begin(), mine.end());
    }
    k.sealed = ++clock_;
    const int64_t n = (int64_t)k.at.size();
    ++stats_.kow_parks;
    stats_.kow_entries += n;
    if (n > 0)
        RAD_INFO("prefix cache: request %llu parked with %lld of its %lld whole entries kept as its own copy (the cache "
                 "keeps another publisher's there, the first at token %lld; KOW)", (unsigned long long)req, (long long)n,
                 (long long)n_full, (long long)(k.at.front() * block_size_));
    kept_[req] = std::move(k);
    return n;
}

void PrefixCache::drop_kept(uint64_t req) {
    auto it = kept_.find(req);
    if (it == kept_.end()) return;
    const size_t W = entry_groups_.size();
    for (size_t i = 0; i < it->second.blocks.size(); ++i) kv_->release_block(entry_groups_[i % W], it->second.blocks[i]);
    kept_.erase(it);
}

void PrefixCache::release(uint64_t req) {
    drop_kept(req);   /* KOW: a parked request that finished or was cancelled */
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
        if (e.used_ns >= cutoff) break;
        lru_.pop_front();
        e.in_lru = false;
        release_blocks(e);
        /* The host copy goes with it: an expired entry is not demoted. */
        if (tiers_) tiers_->forget(h);
        map_.erase(it);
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
        const uint64_t used = std::max(c.used_ns, e == map_.end() ? 0 : e->second.used_ns);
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
