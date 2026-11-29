/* residency.cpp -- see residency.h. */
#include "kvram/residency.h"

#include "mem/kv.h"
#include "rad_internal.h"

#include <algorithm>
#include <climits>
#include <functional>

namespace rad {

/* A resident slot loses its block: the map entry is cleared by the step's records. */
static inline void demote(std::vector<int32_t>& slot_of, std::vector<int32_t>& blk_of, std::vector<int32_t>& owner,
                          int32_t s) {
    const int32_t b = blk_of[(size_t)s];
    if (b >= 0) slot_of[(size_t)b] = -1;
    blk_of[(size_t)s] = -1;
    owner[(size_t)s] = -1;
}

bool KvramResidency::configure(KVManager& kv0, bool lend, bool follow) {
    g_.clear();
    seqs_.clear();
    idx_seq_.clear();
    idx_free_.clear();
    step_ = 0;
    st_ = KvramStats{};
    lend_ = lend;
    lend_tok_ = 0;
    follow_ = follow;
    any_all_ = false;
    orphan_drop_ = kvram_knobs().orphan_drop && !follow;   /* VRAM audit 26.11. (track K): the planner decides, a follower follows */
    psr_ = kvram_knobs().psr && !follow;                   /* lever PSR (dev1129 KVS): the planner's policy only */
    for (const KVGroupPlan& p : kv0.plans()) {
        if (!p.paged() || !p.host_backed || p.n_blocks <= 0 || p.n_slots <= 0) continue;
        G g;
        g.g = p.index;
        g.n_blocks = p.n_blocks;
        g.n_slots = p.n_slots;
        g.block_bytes = p.bytes_per_block;
        g.slot_of.assign((size_t)p.n_blocks, -1);
        g.blk_of.assign((size_t)p.n_slots, -1);
        g.owner.assign((size_t)p.n_slots, kNone);
        if (!follow_) {   /* VRAM audit 26.11. (track K): a follower takes no slot of its own, so it keeps no free list */
            g.free.resize((size_t)p.n_slots);
            for (int64_t s = 0; s < p.n_slots; ++s) g.free[(size_t)s] = (int32_t)(p.n_slots - 1 - s);   /* slot 0 first */
        }
        if (lend_) std::make_heap(g.free.begin(), g.free.end(), std::greater<int32_t>());   /* lever KSL: lowest first */
        g.bs = p.block_size > 0 ? p.block_size : 1;
        g.all = p.hb_all;   /* KVIX: the strict class */
        if (g.all) {
            g.readers.assign((size_t)p.n_slots, 0);
            st_.ix_slots += p.n_slots;
            any_all_ = true;
        } else {
            st_.slots += p.n_slots;
        }
        g_.push_back(std::move(g));
    }
    /* lever PSG (dev1129 KVS round 2): the planner publishes the latent class's slot tokens to the schedulers' guard; off unless
     * PSR plans here with RADIANCE_KVRAM_PSR_GUARD=1 */
    {
        int64_t tok = INT64_MAX, bs = 1;
        for (const G& g : g_) {
            if (g.all) continue;
            tok = std::min<int64_t>(tok, g.n_slots * g.bs);
            bs = std::max<int64_t>(bs, g.bs);
        }
        kvram_set_psg(psr_ && kvram_knobs().psr_guard && tok != INT64_MAX ? tok : 0, bs);
    }
    kv0.kvram_track_frees(on() && !follow_);   /* its frees are drained here, each step (a follower's never: it plans nothing) */
    return on();
}

/* VRAM audit 26.11. (track K): FOLLOW mode. The device applies a list's clears, then its promotions (exec.h); so does this. */
void KvramResidency::follow(const std::vector<KvramList>& lists) {
    if (!follow_mode()) return;
    ++step_;
    ++st_.steps;
    bool any = false;
    for (const KvramList& L : lists) {
        G* gp = nullptr;
        for (G& x : g_) if (x.g == L.g) { gp = &x; break; }
        if (!gp || L.rec.empty()) continue;
        G& g = *gp;
        any = true;
        for (size_t i = 0; i + 1 < L.rec.size(); i += 2) {
            const int32_t b = L.rec[i];
            if (L.rec[i + 1] >= 0 || b < 0 || b >= g.n_blocks) continue;
            const int32_t sl = g.slot_of[(size_t)b];
            if (sl >= 0) demote(g.slot_of, g.blk_of, g.owner, sl);
            g.slot_of[(size_t)b] = -1;
            ++st_.cleared;
        }
        for (size_t i = 0; i + 1 < L.rec.size(); i += 2) {
            const int32_t b = L.rec[i], s = L.rec[i + 1];
            if (s < 0 || b < 0 || b >= g.n_blocks || s >= g.n_slots) continue;
            if (const int32_t was = g.slot_of[(size_t)b]; was >= 0 && was != s) demote(g.slot_of, g.blk_of, g.owner, was);
            if (const int32_t old = g.blk_of[(size_t)s]; old >= 0 && old != b) g.slot_of[(size_t)old] = -1;
            g.slot_of[(size_t)b] = s;
            g.blk_of[(size_t)s] = b;
            g.owner[(size_t)s] = kOrphan;   /* the leader knows the owner; here it is only "holds a block" */
            note_used(g, s);
            ++st_.promoted;
            st_.promoted_bytes += g.block_bytes;
        }
    }
    if (any) ++st_.applies;
}

int64_t KvramResidency::follow_need(const std::vector<KvramList>& lists) const {
    int64_t need = INT64_MAX;
    for (const KvramList& L : lists) {
        const G* gp = nullptr;
        for (const G& x : g_) if (x.g == L.g) { gp = &x; break; }
        if (!gp) continue;
        int32_t top = -1;
        for (size_t i = 0; i + 1 < L.rec.size(); i += 2) top = std::max(top, L.rec[i + 1]);
        if (top < 0) continue;
        /* slot `top` is below the live mark iff the loan's slots floor(T / bs) <= n_slots - 1 - top */
        const int64_t t = std::max<int64_t>(0, (gp->n_slots - 1 - (int64_t)top) * gp->bs);
        need = std::min(need, t);
    }
    return need;
}

int64_t KvramResidency::follow_differs(int32_t g, const std::vector<int32_t>& res) const {
    for (const G& x : g_) {
        if (x.g != g) continue;
        if ((int64_t)res.size() != x.n_blocks) return x.n_blocks > 0 ? x.n_blocks : 1;
        int64_t d = 0;
        for (int64_t b = 0; b < x.n_blocks; ++b) d += res[(size_t)b] != x.slot_of[(size_t)b];
        return d;
    }
    return 0;
}

void KvramResidency::free_push(G& g, int32_t s) {
    g.free.push_back(s);
    if (lend_) std::push_heap(g.free.begin(), g.free.end(), std::greater<int32_t>());
}

int32_t KvramResidency::free_pop(G& g) {
    if (g.free.empty()) return -1;
    if (!lend_) {
        const int32_t s = g.free.back();
        g.free.pop_back();
        return s;
    }
    /* lever KSL: the lowest free slot, and only below the live mark (above it the slab may hold expert units) */
    if (g.free.front() >= live_slots(g) && lend_mut_ != 1) return -1;
    std::pop_heap(g.free.begin(), g.free.end(), std::greater<int32_t>());
    const int32_t s = g.free.back();
    g.free.pop_back();
    return s;
}

int64_t KvramResidency::lend_ceiling() const {
    if (!lend_on()) return 0;
    int64_t t = INT64_MAX;
    for (const G& g : g_) t = std::min<int64_t>(t, g.n_slots * g.bs);
    return t == INT64_MAX ? 0 : t;
}

int64_t KvramResidency::spare_tokens(int64_t keep) {
    if (!lend_on()) return 0;
    int64_t t = INT64_MAX;
    for (G& g : g_) {
        while (g.hi >= 0 && g.blk_of[(size_t)g.hi] < 0) --g.hi;
        t = std::min<int64_t>(t, (g.n_slots - 1 - (int64_t)g.hi) * g.bs);
    }
    if (t == INT64_MAX) return 0;
    t -= keep > 0 ? keep : 0;
    return t > 0 ? t : 0;
}

int KvramResidency::set_lend(int64_t tokens) {
    if (tokens < 0) tokens = 0;
    if (!lend_on()) return tokens == 0 ? RAD_OK : RAD_E_STATE;
    if (tokens > lend_tok_)
        for (G& g : g_) {
            while (g.hi >= 0 && g.blk_of[(size_t)g.hi] < 0) --g.hi;
            const int64_t slots = std::min<int64_t>(g.n_slots, tokens / g.bs);
            if (g.n_slots - slots <= (int64_t)g.hi) return RAD_E_STATE;   /* a block sits in a slot the loan would take */
        }
    if (tokens != lend_tok_) ++st_.lend_sets;
    lend_tok_ = tokens;
    st_.lend_max_tokens = std::max(st_.lend_max_tokens, tokens);
    return RAD_OK;
}

int32_t KvramResidency::seq_index(uint64_t seq) {
    if (!idx_free_.empty()) {
        const int32_t i = idx_free_.back();
        idx_free_.pop_back();
        idx_seq_[(size_t)i] = seq;
        return i;
    }
    idx_seq_.push_back(seq);
    return (int32_t)idx_seq_.size() - 1;
}

void KvramResidency::emit(std::vector<KvramList>* out, size_t gi, int32_t blk, int32_t slot) {
    KvramList* L = nullptr;
    for (KvramList& l : *out) if (l.g == g_[gi].g) { L = &l; break; }
    if (!L) {
        out->push_back(KvramList{});
        L = &out->back();
        L->g = g_[gi].g;
    }
    /* The device applies a list's clears before its promotions (exec.h), so a block cleared and promoted
     * again in one step ends promoted. The other order never happens: a block promoted in a step is owned
     * by a mandatory sequence (never a victim that step) or promoted after every eviction (step 5). */
    L->rec.push_back(blk);
    L->rec.push_back(slot);
}


void KvramResidency::evict_seq(int32_t idx, std::vector<KvramList>* out) {
    const uint64_t id = (size_t)idx < idx_seq_.size() ? idx_seq_[(size_t)idx] : 0;
    auto it = seqs_.find(id);
    if (it == seqs_.end()) return;
    S& s = it->second;
    for (size_t gi = 0; gi < g_.size(); ++gi) {
        G& g = g_[gi];
        if (g.all) continue;   /* KVIX: the strict class keeps its own pins (ix_take's victims) */
        bool any = false;
        for (int32_t sl : s.owned[gi]) {
            if (g.owner[(size_t)sl] != idx || g.blk_of[(size_t)sl] < 0) continue;
            const int32_t b = g.blk_of[(size_t)sl];
            demote(g.slot_of, g.blk_of, g.owner, sl);
            g.owner[(size_t)sl] = kNone;
            free_push(g, sl);
            emit(out, gi, b, -1);
            ++st_.cleared;
            any = true;
        }
        s.owned[gi].clear();
        s.wm[gi] = 0;
        if (any) ++g.demote_epoch;
    }
    ++st_.evictions;
}

int32_t KvramResidency::take_slot(size_t gi, bool may_evict, const std::vector<char>& keep,
                                  const std::vector<char>& in_step, std::vector<KvramList>* out) {
    G& g = g_[gi];
    for (;;) {
        if (const int32_t s = free_pop(g); s >= 0) return s;
        while (!g.orphans.empty()) {
            const int32_t s = g.orphans.front();
            g.orphans.pop_front();
            if (g.owner[(size_t)s] != kOrphan || g.blk_of[(size_t)s] < 0) continue;   /* taken over or freed since */
            const int32_t b = g.blk_of[(size_t)s];
            demote(g.slot_of, g.blk_of, g.owner, s);
            g.owner[(size_t)s] = kNone;
            emit(out, gi, b, -1);
            ++st_.cleared;
            ++g.demote_epoch;
            return s;
        }
        if (!may_evict) return -1;
        /* lever KSL: lent slots come back before anyone is evicted -- every rank's slab drained to the smaller loan */
        if (lend_ && lend_tok_ > 0 && reclaim_) {
            /* what the walk in progress still needs plus the step, so a long prompt's history takes its slots back in one drain */
            const int64_t want = std::max<int64_t>(0, lend_tok_ - std::max<int64_t>(lend_step_, g.bs) - need_hint_);
            if (reclaim_(want) == RAD_OK) {
                lend_tok_ = want;
                ++st_.lend_reclaims;
                continue;
            }
        }
        /* the victim: not a keep sequence, owning a slot in this group; not in the step first, then the least
         * recently stepped */
        int32_t best = -1;
        bool best_in = true;
        int64_t best_last = INT64_MAX;
        bool best_pf = true;   /* lever PSR: the victim's class (still prefilling) -- ranked first under PSR */
        for (auto& [id, s] : seqs_) {
            (void)id;
            if (s.idx < 0 || ((size_t)s.idx < keep.size() && keep[(size_t)s.idx])) continue;
            bool owns = false;
            for (int32_t sl : s.owned[gi])
                if (g.owner[(size_t)sl] == s.idx) { owns = true; break; }
            if (!owns) continue;
            const bool ins = (size_t)s.idx < in_step.size() && in_step[(size_t)s.idx];
            if (psr_) {   /* lever PSR: (still prefilling, in the step, last stepped) -- the least wins */
                const bool pf = s.last_prompt >= 0 && s.last_prompt == s.last;
                if (best < 0 || (best_pf && !pf) ||
                    (pf == best_pf && ((best_in && !ins) || (ins == best_in && s.last < best_last)))) {
                    best = s.idx;
                    best_in = ins;
                    best_last = s.last;
                    best_pf = pf;
                }
                continue;
            }
            if (best < 0 || (best_in && !ins) || (ins == best_in && s.last < best_last)) {
                best = s.idx;
                best_in = ins;
                best_last = s.last;
            }
        }
        if (best < 0) return -1;
        if (psr_) ++(best_pf ? st_.psr_victims_pf : st_.psr_victims_done);
        evict_seq(best, out);
    }
}

int64_t KvramResidency::promote_walk(size_t gi, S& s, const std::vector<int32_t>& table, int64_t from, bool mandatory,
                                     bool may_evict, int64_t* budget, const std::vector<char>& keep,
                                     const std::vector<char>& in_step, std::vector<KvramList>* out) {
    G& g = g_[gi];
    const int64_t n = (int64_t)table.size();
    for (int64_t i = from; i < n; ++i) {
        const int32_t b = table[(size_t)i];
        if (b < 0 || b >= g.n_blocks) continue;
        int32_t sl = g.slot_of[(size_t)b];
        if (sl >= 0) {
            if (mandatory) {   /* a mandatory sequence takes over what it reads unless another mandatory one owns it */
                const int32_t o = g.owner[(size_t)sl];
                if (o != s.idx && (o < 0 || (size_t)o >= keep.size() || !keep[(size_t)o])) {
                    g.owner[(size_t)sl] = s.idx;
                    s.owned[gi].push_back(sl);
                }
            }
            continue;
        }
        if (budget && *budget < g.block_bytes) return i;
        need_hint_ = mandatory ? (n - i - 1) * g.bs : 0;   /* lever KSL: the rest of this walk, beyond the slot taken now */
        sl = take_slot(gi, may_evict, keep, in_step, out);
        need_hint_ = 0;
        if (sl < 0) {
            if (mandatory) st_.mandatory_short += n - i;
            return i;
        }
        g.slot_of[(size_t)b] = sl;
        g.blk_of[(size_t)sl] = b;
        g.owner[(size_t)sl] = s.idx;
        note_used(g, sl);
        s.owned[gi].push_back(sl);
        emit(out, gi, b, sl);
        ++st_.promoted;
        st_.promoted_bytes += g.block_bytes;
        if (budget) *budget -= g.block_bytes;
    }
    return n;
}

void KvramResidency::drop_seq(uint64_t seq, S& s, std::vector<KvramList>* out) {
    (void)seq;
    /* VRAM audit 26.11. (track K, RADIANCE_KVRAM_ORPHAN_DROP=1): an ended sequence's resident blocks are cleared at once
     * instead of kept as orphans, so its slots go back to the free list (and, in lend mode, to the loan's spare); a later
     * prefix hit on them promotes them again from the mirror. Unset: orphans, as before. */
    const bool drop = orphan_drop_ && out;
    for (size_t gi = 0; gi < g_.size(); ++gi) {
        G& g = g_[gi];
        if (g.all) continue;   /* KVIX: an ended sequence's pins were released at the step's start (plan_step 0) */
        bool any = false;
        for (int32_t sl : s.owned[gi]) {
            if (g.owner[(size_t)sl] != s.idx || g.blk_of[(size_t)sl] < 0) continue;
            if (drop) {
                const int32_t b = g.blk_of[(size_t)sl];
                demote(g.slot_of, g.blk_of, g.owner, sl);
                g.owner[(size_t)sl] = kNone;
                free_push(g, sl);
                emit(out, gi, b, -1);
                ++st_.cleared;
                ++st_.orphans_dropped;
                any = true;
                continue;
            }
            g.owner[(size_t)sl] = kOrphan;
            g.orphans.push_back(sl);
            ++st_.orphaned;
        }
        if (any) ++g.demote_epoch;   /* a block another sequence shares may have left its slot: its next prompt walk re-reads */
    }
    if (s.idx >= 0) {
        idx_seq_[(size_t)s.idx] = 0;
        idx_free_.push_back(s.idx);
    }
}

int KvramResidency::plan_step(KVManager& kv0, const std::vector<KvramEntry>& step, std::vector<KvramList>* out) {
    if (!on() || follow_) return RAD_OK;   /* VRAM audit 26.11. (track K): a follower plans nothing */
    ++step_;
    ++st_.steps;
    const KvramKnobs& k = kvram_knobs();
    /* 0. KVIX: every known sequence's pins against its table now -- an ended one releases them all, a table that shrank (a
     * rollback, a preemption) or whose last entries changed (a copy-on-write) releases the suffix -- so no freed id below is
     * still pinned */
    if (any_all_)
        for (auto& [id, s] : seqs_) {
            const bool live = kv0.has_sequence(id);
            for (size_t gi = 0; gi < g_.size(); ++gi) {
                if (!g_[gi].all || gi >= s.cov.size() || s.cov[gi].empty()) continue;
                if (!live) ix_release(gi, s, 0);
                else ix_check(gi, s, kv0.block_table(id, g_[gi].g));
            }
        }
    /* 1. freed ids: their slots go back, their map entries are cleared before the id is read again */
    for (size_t gi = 0; gi < g_.size(); ++gi) {
        G& g = g_[gi];
        std::vector<int32_t>& fr = kv0.kvram_freed(g.g);
        for (const int32_t b : fr) {
            ++st_.freed;
            if (b < 0 || b >= g.n_blocks) continue;
            const int32_t sl = g.slot_of[(size_t)b];
            if (sl < 0) continue;
            if (g.all) {   /* KVIX: a pinned slot stays pinned (empty) until its pins go; an unpinned one is free at once */
                g.slot_of[(size_t)b] = -1;
                g.blk_of[(size_t)sl] = -1;
                if (g.readers[(size_t)sl] > 0) ++st_.ix_freed_pinned;
                else free_push(g, sl);
                if (k.test_mut != 2) emit(out, gi, b, -1);
                ++st_.ix_cleared;
                continue;
            }
            demote(g.slot_of, g.blk_of, g.owner, sl);
            g.owner[(size_t)sl] = kNone;
            free_push(g, sl);
            if (k.test_mut != 2) emit(out, gi, b, -1);   /* mutation 2 (tests): the clear is skipped */
            ++st_.cleared;
        }
        fr.clear();
    }
    /* 2. sequences that ended: their slots become orphans (the prefix cache may keep the blocks) */
    for (auto it = seqs_.begin(); it != seqs_.end();) {
        if (!kv0.has_sequence(it->first)) {
            drop_seq(it->first, it->second, out);
            it = seqs_.erase(it);
        } else {
            ++it;
        }
    }
    /* 3. the step's sequences */
    std::vector<S*> ss(step.size(), nullptr);
    for (size_t i = 0; i < step.size(); ++i) {
        if (!kv0.has_sequence(step[i].seq)) continue;
        auto it = seqs_.find(step[i].seq);
        if (it == seqs_.end()) {
            S s;
            s.idx = seq_index(step[i].seq);
            s.wm.assign(g_.size(), 0);
            s.wm_epoch.assign(g_.size(), 0);
            s.owned.assign(g_.size(), {});
            s.cov.assign(g_.size(), {});
            it = seqs_.emplace(step[i].seq, std::move(s)).first;
        }
        it->second.last = step_;
        if (step[i].prompt) it->second.last_prompt = step_;   /* lever PSR's victim class */
        ss[i] = &it->second;
    }
    std::vector<char> keep(idx_seq_.size(), 0), in_step(idx_seq_.size(), 0);
    for (size_t i = 0; i < step.size(); ++i) {
        if (!ss[i]) continue;
        in_step[(size_t)ss[i]->idx] = 1;
        if (step[i].prompt) keep[(size_t)ss[i]->idx] = 1;
    }
    /* lever PSR: the step's mandatory need -- its prompt sequences' tokens in the latent class (a group's table times its block
     * size; the largest group's count), and whether a group's tables pass its live slots (the rest would be read in place) */
    if (psr_) {
        int64_t need = 0;
        bool over = false, any = false;
        std::vector<int64_t> blocks(g_.size(), 0);
        for (size_t i = 0; i < step.size(); ++i) {
            if (!ss[i] || !step[i].prompt) continue;
            any = true;
            int64_t tok = 0;
            for (size_t gi = 0; gi < g_.size(); ++gi) {
                if (g_[gi].all) continue;
                const int64_t n = (int64_t)kv0.block_table(step[i].seq, g_[gi].g).size();
                blocks[gi] += n;
                tok = std::max<int64_t>(tok, n * g_[gi].bs);
            }
            need += tok;
        }
        for (size_t gi = 0; gi < g_.size(); ++gi)
            if (!g_[gi].all && blocks[gi] > live_slots(g_[gi])) over = true;
        int64_t nprompt = 0;
        for (size_t i = 0; i < step.size(); ++i) nprompt += ss[i] && step[i].prompt;
        st_.psr_prompt_seqs_max = std::max(st_.psr_prompt_seqs_max, nprompt);
        if (any) ++st_.psr_need_steps;
        if (over) ++st_.psr_over;
        if (over && nprompt >= 2) ++st_.psr_over_multi;
        st_.psr_need_max = std::max(st_.psr_need_max, need);
        static constexpr int64_t kNeedAt[5] = { 524288, 1048576, 1572864, 2097152, 3145728 };
        for (int j = 0; j < 5; ++j) st_.psr_need_over[j] += need > kNeedAt[j];
    }
    /* 4. mandatory: a sequence with prompt rows reads its whole history this pass, in place unless resident */
    for (size_t i = 0; i < step.size(); ++i) {
        if (!ss[i] || !step[i].prompt) continue;
        S& s = *ss[i];
        for (size_t gi = 0; gi < g_.size(); ++gi) {
            if (g_[gi].all) continue;   /* KVIX: below */
            const std::vector<int32_t>& t = kv0.block_table(step[i].seq, g_[gi].g);
            int64_t from = s.wm_epoch[gi] == g_[gi].demote_epoch ? std::min<int64_t>(s.wm[gi], (int64_t)t.size()) : 0;
            s.wm[gi] = promote_walk(gi, s, t, from, true, true, nullptr, keep, in_step, out);
            s.wm_epoch[gi] = g_[gi].demote_epoch;
        }
    }
    /* 4b. KVIX: the strict class -- every sequence of the step, prompt or decode, wholly resident (its own pins; only the
     * pins of sequences not in the step are released for room) */
    if (any_all_)
        for (size_t i = 0; i < step.size(); ++i) {
            if (!ss[i]) continue;
            S& s = *ss[i];
            bool whole = true;
            for (size_t gi = 0; gi < g_.size(); ++gi) {
                if (!g_[gi].all) continue;
                if (!ix_walk(gi, s, kv0.block_table(step[i].seq, g_[gi].g), in_step, out)) whole = false;
            }
            st_.ix_rows += step[i].rows;
            if (!whole) st_.ix_rows_host += step[i].rows;
        }
    /* 5. the rest of the step: tails in batches, a non-resident sequence from free / orphaned slots, a budget a step */
    int64_t budget = k.dec_bytes;
    for (size_t i = 0; i < step.size(); ++i) {
        if (!ss[i] || step[i].prompt) continue;
        S& s = *ss[i];
        bool host = false;
        for (size_t gi = 0; gi < g_.size(); ++gi) {
            if (g_[gi].all) continue;   /* KVIX: 4b */
            const std::vector<int32_t>& t = kv0.block_table(step[i].seq, g_[gi].g);
            const int64_t n = (int64_t)t.size();
            /* a decode sequence's own watermark (an eviction of it resets it; a table that shrank -- a rollback,
             * a preemption -- clamps it): never the group's epoch, which would re-walk every long table after any
             * eviction. A block it shares with an evicted owner is then read in place until its next prompt step. */
            int64_t wm = std::min<int64_t>(s.wm[gi], n);
            if (psr_) {   /* lever PSR: no decode promotion; what its prompt steps left resident stays, the rest reads in place */
                if (n > wm) {
                    ++st_.psr_dec_skipped;
                    host = true;
                }
                s.wm[gi] = wm;
                continue;
            }
            if (n > wm && (n - wm >= k.tail_blocks || wm == 0))
                wm = promote_walk(gi, s, t, wm, false, false, &budget, keep, in_step, out);
            s.wm[gi] = wm;
            /* the host-row share counts a sequence whose blocks are not all resident (the newest < tail ones aside) */
            if (n - wm >= k.tail_blocks || (wm == 0 && n > 0)) host = true;
        }
        st_.dec_rows += step[i].rows;
        if (host) st_.dec_rows_host += step[i].rows;
    }
    if (!out->empty()) ++st_.applies;
    return RAD_OK;
}

/* ------------------------------------------------------------------ KVIX: the strict class (residency.h) */
void KvramResidency::ix_release(size_t gi, S& s, size_t from) {
    G& g = g_[gi];
    std::vector<std::pair<int32_t, int32_t>>& cv = s.cov[gi];
    for (size_t k = from; k < cv.size(); ++k) {
        const int32_t sl = cv[k].second;
        if (sl < 0 || sl >= (int32_t)g.n_slots) continue;
        int32_t& r = g.readers[(size_t)sl];
        if (r <= 0) { r = 0; continue; }   /* never: every pin is released once */
        if (--r > 0) continue;
        --st_.ix_pinned_now;
        if (g.blk_of[(size_t)sl] >= 0) g.idle.push_back(sl);   /* resident, unpinned: reusable, oldest release first */
        else free_push(g, sl);                                 /* its block was freed while pinned: nothing in it */
    }
    if (from < cv.size()) cv.resize(from);
    /* stale idle entries (re-pinned, freed, released twice) are skipped when taken; keep the queue bounded */
    if ((int64_t)g.idle.size() > 2 * g.n_slots + 4096) {
        std::vector<char> seen((size_t)g.n_slots, 0);
        std::deque<int32_t> q;
        for (const int32_t x : g.idle)
            if (g.readers[(size_t)x] == 0 && g.blk_of[(size_t)x] >= 0 && !seen[(size_t)x]) { seen[(size_t)x] = 1; q.push_back(x); }
        g.idle.swap(q);
    }
}

void KvramResidency::ix_check(size_t gi, S& s, const std::vector<int32_t>& table) {
    std::vector<std::pair<int32_t, int32_t>>& cv = s.cov[gi];
    if (cv.size() > table.size()) ix_release(gi, s, table.size());
    /* the last covered entries against the table: a copy-on-write replaces the partial last block in place */
    const size_t k0 = cv.size() > 4 ? cv.size() - 4 : 0;
    for (size_t k = k0; k < cv.size(); ++k)
        if (cv[k].first != table[k]) {
            ix_release(gi, s, k);
            ++st_.ix_rewalks;
            break;
        }
}

int32_t KvramResidency::ix_take(size_t gi, const std::vector<char>& in_step, std::vector<KvramList>* out) {
    G& g = g_[gi];
    for (;;) {
        if (const int32_t s = free_pop(g); s >= 0) return s;
        while (!g.idle.empty()) {
            const int32_t s = g.idle.front();
            g.idle.pop_front();
            if (g.readers[(size_t)s] != 0 || g.blk_of[(size_t)s] < 0) continue;   /* pinned again, or freed, since */
            const int32_t b = g.blk_of[(size_t)s];
            g.slot_of[(size_t)b] = -1;
            g.blk_of[(size_t)s] = -1;
            emit(out, gi, b, -1);
            ++st_.ix_cleared;
            return s;
        }
        /* the pins of a live sequence not in the step, least recently stepped first */
        S* best = nullptr;
        for (auto& [id, s] : seqs_) {
            (void)id;
            if (s.idx < 0 || ((size_t)s.idx < in_step.size() && in_step[(size_t)s.idx])) continue;
            if (gi >= s.cov.size() || s.cov[gi].empty()) continue;
            if (!best || s.last < best->last) best = &s;
        }
        if (!best) return -1;
        ix_release(gi, *best, 0);
        ++st_.ix_unpins;
    }
}

bool KvramResidency::ix_walk(size_t gi, S& s, const std::vector<int32_t>& table, const std::vector<char>& in_step,
                             std::vector<KvramList>* out) {
    G& g = g_[gi];
    std::vector<std::pair<int32_t, int32_t>>& cv = s.cov[gi];
    const int64_t n = (int64_t)table.size();
    if ((int64_t)cv.size() > n) ix_release(gi, s, (size_t)n);   /* (plan_step 0 did this already for a known sequence) */
    for (int64_t i = (int64_t)cv.size(); i < n; ++i) {
        const int32_t b = table[(size_t)i];
        if (b < 0 || b >= g.n_blocks) {
            cv.emplace_back(b, -1);
            continue;
        }
        int32_t sl = g.slot_of[(size_t)b];
        if (sl < 0) {
            sl = ix_take(gi, in_step, out);
            if (sl < 0) {
                st_.ix_short += n - i;
                return false;
            }
            g.slot_of[(size_t)b] = sl;
            g.blk_of[(size_t)sl] = b;
            g.readers[(size_t)sl] = 0;
            g.owner[(size_t)sl] = s.idx;   /* who promoted it (the pins are the readers) */
            note_used(g, sl);
            emit(out, gi, b, sl);
            ++st_.ix_promoted;
            st_.ix_promoted_bytes += g.block_bytes;
        }
        if (g.readers[(size_t)sl] == 0 && ++st_.ix_pinned_now > st_.ix_pinned_max) st_.ix_pinned_max = st_.ix_pinned_now;
        ++g.readers[(size_t)sl];
        cv.emplace_back(b, sl);
    }
    return true;
}

int32_t KvramResidency::slot_of(int32_t g, int32_t b) const {
    for (const G& x : g_)
        if (x.g == g) return b >= 0 && b < x.n_blocks ? x.slot_of[(size_t)b] : -1;
    return -1;
}

std::string KvramResidency::check() const {
    {   /* the pinned-slot count the sizing stat keeps */
        int64_t pinned = 0;
        for (const G& g : g_)
            if (g.all) for (const int32_t r : g.readers) pinned += r > 0;
        if (pinned != st_.ix_pinned_now)
            return fmt("kvix: %lld strict slots pinned, the count says %lld", (long long)pinned, (long long)st_.ix_pinned_now);
    }
    for (size_t gi = 0; gi < g_.size(); ++gi) {
        const G& g = g_[gi];
        if (!g.all) continue;
        /* KVIX: the maps agree, every pin is a live cov entry's, a pinned slot is never free, an unpinned empty slot is */
        std::vector<int32_t> pins((size_t)g.n_slots, 0);
        for (const auto& [id, s] : seqs_) {
            if (gi >= s.cov.size()) continue;
            for (const auto& [b, sl] : s.cov[gi]) {
                if (sl < 0) continue;
                if (sl >= (int32_t)g.n_slots) return fmt("kvix group %d: sequence %llu pins slot %d of %lld", g.g, (unsigned long long)id, sl, (long long)g.n_slots);
                ++pins[(size_t)sl];
                if (g.blk_of[(size_t)sl] >= 0 && g.blk_of[(size_t)sl] != b)
                    return fmt("kvix group %d: sequence %llu pins slot %d for block %d, which holds block %d", g.g, (unsigned long long)id, sl, b,
                               g.blk_of[(size_t)sl]);
            }
        }
        std::vector<char> fr((size_t)g.n_slots, 0);
        for (const int32_t s : g.free) {
            if (s < 0 || s >= g.n_slots) return fmt("kvix group %d: free slot %d out of range", g.g, s);
            if (fr[(size_t)s]) return fmt("kvix group %d: slot %d is free twice", g.g, s);
            fr[(size_t)s] = 1;
        }
        for (int64_t s = 0; s < g.n_slots; ++s) {
            if (pins[(size_t)s] != g.readers[(size_t)s])
                return fmt("kvix group %d: slot %lld has %d pins counted, %d live", g.g, (long long)s, g.readers[(size_t)s], pins[(size_t)s]);
            const int32_t b = g.blk_of[(size_t)s];
            if (b >= 0 && g.slot_of[(size_t)b] != (int32_t)s)
                return fmt("kvix group %d: slot %lld holds block %d, whose map names %d", g.g, (long long)s, b, g.slot_of[(size_t)b]);
            if (fr[(size_t)s] && (b >= 0 || g.readers[(size_t)s] > 0))
                return fmt("kvix group %d: free slot %lld holds block %d / %d pins", g.g, (long long)s, b, g.readers[(size_t)s]);
            if (!fr[(size_t)s] && b < 0 && g.readers[(size_t)s] == 0)
                return fmt("kvix group %d: slot %lld holds nothing, no pin, and is not free", g.g, (long long)s);
        }
        for (int64_t b = 0; b < g.n_blocks; ++b) {
            const int32_t s = g.slot_of[(size_t)b];
            if (s >= 0 && (s >= g.n_slots || g.blk_of[(size_t)s] != b))
                return fmt("kvix group %d: block %lld names slot %d, which holds block %d", g.g, (long long)b, s,
                           s < g.n_slots ? g.blk_of[(size_t)s] : -9);
        }
    }
    for (const G& g : g_) {
        if (g.all) continue;   /* KVIX: above */
        int64_t resident = 0;
        std::vector<char> seen((size_t)g.n_slots, 0);
        for (int64_t b = 0; b < g.n_blocks; ++b) {
            const int32_t s = g.slot_of[(size_t)b];
            if (s < 0) continue;
            if (s >= g.n_slots) return fmt("group %d: block %lld names slot %d of %lld", g.g, (long long)b, s, (long long)g.n_slots);
            if (g.blk_of[(size_t)s] != b)
                return fmt("group %d: block %lld names slot %d, which holds block %d", g.g, (long long)b, s, g.blk_of[(size_t)s]);
            if (g.owner[(size_t)s] == kNone) return fmt("group %d: slot %d holds block %lld and has no owner", g.g, s, (long long)b);
            ++resident;
        }
        for (const int32_t s : g.free) {
            if (s < 0 || s >= g.n_slots) return fmt("group %d: free slot %d out of range", g.g, s);
            if (seen[(size_t)s]) return fmt("group %d: slot %d is free twice", g.g, s);
            seen[(size_t)s] = 1;
            if (g.blk_of[(size_t)s] >= 0) return fmt("group %d: free slot %d holds block %d", g.g, s, g.blk_of[(size_t)s]);
        }
        int64_t held = 0;
        for (int64_t s = 0; s < g.n_slots; ++s) {
            if (g.blk_of[(size_t)s] >= 0) {
                ++held;
                if (g.slot_of[(size_t)g.blk_of[(size_t)s]] != (int32_t)s)
                    return fmt("group %d: slot %lld holds block %d, whose map names %d", g.g, (long long)s,
                               g.blk_of[(size_t)s], g.slot_of[(size_t)g.blk_of[(size_t)s]]);
            } else if (!seen[(size_t)s] && !follow_) {   /* VRAM audit 26.11. (track K): a follower keeps no free list */
                return fmt("group %d: slot %lld holds nothing and is not free", g.g, (long long)s);
            }
        }
        if (held != resident) return fmt("group %d: %lld resident blocks, %lld held slots", g.g, (long long)resident, (long long)held);
        if (lend_) {   /* lever KSL: nothing at or above the live mark holds a block; the free list is a min-heap */
            const int64_t live = live_slots(g);
            for (int64_t s = live; s < g.n_slots; ++s)
                if (g.blk_of[(size_t)s] >= 0)
                    return fmt("group %d: lent slot %lld (live mark %lld) holds block %d", g.g, (long long)s, (long long)live,
                               g.blk_of[(size_t)s]);
            if (!std::is_heap(g.free.begin(), g.free.end(), std::greater<int32_t>()))
                return fmt("group %d: the free slots are not a min-heap", g.g);
            for (int64_t s = (int64_t)g.hi + 1; s < g.n_slots; ++s)
                if (g.blk_of[(size_t)s] >= 0) return fmt("group %d: slot %lld holds a block above the high mark %d", g.g, (long long)s, g.hi);
        }
    }
    return std::string();
}

std::string KvramResidency::stats_text() const {
    int64_t res = 0;
    if (follow_) {   /* VRAM audit 26.11. (track K): a follower's view of the leader's records */
        for (const G& g : g_)
            for (int64_t s = 0; s < g.n_slots; ++s) res += g.blk_of[(size_t)s] >= 0;
        return fmt("follower (the leader's records, RADIANCE_KVRAM_LEND_PAIR=1): %lld steps, %lld with records; promoted %lld blocks "
                   "(%s a rank), cleared %lld; slots %lld, held now %lld",
                   (long long)st_.steps, (long long)st_.applies, (long long)st_.promoted, humanb(st_.promoted_bytes).c_str(),
                   (long long)st_.cleared, (long long)st_.slots, (long long)res) +
               (lend_ ? fmt("; lever KSL: lent now %lld tokens a group (the most %lld, ceiling %lld), %lld mark moves, %lld drains before "
                            "a list (VRAM audit 26.11. track K)",
                            (long long)lend_tok_, (long long)st_.lend_max_tokens, (long long)lend_ceiling(), (long long)st_.lend_sets,
                            (long long)st_.lend_reclaims)
                      : std::string());
    }
    int64_t ix_held = 0, ix_pinned = 0;
    for (const G& g : g_) {
        if (!g.all) { res += g.n_slots - (int64_t)g.free.size(); continue; }
        ix_held += g.n_slots - (int64_t)g.free.size();
        for (const int32_t r : g.readers) ix_pinned += r > 0;
    }
    const std::string kvix = !any_all_ ? std::string()
        : fmt("; KVIX (the strict class): slots %lld, held now %lld (pinned %lld); promoted %lld blocks (%s a rank), cleared %lld, "
              "sequences unpinned for room %lld; step rows %lld, of them %lld (%.2f %%) on a sequence not wholly resident (%lld table "
              "entries left in place); re-walks %lld, freed while pinned %lld",
              (long long)st_.ix_slots, (long long)ix_held, (long long)ix_pinned, (long long)st_.ix_promoted,
              humanb(st_.ix_promoted_bytes).c_str(), (long long)st_.ix_cleared, (long long)st_.ix_unpins, (long long)st_.ix_rows,
              (long long)st_.ix_rows_host, st_.ix_rows > 0 ? 100.0 * (double)st_.ix_rows_host / (double)st_.ix_rows : 0.0,
              (long long)st_.ix_short, (long long)st_.ix_rewalks, (long long)st_.ix_freed_pinned);
    return fmt("%lld steps, %lld with records; promoted %lld blocks (%s a rank), cleared %lld, evictions %lld (sequences), "
               "freed %lld, orphaned %lld; prompt blocks left in place %lld; decode rows %lld, of them %lld (%.1f %%) on "
               "a sequence not wholly resident; slots %lld, held now %lld",
               (long long)st_.steps, (long long)st_.applies, (long long)st_.promoted, humanb(st_.promoted_bytes).c_str(),
               (long long)st_.cleared, (long long)st_.evictions, (long long)st_.freed, (long long)st_.orphaned,
               (long long)st_.mandatory_short, (long long)st_.dec_rows, (long long)st_.dec_rows_host,
               st_.dec_rows > 0 ? 100.0 * (double)st_.dec_rows_host / (double)st_.dec_rows : 0.0,
               (long long)st_.slots, (long long)res) +
           (orphan_drop_ ? fmt("; orphans dropped at their sequence's end %lld blocks (RADIANCE_KVRAM_ORPHAN_DROP=1)",
                                              (long long)st_.orphans_dropped)
                                      : std::string()) +
           (lend_ ? fmt("; lever KSL: lent now %lld tokens a group (the most %lld, ceiling %lld), %lld mark moves, %lld reclaims "
                        "by a prompt (tp8 loop D138)",
                        (long long)lend_tok_, (long long)st_.lend_max_tokens, (long long)lend_ceiling(), (long long)st_.lend_sets,
                        (long long)st_.lend_reclaims)
                  : std::string()) +
           (psr_ ? fmt("; lever PSR (prompt steps only): the largest step's mandatory need %lld tokens, %lld of %lld such steps "
                       "past a group's slots (steps whose need passed 512k / 1M / 1.5M / 2M / 3M tokens: %lld / %lld / %lld / %lld / %lld); "
                       "victims %lld whose prompt was done, %lld still prefilling; decode walks not taken %lld",
                       (long long)st_.psr_need_max, (long long)st_.psr_over, (long long)st_.psr_need_steps,
                       (long long)st_.psr_need_over[0], (long long)st_.psr_need_over[1], (long long)st_.psr_need_over[2],
                       (long long)st_.psr_need_over[3], (long long)st_.psr_need_over[4],
                       (long long)st_.psr_victims_done, (long long)st_.psr_victims_pf, (long long)st_.psr_dec_skipped) +
                   (kvram_psg_tokens() > 0
                        ? fmt("; lever PSG (RADIANCE_KVRAM_PSR_GUARD=1, the guard at %lld tokens): steps past with two or more prompt "
                              "sequences %lld, the most prompt sequences a step %lld",
                              (long long)kvram_psg_tokens(), (long long)st_.psr_over_multi, (long long)st_.psr_prompt_seqs_max)
                        : fmt("; steps past with two or more prompt sequences %lld, the most prompt sequences a step %lld",
                              (long long)st_.psr_over_multi, (long long)st_.psr_prompt_seqs_max)) +
                       (any_all_ ? fmt("; KVIX strict slots pinned at most %lld of %lld", (long long)st_.ix_pinned_max,
                                       (long long)st_.ix_slots)
                                 : std::string())
                 : std::string()) + kvix;
}

}  /* namespace rad */
