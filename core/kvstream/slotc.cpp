/* slotc.cpp -- see slotc.h, which states what a slot holds and why a slot-view pass reads today's bytes. */
#include "kvstream/slotc.h"

#include "device/device.h"
#include "kvstream/bind.h"
#include "kvstream/plan.h"
#include "runtime/ctx.h"
#include "runtime/wtab.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cstdlib>

namespace rad {

namespace {
KVSlotCache* g_cache = nullptr;
/* Builds of at most this many sequences take the slot view (a lone piece's 1; its translated table stays small). */
constexpr int64_t kSlotRows = 4;
/* Staging slots for the translated arrays (pinned, reused behind an event a rank). */
constexpr int kStage = 8;
struct StageBuf {
    int32_t* h = nullptr;
    std::vector<RadEvent> ev;     /* per rank, recorded behind its two uploads */
    std::vector<uint8_t>  live;
};
std::vector<StageBuf> g_stage;
}  /* namespace */

KVSlotCache* kvslot() { return g_cache; }
void kvslot_set(KVSlotCache* c) {
    g_cache = c;
    KVSlotHooks& h = kvslot_hooks();
    h = KVSlotHooks{};
    if (!c) return;
    h.self = c;
    h.group = c->group();
    h.on_build  = [](void* s, const KVSlotBuild& b) { return static_cast<KVSlotCache*>(s)->on_build(b); };
    h.freed     = [](void* s, int32_t g, int32_t blk) { static_cast<KVSlotCache*>(s)->freed(g, blk); };
    h.table_dev = [](void* s, int r) { return static_cast<KVSlotCache*>(s)->table_dev(r); };
}

std::atomic<int>& KVSlotCache::test_mutation() {
    static std::atomic<int> m{0};
    return m;
}

int KVSlotCache::configure(int group, int64_t blocks, int layers, int64_t bb, int64_t bs, int64_t slots,
                           int64_t max_rows, int64_t max_blocks, int64_t max_tok, int mode,
                           const std::vector<KVSlotRankIO>& ranks) {
    if (mode <= 0 || group < 0 || blocks <= 0 || layers <= 0 || bb <= 0 || bs <= 0 || slots <= 0) return RAD_E_INVAL;
    mode_ = mode; group_ = group; nb_ = blocks; L_ = layers; bb_ = bb; bs_ = bs; S_ = slots;
    max_rows_ = std::min<int64_t>(max_rows, kSlotRows); max_blocks_ = max_blocks; max_tok_ = max_tok;
    ranks_ = ranks;
    res_.assign((size_t)nb_, -1);
    dirty_step_.assign((size_t)nb_, -1);
    blk_.assign((size_t)S_, -1);
    valid_.assign((size_t)S_, 0);
    last_use_.assign((size_t)S_, -1);
    pin_until_.assign((size_t)S_, -1);
    need_.assign((size_t)S_, 0);
    prom_stamp_.assign((size_t)S_, 0);
    free_.clear();
    free_.reserve((size_t)S_);
    for (int64_t s = S_ - 1; s >= 0; --s) free_.push_back((int32_t)s);   /* pops ascending */
    d_table_.assign(ranks_.size(), nullptr);
    d_flat_.assign(ranks_.size(), nullptr);
    for (size_t r = 0; r < ranks_.size(); ++r) {
        KVPoolBinding* kb = ranks_[r].kb;
        if (!kb || !kb->has_slots) return RAD_E_STATE;
        d_table_[r] = kb->slot_table;
        d_flat_[r]  = kb->slot_flat;
    }
    /* Host staging: pinned on a card, plain on the host backend (its copies run in order on the worker). */
    const int64_t words = max_rows_ * max_blocks_ + max_tok_;
    g_stage.assign(kStage, StageBuf{});
    for (StageBuf& sb : g_stage) {
        sb.h = (int32_t*)rad_dev_alloc(words * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED);
        if (!sb.h) sb.h = (int32_t*)rad_dev_alloc(words * (int64_t)sizeof(int32_t), RAD_MEM_HOST);
        if (!sb.h) return RAD_E_NOMEM;
        sb.ev.assign(ranks_.size(), nullptr);
        sb.live.assign(ranks_.size(), 0);
        for (size_t r = 0; r < ranks_.size(); ++r) {
            if (rad_dev_set(ranks_[r].device) < 0) return RAD_E_DEVICE;
            if (rad_event_create_as(&sb.ev[r], RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT) < 0) return RAD_E_DEVICE;
        }
    }
    /* form 2's build marks */
    mark_ev_.assign(mode_ == 2 ? kMarks : 0, std::vector<RadEvent>(ranks_.size(), nullptr));
    mark_seq_.assign(mode_ == 2 ? kMarks : 0, -1);
    for (auto& v : mark_ev_)
        for (size_t r = 0; r < ranks_.size(); ++r) {
            if (rad_dev_set(ranks_[r].device) < 0) return RAD_E_DEVICE;
            if (rad_event_create_as(&v[r], RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT) < 0) return RAD_E_DEVICE;
        }
    if (!ranks_.empty()) (void)rad_dev_set(ranks_[0].device);
    build_seq_ = 0; done_seq_ = 0;
    st_ = Stats();
    return RAD_OK;
}

/* Form 2: an event on every rank's stream at this build (behind every pass of every earlier build), and the watermark moved
 * to the newest build whose events have completed on every rank. Never blocks: a mark still pending stays pending. */
void KVSlotCache::note_build_mark() {
    if (mark_ev_.empty()) return;
    /* advance the watermark over completed marks, oldest first */
    for (int k = 0; k < kMarks; ++k) {
        const int32_t sq = mark_seq_[(size_t)k];
        if (sq < 0 || sq <= done_seq_) continue;
        bool all = true;
        for (size_t r = 0; r < ranks_.size() && all; ++r) all = rad_event_query(mark_ev_[(size_t)k][r]) == 1;
        if (all) done_seq_ = std::max(done_seq_, sq);
    }
    const int k = build_seq_ % kMarks;
    /* the slot's previous mark is overwritten: harmless, the watermark only lags */
    bool ok = true;
    for (size_t r = 0; r < ranks_.size() && ok; ++r) {
        if (rad_dev_set(ranks_[r].device) < 0 || rad_event_record(mark_ev_[(size_t)k][r], ranks_[r].stream) < 0) ok = false;
    }
    if (!ranks_.empty()) (void)rad_dev_set(ranks_[0].device);
    mark_seq_[(size_t)k] = ok ? build_seq_ : -1;
}

void KVSlotCache::fini() {
    for (auto& v : mark_ev_) for (RadEvent e : v) if (e) rad_event_destroy(e);
    mark_ev_.clear();
    for (StageBuf& sb : g_stage) {
        for (RadEvent e : sb.ev) if (e) rad_event_destroy(e);
        if (sb.h) rad_dev_free(sb.h, RAD_MEM_HOST_PINNED);
    }
    g_stage.clear();
    mode_ = 0;
}

void KVSlotCache::evict_slot(int32_t s) {
    const int32_t b = blk_[(size_t)s];
    if (b >= 0 && (int64_t)b < nb_) res_[(size_t)b] = -1;
    blk_[(size_t)s] = -1;
    valid_[(size_t)s] = 0;
    last_use_[(size_t)s] = -1;
    pin_until_[(size_t)s] = -1;
    free_.push_back(s);
}

int32_t KVSlotCache::take_free() {
    if (free_.empty()) return -1;
    const int32_t s = free_.back();
    free_.pop_back();
    return s;
}

void KVSlotCache::freed(int32_t group, int32_t block) {
    if (group != group_ || block < 0 || (int64_t)block >= nb_) return;
    if (test_mutation().load(std::memory_order_relaxed) == 2) return;
    dirty_step_[(size_t)block] = -1;
    const int32_t s = res_[(size_t)block];
    if (s >= 0) { evict_slot(s); ++st_.evicted_blocks; }
}

void KVSlotCache::wipe() {
    if (test_mutation().load(std::memory_order_relaxed) == 3) return;
    for (int64_t s = 0; s < S_; ++s)
        if (blk_[(size_t)s] >= 0) res_[(size_t)blk_[(size_t)s]] = -1;
    std::fill(blk_.begin(), blk_.end(), -1);
    std::fill(valid_.begin(), valid_.end(), 0);
    std::fill(last_use_.begin(), last_use_.end(), -1);
    std::fill(pin_until_.begin(), pin_until_.end(), -1);
    free_.clear();
    for (int64_t s = S_ - 1; s >= 0; --s) free_.push_back((int32_t)s);
    ++st_.wipes;
}

int32_t KVSlotCache::lo_of(uint64_t seq, int32_t ctx, bool dev, int step) {
    auto it = lo_.find(seq);
    if (it != lo_.end()) {
        if (!dev) it->second.lo = ctx;
        it->second.step = step;
        return dev ? std::min(it->second.lo, ctx) : ctx;
    }
    /* a device row of a sequence never seen with a host-exact position: its whole table */
    const int32_t lo = dev ? 0 : ctx;
    if (lo_.size() >= 8192) {
        /* drop the entries not seen for the longest (finished requests') */
        for (auto x = lo_.begin(); x != lo_.end();) x = step - x->second.step > 4096 ? lo_.erase(x) : std::next(x);
    }
    lo_[seq] = Lo{ lo, step };
    return lo;
}

void KVSlotCache::mark_written(const KVSlotBuild& b, bool slot_view) {
    const int mut = test_mutation().load(std::memory_order_relaxed);
    if (slot_view ? mut == 1 : mut == 5) return;
    for (const KVSlotSeq& q : b.seqs) {
        if (!q.table) continue;
        const int32_t lo = slot_view ? q.ctx : lo_of(q.seq, q.ctx, q.dev, b.step);
        const int64_t i0 = std::max<int64_t>(0, (int64_t)lo / bs_);
        const std::vector<int32_t>& t = *q.table;
        for (int64_t i = i0; i < (int64_t)t.size(); ++i) {
            const int32_t blk = t[(size_t)i];
            if (blk < 0 || (int64_t)blk >= nb_) continue;
            dirty_step_[(size_t)blk] = build_seq_;
            const int32_t s = res_[(size_t)blk];
            if (s >= 0) valid_[(size_t)s] = 0;
        }
    }
}

/* Slots for every block the build's sequences name; the promotions into prom_. 0, or 1 when the blocks do not fit. */
int KVSlotCache::ensure(const KVSlotBuild& b) {
    ++stamp_;
    if (stamp_ == INT32_MAX) {
        std::fill(need_.begin(), need_.end(), 0); std::fill(prom_stamp_.begin(), prom_stamp_.end(), 0); stamp_ = 1;
    }
    /* the build's distinct blocks: how many are absent */
    int64_t need_total = 0, absent = 0;
    for (const KVSlotSeq& q : b.seqs) {
        if (!q.table) continue;
        for (const int32_t blk : *q.table) {
            if (blk < 0 || (int64_t)blk >= nb_) continue;
            const int32_t s = res_[(size_t)blk];
            if (s >= 0) {
                if (need_[(size_t)s] != stamp_) { need_[(size_t)s] = stamp_; ++need_total; }
            } else {
                ++need_total;
                ++absent;
                /* claim it (-2) so a block named twice is counted once */
                res_[(size_t)blk] = -2;
            }
        }
    }
    /* undo the claims before any return */
    auto unclaim = [&] {
        for (const KVSlotSeq& q : b.seqs)
            if (q.table)
                for (const int32_t blk : *q.table)
                    if (blk >= 0 && (int64_t)blk < nb_ && res_[(size_t)blk] == -2) res_[(size_t)blk] = -1;
    };
    if (need_total > S_) { unclaim(); return 1; }
    /* room: evict slots no sequence of the build names, unpinned first, then the least recently used */
    if (absent > (int64_t)free_.size()) {
        std::vector<int32_t> cand;
        cand.reserve((size_t)(S_ - (int64_t)free_.size()));
        for (int64_t s = 0; s < S_; ++s)
            if (blk_[(size_t)s] >= 0 && need_[(size_t)s] != stamp_) cand.push_back((int32_t)s);
        const int step = b.step;
        auto key = [&](int32_t s) {
            const int64_t pinned = pin_until_[(size_t)s] >= step ? 1 : 0;
            return (pinned << 40) + ((int64_t)last_use_[(size_t)s] + (1ll << 31));
        };
        const size_t want = (size_t)(absent - (int64_t)free_.size());
        if (want > cand.size()) { unclaim(); return 1; }
        std::nth_element(cand.begin(), cand.begin() + (ptrdiff_t)(want - 1), cand.end(),
                         [&](int32_t x, int32_t y) { return key(x) < key(y); });
        for (size_t i = 0; i < want; ++i) { evict_slot(cand[i]); ++st_.evicted_blocks; }
    }
    /* free slots as a set too, so a run of blocks takes a run of slots where one is free */
    thread_local std::vector<uint8_t> is_free;
    is_free.assign((size_t)S_, 0);
    for (const int32_t s : free_) is_free[(size_t)s] = 1;
    auto take = [&](int32_t prefer) -> int32_t {
        if (prefer >= 0 && prefer < S_ && is_free[(size_t)prefer]) {
            is_free[(size_t)prefer] = 0;
            /* lazily dropped from the stack: skip stale entries on pop */
            return prefer;
        }
        while (!free_.empty()) {
            const int32_t s = take_free();
            if (is_free[(size_t)s]) { is_free[(size_t)s] = 0; return s; }
        }
        return -1;
    };
    prom_.clear();
    const bool skip_stale = test_mutation().load(std::memory_order_relaxed) == 4;
    for (const KVSlotSeq& q : b.seqs) {
        if (!q.table) continue;
        int32_t prev = -1;
        const std::vector<int32_t>& t = *q.table;
        for (int64_t i = 0; i < (int64_t)t.size(); ++i) {
            const int32_t blk = t[(size_t)i];
            if (blk < 0 || (int64_t)blk >= nb_) { prev = -1; continue; }
            int32_t s = res_[(size_t)blk];
            /* a block no position before the sequence's ctx lies in: this pass's store writes what is read of it */
            const bool fresh = i * bs_ >= (int64_t)q.ctx;
            if (s == -2) {
                s = take(prev >= 0 ? prev + 1 : -1);
                if (s < 0) { unclaim(); return 1; }   /* cannot happen: room was made above */
                res_[(size_t)blk] = s;
                blk_[(size_t)s] = blk;
                valid_[(size_t)s] = 0;
                need_[(size_t)s] = stamp_;
                if (fresh) ++st_.fresh_blocks;
                else { prom_stamp_[(size_t)s] = stamp_; prom_.emplace_back(blk, s); valid_[(size_t)s] = 1; }
            } else if (s >= 0) {
                if (valid_[(size_t)s]) ++st_.kept_blocks;
                else if (fresh) ++st_.fresh_blocks;
                else if (!skip_stale) {
                    /* the same block named again later in this build (another sequence) is not copied twice */
                    if (prom_stamp_[(size_t)s] != stamp_) { prom_stamp_[(size_t)s] = stamp_; prom_.emplace_back(blk, s); }
                    valid_[(size_t)s] = 1;
                }
            }
            last_use_[(size_t)s] = b.step;
            if (q.more_prompt) pin_until_[(size_t)s] = b.step + kPinSteps;
            prev = s;
        }
    }
    /* the stack may hold slots taken by preference: rebuild it from the set */
    free_.clear();
    for (int64_t s = S_ - 1; s >= 0; --s) if (is_free[(size_t)s]) free_.push_back((int32_t)s);
    st_.promoted_blocks += (int64_t)prom_.size();
    return 0;
}

int KVSlotCache::translate_and_upload(const KVSlotBuild& b) {
    const int64_t rows = (int64_t)b.seqs.size(), pitch = b.pitch;
    if (rows * pitch > max_rows_ * max_blocks_ || b.n_tok > max_tok_) return RAD_E_SHAPE;
    h_table_.assign((size_t)(rows * pitch), -1);
    for (int64_t i = 0; i < rows; ++i) {
        const std::vector<int32_t>* t = b.seqs[(size_t)i].table;
        if (!t) continue;
        const int64_t n = std::min<int64_t>((int64_t)t->size(), pitch);
        for (int64_t j = 0; j < n; ++j) {
            const int32_t blk = (*t)[(size_t)j];
            h_table_[(size_t)(i * pitch + j)] = blk >= 0 && (int64_t)blk < nb_ ? res_[(size_t)blk] : -1;
        }
    }
    h_flat_.assign((size_t)b.n_tok, -1);
    for (int64_t k = 0; k < b.n_tok; ++k) {
        const int32_t s = b.slot_h ? b.slot_h[k] : -1;
        if (s < 0) continue;
        const int64_t blk = (int64_t)s / bs_;
        const int32_t sl = blk < nb_ ? res_[(size_t)blk] : -1;
        h_flat_[(size_t)k] = sl < 0 ? -1 : (int32_t)(sl * bs_ + (int64_t)s % bs_);
    }
    StageBuf& sb = g_stage[(size_t)(buf_at_++ % kStage)];
    for (size_t r = 0; r < ranks_.size(); ++r)
        if (sb.live[r]) { RAD_TRY(rad_event_sync(sb.ev[r])); sb.live[r] = 0; }
    std::memcpy(sb.h, h_table_.data(), h_table_.size() * sizeof(int32_t));
    int32_t* hf = sb.h + max_rows_ * max_blocks_;
    std::memcpy(hf, h_flat_.data(), h_flat_.size() * sizeof(int32_t));
    for (size_t r = 0; r < ranks_.size(); ++r) {
        if (!d_table_[r] || !ranks_[r].stream) continue;
        RAD_TRY(rad_dev_set(ranks_[r].device));
        if (rows * pitch > 0)
            RAD_TRY(rad_memcpy_async(d_table_[r], sb.h, rows * pitch * (int64_t)sizeof(int32_t), ranks_[r].stream));
        if (b.n_tok > 0)
            RAD_TRY(rad_memcpy_async(d_flat_[r], hf, b.n_tok * (int64_t)sizeof(int32_t), ranks_[r].stream));
        RAD_TRY(rad_event_record(sb.ev[r], ranks_[r].stream));
        sb.live[r] = 1;
    }
    if (!ranks_.empty()) (void)rad_dev_set(ranks_[0].device);
    return RAD_OK;
}

/* The promotions of prom_ to every rank: one list a bound layer (every layer holds the same runs). */
int KVSlotCache::issue(const KVSlotBuild& b, bool ahead) {
    (void)b;
    last_prom_ = prom_;
    if (prom_.empty()) return RAD_OK;
    /* runs: consecutive blocks into consecutive slots */
    struct Run { int64_t blk, slot, n; };
    thread_local std::vector<Run> runs;
    runs.clear();
    for (const auto& pr : prom_) {
        if (!runs.empty() && runs.back().blk + runs.back().n == pr.first && runs.back().slot + runs.back().n == pr.second)
            ++runs.back().n;
        else
            runs.push_back(Run{ pr.first, pr.second, 1 });
    }
    thread_local std::vector<uint64_t> src, dst, len;
    for (size_t r = 0; r < ranks_.size(); ++r) {
        const RadKVStream* m = ranks_[r].mirror;
        if (!m || !m->host) return RAD_E_STATE;
        KVPoolBinding* kb = ranks_[r].kb;
        if (!kb || !kb->has_slots) return RAD_E_STATE;
        RAD_TRY(rad_dev_set(ranks_[r].device));
        uint8_t* const sbase = (uint8_t*)kb->pool_base + kb->slots.base_off;
        const bool dma = rad_xp_supported(ranks_[r].device) != 0;
        RadStream s = ranks_[r].stream;
        /* form 1 needs the ride (the lists start behind every pass on the stream); a stream whose last ride is still waiting
         * for its dispatch refuses another, and then this rank's copies go on the compute stream in order, as the stage's do */
        void* mark = nullptr;
        if (dma && !ahead && rad_ride(s, &mark) != RAD_OK) mark = nullptr;
        if (!dma || (!ahead && !mark)) {
            /* a backend with no DMA queue: the copies on the compute stream, in order */
            for (int l = 0; l < L_; ++l)
                for (const Run& x : runs) {
                    RAD_TRY(rad_memcpy_async(sbase + ((int64_t)l * S_ + x.slot) * bb_,
                                             m->host + (int64_t)l * m->host_layer_stride + x.blk * bb_, x.n * bb_, s));
                    st_.bytes += x.n * bb_;
                }
            continue;
        }
        uint32_t* word[64] = {};
        if (L_ > (int)(sizeof word / sizeof word[0]) || L_ > kWtabPatch) {
            if (mark) rad_ride_release(mark, nullptr, 0);
            return RAD_E_SHAPE;
        }
        WtabPatch arm;
        for (int l = 0; l < L_; ++l) {
            if (const int rc = rad_event_dma(kb->slot_ev[(size_t)l], s, &word[l]); rc < 0) {
                if (mark) rad_ride_release(mark, nullptr, 0);
                return rc;
            }
            if (ahead) {
                /* a fresh signal no earlier wait names: armed from the host before its list exists */
                *word[l] = 1u;
            } else {
                arm.dst[arm.n] = (void**)(void*)word[l];
                arm.val[arm.n] = (void*)(uintptr_t)1;
                ++arm.n;
            }
        }
        if (ahead) std::atomic_thread_fence(std::memory_order_seq_cst);
        else {
            /* the arm is the dispatch that completes the ride: the first list cannot start (nor any list behind it write
             * its 0) before the 1 its wait looks for */
            if (wtab_patch(arm, s) < 0) { if (mark) rad_ride_release(mark, nullptr, 0); return RAD_E_DEVICE; }
        }
        for (int l = 0; l < L_; ++l) {
            src.clear(); dst.clear(); len.clear();
            for (const Run& x : runs) {
                src.push_back((uint64_t)(uintptr_t)(m->host + (int64_t)l * m->host_layer_stride + x.blk * bb_));
                dst.push_back((uint64_t)(uintptr_t)(sbase + ((int64_t)l * S_ + x.slot) * bb_));
                len.push_back((uint64_t)(x.n * bb_));
                st_.bytes += x.n * bb_;
            }
            const int rc = rad_xp_list(ranks_[r].device, l == 0 ? mark : nullptr, (int)src.size(), src.data(), dst.data(),
                                       len.data(), word[l], 0, RAD_XP_NO_YIELD);
            if (rc != RAD_OK) { if (mark) rad_ride_release(mark, nullptr, 0); return rc; }
            kb->slot_ev_live[(size_t)l] = 1;
            ++st_.lists;
            st_.ranges += (int64_t)src.size();
        }
        if (mark) rad_ride_release(mark, nullptr, 0);
    }
    if (!ranks_.empty()) (void)rad_dev_set(ranks_[0].device);
    return RAD_OK;
}

int KVSlotCache::on_build(const KVSlotBuild& b) {
    if (mode_ <= 0) return 0;
    ++build_seq_;
    note_build_mark();
    const KVView view = kv_pass_view(b.phase, b.n_tok, b.n_seq, b.n_spec);
    if (view != KVView::Stage) {
        mark_written(b, false);
        return 0;
    }
    /* a slot-view build: no decode row (a lone prefill step's trunk pass, or the history pass of a step whose trunk pass
     * took the slot view, over the same sequences), no row whose position the card sets, few sequences */
    bool ok = b.n_seq_decode == 0 && (int64_t)b.seqs.size() == b.n_seq && b.n_seq >= 1 && b.n_seq <= max_rows_ &&
              b.pitch > 0 && b.pitch <= max_blocks_ && b.n_tok <= max_tok_;
    if (ok && b.draft_pass == 0) ok = b.phase == RAD_PHASE_PREFILL;
    else if (ok) ok = b.draft_pass < 0 && trunk_step_ == b.step;
    for (const KVSlotSeq& q : b.seqs) {
        if (!ok) break;
        if (q.dev || !q.table) ok = false;
        if (ok && b.draft_pass < 0) {
            bool in = false;
            for (uint64_t t : trunk_seqs_) in = in || t == q.seq;
            ok = in;
        }
    }
    if (ok && ensure(b) != 0) { ok = false; ++st_.unfit_builds; }
    if (!ok) {
        /* today's one-layer stage view: it writes the whole allocation */
        mark_written(b, false);
        wipe();
        stage_view_step_ = build_seq_;
        ++st_.stage_builds;
        if (b.draft_pass == 0) trunk_step_ = -1;
        return 0;
    }
    /* form 2: ahead only when nothing in flight can touch what the lists read or overwrite */
    /* every pass of a build < done_seq_ has run: the lists may start at once when no slot-view pass (it reads and writes
     * slots), no stage-view pass (it writes the whole allocation) and no pass that may have written a block they read is
     * still in flight; else they ride behind everything on the stream */
    bool ahead = mode_ == 2 && last_slot_step_ < done_seq_ && stage_view_step_ < done_seq_;
    for (size_t i = 0; ahead && i < prom_.size(); ++i)
        if (dirty_step_[(size_t)prom_[i].first] >= done_seq_) ahead = false;
    RAD_TRY(issue(b, ahead));
    if (!prom_.empty()) { if (ahead) ++st_.ahead_builds; else ++st_.ordered_builds; }
    RAD_TRY(translate_and_upload(b));
    mark_written(b, true);
    if (b.draft_pass == 0) {
        trunk_step_ = b.step;
        trunk_seqs_.clear();
        for (const KVSlotSeq& q : b.seqs) trunk_seqs_.push_back(q.seq);
    }
    last_slot_step_ = build_seq_;
    ++st_.slot_builds;
    report(b, (int64_t)last_prom_.size(), ahead);
    return 1;
}

/* RADIANCE_KV_STAGE_TRACE: one line a slot-view build (rank 0's view of the step); every 1,024 slot-view builds one line of
 * the totals (the engagement read: the lever ran, how much it kept). */
void KVSlotCache::report(const KVSlotBuild& b, int64_t promoted, bool ahead) {
    static const bool trace = std::getenv("RADIANCE_KV_STAGE_TRACE") != nullptr;
    if (trace) {
        int64_t hist = 0;
        for (const KVSlotSeq& q : b.seqs) hist += q.table ? (int64_t)q.table->size() : 0;
        RAD_INFO("kv slot cache: step %d pass %d seqs %lld tok %lld: %lld of %lld blocks copied (%.1f MiB a rank, %s), "
                 "%lld slots free", b.step, b.draft_pass, (long long)b.n_seq, (long long)b.n_tok, (long long)promoted,
                 (long long)hist, (double)(promoted * bb_ * L_) / (1024.0 * 1024.0), promoted ? (ahead ? "ahead" : "ordered") : "none",
                 (long long)free_.size());
    }
    if (st_.slot_builds % 1024 == 0)
        RAD_INFO("lever KVSC: %lld slot-view builds, %lld stage-view builds (%lld drops, %lld did not fit); blocks kept %lld, copied "
                 "%lld (%lld ahead / %lld ordered builds), fresh %lld, evicted %lld; %.2f GiB copied over every rank",
                 (long long)st_.slot_builds, (long long)st_.stage_builds, (long long)st_.wipes, (long long)st_.unfit_builds,
                 (long long)st_.kept_blocks, (long long)st_.promoted_blocks, (long long)st_.ahead_builds,
                 (long long)st_.ordered_builds, (long long)st_.fresh_blocks, (long long)st_.evicted_blocks,
                 (double)st_.bytes / (1024.0 * 1024.0 * 1024.0));
}

}  /* namespace rad */
