/* bks.cpp -- see bks.h, which states the residency rules and why a translated table reads today's bytes. */
#include "kvstream/bks.h"

#include "rad_internal.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>

namespace rad {

KVBks& kvbks() {
    static KVBks b;
    return b;
}

std::atomic<int>& KVBks::test_mutation() {
    static std::atomic<int> m{0};
    return m;
}

/* lever BKSR: the start word, read once (tests store the atomic) */
std::atomic<int>& KVBks::ranged_form() {
    static std::atomic<int> f{ [] {
        const char* e = std::getenv("RADIANCE_FN4_BKS_RANGES");
        return e && std::atoi(e) == 1 ? 1 : 0;
    }() };
    return f;
}

/* lever BKSR's launch split: ranges a launch at most (bks.h) */
std::atomic<int64_t>& KVBks::range_chunk() {
    static std::atomic<int64_t> c{ kRangeChunk };
    return c;
}

int KVBks::configure(int32_t group, int64_t n_ids, int64_t n_slots, int64_t n_layers, int64_t layer_bytes,
                     int64_t block_size) {
    if (group < 0 || n_ids <= 0 || n_slots <= 0 || n_slots > n_ids || n_ids > INT32_MAX || n_layers <= 0 ||
        layer_bytes <= 0 || block_size <= 0)
        return RAD_E_INVAL;
    group_ = group;
    n_ids_ = n_ids; n_slots_ = n_slots; n_layers_ = n_layers; lbb_ = layer_bytes; bs_ = block_size;
    slot_.assign((size_t)n_ids, -1);
    st_.assign((size_t)n_ids, 0);
    id_.assign((size_t)n_slots, -1);
    free_.resize((size_t)n_slots);
    for (int64_t s = 0; s < n_slots; ++s) free_[(size_t)s] = (int32_t)s;   /* ascending: a valid min-heap */
    prev_.assign((size_t)n_slots, -1);
    next_.assign((size_t)n_slots, -1);
    in_lru_.assign((size_t)n_slots, 0);
    head_ = tail_ = -1;
    pinned_ = 0;
    wb_.clear(); ld_.clear();
    stats_ = Stats{};
    stamp_.assign((size_t)n_slots, 0u);
    cur_ = 0;
    parts_ = 1; smode_ = 0;   /* lever BKSH: set_shard() after this */
    cls_.clear(); cfree_.clear(); chead_.clear(); ctail_.clear(); cpinned_.clear();
    if (ranged_form().load(std::memory_order_relaxed) == 1)
        RAD_INFO("lever BKSR (RADIANCE_FN4_KVS_BKS's copies, RADIANCE_FN4_BKS_RANGES=1) declared: group %d's write-backs and loads "
                 "as ONE ranged copy a list a rank (pieces of <= 4 KiB, %lld layers of %lld B a block), not one blit a segment",
                 (int)group, (long long)n_layers, (long long)layer_bytes);
    return RAD_OK;
}

void KVBks::free_ranged() {
    for (RangeBuf& b : rbuf_) {
        if (b.pending)
            for (RadEvent e : b.ev) (void)rad_event_sync(e);
        for (RadEvent e : b.ev) if (e) rad_event_destroy(e);
        if (b.host) rad_dev_free(b.host, RAD_MEM_HOST_PINNED);
        b = RangeBuf{};
    }
    rbuf_cur_ = 0;
}

void KVBks::reset() {
    free_ranged();
    *this = KVBks{};
}

/* ------------------------------------------------------------------ lever BKSH (bks.h) */
int KVBks::set_shard(int parts, int mode) {
    if (group_ < 0 || parts < 1 || parts > 64 || (parts > 1 && mode != 1 && mode != 3) || n_slots_ % parts != 0 || pinned_ != 0)
        return RAD_E_INVAL;
    parts_ = parts;
    smode_ = parts > 1 ? mode : 0;
    if (parts == 1) return RAD_OK;
    cls_.assign((size_t)n_ids_, (int8_t)-1);
    cfree_.assign((size_t)parts, {});
    for (int c = 0; c < parts; ++c) {
        std::vector<int32_t>& f = cfree_[(size_t)c];
        f.reserve((size_t)(n_slots_ / parts));
        for (int64_t s = c; s < n_slots_; s += parts) f.push_back((int32_t)s);   /* ascending: a valid min-heap */
    }
    free_.clear();
    free_.shrink_to_fit();
    chead_.assign((size_t)parts, -1);
    ctail_.assign((size_t)parts, -1);
    cpinned_.assign((size_t)parts, 0);
    return RAD_OK;
}

void KVBks::set_class(int32_t id, int64_t pos) {
    if (parts_ <= 1 || id < 0 || (size_t)id >= cls_.size()) return;
    cls_[(size_t)id] = pos < 0 ? (int8_t)-1 : (int8_t)((pos / 16) % parts_);
    if (test_mutation().load(std::memory_order_relaxed) == 6 && pos >= 0) cls_[(size_t)id] = 0;   /* tests: the position ignored */
}

int64_t KVBks::class_room(int c) const {
    if (parts_ <= 1) return n_slots_ - pinned_;
    if (c < 0 || c >= parts_) return 0;
    return n_slots_ / parts_ - cpinned_[(size_t)c];
}

bool KVBks::fits(const std::vector<int32_t>& blocks) const {
    if (parts_ <= 1) {
        int64_t n = 0;
        for (int32_t b : blocks) if (b >= 0 && !pinned(b)) ++n;
        return n <= room();
    }
    std::vector<int64_t> want((size_t)parts_, 0);
    for (int32_t b : blocks) {
        if (b < 0 || pinned(b)) continue;
        const int c = (size_t)b < cls_.size() ? cls_[(size_t)b] : -1;
        if (c < 0) return false;   /* a block whose class nobody named cannot be placed */
        ++want[(size_t)c];
    }
    for (int c = 0; c < parts_; ++c)
        if (want[(size_t)c] > class_room(c)) return false;
    return true;
}

/* lever BKSH: a slot's class list (today's one list at parts 1) */
void KVBks::lru_push(int32_t s) {
    if (in_lru_[(size_t)s]) return;
    int32_t& head = parts_ > 1 ? chead_[(size_t)(s % parts_)] : head_;
    int32_t& tail = parts_ > 1 ? ctail_[(size_t)(s % parts_)] : tail_;
    in_lru_[(size_t)s] = 1;
    prev_[(size_t)s] = tail;
    next_[(size_t)s] = -1;
    if (tail >= 0) next_[(size_t)tail] = s; else head = s;
    tail = s;
}

void KVBks::lru_drop(int32_t s) {
    if (!in_lru_[(size_t)s]) return;
    int32_t& head = parts_ > 1 ? chead_[(size_t)(s % parts_)] : head_;
    int32_t& tail = parts_ > 1 ? ctail_[(size_t)(s % parts_)] : tail_;
    in_lru_[(size_t)s] = 0;
    const int32_t p = prev_[(size_t)s], n = next_[(size_t)s];
    if (p >= 0) next_[(size_t)p] = n; else head = n;
    if (n >= 0) prev_[(size_t)n] = p; else tail = p;
    prev_[(size_t)s] = next_[(size_t)s] = -1;
}

int32_t KVBks::take_slot(int c) {
    /* lever BKSH: class c's free slots and its own least recently unpinned (today's one heap and one list at parts 1) */
    std::vector<int32_t>& fl = parts_ > 1 ? cfree_[(size_t)c] : free_;
    if (!fl.empty()) {
        std::pop_heap(fl.begin(), fl.end(), std::greater<int32_t>());
        const int32_t t = fl.back();
        fl.pop_back();
        return t;
    }
    const int32_t head = parts_ > 1 ? chead_[(size_t)c] : head_;
    if (head < 0) return -1;
    const int mut = test_mutation().load(std::memory_order_relaxed);
    const int32_t t = head;
    lru_drop(t);
    const int32_t v = id_[(size_t)t];
    if (v >= 0) {
        uint8_t& fv = st_[(size_t)v];
        /* the evicted block's bytes go to its host row unless the row already holds them (it was loaded from there: a whole
         * cached block is never written again) */
        if (!(fv & kClean)) {
            if (mut != 2) wb_.emplace_back(t, v);
            fv |= kClean;
            ++stats_.writebacks;
        } else {
            ++stats_.clean_evictions;
        }
        if (fv & kPinned) {   /* only under mutation 3 */
            fv &= (uint8_t)~kPinned;
            --pinned_;
            if (parts_ > 1) --cpinned_[(size_t)(t % parts_)];
        }
        slot_[(size_t)v] = -1;
        ++stats_.evictions;
    }
    id_[(size_t)t] = -1;
    return t;
}

int KVBks::note(int32_t id, int32_t rc, int32_t held) {
    if (group_ < 0) return RAD_OK;
    if (id < 0 || (int64_t)id >= n_ids_) return RAD_E_INVAL;
    const int mut = test_mutation().load(std::memory_order_relaxed);
    uint8_t& f = st_[(size_t)id];
    const int32_t s = slot_[(size_t)id];
    if (rc <= 0) {
        /* freed: its slot back, nothing copied (no one reads the block again) */
        if (s >= 0) {
            lru_drop(s);
            if (f & kPinned) {
                --pinned_;
                if (parts_ > 1) --cpinned_[(size_t)(s % parts_)];
            }
            id_[(size_t)s] = -1;
            slot_[(size_t)id] = -1;
            std::vector<int32_t>& fl = parts_ > 1 ? cfree_[(size_t)(s % parts_)] : free_;   /* lever BKSH: its class's heap */
            fl.push_back(s);
            std::push_heap(fl.begin(), fl.end(), std::greater<int32_t>());
            ++stats_.frees;
        }
        f = mut == 5 ? (uint8_t)(f & kClean) : (uint8_t)0;
        if (parts_ > 1) cls_[(size_t)id] = -1;   /* lever BKSH: the id's class ends with it */
        return RAD_OK;
    }
    const bool fresh = !(f & kLive);
    f |= kLive;
    if (held > 0) {
        if (f & kPinned) return RAD_OK;
        if (s >= 0) {
            /* resident and evictable: pinned where it is */
            if (mut != 3) lru_drop(s);
            f |= kPinned;
            ++pinned_;
            if (parts_ > 1) ++cpinned_[(size_t)(s % parts_)];
            ++stats_.pins;
            stats_.max_pinned = std::max(stats_.max_pinned, pinned_);
            return RAD_OK;
        }
        /* lever BKSH: the block's class (its owner rank) names the slots it may take */
        const int c = parts_ > 1 ? (int)cls_[(size_t)id] : 0;
        if (c < 0) {
            ++stats_.full;
            RAD_ERR("lever BKSH: block %d of KV group %d must be pinned and no position named its class (a block handed out "
                    "without its table position: an engine bug)", (int)id, (int)group_);
            return RAD_E_STATE;
        }
        if (parts_ > 1 ? class_room(c) <= 0 : pinned_ >= n_slots_) {
            ++stats_.full;
            RAD_ERR("lever BKS: block %d of KV group %d must be pinned and all %lld slots%s are pinned -- the room check "
                    "(KVManager available_blocks / adopt) let it through: an engine bug", (int)id, (int)group_,
                    (long long)(parts_ > 1 ? n_slots_ / parts_ : n_slots_), parts_ > 1 ? " of its class" : "");
            return RAD_E_FULL;
        }
        const int32_t t = take_slot(c);
        if (t < 0) {
            ++stats_.full;
            RAD_ERR("lever BKS: no slot for block %d of KV group %d with %lld of %lld pinned", (int)id, (int)group_,
                    (long long)pinned_, (long long)n_slots_);
            return RAD_E_FULL;
        }
        slot_[(size_t)id] = t;
        id_[(size_t)t] = id;
        if (!fresh) {
            /* a live block off the card: its bytes are in its host row since its write-back */
            if (!(f & kClean))
                RAD_ERR("lever BKS: block %d of KV group %d left its slot without its bytes in the host copy: an engine bug",
                        (int)id, (int)group_);
            if (mut != 1) ld_.emplace_back(id, t);
            ++stats_.loads;
        } else {
            /* handed out fresh: its sequence writes it before anything reads it, and its host row is stale */
            f &= mut == 5 ? (uint8_t)0xff : (uint8_t)~kClean;
            ++stats_.fresh;
        }
        f |= kPinned;
        ++pinned_;
        if (parts_ > 1) ++cpinned_[(size_t)c];
        ++stats_.pins;
        stats_.max_pinned = std::max(stats_.max_pinned, pinned_);
        return RAD_OK;
    }
    /* only the prefix cache holds it: evictable, least recently unpinned first */
    if (s >= 0) {
        if (f & kPinned) {
            f &= (uint8_t)~kPinned;
            --pinned_;
            if (parts_ > 1) --cpinned_[(size_t)(s % parts_)];
        }
        lru_push(s);
    }
    return RAD_OK;
}

bool KVBks::translate_row(int32_t* w, int64_t n) const {
    for (int64_t k = 0; k < n; ++k) {
        const int32_t id = w[k];
        if (id < 0) continue;
        if ((int64_t)id >= n_ids_) return false;
        const int32_t s = slot_[(size_t)id];
        if (s < 0 || !(st_[(size_t)id] & kPinned)) return false;
        w[k] = s;
    }
    return true;
}

int32_t KVBks::translate_flat(int32_t flat) const {
    if (flat < 0) return flat;
    const int64_t id = (int64_t)flat / bs_, off = (int64_t)flat % bs_;
    if (id >= n_ids_) return -2;
    const int32_t s = slot_[(size_t)id];
    if (s < 0) return -2;
    return (int32_t)((int64_t)s * bs_ + off);
}

/* lever BKSH: the loads still current (the block is still at that slot), once a slot -- today's rule, shared by both forms */
void KVBks::loads_current(std::vector<std::pair<int32_t, int32_t>>* cur) const {
    if (++cur_ == 0) {
        std::fill(stamp_.begin(), stamp_.end(), 0u);
        cur_ = 1;
    }
    cur->clear();
    cur->reserve(ld_.size());
    for (const auto& x : ld_) {
        if (slot_[(size_t)x.first] != x.second || stamp_[(size_t)x.second] == cur_) continue;
        stamp_[(size_t)x.second] = cur_;
        cur->push_back(x);
    }
}

/* lever BKSH: runs of a queue's pairs -- write-backs (slot, id), loads (id, slot) -- as (device row, id, blocks): today's rows (ri < 0:
 * the slot, every pair) or rank ri's compact rows (its class's pairs: row = the compact rows' first + slot / parts); a run continues
 * while both the row and the id advance by one */
template <class F>
void KVBks::runs_of(const std::vector<std::pair<int32_t, int32_t>>& q, bool wb, int ri, F&& emit) const {
    const int64_t first = smode_ == 3 ? n_slots_ : 0;
    const bool unfiltered = test_mutation().load(std::memory_order_relaxed) == 7;   /* tests: every class's pairs on every rank */
    int64_t r0 = -1, i0 = -1, n = 0;
    for (const auto& x : q) {
        const int32_t slot = wb ? x.first : x.second, id = wb ? x.second : x.first;
        if (ri >= 0 && slot % parts_ != ri && !unfiltered) continue;
        const int64_t row = ri >= 0 ? first + slot / parts_ : slot;
        if (n > 0 && row == r0 + n && id == i0 + n) { ++n; continue; }
        if (n > 0) emit(r0, i0, n);
        r0 = row; i0 = id; n = 1;
    }
    if (n > 0) emit(r0, i0, n);
}

void KVBks::lists(const KVBksRank& r, std::vector<RadCopySeg>* wb, std::vector<RadCopySeg>* ld, int ri) const {
    if (parts_ > 1 && ri >= 0) {
        /* lever BKSH: mode 1 = rank ri's class at its compact rows, both lists; mode 3 = today's lists at today's rows (every pair:
         * the write-backs read today's rows, which hold every block) and rank ri's class's loads at its compact rows */
        wb->clear();
        ld->clear();
        auto seg_wb = [&](int64_t row, int64_t id, int64_t n) {
            for (int64_t l = 0; l < n_layers_; ++l)
                wb->push_back(RadCopySeg{ r.dev + l * r.dev_layer_stride + row * lbb_, r.host + l * r.host_layer_stride + id * lbb_,
                                          n * lbb_ });
        };
        auto seg_ld = [&](int64_t row, int64_t id, int64_t n) {
            for (int64_t l = 0; l < n_layers_; ++l)
                ld->push_back(RadCopySeg{ r.host + l * r.host_layer_stride + id * lbb_, r.dev + l * r.dev_layer_stride + row * lbb_,
                                          n * lbb_ });
        };
        std::vector<std::pair<int32_t, int32_t>> cur;
        loads_current(&cur);
        runs_of(wb_, true, smode_ == 3 ? -1 : ri, seg_wb);
        if (smode_ == 3) runs_of(cur, false, -1, seg_ld);
        runs_of(cur, false, ri, seg_ld);
        return;
    }
    wb->clear();
    ld->clear();
    /* write-backs: runs of consecutive (slot, id), one segment a layer a run */
    for (size_t i = 0; i < wb_.size();) {
        size_t j = i + 1;
        while (j < wb_.size() && wb_[j].first == wb_[j - 1].first + 1 && wb_[j].second == wb_[j - 1].second + 1) ++j;
        const int64_t n = (int64_t)(j - i);
        for (int64_t l = 0; l < n_layers_; ++l)
            wb->push_back(RadCopySeg{ r.dev + l * r.dev_layer_stride + (int64_t)wb_[i].first * lbb_,
                                      r.host + l * r.host_layer_stride + (int64_t)wb_[i].second * lbb_, n * lbb_ });
        i = j;
    }
    /* loads: those still current (the block is still at that slot), once a slot */
    if (++cur_ == 0) {
        std::fill(stamp_.begin(), stamp_.end(), 0u);
        cur_ = 1;
    }
    std::vector<std::pair<int32_t, int32_t>> cur;
    cur.reserve(ld_.size());
    for (const auto& x : ld_) {
        if (slot_[(size_t)x.first] != x.second || stamp_[(size_t)x.second] == cur_) continue;
        stamp_[(size_t)x.second] = cur_;
        cur.push_back(x);
    }
    for (size_t i = 0; i < cur.size();) {
        size_t j = i + 1;
        while (j < cur.size() && cur[j].first == cur[j - 1].first + 1 && cur[j].second == cur[j - 1].second + 1) ++j;
        const int64_t n = (int64_t)(j - i);
        for (int64_t l = 0; l < n_layers_; ++l)
            ld->push_back(RadCopySeg{ r.host + l * r.host_layer_stride + (int64_t)cur[i].first * lbb_,
                                      r.dev + l * r.dev_layer_stride + (int64_t)cur[i].second * lbb_, n * lbb_ });
        i = j;
    }
}

void KVBks::ranges(std::vector<RadCopyRange>* wb, std::vector<RadCopyRange>* ld, int64_t cut, int64_t* segs) const {
    wb->clear();
    ld->clear();
    if (segs) *segs = 0;
    if (ranks_.empty()) return;
    const int64_t ds = ranks_[0].dev_layer_stride, hs = ranks_[0].host_layer_stride;
    cut = std::max<int64_t>(16, cut / 16 * 16);
    /* one (run, layer): src / dst offsets, bytes, cut into pieces of <= cut bytes */
    auto put = [cut](std::vector<RadCopyRange>* v, int64_t src, int64_t dst, int64_t bytes) {
        for (int64_t o = 0; o < bytes; o += cut)
            v->push_back(RadCopyRange{ src + o, dst + o, std::min<int64_t>(cut, bytes - o) });
    };
    /* write-backs: runs of consecutive (slot, id), as lists() */
    for (size_t i = 0; i < wb_.size();) {
        size_t j = i + 1;
        while (j < wb_.size() && wb_[j].first == wb_[j - 1].first + 1 && wb_[j].second == wb_[j - 1].second + 1) ++j;
        const int64_t n = (int64_t)(j - i);
        for (int64_t l = 0; l < n_layers_; ++l)
            put(wb, l * ds + (int64_t)wb_[i].first * lbb_, l * hs + (int64_t)wb_[i].second * lbb_, n * lbb_);
        if (segs) *segs += n_layers_;
        i = j;
    }
    /* loads: those still current, once a slot, as lists() */
    if (++cur_ == 0) {
        std::fill(stamp_.begin(), stamp_.end(), 0u);
        cur_ = 1;
    }
    std::vector<std::pair<int32_t, int32_t>> cur;
    cur.reserve(ld_.size());
    for (const auto& x : ld_) {
        if (slot_[(size_t)x.first] != x.second || stamp_[(size_t)x.second] == cur_) continue;
        stamp_[(size_t)x.second] = cur_;
        cur.push_back(x);
    }
    for (size_t i = 0; i < cur.size();) {
        size_t j = i + 1;
        while (j < cur.size() && cur[j].first == cur[j - 1].first + 1 && cur[j].second == cur[j - 1].second + 1) ++j;
        const int64_t n = (int64_t)(j - i);
        for (int64_t l = 0; l < n_layers_; ++l)
            put(ld, l * hs + (int64_t)cur[i].first * lbb_, l * ds + (int64_t)cur[i].second * lbb_, n * lbb_);
        if (segs) *segs += n_layers_;
        i = j;
    }
}

/* lever BKSH: rank ri's lists() as ranges of its two bases (offsets from r.dev / r.host, cut into pieces of <= cut bytes) */
void KVBks::ranges_rank(int ri, std::vector<RadCopyRange>* wb, std::vector<RadCopyRange>* ld, int64_t cut, int64_t* segs,
                        int64_t* wsegs) const {
    wb->clear();
    ld->clear();
    if (segs) *segs = 0;
    if (wsegs) *wsegs = 0;
    if (ri < 0 || (size_t)ri >= ranks_.size()) return;
    const int64_t ds = ranks_[(size_t)ri].dev_layer_stride, hs = ranks_[(size_t)ri].host_layer_stride;
    cut = std::max<int64_t>(16, cut / 16 * 16);
    auto put = [cut](std::vector<RadCopyRange>* v, int64_t src, int64_t dst, int64_t bytes) {
        for (int64_t o = 0; o < bytes; o += cut)
            v->push_back(RadCopyRange{ src + o, dst + o, std::min<int64_t>(cut, bytes - o) });
    };
    auto rg_wb = [&](int64_t row, int64_t id, int64_t n) {
        for (int64_t l = 0; l < n_layers_; ++l) put(wb, l * ds + row * lbb_, l * hs + id * lbb_, n * lbb_);
        if (segs) *segs += n_layers_;
        if (wsegs) *wsegs += n_layers_;
    };
    auto rg_ld = [&](int64_t row, int64_t id, int64_t n) {
        for (int64_t l = 0; l < n_layers_; ++l) put(ld, l * hs + id * lbb_, l * ds + row * lbb_, n * lbb_);
        if (segs) *segs += n_layers_;
    };
    std::vector<std::pair<int32_t, int32_t>> cur;
    loads_current(&cur);
    runs_of(wb_, true, smode_ == 3 ? -1 : ri, rg_wb);
    if (smode_ == 3) runs_of(cur, false, -1, rg_ld);
    runs_of(cur, false, ri, rg_ld);
}

void KVBks::clear_queue() {
    wb_.clear();
    ld_.clear();
}

/* GO-BKS2 fix (02.12.2026): the copies go stream-ordered on the rank's compute stream as blits (rad_memcpy_async, segment by
 * segment), NOT through the card's DMA lane (rad_memcpy_list_async opens it): an open DMA lane turns on the AQL backend's link
 * holds -- a barrier on the holding stream around every overlap-1 prefill collective -- and paces the stage / prefetch lists
 * behind them; GO-BKS2 gpu03 measured E's prefill mid steps 314 -> 529 ms with no copy issued at all. The same bytes in the same
 * stream order (a blit is ordered on its stream as the list was). */
static int bks_copy_segs(const std::vector<RadCopySeg>& v, RadStream s) {
    for (const RadCopySeg& c : v) {
        const int st = rad_memcpy_async(c.dst, c.src, c.bytes, s);
        if (st < 0) return st;
    }
    return RAD_OK;
}

int KVBks::issue() {
    if (group_ < 0 || !queued()) return RAD_OK;
    if (parts_ > 1) return issue_shard();   /* lever BKSH: every rank its own lists */
    if (ranged_form().load(std::memory_order_relaxed) == 1) {
        bool uniform = !ranks_.empty();
        for (const KVBksRank& r : ranks_)
            uniform = uniform && r.dev_layer_stride == ranks_[0].dev_layer_stride &&
                      r.host_layer_stride == ranks_[0].host_layer_stride && !(((uintptr_t)r.dev | (uintptr_t)r.host) & 15);
        if (uniform) return issue_ranged();
        static bool told = false;
        if (!told) {
            told = true;
            RAD_WARN("lever BKSR: the ranks' layer strides differ or a base is not 16-byte aligned: today's blits");
        }
    }
    const bool loads_first = test_mutation().load(std::memory_order_relaxed) == 4;
    std::vector<RadCopySeg> wb, ld;
    int64_t nwb = 0, nld = 0;
    for (const KVBksRank& r : ranks_) {
        lists(r, &wb, &ld);
        nwb = (int64_t)wb.size();
        nld = (int64_t)ld.size();
        const std::vector<RadCopySeg>& a = loads_first ? ld : wb;
        const std::vector<RadCopySeg>& b = loads_first ? wb : ld;
        if (!a.empty()) {
            const int st = bks_copy_segs(a, r.stream);
            if (st < 0) {
                RAD_ERR("lever BKS: rank on card %d: the %s copies (%zu segments) -> %s", r.device,
                        loads_first ? "load" : "write-back", a.size(), rad_strerror(st));
                return st;
            }
        }
        if (!b.empty()) {
            const int st = bks_copy_segs(b, r.stream);
            if (st < 0) {
                RAD_ERR("lever BKS: rank on card %d: the %s copies (%zu segments) -> %s", r.device,
                        loads_first ? "write-back" : "load", b.size(), rad_strerror(st));
                return st;
            }
        }
    }
    ++stats_.issues;
    stats_.wb_segs += nwb;
    stats_.ld_segs += nld;
    stats_.max_wb = std::max<int64_t>(stats_.max_wb, (int64_t)wb_.size());
    stats_.max_ld = std::max<int64_t>(stats_.max_ld, (int64_t)ld_.size());
    if (stats_.issues == 1 || stats_.issues % 256 == 0)
        RAD_INFO("lever BKS: %lld copy builds: %lld blocks loaded back (%lld segments a rank), %lld written back (%lld "
                 "segments), %lld evictions of which %lld clean, %lld fresh pins; most pinned %lld of %lld slots, most "
                 "loaded / written back in one build %lld / %lld; %lld hits refused for room, %lld pins with no slot",
                 (long long)stats_.issues, (long long)stats_.loads, (long long)stats_.ld_segs, (long long)stats_.writebacks,
                 (long long)stats_.wb_segs, (long long)stats_.evictions, (long long)stats_.clean_evictions,
                 (long long)stats_.fresh, (long long)stats_.max_pinned, (long long)n_slots_, (long long)stats_.max_ld,
                 (long long)stats_.max_wb, (long long)stats_.refused, (long long)stats_.full);
    clear_queue();
    return RAD_OK;
}

/* lever BKSR: the same lists as one ranged copy a list a rank (bks.h) */
static int64_t cmax_now() {   /* ranges a launch: range_chunk(), capped at kRangeChunk */
    return std::max<int64_t>(1, std::min<int64_t>(KVBks::range_chunk().load(std::memory_order_relaxed), KVBks::kRangeChunk));
}

int KVBks::issue_ranged() {
    int64_t segs = 0;
    ranges(&rwb_, &rld_, 4096, &segs);
    const int64_t nwb = (int64_t)rwb_.size(), nld = (int64_t)rld_.size(), need = nwb + nld;
    const int64_t qwb = (int64_t)wb_.size(), qld = (int64_t)ld_.size();
    if (need > 0) {
        if (need > INT32_MAX) {
            RAD_ERR("lever BKSR: %lld ranges in one build", (long long)need);
            return RAD_E_INVAL;
        }
        RangeBuf& b = rbuf_[rbuf_cur_ ^ 1];   /* the buffer the previous build did not fill */
        if (b.pending) {                       /* every rank passed the copies that read it (they ran before that build's pass) */
            for (RadEvent e : b.ev) RAD_TRY(rad_event_sync(e));
            b.pending = false;
        }
        if (b.cap < need) {
            if (b.host) rad_dev_free(b.host, RAD_MEM_HOST_PINNED);
            const int64_t c = std::max<int64_t>({ need, 2 * b.cap, 65536 });
            b.host = static_cast<RadCopyRange*>(rad_dev_alloc(c * (int64_t)sizeof(RadCopyRange), RAD_MEM_HOST_PINNED));
            b.cap = b.host ? c : 0;
            if (!b.host) {
                RAD_ERR("lever BKSR: no pinned buffer for %lld ranges (%lld B)", (long long)c,
                        (long long)(c * (int64_t)sizeof(RadCopyRange)));
                return RAD_E_NOMEM;
            }
        }
        while (b.ev.size() < ranks_.size()) {
            RadEvent e = nullptr;
            if (rad_event_create_as(&e, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT) < 0 || !e) {
                RAD_ERR("lever BKSR: could not create a rank's event");
                return RAD_E_DEVICE;
            }
            b.ev.push_back(e);
        }
        if (nwb) std::memcpy(b.host, rwb_.data(), (size_t)nwb * sizeof(RadCopyRange));
        if (nld) std::memcpy(b.host + nwb, rld_.data(), (size_t)nld * sizeof(RadCopyRange));
        const bool loads_first = test_mutation().load(std::memory_order_relaxed) == 4;
        const int64_t cmax = cmax_now();
        std::vector<RadCopySeg> swb, sld;
        for (size_t i = 0; i < ranks_.size(); ++i) {
            const KVBksRank& r = ranks_[i];
            bool segs_made = false;
            for (int k = 0; k < 2; ++k) {
                const bool wbk = (k == 0) != loads_first;
                const int64_t n = wbk ? nwb : nld;
                if (!n) continue;
                int st = RAD_E_UNSUPPORTED;
                if (ranged_form().load(std::memory_order_relaxed) == 1) {
                    /* one launch a piece of at most cmax ranges, in list order on the rank's stream (bks.h: range_chunk) */
                    const RadCopyRange* lst = wbk ? b.host : b.host + nwb;
                    st = RAD_OK;
                    for (int64_t o = 0; o < n && st >= 0; o += cmax) {
                        const int c = (int)std::min<int64_t>(cmax, n - o);
                        st = wbk ? rad_memcpy_ranges_async(r.host, r.dev, 0, lst + o, c, r.stream)
                                 : rad_memcpy_ranges_async(r.dev, r.host, 0, lst + o, c, r.stream);
                        if (st >= 0) ++stats_.rng_dispatches;
                    }
                }
                if (st >= 0) continue;
                /* a card that refuses the ranged copy (an address it cannot reach): this list and every later one as today's
                 * blits -- the same bytes in the same stream order (this rank's other list already went or goes alike; pieces of
                 * this list that already went are copied again with the same bytes: the list reads none of what it writes) */
                if (ranged_form().exchange(0) == 1)
                    RAD_WARN("lever BKSR: rank on card %d refused the %s ranged copy (%lld ranges: %s) -> today's blits from here "
                             "on", r.device, wbk ? "write-back" : "load", (long long)n, rad_strerror(st));
                if (!segs_made) { lists(r, &swb, &sld); segs_made = true; }
                st = bks_copy_segs(wbk ? swb : sld, r.stream);
                if (st < 0) {
                    RAD_ERR("lever BKS: rank on card %d: the %s copies (%zu segments) -> %s", r.device,
                            wbk ? "write-back" : "load", (wbk ? swb : sld).size(), rad_strerror(st));
                    return st;
                }
            }
            RAD_TRY(rad_event_record(b.ev[i], r.stream));
        }
        b.pending = true;
        rbuf_cur_ ^= 1;
    }
    int64_t bytes = 0;
    for (const RadCopyRange& x : rwb_) bytes += x.bytes;
    for (const RadCopyRange& x : rld_) bytes += x.bytes;
    ++stats_.issues;
    ++stats_.rng_issues;
    stats_.rng_ranges += need;
    stats_.rng_bytes += bytes;
    stats_.max_rng = std::max<int64_t>(stats_.max_rng, need);
    /* the segment counts the blits would have taken (today's line's fields, so readers compare like for like) */
    int64_t wsegs = 0;
    for (size_t i = 0; i < wb_.size();) {
        size_t j = i + 1;
        while (j < wb_.size() && wb_[j].first == wb_[j - 1].first + 1 && wb_[j].second == wb_[j - 1].second + 1) ++j;
        wsegs += n_layers_;
        i = j;
    }
    stats_.wb_segs += wsegs;
    stats_.ld_segs += segs - wsegs;
    stats_.max_wb = std::max<int64_t>(stats_.max_wb, qwb);
    stats_.max_ld = std::max<int64_t>(stats_.max_ld, qld);
    if (stats_.rng_issues == 1)
        RAD_INFO("lever BKSR: first ranged build: %lld write-back + %lld load ranges (%lld B a rank) in %d dispatches a rank "
                 "where today's blits would be %lld segments", (long long)nwb, (long long)nld, (long long)bytes,
                 (int)((nwb + cmax_now() - 1) / cmax_now() + (nld + cmax_now() - 1) / cmax_now()), (long long)segs);
    if (stats_.issues == 1 || stats_.issues % 256 == 0)
        RAD_INFO("lever BKS: %lld copy builds: %lld blocks loaded back (%lld segments a rank), %lld written back (%lld "
                 "segments), %lld evictions of which %lld clean, %lld fresh pins; most pinned %lld of %lld slots, most "
                 "loaded / written back in one build %lld / %lld; %lld hits refused for room, %lld pins with no slot; lever "
                 "BKSR: %lld ranged builds, %lld dispatches, %lld ranges a rank (most %lld in one build), %.1f MiB a rank",
                 (long long)stats_.issues, (long long)stats_.loads, (long long)stats_.ld_segs, (long long)stats_.writebacks,
                 (long long)stats_.wb_segs, (long long)stats_.evictions, (long long)stats_.clean_evictions,
                 (long long)stats_.fresh, (long long)stats_.max_pinned, (long long)n_slots_, (long long)stats_.max_ld,
                 (long long)stats_.max_wb, (long long)stats_.refused, (long long)stats_.full, (long long)stats_.rng_issues,
                 (long long)stats_.rng_dispatches, (long long)stats_.rng_ranges, (long long)stats_.max_rng,
                 (double)stats_.rng_bytes / 1048576.0);
    clear_queue();
    return RAD_OK;
}

/* ------------------------------------------------------------------ lever BKSH: the copies, rank by rank (bks.h) */
int KVBks::issue_shard() {
    if (ranged_form().load(std::memory_order_relaxed) == 1) {
        bool aligned = !ranks_.empty();
        for (const KVBksRank& r : ranks_) aligned = aligned && !(((uintptr_t)r.dev | (uintptr_t)r.host) & 15);
        if (aligned) return issue_ranged_shard();
    }
    const bool loads_first = test_mutation().load(std::memory_order_relaxed) == 4;
    std::vector<RadCopySeg> wb, ld;
    int64_t nwb = 0, nld = 0;
    for (size_t i = 0; i < ranks_.size(); ++i) {
        const KVBksRank& r = ranks_[i];
        lists(r, &wb, &ld, (int)i);
        nwb += (int64_t)wb.size();
        nld += (int64_t)ld.size();
        const std::vector<RadCopySeg>& a = loads_first ? ld : wb;
        const std::vector<RadCopySeg>& b = loads_first ? wb : ld;
        for (const std::vector<RadCopySeg>* v : { &a, &b }) {
            if (v->empty()) continue;
            const int st = bks_copy_segs(*v, r.stream);
            if (st < 0) {
                RAD_ERR("lever BKSH: rank %zu on card %d: the copies (%zu segments) -> %s", i, r.device, v->size(), rad_strerror(st));
                return st;
            }
        }
    }
    ++stats_.issues;
    stats_.wb_segs += nwb;
    stats_.ld_segs += nld;
    stats_.max_wb = std::max<int64_t>(stats_.max_wb, (int64_t)wb_.size());
    stats_.max_ld = std::max<int64_t>(stats_.max_ld, (int64_t)ld_.size());
    if (stats_.issues == 1 || stats_.issues % 256 == 0) {
        int64_t mn = INT64_MAX, mx = 0;
        for (int c = 0; c < parts_; ++c) { mn = std::min(mn, cpinned_[(size_t)c]); mx = std::max(mx, cpinned_[(size_t)c]); }
        RAD_INFO("lever BKS: %lld copy builds: %lld blocks loaded back (%lld segments, all ranks), %lld written back (%lld "
                 "segments), %lld evictions of which %lld clean, %lld fresh pins; most pinned %lld of %lld slots, most "
                 "loaded / written back in one build %lld / %lld; %lld hits refused for room, %lld pins with no slot; lever "
                 "BKSH: %d classes of %lld slots, pinned now %lld..%lld a class", (long long)stats_.issues, (long long)stats_.loads,
                 (long long)stats_.ld_segs, (long long)stats_.writebacks, (long long)stats_.wb_segs, (long long)stats_.evictions,
                 (long long)stats_.clean_evictions, (long long)stats_.fresh, (long long)stats_.max_pinned, (long long)n_slots_,
                 (long long)stats_.max_ld, (long long)stats_.max_wb, (long long)stats_.refused, (long long)stats_.full, parts_,
                 (long long)(n_slots_ / parts_), (long long)mn, (long long)mx);
    }
    clear_queue();
    return RAD_OK;
}

/* lever BKSH + BKSR: every rank's ranged lists in one pinned buffer (rank by rank: its write-backs, then its loads) */
int KVBks::issue_ranged_shard() {
    const size_t nr = ranks_.size();
    std::vector<std::vector<RadCopyRange>> rw(nr), rl(nr);
    int64_t need = 0, segs = 0, wsegs = 0, bytes = 0;
    for (size_t i = 0; i < nr; ++i) {
        int64_t sg = 0, wg = 0;
        ranges_rank((int)i, &rw[i], &rl[i], 4096, &sg, &wg);
        need += (int64_t)(rw[i].size() + rl[i].size());
        segs += sg;
        wsegs += wg;
    }
    if (need > 0) {
        if (need > INT32_MAX) {
            RAD_ERR("lever BKSR: %lld ranges in one build", (long long)need);
            return RAD_E_INVAL;
        }
        RangeBuf& b = rbuf_[rbuf_cur_ ^ 1];
        if (b.pending) {
            for (RadEvent e : b.ev) RAD_TRY(rad_event_sync(e));
            b.pending = false;
        }
        if (b.cap < need) {
            if (b.host) rad_dev_free(b.host, RAD_MEM_HOST_PINNED);
            const int64_t c = std::max<int64_t>({ need, 2 * b.cap, 65536 });
            b.host = static_cast<RadCopyRange*>(rad_dev_alloc(c * (int64_t)sizeof(RadCopyRange), RAD_MEM_HOST_PINNED));
            b.cap = b.host ? c : 0;
            if (!b.host) {
                RAD_ERR("lever BKSR: no pinned buffer for %lld ranges", (long long)c);
                return RAD_E_NOMEM;
            }
        }
        while (b.ev.size() < nr) {
            RadEvent e = nullptr;
            if (rad_event_create_as(&e, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT) < 0 || !e) {
                RAD_ERR("lever BKSR: could not create a rank's event");
                return RAD_E_DEVICE;
            }
            b.ev.push_back(e);
        }
        const bool loads_first = test_mutation().load(std::memory_order_relaxed) == 4;
        const int64_t cmax = cmax_now();
        int64_t at = 0;
        for (size_t i = 0; i < nr; ++i) {
            const KVBksRank& r = ranks_[i];
            RadCopyRange* const wbp = b.host + at;
            if (!rw[i].empty()) std::memcpy(wbp, rw[i].data(), rw[i].size() * sizeof(RadCopyRange));
            RadCopyRange* const ldp = wbp + rw[i].size();
            if (!rl[i].empty()) std::memcpy(ldp, rl[i].data(), rl[i].size() * sizeof(RadCopyRange));
            at += (int64_t)(rw[i].size() + rl[i].size());
            for (const auto& x : rw[i]) bytes += x.bytes;
            for (const auto& x : rl[i]) bytes += x.bytes;
            for (int k = 0; k < 2; ++k) {
                const bool wbk = (k == 0) != loads_first;
                const int64_t n = (int64_t)(wbk ? rw[i].size() : rl[i].size());
                const RadCopyRange* lst = wbk ? wbp : ldp;
                for (int64_t o = 0; o < n; o += cmax) {
                    const int c = (int)std::min<int64_t>(cmax, n - o);
                    const int st = wbk ? rad_memcpy_ranges_async(r.host, r.dev, 0, lst + o, c, r.stream)
                                       : rad_memcpy_ranges_async(r.dev, r.host, 0, lst + o, c, r.stream);
                    if (st < 0) {
                        RAD_ERR("lever BKSH: rank %zu on card %d refused the %s ranged copy (%d ranges: %s)", i, r.device,
                                wbk ? "write-back" : "load", c, rad_strerror(st));
                        return st;
                    }
                    ++stats_.rng_dispatches;
                }
            }
            RAD_TRY(rad_event_record(b.ev[i], r.stream));
        }
        b.pending = true;
        rbuf_cur_ ^= 1;
    }
    ++stats_.issues;
    ++stats_.rng_issues;
    stats_.rng_ranges += need;
    stats_.rng_bytes += bytes;
    stats_.max_rng = std::max<int64_t>(stats_.max_rng, need);
    /* the segments the blits would have taken, all ranks (issue_shard's fields: readers compare like for like) */
    stats_.wb_segs += wsegs;
    stats_.ld_segs += segs - wsegs;
    stats_.max_wb = std::max<int64_t>(stats_.max_wb, (int64_t)wb_.size());
    stats_.max_ld = std::max<int64_t>(stats_.max_ld, (int64_t)ld_.size());
    if (stats_.issues == 1 || stats_.issues % 256 == 0) {
        int64_t mn = INT64_MAX, mx = 0;
        for (int c = 0; c < parts_; ++c) { mn = std::min(mn, cpinned_[(size_t)c]); mx = std::max(mx, cpinned_[(size_t)c]); }
        RAD_INFO("lever BKS: %lld copy builds: %lld blocks loaded back, %lld written back, %lld evictions of which %lld clean, %lld "
                 "fresh pins; most pinned %lld of %lld slots, most loaded / written back in one build %lld / %lld; %lld hits refused "
                 "for room, %lld pins with no slot; lever BKSR: %lld ranged builds, %lld dispatches, %lld ranges (all ranks), %.1f MiB; "
                 "lever BKSH: %d classes of %lld slots, pinned now %lld..%lld a class", (long long)stats_.issues,
                 (long long)stats_.loads, (long long)stats_.writebacks, (long long)stats_.evictions, (long long)stats_.clean_evictions,
                 (long long)stats_.fresh, (long long)stats_.max_pinned, (long long)n_slots_, (long long)stats_.max_ld,
                 (long long)stats_.max_wb, (long long)stats_.refused, (long long)stats_.full, (long long)stats_.rng_issues,
                 (long long)stats_.rng_dispatches, (long long)stats_.rng_ranges, (double)stats_.rng_bytes / 1048576.0, parts_,
                 (long long)(n_slots_ / parts_), (long long)mn, (long long)mx);
    }
    clear_queue();
    return RAD_OK;
}

}  /* namespace rad */
