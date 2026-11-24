/* hostarena.cpp -- see hostarena.h. */
#include "mem/hostarena.h"

#include "rad_internal.h"

#include <algorithm>

namespace rad {

HostArena::~HostArena() { close(); }

int HostArena::open(int64_t slot_bytes, int64_t cap_bytes) {
    close();
    if (slot_bytes <= 0 || cap_bytes < slot_bytes) return RAD_E_INVAL;
    const int64_t n = cap_bytes / slot_bytes;
    /* Pinned or nothing: an async copy to pageable memory serialises against the stream, so a
     * pageable fallback would run the store at a fraction of its budgeted rate. */
    base_ = rad_dev_alloc(n * slot_bytes, RAD_MEM_HOST_PINNED);
    if (!base_) return RAD_E_NOMEM;
    slot_bytes_ = slot_bytes;
    used_ = 0;
    cap_slots_ = n;
    cursor_ = 0;
    bits_.assign((size_t)((n + 63) / 64), 0ull);
    return RAD_OK;
}

int HostArena::open_lazy(int64_t slot_bytes, int64_t cap_bytes, int64_t chunk_bytes,
                         std::function<bool(int64_t)> may_pin) {
    close();
    if (slot_bytes <= 0 || cap_bytes < slot_bytes || chunk_bytes <= 0) return RAD_E_INVAL;
    const int64_t n = cap_bytes / slot_bytes;
    int64_t cs = chunk_bytes / slot_bytes;
    if (cs < 1) cs = 1;
    if (cs > n) cs = n;
    void* first = rad_dev_alloc(cs * slot_bytes, RAD_MEM_HOST_PINNED);
    if (!first) return RAD_E_NOMEM;
    slot_bytes_ = slot_bytes;
    used_ = 0;
    cap_slots_ = n;
    cursor_ = 0;
    bits_.assign((size_t)((n + 63) / 64), 0ull);
    chunk_slots_ = cs;
    chunks_.push_back(first);
    ready_ = cs;
    refused_ = 0;
    refuse_until_ = 0;
    attempts_ = 0;
    refusal_counted_ = false;
    may_pin_ = std::move(may_pin);
    grow_state_.store(0);
    pending_.store(nullptr);
    return RAD_OK;
}

/* lever HSL: the grower's chunk, adopted on the owner's thread (alloc / poll), so every other member stays single-threaded */
bool HostArena::poll() {
    if (!lazy() || grow_state_.load(std::memory_order_acquire) != 2) return false;
    if (grower_.joinable()) grower_.join();
    void* p = pending_.exchange(nullptr);
    grow_state_.store(0, std::memory_order_release);
    if (!p) return false;
    chunks_.push_back(p);
    ready_ = std::min<int64_t>(cap_slots_, (int64_t)chunks_.size() * chunk_slots_);
    RAD_INFO("host store (lever HSL): chunk %lld pinned, %lld of %lld slot(s) ready, %lld in use",
             (long long)chunks_.size(), (long long)ready_, (long long)cap_slots_, (long long)used_);
    return true;
}

/* lever HSL: under a quarter of a chunk free, one chunk pinned beside the step (a refusal waits a chunk's worth of
 * allocations before it asks again) */
void HostArena::grow_maybe() {
    if (!lazy() || ready_ >= cap_slots_) return;
    if (ready_ - used_ > chunk_slots_ / 4) return;
    const int st = grow_state_.load(std::memory_order_acquire);
    if (st == 3) {   /* refused: counted once, asked again after a chunk's worth of allocation attempts */
        if (grower_.joinable()) grower_.join();
        if (!refusal_counted_) { ++refused_; refusal_counted_ = true; refuse_until_ = attempts_ + chunk_slots_; }
        if (attempts_ < refuse_until_) return;
        refusal_counted_ = false;
        grow_state_.store(0, std::memory_order_release);
    } else if (st != 0) {
        return;
    }
    if (grower_.joinable()) grower_.join();
    const int64_t bytes = std::min<int64_t>(chunk_slots_, cap_slots_ - ready_) * slot_bytes_;
    grow_state_.store(1, std::memory_order_release);
    grower_ = std::thread([this, bytes] {
        void* p = (!may_pin_ || may_pin_(bytes)) ? rad_dev_alloc(bytes, RAD_MEM_HOST_PINNED) : nullptr;
        if (p) { pending_.store(p, std::memory_order_release); grow_state_.store(2, std::memory_order_release); }
        else   { grow_state_.store(3, std::memory_order_release); }
    });
}

void HostArena::close() {
    if (grower_.joinable()) grower_.join();
    if (void* p = pending_.exchange(nullptr)) chunks_.push_back(p);
    for (void* c : chunks_) rad_dev_free(c, RAD_MEM_HOST_PINNED);
    chunks_.clear();
    chunk_slots_ = 0;
    ready_ = 0;
    may_pin_ = nullptr;
    grow_state_.store(0);
    if (base_) rad_dev_free(base_, RAD_MEM_HOST_PINNED);
    base_ = nullptr;
    slot_bytes_ = 0;
    used_ = 0;
    cap_slots_ = 0;
    cursor_ = 0;
    bits_.clear();
}

/* First free run at or after the cursor, wrapping once. A fully used word is skipped in one
 * compare, so a nearly full arena costs one bitmap scan. The cursor makes consecutive calls hand
 * out consecutive slots, so a batch transfers as one copy per run. */
int32_t HostArena::alloc_run(int32_t want, int32_t* got) {
    *got = 0;
    if (lazy()) { poll(); ++attempts_; }   /* lever HSL: adopt a pinned chunk */
    if (want <= 0 || !enabled() || full()) { if (lazy()) grow_maybe(); return -1; }
    const int64_t lim = ready_slots();
    if (cursor_ >= lim) cursor_ = 0;
    int64_t s = -1;
    for (int pass = 0; pass < 2 && s < 0; ++pass) {
        const int64_t lo = pass == 0 ? cursor_ : 0;
        const int64_t hi = pass == 0 ? lim : cursor_;
        for (int64_t i = lo; i < hi;) {
            const uint64_t w = bits_[(size_t)(i >> 6)];
            if ((i & 63) == 0 && w == ~0ull) { i += 64; continue; }
            if (!is_used(i)) { s = i; break; }
            ++i;
        }
    }
    if (s < 0) { if (lazy()) grow_maybe(); return -1; }
    /* lever HSL: a run ends at its chunk's end (each chunk is its own allocation) */
    const int64_t end = lazy() ? std::min<int64_t>(lim, (s / chunk_slots_ + 1) * chunk_slots_) : cap_slots_;
    int64_t n = 0;
    while (n < want && s + n < end && !is_used(s + n)) {
        bits_[(size_t)((s + n) >> 6)] |= 1ull << ((s + n) & 63);
        ++n;
    }
    used_ += n;
    cursor_ = s + n >= lim ? 0 : s + n;
    *got = (int32_t)n;
    if (lazy()) grow_maybe();
    return (int32_t)s;
}

void HostArena::free(int32_t slot) {
    if (slot < 0 || slot >= ready_slots()) return;
    /* A double free is ignored so the used count, which `full` and the sessions view read, stays
     * correct. */
    if (!is_used(slot)) return;
    bits_[(size_t)(slot >> 6)] &= ~(1ull << (slot & 63));
    --used_;
}

void* HostArena::at(int32_t slot) const {
    if (lazy()) {   /* lever HSL: the slot's chunk */
        if (slot < 0 || slot >= ready_) return nullptr;
        const int64_t c = slot / chunk_slots_;
        if (c >= (int64_t)chunks_.size()) return nullptr;
        return (char*)chunks_[(size_t)c] + (slot % chunk_slots_) * slot_bytes_;
    }
    if (!base_ || slot < 0 || slot >= cap_slots_) return nullptr;
    return (char*)base_ + (int64_t)slot * slot_bytes_;
}

}  /* namespace rad */
