/* kvnvmepool.cpp -- see kvnvmepool.h (the NVMe KV tier's parallel O_DIRECT read pool). */
#include "mem/kvnvmepool.h"

#include "rad_core.h"

#include <cstdlib>

namespace rad {

namespace {

/* A 4 KiB-aligned buffer of `n` bytes, the store's O_DIRECT landing zone. */
uint8_t* aligned_buf(int64_t n) {
    void* p = nullptr;
    if (n <= 0) return nullptr;
    const size_t a = (size_t)DirectFile::alignment();
    if (posix_memalign(&p, a, ((size_t)n + a - 1) / a * a) != 0) return nullptr;
    return (uint8_t*)p;
}

}  /* namespace */

KVDirectReadPool::~KVDirectReadPool() { close(); }

int KVDirectReadPool::open(KVNvmeStore* store, int threads, int64_t pitch, int64_t payload) {
    close();
    if (!store || !store->enabled()) return RAD_E_INVAL;
    if (threads <= 0 || threads > 64) return RAD_E_INVAL;
    if (pitch <= 0 || payload <= 0 || pitch < payload) return RAD_E_INVAL;

    bufs_.reserve((size_t)threads);
    for (int i = 0; i < threads; ++i) {
        uint8_t* p = aligned_buf(pitch);
        if (!p) {
            for (uint8_t* q : bufs_) std::free(q);
            bufs_.clear();
            return RAD_E_NOMEM;
        }
        bufs_.push_back(p);
    }

    store_   = store;
    threads_ = threads;
    pitch_   = pitch;
    payload_ = payload;
    quit_    = false;
    open_.store(true, std::memory_order_release);
    readers_.reserve((size_t)threads);
    for (int i = 0; i < threads; ++i) readers_.emplace_back([this, i] { worker(i); });
    return RAD_OK;
}

void KVDirectReadPool::close() {
    if (!readers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (std::thread& t : readers_) {
            if (t.joinable()) t.join();
        }
        readers_.clear();
    }
    for (uint8_t* p : bufs_) std::free(p);
    bufs_.clear();
    open_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mu_);
        jobs_ = nullptr;
        n_ = 0;
        in_flight_ = 0;
        pending_.clear();
        scatter_ = Scatter{};
        rc_ = nullptr;
        bytes_ = nullptr;
        inc_ = nullptr;
        quit_ = false;
    }
    store_   = nullptr;
    threads_ = 0;
    pitch_   = 0;
    payload_ = 0;
}

void KVDirectReadPool::worker(int index) {
    uint8_t* buf = bufs_[(size_t)index];
    for (;;) {
        /* Everything this job needs is copied under the lock: the per-batch pointers and the scatter
         * are the caller's, set before the batch and cleared only after every worker has finished, so
         * a copy taken here is the batch's and the worker touches no shared member while it reads. */
        Job      j{};
        int64_t  i = -1;
        int*     rcp = nullptr;
        int64_t* bytesp = nullptr;
        Scatter     sc;
        uint64_t*   incp;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || !pending_.empty(); });
            if (pending_.empty()) return;   /* quit_ with nothing left: done */
            i = pending_.front();
            pending_.pop_front();
            j = jobs_[i];
            rcp = rc_;
            bytesp = bytes_;
            incp = inc_;
            sc = scatter_;
        }

        int      rc = RAD_E_INVAL;
        int64_t  bytes = 0;
        uint64_t inc = 0;
        if (j.ext >= 0) {
            bytes = pitch_;
            reads.fetch_add(1, std::memory_order_relaxed);
            rc = store_->read(j.ext, j.tag, buf, &bytes, incp ? &inc : nullptr);
            /* A length the store should never report on success: treat as absent, never scatter a
             * short payload into a row. */
            if (rc == RAD_OK && bytes != payload_) rc = RAD_E_STATE;
            if (rc != RAD_OK) {
                read_fail.fetch_add(1, std::memory_order_relaxed);
            } else if (sc && j.row >= 0) {
                /* Disjoint rows (the caller's reservation), so this memcpy races nothing. The
                 * publication of the row map is the caller's, after the batch. */
                sc(j.row, buf, bytes);
            }
        }
        rcp[i] = rc;
        bytesp[i] = bytes;
        if (incp) incp[i] = inc;

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (--in_flight_ == 0) cv_done_.notify_all();
        }
    }
}

void KVDirectReadPool::run(const Job* jobs, int64_t n, const Scatter& scatter, int* rc, int64_t* bytes,
                            uint64_t* incarnation) {
    if (!enabled() || n <= 0) return;
    std::unique_lock<std::mutex> lk(mu_);
    jobs_   = jobs;
    n_      = n;
    scatter_ = scatter;
    rc_     = rc;
    bytes_  = bytes;
    inc_    = incarnation;
    pending_.clear();
    for (int64_t i = 0; i < n; ++i) pending_.push_back(i);
    in_flight_ = n;
    batches.fetch_add(1, std::memory_order_relaxed);
    cv_.notify_all();
    cv_done_.wait(lk, [&] { return in_flight_ == 0; });
    /* Every worker has finished: drop the per-batch references (their captures hold no ownership, but
     * a stale function object between batches is noise). */
    jobs_ = nullptr;
    n_ = 0;
    scatter_ = Scatter{};
    rc_ = nullptr;
    bytes_ = nullptr;
    inc_ = nullptr;
    pending_.clear();
}

}  /* namespace rad */
