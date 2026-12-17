/* kvnvmepool.cpp -- see kvnvmepool.h (the NVMe KV tier's parallel O_DIRECT read pool). */
#include "mem/kvnvmepool.h"

#include "rad_core.h"

#include <algorithm>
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

int KVDirectReadPool::open(KVNvmeStore* store, int threads, int64_t pitch, int64_t payload,
                           int merge_rows) {
    close();
    if (!store || !store->enabled()) return RAD_E_INVAL;
    if (threads <= 0 || threads > 64) return RAD_E_INVAL;
    if (pitch <= 0 || payload <= 0 || pitch < payload) return RAD_E_INVAL;

    /* Item 9's switch: the caller's argument wins, -1 reads RADIANCE_KV_NVME_MERGE (the longest run in
     * rows; a value below 2 saves nothing, so it means off). Clamped to the worker's scratch bound. */
    int rows = merge_rows;
    if (rows < 0) {
        const char* v = std::getenv("RADIANCE_KV_NVME_MERGE");
        rows = v && *v ? std::atoi(v) : 0;
    }
    if (rows > kMaxMergeRows) rows = kMaxMergeRows;
    if (rows < 2) rows = 0;
    merge_rows_ = rows;

    /* One buffer a reader: a run needs `rows` pitch rows contiguous (a single job one). */
    const int64_t capacity = (int64_t)(merge_rows_ > 0 ? merge_rows_ : 1) * pitch;
    bufs_.reserve((size_t)threads);
    for (int i = 0; i < threads; ++i) {
        uint8_t* p = aligned_buf(capacity);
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
        tasks_.clear();
        task_job_idx_.clear();
    }
    order_.clear();
    store_   = nullptr;
    threads_ = 0;
    merge_rows_ = 0;
    pitch_   = 0;
    payload_ = 0;
}

void KVDirectReadPool::worker(int index) {
    uint8_t* buf = bufs_[(size_t)index];
    for (;;) {
        /* Everything this task needs is copied under the lock: the per-batch pointers, the scatter
         * and the task's own jobs are the caller's, set before the batch and cleared only after every
         * worker has finished, so a copy taken here is the batch's and the worker touches no shared
         * member while it reads. */
        Task     t{};
        int32_t  jidx[kMaxMergeRows];
        Job      jb[kMaxMergeRows];
        int*     rcp = nullptr;
        int64_t* bytesp = nullptr;
        Scatter     sc;
        uint64_t*   incp;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || !pending_.empty(); });
            if (pending_.empty()) return;   /* quit_ with nothing left: done */
            const int64_t ti = pending_.front();
            pending_.pop_front();
            t = tasks_[(size_t)ti];
            /* read_run (and the store's read) are per block, so a task never exceeds kMaxMergeRows by
             * construction (run() chunks a group by merge_rows_ <= kMaxMergeRows). */
            for (int32_t k = 0; k < t.count; ++k) {
                jidx[k] = task_job_idx_[(size_t)(t.first + k)];
                jb[k]   = jobs_[jidx[k]];
            }
            rcp = rc_;
            bytesp = bytes_;
            incp = inc_;
            sc = scatter_;
        }

        if (t.count <= 1) {
            const Job& j = jb[0];
            const int64_t i = jidx[0];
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
        } else {
            /* ITEM 9: the run. One transfer for every extent of the group; the store validates and
             * CRC-checks each block, so a block's verdict is the sequential path's and its neighbours
             * are unaffected by it. */
            uint64_t tags[kMaxMergeRows];
            int      rcs[kMaxMergeRows];
            int64_t  bs[kMaxMergeRows];
            uint64_t incs[kMaxMergeRows];
            for (int32_t k = 0; k < t.count; ++k) {
                tags[k] = jb[k].tag;
                rcs[k] = RAD_E_STATE;
                bs[k] = 0;
                incs[k] = 0;
            }
            reads.fetch_add(t.count, std::memory_order_relaxed);
            merged.fetch_add(1, std::memory_order_relaxed);
            merged_reads.fetch_add(t.count, std::memory_order_relaxed);
            const int trc = store_->read_run(t.ext0, t.count, tags, buf, rcs, bs, incp ? incs : nullptr);
            if (trc == RAD_E_INVAL || trc == RAD_E_STATE) {
                /* The call was refused as a whole (a programmer error, or a store closed under the
                 * batch): every block of it answers with that. */
                for (int32_t k = 0; k < t.count; ++k) rcs[k] = trc;
            }
            for (int32_t k = 0; k < t.count; ++k) {
                int r = rcs[k];
                if (r == RAD_OK && bs[k] != payload_) r = RAD_E_STATE;
                const int64_t i = jidx[k];
                rcp[i] = r;
                bytesp[i] = bs[k];
                if (incp) incp[i] = incs[k];
                if (r != RAD_OK) {
                    read_fail.fetch_add(1, std::memory_order_relaxed);
                } else if (sc && jb[k].row >= 0) {
                    /* The block's row inside the run's buffer: `pitch` apart, its payload first. */
                    sc(jb[k].row, buf + (int64_t)k * pitch_, bs[k]);
                }
            }
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (--in_flight_ == 0) cv_done_.notify_all();
        }
    }
}

void KVDirectReadPool::run(const Job* jobs, int64_t n, const Scatter& scatter, int* rc, int64_t* bytes,
                            uint64_t* incarnation) {
    if (!enabled() || n <= 0) return;

    /* THE BATCH'S ADJACENCY (item 9's counter, filled with merging off too): the jobs that name an
     * extent, sorted by it, grouped while the extents stay consecutive. A group of `len` read one a
     * read costs `len` transfers; merging saves `len - chunks` of them, chunks being the group split by
     * merge_rows_. A job with no extent is not part of a group: it keeps the single path's answer. */
    order_.clear();
    order_.reserve((size_t)n);
    for (int64_t i = 0; i < n; ++i)
        if (jobs[i].ext >= 0) order_.push_back(i);
    std::sort(order_.begin(), order_.end(), [jobs](int64_t a, int64_t b) {
        if (jobs[a].ext != jobs[b].ext) return jobs[a].ext < jobs[b].ext;
        return a < b;   /* stable in job order for equal extents: a group boundary, never a merge */
    });

    tasks_.clear();
    task_job_idx_.clear();
    int64_t adjacent = 0, groups = 0, longest = 0;
    {
        const int64_t m = (int64_t)order_.size();
        int64_t i = 0;
        while (i < m) {
            int64_t j = i + 1;
            int32_t last = jobs[order_[(size_t)i]].ext;
            while (j < m && jobs[order_[(size_t)j]].ext == last + 1) {
                last = jobs[order_[(size_t)j]].ext;
                ++j;
            }
            const int64_t len = j - i;
            const int64_t chunks = merge_rows_ > 0 ? (len + merge_rows_ - 1) / merge_rows_ : 1;
            adjacent += len - chunks;
            if (len >= 2) {
                ++groups;
                if (len > longest) longest = len;
            }
            if (merge_rows_ > 0) {
                for (int64_t c = i; c < j; c += merge_rows_) {
                    const int64_t cnt = (j - c) < merge_rows_ ? (j - c) : (int64_t)merge_rows_;
                    Task t{};
                    t.first = (int64_t)task_job_idx_.size();
                    t.count = (int32_t)cnt;
                    t.ext0  = jobs[order_[(size_t)c]].ext;
                    for (int64_t k = c; k < c + cnt; ++k)
                        task_job_idx_.push_back((int32_t)order_[(size_t)k]);
                    tasks_.push_back(t);
                }
            } else {
                for (int64_t k = i; k < j; ++k) {
                    Task t{};
                    t.first = (int64_t)task_job_idx_.size();
                    t.count = 1;
                    t.ext0  = jobs[order_[(size_t)k]].ext;
                    task_job_idx_.push_back((int32_t)order_[(size_t)k]);
                    tasks_.push_back(t);
                }
            }
            i = j;
        }
        /* A job whose extent is negative (a free slot, an absent block) is read by nobody: a task of
         * its own reports RAD_E_INVAL exactly as the single path always has. */
        for (int64_t k = 0; k < n; ++k) {
            if (jobs[k].ext >= 0) continue;
            Task t{};
            t.first = (int64_t)task_job_idx_.size();
            t.count = 1;
            t.ext0  = -1;
            task_job_idx_.push_back((int32_t)k);
            tasks_.push_back(t);
        }
    }
    if (adjacent > 0) this->adjacent.fetch_add(adjacent, std::memory_order_relaxed);
    if (groups > 0) this->runs.fetch_add(groups, std::memory_order_relaxed);
    if (longest > 0) {
        int64_t prev = run_max.load(std::memory_order_relaxed);
        while (longest > prev && !run_max.compare_exchange_weak(prev, longest, std::memory_order_relaxed)) {
        }
    }

    std::unique_lock<std::mutex> lk(mu_);
    jobs_   = jobs;
    n_      = n;
    scatter_ = scatter;
    rc_     = rc;
    bytes_  = bytes;
    inc_    = incarnation;
    pending_.clear();
    for (size_t t = 0; t < tasks_.size(); ++t) pending_.push_back((int64_t)t);
    in_flight_ = (int64_t)tasks_.size();
    batches.fetch_add(1, std::memory_order_relaxed);
    cv_.notify_all();
    cv_done_.wait(lk, [&] { return in_flight_ == 0; });
    /* Every worker has finished: drop the per-batch references (their captures hold no ownership, but
     * a stale function object between batches is noise). The tasks stay until the next run(). */
    jobs_ = nullptr;
    n_ = 0;
    scatter_ = Scatter{};
    rc_ = nullptr;
    bytes_ = nullptr;
    inc_ = nullptr;
    pending_.clear();
}

}  /* namespace rad */
