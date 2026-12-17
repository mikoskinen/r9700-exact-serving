/* kvnvmepool.h -- the NVMe KV tier's parallel O_DIRECT read pool (design/NVME-KV-DESIGN-1206.md §2
 * "I/O path"; item q11 on top of stage S5).
 *
 * The tier fills a step's rows one extent at a time: KVNvmeTier::ensure_ids() walks the selection and
 * each new block is a synchronous pread on the step thread (kvnvmetier.cpp fill_row -> KVNvmeStore::
 * read). A cold step's count is tens of extents, so the drive's queue is mostly empty and the step pays
 * one read latency after another. This pool overlaps them: N reader threads each own one 4 KiB-aligned
 * staging buffer of `pitch` bytes and pull extents off a shared queue, so up to N O_DIRECT reads are in
 * flight at once. That is the design's "read pool of 8 threads ... at queue depth 8-16" (§2 "I/O path"),
 * the shape llama.cpp b13024 uses (8 reader threads into a pinned slot ring).
 *
 * EXACTNESS (rule A identity, rule B batch invariance). The pool moves bytes and nothing else.
 *
 *   - The read is KVNvmeStore::read() -- the same call the sequential path makes, so the store's index
 *     validation and CRC-32C check are unchanged: an extent that was evicted, is foreign or is torn
 *     reads ABSENT, never wrong.
 *   - The caller reserves each job's row in deterministic order BEFORE the batch and passes it in the
 *     job; a worker reads the extent into its own buffer and, only on a successful check, scatters the
 *     payload into that row's plane. Two jobs never name the same row, so the workers' writes are
 *     disjoint (the caller's reservation is the proof, and it is the sequential choose_row() order).
 *   - Publication -- the row map's presence word, the LRU stamp and every counter -- is the CALLER's,
 *     single-threaded, in job order after the batch returns. A pooled run therefore leaves the tier in
 *     the same observable state as the sequential path: same rows, same clock order, same counters.
 *
 * The pool holds no tier state and never touches the tier's mutex. The caller runs one batch while it
 * owns the tier (the step thread); the workers write only their own buffer and the disjoint plane rows
 * the jobs name, and read the store through its own lock, so a worker and the store's writer thread
 * never deadlock (a worker takes the store's lock only; the caller's tier lock is not taken by any
 * worker). With the switch unset (RADIANCE_KV_NVME_READ_POOL absent / 0) the tier never builds a pool
 * and every line of its read path is the sequential one, byte for byte.
 *
 * A batch of n jobs is read by the pool's readers (min(n, threads) of them at a time); run() with n
 * <= 0 does nothing and with n == 1 still goes through a reader, so the pool is only ever a BATCH
 * accelerator by policy: the tier's single-block ensure() never calls it, and ensure_ids() takes the
 * pooled path only for a selection of more than one id.
 *
 * ITEM 9 (17.12.): THE ADJACENT-BLOCK MERGE. A ring's blocks were written in id order, so a step's
 * selection names blocks whose extents are CONSECUTIVE, and the store read one pread a block: the cold
 * fetch's 22 KiB reads one after another (vLLM #74129 merged 9,240 transfers into 70). The pool now
 * groups a batch's jobs by extent, ascending, and reads each run of consecutive extents as ONE
 * KVNvmeStore::read_run() -- up to `merge_rows` rows (kMaxMergeRows, 64) a transfer -- then scatters
 * each block of the run into its row on the store's per-block verdict. Two counters say what the
 * batch offered before anything changes: `adjacent` (the pairs a merge saves) and `runs` / `run_max`
 * (the groups and the longest one); they are filled with merging OFF too, so the counter is the
 * measurement and the merge is the change. Merging is an ENV SWITCH read at open()
 * (RADIANCE_KV_NVME_MERGE = the longest run in rows, 0 / < 2 / unset = off) unless the caller passes
 * `merge_rows`; the tier passes none, so the served form takes the deployment's switch.
 *
 * EXACTNESS of a merged run (rule A bytes, rule B batch invariance): the grouping only reorders the
 * reads, the bytes are the store's own read_run() (same index validation, same per-block CRC-32C, the
 * same absent-not-wrong verdict for a torn or foreign extent), and the scatter still happens once per
 * successful block into a row the caller reserved; publication stays the caller's, in job order. A
 * batch is therefore the same state with merging on as with it off: same rc[], same bytes[], same
 * incarnations, same rows. The one new risk the check owns -- a bad block in the MIDDLE of a run must
 * not poison its neighbours -- is a case in kvnvmemerge_test.
 */
#pragma once
#include "mem/kvnvme.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace rad {

class KVDirectReadPool {
public:
    /* One extent to read into one row. `tag` is the block id the store's index is keyed by (the CRC
     * and the index validation use it); `row` is the plane row a successful read scatters into; `block`
     * is carried for the caller only (the pool never reads it). */
    struct Job {
        int32_t  ext   = -1;
        uint64_t tag   = 0;
        int32_t  row   = -1;
        int32_t  block = -1;
    };
    /* Scatter a successful read's payload into its row. Called by a WORKER thread, once per successful
     * job, concurrently with the other workers; the caller guarantees the rows are disjoint. `payload`
     * is `bytes` long: the extent's payload (block_bytes * n_layers), layer-major inside the extent,
     * exactly what KVNvmeStore::read() returned. */
    using Scatter = std::function<void(int32_t row, const uint8_t* payload, int64_t bytes)>;

    KVDirectReadPool() = default;
    ~KVDirectReadPool();
    KVDirectReadPool(const KVDirectReadPool&)            = delete;
    KVDirectReadPool& operator=(const KVDirectReadPool&) = delete;

    /* Start `threads` readers over `store`, each with a staging buffer of `pitch` bytes (the store's
     * extent stride: KVNvmeStore::pitch). `payload` is the expected byte count of a successful read
     * (block_bytes * n_layers). RAD_E_INVAL for a null store, a non-positive pitch / payload or a
     * thread count outside [1, 64]; RAD_E_NOMEM when a buffer or the pool cannot be made (the caller
     * then keeps the sequential path).
     *
     * `merge_rows`: the longest run of consecutive extents one read may cover (item 9). 0 = merging
     * off (the batch is read one job a read, byte for byte the pre-item-9 pool). -1 (the default)
     * reads RADIANCE_KV_NVME_MERGE at open() -- the longest run in rows, clamped to [0, kMaxMergeRows]
     * and anything below 2 meaning off -- so a tier that passes no argument (kvnvmetier.cpp) takes the
     * deployment's switch and every existing four-argument call keeps its meaning. A merge_rows above
     * kMaxMergeRows is clamped. The counter `adjacent` is filled either way. */
    static constexpr int32_t kMaxMergeRows = 64;
    int  open(KVNvmeStore* store, int threads, int64_t pitch, int64_t payload, int merge_rows = -1);
    /* The longest run this pool merges (0 when merging is off). */
    int  merge_rows() const { return merge_rows_; }
    void close();
    bool enabled() const { return open_.load(std::memory_order_acquire); }
    int  threads() const { return threads_; }

    /* Read every job and return once the whole batch is done. `rc[i]` and `bytes[i]` receive job i's
     * result: RAD_OK with bytes == the payload when the store served it (and `scatter`, if set, ran),
     * the store's RAD_E_* otherwise (and nothing was scattered). Jobs whose `ext` is negative are
     * skipped with rc = RAD_E_INVAL -- the caller handles the no-extent (mirror / absent) arm itself;
     * a job whose `row` is negative is read but not scattered (a caller that wants only the bytes).
     * `rc` and `bytes` must hold n entries and stay untouched by the caller until run() returns; the
     * rows a job names must stay reserved and unreused until run() returns. Blocks until every worker
     * has finished the batch. Caller: one thread at a time (the tier's step thread). */
    void run(const Job* jobs, int64_t n, const Scatter& scatter, int* rc, int64_t* bytes,
             uint64_t* incarnation = nullptr);

    /* Counters (atomics: the workers and the caller share them). */
    std::atomic<int64_t> batches{0};     /* run() calls that dispatched >= 1 read */
    std::atomic<int64_t> reads{0};       /* jobs whose store read was attempted */
    std::atomic<int64_t> read_fail{0};   /* jobs whose store read returned an error */
    /* Item 9's adjacency counter: what the batches' consecutive extents offered, merging ON or OFF. */
    std::atomic<int64_t> adjacent{0};     /* job pairs a merge saves (cap applied): jobs - transfers */
    std::atomic<int64_t> runs{0};         /* the consecutive groups of >= 2 jobs seen */
    std::atomic<int64_t> run_max{0};      /* the longest such group */
    /* ...and what merging actually did (0 while it is off). */
    std::atomic<int64_t> merged{0};       /* read_run() transfers issued (one a group a reader) */
    std::atomic<int64_t> merged_reads{0}; /* jobs read inside those transfers */

private:
    void worker(int index);

    /* One unit of work: `count` jobs of the batch, read together when count > 1 (their extents are
     * consecutive and ext0 is the first). `first` indexes task_job_idx_. */
    struct Task {
        int64_t first = 0;
        int32_t count = 0;
        int32_t ext0  = -1;
    };

    KVNvmeStore* store_ = nullptr;
    int          threads_ = 0;
    int          merge_rows_ = 0;
    int64_t      pitch_ = 0, payload_ = 0;
    std::atomic<bool> open_{false};

    /* The caller's per-batch scratch (one thread at a time in run(), read by the workers only while
     * it holds the lock): the batch's extents sorted, the tasks, and the job index of every task's
     * jobs in task order. */
    std::vector<int64_t> order_;
    std::vector<Task>    tasks_;
    std::vector<int32_t> task_job_idx_;

    /* One staging buffer a reader (4 KiB-aligned; `pitch * capacity`, capacity = merge_rows_ or 1). */
    std::vector<uint8_t*> bufs_;

    /* One batch at a time. The caller fills `jobs_`/`scatter_`/`rc_`/`bytes_`, queues the task
     * indices, sets in_flight_ and wakes the readers; each reader pops an index, processes its task,
     * and decrements in_flight_; the caller waits for 0. */
    std::mutex              mu_;
    std::condition_variable cv_, cv_done_;
    const Job*              jobs_ = nullptr;
    int64_t                 n_ = 0, in_flight_ = 0;
    std::deque<int64_t>     pending_;
    Scatter                 scatter_;
    int*                    rc_ = nullptr;
    int64_t*                bytes_ = nullptr;
    uint64_t*               inc_ = nullptr;   /* the incarnations KVNvmeStore::read validated */
    bool                    quit_ = false;
    std::vector<std::thread> readers_;
};

}  /* namespace rad */
