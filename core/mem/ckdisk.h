/* ckdisk.h -- IDEAS track lever SDT (~/gpu/ds41/tp8/ideas/STATE.md item 9; HYPERFLARE-IDEAS row 12 "an NVMe tier under DRAM
 * for complete checkpoints"): a disk tier under the linear-state snapshot store.
 *
 * A ring file of fixed-size extents, one snapshot slot's bytes each (every rank's shard: HostArena slot_bytes). The prefix
 * cache WRITES THROUGH: a committed snapshot is copied to an extent by a background thread while its slot stays busy (no
 * eviction of a slot under write), so the step path never waits for a write. When the store evicts a snapshot that has its
 * extent, only the slot goes: the record stays indexed as disk-resident. A lookup whose deepest snapshot is disk-resident
 * reads it back into a slot (on the scheduler's thread) only where the read pays: read time < half the prefill time of the
 * tokens it saves over the deepest snapshot in memory (Hyperflare's rule; the rates are the measured median of the last
 * three reads and a prefill rate given at start). Overwriting the oldest extent when the ring is full drops a disk-only
 * record. The bytes read back are the bytes written (rule A).
 *
 * Owner-thread contract as HostArena's: every member but the writer thread's is called on one thread; the writer touches
 * only its queue (under mu_) and the file. */
#pragma once
#include "rad_core.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rad {

class CkDisk {
public:
    ~CkDisk();
    /* `path` a file (created / truncated), `cap_bytes` the ring's size, `slot_bytes` one extent's payload. */
    int  open(const std::string& path, int64_t cap_bytes, int64_t slot_bytes);
    void close();
    bool enabled() const { return fd_ >= 0; }
    int64_t extents() const { return n_ext_; }

    /* The extent the next write takes: a free one, else the oldest written one (its owner is returned in *evicted_tag, so
     * the cache drops a disk-only record or clears a resident one's copy; 0 = none). -1 when every extent is being written. */
    int32_t claim(uint64_t tag, uint64_t* evicted_tag);
    /* Queue the copy of `src` (slot_bytes) into extent `ext` for `tag`; src must stay unchanged until done() reports it. */
    void    write_async(int32_t ext, uint64_t tag, const void* src);
    /* Completed writes since the last call: (tag, extent, ok). */
    struct Done { uint64_t tag; int32_t ext; bool ok; };
    std::vector<Done> done();
    /* Block until every queued write has completed (tests, shutdown). */
    void    flush();
    /* Read extent `ext` (written for `tag`) into dst; false on a short read or another tag's bytes. Records its rate. */
    bool    read(int32_t ext, uint64_t tag, void* dst);
    /* An extent no record names any more (its record retired). */
    void    release(int32_t ext, uint64_t tag);
    /* The rule: a read pays when its time is under half the prefill time of `tokens` at `tok_per_s`. */
    bool    pays(int64_t tokens, double tok_per_s) const;
    double  read_ms_est() const;

    int64_t writes = 0, write_fail = 0, reads = 0, read_fail = 0, overwritten = 0;

private:
    struct Ext { uint64_t tag = 0; uint8_t state = 0; uint64_t seq = 0; };   /* state 0 free, 1 writing, 2 written */
    struct Job { int32_t ext; uint64_t tag; const void* src; };
    int     fd_ = -1;
    int64_t n_ext_ = 0, slot_bytes_ = 0, stride_ = 0;
    uint64_t seq_ = 0;
    std::vector<Ext> ext_;
    std::mutex mu_;
    std::condition_variable cv_, cv_idle_;
    std::deque<Job> q_;
    std::vector<Done> done_;
    int     busy_ = 0;
    bool    stop_ = false;
    std::thread writer_;
    double  rate_[3] = { 0, 0, 0 };   /* bytes / ms of the last three reads */
    int     n_rate_ = 0;
    void    run();
};

}  /* namespace rad */
