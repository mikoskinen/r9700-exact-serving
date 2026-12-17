/* kvnvme.cpp -- see kvnvme.h (design/NVME-KV-DESIGN-1206.md §2, §6; stage S1). */
#include "mem/kvnvme.h"

#include "net/node_link.h"   /* net::crc32c: the pack's CRC-32C, SSE4.2 where the CPU has it */
#include "rad_internal.h"

#include <cstdlib>
#include <cstring>

namespace rad {
namespace {

/* An aligned staging buffer of `bytes`, made once a thread and reused. The write side needs one for
 * the pitch tail (a block is 6.5 pages) and the non-row read path for a caller's unaligned buffer. */
struct Stage {
    uint8_t* p = nullptr;
    int64_t  bytes = 0;
    ~Stage() { std::free(p); }
    uint8_t* get(int64_t n) {
        if (p && bytes >= n) return p;
        std::free(p);
        p = nullptr;
        bytes = 0;
        if (posix_memalign((void**)&p, (size_t)DirectFile::alignment(), (size_t)n) != 0 || !p) {
            p = nullptr;
            return nullptr;
        }
        bytes = n;
        return p;
    }
};

/* One thread's staging buffer (the writer's own, and one a reading thread's bounces share). */
Stage& tls_stage() {
    static thread_local Stage s;
    return s;
}

}  /* namespace */

KVNvmeStore::~KVNvmeStore() { close(); }

int64_t KVNvmeStore::row_pitch(int64_t block_bytes) {
    return block_bytes > 0 ? align_up(block_bytes, DirectFile::alignment()) : 0;
}

int KVNvmeStore::open(const std::string& path, int64_t cap_bytes, int64_t block_bytes,
                      int64_t id_space, uint32_t generation, bool allow_buffered) {
    close();
    if (path.empty() || block_bytes <= 0 || id_space <= 0) return RAD_E_INVAL;
    const int64_t pitch = row_pitch(block_bytes);
    if (cap_bytes < pitch) return RAD_E_INVAL;
    const int64_t n_ext = cap_bytes / pitch;

    int flags = RAD_DIO_READ | RAD_DIO_WRITE | RAD_DIO_CREATE | RAD_DIO_TRUNC;
    if (allow_buffered) flags |= RAD_DIO_ALLOW_BUFFERED;
    RAD_TRY(file_.open(path.c_str(), flags));

    block_bytes_ = block_bytes;
    pitch_ = pitch;
    extents_ = n_ext;
    generation_ = generation;
    direct_ = file_.direct();
    ext_.assign((size_t)n_ext, Ext{});
    index_.assign((size_t)id_space, Entry{});
    free_.clear();
    free_.reserve((size_t)n_ext);
    for (int64_t i = n_ext - 1; i >= 0; --i) free_.push_back((int32_t)i);
    ready_.clear();
    {
        std::lock_guard<std::mutex> lk(mu_);
        q_.clear();
        done_.clear();
        busy_ = 0;
        seq_ = 0;
        incarnation_ = 0;
        stop_ = false;
    }
    open_.store(true, std::memory_order_release);
    writer_ = std::thread([this] { run(); });
    RAD_INFO("kv nvme: ring %s, %lld extents of %lld B (%lld B a block, +%lld B pitch), id space "
             "%lld, generation %u, %s",
             path.c_str(), (long long)n_ext, (long long)pitch, (long long)block_bytes,
             (long long)(pitch - block_bytes), (long long)id_space, generation,
             direct_ ? "O_DIRECT" : "buffered (no O_DIRECT on this filesystem)");
    return RAD_OK;
}

void KVNvmeStore::close() {
    if (writer_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        writer_.join();   /* queued writes complete before the thread returns */
    }
    open_.store(false, std::memory_order_release);
    file_.close();
    {
        std::lock_guard<std::mutex> lk(mu_);
        ext_.clear();
        index_.clear();
        free_.clear();
        ready_.clear();
        q_.clear();
        done_.clear();
        busy_ = 0;
        seq_ = 0;
        incarnation_ = 0;
        stop_ = false;
    }
    extents_ = 0;
    direct_ = false;
}

bool KVNvmeStore::direct() const { return file_.direct(); }

bool KVNvmeStore::transfer(bool write, void* buf, int64_t off, int64_t bytes) {
    const int64_t A = DirectFile::alignment();
    transfers.fetch_add(1, std::memory_order_relaxed);
    if (off % A != 0 || bytes % A != 0 || ((uintptr_t)buf % (uintptr_t)A) != 0) {
        /* Unreachable by construction: every buffer is a pitch row or the thread's staging buffer,
         * every offset an extent boundary, every length a pitch. A non-zero counter here is a layout
         * bug (the design's test (5)). */
        unaligned.fetch_add(1, std::memory_order_relaxed);
        RAD_ERR("kv nvme: refusing an unaligned %s: %lld B at offset %lld from %p",
                write ? "write" : "read", (long long)bytes, (long long)off, buf);
        return false;
    }
    const int rc = write ? file_.write_at(buf, off, bytes) : file_.read_at(buf, off, bytes);
    return rc == RAD_OK;
}

int32_t KVNvmeStore::claim(uint64_t tag, uint64_t* evicted_tag) {
    if (evicted_tag) *evicted_tag = kNoneTag;
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_.load(std::memory_order_relaxed)) return -1;
    if (tag >= index_.size()) {
        static std::atomic<int> said{0};
        if (!said.exchange(1))
            RAD_ERR("kv nvme: block id %llu is outside the index's id space (%lld); the plan's n_blocks "
                    "must be passed to open()", (unsigned long long)tag, (long long)index_.size());
        return -1;
    }

    Entry& ie = index_[(size_t)tag];
    if (ie.state == 2 && ie.extent >= 0 && ie.extent < extents_) {
        /* The block is rewritten: its old copy's extent goes back at once (the new write names the
         * extent the index will point to; nothing reads the old one any more). */
        Ext& old = ext_[(size_t)ie.extent];
        if (old.state == 2 && old.tag == tag) {
            old = Ext{};
            free_.push_back(ie.extent);
        }
    }
    /* A writing extent of this tag is left alone: its completion sees the index pointing elsewhere and
     * drops itself (done()), freeing the extent then. */

    int32_t pick = -1;
    if (!free_.empty()) {
        pick = free_.back();
        free_.pop_back();
    } else {
        /* The ring's oldest RESIDENT extent: the front of the completion log. An entry whose extent has
         * been released or re-claimed since (its seq moved) is dropped here; the extent's new claim
         * puts it back in the log when that write completes. */
        while (!ready_.empty()) {
            const std::pair<int32_t, uint64_t> front = ready_.front();
            ready_.pop_front();
            Ext& x = ext_[(size_t)front.first];
            if (x.state != 2 || x.seq != front.second) continue;
            if (evicted_tag) *evicted_tag = x.tag;
            if (x.tag < index_.size() && index_[(size_t)x.tag].extent == front.first)
                index_[(size_t)x.tag] = Entry{};
            x = Ext{};
            evicted.fetch_add(1, std::memory_order_relaxed);
            pick = front.first;
            break;
        }
        if (pick < 0) {
            /* S4-FIX (15.12.): THE RING, NOT THE LOG, IS THE AUTHORITY. The completion-order deque
             * can be exhausted (its stale entries popped) while ext_ still holds resident extents
             * -- the 15.12. s4fix2-m32ax cell's stop: a completion's claim found nothing and the
             * step failed with RAD_E_STATE ("called in the wrong phase") at a step that completed
             * six blocks. The log is an ORDER, not the set: take the OLDEST resident extent by its
             * claim seq, which is exactly the one the log's front would name if its entry had
             * survived, and evict it the same way. A step never fails where an evictable extent
             * exists; the victim is the same extent the order names. */
            int64_t oldest = (int64_t)1 << 62;
            int32_t best = -1;
            for (int32_t i = 0; i < extents_; ++i) {
                const Ext& x = ext_[(size_t)i];
                if (x.state != 2 || x.seq <= 0) continue;
                if ((int64_t)x.seq < oldest) { oldest = (int64_t)x.seq; best = i; }
            }
            if (best >= 0) {
                Ext& x = ext_[(size_t)best];
                if (evicted_tag) *evicted_tag = x.tag;
                if (x.tag < index_.size() && index_[(size_t)x.tag].extent == best)
                    index_[(size_t)x.tag] = Entry{};
                x = Ext{};
                evicted.fetch_add(1, std::memory_order_relaxed);
                claim_scan.fetch_add(1, std::memory_order_relaxed);
                pick = best;
            }
        }
        if (pick < 0) return -1;   /* nothing resident and nothing in flight: every extent is being written */
    }

    Ext& e = ext_[(size_t)pick];
    e.tag = tag;
    e.state = 1;
    e.seq = ++seq_;
    ie.extent = pick;
    ie.state = 1;
    ie.generation = generation_;
    ie.incarnation = ++incarnation_;
    ie.crc = 0;
    /* The completion log only ever needs the ring's resident positions; a released or rewritten
     * extent's stale entry is dropped here rather than kept until an eviction walks past it, so a
     * long-lived store cannot grow it without bound. Order is completion order either way. */
    if (ready_.size() > (size_t)(2 * extents_)) {
        std::deque<std::pair<int32_t, uint64_t>> keep;
        for (const std::pair<int32_t, uint64_t>& p : ready_) {
            const Ext& x = ext_[(size_t)p.first];
            if (x.state == 2 && x.seq == p.second) keep.push_back(p);
        }
        ready_.swap(keep);
    }
    return pick;
}

void KVNvmeStore::write_async(int32_t ext, uint64_t tag, const void* src) {
    if (!src) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_.load(std::memory_order_relaxed)) return;
    if (ext < 0 || ext >= extents_ || tag >= index_.size()) return;
    const Ext& e = ext_[(size_t)ext];
    const Entry& ie = index_[(size_t)tag];
    if (e.state != 1 || e.tag != tag || e.seq == 0) return;
    if (ie.state != 1 || ie.extent != ext) return;   /* a later claim moved the tag */
    Job j{ext, tag, ie.incarnation, e.seq, src};
    q_.push_back(j);
    ++busy_;
    cv_.notify_one();
}

void KVNvmeStore::run() {
    Stage& stage = tls_stage();
    const int64_t block = block_bytes_, pitch = pitch_;

    for (;;) {
        Job j{};
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
            if (q_.empty()) return;   /* stop_ with nothing left */
            j = q_.front();
            q_.pop_front();
        }

        bool ok = false;
        uint64_t crc = 0;
        /* The extent is the payload plus a zeroed tail: staged, because a block is 6.5 pages and the
         * source row is only block_bytes long. The CRC covers the payload the index will name. */
        uint8_t* buf = stage.get(pitch);
        if (buf) {
            std::memcpy(buf, j.src, (size_t)block);
            if (pitch > block) std::memset(buf + block, 0, (size_t)(pitch - block));
            crc = net::crc32c(j.src, (size_t)block);
            ok = transfer(true, buf, (int64_t)j.ext * pitch, pitch);
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            done_.push_back(Completion{j.ext, j.tag, j.incarnation, j.seq, generation_, crc, ok});
            --busy_;
        }
        cv_idle_.notify_all();
    }
}

std::vector<KVNvmeStore::Done> KVNvmeStore::done() {
    /* THE SWAP AND THE APPLY ARE ONE CRITICAL SECTION. As two, a completion could be out of `done_`
     * but not yet applied while another thread's done() ran: that caller saw an empty log, returned,
     * and read the index as `writing` (state 1) for a write that had landed -- `resident()` false.
     * The tier's settle checks read the index right after drain(), so a concurrent drain (the
     * doorbell service thread runs its own drain() on every bell pass) turned a successful tail
     * write into "a partial block could not be written ... has no source" (the 08.12 S3-P gate,
     * step 4397, with writes/bad/absent/io_fail all consistent with a write that had in fact
     * succeeded). Callers may read the index as soon as done() returns; that promise is only true
     * when the apply cannot lag the swap. The writer thread needs this lock only to push a
     * completion, and the apply is a handful of stores each, so holding it across the loop costs
     * microseconds, never a wait it could hang on. */
    std::vector<Done> out;
    std::lock_guard<std::mutex> lk(mu_);
    out.reserve(done_.size());
    for (const Completion& c : done_) {
        out.push_back(Done{c.tag, c.ext, c.ok});
        if (c.ext < 0 || c.ext >= extents_) continue;
        Ext& e = ext_[(size_t)c.ext];
        const bool ours = e.state == 1 && e.tag == c.tag && e.seq == c.seq;
        if (!ours) continue;   /* the extent was re-claimed under a later write; it is not ours */
        Entry* ie = c.tag < index_.size() ? &index_[(size_t)c.tag] : nullptr;
        const bool current = ie && ie->state == 1 && ie->extent == c.ext && ie->incarnation == c.incarnation;
        if (current && c.generation == generation_) {
            if (c.ok) {
                e.state = 2;
                ie->state = 2;
                ie->crc = c.crc;
                /* Resident from now on: it joins the ring's eviction order (completion order, which
                 * for the one writer thread is claim order). */
                ready_.push_back({c.ext, c.seq});
                writes.fetch_add(1, std::memory_order_relaxed);
            } else {
                e = Ext{};
                free_.push_back(c.ext);
                *ie = Entry{};
                write_fail.fetch_add(1, std::memory_order_relaxed);
            }
            continue;
        }
        /* The claim moved or the block was released while the write was in flight: the bytes are
         * nobody's. A failed write keeps its count distinct from a stale one. */
        e = Ext{};
        free_.push_back(c.ext);
        if (c.ok) stale_write.fetch_add(1, std::memory_order_relaxed);
        else write_fail.fetch_add(1, std::memory_order_relaxed);
    }
    done_.clear();
    return out;
}

void KVNvmeStore::flush() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_idle_.wait(lk, [&] { return busy_ == 0; });
}

int KVNvmeStore::read(int32_t ext, uint64_t tag, void* dst, int64_t* bytes, uint64_t* incarnation) {
    if (incarnation) *incarnation = 0;
    if (!dst || !bytes) return RAD_E_INVAL;
    const int64_t cap = *bytes;
    *bytes = 0;

    Entry e;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_.load(std::memory_order_relaxed)) return RAD_E_STATE;
        if (ext < 0 || ext >= extents_ || tag >= index_.size()) return RAD_E_INVAL;
        e = index_[(size_t)tag];
        if (e.generation != generation_) {
            generation_fail.fetch_add(1, std::memory_order_relaxed);
            return RAD_E_STATE;   /* another run's extent (a restart truncated the ring) */
        }
        if (e.state != 2 || e.extent != ext) {
            read_absent.fetch_add(1, std::memory_order_relaxed);
            return RAD_E_STATE;
        }
    }
    if (cap < block_bytes_) return RAD_E_INVAL;

    /* The row path: an aligned buffer holding a pitch takes the extent straight off the driver (one
     * pread, no copy). Anything else stages, then copies the payload out. */
    const bool row = cap >= pitch_ &&
                     ((uintptr_t)dst % (uintptr_t)DirectFile::alignment()) == 0;
    uint8_t* buf = row ? (uint8_t*)dst : tls_stage().get(pitch_);
    if (!buf) return RAD_E_NOMEM;
    if (!row) bounced.fetch_add(1, std::memory_order_relaxed);

    if (!transfer(false, buf, (int64_t)ext * pitch_, pitch_)) {
        read_io_fail.fetch_add(1, std::memory_order_relaxed);
        return RAD_E_IO;
    }
    /* The extent is the payload the index's CRC covers. A torn or foreign extent -- one evicted and
     * rewritten between the check above and this read, or the driver's bytes damaged -- fails it and
     * reads absent, never wrong. */
    if (net::crc32c(buf, (size_t)block_bytes_) != e.crc) {
        crc_fail.fetch_add(1, std::memory_order_relaxed);
        return RAD_E_STATE;
    }
    if (!row) std::memcpy(dst, buf, (size_t)block_bytes_);
    *bytes = block_bytes_;
    if (incarnation) *incarnation = e.incarnation;
    reads.fetch_add(1, std::memory_order_relaxed);
    read_bytes.fetch_add(block_bytes_, std::memory_order_relaxed);
    return RAD_OK;
}

/* ITEM 9: n consecutive extents in one transfer, per-block validation and CRC exactly as read(). See
 * kvnvme.h for the contract. */
int KVNvmeStore::read_run(int32_t ext0, int64_t n, const uint64_t* tags, void* dst, int* rc,
                          int64_t* bytes, uint64_t* incarnation) {
    if (!dst || !tags || !rc || !bytes || n <= 0 || ext0 < 0) return RAD_E_INVAL;
    const int64_t A = DirectFile::alignment();
    if (((uintptr_t)dst % (uintptr_t)A) != 0) return RAD_E_INVAL;

    const int64_t block = block_bytes_, pitch = pitch_;
    std::vector<Entry>   ent((size_t)n);
    std::vector<uint8_t> usable((size_t)n, 0);   /* the pair validated: its payload is in this run */
    std::vector<uint8_t> bad_id((size_t)n, 0);   /* the tag is outside the id space */
    int64_t present = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_.load(std::memory_order_relaxed)) return RAD_E_STATE;
        if ((int64_t)ext0 + n > extents_) return RAD_E_INVAL;   /* past the ring: refused, nothing read */
        for (int64_t i = 0; i < n; ++i) {
            const uint64_t tag = tags[i];
            if (tag >= index_.size()) { bad_id[(size_t)i] = 1; continue; }
            ent[(size_t)i] = index_[(size_t)tag];
            const Entry& e = ent[(size_t)i];
            if (e.generation != generation_) {
                generation_fail.fetch_add(1, std::memory_order_relaxed);
                continue;   /* another run's extent (a restart truncated the ring) */
            }
            if (e.state != 2 || e.extent != ext0 + (int32_t)i) {
                read_absent.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            usable[(size_t)i] = 1;
            ++present;
        }
    }

    /* The call is well-formed (a refusal above left rc[] untouched): every block's answer starts
     * ABSENT -- a pair that does not validate is reported, never served. */
    for (int64_t i = 0; i < n; ++i) {
        rc[i] = bad_id[(size_t)i] ? RAD_E_INVAL : RAD_E_STATE;
        bytes[i] = 0;
        if (incarnation) incarnation[i] = 0;
    }
    if (present == 0) return RAD_OK;   /* every block absent: rc[] says so, nothing to read */

    /* ONE pread for the whole span. It covers an absent block's extent too when the run has one: those
     * bytes are in the ring, are nobody's, and are discarded -- reading them costs the drive a pitch,
     * not a second transfer. */
    if (!transfer(false, dst, (int64_t)ext0 * pitch, n * pitch)) {
        read_io_fail.fetch_add(present, std::memory_order_relaxed);
        for (int64_t i = 0; i < n; ++i)
            if (usable[(size_t)i]) rc[i] = RAD_E_IO;
        return RAD_E_IO;
    }
    int64_t served = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (!usable[(size_t)i]) continue;
        const uint8_t* p = (const uint8_t*)dst + i * pitch;
        if (net::crc32c(p, (size_t)block) != ent[(size_t)i].crc) {
            crc_fail.fetch_add(1, std::memory_order_relaxed);
            rc[i] = RAD_E_STATE;   /* torn / foreign: absent for THIS block, its neighbours unaffected */
            continue;
        }
        rc[i] = RAD_OK;
        bytes[i] = block;
        if (incarnation) incarnation[i] = ent[(size_t)i].incarnation;
        ++served;
    }
    merged_reads.fetch_add(1, std::memory_order_relaxed);
    merged_blocks.fetch_add(served, std::memory_order_relaxed);
    reads.fetch_add(served, std::memory_order_relaxed);
    read_bytes.fetch_add(served * block, std::memory_order_relaxed);
    return RAD_OK;
}

void KVNvmeStore::release(int32_t ext, uint64_t tag) {    std::lock_guard<std::mutex> lk(mu_);
    if (!open_.load(std::memory_order_relaxed)) return;
    if (ext < 0 || ext >= extents_ || tag >= index_.size()) return;
    Ext& e = ext_[(size_t)ext];
    if (e.state != 2 || e.tag != tag) return;   /* a writing extent is released by its completion */
    Entry& ie = index_[(size_t)tag];
    if (ie.extent != ext) return;
    e = Ext{};
    ie = Entry{};
    free_.push_back(ext);
    released.fetch_add(1, std::memory_order_relaxed);
}

int32_t KVNvmeStore::extent_of(uint64_t tag) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_.load(std::memory_order_relaxed) || tag >= index_.size()) return -1;
    const Entry& e = index_[(size_t)tag];
    return e.state == 2 ? e.extent : -1;
}

bool KVNvmeStore::resident(uint64_t tag) const { return extent_of(tag) >= 0; }

uint64_t KVNvmeStore::incarnation_of(uint64_t tag) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_.load(std::memory_order_relaxed) || tag >= index_.size()) return 0;
    const Entry& e = index_[(size_t)tag];
    return e.state == 2 ? e.incarnation : 0;
}

int64_t KVNvmeStore::free_extents() const {
    std::lock_guard<std::mutex> lk(mu_);
    return (int64_t)free_.size();
}

}  /* namespace rad */
