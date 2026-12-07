/* kvnvmetier.cpp -- the NVMe KV tier's host row cache (see kvnvmetier.h for the contract).
 *
 * Threads. S2's fetch driver is the engine's host step path (the per-step probe) and the write path
 * is the store's own writer thread, so this file takes one mutex around the maps and the row state;
 * the fetch itself is a synchronous pread on the caller's thread, which is exactly the S2 wait ("the
 * attention waits for the real selection"). The resolve reads row_map() through the kernel without
 * this lock: a block's row id is written once and then stays until that row is given back, and a
 * given-back row is never re-handed to another block while a launch could still name it (the caller
 * evicts only rows nothing of the step that just ran reads). S3's read pool and prefetch widen both.
 */
#include "mem/kvnvmetier.h"

#include "rad_core.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rad {

namespace {

/* A `n`-byte buffer aligned for DirectFile: the plane's rows and the store's staging buffer both go
 * through an O_DIRECT transfer on the read path, so they are aligned by construction. */
uint8_t* aligned_new(int64_t n) {
    void* p = nullptr;
    if (n <= 0) return nullptr;
    const size_t a = (size_t)DirectFile::alignment();
    if (posix_memalign(&p, a, ((size_t)n + a - 1) / a * a) != 0) return nullptr;
    return (uint8_t*)p;
}

}  /* namespace */

bool KVNvmeTier::switch_on() {
    /* Read once: the switch is a start-time knob, and the arch declares a different resolve op under it
     * (arch/common/rad_arch.h kv_resolve_rows_declare), so it must not change under a live program. */
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_KV_NVME");
        return e && *e && std::atoi(e) > 0;
    }();
    return on;
}

KVNvmeTier::~KVNvmeTier() { close(); }

int KVNvmeTier::open(const Cfg& c) {
    if (open_) return RAD_E_STATE;
    if (c.blocks <= 0 || c.block_bytes <= 0 || c.n_layers <= 0 || c.cap_bytes <= 0 || c.path.empty())
        return RAD_E_INVAL;
    const int64_t payload = c.block_bytes * c.n_layers;   /* one block, every layer: the extent */
    if (c.cap_bytes < KVNvmeStore::row_pitch(payload)) return RAD_E_INVAL;
    /* The ring holds at least one row's worth; rows are what the plane can carry. */
    const int64_t rows = c.rows > 0 ? c.rows : (c.blocks < 1024 ? c.blocks : int64_t{1024});
    if (rows > c.blocks) return RAD_E_INVAL;

    if (store_.open(c.path, c.cap_bytes, payload, c.blocks, c.generation, c.allow_buffered) != RAD_OK)
        return RAD_E_IO;

    row_.assign((size_t)rows, KVNvmeRow{});
    row_map_.assign((size_t)c.blocks, -1);
    bad_.assign((size_t)c.blocks, 0);
    free_rows_.clear();
    for (int64_t r = rows - 1; r >= 0; --r) free_rows_.push_back((int32_t)r);   /* lowest first */
    stage_ = aligned_new(store_.pitch());
    if (!stage_) {
        store_.close();
        return RAD_E_NOMEM;
    }
    blocks_       = c.blocks;
    rows_         = rows;
    block_bytes_  = c.block_bytes;
    n_layers_     = c.n_layers;
    layer_stride_ = 0;   /* bind_mirror() */
    plane_        = nullptr;
    plane_bytes_  = 0;
    clock_        = 0;
    pending_      = 0;
    wb_.clear();
    open_         = true;
    return RAD_OK;
}

void KVNvmeTier::close() {
    if (!open_) return;
    flush();
    {
        std::lock_guard<std::mutex> lk(mu_);
        wb_.clear();
        row_.clear();
        row_map_.clear();
        bad_.clear();
        free_rows_.clear();
    }
    std::free(stage_);
    stage_ = nullptr;
    store_.close();
    open_ = false;
    /* The plane is the caller's memory: this file never frees it. */
    plane_ = nullptr;
    plane_bytes_ = 0;
    mirror_ = nullptr;
    layer_stride_ = 0;
}

void KVNvmeTier::bind_mirror(const uint8_t* mirror, int64_t layer_stride) {
    mirror_ = mirror;
    layer_stride_ = layer_stride;
}

int KVNvmeTier::bind_plane(uint8_t* plane, int64_t bytes) {
    if (!plane) return RAD_E_INVAL;
    if (bytes < plane_bytes()) return RAD_E_INVAL;
    if (((uintptr_t)plane & (uintptr_t)(DirectFile::alignment() - 1)) != 0) return RAD_E_INVAL;
    plane_ = plane;
    plane_bytes_ = bytes;
    return RAD_OK;
}

const uint8_t* KVNvmeTier::plane_layer(int64_t layer) const {
    if (!plane_ || layer < 0 || layer >= n_layers_) return nullptr;
    return plane_ + layer * rows_ * block_bytes_;
}

uint8_t* KVNvmeTier::plane_layer(int64_t layer) {
    if (!plane_ || layer < 0 || layer >= n_layers_) return nullptr;
    return plane_ + layer * rows_ * block_bytes_;
}

const uint8_t* KVNvmeTier::source(int32_t block, int64_t layer, int32_t* row) const {
    if (row) *row = -1;
    /* An id outside the space has no address at all: answering one would be a wild pointer a kernel
     * would read (the resolve validates its ids, but this file must not depend on a caller's check). */
    if (block < 0 || (int64_t)block >= blocks_ || layer < 0 || layer >= n_layers_) return nullptr;
    const int32_t r = (int64_t)block < (int64_t)row_map_.size() ? row_map_[(size_t)block] : -1;
    if (row) *row = r;
    if (r >= 0) {
        const uint8_t* p = plane_layer(layer);
        return p ? p + (int64_t)r * block_bytes_ : nullptr;
    }
    /* No row: today's source, the mirror. S4 is the stage that removes this fallback. */
    if (!mirror_ || layer < 0 || layer >= n_layers_) return nullptr;
    return mirror_ + layer * layer_stride_ + (int64_t)block * block_bytes_;
}

bool KVNvmeTier::bad(int32_t block) const {
    return block >= 0 && (int64_t)block < (int64_t)bad_.size() && bad_[(size_t)block] != 0;
}

void KVNvmeTier::scatter_row(int32_t row, const uint8_t* payload) {
    /* The extent is one block, every layer, contiguous; a row is one layer's row of block_bytes at
     * l * rows * block_bytes + row * block_bytes. */
    for (int64_t l = 0; l < n_layers_; ++l) {
        uint8_t* dst = plane_layer(l);
        if (!dst) continue;
        std::memcpy(dst + (int64_t)row * block_bytes_, payload + l * block_bytes_, (size_t)block_bytes_);
    }
}

void KVNvmeTier::gather_block(int32_t block, uint8_t* payload) const {
    for (int64_t l = 0; l < n_layers_; ++l) {
        const uint8_t* src = mirror_ + l * layer_stride_ + (int64_t)block * block_bytes_;
        std::memcpy(payload + l * block_bytes_, src, (size_t)block_bytes_);
    }
}

int64_t KVNvmeTier::drain() {
    int64_t n = 0;
    if (!store_.enabled()) return 0;
    std::vector<KVNvmeStore::Done> d = store_.done();
    if (d.empty()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (const KVNvmeStore::Done& x : d) {
        ++n;
        /* The buffer a write read is free once its write completed, whether or not it was refused. */
        for (auto it = wb_.begin(); it != wb_.end(); ++it) {
            if (it->block == (int32_t)x.tag) {
                if (pending_ > 0) --pending_;
                wb_.erase(it);
                break;
            }
        }
        if (!x.ok) ++io_fail;
    }
    return n;
}

int32_t KVNvmeTier::choose_row(int32_t /*block*/) {
    /* A FREE row only. The tier never reuses a row on its own: the engine issues a step ahead, so a
     * launch still in flight on the card may be reading any row this side still maps, and re-scattering
     * one under it would serve another block's bytes (the hazard bks.h's slot rule names for slots).
     * The only statement that nothing reads a block any more is the caller's evict(), which is what
     * puts its row back here; the hot-cache policy that decides WHEN to evict is S3. */
    if (free_rows_.empty()) return -1;
    const int32_t r = free_rows_.back();   /* lowest first */
    free_rows_.pop_back();
    return r;
}

void KVNvmeTier::release_row(int32_t row) {
    const int32_t b = row_[(size_t)row].block;
    if (b >= 0 && (size_t)b < row_map_.size() && row_map_[(size_t)b] == row)
        row_map_[(size_t)b] = -1;
    row_[(size_t)row].block = -1;
    row_[(size_t)row].pinned = 0;
    row_[(size_t)row].lru = 0;
    free_rows_.push_back(row);
    ++evictions;
}

int KVNvmeTier::write_back(int32_t block) {
    if (!open_) return RAD_OK;
    if (block < 0 || (int64_t)block >= blocks_) return RAD_E_INVAL;
    if (!mirror_ || layer_stride_ <= 0) return RAD_E_STATE;   /* S2's authority is the mirror */
    std::lock_guard<std::mutex> lk(mu_);
    if (store_.extent_of((uint64_t)block) >= 0) return RAD_OK;   /* already there */
    /* One aligned pitch buffer per write in flight: the store reads it until done() reports it. */
    Wb w;
    w.block = block;
    w.buf.reset(aligned_new(store_.pitch()));
    if (!w.buf) return RAD_E_NOMEM;
    std::memset(w.buf.get(), 0, (size_t)store_.pitch());
    gather_block(block, w.buf.get());
    uint64_t ev = KVNvmeStore::kNoneTag;
    const int32_t ext = store_.claim((uint64_t)block, &ev);
    if (ext < 0) return RAD_E_STATE;   /* every extent still writing: try again after drain() */
    store_.write_async(ext, (uint64_t)block, w.buf.get());
    wb_.push_back(std::move(w));
    ++pending_;
    ++write_backs;
    if (ev != KVNvmeStore::kNoneTag) {
        /* The store's ring dropped this block's extent. Its row still holds the bytes, so nothing is
         * lost: the row stays valid and a later eviction writes the block back again (extent_of is
         * -1 then). */
    }
    return RAD_OK;
}

int KVNvmeTier::ensure(int32_t block, int64_t* fetched) {
    if (fetched) *fetched = 0;
    if (!open_) return RAD_OK;   /* off: the caller reads the mirror, as today */
    if (block < 0 || (int64_t)block >= blocks_) return RAD_E_INVAL;
    drain();
    std::lock_guard<std::mutex> lk(mu_);
    if (bad_[(size_t)block]) { ++fills_failed; return RAD_E_STATE; }
    if (row_map_[(size_t)block] >= 0) {
        row_[(size_t)row_map_[(size_t)block]].lru = ++clock_;
        ++row_hits;
        return RAD_OK;
    }
    const int32_t row = choose_row(block);
    if (row < 0) { ++rows_full; ++fills_failed; return RAD_E_NOMEM; }

    /* The extent first: the store checks the payload's CRC on every read, so a torn or foreign
     * extent is absent and this falls through to the mirror -- never a wrong row. */
    const int32_t ext = store_.extent_of((uint64_t)block);
    if (ext >= 0) {
        int64_t bytes = store_.pitch();
        std::memset(stage_, 0, (size_t)store_.pitch());
        const int rc = store_.read(ext, (uint64_t)block, stage_, &bytes);
        if (rc == RAD_OK && bytes == block_bytes_ * n_layers_) {
            scatter_row(row, stage_);
            row_[(size_t)row].block = block;
            row_[(size_t)row].lru = ++clock_;
            /* The row's bytes are visible before the word that names them: the resolve reads
             * row_map[block] over the link and then the row (design §2 "I/O path"). */
            std::atomic_thread_fence(std::memory_order_release);
            row_map_[(size_t)block] = row;
            ++from_store;
            if (fetched) *fetched = 1;
            return RAD_OK;
        }
        if (rc == RAD_E_IO) {
            /* The driver refused the transfer: the store's bytes are unread, which is not a verdict on
             * them. Give the row back and report; the caller's next step retries. */
            free_rows_.push_back(row);
            ++io_fail;
            ++fills_failed;
            return RAD_E_IO;
        }
        /* RAD_E_STATE: absent, or the payload's CRC did not match. A block whose extent is in the
         * store's index but whose bytes are not its own is the failure the tier must never serve, so
         * it is marked bad and the step fails by name. */
        bad_[(size_t)block] = 1;
        ++bad_blocks;
        ++fills_failed;
        free_rows_.push_back(row);
        return RAD_E_STATE;
    }

    /* No extent yet: the host mirror is where the bytes are (S2 keeps it; S4 removes this arm). The
     * copy is the same bytes the resolve reads from the mirror today, so the row is exact by
     * construction. Its extent is written by the caller's evict() (write-on-eviction), never here: a
     * block may still be the sequence's partial tail, and a partly written extent would be stale. */
    if (!mirror_ || layer_stride_ <= 0) {
        free_rows_.push_back(row);
        ++fills_failed;
        return RAD_E_STATE;
    }
    for (int64_t l = 0; l < n_layers_; ++l) {
        const uint8_t* src = mirror_ + l * layer_stride_ + (int64_t)block * block_bytes_;
        uint8_t* dst = plane_layer(l);
        if (dst) std::memcpy(dst + (int64_t)row * block_bytes_, src, (size_t)block_bytes_);
    }
    row_[(size_t)row].block = block;
    row_[(size_t)row].lru = ++clock_;
    std::atomic_thread_fence(std::memory_order_release);   /* as above: bytes, then the presence word */
    row_map_[(size_t)block] = row;
    ++from_mirror;
    if (fetched) *fetched = 1;
    return RAD_OK;
}

int KVNvmeTier::ensure_ids(const int32_t* ids, int64_t n, int64_t* fetched, int64_t* missing) {
    if (fetched) *fetched = 0;
    if (missing) *missing = 0;
    if (!open_) return RAD_OK;
    int64_t f = 0, m = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = ids[i];
        if (b < 0) continue;                     /* a free slot names no block */
        if (b >= (int32_t)blocks_) continue;     /* not this group's id: nothing the tier can hold */
        int64_t got = 0;
        const int rc = ensure(b, &got);
        if (rc != RAD_OK) return rc;             /* a refused payload fails the whole step */
        f += got;                                /* RAD_OK: the block has a row */
    }
    if (fetched) *fetched = f;
    if (missing) *missing = m;
    return RAD_OK;
}

int KVNvmeTier::evict(int32_t block) {
    if (!open_) return RAD_OK;
    if (block < 0 || (int64_t)block >= blocks_) return RAD_E_INVAL;
    std::lock_guard<std::mutex> lk(mu_);
    const int32_t row = row_map_[(size_t)block];
    if (row < 0) return RAD_OK;
    /* A pinned row is the caller's: it said it needs the block, so the only way to give it back is
     * unpin() first. Nothing else in this file ever frees a row. */
    if (row_[(size_t)row].pinned) return RAD_E_STATE;
    /* Write-on-eviction: the row's bytes go to the store before the row can be reused, so no block is
     * ever lost by a reuse. A block already in the store costs nothing (it is a clean copy). */
    if (store_.extent_of((uint64_t)block) < 0 && mirror_ && layer_stride_ > 0) {
        Wb w;
        w.block = block;
        w.buf.reset(aligned_new(store_.pitch()));
        if (!w.buf) return RAD_E_NOMEM;
        std::memset(w.buf.get(), 0, (size_t)store_.pitch());
        gather_block(block, w.buf.get());
        uint64_t ev = KVNvmeStore::kNoneTag;
        const int32_t ext = store_.claim((uint64_t)block, &ev);
        if (ext < 0) return RAD_E_STATE;   /* keep the row: the caller retries after drain() */
        store_.write_async(ext, (uint64_t)block, w.buf.get());
        wb_.push_back(std::move(w));
        ++pending_;
        ++write_backs;
        (void)ev;
    }
    release_row(row);
    return RAD_OK;
}

int KVNvmeTier::pin(int32_t block) {
    if (!open_) return RAD_OK;
    if (block < 0 || (int64_t)block >= blocks_) return RAD_E_INVAL;
    std::lock_guard<std::mutex> lk(mu_);
    const int32_t row = row_map_[(size_t)block];
    if (row < 0) return RAD_E_STATE;
    row_[(size_t)row].pinned = 1;
    return RAD_OK;
}

int KVNvmeTier::unpin(int32_t block) {
    if (!open_) return RAD_OK;
    if (block < 0 || (int64_t)block >= blocks_) return RAD_E_INVAL;
    std::lock_guard<std::mutex> lk(mu_);
    const int32_t row = row_map_[(size_t)block];
    if (row < 0) return RAD_E_STATE;
    row_[(size_t)row].pinned = 0;
    return RAD_OK;
}

void KVNvmeTier::flush() {
    if (!open_) return;
    store_.flush();
    drain();
}

std::string KVNvmeTier::report() const {
    char b[512];
    std::snprintf(b, sizeof(b),
                  "nvme kv tier: %lld rows x %lld B (%lld layers, %lld B a block), id space %lld, "
                  "%lld extents of %lld B; hits %lld, from store %lld, from mirror %lld, evictions %lld, "
                  "write-backs %lld, bad %lld, io_fail %lld, fills failed %lld, plane full %lld",
                  (long long)rows_, (long long)(n_layers_ * block_bytes_), (long long)n_layers_,
                  (long long)(n_layers_ * block_bytes_), (long long)blocks_,
                  (long long)store_.extents(), (long long)store_.pitch(),
                  (long long)row_hits.load(), (long long)from_store.load(),
                  (long long)from_mirror.load(), (long long)evictions.load(),
                  (long long)write_backs.load(), (long long)bad_blocks.load(),
                  (long long)io_fail.load(), (long long)fills_failed.load(),
                  (long long)rows_full.load());
    return std::string(b);
}

}  /* namespace rad */
