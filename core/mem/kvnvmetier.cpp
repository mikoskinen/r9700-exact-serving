/* kvnvmetier.cpp -- the NVMe KV tier's host row cache (see kvnvmetier.h for the contract).
 *
 * Threads. S2's fetch driver is the engine's host step path (the per-step probe) and the write path
 * is the store's own writer thread, so this file takes one mutex around the maps and the row state;
 * the fetch itself is a synchronous pread on the caller's thread, which is exactly the S2 wait ("the
 * attention waits for the real selection"). The resolve reads row_map() through the kernel without
 * this lock: a block's row id is written once and then stays until that row is given back, and a
 * given-back row is never re-handed to another block while a launch could still name it (the caller
 * evicts only rows nothing of the step that just ran reads). S3's policy is the same statement made
 * once a step instead of once a row: see "the hot-cache policy" in the header, and lower_row() /
 * hot_step() for the reuse delay that makes it hold.
 */
#include "mem/kvnvmetier.h"

#include "rad_core.h"
#include "mem/pools.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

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

int64_t envi(const char* k, int64_t d) {
    const char* e = std::getenv(k);
    if (!e || !*e) return d;
    const long long v = std::atoll(e);
    return v >= 0 ? (int64_t)v : d;
}

bool env_on(const char* k) {
    const char* e = std::getenv(k);
    return e && *e && std::atoi(e) > 0;
}

/* S3: the free-row reserve the row cache leaves for the next step's build and its doorbell misses.
 * RADIANCE_KV_NVME_RESERVE=<rows>; 16384 rows is 360 MiB a rank at the Qwen 4 geometry (22,528 B a
 * row). It covers a prefill chunk's write set (max-num-batched-tokens / block_size + one tail a
 * sequence, ~2,080 blocks at 8192 tokens) and a launch's misses many times over. */
constexpr int64_t kDefaultReserve = 16384;

}  /* namespace */

/* The finality map's WHOLE allocation for an id space: the map, then the doorbell at
 * align_up(blocks, 64) (layout in kvnvmetier.h, "the doorbell"). libr4d's kv_resolve_kernel computes
 * the same address from its `fin` operand and `blocks`, and reads at most kBellCap entries; a
 * mismatch between the two is a kernel reading past the allocation, so both carry the constant. */
int64_t KVNvmeTier::bell_bytes(int64_t blocks) {
    if (blocks <= 0) return 0;
    const int64_t off = (blocks + kBellAlign - 1) / kBellAlign * kBellAlign;
    return off + kBellHeader + kBellCap * kBellEntry;
}

KVNvmeTier::HotCfg KVNvmeTier::HotCfg::from_env() {
    HotCfg c;
    /* The family: RADIANCE_KV_NVME=1 arms the tier (S2); RADIANCE_KV_NVME_HOT=1 arms this policy on
     * top of it; RADIANCE_KV_NVME_PREFETCH=1 arms the prefetch (a policy behaviour: ignored without
     * the policy). The sizes are the three knobs below. All off by default: a start that sets none of
     * them runs S2's path, line for line. */
    c.on           = env_on("RADIANCE_KV_NVME_HOT");
    c.prefetch     = env_on("RADIANCE_KV_NVME_PREFETCH");
    c.sink         = envi("RADIANCE_KV_NVME_SINK", 1);
    c.local        = envi("RADIANCE_KV_NVME_LOCAL", 8);
    c.prefetch_max = envi("RADIANCE_KV_NVME_PREFETCH_MAX", 512);
    return c;
}

int& KVNvmeTier::test_tier() {
    static int v = -1;
    return v;
}

int& KVNvmeTier::test_nomirror() {
    static int v = -1;
    return v;
}

bool KVNvmeTier::switch_on() {
    /* Read once: the switch is a start-time knob, and the arch declares a different resolve op under it
     * (arch/common/rad_arch.h kv_resolve_rows_declare), so it must not change under a live program. */
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_KV_NVME");
        return e && *e && std::atoi(e) > 0;
    }();
    return on || test_tier() == 1;
}

bool KVNvmeTier::nomirror_on() {
    /* Read once for the same reason: it changes what source() answers and what fill_row() accepts,
     * so it must not change under a call in flight. */
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_KV_NVME_NOMIRROR");
        return e && *e && std::atoi(e) > 0;
    }();
    return on || test_nomirror() == 1;
}

bool KVNvmeTier::verify_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_KV_NVME_VERIFY");
        return e && *e && std::atoi(e) > 0;
    }();
    return on;
}

bool KVNvmeTier::write_at_completion_on() {
    /* Read once, like the two above: the engine's commit either writes a step's completed blocks or
     * it does not for the life of the program. */
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_KV_NVME_WRITE_AT_COMPLETION");
        return e && *e && std::atoi(e) > 0;
    }();
    return on;
}

int KVNvmeTier::read_pool_threads() {
    /* Consulted only by open(): the readers are built there and live for the tier's lifetime, so this
     * is a start-time knob in practice. Read fresh (not cached in a static) so a host test can open a
     * pool-off tier and a pool-on tier side by side in one process and compare their served bytes. */
    const char* e = std::getenv("RADIANCE_KV_NVME_READ_POOL");
    if (!e || !*e) return 0;
    const long long v = std::atoll(e);
    if (v <= 0) return 0;
    return (int)(v > 64 ? 64 : v);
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
    /* The resolve kernel reads this map on the card (arch/common/rad_arch.h's kv_resolve_rows,
     * `host_row`), so it is pinned host memory by the plane's own path: the device allocator first,
     * rad_malloc's pinned pool second. A pageable buffer faults the first launch -- the 07.12 card
     * gate's finding; the host tests (the emulator) cannot see the difference. */
    {
        const int64_t map_bytes = c.blocks * (int64_t)sizeof(int32_t);
        row_map_ = (int32_t*)rad_device_allocator().alloc((size_t)map_bytes, RAD_MEM_HOST_PINNED);
        row_map_dev_ = row_map_ != nullptr;
        if (!row_map_) row_map_ = (int32_t*)rad_malloc_allocator().alloc((size_t)map_bytes, RAD_MEM_HOST_PINNED);
        if (!row_map_) {
            row_.clear();
            bad_.clear();
            store_.close();
            return RAD_E_NOMEM;
        }
        for (int64_t b = 0; b < c.blocks; ++b) row_map_[b] = -1;
    }
    bad_.assign((size_t)c.blocks, 0);
    /* The block-finality map is the resolve's `final` operand (final_map()), read on the card like the
     * row map above, so it takes the same pinned allocation path; a pageable buffer faults the first
     * launch. One byte a block, zero = not final. Under the row cache (NOMIRROR) the allocation
     * continues past the map with the doorbell, in the same pinned area: the kernel reaches it from
     * the `final` operand it already has (kvnvmetier.h, "the doorbell"). */
    row_cache_    = c.nomirror && c.row_cache;
    {
        const char* e = std::getenv("RADIANCE_KV_NVME_RESERVE");
        const long long v = (e && *e) ? std::atoll(e) : 0;
        row_reserve_ = c.row_reserve > 0 ? c.row_reserve : (v > 0 ? (int64_t)v : (row_cache_ ? kDefaultReserve : 0));
        /* A reserve never more than half the plane: the cache has to hold something. */
        if (row_reserve_ > rows / 2) row_reserve_ = rows / 2;
        /* THE FILL FLOOR (header): the rows every cache fill must leave for the next build. A plane
         * smaller than four floors is a host fixture's: it keeps the exact fills the S3 tests pin. */
        row_fill_floor_ = c.fill_floor > 0 ? c.fill_floor
                        : (rows >= 4 * kFillFloor ? kFillFloor : 0);
        if (!row_cache_) row_reserve_ = 0;
    }
    {
        const int64_t fin_bytes = row_cache_ ? bell_bytes(c.blocks) : c.blocks;
        final_ = (uint8_t*)rad_device_allocator().alloc((size_t)fin_bytes, RAD_MEM_HOST_PINNED);
        final_dev_ = final_ != nullptr;
        if (!final_) final_ = (uint8_t*)rad_malloc_allocator().alloc((size_t)fin_bytes, RAD_MEM_HOST_PINNED);
        if (!final_) {
            if (row_map_) {
                if (row_map_dev_) rad_device_allocator().free(row_map_, RAD_MEM_HOST_PINNED);
                else               rad_malloc_allocator().free(row_map_, RAD_MEM_HOST_PINNED);
                row_map_ = nullptr;
                row_map_dev_ = false;
            }
            row_.clear();
            bad_.clear();
            store_.close();
            return RAD_E_NOMEM;
        }
        std::memset(final_, 0, (size_t)fin_bytes);
        final_n_ = c.blocks;
        bell_hdr_ = nullptr;
        bell_n_   = nullptr;
        bell_scan_ = 0;
        bell_pass_ = 0;
        if (row_cache_) {
            /* The doorbell's header, at the map's aligned end; the entries follow it and are zeroed
             * with the rest (req == ack == 0 there is "nothing pending"). */
            bell_hdr_ = final_ + (c.blocks + kBellAlign - 1) / kBellAlign * kBellAlign;
            bell_n_   = (uint32_t*)bell_hdr_;
            /* No refusal named yet: -1 (0 is a block id). The kernel writes the block it refused. */
            *(int32_t*)(bell_hdr_ + kBellRefusedOff) = -1;
        }
    }
    ext_inc_.assign((size_t)c.blocks, 0);
    free_rows_.clear();
    for (int64_t r = rows - 1; r >= 0; --r) free_rows_.push_back((int32_t)r);   /* lowest first */
    stage_ = aligned_new(store_.pitch());
    if (!stage_) {
        if (row_map_) {
            if (row_map_dev_) rad_device_allocator().free(row_map_, RAD_MEM_HOST_PINNED);
            else               rad_malloc_allocator().free(row_map_, RAD_MEM_HOST_PINNED);
            row_map_ = nullptr;
            row_map_dev_ = false;
        }
        if (final_) {
            if (final_dev_) rad_device_allocator().free(final_, RAD_MEM_HOST_PINNED);
            else            rad_malloc_allocator().free(final_, RAD_MEM_HOST_PINNED);
            final_ = nullptr;
            final_n_ = 0;
            final_dev_ = false;
        }
        store_.close();
        return RAD_E_NOMEM;
    }
    blocks_       = c.blocks;
    rows_         = rows;
    block_bytes_  = c.block_bytes;
    n_layers_     = c.n_layers;
    nomirror_     = c.nomirror;
    wac_          = c.write_at_completion;
    mirror_ph_    = c.mirror_placeholder;
    /* VERIFY needs the mirror as the truth; under NOMIRROR the map's mirror is S6's one-block
     * PLACEHOLDER, whose strides are still the id space's, so comparing against it would read far
     * past it. The combination is refused by name rather than silently ignored. */
    if (c.verify && c.nomirror) {
        RAD_ERR("RADIANCE_KV_NVME_VERIFY=1 with RADIANCE_KV_NVME_NOMIRROR=1 is refused: the mirror is the "
                "tier's one-block placeholder under NOMIRROR, so there is no true payload to verify a store "
                "fill against (the absent / stale extent counters are the NOMIRROR gates)");
        store_.close();
        return RAD_E_INVAL;
    }
    verify_       = c.verify;
    layer_stride_ = 0;   /* bind_mirror() */
    plane_        = nullptr;
    plane_bytes_  = 0;
    clock_        = 0;
    pending_      = 0;
    wb_.clear();
    hot_          = HotCfg{};   /* the policy is armed by hot_cfg(), never by open() */
    hot_on_       = false;
    hot_epoch_    = 0;
    hot_mark_.clear();
    hot_ids_.clear();
    retiring_.clear();
    parked_.clear();
    stage_pass_ = false;
    /* The O_DIRECT read pool: a start that armed RADIANCE_KV_NVME_READ_POOL builds its readers now,
     * over this store, with the store's own pitch and the group's payload. A pool that cannot be made
     * (no memory, no threads) leaves the tier on the sequential path -- the switch is an accelerator,
     * never a precondition -- and says so once; an unset / 0 switch builds nothing. */
    pool_.reset();
    {
        int want = c.read_threads >= 0 ? c.read_threads : read_pool_threads();
        if (want > 64) want = 64;
        if (want > 0) {
            std::unique_ptr<KVDirectReadPool> p(new KVDirectReadPool());
            const int prc = p->open(&store_, want, store_.pitch(), block_bytes_ * n_layers_);
            if (prc == RAD_OK) {
                pool_ = std::move(p);
                RAD_INFO("kv nvme: read pool armed (%d threads, %lld B a read)", want,
                         (long long)store_.pitch());
            } else {
                RAD_WARN("kv nvme: read pool not built (%d threads): %s; the read path stays sequential",
                         want, rad_strerror(prc));
            }
        }
    }
    blkdbg_ = std::getenv("RADIANCE_KV_NVME_BLKDBG") != nullptr;
    ev_.clear(); ev_seq_ = 0;
    open_         = true;
    return RAD_OK;
}

void KVNvmeTier::close() {
    if (!open_) return;
    /* The doorbell's service thread must not be inside bell_service() while the maps go away: the
     * module deregisters this tier and waits for its in-flight pass (core/kvstream/nvmetier.cpp's
     * bell registry; a direct caller with no registry has nothing registered). */
    if (auto detach = kvnvme_bell_hooks().detach) detach(this);
    /* Stop the readers before the store they read through and the buffers they own go away. */
    pool_.reset();
    flush();
    {
        std::lock_guard<std::mutex> lk(mu_);
        wb_.clear();
        row_.clear();
        if (row_map_) {
            if (row_map_dev_) rad_device_allocator().free(row_map_, RAD_MEM_HOST_PINNED);
            else               rad_malloc_allocator().free(row_map_, RAD_MEM_HOST_PINNED);
            row_map_ = nullptr;
            row_map_dev_ = false;
        }
        bad_.clear();
        if (final_) {
            if (final_dev_) rad_device_allocator().free(final_, RAD_MEM_HOST_PINNED);
            else            rad_malloc_allocator().free(final_, RAD_MEM_HOST_PINNED);
            final_ = nullptr;
            final_n_ = 0;
            final_dev_ = false;
        }
        bell_hdr_ = nullptr;
        bell_n_ = nullptr;
        bell_scan_ = 0;
        bell_pass_ = 0;
        row_cache_ = false;
        row_reserve_ = 0;
        row_fill_floor_ = 0;
        reserve_cand_.clear();
        ext_inc_.clear();
        free_rows_.clear();
        hot_mark_.clear();
        hot_ids_.clear();
        retiring_.clear();
        parked_.clear();
        stage_pass_ = false;
        hot_on_ = false;
        hot_epoch_ = 0;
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
    nomirror_ = false;
    wac_ = false;
    verify_ = false;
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
    const int32_t r = block < blocks_ ? row_map_[(size_t)block] : -1;
    if (row) *row = r;
    if (r >= 0) {
        const uint8_t* p = plane_layer(layer);
        return p ? p + (int64_t)r * block_bytes_ : nullptr;
    }
    /* No row: today's source, the mirror -- unless the store is the authority (NOMIRROR), where a
     * block in neither a row nor an extent has no address at all. The caller must refuse the step
     * (ensure() has already answered RAD_E_STATE for it); returning the mirror here would serve
     * bytes the store never vouched for. */
    if (nomirror_) return nullptr;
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

bool KVNvmeTier::gather_block(int32_t block, uint8_t* payload) const {
    /* THE ROW FIRST (S6): under NOMIRROR the device store wrote the block's bytes into its row in
     * the pass, and the commit waits for that pass -- so the row is the block's current bytes and
     * the mirror is not the host copy at all. */
    const int32_t r = (block >= 0 && block < blocks_) ? row_map_[(size_t)block] : -1;
    if (r >= 0) {
        for (int64_t l = 0; l < n_layers_; ++l) {
            const uint8_t* base = plane_layer(l);
            if (!base) return false;
            std::memcpy(payload + l * block_bytes_, base + (int64_t)r * block_bytes_, (size_t)block_bytes_);
        }
        return true;
    }
    if (!mirror_ || layer_stride_ <= 0) return false;
    for (int64_t l = 0; l < n_layers_; ++l) {
        const uint8_t* src = mirror_ + l * layer_stride_ + (int64_t)block * block_bytes_;
        std::memcpy(payload + l * block_bytes_, src, (size_t)block_bytes_);
    }
    return true;
}

int32_t KVNvmeTier::row_of(int32_t block) const {
    return (block >= 0 && block < blocks_) ? row_map_[(size_t)block] : -1;
}

int KVNvmeTier::reserve_rows(const int32_t* blocks, int64_t n, int64_t* reserved) {
    if (reserved) *reserved = 0;
    if (!open_ || n <= 0 || !blocks) return RAD_OK;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t epoch = ++reserve_epoch_;
    int64_t got = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = blocks[i];
        if (b < 0 || (int64_t)b >= blocks_) continue;
        if (row_map_[(size_t)b] >= 0) {
            /* already rowed: a tail keeps its row across steps. A re-reservation RE-ARMS it: the
             * epoch is what tells a deferred free of the id's earlier incarnation apart from this
             * one (see forget_block). */
            row_[(size_t)row_map_[(size_t)b]].res_epoch = epoch;
            note_ev("reserve(rearm)", b, row_map_[(size_t)b], (int64_t)epoch, 0);
            continue;
        }
        const int32_t r = choose_row(b);
        if (r < 0) return RAD_E_NOMEM;            /* the plane is full: the step must fail by name */
        KVNvmeRow& x = row_[(size_t)r];
        x.block  = b;
        x.pinned = 1;
        x.kind   = (uint8_t)KVRowKind::Reserved;
        x.res_epoch = epoch;
        note_ev("reserve(new)", b, r, (int64_t)epoch, 0);
        x.lru    = ++clock_;
        /* The presence word is published now, before the step is released; the row's CONTENT is
         * written by the device store of that same step, whose work is ordered before the resolve
         * that reads the row (store_cache before the resolver in the pass). The fence keeps the
         * host store's own order with every later reader. */
        std::atomic_thread_fence(std::memory_order_release);
        row_map_[(size_t)b] = r;
        if (std::getenv("RADIANCE_KV_NVME_BLKDBG"))
            std::fprintf(stderr, "radiance: kv tier blkdbg: reserve block %d -> row %d\n", b, r);
        ++rows_reserved;
        ++got;
    }
    if (reserved) *reserved = got;
    return RAD_OK;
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
        /* The incarnation the store now holds for the id, whether it was applied (the extent we
         * wrote) or dropped (another claim owns the tag): every later read of the id validates
         * against it. 0 means the id has no resident extent. */
        if (x.tag < (uint64_t)blocks_) ext_inc_[(size_t)x.tag] = store_.incarnation_of(x.tag);
    }
    return n;
}

int32_t KVNvmeTier::choose_row(int32_t /*block*/, bool above_floor) {
    /* A FREE row only. The tier never reuses a row on its own: the engine issues a step ahead, so a
     * launch still in flight on the card may be reading any row this side still maps, and re-scattering
     * one under it would serve another block's bytes (the hazard bks.h's slot rule names for slots).
     * The statement that nothing reads a block any more is the caller's: evict() for one row, and a
     * quiesce point (hot_step, this file's "the hot-cache policy") for the policy's LRU -- which is
     * why the policy's victims go through lower_row() and come back one step later, never here.
     *
     * `above_floor`: a CACHE FILL may not take the floor's rows (see the header). The build's
     * reservation and the doorbell pass false -- the floor is theirs. */
    if (above_floor && (int64_t)free_rows_.size() <= row_fill_floor_) return -1;
    if (free_rows_.empty()) return -1;
    const int32_t r = free_rows_.back();   /* lowest first */
    free_rows_.pop_back();
    return r;
}

void KVNvmeTier::note_ev(const char* act, int32_t block, int32_t row, int64_t a, int64_t b) {
    if (!blkdbg_) return;
    if (ev_.size() < 16384)
        ev_.push_back(Ev{ ++ev_seq_, block, row, a, b, act });
    else
        ev_[(size_t)(ev_seq_++ & 16383u)] = Ev{ ev_seq_, block, row, a, b, act };
}

/* The whole recorded history of one block, plus its live state: the actor of every transition
 * (the plan that reserved, the fill's source, the policy's unpin, the free hook, the deferred
 * epoch). Printed for the block a strict refusal stops on. */
void KVNvmeTier::dump_block(int32_t block) const {
    if (!blkdbg_) return;
    const int32_t r = row_of(block);
    std::fprintf(stderr, "radiance: kv tier blkdbg: HISTORY block %d: row %d kind %d pinned %d final %d bad %d ext %d evs %llu\n",
                 block, r,
                 r >= 0 ? (int)row_[(size_t)r].kind : -1,
                 r >= 0 ? (int)row_[(size_t)r].pinned : -1,
                 (int)(block >= 0 && (int64_t)block < final_n_ && final_[(size_t)block]),
                 (int)(block >= 0 && (size_t)block < bad_.size() && bad_[(size_t)block]),
                 (int)store_.extent_of((uint64_t)block), (unsigned long long)ev_seq_);
    const size_t n = ev_.size();
    for (size_t k = 0; k < n; ++k) {
        const size_t i = n <= 16384 ? k : (size_t)((ev_seq_ + 1 + k) & 16383u);
        const Ev& e = ev_[i];
        if (e.block == block)
            std::fprintf(stderr, "radiance: kv tier blkdbg:   #%llu %s row %d a %lld b %lld\n",
                         (unsigned long long)e.seq, e.act, e.row, (long long)e.a, (long long)e.b);
    }
    std::fflush(stderr);
}

void KVNvmeTier::release_row(int32_t row) {
    const int32_t b = row_[(size_t)row].block;
    note_ev("release_row(evict)", b, row, 0, 0);
    if (b >= 0 && b < blocks_ && row_map_[(size_t)b] == row)
        row_map_[(size_t)b] = -1;
    row_[(size_t)row].block = -1;
    row_[(size_t)row].pinned = 0;
    row_[(size_t)row].lru = 0;
    row_[(size_t)row].kind = (uint8_t)KVRowKind::Free;
    free_rows_.push_back(row);
    ++evictions;
}

int KVNvmeTier::write_back(int32_t block) {
    if (!open_) return RAD_OK;
    if (block < 0 || (int64_t)block >= blocks_) return RAD_E_INVAL;
    if (mirror_ph_ || !mirror_ || layer_stride_ <= 0)   /* B3: the placeholder is no source */ return RAD_E_STATE;   /* S2's authority is the mirror */
    std::lock_guard<std::mutex> lk(mu_);
    return store_block(block);
}

int KVNvmeTier::store_block(int32_t block, bool force) {
    /* Write-on-eviction, shared by evict(), the policy's lowering and complete_blocks: a row about to
     * be reused first makes sure its block's bytes are in the store. A block already there costs
     * nothing (the rows are clean copies) -- unless `force`: a completion cannot trust a resident
     * extent, because the id may have been reused and the extent may hold a previous incarnation's
     * bytes (the store knows a block id, not the allocator's incarnation). */
    if (!force && store_.extent_of((uint64_t)block) >= 0) return RAD_OK;
    /* The host copy: the block's row when the tier holds one (S6, device-written), else the mirror.
     * With no host copy at all a write would publish zeros; in the rows mode that is a bug (the
     * engine reserved a row for every written block), so it fails by name. */
    if (!has_payload_source(block)) return nomirror_ ? RAD_E_STATE : RAD_OK;
    Wb w;
    w.block = block;
    w.buf.reset(aligned_new(store_.pitch()));
    if (!w.buf) return RAD_E_NOMEM;
    std::memset(w.buf.get(), 0, (size_t)store_.pitch());
    if (!gather_block(block, w.buf.get())) return RAD_E_STATE;
    uint64_t ev = KVNvmeStore::kNoneTag;
    const int32_t ext = store_.claim((uint64_t)block, &ev);
    if (ext < 0) return RAD_E_STATE;   /* every extent still writing: try again after drain() */
    store_.write_async(ext, (uint64_t)block, w.buf.get());
    wb_.push_back(std::move(w));
    ++pending_;
    /* `write-backs` is the EVICTION path's count (a row's bytes going to the store before the row is
     * reused). The completion and tail seams write from the mirror at a commit, not from a row, and
     * are counted `completed` / `partials`: `force` tells them apart, since only they force. */
    if (!force) ++write_backs;
    (void)ev;   /* the store's ring dropped a block's extent: that block's row still holds the bytes */
    return RAD_OK;
}

bool KVNvmeTier::is_final(int32_t block) const {
    return block >= 0 && (int64_t)block < final_n_ && final_[(size_t)block] != 0;
}

void KVNvmeTier::forget_row(int32_t row) {
    KVNvmeRow& r = row_[(size_t)row];
    const int32_t b = r.block;
    if (b >= 0) {
        /* Drop the presence word AFTER deciding nothing writes the bytes anywhere: this row does
         * not hold the block's payload (another incarnation's or not final), so write-on-eviction
         * would publish the wrong bytes into the store. The row is parked, not freed: a launch in
         * flight may have read the word below (THE GUARD). */
        std::atomic_thread_fence(std::memory_order_release);
        if (b < blocks_ && row_map_[(size_t)b] == row) row_map_[(size_t)b] = -1;
    }
    if (r.kind == (uint8_t)KVRowKind::Prefetched) ++prefetch_drop;
    r.block  = -1;
    r.pinned = 0;
    r.lru    = 0;
    r.kind   = (uint8_t)KVRowKind::Free;
    retiring_.push_back(row);   /* free at the next per-commit call, never in this one */
}

void KVNvmeTier::release_parked() {
    for (int32_t r : retiring_)
        if (r >= 0 && (size_t)r < row_.size() && row_[(size_t)r].block < 0) free_rows_.push_back(r);
    retiring_.clear();
    /* S3-P: the policy's parked rows (lower_row). Their block's bytes are in the store, so a plain
     * free is exact; a staged pass's fill re-adopts them first when it can (stage_open). */
    for (const auto& pr : parked_)
        if (pr.second >= 0 && (size_t)pr.second < row_.size() && row_[(size_t)pr.second].block < 0)
            free_rows_.push_back(pr.second);
    parked_.clear();
}

int KVNvmeTier::forget_block(int32_t block) {
    if (!open_ || block < 0 || (int64_t)block >= blocks_) return RAD_OK;
    std::lock_guard<std::mutex> lk(mu_);
    /* The id's incarnation ended: a new block will be written over these bytes. Nothing of the old
     * one may outlive it -- not its final mark, not its payload verdict, not a row and not a store
     * extent (the row is parked, see forget_row; the extent goes back to the ring).
     *
     * This is the exactness fix for the 07.12 gate A: rows are keyed by block id, and the fetch
     * driver feeds the ring's ids -- which include blocks that left every sequence's history, and a
     * freed id is handed out again. Without this, a row (or extent) of the id's previous block was
     * served as the new block's bytes (rule A, long cells, from_mirror non-zero, from_store 0). */
    final_[(size_t)block] = 0;
    bad_[(size_t)block]   = 0;
    ext_inc_[(size_t)block] = 0;
    const int32_t row = row_map_[(size_t)block];
    if (std::getenv("RADIANCE_KV_NVME_BLKDBG"))
        std::fprintf(stderr, "radiance: kv tier blkdbg: forget block %d (row %d, final %d, pinned %d kind %d)\n",
                     block, row, (int)final_[(size_t)block],
                     row >= 0 ? (int)row_[(size_t)row].pinned : -1,
                     row >= 0 ? (int)row_[(size_t)row].kind : -1);
    /* S6, the ahead-issued step (07.12 gate C): a free can arrive while a step that is already
     * recorded still names the block, so under NOMIRROR EVERY free of a rowed block is DEFERRED one
     * commit -- not only a row the plan marked Reserved: the hot policy re-pins a reserved row as
     * Pinned (its own class) between the reservation and the free, and the gate's refused block was
     * exactly such a row (qbase-q4g1kvc2-hist: block 5111, forget at kind Pinned, resolve refused).
     * The clear is applied at the next complete_blocks, after that step has read the row; a later
     * re-reservation of the id (a newer res_epoch) cancels it, so a reused id's newer row is never
     * cleared by its older incarnation's free. Without rows (mirror mode) nomirror_ is false and
     * the rule stands unchanged. */
    if (nomirror_ && row >= 0) {
        defer_next_.emplace_back(block, row_[(size_t)row].res_epoch);
        note_ev("forget->defer", block, row, (int64_t)row_[(size_t)row].res_epoch, 0);
        return RAD_OK;
    }
    note_ev("forget", block, row, row >= 0 ? (int64_t)row_[(size_t)row].pinned : -1, 0);
    if (row >= 0) forget_row(row);
    /* An extent that is still being written cannot be released here (the store's release only takes a
     * resident one); it is released by the first completion of this id's NEXT incarnation, below,
     * before that block is marked final. An id never reused keeps it until the ring reclaims it. */
    const int32_t ext = store_.extent_of((uint64_t)block);
    if (ext >= 0) store_.release(ext, (uint64_t)block);
    ++forgotten;
    return RAD_OK;
}

int KVNvmeTier::note_complete(const int32_t* blocks, int64_t n) {
    if (!open_ || n <= 0 || !blocks) return RAD_OK;
    std::lock_guard<std::mutex> lk(mu_);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = blocks[i];
        if (b < 0 || (int64_t)b >= blocks_ || final_[(size_t)b]) continue;
        final_[(size_t)b] = 1;
        const int32_t row = row_map_[(size_t)b];
        note_ev("note_complete", b, row, 0, 0);
        if (std::getenv("RADIANCE_KV_NVME_BLKDBG"))
            std::fprintf(stderr, "radiance: kv tier blkdbg: complete block %d (row %d, kind %d)\n", b, row,
                         row >= 0 ? (int)row_[(size_t)row].kind : -1);
        if (row >= 0 && row_[(size_t)row].pinned) {
            row_[(size_t)row].pinned = 0;
            row_[(size_t)row].kind   = (uint8_t)KVRowKind::Selected;
            row_[(size_t)row].lru    = ++clock_;
        }
    }
    return RAD_OK;
}

int KVNvmeTier::complete_blocks(const int32_t* blocks, int64_t n, int64_t* queued, int64_t* failed) {
    if (queued) *queued = 0;
    if (failed) *failed = 0;
    if (!open_) return RAD_OK;
    /* The per-commit entry runs in every mode: the rows parked at the previous call are re-handed
     * now (a launch that could still read their old presence words has completed -- THE GUARD), and
     * the step's completed blocks are marked final, which is what lets a row hold them. An id that
     * completed for the first time in this incarnation loses any extent an earlier incarnation left
     * resident (the store's completions are applied first, so a just-landed write is seen): the
     * mirror holds the current bytes, and a stale extent must not be read as them. */
    drain();
    {
        std::lock_guard<std::mutex> lk(mu_);
        /* S3-P: the commit ENDS a staged pass's fill window: from here the reserve is kept again
         * (maintain_reserve() below) and a parked row is an ordinary one. */
        stage_pass_ = false;
        release_parked();
        /* The deferred frees of the commits before this one: the step recorded then has run, so a
         * row it held is no longer read. Skipped when the id was re-reserved since (a newer epoch):
         * that row is the next incarnation's. The frees recorded before THIS entry wait for the
         * next (the swap below), so a row an ahead-issued step is about to read is never cleared
         * under it. */
        for (const auto& d : defer_apply_) {
            const int32_t b = d.first;
            if (b < 0 || (int64_t)b >= blocks_) continue;
            const int32_t r = row_map_[(size_t)b];
            if (r >= 0 && row_[(size_t)r].res_epoch > d.second) {
                note_ev("defer(cancel:re-reserved)", b, r, (int64_t)row_[(size_t)r].res_epoch, (int64_t)d.second);
                continue;
            }
            note_ev("defer(apply)", b, r, (int64_t)d.second, 0);
            final_[(size_t)b] = 0;
            bad_[(size_t)b]   = 0;
            ext_inc_[(size_t)b] = 0;
            if (r >= 0) forget_row(r);
            const int32_t ext = store_.extent_of((uint64_t)b);
            if (ext >= 0) store_.release(ext, (uint64_t)b);
            ++forgotten;
        }
        defer_apply_.clear();
        defer_apply_.swap(defer_next_);   /* recorded this commit: applied at the next one */
        defer_next_.clear();
        if (blocks)
            for (int64_t i = 0; i < n; ++i) {
                const int32_t b = blocks[i];
                if (b < 0 || (int64_t)b >= blocks_ || final_[(size_t)b]) continue;
                const int32_t ext = store_.extent_of((uint64_t)b);
                if (ext >= 0) store_.release(ext, (uint64_t)b);
                final_[(size_t)b] = 1;
                note_ev("complete", b, row_map_[(size_t)b], 0, 0);
                /* A row the device wrote while the block was its sequence's tail now holds the
                 * block's FINAL bytes, which are immutable: it stops being a pinned tail and joins
                 * the ordinary rows, so the policy may reclaim it (only after write-on-eviction has
                 * put the bytes in the store). Its mapping is kept -- the bytes are right. */
                const int32_t row = row_map_[(size_t)b];
                if (row >= 0 && row_[(size_t)row].pinned) {
                    row_[(size_t)row].pinned = 0;
                    row_[(size_t)row].kind   = (uint8_t)KVRowKind::Selected;
                    row_[(size_t)row].lru    = ++clock_;
                }
            }
    }
    /* The write half: off by default (with the switch unset the store is fed exactly as S4 fed it,
     * byte for byte). The row cache's reserve is kept in every mode that armed it, after the marking
     * above (the rows are ordinary cache entries from here on). */
    if (!wac_ || n <= 0) {
        if (row_cache_) (void)maintain_reserve();
        return RAD_OK;
    }
    if (!blocks) return RAD_E_INVAL;
    /* Published in tranches, so a prefill chunk's thousands of blocks do not hold a write buffer
     * each (a buffer is one pitch): the transient memory is kTranche extents, and the total wait is
     * the same. Each tranche is published before the next is gathered, and the call returns only
     * after the last one is, so the fence still precedes everything after the call. */
    const int64_t kTranche = 256;
    int64_t ok_n = 0, bad_n = 0;
    /* One id once: the caller passes a step's blocks, and two sequences can name one shared block. */
    std::vector<int32_t> todo(blocks, blocks + n);
    std::sort(todo.begin(), todo.end());
    todo.erase(std::unique(todo.begin(), todo.end()), todo.end());
    /* PIN THIS COMMIT'S ROWED BLOCKS until every completion write has landed (07.12., cell E).
     * The write half gathers each extent from the block's ROW (S6's row-first source) and nothing
     * pinned those rows between the mark above and the gather -- only a sequence's TAIL row is
     * pinned -- so a reuse/eviction in between left a FINAL block with neither row nor extent
     * (`completed 0`, then a fetch `absent`). The destructor restores the previous pin states on
     * every return. */
    {
    std::vector<std::pair<int32_t, uint8_t>> pinned_now;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (int32_t b : todo) {
            if (b < 0 || (int64_t)b >= blocks_) continue;
            const int32_t r = row_map_[(size_t)b];
            if (r >= 0 && !row_[(size_t)r].pinned) {
                pinned_now.emplace_back(r, row_[(size_t)r].pinned);
                row_[(size_t)r].pinned = 1;
            }
        }
    }
    struct Unpin {
        KVNvmeTier* t;
        std::vector<std::pair<int32_t, uint8_t>>* v;
        ~Unpin() {
            if (v->empty()) return;
            std::lock_guard<std::mutex> lk(t->mu_);
            for (auto& pr : *v) t->row_[(size_t)pr.first].pinned = pr.second;
        }
    } unpin_guard{this, &pinned_now};

    for (int64_t base = 0; base < (int64_t)todo.size(); base += kTranche) {
        const int64_t hi = std::min<int64_t>((int64_t)todo.size(), base + kTranche);
        std::vector<int32_t> batch;
        batch.reserve((size_t)(hi - base));
        {
            std::lock_guard<std::mutex> lk(mu_);
            /* The source is the block's ROW when the tier holds one (S6), else the mirror. */
            for (int64_t i = base; i < hi; ++i) {
                const int32_t b = todo[(size_t)i];
                if (b < 0 || (int64_t)b >= blocks_) continue;
                /* A block whose payload the store refused is never re-published as good; the step
                 * that reads it fails by name (fill_row / ensure). */
                if (bad_[(size_t)b]) continue;
                /* ALWAYS write, resident or not. An id is reused by the allocator, and a resident
                 * extent for it may be a PREVIOUS incarnation's bytes whose CRC is still its own
                 * (the store knows a block id, not the allocator's incarnation); skipping it would
                 * leave the store serving another block's bytes. Claiming the tag again returns the
                 * old extent and publishes the payload the mirror holds now. */
                if (mirror_ph_ && row_of(b) < 0) {
                    /* (b) THE ALARM: a completed block whose row is gone has no source under
                     * NOMIRROR -- fail by name here, never leave it FINAL with no extent. */
                    RAD_ERR("nvme kv tier: completed block %d has no row to write its extent from "
                            "(NOMIRROR): the completion cannot publish it, so the step fails by name",
                            b);
                    return RAD_E_STATE;
                }
                const int rc = store_block(b, /*force=*/true);
                if (rc != RAD_OK) return rc;   /* every extent still writing: the step is refused */
                batch.push_back(b);
            }
        }
        if (batch.empty()) continue;
        /* THE PUBLICATION ORDER. The tranche's bytes are queued; flush() waits until the store's
         * one writer thread has issued every one of them, and drain() applies the completions to
         * the store's index -- the same presence word (state resident, CRC) a read validates under
         * the store's lock, with the release fence S2 publishes a row under. Only when that has
         * happened does this call move on, so a caller's next line may publish a selection that
         * names the block: the presence fence precedes the name. */
        store_.flush();
        drain();
        for (int32_t b : batch) {
            if (store_.resident((uint64_t)b)) ++ok_n;
            else ++bad_n;
        }
    }
    completed.fetch_add(ok_n);
    complete_fail.fetch_add(bad_n);
    if (queued) *queued = ok_n;
    if (failed) *failed = bad_n;
    if (bad_n > 0) {
        RAD_ERR("nvme kv tier: %lld of %lld completed block(s) were not published to the store (a write "
                "failed): a step that reads one cannot be served from it",
                (long long)bad_n, (long long)n);
        return RAD_E_STATE;
    }
    }   /* the completion's pin guard restores here, before the reserve may take the rows */
    /* S3: keep the free-row reserve for the next step's build and its doorbell misses. */
    (void)maintain_reserve();
    return RAD_OK;
}

int KVNvmeTier::write_partials(const int32_t* blocks, int64_t n, int64_t* written) {
    if (written) *written = 0;
    /* Only when the store is kept complete: with write-on-eviction only, the mirror is the
     * authority, the tail is never fetched from the store and nothing needs it there. */
    if (!open_ || !wac_ || n <= 0 || !blocks) return RAD_OK;
    std::vector<int32_t> todo(blocks, blocks + n);
    std::sort(todo.begin(), todo.end());
    todo.erase(std::unique(todo.begin(), todo.end()), todo.end());
    int64_t ok_n = 0, bad_n = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        /* The source is the tail's ROW when the tier holds one (S6: the device wrote this step's
         * tokens into it), else the mirror. Force: the bytes changed since the id's last write. */
        for (int32_t b : todo) {
            if (b < 0 || (int64_t)b >= blocks_ || bad_[(size_t)b]) continue;
            const int rc = store_block(b, /*force=*/true);
            if (rc != RAD_OK) return rc;
        }
    }
    /* Published before the fetch driver runs in the same commit, so the tail's extent is the
     * current one when the fetch asks. */
    store_.flush();
    drain();
    for (int32_t b : todo) {
        if (b < 0 || (int64_t)b >= blocks_) continue;
        if (store_.resident((uint64_t)b)) ++ok_n;
        else ++bad_n;
    }
    partials.fetch_add(ok_n);
    if (written) *written = ok_n;
    if (bad_n > 0) {
        /* Name the block (a tail of one of this step's sequences): the row it was gathered from is
         * the only source under NOMIRROR, so a real failure here is either "no row" (the engine did
         * not reserve one -- a bug to fix at the build) or "the store did not publish the extent". */
        int32_t first_bad = -1;
        for (int32_t b : todo)
            if (b >= 0 && (int64_t)b < blocks_ && !store_.resident((uint64_t)b)) { first_bad = b; break; }
        RAD_ERR("nvme kv tier: %lld partial block(s) (a sequence's tail) could not be written to the "
                "store (first block %d): under NOMIRROR a selection of one has no source",
                (long long)bad_n, first_bad);
        return RAD_E_STATE;
    }
    return RAD_OK;
}

int KVNvmeTier::fill_row(int32_t row, int32_t block, int64_t* fetched, bool probe) {
    if (fetched) *fetched = 0;
    /* The extent first: the store checks the payload's CRC on every read, so a torn or foreign
     * extent is absent and this falls through to the mirror -- never a wrong row. */
    const int32_t ext = store_.extent_of((uint64_t)block);
    bool stale_ext = false;   /* the extent was not the one this tier published: the mirror serves it */
    if (ext >= 0) {
        int64_t bytes = store_.pitch();
        uint64_t inc = 0;
        std::memset(stage_, 0, (size_t)store_.pitch());
        const int rc = store_.read(ext, (uint64_t)block, stage_, &bytes, &inc);
        /* THE READ INVARIANT: the extent must be the one THIS tier published for the id (same
         * incarnation). Its CRC proves it is the bytes some write wrote, not that the write was the
         * id's current block's: a reused id's previous extent, or a re-write racing the read, has a
         * valid CRC of its own. A mismatch is refused -- never served -- and falls through to the
         * mirror, which holds the block's current bytes in this stage (with the mirror gone this
         * becomes `absent` and the step fails by name). */
        bool stale = rc == RAD_OK && inc != ext_inc_[(size_t)block];
        /* THE VERIFY AUDIT (diagnostic): the mirror is the truth in this stage, so a fill that
         * differs from it names a WRONG WRITE (its payload is not the block's final bytes). */
        if (rc == RAD_OK && !stale && verify_ && mirror_ && layer_stride_ > 0 &&
            bytes == block_bytes_ * n_layers_) {
            int64_t l = -1, off = -1;
            for (int64_t k = 0; k < n_layers_ && l < 0; ++k) {
                const uint8_t* m = mirror_ + k * layer_stride_ + (int64_t)block * block_bytes_;
                for (int64_t j = 0; j < block_bytes_; ++j)
                    if (stage_[k * block_bytes_ + j] != m[j]) { l = k; off = j; break; }
            }
            if (l >= 0) {
                ++verify_fail;
                static std::atomic<int> said2{0};
                if (!(said2.fetch_or(1) & 1))
                    RAD_ERR("nvme kv tier VERIFY: block %d's store extent differs from the mirror at "
                            "layer %lld byte %lld: the write captured bytes that were not the block's "
                            "final ones; serving the mirror", block, (long long)l, (long long)off);
                stale = true;
            }
        }
        stale_ext = stale;
        if (stale) {
            ++stale_extent;
            static std::atomic<int> said{0};
            if (!(said.fetch_or(1) & 1))
                RAD_ERR("nvme kv tier: a store extent for block %d is not the one this tier wrote "
                        "(incarnation %llu, published %llu): refused, the mirror serves the block",
                        block, (unsigned long long)inc,
                        (unsigned long long)ext_inc_[(size_t)block]);
        }
        if (rc == RAD_OK && !stale) {
            if (bytes == block_bytes_ * n_layers_) {
                scatter_row(row, stage_);
                row_[(size_t)row].block = block;
                row_[(size_t)row].kind  = (uint8_t)KVRowKind::Selected;
                row_[(size_t)row].lru   = ++clock_;
                /* The row's bytes are visible before the word that names them: the resolve reads
                 * row_map[block] over the link and then the row (design §2 "I/O path"). */
                std::atomic_thread_fence(std::memory_order_release);
                row_map_[(size_t)block] = row;
                ++from_store;
                if (fetched) *fetched = 1;
                return RAD_OK;
            }
        }
        if (!stale) {
            if (rc == RAD_E_IO) {
                /* The driver refused the transfer: the store's bytes are unread, which is not a verdict on
                 * them. The caller gives the row back and reports; its next step retries. */
                ++io_fail;
                return RAD_E_IO;
            }
            /* RAD_E_STATE: absent, or the payload's CRC did not match. A block whose extent is in the
             * store's index but whose bytes are not its own is the failure the tier must never serve, so
             * it is marked bad and the step fails by name. A PROBE (the policy's prefetch) reports the
             * same verdict without condemning the block: only a step that actually reads it may. */
            if (!probe) {
                bad_[(size_t)block] = 1;
                ++bad_blocks;
            }
            return RAD_E_STATE;
        }
        /* stale: fall through to the mirror arm below. */
    }

    /* No extent: with the mirror the bytes are there (S2's authority, and a write-back makes the
     * extent later); with NOMIRROR the block is ABSENT -- no row is made, a real read fails the
     * step by name (RAD_E_STATE, counted `absent`) and a probe skips it. Never a zero-filled or
     * stale row: the store's bytes or nothing. The block is not marked bad (absent is not
     * corruption; a later write_back() makes it readable). */
    if (nomirror_ && !stale_ext) {
        if (!probe) ++absent;
        return RAD_E_STATE;
    }

    /* No extent yet: the host mirror is where the bytes are (S2 keeps it; S4 removes this arm). The
     * copy is the same bytes the resolve reads from the mirror today, so the row is exact by
     * construction. Its extent is written by the caller's evict() (write-on-eviction), never here: a
     * block may still be the sequence's partial tail, and a partly written extent would be stale. */
    if (mirror_ph_ || !mirror_ || layer_stride_ <= 0)   /* B3: the placeholder is no source */ return RAD_E_STATE;
    for (int64_t l = 0; l < n_layers_; ++l) {
        const uint8_t* src = mirror_ + l * layer_stride_ + (int64_t)block * block_bytes_;
        uint8_t* dst = plane_layer(l);
        if (dst) std::memcpy(dst + (int64_t)row * block_bytes_, src, (size_t)block_bytes_);
    }
    row_[(size_t)row].block = block;
    row_[(size_t)row].kind  = (uint8_t)KVRowKind::Selected;
    row_[(size_t)row].lru   = ++clock_;
    std::atomic_thread_fence(std::memory_order_release);   /* as above: bytes, then the presence word */
    row_map_[(size_t)block] = row;
    ++from_mirror;
    if (fetched) *fetched = 1;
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
        KVNvmeRow& r = row_[(size_t)row_map_[(size_t)block]];
        r.lru = ++clock_;
        /* A prefetched row that a read adopts is the prefetch's hit: the prediction was right, and
         * the row is the selection's from now on (design §2: "prefetched, promoted on use"). */
        if (r.kind == (uint8_t)KVRowKind::Prefetched) {
            r.kind = (uint8_t)KVRowKind::Selected;
            ++prefetch_hit;
        }
        ++row_hits;
        if (row_cache_) ++cache_hits;
        note_ev("ensure(hit)", block, row_map_[(size_t)block], (int64_t)r.kind, 0);
        return RAD_OK;
    }
    /* A row may hold a block only once its bytes are FINAL (header, "incarnation"): a block still
     * being written can change under the copy, and the ring feeds ids whose blocks may be partial
     * (a freed slot's id, a reused id). Not final: no row, no copy, no error -- the kernel reads the
     * mirror for this step, exactly as it would without the tier. Only NOMIRROR, where the mirror is
     * not the authority and a selection of a non-final block is a bug, fails loudly. */
    if (!is_final(block)) {
        /* Not a miss of the store's contract: the block's bytes are still changing (a sequence's
         * tail). It gets no row and the resolve reads the mirror for it -- exact, because that is
         * the one place the current bytes are (the design's pinned tail row is the replacement).
         * `not_final` is the truth for this case; `absent` means a FINAL block the store does not
         * hold, which is the failure NOMIRROR must report. */
        ++not_final;
        note_ev("ensure(not_final)", block, -1, 0, 0);
        return RAD_OK;
    }
    const int32_t row = choose_row(block, /*above_floor=*/true);   /* a cache fill: leave the build's */
    if (row < 0) { ++rows_full; ++fills_failed; return RAD_E_NOMEM; }
    const int rc = fill_row(row, block, fetched);
    note_ev(rc == RAD_OK ? "ensure(fill:store)" : "ensure(fill refused)", block, row, (int64_t)rc, 0);
    if (rc != RAD_OK) {
        free_rows_.push_back(row);   /* nothing was written into it: it is free again */
        ++fills_failed;
    }
    return rc;
}

int KVNvmeTier::ensure_ids(const int32_t* ids, int64_t n, int64_t* fetched, int64_t* missing,
                           std::vector<int32_t>* filled) {
    if (fetched) *fetched = 0;
    if (missing) *missing = 0;
    if (!open_) return RAD_OK;
    /* The read pool is a BATCH accelerator: one id is the sequential path's own synchronous read. */
    if (pool_ && pool_->enabled() && n > 1) return ensure_ids_pooled(ids, n, fetched, missing, filled);
    int64_t f = 0, m = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = ids[i];
        if (b < 0) continue;                     /* a free slot names no block */
        if (b >= (int32_t)blocks_) continue;     /* not this group's id: nothing the tier can hold */
        int64_t got = 0;
        const int rc = ensure(b, &got);
        if (rc == RAD_E_NOMEM && row_cache_) {
            /* S3: the plane has no free row for it this step. Under NOMIRROR the row is a cache
             * entry, not a requirement: the block is counted `missing` and the resolve's doorbell
             * fetches it when (and only if) a launch actually needs it. A refused PAYLOAD is still
             * the step's failure (above), never deferred. */
            ++m;
            continue;
        }
        if (rc != RAD_OK) return rc;             /* a refused payload fails the whole step */
        f += got;                                /* RAD_OK: the block has a row */
        if (got && filled) filled->push_back(b); /* S3: the peer ranks prefetch the same list */
    }
    if (fetched) *fetched = f;
    if (missing) *missing = m;
    return RAD_OK;
}

int KVNvmeTier::ensure_ids_pooled(const int32_t* ids, int64_t n, int64_t* fetched,
                                  int64_t* missing, std::vector<int32_t>* filled) {
    if (fetched) *fetched = 0;
    if (missing) *missing = 0;

    /* One drain for the batch. The sequential loop drains once per id; a drain applies the writer's
     * completions (it frees a write-back buffer and counts a refused write) and changes no served
     * byte -- an extent written from the mirror holds the mirror's bytes -- so fewer drains change
     * only when a block first shows as resident, never what a row receives. */
    drain();

    /* An ordered plan: one entry a usable id, in the caller's id order. The reserve pass below runs
     * singly (it is choose_row()'s order); only the store reads between the passes run in parallel. */
    enum Act : uint8_t { ActHit = 0, ActMirror = 1, ActExt = 2, ActSkip = 3, ActDefer = 4 };
    struct Plan {
        Act     act;
        int32_t block;
        int32_t row;   /* the reserved row (Hit: the row it already has; Skip: -1) */
        int32_t job;   /* ActExt: the index into jobs; else -1 */
        uint64_t expect_inc = 0;   /* ActExt: ext_inc_ at reserve (the read must validate this one) */
    };
    std::vector<Plan> plan;
    plan.reserve((size_t)(n > 0 ? n : 0));
    std::vector<KVDirectReadPool::Job> jobs;
    jobs.reserve((size_t)(n > 0 ? n : 0));
    /* The ids this pass reserved a row for, by block: a selection names a block at most a handful of
     * times, so this is the batch's own small set, not the id space (a 7.86 M-entry vector a step
     * would be worse than the scan it replaces). */
    std::unordered_map<int32_t, int32_t> reserved;
    reserved.reserve((size_t)(n > 0 ? n : 0));

    int rc = RAD_OK;   /* a hard error found while reserving: the id that stops the pass */
    /* One lock for the whole batch. The reserve pass owns the plan and the reservations; the pool's
     * scatter writes disjoint rows (it takes no tier lock, and none is needed); the publish pass reads
     * the plan unchanged. The tier's calls are the step thread's, one at a time, so holding the lock
     * across the reads waits on nothing this thread is not itself doing. */
    std::lock_guard<std::mutex> lk(mu_);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = ids[i];
        if (b < 0) continue;                     /* a free slot names no block */
        if (b >= (int32_t)blocks_) continue;     /* not this group's id: nothing it can hold */
        if (bad_[(size_t)b]) { ++fills_failed; rc = RAD_E_STATE; break; }

        const int32_t have = row_map_[(size_t)b];
        if (have >= 0) { plan.push_back(Plan{ActHit, b, have, -1}); continue; }

        /* The selection may name one block twice; the sequential loop's second visit is a HIT of
         * the row which the first visit made (row_map is not published yet here, so this pass's own
         * set answers). A block whose first visit was a Skip is not in it: the second visit is a Skip
         * too, and counts `not_final` again, exactly as two ensure() calls would. */
        const auto dup = reserved.find(b);
        if (dup != reserved.end()) { plan.push_back(Plan{ActHit, b, dup->second, -1}); continue; }

        if (!is_final(b)) {
            /* A block still being written: NO row, NO copy, NO error -- the pass's own mask covers
             * its positions and the stage fill skips it, exactly as ensure() answers a sequential
             * caller. The pooled path used to fail this under NOMIRROR (`absent`, RAD_E_STATE) while
             * the sequential path returned RAD_OK, so the POOL arm's d1 failed on a tail/gap block
             * the no-pool cell serves (07.12. night, cell E). The strictness that matters is the
             * FINAL block with no source, which the tier's store arm already fails by name. */
            /* the counters of a skip are taken in the publish pass, which stops in id order --
             * the same place ensure()'s sequential caller counts them (the pool fixture checks
             * that the two paths' counters are identical) */
            plan.push_back(Plan{ActSkip, b, -1, -1});
            continue;
        }

        const int32_t row = choose_row(b, /*above_floor=*/true);   /* a cache fill: leave the build's */
        if (row < 0) {
            /* S3: under NOMIRROR a full plane is a cache event, not the batch's failure -- the
             * resolve's doorbell fetches the block if a launch needs it (the counters are taken in
             * the publish pass, in id order, exactly as the sequential loop takes them). */
            if (row_cache_) { plan.push_back(Plan{ActDefer, b, -1, -1}); continue; }
            ++rows_full; ++fills_failed; rc = RAD_E_NOMEM; break;
        }

        const int32_t ext = store_.extent_of((uint64_t)b);
        if (ext >= 0) {
            const int32_t job = (int32_t)jobs.size();
            jobs.push_back(KVDirectReadPool::Job{ext, (uint64_t)b, row, b});
            plan.push_back(Plan{ActExt, b, row, job, ext_inc_[(size_t)b]});
            reserved.emplace(b, row);
        } else if (nomirror_) {
            /* A final block with neither row nor extent under NOMIRROR: absent, RAD_E_STATE. */
            free_rows_.push_back(row);
            ++absent;
            ++fills_failed;
            rc = RAD_E_STATE;
            break;
        } else {
            if (mirror_ph_ || !mirror_ || layer_stride_ <= 0) {   /* B3: the placeholder is no source */
                /* No extent and no mirror to copy from: sequential fill_row answers RAD_E_STATE. */
                free_rows_.push_back(row);
                ++fills_failed;
                rc = RAD_E_STATE;
                break;
            }
            plan.push_back(Plan{ActMirror, b, row, -1});
            reserved.emplace(b, row);
        }
    }

    /* PHASE B -- read every extent on the pool. A successful read scatters the payload straight into
     * its reserved row's plane (disjoint rows: one a job); nothing is published yet. */
    std::vector<int>     jrc;
    std::vector<int64_t> jbytes;
    std::vector<uint64_t> jinc;
    if (!jobs.empty()) {
        jrc.assign(jobs.size(), RAD_E_STATE);
        jbytes.assign(jobs.size(), 0);
        jinc.assign(jobs.size(), 0);
        const KVDirectReadPool::Scatter scatter =
            [this](int32_t row, const uint8_t* payload, int64_t /*bytes*/) {
                scatter_row(row, payload);
            };
        pool_->run(jobs.data(), (int64_t)jobs.size(), scatter, jrc.data(), jbytes.data(), jinc.data());
        pool_batches.fetch_add(1, std::memory_order_relaxed);
    }

    /* PHASE C -- publish in plan order: the same rows, the same clock stamps, the same counters the
     * sequential loop would leave, and the same error at the same position. `rc` already holds a hard
     * error found while reserving (the plan holds only the ids before it); a store read that failed
     * EARLIER in the order wins, exactly as a sequential fill_row would report it. */
    const int64_t payload = block_bytes_ * n_layers_;
    int64_t f = 0;
    int64_t m = 0;
    int64_t fail_at = -1;   /* the plan index a read failure stopped publishing at */
    for (size_t k = 0; k < plan.size(); ++k) {
        const Plan& p = plan[k];
        if (p.act == ActSkip) {
            ++not_final;
            continue;
        }
        if (p.act == ActDefer) {
            /* S3: no free row for it (the reserve ran out): the sequential path's counters, in id
             * order, and the block left as a cache miss for the doorbell. */
            ++rows_full;
            ++fills_failed;
            ++m;
            continue;
        }
        if (p.act == ActHit) {
            KVNvmeRow& r = row_[(size_t)p.row];
            r.lru = ++clock_;
            if (r.kind == (uint8_t)KVRowKind::Prefetched) {
                r.kind = (uint8_t)KVRowKind::Selected;
                ++prefetch_hit;
            }
            ++row_hits;
            continue;
        }
        if (p.act == ActMirror) {
            for (int64_t l = 0; l < n_layers_; ++l) {
                const uint8_t* src = mirror_ + l * layer_stride_ + (int64_t)p.block * block_bytes_;
                uint8_t* dst = plane_layer(l);
                if (dst) std::memcpy(dst + (int64_t)p.row * block_bytes_, src, (size_t)block_bytes_);
            }
            row_[(size_t)p.row].block = p.block;
            row_[(size_t)p.row].kind  = (uint8_t)KVRowKind::Selected;
            row_[(size_t)p.row].lru   = ++clock_;
            std::atomic_thread_fence(std::memory_order_release);   /* bytes, then the presence word */
            row_map_[(size_t)p.block] = p.row;
            ++from_mirror;
            ++f;
            if (filled) filled->push_back(p.block);
            continue;
        }
        /* ActExt: the pool already scattered the row on success; publish it, or report the failure.
         * THE READ INVARIANT and THE VERIFY AUDIT are the same two checks fill_row makes, on the
         * pooled payload: an extent whose incarnation is not the one the tier published is refused
         * (never served) and the mirror serves the block; with VERIFY on a payload that differs from
         * the mirror's current bytes is refused the same way (the write captured wrong bytes). */
        bool stale = false, vfail = false;
        if (jrc[(size_t)p.job] == RAD_OK && jbytes[(size_t)p.job] == payload) {
            stale = jinc[(size_t)p.job] != p.expect_inc;
            if (!stale && verify_ && mirror_ && layer_stride_ > 0) {
                for (int64_t l = 0; l < n_layers_ && !vfail; ++l) {
                    const uint8_t* m = mirror_ + l * layer_stride_ + (int64_t)p.block * block_bytes_;
                    const uint8_t* r = plane_layer(l);
                    if (!r) continue;
                    const uint8_t* rowp = r + (int64_t)p.row * block_bytes_;
                    for (int64_t j = 0; j < block_bytes_; ++j)
                        if (rowp[j] != m[j]) {
                            vfail = true;
                            static std::atomic<int> saidv{0};
                            if (!(saidv.fetch_or(1) & 1))
                                RAD_ERR("nvme kv tier VERIFY: block %d's store extent differs from the "
                                        "mirror at layer %lld byte %lld (pooled fill): the write captured "
                                        "bytes that were not the block's final ones; serving the mirror",
                                        p.block, (long long)l, (long long)j);
                            break;
                        }
                }
            }
            if (stale) {
                static std::atomic<int> saids{0};
                if (!(saids.fetch_or(1) & 1))
                    RAD_ERR("nvme kv tier: a store extent for block %d is not the one this tier wrote "
                            "(incarnation %llu, published %llu; pooled fill): refused, the mirror serves it",
                            p.block, (unsigned long long)jinc[(size_t)p.job],
                            (unsigned long long)p.expect_inc);
            }
        }
        if (jrc[(size_t)p.job] == RAD_OK && jbytes[(size_t)p.job] == payload && !stale && !vfail) {
            row_[(size_t)p.row].block = p.block;
            row_[(size_t)p.row].kind  = (uint8_t)KVRowKind::Selected;
            row_[(size_t)p.row].lru   = ++clock_;
            std::atomic_thread_fence(std::memory_order_release);
            row_map_[(size_t)p.block] = p.row;
            ++from_store;
            ++f;
            if (filled) filled->push_back(p.block);
            ++pool_fetched;
        } else if (jrc[(size_t)p.job] == RAD_OK && jbytes[(size_t)p.job] == payload && (stale || vfail)) {
            /* Refused by the invariant / the audit: the row holds the store's payload; the mirror's
             * current bytes replace it and the row is published (the sequential fill_row's fall-through). */
            ++stale_extent;
            if (vfail) ++verify_fail;
            if (mirror_ph_ || !mirror_ || layer_stride_ <= 0) {   /* B3: the placeholder is no source */
                free_rows_.push_back(p.row);
                ++fills_failed;
                rc = RAD_E_STATE;
                fail_at = (int64_t)k;
                break;
            }
            for (int64_t l = 0; l < n_layers_; ++l) {
                const uint8_t* src = mirror_ + l * layer_stride_ + (int64_t)p.block * block_bytes_;
                uint8_t* dst = plane_layer(l);
                if (dst) std::memcpy(dst + (int64_t)p.row * block_bytes_, src, (size_t)block_bytes_);
            }
            row_[(size_t)p.row].block = p.block;
            row_[(size_t)p.row].kind  = (uint8_t)KVRowKind::Selected;
            row_[(size_t)p.row].lru   = ++clock_;
            std::atomic_thread_fence(std::memory_order_release);
            row_map_[(size_t)p.block] = p.row;
            ++from_mirror;
            ++f;
            if (filled) filled->push_back(p.block);
        } else if (jrc[(size_t)p.job] == RAD_E_IO) {
            free_rows_.push_back(p.row);   /* the driver refused: no verdict on the bytes */
            ++io_fail;
            ++fills_failed;
            rc = RAD_E_IO;
            fail_at = (int64_t)k;
            break;
        } else {
            /* RAD_E_STATE: absent, or a payload the store's CRC refused -- a block the tier must never
             * serve. Marked bad (as fill_row does for a real read) and the step fails by name. */
            free_rows_.push_back(p.row);
            bad_[(size_t)p.block] = 1;
            ++bad_blocks;
            ++fills_failed;
            rc = RAD_E_STATE;
            fail_at = (int64_t)k;
            break;
        }
    }

    /* A row a plan reserved after the failure was never published: give it back. Sequential never
     * took it. (The control flow above never publishes past fail_at, so only ActMirror/ActExt rows
     * after it are outstanding, and their row_.block is still -1 -- nothing names them.) */
    if (fail_at >= 0) {
        for (size_t k = (size_t)fail_at + 1; k < plan.size(); ++k) {
            if (plan[k].act == ActMirror || plan[k].act == ActExt) free_rows_.push_back(plan[k].row);
        }
    }

    /* The outputs on an error are the SEQUENTIAL driver's: it returns before it assigns `fetched` /
     * `missing`, so they stay 0 however many rows the ids before the failing one published. The step
     * is refused either way; a caller's counter must not depend on which read path ran. */
    if (rc == RAD_OK) {
        if (fetched) *fetched = f;
        if (missing) *missing = m;
    }
    return rc;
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
    const int wrc = store_block(block);
    if (wrc != RAD_OK) return wrc;   /* keep the row: the caller retries after drain() */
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

/* ============================================================ the hot-cache policy (design §4 S3) */

int KVNvmeTier::hot_cfg(const HotCfg& c) {
    if (!open_ && c.on) return RAD_E_STATE;   /* the plane's geometry comes from open() */
    std::lock_guard<std::mutex> lk(mu_);
    hot_       = c;
    hot_on_    = c.on && open_;
    hot_epoch_ = 0;
    hot_ids_.clear();
    retiring_.clear();
    parked_.clear();
    if (hot_on_) hot_mark_.assign((size_t)blocks_, 0);
    else         hot_mark_.clear();
    return RAD_OK;
}

int64_t KVNvmeTier::pinned_rows() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    for (const KVNvmeRow& r : row_)
        if (r.block >= 0 && r.pinned) ++n;
    return n;
}

uint8_t KVNvmeTier::kind_of(int32_t block) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (block < 0 || block >= blocks_) return (uint8_t)KVRowKind::Free;
    const int32_t row = row_map_[(size_t)block];
    return row >= 0 ? row_[(size_t)row].kind : (uint8_t)KVRowKind::Free;
}

int32_t KVNvmeTier::victim_row() const {
    /* THE GUARD's other half: only a row that is not pinned is ever a victim -- a pinned row holds a
     * block the current hot set named, and a launch in flight may be reading it. Among the rest, the
     * least recently used (lowest stamp) wins. A prefetched row is stamped before the selection's
     * rows of the same step (the prefetch runs first), so an unused prediction is the first thing the
     * LRU gives up and a selection row that has been used is the last. */
    int32_t best = -1;
    uint64_t best_lru = 0;
    for (size_t r = 0; r < row_.size(); ++r) {
        const KVNvmeRow& x = row_[r];
        if (x.block < 0 || x.pinned) continue;
        if (best < 0 || x.lru < best_lru) { best = (int32_t)r; best_lru = x.lru; }
    }
    return best;
}

bool KVNvmeTier::lower_row(int32_t row) {
    note_ev("lower_row(hot LRU)", row_[(size_t)row].block, row, 0, 0);
    KVNvmeRow& r = row_[(size_t)row];
    const int32_t b = r.block;
    if (b >= 0) {
        /* The bytes are not lost by the reuse: several layers of the block are gathered into the
         * store first (write-on-eviction). With the mirror a refused write is harmless (the mirror
         * still holds the bytes, S2's authority, and the next fill reads them from there); with
         * NOMIRROR the row IS the copy, so a refused write keeps the row instead of losing the
         * block. (A completion writes its block's extent -- WRITE_AT_COMPLETION -- so the served
         * shape's lowerings find the extent resident and this never fires there.) */
        const int wrc = store_block(b);
        if (wrc != RAD_OK && nomirror_) {
            ++lower_kept;
            return false;
        }
        /* Lower the presence word AFTER the bytes are safe, with the same release order S2 publishes
         * them in. The row itself is re-handed no earlier than hot_step(e + 1): THE GUARD, header. */
        std::atomic_thread_fence(std::memory_order_release);
        if (b < blocks_ && row_map_[(size_t)b] == row) row_map_[(size_t)b] = -1;
    }
    if (r.kind == (uint8_t)KVRowKind::Prefetched) ++prefetch_drop;
    r.block  = -1;
    r.pinned = 0;
    r.lru    = 0;
    r.kind   = (uint8_t)KVRowKind::Free;
    /* S3-P: the block is remembered beside the row so a staged pass's fill can RE-ADOPT it
     * (stage_open): the bytes are still the block's, nothing is scattered into a parked row. */
    if (b >= 0) parked_.emplace_back(b, row);   /* parked at the next per-commit call, never in this one */
    else        retiring_.push_back(row);
    return true;
}

/* ============================================================ S3: the row cache (design §4 S3) */

int64_t KVNvmeTier::free_rows() const {
    std::lock_guard<std::mutex> lk(mu_);
    return (int64_t)free_rows_.size();
}

int64_t KVNvmeTier::maintain_reserve() {
    if (!open_ || !row_cache_) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    return maintain_reserve_locked();
}

int64_t KVNvmeTier::maintain_reserve_locked() {
    /* THE ONE-STEP LAG: a row lowered now is PARKED (retiring_ / parked_) and becomes free only at the
     * next release_parked, so the reserve is kept over `free + parked` -- the free rows serve the next
     * step's build and doorbell misses, the parked ones the commit after that (THE GUARD, header).
     * Only unpinned rows are candidates; lower_row() writes a block's bytes to the store before the
     * row is reused, so nothing is lost by the lowering. One pass + a partial select a commit: the
     * plane is a few hundred thousand rows and the victims are a few thousand.
     *
     * S3-P: NOT while a staged pass's fill is running. During the pass the free rows are the fill's
     * own capacity -- the staged set is exactly the kind of row this would lower -- and the reserve is
     * restored at the commit, which closes the window (stage_open / stage_close). */
    if (stage_pass_) return 0;
    int64_t need = row_reserve_ - (int64_t)(free_rows_.size() + retiring_.size() + parked_.size());
    if (need <= 0) return 0;
    reserve_cand_.clear();
    for (size_t r = 0; r < row_.size(); ++r) {
        const KVNvmeRow& x = row_[r];
        if (x.block < 0 || x.pinned) continue;
        reserve_cand_.emplace_back(x.lru, (int32_t)r);
    }
    if (reserve_cand_.empty()) return 0;
    const int64_t n = std::min<int64_t>(need, (int64_t)reserve_cand_.size());
    if (n < (int64_t)reserve_cand_.size())
        std::nth_element(reserve_cand_.begin(), reserve_cand_.begin() + (size_t)n, reserve_cand_.end());
    int64_t done = 0;
    for (int64_t i = 0; i < n; ++i)
        if (lower_row(reserve_cand_[(size_t)i].second)) ++done;
    cache_evictions.fetch_add(done);
    return done;
}

/* ============================================================ S3-P: the staged pass's row return */

int64_t KVNvmeTier::stage_open() {
    if (!open_ || !row_cache_) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    stage_pass_ = true;
    /* RE-ADOPT the policy's parked rows. The bytes are still the block's (nothing is scattered into a
     * parked row), the block is still final (a freed id's row went to retiring_ instead, forget_row),
     * and its presence word is -1 -- so publishing the same row for the same block is exact, and it is
     * not a reuse THE GUARD forbids: no launch can observe a byte that changed. A row that cannot be
     * re-adopted (the id was re-rowed by a fetch, or became non-final) is freed instead. */
    int64_t adopt = 0;
    for (const auto& pr : parked_) {
        const int32_t b = pr.first, r = pr.second;
        if (r < 0 || (size_t)r >= row_.size()) continue;
        KVNvmeRow& x = row_[(size_t)r];
        if (x.block >= 0) continue;                       /* already re-handed by release_parked */
        if (b < 0 || (int64_t)b >= blocks_) { free_rows_.push_back(r); continue; }
        if (row_map_[(size_t)b] >= 0) { free_rows_.push_back(r); continue; }   /* fetched again since */
        if (!is_final(b)) { free_rows_.push_back(r); continue; }               /* never publish a changed block */
        x.block  = b;
        x.pinned = 0;
        x.kind   = (uint8_t)KVRowKind::Selected;
        x.lru    = ++clock_;
        std::atomic_thread_fence(std::memory_order_release);
        row_map_[(size_t)b] = r;
        note_ev("stage(readopt)", b, r, 0, 0);
        ++adopt;
    }
    parked_.clear();
    stage_readopts.fetch_add(adopt);
    return adopt;
}

void KVNvmeTier::stage_close() {
    if (!open_) return;
    std::lock_guard<std::mutex> lk(mu_);
    stage_pass_ = false;
}

int64_t KVNvmeTier::stage_return(const int32_t* blocks, int64_t n) {
    /* Only inside a window: the caller's statement ("no launch of the pass reads them again") is the
     * one a staged pass's fill can make, and outside it a row may be the row of a launch in flight. */
    if (!open_ || !row_cache_ || !stage_pass_ || !blocks || n <= 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    int64_t done = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = blocks[i];
        if (b < 0 || (int64_t)b >= blocks_) continue;
        const int32_t r = row_map_[(size_t)b];
        if (r < 0) continue;
        KVNvmeRow& x = row_[(size_t)r];
        if (x.pinned) continue;   /* the step's own written blocks: never the fill's to take */
        /* The bytes must survive the taking: write-on-eviction puts the block's extent first (with
         * write-at-completion it is already resident, so this costs nothing), exactly as the policy's
         * lowering does. Under NOMIRROR a refused write means the row is the block's only copy: keep
         * it and count it. */
        const int wrc = store_block(b);
        if (wrc != RAD_OK && nomirror_) { ++stage_kept; continue; }
        std::atomic_thread_fence(std::memory_order_release);
        if (row_map_[(size_t)b] == r) row_map_[(size_t)b] = -1;
        if (x.kind == (uint8_t)KVRowKind::Prefetched) ++prefetch_drop;
        x.block  = -1;
        x.pinned = 0;
        x.lru    = 0;
        x.kind   = (uint8_t)KVRowKind::Free;
        free_rows_.push_back(r);   /* FREE NOW: the fill's next fetch takes it (the caller's statement) */
        note_ev("stage(return)", b, r, 0, 0);
        ++done;
    }
    stage_returns.fetch_add(done);
    return done;
}

int64_t KVNvmeTier::stage_return_any(int64_t n) {
    if (!open_ || !row_cache_ || !stage_pass_ || n <= 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    int64_t done = 0;
    for (int64_t k = 0; k < n; ++k) {
        const int32_t r = victim_row();
        if (r < 0) break;   /* every row is pinned (the step's own): nothing the fill may take */
        const int32_t b = row_[(size_t)r].block;
        if (b < 0) break;
        const int wrc = store_block(b);
        if (wrc != RAD_OK && nomirror_) { ++stage_kept; break; }
        std::atomic_thread_fence(std::memory_order_release);
        if (b < blocks_ && row_map_[(size_t)b] == r) row_map_[(size_t)b] = -1;
        KVNvmeRow& x = row_[(size_t)r];
        if (x.kind == (uint8_t)KVRowKind::Prefetched) ++prefetch_drop;
        x.block  = -1;
        x.pinned = 0;
        x.lru    = 0;
        x.kind   = (uint8_t)KVRowKind::Free;
        free_rows_.push_back(r);
        note_ev("stage(return-any)", b, r, 0, 0);
        ++done;
    }
    stage_returns.fetch_add(done);
    return done;
}

int KVNvmeTier::bell_fetch(int32_t block, int32_t* row, bool* retry) {
    if (row) *row = -1;
    if (retry) *retry = false;
    if (block < 0 || (int64_t)block >= blocks_) return RAD_E_INVAL;
    if (bad_[(size_t)block]) return RAD_E_STATE;
    const int32_t have = row_map_[(size_t)block];
    if (have >= 0) {
        /* The commit's fetch driver (or an earlier entry of this launch) rowed it first: a hit. */
        if (row) *row = have;
        return RAD_OK;
    }
    if (!is_final(block)) return RAD_E_STATE;   /* the kernel never rings one: never a snapshot */
    /* THE IN-FLIGHT WRITE: a completion claims the block's extent before its write lands, and the
     * incarnation this side validates against (ext_inc_) is published by drain() when the write
     * completes. A claimed extent with no published incarnation is therefore a write still in
     * flight -- answer nothing yet and let the next pass retry. (A failed or stale write is
     * published by the drain too: its extent is dropped or re-owned, so extent_of goes -1 or the
     * incarnation turns nonzero and the fill below reaches its own verdict.) Without this the
     * service answered FAILED for a block the store was about to hold and the kernel latched. */
    if (ext_inc_[(size_t)block] == 0 && store_.extent_of((uint64_t)block) >= 0) {
        if (retry) *retry = true;
        return RAD_E_STATE;
    }
    /* A FREE row, never a victim: the service runs while the step's launches are in flight, and a
     * row it took back could still be named by one of them (THE GUARD's hazard). The reserve
     * maintain_reserve() keeps is what makes this find a row; a miss without one is answered FAILED
     * and the kernel's strict latch names the step (the alarm). */
    const int32_t r = choose_row(block);
    if (r < 0) { ++rows_full; return RAD_E_NOMEM; }
    int64_t f = 0;
    const int rc = fill_row(r, block, &f);
    if (rc != RAD_OK) {
        free_rows_.push_back(r);   /* nothing was written into it */
        return rc;
    }
    if (row) *row = r;
    ++bell_fetches;
    note_ev("bell_fetch", block, r, 0, 0);
    return RAD_OK;
}

int64_t KVNvmeTier::bell_service() {
    if (!open_ || !bell_n_) return 0;
    /* A lock- and store-free peek first. n is the largest count a launch has published (the kernel's
     * raise is a racy read-modify-write, so a smaller value can be written last): scan up to the
     * largest n seen, and sweep the WHOLE capacity every 16th pass -- a lost raise then costs that
     * entry a few ms of service delay, never a lost entry. A tier that never rang returns here. */
    const uint32_t n = *(volatile uint32_t*)bell_n_;
    if ((int64_t)n > bell_scan_) bell_scan_ = (int64_t)n;
    if (bell_scan_ == 0) return 0;
    int64_t lim = bell_scan_;
    if (++bell_pass_ >= 16) { bell_pass_ = 0; lim = kBellCap; }
    if (lim > kBellCap) lim = kBellCap;
    volatile uint32_t* const ent = (volatile uint32_t*)(bell_hdr_ + kBellHeader);
    bool pending = false;
    for (int64_t k = 0; k < lim && !pending; ++k)
        pending = ent[4 * k + 1] != ent[4 * k + 2];   /* req != ack: an unanswered entry */
    if (!pending) return 0;
    /* The store's completions are applied before a fill validates an extent (ext_inc_); drain()
     * takes mu_ itself, so it runs before the lock. fill_row's scratch (stage_) is under mu_. */
    (void)drain();
    std::lock_guard<std::mutex> lk(mu_);
    int64_t served = 0;
    for (int64_t k = 0; k < lim; ++k) {
        volatile uint32_t* const e = ent + (size_t)(4 * k);
        const uint32_t req = e[1];
        if (req == e[2]) continue;                 /* answered, or never written */
        std::atomic_thread_fence(std::memory_order_acquire);   /* the block, before the req naming it */
        const int32_t block = (int32_t)e[0];
        int32_t row = -1;
        bool retry = false;
        const int rc = bell_fetch(block, &row, &retry);
        if (retry) {
            /* The extent is still being written: leave the entry pending but keep working through
             * the rest of the bell (the kernel polls every entry; a stalled one does not gate the
             * others). It is retried on the next pass. */
            ++bell_retries;
            continue;
        }
        if (rc != RAD_OK) ++bell_refused;
        e[3] = (uint32_t)(rc == RAD_OK ? row : -1);   /* the answer... */
        std::atomic_thread_fence(std::memory_order_release);
        e[2] = req;                                    /* ...then the echo the kernel polls */
        ++served;
        /* One pass's hold on mu_ is bounded: the step thread's commit takes it too. */
        if (served >= 16) break;
    }
    if (served) ++bell_scans;
    return served;
}

int32_t KVNvmeTier::last_refused_block() const {
    if (!bell_hdr_) return -1;
    std::atomic_thread_fence(std::memory_order_acquire);
    return *(volatile int32_t*)(bell_hdr_ + kBellRefusedOff);
}

int KVNvmeTier::hot_step(const HotSet& s, int64_t* fetched, int64_t* missing) {
    if (fetched) *fetched = 0;
    if (missing) *missing = 0;
    if (!open_ || !hot_on_) return RAD_OK;   /* off: S2's path, and nothing here has a row */
    drain();
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t e = ++hot_epoch_;
    int64_t got = 0, miss = 0;

    /* 1. THE GUARD's reuse delay: the rows lowered at the previous step are free only now. A launch
     * that could still have read their old presence words has completed since (the caller's quiesce
     * points are one step apart), so nothing in flight can name them. */
    release_parked();

    /* 2. This step's hot set: the sink ids, then the MOST RECENT local ids (the caller lists them
     * oldest to newest), then the selection that just ran -- deduped, in pin order. */
    hot_ids_.clear();
    auto mark = [&](const int32_t* ids, int64_t n, int64_t limit, bool newest) {
        if (!ids || n <= 0 || limit == 0) return;
        if (limit < 0 || limit > n) limit = n;
        const int64_t first = newest ? n - limit : 0;
        for (int64_t k = 0; k < limit; ++k) {
            const int32_t b = ids[first + k];
            if (b < 0 || (int64_t)b >= blocks_) continue;
            if (hot_mark_[(size_t)b] == (uint32_t)e) continue;   /* one id once, whatever list it came from */
            hot_mark_[(size_t)b] = (uint32_t)e;
            hot_ids_.push_back(b);
        }
    };
    /* S4's block-table feed has already taken every sequence's sink and the last cfg.local COMPLETE
     * blocks of every sequence, so its lists are pinned whole; a caller that states one list gets
     * the head (sink) / tail (local) by the configured counts. */
    mark(s.sink, s.n_sink, s.sink_per_seq ? -1 : hot_.sink, false);
    mark(s.local, s.n_local, s.local_per_seq ? -1 : hot_.local, true);
    mark(s.sel, s.n_sel, -1, false);

    /* 3. Every row this step's hot set does not name goes back to the LRU: unpinned, Selected, its
     * stamp kept, so the oldest of them is the first victim. A pin the CALLER took (pin()) is left
     * alone -- this file only gives back what it took. */
    for (KVNvmeRow& r : row_) {
        if (r.block < 0 || r.kind != (uint8_t)KVRowKind::Pinned) continue;
        if (hot_mark_[(size_t)r.block] == (uint32_t)e) continue;
        r.pinned = 0;
        r.kind   = (uint8_t)KVRowKind::Selected;
        note_ev("hot_unpin", r.block, (int32_t)(&r - row_.data()), 0, 0);
        ++hot_unpins;
    }

    /* 4. The prefetch: the caller's prediction for the next step into FREE rows, unpinned and marked
     * Prefetched, so a prediction that is not read is simply dropped (never a correctness problem:
     * the row holds the mirror's or the store's CRC-checked bytes). It never evicts, and it never
     * takes a row the hot set still needs: the rows left over after every hot id without one has its
     * claim are the most it may fill. Running before the pins are taken is deliberate -- a prefetched
     * row then carries the earlier stamp of the step, so an unused prediction is the LRU's first
     * candidate rather than a selection row. A payload the store refuses is skipped here and reported
     * by the step that actually reads the block. */
    if (hot_.prefetch && s.next && s.n_next > 0) {
        int64_t needy = 0;
        for (int32_t b : hot_ids_)
            if (row_map_[(size_t)b] < 0 && !bad_[(size_t)b]) ++needy;
        int64_t room = (int64_t)free_rows_.size() - needy;
        int64_t issued = 0;
        for (int64_t i = 0; i < s.n_next && issued < hot_.prefetch_max && issued < room; ++i) {
            const int32_t b = s.next[i];
            if (b < 0 || (int64_t)b >= blocks_) continue;
            if (row_map_[(size_t)b] >= 0 || bad_[(size_t)b]) continue;
            if (!is_final(b)) continue;              /* a partial block is never copied (incarnation) */
            const int32_t r = choose_row(b, /*above_floor=*/true);   /* a prediction: never the floor */
            if (r < 0) break;                        /* the plane is full: prefetch takes nothing */
            int64_t f = 0;
            if (fill_row(r, b, &f, /*probe=*/true) != RAD_OK) { free_rows_.push_back(r); continue; }
            row_[(size_t)r].kind   = (uint8_t)KVRowKind::Prefetched;
            row_[(size_t)r].pinned = 0;
            ++prefetch_issued;
            ++issued;
            got += f;
        }
    }

    /* 5. The hot set's rows and pins. A hot id already in a row (the prefetch above may have just
     * put it there: that is a prefetch hit) is pinned where it is; one without a row is filled now
     * from the store (CRC checked) or the mirror -- the same bytes the resolve would have read. */
    int rc = RAD_OK;
    for (int32_t b : hot_ids_) {
        if (bad_[(size_t)b]) { rc = RAD_E_STATE; break; }   /* the step must refuse it, as with ensure() */
        /* A hot id whose bytes are not final yet (a sequence's tail) has no row and is served by
         * the mirror: `not_final` counts it, exactly as ensure() does, and it is NOT an `absent`
         * miss -- absent is a FINAL block with neither row nor extent. */
        if (!is_final(b)) {
            ++not_final;
            ++hot_missing;
            ++miss;
            continue;
        }
        const int32_t have = row_map_[(size_t)b];
        if (have >= 0) {
            KVNvmeRow& r = row_[have];
            r.lru = ++clock_;
            if (r.kind == (uint8_t)KVRowKind::Prefetched) ++prefetch_hit;
            r.kind = (uint8_t)KVRowKind::Pinned;
            if (!r.pinned) { r.pinned = 1; ++hot_pins; }
            continue;
        }
        int32_t r = choose_row(b, /*above_floor=*/true);   /* the hot set is a cache fill: leave the build's */
        if (r < 0) {
            /* No free row: take the LRU's oldest, which is a row of an EARLIER hot set and, by THE
             * GUARD, is re-handed only at the next step -- so this hot id has no row this step and is
             * served by S2's path (the store or the mirror). Not an error: ensure() keeps its
             * RAD_E_NOMEM for a caller that wants the plane's state, and the policy's answer to a
             * full plane is "read the mirror", never "rewrite a row a launch may name". */
            r = victim_row();
            if (r < 0) { ++hot_missing; ++miss; continue; }   /* every row is pinned: over capacity */
            lower_row(r);
            ++hot_evictions;
            ++hot_missing;
            ++miss;
            continue;
        }
        int64_t f = 0;
        const int frc = fill_row(r, b, &f);
        if (frc != RAD_OK) {
            free_rows_.push_back(r);
            if (frc == RAD_E_STATE) { rc = RAD_E_STATE; break; }
            continue;   /* RAD_E_IO: the driver refused; the block keeps no row and the step retries */
        }
        row_[(size_t)r].pinned = 1;
        row_[(size_t)r].kind   = (uint8_t)KVRowKind::Pinned;
        ++hot_pins;
        got += f;
    }

    if (fetched) *fetched = got;
    if (missing) *missing = miss;
    return rc;
}

std::string KVNvmeTier::report() const {
    char b[1024];
    std::snprintf(b, sizeof(b),
                  "nvme kv tier: %lld rows x %lld B (%lld layers, %lld B a block), id space %lld, "
                  "%lld extents of %lld B%s; hits %lld, from store %lld, from mirror %lld, evictions %lld, "
                  "write-backs %lld, completed %lld (failed %lld), partials %lld, rows %lld, forgotten %lld, not final %lld, "
                  "stale extent %lld, VERIFY fail %lld, bad %lld, absent %lld, io_fail %lld, fills failed %lld, "
                  "plane full %lld",
                  (long long)rows_, (long long)(n_layers_ * block_bytes_), (long long)n_layers_,
                  (long long)(n_layers_ * block_bytes_), (long long)blocks_,
                  (long long)store_.extents(), (long long)store_.pitch(),
                  nomirror_ ? " (NOMIRROR: the store is the authority)" : "",
                  (long long)row_hits.load(), (long long)from_store.load(),
                  (long long)from_mirror.load(), (long long)evictions.load(),
                  (long long)write_backs.load(), (long long)completed.load(),
                  (long long)complete_fail.load(), (long long)partials.load(),
                  (long long)rows_reserved.load(),
                  (long long)forgotten.load(), (long long)not_final.load(),
                  (long long)stale_extent.load(), (long long)verify_fail.load(),
                  (long long)bad_blocks.load(),
                  (long long)absent.load(),
                  (long long)io_fail.load(), (long long)fills_failed.load(),
                  (long long)rows_full.load());
    std::string out(b);
    if (row_cache_) {
        std::snprintf(b, sizeof(b),
                      "\nnvme kv tier cache: reserve %lld rows (%lld free), lowered %lld, hits %lld, "
                      "doorbell %lld fetched (%lld refused, %lld retried, %lld scans), "
                      "%lld lowering(s) kept (no store copy)",
                      (long long)row_reserve_,
                      (long long)([this] {
                          std::lock_guard<std::mutex> lk(mu_);
                          return (int64_t)free_rows_.size();
                      }()),
                      (long long)cache_evictions.load(), (long long)cache_hits.load(),
                      (long long)bell_fetches.load(),
                      (long long)bell_refused.load(), (long long)bell_retries.load(),
                      (long long)bell_scans.load(), (long long)lower_kept.load());
        out += b;
        /* S3-P: a staged pass's fill -- the rows it re-adopted from the parked list and the ones it
         * took back inside the pass (each is one CRC-checked re-fetch for a later layer). */
        std::snprintf(b, sizeof(b),
                      "\nnvme kv tier stage: window %s, %lld row(s) re-adopted, %lld returned in-pass "
                      "(%lld kept: no store copy)",
                      stage_pass_.load() ? "open" : "shut",
                      (long long)stage_readopts.load(), (long long)stage_returns.load(),
                      (long long)stage_kept.load());
        out += b;
        /* The store's own verdict on those writes: a completion whose claim moved (`stale`), a
         * driver refusal (`failed`) and the extents the ring had to take back. A settle check that
         * says "not written" while this line says `stale 0, failed 0` is the store's publication,
         * not the write (the 08.12 step-4397 seam). */
        std::snprintf(b, sizeof(b),
                      "\nnvme kv tier store: %lld write(s) (%lld failed, %lld stale), %lld eviction(s), "
                      "%lld read(s) absent, %lld CRC refused",
                      (long long)store_.writes.load(), (long long)store_.write_fail.load(),
                      (long long)store_.stale_write.load(), (long long)store_.evicted.load(),
                      (long long)store_.read_absent.load(), (long long)store_.crc_fail.load());
        out += b;
    }
    if (hot_on_) {
        std::snprintf(b, sizeof(b),
                      "\nnvme kv tier hot: sink %lld, local %lld, prefetch %s (%lld a step); pinned %lld, "
                      "unpinned %lld, lru evictions %lld, missing %lld, prefetch issued %lld hit %lld drop %lld",
                      (long long)hot_.sink, (long long)hot_.local, hot_.prefetch ? "on" : "off",
                      (long long)hot_.prefetch_max, (long long)hot_pins.load(),
                      (long long)hot_unpins.load(), (long long)hot_evictions.load(),
                      (long long)hot_missing.load(), (long long)prefetch_issued.load(),
                      (long long)prefetch_hit.load(), (long long)prefetch_drop.load());
        out += b;
    }
    if (pool_) {
        std::snprintf(b, sizeof(b),
                      "\nnvme kv tier read pool: %d threads, %lld batches, %lld reads (%lld failed), "
                      "%lld rows from the store",
                      pool_->threads(), (long long)pool_batches.load(), (long long)pool_->reads.load(),
                      (long long)pool_->read_fail.load(), (long long)pool_fetched.load());
        out += b;
    }
    return out;
}

}  /* namespace rad */
