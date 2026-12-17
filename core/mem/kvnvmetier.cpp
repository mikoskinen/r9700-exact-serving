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
#include <fcntl.h>
#include <unistd.h>
#include "rad_internal.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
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

/* ================== PROFILING (14.12.2026, the S3 work-item ranking): timers only,
 * off unless RADIANCE_KV_PROF=1. No behaviour change: counters and clock reads. ================== */
struct KvProf {
    enum Slot { kHotTotal, kDrain, kPark, kMark, kUnpin, kPre, kStep5, kPhA, kPhB, kPhC,
                kComplete, kReserve, kPartials, kMaint,
                /* S4-TRACE (15.12.): the completion's named host phases (a step's ~0.8 s between
                 * its run and the next one). kComplete is the WHOLE complete_blocks() call; the
                 * wac_* slots split it, and the write_* slots split the per-block write inside. */
                kCompleteMark, kCompleteSort, kCompletePin, kCompleteWrite, kCompleteFlush,
                kCompleteDrain, kCompleteSettle,
                kWriteAlloc, kWriteMemset, kWriteGather, kWriteClaim,
                /* the fetch driver's plan -> read -> publish (the staged fill's and the selection's) */
                kFetchPlan, kFetchRead, kFetchPublish, kPrefixWalk, kN };
    bool on;
    std::atomic<int64_t> ns[kN], calls[kN];
    std::atomic<int64_t> mark_n{0}, ids_sum{0}, ids_max{0}, rows_seen{0},
                         h_hit{0}, h_skip{0}, h_defer{0}, h_lower{0}, h_fill{0}, h_mirror{0};
    KvProf() {
        for (int i = 0; i < kN; ++i) { ns[i].store(0); calls[i].store(0); }
        const char* e = std::getenv("RADIANCE_KV_PROF");
        on = e && *e && std::atoi(e) != 0;
    }
};
static KvProf& kvprof() { static KvProf p; return p; }
struct KvProfScope {
    KvProf& p; int s; std::chrono::steady_clock::time_point t0;
    explicit KvProfScope(int slot)
        : p(kvprof()), s(slot),
          t0(p.on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    ~KvProfScope() {
        if (!p.on) return;
        p.ns[s].fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now() - t0).count(),
                          std::memory_order_relaxed);
        p.calls[s].fetch_add(1, std::memory_order_relaxed);
    }
};

/* A report-only wall clock around one call (15.12.): the fetch driver's ensure_ids() and the commit's
 * maintain_reserve() are the step's other host-side costs, and a cell must name the next wall from its
 * own numbers. Two clock reads a call, no branch on a switch; the calls are one a group a commit. */
struct CallClock {
    std::atomic<int64_t>* ns;
    std::atomic<int64_t>* calls;
    std::chrono::steady_clock::time_point t0;
    CallClock(std::atomic<int64_t>& n, std::atomic<int64_t>& c)
        : ns(&n), calls(&c), t0(std::chrono::steady_clock::now()) {}
    ~CallClock() {
        ns->fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - t0).count(),
                      std::memory_order_relaxed);
        calls->fetch_add(1, std::memory_order_relaxed);
    }
};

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

namespace {
/* The unit test's completion seam (KVNvmeTier::set_test_write_seam): a function pointer pair, null
 * on every start that does not install one. */
void (*&test_seam_fn_impl()) (void*, const int32_t*, int64_t) {
    static void (*fn)(void*, const int32_t*, int64_t) = nullptr;
    return fn;
}
void*& test_seam_arg_impl() {
    static void* a = nullptr;
    return a;
}
}  /* namespace */

int& KVNvmeTier::test_nomirror() {
    static int v = -1;
    return v;
}

void KVNvmeTier::set_test_write_seam(void (*fn)(void*, const int32_t*, int64_t), void* arg) {
    /* One slot a process: a test binary runs one case at a time (the tier tests' pattern). */
    test_seam_fn_impl()  = fn;
    test_seam_arg_impl() = arg;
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

    /* 16.12. DEBUG (RADIANCE_KV_NVME_CORRUPT="<rank>:<every>"): a deliberate bad block for the
     * corruption repro -- every `every`-th completion on the tier whose file ends ".r<rank>" gets one
     * byte of its extent scrambled on the device, so the next READ of it fails the store's CRC (the
     * index's CRC is untouched: the write path is bypassed on purpose). Read once, at open. */
    {
        const char* e = std::getenv("RADIANCE_KV_NVME_CORRUPT");
        if (e && *e) {
            int rank = 0; long long every = 0;
            if (std::sscanf(e, "%d:%lld", &rank, &every) == 2 && every > 0) {
                const std::string suffix = fmt(".r%d", rank);
                if (c.path.size() >= suffix.size() &&
                    c.path.compare(c.path.size() - suffix.size(), suffix.size(), suffix) == 0) {
                    corrupt_path_ = c.path;
                    corrupt_every_ = every;
                    RAD_ERR("nvme kv tier: DEBUG CORRUPT on %s: every %lld-th completion's extent is scrambled",
                            c.path.c_str(), every);
                }
            }
        }
    }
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
            refuse_mark_.clear();
            store_.close();
            return RAD_E_NOMEM;
        }
        for (int64_t b = 0; b < c.blocks; ++b) row_map_[b] = -1;
    }
    bad_.assign((size_t)c.blocks, 0);
    /* The refusal class is a per-block byte with bad_'s own lifetime: a tier reopened (or an open
     * that failed) must not inherit a mark from the previous life. */
    refuse_mark_.assign((size_t)c.blocks, 0);
    defer_pending_.assign((size_t)c.blocks, 0);
    /* The block-finality map is the resolve's `final` operand (final_map()), read on the card like the
     * row map above, so it takes the same pinned allocation path; a pageable buffer faults the first
     * launch. One byte a block, zero = not final. Under the row cache (NOMIRROR) the allocation
     * continues past the map with the doorbell, in the same pinned area: the kernel reaches it from
     * the `final` operand it already has (kvnvmetier.h, "the doorbell"). */
    row_cache_    = c.nomirror && c.row_cache;
    {
        /* THE BUILD'S FLOOR (13.12.): parked rows the staged fill's stage_open leaves UNTOUCHED for
         * the build of the step ahead (kvnvmetier.h, stage_open). RADIANCE_KV_NVME_BUILD_FLOOR
         * overrides it; 0 = the old behaviour byte for byte (the unit test that states the stop's
         * exact state sets 0). Never more than a quarter of the plane. */
        const char* e = std::getenv("RADIANCE_KV_NVME_BUILD_FLOOR");
        build_floor_ = (e && *e) ? (int64_t)std::atoll(e) : (int64_t)2048;
        if (build_floor_ < 0) build_floor_ = 0;
        if (build_floor_ > rows / 4) build_floor_ = rows / 4;
    }
    {
        /* THE FILL'S MARGIN (kvnvmetier.h): rows kept for the staged fill's own take, outside the
         * free and the parked pools, one commit behind. RADIANCE_KV_NVME_FILL_KEEP overrides it;
         * 0 = off (the fill takes from the free/parked pools as before). An eighth of the plane at
         * most. */
        const char* e = std::getenv("RADIANCE_KV_NVME_FILL_KEEP");
        fill_keep_ = (e && *e) ? (int64_t)std::atoll(e) : (int64_t)4096;
        if (fill_keep_ < 0) fill_keep_ = 0;
        if (fill_keep_ > rows / 8) fill_keep_ = rows / 8;
        if (!row_cache_) fill_keep_ = 0;
        fill_ready_.clear();
        fill_next_.clear();
    }
    {
        const char* e = std::getenv("RADIANCE_KV_NVME_RESERVE");
        const long long v = (e && *e) ? std::atoll(e) : 0;
        row_reserve_ = c.row_reserve > 0 ? c.row_reserve : (v > 0 ? (int64_t)v : (row_cache_ ? kDefaultReserve : 0));
        /* A reserve never more than half the plane: the cache has to hold something. */
        if (row_reserve_ > rows / 2) row_reserve_ = rows / 2;
        if (!row_cache_) row_reserve_ = 0;
    }
    /* THE BUILD'S WAIT (audit #13): the ordinary bound, from the Cfg so a host test can shorten it;
     * the served form's 4000 is today's constant, byte for byte. */
    build_wait_ms_ = c.build_wait_ms > 0 ? c.build_wait_ms : (int64_t)4000;
    {
        /* THE DOORBELL'S MARGIN (kvnvmetier.h): rows kept for the doorbell alone. An eighth of the
         * plane at most; 0 = off (the old behaviour, the tier tests' setting). */
        const char* e = std::getenv("RADIANCE_KV_NVME_BELL_KEEP");
        bell_keep_ = (e && *e) ? (int64_t)std::atoll(e) : (int64_t)4096;
        if (bell_keep_ < 0) bell_keep_ = 0;
        if (bell_keep_ > rows / 8) bell_keep_ = rows / 8;
        if (!row_cache_) bell_keep_ = 0;
        bell_ready_.clear();
        bell_next_.clear();
    }
    {
        /* THE POOLED PASS'S BATCH (kvnvmetier.h, kBellBatch): the entries one service pass takes when
         * the read pool is armed. RADIANCE_KV_NVME_BELL_BATCH=<n>; 0 = the sequential pass's 16 even
         * with a pool (the diagnosis's control), negative = the default. Independent of the pool: an
         * unarmed pool runs the sequential pass whatever this says. */
        const char* e = std::getenv("RADIANCE_KV_NVME_BELL_BATCH");
        const long long v = (e && *e) ? std::atoll(e) : -1;
        bell_batch_ = v < 0 ? kBellBatch : (int64_t)v;
        if (bell_batch_ > kBellCap) bell_batch_ = kBellCap;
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
            refuse_mark_.clear();
            store_.close();
            return RAD_E_NOMEM;
        }
        std::memset(final_, 0, (size_t)fin_bytes);
        final_n_ = c.blocks;
        bell_hdr_ = nullptr;
        bell_n_   = nullptr;
        bell_scan_ = 0;
        bell_pass_ = 0;
        /* The peek ages entries up to kBellCap, so the trackers are sized before any pass; the bound
         * is reset here so an open is the authoritative one and a test's hook is per-tier. */
        bell_timeout_ns_ = kBellSpinNs;
        bell_seen_req_.assign((size_t)kBellCap, 0);
        bell_seen_ns_.assign((size_t)kBellCap, 0);
        /* The report's own first-seen table (bell_unanswered): an open is a fresh ring, so no age
         * survives one (the memory is zeroed below and every req starts from 0). */
        bell_rep_req_.assign((size_t)kBellCap, 0);
        bell_rep_ns_.assign((size_t)kBellCap, 0);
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
    held_ref_.assign((size_t)c.blocks, 0);   /* S4-LRUO4: no selection-table positions yet */
    inc_gen_.assign((size_t)c.blocks, 0);   /* every id starts in its first incarnation */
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
    /* The tier's only stable identity: each rank (and each tier) opens its own file, and the group's
     * name is not reachable at this layer (the report prints this path). */
    path_         = c.path;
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
    lru_prev_.assign((size_t)rows, -2);
    lru_next_.assign((size_t)rows, -1);
    lru_held_.assign((size_t)rows, 0);
    lru_head_ = lru_tail_ = -1;
    held_head_ = held_tail_ = -1;
    lru_scratch_.clear();
    tbl_prev_.clear();
    pending_      = 0;
    wb_.clear();
    hot_          = HotCfg{};   /* the policy is armed by hot_cfg(), never by open() */
    hot_on_       = false;
    hot_epoch_    = 0;
    sel_prev_.clear();
    sel_prev_n_ = 0;
    hot_ref_.clear();
    hot_dirty_.clear();
    hot_dirty_ids_.clear();
    hot_departed_.clear();
    hot_feed_.clear();
    hot_feed_prev_.clear();
    hot_members_ = 0;
    hot_ids_.clear();
    retiring_.clear();
    parked_.clear();
    commit_retiring_.clear();
    commit_parked_.clear();
    in_commit_ = false;
    stage_pass_ = false;
    /* A hold is this tier's memory of a piece in flight; a reopen that inherited one would deny the
     * floor for the whole first pass. The clear is a counted release (the ledger stays exact) and it
     * clears the exclusion list with the flag. */
    if (stage_hold_) { stage_hold_ = 0; stage_hold_released.fetch_add(1, std::memory_order_relaxed); }
    clear_protected_locked();
    /* THE EXCLUSION LIST's bitmap: one bit a plane row (rows/8 bytes; 70 KiB at 565k rows). Allocated
     * here so the fill's per-descriptor registration never allocates. */
    prot_.assign((size_t)((rows + 63) / 64), 0);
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
    /* S4-DEFER3: the cell ends here -- apply what the last steps recorded (there is no next commit
     * to apply them) and REPORT the count, so a cell's defer bookkeeping always ends at 0 and a
     * leak would be named rather than hidden. */
    {
        std::lock_guard<std::mutex> lk(mu_);
        int64_t applied = 0;
        auto flush_one = [&](const std::vector<DeferEv>& v) {
            for (const DeferEv& d : v) {
                if (d.block >= 0 && (int64_t)d.block < blocks_ && d.ext >= 0 &&
                    store_.extent_of((uint64_t)d.block) == d.ext)
                    store_.release(d.ext, (uint64_t)d.block);
                frees_deferred.fetch_sub(1, std::memory_order_relaxed);
                ++applied;
            }
        };
        flush_one(defer_apply_);
        defer_apply_.clear();
        flush_one(defer_next_);
        defer_next_.clear();
        RAD_INFO("nvme kv tier defer: %lld free(s) applied at close, %lld left pending",
                 (long long)applied, (long long)frees_deferred.load());
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        wb_.clear();
        row_.clear();
        lru_prev_.clear();
        lru_next_.clear();
        lru_held_.clear();
        lru_head_ = lru_tail_ = -1;
        held_head_ = held_tail_ = -1;
        held_ref_.clear();
        tbl_prev_.clear();
        if (row_map_) {
            if (row_map_dev_) rad_device_allocator().free(row_map_, RAD_MEM_HOST_PINNED);
            else               rad_malloc_allocator().free(row_map_, RAD_MEM_HOST_PINNED);
            row_map_ = nullptr;
            row_map_dev_ = false;
        }
        bad_.clear();
        refuse_mark_.clear();
        defer_pending_.clear();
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
        bell_seen_req_.clear();
        bell_seen_ns_.clear();
        bell_rep_req_.clear();
        bell_rep_ns_.clear();
        row_cache_ = false;
        row_reserve_ = 0;
        reserve_cand_.clear();
        ext_inc_.clear();
        inc_gen_.clear();
        free_rows_.clear();
        sel_prev_.clear();
        sel_prev_n_ = 0;
        hot_ref_.clear();
        hot_dirty_.clear();
        hot_dirty_ids_.clear();
        hot_departed_.clear();
        hot_feed_.clear();
        hot_members_ = 0;
        hot_ids_.clear();
        retiring_.clear();
        parked_.clear();
        commit_retiring_.clear();
        commit_parked_.clear();
        in_commit_ = false;
        bell_ready_.clear();
        bell_next_.clear();
        stage_pass_ = false;
        /* A closed tier holds nothing: the clear is a counted release (a report after it never says
         * "held" and the ledger of the tier's own lifetime still closes). The exclusion list goes with
         * the flag -- a reopen starts with no named row. */
        if (stage_hold_) { stage_hold_ = 0; stage_hold_released.fetch_add(1, std::memory_order_relaxed); }
        clear_protected_locked();
        prot_.clear();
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
    std::unique_lock<std::mutex> lk(mu_);
    KvProfScope ps_reserve(KvProf::kReserve);
    const uint64_t epoch = ++reserve_epoch_;
    int64_t got = 0;
    /* The live-row candidates for the build's spare, built at most once a call (the degenerate
     * full-plane state only), coldest first: one scan + a sort, never a scan a row. */
    std::vector<std::pair<uint64_t, int32_t>> cand;
    size_t cand_i = 0;
    bool   cand_built = false;
    bool   prot_blocked = false;   /* the take found candidates and every one was a piece's row */
    auto take_lowered = [&]() -> int32_t {
        /* THE PIECE'S EXCLUSION LIST, NOT A WHOLESALE HOLD (17.12.). The take used to be refused while
         * ANY piece was built and uncopied (piece_held_locked), and that is what the card gate's
         * extreme cell broke: 196,640 rows and 32 long sessions, the step's own BUILD could not
         * reserve a row while the fill held one piece -- "1024 block(s) this step writes have no row
         * ... free 0, parked 0, the live take empty", then the commit's 60 s reserve wait and a rank
         * barrier timeout. Now only a row the piece's descriptors read is refused: a RIDING pass's
         * window is shut (stage_pass_ false) and its live rows are the build's spare by the wac_ arm
         * below, exactly as before -- the spare just cannot be a row the piece is about to copy from.
         * A candidate that IS named is skipped, and the next coldest is tried. */
        /* THE BUILD'S SPARE, part 2: a LIVE row, lowered now and re-published for this step's own
         * device store. Only while a STAGED, NON-RIDING pass's window is open (stage_pass_): the
         * step whose pass the engine has just collected was a pass on the stage view, which issues
         * no resolve -- its only row readers are the host-built stage lists, and every one of them
         * has landed before the build (the collect came after the last layer's wait). So no launch
         * can miss a row this call lowers (the doorbell never gets a free row while the plane is
         * this full, and a miss would latch), and the row's new content is the device store's, a
         * launch ordered behind every launch that could have read the old word. A resolving pass
         * closes the window (stage_window), so a build after one never takes a live row. */
        if (!stage_pass_ && !last_staged_.load() && !wac_) return -1;
        /* ...AND WHEN THE COMMIT HAS ALREADY WAITED FOR THE STEP'S OWN END (14.12., the AX warm-up's
         * second wall: `kv group 1: rank 0: 18 block(s) this step writes have no row`, free 0 / parked
         * 0 / the live take empty, 4 s a step). Under WRITE_AT_COMPLETION the engine's commit waits
         * for EVERY rank's step-end event BEFORE it writes the completion (engine.cpp,
         * complete_order_wait): the step whose launches could name a row has completed, so a live row
         * lowered here cannot be read by any launch of it -- the same proof stage_pass_ gives for a
         * staged, non-riding pass, obtained from the commit instead. The row's new content is this
         * step's device store, and every launch that reads it is issued after this build. Without WAC
         * the commit does not wait (the mirror is the authority and the write path is the caller's),
         * so the old, window-only gate stands. */
        if (!cand_built) {
            cand.reserve(row_.size());
            for (size_t rr = 0; rr < row_.size(); ++rr) {
                const KVNvmeRow& x = row_[rr];
                if (x.block < 0 || x.pinned) continue;
                cand.emplace_back(x.lru, (int32_t)rr);
            }
            std::sort(cand.begin(), cand.end());   /* maintain_reserve's order: the coldest first */
            cand_built = true;
        }
        while (cand_i < cand.size()) {
            const int32_t rr = cand[cand_i++].second;
            KVNvmeRow& x = row_[(size_t)rr];
            if (x.block < 0 || x.pinned) continue;      /* taken by another path since the scan */
            if (row_protected(rr)) {                    /* a built piece reads it: not this take's */
                prot_blocked = true;
                stage_prot_skipped.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (!lower_row_impl(rr, /*park=*/false)) continue;   /* the store refused: the row is kept */
            return rr;
        }
        return -1;
    };
    /* THE BUILD WAITS FOR A ROW, IT DOES NOT REFUSE THE STEP (13.12., the gate cell). At a full
     * plane the three sources -- the free pool, the parked reserve and a staged pass's live rows --
     * can all be empty at the instant this build asks, and the state clears by itself a step later:
     * the fill re-adopts the reserve the last commit parked (stage_open), and THIS step's commit
     * parks it again (maintain_reserve). The old code returned RAD_E_NOMEM for the whole build on
     * the first block with no row, and every later step failed the same way: 120,885
     * "block(s) this step writes have no row" lines on the gate cell's AgentX warm-up. So the call
     * waits -- OUTSIDE the tier's lock, so the commit's maintain_reserve and the fill's takes can
     * run -- for up to kBuildWaitMs, then fails by name exactly as before.
     *
     * A PIECE'S NAMED ROW IS NOT A WAIT (17.12., the review's finding 1). When the take found
     * candidates and EVERY ONE was a row a built-but-uncopied piece names, nothing can change while
     * this call runs: the caller (core/kvstream/nvmetier.cpp, nvmetier_reserve_rows) holds the
     * group lock across this whole call, and every path that can free a row or release a piece's set
     * -- the commit's maintain_reserve/complete_blocks, the fill's stage_return, a host proof's
     * release -- takes that lock first. Polling was therefore guaranteed to run to its deadline; the
     * old 60 s "hold cap" was that deadline, and it stalled every rank at the barrier (the very
     * timeout the gate reported). Fail BY NAME now: the caller's message names the blocks, the
     * denial is counted, and the next step's boundary (or the piece's own landing, before this call)
     * releases the set. */
    const int64_t kBuildWaitMs = build_wait_ms_ > 0 ? build_wait_ms_ : (int64_t)4000;
    const auto t_wait0 = std::chrono::steady_clock::now();
    bool announced = false;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = blocks[i];
        if (b < 0 || (int64_t)b >= blocks_) continue;
        int32_t r = -1;
        bool rowed = false;
        prot_blocked = false;   /* the take's own finding for THIS block: a previous block's is spent */
        for (;;) {
            const int32_t cur = row_map_[(size_t)b];
            if (cur >= 0) {
                /* already rowed: a tail keeps its row across steps. A re-reservation RE-ARMS it: the
                 * epoch is what tells a deferred free of the id's earlier incarnation apart from this
                 * one (see forget_block). A REUSED id's row is the PREVIOUS incarnation's and is
                 * OWNED by this step until the device store writes it: every taker (take_lowered,
                 * victim_row, stage_return, evict) tests only `pinned`, so the row is PINNED here --
                 * and its kind is reserved -- exactly as the new-row arm pins one below. */
                KVNvmeRow& x = row_[(size_t)cur];
                if (x.block != b) {
                    row_map_[(size_t)b] = -1;                    /* a stale word: never this id's */
                    rearm_stale.fetch_add(1, std::memory_order_relaxed);
                    note_ev("reserve(rearm:stale)", b, cur, (int64_t)x.block, (int64_t)epoch);
                    /* falls through to choose_row(): the word was not this id's */
                } else {
                    /* THE OVERLAP IS A DEFINED STATE, NOT A REFUSAL (17.12., the exclusion-list
                     * adjudication). This id is already rowed AND a built-but-uncopied piece names
                     * that row. The review's finding 12 read the shape as impossible ("a staged block
                     * is final and belongs to the pass's context; a written block is the step's new
                     * token") and made it a must-be-0 tripwire; the code says it is the ORDINARY one:
                     *   - the step's write set is the blocks its tokens land in (core/sched/batch.cpp,
                     *     the table range min(ctx_len, n_computed) .. ctx_len + n_tokens - 1), i.e. a
                     *     sequence's CURRENT (partial) block -- and a tail keeps its row across steps;
                     *   - the fill's staged runs are built from the same sequences' block TABLES
                     *     (core/kvstream/stage.cpp, kvstream_runs: every id of every sequence's table,
                     *     the last one included) and the walk skips only a block with NO row, so the
                     *     piece names that very row;
                     *   - the build runs BEFORE the fill of its own step (the scheduler's
                     *     builder_.build, then Ctx::run_step -> kvstream_enter; under NCA the next
                     *     step's build runs behind the step in flight), and a fill's set outlives its
                     *     step until the next boundary (or the next fill's sync) -- so a piece of the
                     *     PREVIOUS pass still names the row at this build.
                     * It is also exactly what the NEW-claim arm already does in every such step: it
                     * reserves the row and this step's own fill registers it -- no guard, by design.
                     * It is exact: the row holds the BLOCK'S OWN bytes before and after this step's
                     * store (the store writes precisely the positions this step's tokens occupy in
                     * that block, and a staged pass re-writes those same bytes into the stage at
                     * identity, store_stage_identity), the piece copies the rest of the block as the
                     * prefix it already held (the pass's mask covers the positions it rewrites), and
                     * the fill's copy is ordered before the layer's own store (stage.h's rule:
                     * kv_stage_wait sits immediately before the layer's store) -- so neither order of
                     * the two launches can produce a wrong staged byte. So the re-arm proceeds
                     * exactly as a new claim does (pin, kind, epoch) and the overlap is COUNTED --
                     * the report's `build/piece overlap(s)` and a blkdbg event -- never a refused
                     * step: a tripwire here fails the served shape, a prefill chunk that continues
                     * the very block its own piece stages. */
                    if (row_protected(cur)) {
                        const int64_t nth =
                            stage_prot_overlap.fetch_add(1, std::memory_order_relaxed) + 1;
                        note_ev("reserve(rearm:prot)", b, cur, (int64_t)epoch, 0);
                        if (nth == 1 || nth % 1024 == 0)
                            RAD_INFO("nvme kv tier: block %d re-arms row %d, which a built piece's "
                                     "descriptors read (%lld overlap(s)): the block this step writes is "
                                     "the one that piece stages, and the row is the step's again",
                                     b, cur, (long long)nth);
                    }
                    /* S4-DEFER3: a RE-ARMED row is a live step's claim exactly as a new one is, so
                     * it is PINNED: the deferred free's take-back keys on the pin, and evict() must
                     * refuse it. A row the policy (or a tail) already pins stays as it is; only the
                     * newly taken claim is counted. */
                    if (!x.pinned) {
                        x.pinned = 1;
                        x.kind   = (uint8_t)KVRowKind::Reserved;
                        x.lru    = ++clock_;
                        lru_refresh(cur);
                        rearm_pinned.fetch_add(1, std::memory_order_relaxed);
                    }
                    x.res_epoch = epoch;                          /* the deferred free still keys on this */
                    note_ev("reserve(rearm)", b, cur, (int64_t)epoch, 0);
                    rowed = true;
                    break;
                }
            }
            r = choose_row(b);
            if (r < 0) {
                r = take_parked_row();
                if (r >= 0) {
                    ++build_from_parked;
                } else {
                    /* The pool was re-adopted into the live plane by the staged fill (stage_open) --
                     * the AgentX stop's exact state: free 0, parked 0. Take the coldest live row. */
                    r = take_lowered();
                    if (r >= 0) ++build_from_live;
                }
            }
            if (r >= 0) break;
            /* THE PIECE'S ROWS ARE A NAMED FAILURE, NOT A WAIT (above): every candidate the take met
             * was named by a built-but-uncopied piece, and no other thread can free a row while the
             * caller's group lock is held. */
            if (prot_blocked) {
                stage_hold_denied.fetch_add(1, std::memory_order_relaxed);
                return RAD_E_NOMEM;
            }
            const int64_t waited_ms = (int64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t_wait0).count();
            if (waited_ms >= kBuildWaitMs) return RAD_E_NOMEM;
            if (!announced) {
                announced = true;
                RAD_INFO("nvme kv tier: a build has no row (free %lld, parked %lld, %lld named by a "
                         "built piece, the live take empty): waiting up to %lld ms for the commit's reserve",
                         (long long)free_rows_.size(), (long long)parked_.size(),
                         (long long)prot_rows_.size(), (long long)kBuildWaitMs);
            }
            lk.unlock();
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            lk.lock();
            cand.clear();
            cand_i = 0;
            cand_built = false;
        }
        if (rowed) continue;
        KVNvmeRow& x = row_[(size_t)r];
        x.block  = b;
        x.pinned = 1;
        x.kind   = (uint8_t)KVRowKind::Reserved;
        x.res_epoch = epoch;
        note_ev("reserve(new)", b, r, (int64_t)epoch, 0);
        x.lru    = ++clock_;
        lru_refresh(r);
        /* The presence word is published now, before the step is released; the row's CONTENT is
         * written by the device store of that same step, whose work is ordered before the resolve
         * that reads the row (store_cache before the resolver in the pass). The fence keeps the
         * host store's own order with every later reader. */
        std::atomic_thread_fence(std::memory_order_release);
        row_map_[(size_t)b] = r;
        if (std::getenv("RADIANCE_KV_NVME_BLKDBG_RAW"))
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
        /* x.ok comes from the WRITE transfer, not a read: its own counter, so io_fail keeps meaning
         * "the driver refused a read" (the four read-side increments are fill_row, the pooled fetch,
         * the doorbell and the hot fill). */
        if (!x.ok) ++io_fail_write;
        /* The incarnation the store now holds for the id, whether it was applied (the extent we
         * wrote) or dropped (another claim owns the tag): every later read of the id validates
         * against it. 0 means the id has no resident extent. */
        if (x.tag < (uint64_t)blocks_) {
            ext_inc_[(size_t)x.tag] = store_.incarnation_of(x.tag);
            /* S4-DEFER3: the pending mark is NOT cleared here. It lives free → apply (complete_blocks'
             * rowless branch), and a completion for the tag is the OLD incarnation's own: clearing it
             * on a drain would re-open the adoption hole for a whole commit. */
        }
    }
    return n;
}

int32_t KVNvmeTier::choose_row(int32_t /*block*/) {
    /* A FREE row only. The tier never reuses a row on its own: the engine issues a step ahead, so a
     * launch still in flight on the card may be reading any row this side still maps, and re-scattering
     * one under it would serve another block's bytes (the hazard bks.h's slot rule names for slots).
     * The statement that nothing reads a block any more is the caller's: evict() for one row, and a
     * quiesce point (hot_step, this file's "the hot-cache policy") for the policy's LRU -- which is
     * why the policy's victims go through lower_row() and come back one step later, never here.
     *
     * THE EXCLUSION LIST'S LAST REFUSAL (17.12.): a row a built-but-uncopied piece names must never be
     * re-scattered either, even if every release path is believed correct. One bit test a hand-out;
     * `stage_prot_refused` must stay 0 (a named row in a free pool is the bug this catches). */
    size_t tries = free_rows_.size();   /* the pool as it is now: a named row goes back, never a spin */
    while (tries-- > 0 && !free_rows_.empty()) {
        const int32_t r = free_rows_.back();   /* lowest first */
        free_rows_.pop_back();
        if (row_protected(r)) {
            stage_prot_refused.fetch_add(1, std::memory_order_relaxed);
            free_rows_.insert(free_rows_.begin(), r);   /* kept for after the piece's landing */
            continue;
        }
        return r;
    }
    return -1;
}

int32_t KVNvmeTier::take_parked_row() {
    /* A row the last commit's maintain_reserve() parked -- in parked_, or in commit_parked_ when the
     * park was made INSIDE complete_blocks (AUDIT #8) -- for the BUILD's device-written blocks only
     * (reserve_rows; header "THE BUILD'S SHARE"). The entry is REMOVED from the list it came from, so
     * release_parked() cannot free the row twice and stage_open() cannot re-adopt it; a stale entry
     * (the row was re-handed by another path, or no longer free) is dropped and the next one tried.
     * THE GUARD: a parked row's block was lowered with its extent in the store and its presence word
     * published -1; the only write this take leads to is the step's own DEVICE store, a launch
     * ordered on the rank's queue behind every launch that could have read that word, so no reader
     * can still be reading the row when its content changes. No HOST fill ever writes a row that is
     * not in free_rows_ (fill_row is reached through choose_row only), so a host copy cannot race
     * the reader either. Caller holds mu_. */
    /* The commit's OWN parks are the build's too (AUDIT #8): a row the last complete_blocks lowered
     * for its reserve is exactly the row a full plane leaves the build, and without it the 13.12.
     * "N block(s) this step writes have no row" wall returns. Safe for the same reason the parked
     * pool is: the take's only write is the step's own DEVICE store, ordered behind every launch
     * that could have read the row's previous presence word. The entry is REMOVED, so the next
     * complete_blocks cannot free the same row twice. */
    for (auto* list : { &parked_, &commit_parked_ }) {
        /* A parked row a built-but-uncopied piece names STAYS parked (17.12.): the take's only write
         * is the step's own device store, and that would rewrite the bytes the piece's descriptors
         * read. Such an entry exists only from an id freed while its row was named (forget_row); the
         * release honours it too, so this is the pair's second half, not a new rule. */
        std::vector<std::pair<int32_t, int32_t>> kept;
        while (!list->empty()) {
            const std::pair<int32_t, int32_t> pr = list->back();  /* LIFO: any entry is safe here */
            list->pop_back();
            const int32_t r = pr.second;
            if (r < 0 || (size_t)r >= row_.size()) continue;
            if (row_[(size_t)r].block >= 0) continue;                       /* re-handed already */
            if (pr.first >= 0 && (int64_t)pr.first < blocks_ &&
                row_map_[(size_t)pr.first] == r)
                continue;                                                   /* still published: not parked */
            if (row_protected(r)) {
                stage_park_kept.fetch_add(1, std::memory_order_relaxed);
                kept.push_back(pr);
                continue;
            }
            for (const auto& k : kept) list->push_back(k);
            return r;
        }
        for (const auto& k : kept) list->push_back(k);
    }
    return -1;
}

int32_t KVNvmeTier::take_bell_row(int32_t block) {
    /* THE MARGIN FIRST: a row set aside for the doorbell at a commit one step back (its content is
     * the old block's; fill_row writes the new block's bytes before publishing the map). Neither the
     * fill's re-adoption nor the build's takes can reach this pool, so a full plane cannot starve
     * it. A stale entry (re-handed by another path) is dropped. Then the free pool -- S3's original
     * source, what the commit's release_parked left -- and finally no row (the alarm: the kernel's
     * strict latch names the step). Caller holds mu_.
     *
     * THE TRANCHES ARE PROMOTED HERE WHEN NEEDED (cell 7's stop: the report showed "4080 kept for the
     * doorbell" and 1,108 refusals -- the whole tranche still sat in bell_next_, because the promotion
     * ran only in maintain_reserve_locked and the service thread runs between commits). The take is
     * one commit after the rows entered bell_next_ (THE GUARD's lag), exactly as the per-commit
     * promotion would be. */
    if (bell_ready_.empty() && !bell_next_.empty()) {
        for (int32_t r : bell_next_)
            if (r >= 0 && (size_t)r < row_.size() && row_[(size_t)r].block < 0) bell_ready_.push_back(r);
        bell_next_.clear();
    }
    std::vector<int32_t> kept;   /* a named row goes back to the margin, never lost to a refused take */
    while (!bell_ready_.empty()) {
        const int32_t r = bell_ready_.back();
        bell_ready_.pop_back();
        if (r < 0 || (size_t)r >= row_.size()) continue;
        if (row_[(size_t)r].block >= 0) continue;   /* re-handed already: not this pool's */
        if (row_protected(r)) { stage_prot_refused.fetch_add(1, std::memory_order_relaxed); kept.push_back(r); continue; }
        bell_margin.fetch_add(1);
        note_ev("reserve(take:bell)", block, r, (int64_t)reserve_takes_fetch.load(), 0);
        for (int32_t k : kept) bell_ready_.push_back(k);
        return r;
    }
    for (int32_t k : kept) bell_ready_.push_back(k);
    return choose_row(block);
}

int32_t KVNvmeTier::take_reserve_row(int32_t block) {
    /* S4-RSV (15.12.): THE FILL'S RESERVE FOR THE ORDINARY FETCH TOO, when the free pool is empty.
     * The fetch's ahead rows came only from the free pool, so at a full plane every one of them
     * deferred to the doorbell (the 565 248 -row heavy window: 393 878 `plane full` defers, the
     * doorbell then serving them a batch at a time and the step waiting on it). The FREE POOL IS
     * USED FIRST (it is S3's ordinary source and costs nothing); only when it is empty does the
     * fetch take from the fill's margin (fill_ready_, maintained at each commit and unreachable
     * by the build, the policy's re-adoption and the ring's takes) -- the same kind of row: FREE,
     * its content the old block's, rewritten by fill_row before it is published. The margin's own
     * consumer (the staged fill's stage_return_any) keeps what a commit floors it to. A stale
     * entry is dropped, exactly as take_bell_row's. Caller holds mu_. */
    const int32_t free_row = choose_row(block);
    if (free_row >= 0) return free_row;
    if (fill_ready_.empty() && !fill_next_.empty()) {
        /* The tranche is promoted on take, as the bell's is: the per-commit entry may not have run
         * between the take and this fetch. */
        for (int32_t r : fill_next_)
            if (r >= 0 && (size_t)r < row_.size() && row_[(size_t)r].block < 0) fill_ready_.push_back(r);
        fill_next_.clear();
    }
    std::vector<int32_t> kept;   /* a named row goes back to the margin (see take_bell_row) */
    while (!fill_ready_.empty()) {
        const int32_t r = fill_ready_.back();
        fill_ready_.pop_back();
        if (r < 0 || (size_t)r >= row_.size()) continue;
        if (row_[(size_t)r].block >= 0) continue;   /* re-handed by another path */
        if (row_protected(r)) { stage_prot_refused.fetch_add(1, std::memory_order_relaxed); kept.push_back(r); continue; }
        fill_margin.fetch_add(1);
        reserve_takes_fetch.fetch_add(1);
        note_ev("reserve(take:fetch)", block, r, (int64_t)reserve_takes_fetch.load(), 0);
        for (int32_t k : kept) fill_ready_.push_back(k);
        return r;
    }
    for (int32_t k : kept) fill_ready_.push_back(k);
    reserve_empty.fetch_add(1);
    return -1;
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
    lru_refresh(row);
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

int KVNvmeTier::store_block(int32_t block, bool force, uint64_t* id_gen, int32_t* ext_out) {
    /* Write-on-eviction, shared by evict(), the policy's lowering and complete_blocks: a row about to
     * be reused first makes sure its block's bytes are in the store. A block already there costs
     * nothing (the rows are clean copies) -- unless `force`: a completion cannot trust a resident
     * extent, because the id may have been reused and the extent may hold a previous incarnation's
     * bytes (the store knows a block id, not the allocator's incarnation). */
    /* THE ID'S GENERATION, captured BEFORE the gather (14.12., the settle check): a completion
     * publishes its payload only while this id is still the one it gathered for (forget_block bumps
     * it when the id's incarnation ends). */
    if (id_gen) *id_gen = (block >= 0 && (size_t)block < inc_gen_.size()) ? inc_gen_[(size_t)block] : 0;
    if (ext_out) *ext_out = -1;
    if (!force && store_.extent_of((uint64_t)block) >= 0) return RAD_OK;
    /* The host copy: the block's row when the tier holds one (S6, device-written), else the mirror.
     * With no host copy at all a write would publish zeros; in the rows mode that is a bug (the
     * engine reserved a row for every written block), so it fails by name. */
    if (!has_payload_source(block)) {
        if (force)
            RAD_ERR("nvme kv tier: completed block %d has no payload source (row %d, mirror %s, "
                    "placeholder %d): the completion cannot gather its bytes",
                    block, row_of(block), mirror_ ? "set" : "none", (int)mirror_ph_);
        /* S4-WALL3 (15.12.): the same history the strict refusal dumps, for the completion's version
         * of the failure -- the actor that took the row is what names the fix. */
        if (force) dump_block(block);
        return nomirror_ ? RAD_E_STATE : RAD_OK;
    }
    Wb w;
    w.block = block;
    { KvProfScope ps(KvProf::kWriteAlloc); w.buf.reset(aligned_new(store_.pitch())); }   /* S4-TRACE */
    if (!w.buf) return RAD_E_NOMEM;
    { KvProfScope ps(KvProf::kWriteMemset); std::memset(w.buf.get(), 0, (size_t)store_.pitch()); }
    {
        KvProfScope ps(KvProf::kWriteGather);
        if (!gather_block(block, w.buf.get())) {
            if (force)
                RAD_ERR("nvme kv tier: completed block %d's bytes could not be gathered (row %d, "
                        "mirror %s): the completion has no source", block, row_of(block),
                        mirror_ ? "set" : "none");
            return RAD_E_STATE;
        }
    }
    KvProfScope ps_claim(KvProf::kWriteClaim);   /* the claim and the writer's queue */
    uint64_t ev = KVNvmeStore::kNoneTag;
    const int32_t ext = store_.claim((uint64_t)block, &ev);
    if (ext < 0) {
        if (force)
            RAD_ERR("nvme kv tier: completed block %d claimed no extent (free extents %lld, writes "
                    "%lld, evicted %lld): the ring has no free or evictable extent",
                    block, (long long)store_.free_extents(), (long long)store_.writes.load(),
                    (long long)store_.evicted.load());
        return RAD_E_STATE;   /* every extent still writing: try again after drain() */
    }
    if (ext_out) *ext_out = ext;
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

/* S4-DEFER2's one spelling of "its free is pending": the bounds-guarded lock-free read the two
 * original sites did by hand. defer_pending_ has one entry a block from open, so the size test is
 * belt-and-braces (a tier that was never opened, or one already closed). */
bool KVNvmeTier::free_pending(int32_t block) const {
    return block >= 0 && (size_t)block < defer_pending_.size() && defer_pending_[(size_t)block] != 0;
}

/* S4-DEFER3: one predicate, two spellings -- free_pending() is the name the S4-DEFER2 gates landed
 * under; the take-back's gates and the host cases state the same fact under this one. Deliberately
 * a delegation, not a second body: the two must never be able to disagree. */
bool KVNvmeTier::defer_pending(int32_t block) const {
    return free_pending(block);
}

/* S4-PFX (14.12.2026): the leading run of `blocks` a prefix adoption may take under NOMIRROR.
 * A block is backed when it is FINAL and the store's index still names its extent for the
 * incarnation THIS tier published for the id -- the two facts fill_row checks a read against
 * (resident + `inc == ext_inc_`). The walk is the only thing done: no row, no clock, no byte.
 * The row cache, the doorbell and the staged fill serve the adopted blocks afterwards exactly as
 * they serve a selection; this call exists so the strict resolve is never the first to learn that
 * one of them cannot be served. A non-NOMIRROR tier answers n (the mirror holds every block), and
 * so does a tier that was never opened. */
int64_t KVNvmeTier::prefix_backed_run(const int32_t* blocks, int64_t n) {
    if (!open_ || !nomirror_ || n <= 0 || !blocks) return n;
    KvProfScope ps_prefix(KvProf::kPrefixWalk);   /* S4-TRACE: the prefix walk */
    std::lock_guard<std::mutex> lk(mu_);
    int64_t i = 0;
    for (; i < n; ++i) {
        const int32_t b = blocks[i];
        const uint64_t want = (b >= 0 && (int64_t)b < blocks_) ? ext_inc_[(size_t)b] : 0;
        if (b < 0 || (int64_t)b >= blocks_ || !final_[(size_t)b] || want == 0 ||
            free_pending(b) ||
            !store_.resident((uint64_t)b) || store_.incarnation_of((uint64_t)b) != want) {
            ++prefix_unbacked;
            break;
        }
    }
    prefix_checked.fetch_add(i);
    return i;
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
    lru_refresh(row);
    /* Parked at the next per-commit call, never in this one; a park made INSIDE complete_blocks (the
     * deferred free's apply) waits for the NEXT complete_blocks (AUDIT #8), because a hot_step in
     * between is not a commit boundary and must not free a row this commit retired. */
    (in_commit_ ? commit_retiring_ : retiring_).push_back(row);
}

void KVNvmeTier::release_lists(std::vector<int32_t>& ret,
                               std::vector<std::pair<int32_t, int32_t>>& pk) {
    /* A row a built-but-uncopied piece names is NOT freed (17.12.): the free pool is where a host fill
     * would re-scatter it, and the piece's descriptors read it. The entry STAYS in its list -- it is
     * not a pin, so the release after the piece's landing frees it with the rest. This is the only
     * way a named row reaches a park list (an id freed while its row was named: forget_row), and the
     * tier's own lowerings cannot (lower_row_impl's net). */
    size_t w = 0;
    for (size_t i = 0; i < ret.size(); ++i) {
        const int32_t r = ret[i];
        if (r < 0 || (size_t)r >= row_.size() || row_[(size_t)r].block >= 0) continue;
        if (row_protected(r)) {
            stage_park_kept.fetch_add(1, std::memory_order_relaxed);
            ret[w++] = r;
            continue;
        }
        free_rows_.push_back(r);
    }
    ret.resize(w);
    /* S3-P: the policy's parked rows (lower_row). Their block's bytes are in the store, so a plain
     * free is exact; a staged pass's fill re-adopts them first when it can (stage_open). */
    w = 0;
    for (size_t i = 0; i < pk.size(); ++i) {
        const std::pair<int32_t, int32_t>& pr = pk[i];
        const int32_t r = pr.second;
        if (r < 0 || (size_t)r >= row_.size() || row_[(size_t)r].block >= 0) continue;
        if (row_protected(r)) {
            stage_park_kept.fetch_add(1, std::memory_order_relaxed);
            pk[w++] = pr;
            continue;
        }
        free_rows_.push_back(r);
    }
    pk.resize(w);
}

void KVNvmeTier::release_parked() {
    /* THE PER-COMMIT RELEASE: every list, the commit's own parks included -- the next commit is the
     * first point where a launch that could still read their old presence words has completed. */
    release_lists(retiring_, parked_);
    release_lists(commit_retiring_, commit_parked_);
}

void KVNvmeTier::release_stepped() {
    /* hot_step's step 1: the parks made OUTSIDE a complete_blocks only. hot_step runs twice a step
     * on the served path (the step's issue and its commit), so it is no commit boundary and may not
     * free what the commit itself parked (AUDIT #8). */
    release_lists(retiring_, parked_);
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
    const int32_t row = row_map_[(size_t)block];
    if (std::getenv("RADIANCE_KV_NVME_BLKDBG_RAW"))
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
    /* S4-DEFER2 (15.12.): under NOMIRROR EVERY free is deferred one commit. A ROWED block keeps the
     * 07.12 form exactly (its row is what the resolve reads, and it is cleared one commit later). A
     * ROWLESS block -- the tier's row plane full, so a selection could not reserve a row (the AgentX
     * live set is larger than any plane the host fit allows) -- has NO row: the only copy a recorded
     * step can be served from is the store, and the store resolve requires final_ and the id's
     * ext_inc_. So for it the WHOLE incarnation end is deferred: this call changes nothing, and the
     * clear (final_/bad_/ext_inc_/inc_gen_/row/extent) lands at the next complete_blocks, after the
     * recorded step has resolved. The entry carries the incarnation and extent seen here, so an id
     * that moved on in between cancels the clear (see the apply). */
    if (nomirror_) {
        DeferEv d;
        d.block     = block;
        d.ext       = store_.extent_of((uint64_t)block);
        d.rowless   = row < 0 ? 1 : 0;
        d.res_epoch = row >= 0 ? (uint64_t)row_[(size_t)row].res_epoch : 0;
        d.inc       = d.ext >= 0 ? store_.incarnation_of((uint64_t)block) : 0;
        d.inc_gen   = inc_gen_[(size_t)block];
        if (row < 0) defer_pending_[(size_t)block] = 1;   /* not adoptable while the free is pending */
        defer_next_.push_back(d);
        frees_deferred.fetch_add(1, std::memory_order_relaxed);
        note_ev("forget->defer", block, row, (int64_t)d.res_epoch, d.ext);
        if (row >= 0) {
            /* The 07.12 form for a rowed block: the row is the presence word the resolve reads, so
             * the marks below may fall now; only the row and extent cleanup waits one commit. */
            final_[(size_t)block] = 0;
            bad_[(size_t)block]   = 0;
            ext_inc_[(size_t)block] = 0;
            hot_invalidate(block);
            /* THE ID'S INCARNATION ENDS HERE for a rowed block (14.12.): a completion still writing
             * for the old one must not publish; the row keeps serving the recorded step. */
            ++inc_gen_[(size_t)block];
        }
        return RAD_OK;
    }
    /* THE ID'S INCARNATION ENDS HERE (14.12.): a completion still writing for the old one carries
     * bytes this id no longer names -- its settle check reads this count and refuses to publish
     * (complete_blocks). Mirror mode (no deferral): the ending is this call. */
    final_[(size_t)block] = 0;
    bad_[(size_t)block]   = 0;
    ext_inc_[(size_t)block] = 0;
    hot_invalidate(block);
    ++inc_gen_[(size_t)block];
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
        if (corrupt_every_ > 0 && (++corrupt_n_ % corrupt_every_) == 0) corrupt_block_extent(b);
        const int32_t row = row_map_[(size_t)b];
        note_ev("note_complete", b, row, 0, 0);
        if (std::getenv("RADIANCE_KV_NVME_BLKDBG_RAW"))
            std::fprintf(stderr, "radiance: kv tier blkdbg: complete block %d (row %d, kind %d)\n", b, row,
                         row >= 0 ? (int)row_[(size_t)row].kind : -1);
        if (row >= 0 && row_[(size_t)row].pinned) {
            row_[(size_t)row].pinned = 0;
            row_[(size_t)row].kind   = (uint8_t)KVRowKind::Selected;
            row_[(size_t)row].lru    = ++clock_;
            lru_refresh(row);
        }
    }
    return RAD_OK;
}

int KVNvmeTier::complete_blocks(const int32_t* blocks, int64_t n, int64_t* queued, int64_t* failed) {
    if (queued) *queued = 0;
    if (failed) *failed = 0;
    if (!open_) return RAD_OK;
    /* AUDIT #8 (16.12.): the parks THIS call makes are its own -- the deferred-free apply's forget_row
     * and the reserve's maintenance -- and only the NEXT complete_blocks may free them: hot_step()
     * runs twice a step on the served path (the step's issue and its commit) and is no commit
     * boundary, so it must not hand a row this commit retired to a fill of the same step. The scope
     * spans the whole call, so the early return's maintain_reserve and the write half's are
     * classified too; the flag is set and cleared under mu_, which every parker holds, so no park
     * reads it torn. */
    struct CommitParkScope {
        KVNvmeTier* t;
        bool        prev;
        explicit CommitParkScope(KVNvmeTier* x) : t(x), prev(false) {
            std::lock_guard<std::mutex> lk(t->mu_);
            prev = t->in_commit_;
            t->in_commit_ = true;
        }
        ~CommitParkScope() {
            std::lock_guard<std::mutex> lk(t->mu_);
            /* The rows a same-commit release would have freed, counted once per commit: exactly
             * `release held to the next commit` in the report. */
            const int64_t held = (int64_t)(t->commit_retiring_.size() + t->commit_parked_.size());
            if (held > 0) t->park_held.fetch_add(held, std::memory_order_relaxed);
            t->in_commit_ = prev;
        }
    };
    CommitParkScope commit_scope(this);
    CallClock cc(complete_ns, complete_calls);   /* S4-TRACE: the completion's host time */
    KvProfScope ps_complete(KvProf::kComplete);
    /* The per-commit entry runs in every mode: the rows parked at the previous call are re-handed
     * now (a launch that could still read their old presence words has completed -- THE GUARD), and
     * the step's completed blocks are marked final, which is what lets a row hold them. An id that
     * completed for the first time in this incarnation loses any extent an earlier incarnation left
     * resident (the store's completions are applied first, so a just-landed write is seen): the
     * mirror holds the current bytes, and a stale extent must not be read as them. */
    { KvProfScope ps_drain(KvProf::kCompleteDrain); drain(); }   /* S4-TRACE: the entry's drain */
    {
        std::lock_guard<std::mutex> lk(mu_);
        KvProfScope ps_mark(KvProf::kCompleteMark);   /* S4-TRACE: the mark/park/defer half */
        /* S3-P: the commit ENDS a staged pass's fill window: from here the reserve is kept again
         * (maintain_reserve() below) and a parked row is an ordinary one. The pass's own statement
         * survives the close for the BUILD of the step ahead (last_staged_): its stage lists were
         * host-built and have landed, so a live row it read may be lowered by reserve_rows. */
        last_staged_ = stage_pass_.load();
        stage_pass_ = false;
        release_parked();
        /* S4-DEFER4 (17.12.): A ROWLESS FREE'S END IS LANDED WHOLE -- at its own apply below and at
         * a republishing completion (see the swap) -- never merely cancelled: cancelling it would
         * leave final_=1, the old bad_ and inc_gen_ standing and the old extent resident with no
         * owner. One body, so the two sites can never disagree about what "the end" is. The lock is
         * held; the caller decrements frees_deferred_ (an apply is a decrement, exactly as the
         * loop's). */
        auto land_rowless_end = [&](int32_t b, const DeferEv& d) {
            const int32_t r = row_map_[(size_t)b];
            /* S4-DEFER3: a row for the id at this point is NOT by itself the next life's -- the
             * doorbell may have filled it with the OLD extent inside the window. Only a PINNED
             * row is a live step's claim (reserve_rows' new claim or re-arm); every unpinned one
             * is taken back here, before the clear below leaves it a row of nothing. */
            if (r >= 0 && (size_t)r < row_.size() && !row_[(size_t)r].pinned) {
                forget_row(r);
                defer_stale_row_taken.fetch_add(1, std::memory_order_relaxed);
            }
            note_ev("defer(apply:rowless)", b, r, (int64_t)d.res_epoch, d.ext);
            defer_pending_[(size_t)b] = 0;
            final_[(size_t)b]    = 0;
            bad_[(size_t)b]      = 0;
            ext_inc_[(size_t)b]  = 0;
            hot_invalidate(b);
            ++inc_gen_[(size_t)b];
            /* The free's OWN extent goes back; one the store re-claimed since (the incarnation
             * differs) is another life's copy and stays (it is unservable, never wrong bytes). */
            if (d.ext >= 0 && store_.extent_of((uint64_t)b) == d.ext && store_.incarnation_of((uint64_t)b) == d.inc)
                store_.release(d.ext, (uint64_t)b);
            ++forgotten;
        };
        /* The deferred frees of the commits before this one: the step recorded then has run, so a
         * row it held is no longer read. Skipped when the id was re-reserved since (a newer epoch):
         * that row is the next incarnation's. The frees recorded before THIS entry wait for the
         * next (the swap below), so a row an ahead-issued step is about to read is never cleared
         * under it. */
        for (const auto& d : defer_apply_) {
            const int32_t b = d.block;
            if (b < 0 || (int64_t)b >= blocks_) { frees_deferred.fetch_sub(1, std::memory_order_relaxed); continue; }
            const int32_t r = row_map_[(size_t)b];
            /* S4-DEFER3: the cancel is the ROWED entry's form only. A rowless entry cleared nothing
             * at the free, so cancelling it here would leave final_=1 standing and the next life's
             * completion would be skipped (a row leak plus a stale servable extent). */
            if (!d.rowless && r >= 0 && row_[(size_t)r].res_epoch > d.res_epoch) {
                frees_deferred.fetch_sub(1, std::memory_order_relaxed);
                defer_pending_[(size_t)b] = 0;   /* the deferral is over: a NEW publication owns the id */
                note_ev("defer(cancel:re-reserved)", b, r, (int64_t)row_[(size_t)r].res_epoch, (int64_t)d.res_epoch);
                continue;
            }
            /* S4-WALL3 (15.12.): THE COMPLETING BLOCK'S ROW IS NOT THE FREE'S TO TAKE. A rowed
             * block whose row is still PINNED is one a live step owns -- the build re-arms every
             * block a step writes (kind Reserved) and the completion gathers its extent from that
             * row; the tail seam (write_partials) gathers a partial block's bytes from it too.
             * Clearing it here would leave a completing block with no payload source under
             * NOMIRROR (the 282,624-row heavy window's "completed block 2058 has no payload source
             * (row -1)"). So the free waits: the same entry is recorded again with the row's own
             * epoch, and the ordinary apply lands the commit after the step that owns the row has
             * unpinned it (the block completes: complete_blocks unpins; or the build stops naming
             * it: the epoch cancel above). The pending count stays counted (re-defer is not an
             * apply), so the close-time flush still names every one. */
            if (!d.rowless && r >= 0 && row_[(size_t)r].pinned) {
                DeferEv nd = d;
                nd.res_epoch = row_[(size_t)r].res_epoch;
                defer_next_.push_back(nd);
                note_ev("defer(re-defer:row pinned)", b, r, (int64_t)nd.res_epoch, d.ext);
                continue;
            }
            frees_deferred.fetch_sub(1, std::memory_order_relaxed);
            /* S4-DEFER2: a ROWLESS free changed nothing at the free, so apply the whole incarnation
             * end here -- unless the id moved on (a newer forget bumped inc_gen_): then that newer
             * life owns the id. */
            if (d.rowless) {
                if (inc_gen_[(size_t)b] != d.inc_gen)
                    { defer_pending_[(size_t)b] = 0;
                      note_ev("defer(cancel:moved-on)", b, r, (int64_t)d.inc_gen, d.ext); continue; }
                land_rowless_end(b, d);
                continue;
            }
            note_ev("defer(apply)", b, r, (int64_t)d.res_epoch, 0);
            final_[(size_t)b] = 0;
            bad_[(size_t)b]   = 0;
            ext_inc_[(size_t)b] = 0;
            if (r >= 0) forget_row(r);
            hot_invalidate(b);
            const int32_t ext = store_.extent_of((uint64_t)b);
            if (ext >= 0) store_.release(ext, (uint64_t)b);
            ++forgotten;
        }
        defer_apply_.clear();
        defer_apply_.swap(defer_next_);   /* recorded this commit: applied at the next one */
        defer_next_.clear();
        /* S4-DEFER4 (17.12.): THE COMPLETION THAT REPUBLISHES THE ID LANDS ITS PENDING FREE. The swap
         * above leaves the frees recorded since the last commit waiting for the next one, so a step
         * recorded before the free can still be served the OLD extent. A commit whose OWN block list
         * names a pending id breaks that premise from the other side: the step whose launches could
         * read the old bytes has ended (the completion follows the step's wait -- engine.cpp's
         * complete_order_wait), and this commit's store_block re-claims the tag and writes NEW bytes
         * over the old extent. If the old life's final_/ext_inc_/bad_ stood past this line, a step
         * still trusting them would be served the NEW bytes for the OLD block, and the mark below
         * would skip this completion (final_ is still the old life's 1) and leave the later apply to
         * clear the very block this commit had just completed. So the free's end lands NOW, exactly
         * as its own apply would land it (land_rowless_end), and the completion below is the NEW
         * life's: the mark sees final_=0, the gather finds no row (a doorbell row of the old extent
         * was just taken back), and the store publishes this step's bytes -- never the old extent's.
         * Counted twice, by design: forgotten (this is an apply, not a cancel) and defer_republished
         * (the report says how many ends the completion path landed); the pending count falls here
         * exactly as it does at the loop's apply, so a landed free never stays in `free(s) deferred`.
         * An entry a free records into
         * defer_next_ from another thread inside this call is NOT landed here: its own apply is one
         * commit later, as every other entry's is. */
        if (blocks)
            for (int64_t i = 0; i < n; ++i) {
                const int32_t b = blocks[i];
                if (b < 0 || (int64_t)b >= blocks_ || !defer_pending_[(size_t)b]) continue;
                for (auto it = defer_apply_.begin(); it != defer_apply_.end();) {
                    if (it->block != b || !it->rowless) { ++it; continue; }
                    if (inc_gen_[(size_t)b] != it->inc_gen) {
                        /* The id moved on: a newer free bumped inc_gen_ after this entry's own free,
                         * so this entry is the older life's and lands nothing (the apply's
                         * cancel:moved-on). THE MARK IS THIS ENTRY'S, AND IT DIES WITH THE ENTRY:
                         * only a ROWLESS free sets defer_pending_, and the free that bumped inc_gen_
                         * is a ROWED one -- it bumps and neither sets nor clears the mark (see
                         * forget_block). Leaving it standing here would name a pending free no entry
                         * any more owns: the id would never be adoptable again, since no later apply
                         * clears it for a rowed free. So clear it exactly as the apply's cancel does. */
                        frees_deferred.fetch_sub(1, std::memory_order_relaxed);
                        defer_pending_[(size_t)b] = 0;
                        note_ev("defer(cancel:moved-on)", b, row_map_[(size_t)b],
                                (int64_t)it->inc_gen, it->ext);
                        it = defer_apply_.erase(it);
                        continue;
                    }
                    frees_deferred.fetch_sub(1, std::memory_order_relaxed);   /* an apply, not a cancel */
                    defer_republished.fetch_add(1, std::memory_order_relaxed);
                    land_rowless_end(b, *it);
                    it = defer_apply_.erase(it);
                }
            }
        if (blocks)
            for (int64_t i = 0; i < n; ++i) {
                const int32_t b = blocks[i];
                if (b < 0 || (int64_t)b >= blocks_ || final_[(size_t)b]) continue;
                const int32_t ext = store_.extent_of((uint64_t)b);
                if (ext >= 0) store_.release(ext, (uint64_t)b);
                final_[(size_t)b] = 1;
                note_ev("complete", b, row_map_[(size_t)b], 0, 0);
                /* DEBUG CORRUPT: the store-owner completion path (complete_blocks, not
                 * note_complete): the flip waits until this call's write has landed. */
                if (corrupt_every_ > 0 && (++corrupt_n_ % corrupt_every_) == 0) corrupt_todo_.push_back(b);
                /* A row the device wrote while the block was its sequence's tail now holds the
                 * block's FINAL bytes, which are immutable: it stops being a pinned tail and joins
                 * the ordinary rows, so the policy may reclaim it (only after write-on-eviction has
                 * put the bytes in the store). Its mapping is kept -- the bytes are right. */
                const int32_t row = row_map_[(size_t)b];
                if (row >= 0 && row_[(size_t)row].pinned) {
                    row_[(size_t)row].pinned = 0;
                    row_[(size_t)row].kind   = (uint8_t)KVRowKind::Selected;
                    row_[(size_t)row].lru    = ++clock_;
                    lru_refresh(row);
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
    {
        KvProfScope ps_sort(KvProf::kCompleteSort);   /* S4-TRACE: the dedupe */
        std::sort(todo.begin(), todo.end());
        todo.erase(std::unique(todo.begin(), todo.end()), todo.end());
    }
    complete_blocks_n.fetch_add((int64_t)todo.size());   /* S4-TRACE: the WAC rate's numerator */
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
        KvProfScope ps_pin(KvProf::kCompletePin);   /* S4-TRACE: this commit's row pins */
        for (int32_t b : todo) {
            if (b < 0 || (int64_t)b >= blocks_) continue;
            const int32_t r = row_map_[(size_t)b];
            if (r >= 0 && !row_[(size_t)r].pinned) {
                pinned_now.emplace_back(r, row_[(size_t)r].pinned);
                row_[(size_t)r].pinned = 1;
                lru_refresh(r);
            }
        }
    }
    struct Unpin {
        KVNvmeTier* t;
        std::vector<std::pair<int32_t, uint8_t>>* v;
        ~Unpin() {
            if (v->empty()) return;
            std::lock_guard<std::mutex> lk(t->mu_);
            for (auto& pr : *v) {
                KVNvmeRow& x = t->row_[(size_t)pr.first];
                x.pinned = pr.second;
                /* S4-LRUO4B: a block just completed is the freshest; without the stamp lru_insert()
                 * walked the list to place it (the completion's own O(list) cost). */
                if (!x.pinned) x.lru = ++t->clock_;
                t->lru_refresh(pr.first);
            }
        }
    } unpin_guard{this, &pinned_now};

    for (int64_t base = 0; base < (int64_t)todo.size(); base += kTranche) {
        const int64_t hi = std::min<int64_t>((int64_t)todo.size(), base + kTranche);
        std::vector<int32_t>  batch;
        std::vector<uint64_t> gens;      /* the id's generation at each block's GATHER (the settle check) */
        std::vector<int32_t>  exts;      /* the extent its claim took (taken back if the check refuses) */
        batch.reserve((size_t)(hi - base));
        {
            std::lock_guard<std::mutex> lk(mu_);
            KvProfScope ps_write(KvProf::kCompleteWrite);   /* S4-TRACE: the tranche's writes */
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
                if (row_of(b) < 0 && (mirror_ph_ || !mirror_ || layer_stride_ <= 0)) {
                    /* (b) THE ALARM (S4-TRACE/S4-FIX: the condition now names every no-source tier,
                     * not only the carve-skip placeholder): a completed block whose row is gone has
                     * no source -- fail by name here, never leave it FINAL with no extent. */
                    RAD_ERR("nvme kv tier: completed block %d has no row to write its extent from "
                            "(NOMIRROR, mirror %s, placeholder %d): the completion cannot publish it, "
                            "so the step fails by name", b, mirror_ ? "set" : "none", (int)mirror_ph_);
                    return RAD_E_STATE;
                }
                uint64_t gen = 0;
                int32_t ext = -1;
                const int rc = store_block(b, /*force=*/true, &gen, &ext);
                if (rc != RAD_OK) return rc;   /* every extent still writing: the step is refused */
                batch.push_back(b);
                gens.push_back(gen);
                exts.push_back(ext);
            }
        }
        if (batch.empty()) continue;
        /* THE UNIT TEST'S WINDOW (kvnvmes3_test, the settle check's case): no lock is held here, so a
         * case can end an id's incarnation between the gather and the publication -- exactly the
         * interleaving the check below exists for. Null on every real start (no branch to take). */
        if (test_seam_fn_impl()) test_seam_fn_impl()(test_seam_arg_impl(), batch.data(), (int64_t)batch.size());
        /* THE PUBLICATION ORDER. The tranche's bytes are queued; flush() waits until the store's
         * one writer thread has issued every one of them, and drain() applies the completions to
         * the store's index -- the same presence word (state resident, CRC) a read validates under
         * the store's lock, with the release fence S2 publishes a row under. Only when that has
         * happened does this call move on, so a caller's next line may publish a selection that
         * names the block: the presence fence precedes the name. */
        { KvProfScope ps_flush(KvProf::kCompleteFlush); store_.flush(); }   /* S4-TRACE: the writer's wait */
        { KvProfScope ps_drain(KvProf::kCompleteDrain); drain(); }
        {
            std::lock_guard<std::mutex> lk(mu_);
            KvProfScope ps_settle(KvProf::kCompleteSettle);   /* S4-TRACE: the settle + resident check */
            for (size_t k = 0; k < batch.size(); ++k) {
                const int32_t b = batch[k];
                /* THE SETTLE CHECK (14.12., the VERIFY audit). The payload was gathered for ONE
                 * incarnation of the id; if that incarnation ENDED while the write was in flight
                 * (forget_block, which bumps inc_gen_), these bytes are not the id's any more and
                 * must never be served -- the extent is taken back and the id is not armed in
                 * ext_inc_, so a read of it is refused (never wrong bytes). Not corruption: the
                 * block is not condemned and the step does not fail; the id's next incarnation
                 * writes its own bytes. */
                if ((size_t)b < inc_gen_.size() && inc_gen_[(size_t)b] != gens[k]) {
                    ++settle_refused;
                    const int32_t ext = store_.extent_of((uint64_t)b);
                    if (ext >= 0 && ext == exts[k]) {          /* ours only, never a newer write's */
                        store_.release(ext, (uint64_t)b);
                        ext_inc_[(size_t)b] = 0;
                    }
                    continue;
                }
                if (store_.resident((uint64_t)b)) ++ok_n;
                else ++bad_n;
            }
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
    /* DEBUG CORRUPT: the write half has landed (flush/drain above), so the scramble is final. */
    if (!corrupt_todo_.empty()) {
        std::vector<int32_t> t; t.swap(corrupt_todo_);
        for (int32_t b : t) corrupt_block_extent(b);
    }
    /* S3: keep the free-row reserve for the next step's build and its doorbell misses. */
    (void)maintain_reserve();
    return RAD_OK;
}

int KVNvmeTier::write_partials(const int32_t* blocks, int64_t n, int64_t* written) {
    if (written) *written = 0;
    /* Only when the store is kept complete: with write-on-eviction only, the mirror is the
     * authority, the tail is never fetched from the store and nothing needs it there. */
    if (!open_ || !wac_ || n <= 0 || !blocks) return RAD_OK;
    KvProfScope ps_partials(KvProf::kPartials);
    std::vector<int32_t> todo(blocks, blocks + n);
    std::sort(todo.begin(), todo.end());
    todo.erase(std::unique(todo.begin(), todo.end()), todo.end());
    int64_t ok_n = 0, bad_n = 0;
    std::vector<uint64_t> gens(todo.size(), 0);   /* the id's generation at the gather (the settle check) */
    std::vector<int32_t>  exts(todo.size(), -1);  /* the extent its claim took */
    std::vector<uint8_t>  tried(todo.size(), 0);
    {
        std::lock_guard<std::mutex> lk(mu_);
        /* The source is the tail's ROW when the tier holds one (S6: the device wrote this step's
         * tokens into it), else the mirror. Force: the bytes changed since the id's last write. */
        for (size_t i = 0; i < todo.size(); ++i) {
            const int32_t b = todo[i];
            if (b < 0 || (int64_t)b >= blocks_ || bad_[(size_t)b]) continue;
            /* S4-WALL3 (15.12.): A TAIL THE STEP DID NOT WRITE NEEDS NO ROW. A block a step's
             * tokens land in is reserved AND written by that step's device pass, so a rowless tail
             * is one no pass wrote since the store last took its bytes -- and the store's own
             * extent then IS the block's current bytes, provided it is resident and this tier
             * published it for the id's CURRENT incarnation (ext_inc_ is cleared by every free and
             * set at each drain, so the equality rules out a previous incarnation's extent). The
             * force rewrite would demand a row for a payload that already sits in the store; it is
             * skipped instead, and the step is served the same bytes either way (rule A's
             * unchanged). A rowless tail WITHOUT such an extent still fails by name below (the
             * store_block alarm carries the HISTORY dump). */
            if (row_of(b) < 0 && (size_t)b < ext_inc_.size() && ext_inc_[(size_t)b] != 0 &&
                store_.resident((uint64_t)b) &&
                store_.incarnation_of((uint64_t)b) == ext_inc_[(size_t)b]) {
                note_ev("partial(store current)", b, -1, (int64_t)ext_inc_[(size_t)b], 0);
                continue;
            }
            uint64_t gen = 0;
            int32_t ext = -1;
            const int rc = store_block(b, /*force=*/true, &gen, &ext);
            if (rc != RAD_OK) return rc;
            gens[i] = gen;
            exts[i] = ext;
            tried[i] = 1;
        }
    }
    if (test_seam_fn_impl()) test_seam_fn_impl()(test_seam_arg_impl(), todo.data(), (int64_t)todo.size());
    /* Published before the fetch driver runs in the same commit, so the tail's extent is the
     * current one when the fetch asks. */
    store_.flush();
    drain();
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < todo.size(); ++i) {
            const int32_t b = todo[i];
            if (b < 0 || (int64_t)b >= blocks_) continue;
            /* THE SETTLE CHECK (the same rule as complete_blocks): a tail whose id's incarnation
             * ended under the write publishes nothing -- the id belongs to another block now. */
            if (tried[i] && (size_t)b < inc_gen_.size() && inc_gen_[(size_t)b] != gens[i]) {
                ++settle_refused;
                const int32_t ext = store_.extent_of((uint64_t)b);
                if (ext >= 0 && ext == exts[i]) {
                    store_.release(ext, (uint64_t)b);
                    ext_inc_[(size_t)b] = 0;
                }
                continue;
            }
            if (store_.resident((uint64_t)b)) ++ok_n;
            else ++bad_n;
        }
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
    /* The refusal class is written by every read of the block (cleared here, set in a refusal arm),
     * so a missed clear is structurally impossible and the mark always names the last read. */
    refuse_mark_[(size_t)block] = 0;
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
                lru_refresh(row);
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
                refuse_mark_[(size_t)block] = kMarkIo;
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
    if (mirror_ph_ || !mirror_ || layer_stride_ <= 0) {   /* B3: the placeholder is no source */
        /* The stale refusal a NOMIRROR step actually sees: name the class, so the engine's message
         * can say why (a probe is the same read of the same block, so it sets the same mark). */
        if (stale_ext) refuse_mark_[(size_t)block] = kMarkStale;
        return RAD_E_STATE;
    }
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
    lru_refresh(row);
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
    /* S4-DEFER3: a pending id's published row (the doorbell's fill of the OLD incarnation) is not a
     * HOST hit: refuse BEFORE the hit arm, so no host copy is ever made from bytes the id no longer
     * names. The answer is the one ensure() already gives a non-final block: no row, no error. */
    if (defer_pending(block)) {
        ++defer_skipped;
        ++not_final;
        note_ev("ensure(not_final:defer)", block, -1, 0, 0);
        return RAD_OK;
    }
    if (row_map_[(size_t)block] >= 0) {
        KVNvmeRow& r = row_[(size_t)row_map_[(size_t)block]];
        r.lru = ++clock_;
        lru_refresh(row_map_[(size_t)block]);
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
    /* S4-DEFER2: a block whose free is pending (this commit's deferred incarnation end) is not
     * turned into a row for an ordinary fetch: its extent is kept ONLY so the recorded step's own
     * resolve can be served. The prefix walk treats it the same way (unbacked). */
    if (!is_final(block) || free_pending(block)) {
        /* Not a miss of the store's contract: the block's bytes are still changing (a sequence's
         * tail). It gets no row and the resolve reads the mirror for it -- exact, because that is
         * the one place the current bytes are (the design's pinned tail row is the replacement).
         * `not_final` is the truth for this case; `absent` means a FINAL block the store does not
         * hold, which is the failure NOMIRROR must report. */
        if (free_pending(block)) ++defer_skipped;   /* the DEFER2 window: the pooled arm charges the same */
        ++not_final;
        note_ev("ensure(not_final)", block, -1, 0, 0);
        return RAD_OK;
    }
    const int32_t row = take_reserve_row(block);
    if (row < 0) { ++rows_full; ++fills_failed; return RAD_E_NOMEM; }
    const int rc = fill_row(row, block, fetched);
    note_ev(rc == RAD_OK ? "ensure(fill:store)" : "ensure(fill refused)", block, row, (int64_t)rc, 0);
    if (rc != RAD_OK) {
        free_rows_.push_back(row);   /* nothing was written into it: it is free again */
        ++fills_failed;
    }
    return rc;
}

/* S4-FETCH (15.12.2026): see the header. A selection names each block about `layers` times (one a
 * layer's own slot); a row is per block, so walking it once leaves every row, its order and every
 * served byte the same and cuts the walk the layers-fold. The set is one bit an id over the id
 * space (175 KiB at 1.4M): one memset, then a test-and-set an id -- cheaper than the hash and the
 * heap touches the walk it replaces. Nothing here reads or writes a row. */
int64_t KVNvmeTier::distinct_ids(const int32_t* ids, int64_t n, std::vector<int32_t>* out) {
    if (!out) return 0;
    out->clear();
    if (!open_ || n <= 0 || !ids || blocks_ <= 0) return 0;
    const int64_t words = (blocks_ + 63) / 64;
    if ((int64_t)id_bits_.size() != words) id_bits_.assign((size_t)words, 0);
    else std::memset(id_bits_.data(), 0, (size_t)words * sizeof(uint64_t));
    out->reserve((size_t)(n < blocks_ ? n : blocks_));
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = ids[i];
        if (b < 0 || (int64_t)b >= blocks_) continue;   /* a free slot names no block */
        uint64_t& w = id_bits_[(size_t)(b >> 6)];
        const uint64_t bit = 1ULL << (b & 63);
        if (w & bit) continue;                          /* a repeat of a block already named */
        w |= bit;
        out->push_back(b);
    }
    return (int64_t)out->size();
}

int KVNvmeTier::ensure_ids(const int32_t* ids, int64_t n, int64_t* fetched, int64_t* missing,
                           std::vector<int32_t>* filled) {
    if (fetched) *fetched = 0;
    if (missing) *missing = 0;
    if (!open_) return RAD_OK;
    CallClock cc(fetch_ns, fetch_calls);
    if (n > 0) fetch_ids.fetch_add(n, std::memory_order_relaxed);
    /* S4-STAGEBATCH (16.12., a report only): the batch size the read path ran with. */
    if (n > 1) {
        fetch_batch_calls.fetch_add(1, std::memory_order_relaxed);
        fetch_batch_ids.fetch_add(n, std::memory_order_relaxed);
        int64_t mx = fetch_batch_max.load(std::memory_order_relaxed);
        while (n > mx && !fetch_batch_max.compare_exchange_weak(mx, n, std::memory_order_relaxed)) {}
    } else if (n == 1) {
        fetch_single_calls.fetch_add(1, std::memory_order_relaxed);
    }
    /* The read pool is a BATCH accelerator: one id is the sequential path's own synchronous read. */
    if (pool_ && pool_->enabled() && n > 1) return ensure_ids_pooled(ids, n, fetched, missing, filled);
    KvProfScope ps_plan(KvProf::kFetchPlan);   /* S4-TRACE: the sequential walk (reads included) */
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

/* S4-LRUO4 (15.12.): THE SELECTION TABLE'S INCREMENTAL WALK, second form. The engine hands the
 * group's whole slot->block table (slots x layers, ~117k raw ids, ~22.6k distinct blocks) to every
 * step; a decode step changes a few entries. ensure_ids_table diffs the table against the previous
 * call (tbl_prev_) and walks ONLY the changed ids. The rows the table names are kept warm by a
 * per-block refcount (held_ref_, one a table position naming the block) and a SECOND LRU list:
 * a row whose block is named by the table sits in the held list, which victim_row() takes from
 * only when the ordinary list is empty. No per-call restamp, no per-call rebuild: the call's work
 * is the table diff (one sequential scan) plus the delta walk.
 *
 * The table's blocks are the context the launches read; blocks that leave the table are stamped
 * fresh once at their last call (as the old full walk's last touch did) and join the ordinary
 * list. The eviction ORDER among held rows may differ from the old full walk's tie order; every
 * served byte is the same (rows and the store are unchanged). */
void KVNvmeTier::lru_hold_locked(int32_t block) {
    if (block < 0 || (int64_t)block >= blocks_) return;
    const int32_t r = row_map_[(size_t)block];
    if (r < 0) return;                        /* no row yet: whichever path fills it calls lru_refresh */
    KVNvmeRow& x = row_[(size_t)r];
    if (x.block != block || x.pinned) return; /* pinned: lru_refresh places it in the held list at unpin */
    if (lru_prev_[(size_t)r] != -2 && lru_held_[(size_t)r]) return;   /* already held */
    /* S4-LRUO4B: stamp it as the newest. With its old stamp lru_insert() walked the held list
     * (up to the ring's slots) to find its sorted place -- O(list) a changed block, measured 16.12.
     * as the fetch driver's tail (27 ms a table call in steady state, 300-515 ms on a prefill
     * step). The eviction order among held rows may change; the bytes do not. */
    x.lru = ++clock_;
    lru_refresh(r);                           /* moves it into the held list, at its head (O(1)) */
}

void KVNvmeTier::lru_unhold_locked(int32_t block) {
    if (block < 0 || (int64_t)block >= blocks_) return;
    const int32_t r = row_map_[(size_t)block];
    if (r < 0) return;
    KVNvmeRow& x = row_[(size_t)r];
    if (x.block != block) return;
    if (x.pinned) return;                     /* not in a list; unpin's lru_refresh uses the new state */
    x.lru = ++clock_;                         /* the old walk's last touch: fresh as it leaves the table */
    lru_refresh(r);                           /* moves it into the ordinary list */
}

int KVNvmeTier::ensure_ids_table(const int32_t* ids, int64_t n, int64_t* fetched, int64_t* missing,
                                 std::vector<int32_t>* filled) {
    if (fetched) *fetched = 0;
    if (missing) *missing = 0;
    if (!open_ || n <= 0 || !ids) return RAD_OK;
    table_calls.fetch_add(1, std::memory_order_relaxed);
    int64_t changed = 0;
    static thread_local std::vector<int32_t> delta;
    delta.clear();
    bool have_delta = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const bool full = ((int64_t)tbl_prev_.size() != n);
        if (full) {
            /* The table changed shape (the first call, a re-plan): drop every held block, move the
             * held rows to the ordinary list stamped fresh, then take the new table whole. */
            if ((size_t)blocks_ != held_ref_.size()) held_ref_.assign((size_t)blocks_, 0);
            else std::memset(held_ref_.data(), 0, held_ref_.size() * sizeof(uint32_t));
            for (size_t r = 0; r < row_.size(); ++r) {
                if (lru_prev_[r] == -2 || !lru_held_[r]) continue;
                row_[r].lru = ++clock_;
                lru_refresh((int32_t)r);
            }
            for (int64_t i = 0; i < n; ++i) {
                const int32_t b = ids[i];
                if (b < 0 || (int64_t)b >= blocks_) continue;
                if (held_ref_[(size_t)b]++ == 0) lru_hold_locked(b);
                delta.push_back(b);
                ++changed;
            }
            have_delta = true;
        } else {
            for (int64_t i = 0; i < n; ++i) {
                const int32_t nb = ids[i];
                const int32_t ob = tbl_prev_[(size_t)i];
                if (nb == ob) continue;
                ++changed;
                if (ob >= 0 && (int64_t)ob < blocks_) {
                    uint32_t& cr = held_ref_[(size_t)ob];
                    if (cr > 0 && --cr == 0) lru_unhold_locked(ob);
                }
                if (nb >= 0 && (int64_t)nb < blocks_) {
                    uint32_t& cr = held_ref_[(size_t)nb];
                    if (cr++ == 0) lru_hold_locked(nb);
                    delta.push_back(nb);
                }
            }
            have_delta = !delta.empty();
        }
        tbl_prev_.assign(ids, ids + n);
    }
    table_changed.fetch_add(changed, std::memory_order_relaxed);
    fetch_raw_ids.fetch_add(n, std::memory_order_relaxed);
    if (!have_delta) return RAD_OK;
    std::sort(delta.begin(), delta.end());
    delta.erase(std::unique(delta.begin(), delta.end()), delta.end());
    table_delta.fetch_add((int64_t)delta.size(), std::memory_order_relaxed);
    return ensure_ids(delta.data(), (int64_t)delta.size(), fetched, missing, filled);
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
    /* S4-DEFER2: a pending-free id is a skip of its own kind. The reason has to travel to the
     * publish pass, where this call's counters are taken in id order -- a counter charged in the
     * reserve walk would count an id the sequential loop never reaches after a hard error. */
    enum Act : uint8_t { ActHit = 0, ActMirror = 1, ActExt = 2, ActSkip = 3, ActDefer = 4, ActSkipPending = 5 };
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
    {
    KvProfScope ps_plan(KvProf::kFetchPlan);   /* S4-TRACE: the reserve walk */
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = ids[i];
        if (b < 0) continue;                     /* a free slot names no block */
        if (b >= (int32_t)blocks_) continue;     /* not this group's id: nothing it can hold */
        if (bad_[(size_t)b]) { ++fills_failed; rc = RAD_E_STATE; break; }

        /* S4-DEFER3: a pending id is planned a SKIP BEFORE the hit arm. A row published for it (the
         * doorbell's fill of the OLD incarnation) must never be served to a host fetch; the reason
         * travels to the publish pass, where this call's counters are taken in id order. */
        if (defer_pending(b)) { plan.push_back(Plan{ActSkipPending, b, -1, -1}); continue; }

        const int32_t have = row_map_[(size_t)b];
        if (have >= 0) { plan.push_back(Plan{ActHit, b, have, -1}); continue; }

        /* The selection may name one block twice; the sequential loop's second visit is a HIT of
         * the row which the first visit made (row_map is not published yet here, so this pass's own
         * set answers). A block whose first visit was a Skip is not in it: the second visit is a Skip
         * too, and counts `not_final` again, exactly as two ensure() calls would. */
        const auto dup = reserved.find(b);
        if (dup != reserved.end()) { plan.push_back(Plan{ActHit, b, dup->second, -1}); continue; }

        /* The pooled fetch is a read path of its own: the mark is cleared once the block is known to
         * need one read, which covers the reserve-phase absent arm and the placeholder arm below
         * (both refusals of THIS attempt) as well as the pooled publish pass. */
        refuse_mark_[(size_t)b] = 0;
        if (!is_final(b) || free_pending(b)) {
            /* A block still being written: NO row, NO copy, NO error -- the pass's own mask covers
             * its positions and the stage fill skips it, exactly as ensure() answers a sequential
             * caller. The pooled path used to fail this under NOMIRROR (`absent`, RAD_E_STATE) while
             * the sequential path returned RAD_OK, so the POOL arm's d1 failed on a tail/gap block
             * the no-pool cell serves (07.12. night, cell E). The strictness that matters is the
             * FINAL block with no source, which the tier's store arm already fails by name. */
            /* S4-DEFER2 -- ensure() answers the same (its gate): a pending free is not adoptable,
             * so no stale extent becomes a row here. The gate sits before take_reserve_row, so no
             * row is reserved or released. */
            /* the counters of a skip are taken in the publish pass, which stops in id order --
             * the same place ensure()'s sequential caller counts them (the pool fixture checks
             * that the two paths' counters are identical) */
            plan.push_back(Plan{free_pending(b) ? ActSkipPending : ActSkip, b, -1, -1});
            continue;
        }

        const int32_t row = take_reserve_row(b);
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
    }   /* S4-TRACE: the plan scope ends with the reserve walk */

    /* PHASE B -- read every extent on the pool. A successful read scatters the payload straight into
     * its reserved row's plane (disjoint rows: one a job); nothing is published yet. */
    std::vector<int>     jrc;
    std::vector<int64_t> jbytes;
    std::vector<uint64_t> jinc;
    if (!jobs.empty()) {
        KvProfScope ps_read(KvProf::kFetchRead);   /* S4-TRACE: the pool's batch */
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
    KvProfScope ps_publish(KvProf::kFetchPublish);   /* S4-TRACE: the publish pass */
    /* S4-LRUO1: this call's hits share one stamp and move to the LRU head together at the end of
     * the pass (one O(1) touch each, no heap sift). Same rows, same bytes, same counter order. */
    lru_hits_.clear();
    for (size_t k = 0; k < plan.size(); ++k) {
        const Plan& p = plan[k];
        if (p.act == ActSkip || p.act == ActSkipPending) {
            if (p.act == ActSkipPending) ++defer_skipped;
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
            if (r.kind == (uint8_t)KVRowKind::Prefetched) {
                r.kind = (uint8_t)KVRowKind::Selected;
                ++prefetch_hit;
            }
            ++row_hits;
            lru_hits_.push_back(p.row);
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
            lru_refresh(p.row);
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
            lru_refresh(p.row);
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
                /* Named for the engine exactly as fill_row names it; a VERIFY-only refusal is not a
                 * stale read, so the mark takes the stale arm only. */
                if (stale) refuse_mark_[(size_t)p.block] = kMarkStale;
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
            lru_refresh(p.row);
            ++from_mirror;
            ++f;
            if (filled) filled->push_back(p.block);
        } else if (jrc[(size_t)p.job] == RAD_E_IO) {
            free_rows_.push_back(p.row);   /* the driver refused: no verdict on the bytes */
            refuse_mark_[(size_t)p.block] = kMarkIo;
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
    lru_refresh_batch(lru_hits_.data(), lru_hits_.size());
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
    /* A row a built-but-uncopied piece names is not the caller's to give back yet (17.12.): its
     * descriptors read the row, and release_row() would put it in the free pool where a host fill
     * re-scatters it. Refused, counted, the block kept -- the caller's later evict() succeeds once the
     * piece has landed, and block_protected(block) is how the caller tells this refusal from a PINNED
     * row's (both answer RAD_E_STATE): true means "a piece holds it, retry after it lands". */
    if (row_protected(row)) {
        stage_prot_refused.fetch_add(1, std::memory_order_relaxed);
        return RAD_E_STATE;
    }
    /* Write-on-eviction: the row's bytes go to the store before the row can be reused, so no block is
     * ever lost by a reuse. A block already in the store costs nothing (it is a clean copy). */
    const int wrc = store_block(block);
    if (wrc != RAD_OK) return wrc;   /* keep the row: the caller retries after drain() */
    release_row(row);
    hot_invalidate(block);   /* the row is gone: the next hot_step that names the id acts on it again */
    return RAD_OK;
}

int KVNvmeTier::pin(int32_t block) {
    if (!open_) return RAD_OK;
    if (block < 0 || (int64_t)block >= blocks_) return RAD_E_INVAL;
    std::lock_guard<std::mutex> lk(mu_);
    const int32_t row = row_map_[(size_t)block];
    if (row < 0) return RAD_E_STATE;
    row_[(size_t)row].pinned = 1;
    lru_refresh(row);
    return RAD_OK;
}

int KVNvmeTier::unpin(int32_t block) {
    if (!open_) return RAD_OK;
    if (block < 0 || (int64_t)block >= blocks_) return RAD_E_INVAL;
    std::lock_guard<std::mutex> lk(mu_);
    const int32_t row = row_map_[(size_t)block];
    if (row < 0) return RAD_E_STATE;
    row_[(size_t)row].pinned = 0;
    row_[(size_t)row].lru = ++clock_;   /* S4-LRUO4B: the unpinned row is the freshest (O(1) insert) */
    lru_refresh(row);
    hot_invalidate(block);   /* the next hot_step that names it pins it again */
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
    /* A re-armed policy must not start with stale held rows: the commit lists are cleared with the
     * pools (this call holds mu_, and no commit can be running on this thread). */
    commit_retiring_.clear();
    commit_parked_.clear();
    in_commit_ = false;
    sel_prev_.clear();
    sel_prev_n_ = 0;
    hot_members_ = 0;
    hot_dirty_ids_.clear();
    hot_departed_.clear();
    hot_feed_.clear();
    hot_feed_prev_.clear();
    if (hot_on_) {
        hot_ref_.assign((size_t)blocks_, 0);
        hot_dirty_.assign((size_t)blocks_, 0);
    } else {
        hot_ref_.clear();
        hot_dirty_.clear();
    }
    return RAD_OK;
}

void KVNvmeTier::hot_invalidate(int32_t block) {
    /* THE ID IS ACTED ON AGAIN at the next hot_step: its row was taken back (unpin / evict), its
     * incarnation ended (forget_block), or this call could not place it (not final, no row, a
     * refused payload). Under the selection diff it is the only way an id that stays a member gets
     * back into the walk, so every such site calls this. Caller holds mu_. */
    if (!hot_on_ || block < 0 || (size_t)block >= hot_dirty_.size()) return;
    if (hot_dirty_[(size_t)block]) return;
    hot_dirty_[(size_t)block] = 1;
    hot_dirty_ids_.push_back(block);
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

/* ================================================== THE LRU INDEX (14.12.2026) */

/* The key order the scan states: lowest stamp first, and -- on an equal stamp -- the lowest row
 * index (the scan's strict `<` keeps the first row it met). The reference scan and the heap must
 * agree on BOTH, or a tie would break differently and the victim would not be byte for byte the
 * same row. */
bool KVNvmeTier::lru_less(int32_t a, int32_t b) const {
    /* The scan's order: a is nearer the victim than b when its stamp is lower, or -- equal -- its
     * row index is lower (the scan's strict `<` keeps the first row it met). */
    const uint64_t la = row_[(size_t)a].lru, lb = row_[(size_t)b].lru;
    return la < lb || (la == lb && a < b);
}

void KVNvmeTier::lru_unlink(int32_t row) const {
    const int32_t p = lru_prev_[(size_t)row];
    if (p == -2) return;
    const int32_t n = lru_next_[(size_t)row];
    if (lru_held_[(size_t)row]) {          /* the held list (S4-LRUO4) */
        if (p >= 0) lru_next_[(size_t)p] = n; else held_head_ = n;
        if (n >= 0) lru_prev_[(size_t)n] = p; else held_tail_ = p;
    } else {                               /* the ordinary list */
        if (p >= 0) lru_next_[(size_t)p] = n; else lru_head_ = n;
        if (n >= 0) lru_prev_[(size_t)n] = p; else lru_tail_ = p;
    }
    lru_prev_[(size_t)row] = -2;
    lru_next_[(size_t)row] = -1;
    lru_held_[(size_t)row] = 0;
}

void KVNvmeTier::lru_insert(int32_t row) const {
    /* The list is ordered by the scan's key DESCENDING from the head (the newest) to the tail (the
     * victim). A refreshed stamp is normally the newest -> head insert O(1). A re-insert with an
     * old stamp (an unpin that kept its stamp) walks from the nearer end. S4-LRUO4: the row joins
     * the HELD list when its block is named by the selection table now (held_ref_ > 0), else the
     * ordinary list. */
    const int32_t b = row_[(size_t)row].block;
    const bool h = (b >= 0 && (size_t)b < held_ref_.size() && held_ref_[(size_t)b] > 0);
    lru_held_[(size_t)row] = h ? 1 : 0;
    int32_t& head = h ? held_head_ : lru_head_;
    int32_t& tail = h ? held_tail_ : lru_tail_;
    const int32_t ho = head, to = tail;
    if (ho < 0) {
        lru_prev_[(size_t)row] = -1; lru_next_[(size_t)row] = -1;
        head = tail = row;
        return;
    }
    if (!lru_less(row, ho)) {          /* key(row) >= key(head): the new head */
        lru_prev_[(size_t)row] = -1; lru_next_[(size_t)row] = ho;
        lru_prev_[(size_t)ho] = row; head = row;
        return;
    }
    if (lru_less(row, to)) {           /* key(row) < key(tail): the new tail */
        lru_prev_[(size_t)row] = to; lru_next_[(size_t)row] = -1;
        lru_next_[(size_t)to] = row; tail = row;
        return;
    }
    const uint64_t lr = row_[(size_t)row].lru, lho = row_[(size_t)ho].lru, lto = row_[(size_t)to].lru;
    if (lho - lr <= lr - lto) {
        /* walk from the head while the entry is still greater than row */
        int32_t at = ho;
        int64_t steps = 0;
        while (at >= 0 && lru_less(row, at)) { at = lru_next_[(size_t)at]; ++steps; }
        if (steps) lru_walk_steps.fetch_add(steps, std::memory_order_relaxed);   /* S4-LRUO4B: a report */
        if (at < 0) {                 /* smaller than every entry: the tail (cannot happen with the tail test, kept for safety) */
            lru_prev_[(size_t)row] = to; lru_next_[(size_t)row] = -1;
            lru_next_[(size_t)to] = row; tail = row;
            return;
        }
        const int32_t p = lru_prev_[(size_t)at];
        lru_prev_[(size_t)row] = p; lru_next_[(size_t)row] = at;
        lru_prev_[(size_t)at] = row;
        if (p >= 0) lru_next_[(size_t)p] = row; else head = row;
    } else {
        /* walk from the tail while the entry is still less than row */
        int32_t at = to;
        int64_t steps = 0;
        while (at >= 0 && lru_less(at, row)) { at = lru_prev_[(size_t)at]; ++steps; }
        if (steps) lru_walk_steps.fetch_add(steps, std::memory_order_relaxed);   /* S4-LRUO4B: a report */
        if (at < 0) {                 /* greater than every entry: the head */
            lru_prev_[(size_t)row] = -1; lru_next_[(size_t)row] = ho;
            lru_prev_[(size_t)ho] = row; head = row;
            return;
        }
        const int32_t n = lru_next_[(size_t)at];
        lru_prev_[(size_t)row] = at; lru_next_[(size_t)row] = n;
        lru_next_[(size_t)at] = row;
        if (n >= 0) lru_prev_[(size_t)n] = row; else tail = row;
    }
}

void KVNvmeTier::lru_erase(int32_t row) const {
    lru_unlink(row);
}

/* S4-LRUO1: ONE STAMP FOR EVERY HIT OF A FETCH CALL, moved to the head together. Equal stamps tie
 * by row index, the lower index nearer the tail (the scan's rule), so the rows are linked ascending
 * at the head (each becomes the new head -> the head-to-tail order is descending row index). A row
 * that is no longer a candidate (freed, pinned) is skipped -- its state is lru_refresh's business. */
void KVNvmeTier::lru_refresh_batch(int32_t* rows, size_t n) {
    if (n == 0) return;
    const uint64_t stamp = ++clock_;
    lru_scratch_.clear();
    lru_scratch_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const int32_t r = rows[i];
        if (r < 0 || (size_t)r >= row_.size() || (size_t)r >= lru_prev_.size()) continue;
        KVNvmeRow& x = row_[(size_t)r];
        /* A NAMED ROW IS NOT A CANDIDATE (lru_refresh's predicate): the batch must not insert one
         * into the index behind the exclusion list's back. */
        if (x.block < 0 || x.pinned || row_protected(r)) continue;
        x.lru = stamp;
        if (lru_prev_[(size_t)r] != -2) lru_unlink(r);
        lru_scratch_.push_back(r);
    }
    if (lru_scratch_.empty()) return;
    std::sort(lru_scratch_.begin(), lru_scratch_.end());
    lru_scratch_.erase(std::unique(lru_scratch_.begin(), lru_scratch_.end()), lru_scratch_.end());
    for (int32_t r : lru_scratch_) {
        const int32_t b = row_[(size_t)r].block;
        const bool h = (b >= 0 && (size_t)b < held_ref_.size() && held_ref_[(size_t)b] > 0);
        lru_held_[(size_t)r] = h ? 1 : 0;
        int32_t& head = h ? held_head_ : lru_head_;
        int32_t& tail = h ? held_tail_ : lru_tail_;
        lru_prev_[(size_t)r] = -1;
        lru_next_[(size_t)r] = head;
        if (head >= 0) lru_prev_[(size_t)head] = r; else tail = r;
        head = r;
    }
}

/* THE ONE ENTRY EVERY WRITE OF block / pinned / lru ENDS IN: make the heap agree with this row's
 * CURRENT state. A candidate (block >= 0, not pinned, NOT NAMED BY A PIECE) is inserted or re-keyed;
 * anything else is erased. Called under mu_ from every such site (fill, readopt, reserve, stamp, pin,
 * unpin, free); the randomized test (kvnvmehot_test, states_and_the_index_agree) drives states through
 * the public API and compares victim_row() with victim_row_scan() after each operation.
 *
 * THE EXCLUSION LIST'S MECHANISM (17.12.): a named row is UNLINKED from the index exactly as a pinned
 * one is, so victim_row() never has to walk past it. That is what keeps the victim search O(1) however
 * large the set is -- with the plane's share cap (stage.h) a piece may name most of a plane, and a
 * skip-walk would cost one pass over the named rows PER victim (the build's 1,024 a step). The
 * registration calls this after setting a bit (the 0->1 unlink); the release (lru_release_locked)
 * re-inserts the whole cleared set in one ordered merge with the rows' ORIGINAL stamps, so recency
 * survives without lru_insert()'s per-row walk. */
void KVNvmeTier::lru_refresh(int32_t row) const {
    if (row < 0 || (size_t)row >= row_.size() || (size_t)row >= lru_prev_.size()) return;
    const KVNvmeRow& x = row_[(size_t)row];
    const bool cand = x.block >= 0 && !x.pinned && !row_protected(row);
    const bool in = lru_prev_[(size_t)row] != -2;
    if (!cand) { if (in) lru_unlink(row); return; }
    if (in) lru_unlink(row);
    lru_insert(row);
}

/* ===================================== THE EXCLUSION LIST'S RELEASE (17.12. lrufix) */

/* clear_protected_locked() clears the bits and hands the whole named set here. The old release
 * called lru_refresh(r) a row, and with the bit cleared lru_refresh() -> lru_insert() walked the
 * linked list from its nearer end for EVERY row. A named row keeps its ORIGINAL stamp (the release
 * moves nothing), so a piece that names N rows read in one step re-inserts them inside one stamp
 * band and each insert walks past the rows the earlier inserts placed: N^2/4..N^2/2 pointer steps in
 * a single release (cell 6, 17.12.: 36,670 named rows, 1.13e9 walk steps in one release, 2.74e11
 * over 959 releases; prefill p50 1284.8 ms against 416.7 ms on the 16.12. core).
 *
 * Here the candidates are split by the list lru_insert() would use (held_ref_ > 0 -> the held list),
 * sorted by the index key (lru_less ascending) and spliced into each list with ONE monotone cursor:
 * O(N log N + L) at worst, O(N) when the batch is wholly older or newer than the list (the check
 * against the tail/head key needs no walk; a bounded probe picks the cheaper end otherwise). The
 * result is exactly the list the old one-at-a-time loop produced: lru_less is a total order on the
 * rows' own (original) stamps and row indices, so insertion order could never change the final list.
 *
 * lru_walk_steps counts every pointer step of the probe and of the merge, as lru_insert() counted
 * its own: the cursor only walks EXISTING list entries (a placed row is spliced after/before the
 * cursor without moving it), so a batch costs at most the probe bound plus the list's length. */
void KVNvmeTier::lru_release_locked(const std::vector<int32_t>& rows) {
    if (rows.empty() || row_.empty() || row_.size() != lru_prev_.size()) return;   /* index gone */
    std::vector<int32_t> ord, hld;
    ord.reserve(rows.size());
    for (int32_t r : rows) {
        if (r < 0 || (size_t)r >= row_.size()) continue;
        /* Defensive: a named row is unlinked at registration, so it is not in a list. */
        if (lru_prev_[(size_t)r] != -2) lru_unlink(r);
        const KVNvmeRow& x = row_[(size_t)r];
        if (x.block < 0 || x.pinned) continue;   /* freed / pinned: not a candidate (as lru_refresh) */
        const int32_t b = x.block;
        const bool h = (b >= 0 && (size_t)b < held_ref_.size() && held_ref_[(size_t)b] > 0);
        (h ? hld : ord).push_back(r);
    }
    if (!ord.empty()) lru_merge_sorted(ord, /*held=*/false);
    if (!hld.empty()) lru_merge_sorted(hld, /*held=*/true);
}

void KVNvmeTier::lru_merge_sorted(std::vector<int32_t>& rows, bool held) const {
    if (rows.empty()) return;
    std::sort(rows.begin(), rows.end(), [this](int32_t a, int32_t b) { return lru_less(a, b); });
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());   /* defensive: prot_rows_ is unique */
    const size_t m = rows.size();
    int32_t& head = held ? held_head_ : lru_head_;
    int32_t& tail = held ? held_tail_ : lru_tail_;
    for (int32_t r : rows) lru_held_[(size_t)r] = held ? 1 : 0;
    if (head < 0) {
        /* Empty list: link the batch directly (head = greatest key, tail = smallest). */
        for (size_t i = 0; i < m; ++i) {
            const int32_t r = rows[i];
            lru_prev_[(size_t)r] = (i + 1 < m) ? rows[i + 1] : -1;
            lru_next_[(size_t)r] = (i > 0) ? rows[i - 1] : -1;
        }
        head = rows[m - 1];
        tail = rows[0];
        return;
    }
    /* `rows` is ASCENDING in the key; the list runs DESCENDING from head (greatest) to tail. */
    const int32_t minS = rows.front(), maxS = rows.back();
    constexpr int kProbe = 64;
    bool use_tail;
    int64_t probe_steps = 0;
    if (!lru_less(tail, maxS)) {
        use_tail = true;                 /* every existing key >= maxS: the tail merge walks nothing */
    } else if (!lru_less(minS, head)) {
        use_tail = false;                /* every existing key <= minS: the head merge walks nothing */
    } else {
        /* Straddles the list's range: probe each end, bounded, and take the end that reaches its
         * stop first. A tail merge stops at the first existing node >= maxS, a head merge at the
         * first <= minS; the probe's advances are the merge's own steps plus the re-walk. */
        bool decided = false;
        use_tail = true;
        int32_t at = tail;
        for (int i = 0; i < kProbe && at >= 0; ++i) {
            if (!lru_less(at, maxS)) { decided = true; break; }
            at = lru_prev_[(size_t)at];
            ++probe_steps;
        }
        if (!decided && at < 0) decided = true;      /* every existing key < maxS: the tail is exact */
        if (!decided) {
            at = head;
            for (int i = 0; i < kProbe && at >= 0; ++i) {
                if (!lru_less(minS, at)) { decided = true; use_tail = false; break; }
                at = lru_next_[(size_t)at];
                ++probe_steps;
            }
            if (!decided && at < 0) { decided = true; use_tail = false; }
        }
        if (!decided) {
            /* Both ends are farther than kProbe steps: choose by the stamp span from each end (a
             * proxy for the entry count; the walk itself is bounded by the list either way). */
            const uint64_t hs = row_[(size_t)head].lru, ts = row_[(size_t)tail].lru;
            const uint64_t mxs = row_[(size_t)maxS].lru, mns = row_[(size_t)minS].lru;
            use_tail = (hs > ts) ? (mxs - ts <= hs - mns) : true;
        }
    }
    int64_t steps = 0;
    if (use_tail) {
        /* Head -> tail order descending; walk the existing list from the tail toward the head while
         * the cursor is older than the next row, and splice that row on the cursor's tail side. The
         * cursor stays on the existing node: the rows placed here are never walked again. */
        int32_t cursor = tail;
        for (size_t i = 0; i < m; ++i) {
            const int32_t s = rows[i];
            while (cursor >= 0 && lru_less(cursor, s)) { cursor = lru_prev_[(size_t)cursor]; ++steps; }
            if (cursor >= 0) {
                const int32_t after = lru_next_[(size_t)cursor];
                lru_prev_[(size_t)s] = cursor;
                lru_next_[(size_t)s] = after;
                lru_next_[(size_t)cursor] = s;
                if (after >= 0) lru_prev_[(size_t)after] = s; else tail = s;
            } else {                     /* newer than every existing node: the new head */
                lru_prev_[(size_t)s] = -1;
                lru_next_[(size_t)s] = head;
                lru_prev_[(size_t)head] = s;
                head = s;
            }
        }
    } else {
        /* Symmetric: walk the existing list from the head toward the tail while the cursor is newer
         * than the next row, and splice that row on the cursor's head side. Descending here. */
        int32_t cursor = head;
        for (size_t i = m; i-- > 0; ) {
            const int32_t s = rows[i];
            while (cursor >= 0 && lru_less(s, cursor)) { cursor = lru_next_[(size_t)cursor]; ++steps; }
            if (cursor >= 0) {
                const int32_t before = lru_prev_[(size_t)cursor];
                lru_prev_[(size_t)s] = before;
                lru_next_[(size_t)s] = cursor;
                lru_prev_[(size_t)cursor] = s;
                if (before >= 0) lru_next_[(size_t)before] = s; else head = s;
            } else {                     /* older than every existing node: the new tail */
                lru_prev_[(size_t)s] = tail;
                lru_next_[(size_t)s] = -1;
                lru_next_[(size_t)tail] = s;
                tail = s;
            }
        }
    }
    const int64_t total_steps = probe_steps + steps;
    if (total_steps) lru_walk_steps.fetch_add(total_steps, std::memory_order_relaxed);
}

int32_t KVNvmeTier::victim_row() const {
    /* THE GUARD's other half: only a row that is not pinned is ever a victim -- a pinned row holds a
     * block the current hot set named, and a launch in flight may be reading it. Among the rest, the
     * least recently used (lowest stamp) wins. A prefetched row is stamped before the selection's
     * rows of the same step (the prefetch runs first), so an unused prediction is the first thing the
     * LRU gives up and a selection row that has been used is the last.
     *
     * THE PIECE'S EXCLUSION LIST (17.12.): a row a built-but-uncopied piece names is NEVER a victim.
     * Its mechanism is the index itself -- the registration UNLINKS it exactly as a pinned row is
     * unlinked, and the release re-inserts it with its original stamp (lru_release_locked) -- so the walk
     * from the tail does not have to pass over it: the search is O(1) however large the set is, which
     * matters because a piece may name most of a plane (stage.h's cap). The rows the piece does NOT
     * name are the floor's, exactly as before (this is the whole fix: the old rule stopped every
     * lowering while any piece was in flight). The bitmap test in pick() is the BACKSTOP; it must
     * never fire (stage_prot_skipped counts it if it does).
     *
     * S4-LRUO4: the ordinary list first (rows no selection-table position names now); only when it
     * has no candidate is the held list taken from. Both are ordered by the same key (lru_less). */
    int64_t skipped = 0;
    const auto pick = [&](int32_t tail) -> int32_t {
        int32_t r = tail;
        while (r >= 0) {
            const int32_t prev = lru_prev_[(size_t)r];   /* read before a possible erase */
            const KVNvmeRow& x = row_[(size_t)r];
            if (x.block < 0 || x.pinned) { lru_erase(r); r = prev; continue; }
            /* THE BACKSTOP (the mechanism is the unlink at registration, lru_refresh): a named row
             * should already be out of the index, so the walk normally never meets one. Kept because
             * a bug that left one linked must not lower it. */
            if (row_protected(r)) { ++skipped; r = prev; continue; }
            return r;
        }
        return -1;
    };
    int32_t r = pick(lru_tail_);
    if (r < 0) r = pick(held_tail_);
    if (skipped > 0) {
        /* The count a cell reads: rows a taker walked past, and one "denied" call -- a call that had
         * to skip a named row to find its victim (or found none because every candidate was named). */
        stage_prot_skipped.fetch_add(skipped, std::memory_order_relaxed);
        stage_hold_denied.fetch_add(1, std::memory_order_relaxed);
    } else if (r < 0 && !prot_rows_.empty()) {
        /* THE SET'S OWN DENIAL, now that its rows are UNLINKED (lru_refresh): a call that needed a
         * victim and found none while the plane names rows IS the denied call -- the rows were not in
         * the walk because the set keeps them out of it. Counted as skipped rows too, so the report's
         * "N row(s) skipped" still names the set the call could not use. */
        stage_prot_skipped.fetch_add((int64_t)prot_rows_.size(), std::memory_order_relaxed);
        stage_hold_denied.fetch_add(1, std::memory_order_relaxed);
    }
    return r;
}

int32_t KVNvmeTier::victim_row_scan() const {
    /* THE PRE-INDEX SCAN, kept as the reference the index is tested against (nothing in the tier
     * calls it): the rule stated once in code. S4-LRUO4: an ordinary row (its block not named by
     * the selection table) beats every held row; the same (lru, row) order inside each class. */
    int32_t b0 = -1, b1 = -1;
    uint64_t l0 = 0, l1 = 0;
    for (size_t r = 0; r < row_.size(); ++r) {
        const KVNvmeRow& x = row_[r];
        if (x.block < 0 || x.pinned) continue;
        if (row_protected((int32_t)r)) continue;   /* THE PIECE'S EXCLUSION LIST: never a victim */
        const bool h = ((size_t)x.block < held_ref_.size() && held_ref_[(size_t)x.block] > 0);
        if (!h) {
            if (b0 < 0 || x.lru < l0) { b0 = (int32_t)r; l0 = x.lru; }
        } else {
            if (b1 < 0 || x.lru < l1) { b1 = (int32_t)r; l1 = x.lru; }
        }
    }
    return b0 >= 0 ? b0 : b1;
}

bool KVNvmeTier::lower_row(int32_t row) {
    return lower_row_impl(row, /*park=*/true);
}

bool KVNvmeTier::lower_row_impl(int32_t row, bool park) {
    /* THE NET (17.12.): a row a built-but-uncopied piece names is never lowered here, whatever path
     * reached this call -- the callers test the bitmap themselves (victim_row, the build's take), and
     * this is the last line: the row is KEPT (false, exactly as a refused store write) and counted,
     * because a lowered row is freed and re-filled at once while the piece's DMA descriptors read
     * straight out of it. `stage_named_lowered` must stay 0 on every cell. */
    if (row_protected(row)) {
        stage_named_lowered.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    note_ev(park ? "lower_row(hot LRU)" : "lower_row(build live)", row_[(size_t)row].block, row, 0, 0);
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
    lru_refresh(row);
    /* S3-P: the block is remembered beside the row so a staged pass's fill can RE-ADOPT it
     * (stage_open): the bytes are still the block's, nothing is scattered into a parked row.
     * `park` false is the build's immediate take (reserve_rows, "THE BUILD'S SHARE"): the row is
     * re-published for the step's own device store in the same call, so it must NOT enter the
     * parked list (nothing may free or re-adopt a row that is owned again).
     * A park made INSIDE complete_blocks (its maintain_reserve) is classified into the commit's own
     * lists: the next complete_blocks is the only release a commit's reserve may wait for (AUDIT #8). */
    if (b >= 0 && park) (in_commit_ ? commit_parked_ : parked_).emplace_back(b, row);
    else if (b < 0)     (in_commit_ ? commit_retiring_ : retiring_).push_back(row);
    return true;
}

/* ============================================================ S3: the row cache (design §4 S3) */

int64_t KVNvmeTier::free_rows() const {
    std::lock_guard<std::mutex> lk(mu_);
    return (int64_t)free_rows_.size();
}

int64_t KVNvmeTier::parked_rows() const {
    std::lock_guard<std::mutex> lk(mu_);
    /* Both park lists: a commit's own reserve is a row the free pool does not have, and the tests'
     * invariant free_rows() + parked_rows() + live == rows must hold while it sits in commit_parked_.
     * commit_retiring_ is not a park (its block's incarnation ended). */
    return (int64_t)(parked_.size() + commit_parked_.size());
}

int64_t KVNvmeTier::maintain_reserve() {
    if (!open_ || !row_cache_) return 0;
    CallClock cc(maint_ns, maint_calls);
    KvProfScope ps_maint(KvProf::kMaint);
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
     * S3-P, THE PASS'S OWN RESERVE (14.12.2026). Not the per-commit form below (that one PARKS what
     * it lowers, and a parked row is free only at the next commit -- there is none inside a pass), but
     * the fill's floor, freed NOW: the window's free pool IS the fill's capacity, and leaving it at 0
     * for the whole pass (the 14.12. AX warm-up: every report read `free 0`) made every block the fill
     * needed past its own 4,096-row piece a refused fill (11,386,620 `plane full` on rank 0) and a
     * synchronous store read a block. The pass's rows are the fill's own, freshly filled (the WARMEST
     * in the LRU), so the coldest unpinned rows are the strangers' -- the earlier sessions' contexts --
     * exactly the rows the fill's own take (stage_return_any) would lower. The lowering writes the
     * block's bytes to its extent FIRST (lower_row_impl, store_block; WRITE_AT_COMPLETION keeps them
     * resident, so it is a clean copy) and frees the row only after. The open window is a staged,
     * NON-RIDING pass's: no resolve, its only row readers are the host-built stage lists. That
     * sentence used to be an assumption; the piece's exclusion list is what makes it true -- the fill
     * names each descriptor's rows before it pushes it, so a row a list that has not landed still
     * reads is never a victim, while every row the piece does not read stays the floor's (17.12.).
     * The set is released only at a host proof (the fill's rad_stream_sync past the caller's enqueued
     * wait, a host-waited piece copy, a take refused after that sync), at a new STEP's boundary, or at
     * open()/close().
     * The floor is the fill's take (stage.cpp kStageTake): with it the fill never meets RAD_E_NOMEM
     * mid-piece and the build/doorbell see the pool they see at a commit. One victim_row() a row --
     * the LRU index's front, O(1), no whole-plane scan (the per-commit form below had one, the 14.12.
     * mb c1 step's 42.5 ms; it now uses the index too). */
    if (stage_pass_) {
        /* AUDIT #1's fix, AS AN EXCLUSION LIST (17.12.). A piece that is BUILT and not yet copied
         * names its rows in the tier's bitmap (stage_protect_run, one interval a descriptor), and the
         * registration UNLINKS them from the LRU index (lru_refresh) -- every other row is the
         * floor's, and the victim search stays O(1) at any set size. The old form stopped the floor
         * altogether while a hold was set, and the 17.12. card gate's extreme cell (196,640 rows, 32
         * long sessions) showed the price: the step's own BUILD could not reserve a row and the rank
         * barrier timed out while thousands of unnamed rows sat there. A call that found no victim
         * while the set names rows is counted (stage_hold_denied, inside victim_row), so a cell can
         * tell "the floor found only named rows" from "the floor ran". */
        constexpr int64_t kStageFreeFloor = 4096;
        /* ...but never an eighth of the plane: a plane this small is a miniature (the unit tests'), and
         * the pass's own rows must still be the ones that survive it. */
        const int64_t floor_ = std::min<int64_t>(kStageFreeFloor, (int64_t)row_.size() / 8);
        const int64_t short_ = floor_ - (int64_t)free_rows_.size();
        if (short_ <= 0) return 0;
        int64_t done = 0;
        while (done < short_) {
            const int32_t r = victim_row();
            if (r < 0) break;                                 /* every row is pinned: nothing to give */
            if (!lower_row_impl(r, /*park=*/false)) break;    /* the store refused: the row stays */
            free_rows_.push_back(r);                          /* FREE NOW (above), never parked */
            ++done;
        }
        if (done > 0) {
            cache_evictions.fetch_add(done);
            stage_freed.fetch_add(done);
        }
        return done;
    }
    /* THE DOORBELL'S MARGIN (kvnvmetier.h): promote the rows taken at the PREVIOUS commit (THE
     * GUARD's one-commit lag: every launch that could have read their old presence words has
     * completed since), then top the next tranche up to bell_keep_ -- the free pool first (no store
     * write), the coldest unpinned rows after it. The margin is counted in the reserve's arithmetic:
     * it is part of "the reserve for the next build and misses", only not reachable by the fill's
     * re-adoption or the build's takes. */
    int64_t bell_done = 0;
    if (bell_keep_ > 0) {
        for (int32_t r : bell_next_)
            if (r >= 0 && (size_t)r < row_.size() && row_[(size_t)r].block < 0) bell_ready_.push_back(r);
        bell_next_.clear();
        int64_t bell_need = bell_keep_ - (int64_t)bell_ready_.size();
        while (bell_need > 0 && !free_rows_.empty()) {
            bell_next_.push_back(free_rows_.back());
            free_rows_.pop_back();
            --bell_need;
            ++bell_done;
        }
        if (bell_done > 0) bell_kept.fetch_add(bell_done);
    }
    /* THE FILL'S MARGIN (kvnvmetier.h): the same one-commit lag for the staged fill's own rows -- the
     * free pool first (no store write), the coldest unpinned rows after it (fill_lower below). */
    int64_t fill_done = 0;
    if (fill_keep_ > 0) {
        for (int32_t r : fill_next_)
            if (r >= 0 && (size_t)r < row_.size() && row_[(size_t)r].block < 0) fill_ready_.push_back(r);
        fill_next_.clear();
        int64_t fill_need = fill_keep_ - (int64_t)fill_ready_.size();
        while (fill_need > 0 && !free_rows_.empty()) {
            fill_next_.push_back(free_rows_.back());
            free_rows_.pop_back();
            --fill_need;
            ++fill_done;
        }
        if (fill_done > 0) fill_kept.fetch_add(fill_done);
    }
    int64_t need = row_reserve_ - (int64_t)(free_rows_.size() + retiring_.size() + parked_.size() +
                                            commit_retiring_.size() + commit_parked_.size() +
                                            bell_ready_.size() + bell_next_.size() +
                                            fill_ready_.size() + fill_next_.size());
    int64_t bell_lower = 0;
    if (bell_keep_ > 0) bell_lower = bell_keep_ - (int64_t)(bell_ready_.size() + bell_next_.size());
    int64_t fill_lower = 0;
    if (fill_keep_ > 0) fill_lower = fill_keep_ - (int64_t)(fill_ready_.size() + fill_next_.size());
    if (need <= 0 && bell_lower <= 0 && fill_lower <= 0) return bell_done + fill_done;
    /* NO WHOLESALE HOLD GATE (17.12.). The per-commit form lowers with the same victim walk as the
     * floor, so a row a built-but-uncopied piece names is skipped there and nowhere else: a riding
     * pass's piece (no window, this is the form that runs under it) protects its own rows and leaves
     * the rest of the plane -- including the reserve the next step's build asks for -- available.
     * Suppressing the whole form was the old rule, and it delayed the reserve by a whole fetch+copy
     * for every piece rather than for the rows the piece reads. */
    /* THE SAME VICTIMS, OFF THE LRU INDEX (14.12.): victim_row() is the coldest unpinned row in O(1)
     * (the heap the 14.12. fix added; kvnvmegroupm_test and kvnvmehot_test's states_and_the_index_agree
     * compare it with victim_row_scan()). The whole-plane scan + nth_element this replaced cost the
     * 14.12. mb c1 step 42.5 ms against 9.6 ms, on every commit. The order is the scan's own (coldest
     * first); a refused lowering keeps the row (store_block's NOMIRROR verdict) and ends that class's
     * loop -- the row would be the same victim again. */
    int64_t done = 0, took_bell = 0, took_fill = 0;
    while (done < need) {
        const int32_t r = victim_row();
        if (r < 0) break;
        if (!lower_row(r)) break;                     /* the store refused: the row is kept (parked) */
        ++done;
    }
    cache_evictions.fetch_add(done);
    while (took_bell < bell_lower) {
        const int32_t r = victim_row();
        if (r < 0) break;
        if (!lower_row_impl(r, /*park=*/false)) break;   /* the store refused: the row is kept */
        bell_next_.push_back(r);
        ++took_bell;
        reserve_topup_lower.fetch_add(1);
        note_ev("reserve(top-up:lower:bell)", -1, r, (int64_t)took_bell, 0);
    }
    if (took_bell > 0) bell_kept.fetch_add(took_bell);
    while (took_fill < fill_lower) {
        const int32_t r = victim_row();
        if (r < 0) break;
        if (!lower_row_impl(r, /*park=*/false)) break;   /* the store refused: the row is kept */
        fill_next_.push_back(r);
        ++took_fill;
        reserve_topup_lower.fetch_add(1);
        note_ev("reserve(top-up:lower:fill)", -1, r, (int64_t)took_fill, 0);
    }
    if (took_fill > 0) fill_kept.fetch_add(took_fill);
    return done + bell_done + took_bell + fill_done + took_fill;
}

/* ============================================================ S3-P: the staged pass's row return */

int64_t KVNvmeTier::stage_open() {
    if (!open_ || !row_cache_) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    stage_pass_ = true;
    stage_ride_ = false;   /* the window is THIS pass's; a riding pass's share ends here */
    /* RE-ADOPT the policy's parked rows. The bytes are still the block's (nothing is scattered into a
     * parked row), the block is still final (a freed id's row went to retiring_ instead, forget_row),
     * and its presence word is -1 -- so publishing the same row for the same block is exact, and it is
     * not a reuse THE GUARD forbids: no launch can observe a byte that changed. A row that cannot be
     * re-adopted (the id was re-rowed by a fetch, or became non-final) is freed instead.
     *
     * THE BUILD'S FLOOR (13.12., the gate cell's AgentX warm-up). The step AHEAD's build runs while
     * this pass's fill holds the plane, and `reserve_rows` takes its write set from the parked pool
     * first (a free row, then a parked one, then -- only inside a staged window -- a live row). A
     * fill that re-adopted the WHOLE parked pool left free 0 / parked 0 at that build, whose live
     * take then failed (stage_pass_ is this pass's, but every live lowering was refused): one step
     * refused, and then the next, and the next -- 120,885 "block(s) this step writes have no row"
     * lines on the gate cell (with the build's wait: one a 4-s step). So `build_floor_` rows stay
     * PARKED, untouched by the fill: the build of the step ahead always has its write set (one
     * 4,096-token chunk = 1,024 blocks; the floor covers two) and the pass re-adopts the rest.
     *
     * THE COMMIT'S OWN PARKS ARE THE FILL'S TOO (review fix, 17.12.). AUDIT #8 sends every park made
     * inside complete_blocks -- its reserve's maintenance and the deferred-free apply's forget --
     * to commit_parked_/commit_retiring_ (the retiring half is a freed id's row: never re-adopted,
     * as above), and this loop read parked_ alone: the reserve the LAST
     * commit parked (a final block's row, in the store, published nowhere -- exactly the pool
     * pre-audit's fill re-adopted from) was re-adopted one commit behind, which pushed a full-plane
     * fill onto the live scan. The pass opens after that commit has returned and before any launch
     * of the step ahead, and the commit before it released its own entries at this one's entry
     * (complete_blocks' release_parked), so the entries here are the tier's own and re-publishing
     * one is the same exactness argument as above. Both lists are read, with `build_floor_` over
     * their SUM (take_parked_row draws from both), and what is taken is removed by the swap, so
     * release_parked can never free a row this pass re-adopted. The commit's list goes first, so the
     * rows the build draws first (parked_, take_parked_row's first list) are the ones held back. */
    const int64_t total = (int64_t)parked_.size() + (int64_t)commit_parked_.size();
    const int64_t keep  = std::min<int64_t>(build_floor_, total);
    int64_t remain = total;   /* entries not consumed stay parked: the build's floor */
    int64_t adopt = 0;
    const auto readopt_list = [&](std::vector<std::pair<int32_t, int32_t>>& list, const char* ev) {
        std::vector<std::pair<int32_t, int32_t>> kept;
        kept.reserve(list.size());
        for (const auto& pr : list) {
            if (remain <= keep) { kept.push_back(pr); continue; }   /* the build's floor: stays parked */
            const int32_t b = pr.first, r = pr.second;
            if (r < 0 || (size_t)r >= row_.size()) { --remain; continue; }
            KVNvmeRow& x = row_[(size_t)r];
            if (x.block >= 0) { --remain; continue; }     /* already re-handed by release_parked */
            /* A row a built-but-uncopied piece names STAYS PARKED (17.12.): re-publishing it would put
             * a block's presence word back over bytes a piece's descriptors are reading, and the
             * fill's next take could then free it. The pair's other half is release_lists, which also
             * honours the bit; a named row should never be parked at all (lower_row_impl's net), so
             * this is the defensive half of one rule, counted. */
            if (row_protected(r)) {
                stage_park_kept.fetch_add(1, std::memory_order_relaxed);
                kept.push_back(pr);
                continue;
            }
            if (b < 0 || (int64_t)b >= blocks_) { free_rows_.push_back(r); --remain; continue; }
            if (row_map_[(size_t)b] >= 0) { free_rows_.push_back(r); --remain; continue; }   /* fetched again since */
            /* S4-DEFER3: an id whose free is pending is a NEW incarnation's from the next commit on, and
             * its parked row was never re-handed by THE GUARD -- republishing it would hand the dead
             * incarnation's bytes to the new one (and a row put into free_rows_ here could be reused by a
             * host fill INSIDE this pass). So it stays PARKED: release_parked frees it at the commit that
             * applies the free, and the build may take it under its own device-store ordering. */
            if (defer_pending(b)) {
                kept.push_back(pr);
                defer_adopt_refused.fetch_add(1, std::memory_order_relaxed);
                note_ev("stage(defer:keep parked)", b, r, 0, 0);
                continue;
            }
            if (!is_final(b)) { free_rows_.push_back(r); --remain; continue; }   /* never publish a changed block */
            x.block  = b;
            x.pinned = 0;
            x.kind   = (uint8_t)KVRowKind::Selected;
            x.lru    = ++clock_;
            std::atomic_thread_fence(std::memory_order_release);
            row_map_[(size_t)b] = r;
            lru_refresh(r);
            note_ev(ev, b, r, 0, 0);
            --remain;
            ++adopt;
        }
        list.swap(kept);
    };
    readopt_list(commit_parked_, "stage(readopt:commit)");
    readopt_list(parked_, "stage(readopt)");
    stage_readopts.fetch_add(adopt);
    return adopt;
}

void KVNvmeTier::stage_close() {
    if (!open_) return;
    std::lock_guard<std::mutex> lk(mu_);
    /* A pass that does not stage (a ring or riding pass) ENDS the previous pass's claim: the build of
     * the step ahead runs while THIS pass is in flight, and this pass resolves its rows on the card,
     * so a live row must not be lowered for it. */
    last_staged_ = false;
    stage_pass_ = false;
    stage_ride_ = false;
    /* NOT A RELEASE POINT FOR THE PIECE'S SET (16.12., g1's adjudication): a window's close is no host
     * proof that the descriptors a piece named have landed -- the close runs on every pass that does
     * not stage, while the previous pass's tail list can still be in flight -- so the set is left as it
     * is. The stage releases it at its own host proofs (the fill's rad_stream_sync with nothing
     * built, a host-waited piece copy, a take refused after that sync) or at a new STEP's boundary
     * (kvstream_enter's prove + sync); the tier's own open()/close() clear it (kvnvmetier.h,
     * stage_hold). A clear here (the pre-review form) released a live set at every window and
     * re-opened finding 1's lowering window on the dominant path. */
}

int64_t KVNvmeTier::stage_ride_open() {
    /* THE RIDING FILL'S SHARE (header): a staged RIDING pass stages only its prefill sequences'
     * ranges; its window stays SHUT (stage_pass_ false, last_staged_ false -- the step's decode rows
     * resolve on the card, so neither this pass's fill nor the next build may take a live row). The
     * fill's own take (stage_return_any) serves it from the PARKED reserve instead. */
    if (!open_ || !row_cache_) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    stage_pass_ = false;
    last_staged_ = false;
    stage_ride_ = true;
    ride_opens.fetch_add(1);
    return 0;
}

void KVNvmeTier::stage_ride_close() {
    if (!open_) return;
    std::lock_guard<std::mutex> lk(mu_);
    stage_ride_ = false;
}

int64_t KVNvmeTier::stage_settle() {
    /* A STEP that ended WITHOUT its commit (the fill failed by name and the step was refused) left
     * its window open, so every later maintain_reserve() returns 0 and the reserve is never parked:
     * at a full plane the next build then finds free 0 / parked 0 and fails by name -- ONE failed
     * fill cascaded into every later build's "N block(s) this step writes have no row" (the 13.12.
     * AgentX c32 cell, 289,594 lines). The next STEP's enter settles it here: the window is closed
     * and maintain_reserve() runs exactly as the missed commit's would have. A step that DID commit
     * closed its window there and is a no-op here (the reserve was kept at the commit); a pass that
     * follows another pass of the same step is not a step boundary and keeps the window. */
    if (!open_ || !row_cache_) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    if (!stage_pass_) return 0;
    last_staged_ = false;   /* a step that ended without its commit: nothing claims the live rows */
    stage_pass_ = false;
    stage_ride_ = false;
    return maintain_reserve_locked();
}

int64_t KVNvmeTier::stage_return(const int32_t* blocks, int64_t n) {
    /* Only inside a staged pass (its window open, or a RIDING pass's shut one -- the riding fill's
     * share): the caller's statement ("no launch of the pass reads them again") is the one a staged
     * pass's fill can make, and outside it a row may be the row of a launch in flight. */
    if (!open_ || !row_cache_ || (!stage_pass_ && !stage_ride_) || !blocks || n <= 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    int64_t done = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = blocks[i];
        if (b < 0 || (int64_t)b >= blocks_) continue;
        const int32_t r = row_map_[(size_t)b];
        if (r < 0) continue;
        KVNvmeRow& x = row_[(size_t)r];
        if (x.pinned) continue;   /* the step's own written blocks: never the fill's to take */
        if (row_protected(r)) {
            /* ANOTHER piece still names this row (17.12.): the caller states that THIS piece's copies
             * landed, which the release before this call has already honoured; a row a piece still in
             * flight reads is not the caller's to give. Defensive (a correct stage releases first). */
            stage_prot_refused.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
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
        lru_refresh(r);
        note_ev("stage(return)", b, r, 0, 0);
        ++done;
    }
    stage_returns.fetch_add(done);
    return done;
}

int64_t KVNvmeTier::stage_return_any(int64_t n) {
    if (!open_ || !row_cache_ || n <= 0) return 0;
    if (!stage_pass_ && !stage_ride_) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    /* THE FILL'S MARGIN comes first in EVERY staged pass (header): rows no other consumer can reach.
     * The tranche taken at the last commit is promoted here -- at the first fill of the pass, which
     * is one commit after the take (THE GUARD's lag: the step whose commit lowered them has closed
     * and its launches have completed) -- because the per-commit entry may not have run yet in this
     * step (cell 6's stop: the margin held 4,096 rows, all still in fill_next_, and the fill took
     * nothing). */
    if (fill_ready_.empty() && !fill_next_.empty()) {
        for (int32_t r : fill_next_)
            if (r >= 0 && (size_t)r < row_.size() && row_[(size_t)r].block < 0) fill_ready_.push_back(r);
        fill_next_.clear();
    }
    int64_t from_margin = 0;
    int64_t done = 0;
    std::vector<int32_t> kept;   /* a named row goes back to the margin, never lost to a refused take */
    while (done < n && !fill_ready_.empty()) {
        const int32_t r = fill_ready_.back();
        fill_ready_.pop_back();
        if (r < 0 || (size_t)r >= row_.size()) continue;
        KVNvmeRow& x = row_[(size_t)r];
        if (x.block >= 0) continue;                       /* re-handed by another path */
        if (row_protected(r)) { stage_prot_refused.fetch_add(1, std::memory_order_relaxed); kept.push_back(r); continue; }
        x.block  = -1;
        x.pinned = 0;
        x.lru    = 0;
        x.kind   = (uint8_t)KVRowKind::Free;
        free_rows_.push_back(r);
        lru_refresh(r);
        note_ev("stage(fill-margin)", -1, r, 0, 0);
        ++done;
        ++from_margin;
    }
    for (int32_t k : kept) fill_ready_.push_back(k);
    if (done > 0) {
        fill_margin.fetch_add(from_margin);
        stage_returns.fetch_add(done);
        return done;
    }
    if (!stage_pass_ && stage_ride_) {
        /* THE RIDING FILL'S SHARE (header): a staged RIDING pass's window is shut, so the next source
         * is the PARKED RESERVE above the build's floor (rows whose blocks are final and in the
         * store, published nowhere -- the build's own parked take's argument); the ordinary scan
         * below is NOT a source for a ride (audit #13: it lowers an unpinned LIVE row, and hot_step
         * pins every block a launch may name only with RADIANCE_KV_NVME_HOT=1, off by default).
         *
         * THE COMMIT'S OWN PARKS ARE A SOURCE TOO (review fix, 17.12.): AUDIT #8's split sent the
         * last commit's reserve parks to commit_parked_, which this loop did not read -- a ride whose
         * margin was short and whose parked_ sat at the floor got 0 with rows in hand and failed by
         * name (the loud stop finding 13 removed, back for a ride). take_parked_row draws from both
         * lists on the same argument (a final block's row, published nowhere, and the take's only
         * write is the pass's own device store), and the floor is over their SUM, as there. The
         * commit's list goes first so the build's own first source (parked_) keeps the floor. */
        auto share_left = [&] {
            return (int64_t)parked_.size() + (int64_t)commit_parked_.size() > build_floor_;
        };
        /* A parked row a built-but-uncopied piece names is not the ride's either (17.12.): it stays
         * parked (its pair's other half, release_lists, keeps it there too), so a ride recycles its own
         * pieces' rows and never one another piece is reading. `visits` bounds the walk: every entry is
         * looked at once, so a list of named rows cannot spin here. */
        std::vector<std::pair<int32_t, int32_t>> ride_keep;
        size_t visits = 0;
        const size_t ride_entries = parked_.size() + commit_parked_.size();
        while (done < n && share_left() && visits < ride_entries) {
            ++visits;
            /* LIFO: any entry is safe here (every entry of either list is the same kind of park). */
            std::pair<int32_t, int32_t> pr;
            if (!commit_parked_.empty()) { pr = commit_parked_.back(); commit_parked_.pop_back(); }
            else                         { pr = parked_.back();        parked_.pop_back(); }
            const int32_t b = pr.first, r = pr.second;
            if (r < 0 || (size_t)r >= row_.size()) continue;
            KVNvmeRow& x = row_[(size_t)r];
            if (x.block >= 0) continue;                       /* re-handed since it was parked */
            if (row_protected(r)) {
                stage_park_kept.fetch_add(1, std::memory_order_relaxed);
                ride_keep.push_back(pr);
                continue;
            }
            if (b < 0 || (int64_t)b >= blocks_) { free_rows_.push_back(r); continue; }
            if (row_map_[(size_t)b] >= 0) { free_rows_.push_back(r); continue; }   /* fetched again */
            if (!is_final(b)) { free_rows_.push_back(r); continue; }
            x.block  = -1;
            x.pinned = 0;
            x.lru    = 0;
            x.kind   = (uint8_t)KVRowKind::Free;
            free_rows_.push_back(r);
            lru_refresh(r);
            note_ev("stage(ride-share)", b, r, 0, 0);
            ++done;
        }
        /* The named rows go back to the build's own list (parked_), unchanged: they were never the
         * ride's, and take_parked_row reads both lists alike. */
        for (const auto& k : ride_keep) parked_.push_back(k);
        if (done > 0) {
            stage_ride_takes.fetch_add(done);
            stage_returns.fetch_add(done);
            return done;
        }
        /* A RIDE NEVER FALLS THROUGH (audit #13): the scan below lowers an unpinned LIVE row, which
         * the riding pass's shut window forbids (header) -- its justification (hot_step pins every
         * block a launch may name) holds only with RADIANCE_KV_NVME_HOT=1, off by default, so a row
         * taken there and re-handed is read by a resolve that already loaded its power word. An
         * exhausted share is a LOUD failure (the fill names its block), never wrong bytes. */
        return 0;
    }
    /* ONE TAKE FOR THE WHOLE BATCH (13.12., the AgentX c32 cell), OFF THE LRU INDEX (14.12.): the
     * fill asks for a batch of rows a piece, and the victims are victim_row()'s own -- the coldest
     * unpinned ones -- so the index's front is the same row the whole-plane scan + nth_element used to
     * pick (42.5 ms for every 4,096-row take at the 14.12. mb c1 step, against O(1) a row here). The
     * caller's statement is the same at any n ("no launch of the pass reads them again"); the row
     * bodies below are one row's, unchanged. */
    done = 0;   /* the margin's count above is not a take: this take starts from zero */
    while (done < n) {
        const int32_t r = victim_row();
        if (r < 0) break;   /* every row is pinned (the step's own): nothing to take */
        /* THE SECOND CHOKE POINT'S NET (17.12., the review's finding 10): this loop lowers a row
         * INLINE (not through lower_row_impl), so it carries the same refusal. Unreachable today --
         * victim_row() tests the bitmap under this same mu_ and returns only an unprotected row --
         * but the tripwire must be here too, or a future bug in the chooser would free a row a
         * piece's descriptors read and stage_named_lowered would stay 0. */
        if (row_protected(r)) { stage_named_lowered.fetch_add(1, std::memory_order_relaxed); break; }
        const int32_t b = row_[(size_t)r].block;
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
        lru_refresh(r);
        note_ev("stage(return-any)", b, r, 0, 0);
        ++done;
    }
    /* Unreachable since audit #13 (a ride returns above, so the scan needs stage_pass_): kept as the
     * report's slot and as the regression's probe -- it must read 0 on every ride. */
    if (!stage_pass_ && stage_ride_ && done > 0) stage_live_takes.fetch_add(done);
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
    /* The bell's non-final arm counts the invariant violation like every other not-final path: the
     * kernel never rings a block whose bytes are not final (never a snapshot). */
    if (!is_final(block)) { ++not_final; return RAD_E_STATE; }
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
     * row it took back could still be named by one of them (THE GUARD's hazard). The margin
     * maintain_reserve() keeps for the doorbell (bell_ready_) is what makes this find a row, the
     * free pool after it; a miss without either is answered FAILED and the kernel's strict latch
     * names the step (the alarm). */
    const int32_t r = take_bell_row(block);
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
    /* The peek ages every entry it scans: an entry unanswered past the kernel's own spin bound while
     * the service still passes is the host-provable timeout (a stopped service thread cannot count
     * itself -- bell_pending() is what a failure reads). One steady_clock read a pass, a reset on
     * req == ack, a stamp on a new req, and one count a streak with the >= test (so a 0 bound counts
     * deterministically). The guarantee is at most one count a slot until the host answers it or the
     * req advances: a slot re-rung with no answer carries the same req, so a later streak is an
     * undercount, never a second count. The cost is <= 8,192 word loads a full sweep, one thread. */
    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    bool pending = false;
    for (int64_t k = 0; k < lim; ++k) {
        const uint32_t req = ent[4 * k + 1], ack = ent[4 * k + 2];   /* req != ack: unanswered */
        if (req == ack) {                              /* answered (or never rung): the streak is over */
            bell_seen_req_[(size_t)k] = 0;
            bell_seen_ns_[(size_t)k]  = 0;
            continue;
        }
        pending = true;
        if (bell_seen_req_[(size_t)k] != req) {
            bell_seen_req_[(size_t)k] = req;
            bell_seen_ns_[(size_t)k]  = now_ns;        /* first seen unanswered */
        } else if (bell_seen_ns_[(size_t)k] >= 0 &&
                   now_ns - bell_seen_ns_[(size_t)k] >= bell_timeout_ns_) {
            ++bell_timeouts;
            bell_seen_ns_[(size_t)k] = -1;             /* counted once for this req */
        }
    }
    if (!pending) return 0;
    /* The store's completions are applied before a fill validates an extent (ext_inc_); drain()
     * takes mu_ itself, so it runs before the lock. fill_row's scratch (stage_) is under mu_. */
    (void)drain();
    const auto bell_t0 = std::chrono::steady_clock::now();
    /* THE POOLED PASS when the tier has the readers (15.12.): the extent reads are what the kernel's
     * spin waits for, and N of them at one pread each is the latency this pass must not pay a block at
     * a time. Everything else about the pass -- the rows, the answers, the counters, the order -- is
     * the sequential pass's. RADIANCE_KV_NVME_BELL_BATCH=0 keeps the sequential pass on the pooled
     * tier too (the diagnosis's control). */
    int64_t served = (pool_ && pool_->enabled() && bell_batch_ > 0)
                         ? bell_service_pooled(lim, ent)
                         : bell_service_sequential(lim, ent);
    if (served) {
        ++bell_scans;
        bell_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now() - bell_t0).count(),
                          std::memory_order_relaxed);
    }
    return served;
}

int64_t KVNvmeTier::bell_service_sequential(int64_t lim, volatile uint32_t* ent) {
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
    return served;
}

/* ============================================================ the doorbell's POOLED pass (15.12.2026)
 *
 * WHY. The AgentX c32 cell (s4pfx-m32ax, 15.12. 01:09) served 250,570 doorbell entries over its
 * window -- 253,231 of the fetch driver's ids had no row, so nearly every NEW block of the decode
 * selection was answered here -- and the driver read only 6,090 into rows. The service answered them
 * 16 a pass, each entry ONE synchronous O_DIRECT pread of the extent on this thread (~24 KiB at one
 * queue slot's latency: ~30 MB/s effective), while the commit's own reads run 8-deep on the read
 * pool at 870 MB/s. The kernel's resolve SPINS on the entry (its 2 s bound is the strict latch), so
 * every millisecond of that serial service is a millisecond of the decode step: ITL p50 307 ms
 * against the mirror form's 11.5-12.0. The tier has had the pool since S5; the bell path never used
 * it, exactly the hole f4ea0124 (hot_fill_pooled) closed for the policy's step in the mirror form.
 *
 * WHAT. The SAME PASS, THREE PHASES, the shape of ensure_ids_pooled / hot_fill_pooled:
 *
 *   A. RESERVE, in entry order, under mu_: every classification bell_fetch() makes (bad, a hit, not
 *      final, a write still in flight -> retry, no row -> refused, no extent -> absent) answers at
 *      once exactly as the sequential pass does, and every entry the store can serve takes its row
 *      through take_bell_row() (the margin, then the free pool) and is collected as a pool job with
 *      the incarnation it must validate.
 *   B. READ on the pool's readers: the same KVNvmeStore::read() calls (index, generation and CRC
 *      checks inside), each scattering into its own disjoint row -- nothing is published yet.
 *   C. PUBLISH AND ANSWER in entry order: the store's payload published with the same clock stamp,
 *      the same counters (from_store, pool read failures, stale extent, bad, absent, io_fail) and the
 *      same refusal at the same entry; then the kernel's ack.
 *
 * EXACTNESS. Rows: the same take_bell_row() order, so the same rows, and a reserved row is in no
 * pool (free / parked / the margins), so no other path can take or publish it while the batch reads.
 * Bytes: the same store call, so the same CRC-validated payload and the same incarnation verdict. The
 * answers and their order: this pass answers MORE entries than the sequential pass's 16 (kBellBatch),
 * never a different answer -- the kernel polls each entry independently, and the entry order is the
 * one the kernel wrote. What a quiet pass does not change: an empty or answered bell returns 0 before
 * any of this (bell_service's peek), and the tier without a pool runs the sequential pass byte for
 * byte. No row is ever rewritten (THE GUARD): a batch's rows come from the free pool / margin only.
 */
int64_t KVNvmeTier::bell_service_pooled(int64_t lim, volatile uint32_t* ent) {
    struct Plan {
        uint32_t req;
        int32_t  block;
        int32_t  slot;
        int32_t  row;
        int32_t  job;
        uint64_t expect_inc;
    };
    std::vector<Plan> plan;
    std::vector<KVDirectReadPool::Job> jobs;
    plan.reserve((size_t)lim);
    jobs.reserve((size_t)lim);
    /* A block this batch already reserved a read for (the kernel may name one block in two entries:
     * a selection names a block a handful of times). Its second entry is left PENDING -- the first
     * entry's publication makes it a HIT on the next pass, exactly the answer the sequential pass
     * gives when its first fill publishes the row before its second entry is reached -- and it takes
     * no second row and no second read. */
    std::unordered_map<int32_t, int32_t> batch_block;
    int64_t served = 0;
    /* ONE LOCK FOR THE WHOLE PASS, as ensure_ids_pooled and hot_fill_pooled take it: the pool's run()
     * has ONE caller at a time (kvnvmepool.h's contract), and every path to it -- the fetch driver's
     * batch, the policy's step and this pass -- reaches it holding mu_, so the contract holds by
     * construction. The hold is bounded by kBellBatch (6 MiB, ~7 ms at the pool's rate), the same
     * order the sequential pass took it in (16 entries). */
    std::lock_guard<std::mutex> lk(mu_);
    {
        const int64_t cap = bell_batch_ < lim ? bell_batch_ : lim;
        for (int64_t k = 0; k < lim && served < cap; ++k) {
            volatile uint32_t* const e = ent + (size_t)(4 * k);
            const uint32_t req = e[1];
            if (req == e[2]) continue;             /* answered, or never written */
            std::atomic_thread_fence(std::memory_order_acquire);   /* the block, before the req naming it */
            const int32_t block = (int32_t)e[0];
            /* An entry answered or deferred without a read: the sequential pass's verdicts, in its
             * order and with its counters (bell_fetch's own branches). */
            auto answer = [&](int32_t row) {
                e[3] = (uint32_t)row;              /* the answer... */
                std::atomic_thread_fence(std::memory_order_release);
                e[2] = req;                        /* ...then the echo the kernel polls */
                ++served;
            };
            if (block < 0 || (int64_t)block >= blocks_) { ++bell_refused; answer(-1); continue; }
            if (bad_[(size_t)block]) { ++bell_refused; answer(-1); continue; }
            const int32_t have = row_map_[(size_t)block];
            if (have >= 0) { answer(have); continue; }   /* a hit: the driver (or this launch) rowed it */
            /* The mark is written by every read attempt (cleared here, set in phase C's refusal
             * arms), so it always names this block's most recent read. */
            refuse_mark_[(size_t)block] = 0;
            /* The invariant violation the kernel can never legitimately cause: counted not_final as
             * the other paths count it, and answered FAILED like every other bell refusal. */
            if (!is_final(block)) { ++not_final; ++bell_refused; answer(-1); continue; }
            if (ext_inc_[(size_t)block] == 0 && store_.extent_of((uint64_t)block) >= 0) {
                ++bell_retries;                    /* the extent is still being written: leave pending */
                continue;
            }
            if (batch_block.find(block) != batch_block.end()) continue;   /* see batch_block */
            const int32_t r = take_bell_row(block);
            if (r < 0) { ++rows_full; ++bell_refused; answer(-1); continue; }
            const int32_t ext = store_.extent_of((uint64_t)block);
            if (ext < 0) {
                /* fill_row's NOMIRROR arm: a FINAL block the store does not hold is absent, the row
                 * goes back, and the refusal is the kernel's strict latch's business. */
                free_rows_.push_back(r);
                ++absent;
                ++bell_refused;
                answer(-1);
                continue;
            }
            const int32_t job = (int32_t)jobs.size();
            jobs.push_back(KVDirectReadPool::Job{ext, (uint64_t)block, r, block});
            plan.push_back(Plan{req, block, (int32_t)k, r, job, ext_inc_[(size_t)block]});
            batch_block.emplace(block, job);
            ++served;   /* answered in phase C: it is this pass's, counted with the direct answers */
        }
    }
    if (jobs.empty()) return served;   /* nothing to read: the answers above are the pass */
    /* PHASE B -- the extents on the pool's readers. mu_ is held (above; see the comment there), so no
     * other path can be inside run() and no other path can take or publish a row this batch reserved. */
    std::vector<int>      jrc(jobs.size(), RAD_E_STATE);
    std::vector<int64_t>  jbytes(jobs.size(), 0);
    std::vector<uint64_t> jinc(jobs.size(), 0);
    const KVDirectReadPool::Scatter scatter =
        [this](int32_t row, const uint8_t* payload, int64_t /*bytes*/) { scatter_row(row, payload); };
    pool_->run(jobs.data(), (int64_t)jobs.size(), scatter, jrc.data(), jbytes.data(), jinc.data());
    bell_batches.fetch_add(1, std::memory_order_relaxed);

    /* PHASE C -- publish and answer in ENTRY order (the sequential pass's stamps, counters and
     * refusals; the rows were taken in this order, so the state a later pass sees is the same). */
    const int64_t payload = block_bytes_ * n_layers_;
    for (const Plan& p : plan) {
        volatile uint32_t* const e = ent + (size_t)(4 * p.slot);
        const bool ok = jrc[(size_t)p.job] == RAD_OK && jbytes[(size_t)p.job] == payload &&
                        jinc[(size_t)p.job] == p.expect_inc;
        if (ok) {
            row_[(size_t)p.row].block = p.block;
            row_[(size_t)p.row].kind  = (uint8_t)KVRowKind::Selected;
            row_[(size_t)p.row].lru   = ++clock_;
            std::atomic_thread_fence(std::memory_order_release);   /* bytes, then the presence word */
            row_map_[(size_t)p.block] = p.row;
            lru_refresh(p.row);
            ++from_store;
            ++bell_fetches;
            note_ev("bell_fetch", p.block, p.row, 0, 0);
        } else {
            /* fill_row's refusal arms, on the pooled payload: a driver refusal is not a verdict on the
             * bytes (the row stays free and the step retries), a wrong incarnation is a stale extent
             * (refused, never served; under NOMIRROR there is no mirror to fall through to), and any
             * other refusal is absent or a CRC the store refused -- the block is condemned. */
            free_rows_.push_back(p.row);
            if (jrc[(size_t)p.job] == RAD_E_IO) {
                refuse_mark_[(size_t)p.block] = kMarkIo;
                ++io_fail;
            } else if (jrc[(size_t)p.job] == RAD_OK && jbytes[(size_t)p.job] == payload) {
                /* The bell path is where the refusal was otherwise invisible (a counter and no line):
                 * the class is named, and the one-shot line matches fill_row's wording. */
                refuse_mark_[(size_t)p.block] = kMarkStale;
                ++stale_extent;
                static std::atomic<int> saidb{0};
                if (!(saidb.fetch_or(1) & 1))
                    RAD_ERR("nvme kv tier: a store extent for block %d is not the one this tier wrote "
                            "(incarnation %llu, published %llu; doorbell): refused", p.block,
                            (unsigned long long)jinc[(size_t)p.job],
                            (unsigned long long)p.expect_inc);
            } else {
                bad_[(size_t)p.block] = 1;
                ++bad_blocks;
            }
            ++bell_refused;
        }
        e[3] = (uint32_t)(ok ? p.row : -1);
        std::atomic_thread_fence(std::memory_order_release);
        e[2] = p.req;
    }
    return served;
}

/* 16.12. DEBUG (RADIANCE_KV_NVME_CORRUPT): scramble one byte of the block's extent ON THE DEVICE,
 * bypassing the store's writer, so its index CRC no longer matches its bytes -- a real bad block for
 * the read path to find. Caller holds mu_. */
void KVNvmeTier::corrupt_block_extent(int32_t block) {
    const int32_t ext = store_.extent_of((uint64_t)block);
    if (ext < 0 || corrupt_path_.empty()) return;
    const int64_t pitch = store_.pitch();
    void* buf = nullptr;
    if (posix_memalign(&buf, 4096, (size_t)pitch) != 0 || !buf) return;
    const int fd = ::open(corrupt_path_.c_str(), O_RDWR | O_DIRECT);
    if (fd < 0) { std::free(buf); return; }
    const off_t off = (off_t)ext * (off_t)pitch;
    ssize_t got = ::pread(fd, buf, (size_t)pitch, off);
    if (got == (ssize_t)pitch) {
        uint8_t* p = (uint8_t*)buf;
        p[(size_t)block_bytes_ / 2] ^= 0xA5u;
        const ssize_t put = ::pwrite(fd, buf, (size_t)pitch, off);
        if (put == (ssize_t)pitch) ::fsync(fd);
        RAD_ERR("nvme kv tier: DEBUG CORRUPT block %d extent %d on %s (one byte flipped)", block, ext,
                corrupt_path_.c_str());
    }
    ::close(fd);
    std::free(buf);
}

int32_t KVNvmeTier::last_refused_block() const {
    if (!bell_hdr_) return -1;
    std::atomic_thread_fence(std::memory_order_acquire);
    return *(volatile int32_t*)(bell_hdr_ + kBellRefusedOff);
}

int64_t KVNvmeTier::bell_pending() const {
    if (!bell_hdr_) return 0;
    std::atomic_thread_fence(std::memory_order_acquire);
    const volatile uint32_t* const ent = (const volatile uint32_t*)(bell_hdr_ + kBellHeader);
    int64_t n = 0;
    for (int64_t k = 0; k < kBellCap; ++k)
        if (ent[4 * k + 1] != ent[4 * k + 2]) ++n;
    return n;
}

/* THE RING READ BY THE HOST, AT REPORT TIME (review finding #10). WHAT THE RING CARRIES AND WHAT IT
 * DOES NOT: a slot is { block, req, ack, row } -- req != ack is "unanswered", and that is all the
 * entry says. THERE IS NO AGE IN IT: the kernel (libr4d/r4d_kv_resolve.hip) is the entry's only writer
 * and it stamps no clock, so an entry's age CANNOT be read from the ring itself, by the service or by
 * this side. The closest the data allows is the host's own sighting, and that is what this reads: per
 * slot, the req this side FIRST saw unanswered (bell_rep_req_) and when (bell_rep_ns_), aged from
 * there by every later call. That is exact for any request a report has already seen, and 0 on the
 * pass that first sees one -- which is the point the finding needs: with the service thread stopped,
 * the age grows report to report and the count is exact, where bell_timeouts (written only by
 * bell_service) stays at whatever it was. The clearing is by req, not by time: an ack, or a new req
 * in the slot (the kernel rings ack + 1), starts the next request's clock from zero.
 *
 * The whole ring is scanned every call, the same sweep bell_pending() made: a launch's raise of
 * bell_n_ is a lossy read-modify-write, and the unanswered entry a stopped service left is exactly
 * the one a capped scan could miss. 4,096 x 4 volatile word loads, once a report. */
int64_t KVNvmeTier::bell_unanswered(int64_t* oldest_ms) const {
    if (oldest_ms) *oldest_ms = 0;
    if (!bell_hdr_) return 0;
    if ((int64_t)bell_rep_req_.size() < kBellCap || (int64_t)bell_rep_ns_.size() < kBellCap) return 0;
    std::atomic_thread_fence(std::memory_order_acquire);
    const volatile uint32_t* const ent = (const volatile uint32_t*)(bell_hdr_ + kBellHeader);
    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t n = 0, oldest = 0;
    for (int64_t k = 0; k < kBellCap; ++k) {
        const uint32_t req = ent[4 * k + 1], ack = ent[4 * k + 2];   /* req != ack: unanswered */
        if (req == ack) {                    /* answered (or never rung): this request's age is over */
            bell_rep_req_[(size_t)k] = 0;
            bell_rep_ns_[(size_t)k]  = 0;
            continue;
        }
        ++n;
        if (bell_rep_req_[(size_t)k] != req) {
            bell_rep_req_[(size_t)k] = req;
            bell_rep_ns_[(size_t)k]  = now_ns;   /* first seen unanswered: the clock starts here */
            continue;
        }
        const int64_t age = now_ns - bell_rep_ns_[(size_t)k];
        if (age > oldest) oldest = age;
    }
    if (oldest_ms) *oldest_ms = oldest / 1000000;
    return n;
}

bool KVNvmeTier::row_protected(int32_t row) const {
    /* One bit test: the exclusion list's hot-path read (every taker, every victim step). A row outside
     * the plane is not named by anything. */
    if (row < 0 || (size_t)row >= row_.size()) return false;
    const size_t w = (size_t)row >> 6;
    if (w >= prot_.size()) return false;
    return ((prot_[w] >> ((size_t)row & 63)) & 1ull) != 0;
}

int64_t KVNvmeTier::protected_rows() const {
    std::lock_guard<std::mutex> lk(mu_);
    return (int64_t)prot_rows_.size();
}

int64_t KVNvmeTier::stage_protect_rows(int32_t first_row, int64_t n) {
    /* THE PIECE'S DESCRIPTOR (header, AUDIT #1 as an exclusion list). The fill's walk names the run of
     * plane rows one descriptor reads, under mu_, before the descriptor is pushed: from here no taker
     * may lower or re-scatter one of them, and every OTHER row stays available to the floor and to
     * the step's build. A repeat (the same row named by two descriptors) costs one bit test. This
     * row-only form is the tests' and a diagnostic caller's; the FILL uses stage_protect_run(), which
     * verifies the rows are still their blocks' first (a re-scatter between the walk's rowmap read
     * and this call is exactly what rows alone cannot see). */
    if (!open_ || !row_cache_ || n <= 0 || first_row < 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    if ((size_t)first_row >= row_.size()) return 0;
    const int64_t end = std::min<int64_t>((int64_t)first_row + n, (int64_t)row_.size());
    return protect_rows_locked(first_row, end);
}

int64_t KVNvmeTier::stage_protect_run(int32_t first_block, int32_t first_row, int64_t n) {
    /* THE FILL'S REGISTRATION, BY BLOCK (header; the review's finding 2). The fill read rowmap[blk]
     * and built the descriptor outside this lock; the step's build runs on the scheduler's thread and
     * can lower and re-scatter that row in between. A row-index-only set would name the ROW and miss
     * that it holds another block's bytes -- the descriptor would copy the wrong bytes, silently.
     * Verify, under the one lock that every re-scatter needs, that each row of the run is still its
     * block's: the walk's merge only joins consecutive blocks to consecutive rows, so block b maps to
     * row first_row + (b - first_block). A mismatch is REFUSED (nothing named, `prot stale` counted)
     * and the fill fails by name -- never a stale descriptor copied. */
    if (!open_ || !row_cache_ || n <= 0 || first_row < 0 || first_block < 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    if ((size_t)first_row >= row_.size()) return 0;
    const int64_t end = std::min<int64_t>((int64_t)first_row + n, (int64_t)row_.size());
    for (int64_t r = (int64_t)first_row; r < end; ++r) {
        const int64_t b = (int64_t)first_block + (r - (int64_t)first_row);
        if (b >= blocks_ || row_map_[(size_t)b] != (int32_t)r) {
            stage_prot_stale.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }
    }
    return protect_rows_locked(first_row, end);
}

int64_t KVNvmeTier::protect_rows_locked(int32_t first_row, int64_t end) {
    /* The bit sets, once the caller has decided the run may be named (both entries above hold mu_). */
    if ((size_t)((row_.size() + 63) / 64) > prot_.size()) {
        /* Defensive only: open() sizes prot_ to the plane, and the plane never grows. A re-assign zeroes
         * every bit, so the list it indexed is cleared with it. */
        prot_rows_.clear();
        prot_.assign((size_t)((row_.size() + 63) / 64), 0);
    }
    /* A named row is the tier's statement that a piece is in flight: the flag is the ledger's, and the
     * stage's step-boundary release (rad_kv_nvme_stage_hold_live) keys on it. */
    if (!stage_hold_) { stage_hold_ = 1; stage_hold_sets.fetch_add(1, std::memory_order_relaxed); }
    int64_t added = 0;
    for (int64_t r = (int64_t)first_row; r < end; ++r) {
        uint64_t& w = prot_[(size_t)r >> 6];
        const uint64_t bit = 1ull << ((size_t)r & 63);
        if (w & bit) continue;
        w |= bit;
        prot_rows_.push_back((int32_t)r);
        /* THE 0->1 UNLINK (lru_refresh): from here the row is not a victim candidate and the index
         * says so -- victim_row() never walks past a named row, however large the set. */
        lru_refresh((int32_t)r);
        ++added;
    }
    if (added > 0) stage_named_rows.fetch_add(added, std::memory_order_relaxed);
    return added;
}

bool KVNvmeTier::block_protected(int32_t block) const {
    /* evict()'s RAD_E_STATE for a named row is "retry once the piece has landed", not "pinned": this
     * is the caller's way to tell the two apart (the review's finding 13). */
    std::lock_guard<std::mutex> lk(mu_);
    const int32_t r = row_of(block);
    return r >= 0 && row_protected(r);
}

void KVNvmeTier::stage_hold(int on) {
    std::lock_guard<std::mutex> lk(mu_);
    /* Idempotent both ways: the stage names its tier explicitly at every site (there is no
     * thread-local mirror to lose), so a set that is already set and a release with nothing set are
     * both normal -- and only a real transition is counted, which is what keeps the ledger exact.
     * A SET names no row by itself now (stage_protect_rows does that); the RELEASE clears the whole
     * exclusion list -- the only place a bit is ever cleared besides open()/close(). */
    if (on > 0) {
        if (!stage_hold_) { stage_hold_ = 1; stage_hold_sets.fetch_add(1, std::memory_order_relaxed); }
        return;
    }
    if (stage_hold_) {
        stage_hold_ = 0;
        stage_hold_released.fetch_add(1, std::memory_order_relaxed);
    }
    clear_protected_locked();
}

bool KVNvmeTier::stage_hold_live() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stage_hold_ != 0;
}

int KVNvmeTier::block_verdict(int32_t block) const {
    if (!open_ || block < 0 || (int64_t)block >= blocks_) return -1;
    if (bad_[(size_t)block]) return 1;                       /* the bytes were refused (checksum) */
    const int32_t row = row_map_[(size_t)block];
    const int32_t ext = store_.extent_of((uint64_t)block);
    const uint8_t mark = refuse_mark_[(size_t)block];
    /* The live state gates every mark: a mark alone can never name a class the state contradicts
     * (a reused id whose ext_inc_ was zeroed by forget_block fails ext_inc_ != 0). */
    if (mark == kMarkStale && row < 0 && ext >= 0 && ext_inc_[(size_t)block] != 0 &&
        store_.incarnation_of((uint64_t)block) != ext_inc_[(size_t)block]) return 3;
    if (mark == kMarkIo && row < 0 && ext >= 0) return 4;
    if (row < 0 && ext < 0) return 2;                        /* nothing holds it at all */
    return 0;
}

void KVNvmeTier::bell_dump() const {
    if (!bell_hdr_) {
        std::fprintf(stderr, "radiance: kv tier belldbg: no doorbell on this tier (row cache off)\n");
        return;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t n = *(volatile uint32_t*)bell_hdr_;
    const int32_t  refused = *(volatile int32_t*)(bell_hdr_ + kBellRefusedOff);
    const volatile uint32_t* const ent = (const volatile uint32_t*)(bell_hdr_ + kBellHeader);
    int64_t pending = 0;
    int shown = 0;
    for (int64_t k = 0; k < kBellCap; ++k) {
        const uint32_t req = ent[4 * k + 1], ack = ent[4 * k + 2];
        if (req == ack) continue;
        ++pending;
        if (shown < 4) {
            std::fprintf(stderr, "radiance: kv tier belldbg: pending entry %lld block %d req %u ack %u row %d\n",
                         (long long)k, (int)ent[4 * k], req, ack, (int)ent[4 * k + 3]);
            ++shown;
        }
    }
    std::fprintf(stderr, "radiance: kv tier belldbg: hdr n %u refused %d pending %lld of %lld entries; "
                 "service fetches %lld refused %lld retries %lld scans %lld margin %lld; blocks %lld "
                 "bell_scan %lld pass %d; free rows %lld\n",
                 n, (int)refused, (long long)pending, (long long)kBellCap,
                 (long long)bell_fetches.load(), (long long)bell_refused.load(),
                 (long long)bell_retries.load(), (long long)bell_scans.load(),
                 (long long)bell_margin.load(), (long long)blocks_, (long long)bell_scan_, bell_pass_,
                 (long long)([this] { std::lock_guard<std::mutex> lk(mu_); return (int64_t)free_rows_.size(); }()));
}

int KVNvmeTier::hot_step(const HotSet& s, int64_t* fetched, int64_t* missing) {
    if (fetched) *fetched = 0;
    if (missing) *missing = 0;
    if (!open_ || !hot_on_) return RAD_OK;   /* off: S2's path, and nothing here has a row */
    KvProfScope ps_total(KvProf::kHotTotal);
    { KvProfScope ps(KvProf::kDrain); drain(); }
    std::lock_guard<std::mutex> lk(mu_);
    ++hot_epoch_;   /* the call's epoch: the selection diff is the membership statement now */
    int64_t got = 0, miss = 0;

    /* 1. THE GUARD's reuse delay: the rows lowered at the previous step are free only now. A launch
     * that could still have read their old presence words has completed since (the caller's quiesce
     * points are one step apart), so nothing in flight can name them. A row a complete_blocks parked
     * waits for the NEXT complete_blocks instead (AUDIT #8): this call runs twice a step on the served
     * path (issue engine.cpp:1458, commit engine.cpp:2148) and is not a commit boundary, so it must
     * not free what the commit itself parked. */
    { KvProfScope ps(KvProf::kPark); release_stepped(); }

    /* 2. This step's hot set: the selection DIFFED against the previous call's copy, then the sink
     * ids and the MOST RECENT local ids (the feed), then the retries. A member that stays is carried
     * over (pinned from the call that pinned it); the ids that ENTERED are this call's walk; the ids
     * that LEFT are this call's unpins (step 3), found here -- the plane is not scanned. */
    {
    KvProfScope ps_mark(KvProf::kMark);
    hot_ids_.clear();
    hot_departed_.clear();
    hot_feed_.clear();
    int64_t entered = 0;   /* the ids that entered the set at this call (0 -> 1) */
    const bool diff = !hot_.prefetch && s.sel && s.n_sel > 0 && sel_prev_n_ == (int64_t)s.n_sel &&
                      (int64_t)sel_prev_.size() == (int64_t)s.n_sel;
    if (diff) {
        /* THE DIFF: every entry compared against the previous call's copy, only the changed ones
         * acted on. `hot_ref_` makes membership counted, so an id leaves the set only when its last
         * entry changes away (an id is named by at most one entry per layer). */
        const int32_t* cur = s.sel;
        int32_t* prev = sel_prev_.data();
        for (int64_t i = 0; i < s.n_sel; ++i) {
            const int32_t b = cur[i];
            const int32_t o = prev[i];
            if (b == o) continue;
            prev[i] = b;
            if (o >= 0 && (int64_t)o < blocks_) {
                if (--hot_ref_[(size_t)o] == 0) { --hot_members_; hot_departed_.push_back(o); }
            }
            if (b >= 0 && (int64_t)b < blocks_) {
                if (hot_ref_[(size_t)b]++ == 0) {
                    ++hot_members_;
                    ++entered;
                    hot_ids_.push_back(b);
                    hot_dirty_[(size_t)b] = 0;   /* acted on now: its retry is done */
                }
            }
        }
    } else {
        /* A REBUILD: the first call, a prefetch call, or a selection whose length changed. Leave
         * every id of the previous selection, then take this one whole (the parent's walk). */
        for (int64_t i = 0; i < sel_prev_n_; ++i) {
            const int32_t o = sel_prev_[(size_t)i];
            if (o >= 0 && (int64_t)o < blocks_ && --hot_ref_[(size_t)o] == 0) {
                --hot_members_;
                hot_departed_.push_back(o);
            }
        }
        const int64_t n = s.sel && s.n_sel > 0 ? s.n_sel : 0;
        if (n > 0) {
            sel_prev_.assign(s.sel, s.sel + n);
            sel_prev_n_ = n;
            for (int64_t i = 0; i < n; ++i) {
                const int32_t b = s.sel[i];
                if (b >= 0 && (int64_t)b < blocks_ && hot_ref_[(size_t)b]++ == 0) {
                    ++hot_members_;
                    ++entered;
                    hot_ids_.push_back(b);
                    hot_dirty_[(size_t)b] = 0;   /* acted on now: its retry is done */
                }
            }
        } else {
            sel_prev_.clear();
            sel_prev_n_ = 0;
        }
    }
    /* S4's block-table feed has already taken every sequence's sink and the last cfg.local COMPLETE
     * blocks of every sequence, so its lists are pinned whole; a caller that states one list gets
     * the head (sink) / tail (local) by the configured counts. A feed id is acted on every call
     * (it is the caller's own statement of need) and is never unpinned while it is fed. */
    auto feed = [&](const int32_t* ids, int64_t n, int64_t limit, bool newest) {
        if (!ids || n <= 0 || limit == 0) return;
        if (limit < 0 || limit > n) limit = n;
        const int64_t first = newest ? n - limit : 0;
        for (int64_t k = 0; k < limit; ++k) {
            const int32_t b = ids[first + k];
            if (b < 0 || (int64_t)b >= blocks_) continue;
            bool seen = false;
            for (int32_t f : hot_feed_) if (f == b) { seen = true; break; }
            if (seen) continue;
            hot_feed_.push_back(b);
            hot_ids_.push_back(b);
            hot_dirty_[(size_t)b] = 0;   /* acted on now: its retry is done */
        }
    };
    feed(s.sink, s.n_sink, s.sink_per_seq ? -1 : hot_.sink, false);
    feed(s.local, s.n_local, s.local_per_seq ? -1 : hot_.local, true);
    /* A FEED ID THAT LEAVES THE FEED is unpinned with the departed ones (step 3 skips it when it
     * re-entered, is still a member, or is fed again). */
    for (int32_t b : hot_feed_prev_) {
        bool now = false;
        for (int32_t f : hot_feed_) if (f == b) { now = true; break; }
        if (!now) hot_departed_.push_back(b);
    }
    hot_feed_prev_ = hot_feed_;
    /* THE RETRIES: an id whose row was taken back (or never placed) since it entered. */
    for (int32_t b : hot_dirty_ids_) {
        if (!hot_dirty_[(size_t)b]) continue;      /* already acted on at this call (entered / fed) */
        hot_dirty_[(size_t)b] = 0;
        if (hot_ref_[(size_t)b] == 0) continue;    /* no longer a member (the feed added its own) */
        hot_ids_.push_back(b);
    }
    hot_dirty_ids_.clear();
    if (kvprof().on) {
        kvprof().ids_sum.fetch_add((int64_t)hot_ids_.size(), std::memory_order_relaxed);
        const int64_t m = (int64_t)s.n_sink + (int64_t)s.n_local + (int64_t)s.n_sel;
        kvprof().mark_n.fetch_add(m, std::memory_order_relaxed);
        int64_t mx = kvprof().ids_max.load(std::memory_order_relaxed);
        while ((int64_t)hot_ids_.size() > mx &&
               !kvprof().ids_max.compare_exchange_weak(mx, (int64_t)hot_ids_.size())) {}
    }
    /* THE CARRY-OVER's count: the members this call did not have to enter (an id that entered is
     * acted on; a member the diff left alone is carried). The retries are members too and are
     * counted here with them. */
    {
        const int64_t carried_now = hot_members_ - entered;
        if (carried_now > 0) hot_carried.fetch_add(carried_now);
    }
    }

    /* 3. The rows whose id LEFT the set go back to the LRU: unpinned, Selected, its stamp kept, so
     * the oldest of them is the first victim. (THE DIFF names them: only an id whose last entry
     * changed away is here, so the plane is never scanned. An id that re-entered in the same call,
     * or one the feed still names, keeps its row. A pin the CALLER took is left alone.) */
    {
    KvProfScope ps_unpin(KvProf::kUnpin);
    if (kvprof().on) kvprof().rows_seen.fetch_add((int64_t)hot_departed_.size(), std::memory_order_relaxed);
    for (int32_t b : hot_departed_) {
        if (b < 0 || (int64_t)b >= blocks_) continue;
        if (hot_ref_[(size_t)b] != 0) continue;          /* re-entered in the same call */
        bool fed = false;
        for (int32_t f : hot_feed_) if (f == b) { fed = true; break; }
        if (fed) continue;                                /* the feed still names it */
        const int32_t r = row_map_[(size_t)b];
        if (r < 0) continue;
        KVNvmeRow& x = row_[(size_t)r];
        if (x.kind != (uint8_t)KVRowKind::Pinned) continue;
        x.pinned = 0;
        x.kind   = (uint8_t)KVRowKind::Selected;
        lru_refresh(r);
        note_ev("hot_unpin", b, r, 0, 0);
        ++hot_unpins;
    }
    }

    /* 4. The prefetch: the caller's prediction for the next step into FREE rows, unpinned and marked
     * Prefetched, so a prediction that is not read is simply dropped (never a correctness problem:
     * the row holds the mirror's or the store's CRC-checked bytes). It never evicts, and it never
     * takes a row the hot set still needs: the rows left over after every hot id without one has its
     * claim are the most it may fill. Running before the pins are taken is deliberate -- a prefetched
     * row then carries the earlier stamp of the step, so an unused prediction is the LRU's first
     * candidate rather than a selection row. A payload the store refuses is skipped here and reported
     * by the step that actually reads the block. */
    {
    KvProfScope ps_pre(KvProf::kPre);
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
            if (!is_final(b) || free_pending(b)) {   /* a pending-free id is never adopted */
                if (free_pending(b)) ++defer_skipped;   /* an adoption attempt: the gate refused it */
                continue;                            /* a partial block is never copied (incarnation) */
            }
            const int32_t r = choose_row(b);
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
    }

    /* 5. The hot set's rows and pins. A hot id already in a row (the prefetch above may have just
     * put it there: that is a prefetch hit) is pinned where it is; one without a row is filled now
     * from the store (CRC checked) or the mirror -- the same bytes the resolve would have read. */
    int rc = RAD_OK;
    /* THE PLANE'S ONE ANSWER (14.12., the s3wo2-m32ax 29-30 s decode step). victim_row() was a scan
     * of the WHOLE plane for the least recently used unpinned row, and it ran once for EVERY hot id
     * that had no row -- 10^5 misses a step on a full plane is 10^5 x rows_ comparisons, i.e. 10-30 s
     * of host time with the card idle (the counters: `lru evictions 0` -- every row pinned, so every
     * one of those scans found nothing -- and the fetch driver's fills at 0). d93b90b6 cached that
     * answer for the rest of the call: once this call's scan has found no victim, NOTHING later in
     * the call can make one appear (the loop only pins rows and fills free ones, and a lowered row is
     * re-handed no earlier than the next call -- THE GUARD). THE LRU INDEX (this commit) keeps the
     * latch -- it costs one branch -- but the answer itself is now the candidate heap's front, O(1),
     * so even the first call of a step does not walk the plane. The counters are unchanged
     * (hot_missing / miss still count every miss). */
    bool no_victim = false;
    KvProfScope ps_step5(KvProf::kStep5);
    if (pool_ && pool_->enabled() && hot_ids_.size() > 1) {
        /* THE SET'S EXTENTS ON THE POOL'S READERS (14.12.): the loop below pays one O_DIRECT read
         * latency after another on the step thread (a cold set is thousands of extents and the drive
         * is idle between them), while the tier has had an 8-reader pool since S5 -- the fetch
         * driver's ensure_ids() uses it, and the hot policy's step did not: the pool's counters read
         * `0 batches, 0 reads` in every cell of this form (s3wo2fx4: from store 3,650,312). The
         * pooled arm is the same step: the reservations run here in hot-set order exactly as the
         * loop's choose_row / victim_row / lower_row do, the reads run on the pool's readers, the
         * publication runs in hot-set order -- the same rows, the same clock stamps, the same
         * counters and the same error at the same position (hot_fill_pooled). */
        rc = hot_fill_pooled(&got, &miss);
        if (fetched) *fetched = got;
        if (missing) *missing = miss;
        return rc;
    }
    for (int32_t b : hot_ids_) {
        if (bad_[(size_t)b]) { rc = RAD_E_STATE; break; }   /* the step must refuse it, as with ensure() */
        /* A hot id whose bytes are not final yet (a sequence's tail) has no row and is served by
         * the mirror: `not_final` counts it, exactly as ensure() does, and it is NOT an `absent`
         * miss -- absent is a FINAL block with neither row nor extent. S4-DEFER2 adds the pending
         * free (the same answer ensure() gives); the gate is ahead of the `have >= 0` arm so a
         * pending id cannot be re-pinned through a row either -- this loop PINS the row it fills. */
        if (!is_final(b) || free_pending(b)) {
            if (free_pending(b)) ++defer_skipped;
            ++not_final;
            ++hot_missing;
            ++miss;
            hot_invalidate(b);   /* no row: the next call acts on it again */
            continue;
        }
        const int32_t have = row_map_[(size_t)b];
        if (have >= 0) {
            KVNvmeRow& r = row_[have];
            r.lru = ++clock_;
            if (r.kind == (uint8_t)KVRowKind::Prefetched) ++prefetch_hit;
            r.kind = (uint8_t)KVRowKind::Pinned;
            if (!r.pinned) { r.pinned = 1; ++hot_pins; }
            lru_refresh(have);
            continue;
        }
        int32_t r = choose_row(b);
        if (r < 0) {
            /* No free row: take the LRU's oldest, which is a row of an EARLIER hot set and, by THE
             * GUARD, is re-handed only at the next step -- so this hot id has no row this step and is
             * served by S2's path (the store or the mirror). Not an error: ensure() keeps its
             * RAD_E_NOMEM for a caller that wants the plane's state, and the policy's answer to a
             * full plane is "read the mirror", never "rewrite a row a launch may name". */
            if (no_victim) { ++hot_missing; ++miss; hot_invalidate(b); continue; }   /* this call's scan already answered */
            /* A row a built-but-uncopied piece names is not a victim (17.12., THE EXCLUSION LIST):
             * it is out of the LRU index altogether, so victim_row() answers the coldest row the
             * piece does NOT name -- the whole plane is the policy's again, not only the free pool,
             * and a piece's own rows are the only ones it loses. The call that found none is counted
             * there. */
            r = victim_row();
            if (r < 0) { no_victim = true; ++hot_missing; ++miss; hot_invalidate(b); continue; }   /* every row is pinned: over capacity */
            lower_row(r);
            ++hot_evictions;
            ++hot_missing;
            ++miss;
            hot_invalidate(b);   /* no row this step: the next call acts on it again */
            continue;
        }
        int64_t f = 0;
        const int frc = fill_row(r, b, &f);
        if (frc != RAD_OK) {
            free_rows_.push_back(r);
            if (frc == RAD_E_STATE) { rc = RAD_E_STATE; break; }
            hot_invalidate(b);
            continue;   /* RAD_E_IO: the driver refused; the block keeps no row and the step retries */
        }
        row_[(size_t)r].pinned = 1;
        row_[(size_t)r].kind   = (uint8_t)KVRowKind::Pinned;
        lru_refresh(r);
        ++hot_pins;
        got += f;
    }

    if (fetched) *fetched = got;
    if (missing) *missing = miss;
    return rc;
}

/* hot_step()'s step 5 on the read pool: THE SAME RESERVATIONS, THE READS IN PARALLEL, THE SAME
 * PUBLICATION. The sequential loop reserves a row and reads its extent in one iteration; the read is
 * the only part that waits on the drive, and a step's set is thousands of extents, so the loop pays
 * one O_DIRECT latency after another with the queue almost empty. Here the reservations run on the
 * step thread in hot-set order exactly as the loop's choose_row / victim_row / lower_row do (same
 * free stack, same LRU index, so every fill gets the row it would have got), phase B reads every
 * extent on the pool's readers into the row it was reserved for, and phase C publishes in hot-set
 * order -- the same rows, the same ++clock_ stamps in the same order, the same counters, and the same
 * error at the same position. The bytes are KVNvmeStore::read()'s (index validation and CRC
 * unchanged): an absent, torn or foreign extent is refused, never served.
 *
 * The one thing a batch cannot reproduce is a hard failure's effect on the reservations made after
 * it: those rows are taken from the free stack in phase A and given back in phase C, so the plane's
 * rows, presence words and counters are the sequential ones, and only the free stack's order can
 * differ (the loop would have reused the failing id's row for the next id; every measured cell of
 * this form has read failures 0: bad 0, absent 0, io_fail 0, stale 0). */
int KVNvmeTier::hot_fill_pooled(int64_t* fetched, int64_t* missing) {
    if (fetched) *fetched = 0;
    if (missing) *missing = 0;

    /* One plan entry a hot id, in the hot set's (pin) order. `row` is the row the entry holds or
     * publishes; the three miss arms name none. */
    /* ActSkipPending: S4-DEFER2's skip -- the same reason as the fetch plan's value, for the same
     * place (the counters are taken in phase C, in plan order). */
    enum Act : uint8_t { ActHit = 0, ActSkip = 1, ActDefer = 2, ActLower = 3, ActMirror = 4, ActExt = 5,
                         ActSkipPending = 6 };
    struct Plan {
        Act      act;
        int32_t  block;
        int32_t  row;
        int32_t  job;     /* ActExt: the index into jobs; else -1 */
        uint64_t inc;     /* ActExt: ext_inc_ at reserve (the read must validate this one) */
        uint64_t stamp;   /* every publishing entry: its ++clock_ at its position in the hot set */
        uint8_t  was_unpinned;   /* ActHit: the pin this entry took was not there yet (its hot_pins) */
        uint8_t  was_pref;       /* ActHit: the row was a prefetched one (its prefetch_hit) */
    };
    std::vector<Plan> plan;
    plan.reserve(hot_ids_.size());
    std::vector<KVDirectReadPool::Job> jobs;
    jobs.reserve(hot_ids_.size());

    int rc = RAD_OK;

    /* PHASE A -- the reservations, in hot-set order. The hits are the loop's own body, applied here
     * and now: a row a hit names is PINNED at its position (a later id's victim search must not take
     * it, and with the publication deferred it would) and it takes its ++clock_ stamp. A reserved
     * fill row is out of the free stack and still has no block, so it is neither a free row nor a
     * candidate of the LRU: the later chooses and victims are the loop's own. Every publishing
     * entry's stamp is taken here, in plan order, so the clock sequence is the loop's. */
    bool no_victim = false;
    {
    KvProfScope ps_pha(KvProf::kPhA);
    for (int32_t b : hot_ids_) {
        if (bad_[(size_t)b]) { rc = RAD_E_STATE; break; }   /* the step must refuse it: nothing after it is reserved */
        /* S4-DEFER2: the pooled hot arm is the loop's own reservation walk (the served form), so it
         * gates the pending free at the loop's place -- ahead of `have`, before anything is pinned. */
        if (!is_final(b) || free_pending(b)) {
            plan.push_back(Plan{free_pending(b) ? ActSkipPending : ActSkip, b, -1, -1, 0, 0, 0, 0});
            continue;
        }
        const int32_t have = row_map_[(size_t)b];
        if (have >= 0) {
            KVNvmeRow& r = row_[(size_t)have];
            Plan hp{ActHit, b, have, -1, 0, ++clock_, 0, 0};
            r.lru = hp.stamp;
            hp.was_pref     = r.kind == (uint8_t)KVRowKind::Prefetched ? 1 : 0;
            r.kind          = (uint8_t)KVRowKind::Pinned;
            hp.was_unpinned = r.pinned ? 0 : 1;
            r.pinned        = 1;
            lru_refresh(have);
            plan.push_back(hp);
            continue;
        }
        /* The policy's pooled fill is a read path of its own: the mark is cleared at the attempt's
         * start (the hits above are no read), so a stale class can never outlive its read. */
        refuse_mark_[(size_t)b] = 0;
        int32_t r = choose_row(b);
        if (r < 0) {
            /* The loop's full-plane arms (the plane's one answer: the no_victim latch, then the
             * LRU's front). A lowered row is parked, so the hot id has no row this step. */
            if (no_victim) { plan.push_back(Plan{ActDefer, b, -1, -1, 0, 0, 0, 0}); continue; }
            /* THE EXCLUSION LIST (17.12.): a row a built piece names is out of the LRU index, so the
             * policy's victim is never one -- exactly as the sequential loop's. */
            r = victim_row();
            if (r < 0) { no_victim = true; plan.push_back(Plan{ActDefer, b, -1, -1, 0, 0, 0, 0}); continue; }
            lower_row(r);
            plan.push_back(Plan{ActLower, b, -1, -1, 0, 0, 0, 0});
            continue;
        }
        /* The store's extent, if there is one, is read on the pool; without one the entry is
         * fill_row()'s mirror arm (no I/O, and both arms publish in phase C with the stamp their
         * position took). */
        const int32_t ext = store_.extent_of((uint64_t)b);
        if (ext >= 0) {
            const int32_t job = (int32_t)jobs.size();
            jobs.push_back(KVDirectReadPool::Job{ext, (uint64_t)b, r, b});
            plan.push_back(Plan{ActExt, b, r, job, ext_inc_[(size_t)b], ++clock_, 0, 0});
        } else {
            plan.push_back(Plan{ActMirror, b, r, -1, 0, ++clock_, 0, 0});
        }
    }
    }

    /* PHASE B -- every extent on the pool, each scattered into the row it was reserved (one job a
     * row, and no map names a row until phase C publishes it: the workers' writes race nothing). A
     * batch of one is still a reader's read; an empty batch is no call at all. */
    std::vector<int>      jrc;
    std::vector<int64_t>  jbytes;
    std::vector<uint64_t> jinc;
    if (!jobs.empty()) {
        KvProfScope ps_phb(KvProf::kPhB);
        jrc.assign(jobs.size(), RAD_E_STATE);
        jbytes.assign(jobs.size(), 0);
        jinc.assign(jobs.size(), 0);
        const KVDirectReadPool::Scatter scatter =
            [this](int32_t row, const uint8_t* payload, int64_t /*bytes*/) { scatter_row(row, payload); };
        pool_->run(jobs.data(), (int64_t)jobs.size(), scatter, jrc.data(), jbytes.data(), jinc.data());
        pool_batches.fetch_add(1, std::memory_order_relaxed);
    }

    /* PHASE C -- the publication, in plan order: the sequential loop's body with the bytes the pool
     * already read, stopping where the loop stops. */
    const int64_t payload = block_bytes_ * n_layers_;
    int64_t got = 0, miss = 0;
    bool hard = false;              /* a failure that stops the step (the loop's break) */
    size_t fail_at = plan.size();   /* the plan index it stopped at */
    KvProfScope ps_phc(KvProf::kPhC);
    for (size_t k = 0; k < plan.size() && !hard; ++k) {
        const Plan& p = plan[k];
        switch (p.act) {
        case ActSkipPending:
            ++defer_skipped;   /* S4-DEFER2: the loop's arm charges it before the same triplet */
            /* fall through */
        case ActSkip:
            ++not_final;
            ++hot_missing;
            ++miss;
            hot_invalidate(p.block);   /* not final yet: the next call acts on it again */
            continue;
        case ActDefer:
            ++hot_missing;
            ++miss;
            hot_invalidate(p.block);   /* no row this step: the next call acts on it again */
            continue;
        case ActLower:
            ++hot_evictions;
            ++hot_missing;
            ++miss;
            hot_invalidate(p.block);   /* the plane gave no row: the next call acts on it again */
            continue;
        case ActHit:
            /* The row is pinned and stamped (phase A, in its place); the hit's counters are taken
             * here, in plan order, so a hard error earlier in the set leaves them where the loop
             * does. */
            if (p.was_pref) ++prefetch_hit;
            if (p.was_unpinned) ++hot_pins;
            continue;
        case ActMirror: {
            /* fill_row()'s no-extent arm: under NOMIRROR a FINAL block with no extent is `absent`
             * (the row is given back and the step refused); otherwise the mirror's bytes are the
             * row's, and the row is pinned as the loop pins a filled one. */
            if (nomirror_ || mirror_ph_ || !mirror_ || layer_stride_ <= 0) {   /* B3: the placeholder is no source */
                free_rows_.push_back(p.row);
                if (nomirror_) ++absent;
                rc = RAD_E_STATE;
                hard = true;
                fail_at = k;
                continue;
            }
            for (int64_t l = 0; l < n_layers_; ++l) {
                const uint8_t* src = mirror_ + l * layer_stride_ + (int64_t)p.block * block_bytes_;
                uint8_t* dst = plane_layer(l);
                if (dst) std::memcpy(dst + (int64_t)p.row * block_bytes_, src, (size_t)block_bytes_);
            }
            row_[(size_t)p.row].block = p.block;
            row_[(size_t)p.row].kind  = (uint8_t)KVRowKind::Selected;
            row_[(size_t)p.row].lru   = p.stamp;
            std::atomic_thread_fence(std::memory_order_release);
            row_map_[(size_t)p.block] = p.row;
            lru_refresh(p.row);
            ++from_mirror;
            ++got;
            row_[(size_t)p.row].pinned = 1;
            row_[(size_t)p.row].kind   = (uint8_t)KVRowKind::Pinned;
            lru_refresh(p.row);
            ++hot_pins;
            continue;
        }
        case ActExt: {
            /* fill_row()'s extent arm on the payload the pool scattered into the row: THE READ
             * INVARIANT (the extent must be the one this tier published) and THE VERIFY AUDIT (the
             * payload must be the mirror's current bytes) are the same two checks, in the same order. */
            bool stale = false, vfail = false;
            if (jrc[(size_t)p.job] == RAD_OK && jbytes[(size_t)p.job] == payload) {
                stale = jinc[(size_t)p.job] != p.inc;
                if (!stale && verify_ && mirror_ && layer_stride_ > 0) {
                    for (int64_t l = 0; l < n_layers_ && !vfail; ++l) {
                        const uint8_t* m = mirror_ + l * layer_stride_ + (int64_t)p.block * block_bytes_;
                        const uint8_t* rr = plane_layer(l);
                        if (!rr) continue;
                        const uint8_t* rowp = rr + (int64_t)p.row * block_bytes_;
                        for (int64_t j = 0; j < block_bytes_; ++j)
                            if (rowp[j] != m[j]) {
                                vfail = true;
                                static std::atomic<int> saidv{0};
                                if (!(saidv.fetch_or(1) & 1))
                                    RAD_ERR("nvme kv tier VERIFY: block %d's store extent differs from the "
                                            "mirror at layer %lld byte %lld (hot step, pooled fill): the write "
                                            "captured bytes that were not the block's final ones; serving the mirror",
                                            p.block, (long long)l, (long long)j);
                                break;
                            }
                    }
                }
                if (stale) {
                    static std::atomic<int> saids{0};
                    if (!(saids.fetch_or(1) & 1))
                        RAD_ERR("nvme kv tier: a store extent for block %d is not the one this tier wrote "
                                "(incarnation %llu, published %llu; hot step, pooled fill): refused, the mirror serves it",
                                p.block, (unsigned long long)jinc[(size_t)p.job], (unsigned long long)p.inc);
                }
            }
            const bool read_ok = jrc[(size_t)p.job] == RAD_OK && jbytes[(size_t)p.job] == payload;
            if (read_ok && !stale && !vfail) {
                row_[(size_t)p.row].block = p.block;
                row_[(size_t)p.row].kind  = (uint8_t)KVRowKind::Selected;
                row_[(size_t)p.row].lru   = p.stamp;
                std::atomic_thread_fence(std::memory_order_release);
                row_map_[(size_t)p.block] = p.row;
                lru_refresh(p.row);
                ++from_store;
                ++got;
                ++pool_fetched;
                row_[(size_t)p.row].pinned = 1;
                row_[(size_t)p.row].kind   = (uint8_t)KVRowKind::Pinned;
                lru_refresh(p.row);
                ++hot_pins;
                continue;
            }
            if (read_ok) {
                /* Refused by the invariant / the audit: the row holds the store's payload and the
                 * mirror's current bytes replace it (fill_row's fall-through), or -- with no source
                 * at all -- the row is given back and the step refused. */
                ++stale_extent;
                if (vfail) ++verify_fail;
                hot_invalidate(p.block);   /* no row kept: the next call acts on it again */
                if (mirror_ph_ || !mirror_ || layer_stride_ <= 0) {   /* B3: the placeholder is no source */
                    /* Named as fill_row names it; the mark takes the stale arm only (a VERIFY-only
                     * refusal is not a stale read). */
                    if (stale) refuse_mark_[(size_t)p.block] = kMarkStale;
                    free_rows_.push_back(p.row);
                    rc = RAD_E_STATE;
                    hard = true;
                    fail_at = k;
                    continue;
                }
                for (int64_t l = 0; l < n_layers_; ++l) {
                    const uint8_t* src = mirror_ + l * layer_stride_ + (int64_t)p.block * block_bytes_;
                    uint8_t* dst = plane_layer(l);
                    if (dst) std::memcpy(dst + (int64_t)p.row * block_bytes_, src, (size_t)block_bytes_);
                }
                row_[(size_t)p.row].block = p.block;
                row_[(size_t)p.row].kind  = (uint8_t)KVRowKind::Selected;
                row_[(size_t)p.row].lru   = p.stamp;
                std::atomic_thread_fence(std::memory_order_release);
                row_map_[(size_t)p.block] = p.row;
                lru_refresh(p.row);
                ++from_mirror;
                ++got;
                row_[(size_t)p.row].pinned = 1;
                row_[(size_t)p.row].kind   = (uint8_t)KVRowKind::Pinned;
                lru_refresh(p.row);
                ++hot_pins;
                continue;
            }
            if (jrc[(size_t)p.job] == RAD_E_IO) {
                /* The driver refused the transfer: no verdict on the bytes; the row goes back and the
                 * step retries (the loop's RAD_E_IO arm). */
                free_rows_.push_back(p.row);
                refuse_mark_[(size_t)p.block] = kMarkIo;
                ++io_fail;
                hot_invalidate(p.block);
                rc = RAD_E_IO;
                hard = true;
                fail_at = k;
                continue;
            }
            /* RAD_E_STATE: absent, or a payload the store's CRC refused -- marked bad, as fill_row
             * does for a real read, and the step fails by name. */
            free_rows_.push_back(p.row);
            hot_invalidate(p.block);
            bad_[(size_t)p.block] = 1;
            ++bad_blocks;
            rc = RAD_E_STATE;
            hard = true;
            fail_at = k;
            continue;
        }
        }
    }
    if (kvprof().on) {
        int64_t hit = 0, skip = 0, def = 0, low = 0, fill = 0, mir = 0;
        for (const Plan& p : plan) switch (p.act) {
            case ActHit: ++hit; break; case ActSkip: ++skip; break; case ActSkipPending: ++skip; break;
            case ActDefer: ++def; break;
            case ActLower: ++low; break; case ActExt: ++fill; break; case ActMirror: ++mir; break; }
        kvprof().h_hit.fetch_add(hit, std::memory_order_relaxed);
        kvprof().h_skip.fetch_add(skip, std::memory_order_relaxed);
        kvprof().h_defer.fetch_add(def, std::memory_order_relaxed);
        kvprof().h_lower.fetch_add(low, std::memory_order_relaxed);
        kvprof().h_fill.fetch_add(fill, std::memory_order_relaxed);
        kvprof().h_mirror.fetch_add(mir, std::memory_order_relaxed);
    }

    /* A row a plan reserved after the failure was never published:
     * took it), in descending plan order -- the rows left the free stack in plan order, so this puts
     * them back where the loop's free stack would have them. */
    if (hard) {
        for (size_t k = plan.size(); k-- > fail_at + 1; ) {
            const Plan& p = plan[k];
            if (p.act == ActMirror || p.act == ActExt) free_rows_.push_back(p.row);
        }
    }

    if (fetched) *fetched = got;
    if (missing) *missing = miss;
    return rc;
}

std::string KVNvmeTier::report() const {
    char b[2048];
    std::snprintf(b, sizeof(b),
                  "nvme kv tier: [%s] %lld rows x %lld B (%lld layers, %lld B a block), id space %lld, "
                  "%lld extents of %lld B%s; hits %lld, from store %lld, from mirror %lld, evictions %lld, "
                  "write-backs %lld, completed %lld (failed %lld), partials %lld, rows %lld, forgotten %lld, not final %lld, "
                  "stale extent %lld, VERIFY fail %lld, bad %lld, absent %lld, io_fail %lld (a read), "
                  "write io_fail %lld, fills failed %lld, "
                  "plane full %lld, settle refused %lld, prefix walked %lld (unbacked %lld)",
                  path_.c_str(),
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
                  (long long)io_fail.load(), (long long)io_fail_write.load(),
                  (long long)fills_failed.load(),
                  (long long)rows_full.load(),
                  (long long)settle_refused.load(),
                  (long long)prefix_checked.load(), (long long)prefix_unbacked.load());
    std::string out(b);
    if (row_cache_) {
        /* THE DOORBELL WITHOUT THE SERVICE (review finding #10): the count and the age are read HERE,
         * from the ring and this side's own first-seen table (bell_unanswered), never from the service
         * pass -- a thread that stopped still leaves an exact count and an age that grows report to
         * report, where bell_timeouts (kept, and written only by bell_service) cannot move. The age is
         * the host's observation (the ring has no timestamp), so the bound it is read against is
         * printed beside it. */
        int64_t bell_oldest_ms = 0;
        const int64_t bell_waiting = bell_unanswered(&bell_oldest_ms);
        const int64_t bell_bound_ms = bell_timeout_ns_ / 1000000;
        std::snprintf(b, sizeof(b),
                      "\nnvme kv tier cache: [%s] reserve %lld rows (%lld free, %lld kept for the doorbell, "
                      "%lld kept for the fill), "
                      "lowered %lld, %lld build row(s) from parked, %lld lowered live, hits %lld, "
                      "doorbell %lld fetched (%lld refused, %lld retried, %lld timed out, %lld scans; %lld from the "
                      "margin), bell unanswered %lld, oldest %lld ms (bound %lld ms), "
                      "%lld lowering(s) kept (no store copy), reserve taken by the fetch %lld "
                      "(%lld empty takes), reserve topped up by lowering %lld, service %s (%lld a pass)",
                      path_.c_str(),
                      (long long)row_reserve_,
                      (long long)([this] {
                          std::lock_guard<std::mutex> lk(mu_);
                          return (int64_t)free_rows_.size();
                      }()),
                      (long long)([this] {
                          std::lock_guard<std::mutex> lk(mu_);
                          return (int64_t)(bell_ready_.size() + bell_next_.size());
                      }()),
                      (long long)([this] {
                          std::lock_guard<std::mutex> lk(mu_);
                          return (int64_t)(fill_ready_.size() + fill_next_.size());
                      }()),
                      (long long)cache_evictions.load(),
                      (long long)build_from_parked.load(),
                      (long long)build_from_live.load(),
                      (long long)cache_hits.load(),
                      (long long)bell_fetches.load(),
                      (long long)bell_refused.load(), (long long)bell_retries.load(),
                      (long long)bell_timeouts.load(),
                      (long long)bell_scans.load(), (long long)bell_margin.load(),
                      (long long)bell_waiting, (long long)bell_oldest_ms, (long long)bell_bound_ms,
                      (long long)lower_kept.load(),
                      (long long)reserve_takes_fetch.load(), (long long)reserve_empty.load(),
                      (long long)reserve_topup_lower.load(),
                      (pool_ && pool_->enabled() && bell_batch_ > 0) ? "pooled" : "sequential",
                      (long long)(bell_batch_ > 0 ? bell_batch_ : 16));
        std::snprintf(b + std::strlen(b), sizeof(b) - std::strlen(b),
                      "\nstage hold [%s] %s, floor calls denied %lld, piece rows lowered %lld (must be 0), "
                      "hold set %lld, hold released %lld, %lld row(s) named by a built piece (%lld row(s) "
                      "skipped, %lld take(s) refused, %lld kept parked), %lld stale registration(s) "
                      "(must be 0), %lld build/piece overlap(s) (defined: the written tail a piece stages)",
                      path_.c_str(),
                      stage_hold_ ? "held" : "open",
                      (long long)stage_hold_denied.load(),
                      (long long)stage_named_lowered.load(),
                      (long long)stage_hold_sets.load(),
                      (long long)stage_hold_released.load(),
                      (long long)([this] {
                          std::lock_guard<std::mutex> lk(mu_);
                          return (int64_t)prot_rows_.size();
                      }()),
                      (long long)stage_prot_skipped.load(),
                      (long long)stage_prot_refused.load(),
                      (long long)stage_park_kept.load(),
                      (long long)stage_prot_stale.load(),
                      (long long)stage_prot_overlap.load());
        out += b;
        /* S3-P: a staged pass's fill -- the rows it re-adopted from the parked list and the ones it
         * took back inside the pass (each is one CRC-checked re-fetch for a later layer); the riding
         * share's own count is the parked rows a STAGED RIDING pass's fill took (the window shut). */
        std::snprintf(b, sizeof(b),
                      "\nnvme kv tier stage: [%s] window %s, %lld row(s) re-adopted, %lld returned in-pass "
                      "(%lld kept: no store copy), %lld from the riding share, %lld from the fill's margin, "
                      "%lld riding pass(es), %lld from the live scan, %lld freed by the reserve, "
                      "%lld re-adopt(s) refused (free pending)",
                      path_.c_str(),
                      stage_pass_.load() ? "open" : "shut",
                      (long long)stage_readopts.load(), (long long)stage_returns.load(),
                      (long long)stage_kept.load(), (long long)stage_ride_takes.load(),
                      (long long)fill_margin.load(), (long long)ride_opens.load(),
                      (long long)stage_live_takes.load(), (long long)stage_freed.load(),
                      (long long)defer_adopt_refused.load());
        out += b;
    }
    /* AUDIT #8: its own line, inside no other block, so a cell reads the held count without the
     * cache's line being armed (and the cache/store lines stay editable on their own). It carries the
     * store path like every other line (g5's identity rule: nvmetier_report prints one line per
     * (group, rank) tier and the path is the only rank identity a cell has). */
    std::snprintf(b, sizeof(b),
                  "\nrow pool: [%s] re-armed %lld row(s) (pinned here), %lld stale word(s) cleared; "
                  "release held to the next commit %lld row(s)",
                  path_.c_str(),
                  (long long)rearm_pinned.load(), (long long)rearm_stale.load(),
                  (long long)park_held.load());
    out += b;
    if (store_.enabled()) {
        /* THE STORE'S OWN VERDICT, IN EVERY MODE (14.12.): a completion whose claim moved (`stale`),
         * a driver refusal (`failed`), a completion refused at publish because the id's incarnation
         * ended under it (`settle refused`), the extents the ring had to take back, and a read the
         * store refused -- `absent` (no entry names it, or it is not resident) apart from `CRC
         * refused` (the bytes are not the ones the index covers). Printed whenever the store is
         * open: the READ-PATH diagnosis needs it in the MIRROR form too (the diagnostics cell,
         * 14.12. 03:00, could not tell the two classes apart because this line was behind the row
         * cache's). No behaviour change: a report line. */
        std::snprintf(b, sizeof(b),
                      "\nnvme kv tier store: [%s] %lld write(s) (%lld failed, %lld stale), %lld eviction(s) "
                      "(%lld by the ring scan), "
                      "%lld read(s) served (%lld B, %lld bounced), %lld read failure(s), "
                      "%lld read(s) absent, %lld CRC refused, %lld other generation, %lld settle refused, "
                      "%lld free(s) deferred, %lld id(s) left unrowed while their free is pending, "
                      "%lld stale row(s) taken at a pending free, %lld landed at a republishing completion",
                      path_.c_str(),
                      (long long)store_.writes.load(), (long long)store_.write_fail.load(),
                      (long long)store_.stale_write.load(), (long long)store_.evicted.load(),
                      (long long)store_.claim_scan.load(),
                      (long long)store_.reads.load(), (long long)store_.read_bytes.load(),
                      (long long)store_.bounced.load(), (long long)store_.read_io_fail.load(),
                      (long long)store_.read_absent.load(), (long long)store_.crc_fail.load(),
                      (long long)store_.generation_fail.load(), (long long)settle_refused.load(),
                      (long long)frees_deferred.load(), (long long)defer_skipped.load(),
                      (long long)defer_stale_row_taken.load(), (long long)defer_republished.load());
        out += b;
    }
    if (hot_on_) {
        std::snprintf(b, sizeof(b),
                      "\nnvme kv tier hot: [%s] sink %lld, local %lld, prefetch %s (%lld a step); pinned %lld, "
                      "unpinned %lld, lru evictions %lld, missing %lld, carried %lld, prefetch issued %lld hit %lld drop %lld",
                      path_.c_str(),
                      (long long)hot_.sink, (long long)hot_.local, hot_.prefetch ? "on" : "off",
                      (long long)hot_.prefetch_max, (long long)hot_pins.load(),
                      (long long)hot_unpins.load(), (long long)hot_evictions.load(),
                      (long long)hot_missing.load(), (long long)hot_carried.load(),
                      (long long)prefetch_issued.load(),
                      (long long)prefetch_hit.load(), (long long)prefetch_drop.load());
        out += b;
    }
    {
        /* THE STEP'S HOST-SIDE TIME (15.12., a report only): the fetch driver's walk, the commit's
         * lowering and the doorbell's service, so a cell's window can name the next wall from its own
         * counters instead of a guess. `fetch` is one call a group a commit; `bell` only the passes
         * that found work (the idle passes cost the peek). */
        const int64_t fc = fetch_calls.load(), mc = maint_calls.load();
        const int64_t cc2 = complete_calls.load(), cb = complete_blocks_n.load();
        std::snprintf(b, sizeof(b),
                      "\nnvme kv tier time: [%s] fetch %.1f ms in %lld call(s) (%.0f ids a call, %lld raw), complete "
                      "%.1f ms in %lld call(s) (%lld block(s), %.1f us a block), maintain "
                      "%.1f ms in %lld call(s), bell service %.1f ms (%lld batch(es)), table %lld call(s) "
                      "(%lld changed, %lld delta), lru insert walk %lld step(s), batch %lld call(s) "
                      "(%lld ids, max %lld), single %lld call(s)",
                      path_.c_str(),
                      (double)fetch_ns.load() / 1e6, (long long)fc,
                      fc ? (double)fetch_ids.load() / (double)fc : 0.0,
                      (long long)fetch_raw_ids.load(),
                      (double)complete_ns.load() / 1e6, (long long)cc2, (long long)cb,
                      cb ? (double)complete_ns.load() / 1e3 / (double)cb : 0.0,
                      (double)maint_ns.load() / 1e6, (long long)mc,
                      (double)bell_ns.load() / 1e6, (long long)bell_batches.load(),
                      (long long)table_calls.load(), (long long)table_changed.load(),
                      (long long)table_delta.load(), (long long)lru_walk_steps.load(),
                      (long long)fetch_batch_calls.load(), (long long)fetch_batch_ids.load(),
                      (long long)fetch_batch_max.load(), (long long)fetch_single_calls.load());
        out += b;
    }
    if (pool_) {
        std::snprintf(b, sizeof(b),
                      "\nnvme kv tier read pool: [%s] %d threads, %lld batches, %lld reads (%lld failed), "
                      "%lld rows from the store",
                      path_.c_str(),
                      pool_->threads(), (long long)pool_batches.load(), (long long)pool_->reads.load(),
                      (long long)pool_->read_fail.load(), (long long)pool_fetched.load());
        out += b;
    }
    {
        KvProf& p = kvprof();
        const int64_t tot = p.calls[KvProf::kHotTotal].load();
        /* S4-TRACE: the slots are not HOT's alone (the completion's and the fetch driver's phases
         * run with the policy OFF), so the line prints when ANY slot has a call, not only hot_total.
         * The derived hot_* fields keep their own guard (tot ? ... : 0). */
        int64_t any_calls = 0;
        for (int i = 0; i < KvProf::kN; ++i) any_calls += p.calls[i].load();
        if (p.on && any_calls > 0) {
            static const char* const nm[KvProf::kN] = {
                "hot_total", "drain", "park", "mark", "unpin", "pre", "step5", "phA", "phB", "phC",
                "complete", "reserve", "partials", "maint",
                "wac_mark", "wac_sort", "wac_pin", "wac_write", "wac_flush", "wac_drain",
                "wac_settle", "write_alloc", "write_memset", "write_gather", "write_claim",
                "fetch_plan", "fetch_read", "fetch_publish", "prefix_walk"};
            std::string s("\nnvme kv tier prof (window): [" + path_ + "]");
            char q[200];
            for (int i = 0; i < KvProf::kN; ++i) {
                const int64_t c = p.calls[i].load();
                if (!c) continue;
                std::snprintf(q, sizeof(q), " %s %.2fms/%lld", nm[i], (double)p.ns[i].load() / 1e6,
                              (long long)c);
                s += q;
            }
            std::snprintf(q, sizeof(q), " | ids avg %.0f max %lld, mark entries %.0f/call, rows %lld/call,"
                          " hit %.0f skip %.0f defer %.0f lower %.0f fill %.0f mirror %.0f",
                          tot ? (double)p.ids_sum.load() / (double)tot : 0.0,
                          (long long)p.ids_max.load(),
                          tot ? (double)p.mark_n.load() / (double)tot : 0.0,
                          tot ? (long long)(p.rows_seen.load() / tot) : 0LL,
                          (double)p.h_hit.load(), (double)p.h_skip.load(), (double)p.h_defer.load(),
                          (double)p.h_lower.load(), (double)p.h_fill.load(), (double)p.h_mirror.load());
            s += q;
            out += s;
            for (int i = 0; i < KvProf::kN; ++i) {
                p.ns[i].store(0, std::memory_order_relaxed);
                p.calls[i].store(0, std::memory_order_relaxed);
            }
            p.ids_sum.store(0); p.ids_max.store(0); p.mark_n.store(0); p.rows_seen.store(0);
            p.h_hit.store(0); p.h_skip.store(0); p.h_defer.store(0); p.h_lower.store(0);
            p.h_fill.store(0); p.h_mirror.store(0);
        }
    }
    return out;
}

}  /* namespace rad */
