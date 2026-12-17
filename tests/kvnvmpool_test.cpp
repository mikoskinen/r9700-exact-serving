/* kvnvmpool_test.cpp -- the NVMe KV tier's parallel O_DIRECT read pool (core/mem/kvnvmepool.h;
 * design/NVME-KV-DESIGN-1206.md §2 "I/O path"; item q11 on top of stage S5). Host only, no device,
 * no engine: the tier through a fake block table and a fake step, the same seam kvnvmes5_test uses.
 *
 * What is proved, case by case:
 *
 *   1. THE POOL IS OFF BY DEFAULT. A tier opened with RADIANCE_KV_NVME_READ_POOL unset (or 0) builds
 *      no readers (read_pool_armed() false); with it set to 8 it does (read_pool_armed() true). The
 *      switch string / clamp is the tier's read_pool_threads().
 *   2. THE POOL SERVES THE SAME BYTES AS THE SEQUENTIAL PATH -- the rule-A identity of the item. The
 *      same fixture (a mirror, a set of completed blocks -- some written to the store, some only in
 *      the mirror -- and a selection that names store blocks, mirror blocks, duplicates, a freed slot,
 *      an out-of-space id and two not-yet-final blocks) is driven through ensure_ids() twice: once on
 *      a pool-OFF tier, once on a pool-ON tier (8 readers). Every served (block, layer) byte, every
 *      row id, `fetched`, and every tier counter (row_hits, from_store, from_mirror, not_final,
 *      fills_failed, absent, rows_full, bad) are IDENTICAL -- and equal the mirror's own bytes, the
 *      ground truth both arms serve. That is the pool changing speed and nothing else.
 *   3. THE POOL IS EXACT ACROSS BATCH SHAPES -- the rule-B half: the same blocks fetched in one big
 *      batch (pool on) and one id at a time (pool off) leave the rows and the served bytes the same,
 *      which is a batch-invariance check of the fetch driver itself.
 *   4. A POISONED EXTENT IS STILL REFUSED on the pool: one payload byte flipped in the ring behind the
 *      store's back makes the pooled fetch return an error, mark the block bad and leave it with no
 *      row -- the pool reads through the same KVNvmeStore::read() (CRC), so a torn or foreign extent
 *      is absent, never wrong.
 *   5. A MID-BATCH FAILURE PUBLISHES EXACTLY WHAT THE SEQUENTIAL LOOP DOES -- the ordering half of the
 *      exactness argument. The pool reads every extent of a batch before it publishes any row, so the
 *      claim is that publication still happens in id order and stops at the first failing id: under
 *      NOMIRROR a batch whose block 16 is final but absent serves 0..15 (same rows, same counters,
 *      same bytes) and returns the same error, and nothing past 16 is touched.
 *   6. perf_: the pool's read throughput on the drive it is meant for (8 readers, gated like the S1
 *      test: >= 1.5 GB/s on gpu01's NVMe, KVNVME_PERF_GATE=1) -- the cell a cold step's cold fetch
 *      runs at, printed beside a sequential single-thread read for context.
 *   7. THE HOT POLICY'S STEP IS FED (14.12.): hot_step()'s missing-block reads run on the same pool
 *      (core/mem/kvnvmetier.cpp, hot_fill_pooled). The same three hot steps -- a store fill, a hit and
 *      a mirror fill, a victim lowering -- leave a pool-off tier and a pool-on tier in the same state
 *      (rows, seam bytes, counters, free/parked rows), and the pool's batches / reads / fetched rows
 *      are non-zero (the counters read 0 / 0 in every cell of the mirror+HOT form before this).
 *   8. THE HOT STEP'S POOLED READ STILL REFUSES A TORN EXTENT: one payload byte of an extent flipped
 *      in the ring behind the store's back fails the step at that block on both arms (same rows, same
 *      counters, the mirror served) -- the mutation a pooled fill that published unverified bytes
 *      would serve.
 *   9. S4-DEFER2/S4-DEFER3: an id whose free is deferred one commit is never adopted into a row --
 *      by the sequential fetch, the pooled fetch, the hot step, the pooled hot step, the prefetch or
 *      a staged pass's re-adoption (which leaves the id's parked row PARKED, not freed) -- and a
 *      ROWLESS entry APPLIES at the apply: the `defer(cancel:re-reserved)` arm is the rowed entry's
 *      form only. Host only: the doorbell's own leg (bell_fetch, deliberately ungated) needs a card.
 *
 * Geometry is the miniature the other tier tests use: three layers of 2 KiB a block (one block 6,144
 * B, extent 8,192 B). O_DIRECT: every store opens with the buffered fallback so a tmpfs TMPDIR still
 * runs; `ctest` puts tmpdir() in the build tree, on disk, where O_DIRECT works.
 */
#include "rad_test.h"
#include "mem/kvnvme.h"
#include "mem/kvnvmepool.h"
#include "mem/kvnvmetier.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t kBbytes      = 2048;   /* one layer's block bytes */
constexpr int64_t kLayers      = 3;
constexpr int64_t kPayload     = kBbytes * kLayers;   /* one block, every layer: the extent */
constexpr int64_t kPitch       = 8192;                /* align_up(6144, 4096) */
constexpr int64_t kBlocks      = 64;                  /* the id space */
constexpr int64_t kLayerStride = kBlocks * kBbytes;

uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

void fill(uint8_t* p, int64_t n, uint64_t tag) {
    uint64_t s = mix(tag ^ 0x5151515151515151ull);
    for (int64_t i = 0; i < n; i += 8) {
        s = mix(s);
        const int64_t k = n - i < 8 ? n - i : 8;
        std::memcpy(p + i, &s, (size_t)k);
    }
}

struct Aligned {
    uint8_t* p = nullptr;
    ~Aligned() { std::free(p); }
    Aligned(const Aligned&)            = delete;
    Aligned& operator=(const Aligned&) = delete;
    explicit Aligned(int64_t n) {
        if (posix_memalign((void**)&p, (size_t)DirectFile::alignment(), (size_t)n) != 0) p = nullptr;
    }
    explicit operator bool() const { return p != nullptr; }
};

/* The group's host mirror, filled once by (layer, block): both tiers in the A/B read the SAME bytes. */
struct FakeMirror {
    std::vector<uint8_t> bytes;
    FakeMirror() : bytes((size_t)(kLayerStride * kLayers), 0) {
        for (int64_t l = 0; l < kLayers; ++l)
            for (int64_t b = 0; b < kBlocks; ++b)
                fill(bytes.data() + l * kLayerStride + b * kBbytes, kBbytes, (uint64_t)(l * 1000 + b));
    }
    const uint8_t* at(int64_t layer, int64_t block) const {
        return bytes.data() + layer * kLayerStride + block * kBbytes;
    }
};

/* A scoped RADIANCE_KV_NVME_READ_POOL value, restored on scope exit. */
struct PoolEnv {
    explicit PoolEnv(const char* v) {
        const char* old = std::getenv("RADIANCE_KV_NVME_READ_POOL");
        if (old) { saved_ = old; had_ = true; }
        if (v) setenv("RADIANCE_KV_NVME_READ_POOL", v, 1);
        else   unsetenv("RADIANCE_KV_NVME_READ_POOL");
    }
    ~PoolEnv() {
        if (had_) setenv("RADIANCE_KV_NVME_READ_POOL", saved_.c_str(), 1);
        else      unsetenv("RADIANCE_KV_NVME_READ_POOL");
    }
    PoolEnv(const PoolEnv&)            = delete;
    PoolEnv& operator=(const PoolEnv&) = delete;
    bool had_ = false;
    std::string saved_;
};

/* A scoped environment value: set before tier.open() (the tier reads these once, inside open) and
 * restored on scope exit, so the cases after this one keep the defaults. The same idiom as PoolEnv,
 * for the switches a NOMIRROR row-cache cell has to pin down: the build's floor (what a staged pass
 * leaves parked) and the bell / fill margins (which hold rows away from the free pool). */
struct EnvGuard {
    EnvGuard(const char* name, const char* value) : name_(name) {
        const char* old = std::getenv(name);
        if (old) { saved_ = old; had_ = true; }
        if (value) setenv(name, value, 1);
        else       unsetenv(name);
    }
    ~EnvGuard() {
        if (had_) setenv(name_.c_str(), saved_.c_str(), 1);
        else      unsetenv(name_.c_str());
    }
    EnvGuard(const EnvGuard&)            = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
    std::string name_;
    bool had_ = false;
    std::string saved_;
};

/* One tier over its own store file and plane, the group's shared mirror, a fixed scenario. */
struct Fixture {
    KVNvmeTier              tier;
    std::unique_ptr<Aligned> plane;
    FakeMirror              mirror;     /* each fixture its own copy: identical bytes, no aliasing */
    std::string             path;
    bool                    open_ok = false;

    int open(int64_t rows, bool nomirror, const std::string& tag, bool verify = false) {
        path = radtest::tmp_path("kvnvmpool" + tag + ".ring");
        KVNvmeTier::Cfg c;
        c.path                = path;
        c.cap_bytes           = 48 * kPitch;
        c.blocks              = kBlocks;
        c.block_bytes         = kBbytes;
        c.n_layers            = kLayers;
        c.rows                = rows;
        c.generation          = 1;
        c.allow_buffered      = true;
        c.nomirror            = nomirror;
        c.verify              = verify;
        c.write_at_completion = false;   /* extents come from write_back(), not the commit */
        const int rc = tier.open(c);
        if (rc != RAD_OK) return rc;
        tier.bind_mirror(mirror.bytes.data(), kLayerStride);
        plane.reset(new Aligned(tier.plane_bytes()));
        if (!*plane) return RAD_E_NOMEM;
        const int brc = tier.bind_plane(plane->p, tier.plane_bytes());
        open_ok = brc == RAD_OK;
        return brc;
    }

    /* Complete `n` blocks (mark them final), write the first `store_n` of them to the store, and read
     * all of them back into rows through the fetch driver -- the same sequence for both tiers. Returns
     * the fetch driver's rc (RAD_OK, or a named failure: the same answer both arms must give). */
    int run_scenario(const int32_t* sel, int64_t n_sel, int32_t n_complete, int32_t n_store) {
        std::vector<int32_t> done;
        for (int32_t b = 0; b < n_complete; ++b) done.push_back(b);
        int64_t queued = 0, failed = 0;
        const int crc = tier.complete_blocks(done.data(), (int64_t)done.size(), &queued, &failed);
        if (crc != RAD_OK) return crc;   /* a rig failure: the caller's CHECK names it */
        CHECK_EQ(failed, int64_t{0});
        for (int32_t b = 0; b < n_store; ++b) {
            const int wrc = tier.write_back(b);
            if (wrc != RAD_OK) return wrc;
        }
        tier.flush();
        int64_t fetched = 0, missing = 0;
        const int rc = tier.ensure_ids(sel, n_sel, &fetched, &missing);
        last_fetched = fetched;
        last_missing = missing;
        return rc;
    }

    /* The seam's bytes at every (block, layer): the pool must serve the mirror's own bytes. */
    int64_t mismatches(const std::vector<int32_t>& blocks) const {
        int64_t n = 0;
        for (int32_t b : blocks) {
            for (int64_t l = 0; l < kLayers; ++l) {
                int32_t row = -1;
                const uint8_t* src = tier.source(b, l, &row);
                if (!src || std::memcmp(src, mirror.at(l, b), (size_t)kBbytes) != 0) ++n;
            }
        }
        return n;
    }

    int64_t last_fetched = 0, last_missing = 0;
};

/* The selection both arms fetch: store blocks (0..15), mirror blocks (16..31), a few duplicates, a
 * freed slot (-1), an out-of-id-space id (200), and two blocks left not-final (40, 41) so the Skip
 * arm is exercised too. */
std::vector<int32_t> selection() {
    std::vector<int32_t> s;
    for (int32_t b = 0; b < 32; ++b) s.push_back(b);
    s.push_back(0);      /* duplicate of a store block: the second visit is a HIT */
    s.push_back(5);
    s.push_back(16);     /* duplicate of a mirror block */
    s.push_back(-1);     /* a free slot names no block */
    s.push_back(200);    /* outside the id space */
    s.push_back(40);     /* not completed: not final, served by the mirror (Skip) */
    s.push_back(41);
    return s;
}

std::vector<int32_t> covered_blocks() {
    std::vector<int32_t> v;
    for (int32_t b = 0; b < 32; ++b) v.push_back(b);
    v.push_back(40);
    v.push_back(41);
    return v;
}

/* A snapshot of what a run left visible: served bytes, row ids, the counters. Two runs that agree on
 * every field are the same fetch, bit for bit. */
struct Snap {
    std::vector<uint8_t> bytes;   /* kCovered x kLayers x kBbytes */
    std::vector<int32_t> row;     /* kCovered blocks */
    int64_t fetched = 0, missing = 0;
    int64_t row_hits = 0, from_store = 0, from_mirror = 0, not_final = 0;
    int64_t fills_failed = 0, rows_full = 0, absent = 0, bad_blocks = 0;
};

Snap snapshot_of(Fixture& f) {
    Snap s;
    const std::vector<int32_t> blocks = covered_blocks();
    s.row.resize(blocks.size(), -2);
    s.bytes.reserve(blocks.size() * (size_t)(kLayers * kBbytes));
    for (size_t i = 0; i < blocks.size(); ++i) {
        int32_t row = -1;
        for (int64_t l = 0; l < kLayers; ++l) {
            int32_t r = -1;
            const uint8_t* src = f.tier.source(blocks[i], l, &r);
            if (l == 0) row = r;   /* the row id is a block property, not a layer's */
            if (src) s.bytes.insert(s.bytes.end(), src, src + kBbytes);
            else     s.bytes.insert(s.bytes.end(), (size_t)kBbytes, 0xEE);   /* no address: mark it */
        }
        s.row[i] = row;
    }
    s.fetched       = f.last_fetched;
    s.missing       = f.last_missing;
    s.row_hits      = f.tier.row_hits.load();
    s.from_store    = f.tier.from_store.load();
    s.from_mirror   = f.tier.from_mirror.load();
    s.not_final     = f.tier.not_final.load();
    s.fills_failed  = f.tier.fills_failed.load();
    s.rows_full     = f.tier.rows_full.load();
    s.absent        = f.tier.absent.load();
    s.bad_blocks    = f.tier.bad_blocks.load();
    return s;
}

bool bytes_equal(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()) == 0;
}

/* A snapshot of what a hot policy's step left visible -- the seam's bytes and rows, the step's own
 * outputs and every counter the step and its reservation pass touch, the plane's free/parked rows and
 * the pool's counters. Two runs that agree on every field ran the same step, bit for bit. */
struct HotSnap {
    std::vector<uint8_t> bytes;
    std::vector<int32_t> row;
    int64_t fetched = 0, missing = 0;
    int64_t hot_pins = 0, hot_missing = 0, hot_evictions = 0, prefetch_hit = 0;
    int64_t from_store = 0, from_mirror = 0, not_final = 0, bad_blocks = 0, absent = 0, rows_full = 0;
    int64_t row_hits = 0, free_rows = 0, parked = 0;
    int64_t pool_batches = 0, pool_reads = 0, pool_fetched = 0;
};

/* The hot-cache fixture: `n_store` blocks completed and written to the store, every block final (the
 * policy copies only a final block), the policy armed, then each selection as one hot_step -- the
 * engine's own seam (core/kvstream/nvmetier.cpp, hot_step under the HOT switch). */
struct HotFixture {
    KVNvmeTier tier;
    std::unique_ptr<Aligned> plane;
    FakeMirror mirror;
    std::string path;
    int64_t last_fetched = 0, last_missing = 0;

    /* `nomirror` / `row_cache` are the S4-DEFER2 cells': the deferral exists only under NOMIRROR,
     * and the staged pass's re-adoption only under the row cache. The defaults keep case 7 and case
     * 8 (the mirror form) exactly as they were. */
    int open(int64_t rows, int32_t n_store, const std::string& tag,
             bool nomirror = false, bool row_cache = false) {
        path = radtest::tmp_path("kvnvmhotpool" + tag + ".ring");
        KVNvmeTier::Cfg c;
        c.path                = path;
        c.cap_bytes           = 48 * kPitch;
        c.blocks              = kBlocks;
        c.block_bytes         = kBbytes;
        c.n_layers            = kLayers;
        c.rows                = rows;
        c.generation          = 1;
        c.allow_buffered      = true;
        c.nomirror            = nomirror;
        c.row_cache           = row_cache;   /* the tier ANDs it with nomirror_ (open) */
        c.write_at_completion = false;
        const int rc = tier.open(c);
        if (rc != RAD_OK) return rc;
        tier.bind_mirror(mirror.bytes.data(), kLayerStride);
        plane.reset(new Aligned(tier.plane_bytes()));
        if (!*plane) return RAD_E_NOMEM;
        const int brc = tier.bind_plane(plane->p, tier.plane_bytes());
        if (brc != RAD_OK) return brc;
        std::vector<int32_t> all;
        for (int32_t b = 0; b < kBlocks; ++b) all.push_back(b);
        int64_t q = 0, fl = 0;
        const int crc = tier.complete_blocks(all.data(), (int64_t)all.size(), &q, &fl);
        if (crc != RAD_OK) return crc;
        CHECK_EQ(fl, int64_t{0});
        for (int32_t b = 0; b < n_store; ++b) {
            const int wrc = tier.write_back(b);
            if (wrc != RAD_OK) return wrc;
        }
        tier.flush();
        KVNvmeTier::HotCfg hc;
        hc.on       = true;
        hc.prefetch = false;   /* the prefetch has its own fill path (synchronous, no I/O off) */
        hc.sink     = 1;
        hc.local    = 8;
        return tier.hot_cfg(hc);
    }

    int hot(const std::vector<int32_t>& sel) {
        KVNvmeTier::HotSet hs;
        hs.sel = sel.data(); hs.n_sel = (int64_t)sel.size();
        int64_t fetched = 0, missing = 0;
        const int rc = tier.hot_step(hs, &fetched, &missing);
        last_fetched = fetched;
        last_missing = missing;
        return rc;
    }

    /* The prefetch's own entry: a selection plus the caller's prediction for the step after it
     * (`next` is what hot_step()'s prefetch may fill). */
    int hot_next(const std::vector<int32_t>& sel, const std::vector<int32_t>& next) {
        KVNvmeTier::HotSet hs;
        hs.sel = sel.data();  hs.n_sel = (int64_t)sel.size();
        hs.next = next.data(); hs.n_next = (int64_t)next.size();
        int64_t fetched = 0, missing = 0;
        const int rc = tier.hot_step(hs, &fetched, &missing);
        last_fetched = fetched;
        last_missing = missing;
        return rc;
    }

    /* Every layer of `block` through the seam against the mirror: 0 when they agree. */
    int64_t mismatch_hot(int32_t block) const {
        int64_t n = 0;
        for (int64_t l = 0; l < kLayers; ++l) {
            const uint8_t* src = tier.source(block, l, nullptr);
            if (!src || std::memcmp(src, mirror.at(l, block), (size_t)kBbytes) != 0) ++n;
        }
        return n;
    }
};

HotSnap hot_snapshot_of(HotFixture& f, const std::vector<int32_t>& blocks) {
    HotSnap s;
    s.row.resize(blocks.size(), -2);
    s.bytes.reserve(blocks.size() * (size_t)(kLayers * kBbytes));
    for (size_t i = 0; i < blocks.size(); ++i) {
        int32_t row = -1;
        for (int64_t l = 0; l < kLayers; ++l) {
            int32_t r = -1;
            const uint8_t* src = f.tier.source(blocks[i], l, &r);
            if (l == 0) row = r;
            if (src) s.bytes.insert(s.bytes.end(), src, src + kBbytes);
            else     s.bytes.insert(s.bytes.end(), (size_t)kBbytes, 0xEE);
        }
        s.row[i] = row;
    }
    s.fetched       = f.last_fetched;
    s.missing       = f.last_missing;
    s.hot_pins      = f.tier.hot_pins.load();
    s.hot_missing   = f.tier.hot_missing.load();
    s.hot_evictions = f.tier.hot_evictions.load();
    s.prefetch_hit  = f.tier.prefetch_hit.load();
    s.from_store    = f.tier.from_store.load();
    s.from_mirror   = f.tier.from_mirror.load();
    s.not_final     = f.tier.not_final.load();
    s.bad_blocks    = f.tier.bad_blocks.load();
    s.absent        = f.tier.absent.load();
    s.rows_full     = f.tier.rows_full.load();
    s.row_hits      = f.tier.row_hits.load();
    s.free_rows     = f.tier.free_rows();
    s.parked        = f.tier.parked_rows();
    s.pool_batches  = f.tier.read_pool_batches();
    s.pool_reads    = f.tier.read_pool_reads();
    s.pool_fetched  = f.tier.read_pool_fetched();
    return s;
}

}  /* namespace */

/* ------------------------------------------------------- (1) the pool is off unless switched on */
TEST(the_read_pool_is_off_by_default_and_armed_by_the_switch) {
    {
        PoolEnv env(nullptr);
        Fixture f;
        REQUIRE_EQ(f.open(40, /*nomirror=*/false, "off"), RAD_OK);
        CHECK(!f.tier.read_pool_armed());   /* unset: the sequential path */
        CHECK_EQ(KVNvmeTier::read_pool_threads(), 0);
    }
    {
        PoolEnv env("8");
        Fixture f;
        REQUIRE_EQ(f.open(40, /*nomirror=*/false, "on"), RAD_OK);
        CHECK(f.tier.read_pool_armed());    /* 8 readers built in open() */
        CHECK_EQ(KVNvmeTier::read_pool_threads(), 8);
    }
    {
        PoolEnv env("0");                   /* 0 is off, like unset */
        Fixture f;
        REQUIRE_EQ(f.open(40, /*nomirror=*/false, "zero"), RAD_OK);
        CHECK(!f.tier.read_pool_armed());
    }
    {
        PoolEnv env("9999");                /* clamped to 64, still armed */
        Fixture f;
        REQUIRE_EQ(f.open(40, /*nomirror=*/false, "clamp"), RAD_OK);
        CHECK(f.tier.read_pool_armed());
        CHECK_EQ(KVNvmeTier::read_pool_threads(), 64);
    }
}

/* ---------------------- (2) pool on and pool off serve the same bytes, rows and counters (rule A) */
TEST(the_pool_serves_the_same_bytes_rows_and_counters_as_the_sequential_path) {
    const std::vector<int32_t> sel = selection();

    Snap off;
    {
        PoolEnv env(nullptr);
        Fixture f;
        REQUIRE_EQ(f.open(40, /*nomirror=*/false, "seqA"), RAD_OK);
        CHECK(!f.tier.read_pool_armed());
        CHECK_EQ(f.run_scenario(sel.data(), (int64_t)sel.size(), /*n_complete=*/32, /*n_store=*/16), RAD_OK);
        off = snapshot_of(f);
        /* The sequential arm serves the mirror's bytes at every block it claims to have a row for. */
        CHECK_EQ(f.mismatches(covered_blocks()), int64_t{0});
    }

    Snap on;
    {
        PoolEnv env("8");
        Fixture f;
        REQUIRE_EQ(f.open(40, /*nomirror=*/false, "poolA"), RAD_OK);
        CHECK(f.tier.read_pool_armed());
        CHECK_EQ(f.run_scenario(sel.data(), (int64_t)sel.size(), /*n_complete=*/32, /*n_store=*/16), RAD_OK);
        on = snapshot_of(f);
        CHECK_EQ(f.mismatches(covered_blocks()), int64_t{0});
    }

    /* The same fixture, the same selection, two read paths: identical in every observable way. */
    CHECK(on.row == off.row);
    CHECK(bytes_equal(on.bytes, off.bytes));
    CHECK_EQ(on.fetched,      off.fetched);
    CHECK_EQ(on.missing,      off.missing);
    CHECK_EQ(on.row_hits,     off.row_hits);
    CHECK_EQ(on.from_store,   off.from_store);
    CHECK_EQ(on.from_mirror,  off.from_mirror);
    CHECK_EQ(on.not_final,    off.not_final);
    CHECK_EQ(on.fills_failed, off.fills_failed);
    CHECK_EQ(on.rows_full,    off.rows_full);
    CHECK_EQ(on.absent,       off.absent);
    CHECK_EQ(on.bad_blocks,   off.bad_blocks);

    /* And the counters are not trivially zero: the run really read the store and the mirror. */
    CHECK(off.from_store > 0);
    CHECK(off.from_mirror > 0);
    CHECK(off.row_hits > 0);
    CHECK(off.not_final > 0);
}

/* ---------------------------------------- (3) one big pool batch == one id at a time (rule B) */
TEST(the_pool_is_batch_invariant_one_big_batch_equals_one_id_at_a_time) {
    /* The same 24 store blocks: fetched whole on the pool, and one id a call on the sequential path
     * (which is what a batch of 1 degrades to). Same rows, same bytes. */
    std::vector<int32_t> ids;
    for (int32_t b = 0; b < 24; ++b) ids.push_back(b);

    Snap batch;
    {
        PoolEnv env("8");
        Fixture f;
        REQUIRE_EQ(f.open(30, false, "batchB"), RAD_OK);
        CHECK(f.tier.read_pool_armed());
        CHECK_EQ(f.run_scenario(ids.data(), (int64_t)ids.size(), /*n_complete=*/24, /*n_store=*/24), RAD_OK);
        batch = snapshot_of(f);
    }

    Snap single;
    {
        PoolEnv env(nullptr);   /* off: a batch of one per call */
        Fixture f;
        REQUIRE_EQ(f.open(30, false, "batchS"), RAD_OK);
        CHECK(!f.tier.read_pool_armed());
        std::vector<int32_t> done;
        for (int32_t b = 0; b < 24; ++b) done.push_back(b);
        int64_t q = 0, fl = 0;
        REQUIRE_EQ(f.tier.complete_blocks(done.data(), (int64_t)done.size(), &q, &fl), RAD_OK);
        for (int32_t b = 0; b < 24; ++b) REQUIRE_EQ(f.tier.write_back(b), RAD_OK);
        f.tier.flush();
        for (int32_t b : ids) {
            int64_t got = 0;
            REQUIRE_EQ(f.tier.ensure_ids(&b, 1, &got, nullptr), RAD_OK);
        }
        single = snapshot_of(f);
    }

    CHECK(batch.row == single.row);
    CHECK(bytes_equal(batch.bytes, single.bytes));
    CHECK_EQ(batch.from_store, single.from_store);
    CHECK_EQ(batch.from_mirror, single.from_mirror);
    CHECK_EQ(batch.row_hits, single.row_hits);
}

/* -------------------------------------------- (4) a poisoned extent is still refused on the pool */
TEST(a_poisoned_extent_is_refused_on_the_pool) {
    PoolEnv env("8");
    Fixture f;
    const std::string tag = "poison";
    REQUIRE_EQ(f.open(8, /*nomirror=*/true, tag), RAD_OK);
    CHECK(f.tier.read_pool_armed());

    std::vector<int32_t> done;
    for (int32_t b = 0; b < 4; ++b) done.push_back(b);
    int64_t q = 0, fl = 0;
    REQUIRE_EQ(f.tier.complete_blocks(done.data(), (int64_t)done.size(), &q, &fl), RAD_OK);
    for (int32_t b = 0; b < 4; ++b) REQUIRE_EQ(f.tier.write_back(b), RAD_OK);
    f.tier.flush();

    /* Flip one payload byte of block 2's extent in the ring, behind the store's back (the store's
     * index keeps the good CRC; the read must catch it). Extent 2 is block 2's (claim order), and the
     * pwrite is made buffered + fsync'd so the next pread -- buffered or O_DIRECT -- sees it. */
    {
        const int fd = ::open(f.path.c_str(), O_RDWR | O_CLOEXEC);
        REQUIRE(fd >= 0);
        const uint8_t bad = 0x5A;
        const ssize_t put = ::pwrite(fd, &bad, 1, (off_t)2 * kPitch + 100);
        CHECK_EQ(put, ssize_t{1});
        ::fsync(fd);
        ::close(fd);
    }

    /* A batch that names all four: under NOMIRROR block 2 must FAIL the step (bad), the rest are
     * served. The pool reads through KVNvmeStore::read(), so the CRC refuses it identically. */
    std::vector<int32_t> sel = {0, 1, 2, 3};
    int64_t fetched = 0, missing = 0;
    const int rc = f.tier.ensure_ids(sel.data(), (int64_t)sel.size(), &fetched, &missing);
    CHECK_EQ(rc, RAD_E_STATE);
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{1});
    CHECK(f.tier.bad(2));

    /* Block 2 is condemned: it fails again with no row. The batch stopped on it, so block 3 was never
     * published (sequential stops at the failing id too); a later fetch of block 3 is served intact. */
    int64_t b_fetched = 0;
    CHECK_EQ(f.tier.ensure(2, &b_fetched), RAD_E_STATE);
    CHECK_EQ(f.tier.ensure(3, &b_fetched), RAD_OK);
    CHECK_EQ(f.mismatches({0, 1, 3}), int64_t{0});
}

/* ------------------- (5) a mid-batch failure leaves the tier where the sequential loop leaves it */
TEST(a_mid_batch_failure_publishes_exactly_what_the_sequential_loop_does) {
    /* Under NOMIRROR a final block with neither row nor extent fails the step (absent). The selection
     * is S2's: blocks 0..31 are final, only 0..15 were written to the store, so the batch must serve
     * 0..15 and stop at 16 -- with SIXTEEN rows published, one `absent`, one `fills_failed`, nothing
     * marked bad, and nothing past 16 touched. The pool reads the whole batch before it publishes, so
     * this is where its "publish in id order, same error at the same position" claim is tested. */
    const std::vector<int32_t> sel = selection();

    Snap off;
    {
        PoolEnv env(nullptr);
        Fixture f;
        REQUIRE_EQ(f.open(40, /*nomirror=*/true, "errS"), RAD_OK);
        CHECK(!f.tier.read_pool_armed());
        CHECK_EQ(f.run_scenario(sel.data(), (int64_t)sel.size(), /*n_complete=*/32, /*n_store=*/16),
                 RAD_E_STATE);
        off = snapshot_of(f);
        CHECK_EQ(f.mismatches({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}), int64_t{0});
    }

    Snap on;
    {
        PoolEnv env("8");
        Fixture f;
        REQUIRE_EQ(f.open(40, /*nomirror=*/true, "errP"), RAD_OK);
        CHECK(f.tier.read_pool_armed());
        CHECK_EQ(f.run_scenario(sel.data(), (int64_t)sel.size(), /*n_complete=*/32, /*n_store=*/16),
                 RAD_E_STATE);
        on = snapshot_of(f);
        CHECK_EQ(f.mismatches({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}), int64_t{0});
    }

    CHECK(on.row == off.row);
    CHECK(bytes_equal(on.bytes, off.bytes));
    CHECK_EQ(on.fetched,      off.fetched);
    CHECK_EQ(on.row_hits,     off.row_hits);
    CHECK_EQ(on.from_store,   off.from_store);
    CHECK_EQ(on.from_mirror,  off.from_mirror);
    CHECK_EQ(on.not_final,    off.not_final);
    CHECK_EQ(on.fills_failed, off.fills_failed);
    CHECK_EQ(on.rows_full,    off.rows_full);
    CHECK_EQ(on.absent,       off.absent);
    CHECK_EQ(on.bad_blocks,   off.bad_blocks);

    /* And the failure really happened where the scenario says: 16 served, block 16 absent, no
     * payload condemned (absent is not corruption). */
    CHECK_EQ(off.from_store,  int64_t{16});
    CHECK_EQ(off.absent,      int64_t{1});
    CHECK_EQ(off.fills_failed, int64_t{1});
    CHECK_EQ(off.bad_blocks,  int64_t{0});
}

/* --------- (7) the hot policy's step reads on the pool: the same bytes, rows and counters */
TEST(the_hot_steps_reads_on_the_pool_serve_the_same_bytes_rows_and_counters) {
    /* THE HOT POLICY'S OWN READ PATH (14.12.): the pool's counters read `0 batches, 0 reads` in every
     * cell of the mirror+HOT form (s3wo2fx4: from store 3,650,312) because hot_step()'s fill loop read
     * every extent synchronously on the step thread -- ensure_ids(), the fetch driver with the policy
     * OFF, was the pool's only caller. The same three steps on a pool-off tier and a pool-on tier (8
     * readers) must leave the tier in the same state -- the same rows, the same seam bytes, the same
     * counters, the same free/parked rows, the same error -- and the pool must be FED: its batches and
     * reads non-zero, and every published store row one of its reads. The steps cover the four arms
     * the step has: a hit (step 2 names the rows step 1 filled), a store fill (step 1), a mirror fill
     * (step 2, a final block with no extent into the two rows left free) and the victim lowering (step
     * 3, every row pinned or parked, so its ids stay `hot_missing`, served by the mirror). */
    std::vector<int32_t> step1, step2, step3, covered;
    for (int32_t b = 0; b < 20; ++b) step1.push_back(b);            /* 20 store fills (extents 0..23) */
    step2.push_back(30); step2.push_back(31);                       /* two final blocks, no extent: mirror fills
                                                                     * (and step 1's rows leave the set: unpinned) */
    step3.push_back(0);                                             /* a HIT on a row step 2 unpinned -- block
                                                                     * 0's stamp is the plane's oldest -- then
                                                                     * two misses with no free row: the LRU
                                                                     * lowers for each. A hit whose pin is not
                                                                     * taken in the reservation pass hands block
                                                                     * 0's row to the first victim: the mutation
                                                                     * that must fail. */
    step3.push_back(20); step3.push_back(21);
    for (int32_t b = 0; b < 32; ++b) covered.push_back(b);

    HotSnap off;
    {
        PoolEnv env(nullptr);
        HotFixture f;
        REQUIRE_EQ(f.open(/*rows=*/22, /*n_store=*/24, "hseq"), RAD_OK);
        CHECK(!f.tier.read_pool_armed());
        REQUIRE_EQ(f.hot(step1), RAD_OK);
        REQUIRE_EQ(f.hot(step2), RAD_OK);
        REQUIRE_EQ(f.hot(step3), RAD_OK);
        off = hot_snapshot_of(f, covered);
        CHECK_EQ(off.pool_batches, int64_t{0});
        CHECK_EQ(off.pool_reads,   int64_t{0});
        /* The scenario really walked the paths under test. */
        CHECK_EQ(off.from_store,    int64_t{20});
        CHECK_EQ(off.from_mirror,   int64_t{2});
        CHECK_EQ(off.hot_evictions, int64_t{2});
        CHECK_EQ(off.missing,       int64_t{2});
        CHECK_EQ(off.parked,        int64_t{2});
        CHECK_EQ(off.free_rows,     int64_t{0});
        /* The hit's row survived the victim search: block 0 still has its row. */
        REQUIRE(off.row[0] >= 0);
        CHECK_EQ(off.row[1], -1);   /* the two victims were blocks 1 and 2 */
        CHECK_EQ(off.row[2], -1);
    }

    HotSnap on;
    {
        PoolEnv env("8");
        HotFixture f;
        REQUIRE_EQ(f.open(/*rows=*/22, /*n_store=*/24, "hpool"), RAD_OK);
        CHECK(f.tier.read_pool_armed());
        REQUIRE_EQ(f.hot(step1), RAD_OK);
        REQUIRE_EQ(f.hot(step2), RAD_OK);
        REQUIRE_EQ(f.hot(step3), RAD_OK);
        on = hot_snapshot_of(f, covered);
        /* THE POOL IS FED: step 1's 20 extents are one batch on its readers, and every row it
         * published is one of its reads. */
        CHECK_EQ(on.pool_batches, int64_t{1});
        CHECK_EQ(on.pool_reads,   int64_t{20});
        CHECK_EQ(on.pool_fetched, int64_t{20});
        /* And what the seam answers is the mirror's own bytes at every covered block. */
        for (size_t i = 0; i < covered.size(); ++i) {
            for (int64_t l = 0; l < kLayers; ++l) {
                const uint8_t* want = f.mirror.at(l, covered[i]);
                const uint8_t* gotp = f.tier.source(covered[i], l, nullptr);
                REQUIRE(gotp != nullptr);
                CHECK_EQ(std::memcmp(gotp, want, (size_t)kBbytes), 0);
            }
        }
    }

    /* The same step, two read paths: identical in every observable way. */
    CHECK(on.row == off.row);
    CHECK(bytes_equal(on.bytes, off.bytes));
    CHECK_EQ(on.fetched,       off.fetched);
    CHECK_EQ(on.missing,       off.missing);
    CHECK_EQ(on.hot_pins,      off.hot_pins);
    CHECK_EQ(on.hot_missing,   off.hot_missing);
    CHECK_EQ(on.hot_evictions, off.hot_evictions);
    CHECK_EQ(on.prefetch_hit,  off.prefetch_hit);
    CHECK_EQ(on.from_store,    off.from_store);
    CHECK_EQ(on.from_mirror,   off.from_mirror);
    CHECK_EQ(on.not_final,     off.not_final);
    CHECK_EQ(on.bad_blocks,    off.bad_blocks);
    CHECK_EQ(on.absent,        off.absent);
    CHECK_EQ(on.rows_full,     off.rows_full);
    CHECK_EQ(on.row_hits,      off.row_hits);
    CHECK_EQ(on.free_rows,     off.free_rows);
    CHECK_EQ(on.parked,        off.parked);
}

/* ------ (8) the hot step's pooled read refuses what the synchronous one refuses: a torn extent */
TEST(a_poisoned_extent_is_refused_on_the_hot_steps_pooled_read) {
    /* THE MUTATION THAT MUST FAIL. One payload byte of block 2's extent is flipped in the ring behind
     * the store's back (the index keeps the good CRC), then a hot step names blocks 0..4. Both arms
     * must refuse the step at block 2 -- the pooled read goes through the same KVNvmeStore::read(), so
     * the CRC catches it -- with the same rows (0 and 1 served, 2 condemned and 3, 4 never published),
     * the same counters and the mirror's bytes at every block that was served. A pooled fill that
     * published from its scattered bytes without the store's verdict would serve block 2's torn
     * payload: this case fails on its row, its byte and its counter. */
    std::vector<int32_t> sel = {0, 1, 2, 3, 4};
    std::vector<int32_t> covered = {0, 1, 3, 4};

    HotSnap off;
    HotFixture f_off, f_on;
    {
        PoolEnv env(nullptr);
        REQUIRE_EQ(f_off.open(/*rows=*/8, /*n_store=*/5, "hpseq"), RAD_OK);
        {
            const int fd = ::open(f_off.path.c_str(), O_RDWR | O_CLOEXEC);
            REQUIRE(fd >= 0);
            const uint8_t bad = 0x5A;
            const ssize_t put = ::pwrite(fd, &bad, 1, (off_t)2 * kPitch + 100);
            CHECK_EQ(put, ssize_t{1});
            ::fsync(fd);
            ::close(fd);
        }
        CHECK_EQ(f_off.hot(sel), RAD_E_STATE);
        off = hot_snapshot_of(f_off, covered);
        CHECK_EQ(off.pool_reads, int64_t{0});
    }

    HotSnap on;
    {
        PoolEnv env("8");
        REQUIRE_EQ(f_on.open(/*rows=*/8, /*n_store=*/5, "hppool"), RAD_OK);
        {
            const int fd = ::open(f_on.path.c_str(), O_RDWR | O_CLOEXEC);
            REQUIRE(fd >= 0);
            const uint8_t bad = 0x5A;
            const ssize_t put = ::pwrite(fd, &bad, 1, (off_t)2 * kPitch + 100);
            CHECK_EQ(put, ssize_t{1});
            ::fsync(fd);
            ::close(fd);
        }
        CHECK_EQ(f_on.hot(sel), RAD_E_STATE);
        on = hot_snapshot_of(f_on, covered);
        /* The batch ran: every extent was read (block 2's read is the one that failed). */
        CHECK_EQ(on.pool_batches, int64_t{1});
        CHECK_EQ(on.pool_reads,   int64_t{5});
        CHECK_EQ(on.pool_fetched, int64_t{2});
        /* Block 2 is condemned and holds no row; the served blocks are the mirror's bytes. */
        CHECK_EQ(f_on.tier.row_map()[2], -1);
        CHECK(f_on.tier.bad(2));
        CHECK_EQ(f_on.tier.row_map()[0] >= 0, true);
        CHECK_EQ(f_on.tier.row_map()[1] >= 0, true);
        CHECK_EQ(f_on.tier.row_map()[3], -1);
        CHECK_EQ(f_on.tier.row_map()[4], -1);
        for (int32_t b : covered) CHECK_EQ(f_on.mismatch_hot(b), int64_t{0});
    }

    CHECK(on.row == off.row);
    CHECK(bytes_equal(on.bytes, off.bytes));
    CHECK_EQ(on.from_store,    off.from_store);
    CHECK_EQ(on.from_mirror,   off.from_mirror);
    CHECK_EQ(on.bad_blocks,    off.bad_blocks);
    CHECK_EQ(on.hot_missing,   off.hot_missing);
    CHECK_EQ(on.free_rows,     off.free_rows);
    CHECK_EQ(on.parked,        off.parked);
    /* And the failure is where the scenario says: two rows published, block 2 condemned by name. */
    CHECK_EQ(off.from_store,  int64_t{2});
    CHECK_EQ(off.bad_blocks,  int64_t{1});
}

/* ------------------------------ (9) S4-DEFER2: a pending free is never adopted into a row
 *
 * Under NOMIRROR every free is deferred one commit: the id's final mark and extent stay exactly as
 * the step already recorded needs them, so the store can still serve THAT step. The price is that
 * the state looks adoptable, and an adoption that takes it publishes the dead incarnation's row (or,
 * with no extent, fails a whole pooled batch `absent`). The five cases below state the six adopters
 * -- the sequential fetch, the pooled fetch, the hot step, the pooled hot step, the prefetch and the
 * staged pass's re-adoption -- plus the one exit of the deferral that did not clear it. Host only;
 * the doorbell's leg (bell_fetch is deliberately ungated) needs a card. */
TEST(a_pending_free_is_never_adopted_by_the_pooled_fetch) {
    /* Cell A1 has the extent resident (a fill that ignores the gate publishes the dead row); cell A2
     * has none (a pooled fill that ignores the gate fails the batch `absent` where the sequential
     * path serves it). Each cell runs on a pool-OFF and a pool-ON tier, and the two must agree. */
    struct Arm {
        int64_t fetched = 0, missing = 0, from_store = 0, from_mirror = 0, row_hits = 0;
        int64_t not_final = 0, defer_skipped = 0, absent = 0, bad_blocks = 0;
        int64_t fills_failed = 0, rows_full = 0, batches = 0;
        int32_t r4 = 0, r5 = 0, r6 = 0;
    };
    Arm a1[2], a2[2];

    /* A1: a pending free WITH a resident extent. */
    for (int arm = 0; arm < 2; ++arm) {
        const bool on = arm != 0;
        PoolEnv env(on ? "8" : nullptr);
        Fixture f;
        REQUIRE_EQ(f.open(40, /*nomirror=*/true, on ? "defOnA1" : "defOffA1"), RAD_OK);
        CHECK_EQ(f.tier.read_pool_armed(), on);
        std::vector<int32_t> done;
        for (int32_t b = 0; b < 8; ++b) done.push_back(b);
        int64_t q = 0, fl = 0;
        REQUIRE_EQ(f.tier.complete_blocks(done.data(), (int64_t)done.size(), &q, &fl), RAD_OK);
        CHECK_EQ(fl, int64_t{0});
        for (int32_t b = 0; b < 8; ++b) REQUIRE_EQ(f.tier.write_back(b), RAD_OK);
        f.tier.flush();

        /* No row exists yet, so this is the ROWLESS free: the whole incarnation end is deferred. */
        REQUIRE_EQ(f.tier.forget_block(5), RAD_OK);
        CHECK_EQ(f.tier.row_map()[5], int32_t{-1});
        CHECK(f.tier.is_final(5));
        CHECK(f.tier.free_pending(5));
        CHECK(f.tier.store().extent_of(5) >= 0);
        /* ONE commit: the entry moves defer_next_ -> defer_apply_; nothing is applied yet. */
        REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
        CHECK_EQ(f.tier.forgotten.load(), int64_t{0});
        CHECK(f.tier.is_final(5));
        CHECK(f.tier.store().extent_of(5) >= 0);

        const int32_t sel[3] = {4, 5, 6};
        int64_t fetched = 0, missing = 0;
        REQUIRE_EQ(f.tier.ensure_ids(sel, 3, &fetched, &missing), RAD_OK);
        Arm& s = a1[arm];
        s.fetched = fetched;              s.missing = missing;
        s.from_store = f.tier.from_store.load();
        s.from_mirror = f.tier.from_mirror.load();
        s.row_hits = f.tier.row_hits.load();
        s.not_final = f.tier.not_final.load();
        s.defer_skipped = f.tier.defer_skipped.load();
        s.absent = f.tier.absent.load();
        s.bad_blocks = f.tier.bad_blocks.load();
        s.fills_failed = f.tier.fills_failed.load();
        s.rows_full = f.tier.rows_full.load();
        s.batches = f.tier.read_pool_batches();
        s.r4 = f.tier.row_map()[4]; s.r5 = f.tier.row_map()[5]; s.r6 = f.tier.row_map()[6];
        for (int64_t l = 0; l < kLayers; ++l) CHECK(f.tier.source(5, l, nullptr) == nullptr);
        CHECK_EQ(f.mismatches({4, 6}), int64_t{0});
        CHECK(f.tier.report().find("1 id(s) left unrowed while their free is pending") != std::string::npos);

        /* THE SECOND commit applies it: the gate decided which id may be adopted, never the free. */
        REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
        CHECK_EQ(f.tier.forgotten.load(), int64_t{1});
        CHECK(!f.tier.is_final(5));
        CHECK_EQ(f.tier.store().extent_of(5), int32_t{-1});
        CHECK_EQ(f.tier.row_map()[5], int32_t{-1});
        CHECK(f.tier.row_map()[4] >= 0);
        CHECK(f.tier.row_map()[6] >= 0);
        CHECK_EQ(f.tier.defer_skipped.load(), int64_t{1});
    }

    /* A2: a pending free with NO extent -- the block a pooled fill used to fail the batch on. */
    for (int arm = 0; arm < 2; ++arm) {
        const bool on = arm != 0;
        PoolEnv env(on ? "8" : nullptr);
        Fixture f;
        REQUIRE_EQ(f.open(40, /*nomirror=*/true, on ? "defOnA2" : "defOffA2"), RAD_OK);
        std::vector<int32_t> done;
        for (int32_t b = 0; b < 8; ++b) done.push_back(b);
        int64_t q = 0, fl = 0;
        REQUIRE_EQ(f.tier.complete_blocks(done.data(), (int64_t)done.size(), &q, &fl), RAD_OK);
        CHECK_EQ(fl, int64_t{0});
        for (int32_t b = 0; b < 8; ++b) {
            if (b != 5) REQUIRE_EQ(f.tier.write_back(b), RAD_OK);
        }
        f.tier.flush();
        CHECK_EQ(f.tier.store().extent_of(5), int32_t{-1});

        REQUIRE_EQ(f.tier.forget_block(5), RAD_OK);
        CHECK(f.tier.is_final(5));
        CHECK(f.tier.free_pending(5));
        REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);

        const int32_t sel[3] = {4, 5, 6};
        int64_t fetched = 0, missing = 0;
        REQUIRE_EQ(f.tier.ensure_ids(sel, 3, &fetched, &missing), RAD_OK);
        Arm& s = a2[arm];
        s.fetched = fetched;              s.missing = missing;
        s.from_store = f.tier.from_store.load();
        s.from_mirror = f.tier.from_mirror.load();
        s.row_hits = f.tier.row_hits.load();
        s.not_final = f.tier.not_final.load();
        s.defer_skipped = f.tier.defer_skipped.load();
        s.absent = f.tier.absent.load();
        s.bad_blocks = f.tier.bad_blocks.load();
        s.fills_failed = f.tier.fills_failed.load();
        s.rows_full = f.tier.rows_full.load();
        s.batches = f.tier.read_pool_batches();
        s.r4 = f.tier.row_map()[4]; s.r5 = f.tier.row_map()[5]; s.r6 = f.tier.row_map()[6];
        CHECK_EQ(f.tier.row_map()[5], int32_t{-1});
        for (int64_t l = 0; l < kLayers; ++l) CHECK(f.tier.source(5, l, nullptr) == nullptr);
        CHECK_EQ(f.mismatches({4, 6}), int64_t{0});

        /* The deferred end still lands: the gate refused an adoption, it did not cancel the free. */
        REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
        CHECK_EQ(f.tier.forgotten.load(), int64_t{1});
        CHECK(!f.tier.is_final(5));
    }

    for (int arm = 0; arm < 2; ++arm) {
        const Arm& s = a1[arm];
        CHECK_EQ(s.fetched,       int64_t{2});
        CHECK_EQ(s.missing,       int64_t{0});
        CHECK_EQ(s.from_store,    int64_t{2});
        CHECK_EQ(s.from_mirror,   int64_t{0});
        CHECK_EQ(s.row_hits,      int64_t{0});
        CHECK_EQ(s.not_final,     int64_t{1});
        CHECK_EQ(s.defer_skipped, int64_t{1});
        CHECK_EQ(s.absent,        int64_t{0});
        CHECK_EQ(s.bad_blocks,    int64_t{0});
        CHECK_EQ(s.fills_failed,  int64_t{0});
        CHECK_EQ(s.rows_full,     int64_t{0});
        CHECK_EQ(s.r5,            int32_t{-1});
        CHECK(s.r4 >= 0);
        CHECK(s.r6 >= 0);
        CHECK_EQ(s.batches,       int64_t{arm});   /* OFF: 0, ON: 1 -- the pooled reserve walk ran */
    }
    /* One fetch, two read paths: identical in every field the step reports. */
    CHECK_EQ(a1[0].fetched,       a1[1].fetched);
    CHECK_EQ(a1[0].missing,       a1[1].missing);
    CHECK_EQ(a1[0].from_store,    a1[1].from_store);
    CHECK_EQ(a1[0].from_mirror,   a1[1].from_mirror);
    CHECK_EQ(a1[0].row_hits,      a1[1].row_hits);
    CHECK_EQ(a1[0].not_final,     a1[1].not_final);
    CHECK_EQ(a1[0].defer_skipped, a1[1].defer_skipped);
    CHECK_EQ(a1[0].absent,        a1[1].absent);
    CHECK_EQ(a1[0].fills_failed,  a1[1].fills_failed);
    CHECK_EQ(a1[0].rows_full,     a1[1].rows_full);
    CHECK_EQ(a1[0].r5,            a1[1].r5);
    CHECK_EQ(a1[0].r4,            a1[1].r4);
    CHECK_EQ(a1[0].r6,            a1[1].r6);

    for (int arm = 0; arm < 2; ++arm) {
        const Arm& s = a2[arm];
        CHECK_EQ(s.fetched,       int64_t{2});
        CHECK_EQ(s.missing,       int64_t{0});
        CHECK_EQ(s.not_final,     int64_t{1});
        CHECK_EQ(s.defer_skipped, int64_t{1});
        CHECK_EQ(s.absent,        int64_t{0});
        CHECK_EQ(s.fills_failed,  int64_t{0});
        CHECK_EQ(s.bad_blocks,    int64_t{0});
        CHECK_EQ(s.rows_full,     int64_t{0});
        CHECK_EQ(s.r5,            int32_t{-1});
        CHECK(s.r4 >= 0);
        CHECK(s.r6 >= 0);
        CHECK_EQ(s.batches,       int64_t{arm});
    }
    CHECK_EQ(a2[0].fetched,       a2[1].fetched);
    CHECK_EQ(a2[0].not_final,     a2[1].not_final);
    CHECK_EQ(a2[0].defer_skipped, a2[1].defer_skipped);
    CHECK_EQ(a2[0].absent,        a2[1].absent);
    CHECK_EQ(a2[0].fills_failed,  a2[1].fills_failed);
    CHECK_EQ(a2[0].r5,            a2[1].r5);
}

TEST(a_pending_free_is_never_pinned_by_the_hot_step) {
    /* FINDING 5's arm: the hot step fills a row for a missing hot id and PINS it, so a pending id's
     * dead incarnation would be published AND held against the LRU. The loop and the pooled arm must
     * give the same counters (the hot parity case's claim), and the gate must be ahead of the
     * `have >= 0` arm so a pending id cannot be re-pinned through a row either. */
    struct Arm {
        int64_t fetched = 0, missing = 0, hot_pins = 0, hot_missing = 0, not_final = 0;
        int64_t defer_skipped = 0, from_store = 0, from_mirror = 0, absent = 0, rows_full = 0;
        int64_t batches = 0, reads = 0, pool_fetched = 0;
        int32_t r5 = 0;
    };
    Arm a[2];
    for (int arm = 0; arm < 2; ++arm) {
        const bool on = arm != 0;
        PoolEnv env(on ? "8" : nullptr);
        HotFixture f;
        REQUIRE_EQ(f.open(/*rows=*/22, /*n_store=*/24, on ? "defOnH" : "defOffH",
                          /*nomirror=*/true), RAD_OK);
        REQUIRE_EQ(f.tier.forget_block(5), RAD_OK);
        CHECK_EQ(f.tier.row_map()[5], int32_t{-1});
        CHECK(f.tier.is_final(5));
        CHECK(f.tier.free_pending(5));

        REQUIRE_EQ(f.hot({4, 5, 6}), RAD_OK);
        Arm& s = a[arm];
        s.fetched = f.last_fetched;       s.missing = f.last_missing;
        s.hot_pins = f.tier.hot_pins.load();
        s.hot_missing = f.tier.hot_missing.load();
        s.not_final = f.tier.not_final.load();
        s.defer_skipped = f.tier.defer_skipped.load();
        s.from_store = f.tier.from_store.load();
        s.from_mirror = f.tier.from_mirror.load();
        s.absent = f.tier.absent.load();
        s.rows_full = f.tier.rows_full.load();
        s.batches = f.tier.read_pool_batches();
        s.reads = f.tier.read_pool_reads();
        s.pool_fetched = f.tier.read_pool_fetched();
        s.r5 = f.tier.row_map()[5];
        for (int64_t l = 0; l < kLayers; ++l) CHECK(f.tier.source(5, l, nullptr) == nullptr);
        CHECK_EQ(f.mismatch_hot(4), int64_t{0});
        CHECK_EQ(f.mismatch_hot(6), int64_t{0});

        /* The same id alone: one id is the SEQUENTIAL loop even with the pool armed. */
        if (on) {
            REQUIRE_EQ(f.hot({5}), RAD_OK);
            CHECK_EQ(f.last_fetched, int64_t{0});
            CHECK_EQ(f.last_missing, int64_t{1});
            CHECK_EQ(f.tier.hot_missing.load(),   int64_t{2});
            CHECK_EQ(f.tier.not_final.load(),     int64_t{2});
            CHECK_EQ(f.tier.defer_skipped.load(), int64_t{2});
            CHECK_EQ(f.tier.row_map()[5],         int32_t{-1});
        }
    }
    for (int arm = 0; arm < 2; ++arm) {
        const Arm& s = a[arm];
        CHECK_EQ(s.fetched,       int64_t{2});
        CHECK_EQ(s.missing,       int64_t{1});
        CHECK_EQ(s.hot_pins,      int64_t{2});
        CHECK_EQ(s.hot_missing,   int64_t{1});
        CHECK_EQ(s.not_final,     int64_t{1});
        CHECK_EQ(s.defer_skipped, int64_t{1});
        CHECK_EQ(s.from_store,    int64_t{2});
        CHECK_EQ(s.from_mirror,   int64_t{0});
        CHECK_EQ(s.absent,        int64_t{0});
        CHECK_EQ(s.rows_full,     int64_t{0});
        CHECK_EQ(s.r5,            int32_t{-1});
        /* OFF: the loop took no batch at all; ON: one batch of the two extents (4 and 6). */
        CHECK_EQ(s.batches,       int64_t{arm});
        CHECK_EQ(s.reads,         arm ? int64_t{2} : int64_t{0});
        CHECK_EQ(s.pool_fetched,  arm ? int64_t{2} : int64_t{0});
    }
    CHECK_EQ(a[0].hot_pins,      a[1].hot_pins);
    CHECK_EQ(a[0].hot_missing,   a[1].hot_missing);
    CHECK_EQ(a[0].not_final,     a[1].not_final);
    CHECK_EQ(a[0].defer_skipped, a[1].defer_skipped);
    CHECK_EQ(a[0].from_store,    a[1].from_store);
    CHECK_EQ(a[0].fetched,       a[1].fetched);
    CHECK_EQ(a[0].missing,       a[1].missing);
    CHECK_EQ(a[0].r5,            a[1].r5);
}

TEST(a_pending_free_is_never_prefetched) {
    /* The prefetch is an adoption too: a fresh row, published Prefetched, for a block whose free
     * lands this commit. The prediction must be dropped at the gate -- no row, no store read, and
     * the counters that name an unused prediction (prefetch_drop) stay 0 because nothing was filled. */
    struct Arm {
        int64_t issued = 0, drop = 0, defer_skipped = 0, fetched = 0, missing = 0, hot_pins = 0;
        int32_t r5 = 0;
    };
    Arm a[2];
    for (int arm = 0; arm < 2; ++arm) {
        const bool on = arm != 0;
        PoolEnv env(on ? "8" : nullptr);
        HotFixture f;
        REQUIRE_EQ(f.open(/*rows=*/22, /*n_store=*/24, on ? "defOnP" : "defOffP",
                          /*nomirror=*/true), RAD_OK);
        /* hot_cfg may be re-called: the hot state is empty here, so this only states the switch. */
        KVNvmeTier::HotCfg hc;
        hc.on = true; hc.prefetch = true; hc.prefetch_max = 8; hc.sink = 1; hc.local = 8;
        REQUIRE_EQ(f.tier.hot_cfg(hc), RAD_OK);
        REQUIRE_EQ(f.tier.forget_block(5), RAD_OK);
        CHECK(f.tier.free_pending(5));

        REQUIRE_EQ(f.hot_next({4}, {5}), RAD_OK);
        Arm& s = a[arm];
        s.issued = f.tier.prefetch_issued.load();
        s.drop = f.tier.prefetch_drop.load();
        s.defer_skipped = f.tier.defer_skipped.load();
        s.fetched = f.last_fetched;
        s.missing = f.last_missing;
        s.hot_pins = f.tier.hot_pins.load();
        s.r5 = f.tier.row_map()[5];
        for (int64_t l = 0; l < kLayers; ++l) CHECK(f.tier.source(5, l, nullptr) == nullptr);
    }
    for (int arm = 0; arm < 2; ++arm) {
        const Arm& s = a[arm];
        CHECK_EQ(s.issued,        int64_t{0});
        CHECK_EQ(s.drop,          int64_t{0});
        CHECK_EQ(s.defer_skipped, int64_t{1});
        CHECK_EQ(s.r5,            int32_t{-1});
        CHECK_EQ(s.fetched,       int64_t{1});   /* block 4 only */
        CHECK_EQ(s.missing,       int64_t{0});
        CHECK_EQ(s.hot_pins,      int64_t{1});
    }
    CHECK_EQ(a[0].issued,        a[1].issued);
    CHECK_EQ(a[0].drop,          a[1].drop);
    CHECK_EQ(a[0].defer_skipped, a[1].defer_skipped);
    CHECK_EQ(a[0].fetched,       a[1].fetched);
    CHECK_EQ(a[0].missing,       a[1].missing);
    CHECK_EQ(a[0].hot_pins,      a[1].hot_pins);
    CHECK_EQ(a[0].r5,            a[1].r5);
}

TEST(a_pending_free_is_never_re_adopted_by_a_staged_pass) {
    /* THE SECOND ADOPTER with a rowless free reachable: lower_row() parks a (block, row) with its
     * presence word already -1, so a later forget_block() of that block takes the ROWLESS branch and
     * the pass's fill would re-publish the parked row for the dead incarnation. The build's floor is
     * 0 (read inside open) so the whole parked pool is the fill's to take; the bell and fill margins
     * are zeroed as well, because at 22 rows their default (rows / 8 = 2 each) would hold four rows
     * away from the free pool this case counts. */
    EnvGuard floor_env("RADIANCE_KV_NVME_BUILD_FLOOR", "0");
    EnvGuard bell_env("RADIANCE_KV_NVME_BELL_KEEP", "0");
    EnvGuard fill_env("RADIANCE_KV_NVME_FILL_KEEP", "0");
    HotFixture f;
    REQUIRE_EQ(f.open(/*rows=*/22, /*n_store=*/24, "defStage", /*nomirror=*/true,
                      /*row_cache=*/true), RAD_OK);

    std::vector<int32_t> s1, s2, s3;
    for (int32_t b = 0; b < 20; ++b) s1.push_back(b);       /* 20 store fills */
    s2.push_back(20); s2.push_back(21);                     /* the last two free rows */
    s3.push_back(22); s3.push_back(23);                     /* no free row: two victim lowerings */
    REQUIRE_EQ(f.hot(s1), RAD_OK);
    REQUIRE_EQ(f.hot(s2), RAD_OK);
    REQUIRE_EQ(f.hot(s3), RAD_OK);
    CHECK_EQ(f.tier.hot_evictions.load(), int64_t{2});
    CHECK_EQ(f.tier.parked_rows(), int64_t{2});
    CHECK_EQ(f.tier.free_rows(),   int64_t{0});

    /* The two ids whose rows the third step lowered -- found by scan: the victim tie order is the
     * LRU index's business, not this case's statement. */
    std::vector<int32_t> victims;
    for (int32_t b = 0; b < 20; ++b)
        if (f.tier.row_map()[b] < 0) victims.push_back(b);
    REQUIRE_EQ((int64_t)victims.size(), int64_t{2});
    for (int32_t v : victims) {
        REQUIRE_EQ(f.tier.forget_block(v), RAD_OK);         /* ROWLESS: the row is parked, not mapped */
        CHECK_EQ(f.tier.row_map()[v], int32_t{-1});
        CHECK(f.tier.is_final(v));                          /* the end is deferred, not applied */
        CHECK(f.tier.free_pending(v));
    }
    CHECK_EQ(f.tier.defer_skipped.load(), int64_t{0});

    /* The pass: it must not re-publish either parked row -- and, its correction (S4-DEFER3), it must
     * not free them into the pass's own pool either (a host fill inside the window could take one).
     * They stay PARKED for the commit that applies the free. */
    CHECK_EQ(f.tier.stage_open(),    int64_t{0});
    CHECK_EQ(f.tier.stage_readopts.load(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(),   int64_t{2});
    CHECK_EQ(f.tier.free_rows(),     int64_t{0});
    CHECK_EQ(f.tier.frees_adopt_refused(), int64_t{2});
    CHECK_EQ(f.tier.defer_skipped.load(), int64_t{0});   /* the gates were not the pass's arm */
    for (int32_t v : victims) {
        CHECK_EQ(f.tier.row_map()[v], int32_t{-1});
        for (int64_t l = 0; l < kLayers; ++l) CHECK(f.tier.source(v, l, nullptr) == nullptr);
    }

    /* Nothing re-published a row for either id, so the deferred end is APPLIED, not cancelled. The
     * plane's own state after these commits (free / parked rows) is maintain_reserve()'s, not this
     * case's statement. */
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    CHECK_EQ(f.tier.forgotten.load(), int64_t{2});
    for (int32_t v : victims) {
        CHECK(!f.tier.is_final(v));
        CHECK_EQ(f.tier.store().extent_of(v), int32_t{-1});
    }
}

TEST(a_re_reserved_id_leaves_the_defer2_window) {
    /* THE ONE EXIT THAT DID NOT CLEAR IT -- and, once the take-back keys on the PIN (S4-DEFER3), the
     * reason it must not be a cancel at all: a ROWLESS entry cleared nothing at the free, so
     * 'defer(cancel:re-reserved)' would leave final_=1 standing and the next life's completion would
     * be skipped (a row leak plus a stale servable extent). The entry APPLIES instead; the row the
     * build re-reserved is the next life's PINNED claim and survives the clear. The hot call at the
     * end is the regression guard: the row is never served while its id is not final. */
    PoolEnv env(nullptr);   /* the pool is not this case's variable */
    Fixture f;
    REQUIRE_EQ(f.open(8, /*nomirror=*/true, "deferRes"), RAD_OK);
    std::vector<int32_t> done;
    for (int32_t b = 0; b < 4; ++b) done.push_back(b);
    int64_t q = 0, fl = 0;
    REQUIRE_EQ(f.tier.complete_blocks(done.data(), (int64_t)done.size(), &q, &fl), RAD_OK);
    CHECK_EQ(fl, int64_t{0});
    for (int32_t b = 0; b < 4; ++b) REQUIRE_EQ(f.tier.write_back(b), RAD_OK);
    f.tier.flush();

    REQUIRE_EQ(f.tier.forget_block(0), RAD_OK);   /* no row exists: the ROWLESS branch */
    CHECK(f.tier.free_pending(0));
    CHECK(f.tier.is_final(0));

    /* The build re-reserves the id: reserve_rows() arms the row's epoch and does NOT clear final_. */
    const int32_t id = 0;
    int64_t reserved = 0;
    REQUIRE_EQ(f.tier.reserve_rows(&id, 1, &reserved), RAD_OK);
    CHECK_EQ(reserved, int64_t{1});
    CHECK(f.tier.row_map()[0] >= 0);
    CHECK(f.tier.free_pending(0));   /* still pending: the apply has not run */

    /* Two commits: the rowless entry APPLIES (the cancel arm is the rowed entry's form only). */
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    CHECK(!f.tier.free_pending(0));
    CHECK_EQ(f.tier.deferred_frees(), int64_t{0});       /* applied: the count is taken, not cancelled */
    CHECK_EQ(f.tier.forgotten.load(),      int64_t{1});   /* the free's whole incarnation end landed */
    CHECK(!f.tier.is_final(0));
    CHECK(f.tier.row_map()[0] >= 0);                      /* the next life's claim keeps its row */
    CHECK_EQ(f.tier.kind_of(0), (uint8_t)KVRowKind::Reserved);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{1});
    CHECK_EQ(f.tier.store().extent_of(0), int32_t{-1});   /* the free's own extent is given back */

    /* The guard: the id is not final any more, so a host step must neither pin nor fill its row --
     * a stale flag or a stale final mark would serve the dead incarnation here. */
    KVNvmeTier::HotCfg hc;
    hc.on = true; hc.prefetch = false; hc.sink = 1; hc.local = 8;
    REQUIRE_EQ(f.tier.hot_cfg(hc), RAD_OK);
    KVNvmeTier::HotSet hs;
    const int32_t sel[1] = {0};
    hs.sel = sel; hs.n_sel = 1;
    int64_t fetched = 0, missing = 0;
    REQUIRE_EQ(f.tier.hot_step(hs, &fetched, &missing), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(missing, int64_t{1});
    CHECK_EQ(f.tier.not_final.load(),   int64_t{1});
    CHECK_EQ(f.tier.hot_missing.load(), int64_t{1});
    CHECK(f.tier.row_map()[0] >= 0);
    CHECK_EQ(f.tier.kind_of(0), (uint8_t)KVRowKind::Reserved);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{1});
    /* No served-byte assertion here: the re-reserved row's CONTENT is the device store's, which no
     * host path writes. */
}

/* ------------------------------------ (6) perf_: the pool's read throughput (the gpu01 gate lives here) */
TEST(perf_pool_read_throughput) {
    /* The design's S1 perf gate was 8 threads reading extents off gpu01's NVMe at >= 1.5 GB/s; this is
     * the same drive, the same fan-out, now through the tier's own pool: it is the cell a cold step's
     * fetch runs at. The threshold is asserted only at the gate (KVNVME_PERF_GATE=1, O_DIRECT, on the
     * tier's drive via KVNVME_TEST_PATH), so an ordinary run on the build tree's disk prints instead
     * of failing. */
    const char* ep = std::getenv("KVNVME_TEST_PATH");
    const std::string path = ep && *ep ? std::string(ep) : radtest::tmp_path("poolperf.ring");
    const int64_t n = 512;   /* extents: 4 MiB of payload at the miniature pitch */

    KVNvmeStore store;
    REQUIRE_EQ(store.open(path, n * kPitch, kPayload, n, 1, /*allow_buffered=*/true), RAD_OK);

    /* Write the ring from the mirror (the store's write source: the same gather the tier does). */
    {
        Aligned src(kPayload);
        REQUIRE(src);
        for (int64_t t = 0; t < n; ++t) {
            for (int64_t l = 0; l < kLayers; ++l)
                fill(src.p + l * kBbytes, kBbytes, (uint64_t)(l * 1000 + t));
            uint64_t ev = KVNvmeStore::kNoneTag;
            const int32_t ext = store.claim((uint64_t)t, &ev);
            REQUIRE(ext == (int32_t)t);
            store.write_async(ext, (uint64_t)t, src.p);
            store.flush();   /* the source must survive until the write completes; reuse it after */
            for (const KVNvmeStore::Done& d : store.done()) CHECK(d.ok);
        }
    }

    KVDirectReadPool pool;
    REQUIRE_EQ(pool.open(&store, /*threads=*/8, kPitch, kPayload), RAD_OK);
    CHECK(pool.enabled());

    /* One big batch: every extent read once, on 8 readers, no scatter (row -1: bytes only). */
    std::vector<KVDirectReadPool::Job> jobs((size_t)n);
    std::vector<int>     rc((size_t)n, RAD_E_STATE);
    std::vector<int64_t> bytes((size_t)n, 0);
    for (int64_t t = 0; t < n; ++t) jobs[(size_t)t] = KVDirectReadPool::Job{(int32_t)t, (uint64_t)t, -1, (int32_t)t};

    const auto t0 = std::chrono::steady_clock::now();
    pool.run(jobs.data(), n, KVDirectReadPool::Scatter{}, rc.data(), bytes.data());
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    int64_t ok = 0;
    for (int64_t t = 0; t < n; ++t) { CHECK_EQ(rc[(size_t)t], RAD_OK); if (rc[(size_t)t] == RAD_OK) ++ok; }
    const double gbs = (double)ok * (double)kPayload / (sec > 0 ? sec : 1e-9) / 1e9;

    /* A sequential single-thread read of the same extents, for context (what the pool replaces). */
    {
        Aligned buf(kPitch);
        REQUIRE(buf);
        const auto s0 = std::chrono::steady_clock::now();
        int64_t s_ok = 0;
        for (int64_t t = 0; t < n; ++t) {
            int64_t b = kPitch;
            if (store.read((int32_t)t, (uint64_t)t, buf.p, &b) == RAD_OK) ++s_ok;
        }
        const double ssec = std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
        const double sgbs = (double)s_ok * (double)kPayload / (ssec > 0 ? ssec : 1e-9) / 1e9;
        fprintf(stderr,
                "  kv nvme pool perf: pool %.2f GB/s (8 readers, %lld reads of %lld B), "
                "sequential 1 thread %.2f GB/s%s\n",
                gbs, (long long)ok, (long long)kPayload, sgbs,
                store.direct() ? "" : " [buffered: no O_DIRECT]");
    }

    CHECK_EQ(store.unaligned.load(), int64_t{0});
    CHECK(ok == n);
    if (radtest::env_flag("KVNVME_PERF_GATE") && store.direct()) {
        CHECK(gbs >= 1.5);   /* gpu01's drive is the gate (design §4 S1), now through the pool */
    } else {
        fprintf(stderr, "       (perf gate not asserted: set KVNVME_PERF_GATE=1 with KVNVME_TEST_PATH on "
                        "the tier's drive; documented gate: pool read >= 1.5 GB/s, 8 readers, gpu01)\n");
    }
}

RAD_TEST_MAIN()
