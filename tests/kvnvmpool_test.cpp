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

/* One tier over its own store file and plane, the group's shared mirror, a fixed scenario. */
struct Fixture {
    KVNvmeTier              tier;
    std::unique_ptr<Aligned> plane;
    FakeMirror              mirror;     /* each fixture its own copy: identical bytes, no aliasing */
    std::string             path;
    bool                    open_ok = false;

    int open(int64_t rows, bool nomirror, const std::string& tag) {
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
