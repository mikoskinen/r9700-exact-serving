/* kvnvmemerge_test.cpp -- item 9 of the 17.12. digest: the NVMe store's ADJACENT-BLOCK MERGE and its
 * adjacency counter (core/mem/kvnvme.h read_run, core/mem/kvnvmepool.h) -- the host half of the item;
 * the card half (a cold step's fetch on the served form) waits on the NVMe capacity lane's row-holding
 * fix, so no device case is here.
 *
 * The item: a ring's blocks were written in id order, so a step's selection names blocks whose extents
 * are CONSECUTIVE, and the tier read one 22 KiB extent a pread (vLLM #74129 merged 9,240 such
 * transfers into 70). The pool now groups a batch by extent and reads each consecutive run in ONE
 * store transfer, per block validated and CRC-checked exactly as before; the adjacency counter says
 * what a batch offered before anything is merged.
 *
 * What is proved, case by case:
 *
 *   1. THE COUNTER SEES THE BATCH'S ADJACENCY with merging OFF: a batch of 32 blocks written in id
 *      order (extents 0..31) in scrambled job order reports adjacent == 31, runs == 1, run_max == 32
 *      and still reads 32 transfers; every-other-block reports 0; duplicates do not merge.
 *   2. MERGED READS SERVE THE SAME BYTES (rule A) for FEWER TRANSFERS: the same 32-job batch through a
 *      merging-off and a merging-on pool -- every rc, byte count, incarnation and scattered row
 *      identical and equal to the mirror -- at 32 vs 2 store transfers (the item's before/after).
 *   3. THE BATCH SHAPES ARE INVARIANT (rule B against its own reference): one 32-job merged batch, 32
 *      one-job merged batches, the merging-off batch and a reversed-order batch leave identical rows,
 *      rc[] and bytes.
 *   4. A TORN EXTENT IN THE MIDDLE OF A MERGED RUN IS ABSENT ALONE: one payload byte flipped behind
 *      the store's back makes ITS block RAD_E_STATE and leaves its fused neighbours RAD_OK with the
 *      mirror's bytes and its own row untouched -- the new risk a merged transfer adds.
 *   5. THE RUN CAP SPLITS GROUPS: 10 consecutive blocks at cap 4 are 3 transfers (4+4+2), at cap 3 are
 *      4; the counter's `adjacent` is the number of transfers the cap saves.
 *   6. read_run REFUSES BAD GEOMETRY and moves nothing (n <= 0, ext0 < 0, past the ring, a null or
 *      misaligned dst), reports a tag outside the id space and a tag whose entry names another extent
 *      per block (the run's other blocks still serve).
 *   7. THE TIER'S STATE IS IDENTICAL ACROSS THE SWITCH (the item's own acceptance at the tier level):
 *      the same fetch through the tier with RADIANCE_KV_NVME_MERGE = 0 and = 8 leaves the same rows,
 *      the same served bytes and the same tier counters, while the store's transfers fall from 16 to 2.
 *   8. perf_: a 512-job batch's throughput with merging off vs on beside its transfer counts (the gate
 *      is KVNVME_PERF_GATE=1 on the tier's drive, like kvnvmpool_test's).
 *
 * Geometry is the miniature the other tier tests use: three layers of 2 KiB a block (6,144 B payload,
 * 8,192 B extent). Every store opens with the buffered fallback so a tmpfs TMPDIR runs; ctest puts the
 * temp dir in the build tree, where O_DIRECT works.
 */
#include "rad_test.h"
#include "mem/kvnvme.h"
#include "mem/kvnvmepool.h"
#include "mem/kvnvmetier.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t kBbytes      = 2048;   /* one layer's block bytes */
constexpr int64_t kLayers      = 3;
constexpr int64_t kPayload     = kBbytes * kLayers;   /* one block, every layer: the extent's payload */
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

/* The group's host mirror, filled once by (layer, block): the ground truth every arm must serve. */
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

/* A scoped environment value, restored on scope exit. */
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

/* One store ring, its blocks written in ASCENDING claim order: extent i holds block i (the free stack
 * hands extents out 0, 1, 2, ..., which is the layout a run's write-back leaves). */
struct Ring {
    KVNvmeStore store;
    std::string path;

    int open(int64_t extents) {
        static int serial = 0;
        path = radtest::tmp_path("kvnvmemerge-" + std::to_string(++serial) + ".ring");
        return store.open(path, extents * kPitch, kPayload, kBlocks, 1, /*allow_buffered=*/true);
    }

    /* Write blocks 0..n-1 in id order: claim order makes extent i block i's. */
    bool write_blocks(int64_t n) {
        Aligned src(kPayload);
        if (!src) return false;
        for (int64_t t = 0; t < n; ++t) {
            for (int64_t l = 0; l < kLayers; ++l)
                fill(src.p + l * kBbytes, kBbytes, (uint64_t)(l * 1000 + t));
            uint64_t ev = KVNvmeStore::kNoneTag;
            const int32_t ext = store.claim((uint64_t)t, &ev);
            if (ext < 0) return false;
            store.write_async(ext, (uint64_t)t, src.p);
            store.flush();   /* the source must survive until the write completes */
            for (const KVNvmeStore::Done& d : store.done())
                if (!d.ok) return false;
        }
        return true;
    }

    /* The batch's jobs for `blocks`, in the order given: extents from the store's own index. With
     * `rows` set, block b's job scatters into plane row b (the plane cases); without, it reads bytes
     * only (row -1). */
    std::vector<KVDirectReadPool::Job> jobs(const std::vector<int32_t>& blocks, bool rows = false) {
        std::vector<KVDirectReadPool::Job> v;
        v.reserve(blocks.size());
        for (int32_t b : blocks)
            v.push_back(KVDirectReadPool::Job{store.extent_of((uint64_t)b), (uint64_t)b,
                                              rows ? b : -1, b});
        return v;
    }
};

/* The plane a scatter arm fills: `rows` rows of `pitch` bytes, pre-filled so an unwritten row shows. */
struct Plane {
    Aligned  buf;
    int64_t  rows = 0;
    explicit Plane(int64_t n) : buf(n * kPitch), rows(n) {}
    void prefill(uint8_t v) { std::memset(buf.p, v, (size_t)(rows * kPitch)); }
    KVDirectReadPool::Scatter scatter() {
        return [this](int32_t row, const uint8_t* payload, int64_t bytes) {
            if (row < 0 || row >= rows) return;
            std::memcpy(buf.p + (int64_t)row * kPitch, payload, (size_t)bytes);
        };
    }
    const uint8_t* row(int32_t r) const { return buf.p + (int64_t)r * kPitch; }
};

/* The row `block` was scattered into (the arms read block b into row b) equals the mirror's bytes. */
bool row_equals_mirror(const Plane& p, const FakeMirror& m, int32_t block) {
    for (int64_t l = 0; l < kLayers; ++l)
        if (std::memcmp(p.row(block) + l * kBbytes, m.at(l, block), (size_t)kBbytes) != 0) return false;
    return true;
}

std::vector<int32_t> ascending(int32_t n) {
    std::vector<int32_t> v;
    for (int32_t b = 0; b < n; ++b) v.push_back(b);
    return v;
}

/* A fixed, shuffled job order: the merge must not depend on it. */
std::vector<int32_t> scrambled(int32_t n) {
    std::vector<int32_t> v;
    for (int32_t i = 0; i < n; ++i) v.push_back((int32_t)(((int64_t)i * 7 + 3) % n));
    return v;
}

/* ------------------------------------ (1) the adjacency counter, merging off */
TEST(the_adjacency_counter_sees_the_batch_adjacency) {
    EnvGuard env("RADIANCE_KV_NVME_MERGE", nullptr);   /* off: the counter must not need the merge */
    Ring ring;
    REQUIRE_EQ(ring.open(64), RAD_OK);
    REQUIRE(ring.write_blocks(32));

    KVDirectReadPool pool;
    REQUIRE_EQ(pool.open(&ring.store, /*threads=*/4, kPitch, kPayload, /*merge_rows=*/0), RAD_OK);
    CHECK_EQ(pool.merge_rows(), 0);
    CHECK_EQ(pool.reads.load(), int64_t{0});

    std::vector<int32_t> blocks(scrambled(32));
    std::vector<KVDirectReadPool::Job> jobs = ring.jobs(blocks);
    std::vector<int>     rc(jobs.size(), -1);
    std::vector<int64_t> bytes(jobs.size(), 0);
    const int64_t t0 = ring.store.transfers.load();
    pool.run(jobs.data(), (int64_t)jobs.size(), KVDirectReadPool::Scatter{}, rc.data(), bytes.data());

    int64_t ok = 0;
    for (size_t i = 0; i < rc.size(); ++i) {
        CHECK_EQ(rc[i], RAD_OK);
        CHECK_EQ(bytes[i], kPayload);
        if (rc[i] == RAD_OK) ++ok;
    }
    CHECK_EQ(ok, int64_t{32});
    /* The block ids were written in id order: their extents are 0..31, so the batch offers one run of
     * 32 and merging would save 31 of its 32 transfers -- and it still made 32 (merging is off). */
    CHECK_EQ(pool.adjacent.load(), int64_t{31});
    CHECK_EQ(pool.runs.load(), int64_t{1});
    CHECK_EQ(pool.run_max.load(), int64_t{32});
    CHECK_EQ(pool.merged.load(), int64_t{0});
    CHECK_EQ(pool.merged_reads.load(), int64_t{0});
    CHECK_EQ(ring.store.transfers.load() - t0, int64_t{32});
    CHECK_EQ(pool.reads.load(), int64_t{32});

    /* Every other block: no pair is adjacent, so there is nothing to merge. */
    std::vector<int32_t> even;
    for (int32_t b = 0; b < 32; b += 2) even.push_back(b);
    std::vector<KVDirectReadPool::Job> ejobs = ring.jobs(even);
    std::vector<int>     erc(ejobs.size(), -1);
    std::vector<int64_t> eb(ejobs.size(), 0);
    const int64_t a0 = pool.adjacent.load();
    const int64_t t1 = ring.store.transfers.load();
    pool.run(ejobs.data(), (int64_t)ejobs.size(), KVDirectReadPool::Scatter{}, erc.data(), eb.data());
    for (int i : erc) CHECK_EQ(i, RAD_OK);
    CHECK_EQ(pool.adjacent.load() - a0, int64_t{0});
    CHECK_EQ(ring.store.transfers.load() - t1, int64_t{16});

    /* Duplicates break a run: {0, 0, 1, 1, 5} sorts to 0,0,1,1,5 -- one adjacent pair (0,1), so the
     * group is 2 long and the batch would save one transfer of five. */
    KVDirectReadPool pool2;
    REQUIRE_EQ(pool2.open(&ring.store, 2, kPitch, kPayload, 0), RAD_OK);
    std::vector<int32_t> dup = {0, 0, 1, 1, 5};
    std::vector<KVDirectReadPool::Job> dj = ring.jobs(dup);
    std::vector<int>     drc(dj.size(), -1);
    std::vector<int64_t> db(dj.size(), 0);
    const int64_t t2 = ring.store.transfers.load();
    pool2.run(dj.data(), (int64_t)dj.size(), KVDirectReadPool::Scatter{}, drc.data(), db.data());
    for (int i : drc) CHECK_EQ(i, RAD_OK);
    CHECK_EQ(pool2.adjacent.load(), int64_t{1});
    CHECK_EQ(pool2.runs.load(), int64_t{1});
    CHECK_EQ(pool2.run_max.load(), int64_t{2});
    CHECK_EQ(ring.store.transfers.load() - t2, int64_t{5});
}

/* ------------------------------------ (2) merged reads: same bytes, fewer transfers */
TEST(merged_reads_serve_the_same_bytes) {
    FakeMirror mirror;
    Ring ring;
    REQUIRE_EQ(ring.open(64), RAD_OK);
    REQUIRE(ring.write_blocks(32));

    Plane off(32), on(32);
    REQUIRE(off.buf);
    REQUIRE(on.buf);
    off.prefill(0x33);   /* the same in both, so a full-row compare is a full publication compare */
    on.prefill(0x33);

    KVDirectReadPool pool_off, pool_on;
    REQUIRE_EQ(pool_off.open(&ring.store, 4, kPitch, kPayload, /*merge_rows=*/0), RAD_OK);
    REQUIRE_EQ(pool_on.open(&ring.store, 4, kPitch, kPayload, /*merge_rows=*/16), RAD_OK);
    CHECK_EQ(pool_on.merge_rows(), 16);

    std::vector<int32_t> blocks(scrambled(32));
    std::vector<KVDirectReadPool::Job> joff = ring.jobs(blocks, /*rows=*/true);
    std::vector<KVDirectReadPool::Job> jon  = ring.jobs(blocks, /*rows=*/true);
    std::vector<int>      rc_off(joff.size(), -1), rc_on(jon.size(), -1);
    std::vector<int64_t>  b_off(joff.size(), 0), b_on(jon.size(), 0);
    std::vector<uint64_t> inc_off(joff.size(), 0), inc_on(jon.size(), 0);

    const int64_t t0 = ring.store.transfers.load();
    const int64_t r0 = ring.store.reads.load();
    pool_off.run(joff.data(), (int64_t)joff.size(), off.scatter(), rc_off.data(), b_off.data(),
                 inc_off.data());
    const int64_t off_transfers = ring.store.transfers.load() - t0;
    const int64_t t1 = ring.store.transfers.load();
    pool_on.run(jon.data(), (int64_t)jon.size(), on.scatter(), rc_on.data(), b_on.data(),
                inc_on.data());
    const int64_t on_transfers = ring.store.transfers.load() - t1;

    /* rule A: the same answers, the same incarnations, the same scattered bytes. */
    for (size_t i = 0; i < rc_off.size(); ++i) {
        CHECK_EQ(rc_on[i], rc_off[i]);
        CHECK_EQ(rc_on[i], RAD_OK);
        CHECK_EQ(b_on[i], b_off[i]);
        CHECK_EQ(b_on[i], kPayload);
        CHECK_EQ(inc_on[i], inc_off[i]);
        CHECK(inc_on[i] != 0);
    }
    for (int32_t b = 0; b < 32; ++b) {
        CHECK(row_equals_mirror(off, mirror, b));
        CHECK(row_equals_mirror(on, mirror, b));
    }
    /* Every row of the thirty-two is byte-identical across the two arms. */
    CHECK(std::memcmp(off.buf.p, on.buf.p, (size_t)(32 * kPitch)) == 0);

    /* the item's number: 32 transfers one a block vs 2 for the two 16-extent runs */
    CHECK_EQ(off_transfers, int64_t{32});
    CHECK_EQ(on_transfers, int64_t{2});
    CHECK_EQ(pool_off.merged.load(), int64_t{0});
    CHECK_EQ(pool_on.merged.load(), int64_t{2});
    CHECK_EQ(pool_on.merged_reads.load(), int64_t{32});
    CHECK_EQ(pool_on.adjacent.load(), int64_t{30});   /* cap 16 over 32: 32 - 2 transfers */
    CHECK_EQ(pool_on.reads.load(), int64_t{32});
    CHECK_EQ(ring.store.merged_reads.load(), int64_t{2});
    CHECK_EQ(ring.store.merged_blocks.load(), int64_t{32});
    CHECK_EQ(ring.store.reads.load() - r0, int64_t{64});   /* the same 32 blocks read twice */
    CHECK_EQ(ring.store.crc_fail.load(), int64_t{0});
    CHECK_EQ(ring.store.read_absent.load(), int64_t{0});
    CHECK_EQ(ring.store.unaligned.load(), int64_t{0});
}

/* ------------------------------------ (3) rule B: the batch shapes are invariant */
namespace {

/* One arm's result, BY BLOCK (not by job position): a batch invariance claim compares what a block
 * was served, whatever order the batch named it in. */
struct Arm {
    std::vector<uint8_t>  bytes;               /* 32 rows x kPitch: the plane after the fetches */
    std::vector<int>      rc;                  /* by block id */
    std::vector<int64_t>  lens;                /* by block id */
    std::vector<uint64_t> inc;                 /* by block id */
};

/* Fetch `blocks` through its own pool and plane, in batches of `jobs_per_run`. A REQUIRED failure is
 * reported through CHECK and an empty Arm (REQUIRE cannot leave a function that returns a value). */
Arm run_arm(KVNvmeStore& store, const std::vector<int32_t>& blocks, int merge_rows, int64_t jobs_per_run) {
    Arm a;
    Plane plane(32);
    if (!plane.buf) { CHECK(plane.buf); return a; }
    plane.prefill(0x33);
    KVDirectReadPool pool;
    const int prc = pool.open(&store, 2, kPitch, kPayload, merge_rows);
    if (prc != RAD_OK) { CHECK_EQ(prc, RAD_OK); return a; }
    std::vector<KVDirectReadPool::Job> jobs;
    jobs.reserve(blocks.size());
    for (int32_t b : blocks)
        jobs.push_back(KVDirectReadPool::Job{store.extent_of((uint64_t)b), (uint64_t)b, b, b});
    std::vector<int>      rc(jobs.size(), -1);
    std::vector<int64_t>  lens(jobs.size(), 0);
    std::vector<uint64_t> inc(jobs.size(), 0);
    for (int64_t i = 0; i < (int64_t)jobs.size(); i += jobs_per_run) {
        const int64_t cnt =
            (int64_t)jobs.size() - i < jobs_per_run ? (int64_t)jobs.size() - i : jobs_per_run;
        pool.run(jobs.data() + i, cnt, plane.scatter(), rc.data() + i, lens.data() + i,
                 inc.data() + i);
    }
    a.rc.assign(32, -2);
    a.lens.assign(32, -1);
    a.inc.assign(32, 0);
    for (size_t i = 0; i < jobs.size(); ++i) {
        const int32_t b = jobs[i].block;
        a.rc[(size_t)b] = rc[i];
        a.lens[(size_t)b] = lens[i];
        a.inc[(size_t)b] = inc[i];
    }
    a.bytes.assign(plane.buf.p, plane.buf.p + 32 * kPitch);
    return a;
}

}  /* namespace */

TEST(batch_shapes_are_invariant) {
    FakeMirror mirror;
    Ring ring;
    REQUIRE_EQ(ring.open(64), RAD_OK);
    REQUIRE(ring.write_blocks(32));

    const std::vector<int32_t> asc = ascending(32);
    const std::vector<int32_t> desc(asc.rbegin(), asc.rend());

    const Arm one_batch = run_arm(ring.store, asc, 8, 32);     /* merged: 4 transfers */
    const Arm single    = run_arm(ring.store, asc, 8, 1);      /* the merged path, one job a batch */
    const Arm unmerged  = run_arm(ring.store, asc, 0, 32);     /* merging off: a transfer a job */
    const Arm reversed  = run_arm(ring.store, desc, 8, 32);    /* the batch in reverse job order */

    CHECK_EQ(one_batch.rc.size(), size_t{32});
    for (const Arm* arm : {&single, &unmerged, &reversed}) {
        CHECK(arm->rc.size() == one_batch.rc.size());
        if (arm->rc.size() != one_batch.rc.size()) continue;
        for (size_t i = 0; i < one_batch.rc.size(); ++i) {
            CHECK_EQ(arm->rc[i], one_batch.rc[i]);
            CHECK_EQ(arm->lens[i], one_batch.lens[i]);
            CHECK_EQ(arm->inc[i], one_batch.inc[i]);
            CHECK_EQ(one_batch.rc[i], RAD_OK);
        }
        CHECK(arm->bytes.size() == one_batch.bytes.size());
        if (arm->bytes.size() == one_batch.bytes.size())
            CHECK(std::memcmp(arm->bytes.data(), one_batch.bytes.data(), one_batch.bytes.size()) == 0);
    }
    /* And the reference arm serves the mirror. */
    for (int32_t b : asc)
        for (int64_t l = 0; l < kLayers; ++l) {
            const int64_t at = (int64_t)b * kPitch + l * kBbytes;
            CHECK(std::memcmp(one_batch.bytes.data() + at, mirror.at(l, b), (size_t)kBbytes) == 0);
        }
}

/* ------------------------------------ (4) a torn extent inside a run is absent alone */
TEST(a_torn_extent_inside_a_run_is_absent_alone) {
    FakeMirror mirror;
    Ring ring;
    REQUIRE_EQ(ring.open(32), RAD_OK);
    REQUIRE(ring.write_blocks(16));
    CHECK_EQ(ring.store.extent_of(7), int32_t{7});   /* the claim order the merge relies on */

    /* One payload byte of extent 7 flipped in the ring behind the store's back: the index keeps the
     * good CRC, so the read must catch it. Buffered + fsync'd so the next pread sees it. */
    {
        const int fd = ::open(ring.path.c_str(), O_RDWR | O_CLOEXEC);
        REQUIRE(fd >= 0);
        const uint8_t bad = 0x5A;
        const ssize_t put = ::pwrite(fd, &bad, 1, (off_t)7 * kPitch + 100);
        CHECK_EQ(put, ssize_t{1});
        ::fsync(fd);
        ::close(fd);
    }

    Plane plane(16);
    REQUIRE(plane.buf);
    plane.prefill(0xEE);

    KVDirectReadPool pool;
    REQUIRE_EQ(pool.open(&ring.store, 2, kPitch, kPayload, /*merge_rows=*/16), RAD_OK);
    std::vector<KVDirectReadPool::Job> jobs = ring.jobs(ascending(16), /*rows=*/true);
    std::vector<int>     rc(jobs.size(), -1);
    std::vector<int64_t> bytes(jobs.size(), 0);
    const int64_t t0 = ring.store.transfers.load();
    pool.run(jobs.data(), (int64_t)jobs.size(), plane.scatter(), rc.data(), bytes.data());

    /* ONE transfer for all 16 extents (the torn block is in the middle of it), and the verdict is per
     * block: block 7 absent, its fused neighbours served with the mirror's bytes. */
    CHECK_EQ(ring.store.transfers.load() - t0, int64_t{1});
    CHECK_EQ(pool.merged.load(), int64_t{1});
    for (int i = 0; i < (int)rc.size(); ++i) {
        if (i == 7) {
            CHECK_EQ(rc[i], RAD_E_STATE);
            CHECK_EQ(bytes[i], int64_t{0});
            /* its row was not scattered: the prefill is still there */
            CHECK_EQ(plane.row(7)[0], uint8_t{0xEE});
            CHECK_EQ(plane.row(7)[kPitch - 1], uint8_t{0xEE});
        } else {
            CHECK_EQ(rc[i], RAD_OK);
            CHECK_EQ(bytes[i], kPayload);
            CHECK(row_equals_mirror(plane, mirror, (int32_t)i));
        }
    }
    CHECK_EQ(pool.read_fail.load(), int64_t{1});
    CHECK_EQ(ring.store.crc_fail.load(), int64_t{1});
    CHECK_EQ(ring.store.merged_blocks.load(), int64_t{15});

    /* The sequential reference makes the same call. */
    Aligned buf(kPitch);
    REQUIRE(buf);
    int64_t n = kPitch;
    CHECK_EQ(ring.store.read(7, 7, buf.p, &n), RAD_E_STATE);
    n = kPitch;
    CHECK_EQ(ring.store.read(6, 6, buf.p, &n), RAD_OK);
    n = kPitch;
    CHECK_EQ(ring.store.read(8, 8, buf.p, &n), RAD_OK);
}

/* ------------------------------------ (5) the run cap splits groups */
TEST(the_run_cap_splits_groups) {
    Ring ring;
    REQUIRE_EQ(ring.open(32), RAD_OK);
    REQUIRE(ring.write_blocks(10));
    const std::vector<int32_t> blocks = ascending(10);

    struct Want { int cap; int64_t transfers, merged, merged_reads, adjacent; };
    const Want wants[] = {
        {4, 3, 3, 10, 7},    /* 4 + 4 + 2 */
        {3, 4, 3, 9, 6},     /* 3 + 3 + 3 merged, the last one alone: 4 transfers */
        {16, 1, 1, 10, 9},   /* one run */
        {2, 5, 5, 10, 5},    /* five pairs */
        {1, 10, 0, 0, 9},    /* below two: merging off, one transfer a job */
    };
    for (const Want& want : wants) {
        KVDirectReadPool pool;
        REQUIRE_EQ(pool.open(&ring.store, 3, kPitch, kPayload, want.cap), RAD_OK);
        std::vector<KVDirectReadPool::Job> jobs = ring.jobs(blocks);
        std::vector<int>     rc(jobs.size(), -1);
        std::vector<int64_t> bytes(jobs.size(), 0);
        const int64_t t0 = ring.store.transfers.load();
        pool.run(jobs.data(), (int64_t)jobs.size(), KVDirectReadPool::Scatter{}, rc.data(), bytes.data());
        for (size_t i = 0; i < rc.size(); ++i) {
            CHECK_EQ(rc[i], RAD_OK);
            CHECK_EQ(bytes[i], kPayload);
        }
        CHECK_EQ(ring.store.transfers.load() - t0, want.transfers);
        CHECK_EQ(pool.merged.load(), want.merged);
        CHECK_EQ(pool.merged_reads.load(), want.merged_reads);
        CHECK_EQ(pool.adjacent.load(), want.adjacent);
    }
}

/* ------------------------------------ (6) read_run's own geometry */
TEST(read_run_refuses_bad_geometry) {
    Ring ring;
    REQUIRE_EQ(ring.open(8), RAD_OK);
    REQUIRE(ring.write_blocks(8));

    const int64_t t0 = ring.store.transfers.load();
    const int64_t r0 = ring.store.reads.load();
    Aligned dst(8 * kPitch);
    REQUIRE(dst);

    {   /* n == 0 */
        uint64_t tags[4] = {0, 1, 2, 3};
        int rc[4] = {-1, -1, -1, -1};
        int64_t bytes[4] = {0, 0, 0, 0};
        CHECK_EQ(ring.store.read_run(0, 0, tags, dst.p, rc, bytes), RAD_E_INVAL);
    }
    {   /* ext0 < 0 */
        uint64_t tags[2] = {0, 1};
        int rc[2] = {-1, -1};
        int64_t bytes[2] = {0, 0};
        CHECK_EQ(ring.store.read_run(-1, 2, tags, dst.p, rc, bytes), RAD_E_INVAL);
    }
    {   /* past the ring: 8 extents, so 6..9 does not fit */
        uint64_t tags[4] = {6, 7, 0, 0};
        int rc[4] = {-1, -1, -1, -1};
        int64_t bytes[4] = {0, 0, 0, 0};
        CHECK_EQ(ring.store.read_run(6, 4, tags, dst.p, rc, bytes), RAD_E_INVAL);
        for (int i = 0; i < 4; ++i) CHECK_EQ(rc[i], -1);   /* rc[] untouched */
    }
    {   /* null pointers, a misaligned dst */
        uint64_t tags[2] = {0, 1};
        int rc[2] = {-1, -1};
        int64_t bytes[2] = {0, 0};
        CHECK_EQ(ring.store.read_run(0, 2, tags, nullptr, rc, bytes), RAD_E_INVAL);
        CHECK_EQ(ring.store.read_run(0, 2, nullptr, dst.p, rc, bytes), RAD_E_INVAL);
        CHECK_EQ(ring.store.read_run(0, 2, tags, dst.p, nullptr, bytes), RAD_E_INVAL);
        CHECK_EQ(ring.store.read_run(0, 2, tags, dst.p, rc, nullptr), RAD_E_INVAL);
        CHECK_EQ(ring.store.read_run(0, 2, tags, dst.p + 1, rc, bytes), RAD_E_INVAL);
    }
    /* None of those issued a transfer or read a block. */
    CHECK_EQ(ring.store.transfers.load() - t0, int64_t{0});
    CHECK_EQ(ring.store.reads.load() - r0, int64_t{0});
    CHECK_EQ(ring.store.unaligned.load(), int64_t{0});

    {   /* a good run: one transfer, four blocks, the store's payload length */
        uint64_t tags[4] = {0, 1, 2, 3};
        int rc[4] = {-1, -1, -1, -1};
        int64_t bytes[4] = {0, 0, 0, 0};
        uint64_t inc[4] = {0, 0, 0, 0};
        CHECK_EQ(ring.store.read_run(0, 4, tags, dst.p, rc, bytes, inc), RAD_OK);
        for (int i = 0; i < 4; ++i) {
            CHECK_EQ(rc[i], RAD_OK);
            CHECK_EQ(bytes[i], kPayload);
            CHECK(inc[i] != 0);
        }
        CHECK_EQ(ring.store.transfers.load() - t0, int64_t{1});
        CHECK_EQ(ring.store.reads.load() - r0, int64_t{4});
        CHECK_EQ(ring.store.merged_reads.load(), int64_t{1});
        CHECK_EQ(ring.store.merged_blocks.load(), int64_t{4});
    }
    {   /* a tag outside the id space is refused PER BLOCK; the run's other blocks still serve */
        const int64_t t1 = ring.store.transfers.load();
        uint64_t tags[4] = {0, (uint64_t)kBlocks, 2, 3};   /* kBlocks is one past the id space */
        int rc[4] = {-1, -1, -1, -1};
        int64_t bytes[4] = {0, 0, 0, 0};
        CHECK_EQ(ring.store.read_run(0, 4, tags, dst.p, rc, bytes), RAD_OK);
        CHECK_EQ(rc[0], RAD_OK);
        CHECK_EQ(rc[1], RAD_E_INVAL);
        CHECK_EQ(rc[2], RAD_OK);
        CHECK_EQ(rc[3], RAD_OK);
        CHECK_EQ(ring.store.transfers.load() - t1, int64_t{1});
    }
    {   /* a tag whose entry names ANOTHER extent is absent for that block: ext0 = 0 with the tags of
         * blocks 1 and 0 mismatches both, blocks 2 and 3 still validate */
        const int64_t absent0 = ring.store.read_absent.load();
        uint64_t tags[4] = {1, 0, 2, 3};
        int rc[4] = {-1, -1, -1, -1};
        int64_t bytes[4] = {0, 0, 0, 0};
        CHECK_EQ(ring.store.read_run(0, 4, tags, dst.p, rc, bytes), RAD_OK);
        CHECK_EQ(rc[0], RAD_E_STATE);
        CHECK_EQ(rc[1], RAD_E_STATE);
        CHECK_EQ(rc[2], RAD_OK);
        CHECK_EQ(rc[3], RAD_OK);
        CHECK_EQ(ring.store.read_absent.load() - absent0, int64_t{2});
    }
}

/* ------------------------------------ (7) the tier's state across the merge switch */
struct TierFixture {
    KVNvmeTier               tier;
    std::unique_ptr<Aligned> plane;
    FakeMirror               mirror;
    std::string              path;
    int64_t last_fetched = 0, last_missing = 0;

    int open(const std::string& tag, int read_threads) {
        path = radtest::tmp_path("kvnvmemerge-tier-" + tag + ".ring");
        KVNvmeTier::Cfg c;
        c.path                = path;
        c.cap_bytes           = 48 * kPitch;
        c.blocks              = kBlocks;
        c.block_bytes         = kBbytes;
        c.n_layers            = kLayers;
        c.rows                = 32;
        c.generation          = 1;
        c.allow_buffered      = true;
        c.write_at_completion = false;
        c.read_threads        = read_threads;
        const int rc = tier.open(c);
        if (rc != RAD_OK) return rc;
        tier.bind_mirror(mirror.bytes.data(), kLayerStride);
        plane.reset(new Aligned(tier.plane_bytes()));
        if (!*plane) return RAD_E_NOMEM;
        return tier.bind_plane(plane->p, tier.plane_bytes());
    }

    /* Complete blocks 0..23 and write 0..15 to the store in id order (extents 0..15). */
    int prepare() {
        std::vector<int32_t> done;
        for (int32_t b = 0; b < 24; ++b) done.push_back(b);
        int64_t queued = 0, failed = 0;
        const int crc = tier.complete_blocks(done.data(), (int64_t)done.size(), &queued, &failed);
        if (crc != RAD_OK) return crc;
        if (failed != 0) return RAD_E_STATE;
        for (int32_t b = 0; b < 16; ++b) {
            const int wrc = tier.write_back(b);
            if (wrc != RAD_OK) return wrc;
        }
        tier.flush();
        return RAD_OK;
    }

    /* One fetch naming the store blocks in id order, mirror blocks, duplicates, a free slot and an id
     * outside the space -- the pool's batch, in the order the tier builds it. */
    int fetch() {
        std::vector<int32_t> sel;
        for (int32_t b = 0; b < 24; ++b) sel.push_back(b);
        sel.push_back(0);
        sel.push_back(5);
        sel.push_back(16);
        sel.push_back(-1);
        sel.push_back(200);
        return tier.ensure_ids(sel.data(), (int64_t)sel.size(), &last_fetched, &last_missing);
    }
};

struct TierSnap {
    std::vector<uint8_t> bytes;
    std::vector<int32_t> row;
    int64_t fetched = 0, missing = 0;
    int64_t row_hits = 0, from_store = 0, from_mirror = 0, not_final = 0, fills_failed = 0;
    int64_t rows_full = 0, absent = 0, bad_blocks = 0;
    int64_t pool_batches = 0, pool_reads = 0, pool_fetched = 0;
};

TierSnap snap(TierFixture& f) {
    TierSnap s;
    s.row.assign(24, -2);
    s.bytes.reserve((size_t)(24 * kLayers * kBbytes));
    for (int32_t b = 0; b < 24; ++b) {
        int32_t row = -1;
        for (int64_t l = 0; l < kLayers; ++l) {
            int32_t r = -1;
            const uint8_t* src = f.tier.source(b, l, &r);
            if (l == 0) row = r;
            if (src) s.bytes.insert(s.bytes.end(), src, src + kBbytes);
            else     s.bytes.insert(s.bytes.end(), (size_t)kBbytes, 0xEE);
        }
        s.row[(size_t)b] = row;
    }
    s.fetched      = f.last_fetched;
    s.missing      = f.last_missing;
    s.row_hits     = f.tier.row_hits.load();
    s.from_store   = f.tier.from_store.load();
    s.from_mirror  = f.tier.from_mirror.load();
    s.not_final    = f.tier.not_final.load();
    s.fills_failed = f.tier.fills_failed.load();
    s.rows_full    = f.tier.rows_full.load();
    s.absent       = f.tier.absent.load();
    s.bad_blocks   = f.tier.bad_blocks.load();
    s.pool_batches = f.tier.read_pool_batches();
    s.pool_reads   = f.tier.read_pool_reads();
    s.pool_fetched = f.tier.read_pool_fetched();
    return s;
}

TEST(the_tier_state_is_identical_across_the_merge_switch) {
    TierFixture off, on;
    int64_t off_transfers = 0, on_transfers = 0;
    int rc_off = RAD_OK, rc_on = RAD_OK;
    {
        EnvGuard env("RADIANCE_KV_NVME_MERGE", "0");
        REQUIRE_EQ(off.open("off", /*read_threads=*/4), RAD_OK);
        CHECK(off.tier.read_pool_armed());
        REQUIRE_EQ(off.prepare(), RAD_OK);
        const int64_t t0 = off.tier.store().transfers.load();
        rc_off = off.fetch();
        off_transfers = off.tier.store().transfers.load() - t0;
        CHECK_EQ(off.tier.store().merged_reads.load(), int64_t{0});
    }
    {
        EnvGuard env("RADIANCE_KV_NVME_MERGE", "8");
        REQUIRE_EQ(on.open("on", /*read_threads=*/4), RAD_OK);
        CHECK(on.tier.read_pool_armed());
        REQUIRE_EQ(on.prepare(), RAD_OK);
        const int64_t t0 = on.tier.store().transfers.load();
        rc_on = on.fetch();
        on_transfers = on.tier.store().transfers.load() - t0;
        /* the 16 store blocks are extents 0..15: two merged transfers of 8, and nothing else read */
        CHECK_EQ(on.tier.store().merged_reads.load(), int64_t{2});
        CHECK_EQ(on.tier.store().merged_blocks.load(), int64_t{16});
    }
    CHECK_EQ(rc_off, RAD_OK);
    CHECK_EQ(rc_on, rc_off);

    const TierSnap a = snap(off), b = snap(on);
    CHECK_EQ(b.fetched, a.fetched);
    CHECK_EQ(b.missing, a.missing);
    CHECK_EQ(b.row_hits, a.row_hits);
    CHECK_EQ(b.from_store, a.from_store);
    CHECK_EQ(b.from_mirror, a.from_mirror);
    CHECK_EQ(b.not_final, a.not_final);
    CHECK_EQ(b.fills_failed, a.fills_failed);
    CHECK_EQ(b.rows_full, a.rows_full);
    CHECK_EQ(b.absent, a.absent);
    CHECK_EQ(b.bad_blocks, a.bad_blocks);
    CHECK_EQ(b.pool_batches, a.pool_batches);
    CHECK_EQ(b.pool_reads, a.pool_reads);
    CHECK_EQ(b.pool_fetched, a.pool_fetched);
    CHECK(a.from_store > 0);
    CHECK(a.pool_reads > 0);
    for (size_t i = 0; i < a.row.size(); ++i) CHECK_EQ(b.row[i], a.row[i]);
    CHECK(a.bytes.size() == b.bytes.size());
    if (a.bytes.size() == b.bytes.size())
        CHECK(std::memcmp(a.bytes.data(), b.bytes.data(), a.bytes.size()) == 0);

    /* THE ITEM'S BEFORE/AFTER, at the tier: 16 store blocks cost 16 transfers unmerged, 2 merged. */
    CHECK_EQ(off_transfers, int64_t{16});
    CHECK_EQ(on_transfers, int64_t{2});
}

/* ------------------------------------ (8) perf_: the merge's throughput on the drive (gated) */
namespace {

/* One geometry's arms: `extents` blocks of `block_bytes` written in id order, then the same batch read
 * unmerged and merged. Returns the two GB/s figures and transfer counts through the out-parameters. */
void merge_perf_arm(const std::string& path, int64_t block_bytes, int64_t extents, int merge_rows,
                    const char* label, double* gbs_out, int64_t* transfers_out, bool* ok_out) {
    const int64_t pitch = KVNvmeStore::row_pitch(block_bytes);
    *gbs_out = 0;
    *transfers_out = 0;
    *ok_out = false;
    KVNvmeStore store;
    if (store.open(path, extents * pitch, block_bytes, extents, 1, /*allow_buffered=*/true) != RAD_OK) return;
    {
        Aligned src(block_bytes);
        if (!src) return;
        for (int64_t t = 0; t < extents; ++t) {
            fill(src.p, block_bytes, (uint64_t)t);
            uint64_t ev = KVNvmeStore::kNoneTag;
            const int32_t ext = store.claim((uint64_t)t, &ev);
            if (ext < 0) return;
            store.write_async(ext, (uint64_t)t, src.p);
            store.flush();
            for (const KVNvmeStore::Done& d : store.done())
                if (!d.ok) return;
        }
    }
    std::vector<KVDirectReadPool::Job> jobs((size_t)extents);
    for (int64_t t = 0; t < extents; ++t)
        jobs[(size_t)t] = KVDirectReadPool::Job{(int32_t)t, (uint64_t)t, -1, (int32_t)t};
    std::vector<int>     rc((size_t)extents, -1);
    std::vector<int64_t> bytes((size_t)extents, 0);

    KVDirectReadPool pool;
    if (pool.open(&store, /*threads=*/8, pitch, block_bytes, merge_rows) != RAD_OK) return;
    const int64_t t0 = store.transfers.load();
    const auto s0 = std::chrono::steady_clock::now();
    pool.run(jobs.data(), extents, KVDirectReadPool::Scatter{}, rc.data(), bytes.data());
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
    int64_t served = 0;
    for (int64_t t = 0; t < extents; ++t)
        if (rc[(size_t)t] == RAD_OK && bytes[(size_t)t] == block_bytes) ++served;
    *transfers_out = store.transfers.load() - t0;
    *gbs_out = (double)served * (double)block_bytes / (sec > 0 ? sec : 1e-9) / 1e9;
    *ok_out = served == extents;
    fprintf(stderr, "  kv nvme merge perf: %-24s %6.2f GB/s, %lld B a block, %lld transfers for %lld jobs%s\n",
            label, *gbs_out, (long long)block_bytes, (long long)*transfers_out, (long long)extents,
            store.direct() ? "" : " [buffered: no O_DIRECT]");
}

}  /* namespace */

TEST(perf_merged_read_throughput) {
    /* The item's target is a cold step's fetch: many consecutive extents, one after another. Same gate
     * as kvnvmpool_test's S1 cell: asserted only with KVNVME_PERF_GATE=1 on the tier's drive
     * (KVNVME_TEST_PATH), printed otherwise. Two geometries: the tests' miniature (6 KiB payloads) and
     * the served one (26,624 B a block, 28,672 B an extent -- the Flash-Next TP2 block). */
    const char* ep = std::getenv("KVNVME_TEST_PATH");
    const std::string base = ep && *ep ? std::string(ep) : radtest::tmp_path("mergeperf.ring");

    double   gbs_mini[2] = {0, 0}, gbs_real[2] = {0, 0};
    int64_t  tr_mini[2] = {0, 0}, tr_real[2] = {0, 0};
    bool     ok_mini[2] = {false, false}, ok_real[2] = {false, false};
    const int64_t n = 512;

    for (int a = 0; a < 2; ++a) {
        const int merge_rows = a == 0 ? 0 : 32;
        merge_perf_arm(base + ".mini" + std::to_string(a), kPayload, n, merge_rows,
                       a == 0 ? "mini unmerged" : "mini merged/32",
                       &gbs_mini[a], &tr_mini[a], &ok_mini[a]);
        merge_perf_arm(base + ".served" + std::to_string(a), /*block_bytes=*/26624, 256, merge_rows,
                       a == 0 ? "served unmerged" : "served merged/32",
                       &gbs_real[a], &tr_real[a], &ok_real[a]);
        CHECK(ok_mini[a]);
        CHECK(ok_real[a]);
    }

    CHECK_EQ(tr_mini[0], n);              /* one transfer a block */
    CHECK_EQ(tr_mini[1], int64_t{16});    /* 512 rows / 32 = 16 transfers */
    CHECK_EQ(tr_real[0], int64_t{256});   /* the served geometry, same rule */
    CHECK_EQ(tr_real[1], int64_t{8});     /* 256 rows / 32 */

    if (radtest::env_flag("KVNVME_PERF_GATE")) {
        CHECK(gbs_mini[1] >= 1.5);        /* the S1 gate, now through the merged path */
    } else {
        fprintf(stderr, "       (perf gate not asserted: set KVNVME_PERF_GATE=1 with KVNVME_TEST_PATH on "
                        "the tier's drive; documented gate: >= 1.5 GB/s, 8 readers)\n");
    }
}

}  /* namespace */

RAD_TEST_MAIN()
