/* kvnvme_test.cpp -- the NVMe KV tier's block store (core/mem/kvnvme.h; design/NVME-KV-DESIGN-1206.md
 * §6, stage S1: no engine line reads the store yet).
 *
 * What is proved here, case by case:
 *   1. a 4,096-block ring: every tagged block reads back byte-exact (the design's S1 gate);
 *   2. a ring smaller than the id space: the OLDEST claim is the one evicted, every evicted tag reads
 *      absent, every resident one exact; the evicted tag's old extent number still refuses it;
 *   3. a payload byte flipped behind the store's back: the index's CRC rejects the extent and the
 *      block reads absent (a torn or foreign extent is never served);
 *   4. a foreign generation's extent: a reopened store's index does not name the earlier run's
 *      blocks, although their extent numbers now hold another block's bytes;
 *   5. a restart (generation + 1) truncates the ring and every old tag reads absent;
 *   6. 0 unaligned transfers: every success-path transfer is a pitch at an extent boundary from an
 *      aligned buffer, whether the store took its row path or its staging buffer;
 *   7. a twin-model differential over 10^5 claim/write/read/release ops, 8 readers + a writer: no
 *      successful read ever returns another block's bytes, and no resident block is refused;
 *   8. perf_: read bandwidth and latency of the drive the tier is meant for (8 threads; the design's
 *      gate is >= 1.5 GB/s on gpu01's NVMe).
 *
 * Geometry is the design's: a block is 26,624 B (kv_attn 26.00 KiB: one 4-token block, every layer, a
 * rank at the Flash-Next TP2 shape) and its extent is 28,672 B (7 pages). The differential uses a
 * small block so 10^5 ops stay inside the unit CPU budget; it exercises the same store.
 *
 * The store's contract on a write's source: it must stay unchanged until done() reports the write.
 * The sequential cases therefore queue from a pool of buffers and drain when the pool wraps.
 *
 * O_DIRECT: every store is opened with the buffered fallback so a tmpfs TMPDIR still runs, and each
 * case prints which it got. `ctest` puts tmpdir() in the build tree, on disk, where O_DIRECT works.
 */
#include "rad_test.h"
#include "mem/kvnvme.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t kBlock = 26'624;   /* one block's payload: 26.00 KiB, every layer, a rank */
constexpr int64_t kPitch = 28'672;   /* align_up(kBlock, 4096): 7 pages, +7.7 % */

/* A block's bytes as a function of its id: the model both sides compare against. SplitMix64, so a
 * wrong offset or an exchanged block cannot pass by holding a plausible buffer. */
uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

void fill_block(uint8_t* p, int64_t n, uint64_t tag) {
    uint64_t s = mix(tag ^ 0xA5A5A5A5A5A5A5A5ull);
    for (int64_t i = 0; i < n; i += 8) {
        s = mix(s);
        const int64_t k = n - i < 8 ? n - i : 8;
        std::memcpy(p + i, &s, (size_t)k);
    }
}

/* A 4 KiB-aligned buffer: a host row (a pitch long) or a staging block. */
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

/* Source buffers for write_async, in flight at once. The store requires a source to stay unchanged
 * until done(); a buffer goes back into the rotation only after the writes that read it completed.
 * A drain here consumes completions exactly as the case's own drain does, so it counts them too. */
struct SrcPool {
    std::vector<Aligned*> bufs;
    size_t next = 0;
    int64_t drained = 0;
    SrcPool(int64_t block, size_t depth) {
        for (size_t i = 0; i < depth; ++i) {
            Aligned* a = new Aligned(block);
            if (!*a) { delete a; break; }
            bufs.push_back(a);
        }
    }
    ~SrcPool() { for (Aligned* a : bufs) delete a; }
    SrcPool(const SrcPool&)            = delete;
    SrcPool& operator=(const SrcPool&) = delete;
    size_t size() const { return bufs.size(); }
    uint8_t* take(KVNvmeStore& s) {
        if (bufs.empty()) return nullptr;
        Aligned* a = bufs[next];
        if (++next == bufs.size()) {
            next = 0;
            s.flush();
            for (const KVNvmeStore::Done& d : s.done()) { CHECK(d.ok); ++drained; }
        }
        return a->p;
    }
};

int open_store(KVNvmeStore& s, const std::string& path, int64_t cap_bytes, int64_t block_bytes,
               int64_t id_space, uint32_t generation) {
    return s.open(path, cap_bytes, block_bytes, id_space, generation, /*allow_buffered=*/true);
}

void note_transport(const KVNvmeStore& s, const std::string& path) {
    if (!s.direct())
        fprintf(stderr, "       (note: %s has no O_DIRECT; the buffered fallback is under test)\n",
                path.c_str());
}

}  /* namespace */

TEST(row_pitch_rounds_a_block_to_a_page) {
    /* The design's own numbers: 26,624 -> 28,672 (7 pages). A layer slice (2 KiB) is not a legal
     * unit, which is why the extent is the whole block. */
    CHECK_EQ(KVNvmeStore::row_pitch(kBlock), kPitch);
    CHECK_EQ(KVNvmeStore::row_pitch(4096), int64_t{4096});
    CHECK_EQ(KVNvmeStore::row_pitch(1), int64_t{4096});
    CHECK_EQ(KVNvmeStore::row_pitch(4097), int64_t{8192});
    CHECK_EQ(KVNvmeStore::row_pitch(0), int64_t{0});
    CHECK_EQ(kPitch % DirectFile::alignment(), int64_t{0});
}

TEST(open_refuses_an_impossible_geometry) {
    KVNvmeStore s;
    const std::string path = radtest::tmp_path("geom.ring");

    CHECK_EQ(open_store(s, path, 8 * kPitch, 0, 8, 1), RAD_E_INVAL);       /* no payload */
    CHECK_EQ(open_store(s, path, kPitch - 1, kBlock, 8, 1), RAD_E_INVAL);  /* shorter than an extent */
    CHECK_EQ(open_store(s, path, 8 * kPitch, kBlock, 0, 1), RAD_E_INVAL);  /* no id space */
    CHECK(!s.enabled());

    REQUIRE_EQ(open_store(s, path, 8 * kPitch, kBlock, 32, 7), RAD_OK);
    CHECK(s.enabled());
    CHECK_EQ(s.generation(), 7u);
    CHECK_EQ(s.extents(), int64_t{8});
    CHECK_EQ(s.pitch(), kPitch);
    CHECK_EQ(s.block_bytes(), kBlock);
    CHECK_EQ(s.id_space(), int64_t{32});
    CHECK_EQ(s.free_extents(), int64_t{8});
    note_transport(s, path);

    /* The ring is handed out in order from a fresh store. */
    uint64_t ev = KVNvmeStore::kNoneTag;
    CHECK_EQ(s.claim(3, &ev), int32_t{0});
    CHECK_EQ(ev, KVNvmeStore::kNoneTag);
    CHECK_EQ(s.claim(4, &ev), int32_t{1});
    /* A tag outside the id space is refused, not wrapped (the error line is the refusal). */
    CHECK_EQ(s.claim(32, &ev), int32_t{-1});
    s.close();
    CHECK(!s.enabled());
}

TEST(a_4096_block_ring_reads_every_tag_back_byte_exact) {
    const int64_t n = 4096;
    KVNvmeStore s;
    const std::string path = radtest::tmp_path("ring4096");
    REQUIRE_EQ(open_store(s, path, n * kPitch, kBlock, n, 1), RAD_OK);
    note_transport(s, path);
    SrcPool src(kBlock, 16);
    Aligned row(kPitch), want(kBlock);
    REQUIRE_EQ(src.size(), size_t{16});
    REQUIRE(row && want);
    std::vector<int32_t> ext((size_t)n, -1);

    for (int64_t t = 0; t < n; ++t) {
        uint8_t* p = src.take(s);
        REQUIRE(p != nullptr);
        fill_block(p, kBlock, (uint64_t)t);
        uint64_t ev = KVNvmeStore::kNoneTag;
        ext[(size_t)t] = s.claim((uint64_t)t, &ev);
        REQUIRE(ext[(size_t)t] >= 0);
        CHECK_EQ(ev, KVNvmeStore::kNoneTag);   /* a ring as deep as the id space never evicts */
        s.write_async(ext[(size_t)t], (uint64_t)t, p);
    }
    int64_t completed = src.drained;
    s.flush();
    for (const KVNvmeStore::Done& d : s.done()) { CHECK(d.ok); ++completed; }
    /* Every write is reported exactly once: the pool's drains and this one together. */
    CHECK_EQ(completed, n);
    CHECK_EQ(s.writes.load(), n);
    CHECK_EQ(s.stale_write.load(), int64_t{0});
    CHECK_EQ(s.free_extents(), int64_t{0});

    int64_t exact = 0;
    for (int64_t t = 0; t < n; ++t) {
        fill_block(want.p, kBlock, (uint64_t)t);
        int64_t bytes = kPitch;
        std::memset(row.p, 0, (size_t)kPitch);
        const int rc = s.read(ext[(size_t)t], (uint64_t)t, row.p, &bytes);
        if (rc != RAD_OK) continue;
        if (bytes == kBlock && std::memcmp(row.p, want.p, (size_t)kBlock) == 0) ++exact;
    }
    CHECK_EQ(exact, n);
    CHECK_EQ(s.reads.load(), n);
    CHECK_EQ(s.crc_fail.load(), int64_t{0});
    CHECK_EQ(s.read_absent.load(), int64_t{0});
    /* The index's row path took every read: an aligned pitch buffer is one pread. */
    CHECK_EQ(s.bounced.load(), int64_t{0});
    CHECK_EQ(s.unaligned.load(), int64_t{0});
}

TEST(eviction_overwrites_the_oldest_claim) {
    const int64_t ring = 64, tags = 256;
    KVNvmeStore s;
    const std::string path = radtest::tmp_path("evict");
    REQUIRE_EQ(open_store(s, path, ring * 4096, 4096, tags, 1), RAD_OK);
    SrcPool src(4096, 8);
    Aligned row(4096), want(4096);
    REQUIRE(!src.bufs.empty());
    REQUIRE(row && want);

    for (int64_t t = 0; t < tags; ++t) {
        uint8_t* p = src.take(s);
        REQUIRE(p != nullptr);
        fill_block(p, 4096, (uint64_t)t);
        uint64_t ev = KVNvmeStore::kNoneTag;
        const int32_t ext = s.claim((uint64_t)t, &ev);
        REQUIRE(ext >= 0);
        /* The ring's order is the order writes completed, which here is claim order: once the ring
         * is full, tag t evicts tag t - ring. */
        if (t >= ring) CHECK_EQ(ev, (uint64_t)(t - ring));
        else           CHECK_EQ(ev, KVNvmeStore::kNoneTag);
        s.write_async(ext, (uint64_t)t, p);
    }
    s.flush();
    for (const KVNvmeStore::Done& d : s.done()) CHECK(d.ok);
    CHECK_EQ(s.evicted.load(), tags - ring);
    CHECK_EQ(s.free_extents(), int64_t{0});

    int64_t exact = 0, absent = 0;
    for (int64_t t = 0; t < tags; ++t) {
        const int32_t now = s.extent_of((uint64_t)t);
        int64_t bytes = 4096;
        if (t < tags - ring) {
            /* Evicted: absent, and its old extent number (t % ring) is another block's now. */
            CHECK_EQ(now, int32_t{-1});
            if (s.read((int32_t)(t % ring), (uint64_t)t, row.p, &bytes) == RAD_E_STATE) ++absent;
            continue;
        }
        REQUIRE(now >= 0);
        fill_block(want.p, 4096, (uint64_t)t);
        if (s.read(now, (uint64_t)t, row.p, &bytes) == RAD_OK && bytes == 4096 &&
            std::memcmp(row.p, want.p, 4096) == 0)
            ++exact;
    }
    CHECK_EQ(exact, ring);
    CHECK_EQ(absent, tags - ring);

    /* release() returns extents, and the free list serves the next claim. */
    for (int64_t t = tags - ring; t < tags; ++t) s.release(s.extent_of((uint64_t)t), (uint64_t)t);
    CHECK_EQ(s.free_extents(), ring);
    uint64_t ev = KVNvmeStore::kNoneTag;
    CHECK(s.claim(100, &ev) >= 0);   /* a tag inside the 256-id space */
    CHECK_EQ(ev, KVNvmeStore::kNoneTag);
}

TEST(crc_rejects_a_poisoned_extent) {
    KVNvmeStore s;
    const std::string path = radtest::tmp_path("poison");
    REQUIRE_EQ(open_store(s, path, 8 * 4096, 4096, 8, 1), RAD_OK);
    SrcPool src(4096, 8);
    Aligned row(4096), want(4096);
    REQUIRE(!src.bufs.empty());
    REQUIRE(row && want);

    for (int64_t t = 0; t < 3; ++t) {
        uint8_t* p = src.take(s);
        REQUIRE(p != nullptr);
        fill_block(p, 4096, (uint64_t)t);
        uint64_t ev = KVNvmeStore::kNoneTag;
        const int32_t ext = s.claim((uint64_t)t, &ev);
        REQUIRE(ext == (int32_t)t);
        s.write_async(ext, (uint64_t)t, p);
    }
    s.flush();
    for (const KVNvmeStore::Done& d : s.done()) CHECK(d.ok);
    CHECK_EQ(s.writes.load(), int64_t{3});

    /* One payload byte flipped behind the store's back: a torn extent, or another run's bytes at the
     * same offset. fsync puts it where the next O_DIRECT pread has to see it. */
    const int32_t victim = s.extent_of(1);
    REQUIRE(victim == 1);
    {
        const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
        REQUIRE(fd >= 0);
        const uint8_t bad = 0x5A;
        const ssize_t put = ::pwrite(fd, &bad, 1, (off_t)victim * 4096 + 100);
        CHECK_EQ(put, ssize_t{1});
        ::fsync(fd);
        ::close(fd);
    }

    int64_t bytes = 4096;
    CHECK_EQ(s.read(victim, 1, row.p, &bytes), RAD_E_STATE);
    CHECK_EQ(bytes, int64_t{0});
    CHECK_EQ(s.crc_fail.load(), int64_t{1});
    /* Its neighbours are untouched: the index, not the drive, decides what exists. */
    for (int64_t t : { int64_t{0}, int64_t{2} }) {
        fill_block(want.p, 4096, (uint64_t)t);
        bytes = 4096;
        CHECK_EQ(s.read((int32_t)t, (uint64_t)t, row.p, &bytes), RAD_OK);
        CHECK_EQ(bytes, int64_t{4096});
        CHECK_EQ(std::memcmp(row.p, want.p, 4096), 0);
    }
}

TEST(a_foreign_generation_is_refused) {
    const std::string path = radtest::tmp_path("foreign");
    SrcPool src(4096, 8);
    Aligned row(4096), want(4096);
    REQUIRE(!src.bufs.empty());
    REQUIRE(row && want);
    std::vector<int32_t> old_ext(8, -1);
    {
        KVNvmeStore s;
        REQUIRE_EQ(open_store(s, path, 8 * 4096, 4096, 256, 11), RAD_OK);
        for (int64_t t = 0; t < 8; ++t) {
            uint8_t* p = src.take(s);
            REQUIRE(p != nullptr);
            fill_block(p, 4096, (uint64_t)t);
            uint64_t ev = KVNvmeStore::kNoneTag;
            old_ext[(size_t)t] = s.claim((uint64_t)t, &ev);
            REQUIRE(old_ext[(size_t)t] == (int32_t)t);
            s.write_async(old_ext[(size_t)t], (uint64_t)t, p);
        }
        s.flush();
        for (const KVNvmeStore::Done& d : s.done()) CHECK(d.ok);
    }

    /* A restart: the ring truncates and the index starts empty. The extent numbers the old run used
     * now hold another generation's blocks; no old tag may read them. */
    KVNvmeStore s;
    REQUIRE_EQ(open_store(s, path, 8 * 4096, 4096, 256, 12), RAD_OK);
    CHECK_EQ(s.generation(), 12u);
    for (int64_t t = 0; t < 8; ++t) {
        CHECK(!s.resident((uint64_t)t));
        CHECK_EQ(s.extent_of((uint64_t)t), int32_t{-1});
        int64_t bytes = 4096;
        CHECK_EQ(s.read(old_ext[(size_t)t], (uint64_t)t, row.p, &bytes), RAD_E_STATE);
    }
    /* Fill the same extents with the new generation's blocks. */
    for (int64_t t = 100; t < 108; ++t) {
        uint8_t* p = src.take(s);
        REQUIRE(p != nullptr);
        fill_block(p, 4096, (uint64_t)t);
        uint64_t ev = KVNvmeStore::kNoneTag;
        const int32_t ext = s.claim((uint64_t)t, &ev);
        REQUIRE(ext >= 0);
        CHECK_EQ(ext, (int32_t)(t - 100));   /* extent 0 again: the old run's first block's slot */
        CHECK_EQ(ev, KVNvmeStore::kNoneTag);
        s.write_async(ext, (uint64_t)t, p);
    }
    s.flush();
    for (const KVNvmeStore::Done& d : s.done()) CHECK(d.ok);
    /* The old tags still read absent, though their extents now hold real payloads. */
    for (int64_t t = 0; t < 8; ++t) {
        int64_t bytes = 4096;
        CHECK_EQ(s.read(old_ext[(size_t)t], (uint64_t)t, row.p, &bytes), RAD_E_STATE);
    }
    /* And the new tags read their own bytes out of those extents. */
    int64_t exact = 0;
    for (int64_t t = 100; t < 108; ++t) {
        fill_block(want.p, 4096, (uint64_t)t);
        int64_t bytes = 4096;
        const int rc = s.read(s.extent_of((uint64_t)t), (uint64_t)t, row.p, &bytes);
        if (rc == RAD_OK && bytes == 4096 && std::memcmp(row.p, want.p, 4096) == 0) ++exact;
    }
    CHECK_EQ(exact, 8);
    CHECK_EQ(s.read_io_fail.load(), int64_t{0});
}

TEST(generation_plus_one_truncates) {
    const std::string path = radtest::tmp_path("gen");
    SrcPool src(4096, 8);
    Aligned row(4096), want(4096);
    REQUIRE(!src.bufs.empty());
    REQUIRE(row && want);
    {
        KVNvmeStore s;
        REQUIRE_EQ(open_store(s, path, 16 * 4096, 4096, 16, 1), RAD_OK);
        for (int64_t t = 0; t < 16; ++t) {
            uint8_t* p = src.take(s);
            REQUIRE(p != nullptr);
            fill_block(p, 4096, (uint64_t)t);
            uint64_t ev = KVNvmeStore::kNoneTag;
            const int32_t ext = s.claim((uint64_t)t, &ev);
            REQUIRE(ext == (int32_t)t);
            s.write_async(ext, (uint64_t)t, p);
        }
        s.flush();
        for (const KVNvmeStore::Done& d : s.done()) CHECK(d.ok);
        DirectFile probe;
        CHECK_OK(probe.open(path.c_str(), RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED));
        if (probe.is_open()) CHECK_EQ(probe.size(), int64_t{16 * 4096});
    }

    KVNvmeStore s;
    REQUIRE_EQ(open_store(s, path, 16 * 4096, 4096, 16, 2), RAD_OK);
    {
        DirectFile probe;
        CHECK_OK(probe.open(path.c_str(), RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED));
        if (probe.is_open()) CHECK_EQ(probe.size(), int64_t{0});   /* truncated at open */
    }
    CHECK_EQ(s.generation(), 2u);
    for (int64_t t = 0; t < 16; ++t) {
        CHECK(!s.resident((uint64_t)t));
        int64_t bytes = 4096;
        CHECK_EQ(s.read((int32_t)t, (uint64_t)t, row.p, &bytes), RAD_E_STATE);
    }
    CHECK_EQ(s.free_extents(), int64_t{16});
    /* The ring is usable again from the same geometry. */
    uint64_t ev = KVNvmeStore::kNoneTag;
    const int32_t ext = s.claim(5, &ev);
    REQUIRE(ext == 0);
    fill_block(want.p, 4096, 5);
    s.write_async(ext, 5, want.p);
    s.flush();
    for (const KVNvmeStore::Done& d : s.done()) CHECK(d.ok);
    int64_t bytes = 4096;
    CHECK_EQ(s.read(ext, 5, row.p, &bytes), RAD_OK);
    CHECK_EQ(bytes, int64_t{4096});
    CHECK_EQ(std::memcmp(row.p, want.p, 4096), 0);
}

TEST(unaligned_transfers_stay_zero) {
    KVNvmeStore s;
    const std::string path = radtest::tmp_path("align");
    REQUIRE_EQ(open_store(s, path, 16 * 4096, 4096, 16, 1), RAD_OK);
    /* The sources and the model hold one extra page: a write from offset 3 of a block reads the
     * payload that starts there, so the model is the bytes at the same offset. */
    SrcPool src(4096 + 16, 8);
    Aligned row(4096 + 64), want(4096 + 16);
    REQUIRE(!src.bufs.empty());
    REQUIRE(row && want);
    for (int64_t t = 0; t < 16; ++t) {
        uint8_t* p = src.take(s);
        REQUIRE(p != nullptr);
        fill_block(p, 4096 + 16, (uint64_t)t);
        uint64_t ev = KVNvmeStore::kNoneTag;
        const int32_t ext = s.claim((uint64_t)t, &ev);
        REQUIRE(ext == (int32_t)t);
        /* A misaligned source: the store copies the payload into its aligned staging buffer, so the
         * driver still sees one aligned pitch. */
        s.write_async(ext, (uint64_t)t, p + 3);
    }
    s.flush();
    for (const KVNvmeStore::Done& d : s.done()) CHECK(d.ok);

    /* A misaligned destination: the read stages and copies out (the bounce path) ... */
    int64_t bounced_ok = 0;
    for (int64_t t = 0; t < 16; ++t) {
        fill_block(want.p, 4096 + 16, (uint64_t)t);   /* the same bytes the write took from p + 3 */
        int64_t bytes = 4096;
        const int rc = s.read((int32_t)t, (uint64_t)t, row.p + 1, &bytes);
        CHECK_EQ(bytes, rc == RAD_OK ? int64_t{4096} : int64_t{0});
        if (rc == RAD_OK && std::memcmp(row.p + 1, want.p + 3, 4096) == 0) ++bounced_ok;
    }
    CHECK_EQ(bounced_ok, 16);
    CHECK_EQ(s.bounced.load(), int64_t{16});
    /* ... and the row path (an aligned pitch buffer) is the one the engine takes: no bounce. */
    for (int64_t t = 0; t < 16; ++t) {
        int64_t bytes = 4096;
        CHECK_EQ(s.read((int32_t)t, (uint64_t)t, row.p, &bytes), RAD_OK);
        CHECK_EQ(bytes, int64_t{4096});
    }
    CHECK_EQ(s.bounced.load(), int64_t{16});
    CHECK(s.transfers.load() >= 32);
    CHECK_EQ(s.unaligned.load(), int64_t{0});
    CHECK_EQ(s.read_io_fail.load(), int64_t{0});
}

/* The design's gate (2): a twin-model differential over 10^5 random claim / write / read / release
 * ops, 8 readers and a writer. The model is the test's own bookkeeping: the payload each id must
 * have and the extent that names it. A successful read must return exactly the id's payload; the
 * store may refuse a block that was evicted in between, it may never return another block's bytes.
 */
TEST(twin_model_differential_1e5_ops) {
    constexpr int64_t kSmall = 2048;
    const int64_t pitch = KVNvmeStore::row_pitch(kSmall);   /* 4096 */
    constexpr int64_t kIds = 2048, kRing = 256;
    constexpr int64_t kWriterOps = 50'000, kReaderOps = 50'000, kReaders = 8;
    CHECK_EQ(pitch, int64_t{4096});

    KVNvmeStore s;
    const std::string path = radtest::tmp_path("twin");
    REQUIRE_EQ(open_store(s, path, kRing * pitch, kSmall, kIds, 3), RAD_OK);
    REQUIRE(s.enabled());

    std::vector<uint8_t> model((size_t)(kIds * kSmall));
    for (int64_t t = 0; t < kIds; ++t) fill_block(model.data() + (size_t)t * kSmall, kSmall, (uint64_t)t);
    std::vector<std::atomic<int32_t>> where((size_t)kIds);
    for (int64_t t = 0; t < kIds; ++t) where[(size_t)t].store(-1);

    std::atomic<int64_t> ops{0}, mismatches{0}, refused{0}, bad_io{0};
    std::atomic<int64_t> claims{0}, releases{0}, evictions{0};

    std::thread writer([&] {
        uint64_t rng = 0x5EEDF00Dull;
        int64_t turn = 0;
        /* The owner's drain: a completion is what makes an extent resident, and only a resident
         * extent can be evicted -- so the engine drains at every step, and this writer every eighth
         * op and after a claim that came back with nothing to evict. */
        auto drain = [&] {
            s.flush();
            for (const KVNvmeStore::Done& d : s.done())
                if (d.ok) where[(size_t)d.tag].store(d.ext);
        };
        for (int64_t op = 0; op < kWriterOps; ++op) {
            rng = mix(rng);
            if ((op & 15) == 15) {   /* a release now and then */
                const uint64_t tag = rng % (uint64_t)kIds;
                const int32_t e = where[(size_t)tag].load();
                if (e >= 0) {
                    s.release(e, tag);
                    where[(size_t)tag].store(-1);
                }
                releases.fetch_add(1);
                ops.fetch_add(1);
                if ((op & 7) == 7) drain();
                continue;
            }
            /* A rotation, so nearly every claim takes a free or an evicted extent (the ring is far
             * smaller than the id space). */
            const uint64_t tag = (uint64_t)(turn++ % kIds);
            uint64_t ev = KVNvmeStore::kNoneTag;
            const int32_t ext = s.claim(tag, &ev);
            ops.fetch_add(1);
            claims.fetch_add(1);
            if (ev != KVNvmeStore::kNoneTag) {
                evictions.fetch_add(1);
                where[(size_t)ev].store(-1);
            }
            if (ext >= 0) s.write_async(ext, tag, model.data() + (size_t)tag * kSmall);
            if ((op & 7) == 7 || ext < 0) drain();
        }
        drain();
    });

    std::vector<std::thread> readers;
    readers.reserve((size_t)kReaders);
    for (int64_t r = 0; r < kReaders; ++r) {
        readers.emplace_back([&, r] {
            uint64_t rng = mix(0xC0FFEE00ull + (uint64_t)r);
            Aligned row(kSmall);
            if (!row) { bad_io.fetch_add(1); return; }
            int64_t mine = 0, spins = 0;
            while (mine < kReaderOps / kReaders) {
                if (++spins > 40'000'000) {   /* a bounded spin: a store that never fills fails, not hangs */
                    bad_io.fetch_add(1);
                    break;
                }
                rng = mix(rng);
                const uint64_t tag = rng % (uint64_t)kIds;
                const int32_t e = where[(size_t)tag].load();
                if (e < 0) continue;
                int64_t bytes = kSmall;
                const int rc = s.read(e, tag, row.p, &bytes);
                ops.fetch_add(1);
                ++mine;
                if (rc == RAD_OK) {
                    if (bytes != kSmall ||
                        std::memcmp(row.p, model.data() + (size_t)tag * kSmall, (size_t)kSmall) != 0)
                        mismatches.fetch_add(1);
                } else {
                    /* A block evicted between the model's read and this read is legal: the caller
                     * sees it absent. A refusal of a block the model still names would be a lost
                     * index entry, and that persists past a yield; one eviction's race does not. */
                    bool live = true;
                    for (int k = 0; k < 8 && live; ++k) {
                        std::this_thread::yield();
                        live = where[(size_t)tag].load() == e;
                        if (live) std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                    if (live) refused.fetch_add(1);
                    if (rc != RAD_E_STATE) bad_io.fetch_add(1);
                }
            }
        });
    }

    writer.join();
    for (std::thread& t : readers) t.join();

    CHECK_EQ(ops.load(), kWriterOps + kReaderOps);   /* 10^5 ops */
    CHECK_EQ(claims.load() + releases.load(), kWriterOps);
    CHECK_EQ(s.evicted.load(), evictions.load());    /* the store evicted what claim() said it did */
    CHECK_EQ(mismatches.load(), int64_t{0});
    CHECK_EQ(refused.load(), int64_t{0});
    CHECK_EQ(bad_io.load(), int64_t{0});
    CHECK_EQ(s.unaligned.load(), int64_t{0});
    CHECK_EQ(s.read_io_fail.load(), int64_t{0});
    CHECK_EQ(s.write_fail.load(), int64_t{0});
    CHECK(s.writes.load() > 0);
    CHECK(s.reads.load() > 0);
    CHECK(evictions.load() > kWriterOps / 2);     /* the ring turns over constantly */

    /* Quiescent: every block the model still names reads back exactly. */
    int64_t live = 0, exact = 0;
    Aligned row(pitch);
    REQUIRE(row);
    for (int64_t t = 0; t < kIds; ++t) {
        const int32_t e = where[(size_t)t].load();
        if (e < 0) continue;
        ++live;
        int64_t bytes = pitch;
        if (s.read(e, (uint64_t)t, row.p, &bytes) == RAD_OK &&
            std::memcmp(row.p, model.data() + (size_t)t * kSmall, (size_t)kSmall) == 0)
            ++exact;
    }
    CHECK(live > kRing - 16);
    CHECK(live <= kRing);
    CHECK_EQ(exact, live);
}

/* The design's S1 perf gate: 8 threads reading extents off the drive, >= 1.5 GB/s on gpu01's NVMe,
 * with the latency distribution printed. KVNVME_TEST_PATH names the file (default: the test's own
 * temporary directory). The threshold is asserted only where it is the gate, KVNVME_PERF_GATE=1, so
 * an ordinary run on the build tree's disk prints instead of failing. */
TEST(perf_read_bandwidth_and_latency) {
    const char* env = std::getenv("KVNVME_TEST_PATH");
    const std::string path = env && *env ? std::string(env) : radtest::tmp_path("perf.ring");
    const int64_t n = 2048;                  /* extents: 56 MiB at the design's pitch */
    KVNvmeStore s;
    REQUIRE_EQ(open_store(s, path, n * kPitch, kBlock, n, 1), RAD_OK);
    note_transport(s, path);
    SrcPool src(kBlock, 16);
    Aligned dst(kPitch);
    REQUIRE_EQ(src.size(), size_t{16});
    REQUIRE(dst);

    const auto w0 = std::chrono::steady_clock::now();
    for (int64_t t = 0; t < n; ++t) {
        uint8_t* p = src.take(s);
        REQUIRE(p != nullptr);
        fill_block(p, kBlock, (uint64_t)t);
        uint64_t ev = KVNvmeStore::kNoneTag;
        const int32_t ext = s.claim((uint64_t)t, &ev);
        REQUIRE(ext == (int32_t)t);
        s.write_async(ext, (uint64_t)t, p);
    }
    s.flush();
    for (const KVNvmeStore::Done& d : s.done()) CHECK(d.ok);
    const double wsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
    CHECK_EQ(s.writes.load(), n);

    constexpr int kThreads = 8, kPerThread = 4096;
    std::vector<std::vector<uint32_t>> lat((size_t)kThreads);
    std::atomic<int64_t> bad{0};
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    th.reserve(kThreads);
    for (int r = 0; r < kThreads; ++r) {
        th.emplace_back([&, r] {
            uint64_t rng = mix(0x51515151ull + (uint64_t)r);
            Aligned row(kPitch);
            if (!row) { bad.fetch_add(1); return; }
            lat[(size_t)r].reserve(kPerThread);
            for (int i = 0; i < kPerThread; ++i) {
                rng = mix(rng);
                const int64_t t = (int64_t)(rng % (uint64_t)n);
                int64_t bytes = kPitch;
                const auto a = std::chrono::steady_clock::now();
                const int rc = s.read((int32_t)t, (uint64_t)t, row.p, &bytes);
                const auto b = std::chrono::steady_clock::now();
                if (rc != RAD_OK || bytes != kBlock) { bad.fetch_add(1); continue; }
                lat[(size_t)r].push_back(
                    (uint32_t)std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
            }
        });
    }
    for (std::thread& t : th) t.join();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<uint32_t> all;
    for (const std::vector<uint32_t>& v : lat) all.insert(all.end(), v.begin(), v.end());
    REQUIRE(!all.empty());
    std::sort(all.begin(), all.end());
    const size_t nlat = all.size();
    const double p50 = all[nlat / 2] / 1000.0;
    const double p99 = all[(size_t)((double)nlat * 0.99) < nlat ? (size_t)((double)nlat * 0.99) : nlat - 1] / 1000.0;
    const double gbs = (double)nlat * (double)kBlock / sec / 1e9;
    const double wgbs = (double)n * (double)kBlock / wsec / 1e9;

    fprintf(stderr,
            "  kv nvme perf: read %.2f GB/s (%d threads, %zu reads of %lld B), p50 %.3f ms, p99 %.3f ms; "
            "write %.2f GB/s%s\n",
            gbs, kThreads, nlat, (long long)kBlock, p50, p99, wgbs,
            s.direct() ? "" : " [buffered: no O_DIRECT]");

    CHECK_EQ(bad.load(), int64_t{0});
    CHECK_EQ(s.unaligned.load(), int64_t{0});
    CHECK(sec > 0 && wsec > 0);
    if (radtest::env_flag("KVNVME_PERF_GATE") && s.direct()) {
        CHECK(gbs >= 1.5);       /* gpu01's drive is the gate (design §4 S1) */
        CHECK(p99 <= 1.0);       /* one extent ~15-30 us idle, 100-200 us queued */
    } else {
        fprintf(stderr, "       (gate not asserted: set KVNVME_PERF_GATE=1 with KVNVME_TEST_PATH on "
                        "the tier's drive)\n");
    }
}

RAD_TEST_MAIN()
