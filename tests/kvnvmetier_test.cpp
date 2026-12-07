/* kvnvmetier_test.cpp -- the NVMe KV tier's host row cache (core/mem/kvnvmetier.h; design/NVME-KV-DESIGN-1206.md
 * §2, stage S2: the read path and the write-on-eviction path, driven here through a FAKE block table
 * with no device and no engine).
 *
 * The seam the engine wires (arch/common/rad_arch.h, libr4d/r4d_kv_resolve.hip) is one expression:
 * a missed block is copied from
 *
 *     row_map[block] >= 0  ?  plane_layer(layer) + row * block_bytes  :  mirror + b * block_bytes
 *
 * so these cases drive exactly that expression -- KVNvmeTier::source() -- over a fake block table,
 * and compare what it yields with the bytes the group's host mirror holds, layer by layer. What is
 * proved:
 *
 *   1. SWITCH OFF IS TODAY: a tier that was never opened answers with the mirror's own address for
 *      every (block, layer) and row -1, so the copy is today's, byte for byte; ensure() moves nothing;
 *   2. SWITCH ON IS IDENTICAL BYTES: after the tier fills rows -- from an extent it read back and
 *      from the mirror -- the seam serves the same bytes at every (block, layer) of the table, and
 *      the row really was the source (row >= 0, a plane address, not the mirror's);
 *   3. A POISONED BLOCK FAILS THE STEP: one payload byte flipped in the ring behind the store's back
 *      makes ensure() answer an error, marks the block bad and leaves it with NO row -- the seam
 *      never serves it, and it fails again on every later call;
 *   4. AN EVICTED BLOCK IS WRITTEN BACK AND RE-READ BYTE-EXACT: a row's block goes to the store at
 *      eviction (write-on-eviction), comes back through the store's CRC-checked read into a (new)
 *      row, and the seam's bytes equal the mirror's at every layer -- also when the reads and
 *      evictions cycle more blocks than the plane has rows.
 *
 * Geometry is the design's shape in miniature: three layers of 2 KiB a block (the QSA block is
 * 2 KiB a layer at the Flash-Next geometry), so one block is 6,144 B and its extent 8,192 B.
 */
#include "rad_test.h"
#include "mem/kvnvmetier.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t kBbytes   = 2048;   /* one layer's block bytes: the resolve's copy length */
constexpr int64_t kLayers   = 3;
constexpr int64_t kPayload  = kBbytes * kLayers;   /* one block, every layer: the store's extent */
constexpr int64_t kPitch    = 8192;                /* align_up(6144, 4096) */
constexpr int64_t kBlocks   = 64;                  /* the id space */
constexpr int64_t kRows     = 8;                   /* the plane */
constexpr int64_t kLayerStride = kBlocks * kBbytes;

uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

void fill(uint8_t* p, int64_t n, uint64_t tag) {
    uint64_t s = mix(tag ^ 0x5A5A5A5A5A5A5A5Aull);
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

/* The group's host mirror, id-addressed and layer-major exactly as kvstream/mirror.h lays it out:
 * layer l's block b at host + l * layer_stride + b * block_bytes. */
struct FakeMirror {
    std::vector<uint8_t> bytes;
    FakeMirror() : bytes((size_t)(kLayerStride * kLayers), 0) {
        for (int64_t l = 0; l < kLayers; ++l)
            for (int64_t b = 0; b < kBlocks; ++b)
                fill(bytes.data() + l * kLayerStride + b * kBbytes, kBbytes,
                     (uint64_t)(l * 1000 + b));
    }
    const uint8_t* at(int64_t layer, int64_t block) const {
        return bytes.data() + layer * kLayerStride + block * kBbytes;
    }
};

/* A FAKE block table: what a step's selection names, one row a sequence, `sel_pitch` entries a row
 * with the ids past `nsel` left as -1 (the attention's padding). */
struct FakeTable {
    std::vector<int32_t> ids;
    std::vector<int32_t> nsel;
    int64_t rows = 0, pitch = 0;
    FakeTable(int64_t r, int64_t p) : ids((size_t)(r * p), -1), nsel((size_t)r, 0), rows(r), pitch(p) {}
    /* `nsel` is CLAMPED to the row's pitch: a table that advertised more entries than it stored would
     * have the case read past its own vector (the over-run this case once had), and no launch may do
     * that either -- the attention declares its rows with the same pitch. */
    void set(int64_t row, const std::vector<int32_t>& v) {
        const int64_t n = (int64_t)v.size() < pitch ? (int64_t)v.size() : pitch;
        for (int64_t i = 0; i < pitch; ++i) ids[(size_t)(row * pitch + i)] = i < n ? v[(size_t)i] : -1;
        nsel[(size_t)row] = (int32_t)n;
    }
};

struct TierFixture {
    KVNvmeTier tier;
    std::unique_ptr<Aligned> plane;
    FakeMirror mirror;
    std::string path;

    /* Open with the geometry above and bind both buffers. `rows` 0 uses the fixture's own. */
    int open(int64_t rows = kRows) {
        path = radtest::tmp_path("kvnvmetier.ring");
        KVNvmeTier::Cfg c;
        c.path           = path;
        c.cap_bytes      = 32 * kPitch;
        c.blocks         = kBlocks;
        c.block_bytes    = kBbytes;
        c.n_layers       = kLayers;
        c.rows           = rows;
        c.generation     = 1;
        c.allow_buffered = true;
        int rc = tier.open(c);
        if (rc != RAD_OK) return rc;
        tier.bind_mirror(mirror.bytes.data(), kLayerStride);
        plane.reset(new Aligned(tier.plane_bytes()));
        if (!*plane) return RAD_E_NOMEM;
        rc = tier.bind_plane(plane->p, tier.plane_bytes());
        /* Every block of this fixture has long completed (the cases model a sequence after its
         * prefill): the tier copies only a FINAL block into a row (S5's incarnation rule), and the
         * engine reports a step's completions at its commit -- there is no such step here. */
        mark_all_final();
        return rc;
    }

    void mark_all_final() {
        std::vector<int32_t> all((size_t)kBlocks);
        for (int32_t b = 0; b < kBlocks; ++b) all[(size_t)b] = b;
        (void)tier.complete_blocks(all.data(), (int64_t)all.size());
    }

    /* THE SEAM, as the engine has it (arch/common/rad_arch.h): with the switch off the resolve is
     * today's op and its copy reads the mirror -- `mirror + b * block_bytes`, the old expression, with
     * no tier call at all; with it on the rows form asks the tier (KVNvmeTier::source, which is
     * r4d_kv_resolve.hip's kv_src()). */
    const uint8_t* seam(int32_t block, int64_t layer, int32_t* row) const {
        if (!tier.on()) {
            if (row) *row = -1;
            return mirror.at(layer, block);
        }
        return tier.source(block, layer, row);
    }

    /* A launch of the whole fake table: every entry of every row copied through the seam, layer by
     * layer, compared against the mirror. Counts the entries that came from a row. */
    int64_t verify_table(const FakeTable& t, int64_t* mismatch) {
        *mismatch = 0;
        int64_t from_row = 0;
        for (int64_t r = 0; r < t.rows; ++r) {
            for (int64_t i = 0; i < (int64_t)t.nsel[(size_t)r]; ++i) {
                const int32_t b = t.ids[(size_t)(r * t.pitch + i)];
                for (int64_t l = 0; l < kLayers; ++l) {
                    int32_t row = -1;
                    const uint8_t* src = seam(b, l, &row);
                    if (row >= 0) ++from_row;
                    if (!src || std::memcmp(src, mirror.at(l, b), (size_t)kBbytes) != 0) ++*mismatch;
                }
            }
        }
        return from_row;
    }
};

/* Poison one payload byte of `block`'s extent in the ring file, behind the store's back (the S1
 * case's rule: fsync puts it where the next O_DIRECT pread has to see it). The index still holds the
 * CRC of the bytes that were written, so the store must refuse the extent. */
int poison_extent(KVNvmeTier& t, const std::string& path, int32_t block) {
    const int32_t ext = t.store().extent_of((uint64_t)block);
    if (ext < 0) return -1;
    const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) return -2;
    uint8_t bad = 0x5A;
    const ssize_t w = ::pwrite(fd, &bad, 1, (off_t)((int64_t)ext * t.pitch() + 100));
    ::fsync(fd);
    ::close(fd);
    return w == 1 ? 0 : -3;
}

}  /* namespace */

TEST(switch_off_is_today_byte_for_byte) {
    /* No open() at all: the tier a start without RADIANCE_KV_NVME has. Every seam answer is today's
     * source -- the mirror's own address -- so a launch is the copy it always was. */
    TierFixture f;   /* nothing opened */
    CHECK(!f.tier.on());
    int64_t mism = 0;
    int64_t from_row = 0;
    FakeTable t(2, 8);
    t.set(0, { 0, 1, 2, 3, 63 });                  /* a selection over the whole id space */
    t.set(1, { 7, 7, 50 });                        /* a repeat, and a high id */
    for (int64_t r = 0; r < t.rows; ++r) {
        for (int64_t i = 0; i < (int64_t)t.nsel[(size_t)r]; ++i) {
            const int32_t b = t.ids[(size_t)(r * t.pitch + i)];
            for (int64_t l = 0; l < kLayers; ++l) {
                int32_t row = -1;
                const uint8_t* src = f.seam(b, l, &row);
                /* Today's expression, verbatim. */
                const uint8_t* today = f.mirror.bytes.data() + l * kLayerStride + (int64_t)b * kBbytes;
                CHECK_EQ(src, today);
                CHECK_EQ(row, -1);
                if (!src || std::memcmp(src, today, (size_t)kBbytes) != 0) ++mism;
                if (row >= 0) ++from_row;
            }
        }
    }
    CHECK_EQ(mism, int64_t{0});
    CHECK_EQ(from_row, int64_t{0});
    /* Nothing of the tier exists: no store, no plane, no map, no rows. */
    CHECK_EQ(f.tier.store().extents(), int64_t{0});
    CHECK(f.tier.row_map() == nullptr);
    CHECK(f.tier.plane_layer(0) == nullptr);
    CHECK_EQ(f.tier.plane_bytes(), int64_t{0});
    /* ensure() is a no-op when off: nothing to fetch, nothing allocated. */
    int64_t fetched = -1;
    CHECK_EQ(f.tier.ensure(3, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(f.tier.row_hits.load(), int64_t{0});
    CHECK_EQ(f.tier.from_store.load() + f.tier.from_mirror.load(), int64_t{0});
}

TEST(switch_on_serves_the_same_bytes) {
    TierFixture f;
    REQUIRE_EQ(f.open(), RAD_OK);
    CHECK(f.tier.on());
    CHECK_EQ(f.tier.rows(), kRows);
    CHECK_EQ(f.tier.pitch(), kPitch);
    CHECK_EQ(f.tier.plane_bytes(), kRows * kLayers * kBbytes);
    CHECK_EQ(f.tier.row_map()[0], -1);

    FakeTable t(2, 8);
    t.set(0, { 0, 1, 2, 3, 63 });
    t.set(1, { 7, 7, 50 });

    /* Every block absent: the seam is the mirror, and every layer matches it. */
    int64_t mism = 0;
    CHECK_EQ(f.verify_table(t, &mism), int64_t{0});
    CHECK_EQ(mism, int64_t{0});

    /* Fill rows for the table (from the mirror, which is the authority S2 keeps) and check that the
     * seam's source MOVED to a row while its bytes did not.
     *
     * The table names block 7 TWICE (so a repeat entry is exercised), and a selection repeats a block
     * often: of its 8 entries 7 fill a row and the repeat is a row hit. That is the first of the two
     * hits this case counts -- a block fetched twice would show 8 fills here, which is the defect
     * these numbers pin down. */
    int64_t fetched = 0, moved = 0;
    for (int64_t r = 0; r < t.rows; ++r)
        for (int64_t i = 0; i < (int64_t)t.nsel[(size_t)r]; ++i) {
            const int32_t b = t.ids[(size_t)(r * t.pitch + i)];
            REQUIRE_EQ(f.tier.ensure(b, &fetched), RAD_OK);
            moved += fetched;
        }
    CHECK_EQ(moved, int64_t{7});                     /* 7 distinct blocks, each filled once */
    CHECK_EQ(f.tier.from_mirror.load(), int64_t{7});
    CHECK_EQ(f.tier.from_store.load(), int64_t{0});
    CHECK_EQ(f.tier.row_hits.load(), int64_t{1});     /* block 7's repeat entry */
    const int64_t from_row = f.verify_table(t, &mism);
    CHECK_EQ(mism, int64_t{0});
    CHECK(from_row > 0);
    CHECK_EQ(from_row, (int64_t)(5 + 3) * kLayers);   /* every entry of both rows, every layer */
    /* The block really is at a row, and the address is the plane's -- not the mirror's. */
    for (int32_t b : { 0, 1, 2, 3, 63, 7, 50 }) {
        const int32_t row = f.tier.row_map()[b];
        CHECK(row >= 0);
        int32_t row2 = -1;
        const uint8_t* src = f.seam(b, 1, &row2);
        CHECK_EQ(row2, row);
        const uint8_t* plane_row = f.tier.plane_layer(1) + (int64_t)row * kBbytes;
        CHECK_EQ(src, plane_row);
        CHECK(std::memcmp(src, f.mirror.at(1, b), (size_t)kBbytes) == 0);
    }
    /* An id outside the space, or a layer outside the group, has no address at all: the seam says so
     * (a caller that got a pointer instead would read memory nothing filled). */
    {
        int32_t bad_row = 1234;
        CHECK(f.tier.source(kBlocks, 0, &bad_row) == nullptr);
        CHECK_EQ(bad_row, -1);
        CHECK(f.tier.source(-1, 0, &bad_row) == nullptr);
        CHECK(f.tier.source(3, kLayers, &bad_row) == nullptr);
        CHECK_EQ(bad_row, -1);
    }
    /* A hit is a hit: this ensure moved no bytes and filled nothing. Two hits by now -- block 7's
     * repeat entry above and this one -- and every block filled exactly once. */
    fetched = -1;
    CHECK_EQ(f.tier.ensure(3, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(f.tier.from_mirror.load() + f.tier.from_store.load(), int64_t{7});
    CHECK_EQ(f.tier.row_hits.load(), int64_t{2});
}

TEST(a_poisoned_block_fails_the_step_and_never_gets_a_row) {
    TierFixture f;
    REQUIRE_EQ(f.open(), RAD_OK);
    /* Put the block in the store through the write path, with its CRC taken over the bytes written. */
    REQUIRE_EQ(f.tier.write_back(11), RAD_OK);
    f.tier.flush();
    CHECK_EQ(f.tier.store().crc_fail.load(), int64_t{0});

    /* Its row is the mirror's (no extent read yet); the read path now takes it from the store. */
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(11, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.from_store.load(), int64_t{1});
    CHECK_EQ(f.tier.from_mirror.load(), int64_t{0});

    /* Take the row away and poison the extent behind the store's back. */
    REQUIRE_EQ(f.tier.evict(11), RAD_OK);
    f.tier.flush();
    REQUIRE_EQ(poison_extent(f.tier, f.path, 11), 0);

    /* The read must be refused: an error, the block marked bad, and NO row -- the seam keeps
     * answering the mirror, so the poisoned bytes are never what a launch reads. */
    fetched = -1;
    const int rc = f.tier.ensure(11, &fetched);
    CHECK(rc != RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
    CHECK(f.tier.bad(11));
    CHECK_EQ(f.tier.row_map()[11], -1);
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{1});
    CHECK(f.tier.store().crc_fail.load() >= 1);
    int32_t row = 1234;
    const uint8_t* src = f.seam(11, 0, &row);
    CHECK_EQ(row, -1);
    CHECK_EQ(src, f.mirror.at(0, 11));
    /* Every later call refuses it the same way: the block never becomes readable while it is bad. */
    CHECK(f.tier.ensure(11) != RAD_OK);
    CHECK_EQ(f.tier.row_map()[11], -1);
    /* An id outside the space is refused, not wrapped. */
    CHECK_EQ(f.tier.ensure(kBlocks), RAD_E_INVAL);
}

TEST(an_evicted_block_is_written_back_and_re_read_byte_exact) {
    TierFixture f;
    REQUIRE_EQ(f.open(), RAD_OK);
    int64_t fetched = 0;
    /* Fill a row from the mirror: the block is not in the store yet. */
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.from_mirror.load(), int64_t{1});
    CHECK_EQ(f.tier.store().extent_of(5), int32_t{-1});

    /* WRITE-ON-EVICTION: giving the row back puts the block in the store first. */
    REQUIRE_EQ(f.tier.evict(5), RAD_OK);
    CHECK_EQ(f.tier.row_map()[5], -1);
    f.tier.flush();
    CHECK_EQ(f.tier.store().extent_of(5) >= 0, true);
    CHECK_EQ(f.tier.write_backs.load(), int64_t{1});
    CHECK_EQ(f.tier.store().writes.load(), int64_t{1});

    /* READ PATH: back through the store's CRC-checked read, into a row, byte-exact every layer. */
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.from_store.load(), int64_t{1});
    CHECK_EQ(f.tier.row_map()[5] >= 0, true);
    FakeTable t(1, 4);
    t.set(0, { 5 });
    int64_t mism = 0;
    CHECK_EQ(f.verify_table(t, &mism), kLayers);
    CHECK_EQ(mism, int64_t{0});

    /* A second write-back is a no-op: the store already holds the block (it is a clean copy). */
    const int64_t wb = f.tier.write_backs.load();
    REQUIRE_EQ(f.tier.write_back(5), RAD_OK);
    f.tier.flush();
    CHECK_EQ(f.tier.write_backs.load(), wb);

    /* More blocks than rows (32 blocks, 8 rows): each block goes into a row, is read there, and gives
     * its row back through evict() -- the only way a row is ever reused, since the tier never moves a
     * row a launch could still be reading. On its way out every block is written to the store, and
     * from the second pass on it comes back through the store's CRC-checked read: byte-exact, and
     * never another block's bytes. */
    FakeTable big(1, 32);                              /* one row of 32 ids: the table's pitch is its */
    std::vector<int32_t> ids;
    for (int32_t b = 0; b < 32; ++b) ids.push_back(b);
    big.set(0, ids);
    CHECK_EQ(big.nsel[0], int32_t{32});
    for (int pass = 0; pass < 3; ++pass) {
        for (int32_t b = 0; b < 32; ++b) {
            REQUIRE_EQ(f.tier.ensure(b, &fetched), RAD_OK);
            for (int64_t l = 0; l < kLayers; ++l) {
                int32_t row = -1;
                const uint8_t* src = f.seam(b, l, &row);
                REQUIRE(src != nullptr);
                CHECK(row >= 0);                       /* it really is in a row right now */
                CHECK_EQ(std::memcmp(src, f.mirror.at(l, b), (size_t)kBbytes), 0);
            }
            REQUIRE_EQ(f.tier.evict(b), RAD_OK);       /* write-on-eviction, then a free row */
        }
        const int64_t r = f.verify_table(big, &mism);
        CHECK_EQ(mism, int64_t{0});
        CHECK_EQ(r, int64_t{0});                       /* nothing is resident after the sweep */
        f.tier.flush();
    }
    /* The whole flow, counted: 3 x 32 sweeps + block 5's evict above = 97 evictions; 98 ensure calls
     * of which ONE was a hit (block 5 was still in its row when the first sweep reached it), so 97
     * fills: 32 from the mirror (block 5's first read and the first sweep) and 65 from the store (the
     * first read-back above and the two later sweeps). Nothing ever found the plane full. */
    CHECK_EQ(f.tier.evictions.load(), int64_t{97});
    CHECK_EQ(f.tier.row_hits.load(), int64_t{1});
    CHECK_EQ(f.tier.from_mirror.load(), int64_t{32});
    CHECK_EQ(f.tier.from_store.load(), int64_t{65});
    CHECK_EQ(f.tier.from_mirror.load() + f.tier.from_store.load(), int64_t{97});
    CHECK_EQ(f.tier.rows_full.load(), int64_t{0});
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
    /* The report names the counters a start's line prints. */
    const std::string rep = f.tier.report();
    CHECK(rep.find("nvme kv tier:") != std::string::npos);
}

/* THE REUSE INVARIANT the engine needs (design 1206 S2, and the reason it is not a policy detail):
 * the engine issues a step ahead, so a launch still in flight may be reading any row this side still
 * maps. A row therefore comes back into circulation ONLY through the caller's evict() -- the
 * statement that nothing reads the block any more -- never through the tier's own choice. A plane
 * that is full refuses (RAD_E_NOMEM, counted as `plane full`) and the caller falls back to the mirror. */
TEST(a_row_is_reused_only_when_the_caller_evicts_it) {
    TierFixture f;
    REQUIRE_EQ(f.open(2), RAD_OK);   /* two rows: the plane is full after two blocks */
    for (int32_t b = 0; b < 2; ++b) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.ensure(2), RAD_E_NOMEM);   /* full: nothing is taken from blocks already shown */
    CHECK_EQ(f.tier.row_map()[2], -1);
    CHECK_EQ(f.tier.row_map()[0], 0);
    CHECK_EQ(f.tier.row_map()[1], 1);
    CHECK_EQ(f.tier.rows_full.load(), int64_t{1});
    /* A pinned row is the caller's: evict() refuses it until it is given back. */
    REQUIRE_EQ(f.tier.pin(0), RAD_OK);
    CHECK_EQ(f.tier.evict(0), RAD_E_STATE);
    CHECK_EQ(f.tier.row_map()[0], 0);
    REQUIRE_EQ(f.tier.unpin(0), RAD_OK);
    /* The one legal way to free a row: the caller says it is done with the block. */
    REQUIRE_EQ(f.tier.evict(0), RAD_OK);
    CHECK_EQ(f.tier.row_map()[0], -1);
    REQUIRE_EQ(f.tier.ensure(2), RAD_OK);
    CHECK_EQ(f.tier.row_map()[2], 0);
    CHECK_EQ(f.tier.write_backs.load(), int64_t{1});   /* evict() put block 0 in the store first */
}

RAD_TEST_MAIN()
