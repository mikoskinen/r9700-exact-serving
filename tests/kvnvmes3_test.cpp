/* kvnvmes3_test.cpp -- the NVMe KV tier's row CACHE: fetch on miss (design/NVME-KV-DESIGN-1206.md
 * §4 S3; core/mem/kvnvmetier.h, "the doorbell"), host only, no device and no engine: the tier through
 * a fake block table and a fake step, as kvnvmes5_test.cpp drives the write-at-completion path.
 *
 * What is proved, case by case:
 *
 *   1. A FINAL BLOCK'S ROW IS EVICTED AND THE RESOLVE FETCHES IT BACK FROM THE STORE. The block's
 *      extent was written from the row at its completion (S5); the row goes back; the resolve's seam
 *      (source(), the rule kv_resolve_rows' copy step is) answers no address; ensure() reads the
 *      extent (CRC checked), publishes the row map, and the served bytes are the block's final ones,
 *      every layer. `from_store` counts the fill.
 *   2. THE POLICY LOWERS THE LEAST RECENTLY USED, ONE STEP AHEAD. Under NOMIRROR the plane keeps a
 *      free-row reserve for the next build and the doorbell; maintain_reserve() lowers the oldest
 *      unpinned rows (parked, THE GUARD), never a pinned one, and never a row the current step read;
 *      the lowered rows come back through ensure() from the store, the recent ones are hits.
 *   3. THE DOORBELL FETCHES A MISSING FINAL BLOCK INTO A FREE ROW. A resolve that finds a FINAL block
 *      with no row rings the pinned entry the kernel writes; the tier's service reads the extent into
 *      a free row, publishes the row map and answers the row, and the seam then serves the block's own
 *      bytes. The ack echo makes a second pass a no-op.
 *   4. THE DOORBELL'S ALARM STAYS: a FINAL block the store does not hold (note_complete marked it, no
 *      extent was written) is answered FAILED, is NOT condemned, and gets no row -- the kernel's strict
 *      latch fails that step by name; and a full plane answers FAILED rather than reusing a row (a
 *      launch in flight may name every row there is).
 *   5. THE EVICTION-REFUSED-WHILE-PINNED CONTRACT HOLDS: evict() refuses a pinned row, and takes it
 *      once it is unpinned.
 *   6. A FULL PLANE IS A CACHE EVENT FOR THE FETCH DRIVER, NOT THE STEP'S FAILURE: under NOMIRROR
 *      ensure_ids() defers the ids it has no row for (counted `missing`, the doorbell's business) and
 *      the batch answers RAD_OK; without the row cache it is S4's RAD_E_NOMEM, byte for byte.
 *   7. NOTHING IS ARMED WITHOUT NOMIRROR OR WITHOUT THE CACHE: the mirror's tier has no doorbell and
 *      every line of it is S2's/S3's.
 *   8. S3-P: A STAGED PASS'S FILL RE-ADOPTS THE PARKED ROWS (no byte moved, no store read) and the
 *      reserve lowers nothing until the window closes -- the arithmetic the 1M cold's NOMIRROR stop
 *      is made of.
 *   9. S3-P: A ROW WHOSE COPIES HAVE LANDED IS TAKEN BACK IN THE PASS (free at once, its extent the
 *      re-fetch's source), a pinned row is never taken, and without a window the parking is S3's.
 *
 * Geometry is the miniature the other tier tests use: three layers of 2 KiB a block (one block 6,144
 * B, extent 8,192 B).
 */
#include "rad_test.h"
#include "mem/kvnvme.h"
#include "mem/kvnvmetier.h"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t kBbytes      = 2048;   /* one layer's block bytes: the resolve's copy length */
constexpr int64_t kLayers      = 3;
constexpr int64_t kPitch       = 8192;   /* align_up(3 x 2048, 4096) */
constexpr int64_t kBlocks      = 64;     /* the id space */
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

/* The group's host mirror, as kvstream/mirror.h lays it out: layer l's block b at
 * host + l * layer_stride + b * block_bytes. Its bytes are the truth a block's extent is written
 * from (S5's completion gathers them when the tier holds no row). */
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

/* The tier's doorbell, exactly as libr4d's kv_resolve_kernel writes and reads it (the layout is
 * core/mem/kvnvmetier.h's, "the doorbell"): the header at final_map() + align_up(blocks, 64), then
 * 16-byte entries { i32 block; u32 req; u32 ack; i32 row }. This is the "kernel's" side of a miss. */
struct BellView {
    volatile uint8_t* hdr = nullptr;

    explicit BellView(const KVNvmeTier& tier) {
        const int64_t off = (kBlocks + KVNvmeTier::kBellAlign - 1) / KVNvmeTier::kBellAlign * KVNvmeTier::kBellAlign;
        hdr = const_cast<uint8_t*>(tier.final_map()) + off;
    }
    bool armed() const { return hdr != nullptr; }
    volatile uint32_t* ent(int64_t slot) const {
        return (volatile uint32_t*)(hdr + KVNvmeTier::kBellHeader) + (size_t)(4 * slot);
    }
    /* What the kernel does: block, the request as ack + 1, the header's bound, then a poll. */
    void ring(int64_t slot, int32_t block) const {
        volatile uint32_t* e = ent(slot);
        const uint32_t req = e[2] + 1u;
        e[0] = (uint32_t)block;
        e[1] = req;
        *(volatile uint32_t*)hdr = (uint32_t)(slot + 1);
    }
    bool answered(int64_t slot) const { return ent(slot)[1] == ent(slot)[2]; }
    int32_t answer(int64_t slot) const { return (int32_t)ent(slot)[3]; }
};

struct Fixture {
    KVNvmeTier tier;
    std::unique_ptr<Aligned> plane;
    FakeMirror mirror;
    std::string path;

    int open(int64_t rows, bool nomirror, bool wac, bool row_cache, int64_t reserve,
             const std::string& tag = "", int64_t floor = 0) {
        path = radtest::tmp_path("kvnvmes3" + tag + ".ring");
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
        c.write_at_completion = wac;
        c.row_cache           = row_cache;
        c.row_reserve         = reserve;
        c.fill_floor          = floor;
        const int rc = tier.open(c);
        if (rc != RAD_OK) return rc;
        tier.bind_mirror(mirror.bytes.data(), kLayerStride);
        plane.reset(new Aligned(tier.plane_bytes()));
        if (!*plane) return RAD_E_NOMEM;
        return tier.bind_plane(plane->p, tier.plane_bytes());
    }

    /* The step's completion: every listed block's last token has been committed (final), and with
     * write-at-completion its bytes are in the store before the call returns. */
    int complete(const std::vector<int32_t>& blocks) {
        return tier.complete_blocks(blocks.data(), (int64_t)blocks.size());
    }

    /* Every layer of `block` through the seam against the mirror: 0 when they agree. */
    int64_t mismatch(int32_t block) const {
        int64_t n = 0;
        for (int64_t l = 0; l < kLayers; ++l) {
            int32_t row = -1;
            const uint8_t* src = tier.source(block, l, &row);
            if (!src || std::memcmp(src, mirror.at(l, block), (size_t)kBbytes) != 0) ++n;
        }
        return n;
    }

    const uint8_t* plane_at(int32_t block, int64_t layer) const {
        const int32_t row = tier.row_of(block);
        if (row < 0) return nullptr;
        return tier.plane_layer(layer) + (int64_t)row * kBbytes;
    }
};

}  /* namespace */

/* ------------------------------ (1) a final block's row is evicted and the resolve fetches it back */
TEST(a_final_block_row_is_evicted_and_the_resolve_fetches_it_back) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/2, "s3a"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) CHECK(f.tier.is_final(b));
    for (int32_t b : done) CHECK(f.tier.store().resident((uint64_t)b));

    /* The resolve's fetch filled a row from the store; the seam serves the block's own bytes. */
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(2, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK(f.tier.row_of(2) >= 0);
    CHECK_EQ(f.mismatch(2), int64_t{0});
    const int64_t from_store = f.tier.from_store.load();

    /* THE EVICTION: the caller states nothing reads the block any more (evict()'s contract); the
     * extent is already the row's bytes, so write-on-eviction adds nothing. */
    REQUIRE_EQ(f.tier.evict(2), RAD_OK);
    CHECK_EQ(f.tier.row_of(2), int32_t{-1});
    int32_t row = 0;
    CHECK(f.tier.source(2, 0, &row) == nullptr);   /* NOMIRROR: no row, no address (the seam's -1) */
    CHECK_EQ(row, int32_t{-1});

    /* THE RESOLVE'S MISS: the same ensure() reads the store's extent back (CRC + incarnation) and
     * publishes the row map with the block's FINAL bytes -- the row is indistinguishable from the
     * one the device wrote. */
    fetched = 0;
    REQUIRE_EQ(f.tier.ensure(2, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK(f.tier.row_of(2) >= 0);
    CHECK_EQ(f.tier.from_store.load(), from_store + 1);
    CHECK_EQ(f.tier.stale_extent.load(), int64_t{0});
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
    CHECK_EQ(f.mismatch(2), int64_t{0});
    for (int64_t l = 0; l < kLayers; ++l)
        CHECK_EQ(std::memcmp(f.plane_at(2, l), f.mirror.at(l, 2), (size_t)kBbytes), 0);
}

/* ------------------------------- (2) the policy lowers the least recently used, one step ahead */
TEST(the_cache_lowers_the_lru_and_the_recent_survive) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3b"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    /* Fill every row, in an order that makes the LRU order explicit (4 and 5 are the newest). */
    for (int32_t b : {0, 1, 2, 3, 4, 5}) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    for (int32_t b : {4, 5}) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);   /* touched last */
    CHECK_EQ(f.tier.free_rows(), int64_t{2});                        /* 8 rows, 6 used */

    /* THE RESERVE: 4 free rows plus the two parked for the next commit. The oldest go: 0 and 1. */
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{2});
    CHECK_EQ(f.tier.cache_evictions.load(), int64_t{2});
    CHECK_EQ(f.tier.row_of(0), int32_t{-1});
    CHECK_EQ(f.tier.row_of(1), int32_t{-1});
    for (int32_t b : {2, 3, 4, 5}) CHECK(f.tier.row_of(b) >= 0);
    /* THE GUARD: the lowered rows are PARKED -- not yet free -- and a read of one now is a store
     * fetch into a row that is still free (the two that were). */
    CHECK_EQ(f.tier.free_rows(), int64_t{2});
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(0, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});            /* from the store: the extent was written at completion */
    CHECK_EQ(f.mismatch(0), int64_t{0});
    const int64_t hits = f.tier.row_hits.load();
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});            /* the recent row was never taken: a hit */
    CHECK_EQ(f.tier.row_hits.load(), hits + 1);

    /* A pinned row is never a victim, however cold. */
    REQUIRE_EQ(f.tier.pin(2), RAD_OK);
    const int64_t lowered = f.tier.cache_evictions.load();
    (void)f.tier.maintain_reserve();
    CHECK_EQ(f.tier.row_of(2) >= 0, true);
    CHECK_EQ(f.tier.cache_evictions.load() >= lowered, true);
}

/* ------------------------------------------ (3) the doorbell fetches a missing final block */
TEST(the_doorbell_fetches_a_missing_final_block_into_a_free_row) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/2, "s3c"), RAD_OK);
    CHECK(f.tier.bell_armed());
    const std::vector<int32_t> done = {0, 1, 2, 3};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    REQUIRE_EQ(f.tier.evict(1), RAD_OK);       /* the resolve will find no row for block 1 */
    CHECK_EQ(f.tier.row_of(1), int32_t{-1});
    const int64_t from_store = f.tier.from_store.load();

    /* THE RING, exactly as the kernel writes it, then the service's answer. */
    BellView bell(f.tier);
    REQUIRE(bell.armed());
    bell.ring(0, 1);
    CHECK(!bell.answered(0));
    CHECK_EQ(f.tier.bell_service(), int64_t{1});
    CHECK(bell.answered(0));
    CHECK(bell.answer(0) >= 0);
    CHECK_EQ(bell.answer(0), f.tier.row_of(1));
    CHECK_EQ(f.tier.bell_fetches.load(), int64_t{1});
    CHECK_EQ(f.tier.from_store.load(), from_store + 1);
    CHECK_EQ(f.mismatch(1), int64_t{0});       /* the resolve's copy now reads the block's own bytes */
    CHECK_EQ(f.tier.bell_refused.load(), int64_t{0});

    /* The ack's echo: the same entry is not served twice. */
    CHECK_EQ(f.tier.bell_service(), int64_t{0});
    CHECK_EQ(f.tier.bell_fetches.load(), int64_t{1});

    /* A second entry (the kernel claims its entries with one shared counter, so they are dense). */
    REQUIRE_EQ(f.tier.evict(3), RAD_OK);
    bell.ring(1, 3);
    CHECK_EQ(f.tier.bell_service(), int64_t{1});
    CHECK_EQ(bell.answer(1), f.tier.row_of(3));
    CHECK_EQ(f.mismatch(3), int64_t{0});
}

/* ------------------------------------------------- (4) the alarm: absent, and a full plane */
TEST(the_doorbell_refuses_an_absent_block_and_a_full_plane) {
    /* ABSENT: a FINAL block with no extent (note_complete marks it on a rank that owns no store)
     * is answered FAILED, makes no row and is not condemned -- absent is not corruption. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/2, "s3d"), RAD_OK);
    const int32_t seven[1] = {7};
    REQUIRE_EQ(f.tier.note_complete(seven, 1), RAD_OK);
    CHECK(f.tier.is_final(7));
    CHECK_EQ(f.tier.store().extent_of(7), int32_t{-1});
    BellView bell(f.tier);
    bell.ring(0, 7);
    CHECK_EQ(f.tier.bell_service(), int64_t{1});
    CHECK(bell.answered(0));
    CHECK_EQ(bell.answer(0), int32_t{-1});
    CHECK_EQ(f.tier.bell_refused.load(), int64_t{1});
    CHECK_EQ(f.tier.absent.load() > 0, true);   /* the fill's verdict: absent, not bad */
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
    CHECK_EQ(f.tier.row_of(7), int32_t{-1});

    /* A FULL PLANE: the service takes a FREE row only -- never a row a launch in flight may name --
     * so with none free it answers FAILED and every resident row keeps its block. */
    Fixture g;
    REQUIRE_EQ(g.open(/*rows=*/2, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/1, "s3e"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3};
    REQUIRE_EQ(g.complete(done), RAD_OK);
    REQUIRE_EQ(g.tier.ensure(0), RAD_OK);
    REQUIRE_EQ(g.tier.ensure(1), RAD_OK);
    CHECK_EQ(g.tier.free_rows(), int64_t{0});
    BellView gb(g.tier);
    gb.ring(0, 3);
    CHECK_EQ(g.tier.bell_service(), int64_t{1});
    CHECK_EQ(gb.answer(0), int32_t{-1});
    CHECK_EQ(g.tier.bell_refused.load(), int64_t{1});
    CHECK_EQ(g.tier.row_of(0) >= 0 && g.tier.row_of(1) >= 0, true);   /* nothing was rewritten */
    CHECK_EQ(g.tier.row_of(3), int32_t{-1});
    CHECK_EQ(g.mismatch(0) + g.mismatch(1), int64_t{0});
}

/* ------------------------------------------ (5) the eviction-refused-while-pinned contract */
TEST(an_eviction_is_refused_while_pinned) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/4, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/1, "s3f"), RAD_OK);
    const std::vector<int32_t> done = {0};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    REQUIRE_EQ(f.tier.ensure(0), RAD_OK);
    REQUIRE_EQ(f.tier.pin(0), RAD_OK);
    CHECK_EQ(f.tier.evict(0), RAD_E_STATE);        /* the caller's pin: only unpin() gives it back */
    CHECK(f.tier.row_of(0) >= 0);
    REQUIRE_EQ(f.tier.unpin(0), RAD_OK);
    CHECK_EQ(f.tier.evict(0), RAD_OK);
    CHECK_EQ(f.tier.row_of(0), int32_t{-1});
    CHECK_EQ(f.tier.evictions.load(), int64_t{1});
}

/* -------------------------- (6) a full plane is a cache event for the fetch driver under NOMIRROR */
TEST(the_fetch_driver_defers_a_full_plane_instead_of_failing) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/2, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/1, "s3g"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    const std::vector<int32_t> sel = {0, 1, 2, 3};
    int64_t fetched = -1, missing = -1;
    CHECK_EQ(f.tier.ensure_ids(sel.data(), (int64_t)sel.size(), &fetched, &missing), RAD_OK);
    CHECK_EQ(fetched, int64_t{2});                 /* the plane's two rows */
    CHECK_EQ(missing, int64_t{2});                 /* the doorbell's business, not the step's */
    CHECK_EQ(f.tier.rows_full.load(), int64_t{2});
    CHECK_EQ(f.mismatch(0) + f.mismatch(1), int64_t{0});
    CHECK_EQ(f.tier.row_of(2), int32_t{-1});       /* no row: the resolve rings for it */
    CHECK_EQ(f.tier.row_of(3), int32_t{-1});

    /* THE CONTROL: without the row cache it is S4's answer, byte for byte. */
    Fixture g;
    REQUIRE_EQ(g.open(/*rows=*/2, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/false,
                      /*reserve=*/0, "s3h"), RAD_OK);
    REQUIRE_EQ(g.complete(done), RAD_OK);
    CHECK_EQ(g.tier.ensure_ids(sel.data(), (int64_t)sel.size(), &fetched, &missing), RAD_E_NOMEM);
    CHECK_EQ(g.tier.rows_full.load(), int64_t{1});
}

/* --------------------------------------- (7) nothing is armed without NOMIRROR or the cache */
TEST(the_cache_is_nomirror_only) {
    Fixture mirror_side;
    REQUIRE_EQ(mirror_side.open(/*rows=*/4, /*nomirror=*/false, /*wac=*/false, /*row_cache=*/true,
                                /*reserve=*/2, "s3i"), RAD_OK);
    CHECK(!mirror_side.tier.bell_armed());         /* the mirror's tier: S2's plane, no doorbell */
    CHECK_EQ(mirror_side.tier.row_reserve(), int64_t{0});
    BellView b(mirror_side.tier);
    CHECK(b.armed());                              /* the map itself exists; the bell was never read */

    Fixture nomirror_plain;
    REQUIRE_EQ(nomirror_plain.open(/*rows=*/4, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/false,
                                   /*reserve=*/0, "s3j"), RAD_OK);
    CHECK(!nomirror_plain.tier.bell_armed());      /* S4's plane of requirements, byte for byte */
    CHECK_EQ(nomirror_plain.tier.row_reserve(), int64_t{0});

    /* The layout the kernel computes from its `fin` operand and `blocks` is the one this side
     * allocates: align_up(64, 64) + 64 bytes of header + 4096 entries of 16 B. */
    CHECK_EQ(KVNvmeTier::bell_bytes(kBlocks),
             int64_t{64 + KVNvmeTier::kBellHeader + KVNvmeTier::kBellCap * KVNvmeTier::kBellEntry});
}

/* -------------------- (8) S3-P: a staged pass's fill re-adopts the parked rows and keeps them */
TEST(a_staged_pass_readopts_the_parked_rows_and_holds_the_reserve) {
    /* The 1M cold's arithmetic at the miniature: 8 rows, 8 staged blocks, the reserve 4 (clamped to
     * rows/2). Without the window the policy parks 4 of the 8 the pass stages -- the pass then reads
     * them back from the store and has no free row left for its own tail (the gate's `plane full 1`).
     * With the window open the parked rows are re-adopted (no byte moved, no store read) and the
     * reserve waits for the commit. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3k"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});

    /* THE WINDOW: every staged row stays, and the reserve lowers nothing while it is open. (No
     * maintain_reserve ran before the window, so nothing is parked yet: stage_open adopts 0 and the
     * suppression is what keeps the eight staged rows in the plane.) */
    CHECK_EQ(f.tier.stage_open(), int64_t{0});
    CHECK(f.tier.stage_pass());
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{0});   /* suppressed: the free rows are the fill's */
    for (int32_t b : done) CHECK(f.tier.row_of(b) >= 0);
    const int64_t from_store = f.tier.from_store.load();
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);   /* every one a HIT */
    CHECK_EQ(f.tier.from_store.load(), from_store);

    /* A WINDOW OPENED ON PARKED ROWS RE-ADOPTS THEM: the reserve's four, bytes unmoved, no read. */
    Fixture p;
    REQUIRE_EQ(p.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3k2"), RAD_OK);
    REQUIRE_EQ(p.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(p.tier.ensure(b), RAD_OK);
    CHECK_EQ(p.tier.maintain_reserve(), int64_t{4});   /* parked: free 0, four rows parked */
    CHECK_EQ(p.tier.free_rows(), int64_t{0});
    const int64_t parked_store = p.tier.from_store.load();
    CHECK_EQ(p.tier.stage_open(), int64_t{4});
    CHECK_EQ(p.tier.stage_readopts.load(), int64_t{4});
    for (int32_t b : done) CHECK(p.tier.row_of(b) >= 0);
    CHECK_EQ(p.tier.from_store.load(), parked_store);  /* re-adoption moves no byte */
    CHECK_EQ(p.tier.maintain_reserve(), int64_t{0});

    /* THE END OF THE WINDOW: the commit's reserve is kept as before -- 4 lowered, parked. */
    p.tier.stage_close();
    CHECK(!p.tier.stage_pass());
    const int64_t ev_before = p.tier.cache_evictions.load();
    CHECK_EQ(p.tier.maintain_reserve(), int64_t{4});
    CHECK_EQ(p.tier.cache_evictions.load(), ev_before + 4);
}

/* --------------------------- (9) S3-P: a row whose copies have landed is taken back in the pass */
TEST(a_staged_fill_takes_back_the_rows_whose_copies_landed) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/4, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/1, "s3l"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    REQUIRE_EQ(f.tier.stage_open(), int64_t{0});

    /* Pinned rows are the caller's (the step's own written blocks and its tails): never taken. */
    REQUIRE_EQ(f.tier.pin(0), RAD_OK);
    const std::vector<int32_t> take = {0, 1};
    CHECK_EQ(f.tier.stage_return(take.data(), (int64_t)take.size()), int64_t{1});
    CHECK_EQ(f.tier.row_of(0) >= 0, true);             /* the pinned one stays */
    CHECK_EQ(f.tier.row_of(1), int32_t{-1});
    CHECK_EQ(f.tier.free_rows(), int64_t{1});
    CHECK_EQ(f.tier.stage_returns.load(), int64_t{1});
    /* Its extent is the row's bytes (write-on-eviction found it resident): the re-fetch is exact. */
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(1, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.mismatch(1), int64_t{0});

    /* With no list in flight the fill may take any unpinned row: the LRU first (2 is the oldest --
     * 0 is pinned, 1 is the newest re-fetch). */
    CHECK_EQ(f.tier.stage_return_any(1), int64_t{1});
    CHECK_EQ(f.tier.row_of(2), int32_t{-1});
    CHECK_EQ(f.tier.row_of(1) >= 0, true);
    CHECK_EQ(f.tier.stage_kept.load(), int64_t{0});
    CHECK_EQ(f.tier.stage_returns.load(), int64_t{2});

    /* THE CONTROL: without a window every line is S3's -- a parked row is freed only at the commit. */
    Fixture g;
    REQUIRE_EQ(g.open(/*rows=*/4, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/1, "s3m"), RAD_OK);
    REQUIRE_EQ(g.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(g.tier.ensure(b), RAD_OK);
    CHECK_EQ(g.tier.maintain_reserve(), int64_t{1});
    CHECK_EQ(g.tier.free_rows(), int64_t{0});          /* parked, not free (THE GUARD) */
    CHECK_EQ(g.tier.stage_returns.load(), int64_t{0});
    CHECK_EQ(g.tier.stage_readopts.load(), int64_t{0});
}

/* THE FILL FLOOR (08.12., the AgentX c32 stop): a CACHE fill must leave the tier's floor of free
 * rows -- the NEXT build's write rows (S6: every block a step's tokens land in needs a row before the
 * step is released), and the build runs before any parked row is released (THE GUARD). The stop's
 * table: reserve 16,384 / 65,536 / 131,072 / 200,000, the pass's carry reserve - 500 every time, and
 * the build left 208 / 656 / 208 / 560 free against a 1,024-row chunk. The floor's own consumers are
 * exempt: the build's reservation and the doorbell take the reserve's rows by design. */
TEST(the_fill_leaves_the_next_builds_rows) {
    Fixture f;
    /* 8 rows, a floor of 3: the fetch driver's fills stop at 3 free; the build takes the rest. */
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/2, "ff", /*floor=*/3), RAD_OK);
    std::vector<int32_t> all;
    for (int32_t b = 0; b < 6; ++b) all.push_back(b);
    REQUIRE_EQ(f.complete(all), RAD_OK);                    /* final, and their bytes in the store */
    for (int32_t b : {0, 1, 2, 3, 4})
        REQUIRE_EQ(f.tier.ensure(b), RAD_OK);               /* a fill: 8 -> 7 -> ... -> 3 free */
    CHECK_EQ(f.tier.free_rows(), int64_t{3});
    CHECK_EQ(f.tier.ensure(5), RAD_E_NOMEM);                /* a fill may not take the floor */
    CHECK_EQ(f.tier.free_rows(), int64_t{3});
    CHECK_EQ(f.tier.ensure_ids(&all[5], 1), RAD_OK);        /* the driver DEFERS it, not a failure */
    CHECK_EQ(f.tier.free_rows(), int64_t{3});
    REQUIRE_EQ(f.tier.reserve_rows(&all[5], 1), RAD_OK);    /* the build's rows ARE the floor's */
    CHECK_EQ(f.tier.row_of(5) >= 0, true);
    CHECK_EQ(f.tier.free_rows(), int64_t{2});
    /* The doorbell is the floor's other consumer: it takes the last rows a launch may need. */
    REQUIRE_EQ(f.tier.reserve_rows(&all[5], 1), RAD_OK);    /* re-armed, still one row */
    CHECK_EQ(f.tier.free_rows(), int64_t{2});
    f.tier.close();
}

RAD_TEST_MAIN()
