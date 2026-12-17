/* kvnvmeprefix_test.cpp -- the STORE-BACKED PREFIX TIER under NOMIRROR (design/NVME-KV-DESIGN-1206.md
 * §4 S4; core/mem/kvnvmetier.h "the prefix hit's store-backing verdict", core/kvstream/nvmetier.h
 * nvmetier_prefix_unbacked). Host only, no device and no engine: the tier through a fake block table,
 * as kvnvmes3_test.cpp drives the doorbell.
 *
 * What is proved, case by case:
 *
 *   1. A PREFIX HIT IS ADOPTABLE EXACTLY AS FAR AS THE STORE BACKS IT. Blocks completed under
 *      write-at-completion are FINAL and resident for their incarnation; the walk answers the whole
 *      run, and every block of it is then servable by the ordinary S3 paths (ensure() reads the
 *      extent, CRC- and incarnation-checked) with the block's own bytes -- the store-backed prefix
 *      tier's one promise. A block the tier never saw is not backed, and a block whose id's
 *      incarnation ended (forget_block: freed, its extent released) is not backed either.
 *   2. THE WALK IS A LEADING RUN, NOT A VERDICT ON THE WHOLE HIT: one unbacked block stops it at its
 *      own index, so the scheduler can cut the prefix there and recompute the rest (the same bytes
 *      rule A demands) instead of refusing the hit whole.
 *   3. A FOREIGN RE-WRITE OF THE ID'S EXTENT IS NOT BACKED: the store's index names an incarnation
 *      this tier never published for the id (a reused id's previous extent, a torn re-write), which
 *      is exactly what fill_row refuses -- so a read of it could never be served, and the walk says
 *      so before anything is adopted.
 *   4. THE VERDICT IS NOMIRROR'S ALONE: with the mirror the store's back is not needed (the mirror
 *      holds every block) and the walk never cuts; a tier that was never opened answers the whole
 *      run too (nothing has been written and nothing is cached to adopt).
 *   5. THE ADOPTED RUN IS EXACT END TO END: every block the walk backs resolves to the block's final
 *      bytes (every layer, through source()), from store, never from the mirror and never absent --
 *      the counters the cell's acceptance lines read.
 *
 * Geometry is the miniature the other tier tests use: three layers of 2 KiB a block (one block
 * 6,144 B, extent 8,192 B).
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

constexpr int64_t kBbytes      = 2048;
constexpr int64_t kLayers      = 3;
constexpr int64_t kBlocks      = 64;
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

/* The group's host mirror as kvstream/mirror.h lays it out. The truth a completion gathers from when
 * the tier holds no row (S5) and the bytes every copy in this file is compared against. */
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

struct Fixture {
    KVNvmeTier tier;
    std::unique_ptr<Aligned> plane;
    FakeMirror mirror;
    std::string path;

    int open(int64_t rows, bool nomirror, bool wac, bool row_cache, int64_t reserve,
             const std::string& tag = "") {
        path = radtest::tmp_path("kvnvmepfx" + tag + ".ring");
        KVNvmeTier::Cfg c;
        c.path                = path;
        c.cap_bytes           = 48 * 8192;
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
        /* The doorbell's and the staged fill's margins size themselves from the plane (rows / 8);
         * these cases state the verdict's own accounting, so both are OFF (as the S3 tests do). */
        const char* prev = std::getenv("RADIANCE_KV_NVME_BELL_KEEP");
        const std::string prev_s = prev ? prev : "";
        const char* prevk = std::getenv("RADIANCE_KV_NVME_FILL_KEEP");
        const std::string prevk_s = prevk ? prevk : "";
        setenv("RADIANCE_KV_NVME_BELL_KEEP", "0", 1);
        setenv("RADIANCE_KV_NVME_FILL_KEEP", "0", 1);
        const int rc = tier.open(c);
        if (prev) setenv("RADIANCE_KV_NVME_BELL_KEEP", prev_s.c_str(), 1);
        else      unsetenv("RADIANCE_KV_NVME_BELL_KEEP");
        if (prevk) setenv("RADIANCE_KV_NVME_FILL_KEEP", prevk_s.c_str(), 1);
        else       unsetenv("RADIANCE_KV_NVME_FILL_KEEP");
        if (rc != RAD_OK) return rc;
        tier.bind_mirror(mirror.bytes.data(), kLayerStride);
        plane.reset(new Aligned(tier.plane_bytes()));
        if (!*plane) return RAD_E_NOMEM;
        return tier.bind_plane(plane->p, tier.plane_bytes());
    }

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
};

}  /* namespace */

/* ------------------- (1) a hit is adoptable exactly as far as the store backs it */
TEST(a_prefix_hit_is_adoptable_as_far_as_the_store_backs_it) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true, /*reserve=*/2, "a"),
                RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) {
        CHECK(f.tier.is_final(b));
        CHECK(f.tier.store().resident((uint64_t)b));
    }

    /* Every completed block is backed: the walk answers the whole run. */
    CHECK_EQ(f.tier.prefix_backed_run(done.data(), (int64_t)done.size()), int64_t{6});
    CHECK_EQ(f.tier.prefix_unbacked.load(), int64_t{0});

    /* A block the tier never saw is not (the run stops at its index). */
    const std::vector<int32_t> with_new = {0, 1, 2, 40, 4, 5};
    CHECK_EQ(f.tier.prefix_backed_run(with_new.data(), (int64_t)with_new.size()), int64_t{3});
    CHECK_EQ(f.tier.prefix_unbacked.load(), int64_t{1});

    /* AN ID WHOSE INCARNATION ENDED is not backed: the free gives its extent back, so a hit on it
     * would be a block the store cannot serve. */
    REQUIRE_EQ(f.tier.forget_block(1), RAD_OK);
    CHECK_EQ(f.tier.prefix_backed_run(done.data(), (int64_t)done.size()), int64_t{1});

    /* ...and one completed again in the new incarnation is (its own completion's extent). The commit
     * that names the id LANDS the pending free itself (S4-DEFER4: the free's end, not a cancel of it),
     * so the completion publishes the new life's extent and nothing is left pending. */
    REQUIRE_EQ(f.complete({1}), RAD_OK);
    CHECK_EQ(f.tier.frees_republished(), int64_t{1});
    CHECK_EQ(f.tier.deferred_frees(), int64_t{0});
    CHECK(!f.tier.defer_pending(1));
    CHECK_EQ(f.tier.prefix_backed_run(done.data(), (int64_t)done.size()), int64_t{6});
}

/* --------------------------- (2) the walk is a leading run, cut where the store stops */
TEST(the_walk_is_a_leading_run_so_the_hit_can_be_cut_there) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true, /*reserve=*/2, "b"),
                RAD_OK);
    REQUIRE_EQ(f.complete({0, 1, 2, 3, 4, 5, 6, 7}), RAD_OK);
    REQUIRE_EQ(f.tier.forget_block(5), RAD_OK);

    const std::vector<int32_t> hit = {0, 1, 2, 3, 4, 5, 6, 7};
    /* The first unbacked block (5) is where the prefix ends: 0..4 are adopted, 5.. recomputed. */
    CHECK_EQ(f.tier.prefix_backed_run(hit.data(), (int64_t)hit.size()), int64_t{5});
    CHECK(f.tier.prefix_checked.load() > 0);
    /* Every adopted block resolves to the block's own bytes. */
    for (int32_t b : {0, 1, 2, 3, 4}) {
        REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
        CHECK_EQ(f.mismatch(b), int64_t{0});
    }
    /* The cut's block is not final any more (its id's incarnation ended): the tier makes no row for
     * it and counts the cache event -- the request recomputes it, which is what the cut is for. */
    CHECK_EQ(f.tier.ensure(5), RAD_OK);
    CHECK_EQ(f.tier.row_of(5), int32_t{-1});
    CHECK(f.tier.not_final.load() > 0);
}

/* ----------------- (3) a foreign re-write of the id's extent is not backed */
TEST(a_foreign_rewrite_of_the_extent_is_not_backed) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true, /*reserve=*/2, "c"),
                RAD_OK);
    const std::vector<int32_t> run = {0, 1, 2};
    REQUIRE_EQ(f.complete(run), RAD_OK);
    CHECK_EQ(f.tier.prefix_backed_run(run.data(), 3), int64_t{3});

    /* The store's own API, behind the tier's back: another writer claims the id's tag and writes
     * other bytes (the shape a reused id's previous extent -- or a torn re-write -- has). Its CRC
     * passes for ITS payload, so only the incarnation can tell: the walk refuses it. */
    uint64_t ev = KVNvmeStore::kNoneTag;
    const int32_t ext = f.tier.store().claim(uint64_t{1}, &ev);
    REQUIRE(ext >= 0);
    std::unique_ptr<uint8_t[]> buf(new uint8_t[(size_t)f.tier.pitch()]);
    std::memset(buf.get(), 0x11, (size_t)f.tier.pitch());
    f.tier.store().write_async(ext, uint64_t{1}, buf.get());
    f.tier.store().flush();
    /* The STORE's own completion, applied to its index -- NOT the tier's drain(): drain() adopts
     * every applied completion into ext_inc_ (it is how the tier's own writes publish), while a
     * re-write the tier never queued is exactly the one its read invariant refuses. */
    (void)f.tier.store().done();

    const std::vector<int32_t> hit = {0, 1, 2};
    CHECK_EQ(f.tier.prefix_backed_run(hit.data(), 3), int64_t{1});
    /* The foreign extent is still RESIDENT -- only the incarnation refuses it, which is the same
     * word fill_row validates a read against (a read path line, not re-proved here: this file is
     * the verdict's). The blocked prefix before it is untouched and backed. */
    CHECK(f.tier.store().resident(uint64_t{1}));
}

/* ------------------------- (4) the verdict is NOMIRROR's alone */
TEST(the_verdict_is_nomirrors_alone) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/false, /*wac=*/true, /*row_cache=*/false, /*reserve=*/0, "d"),
                RAD_OK);
    /* With the mirror the store's back is not needed: never cut. */
    const std::vector<int32_t> hit = {0, 1, 2, 3};
    CHECK_EQ(f.tier.prefix_backed_run(hit.data(), (int64_t)hit.size()), int64_t{4});

    /* A tier that was never opened answers the whole run too. */
    KVNvmeTier off;
    CHECK_EQ(off.prefix_backed_run(hit.data(), (int64_t)hit.size()), int64_t{4});
}

/* ---------------------- (5) the adopted run is exact end to end */
TEST(the_adopted_run_resolves_to_its_own_bytes) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/16, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true, /*reserve=*/4, "e"),
                RAD_OK);
    std::vector<int32_t> hit;
    for (int32_t b = 0; b < 16; ++b) hit.push_back(b);
    REQUIRE_EQ(f.complete(hit), RAD_OK);
    CHECK_EQ(f.tier.prefix_backed_run(hit.data(), (int64_t)hit.size()), int64_t{16});

    /* ADOPTION: the ids are the cache's, the store is their only host copy. Resolve them the way a
     * prefill's fill does (ensure), then read every layer through the seam. */
    for (int32_t b : hit) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    for (int32_t b : hit) CHECK_EQ(f.mismatch(b), int64_t{0});
    CHECK_EQ(f.tier.from_store.load(), int64_t{16});
    CHECK_EQ(f.tier.from_mirror.load(), int64_t{0});
    CHECK_EQ(f.tier.absent.load(), int64_t{0});
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
    CHECK_EQ(f.tier.stale_extent.load(), int64_t{0});
}

RAD_TEST_MAIN()
