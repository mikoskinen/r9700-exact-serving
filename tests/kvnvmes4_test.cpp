/* kvnvmes4_test.cpp -- stage S4 of the NVMe KV tier (design/NVME-KV-DESIGN-1206.md §4 S4): the fit
 * from the store, the no-mirror read path, and the scheduler's sink/local feed. Host only, no device,
 * no engine: the tier through a FAKE block table and the fit as the pure arithmetic it is.
 *
 * What is proved, case by case:
 *
 *   1. THE FIT MOVES AS SPECIFIED. core/kvstream/tierfit.h: with NOMIRROR the id space is
 *      store_bytes / pitch blocks, TIER_CACHE is rows x pitch + 32 B x blocks, and the store's GiB a
 *      1M is pitch x ceil(1M / block_tokens); the host term loses the mirror and subtracts the cache.
 *      With the mirror the host term is today's, and the store bound is informational. Both scale
 *      the way the kit's hostfit needs.
 *   2. NOMIRROR FAILS LOUDLY AND MAKES NO ROW. A block with neither a row nor an extent answers
 *      RAD_E_STATE, increments `absent` (not `bad`), leaves its row map -1, and source() has no
 *      address for it. The same block, written to the store, then reads byte-exact. A block with an
 *      extent reads from the store without a mirror. A partial block is not pinned as a local id.
 *   3. THE SINK/LOCAL FEED IS THE BLOCK TABLES'. nvmetier_feed_seq takes each sequence's block at
 *      position 0 (once complete) and its last N complete blocks; a partial tail is excluded, a
 *      window group's recycled prefix is not a position-0 sink, negative entries are skipped, and
 *      the ids a multi-sequence feed produces are exactly the set hot_step pins.
 *   4. MIRROR-ON IS TODAY, BYTE FOR BYTE. With NOMIRROR unset the seam answers the mirror for every
 *      block without a row, the mirror arm fills rows, and nothing is counted `absent`.
 *
 * Geometry is kvnvmetier_test's miniature: three layers of 2 KiB a block, extent 8,192 B.
 */
#include "rad_test.h"

#include "kvstream/nvmetier.h"
#include "kvstream/tierfit.h"
#include "mem/kvnvmetier.h"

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
constexpr int64_t kPitch       = 8192;   /* align_up(6144, 4096) */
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

struct S4Fixture {
    KVNvmeTier tier;
    std::unique_ptr<Aligned> plane;
    FakeMirror mirror;
    std::string path;

    int open(int64_t rows, bool nomirror, const KVNvmeTier::HotCfg& hc = KVNvmeTier::HotCfg{},
             const std::string& tag = "") {
        path = radtest::tmp_path("kvnvmes4" + tag + ".ring");
        KVNvmeTier::Cfg c;
        c.path           = path;
        c.cap_bytes      = 48 * kPitch;
        c.blocks         = kBlocks;
        c.block_bytes    = kBbytes;
        c.n_layers       = kLayers;
        c.rows           = rows;
        c.generation     = 1;
        c.allow_buffered = true;
        c.nomirror       = nomirror;
        const int rc = tier.open(c);
        if (rc != RAD_OK) return rc;
        tier.bind_mirror(mirror.bytes.data(), kLayerStride);
        plane.reset(new Aligned(tier.plane_bytes()));
        if (!*plane) return RAD_E_NOMEM;
        const int brc = tier.bind_plane(plane->p, tier.plane_bytes());
        if (brc != RAD_OK) return brc;
        mark_all_final();
        return tier.hot_cfg(hc);
    }

    /* Every block of this fixture has long completed (the cases model a sequence after its prefill):
     * the tier copies only a FINAL block into a row (S5's incarnation rule), and the engine reports a
     * step's completions at its commit -- there is no such step here. */
    void mark_all_final() {
        std::vector<int32_t> all((size_t)kBlocks);
        for (int32_t b = 0; b < kBlocks; ++b) all[(size_t)b] = b;
        (void)tier.complete_blocks(all.data(), (int64_t)all.size());
    }

    /* THE SEAM: with the tier off it is today's mirror address; with it on, KVNvmeTier::source(). */
    const uint8_t* seam(int32_t block, int64_t layer, int32_t* row) const {
        if (!tier.on()) {
            if (row) *row = -1;
            return mirror.at(layer, block);
        }
        return tier.source(block, layer, row);
    }

    int64_t mismatch(int32_t block) const {
        int64_t n = 0;
        for (int64_t l = 0; l < kLayers; ++l) {
            int32_t row = -1;
            const uint8_t* src = seam(block, l, &row);
            if (!src || std::memcmp(src, mirror.at(l, block), (size_t)kBbytes) != 0) ++n;
        }
        return n;
    }
};

KVNvmeTier::HotCfg policy(bool prefetch, int64_t sink, int64_t local) {
    KVNvmeTier::HotCfg c;
    c.on       = true;
    c.prefetch = prefetch;
    c.sink     = sink;
    c.local    = local;
    return c;
}

const uint8_t kPinned = (uint8_t)KVRowKind::Pinned;
const uint8_t kFree   = (uint8_t)KVRowKind::Free;

/* A fake block table: one row a sequence, `pitch` entries, -1 past `n`. */
struct Table {
    std::vector<int32_t> ids;
    explicit Table(int64_t pitch) : ids((size_t)pitch, -1) {}
    void set(const std::vector<int32_t>& v) {
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = i < v.size() ? v[i] : -1;
    }
};

}  /* namespace */

/* ------------------------------------------------------------------------- (b) the fit, from the store */
TEST(the_fit_is_priced_from_the_store_not_the_mirror) {
    KVTierFitIn in;
    in.token_unit    = 1000000;
    in.block_tokens  = 4;
    in.pitch         = 8192;
    in.row_bytes     = 6144;               /* 3 layers x 2 KiB: the plane's own bytes a row */
    in.store_bytes   = (int64_t)8 << 30;   /* 8 GiB */
    in.rows          = 64;
    in.mem_bytes     = (int64_t)64 << 30;
    in.fixed_bytes   = (int64_t)2 << 30;
    in.heap_bytes_per_1m = 0;

    /* NOMIRROR: the store's id space, the fixed cache, and no per-token host term. */
    in.mirror = false;
    KVTierFitOut f = kv_tier_fit(in);
    CHECK_EQ(f.blocks, int64_t{((int64_t)8 << 30) / 8192});                  /* 1,048,576 */
    CHECK_EQ(f.tokens_store, f.blocks * 4);                                  /* 4,194,304 */
    CHECK_EQ(f.cache_bytes, 64 * 6144 + 32 * f.blocks);                       /* rows + index */
    CHECK_EQ(f.store_bytes_per_1m, int64_t{250000} * 8192);                  /* 1.907 GiB a 1M */
    CHECK_EQ(f.tokens, f.tokens_store);                                      /* the store binds */
    /* The host term is fixed: the store bound is what a start sizes against. */
    CHECK_EQ(f.tokens_host, INT64_MAX);

    /* Scale the store: blocks, tokens and the index all double; the row plane does not. */
    KVTierFitIn big = in;
    big.store_bytes = (int64_t)16 << 30;
    const KVTierFitOut g = kv_tier_fit(big);
    CHECK_EQ(g.blocks, f.blocks * 2);
    CHECK_EQ(g.tokens_store, f.tokens_store * 2);
    CHECK_EQ(g.tokens, g.tokens_store);
    CHECK_EQ(g.cache_bytes, 64 * 6144 + 32 * (f.blocks * 2));

    /* A per-session host cost that stays (the dense-read block keys): the cache is subtracted first,
     * then the per-1M term, and the tighter of the two bounds wins. */
    in.heap_bytes_per_1m = (int64_t)1 << 30;   /* 1 GiB a 1M on the host */
    f = kv_tier_fit(in);
    const int64_t host = ((int64_t)64 << 30) - ((int64_t)2 << 30) - f.cache_bytes;
    CHECK_EQ(f.tokens_host, host / ((int64_t)1 << 30) * 1000000);
    CHECK_EQ(f.tokens, f.tokens_host < f.tokens_store ? f.tokens_host : f.tokens_store);

    /* Mirror on: the host term keeps the mirror's per-token cost AND loses the row cache. The row
     * plane is the tier's read cache and exists with the mirror on too (the 07.12 card gate
     * measured 16.5 GiB of row planes a start this line used to call 0.000), so TIER_CACHE is priced
     * in BOTH modes; the store's id-space bound stays informational (the mirror still addresses the
     * whole id space), and the store's own facts are still reported. */
    KVTierFitIn m = in;
    m.mirror = true;
    m.mirror_bytes_per_1m = (int64_t)14 << 30;   /* 14 GiB a 1M, in the served range */
    m.heap_bytes_per_1m = 0;
    const KVTierFitOut mo = kv_tier_fit(m);
    CHECK_EQ(mo.cache_bytes, int64_t{64} * 6144 + 32 * mo.blocks);   /* rows x row bytes + index */
    CHECK(mo.cache_bytes > 0);
    CHECK_EQ(mo.tokens_host, ((((int64_t)64 << 30) - ((int64_t)2 << 30)) - mo.cache_bytes) /
                                 ((int64_t)14 << 30) * 1000000);
    CHECK_EQ(mo.tokens, mo.tokens_host);
    CHECK_EQ(mo.blocks, f.blocks);                    /* reported, not binding */
    /* The mirror term is a token's cost: more memory buys more sessions (the cache is fixed). */
    KVTierFitIn m2 = m;
    m2.mem_bytes = (int64_t)128 << 30;
    CHECK_EQ(kv_tier_fit(m2).tokens,
             ((((int64_t)128 << 30) - ((int64_t)2 << 30)) - mo.cache_bytes) / ((int64_t)14 << 30) * 1000000);
}

/* ------------------------------------------------- (c) NOMIRROR: absent fails loudly, no stale bytes */
TEST(nomirror_absent_fails_loudly_and_makes_no_row) {
    S4Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/4, /*nomirror=*/true), RAD_OK);
    CHECK(f.tier.on());
    CHECK(f.tier.nomirror());

    /* A block in neither a row nor an extent: an error, `absent` counted, not `bad`, no row, and the
     * seam has no address at all (never the mirror's bytes, never a zero). */
    int64_t fetched = -1;
    CHECK_EQ(f.tier.ensure(7, &fetched), RAD_E_STATE);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(f.tier.absent.load(), int64_t{1});
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
    CHECK(!f.tier.bad(7));
    CHECK_EQ(f.tier.row_map()[7], -1);
    CHECK_EQ(f.tier.fills_failed.load(), int64_t{1});
    CHECK_EQ(f.tier.from_mirror.load(), int64_t{0});
    {
        int32_t row = 1234;
        CHECK(f.seam(7, 0, &row) == nullptr);
        CHECK_EQ(row, -1);
    }
    /* It fails the same way again -- absent is not a verdict, and no row is ever made. */
    CHECK_EQ(f.tier.ensure(7), RAD_E_STATE);
    CHECK_EQ(f.tier.absent.load(), int64_t{2});
    CHECK_EQ(f.tier.row_map()[7], -1);

    /* The same block, written to the store (the write path still gathers from the mirror), is served
     * from there: byte-exact every layer, from_store counted, and it really is a row's address. */
    REQUIRE_EQ(f.tier.write_back(7), RAD_OK);
    f.tier.flush();
    CHECK(f.tier.store().extent_of(7) >= 0);
    fetched = 0;
    REQUIRE_EQ(f.tier.ensure(7, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.from_store.load(), int64_t{1});
    CHECK_EQ(f.tier.row_map()[7] >= 0, true);
    CHECK_EQ(f.mismatch(7), int64_t{0});
    CHECK_EQ(f.tier.absent.load(), int64_t{2});   /* a store read is not absent */

    /* The policy is held to the same rule: a hot id with no extent fails the call (the step must not
     * run), a prefetch of one is skipped without failing it, and neither makes a row. */
    {
        S4Fixture h;
        REQUIRE_EQ(h.open(/*rows=*/8, /*nomirror=*/true, policy(/*prefetch=*/true, /*sink=*/0, /*local=*/0), "h"),
                   RAD_OK);
        const int32_t sel[]  = { 11 };
        const int32_t pred[] = { 12 };
        KVNvmeTier::HotSet s;
        s.sel = sel; s.n_sel = 1;
        s.next = pred; s.n_next = 1;
        CHECK_EQ(h.tier.hot_step(s), RAD_E_STATE);   /* the selection is absent */
        CHECK_EQ(h.tier.absent.load(), int64_t{1});
        CHECK_EQ(h.tier.row_map()[11], -1);
        CHECK_EQ(h.tier.row_map()[12], -1);          /* the probe is skipped, not failed */
        CHECK_EQ(h.tier.prefetch_issued.load(), int64_t{0});

        /* The prediction alone (the selection has a store extent) is skipped and the call succeeds. */
        REQUIRE_EQ(h.tier.write_back(13), RAD_OK);
        h.tier.flush();
        const int32_t sel2[] = { 13 };
        s.sel = sel2; s.n_sel = 1;
        CHECK_EQ(h.tier.hot_step(s), RAD_OK);
        CHECK_EQ(h.tier.prefetch_issued.load(), int64_t{0});
        CHECK_EQ(h.tier.row_map()[12], -1);
        CHECK_EQ(h.tier.absent.load(), int64_t{1});
        CHECK_EQ(h.mismatch(13), int64_t{0});
    }
}

/* --------------------------------------------- (d) the sink/local feed is the scheduler block tables' */
TEST(the_sink_and_local_feed_is_the_block_tables) {
    Table t(12);
    t.set({ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 });   /* 10 complete blocks' worth at 4 tokens */
    NVMeTierFeed feed;
    /* 38 tokens at 4 a block: 9 complete blocks (10..18), the 10th (19) is the partial tail. The sink
     * is block 10; the last two complete are 17 and 18. */
    nvmetier_feed_seq(t.ids, 4, 38, 0, 1, 2, &feed);
    REQUIRE_EQ((int64_t)feed.sink.size(), int64_t{1});
    REQUIRE_EQ((int64_t)feed.local.size(), int64_t{2});
    CHECK_EQ(feed.sink[0], int32_t{10});
    CHECK_EQ(feed.local[0], int32_t{17});
    CHECK_EQ(feed.local[1], int32_t{18});

    /* A sequence shorter than one block: no complete block, so neither a sink nor a local. */
    NVMeTierFeed shortf;
    nvmetier_feed_seq(t.ids, 4, 3, 0, 1, 2, &shortf);
    CHECK_EQ((int64_t)shortf.sink.size(), int64_t{0});
    CHECK_EQ((int64_t)shortf.local.size(), int64_t{0});

    /* A window group's table starts at first_block_pos: position 0 is no longer in the table, so
     * there is no sink; the complete tail is (38 - 4) / 4 = 8 blocks, the last two 16 and 17. */
    NVMeTierFeed win;
    nvmetier_feed_seq(t.ids, 4, 38, 4, 1, 2, &win);
    CHECK_EQ((int64_t)win.sink.size(), int64_t{0});
    REQUIRE_EQ((int64_t)win.local.size(), int64_t{2});
    CHECK_EQ(win.local[0], int32_t{16});
    CHECK_EQ(win.local[1], int32_t{17});

    /* A free entry (-1) is skipped, and the sink count is the caller's remaining budget. */
    Table n(12);
    n.set({ -1, 11, 12, 13, 14 });
    NVMeTierFeed neg;
    nvmetier_feed_seq(n.ids, 4, 20, 0, 0, 8, &neg);   /* no sink allowed */
    CHECK_EQ((int64_t)neg.sink.size(), int64_t{0});
    REQUIRE_EQ((int64_t)neg.local.size(), int64_t{4});
    CHECK_EQ(neg.local[0], int32_t{11});
    CHECK_EQ(neg.local[3], int32_t{14});

    /* THE PINNED SET: two sequences' feeds, with one sink allowed, pin exactly their sink + locals +
     * the selection -- nothing else -- and every pinned block reads the mirror's bytes. */
    S4Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/false, policy(/*prefetch=*/false, /*sink=*/1, /*local=*/2), "d"), RAD_OK);
    Table a(12), b(12);
    a.set({ 10, 11, 12, 13, 14 });   /* 20 tokens: 5 complete */
    b.set({ 20, 21, 22, 23 });       /* 16 tokens: 4 complete */
    NVMeTierFeed multi;
    nvmetier_feed_seq(a.ids, 4, 20, 0, 1, 2, &multi);   /* sink 10, local 13,14 */
    nvmetier_feed_seq(b.ids, 4, 16, 0, 1, 2, &multi);   /* sink 20, local 22,23: every sequence's */
    REQUIRE_EQ((int64_t)multi.sink.size(), int64_t{2});
    REQUIRE_EQ((int64_t)multi.local.size(), int64_t{4});
    const int32_t sel[] = { 30 };
    KVNvmeTier::HotSet s;
    s.sink = multi.sink.empty() ? nullptr : multi.sink.data();   s.n_sink = (int64_t)multi.sink.size();
    s.local = multi.local.empty() ? nullptr : multi.local.data(); s.n_local = (int64_t)multi.local.size();
    s.sel = sel; s.n_sel = 1;
    s.sink_per_seq = true;
    s.local_per_seq = true;
    REQUIRE_EQ(f.tier.hot_step(s), RAD_OK);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{7});   /* 10, 20; 13, 14, 22, 23; 30 */
    for (int32_t x : { 10, 13, 14, 20, 22, 23, 30 }) {
        CHECK_EQ(f.tier.kind_of(x), kPinned);
        CHECK_EQ(f.mismatch(x), int64_t{0});
    }
    /* The ids that were not in the feed are not resident. */
    for (int32_t x : { 11, 12, 15, 21 }) CHECK_EQ(f.tier.kind_of(x), kFree);

    /* A wrong feed would pin the wrong set: the whole table as local (per-sequence off) keeps only
     * its last two entries, which is what S3's single-list rule says -- the two forms differ. */
    S4Fixture g;
    REQUIRE_EQ(g.open(/*rows=*/12, /*nomirror=*/false, policy(/*prefetch=*/false, /*sink=*/1, /*local=*/2), "d2"), RAD_OK);
    KVNvmeTier::HotSet t3;
    const int32_t whole[] = { 10, 11, 12, 13, 14 };
    t3.local = whole; t3.n_local = 5;     /* local_per_seq false: the last two of the list */
    REQUIRE_EQ(g.tier.hot_step(t3), RAD_OK);
    CHECK_EQ(g.tier.pinned_rows(), int64_t{2});
    for (int32_t x : { 13, 14 }) CHECK_EQ(g.tier.kind_of(x), kPinned);
    CHECK_EQ(g.tier.kind_of(10), kFree);
}

/* -------------------------------------------------------- (e) mirror on is today, byte for byte */
TEST(mirror_on_is_today_byte_for_byte) {
    S4Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/false), RAD_OK);
    CHECK(!f.tier.nomirror());
    CHECK_EQ(f.tier.absent.load(), int64_t{0});

    /* Before any row: the seam is the mirror's own address for every block and layer. */
    for (int32_t b = 0; b < 8; ++b) {
        for (int64_t l = 0; l < kLayers; ++l) {
            int32_t row = 1234;
            const uint8_t* src = f.seam(b, l, &row);
            CHECK_EQ(src, f.mirror.at(l, b));
            CHECK_EQ(row, -1);
        }
    }
    /* Filling rows from the mirror moves the address, not the bytes; a miss still falls back. */
    int64_t fetched = 0;
    for (int32_t b = 0; b < 4; ++b) REQUIRE_EQ(f.tier.ensure(b, &fetched), RAD_OK);
    CHECK_EQ(f.tier.from_mirror.load(), int64_t{4});
    for (int32_t b = 0; b < 8; ++b) CHECK_EQ(f.mismatch(b), int64_t{0});
    {
        int32_t row = -1;
        const uint8_t* src = f.seam(6, 0, &row);
        CHECK_EQ(src, f.mirror.at(0, 6));
        CHECK_EQ(row, -1);
    }
    /* Write-back and eviction: the store read is byte-exact and the mirror fallback stays. */
    REQUIRE_EQ(f.tier.evict(1), RAD_OK);
    f.tier.flush();
    REQUIRE_EQ(f.tier.ensure(1, &fetched), RAD_OK);
    CHECK_EQ(f.tier.from_store.load(), int64_t{1});
    for (int32_t b = 0; b < 8; ++b) CHECK_EQ(f.mismatch(b), int64_t{0});
    CHECK_EQ(f.tier.absent.load(), int64_t{0});
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
}

RAD_TEST_MAIN()
