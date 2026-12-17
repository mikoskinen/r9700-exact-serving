/* kvnvmehot_test.cpp -- the NVMe KV tier's hot-cache policy and exact prefetch (core/mem/kvnvmetier.h,
 * "the hot-cache policy"; design/NVME-KV-DESIGN-1206.md §2 and §4 S3), driven through a FAKE block
 * table with no device and no engine, as kvnvmetier_test.cpp drives S2's seam.
 *
 * What is proved, case by case:
 *
 *   1. POLICY OFF IS S2: a tier opened without the policy runs S2's path line for line -- hot_step()
 *      moves nothing, the counters stay zero, a full plane still answers RAD_E_NOMEM and the seam
 *      still answers the mirror. (S2's own five cases run unchanged in kvnvmetier_test.)
 *   2. PREFETCH NEVER CHANGES WHAT A READ RETURNS: with the prefetch on, the prediction is fetched
 *      (from the store's CRC-checked extent, or from the mirror) into free rows ahead of the read;
 *      with it off the same blocks are fetched on demand. The bytes the seam yields are identical --
 *      and identical to the mirror's -- at every block and layer, and the prefetch's rows are what
 *      the read adopts (no second fetch).
 *   3. AN EVICTION IS REFUSED WHILE A LAUNCH COULD STILL NAME THE ROW: a pinned row refuses evict(),
 *      a hot id with no free row takes the LRU's oldest and reuses it only at the NEXT hot_step, and
 *      in the step that lowered it the hot id has no row -- served by the mirror, never by another
 *      block's bytes.
 *   4. THE HOT SET MOVES AS SPECIFIED: sink and the current selection stay pinned, the most recent
 *      local ids stay pinned, a block that leaves the set becomes LRU, the victim is the least
 *      recently used unpinned row, and a prefetched row is promoted by the read that uses it.
 *   5. A FULL PLANE STILL ANSWERS NOMEM AND READS THE MIRROR: ensure() keeps S2's RAD_E_NOMEM, the
 *      hot step never fails on a full plane (it counts the missing hot ids), and every seam answer
 *      is the mirror's own bytes.
 *   6. THE LRU INDEX IS THE SCAN (14.12.2026): victim_row() -- the O(1) candidate heap -- equals
 *      victim_row_scan(), the pre-index full-plane walk, over thousands of randomized states driven
 *      through the public API (ensure / evict / pin / unpin / forget / hot_step with random lists),
 *      after EVERY operation. A mutation of the index (a candidate cut at block > 0 instead of
 *      >= 0, or the pinned test dropped in the heap's validation) fails this case by name.
 *
 *   7. THE SELECTION DIFF + CARRY-OVER (14.12.2026): the selection is diffed against the previous
 *      call's copy, so only the entries that changed are acted on and only the ids whose last entry
 *      changed away are unpinned; a stale copy, a missing departure or a dropped retry fails the case.
 *      An id the previous step named and pinned is not walked
 *      again -- hot_ids_ carries only what the step must act on -- and a pin taken back by unpin /
 *      evict / an id's incarnation ending (forget_block) is acted on again at the next step. The
 *      carried count, the filled count and the pin count separate the three hands; a mutation that
 *      drops the carry-over, a miss's retry, or one invalidation fails the case by name.
 *
 * Geometry is the design's shape in miniature, as in kvnvmetier_test: three layers of 2 KiB a block,
 * so one block is 6,144 B and its extent 8,192 B.
 */
#include "rad_test.h"
#include "mem/kvnvmetier.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t kBbytes     = 2048;   /* one layer's block bytes: the resolve's copy length */
constexpr int64_t kLayers     = 3;
constexpr int64_t kPitch      = 8192;   /* align_up(6144, 4096) */
constexpr int64_t kBlocks     = 64;     /* the id space */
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
 * host + l * layer_stride + b * block_bytes. */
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

struct HotFixture {
    KVNvmeTier tier;
    std::unique_ptr<Aligned> plane;
    FakeMirror mirror;
    std::string path;

    /* Open at the geometry above, bind both buffers and arm `hc` (the policy). NOMIRROR is a case's
     * own statement (the deferred-free cases need it); Cfg::row_cache is left at its default false,
     * so row_cache_ = nomirror && row_cache is false here and maintain_reserve() is a no-op -- only
     * the hot step's own lowering parks. */
    int open(int64_t rows, const KVNvmeTier::HotCfg& hc, const std::string& tag = "",
             int read_threads = -1, bool nomirror = false) {
        path = radtest::tmp_path("kvnvmehot" + tag + ".ring");
        KVNvmeTier::Cfg c;
        c.path           = path;
        c.cap_bytes      = 48 * kPitch;
        c.blocks         = kBlocks;
        c.block_bytes    = kBbytes;
        c.n_layers       = kLayers;
        c.rows           = rows;
        c.generation     = 1;
        c.allow_buffered = true;
        c.read_threads   = read_threads;   /* -1 reads the start switch; n arms the pool */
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

    /* THE SEAM, as the engine has it: with the tier off it is today's mirror address; with it on it
     * is KVNvmeTier::source(), the rule the resolve's copy step is. */
    const uint8_t* seam(int32_t block, int64_t layer, int32_t* row) const {
        if (!tier.on()) {
            if (row) *row = -1;
            return mirror.at(layer, block);
        }
        return tier.source(block, layer, row);
    }

    /* Every layer of `block` through the seam against the mirror: 0 when they agree. */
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

KVNvmeTier::HotCfg policy_cfg(bool prefetch, int64_t sink = 1, int64_t local = 8) {
    KVNvmeTier::HotCfg c;
    c.on        = true;
    c.prefetch  = prefetch;
    c.sink      = sink;
    c.local     = local;
    return c;
}

const uint8_t kPinned   = (uint8_t)KVRowKind::Pinned;
const uint8_t kSelected = (uint8_t)KVRowKind::Selected;
const uint8_t kPre      = (uint8_t)KVRowKind::Prefetched;
const uint8_t kFree     = (uint8_t)KVRowKind::Free;

}  /* namespace */

/* ------------------------------------------------------------------------ (a) policy off is S2 */
TEST(policy_off_is_s2_unchanged) {
    HotFixture f;
    KVNvmeTier::HotCfg off;                    /* every switch at its default: nothing armed */
    REQUIRE_EQ(f.open(2, off), RAD_OK);
    CHECK(f.tier.on());
    CHECK(!f.tier.hot_on());
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});

    /* A hot step on a tier whose policy is off is a no-op: no row, no pin, no counter. */
    const int32_t sel[] = { 1, 2, 3 };
    KVNvmeTier::HotSet s;
    s.sel = sel; s.n_sel = 3;
    s.next = sel; s.n_next = 3;
    int64_t fetched = -1, missing = -1;
    CHECK_EQ(f.tier.hot_step(s, &fetched, &missing), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(missing, int64_t{0});
    for (int32_t b = 0; b < 4; ++b) CHECK_EQ(f.tier.row_map()[b], -1);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});
    CHECK_EQ(f.tier.hot_pins.load() + f.tier.hot_evictions.load() + f.tier.prefetch_issued.load(),
             int64_t{0});
    CHECK_EQ(f.tier.kind_of(1), kFree);

    /* A prefetch switch without the policy is ignored too (the prefetch is a policy behaviour). */
    KVNvmeTier::HotCfg pre_only;
    pre_only.prefetch = true;
    REQUIRE_EQ(f.tier.hot_cfg(pre_only), RAD_OK);
    CHECK(!f.tier.hot_on());
    CHECK_EQ(f.tier.hot_step(s), RAD_OK);
    CHECK_EQ(f.tier.prefetch_issued.load(), int64_t{0});

    /* S2's own path, unchanged: two rows fill from the mirror, the third answers NOMEM, and the
     * seam answers the mirror for every block. */
    int64_t got = 0;
    REQUIRE_EQ(f.tier.ensure_ids(sel, 2, &got), RAD_OK);
    CHECK_EQ(got, int64_t{2});
    CHECK_EQ(f.tier.from_mirror.load(), int64_t{2});
    CHECK_EQ(f.tier.ensure(3), RAD_E_NOMEM);
    CHECK_EQ(f.tier.rows_full.load(), int64_t{1});
    CHECK_EQ(f.tier.row_map()[3], -1);
    for (int32_t b = 0; b < 4; ++b) CHECK_EQ(f.mismatch(b), int64_t{0});
}

/* ---------------------------------------------------- (b) prefetch never changes a read's bytes */
TEST(prefetch_never_changes_what_a_read_returns) {
    HotFixture a, b;
    REQUIRE_EQ(a.open(8, policy_cfg(/*prefetch=*/true),  "a"), RAD_OK);
    REQUIRE_EQ(b.open(8, policy_cfg(/*prefetch=*/false), "b"), RAD_OK);
    CHECK(a.tier.pitch() == kPitch);

    /* Blocks 5..8 go into the store (and out of their rows) in both fixtures: the prefetch's source
     * is the store's CRC-checked extent for those and the mirror for the rest. */
    for (int32_t x : { 5, 6, 7, 8 }) {
        REQUIRE_EQ(a.tier.write_back(x), RAD_OK);
        REQUIRE_EQ(b.tier.write_back(x), RAD_OK);
    }
    a.tier.flush();
    b.tier.flush();
    CHECK_EQ(a.tier.store().writes.load(), int64_t{4});

    /* One step: the selection is 1..3, the prediction adds 5..8. With the prefetch the prediction is
     * fetched now, into free rows, before anything reads it. */
    const int32_t sel[]  = { 1, 2, 3 };
    const int32_t next[] = { 5, 6, 7, 8 };
    KVNvmeTier::HotSet sa;
    sa.sel = sel; sa.n_sel = 3;
    sa.next = next; sa.n_next = 4;
    int64_t fa = 0, ma = 0;
    REQUIRE_EQ(a.tier.hot_step(sa, &fa, &ma), RAD_OK);
    CHECK_EQ(ma, int64_t{0});
    CHECK_EQ(a.tier.prefetch_issued.load(), int64_t{4});     /* the prediction, into free rows */
    CHECK_EQ(a.tier.from_store.load(), int64_t{4});          /* from the store's extents */
    CHECK_EQ(a.tier.from_mirror.load(), int64_t{3});         /* the selection, from the mirror */
    CHECK_EQ(a.tier.pinned_rows(), int64_t{3});              /* the selection only */
    for (int32_t x : { 5, 6, 7, 8 }) {
        CHECK_EQ(a.tier.kind_of(x), kPre);                   /* prefetched: droppable, not pinned */
        CHECK(a.tier.row_map()[x] >= 0);
    }

    /* The same blocks, on demand, in the fixture without the prefetch. */
    const int32_t all[] = { 1, 2, 3, 5, 6, 7, 8 };
    KVNvmeTier::HotSet sb;
    sb.sel = all; sb.n_sel = 7;
    int64_t fb = 0, mb = 0;
    REQUIRE_EQ(b.tier.hot_step(sb, &fb, &mb), RAD_OK);
    CHECK_EQ(fb, int64_t{7});
    CHECK_EQ(b.tier.prefetch_issued.load(), int64_t{0});

    /* THE CASE: every block, every layer, the same bytes in both -- and the mirror's. */
    for (int32_t x : { 1, 2, 3, 5, 6, 7, 8 }) {
        CHECK_EQ(a.mismatch(x), int64_t{0});
        CHECK_EQ(b.mismatch(x), int64_t{0});
    }

    /* The read the next step makes adopts the prefetched rows: a hit, no second fetch, and the
     * prefetch's hit counter moves by exactly the ids it preloaded. */
    for (int32_t x : { 5, 6, 7, 8 }) {
        int64_t got = -1;
        REQUIRE_EQ(a.tier.ensure(x, &got), RAD_OK);
        CHECK_EQ(got, int64_t{0});
        CHECK_EQ(a.tier.kind_of(x), kSelected);              /* promoted on use */
    }
    CHECK_EQ(a.tier.prefetch_hit.load(), int64_t{4});
    CHECK_EQ(a.tier.from_store.load(), int64_t{4});          /* nothing was fetched twice */
    for (int32_t x : { 5, 6, 7, 8 }) CHECK_EQ(a.mismatch(x), int64_t{0});
}

/* ------------------------------- (c) an eviction is refused while a launch could name the row */
TEST(an_eviction_is_refused_while_a_launch_could_name_the_row) {
    HotFixture f;
    REQUIRE_EQ(f.open(2, policy_cfg(/*prefetch=*/false), "c"), RAD_OK);

    /* Step 1: both rows hold the selection and are pinned -- a pinned row is the caller's, so S2's
     * evict() refuses it. */
    const int32_t s1[] = { 1, 2 };
    KVNvmeTier::HotSet a;
    a.sel = s1; a.n_sel = 2;
    REQUIRE_EQ(f.tier.hot_step(a), RAD_OK);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{2});
    CHECK_EQ(f.tier.evict(1), RAD_E_STATE);
    CHECK_EQ(f.tier.row_map()[1] >= 0, true);

    /* Step 2: block 1 and 2 leave the hot set, block 3 needs a row. The plane is full, so the LRU's
     * oldest (block 1, stamped first) is lowered -- and NOT reused in this step: block 3 has no row
     * and the seam answers the mirror. This is the guard the engine relies on: the row is re-handed
     * only after a whole quiesce has passed. */
    const int32_t s2[] = { 3 };
    KVNvmeTier::HotSet c;
    c.sel = s2; c.n_sel = 1;
    int64_t fetched = 0, missing = 0;
    REQUIRE_EQ(f.tier.hot_step(c, &fetched, &missing), RAD_OK);
    CHECK_EQ(missing, int64_t{1});
    CHECK_EQ(f.tier.hot_missing.load(), int64_t{1});
    CHECK_EQ(f.tier.hot_evictions.load(), int64_t{1});
    CHECK_EQ(f.tier.row_map()[1], -1);          /* lowered: no presence word for it */
    CHECK_EQ(f.tier.row_map()[3], -1);          /* and the row is NOT reused in the same step */
    CHECK_EQ(f.tier.row_map()[2] >= 0, true);   /* block 2 was not the victim (stamped later) */
    {
        int32_t row = 1234;
        const uint8_t* src = f.seam(3, 0, &row);
        CHECK_EQ(row, -1);
        CHECK_EQ(src, f.mirror.at(0, 3));
    }
    for (int32_t x : { 1, 2, 3 }) CHECK_EQ(f.mismatch(x), int64_t{0});

    /* Step 3: a quiesce has passed, so the lowered row is free and block 3 gets it -- from the
     * mirror, byte for byte, at a plane address. */
    REQUIRE_EQ(f.tier.hot_step(c), RAD_OK);
    CHECK(f.tier.row_map()[3] >= 0);
    CHECK_EQ(f.tier.kind_of(3), kPinned);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{1});
    for (int64_t l = 0; l < kLayers; ++l) {
        int32_t row = -1;
        const uint8_t* src = f.seam(3, l, &row);
        CHECK(row >= 0);
        CHECK_EQ(src, f.tier.plane_layer(l) + (int64_t)row * kBbytes);
        CHECK(std::memcmp(src, f.mirror.at(l, 3), (size_t)kBbytes) == 0);
    }
    CHECK_EQ(f.mismatch(3), int64_t{0});
}

/* ------------------------------------------------------- (d) the hot set: sink, selection, LRU */
TEST(the_hot_set_moves_as_specified) {
    HotFixture f;
    REQUIRE_EQ(f.open(4, policy_cfg(/*prefetch=*/false, /*sink=*/1, /*local=*/2), "d"), RAD_OK);

    /* Step 1: one sink id, the two MOST RECENT of three local ids, and the selection -- exactly the
     * four rows. Everything else the caller sent (local id 20, the older one) is not resident. */
    const int32_t sink[]  = { 10 };
    const int32_t local[] = { 20, 21, 22 };   /* oldest to newest */
    const int32_t sel[]   = { 30 };
    KVNvmeTier::HotSet s;
    s.sink = sink;  s.n_sink  = 1;
    s.local = local; s.n_local = 3;
    s.sel = sel;    s.n_sel   = 1;
    REQUIRE_EQ(f.tier.hot_step(s), RAD_OK);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{4});
    for (int32_t x : { 10, 21, 22, 30 }) CHECK_EQ(f.tier.kind_of(x), kPinned);
    CHECK_EQ(f.tier.row_map()[20], -1);       /* the older local id was not taken */
    CHECK_EQ(f.tier.hot_pins.load(), int64_t{4});
    CHECK_EQ(f.tier.hot_missing.load(), int64_t{0});

    /* Step 2: the local window slides by one. Block 21 leaves the hot set and becomes LRU (unpinned,
     * Selected); block 23 needs a row; the plane is full, so 21's row is the victim and 23 has no row
     * until the next step. */
    const int32_t local2[] = { 21, 22, 23 };
    s.local = local2; s.n_local = 3;
    int64_t missing = 0;
    REQUIRE_EQ(f.tier.hot_step(s, nullptr, &missing), RAD_OK);
    CHECK_EQ(missing, int64_t{1});
    CHECK_EQ(f.tier.hot_unpins.load(), int64_t{1});
    CHECK_EQ(f.tier.hot_evictions.load(), int64_t{1});
    CHECK_EQ(f.tier.row_map()[21], -1);
    CHECK_EQ(f.tier.row_map()[23], -1);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{3});

    /* Step 3: the row is free; the window's newest id is resident and pinned, the sink and the
     * selection still are. */
    REQUIRE_EQ(f.tier.hot_step(s, nullptr, &missing), RAD_OK);
    CHECK_EQ(missing, int64_t{0});
    CHECK(f.tier.row_map()[23] >= 0);
    CHECK_EQ(f.tier.kind_of(23), kPinned);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{4});
    for (int32_t x : { 10, 22, 23, 30 }) CHECK_EQ(f.mismatch(x), int64_t{0});

    /* THE LRU ORDER, on its own plane: four rows of step 1's selection, all unpinned at step 2
     * except block 4 (stamped last, then bumped). The first hot id that needs a row takes block 1's
     * -- the least recently used -- and leaves blocks 2 and 3 alone. */
    HotFixture g;
    REQUIRE_EQ(g.open(4, policy_cfg(/*prefetch=*/false, /*sink=*/0, /*local=*/0), "d2"), RAD_OK);
    const int32_t four[] = { 1, 2, 3, 4 };
    KVNvmeTier::HotSet t;
    t.sel = four; t.n_sel = 4;
    REQUIRE_EQ(g.tier.hot_step(t), RAD_OK);
    const int32_t only4[] = { 4 };
    t.sel = only4; t.n_sel = 1;
    REQUIRE_EQ(g.tier.hot_step(t), RAD_OK);
    CHECK_EQ(g.tier.row_map()[1] >= 0, true);
    const int32_t last[] = { 4, 9 };
    t.sel = last; t.n_sel = 2;
    REQUIRE_EQ(g.tier.hot_step(t), RAD_OK);
    CHECK_EQ(g.tier.row_map()[1], -1);        /* the oldest stamp: the victim */
    CHECK(g.tier.row_map()[2] >= 0);
    CHECK(g.tier.row_map()[3] >= 0);
    CHECK_EQ(g.tier.row_map()[4] >= 0, true);
    REQUIRE_EQ(g.tier.hot_step(t), RAD_OK);
    CHECK(g.tier.row_map()[9] >= 0);
    CHECK_EQ(g.tier.kind_of(9), kPinned);
    for (int32_t x : { 2, 3, 4, 9 }) CHECK_EQ(g.mismatch(x), int64_t{0});

    /* THE PREFETCH'S ACCOUNTING: a prefetched row a read adopts is a hit; one the LRU takes without
     * a read is a drop. Two rows: 1 is the selection, 2 is the prediction. */
    HotFixture h;
    REQUIRE_EQ(h.open(2, policy_cfg(/*prefetch=*/true, /*sink=*/0, /*local=*/0), "d3"), RAD_OK);
    const int32_t one[] = { 1 };
    const int32_t two[] = { 2 };
    KVNvmeTier::HotSet u;
    u.sel = one; u.n_sel = 1;
    u.next = two; u.n_next = 1;
    REQUIRE_EQ(h.tier.hot_step(u), RAD_OK);
    CHECK_EQ(h.tier.prefetch_issued.load(), int64_t{1});
    CHECK_EQ(h.tier.kind_of(2), kPre);
    /* Step 2: the prediction was not read. The prefetch's row carries the earlier stamp of the two
     * (the prediction is filled before the selection in a step), so the LRU's first candidate is
     * exactly the prefetched block: dropping an unused prediction is cheaper than a selection row. */
    const int32_t four_[1] = { 4 };
    u.sel = four_; u.n_sel = 1;
    u.next = nullptr; u.n_next = 0;
    REQUIRE_EQ(h.tier.hot_step(u), RAD_OK);
    CHECK_EQ(h.tier.row_map()[2], -1);        /* the prefetched, unused row: the victim */
    CHECK_EQ(h.tier.prefetch_drop.load(), int64_t{1});
    REQUIRE_EQ(h.tier.hot_step(u), RAD_OK);
    CHECK(h.tier.row_map()[4] >= 0);
    CHECK_EQ(h.tier.prefetch_hit.load(), int64_t{0});
}

/* ----------------------------------- (e) a full plane still answers NOMEM and reads the mirror */
TEST(a_full_plane_still_answers_nomem_and_reads_the_mirror) {
    HotFixture f;
    REQUIRE_EQ(f.open(2, policy_cfg(/*prefetch=*/true, /*sink=*/1, /*local=*/0), "e"), RAD_OK);

    /* Both rows pinned by the hot set (the sink and the selection). */
    const int32_t sink[] = { 1 };
    const int32_t sel[]  = { 2 };
    KVNvmeTier::HotSet s;
    s.sink = sink; s.n_sink = 1;
    s.sel = sel;   s.n_sel  = 1;
    REQUIRE_EQ(f.tier.hot_step(s), RAD_OK);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{2});

    /* S2's answer to a full plane is unchanged: no row, RAD_E_NOMEM, the seam reads the mirror. */
    CHECK_EQ(f.tier.ensure(9), RAD_E_NOMEM);
    CHECK_EQ(f.tier.rows_full.load(), int64_t{1});
    CHECK_EQ(f.tier.row_map()[9], -1);
    CHECK_EQ(f.mismatch(9), int64_t{0});
    {
        int32_t row = 1234;
        const uint8_t* src = f.seam(9, 1, &row);
        CHECK_EQ(row, -1);
        CHECK_EQ(src, f.mirror.at(1, 9));
    }

    /* A hot id with no room is not an error: it is counted and served by the mirror, and neither the
     * pinned rows nor another block's bytes are touched. */
    const int32_t sel2[] = { 2, 9 };
    KVNvmeTier::HotSet s2;
    s2.sink = sink; s2.n_sink = 1;      /* the sink stays stated: without it block 1 would be unpinned
                                         * and the plane would have a victim, which is not this case */
    s2.sel = sel2; s2.n_sel = 2;
    int64_t missing = -1;
    CHECK_EQ(f.tier.hot_step(s2, nullptr, &missing), RAD_OK);
    CHECK_EQ(missing, int64_t{1});
    CHECK_EQ(f.tier.hot_missing.load(), int64_t{1});
    CHECK_EQ(f.tier.hot_evictions.load(), int64_t{0});   /* every row is pinned: nothing is taken */
    CHECK_EQ(f.tier.row_map()[9], -1);
    CHECK_EQ(f.mismatch(9), int64_t{0});

    /* A prefetch with no free row fills nothing (it never evicts), and the plane's rows are intact. */
    const int32_t pred[] = { 11 };
    KVNvmeTier::HotSet s3;
    s3.sink = sink; s3.n_sink = 1;
    s3.sel = sel;  s3.n_sel  = 1;
    s3.next = pred; s3.n_next = 1;
    REQUIRE_EQ(f.tier.hot_step(s3), RAD_OK);
    CHECK_EQ(f.tier.prefetch_issued.load(), int64_t{0});
    CHECK_EQ(f.tier.row_map()[11], -1);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{2});
    for (int32_t x : { 1, 2, 9, 11 }) CHECK_EQ(f.mismatch(x), int64_t{0});
}

/* ------------------------------------------------------------------ (f) the index is the scan */
/* THE LRU INDEX (14.12.2026): victim_row() is the candidate heap's front; victim_row_scan() is the
 * pre-index full-plane walk (the rule the tier used through commit d93b90b6). The two must return the
 * SAME ROW, not merely a row with the same stamp: the comparator's tie-break (lowest row index on an
 * equal stamp) is the scan's strict `<`. Random ops over the public API drive the states -- fills from
 * store and mirror, hits, prefetches, pins, unpins, evictions, frees -- and the equality is checked
 * after EVERY one of them, so a missed lru_refresh (a candidate the heap lost) or a stale entry (a
 * row that left the candidate set) fails here. `checks` states how many states were compared. */
TEST(states_and_the_index_agree) {
    HotFixture f;
    REQUIRE_EQ(f.open(12, policy_cfg(/*prefetch=*/true, /*sink=*/1, /*local=*/4), "i"), RAD_OK);
    uint64_t s = 0x0DDBA11CAFEF00Dull;
    auto rnd = [&](int64_t n) -> int64_t {
        s = mix(s + 0x9E3779B97F4A7C15ull);
        return (int64_t)(s % (uint64_t)(n > 0 ? n : 1));
    };
    int64_t checks = 0, with_victim = 0, no_victim = 0;
    for (int it = 0; it < 4000; ++it) {
        const int64_t op = rnd(8);
        if (op == 0) {
            (void)f.tier.ensure((int32_t)rnd(kBlocks));
        } else if (op == 1) {
            (void)f.tier.evict((int32_t)rnd(kBlocks));          /* RAD_E_STATE when pinned: a state too */
        } else if (op == 2) {
            (void)f.tier.pin((int32_t)rnd(kBlocks));
        } else if (op == 3) {
            (void)f.tier.unpin((int32_t)rnd(kBlocks));
        } else if (op == 4) {
            const int32_t b = (int32_t)rnd(kBlocks);
            (void)f.tier.forget_block(b);
            /* The freed id starts a NEW incarnation: mark it final again so the states keep rows in
             * play (and complete_blocks' own pin/unpin path runs here). */
            (void)f.tier.complete_blocks(&b, 1, nullptr, nullptr);
        } else {
            /* A hot step with random lists (ids may repeat and may be absent: both are states). */
            std::vector<int32_t> sink(1), local(6), sel(10), next(6);
            for (auto& b : sink)  b = (int32_t)rnd(kBlocks);
            for (auto& b : local) b = (int32_t)rnd(kBlocks);
            for (auto& b : sel)   b = (int32_t)rnd(kBlocks);
            for (auto& b : next)  b = (int32_t)rnd(kBlocks);
            const int64_t n_sel  = rnd(11), n_local = rnd(7), n_next = rnd(7);
            KVNvmeTier::HotSet hs;
            hs.sink = sink.data();   hs.n_sink  = 1;
            /* The local window is "oldest to newest": the tier keeps the tail (cfg.local = 4). */
            hs.local = local.data(); hs.n_local = n_local;
            hs.sel = sel.data();     hs.n_sel   = n_sel;
            hs.next = next.data();   hs.n_next  = n_next;
            (void)f.tier.hot_step(hs);
        }
        const int32_t idx  = f.tier.victim_row();
        const int32_t scan = f.tier.victim_row_scan();
        CHECK_EQ(idx, scan);
        if (idx != scan) std::fprintf(stderr, "index %d != scan %d after op %lld of iteration %d\n",
                                      idx, scan, (long long)op, it);
        if (idx >= 0) ++with_victim; else ++no_victim;
        ++checks;
    }
    CHECK_EQ(checks, int64_t{4000});
    /* Both classes of state were really reached: a plane with candidates (the victim is a row) and
     * one with none (every row pinned or free). An index that answered -1 everywhere, or one that
     * answered a row at random, would pass neither count. */
    CHECK(with_victim > 100);
    CHECK(no_victim > 10);
}

/* --------------------------- (g) THE CARRY-OVER HOT SET (14.12.2026) */
TEST(the_carry_over_walks_only_what_the_step_must_act_on) {
    HotFixture f;
    REQUIRE_EQ(f.open(8, policy_cfg(/*prefetch=*/false, /*sink=*/1, /*local=*/2), "g"), RAD_OK);

    const int32_t sink[]  = { 10 };
    const int32_t local[] = { 20, 21, 22 };   /* oldest to newest: 21 and 22 are taken */
    const int32_t sel[]   = { 30, 31 };
    KVNvmeTier::HotSet s;
    s.sink = sink;  s.n_sink  = 1;
    s.local = local; s.n_local = 3;
    s.sel = sel;    s.n_sel   = 2;
    int64_t fetched = -1, missing = -1;
    REQUIRE_EQ(f.tier.hot_step(s, &fetched, &missing), RAD_OK);
    CHECK_EQ(fetched, int64_t{5});            /* sink + 21,22 + 30,31: every one a new id */
    CHECK_EQ(missing, int64_t{0});
    CHECK_EQ(f.tier.hot_carried.load(), int64_t{0});
    CHECK_EQ(f.tier.pinned_rows(), int64_t{5});
    const int64_t pins0 = f.tier.hot_pins.load();
    CHECK_EQ(pins0, int64_t{5});

    /* STEP 2, THE SAME LISTS: every id is carried over -- nothing fetched, nothing counted missing,
     * no pin taken, and every row still the mirror's bytes. A mutation that drops the carry-over
     * (hot_ids_ gets every id again) fails the carried count here. */
    fetched = missing = -1;
    REQUIRE_EQ(f.tier.hot_step(s, &fetched, &missing), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(missing, int64_t{0});
    CHECK_EQ(f.tier.hot_carried.load(), int64_t{2});   /* the SELECTION's two members (the feed is acted on) */
    CHECK_EQ(f.tier.pinned_rows(), int64_t{5});
    CHECK_EQ(f.tier.hot_pins.load(), pins0);
    for (int32_t x : { 10, 21, 22, 30, 31 }) {
        CHECK_EQ(f.tier.kind_of(x), kPinned);
        CHECK_EQ(f.mismatch(x), int64_t{0});
    }

    /* A NEW ID IN THE LIST IS STILL ACTED ON, the carried ones are not. */
    const int32_t sel2[] = { 30, 31, 32 };
    s.sel = sel2; s.n_sel = 3;
    fetched = missing = -1;
    REQUIRE_EQ(f.tier.hot_step(s, &fetched, &missing), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.hot_carried.load(), int64_t{2});   /* step 2's 30,31; step 3 changed the length:
                                                        * a rebuild, so 30,31 were entered again */
    CHECK_EQ(f.tier.kind_of(32), kPinned);
    CHECK_EQ(f.mismatch(32), int64_t{0});

    /* THE PIN THE CALLER TAKES BACK (unpin): the carry-over ends and the next step pins it again
     * (a mutation that drops hot_invalidate from unpin leaves the row unpinned and fails here). */
    REQUIRE_EQ(f.tier.unpin(30), RAD_OK);
    const int64_t pins1 = f.tier.hot_pins.load();
    REQUIRE_EQ(f.tier.hot_step(s, &fetched, &missing), RAD_OK);
    CHECK_EQ(f.tier.kind_of(30), kPinned);
    CHECK_EQ(f.tier.hot_pins.load(), pins1 + 1);

    /* THE ROW THE CALLER EVICTS (evict): the same statement for evict(). */
    REQUIRE_EQ(f.tier.unpin(31), RAD_OK);
    REQUIRE_EQ(f.tier.evict(31), RAD_OK);
    CHECK_EQ(f.tier.row_map()[31], -1);
    fetched = missing = -1;
    REQUIRE_EQ(f.tier.hot_step(s, &fetched, &missing), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});            /* the row is filled again */
    CHECK(f.tier.row_map()[31] >= 0);
    CHECK_EQ(f.tier.kind_of(31), kPinned);
    CHECK_EQ(f.mismatch(31), int64_t{0});

    /* THE ID'S INCARNATION ENDING (forget_block): the carry-over ends with it; the id is acted on
     * again (a mutation that drops the invalidate from forget_block leaves block 10 without a row). */
    REQUIRE_EQ(f.tier.forget_block(10), RAD_OK);
    REQUIRE_EQ(f.tier.note_complete(sink, 1), RAD_OK);
    fetched = missing = -1;
    REQUIRE_EQ(f.tier.hot_step(s, &fetched, &missing), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK(f.tier.row_map()[10] >= 0);
    CHECK_EQ(f.tier.kind_of(10), kPinned);
    CHECK_EQ(f.mismatch(10), int64_t{0});

    /* THE POOLED HOT STEP (the served form): the same statements through hot_fill_pooled, and the
     * pooled arm's lowering must be retried (a mutation that keeps a lowered id's mark leaves 5 and
     * 6 without a row at step 3). */
    HotFixture q;
    REQUIRE_EQ(q.open(4, policy_cfg(/*prefetch=*/false, /*sink=*/0, /*local=*/0), "g3",
                      /*read_threads=*/2), RAD_OK);
    const int32_t four1[] = { 1, 2, 3, 4 };
    KVNvmeTier::HotSet v;
    v.sel = four1; v.n_sel = 4;
    int64_t qmiss = -1, qfetched = -1;
    REQUIRE_EQ(q.tier.hot_step(v, &qfetched, &qmiss), RAD_OK);
    CHECK_EQ(qfetched, int64_t{4});
    const int32_t four2[] = { 3, 4, 5, 6 };
    v.sel = four2; v.n_sel = 4;
    REQUIRE_EQ(q.tier.hot_step(v, &qfetched, &qmiss), RAD_OK);
    CHECK_EQ(qmiss, int64_t{2});              /* the plane is full: 5 and 6 have no row this step */
    REQUIRE_EQ(q.tier.hot_step(v, &qfetched, &qmiss), RAD_OK);
    CHECK_EQ(qmiss, int64_t{0});              /* ...and both are acted on again */
    CHECK(q.tier.row_map()[5] >= 0);
    CHECK(q.tier.row_map()[6] >= 0);
    CHECK_EQ(q.mismatch(5), int64_t{0});
    CHECK_EQ(q.mismatch(6), int64_t{0});
    CHECK_EQ(q.tier.hot_carried.load(), int64_t{6});   /* 3,4 carried at step 2 (they never left the
                                                        * set) + all four at step 3 */

    /* THE POOLED DEFER ARM (no free row and every row pinned) and the lowering after it: the ids
     * the plane could not place are acted on again (a mutation that keeps a deferred or lowered id's
     * mark leaves 5 and 6 without a row at step 4). */
    HotFixture t2;
    REQUIRE_EQ(t2.open(4, policy_cfg(/*prefetch=*/false, /*sink=*/0, /*local=*/0), "g5",
                       /*read_threads=*/2), RAD_OK);
    const int32_t all4[]  = { 1, 2, 3, 4 };
    const int32_t plus2[] = { 1, 2, 3, 4, 5, 6 };
    const int32_t drop2[] = { 1, 2, 5, 6 };
    KVNvmeTier::HotSet z;
    z.sel = all4;  z.n_sel = 4;
    int64_t zf = -1, zm = -1;
    REQUIRE_EQ(t2.tier.hot_step(z, &zf, &zm), RAD_OK);
    CHECK_EQ(zf, int64_t{4});
    z.sel = plus2; z.n_sel = 6;
    REQUIRE_EQ(t2.tier.hot_step(z, &zf, &zm), RAD_OK);
    CHECK_EQ(zm, int64_t{2});                 /* the plane is full and every row pinned: deferred */
    z.sel = drop2; z.n_sel = 4;
    REQUIRE_EQ(t2.tier.hot_step(z, &zf, &zm), RAD_OK);
    CHECK_EQ(zm, int64_t{2});                 /* 3 and 4 leave; their rows are lowered, not reused */
    REQUIRE_EQ(t2.tier.hot_step(z, &zf, &zm), RAD_OK);
    CHECK_EQ(zm, int64_t{0});                 /* the freed rows are 5's and 6's now */
    CHECK(t2.tier.row_map()[5] >= 0);
    CHECK(t2.tier.row_map()[6] >= 0);
    CHECK_EQ(t2.mismatch(5), int64_t{0});
    CHECK_EQ(t2.mismatch(6), int64_t{0});

    /* THE POOLED SKIP ARM, on a plane with room: a block whose bytes are not final yet gets no row,
     * and it is acted on again once it is final (a mutation that keeps the skipped id's mark leaves
     * it without a row for ever). */
    HotFixture r;
    REQUIRE_EQ(r.open(8, policy_cfg(/*prefetch=*/false, /*sink=*/0, /*local=*/0), "g4",
                      /*read_threads=*/2), RAD_OK);
    const int32_t two[] = { 1, 2 };
    const int32_t three[] = { 1, 2, 3 };
    KVNvmeTier::HotSet w;
    w.sel = two; w.n_sel = 2;
    int64_t sf = -1, sm = -1;
    REQUIRE_EQ(r.tier.hot_step(w, &sf, &sm), RAD_OK);
    CHECK_EQ(sf, int64_t{2});
    REQUIRE_EQ(r.tier.forget_block(1), RAD_OK);   /* block 1's incarnation ends: not final, row freed */
    w.sel = three; w.n_sel = 3;
    REQUIRE_EQ(r.tier.hot_step(w, &sf, &sm), RAD_OK);
    CHECK_EQ(sm, int64_t{1});                     /* not final: no row (the pooled ActSkip arm) */
    CHECK_EQ(r.tier.row_map()[1], -1);
    REQUIRE_EQ(r.tier.note_complete(two, 1), RAD_OK);   /* block 1 completes */
    REQUIRE_EQ(r.tier.hot_step(w, &sf, &sm), RAD_OK);
    CHECK_EQ(sm, int64_t{0});
    CHECK(r.tier.row_map()[1] >= 0);
    CHECK_EQ(r.tier.kind_of(1), kPinned);
    CHECK_EQ(r.mismatch(1), int64_t{0});

    /* THE SELECTION DIFF (14.12.2026): one mutable selection; a changed entry is the only id acted
     * on, and the id it replaced is the only row unpinned. A mutation that leaves the previous copy
     * stale re-enters the changed id and unpins the old one on EVERY call. */
    HotFixture d;
    REQUIRE_EQ(d.open(8, policy_cfg(/*prefetch=*/false, /*sink=*/0, /*local=*/0), "g6"), RAD_OK);
    int32_t sel3[3] = { 1, 2, 3 };
    KVNvmeTier::HotSet y;
    y.sel = sel3; y.n_sel = 3;
    int64_t df = -1, dm = -1;
    REQUIRE_EQ(d.tier.hot_step(y, &df, &dm), RAD_OK);
    CHECK_EQ(df, int64_t{3});
    CHECK_EQ(d.tier.hot_pins.load(), int64_t{3});
    CHECK_EQ(d.tier.hot_carried.load(), int64_t{0});
    sel3[1] = 4;                              /* one entry changes: 2 -> 4 */
    REQUIRE_EQ(d.tier.hot_step(y, &df, &dm), RAD_OK);
    CHECK_EQ(df, int64_t{1});                 /* the diff fetched only the new id */
    CHECK(d.tier.row_map()[4] >= 0);
    CHECK_EQ(d.tier.kind_of(4), kPinned);
    CHECK_EQ(d.tier.kind_of(2), kSelected);   /* the id whose last entry changed away: unpinned */
    CHECK_EQ(d.tier.hot_unpins.load(), int64_t{1});
    CHECK_EQ(d.tier.hot_pins.load(), int64_t{4});
    CHECK_EQ(d.tier.hot_carried.load(), int64_t{2});   /* 1 and 3 carried */
    /* the SAME array again: nothing is acted on, nothing is unpinned (the previous copy is current) */
    REQUIRE_EQ(d.tier.hot_step(y, &df, &dm), RAD_OK);
    CHECK_EQ(df, int64_t{0});
    CHECK_EQ(d.tier.hot_unpins.load(), int64_t{1});
    CHECK_EQ(d.tier.hot_pins.load(), int64_t{4});
    CHECK_EQ(d.tier.hot_carried.load(), int64_t{5});   /* + 1,3,4 */
    CHECK_EQ(d.mismatch(1) + d.mismatch(3) + d.mismatch(4), int64_t{0});
    /* A NEW SELECTION LENGTH REBUILDS (the parent's walk): the old ids leave, the new ones enter. */
    int32_t selp[2] = { 1, 3 };
    y.sel = selp; y.n_sel = 2;
    REQUIRE_EQ(d.tier.hot_step(y, &df, &dm), RAD_OK);
    CHECK_EQ(df, int64_t{0});                 /* 1 and 3 re-entered and have their rows */
    CHECK_EQ(d.tier.kind_of(4), kSelected);   /* 4 left the set */
    /* A RETRY: an id that stays a member but whose row was taken back is acted on again even though
     * the selection did not change. */
    REQUIRE_EQ(d.tier.forget_block(1), RAD_OK);
    REQUIRE_EQ(d.tier.note_complete(selp, 1), RAD_OK);
    REQUIRE_EQ(d.tier.hot_step(y, &df, &dm), RAD_OK);
    CHECK_EQ(df, int64_t{1});
    CHECK(d.tier.row_map()[1] >= 0);
    CHECK_EQ(d.tier.kind_of(1), kPinned);
    CHECK_EQ(d.mismatch(1), int64_t{0});
    /* A DIRTY ID THAT LEAVES AND RE-ENTERS is acted on ONCE: its retry is spent by the entry (a
     * mutation that leaves it armed while it enters fetches it twice). The length never changes, so
     * both calls take the diff path. */
    REQUIRE_EQ(d.tier.forget_block(3), RAD_OK);
    int32_t sel35[2] = { 1, 5 };
    y.sel = sel35; y.n_sel = 2;
    REQUIRE_EQ(d.tier.hot_step(y, &df, &dm), RAD_OK);   /* 3 departs while dirty, 5 enters */
    CHECK_EQ(df, int64_t{1});
    y.sel = selp; y.n_sel = 2;
    const int64_t pinsb = d.tier.hot_pins.load();
    REQUIRE_EQ(d.tier.hot_step(y, &df, &dm), RAD_OK);   /* 3 re-enters: its retry spent by the entry */
    CHECK_EQ(df, int64_t{0});                 /* its parked row (THE GUARD's delay) is re-pinned */
    CHECK(d.tier.hot_pins.load() - pinsb <= int64_t{1});   /* never once by each list */
    CHECK_EQ(d.mismatch(1) + d.mismatch(3), int64_t{0});

    /* THE PREFETCH ARMS NO CARRY-OVER: a prefetched row a read adopts must still be promoted in its
     * step and an unused prediction must still be stamped before the selection. */
    HotFixture g;
    REQUIRE_EQ(g.open(8, policy_cfg(/*prefetch=*/true, /*sink=*/0, /*local=*/0), "g2"), RAD_OK);
    const int32_t one[] = { 1 };
    KVNvmeTier::HotSet u;
    u.sel = one; u.n_sel = 1;
    REQUIRE_EQ(g.tier.hot_step(u), RAD_OK);
    REQUIRE_EQ(g.tier.hot_step(u), RAD_OK);
    CHECK_EQ(g.tier.hot_carried.load(), int64_t{0});
}

/* ---------- (h) F8: a row THIS COMMIT retired is not handed to a fill inside the same commit */
/* The engine's step makes two hot_step calls -- the step's issue (engine.cpp's issue_ahead) and its
 * commit -- and hot_step used to release every parked row at its first call. A row a complete_blocks
 * retired (the deferred free's apply, the commit's own reserve) was therefore free to be filled again
 * in the same commit, while a launch that had read its old presence word could still be reading it.
 * The commit's parks are held to the NEXT complete_blocks; this case drives exactly that window.
 *
 * DEPENDENCY: Cfg::row_cache is left at its default false (only nomirror is set), so row_cache_ is
 * false and maintain_reserve() is a no-op -- the only parks here are the hot step's own lowering. If
 * a later edit arms the cache, free_rows() == 2 / parked_rows() == 1 / park_held == 1 must be
 * re-derived (the reserve adds parks of its own). */
TEST(a_row_retired_by_this_commit_is_not_handed_to_a_fill_in_it) {
    HotFixture f;
    REQUIRE_EQ(f.open(4, policy_cfg(/*prefetch=*/false, /*sink=*/1, /*local=*/1), "r8",
                      /*read_threads=*/0, /*nomirror=*/true), RAD_OK);

    /* (a) Block 9 has an extent, so a hot fill of it is a real store read. This fixture binds a REAL
     * mirror (Cfg::mirror_placeholder is false), which is why write_back works under NOMIRROR; a
     * served NOMIRROR start refuses it. */
    REQUIRE_EQ(f.tier.write_back(9), RAD_OK);
    f.tier.flush();
    REQUIRE(f.tier.store().resident(9));

    /* (b) Four blocks' rows, all of the plane's four. They are ordinary rows: unpinned and Selected.
     * The fixture's blocks are all final already (mark_all_final), and complete_blocks skips a final
     * block -- so the commit that would unpin a completed row cannot do it here; unpin() is exactly
     * the same state change. */
    const int32_t four_blocks[4] = { 1, 2, 3, 4 };
    int64_t reserved = -1;
    REQUIRE_EQ(f.tier.reserve_rows(four_blocks, 4, &reserved), RAD_OK);
    CHECK_EQ(reserved, int64_t{4});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    for (int32_t b : { 1, 2, 3, 4 }) REQUIRE_EQ(f.tier.unpin(b), RAD_OK);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});

    /* (c) The id's incarnation ends: NOMIRROR defers the free, so its row is still the id's. */
    REQUIRE_EQ(f.tier.forget_block(3), RAD_OK);
    CHECK_EQ(f.tier.deferred_frees(), int64_t{1});
    CHECK(f.tier.row_of(3) >= 0);

    /* (d) The first complete_blocks after the forget only swaps the ledger: the free is NOT applied
     * on the first call (the step recorded then has run at the second). */
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    CHECK_EQ(f.tier.deferred_frees(), int64_t{1});
    CHECK(f.tier.row_of(3) >= 0);

    /* (e) The second applies it: the row is RETIRED IN THIS COMMIT -- free only at the next one. */
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    CHECK_EQ(f.tier.deferred_frees(), int64_t{0});
    CHECK_EQ(f.tier.row_of(3), int32_t{-1});
    CHECK_EQ(f.tier.forgotten.load(), int64_t{1});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});        /* retired, not free */
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});      /* retiring is not a park */
    CHECK_EQ(f.tier.park_held.load(), int64_t{1});   /* the row a same-commit release would have freed */

    /* (f) A hot step IN THAT SAME COMMIT (the engine's issue call). Block 9 has no row, so the plane
     * is full from the step's point of view: the LRU's row is taken and parked for the NEXT step, and
     * block 9 is served by S2's path this step. BEFORE THE FIX the retired row was free here and the
     * fill rewrote it at once (row_map()[9] == block 3's row, fetched 1). */
    const int32_t nine[1] = { 9 };
    KVNvmeTier::HotSet s;
    s.sel = nine; s.n_sel = 1;
    int64_t fetched = -1, missing = -1;
    REQUIRE_EQ(f.tier.hot_step(s, &fetched, &missing), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(missing, int64_t{1});
    CHECK_EQ(f.tier.hot_missing.load(), int64_t{1});
    CHECK_EQ(f.tier.hot_evictions.load(), int64_t{1});
    CHECK_EQ(f.tier.row_map()[9], -1);
    CHECK_EQ(f.tier.park_held.load(), int64_t{1});
    CHECK_EQ(f.tier.parked_rows(), int64_t{1});      /* the step's victim, parked for the next step */

    /* (g) The next commit releases both: the row this commit retired and the step's own victim. */
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{2});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});

    /* (h) The next step's hot set gets its row -- from the store's extent, so the bytes are block
     * 9's own (the retired row, freed one commit later, is an ordinary free row again). */
    fetched = -1; missing = -1;
    REQUIRE_EQ(f.tier.hot_step(s, &fetched, &missing), RAD_OK);
    CHECK(f.tier.row_map()[9] >= 0);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(missing, int64_t{0});
    CHECK_EQ(f.tier.from_store.load(), int64_t{1});
    CHECK_EQ(f.mismatch(9), int64_t{0});
}

RAD_TEST_MAIN()
