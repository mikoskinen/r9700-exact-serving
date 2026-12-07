/* kvnvmegroup_test.cpp -- the stage seam's GROUP fetch (kvstream/nvmetier.h,
 * nvmetier_fetch_group; design/NVME-KV-DESIGN-1206.md §2 "Host cache").
 *
 * The seam fetches the blocks its stage fill will read into every rank's tier rows before the pass
 * is released. Under NOMIRROR each rank's resolve and stage read their own rows and the store is
 * rank 0's, so the fetch can succeed on one rank and fail on another; decided per rank inside the
 * pass, the failing rank skipped the group's setup while its peers issued their kernels and waited
 * on the device collectives for the kernels it never launched (the 07.12 NOMIRROR stop's hang: a
 * futexed step thread in RankBarrier::arrive_and_wait beside two ranks in kfd_wait_on_events).
 * The call answers ONE verdict for the whole group, so the engine can fail the step once, before
 * any rank is released. What is proved here, over a SIMULATED GROUP of three ranks (three streams,
 * three tiers, three stores -- the harness allows it: the module keys a tier by the view's memory
 * and reads the store path per open):
 *
 *   1. ALL RANKS SERVE -> ONE OK, AND EVERY RANK HOLDS THE BLOCK. Every id becomes a row on every
 *      rank, and each rank's row holds that rank's own mirror bytes (the tier served its own copy).
 *   2. ONE RANK CANNOT SERVE -> THE GROUP FAILS, BY NAME, THE SAME ANSWER FOR EVERY RANK. The
 *      verdict is that rank's status with that block named, whichever rank it is (rank 0 alone, a
 *      middle rank, the last one), a repeat answers the same thing, and the ranks that could serve
 *      kept their rows.
 *   3. THE LOWEST FAILING RANK IS THE VERDICT. With two ranks failing the group names the lower
 *      one, so the answer does not depend on the caller or on scheduling.
 *   4. A NON-FINAL ID IS NO FAILURE. A pass's own tail or a gap block has no row and no extent by
 *      design and the fill skips it; once it completes on every rank the group serves it.
 *
 * Geometry is kvnvmetier_test's miniature: three layers of 2 KiB a block, extent 8,192 B.
 */
#include "rad_test.h"

#include "kvstream/nvmetier.h"

#include <array>
#include <cstdio>
#include <cstdint>
#include <deque>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t kBbytes     = 2048;   /* one layer's block bytes */
constexpr int64_t kLayers     = 3;
constexpr int64_t kBlocks     = 24;     /* the id space */
constexpr int64_t kSlots      = 24;     /* the ring (rows default to slots + 128) */
constexpr int64_t kLayerStride = kBlocks * kBbytes;
constexpr int     kRanks      = 3;

/* One simulated rank's view of the group: its own mirror, its own maps and control block (so the
 * module sees a distinct view key and opens a distinct tier), and its own store path. */
struct Rank {
    std::vector<uint8_t> mirror;
    std::vector<int32_t> res, slot_block, slot_state;
    RadKVStream          st{};
    std::string          path;

    /* The module keys a tier by the view's memory (kvstream_view_key), and a freed test allocation
     * can come back at the same address: each rank's control block is therefore taken from a
     * process-lifetime arena, so a second simulated group is never mistaken for the first. */
    static int32_t* ctl_arena() {
        /* A deque never moves an element it already holds, so an earlier group's pointer stays
         * valid (the groups are used one at a time, but the module's cache outlives them all). */
        static std::deque<std::array<int32_t, 16>>* blocks = new std::deque<std::array<int32_t, 16>>;
        blocks->emplace_back();
        blocks->back().fill(0);
        return blocks->back().data();
    }

    void init(int r, int g) {
        mirror.assign((size_t)(kLayers * kLayerStride), 0);
        /* A per-rank pattern: the bytes one rank serves are its own. */
        for (size_t i = 0; i < mirror.size(); ++i)
            mirror[i] = (uint8_t)((i * 31u + (uint32_t)r * 97u) & 0xff);
        res.assign((size_t)(kLayers * kBlocks), -1);
        slot_block.assign((size_t)kSlots, -1);
        slot_state.assign((size_t)(kSlots * 2), 0);
        int32_t* c = ctl_arena();
        /* A group's own paths: the module caches a tier per view, so a second simulated group must
         * not open (and truncate) the first one's files. */
        path = radtest::tmp_path("kvg" + std::to_string(g) + "-r" + std::to_string(r) + ".ring");
        st.host              = mirror.data();
        st.res               = res.data();
        st.slot_block        = slot_block.data();
        st.slot_state        = slot_state.data();
        st.ctl               = c;
        st.block_bytes       = kBbytes;
        st.host_layer_stride = kLayerStride;
        st.slots             = kSlots;
        st.host_bytes        = kLayers * kLayerStride;
    }

    /* The rank's tier opens on its first call, at the path set just before it (the module reads
     * RADIANCE_KV_NVME_PATH per open). */
    void open() {
        ::setenv("RADIANCE_KV_NVME_PATH", path.c_str(), 1);
        (void)nvmetier_complete(&st, nullptr, 0);
    }

    /* The step that completes `ids` on this rank: final, and (write at completion) in the store
     * before the call returns -- the presence fence the fetch relies on. */
    void complete(const std::vector<int32_t>& ids) {
        ::setenv("RADIANCE_KV_NVME_PATH", path.c_str(), 1);
        /* S6: the engine gives every written block a ROW before the pass and the DEVICE writes the
         * row in it; the completion gathers the extent from that row (row-first). Here the "device"
         * is this helper: reserve, fill each row from this rank's mirror, then complete (final +
         * extent). Under the module's NOMIRROR the mirror is the carve-skip placeholder, so the
         * completion must never gather from it. */
        (void)nvmetier_reserve_rows(&st, ids.data(), (int64_t)ids.size());
        const int32_t* rows = nvmetier_row_map(&st);
        for (int32_t b : ids) {
            if (!rows || rows[b] < 0) continue;
            for (int64_t l = 0; l < kLayers; ++l) {
                int64_t n = 0;
                const uint8_t* plane = nvmetier_plane_layer(&st, l, &n);
                if (!plane || (int64_t)rows[b] >= n) continue;
                std::memcpy((uint8_t*)plane + (int64_t)rows[b] * kBbytes,
                            mirror.data() + l * kLayerStride + (int64_t)b * kBbytes, (size_t)kBbytes);
            }
        }
        (void)nvmetier_complete(&st, ids.data(), (int64_t)ids.size());
    }

    /* A rank that does NOT own the store (S6: the engine names one rank's tiers for the write):
     * its completed blocks are marked final and nothing is written -- no row, no extent. A fetch
     * of a block this rank did not row is the group failure the seam must decide once. */
    void complete_no_store(const std::vector<int32_t>& ids) {
        ::setenv("RADIANCE_KV_NVME_PATH", path.c_str(), 1);
        (void)nvmetier_note_complete(&st, ids.data(), (int64_t)ids.size());
    }
};

struct Group {
    Rank rank[kRanks];

    Group() {
        /* The tier's switches are read once per process: set them before the first call. */
        ::setenv("RADIANCE_KV_NVME", "1", 1);
        ::setenv("RADIANCE_KV_NVME_NOMIRROR", "1", 1);
        ::setenv("RADIANCE_KV_NVME_WRITE_AT_COMPLETION", "1", 1);
        ::setenv("RADIANCE_KV_NVME_GIB", "1", 1);
        ::setenv("RADIANCE_KV_NVME_ROWS", std::to_string(kSlots + 8).c_str(), 1);
        static int next_group = 0;
        const int g = next_group++;
        for (int r = 0; r < kRanks; ++r) rank[r].init(r, g);
    }

    const RadKVStream* const* views() {
        views_[0] = views_[1] = views_[2] = nullptr;
        for (int r = 0; r < kRanks; ++r) views_[r] = &rank[r].st;
        return views_;
    }

    int fetch(const std::vector<int32_t>& ids, int64_t* fetched = nullptr, int* bad_rank = nullptr,
              int32_t* bad_block = nullptr) {
        int64_t f = 0, m = 0;
        const int rc = nvmetier_fetch_group(views(), kRanks, ids.data(), (int64_t)ids.size(), &f, &m,
                                            bad_rank, bad_block);
        if (fetched) *fetched = f;
        return rc;
    }

    bool rowed(int r, int32_t block) {
        const int32_t* rows = nvmetier_row_map(&rank[r].st);
        return rows && rows[block] >= 0;
    }

    const RadKVStream* views_[kRanks] = {};
};

/* The bytes the rank's row holds at each layer equal that rank's mirror bytes at the block. */
void check_bytes(Group& g, int r, int32_t block) {
    const NVMeTierView v = nvmetier_view(&g.rank[r].st, 0);
    REQUIRE(v.rows != nullptr);
    const int32_t row = v.rows[block];
    REQUIRE(row >= 0);
    for (int64_t l = 0; l < kLayers; ++l) {
        const NVMeTierView lv = nvmetier_view(&g.rank[r].st, l);
        REQUIRE(lv.plane != nullptr);
        const uint8_t* got = g.rank[r].mirror.data() + l * kLayerStride + block * kBbytes;
        const uint8_t* rowb = lv.plane + (int64_t)row * kBbytes;
        CHECK_EQ(std::memcmp(got, rowb, (size_t)kBbytes), 0);
    }
}

TEST(all_ranks_serve_one_ok_and_every_rank_holds_the_block) {
    Group g;
    for (int r = 0; r < kRanks; ++r) g.rank[r].open();
    const std::vector<int32_t> ids{ 3, 7, 11 };
    for (int r = 0; r < kRanks; ++r) g.rank[r].complete(ids);

    int64_t fetched = 0;
    int bad_rank = -1;
    int32_t bad_block = -1;
    CHECK_EQ(g.fetch(ids, &fetched, &bad_rank, &bad_block), RAD_OK);
    CHECK_EQ(fetched, int64_t{ 0 });   /* the engine rowed every block at the build; the fetch is a hit */
    CHECK_EQ(bad_rank, -1);
    CHECK_EQ(bad_block, -1);
    for (int r = 0; r < kRanks; ++r) {
        for (int32_t b : ids) CHECK(g.rowed(r, b));
        check_bytes(g, r, 7);
    }
}

TEST(one_rank_cannot_serve_fails_the_whole_group_by_name) {
    /* The failing rank is each rank in turn: the verdict is that rank's, and a repeat is the same. */
    for (int missing = 0; missing < kRanks; ++missing) {
        Group g;
        for (int r = 0; r < kRanks; ++r) g.rank[r].open();
        const std::vector<int32_t> ids{ 4, 9 };
        for (int r = 0; r < kRanks; ++r) {
            if (r != missing) g.rank[r].complete(ids);
            else             g.rank[r].complete_no_store(ids);   /* final, no row, no extent */
        }

        int bad_rank = -1;
        int32_t bad_block = -1;
        CHECK_EQ(g.fetch(ids, nullptr, &bad_rank, &bad_block), RAD_E_STATE);
        CHECK_EQ(bad_rank, missing);
        CHECK_EQ(bad_block, 4);   /* the first id the rank could not serve */
        /* The same answer again: the verdict is a function of the group, not of the call. */
        int bad_rank2 = -1;
        int32_t bad_block2 = -1;
        CHECK_EQ(g.fetch(ids, nullptr, &bad_rank2, &bad_block2), RAD_E_STATE);
        CHECK_EQ(bad_rank2, bad_rank);
        CHECK_EQ(bad_block2, bad_block);

        /* The ranks that could serve DID (the failure is not a rollback): their rows are filled. */
        for (int r = 0; r < kRanks; ++r)
            for (int32_t b : ids) CHECK_EQ(g.rowed(r, b), r != missing);
    }
}

TEST(a_block_that_is_not_final_yet_is_no_failure) {
    /* A pass's own tail (or a gap block between the named runs) has no row and no extent by design,
     * and the stage fill skips it -- a non-final id must not fail the group. Once the block
     * completes on every rank the group serves it. */
    Group g;
    for (int r = 0; r < kRanks; ++r) g.rank[r].open();
    const std::vector<int32_t> ids{ 10, 12 };
    for (int r = 0; r < kRanks; ++r)
        if (r != 1) g.rank[r].complete(ids);

    int bad_rank = -1;
    int32_t bad_block = -1;
    CHECK_EQ(g.fetch(ids, nullptr, &bad_rank, &bad_block), RAD_OK);
    CHECK_EQ(bad_rank, -1);
    CHECK_EQ(bad_block, -1);
    CHECK(g.rowed(0, 10));
    CHECK(!g.rowed(1, 10));   /* a non-final block gets no row: the fill skips it by design */

    /* The block completes on rank 1 (write at completion): the group serves every id everywhere
     * -- the failure state, had there been one, leaves nothing behind. */
    g.rank[1].complete(ids);
    int64_t fetched = 0;
    CHECK_EQ(g.fetch(ids, &fetched, nullptr, nullptr), RAD_OK);
    CHECK_EQ(fetched, int64_t{ 0 });   /* the rank rowed its blocks when it completed them */
    for (int r = 0; r < kRanks; ++r)
        for (int32_t b : ids) CHECK(g.rowed(r, b));
}

TEST(the_lowest_failing_rank_is_the_verdict) {
    Group g;
    for (int r = 0; r < kRanks; ++r) g.rank[r].open();
    const std::vector<int32_t> ids{ 5, 6, 8 };
    g.rank[0].complete(ids);                 /* rank 0 serves */
    g.rank[1].complete_no_store(ids);        /* final, no row, no extent */
    g.rank[2].complete_no_store(ids);
    int bad_rank = -1;
    int32_t bad_block = -1;
    CHECK_EQ(g.fetch(ids, nullptr, &bad_rank, &bad_block), RAD_E_STATE);
    CHECK_EQ(bad_rank, 1);
    CHECK_EQ(bad_block, 5);
}

}  /* namespace */

RAD_TEST_MAIN()
