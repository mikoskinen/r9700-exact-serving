/* kvnvmegroupm_test.cpp -- the MIRROR form's store identity: whose bytes the store holds, and whose
 * tier may write or read it (core/kvstream/nvmetier.cpp, entry_locked / nvmetier_complete;
 * design/NVME-KV-DESIGN-1206.md §2 "Block format").
 *
 * THE DEFECT (04:35, the mirror+HOT+WAC+VERIFY cell): with RADIANCE_KV_NVME_NOMIRROR unset every rank
 * opened the SAME store file (the `.r<rank>` suffix was taken only under NOMIRROR), each open
 * O_TRUNC'ing the file and each rank claiming the same extent numbers -- while the engine's commit
 * calls nvmetier_complete on EVERY rank's tier and write-at-completion writes on every rank. So a
 * peer's write landed on the reader's extent, and the only reader (rank 0) read foreign bytes: every
 * store read CRC'd wrong (`CRC refused`), fill_row marked the block bad (`bad 1,006`), and the row
 * miss had no fall-through. What is proved here, over a SIMULATED GROUP of two ranks (two streams, two
 * tiers, one store env path -- the module derives each rank's own file), with the mirror form's
 * switches (RADIANCE_KV_NVME + WRITE_AT_COMPLETION; NOMIRROR unset):
 *
 *   1. A PEER'S COMPLETION OF THE SAME BLOCK NEVER OVERWRITES THE READER'S BYTES. Rank 0 completes
 *      block 7 (its store gets its bytes), then the peer completes the same id with its own payload
 *      -- the defect's overwrite order and the same extent number. The peer's own file stays EMPTY
 *      (it claims no extent: the mirror form's store is rank 0's one cache), and rank 0's fetch is
 *      served ITS OWN bytes from its own store -- proved sharply by mutating rank 0's mirror after
 *      the completion, so the row's bytes can only be the store's copy (a mirror fill would hand
 *      back the new ones).
 *   2. A PEER'S TIER READS NO STORE BYTES AT ALL. After its completion the peer's fetch of the same
 *      id is its own mirror's CURRENT bytes (the mirror form's fallback arm; it holds no extent),
 *      and its file is still empty.
 *
 * Geometry is the tier tests' miniature: three layers of 2 KiB a block (one block 6,144 B, extent
 * 8,192 B), a 24-id space.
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
#include <sys/stat.h>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t kBbytes      = 2048;   /* one layer's block bytes */
constexpr int64_t kLayers      = 3;
constexpr int64_t kBlocks      = 24;     /* the id space */
constexpr int64_t kSlots       = 24;     /* the ring (rows default to slots + 128, capped at blocks) */
constexpr int64_t kLayerStride = kBlocks * kBbytes;
constexpr int     kRanks       = 2;

/* A file's size in bytes, or -1 when it does not exist. */
int64_t file_size(const std::string& p) {
    struct stat st {};
    if (::stat(p.c_str(), &st) != 0) return -1;
    return (int64_t)st.st_size;
}

/* The bytes of one layer's block in a rank's mirror, as a payload (layer-major, as an extent is). */
std::vector<uint8_t> mirror_payload(const std::vector<uint8_t>& mirror, int32_t block) {
    std::vector<uint8_t> p((size_t)(kLayers * kBbytes));
    for (int64_t l = 0; l < kLayers; ++l)
        std::memcpy(p.data() + l * kBbytes,
                    mirror.data() + l * kLayerStride + (int64_t)block * kBbytes, (size_t)kBbytes);
    return p;
}

/* One simulated rank's view of the group: its own mirror, its own maps and control block (so the
 * module sees a distinct view key and opens a distinct tier). The STORE PATH is the group's ONE
 * base path for every rank -- exactly what a start's environment holds -- and the module must
 * derive each rank's own file from it (the rank stated with nvmetier_view_rank). */
struct Rank {
    std::vector<uint8_t> mirror;
    std::vector<int32_t> res, slot_block, slot_state;
    RadKVStream          st{};
    std::string          base;   /* the group's store path (RADIANCE_KV_NVME_PATH) */
    int                  r = 0;

    /* The module keys a tier by the view's memory (kvstream_view_key), and a freed test allocation
     * can come back at the same address: each rank's control block is therefore taken from a
     * process-lifetime arena, so a second simulated group is never mistaken for the first. */
    static int32_t* ctl_arena() {
        static std::deque<std::array<int32_t, 16>>* blocks = new std::deque<std::array<int32_t, 16>>;
        blocks->emplace_back();
        blocks->back().fill(0);
        return blocks->back().data();
    }

    void init(int rank, int g, const std::string& base_path) {
        r = rank;
        base = base_path;
        mirror.assign((size_t)(kLayers * kLayerStride), 0);
        /* A per-rank pattern: the bytes one rank serves are its own. */
        for (size_t i = 0; i < mirror.size(); ++i)
            mirror[i] = (uint8_t)((i * 31u + (uint32_t)rank * 97u + (uint32_t)g * 7u) & 0xff);
        res.assign((size_t)(kLayers * kBlocks), -1);
        slot_block.assign((size_t)kSlots, -1);
        slot_state.assign((size_t)(kSlots * 2), 0);
        st.host              = mirror.data();
        st.res               = res.data();
        st.slot_block        = slot_block.data();
        st.slot_state        = slot_state.data();
        st.ctl               = ctl_arena();
        st.block_bytes       = kBbytes;
        st.host_layer_stride = kLayerStride;
        st.slots             = kSlots;
        st.host_bytes        = kLayers * kLayerStride;
    }

    /* The rank's own store file: the base path for rank 0, `<base>.r<rank>` above it (the module's
     * tier_path_rank; the test looks the file up to see what the tier actually wrote). */
    std::string own_file() const { return r > 0 ? base + ".r" + std::to_string(r) : base; }

    /* This rank's tier opens at the group's base path on its first call, at the rank this view was
     * stated with. */
    void open() {
        ::setenv("RADIANCE_KV_NVME_PATH", base.c_str(), 1);
        /* Stated before the first call (the engine's batch build does it before its resolve). */
        nvmetier_view_rank(&st, r);
        (void)nvmetier_complete(&st, nullptr, 0);
    }

    /* The step that completes `ids` on this rank, write-at-completion on: the blocks become final
     * and (the store's owner only) their bytes are in its store before the call returns. No rows are
     * reserved: in the mirror form the completion gathers from the mirror, as the cell's own rows 0
     * does. */
    void complete(const std::vector<int32_t>& ids) {
        ::setenv("RADIANCE_KV_NVME_PATH", base.c_str(), 1);
        (void)nvmetier_complete(&st, ids.data(), (int64_t)ids.size());
    }

    int fetch(const std::vector<int32_t>& ids, int64_t* fetched) {
        ::setenv("RADIANCE_KV_NVME_PATH", base.c_str(), 1);
        *fetched = 0;
        return nvmetier_fetch(&st, ids.data(), (int64_t)ids.size(), fetched);
    }
};

struct Group {
    Rank rank[kRanks];

    Group() {
        /* The tier's switches are read once per process: set them before the first call. The
         * MIRROR form -- NOMIRROR must be ABSENT (that is the form this suite states). */
        ::setenv("RADIANCE_KV_NVME", "1", 1);
        ::unsetenv("RADIANCE_KV_NVME_NOMIRROR");
        ::setenv("RADIANCE_KV_NVME_WRITE_AT_COMPLETION", "1", 1);
        ::setenv("RADIANCE_KV_NVME_GIB", "1", 1);
        ::setenv("RADIANCE_KV_NVME_ROWS", std::to_string(kSlots + 8).c_str(), 1);
        static int next_group = 0;
        const int g = next_group++;
        /* One base path for the group, the same value every rank's environment holds. */
        const std::string base = radtest::tmp_path("kvgm" + std::to_string(g) + ".ring");
        for (int r = 0; r < kRanks; ++r) rank[r].init(r, g, base);
    }

    const std::string& base() const { return rank[0].base; }
};

/* The bytes the rank's row holds at every layer equal `want` (an extent's payload). The row is
 * looked up through the module's own view of that rank, so this is what a resolve would read. */
void check_row_payload(Group& g, int rank, int32_t block, const std::vector<uint8_t>& want) {
    const NVMeTierView v0 = nvmetier_view(&g.rank[rank].st, 0);
    REQUIRE(v0.rows != nullptr);
    const int32_t row = v0.rows[block];
    REQUIRE(row >= 0);
    for (int64_t l = 0; l < kLayers; ++l) {
        const NVMeTierView lv = nvmetier_view(&g.rank[rank].st, l);
        REQUIRE(lv.plane != nullptr);
        const uint8_t* got = lv.plane + (int64_t)row * kBbytes;
        CHECK_EQ(std::memcmp(got, want.data() + l * kBbytes, (size_t)kBbytes), 0);
    }
}

TEST(a_peers_completion_of_the_same_block_never_overwrites_the_readers_bytes) {
    Group g;
    for (int r = 0; r < kRanks; ++r) g.rank[r].open();
    const std::vector<int32_t> ids{ 7 };

    /* Rank 0's completion publishes the block's bytes into its own store file. The payload is kept:
     * the row this case reads below may only ever hold these bytes. */
    const std::vector<uint8_t> rank0_bytes = mirror_payload(g.rank[0].mirror, 7);
    g.rank[0].complete(ids);
    CHECK(file_size(g.rank[0].own_file()) > 0);

    /* The peer completes the SAME id: under the defect its write landed on the same extent number of
     * the same file (each process O_TRUNC'ing and claiming from zero). With the fix a peer of the
     * mirror form's store owner claims no extent at all. */
    g.rank[1].complete(ids);
    CHECK_EQ(file_size(g.rank[1].own_file()), int64_t{ 0 });   /* opened, never written */
    CHECK(file_size(g.rank[0].own_file()) > 0);

    /* Rank 0's mirror changes AFTER the completion: a row filled from the mirror would carry the new
     * bytes, so the bytes below can only be the store's copy -- and they are RANK 0's own. */
    std::memset(g.rank[0].mirror.data() + 7 * kBbytes, 0xEE, (size_t)kBbytes);
    std::memset(g.rank[0].mirror.data() + kLayerStride + 7 * kBbytes, 0xEE, (size_t)kBbytes);
    std::memset(g.rank[0].mirror.data() + 2 * kLayerStride + 7 * kBbytes, 0xEE, (size_t)kBbytes);

    int64_t fetched = 0;
    /* Under the defect this call answers RAD_E_STATE (the peer's bytes at the extent CRC wrong) and
     * the block is marked bad. */
    CHECK_EQ(g.rank[0].fetch(ids, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{ 1 });
    check_row_payload(g, 0, 7, rank0_bytes);
}

TEST(a_peers_tier_reads_its_mirror_and_claims_no_extent) {
    Group g;
    for (int r = 0; r < kRanks; ++r) g.rank[r].open();
    const std::vector<int32_t> ids{ 11 };

    /* The owner writes the id; the peer completes it too (its own bytes, its own mirror). */
    g.rank[0].complete(ids);
    g.rank[1].complete(ids);
    const std::vector<uint8_t> peer_before = mirror_payload(g.rank[1].mirror, 11);

    /* The peer's mirror changes after its completion: its fetch has no extent to read (it wrote
     * none), so the mirror arm serves the CURRENT bytes -- the mirror form's fallback, unchanged. */
    for (int64_t l = 0; l < kLayers; ++l)
        std::memset(g.rank[1].mirror.data() + l * kLayerStride + 11 * kBbytes, 0x5A, (size_t)kBbytes);
    const std::vector<uint8_t> peer_after = mirror_payload(g.rank[1].mirror, 11);
    CHECK(std::memcmp(peer_before.data(), peer_after.data(), peer_before.size()) != 0);

    int64_t fetched = 0;
    CHECK_EQ(g.rank[1].fetch(ids, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{ 1 });   /* a row, filled from the peer's own mirror */
    check_row_payload(g, 1, 11, peer_after);
    CHECK_EQ(file_size(g.rank[1].own_file()), int64_t{ 0 });   /* still no extent: nothing to read */

    /* For contrast the owner serves the completed bytes of the same id from its store. */
    int64_t fetched0 = 0;
    CHECK_EQ(g.rank[0].fetch(ids, &fetched0), RAD_OK);
    CHECK_EQ(fetched0, int64_t{ 1 });
    check_row_payload(g, 0, 11, mirror_payload(g.rank[0].mirror, 11));
}

}  /* namespace */

RAD_TEST_MAIN()
