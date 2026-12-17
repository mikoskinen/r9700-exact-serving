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
 *   8. S3-P: A STAGED PASS'S FILL RE-ADOPTS THE PARKED ROWS (no byte moved, no store read), and the
 *      window's own reserve keeps the fill's floor: the coldest unpinned rows are lowered (store write
 *      first) and freed NOW, at most min(4,096, rows / 8) of them -- the arithmetic the 1M cold's
 *      NOMIRROR stop is made of, and the 14.12. AX warm-up's `free 0`.
 *   9. S3-P: A ROW WHOSE COPIES HAVE LANDED IS TAKEN BACK IN THE PASS (free at once, its extent the
 *      re-fetch's source), a pinned row is never taken, and without a window the parking is S3's.
 *  10. THE BUILD'S ROWS COME FROM THE PARKED POOL when the free pool is empty (13.12., the AgentX c32
 *      wall): the take leaves the parked list (no double free, no re-adoption, distinct rows), the
 *      block whose row was taken is one exact re-fetch, and the accounting free + parked + live holds
 *      at every step; the "no row" failure fires only when free + parked is short of the write set.
 *  11. AND FROM A STAGED PASS'S LIVE ROWS when its stage_open re-adopted the parked pool (the stop's
 *      exact state, free 0 / parked 0): the build lowers the coldest live row in place, re-publishes
 *      it for its own device store; after a resolving pass only where the commit has already waited
 *      for the step's own end (WRITE_AT_COMPLETION, engine.cpp's complete_order_wait) -- otherwise the
 *      window shut refuses, as before.
 *  12. THE FILL'S MAKE-ROOM TAKE IS A BATCH (13.12., the AgentX c32 cell at a full plane): the n
 *      coldest unpinned rows, picked in one scan (a one-row take made the piece one block), the
 *      pinned step rows never taken, the accounting free + parked + live = rows kept at every take,
 *      and the taken blocks one exact re-fetch each -- and 0 without a window.
 *  13. THE DOORBELL KEEPS A MARGIN OF ROWS A FULL PLANE CANNOT TAKE (13.12., the AgentX c32 cell's
 *      strict-refusal stop): the rows are set aside at a commit and usable at the NEXT one (THE
 *      GUARD's lag), outside the free and the parked pools, so the fill's driver and the build cannot
 *      reach them and a full plane still answers a miss -- fetched from the store, CRC checked.
 *  14. A STAGED RIDING PASS'S FILL IS SERVED FROM THE PARKED RESERVE (13.12., the AgentX c32
 *      window's stop at step 20269): lever RIDE's trunk MIXED pass stages its prefill ranges while
 *      its decode rows resolve on the ring, so its window stays shut; the fill's take (and its
 *      piece's return) come from the parked pool, never a live row and never the build's floor.
 *  15. AND FROM THE FILL'S OWN MARGIN (the second riding stop at step 20034): rows set aside at a
 *      commit, usable at the NEXT one, outside the free and the parked pools, so no re-adoption,
 *      build take or lowering can eat them.
 *  16. THE MARGIN'S TRANCHE IS USABLE AT THE PASS'S FIRST FILL (cell 6's stop at step 20154): the
 *      promotion is lazy -- a fill that runs before its step's per-commit entry still finds the
 *      rows taken at the previous commit.
 *  17. AND THE DOORBELL'S MARGIN PROMOTES AT THE SERVICE (cell 7's stop at step 20307): a tranche
 *      taken at a commit is usable by the service even when no per-commit entry has run since.
 *  18. A COMPLETION WHOSE ID'S INCARNATION ENDS UNDER ITS WRITE IS REFUSED, NOT SERVED (14.12., the
 *      VERIFY audit's wrong write in the mirror+HOT+WAC cell): the payload is gathered for one
 *      incarnation of the id (store_block captures the id's generation), and a free that lands while
 *      the write is still in flight takes the extent back and leaves the id unarmed -- so the read
 *      path can never be served bytes that were not the block's final ones; the final incarnation's
 *      own completion publishes normally.
 *  19. AUDIT #1 AS AN EXCLUSION LIST (17.12.): the rows a built-but-uncopied piece's descriptors read
 *      are the ONLY rows no path may lower or re-scatter -- a hold that names no row excludes nothing
 *      (the floor runs), a hold that names the plane stops it, the denial and skip counts say which,
 *      and the lifetime ledger is exact (sets - released is the flag itself; a release with nothing
 *      set is ignored, so the stage may name its tier at every site).
 *  20. AND WITH THE WINDOW SHUT THE SET IS NEVER READ (a characterization): the per-commit form parks
 *      its reserve exactly as the rule says -- the victim walk skips a named row and nothing else --
 *      and a window's close leaves the set as it is (it is the stage's, not the window's).
 *  21. THE SET IS THE TIER'S, NOT THE THREAD'S: one group's piece excludes its own rows and leaves the
 *      other group's alone, and a release on one tier never clears the other's set.
 *  22. THE TIER'S CLOSE RELEASES A LIVE SET, A WINDOW'S CLOSE DOES NOT (16.12., the restored
 *      lifetime): the stage owns the set's lifetime -- a window boundary is no host proof that a
 *      piece's descriptors landed -- so only the tier's own close() (a reopen must never inherit one)
 *      and the stage's host proofs (the next fill's sync, a copied piece, a new STEP's boundary)
 *      clear it. The report's `held` and the ledger survive a window's close, and the close's
 *      release is COUNTED: a reopen's row-cache line reads the lifetime ledger back, so a wipe
 *      (released 0 with the flag 0) is a failure, not an indistinguishable state.
 *  22b. A FILL'S SUCCESS RETURN KEEPS THE SET OF THE PIECE IT LEFT: the walk leaves its last piece
 *      built for the caller's arm, so the exit keeps its rows named and the NEXT staged window's
 *      pass-time floor stays stopped on exactly those rows until that arm is host-proven (the
 *      restored lifetime; stage.cpp's exit rule: release only with `o->src` empty).
 *  22c. AND THE NEXT FILL'S HOST SYNC IS WHAT RELEASES IT: a fill that holds nothing of its own
 *      releases at its own rad_stream_sync (past the waits the caller enqueued for the armed tail);
 *      the floor then lowers one row and its block comes back as one exact re-fetch.
 *  23. AUDIT #13: A RIDING FILL MAKES ROOM, BUT NEVER FROM A LIVE ROW (16.12.). A staged RIDING pass
 *      takes the fill's margin and the parked reserve, recycles each landed piece's rows, and -- its
 *      window shut -- does NOT fall through to the ordinary live scan (hot_step's pins are the only
 *      thing that made that safe, and they need RADIANCE_KV_NVME_HOT=1). A row its piece NAMES is
 *      excluded from the per-commit form, hot_step's victim walk and the build's live take, and a
 *      take whose every candidate is named FAILS BY NAME AT ONCE -- no wait: the caller holds the
 *      group lock, so no other path can free a row or release the set while the call runs (17.12.,
 *      the review's finding 1: the old 60 s cap was a guaranteed barrier stall). Each of those is
 *      asserted where the site would fire without the set (the build's with its named failure and
 *      the same call's success after the release, the hot step's with its miss/deny pair and a
 *      released control); the fill's own call site is card-verified -- the host's predicate case
 *      says why.
 *  24. S4-DEFER3: A DEFERRED FREE'S DISCRIMINATOR IS THE PIN (16.12.). A free whose id has no row
 *      defers the WHOLE incarnation end (final_/ext_inc_, which the recorded step's store resolve
 *      reads), so nothing of the old one is published: the staged fill leaves the id's parked row
 *      PARKED, every host fill (ensure, the pooled plan, the hot step) refuses its published row, and
 *      the apply takes back any UNPINNED row -- only the next life's PINNED build claim survives it.
 *      The mark lives free → apply (a drain no longer clears it), and a re-armed row is pinned.
 *  25. S4-DEFER4: THE COMPLETION THAT REPUBLISHES THE ID LANDS ITS PENDING FREE (17.12.). A free's
 *      end is never merely cancelled: a commit whose own block list names a pending id lands the
 *      whole end first (take-back of the bell's row included, `forgotten` moved) and then completes
 *      the block as the new life's -- so the store is fed this step's bytes, never the old extent's.
 *      Its OTHER arm is the apply's: an entry whose id moved on (a newer free bumped inc_gen_) is
 *      CANCELLED, and the cancel clears the id's defer mark with the entry -- only a ROWLESS free
 *      sets that mark and a rowed one never clears it, so left standing it would name a pending free
 *      nothing owns and the id could never be adopted again.
 *  30. THE 17.12. CARD GATE'S STOP, THE TIER'S HALF: THE BUILD RESERVES BESIDE A PIECE. Sixteen rows
 *      all live and unpinned, free 0, parked 0 -- the stop's exact state -- and a piece naming half
 *      the plane: the step's build takes its four rows from the live half the piece does NOT read,
 *      every named row keeps its own, and nothing is lost (this case fails on the pre-17.12. tree,
 *      which refused the take outright and failed by name after its wait).
 *  31. A PIECE'S NAMED ROW IS NEVER LOWERED, AND THE REST OF THE PLANE IS: the pass-time floor takes
 *      exactly the unnamed rows, the per-commit form takes nothing while every live row is named,
 *      evict() is refused for one (and block_protected() says why the retry is the caller's), and the
 *      counters (zero refused reuses, zero named rows lowered) hold; the release makes them ordinary
 *      rows again (this case fails if the protection goes).
 *  32. REGISTRATION IS BY BLOCK, NOT BY ROW INDEX: the fill reads rowmap[block] and registers under a
 *      different lock, so a row re-scattered in between would be named by index and copied wrong.
 *      stage_protect_run verifies every row of the run is still its block's, all-or-nothing; a
 *      mismatch names nothing and answers -1 (prot stale, must be 0), and the fill fails by name.
 *  33. A FREED ID UNDER A PIECE IS HELD OUT OF EVERY POOL: the deferred free's apply retires the row
 *      into the retiring list, the commit's release keeps it while the piece holds it (counted), and
 *      the release frees it exactly once. free + parked + live is rows - 1 meanwhile, by design.
 *  34. A WRITE SET THAT MEETS A PIECE'S NAMED ROW IS A DEFINED STATE (17.12., the exclusion-list
 *      adjudication; the review's finding 12 had it as a must-be-0 tripwire). The block a step
 *      writes can be the very block a built piece stages -- a sequence's current (partial) block is
 *      in the write set and in the staged runs at once -- so the re-arm must NOT refuse the step: it
 *      pins the row for the step (as a new claim does), counts the overlap, and the row stays the
 *      block's own (its bytes are rewritten in place by this step's store, at the positions the
 *      staged pass re-writes into the stage at identity). `*reserved` still counts NEW claims only:
 *      a re-arm hands out no row, so it reports 0 and only rearm_pinned moves.
 *  35. THE PIECE'S ROW CAP BOUNDS THE SET AND LEAVES THE BUILD ITS ROOM: one piece may name at most
 *      stage_piece_row_cap(plane_rows) -- the plane less four make-room batches (4 x 4,096 rows) on a
 *      real plane, an eighth on a miniature -- so a warm layer can never name the whole plane; the
 *      rows beyond go to the next piece, and a piece naming the cap's rows leaves the build the room
 *      it needs.
 *  36. THE EXCLUSION LIST'S RELEASE RE-INSERTS IN ONE ORDERED PASS (17.12. lrufix): the release used
 *      to re-insert every named row one lru_refresh at a time, and each lru_insert walked the linked
 *      list from its nearer end -- O(N x L) per release inside a stamp band (cell 6: 36,670 named
 *      rows, 1.13e9 walk steps in one release; prefill p50 1284.8 ms against 416.7 ms). The whole
 *      set is now re-inserted in one sorted merge per list (ordinary / held). The case drives 4,096
 *      named rows beside older and newer anchors and asserts the release's lru_walk_steps is
 *      bounded (the one-at-a-time release fails it: ~N^2/2 steps), then walks the whole victim order;
 *      the second case states the recency rule: the rows come back with their ORIGINAL stamps (the
 *      release moved nothing), and a held-list row returns to the HELD list, not the ordinary one.
 *
 * Geometry is the miniature the other tier tests use: three layers of 2 KiB a block (one block 6,144
 * B, extent 8,192 B).
 *
 * OPEN, NOT CLOSED BY THIS SUITE (named, so a later cell does not read a green run as their proof):
 *   - THE FILL'S USE OF THE CAP AND OF THE REGISTRATION IS CARD-VERIFIED ONLY. This binary runs no
 *     fill (the cases call the tier's own entry points) and has no DMA queue, so stage_pieces_on is
 *     never true: the walk never stops at stage_piece_row_cap(). The cases below state the predicate
 *     (case 35) and the tier's side (cases 30-33) on the host; the piece loop's own stop, its
 *     registration per descriptor and its make-room take are the gate's.
 *   - THE BUILD'S ORDINARY WAIT (predating this work) HAS NO HOST CASE HERE. A build that finds no
 *     row at all waits up to Cfg::build_wait_ms for the commit's reserve and then fails by name
 *     (reserve_rows, the timeout arm); the cases state the named, no-wait paths (23d) and the take
 *     paths (30, 35), not the timeout.
 */
#include "rad_test.h"
#include "mem/kvnvme.h"
#include "mem/kvnvmetier.h"
#include "kvstream/stage.h"
#include "device/device.h"   /* rad_xp_supported: the fill's DMA-queue input (the piece loop's gate) */

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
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

/* The `floor calls denied` value of a tier report: stage_hold_denied, the hold's own denial count
 * (kvnvmetier.h, "the hold"). The counter has no getter (it is the report's), so a case that needs
 * "the denial site ran" reads it from the line -- under the row cache, where the line lives. -1 when
 * the line is absent (the row cache off), so a caller can REQUIRE that it read one. */
int64_t report_floor_denied(const std::string& r) {
    const std::string key = "floor calls denied ";
    const size_t p = r.find(key);
    return p == std::string::npos ? int64_t{-1} : std::atoll(r.c_str() + p + key.size());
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

    int open(int64_t rows, bool nomirror, bool wac, bool row_cache, int64_t reserve, const std::string& tag = "",
             int64_t bell_keep = 0, int64_t build_floor = -1, int64_t fill_keep = 0,
             int read_threads = -1, int64_t build_wait = 4000) {
        path = radtest::tmp_path("kvnvmes3" + tag + ".ring");
        /* The doorbell's margin sizes itself from the plane (rows / 8); these cases state the S3/S3-P
         * behaviour, so they run with it OFF (0) exactly as before, and the margin's own case sets
         * its size. Set around tier.open(), which reads it once. A case that states the build's floor
         * (or the riding fill's share, which leaves it parked) sets it too; -1 leaves it default. The
         * fill's margin is OFF (0) unless a case states it. */
        char keep[32];
        std::snprintf(keep, sizeof(keep), "%lld", (long long)bell_keep);
        const char* prev = std::getenv("RADIANCE_KV_NVME_BELL_KEEP");
        const std::string prev_s = prev ? prev : "";
        setenv("RADIANCE_KV_NVME_BELL_KEEP", keep, 1);
        char floor_s[32];
        std::snprintf(floor_s, sizeof(floor_s), "%lld", (long long)build_floor);
        const char* prevf = std::getenv("RADIANCE_KV_NVME_BUILD_FLOOR");
        const std::string prevf_s = prevf ? prevf : "";
        if (build_floor >= 0) setenv("RADIANCE_KV_NVME_BUILD_FLOOR", floor_s, 1);
        char fkeep_s[32];
        std::snprintf(fkeep_s, sizeof(fkeep_s), "%lld", (long long)fill_keep);
        const char* prevk = std::getenv("RADIANCE_KV_NVME_FILL_KEEP");
        const std::string prevk_s = prevk ? prevk : "";
        setenv("RADIANCE_KV_NVME_FILL_KEEP", fkeep_s, 1);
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
        /* The build's wait against a held piece: a small bound lets a case watch the hold-aware cap
         * instead of the ordinary one without a 4-s wait. */
        c.build_wait_ms       = build_wait;
        /* The pooled doorbell pass's own cases state the readers here (the env switch is the
         * engine's form); -1 keeps the default (the env). */
        if (read_threads != -1) c.read_threads = read_threads;
        const int rc = tier.open(c);
        if (prev) setenv("RADIANCE_KV_NVME_BELL_KEEP", prev_s.c_str(), 1);
        else      unsetenv("RADIANCE_KV_NVME_BELL_KEEP");
        if (prevf) setenv("RADIANCE_KV_NVME_BUILD_FLOOR", prevf_s.c_str(), 1);
        else       unsetenv("RADIANCE_KV_NVME_BUILD_FLOOR");
        if (prevk) setenv("RADIANCE_KV_NVME_FILL_KEEP", prevk_s.c_str(), 1);
        else       unsetenv("RADIANCE_KV_NVME_FILL_KEEP");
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

/* THE SETTLE CHECK'S WINDOW (case 18): KVNVmeTier::set_test_write_seam calls this between a
 * completion's GATHER and its PUBLICATION, with no lock held. It does what the engine's allocator
 * does when a sequence ends under an in-flight completion: the block's FINAL mutation (the device
 * store's last write to its bytes) and then the free that ends the id's incarnation. */
struct MutateSeam {
    KVNvmeTier*           tier = nullptr;
    std::vector<uint8_t>* mirror = nullptr;
    int64_t               layer_stride = 0;
    uint64_t              tag = 0;
    int64_t               calls = 0;
};

void mutate_in_flight(void* arg, const int32_t* blocks, int64_t n) {
    MutateSeam* s = static_cast<MutateSeam*>(arg);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = blocks[i];
        for (int64_t l = 0; l < kLayers; ++l)
            fill(s->mirror->data() + l * s->layer_stride + (int64_t)b * kBbytes, kBbytes, s->tag);
        (void)s->tier->forget_block(b);
    }
    ++s->calls;
}

/* A block FINAL with its extent RESIDENT but with no incarnation the tier published -- the shape a
 * completion has while its write is still in flight, which is the doorbell's retry arm. The
 * completion is applied at the STORE only (store().done() consumed here), so the tier's ext_inc_
 * stays 0 and its next drain finds nothing to publish. */
void resident_but_unpublished(Fixture& f, int32_t block, uint64_t tag) {
    const int32_t one[1] = { block };
    (void)f.tier.note_complete(one, 1);
    Aligned buf(kPitch);
    if (!buf) return;
    fill(buf.p, kBbytes * kLayers, tag);
    uint64_t ev = KVNvmeStore::kNoneTag;
    const int32_t ext = f.tier.store().claim((uint64_t)block, &ev);
    if (ext < 0) return;
    f.tier.store().write_async(ext, (uint64_t)block, buf.p);
    f.tier.store().flush();
    (void)f.tier.store().done();
}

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

/* --------------------- (4b) THE POOLED DOORBELL PASS: THE SEQUENTIAL PASS'S STATE, IN ONE BATCH (15.12.) */
TEST(the_pooled_doorbell_pass_serves_what_the_sequential_pass_serves) {
    /* WHAT THIS FIXES (AgentX c32, cell s4pfx-m32ax, 15.12. 01:09): the decode selection's NEW blocks
     * mostly had no row -- 253,231 of the fetch driver's ids were deferred to the doorbell and only
     * 6,090 were rowed by it -- and the service answered 16 a pass with ONE synchronous O_DIRECT
     * pread a block on its own thread (24 KiB at one queue slot: ~30 MB/s effective, the read pool's
     * 870 MB/s idle), while the kernel's resolve spins on the entry. That serial service was the
     * step's ~200 ms of its 307 ms ITL. The pooled pass reserves the same rows in entry order, reads
     * the batch on the pool's readers, and publishes and answers in entry order. What a later pass --
     * and every counter -- sees must be the sequential pass's state, so this case runs the same
     * fixture twice, once with the sequential service and once with a four-reader pool, and compares
     * the answers, the rows, the bytes and the counters.
     *
     * The bell: a hit (block 0, already rowed), two store reads (2 and 3), an absent block (7: FINAL
     * with no extent), a non-final block (6), block 2 named twice (one read; the second entry is left
     * for the next pass, where it is the hit the sequential pass's second entry finds after its first
     * fill published the row), and an id past the plane's. */
    Fixture seq, par;
    REQUIRE_EQ(seq.open(/*rows=*/16, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                        /*reserve=*/4, "bells", /*bell_keep=*/0, /*build_floor=*/-1, /*fill_keep=*/0,
                        /*read_threads=*/0),
               RAD_OK);
    REQUIRE_EQ(par.open(/*rows=*/16, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                        /*reserve=*/4, "bellp", /*bell_keep=*/0, /*build_floor=*/-1, /*fill_keep=*/0,
                        /*read_threads=*/4),
               RAD_OK);
    CHECK_EQ(seq.tier.bell_armed(), true);
    CHECK_EQ(par.tier.bell_armed(), true);
    CHECK_EQ(seq.tier.read_pool_armed(), false);   /* the parent's path, byte for byte */
    CHECK_EQ(par.tier.read_pool_armed(), true);

    const std::vector<int32_t> done = {0, 1, 2, 3};
    const int32_t seven[1] = {7};
    for (int which = 0; which < 2; ++which) {
        Fixture& f = which ? par : seq;
        REQUIRE_EQ(f.complete(done), RAD_OK);
        int64_t got = 0;
        REQUIRE_EQ(f.tier.ensure(0, &got), RAD_OK);   /* block 0 keeps its row: the bell's hit */
        REQUIRE_EQ(got, int64_t{1});
        REQUIRE_EQ(f.tier.note_complete(seven, 1), RAD_OK);   /* FINAL, never written: absent */
    }

    const int32_t entries[7] = {0, 2, 7, 6, 3, 2, (int32_t)kBlocks + 3};
    BellView bs(seq.tier), bp(par.tier);
    for (int i = 0; i < 7; ++i) { bs.ring(i, entries[i]); bp.ring(i, entries[i]); }

    auto serve = [](Fixture& f) {
        int64_t total = 0;
        for (int i = 0; i < 64; ++i) {
            const int64_t n = f.tier.bell_service();
            total += n;
            if (n == 0) break;
        }
        return total;
    };
    const int64_t served_seq = serve(seq);
    const int64_t served_par = serve(par);
    CHECK_EQ(served_par, served_seq);
    CHECK_EQ(served_seq, int64_t{7});       /* six in the batch (the duplicate waits), then the hit */

    /* THE ANSWERS: the same entry answers the same row (or the same refusal) either way. */
    for (int i = 0; i < 7; ++i) {
        CHECK_EQ(bp.answered(i), bs.answered(i));
        CHECK_EQ(bp.answer(i), bs.answer(i));
    }
    CHECK_EQ(bs.answer(1), seq.tier.row_of(2));   /* the store read's row */
    CHECK_EQ(bs.answer(4), seq.tier.row_of(3));
    CHECK_EQ(bs.answer(2), int32_t{-1});          /* absent: refused, never served */
    CHECK_EQ(bs.answer(3), int32_t{-1});          /* not final: the kernel never rings one */
    CHECK_EQ(bs.answer(6), int32_t{-1});          /* past the plane's id space */
    CHECK_EQ(bs.answer(5), seq.tier.row_of(2));   /* the duplicate, a hit on the next pass */

    /* THE STATE: the same rows, the block's own bytes, the same counters. */
    for (int32_t b : {0, 2, 3}) {
        CHECK_EQ(par.tier.row_of(b), seq.tier.row_of(b));
        CHECK_EQ(par.mismatch(b), int64_t{0});
        CHECK_EQ(seq.mismatch(b), int64_t{0});
    }
    CHECK_EQ(par.tier.row_of(7), int32_t{-1});
    CHECK_EQ(par.tier.row_of(6), int32_t{-1});
    CHECK_EQ(par.tier.bell_fetches.load(), seq.tier.bell_fetches.load());
    CHECK_EQ(par.tier.bell_refused.load(), seq.tier.bell_refused.load());
    CHECK_EQ(par.tier.from_store.load(), seq.tier.from_store.load());
    CHECK_EQ(par.tier.absent.load(), seq.tier.absent.load());
    CHECK_EQ(par.tier.bad_blocks.load(), seq.tier.bad_blocks.load());
    CHECK_EQ(par.tier.rows_full.load(), seq.tier.rows_full.load());
    CHECK_EQ(par.tier.bell_fetches.load(), int64_t{2});

    /* THE POOL DID THE READS: two extents, in ONE batch, and the sequential tier's pool read nothing. */
    CHECK_EQ(seq.tier.read_pool_reads(), int64_t{0});
    CHECK_EQ(par.tier.read_pool_reads(), int64_t{2});
    CHECK_EQ(par.tier.bell_batches.load(), int64_t{1});
    CHECK_EQ(seq.tier.bell_batches.load(), int64_t{0});

    /* A quiet bell is still a quiet bell: both services answer nothing and touch nothing. */
    CHECK_EQ(seq.tier.bell_service(), int64_t{0});
    CHECK_EQ(par.tier.bell_service(), int64_t{0});
}

/* --------------------- (4c) THE POOLED PASS AND A FULL PLANE: THE ROWS IT CANNOT TAKE ARE REFUSED */
TEST(the_pooled_doorbell_pass_refuses_what_a_full_plane_cannot_row) {
    /* The same alarm as the sequential case (4), on the pooled arm: the reserve takes a FREE row (or
     * the margin) only, never a row a launch in flight may name, so with none free the entries are
     * answered FAILED and every resident row keeps its block and its bytes. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/2, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/1, "bellf", /*bell_keep=*/0, /*build_floor=*/-1, /*fill_keep=*/0,
                      /*read_threads=*/2),
               RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    int64_t got = 0;
    REQUIRE_EQ(f.tier.ensure(0, &got), RAD_OK);
    REQUIRE_EQ(f.tier.ensure(1, &got), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    BellView b(f.tier);
    b.ring(0, 3);
    b.ring(1, 2);
    CHECK_EQ(f.tier.bell_service(), int64_t{2});
    CHECK_EQ(b.answer(0), int32_t{-1});
    CHECK_EQ(b.answer(1), int32_t{-1});
    CHECK_EQ(f.tier.bell_refused.load(), int64_t{2});
    CHECK_EQ(f.tier.rows_full.load(), int64_t{2});
    CHECK_EQ(f.tier.row_of(3), int32_t{-1});
    CHECK_EQ(f.tier.row_of(2), int32_t{-1});
    CHECK_EQ(f.tier.row_of(0) >= 0 && f.tier.row_of(1) >= 0, true);   /* nothing was rewritten */
    CHECK_EQ(f.mismatch(0) + f.mismatch(1), int64_t{0});
    CHECK_EQ(f.tier.bell_fetches.load(), int64_t{0});
    /* The pass drained both entries without a store read (no row: no job). */
    CHECK_EQ(f.tier.read_pool_reads(), int64_t{0});
    CHECK_EQ(f.tier.bell_batches.load(), int64_t{0});
}

/* ------------------------------ (13) the doorbell's margin survives a full plane */
TEST(the_doorbell_keeps_a_margin_of_rows_a_full_plane_cannot_take) {
    /* THE STOP THIS FIXES (AgentX c32, 13.12.): the staged fill's fetch driver DEFERS a block when
     * the free pool is empty and leaves it to the doorbell; the doorbell then had no free row of its
     * own (the fill had taken them all) and answered FAILED -- the kernel's strict latch stopped the
     * step (block 33778, step 18296; rank 0's report: "plane full" 2,014,187, 0 free). The margin is
     * kept OUTSIDE the free and the parked pools -- the fill cannot re-adopt it, the build cannot
     * take it -- and one commit behind (THE GUARD): taken at a commit, usable at the next one. */
    Fixture f;
    /* The margin is capped at an eighth of the plane: 1 row of these 8 (the served plane's cap is
     * 35,328 rows, above the 4,096 default). */
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/1, "s3m", /*bell_keep=*/1), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);          /* the commit takes the margin's first tranche */
    CHECK_EQ(f.tier.free_rows(), int64_t{7});      /* 8 rows: 1 set aside, none owned yet */
    /* The next commit promotes the tranche: only now may the service use it (one commit's lag). */
    (void)f.tier.maintain_reserve();
    /* Fill the plane with the consumer path (ensure, the fill's driver): only the free pool is
     * reachable, so the plane is full while the margin is untouched. */
    for (int32_t b : {0, 1, 2, 3, 4, 5, 6}) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    int64_t fetched = 0;
    CHECK_EQ(f.tier.ensure(7, &fetched), RAD_E_NOMEM);   /* the consumers are out of rows */
    /* THE DOORBELL HAS ITS OWN: the final block 7 has an extent, and the service fetches it into a
     * margin row, answers the kernel, and the seam serves the block's own bytes. */
    BellView bell(f.tier);
    bell.ring(0, 7);
    CHECK_EQ(f.tier.bell_service(), int64_t{1});
    CHECK(bell.answered(0));
    CHECK(bell.answer(0) >= 0);
    CHECK_EQ(f.tier.bell_margin.load(), int64_t{1});
    CHECK_EQ(f.tier.bell_refused.load(), int64_t{0});
    CHECK_EQ(f.tier.row_of(7), int32_t{bell.answer(0)});
    CHECK_EQ(f.mismatch(7), int64_t{0});
}

/* --------------- (14) the RIDING staged fill: the parked reserve is its share (the window shut) */
TEST(a_riding_staged_fill_is_served_from_the_parked_reserve) {
    /* THE STOP THIS FIXES (AgentX c32, 13.12., 28 min into the 20-min window: step 20269, block
     * 57292). Lever RIDE makes a trunk MIXED pass stage ONLY its prefill sequences' ranges while its
     * decode rows resolve and attend on the ring. Such a pass IS staged (its fill runs), but its
     * window stays SHUT -- no live row may be lowered under a resolve on the card. The fill then
     * could neither take a row (stage_return_any read !stage_pass_ as "nothing to give") nor return
     * one, so the first prefilled block that had been lowered earlier failed the fill by name, and
     * the CST latch stopped the step. A staged RIDING pass now states its own mode: the PARKED
     * reserve is the fill's share (rows whose blocks are final and in the store, published nowhere --
     * never a live row, never the build's floor), and the piece's rows come back as in any staged
     * pass (stage_return: pinned rows are never taken). */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3r", /*bell_keep=*/0, /*build_floor=*/1), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : {0, 1, 2, 3, 4, 5, 6, 7}) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    /* The commit's reserve restore lows the oldest rows: parked, not free (THE GUARD's lag). */
    REQUIRE_EQ(f.tier.maintain_reserve(), int64_t{4});
    CHECK_EQ(f.tier.parked_rows(), int64_t{4});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    /* THE CONTROL: with no pass at all nothing is taken, exactly as before. */
    CHECK_EQ(f.tier.stage_return_any(2), int64_t{0});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});

    /* THE RIDING PASS: its open re-adopts nothing (the parked pool is the share), and the fill's
     * take comes from it -- never past the build's floor (1 row stays parked). */
    REQUIRE_EQ(f.tier.stage_ride_open(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{4});
    CHECK_EQ(f.tier.stage_return_any(2), int64_t{2});
    CHECK_EQ(f.tier.free_rows(), int64_t{2});
    CHECK_EQ(f.tier.parked_rows(), int64_t{2});
    CHECK_EQ(f.tier.stage_returns.load(), int64_t{2});
    CHECK_EQ(f.tier.stage_ride_takes.load(), int64_t{2});
    /* The fill's next fetch rows a block from the store into the share -- the block's own bytes. */
    REQUIRE_EQ(f.tier.ensure(10), RAD_OK);
    CHECK(f.tier.row_of(10) >= 0);
    CHECK_EQ(f.mismatch(10), int64_t{0});
    CHECK_EQ(f.tier.free_rows(), int64_t{1});
    /* Its piece's copy has landed: the row comes back inside the pass (nothing pinned). */
    const std::vector<int32_t> piece = {10};
    CHECK_EQ(f.tier.stage_return(piece.data(), (int64_t)piece.size()), int64_t{1});
    CHECK_EQ(f.tier.row_of(10), int32_t{-1});
    CHECK_EQ(f.tier.free_rows(), int64_t{2});
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(10, &fetched), RAD_OK);   /* one exact re-fetch: the extent is the source */
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.mismatch(10), int64_t{0});
    /* The share stops at the build's floor; with nothing parked above it the ride takes NOTHING --
     * its window is shut, so the ordinary scan (the coldest unpinned live rows) is closed for it
     * (audit #13: that scan's only safety was hot_step's pins, and they need RADIANCE_KV_NVME_HOT=1,
     * off by default). The pinned step rows below stay where they are. */
    CHECK_EQ(f.tier.stage_return_any(4096), int64_t{1});
    CHECK_EQ(f.tier.parked_rows(), int64_t{1});
    CHECK_EQ(f.tier.stage_return_any(4096), int64_t{0});   /* a ride never falls through to the live scan */
    CHECK_EQ(f.tier.stage_live_takes.load(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{1});            /* the build's floor is untouched */
    /* Closed, the riding share is gone: the plane's parking is S3's again. */
    f.tier.stage_ride_close();
    CHECK_EQ(f.tier.stage_return_any(4096), int64_t{0});
}

/* ------------- (15) THE FILL'S MARGIN: rows no other consumer can reach for the staged fill */
TEST(the_fill_margin_is_kept_outside_the_free_and_parked_pools) {
    /* THE SECOND RIDING STOP (AgentX c32, 13.12., cell 5: step 20034, block 64512, 4 min into the
     * window). The riding fill's parked share found only the build's floor left -- the SAME step's
     * other passes had re-adopted the parked pool first -- so the fill took nothing and failed by
     * name. The tier now keeps RADIANCE_KV_NVME_FILL_KEEP rows for the staged fill's take alone,
     * outside the free and the parked pools and one commit behind (THE GUARD), so no re-adoption,
     * build take or lowering can eat them. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3fm", /*bell_keep=*/0, /*build_floor=*/1, /*fill_keep=*/1), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    /* The per-commit entry takes the margin's first tranche from the FREE pool (no store write). */
    CHECK_EQ(f.tier.fill_kept.load(), int64_t{1});
    for (int32_t b : {0, 1, 2, 3, 4, 5, 6}) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    /* The commit's reserve restore parks rows; the tranche taken at the previous commit becomes
     * usable now (one commit's lag, THE GUARD) and is not part of the parked pool. */
    REQUIRE_EQ(f.tier.maintain_reserve(), int64_t{3});
    CHECK_EQ(f.tier.parked_rows(), int64_t{3});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    REQUIRE_EQ(f.tier.stage_ride_open(), int64_t{0});
    CHECK_EQ(f.tier.stage_return_any(1), int64_t{1});      /* from the fill's margin */
    CHECK_EQ(f.tier.fill_margin.load(), int64_t{1});
    CHECK_EQ(f.tier.free_rows(), int64_t{1});
    CHECK_EQ(f.tier.parked_rows(), int64_t{3});            /* the margin is NOT the parked pool */
    /* And the build still finds its floor: the share takes the parked pool above it, not past it. */
    CHECK_EQ(f.tier.stage_return_any(4096), int64_t{2});
    CHECK_EQ(f.tier.parked_rows(), int64_t{1});
    f.tier.stage_ride_close();
}

/* ------- (16) the margin's tranche is usable at the pass's FIRST fill, before any per-commit entry */
TEST(the_fill_margin_promotes_at_the_first_fill_of_the_next_step) {
    /* CELL 6'S STOP (AgentX c32, 13.12., step 20154, block 23497; report: "4096 kept for the fill,
     * 0 from the fill's margin"). The margin's rows are taken at a commit and promoted at the NEXT
     * per-commit entry -- but a riding pass's fill runs BEFORE that entry in its step, so the whole
     * tranche sat in fill_next_ and the fill took nothing. The promotion is now lazy: at the first
     * fill of the pass, one commit after the take (THE GUARD's lag holds). */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3fp", /*bell_keep=*/0, /*build_floor=*/1, /*fill_keep=*/1), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    REQUIRE_EQ(f.tier.fill_kept.load(), int64_t{1});     /* taken at the commit, into fill_next_ */
    for (int32_t b : {0, 1, 2, 3, 4, 5, 6}) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    /* NO per-commit entry has run since the take: the fill must still be served. */
    REQUIRE_EQ(f.tier.stage_ride_open(), int64_t{0});
    CHECK_EQ(f.tier.stage_return_any(1), int64_t{1});
    CHECK_EQ(f.tier.fill_margin.load(), int64_t{1});
    CHECK_EQ(f.tier.free_rows(), int64_t{1});
    f.tier.stage_ride_close();
}

/* -------- (17) the doorbell's margin promotes at the service, not only at a per-commit entry */
TEST(the_doorbell_margin_promotes_at_the_service_when_no_commit_ran) {
    /* CELL 7'S STOP (AgentX c32, 13.12., step 20307, block 508226): 15.8 min into the profiling
     * window the strict resolve refused a block -- the report showed "4080 kept for the doorbell" and
     * 1,108 refusals. The whole tranche sat in bell_next_: the promotion ran only in
     * maintain_reserve_locked, and the service thread runs between commits. The service now promotes
     * the tranche itself (one commit after it was taken: THE GUARD's lag, unchanged). */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/1, "s3bp", /*bell_keep=*/1), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);      /* the commit takes the first tranche: bell_next_ */
    CHECK_EQ(f.tier.bell_kept.load(), int64_t{1});
    for (int32_t b : {0, 1, 2, 3, 4, 5, 6}) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    /* NO per-commit entry since the take: the service must still serve block 7 from the margin. */
    BellView bell(f.tier);
    bell.ring(0, 7);
    CHECK_EQ(f.tier.bell_service(), int64_t{1});
    CHECK(bell.answered(0));
    CHECK(bell.answer(0) >= 0);
    CHECK_EQ(f.tier.bell_margin.load(), int64_t{1});
    CHECK_EQ(f.tier.bell_refused.load(), int64_t{0});
    CHECK_EQ(f.tier.row_of(7), int32_t{bell.answer(0)});
    CHECK_EQ(f.mismatch(7), int64_t{0});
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
     * With the window open the parked rows are re-adopted (no byte moved, no store read), and the
     * PASS-TIME RESERVE (14.12.) keeps the fill's floor: it lowers the coldest unpinned row, with the
     * store write first, and frees it NOW -- before it, `maintain_reserve` returned 0 here and the
     * free pool was 0 for the whole pass (the 14.12. AX warm-up). The floor is min(4,096, rows / 8):
     * one row at this size, so the pass's own rows still are the ones that survive it. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3k"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});

    /* THE WINDOW: the floor is freed NOW (block 0 is the coldest), and the release is exact -- the
     * block comes back from the store, CRC checked, and serves its own bytes. */
    CHECK_EQ(f.tier.stage_open(), int64_t{0});
    CHECK(f.tier.stage_pass());
    const int64_t ev0 = f.tier.cache_evictions.load();
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{1});   /* the fill's floor: min(4,096, 8 / 8) */
    CHECK_EQ(f.tier.free_rows(), int64_t{1});
    CHECK_EQ(f.tier.cache_evictions.load(), ev0 + 1);
    CHECK_EQ(f.tier.stage_freed.load(), int64_t{1});
    CHECK_EQ(f.tier.row_of(0), int32_t{-1});
    for (int32_t b = 1; b < 8; ++b) CHECK(f.tier.row_of(b) >= 0);
    const int64_t from_store0 = f.tier.from_store.load();
    REQUIRE_EQ(f.tier.ensure(0), RAD_OK);
    CHECK_EQ(f.tier.from_store.load(), from_store0 + 1);
    CHECK_EQ(f.mismatch(0), int64_t{0});

    /* A PINNED ROW IS NEVER THE FLOOR'S: the step's own written blocks stay where they are. */
    REQUIRE_EQ(f.tier.pin(0), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{1});   /* block 1: 0 is pinned, 1 is the next coldest */
    CHECK(f.tier.row_of(0) >= 0);
    CHECK_EQ(f.tier.row_of(1), int32_t{-1});

    /* A WINDOW OPENED ON PARKED ROWS RE-ADOPTS THEM: the reserve's four, bytes unmoved, no read; the
     * pass-time floor then frees one row beside them, never one of the four it just adopted (they are
     * the WARMEST -- stage_open stamps them -- so the coldest live row is the first victim). */
    Fixture p;
    setenv("RADIANCE_KV_NVME_BUILD_FLOOR", "0", 1);   /* the whole-pool adopt is this case's statement */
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
    CHECK_EQ(p.tier.maintain_reserve(), int64_t{1});   /* the floor: one row of the remaining four */
    CHECK_EQ(p.tier.free_rows(), int64_t{1});
    for (int32_t b = 0; b < 4; ++b) CHECK(p.tier.row_of(b) >= 0);   /* the adopted four stay */

    /* THE END OF THE WINDOW: the commit's reserve is kept as before -- the shortfall to reserve 4 is
     * 3 rows, lowered and PARKED (the free pool's one is part of it). */
    p.tier.stage_close();
    CHECK(!p.tier.stage_pass());
    const int64_t ev_before = p.tier.cache_evictions.load();
    CHECK_EQ(p.tier.maintain_reserve(), int64_t{3});
    CHECK_EQ(p.tier.cache_evictions.load(), ev_before + 3);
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

/* ------------- (10) the build's rows: the parked pool is the write rows' spare (the AgentX wall) */
TEST(the_build_takes_the_parked_rows_and_the_no_row_wall_is_gone) {
    /* The AgentX c32 wall at the miniature (13.12.): a staged fill takes the whole free pool, the
     * commit parks the reserve, and the NEXT build -- which runs before the next release_parked --
     * needs its write rows NOW (S6: the device store writes each block's row in the pass). The parked
     * pool is the build's spare: reserve_rows() takes from it, the entry LEAVES the parked list (so
     * the commit cannot free the row twice and a staged fill cannot re-adopt it), and the block whose
     * row was taken is one CRC-checked re-fetch when a later fill needs it. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3n"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    /* THE COMMIT'S RESERVE: the four oldest rows (0..3) are parked, not free (THE GUARD). */
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{4});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{4});
    for (int32_t b : {0, 1, 2, 3}) CHECK_EQ(f.tier.row_of(b), int32_t{-1});
    for (int32_t b : {4, 5, 6, 7}) CHECK(f.tier.row_of(b) >= 0);

    /* THE BUILD (the step's own written blocks): no free row anywhere, and it still succeeds -- from
     * the parked pool, which loses the entries it gave. */
    const int32_t write1[4] = {8, 9, 10, 11};
    int64_t got = -1;
    REQUIRE_EQ(f.tier.reserve_rows(write1, 4, &got), RAD_OK);
    CHECK_EQ(got, int64_t{4});
    CHECK_EQ(f.tier.build_from_parked.load(), int64_t{4});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    std::vector<int32_t> rows;
    for (int32_t b : {8, 9, 10, 11}) {
        const int32_t r = f.tier.row_of(b);
        CHECK(r >= 0);
        rows.push_back(r);
        CHECK_EQ(f.tier.kind_of(b), (uint8_t)KVRowKind::Reserved);   /* the device store's rows */
    }
    std::sort(rows.begin(), rows.end());
    CHECK(std::unique(rows.begin(), rows.end()) == rows.end());     /* no aliasing: distinct rows */
    int64_t live = 0;
    for (int32_t b = 0; b < kBlocks; ++b) live += f.tier.row_of(b) >= 0 ? 1 : 0;
    CHECK_EQ(live, int64_t{8});                                     /* 0..3 lost their rows; 4..7 and the build's 8..11 hold theirs */
    CHECK_EQ(f.tier.free_rows() + f.tier.parked_rows() + live, int64_t{8});

    /* THE COMMIT: the step's blocks complete (final, unpinned) and the reserve is kept over the rows
     * that are left -- the taken rows are NOT in the parked list, so nothing is freed twice. */
    const std::vector<int32_t> write1_done = {8, 9, 10, 11};
    REQUIRE_EQ(f.complete(write1_done), RAD_OK);
    for (int32_t b : {8, 9, 10, 11}) CHECK(f.tier.is_final(b));
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{4});                     /* 4..7, the new LRU */
    live = 0;
    for (int32_t b = 0; b < kBlocks; ++b) live += f.tier.row_of(b) >= 0 ? 1 : 0;
    CHECK_EQ(live, int64_t{4});
    CHECK_EQ(f.tier.free_rows() + f.tier.parked_rows() + live, int64_t{8});

    /* THE NEXT BUILD draws from the parked pool again (the cycle repeats every step). */
    const int32_t write2[2] = {12, 13};
    REQUIRE_EQ(f.tier.reserve_rows(write2, 2, &got), RAD_OK);
    CHECK_EQ(got, int64_t{2});
    CHECK_EQ(f.tier.build_from_parked.load(), int64_t{6});
    CHECK_EQ(f.tier.parked_rows(), int64_t{2});
    CHECK(f.tier.row_of(12) >= 0 && f.tier.row_of(13) >= 0);
    live = 0;
    for (int32_t b = 0; b < kBlocks; ++b) live += f.tier.row_of(b) >= 0 ? 1 : 0;
    CHECK_EQ(f.tier.free_rows() + f.tier.parked_rows() + live, int64_t{8});

    /* THE PRICE, AND IT IS A CACHE EVENT: a block whose parked row the build took is re-fetched from
     * its extent (written at its completion) -- the same bytes, CRC- and incarnation-checked. */
    int32_t rowless = -1;
    for (int32_t b : {4, 5, 6, 7}) if (f.tier.row_of(b) < 0) { rowless = b; break; }
    CHECK(rowless >= 0);
    const int64_t from_store = f.tier.from_store.load();
    REQUIRE_EQ(f.tier.evict(8), RAD_OK);          /* one free row (the re-fetch's) */
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(rowless, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.from_store.load(), from_store + 1);
    CHECK_EQ(f.mismatch(rowless), int64_t{0});

    /* THE ALARM IS NOW THE ONLY FAILURE: with free + parked + the live take short of the write set
     * the build fails by name (never a retry). Two rows, one parked: a two-block write takes the
     * parked one, and under WAC the second is the live row (14.12.: the commit has waited for the
     * step's own end, so the live take is the same proof as a staged window); a THIRD block then has
     * nothing -- the build's own rows are pinned -- and that is the alarm. */
    Fixture g;
    REQUIRE_EQ(g.open(/*rows=*/2, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/1, "s3o"), RAD_OK);
    const std::vector<int32_t> two = {0, 1};
    REQUIRE_EQ(g.complete(two), RAD_OK);
    for (int32_t b : two) REQUIRE_EQ(g.tier.ensure(b), RAD_OK);
    CHECK_EQ(g.tier.maintain_reserve(), int64_t{1});
    CHECK_EQ(g.tier.free_rows(), int64_t{0});
    CHECK_EQ(g.tier.parked_rows(), int64_t{1});
    const int32_t write3[2] = {2, 3};
    int64_t got3 = -1;
    REQUIRE_EQ(g.tier.reserve_rows(write3, 2, &got3), RAD_OK);
    CHECK_EQ(got3, int64_t{2});
    CHECK_EQ(g.tier.build_from_parked.load(), int64_t{1});
    CHECK_EQ(g.tier.build_from_live.load(), int64_t{1});
    CHECK(g.tier.row_of(2) >= 0);
    CHECK(g.tier.row_of(3) >= 0);
    /* Every row is the build's own now (pinned until its commit): the named failure. */
    const int32_t write4[1] = {4};
    CHECK_EQ(g.tier.reserve_rows(write4, 1, nullptr), RAD_E_NOMEM);
}

/* ------------------ (11) the build lowers a staged pass's live rows when the parked pool is gone */
TEST(the_build_lowers_a_staged_passes_live_rows_when_parked_is_gone) {
    /* The 13.12. stop's exact state: the staged fill's stage_open re-adopted the whole parked pool
     * into the live plane, so the build that follows it finds free 0 and parked 0. It takes the
     * coldest live row and lowers it in place (write-on-eviction first, the map cleared, the row
     * re-published for its own device store) -- only while a staged, non-riding pass's window is open
     * (or the pass that just closed was staged: 'last_staged_', the build of the step ahead).
     *
     * THE BUILD'S FLOOR is turned off here (0): the shipped default keeps 2,048 parked rows for the
     * step ahead's build, so this state is constructed deliberately to prove the LIVE take itself. */
    setenv("RADIANCE_KV_NVME_BUILD_FLOOR", "0", 1);
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3p"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    REQUIRE_EQ(f.tier.maintain_reserve(), int64_t{4});       /* parked: 0..3, free 0 */
    CHECK_EQ(f.tier.parked_rows(), int64_t{4});
    /* THE FILL'S stage_open re-adopts them: the build's parked pool is gone and the plane is full. */
    CHECK_EQ(f.tier.stage_open(), int64_t{4});
    CHECK(f.tier.stage_pass());
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});

    const int32_t write1[4] = {8, 9, 10, 11};
    int64_t got = -1;
    REQUIRE_EQ(f.tier.reserve_rows(write1, 4, &got), RAD_OK);
    CHECK_EQ(got, int64_t{4});
    CHECK_EQ(f.tier.build_from_live.load(), int64_t{4});
    CHECK_EQ(f.tier.build_from_parked.load(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});              /* nothing was parked by the take */
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    /* The coldest live rows went first: 4..7 after the adoption stamped 0..3 newer. */
    for (int32_t b : {4, 5, 6, 7}) CHECK_EQ(f.tier.row_of(b), int32_t{-1});
    for (int32_t b : {0, 1, 2, 3}) CHECK(f.tier.row_of(b) >= 0);
    std::vector<int32_t> rows;
    for (int32_t b : {0, 1, 2, 3, 8, 9, 10, 11}) {
        const int32_t r = f.tier.row_of(b);
        CHECK(r >= 0);
        rows.push_back(r);
    }
    std::sort(rows.begin(), rows.end());
    CHECK(std::unique(rows.begin(), rows.end()) == rows.end());   /* no aliasing */
    int64_t live = 0;
    for (int32_t b = 0; b < kBlocks; ++b) live += f.tier.row_of(b) >= 0 ? 1 : 0;
    CHECK_EQ(live, int64_t{8});
    CHECK_EQ(f.tier.free_rows() + f.tier.parked_rows() + live, int64_t{8});
    /* The lowered blocks' bytes survive in their extents (written at completion): exact re-fetch. */
    const int64_t from_store = f.tier.from_store.load();
    REQUIRE_EQ(f.tier.evict(0), RAD_OK);                     /* an unpinned row: one free row for the re-fetch */
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(4, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.from_store.load(), from_store + 1);
    CHECK_EQ(f.mismatch(4), int64_t{0});

    /* THE CONTROL: the same full plane with the window SHUT (a resolving pass last). Under WAC the
     * commit has already waited for the step's own end on every rank (engine.cpp's
     * complete_order_wait), so no launch of it can name a row and the live take is the SAME proof --
     * the 14.12. AX warm-up's second wall (18 blocks, free 0 / parked 0, 4 s a step) is answered
     * here. Without WAC that proof does not exist and the build fails by name, as before. */
    Fixture g;
    REQUIRE_EQ(g.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3q"), RAD_OK);
    REQUIRE_EQ(g.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(g.tier.ensure(b), RAD_OK);
    REQUIRE_EQ(g.tier.maintain_reserve(), int64_t{4});
    CHECK_EQ(g.tier.stage_open(), int64_t{4});               /* the parked pool is re-adopted */
    g.tier.stage_close();                                    /* a resolving pass closes the window */
    CHECK(!g.tier.stage_pass());
    CHECK_EQ(g.tier.free_rows(), int64_t{0});
    CHECK_EQ(g.tier.parked_rows(), int64_t{0});
    const int32_t write2[2] = {12, 13};
    int64_t got2 = -1;
    REQUIRE_EQ(g.tier.reserve_rows(write2, 2, &got2), RAD_OK);   /* WAC: the step end is the proof */
    CHECK_EQ(got2, int64_t{2});
    CHECK_EQ(g.tier.build_from_live.load(), int64_t{2});
    /* The two lowered blocks are the coldest live ones (4, 5: 0..3 were stamped by the adoption). */
    CHECK_EQ(g.tier.row_of(4), int32_t{-1});
    CHECK_EQ(g.tier.row_of(5), int32_t{-1});
    CHECK(g.tier.row_of(12) >= 0);
    CHECK(g.tier.row_of(13) >= 0);
}

/* ------------- (12) S3-P: the fill's make-room take is a BATCH, one scan of the plane (13.12.) */

TEST(the_staged_fill_leaves_the_builds_floor_parked_and_the_build_takes_it) {
    /* 13.12., the gate cell's AgentX wall: the build of the step AHEAD runs while the fill holds the
     * plane (free 0 / parked 0 after stage_open), and its live take can be refused -- one step
     * refused, then the next (120,885 "block(s) this step writes have no row" lines). stage_open
     * therefore leaves min(RADIANCE_KV_NVME_BUILD_FLOOR, parked) rows PARKED, untouched; the build
     * takes its write set from them. */
    setenv("RADIANCE_KV_NVME_BUILD_FLOOR", "2", 1);
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3floor"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    REQUIRE_EQ(f.tier.maintain_reserve(), int64_t{4});        /* parked 0..3, free 0 */
    CHECK_EQ(f.tier.stage_open(), int64_t{2});                /* the floor: two stay parked */
    CHECK_EQ(f.tier.parked_rows(), int64_t{2});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK(f.tier.stage_pass());
    const int32_t write1[2] = {8, 9};
    int64_t got = -1;
    REQUIRE_EQ(f.tier.reserve_rows(write1, 2, &got), RAD_OK);
    CHECK_EQ(got, int64_t{2});
    CHECK_EQ(f.tier.build_from_parked.load(), int64_t{2});    /* the floor, not a live row */
    CHECK_EQ(f.tier.build_from_live.load(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});               /* the take removes the entries */
    for (int32_t b : {8, 9}) CHECK(f.tier.row_of(b) >= 0);
    /* The floor is a knob: 0 restores the old whole-pool adopt byte for byte. */
    setenv("RADIANCE_KV_NVME_BUILD_FLOOR", "0", 1);
    Fixture g;
    REQUIRE_EQ(g.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3floor0"), RAD_OK);
    REQUIRE_EQ(g.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(g.tier.ensure(b), RAD_OK);
    REQUIRE_EQ(g.tier.maintain_reserve(), int64_t{4});
    CHECK_EQ(g.tier.stage_open(), int64_t{4});                /* the old behaviour */
    CHECK_EQ(g.tier.parked_rows(), int64_t{0});
}

/* ------------- (24) S4-DEFER3: the deferred free's window -- the take-back keys on the PIN -------
 * A ROWLESS free defers the WHOLE incarnation end (final_ and ext_inc_, which the recorded step's
 * store resolve reads), so nothing of the old one may be published while it is pending: the staged
 * fill leaves the id's parked row PARKED, every host fill (ensure, the pooled plan, the hot step)
 * refuses its published row, and the apply takes back any UNPINNED row -- only the next life's
 * PINNED build claim survives. Every apply case drives complete_blocks(nullptr, 0) TWICE: an entry
 * recorded between two commits is swapped into defer_apply_ by the first and applied by the second. */
TEST(a_rowless_free_is_kept_parked_by_the_staged_fill_and_applies_at_the_next_commit) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3d3a", /*bell_keep=*/0, /*build_floor=*/0), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    REQUIRE_EQ(f.tier.maintain_reserve(), int64_t{4});   /* parked 0..3, free 0 */
    REQUIRE_EQ(f.tier.forget_block(0), RAD_OK);          /* its row went with the reserve: ROWLESS */
    CHECK(f.tier.defer_pending(0));
    CHECK_EQ(f.tier.deferred_frees(), int64_t{1});
    CHECK(f.tier.is_final(0));                           /* the resolve's mark: kept for the window */
    CHECK(f.tier.store().extent_of(0) >= 0);

    /* THE STAGED FILL re-publishes three of the four parked rows and leaves the pending one alone:
     * its bytes are the dead incarnation's. A freed row here could be re-filled inside the pass. */
    CHECK_EQ(f.tier.stage_open(), int64_t{3});
    CHECK_EQ(f.tier.stage_readopts.load(), int64_t{3});
    CHECK_EQ(f.tier.frees_adopt_refused(), int64_t{1});
    CHECK_EQ(f.tier.row_of(0), int32_t{-1});
    CHECK_EQ(f.tier.parked_rows(), int64_t{1});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});

    /* THE FIRST COMMIT only moves the entry into defer_apply_ (the one-commit window). */
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    CHECK_EQ(f.tier.deferred_frees(), int64_t{1});
    CHECK(f.tier.defer_pending(0));
    CHECK_EQ(f.tier.forgotten.load(), int64_t{0});
    CHECK_EQ(f.tier.row_of(0), int32_t{-1});

    /* THE SECOND lands the whole end: the mark, the extent, the incarnation. */
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    CHECK_EQ(f.tier.deferred_frees(), int64_t{0});
    CHECK(!f.tier.defer_pending(0));
    CHECK_EQ(f.tier.forgotten.load(), int64_t{1});
    CHECK(!f.tier.is_final(0));
    CHECK_EQ(f.tier.store().extent_of(0), int32_t{-1});
    CHECK_EQ(f.tier.row_of(0), int32_t{-1});
    CHECK_EQ(f.tier.block_verdict(0), 2);
    CHECK_EQ(f.tier.stale_rows_taken(), int64_t{0});

    /* Nothing of the old incarnation is published or served: the prefix walk, the seam, a fetch. */
    const int32_t zero[1] = {0};
    CHECK_EQ(f.tier.prefix_backed_run(zero, 1), int64_t{0});
    int32_t row = -7;
    CHECK(f.tier.source(0, 0, &row) == nullptr);
    CHECK_EQ(row, int32_t{-1});
    int64_t fetched = -1;
    const int64_t nf0 = f.tier.not_final.load();
    const int64_t hits0 = f.tier.row_hits.load();
    REQUIRE_EQ(f.tier.ensure(0, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(f.tier.not_final.load(), nf0 + 1);
    CHECK_EQ(f.tier.row_hits.load(), hits0);

    /* The adopted neighbours are untouched. Deterministic: the fill stamps the rows it adopts the
     * WARMEST, so the first commit's reserve lowers blocks 4, 5 and 6 (the coldest), and the commit
     * never runs the pass-time floor (stage_pass_ is cleared at its entry). */
    for (int32_t b = 1; b <= 3; ++b) {
        CHECK(f.tier.is_final(b));
        CHECK(f.tier.row_of(b) >= 0);
    }
    CHECK_EQ(f.tier.deferred_frees(), int64_t{0});
    for (int32_t b = 0; b < (int32_t)kBlocks; ++b) CHECK(!f.tier.defer_pending(b));
}

TEST(the_doorbells_row_for_a_pending_free_is_refused_by_ensure_and_taken_back_at_the_apply) {
    /* The doorbell is the ONE intended reader of a pending id's old extent, and the row its fill
     * publishes is neither a HOST hit (ensure refuses it before the hit arm) nor a live claim (the
     * apply takes it back untaken). */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3d3b", /*bell_keep=*/0, /*build_floor=*/0), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    REQUIRE_EQ(f.tier.maintain_reserve(), int64_t{4});
    REQUIRE_EQ(f.tier.forget_block(0), RAD_OK);
    REQUIRE_EQ(f.tier.evict(4), RAD_OK);                 /* one free row for the doorbell */
    CHECK_EQ(f.tier.free_rows(), int64_t{1});
    BellView bell(f.tier);
    bell.ring(0, 0);
    CHECK_EQ(f.tier.bell_service(), int64_t{1});
    CHECK(bell.answered(0));
    CHECK(f.tier.row_of(0) >= 0);
    CHECK_EQ(bell.answer(0), f.tier.row_of(0));
    CHECK_EQ(f.tier.kind_of(0), (uint8_t)KVRowKind::Selected);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});
    CHECK(f.tier.store().extent_of(0) >= 0);

    /* THE HOST FETCH: the published row is refused BEFORE the hit arm, and nothing is served. */
    int64_t fetched = -1;
    const int64_t hits0 = f.tier.row_hits.load();
    const int64_t nf0 = f.tier.not_final.load();
    const int32_t row0 = f.tier.row_of(0);
    REQUIRE_EQ(f.tier.ensure(0, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(f.tier.row_hits.load(), hits0);
    CHECK_EQ(f.tier.not_final.load(), nf0 + 1);
    CHECK_EQ(f.tier.row_of(0), row0);

    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    CHECK_EQ(f.tier.deferred_frees(), int64_t{1});
    CHECK_EQ(f.tier.forgotten.load(), int64_t{0});
    CHECK(f.tier.row_of(0) >= 0);

    /* THE APPLY takes the doorbell's row back: it is unpinned, so it is not the next life's. */
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    CHECK_EQ(f.tier.forgotten.load(), int64_t{1});
    CHECK_EQ(f.tier.stale_rows_taken(), int64_t{1});
    CHECK(!f.tier.defer_pending(0));
    CHECK_EQ(f.tier.deferred_frees(), int64_t{0});
    CHECK_EQ(f.tier.row_of(0), int32_t{-1});
    CHECK_EQ(f.tier.store().extent_of(0), int32_t{-1});
    CHECK_EQ(f.tier.block_verdict(0), 2);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});
    const int32_t zero[1] = {0};
    CHECK_EQ(f.tier.prefix_backed_run(zero, 1), int64_t{0});
}

TEST(a_hot_step_neither_pins_nor_fills_a_pending_ids_row) {
    /* The counterexample the pin rule must survive: a hot HIT pins the doorbell's row (and a hot
     * fill would publish one), so it would then be kept by the take-back as a "claim" and served.
     * The gate sits ahead of both arms. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3d3c", /*bell_keep=*/0, /*build_floor=*/0), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    /* The policy is armed BEFORE the reserve is parked: hot_cfg() resets the policy's own park
     * lists, and this case's precondition is the commit's four parked rows. */
    KVNvmeTier::HotCfg hc;
    hc.on = true;
    hc.prefetch = false;
    REQUIRE_EQ(f.tier.hot_cfg(hc), RAD_OK);
    REQUIRE_EQ(f.tier.maintain_reserve(), int64_t{4});
    REQUIRE_EQ(f.tier.forget_block(0), RAD_OK);
    REQUIRE_EQ(f.tier.evict(4), RAD_OK);
    BellView bell(f.tier);
    bell.ring(0, 0);
    REQUIRE_EQ(f.tier.bell_service(), int64_t{1});
    REQUIRE(f.tier.row_of(0) >= 0);

    KVNvmeTier::HotSet s;
    const int32_t zero1[1] = {0};
    s.sel = zero1;
    s.n_sel = 1;
    int64_t fetched = -1, missing = -1;
    const int32_t row0 = f.tier.row_of(0);
    const int64_t hm0 = f.tier.hot_missing.load();
    REQUIRE_EQ(f.tier.hot_step(s, &fetched, &missing), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(missing, int64_t{1});
    CHECK_EQ(f.tier.hot_missing.load(), hm0 + 1);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});
    CHECK_EQ(f.tier.row_of(0), row0);
    CHECK_EQ(f.tier.kind_of(0), (uint8_t)KVRowKind::Selected);

    /* The host fetch is refused exactly as in the sequential case. */
    int64_t fetched2 = -1;
    REQUIRE_EQ(f.tier.ensure(0, &fetched2), RAD_OK);
    CHECK_EQ(fetched2, int64_t{0});

    /* THE REGRESSION GUARD: without the hot gate the bell's row is hot-pinned, kept by the take-back
     * and served. */
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    CHECK_EQ(f.tier.forgotten.load(), int64_t{1});
    CHECK_EQ(f.tier.stale_rows_taken(), int64_t{1});
    CHECK_EQ(f.tier.row_of(0), int32_t{-1});
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});
}

TEST(the_pooled_fetch_refuses_a_pending_row_exactly_as_the_sequential_one) {
    /* The pooled plan's HIT arm is the one reader a published row would reach: the pending skip is
     * planned AHEAD of it, so the pool-off and pool-on tiers leave the same counters and the same
     * rows (the fetch driver's parity rule). */
    struct Arm {
        int64_t fetched = -1, missing = -1, nf = -1, hits = -1;
        int64_t forgotten = -1, stale = -1, deferred = -1;
        int32_t row0 = -2;
        bool    pool = false;
    };
    auto drive = [](Fixture& g, int read_threads, const char* tag) {
        Arm a;
        CHECK_EQ(g.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                        /*reserve=*/4, tag, /*bell_keep=*/0, /*build_floor=*/0,
                        /*fill_keep=*/0, /*read_threads=*/read_threads), RAD_OK);
        const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
        CHECK_EQ(g.complete(done), RAD_OK);
        for (int32_t b : done) CHECK_EQ(g.tier.ensure(b), RAD_OK);
        CHECK_EQ(g.tier.maintain_reserve(), int64_t{4});
        CHECK_EQ(g.tier.forget_block(0), RAD_OK);
        CHECK_EQ(g.tier.evict(4), RAD_OK);
        BellView bell(g.tier);
        bell.ring(0, 0);
        CHECK_EQ(g.tier.bell_service(), int64_t{1});
        CHECK(bell.answered(0));
        a.row0 = g.tier.row_of(0);
        a.pool = g.tier.read_pool_armed();
        const int64_t nf0 = g.tier.not_final.load();
        const int64_t hits0 = g.tier.row_hits.load();
        const int32_t ids[2] = {0, 5};
        CHECK_EQ(g.tier.ensure_ids(ids, 2, &a.fetched, &a.missing), RAD_OK);
        a.nf   = g.tier.not_final.load() - nf0;
        a.hits = g.tier.row_hits.load() - hits0;
        CHECK_EQ(g.tier.row_of(0), a.row0);
        CHECK_EQ(g.tier.complete_blocks(nullptr, 0), RAD_OK);
        CHECK_EQ(g.tier.complete_blocks(nullptr, 0), RAD_OK);
        a.forgotten = g.tier.forgotten.load();
        a.stale     = g.tier.stale_rows_taken();
        a.deferred  = g.tier.deferred_frees();
        return a;
    };
    Fixture off, on;
    const Arm pool_off = drive(off, 0, "s3d3p0");
    const Arm pool_on  = drive(on, 2, "s3d3p2");
    for (const Arm* p : {&pool_off, &pool_on}) {
        CHECK_EQ(p->fetched, int64_t{0});
        CHECK_EQ(p->missing, int64_t{0});
        CHECK_EQ(p->nf, int64_t{1});            /* id 0 refused; id 5 is the hit */
        CHECK_EQ(p->hits, int64_t{1});
        CHECK_EQ(p->forgotten, int64_t{1});
        CHECK_EQ(p->stale, int64_t{1});
        CHECK_EQ(p->deferred, int64_t{0});
    }
    CHECK_EQ(pool_off.pool, false);           /* the two arms really are the two paths */
    CHECK_EQ(pool_on.pool, true);
    CHECK_EQ(pool_off.nf, pool_on.nf);
    CHECK_EQ(pool_off.hits, pool_on.hits);
    CHECK_EQ(pool_off.row0, pool_on.row0);
    CHECK_EQ(pool_off.stale, pool_on.stale);
}

TEST(a_next_lifes_build_row_survives_the_apply_and_the_clear_lands) {
    /* The take-back's other half: a row the build re-reserved (reserve_rows' new claim, PINNED) IS
     * the next life's, so the apply clears the old end without touching it -- while the old
     * incarnation's extent still goes back. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3d3d", /*bell_keep=*/0, /*build_floor=*/0), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    REQUIRE_EQ(f.tier.maintain_reserve(), int64_t{4});
    REQUIRE_EQ(f.tier.forget_block(0), RAD_OK);
    const int32_t id0[1] = {0};
    int64_t got = -1;
    const int64_t from_parked0 = f.tier.build_from_parked.load();
    REQUIRE_EQ(f.tier.reserve_rows(id0, 1, &got), RAD_OK);
    CHECK_EQ(got, int64_t{1});
    CHECK(f.tier.row_of(0) >= 0);
    CHECK_EQ(f.tier.kind_of(0), (uint8_t)KVRowKind::Reserved);
    CHECK_EQ(f.tier.build_from_parked.load(), from_parked0 + 1);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{1});

    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    CHECK_EQ(f.tier.forgotten.load(), int64_t{1});
    CHECK(!f.tier.defer_pending(0));
    CHECK_EQ(f.tier.deferred_frees(), int64_t{0});
    CHECK(!f.tier.is_final(0));
    CHECK_EQ(f.tier.stale_rows_taken(), int64_t{0});      /* the row is a claim: KEPT */
    CHECK(f.tier.row_of(0) >= 0);
    CHECK_EQ(f.tier.kind_of(0), (uint8_t)KVRowKind::Reserved);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{1});
    CHECK_EQ(f.tier.store().extent_of(0), int32_t{-1});   /* the free's own extent: given back */

    /* THE DEVICE STORE stands in: the test writes the row's three layers with a NEW tag and the
     * completion publishes exactly those bytes (the row is the gather's first source). */
    const int32_t r = f.tier.row_of(0);
    std::vector<uint8_t> tag_bytes((size_t)(kLayers * kBbytes));
    for (int64_t l = 0; l < kLayers; ++l) {
        fill(tag_bytes.data() + l * kBbytes, kBbytes, 7001 + (uint64_t)l);
        std::memcpy(f.tier.plane_layer(l) + (int64_t)r * kBbytes,
                    tag_bytes.data() + l * kBbytes, (size_t)kBbytes);
    }
    const uint64_t inc0 = f.tier.store().incarnation_of(0);
    const int64_t done0 = f.tier.completed.load();
    int64_t queued = -1, failed = -1;
    REQUIRE_EQ(f.tier.complete_blocks(id0, 1, &queued, &failed), RAD_OK);
    CHECK_EQ(queued, int64_t{1});
    CHECK_EQ(failed, int64_t{0});
    CHECK_EQ(f.tier.completed.load(), done0 + 1);
    CHECK(f.tier.is_final(0));
    CHECK_EQ(f.tier.kind_of(0), (uint8_t)KVRowKind::Selected);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});
    CHECK(f.tier.store().incarnation_of(0) != inc0);
    CHECK(f.tier.store().resident(0));
    Aligned back(kPitch);
    REQUIRE(bool(back));
    int64_t bytes = kPitch;
    const int32_t ext = f.tier.store().extent_of(0);
    REQUIRE(ext >= 0);
    REQUIRE_EQ(f.tier.store().read(ext, 0, back.p, &bytes), RAD_OK);
    CHECK_EQ(bytes, kBbytes * kLayers);
    CHECK_EQ(std::memcmp(back.p, tag_bytes.data(), (size_t)(kLayers * kBbytes)), 0);
}

TEST(a_republishing_completion_lands_the_pending_free_and_takes_the_bell_row_back) {
    /* S4-DEFER4 (17.12., the republished-now adjudication). A commit whose OWN block list names a
     * pending id is that id's next life: the free's whole end lands there -- `forgotten` moves, the
     * old marks and extent end, and the doorbell's row of the OLD extent is taken back -- before
     * this commit's gather, and the completion then publishes THIS step's bytes.
     *
     * The counterexample the rule must not fall back to (a completion-side CANCEL of the free: clear
     * the mark and drop the entry): the bell's row would stay published, the write half gathers ROW
     * FIRST, and the store would be fed the old extent's bytes as the new block's -- and the later
     * apply would clear the block this commit had just completed. The row is overwritten with a NEW
     * tag before the commit (the device store's part), so the published bytes say which source the
     * gather used: the taken-back row's tag must never reach the store. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3d4a", /*bell_keep=*/0, /*build_floor=*/0), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    REQUIRE_EQ(f.tier.maintain_reserve(), int64_t{4});
    REQUIRE_EQ(f.tier.forget_block(0), RAD_OK);          /* block 0's row went with the reserve: ROWLESS */
    CHECK(f.tier.defer_pending(0));
    CHECK_EQ(f.tier.deferred_frees(), int64_t{1});
    REQUIRE_EQ(f.tier.evict(4), RAD_OK);                 /* one free row for the doorbell */
    BellView bell(f.tier);
    bell.ring(0, 0);
    REQUIRE_EQ(f.tier.bell_service(), int64_t{1});
    const int32_t bell_row = f.tier.row_of(0);
    REQUIRE(bell_row >= 0);                              /* the OLD extent's bytes, for the recorded step */
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});
    const uint64_t inc0 = f.tier.store().incarnation_of(0);

    /* THE DEVICE STORE'S part for the new life: the old presence word is still this id's, so these
     * bytes would be gathered first if the row were left standing. */
    std::vector<uint8_t> tag_bytes((size_t)(kLayers * kBbytes));
    for (int64_t l = 0; l < kLayers; ++l) {
        fill(tag_bytes.data() + l * kBbytes, kBbytes, 7101 + (uint64_t)l);
        std::memcpy(f.tier.plane_layer(l) + (int64_t)bell_row * kBbytes,
                    tag_bytes.data() + l * kBbytes, (size_t)kBbytes);
    }

    /* THIS COMMIT NAMES THE ID: the free lands at its mark, before the gather, and the completion
     * below is the new life's. */
    const int32_t id0[1] = {0};
    int64_t queued = -1, failed = -1;
    REQUIRE_EQ(f.tier.complete_blocks(id0, 1, &queued, &failed), RAD_OK);
    CHECK_EQ(queued, int64_t{1});
    CHECK_EQ(failed, int64_t{0});
    CHECK_EQ(f.tier.forgotten.load(), int64_t{1});        /* APPLIED, not cancelled */
    CHECK_EQ(f.tier.frees_republished(), int64_t{1});
    CHECK_EQ(f.tier.stale_rows_taken(), int64_t{1});      /* the bell's row: unpinned, taken back */
    CHECK_EQ(f.tier.deferred_frees(), int64_t{0});
    CHECK(!f.tier.defer_pending(0));
    CHECK_EQ(f.tier.row_of(0), int32_t{-1});
    CHECK(f.tier.is_final(0));                            /* the completion's own mark */
    CHECK(f.tier.store().resident(0));
    CHECK(f.tier.store().incarnation_of(0) != inc0);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});

    /* THE PUBLISHED BYTES ARE THE BLOCK'S, NOT THE TAKEN-BACK ROW'S: the gather found no row. */
    const int32_t ext = f.tier.store().extent_of(0);
    REQUIRE(ext >= 0);
    Aligned back(kPitch);
    REQUIRE(bool(back));
    int64_t bytes = kPitch;
    REQUIRE_EQ(f.tier.store().read(ext, 0, back.p, &bytes), RAD_OK);
    CHECK_EQ(bytes, kBbytes * kLayers);
    for (int64_t l = 0; l < kLayers; ++l) {
        CHECK_EQ(std::memcmp(back.p + l * kBbytes, f.mirror.at(l, 0), (size_t)kBbytes), 0);
        CHECK(std::memcmp(back.p + l * kBbytes, tag_bytes.data() + l * kBbytes, (size_t)kBbytes) != 0);
    }
    /* And the id is adoptable at once: final, armed, resident. */
    const int32_t zero[1] = {0};
    CHECK_EQ(f.tier.prefix_backed_run(zero, 1), int64_t{1});
}

TEST(a_republishing_completion_cancels_a_moved_on_free_with_its_mark_and_the_id_stays_adoptable) {
    /* S4-DEFER4's OTHER republish arm (17.12.). An id whose ROWLESS free is pending is freed a
     * second time once the build has given it a row: the second free is the ROWED form, which bumps
     * inc_gen_ and (forget_block's rowless-only line) neither sets nor clears defer_pending_. A
     * commit that republishes the id then finds the FIRST entry moved on: it is the older life's and
     * is CANCELLED, not landed -- and the cancel must clear the mark with the entry, exactly as the
     * apply's cancel:moved-on does. The mark's only setter was that entry and no later apply clears
     * it for a rowed free, so left standing it would name a pending free nothing any more owns and
     * the id could never be adopted again. State after: this completion's final mark and extent, the
     * mark gone, the id backed for the prefix walk. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/4, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/0, "s3d4b", /*bell_keep=*/0, /*build_floor=*/0), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3};
    REQUIRE_EQ(f.complete(done), RAD_OK);            /* extents written, NO rows (no ensure) */

    REQUIRE_EQ(f.tier.forget_block(0), RAD_OK);      /* no row exists: the ROWLESS form */
    CHECK(f.tier.defer_pending(0));
    CHECK_EQ(f.tier.deferred_frees(), int64_t{1});
    CHECK(f.tier.is_final(0));                       /* the resolve's mark: kept for the window */
    CHECK(f.tier.store().extent_of(0) >= 0);

    /* The next life's claim, then ITS free: the build re-reserves the id (one PINNED row), and the
     * free that follows is the ROWED form -- it bumps inc_gen_ and leaves the first entry's mark
     * exactly as it stands (there is no clear on this path). */
    const int32_t id0 = 0;
    int64_t reserved = 0;
    REQUIRE_EQ(f.tier.reserve_rows(&id0, 1, &reserved), RAD_OK);
    REQUIRE_EQ(reserved, int64_t{1});
    REQUIRE(f.tier.row_of(0) >= 0);
    REQUIRE_EQ(f.tier.forget_block(0), RAD_OK);
    CHECK(f.tier.defer_pending(0));                  /* still the FIRST entry's mark */
    CHECK_EQ(f.tier.deferred_frees(), int64_t{2});
    CHECK(!f.tier.is_final(0));                      /* the rowed free's marks fall at once */

    /* THIS COMMIT NAMES THE ID: the first entry is moved on and is a CANCEL, not an apply --
     * `forgotten` does not move and `frees_republished` counts nothing -- and the mark goes with it.
     * The rowed entry is untouched: its own one-commit window is not this case's subject. */
    const int32_t id[1] = {0};
    int64_t queued = -1, failed = -1;
    REQUIRE_EQ(f.tier.complete_blocks(id, 1, &queued, &failed), RAD_OK);
    CHECK_EQ(queued, int64_t{1});
    CHECK_EQ(failed, int64_t{0});
    CHECK_EQ(f.tier.forgotten.load(), int64_t{0});
    CHECK_EQ(f.tier.frees_republished(), int64_t{0});
    CHECK_EQ(f.tier.deferred_frees(), int64_t{1});   /* the rowed entry, still waiting */
    CHECK(!f.tier.defer_pending(0));                 /* the mark died with its entry */
    CHECK(f.tier.is_final(0));                       /* this completion's own mark */
    CHECK(f.tier.store().resident(0));
    CHECK(f.tier.row_of(0) >= 0);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});      /* the completion unpinned this step's row */

    /* AND THE ID IS ADOPTABLE AT ONCE, exactly as after the apply's cancel: final, armed, resident
     * and not pending -- the prefix walk takes it. */
    const int32_t zero[1] = {0};
    CHECK_EQ(f.tier.prefix_backed_run(zero, 1), int64_t{1});
    f.tier.flush();
}

TEST(the_pending_mark_survives_a_drain_and_the_store_incarnation_no_longer_cancels) {
    /* Two exits that used to clear the window behind its back: drain()'s pending clear and the
     * apply's store-incarnation cancel. A completion for the tag is the OLD incarnation's own; a
     * re-write of the tag is another life's, and neither may end the deferral early. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/4, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/0, "s3d3f"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3};
    REQUIRE_EQ(f.complete(done), RAD_OK);                 /* extents written, NO rows (no ensure) */
    REQUIRE_EQ(f.tier.forget_block(0), RAD_OK);           /* block 0 has no row: ROWLESS */
    CHECK(f.tier.defer_pending(0));
    CHECK_EQ(f.tier.deferred_frees(), int64_t{1});
    CHECK(f.tier.is_final(0));

    /* A store completion for the tag -- the old incarnation's own -- must not clear the mark. */
    Aligned buf(kPitch);
    REQUIRE(bool(buf));
    fill(buf.p, kPitch, 777);
    uint64_t ev = 0;
    const int32_t wrote = f.tier.store().claim(0, &ev);
    REQUIRE(wrote >= 0);
    f.tier.store().write_async(wrote, 0, buf.p);
    f.tier.store().flush();
    CHECK(f.tier.drain() > 0);
    CHECK(f.tier.defer_pending(0));                       /* today FALSE: the removed clear */
    CHECK_EQ(f.tier.deferred_frees(), int64_t{1});

    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    CHECK_EQ(f.tier.forgotten.load(), int64_t{1});
    CHECK(!f.tier.is_final(0));
    CHECK(!f.tier.defer_pending(0));
    CHECK_EQ(f.tier.stale_rows_taken(), int64_t{0});
    CHECK_EQ(f.tier.deferred_frees(), int64_t{0});
    /* The direct write's extent is NOT the free's own, so it stays resident -- and unservable (no
     * final mark, no ext_inc_); the apply releases only the free's own extent. */
    CHECK(f.tier.store().extent_of(0) >= 0);
    CHECK_EQ(f.tier.block_verdict(0), 0);                 /* no row, but an extent is resident */
    const int32_t zero[1] = {0};
    CHECK_EQ(f.tier.prefix_backed_run(zero, 1), int64_t{0});
    int32_t row = -7;
    CHECK(f.tier.source(0, 0, &row) == nullptr);
    int64_t fetched = -1;
    REQUIRE_EQ(f.tier.ensure(0, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
}

TEST(a_rearmed_row_is_pinned_so_no_host_path_can_release_it) {
    /* The verdict's first step: a re-armed row (reserve_rows found the id already rowed) used to be
     * evictable -- a free of the id, a re-arm and an evict released the id's row to the doorbell --
     * and the take-back's pin test means nothing unless the re-arm pins. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/4, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/0, "s3d3g"), RAD_OK);
    const std::vector<int32_t> done = {1};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    int64_t fetched = -1;
    REQUIRE_EQ(f.tier.ensure(1, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    const int32_t r0 = f.tier.row_of(1);
    REQUIRE(r0 >= 0);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});

    const int32_t id1[1] = {1};
    int64_t got = -1;
    REQUIRE_EQ(f.tier.reserve_rows(id1, 1, &got), RAD_OK);
    CHECK_EQ(got, int64_t{0});                            /* a RE-ARM, not a claim */
    CHECK_EQ(f.tier.row_of(1), r0);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{1});           /* today 0 */
    CHECK_EQ(f.tier.evict(1), RAD_E_STATE);               /* today RAD_OK: the row is gone */
    CHECK_EQ(f.tier.row_of(1), r0);
    REQUIRE_EQ(f.tier.unpin(1), RAD_OK);
    CHECK_EQ(f.tier.evict(1), RAD_OK);                    /* the pin is the caller's to give back */
    CHECK_EQ(f.tier.row_of(1), int32_t{-1});
}

TEST(a_staged_passs_bulk_take_returns_the_coldest_rows_in_one_scan) {
    /* The AgentX c32 cell at a full plane: the fill takes rows a piece, and with a one-row take
     * every piece was one block (a host-waited DMA list, a store read and a victim_row() walk of
     * the plane a block, ~600 us a block on the served form). stage_return_any(n > 1) must return
     * victim_row()'s OWN rows as a set -- the n coldest unpinned, one scan -- and leave the
     * accounting free + parked + live = rows, with the taken blocks one exact re-fetch each. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/1, "s3r"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);   /* lru 1..8: 0 the oldest */
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.stage_open(), int64_t{0});                     /* no window without a staged fill */
    REQUIRE_EQ(f.tier.pin(0), RAD_OK);                             /* the step's own written block */

    /* Six of the seven unpinned rows: the coldest, 1..6; the pinned 0 and the newest 7 stay. */
    const int64_t from_store = f.tier.from_store.load();
    CHECK_EQ(f.tier.stage_return_any(6), int64_t{6});
    CHECK_EQ(f.tier.stage_returns.load(), int64_t{6});
    CHECK_EQ(f.tier.stage_kept.load(), int64_t{0});
    for (int32_t b : {1, 2, 3, 4, 5, 6}) CHECK_EQ(f.tier.row_of(b), int32_t{-1});
    CHECK(f.tier.row_of(0) >= 0);
    CHECK(f.tier.row_of(7) >= 0);
    CHECK_EQ(f.tier.free_rows(), int64_t{6});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});
    int64_t live = 0;
    for (int32_t b = 0; b < kBlocks; ++b) live += f.tier.row_of(b) >= 0 ? 1 : 0;
    CHECK_EQ(live, int64_t{2});
    CHECK_EQ(f.tier.free_rows() + f.tier.parked_rows() + live, int64_t{8});

    /* The batch is bounded by what there is: the last unpinned row, then nothing (block 0 is the
     * step's, and the returning answers 0 rather than ever taking it). */
    CHECK_EQ(f.tier.stage_return_any(4), int64_t{1});
    CHECK_EQ(f.tier.row_of(7), int32_t{-1});
    CHECK_EQ(f.tier.free_rows(), int64_t{7});
    CHECK_EQ(f.tier.stage_return_any(4), int64_t{0});
    CHECK(f.tier.row_of(0) >= 0);

    /* The taken blocks' extents are the rows' bytes (write-at-completion): one exact re-fetch. */
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(3, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.from_store.load(), from_store + 1);
    CHECK_EQ(f.mismatch(3), int64_t{0});
    f.tier.stage_close();

    /* THE CONTROL: without a window the take is refused, exactly as S3's parking (the caller's
     * statement is a staged pass's own). */
    CHECK_EQ(f.tier.stage_return_any(4), int64_t{0});
    CHECK_EQ(f.tier.stage_returns.load(), int64_t{7});
}

/* ---- (18) a completion is refused when the id's incarnation ends under its write (the settle check) */
TEST(a_completion_whose_ids_incarnation_ends_is_refused_not_served) {
    /* THE VERIFY AUDIT'S CLASS (13.12. 03:00, the mirror+HOT+WAC cell: block 1208608's store extent
     * had the RIGHT index, CRC and incarnation and held bytes the block never had). The tier cannot
     * see the card's device store, so the engine must order that step's completion before the gather
     * (Engine::complete_order_wait) -- and the tier must state, and check, what the store's protocol
     * owes on top: a payload gathered for an id is published only while the id is still that
     * incarnation. This case ends the incarnation between the gather and the publication and requires
     * that the completion is REFUSED -- the extent taken back, the id unarmed, the old payload
     * unservable -- and that the final incarnation's own completion publishes exactly. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/false, /*wac=*/true, /*row_cache=*/false,
                      /*reserve=*/0, "s3settle"), RAD_OK);

    /* THE CONTROL: a completion with nothing in its window publishes, and the read path serves it
     * from the store. */
    REQUIRE_EQ(f.complete({5}), RAD_OK);
    CHECK(f.tier.store().resident(5));
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.from_store.load(), int64_t{1});
    CHECK_EQ(f.mismatch(5), int64_t{0});
    CHECK_EQ(f.tier.settle_refused.load(), int64_t{0});
    REQUIRE_EQ(f.tier.evict(5), RAD_OK);

    /* THE WINDOW: block 7's bytes change (its last mutation) and the id's incarnation ends while its
     * completion is still writing. */
    MutateSeam seam{&f.tier, &f.mirror.bytes, kLayerStride, /*tag=*/7007u, 0};
    KVNvmeTier::set_test_write_seam(mutate_in_flight, &seam);
    int64_t queued = -1, failed = -1;
    const int32_t seven = 7;
    CHECK_EQ(f.tier.complete_blocks(&seven, 1, &queued, &failed), RAD_OK);
    KVNvmeTier::set_test_write_seam(nullptr, nullptr);
    CHECK_EQ(seam.calls, int64_t{1});
    /* REFUSED AT PUBLISH: neither published nor failed -- the id belongs to another block now. */
    CHECK_EQ(queued, int64_t{0});
    CHECK_EQ(failed, int64_t{0});
    CHECK_EQ(f.tier.settle_refused.load(), int64_t{1});
    CHECK_EQ(f.tier.store().resident(7), false);       /* the extent is taken back */
    CHECK_EQ(f.tier.store().extent_of(7), int32_t{-1});
    CHECK_EQ(f.tier.store().stale_write.load(), int64_t{0});   /* not the store's staleness: ours */

    /* AND NEVER SERVED. The free is the id's own statement that no block of it is final any more,
     * so the tier keeps no row for it and the read path takes the mirror -- the id's CURRENT bytes,
     * not the completion's payload (the seam wrote the mirror, so a served extent would differ from
     * it; `mismatch` compares the seam's answer with the mirror, every layer). */
    const int64_t from_store = f.tier.from_store.load();
    const int64_t not_final = f.tier.not_final.load();
    CHECK_EQ(f.tier.is_final(7), false);
    fetched = 0;
    REQUIRE_EQ(f.tier.ensure(7, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(f.tier.not_final.load(), not_final + 1);      /* the id was freed: no row, the mirror */
    CHECK_EQ(f.tier.from_store.load(), from_store);        /* nothing was read from the store */
    CHECK_EQ(f.tier.stale_extent.load(), int64_t{0});      /* no extent, so no refusal at read time */
    CHECK_EQ(f.mismatch(7), int64_t{0});                   /* the bytes are the mirror's (the block's) */

    /* THE FINAL INCARNATION'S OWN COMPLETION publishes exactly, and the read path serves ITS bytes
     * (the earlier incarnation's payload was never armed, so nothing of it can surface here). */
    REQUIRE_EQ(f.complete({7}), RAD_OK);
    CHECK(f.tier.is_final(7));
    CHECK(f.tier.store().resident(7));
    CHECK_EQ(f.tier.settle_refused.load(), int64_t{1});    /* the earlier one stays refused */
    fetched = 0;
    REQUIRE_EQ(f.tier.ensure(7, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.from_store.load(), from_store + 1);
    CHECK_EQ(f.mismatch(7), int64_t{0});
    /* The report states the count (the mirror form's line, 14.12.: it is printed without the row
     * cache too, so the read-path diagnosis can read the store's own verdict there -- `absent` apart
     * from `CRC refused`, and the two new counts). */
    const std::string report = f.tier.report();
    CHECK(report.find("settle refused 1") != std::string::npos);
    CHECK(report.find("nvme kv tier store:") != std::string::npos);   /* the mirror form has it now */
    CHECK(report.find("CRC refused") != std::string::npos);
}

/* -------- (19) AUDIT #1 AS AN EXCLUSION LIST (17.12.): a piece's ROWS, and only those, are excluded */
TEST(a_pieces_rows_are_the_floors_exclusion_and_the_ledger_is_exact) {
    /* The full plane the AgentX c32 cell builds: 8 rows, 8 live blocks, nothing free. THE RULE: a row
     * a built-but-uncopied piece's descriptors read is never lowered or re-scattered, and every other
     * row stays available -- to this plane's floor and to the step's own build. The case states the
     * tier's half (no stage.cpp, no device): a hold that names NO row excludes nothing; a hold that
     * names the plane's rows stops the floor; the release -- one count, `sets - released` is the flag
     * itself -- puts every row back. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3h1"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.stage_open(), int64_t{0});
    CHECK(f.tier.stage_pass());
    const int64_t ev0 = f.tier.cache_evictions.load();
    const int64_t sf0 = f.tier.stage_freed.load();

    /* A HOLD THAT NAMES NOTHING EXCLUDES NOTHING (the whole change): the old rule returned 0 here
     * because *a* piece was in flight; now the floor takes its one row -- min(4,096, rows / 8) --
     * because no descriptor has named a row of the plane. */
    f.tier.stage_hold(1);
    CHECK(f.tier.stage_hold_live());
    CHECK_EQ(f.tier.protected_rows(), int64_t{0});
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{1});
    CHECK_EQ(f.tier.free_rows(), int64_t{1});
    CHECK_EQ(f.tier.cache_evictions.load(), ev0 + 1);
    CHECK_EQ(f.tier.stage_freed.load(), sf0 + 1);
    const int32_t cold = f.tier.row_of(0) >= 0 ? 1 : 0;   /* which block the floor took */
    CHECK_EQ(f.tier.row_of(cold), int32_t{-1});
    for (int32_t b = 0; b < 8; ++b) if (b != cold) CHECK(f.tier.row_of(b) >= 0);

    /* A SECOND SET IS IDEMPOTENT: the stage names its tier at every site, so a repeated set is
     * normal -- it is NOT a second transition. */
    f.tier.stage_hold(1);
    std::string report = f.tier.report();
    CHECK(report.find("hold set 1, hold released 0") != std::string::npos);
    CHECK(report.find("0 row(s) named by a built piece") != std::string::npos);

    /* THE SET: the rows of the plane's seven live blocks are named by a piece, one interval a
     * descriptor (the fill's own call). The free row goes back to its block first, so the plane is
     * full again and the floor has somewhere to want a row FROM. */
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(cold, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    int64_t named = 0;
    for (int32_t b = 0; b < 8; ++b) {
        const int32_t r = f.tier.row_of(b);
        REQUIRE(r >= 0);
        const int64_t add = f.tier.stage_protect_rows(r, 1);
        CHECK_EQ(add, int64_t{1});
        CHECK(f.tier.row_protected(r));
        named += add;
    }
    CHECK_EQ(named, int64_t{8});
    CHECK_EQ(f.tier.protected_rows(), int64_t{8});
    /* A repeat costs nothing: the same row named by a second descriptor adds no row. */
    CHECK_EQ(f.tier.stage_protect_rows(f.tier.row_of(3), 4), int64_t{0});
    CHECK_EQ(f.tier.protected_rows(), int64_t{8});

    /* THE FLOOR NOW LOWERS NOTHING: every unpinned live row is named, so the index holds no victim
     * for it (a named row is UNLINKED from the LRU at registration, lru_refresh) -- one denial, and
     * the call names the eight rows it could not use as `skipped`. */
    const int64_t denied0 = report_floor_denied(f.tier.report());
    REQUIRE(denied0 >= 0);
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{0});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.cache_evictions.load(), ev0 + 1);
    CHECK_EQ(f.tier.stage_freed.load(), sf0 + 1);
    for (int32_t b = 0; b < 8; ++b) CHECK(f.tier.row_of(b) >= 0);
    CHECK_EQ(report_floor_denied(f.tier.report()), denied0 + 1);
    report = f.tier.report();
    CHECK(report.find("stage hold [" + f.path + "] held, floor calls denied 1, piece rows lowered 0 (must be 0), "
                      "hold set 1, hold released 0, 8 row(s) named by a built piece (8 row(s) skipped, "
                      "0 take(s) refused, 0 kept parked)") != std::string::npos);

    /* THE RELEASE -- the stage's host proof -- clears the whole set, and the floor is back: one row,
     * the coldest, freed NOW; its re-fetch is one exact read of its own extent. */
    f.tier.stage_hold(0);
    CHECK(!f.tier.stage_hold_live());
    CHECK_EQ(f.tier.protected_rows(), int64_t{0});
    for (int32_t b = 0; b < 8; ++b) CHECK(!f.tier.row_protected(f.tier.row_of(b)));
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{1});
    CHECK_EQ(f.tier.free_rows(), int64_t{1});
    CHECK_EQ(f.tier.cache_evictions.load(), ev0 + 2);
    CHECK_EQ(f.tier.stage_freed.load(), sf0 + 2);
    fetched = 0;
    int32_t lost = -1;
    for (int32_t b = 0; b < 8; ++b) if (f.tier.row_of(b) < 0) lost = b;
    REQUIRE(lost >= 0);
    REQUIRE_EQ(f.tier.ensure(lost, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.mismatch(lost), int64_t{0});

    /* THE LEDGER CLOSES exactly: one set, one release -- and a release with nothing set (an arm
     * site's stray call, the stage's exit when it leaves no piece) is ignored, not counted. */
    report = f.tier.report();
    CHECK(report.find(", hold set 1, hold released 1, ") != std::string::npos);
    f.tier.stage_hold(0);
    report = f.tier.report();
    CHECK(report.find(", hold set 1, hold released 1, ") != std::string::npos);
    CHECK(report.find("piece rows lowered 0 (must be 0)") != std::string::npos);
}

/* ------------------- (20) A HOLD THAT NAMES NO ROW GATES NO WINDOW AND NO FORM ------------------- */
TEST(a_shut_window_never_reads_the_hold) {
    /* A CHARACTERIZATION of the 17.12. rule: the flag alone excludes nothing, so outside a staged
     * window (and inside one) the forms that lower run exactly as they would with no piece at all --
     * the per-commit form parks its reserve. Only the ROWS stage_protect_rows() names are the rule's
     * business, and this case names none. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3h2"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    /* The window opens and shuts before the hold (a pass that does not stage): the per-commit form
     * is what runs, and the flag is stated on the shut window. */
    CHECK_EQ(f.tier.stage_open(), int64_t{0});
    f.tier.stage_close();
    CHECK(!f.tier.stage_pass());
    f.tier.stage_hold(1);
    CHECK(f.tier.stage_hold_live());

    /* THE PER-COMMIT FORM IS UNTOUCHED: need = 4 - 0 rows, lowered and PARKED (THE GUARD). */
    const int64_t ev0 = f.tier.cache_evictions.load();
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{4});
    CHECK_EQ(f.tier.parked_rows(), int64_t{4});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.cache_evictions.load(), ev0 + 4);
    const std::string report = f.tier.report();
    CHECK(report.find("stage hold [" + f.path + "] held, floor calls denied 0, piece rows lowered 0 (must be 0)") !=
          std::string::npos);
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{0});   /* 4 - 4 parked: the reserve is kept */
    /* AND A WINDOW'S CLOSE IS NOT A RELEASE (16.12., the restored lifetime): the hold is the stage's
     * and outlives every window -- only a host proof (the fill's own sync, a copied piece, a new
     * STEP's boundary) or the tier's own close() clears it. A hold set on a shut window therefore
     * survives a close too, ledger and report line unchanged. */
    f.tier.stage_close();
    CHECK(!f.tier.stage_pass());
    CHECK(f.tier.stage_hold_live());
    const std::string shut = f.tier.report();
    CHECK(shut.find("stage hold [" + f.path + "] held,") != std::string::npos);
    CHECK(shut.find("hold set 1, hold released 0") != std::string::npos);
    f.tier.stage_hold(0);
    CHECK(!f.tier.stage_hold_live());
}

/* ---------------------------- (21) AUDIT #1: the SET is the TIER's, not the thread's */
TEST(a_hold_is_per_tier_not_per_thread) {
    /* Two groups on one rank thread (the engine visits every KV group in kvstream_enter): the
     * exclusion list is the tier's own, so one group's piece excludes only ITS rows. A thread-local
     * mirror would leave the other group's window unprotected, and a release on one would clear the
     * other's set. Here BOTH groups name the plane's rows, so each floor is stopped by its OWN set;
     * releasing one leaves the other's rows excluded. */
    Fixture f, g;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3h3a"), RAD_OK);
    REQUIRE_EQ(g.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3h3b"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    for (Fixture* x : {&f, &g}) {
        REQUIRE_EQ(x->complete(done), RAD_OK);
        for (int32_t b : done) REQUIRE_EQ(x->tier.ensure(b), RAD_OK);
        CHECK_EQ(x->tier.free_rows(), int64_t{0});
        CHECK_EQ(x->tier.stage_open(), int64_t{0});
    }
    for (Fixture* x : {&f, &g}) {
        x->tier.stage_hold(1);
        for (int32_t b : done) REQUIRE_EQ(x->tier.stage_protect_rows(x->tier.row_of(b), 1), int64_t{1});
        CHECK_EQ(x->tier.protected_rows(), int64_t{8});
    }

    CHECK_EQ(f.tier.maintain_reserve(), int64_t{0});   /* this group's floor: every candidate named */
    CHECK_EQ(g.tier.maintain_reserve(), int64_t{0});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(g.tier.free_rows(), int64_t{0});
    for (Fixture* x : {&f, &g})
        for (int32_t b : done) CHECK(x->tier.row_of(b) >= 0);

    /* A RELEASE ON ONE TIER CLEARS ONLY ITS OWN SET: the other group's rows are still named, its
     * flag still held, and its floor still stopped. */
    g.tier.stage_hold(0);
    CHECK(!g.tier.stage_hold_live());
    CHECK(f.tier.stage_hold_live());
    CHECK_EQ(g.tier.protected_rows(), int64_t{0});
    CHECK_EQ(f.tier.protected_rows(), int64_t{8});
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{0});
    CHECK_EQ(g.tier.maintain_reserve(), int64_t{1});   /* its own set is gone: its own floor, one row */
    CHECK_EQ(g.tier.free_rows(), int64_t{1});
    CHECK_EQ(f.tier.protected_rows(), int64_t{8});     /* f's set is untouched by g's release */
}

/* -------- (22) AUDIT #1: the TIER'S close releases a live hold; a WINDOW'S close does NOT ------ */
/* THE RESTORED LIFETIME (16.12., g1's adjudication). The hold protects a piece's descriptors until a
 * host proof says they have landed; a window's close is no such proof (it runs on every pass that
 * does not stage, while an earlier pass's tail list can still be in flight), so the tier never clears
 * the hold at a window -- only the stage's own release points do (core/kvstream/stage.cpp) and the
 * tier's own open()/close() (a reopen must never inherit a hold and deny its first floor). */
TEST(the_tiers_close_releases_a_live_hold_and_a_windows_close_does_not) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3h4"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.stage_open(), int64_t{0});
    f.tier.stage_hold(1);
    CHECK(f.tier.stage_hold_live());
    std::string report = f.tier.report();
    CHECK(report.find("stage hold [" + f.path + "] held,") != std::string::npos);
    CHECK(report.find("hold set 1, hold released 0") != std::string::npos);

    /* A WINDOW'S CLOSE IS NOT A RELEASE: the hold, its ledger and the report's `held` all survive it
     * (this is the clear the adjudication deleted -- a window boundary has no host proof behind it). */
    f.tier.stage_close();
    CHECK(!f.tier.stage_pass());
    CHECK(f.tier.stage_hold_live());
    report = f.tier.report();
    CHECK(report.find("\nstage hold [" + f.path + "] held,") != std::string::npos);
    CHECK(report.find("hold set 1, hold released 0") != std::string::npos);

    /* AND THE TIER'S OWN close() RELEASES A LIVE HOLD -- AS A COUNTED RELEASE, not a wipe: a reopen
     * would inherit a hold and deny the whole first pass's floor, and `sets - released == the flag`
     * is the ledger's invariant (kvnvmetier.h, "the hold"), so a close() that merely zeroed
     * stage_hold_ would leave released at 0 with the flag 0 -- the state the invariant forbids.
     * close() clears the row cache, and the hold line lives in that block, so the state alone cannot
     * tell the two apart; the counters, however, are the TIER's for its whole lifetime (open() and
     * close() never reset them). So the ledger is read back the only way the host can: REOPEN and
     * read the line. */
    /* A NAMED ROW goes with the flag: the close clears the exclusion list too (a reopen must not
     * inherit a row no descriptor of its own reads -- the plane's rows are new). */
    REQUIRE_EQ(f.tier.stage_protect_rows(f.tier.row_of(5), 1), int64_t{1});
    CHECK_EQ(f.tier.protected_rows(), int64_t{1});
    f.tier.close();
    CHECK(!f.tier.stage_hold_live());
    CHECK(f.tier.report().find("stage hold held") == std::string::npos);
    /* THE REOPEN (test-quality review): the same file, a fresh life. The line prints the lifetime
     * ledger, the flag is `open` (the close released it, nothing was inherited), and the one set is
     * answered by exactly one counted release. A wipe-only close() fails HERE, on released 0. */
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3h4"), RAD_OK);
    const std::string reopened = f.tier.report();
    CHECK(reopened.find("stage hold [" + f.path + "] open,") != std::string::npos);
    CHECK(reopened.find("hold set 1, hold released 1") != std::string::npos);
    CHECK(!f.tier.stage_hold_live());
    CHECK_EQ(f.tier.protected_rows(), int64_t{0});   /* no row of the old life is named in the new one */
    f.tier.close();
}

/* --- (22b) AUDIT #1: a fill's SUCCESS return keeps the hold of the piece it left for the caller --- */
/* THE RESTORED LIFETIME, THE FILL'S SIDE (stage.cpp: release at the fill's exit only with `o->src`
 * empty). The walk leaves its LAST piece built in the fill's output -- the caller arms it -- so the
 * exit keeps the hold, and neither that arm nor a later pass's window close is a host proof: the NEXT
 * staged window's pass-time floor stays denied while the tail's descriptors are in flight. The tier's
 * half is stated here (the stage's walk and its exit are the code under it: no host run fills a
 * stage). */
TEST(a_fills_success_return_keeps_the_hold_of_the_piece_it_left) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3h5"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});

    /* THE PASS'S WINDOW OPENS and its fill's walk reaches the piece's descriptors: the stage sets the
     * hold and names the rows the left piece reads (17.12.: one interval a descriptor -- here the
     * whole plane, the worst case for the next fill). */
    CHECK_EQ(f.tier.stage_open(), int64_t{0});
    for (int32_t b : done) REQUIRE_EQ(f.tier.stage_protect_rows(f.tier.row_of(b), 1), int64_t{1});
    CHECK(f.tier.stage_hold_live());
    CHECK_EQ(f.tier.protected_rows(), int64_t{8});
    /* THE FILL RETURNS TRUE WITH THAT PIECE LEFT: the exit keeps the hold (the pre-review form
     * released it here, before the caller's arm). */
    CHECK(f.tier.stage_hold_live());
    std::string report = f.tier.report();
    CHECK(report.find("stage hold [" + f.path + "] held,") != std::string::npos);
    CHECK(report.find("hold set 1, hold released 0") != std::string::npos);

    /* A LATER PASS THAT DOES NOT STAGE CLOSES THE WINDOW: no host proof, no release. */
    f.tier.stage_close();
    CHECK(!f.tier.stage_pass());
    CHECK(f.tier.stage_hold_live());
    report = f.tier.report();
    CHECK(report.find("\nstage hold [" + f.path + "] held,") != std::string::npos);
    CHECK(report.find("hold set 1, hold released 0") != std::string::npos);

    /* AND THE NEXT STAGED WINDOW'S FLOOR IS STILL STOPPED ON THOSE ROWS while the tail is in flight:
     * not one row the left piece's descriptors name is lowered (finding 1's window, across fills),
     * while every other row would be the floor's (here there is no other: the piece named the plane). */
    CHECK_EQ(f.tier.stage_open(), int64_t{0});
    const int64_t ev0 = f.tier.cache_evictions.load();
    const int64_t sf0 = f.tier.stage_freed.load();
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{0});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.cache_evictions.load(), ev0);
    CHECK_EQ(f.tier.stage_freed.load(), sf0);
    for (int32_t b : done) CHECK(f.tier.row_of(b) >= 0);
    report = f.tier.report();
    CHECK(report.find("floor calls denied 1,") != std::string::npos);
    CHECK(report.find("piece rows lowered 0 (must be 0)") != std::string::npos);
    /* The next host proof is the case below: released here so the fixture closes clean. */
    f.tier.stage_hold(0);
    CHECK(!f.tier.stage_hold_live());
    f.tier.stage_close();
}

/* --- (22c) AUDIT #1: the NEXT fill's host sync is what releases the left piece's hold ------------- */
/* (The same lifetime from the far side.) A fill whose walk holds nothing of its own -- a miss before
 * it builds a descriptor -- takes its own rad_stream_sync past the waits the caller enqueued for the
 * armed tail, and THAT is the host proof: it releases. The floor is then back (min(4,096, rows / 8)
 * = one row), and the row it lowers comes back as one exact re-fetch of its block's own extent. */
TEST(the_next_fills_host_sync_releases_the_left_pieces_hold) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3h6"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});

    /* Pass P leaves its last piece built and armed: its rows stay named through its exit and its
     * window's close (the two cases above). */
    CHECK_EQ(f.tier.stage_open(), int64_t{0});
    for (int32_t b : done) REQUIRE_EQ(f.tier.stage_protect_rows(f.tier.row_of(b), 1), int64_t{1});
    CHECK(f.tier.stage_hold_live());
    f.tier.stage_close();
    CHECK(f.tier.stage_hold_live());
    CHECK_EQ(f.tier.protected_rows(), int64_t{8});

    /* THE NEXT PASS'S FILL: it stops on a miss with nothing of its own built, its host wait runs
     * (rad_stream_sync), and -- holding nothing -- it releases. One set, one release. */
    CHECK_EQ(f.tier.stage_open(), int64_t{0});
    f.tier.stage_hold(0);
    CHECK(!f.tier.stage_hold_live());
    std::string report = f.tier.report();
    CHECK(report.find("\nstage hold [" + f.path + "] open,") != std::string::npos);
    CHECK(report.find("hold set 1, hold released 1") != std::string::npos);

    /* THE FLOOR IS BACK -- the release cleared the set: one row (min(4,096, 8 / 8)), the coldest
     * (block 0), freed NOW; the block comes back as one exact read of its own extent. */
    CHECK_EQ(f.tier.protected_rows(), int64_t{0});
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{1});
    CHECK_EQ(f.tier.free_rows(), int64_t{1});
    CHECK_EQ(f.tier.row_of(0), int32_t{-1});
    for (int32_t b = 1; b < 8; ++b) CHECK(f.tier.row_of(b) >= 0);
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(0, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.mismatch(0), int64_t{0});
    /* Nothing a list named was lowered while the hold was set, and a release with nothing set is
     * ignored (the ledger still closes at one each). */
    report = f.tier.report();
    CHECK(report.find("piece rows lowered 0 (must be 0)") != std::string::npos);
    f.tier.stage_hold(0);
    report = f.tier.report();
    CHECK(report.find("hold set 1, hold released 1") != std::string::npos);
    f.tier.stage_close();
}

/* ------------------ (23a) AUDIT #13: the fill's make-room rule is the SAME rule for a ride */
/* WHY THIS IS THE STRONGEST HOST EVIDENCE FOR AUDIT #13 -- said precisely, because it is a predicate
 * and not a driven fill:
 *
 *   - THE FIX IS A CALL SITE, ONE EXPRESSION. The fill's `pieces` was
 *     `nvmetier_stage_return_on() && !b->ride && dma_stage(ctx)` and is now
 *     `stage_pieces_on(nvmetier_stage_return_on(), dma_stage(ctx))` (core/kvstream/stage.cpp, the
 *     rows branch of stage_src). `stage_pieces_on`'s domain has NO ride operand, so no caller can
 *     exclude a riding pass through the rule; a revert cannot reintroduce the exclusion inside the
 *     predicate -- it has to be an edit at that call site, and a call site is what no host case can
 *     observe (see the next two points).
 *   - THE PIECE LOOP NEEDS A CARD DMA QUEUE. `pieces` is the only gate on the make-room loop, and
 *     its second operand is `dma_stage(ctx)` = `rad_xp_supported(device) != 0`. The checks below
 *     assert that operand's INPUT on this host (`rad_xp_supported(0) == 0`), not just the truth
 *     table: this binary is the host suite (no device, no engine; tests/CMakeLists.txt runs it only
 *     in the unit set), so the fill's gate is false HERE because the queue is absent -- and not
 *     because a ride would be excluded. With that input false, NOTHING in this file can drive one
 *     riding fill with a piece: driving it would need a fake DMA queue, i.e. a source seam this
 *     test-only pass does not own. A build that gains a DMA queue here (a card) fails the first
 *     check loudly, because then the premise of this comment -- that no test in this binary can
 *     drive the piece loop -- no longer holds and the case must be replaced by a driven one.
 *   - SO THE AUDIT'S WIRING (`state_return_any(st, ...)` called from the fill for a ride, the hold
 *     set at the piece's first descriptor, the ride's share funding it) is CARD-VERIFIED ONLY (the
 *     13.12 AgentX stop) and is recorded as such: this case must not be counted as proof of it.
 *     What it does pin, and the only thing the host can pin, is the rule itself: S3-P and the queue
 *     are its whole domain, and a riding pass is not -- and cannot be -- an exclusion in it. */
TEST(a_riding_pass_takes_the_pieces_rule) {
    /* THE INPUTS, asserted (the fill's own expressions, not literals): */
    const bool dma_ok = rad_xp_supported(0) != 0;   /* dma_stage()'s input on this host */
    CHECK_EQ(dma_ok, false);                         /* the host backend has no DMA queue */
    CHECK(stage_pieces_on(true, true));              /* S3-P on, queue present: the loop runs -- a RIDE too */
    CHECK(!stage_pieces_on(false, true));            /* S3-P off: no take, no loop (the negative control) */
    CHECK(!stage_pieces_on(true, dma_ok));           /* THE FILL'S GATE ON THIS HOST: false on the queue alone */
    CHECK(!stage_pieces_on(false, false));
}

/* ------------- (23b) AUDIT #13: a riding fill recycles its pieces' rows from the riding share */
TEST(a_riding_fill_recycles_its_pieces_rows) {
    /* THE FINDING: stage.cpp excluded a riding pass from the piece loop (`!b->ride`), so its fill
     * never took a row -- the tier's riding share (the fill's margin, then the parked reserve above
     * build_floor_) was unreachable, and the 13.12 AgentX stop failed a step by name. Here the plane
     * is the stop's state: 16 rows, 16 live blocks, free 0, and the commit's reserve parked. The
     * share funds the next fetch, the piece's rows come back, and once nothing is parked above the
     * floor the ride takes NOTHING (its window is shut: no live row, ever). */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/16, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/8, "s3pc", /*bell_keep=*/0, /*build_floor=*/1, /*fill_keep=*/0), RAD_OK);
    std::vector<int32_t> all;
    for (int32_t b = 0; b <= 16; ++b) all.push_back(b);   /* block 16 is the fetch target: FINAL */
    REQUIRE_EQ(f.complete(all), RAD_OK);
    std::vector<int32_t> live;
    for (int32_t b = 0; b < 16; ++b) live.push_back(b);
    for (int32_t b : live) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});

    /* The commit's reserve restore parks 8 (THE GUARD's lag), and none of them is free. */
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{8});
    CHECK_EQ(f.tier.parked_rows(), int64_t{8});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});

    /* THE RIDING PASS: the parked reserve above the build's floor is the fill's share -- 7 rows,
     * the eighth stays parked for the build of the step ahead. */
    CHECK_EQ(f.tier.stage_ride_open(), int64_t{0});
    CHECK_EQ(f.tier.stage_return_any(4096), int64_t{7});
    CHECK_EQ(f.tier.stage_ride_takes.load(), int64_t{7});
    CHECK_EQ(f.tier.free_rows(), int64_t{7});
    CHECK_EQ(f.tier.parked_rows(), int64_t{1});   /* the build's floor untouched */

    /* The share's rows fund the fetch: block 16 comes from the store into one of them. */
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(16, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK(f.tier.row_of(16) >= 0);
    CHECK_EQ(f.mismatch(16), int64_t{0});
    CHECK_EQ(f.tier.free_rows(), int64_t{6});

    /* Its piece's copy has landed, so its row comes back inside the pass (nothing pinned). */
    const std::vector<int32_t> piece = {16};
    CHECK_EQ(f.tier.stage_return(piece.data(), (int64_t)piece.size()), int64_t{1});
    CHECK_EQ(f.tier.row_of(16), int32_t{-1});
    CHECK_EQ(f.tier.free_rows(), int64_t{7});
    CHECK_EQ(f.tier.stage_returns.load(), int64_t{8});   /* 7 from the share + this one */

    /* THE GATE (audit #13): the share is at the floor, so the ride takes NOTHING -- it does NOT fall
     * through to the ordinary scan, which lowers an unpinned LIVE row (the one lowering the riding
     * pass's shut window forbids). Repeated: still nothing, and the live-scan counter stays 0. */
    CHECK_EQ(f.tier.stage_return_any(4096), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{1});
    CHECK_EQ(f.tier.free_rows(), int64_t{7});
    CHECK_EQ(f.tier.stage_live_takes.load(), int64_t{0});
    CHECK_EQ(f.tier.stage_returns.load(), int64_t{8});
    CHECK_EQ(f.tier.stage_return_any(4096), int64_t{0});

    /* Nothing was lost on the way: no refused taking, no refused lowering, no absent block. */
    CHECK_EQ(f.tier.stage_kept.load(), int64_t{0});
    CHECK_EQ(f.tier.lower_kept.load(), int64_t{0});
    CHECK_EQ(f.tier.absent.load(), int64_t{0});
    CHECK_EQ(f.tier.bell_refused.load(), int64_t{0});

    /* Closed, the riding share is gone (the window is not a pass at all). */
    f.tier.stage_ride_close();
    CHECK_EQ(f.tier.stage_return_any(4096), int64_t{0});
}

/* ---- (23c) THE EXCLUSION LIST under a ride: a named plane stops the per-commit form, the rest runs */
TEST(the_ride_hold_stops_the_commit_forms_lowering) {
    /* A riding pass has NO window (stage_pass_ stays false), so the per-commit form -- the one that
     * parks the reserve and replenishes the bell/fill margins -- is the lowering that runs under a
     * piece there. The rule is the exclusion list: a row the piece names is skipped by the victim
     * walk, and a plane whose every row is named is left exactly as it was. (The old rule stopped the
     * form for ANY piece; the cells below are the two halves -- all named, then partly named.) */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/16, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/8, "s3rh", /*bell_keep=*/0, /*build_floor=*/1), RAD_OK);
    std::vector<int32_t> done;
    for (int32_t b = 0; b < 16; ++b) done.push_back(b);
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});

    CHECK_EQ(f.tier.stage_ride_open(), int64_t{0});
    /* THE WHOLE PLANE NAMED: the per-commit form has no candidate and parks nothing. */
    for (int32_t b : done) REQUIRE_EQ(f.tier.stage_protect_rows(f.tier.row_of(b), 1), int64_t{1});
    CHECK_EQ(f.tier.protected_rows(), int64_t{16});
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    std::string report = f.tier.report();
    CHECK(report.find("floor calls denied 1") != std::string::npos);
    CHECK(report.find("piece rows lowered 0 (must be 0)") != std::string::npos);
    /* Nothing was lost, only delayed: every block keeps its row. */
    for (int32_t b : done) CHECK(f.tier.row_of(b) >= 0);

    /* HALF THE PLANE NAMED (the 17.12. rule, the half the coarse hold could not do): a fresh piece
     * names the EIGHT COLDEST blocks' rows -- the per-commit form still keeps its whole reserve, from
     * the rows the piece does NOT read, and not one named row moves. */
    f.tier.stage_hold(0);                    /* the host proof: the whole set goes */
    CHECK_EQ(f.tier.protected_rows(), int64_t{0});
    for (int32_t b = 0; b < 8; ++b) REQUIRE_EQ(f.tier.stage_protect_rows(f.tier.row_of(b), 1), int64_t{1});
    const int64_t ev0 = f.tier.cache_evictions.load();
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{8});
    CHECK_EQ(f.tier.parked_rows(), int64_t{8});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.cache_evictions.load(), ev0 + 8);
    for (int32_t b = 0; b < 8; ++b) CHECK(f.tier.row_of(b) >= 0);      /* the named half: untouched */
    for (int32_t b = 8; b < 16; ++b) CHECK(f.tier.row_of(b) < 0);      /* the rest: the reserve's */
    f.tier.stage_ride_close();
}

/* -------- (23c') THE EXCLUSION LIST at hot_step: a named plane stops the LIVE lowering, and the
 *          site is proven to run (test-quality review: the must-be-0 counter had no reachable site) */
TEST(the_hold_stops_hot_steps_live_lowering) {
    /* THE GAP: the report's "piece rows lowered (must be 0)" is asserted where a lowering site can be
     * reached. hot_step() is the other HOST-INVOKABLE site that lowers a live row at a full plane
     * (step 5: choose_row -> victim_row -> lower_row), and the exclusion list is what stops it here.
     * The plane is the stop's state and more: 8 rows all live and unpinned (free 0), and a hot id
     * (block 8, FINAL and in the store) with no row of its own -- so WHILE the plane is named the id
     * is served S2's way and nothing moves; the control arm (the set released) lowers exactly one
     * live row, proving the site is live and the case is about the set. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3hh", /*bell_keep=*/0, /*build_floor=*/-1, /*fill_keep=*/0), RAD_OK);
    std::vector<int32_t> done;
    for (int32_t b = 0; b < 8; ++b) done.push_back(b);
    REQUIRE_EQ(f.complete(done), RAD_OK);
    const std::vector<int32_t> later = {8, 9};   /* the hot ids: FINAL, in the store, no row */
    REQUIRE_EQ(f.complete(later), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});    /* a full plane: the LRU is the only row source */
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});

    KVNvmeTier::HotCfg hc;   /* armed by hand: the policy is off by default, and no env is touched */
    hc.on = true;
    hc.prefetch = false;
    hc.sink = 0;
    hc.local = 0;
    REQUIRE_EQ(f.tier.hot_cfg(hc), RAD_OK);

    /* A RIDING PASS OPEN AND THE WHOLE PLANE NAMED BY A PIECE, then the hot step. */
    CHECK_EQ(f.tier.stage_ride_open(), int64_t{0});
    const int64_t denied0 = report_floor_denied(f.tier.report());
    REQUIRE(denied0 >= 0);
    for (int32_t b : done) REQUIRE_EQ(f.tier.stage_protect_rows(f.tier.row_of(b), 1), int64_t{1});
    CHECK_EQ(f.tier.protected_rows(), int64_t{8});
    int32_t sel[1] = { 8 };
    KVNvmeTier::HotSet hs;
    hs.sel = sel;
    hs.n_sel = 1;
    int64_t missing = -1, fetched = -1;
    REQUIRE_EQ(f.tier.hot_step(hs, &fetched, &missing), RAD_OK);
    /* THE SITE RAN, and its answer is the S2 path: the id is a miss (served by the mirror), and the
     * hold's own denial count moved -- the state a lowering site cannot produce without the guard. */
    CHECK_EQ(missing, int64_t{1});
    CHECK_EQ(f.tier.hot_missing.load(), int64_t{1});
    CHECK_EQ(report_floor_denied(f.tier.report()), denied0 + 1);
    /* AND NOTHING WAS LOWERED: no victim, not one live row moved, and the must-be-0 counter is 0. */
    CHECK_EQ(f.tier.hot_evictions.load(), int64_t{0});
    CHECK_EQ(f.tier.row_of(8), int32_t{-1});
    for (int32_t b : done) CHECK(f.tier.row_of(b) >= 0);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});
    CHECK(f.tier.report().find("piece rows lowered 0 (must be 0)") != std::string::npos);

    /* THE RIDE'S OWN TAKE IS THE SAME RULE: a named row is not the fill's either (the share is empty
     * here: nothing is parked) -- 0, no rows, and the live-scan probe stays 0. */
    CHECK_EQ(f.tier.stage_return_any(4096), int64_t{0});
    CHECK_EQ(f.tier.stage_live_takes.load(), int64_t{0});
    CHECK_EQ(f.tier.stage_returns.load(), int64_t{0});
    for (int32_t b : done) CHECK(f.tier.row_of(b) >= 0);

    /* THE CONTROL: the same call with the set released lowers exactly one live row -- the site
     * fires when it may, so the assertions above are about the set and not about an inert site.
     * (The second hot id keeps the call's set non-empty: the selection diff would otherwise carry
     * nothing.) */
    f.tier.stage_hold(0);
    int32_t sel2[1] = { 9 };
    hs.sel = sel2;
    REQUIRE_EQ(f.tier.hot_step(hs, &fetched, &missing), RAD_OK);
    CHECK_EQ(f.tier.hot_evictions.load(), int64_t{1});
    CHECK_EQ(f.tier.hot_missing.load(), int64_t{2});
    CHECK_EQ(f.tier.row_of(9), int32_t{-1});
    int64_t live = 0;
    for (int32_t b = 0; b < 8; ++b) live += f.tier.row_of(b) >= 0 ? 1 : 0;
    CHECK_EQ(live, int64_t{7});                 /* one victim: the LRU's front, block 0's row */
    CHECK_EQ(f.tier.row_of(0), int32_t{-1});
    CHECK_EQ(f.tier.free_rows() + f.tier.parked_rows() + live, int64_t{8});
    f.tier.stage_ride_close();
}

/* ------------- (23d) THE EXCLUSION LIST at the build: a named plane fails the take BY NAME, fast ---- */
TEST(the_hold_stops_the_builds_live_take) {
    /* A riding pass satisfies take_lowered's gate through WRITE_AT_COMPLETION and has no window, so a
     * build's live take is the one path that opens there. The rule (17.12.): a row a built piece
     * names is skipped and every OTHER row is the build's -- and when EVERY candidate the take met
     * is named, the call fails BY NAME AT ONCE (17.12., the review's finding 1). It must not wait:
     * the caller (nvmetier_reserve_rows) holds the group lock for the whole call, so no other path
     * can free a row or release the piece's set meanwhile -- the old 60 s "hold cap" was a
     * guaranteed rank-barrier stall, the very failure the exclusion list exists to remove. THIS CASE
     * IS THE INVERSION OF THAT: the same call is refused in milliseconds, then succeeds after the
     * release -- so the refusal was the set's, not a shortage. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3hw", /*bell_keep=*/0, /*build_floor=*/-1, /*fill_keep=*/0,
                      /*read_threads=*/-1, /*build_wait=*/20), RAD_OK);
    std::vector<int32_t> done;
    for (int32_t b = 0; b < 8; ++b) done.push_back(b);
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});   /* 8 unpinned live rows: the build's live take */

    CHECK_EQ(f.tier.stage_ride_open(), int64_t{0});
    /* EVERY LIVE ROW IS NAMED BY A PIECE (the whole plane -- the state in which the take has nothing
     * else to walk). */
    const int64_t denied0 = report_floor_denied(f.tier.report());
    REQUIRE(denied0 >= 0);
    for (int32_t b : done) REQUIRE_EQ(f.tier.stage_protect_rows(f.tier.row_of(b), 1), int64_t{1});
    CHECK_EQ(f.tier.protected_rows(), int64_t{8});
    int64_t got = 0;
    int      rc_build = RAD_OK;
    std::atomic<int> done_flag{0};
    const auto t_build = std::chrono::steady_clock::now();
    std::thread build([&] {
        const int32_t b8 = 8;
        rc_build = f.tier.reserve_rows(&b8, 1, &got);
        done_flag.store(1);
    });
    build.join();
    const auto elapsed = std::chrono::steady_clock::now() - t_build;
    /* THE NAMED FAILURE, NOT A WAIT: the take walked the plane, every candidate was a piece's row,
     * and the call returned (one denial counted). 5 s is far below the 60,000 ms cap whose
     * reachability this case removes, and far above a healthy run's few ms. */
    CHECK_EQ(done_flag.load(), 1);
    CHECK_EQ(rc_build, RAD_E_NOMEM);
    CHECK_EQ(got, int64_t{0});
    CHECK(elapsed < std::chrono::milliseconds(5000));
    CHECK_EQ(report_floor_denied(f.tier.report()), denied0 + 1);
    CHECK_EQ(f.tier.build_from_live.load(), int64_t{0});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    for (int32_t b : done) CHECK(f.tier.row_of(b) >= 0);
    CHECK(f.tier.report().find("piece rows lowered 0 (must be 0)") != std::string::npos);

    /* THE NEXT HOST PROOF IS THE CASE'S: the release clears the set, and the SAME call then takes
     * the row it refused -- the refusal was the piece's, and the cap is gone. */
    f.tier.stage_hold(0);
    got = 0;
    const int32_t b8 = 8;
    REQUIRE_EQ(f.tier.reserve_rows(&b8, 1, &got), RAD_OK);
    CHECK_EQ(got, int64_t{1});
    CHECK_EQ(f.tier.build_from_live.load(), int64_t{1});
    CHECK(f.tier.row_of(8) >= 0);
    CHECK_EQ(f.tier.kind_of(8), (uint8_t)KVRowKind::Reserved);

    /* The lowering wrote the block's extent BEFORE it reused the row, so the one block that lost its
     * row is served by the store, byte for byte; the other seven are unchanged. Its Reserved row's
     * completion retires the pin, and the row is then free for that read. */
    int32_t lost = -1;
    for (int32_t b : done)
        if (f.tier.row_of(b) < 0) lost = b;
    REQUIRE(lost >= 0);
    for (int32_t b : done)
        if (b != lost) CHECK_EQ(f.mismatch(b), int64_t{0});
    REQUIRE_EQ(f.complete({8}), RAD_OK);
    REQUIRE_EQ(f.tier.evict(8), RAD_OK);
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(lost, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.mismatch(lost), int64_t{0});
    f.tier.stage_ride_close();
}

/* ============ (30) THE 17.12. CARD GATE'S STOP, THE TIER'S HALF: the BUILD reserves BESIDE a piece */
/* WHAT THIS CASE IS FOR. On the pre-17.12. tree the pass-time floor, the per-commit form, hot_step and
 * the build's live take were ALL refused while a piece was built and uncopied (one scalar hold), and
 * the gate's extreme cell -- 196,640 rows, 32 long sessions -- died in exactly that state: "1024
 * block(s) this step writes have no row (out of memory)", then "a build has no row (free 0, parked 0,
 * the live take empty): waiting up to 60000 ms", then a rank-barrier timeout. Nothing was served
 * wrong (zero rows were lowered under the hold); the rule was too wide. THE RULE NOW: only the ROWS a
 * piece's descriptors read are excluded, so the build takes its write set from the rest of the plane.
 * THIS CASE FAILS ON THE PRE-17.12. TREE: the take is refused, free and parked are 0, and the build
 * waits out its cap and returns RAD_E_NOMEM. */
TEST(the_build_reserves_beside_a_pieces_named_rows) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/16, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/8, "s3pb", /*bell_keep=*/0, /*build_floor=*/-1, /*fill_keep=*/0,
                      /*read_threads=*/-1, /*build_wait=*/20), RAD_OK);
    std::vector<int32_t> done;
    for (int32_t b = 0; b < 16; ++b) done.push_back(b);
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    /* THE STOP'S STATE: the plane full, nothing free, nothing parked. */
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});

    /* A PIECE names half the plane -- the WARM half (blocks 8..15, the last ensured), so the build's
     * victims (the coldest) are exactly the unnamed ones. */
    CHECK_EQ(f.tier.stage_open(), int64_t{0});
    for (int32_t b = 8; b < 16; ++b) REQUIRE_EQ(f.tier.stage_protect_rows(f.tier.row_of(b), 1), int64_t{1});
    CHECK_EQ(f.tier.protected_rows(), int64_t{8});
    for (int32_t b = 8; b < 16; ++b) CHECK(f.tier.row_protected(f.tier.row_of(b)));
    for (int32_t b = 0; b < 8; ++b) CHECK(!f.tier.row_protected(f.tier.row_of(b)));

    /* THE STEP'S BUILD: four blocks this step writes, no free row, no parked row -- and it RESERVES,
     * from the live rows the piece does not read (build_from_live, never a named row). */
    const int32_t write[4] = { 40, 41, 42, 43 };
    int64_t got = -1;
    REQUIRE_EQ(f.tier.reserve_rows(write, 4, &got), RAD_OK);
    CHECK_EQ(got, int64_t{4});
    CHECK_EQ(f.tier.build_from_live.load(), int64_t{4});
    CHECK_EQ(f.tier.build_from_parked.load(), int64_t{0});
    for (int32_t b = 0; b < 4; ++b) CHECK_EQ(f.tier.row_of(b), int32_t{-1});   /* the four coldest */
    for (int32_t b = 4; b < 8; ++b) CHECK(f.tier.row_of(b) >= 0);
    for (int32_t b = 8; b < 16; ++b) CHECK(f.tier.row_of(b) >= 0);             /* the piece's: untouched */
    for (int32_t b : write) {
        CHECK(f.tier.row_of(b) >= 0);
        CHECK_EQ(f.tier.kind_of(b), (uint8_t)KVRowKind::Reserved);
    }
    /* Every named row survived, and no site had to refuse anything (the take skipped around them). */
    CHECK_EQ(f.tier.stage_named_lowered.load(), int64_t{0});
    CHECK_EQ(f.tier.stage_prot_refused.load(), int64_t{0});
    CHECK(f.tier.report().find("piece rows lowered 0 (must be 0)") != std::string::npos);

    /* The rows that did NOT move still serve their blocks' own bytes, every layer (the take's
     * write-on-eviction put the four lowered blocks' extents in the store first, so they are one
     * CRC-checked re-fetch each -- a cache event, never a data-path change). */
    for (int32_t b = 4; b < 8; ++b) CHECK_EQ(f.mismatch(b), int64_t{0});
    for (int32_t b = 8; b < 16; ++b) CHECK_EQ(f.mismatch(b), int64_t{0});

    /* THE RELEASE: the piece's rows join the plane again (a later floor may take them). */
    f.tier.stage_hold(0);
    CHECK_EQ(f.tier.protected_rows(), int64_t{0});
    f.tier.stage_close();
}

/* ====== (31) A PIECE'S NAMED ROW IS NEVER LOWERED OR RE-SCATTERED, AND THE REST OF THE PLANE IS ===== */
/* THE INVARIANT, AT EVERY HOST-INVOKABLE SITE. While a piece names rows, no lowering path may take one
 * (the pass-time floor, the per-commit form, the LRU the policy and the fill walk) and no taker may
 * hand one to a host fill (choose_row and the margins, the park lists, evict); the rows the piece does
 * NOT name are lowered exactly as usual, so this case cannot pass by the sites being inert -- and after
 * the release the same calls take the rows they refused. THIS CASE FAILS IF THE PROTECTION IS REMOVED:
 * the floor would then lower block 0's row (it is the coldest) and the per-commit form six more. */
TEST(a_pieces_named_rows_are_never_lowered_and_the_rest_of_the_plane_is) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/16, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/8, "s3pn", /*bell_keep=*/0, /*build_floor=*/-1, /*fill_keep=*/0), RAD_OK);
    std::vector<int32_t> done;
    for (int32_t b = 0; b < 16; ++b) done.push_back(b);
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});

    /* THE PASS-TIME FLOOR (min(4,096, rows / 8) = 2): the EIGHT COLDEST rows are named, so it lowers
     * exactly the next two -- blocks 8 and 9 -- and not one named row. */
    CHECK_EQ(f.tier.stage_open(), int64_t{0});
    for (int32_t b = 0; b < 8; ++b) REQUIRE_EQ(f.tier.stage_protect_rows(f.tier.row_of(b), 1), int64_t{1});
    const int64_t ev0 = f.tier.cache_evictions.load();
    const int64_t sf0 = f.tier.stage_freed.load();
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{2});
    CHECK_EQ(f.tier.cache_evictions.load(), ev0 + 2);
    CHECK_EQ(f.tier.stage_freed.load(), sf0 + 2);
    CHECK_EQ(f.tier.free_rows(), int64_t{2});
    for (int32_t b = 0; b < 8; ++b) CHECK(f.tier.row_of(b) >= 0);    /* named: kept */
    CHECK_EQ(f.tier.row_of(8), int32_t{-1});                          /* the floor's own victims */
    CHECK_EQ(f.tier.row_of(9), int32_t{-1});

    /* THE PER-COMMIT FORM with the WHOLE live plane named: the reserve is 8, free is 2, and the six
     * it wants are all a piece's rows -- nothing is lowered, one denial is counted, free stays 2. */
    f.tier.stage_close();
    CHECK(!f.tier.stage_pass());
    for (int32_t b = 10; b < 16; ++b) REQUIRE_EQ(f.tier.stage_protect_rows(f.tier.row_of(b), 1), int64_t{1});
    CHECK_EQ(f.tier.protected_rows(), int64_t{14});   /* blocks 0..7 and 10..15: every live row */
    const int64_t ev1 = f.tier.cache_evictions.load();
    const int64_t denied0 = report_floor_denied(f.tier.report());
    REQUIRE(denied0 >= 0);
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{0});
    CHECK_EQ(f.tier.free_rows(), int64_t{2});
    CHECK_EQ(f.tier.cache_evictions.load(), ev1);
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});
    CHECK_EQ(report_floor_denied(f.tier.report()), denied0 + 1);
    for (int32_t b = 0; b < 8; ++b) CHECK(f.tier.row_of(b) >= 0);
    for (int32_t b = 10; b < 16; ++b) CHECK(f.tier.row_of(b) >= 0);

    /* EVICT IS A CALLER'S STATEMENT, AND IT IS REFUSED FOR A NAMED ROW (the caller's later call
     * succeeds once the piece has landed). block_protected() is HOW THE CALLER KNOWS THAT: RAD_E_STATE
     * alone is also a pinned row's answer, and only this says "a piece holds it -- retry when it
     * lands" (the review's finding 13). */
    CHECK_EQ(f.tier.evict(3), RAD_E_STATE);
    CHECK(f.tier.row_of(3) >= 0);
    CHECK(f.tier.block_protected(3));
    CHECK(!f.tier.block_protected(8));   /* block 8 lost its row: nothing to protect */
    /* The host-fill pools never hand a named row out: nothing was refused there, because nothing put
     * one in them (the invariant these counters police). */
    CHECK_EQ(f.tier.stage_prot_refused.load(), int64_t{1});   /* only evict()'s refusal */
    CHECK_EQ(f.tier.stage_named_lowered.load(), int64_t{0});

    /* THE RELEASE: the whole set goes, the per-commit form takes its six, and the named rows are
     * ordinary rows again. */
    f.tier.stage_hold(0);
    CHECK_EQ(f.tier.protected_rows(), int64_t{0});
    CHECK(!f.tier.block_protected(3));   /* the piece has landed: the caller's retry may proceed */
    CHECK_EQ(f.tier.maintain_reserve(), int64_t{6});
    CHECK_EQ(f.tier.parked_rows(), int64_t{6});
    CHECK_EQ(f.tier.free_rows(), int64_t{2});
    CHECK_EQ(f.tier.cache_evictions.load(), ev1 + 6);
    CHECK(f.tier.report().find("piece rows lowered 0 (must be 0)") != std::string::npos);
}

/* ===== (32) REGISTRATION IS BY BLOCK: a row re-scattered under the walk is refused, not copied ===== */
/* THE FINDING (adversarial review, 17.12., finding 2). The fill reads rowmap[block] and then builds the
 * descriptor; it holds no lock between that read and the registration, and the step's build runs on
 * the scheduler's thread and can lower and re-scatter the row in that window. A set keyed on the row
 * index alone would name the ROW and miss that it now holds another block's bytes -- the descriptor
 * would copy the wrong bytes, silently. THE FIX: the fill registers by block (stage_protect_run) and
 * the tier verifies row_map_[first_block + k] == first_row + k for every row of the run; a mismatch
 * names NOTHING and answers -1, and the fill fails by name. This case states the tier's half. */
TEST(a_registration_by_block_refuses_a_rescattered_row) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3pr"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    /* The free pool hands rows out lowest first: block b's row is row b. That is exactly the shape a
     * MERGED descriptor has (the walk's merge only joins consecutive blocks on consecutive rows). */
    for (int32_t b : done) CHECK_EQ(f.tier.row_of(b), b);
    CHECK_EQ(f.tier.stage_open(), int64_t{0});

    /* A MERGED RUN, BY BLOCK: blocks 2..4 are rows 2..4. Named whole, and a repeat names nothing. */
    CHECK_EQ(f.tier.stage_protect_run(2, 2, 3), int64_t{3});
    CHECK_EQ(f.tier.protected_rows(), int64_t{3});
    for (int32_t r = 2; r <= 4; ++r) CHECK(f.tier.row_protected(r));
    CHECK_EQ(f.tier.stage_protect_run(2, 2, 3), int64_t{0});
    CHECK_EQ(f.tier.protected_rows(), int64_t{3});

    /* THE DANGEROUS CASE THE ROW INDEX ALONE CANNOT SEE: block 5 does not map to row 2. Refused
     * whole, nothing named, the must-be-0 counter moves. */
    CHECK_EQ(f.tier.stage_protect_run(5, 2, 1), int64_t{-1});
    CHECK_EQ(f.tier.protected_rows(), int64_t{3});
    CHECK_EQ(f.tier.stage_prot_stale.load(), int64_t{1});
    CHECK(!f.tier.row_protected(5));
    CHECK(f.tier.report().find("1 stale registration(s) (must be 0)") != std::string::npos);

    /* AND THE CHECK IS PER ROW, NOT ONLY ON THE FIRST: block 6 is evicted (its row goes free), so the
     * run blocks 5..7 -> rows 5..7 breaks at its SECOND row. Not even row 5 (which still holds its
     * block) is named: the verification is all-or-nothing, so a refused run leaves no partial set. */
    REQUIRE_EQ(f.tier.evict(6), RAD_OK);
    CHECK_EQ(f.tier.row_of(6), int32_t{-1});
    CHECK_EQ(f.tier.stage_protect_run(5, 5, 3), int64_t{-1});
    CHECK_EQ(f.tier.stage_prot_stale.load(), int64_t{2});
    CHECK(!f.tier.row_protected(5));
    CHECK(!f.tier.row_protected(7));
    CHECK_EQ(f.tier.protected_rows(), int64_t{3});
    CHECK(f.tier.report().find("2 stale registration(s) (must be 0)") != std::string::npos);

    /* THE RELEASE clears exactly what the valid run named. */
    f.tier.stage_hold(0);
    CHECK_EQ(f.tier.protected_rows(), int64_t{0});
    for (int32_t r = 2; r <= 4; ++r) CHECK(!f.tier.row_protected(r));
    f.tier.stage_close();
}

/* ===== (33) A FREED ID UNDER A PIECE IS RETIRED AND HELD OUT OF EVERY POOL UNTIL THE RELEASE ====== */
/* THE FINDING (review, finding 8). Under NOMIRROR a free is deferred one commit, and its apply calls
 * forget_row (the row goes to the retiring list, not the free pool). If a piece names that row, the
 * release must KEEP it (the free pool is where a host fill would re-scatter it) and free it exactly
 * once, at the release. The case also states the invariant the review asked be written down: while a
 * piece holds a retired row, free + parked + live is rows - 1 -- the row is in NEITHER pool and holds
 * no block, so the usual "free + parked + live == rows" identity does not hold here, by design. */
TEST(a_freed_id_under_a_piece_is_held_out_of_every_pool_until_the_release) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3fr"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});

    /* A piece names block 3's row, then the id is freed. THE FREE IS DEFERRED (NOMIRROR): the row
     * survives THIS commit and its apply lands the next one -- so the case must drive a commit. */
    CHECK_EQ(f.tier.stage_open(), int64_t{0});
    const int32_t r3 = f.tier.row_of(3);
    REQUIRE(r3 >= 0);
    REQUIRE_EQ(f.tier.stage_protect_rows(r3, 1), int64_t{1});
    REQUIRE_EQ(f.tier.forget_block(3), RAD_OK);
    CHECK_EQ(f.tier.row_of(3), r3);                 /* the deferral: the id's row is still published */
    CHECK(f.tier.row_protected(r3));

    /* THE FIRST COMMIT: the free it recorded is applied at the NEXT one (the one-commit window), and
     * this commit's own reserve parks four other rows. The id's row is still published and named. */
    REQUIRE_EQ(f.complete({}), RAD_OK);
    CHECK_EQ(f.tier.deferred_frees(), int64_t{1});  /* recorded, not yet applied */
    CHECK_EQ(f.tier.row_of(3), r3);
    CHECK(f.tier.row_protected(r3));
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{4});     /* the commit's own reserve, for the build */

    /* THE COMMIT THE FREE WAITS FOR: its apply retires the row (forget_row) and the release hands the
     * four parks back. The retired row is in commit_retiring_, in neither free nor parked. */
    REQUIRE_EQ(f.complete({}), RAD_OK);
    CHECK_EQ(f.tier.deferred_frees(), int64_t{0});  /* the apply landed */
    CHECK_EQ(f.tier.row_of(3), int32_t{-1});
    CHECK(f.tier.row_protected(r3));
    CHECK_EQ(f.tier.free_rows(), int64_t{4});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});
    int64_t live = 0;
    for (int32_t b : done) live += f.tier.row_of(b) >= 0 ? 1 : 0;
    CHECK_EQ(live, int64_t{3});
    /* THE INVARIANT, STATED (finding 8): the retired row is held out of every pool, so the identity
     * free + parked + live == rows does NOT hold while the piece holds it -- it is rows - 1. */
    CHECK_EQ(f.tier.free_rows() + f.tier.parked_rows() + live, int64_t{7});

    /* THE NEXT COMMIT'S RELEASE MEETS IT AND KEEPS IT (counted), so it cannot reach a host fill. */
    REQUIRE_EQ(f.complete({}), RAD_OK);
    CHECK_EQ(f.tier.stage_park_kept.load(), int64_t{1});
    CHECK_EQ(f.tier.protected_rows(), int64_t{1});
    CHECK_EQ(f.tier.free_rows(), int64_t{4});
    CHECK(f.tier.row_protected(r3));

    /* THE RELEASE FREES IT EXACTLY ONCE -- and a further commit does not free it again. */
    f.tier.stage_hold(0);
    CHECK(!f.tier.row_protected(r3));
    CHECK_EQ(f.tier.protected_rows(), int64_t{0});
    REQUIRE_EQ(f.complete({}), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{5});
    CHECK_EQ(f.tier.stage_park_kept.load(), int64_t{1});
    REQUIRE_EQ(f.complete({}), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{5});
    CHECK_EQ(f.tier.free_rows() + f.tier.parked_rows() + live, int64_t{8});
    f.tier.stage_close();
}

/* ===== (34) A WRITE SET THAT MEETS A PIECE'S NAMED ROW IS A DEFINED STATE (prot overlap) ========= */
/* THE ADJUDICATION (17.12.; the review's finding 12 read the shape as impossible). reserve_rows' RE-ARM
 * path takes an id whose row is already published, and a built-but-uncopied piece can name that row.
 * The finding made it a MUST-BE-0 tripwire; the code says it is the ORDINARY shape: the step's write
 * set is the blocks its tokens land in -- a sequence's CURRENT (partial) block, which keeps its row
 * across steps -- and the fill's staged runs are built from the same sequences' block tables, whose
 * last id is that very block. The build also runs before its own step's fill, and a fill's set
 * outlives its step to the next boundary, so a piece of the PREVIOUS pass still names the row here.
 * Nothing depends on the order of the two launches: the row is the block's own bytes before and after
 * this step's store (the store writes exactly the positions the step's tokens occupy, and a staged
 * pass re-writes those bytes into the stage at identity), so the re-arm is the correct act -- pin the
 * row for the step, publish its epoch, count the overlap -- and a refused step would fail a prefill
 * chunk that continues its own staged block.
 *
 * The count's meaning is the second half: `*reserved` is the rows the call HANDED OUT (a new claim
 * from the free, parked or live pools), so a re-arm reports 0 in every shape and its own evidence is
 * rearm_pinned (the call newly pinned the id's row) -- never a claim it did not make. */
TEST(a_write_that_meets_a_pieces_named_row_is_a_defined_state) {
    /* (A) THE SERVED SHAPE: A STEP'S TAIL, STAGED BY ITS OWN PIECE, CONTINUED BY THE NEXT STEP. */
    {
        Fixture f;
        REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                          /*reserve=*/4, "s3po"), RAD_OK);
        const int32_t w[1] = { 3 };
        int64_t got = -1;
        /* step N's build: a NEW claim (the row comes from the free pool), as every step's first
         * touch of a block does. */
        REQUIRE_EQ(f.tier.reserve_rows(w, 1, &got), RAD_OK);
        CHECK_EQ(got, int64_t{1});
        CHECK_EQ(f.tier.rows_reserved.load(), int64_t{1});
        const int32_t r3 = f.tier.row_of(3);
        REQUIRE(r3 >= 0);
        CHECK_EQ(f.tier.kind_of(3), (uint8_t)KVRowKind::Reserved);
        REQUIRE_EQ(f.tier.pinned_rows(), int64_t{1});
        /* ...and the step's own fill names that row: the walk stages block 3 (it is in the
         * sequence's table) and the block has a row, so its descriptor names it -- exactly what
         * stage.cpp's walk does, whatever mode it runs in. */
        REQUIRE_EQ(f.tier.stage_protect_rows(r3, 1), int64_t{1});
        /* The commit completes nothing (the tail continues) and does NOT unpin the tail's row. */
        REQUIRE_EQ(f.complete({}), RAD_OK);
        CHECK_EQ(f.tier.row_of(3), r3);
        CHECK_EQ(f.tier.kind_of(3), (uint8_t)KVRowKind::Reserved);
        CHECK_EQ(f.tier.pinned_rows(), int64_t{1});

        /* step N+1's build: the same block, the same row -- and the piece of the step before still
         * names it (its set is released at the next boundary / the next fill's sync). */
        CHECK(f.tier.row_protected(r3));
        got = -1;
        CHECK_EQ(f.tier.reserve_rows(w, 1, &got), RAD_OK);   /* NOT a refused step */
        CHECK_EQ(got, int64_t{0});                           /* a re-arm hands out no row */
        CHECK_EQ(f.tier.rows_reserved.load(), int64_t{1});   /* and claims none */
        CHECK_EQ(f.tier.rearm_pinned.load(), int64_t{0});    /* the tail's row was already pinned */
        CHECK_EQ(f.tier.stage_prot_overlap.load(), int64_t{1});
        CHECK_EQ(f.tier.row_of(3), r3);
        CHECK_EQ(f.tier.kind_of(3), (uint8_t)KVRowKind::Reserved);
        CHECK_EQ(f.tier.pinned_rows(), int64_t{1});
        CHECK(f.tier.row_protected(r3));                     /* the piece's own set is untouched */
        CHECK(f.tier.report().find("1 build/piece overlap(s) (defined: the written tail a piece "
                                   "stages)") != std::string::npos);

        /* THE RELEASE (the fill's host proof): the row is no longer named, and the step's pin -- the
         * claim a NEW row would carry -- is what keeps it out of every taker. */
        f.tier.stage_hold(0);
        CHECK(!f.tier.row_protected(r3));
        CHECK_EQ(f.tier.evict(3), RAD_E_STATE);
        CHECK_EQ(f.tier.row_of(3), r3);
        got = -1;
        CHECK_EQ(f.tier.reserve_rows(w, 1, &got), RAD_OK);
        CHECK_EQ(got, int64_t{0});
        CHECK_EQ(f.tier.stage_prot_overlap.load(), int64_t{1});   /* nothing overlapped any more */
        CHECK_EQ(f.tier.rearm_pinned.load(), int64_t{0});
        f.tier.stage_close();
    }
    /* (B) THE SHAPE THE OLD EXPECTATION WAS WRITTEN FOR: AN UNPINNED PUBLISHED ROW UNDER A PIECE. The
     * re-arm newly pins it (rearm_pinned), and `*reserved` is still 0 -- the call handed out no row,
     * it took back the one the id already had. */
    {
        Fixture g;
        REQUIRE_EQ(g.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                          /*reserve=*/4, "s3po2"), RAD_OK);
        const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
        REQUIRE_EQ(g.complete(done), RAD_OK);
        for (int32_t b : done) REQUIRE_EQ(g.tier.ensure(b), RAD_OK);
        CHECK_EQ(g.tier.free_rows(), int64_t{0});
        const int32_t r3 = g.tier.row_of(3);
        REQUIRE(r3 >= 0);
        CHECK_EQ(g.tier.kind_of(3), (uint8_t)KVRowKind::Selected);
        REQUIRE_EQ(g.tier.stage_protect_rows(r3, 1), int64_t{1});

        const int32_t w[1] = { 3 };
        int64_t got = -1;
        CHECK_EQ(g.tier.reserve_rows(w, 1, &got), RAD_OK);
        CHECK_EQ(got, int64_t{0});                            /* a RE-ARM, not a claim */
        CHECK_EQ(g.tier.rows_reserved.load(), int64_t{0});
        CHECK_EQ(g.tier.rearm_pinned.load(), int64_t{1});      /* the arming the call DID do */
        CHECK_EQ(g.tier.stage_prot_overlap.load(), int64_t{1});
        CHECK_EQ(g.tier.row_of(3), r3);
        CHECK_EQ(g.tier.kind_of(3), (uint8_t)KVRowKind::Reserved);
        CHECK_EQ(g.tier.pinned_rows(), int64_t{1});
        CHECK(g.tier.row_protected(r3));
        /* and the step's claim is real: a second call is a re-arm of a row that is already the
         * step's, so no new pin (rearm_pinned stays 1). THE OVERLAP IS COUNTED AGAIN, though: the
         * counter counts re-arms, not blocks (kvnvmetier.h: "One a re-arm, so a write set that names
         * a block twice counts it twice"), so the same named row re-armed twice reads 2. */
        got = -1;
        CHECK_EQ(g.tier.reserve_rows(w, 1, &got), RAD_OK);
        CHECK_EQ(got, int64_t{0});
        CHECK_EQ(g.tier.rearm_pinned.load(), int64_t{1});
        CHECK_EQ(g.tier.stage_prot_overlap.load(), int64_t{2});
        g.tier.stage_close();
    }
}

/* ===== (35) THE PIECE'S ROW CAP BOUNDS THE SET AND LEAVES THE BUILD ITS ROOM ==================== */
/* THE FINDING (review, finding 1). Nothing limited how many rows one piece names; at the gate's shape
 * (196,640 rows, all hits, no miss) the last piece named essentially the whole plane and the build
 * again had no unprotected row -- the exclusion list's own goal undone. The walk now stops at
 * stage_piece_row_cap(plane_rows); the rows beyond go to the NEXT piece (naming them later, never
 * leaving them unprotected). This case states the predicate at the gate's own scale and the property
 * it buys on the miniature plane the tier can host: a piece naming the cap's rows leaves exactly the
 * room the build needs. (The fill's USE of the cap is card-verified -- this binary has no DMA queue,
 * exactly as case 23a states for the piece loop.) */
TEST(a_pieces_row_cap_leaves_the_build_its_room) {
    /* THE GATE'S PLANE (the 17.12. card gate: 196,640 rows): the cap leaves 4 x kStageTake rows out of
     * every piece -- the fill's next take, the step's 1,024-block write set and the doorbell's and the
     * fill's margins, which the commit parks for the build from the same unprotected rows. */
    const int64_t gate_rows = 196640;
    const int64_t gate_cap = stage_piece_row_cap(gate_rows);
    CHECK(gate_cap > 0 && gate_cap < gate_rows);
    CHECK(gate_rows - gate_cap >= 4 * 4096);
    CHECK_EQ(gate_cap, gate_rows - 4 * 4096);
    /* The ordinary planes: the same room, and the warm path (a layer smaller than the cap) unchanged. */
    CHECK_EQ(stage_piece_row_cap(282624), int64_t{282624 - 16384});
    CHECK_EQ(stage_piece_row_cap(131072), int64_t{131072 - 16384});
    /* A miniature plane keeps an eighth out of the piece, and always builds a piece. */
    CHECK_EQ(stage_piece_row_cap(8), int64_t{7});
    CHECK_EQ(stage_piece_row_cap(16), int64_t{14});
    CHECK_EQ(stage_piece_row_cap(1), int64_t{1});
    CHECK_EQ(stage_piece_row_cap(0), int64_t{0});

    /* THE PROPERTY, ON THE MINIATURE: a piece naming the cap's rows leaves the room the cap promises,
     * and the step's build takes from it -- the take the gate's extreme cell could not get. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "s3cap"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.stage_open(), int64_t{0});
    const int64_t cap = stage_piece_row_cap(8);   /* 7 of 8 rows: the room is this plane's eighth */
    for (int64_t r = 0; r < cap; ++r) REQUIRE_EQ(f.tier.stage_protect_rows((int32_t)r, 1), int64_t{1});
    CHECK_EQ(f.tier.protected_rows(), cap);
    const int32_t w[1] = { 40 };
    int64_t got = 0;
    REQUIRE_EQ(f.tier.reserve_rows(w, 1, &got), RAD_OK);
    CHECK_EQ(got, int64_t{1});
    CHECK_EQ(f.tier.build_from_live.load(), int64_t{1});
    CHECK(f.tier.row_of(40) >= 0);
    CHECK_EQ(f.tier.stage_named_lowered.load(), int64_t{0});
    CHECK_EQ(f.tier.stage_prot_refused.load(), int64_t{0});
    f.tier.stage_hold(0);
    f.tier.stage_close();
}

/* ---- (25) F8: the build still takes a row the COMMIT ITSELF parked (the carve-out's host guard) */
/* The commit's own reserve is parked inside complete_blocks and released only by the NEXT one, so a
 * build that runs before it finds the pool full (free 0) and must still be given rows: without the
 * carve-out it falls to the staged/live take (build_from_live == 4) or fails by name -- the 13.12.
 * AgentX "N block(s) this step writes have no row" wall. */
TEST(the_build_still_takes_a_row_the_commit_itself_parked) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "ko"), RAD_OK);
    const std::vector<int32_t> done = { 0, 1, 2, 3, 4, 5, 6, 7 };
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});

    /* THE COMMIT'S OWN RESERVE: complete({0,1,2,3}) ends with maintain_reserve() inside the commit,
     * so the four rows it lowers are the COMMIT's parks (commit_parked_), held to the next commit. */
    const std::vector<int32_t> fin = { 0, 1, 2, 3 };
    REQUIRE_EQ(f.complete(fin), RAD_OK);
    CHECK_EQ(f.tier.parked_rows(), int64_t{4});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.park_held.load(), int64_t{4});

    /* THE BUILD (the step's own written blocks): no free row anywhere, and it still succeeds -- from
     * the commit's parks, which lose the entries they give. */
    const int32_t write1[4] = { 8, 9, 10, 11 };
    int64_t got = -1;
    REQUIRE_EQ(f.tier.reserve_rows(write1, 4, &got), RAD_OK);
    CHECK_EQ(got, int64_t{4});
    CHECK_EQ(f.tier.build_from_parked.load(), int64_t{4});
    CHECK_EQ(f.tier.build_from_live.load(), int64_t{0});   /* the live take: not a row came from it */
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    std::vector<int32_t> rows;
    for (int32_t b : { 8, 9, 10, 11 }) {
        const int32_t r = f.tier.row_of(b);
        CHECK(r >= 0);
        rows.push_back(r);
        CHECK_EQ(f.tier.kind_of(b), (uint8_t)KVRowKind::Reserved);   /* the device store's rows */
    }
    std::sort(rows.begin(), rows.end());
    CHECK(std::unique(rows.begin(), rows.end()) == rows.end());     /* no aliasing: distinct rows */
    int64_t live = 0;
    for (int32_t b = 0; b < kBlocks; ++b) live += f.tier.row_of(b) >= 0 ? 1 : 0;
    CHECK_EQ(live, int64_t{8});
    CHECK_EQ(f.tier.free_rows() + f.tier.parked_rows() + live, int64_t{8});

    /* The step completes: the build's rows are final and unpinned, and no row is freed twice (the
     * taken entries left the commit's list, so the commit cannot free them; its next reserve goes to
     * its own list again and the plane's accounting still closes). */
    const std::vector<int32_t> write1_done = { 8, 9, 10, 11 };
    REQUIRE_EQ(f.complete(write1_done), RAD_OK);
    for (int32_t b : { 8, 9, 10, 11 }) CHECK(f.tier.is_final(b));
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});
    live = 0;
    for (int32_t b = 0; b < kBlocks; ++b) live += f.tier.row_of(b) >= 0 ? 1 : 0;
    CHECK_EQ(f.tier.free_rows() + f.tier.parked_rows() + live, int64_t{8});
}

/* ------------- (25) a non-final block on the doorbell is the invariant violation it is */
TEST(a_doorbell_entry_for_a_non_final_block_counts_not_final) {
    /* The kernel never rings a block whose bytes are not final, so an entry naming one is the tier's
     * invariant violation -- counted as such on BOTH service paths (the sequential pass's bell_fetch
     * and the pooled pass's first phase), not only folded into the generic refusal. */
    int64_t nf[2] = { -1, -1 }, refused[2] = { -1, -1 }, absent[2] = { -1, -1 };
    for (int c = 0; c < 2; ++c) {
        Fixture f;
        REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                          /*reserve=*/2, c ? "nf4" : "nf0", /*bell_keep=*/0, /*build_floor=*/-1,
                          /*fill_keep=*/0, /*read_threads=*/c ? 4 : 0), RAD_OK);
        REQUIRE(f.tier.bell_armed());
        BellView bell(f.tier);
        bell.ring(0, 6);   /* block 6 was never completed: not final, no extent */
        CHECK_EQ(f.tier.bell_service(), int64_t{1});
        CHECK(bell.answered(0));
        CHECK_EQ(bell.answer(0), int32_t{-1});
        nf[c]      = f.tier.not_final.load();
        refused[c] = f.tier.bell_refused.load();
        absent[c]  = f.tier.absent.load();
        CHECK_EQ(nf[c], int64_t{1});
        CHECK_EQ(refused[c], int64_t{1});
        CHECK_EQ(absent[c], int64_t{0});
        CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
        CHECK_EQ(f.tier.bell_fetches.load(), int64_t{0});
    }
    CHECK_EQ(nf[0], nf[1]);            /* the pooled pass and the sequential one agree number for number */
    CHECK_EQ(refused[0], refused[1]);
    CHECK_EQ(absent[0], absent[1]);
}

/* ---------- (26) an entry unanswered past the kernel's spin bound is counted, once a streak */
TEST(an_unanswered_doorbell_entry_counts_one_timeout_past_the_bound) {
    /* The in-flight-write retry leaves the entry PENDING, so the pass answers nothing and the kernel
     * spins: an age past the kernel's own bound is the one timeout this side can prove while the
     * service still passes. Counted once a streak (a slot re-rung with no answer carries the same req,
     * so a later streak is an undercount, never a second count), and never under the served bound. */
    int64_t to[2] = { -1, -1 }, retries[2] = { -1, -1 };
    for (int c = 0; c < 2; ++c) {
        Fixture f;
        REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                          /*reserve=*/2, c ? "to4" : "to0", /*bell_keep=*/0, /*build_floor=*/-1,
                          /*fill_keep=*/0, /*read_threads=*/c ? 4 : 0), RAD_OK);
        REQUIRE(f.tier.bell_armed());
        resident_but_unpublished(f, 6, uint64_t{6606});
        REQUIRE(f.tier.store().extent_of(6) >= 0);
        BellView bell(f.tier);
        bell.ring(0, 6);
        /* A 0 bound: the second pass has aged the entry by at least nothing. */
        f.tier.set_bell_timeout_ns(0);
        CHECK_EQ(f.tier.bell_service(), int64_t{0});          /* pass 1: a retry, the entry stays pending */
        CHECK_EQ(f.tier.bell_retries.load(), int64_t{1});
        CHECK_EQ(f.tier.bell_timeouts.load(), int64_t{0});
        CHECK(!bell.answered(0));
        CHECK_EQ(f.tier.bell_service(), int64_t{0});          /* pass 2: the streak passes the bound */
        CHECK_EQ(f.tier.bell_timeouts.load(), int64_t{1});
        CHECK_EQ(f.tier.bell_service(), int64_t{0});          /* pass 3: once a streak, not a third time */
        CHECK_EQ(f.tier.bell_timeouts.load(), int64_t{1});
        CHECK_EQ(f.tier.bell_refused.load(), int64_t{0});     /* a retry is not a refusal */
        CHECK(!bell.answered(0));
        to[c]      = f.tier.bell_timeouts.load();
        retries[c] = f.tier.bell_retries.load();

        /* THE CONTROL: the same three passes under the default 2 s bound never count. */
        Fixture g;
        REQUIRE_EQ(g.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                          /*reserve=*/2, c ? "to5" : "to2", /*bell_keep=*/0, /*build_floor=*/-1,
                          /*fill_keep=*/0, /*read_threads=*/c ? 4 : 0), RAD_OK);
        resident_but_unpublished(g, 6, uint64_t{6607});
        BellView gb(g.tier);
        gb.ring(0, 6);
        for (int p = 0; p < 3; ++p) CHECK_EQ(g.tier.bell_service(), int64_t{0});
        CHECK_EQ(g.tier.bell_timeouts.load(), int64_t{0});
        CHECK_EQ(g.tier.bell_retries.load(), int64_t{3});
        CHECK(!gb.answered(0));
    }
    CHECK_EQ(to[0], to[1]);
    CHECK_EQ(retries[0], retries[1]);
}

/* -------- (27) at the failure instant an unanswered entry is PENDING, a refusal is not */
TEST(an_unanswered_entry_is_visible_as_pending_not_refused) {
    /* bell_timeouts is written only by the pass that found the entry, so a stopped service thread
     * leaves no trace in it: bell_pending() is what a step failure reads -- a refusal answered FAILED
     * leaves 0, a spin latch leaves the unanswered entries. */
    for (int c = 0; c < 2; ++c) {
        Fixture f;
        REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                          /*reserve=*/2, c ? "pend4" : "pend0", /*bell_keep=*/0, /*build_floor=*/-1,
                          /*fill_keep=*/0, /*read_threads=*/c ? 4 : 0), RAD_OK);
        REQUIRE(f.tier.bell_armed());
        const int32_t seven[1] = { 7 };
        REQUIRE_EQ(f.tier.note_complete(seven, 1), RAD_OK);   /* final, no extent: the absent refusal */
        resident_but_unpublished(f, 6, uint64_t{6606});      /* final, extent resident: the retry */
        BellView bell(f.tier);
        bell.ring(0, 6);
        bell.ring(1, 7);
        CHECK_EQ(f.tier.bell_service(), int64_t{1});
        CHECK_EQ(f.tier.bell_pending(), int64_t{1});          /* slot 0 is still unanswered */
        CHECK(bell.answered(1));
        CHECK_EQ(bell.answer(1), int32_t{-1});
        CHECK(!bell.answered(0));
        CHECK_EQ(f.tier.bell_refused.load(), int64_t{1});
        CHECK_EQ(f.tier.bell_retries.load(), int64_t{1});
        CHECK_EQ(f.tier.bell_timeouts.load(), int64_t{0});
    }
}

/* -------- (30) the report itself counts and ages an unanswered entry, the service never called */
TEST(a_stalled_doorbell_service_is_named_by_the_reports_own_age) {
    /* REVIEW FINDING #10's last leg: bell_timeouts is written only by bell_service, so a service
     * thread that stopped leaves it at 0 for ever and a failure has no name for the stall. The report
     * now reads the ring itself -- each slot's req/ack -- and ages an unanswered request by THIS
     * side's first sighting (bell_rep_req_/bell_rep_ns_), never by the service's peek. The clock can
     * only start at that first sighting (the ring carries no timestamp and the kernel is its writer),
     * so the exact, checkable claims are: the count is exact with no pass; the age is 0 on the pass
     * that first sees a request and grows afterwards; the printed line carries both; the timeout
     * counter does not move; and an ack (or the slot's next req) ends the age. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/2, "bu", /*bell_keep=*/0, /*build_floor=*/-1, /*fill_keep=*/0,
                      /*read_threads=*/0), RAD_OK);
    REQUIRE(f.tier.bell_armed());
    resident_but_unpublished(f, 6, uint64_t{6606});
    BellView bell(f.tier);
    bell.ring(0, 6);
    /* THE BOUND the age is read against is the tier's settable one (5 ms here). */
    f.tier.set_bell_timeout_ns(5000000);

    int64_t oldest = -1;
    CHECK_EQ(f.tier.bell_unanswered(&oldest), int64_t{1});
    CHECK_EQ(oldest, int64_t{0});                     /* the first sighting starts the clock */
    CHECK_EQ(f.tier.bell_pending(), int64_t{1});      /* the counting read is the same read */
    const std::string r1 = f.tier.report();
    CHECK(r1.find("bell unanswered 1, oldest ") != std::string::npos);
    CHECK(r1.find("(bound 5 ms)") != std::string::npos);
    CHECK_EQ(f.tier.bell_timeouts.load(), int64_t{0});   /* the service has NOT run (it cannot count) */

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK_EQ(f.tier.bell_unanswered(&oldest), int64_t{1});
    CHECK(oldest >= 5);                                /* past the settable bound, no pass anywhere */
    CHECK_EQ(f.tier.bell_timeouts.load(), int64_t{0}); /* still: only the pass writes that one */
    CHECK(!bell.answered(0));

    /* THE PRINTED AGE is the same number, parsed from the line ("bell unanswered 1, oldest N ms"). */
    const std::string r2 = f.tier.report();
    const std::string tag = "bell unanswered 1, oldest ";
    const size_t at = r2.find(tag);
    REQUIRE(at != std::string::npos);
    CHECK(std::atoll(r2.c_str() + at + tag.size()) >= 5);
    CHECK_EQ(f.tier.bell_timeouts.load(), int64_t{0});

    /* TWO unanswered entries: the count is the ring's, the age the OLDEST of them (slot 0's, not the
     * just-rung slot 1's). */
    bell.ring(1, 7);
    int64_t two_oldest = 0;
    CHECK_EQ(f.tier.bell_unanswered(&two_oldest), int64_t{2});
    CHECK(two_oldest >= 5);

    /* ANSWERED, a request's age ends -- the stamp is the REQUEST's, not the slot's: the fresh
     * slot 1's request is answered (its age was 0 and ends), leaving only slot 0's old request
     * counted and aged. */
    bell.ent(1)[2] = bell.ent(1)[1];                   /* the service's ack of the fresh request */
    int64_t one_oldest = -1;
    CHECK_EQ(f.tier.bell_unanswered(&one_oldest), int64_t{1});
    CHECK(one_oldest >= 5);
    bell.ent(0)[2] = bell.ent(0)[1];
    int64_t none_left = -1, cleared = -1;
    CHECK_EQ(f.tier.bell_unanswered(&none_left), int64_t{0});
    CHECK_EQ(none_left, int64_t{0});
    CHECK_EQ(f.tier.bell_pending(), int64_t{0});
    /* The same slot's NEXT request is a new clock, not the old one's: it is stamped on this call. */
    bell.ring(0, 6);
    CHECK_EQ(f.tier.bell_unanswered(&cleared), int64_t{1});
    CHECK_EQ(cleared, int64_t{0});

    /* A tier with no doorbell has nothing to read: 0 and 0, never a stale age. */
    Fixture g;
    REQUIRE_EQ(g.open(/*rows=*/8, /*nomirror=*/false, /*wac=*/true, /*row_cache=*/false,
                      /*reserve=*/0, "bu2", /*bell_keep=*/0, /*build_floor=*/-1, /*fill_keep=*/0,
                      /*read_threads=*/0), RAD_OK);
    REQUIRE(!g.tier.bell_armed());
    int64_t none = -1;
    CHECK_EQ(g.tier.bell_unanswered(&none), int64_t{0});
    CHECK_EQ(none, int64_t{0});
}


/* ----------------- (28) the store's line states its read volume and the io_fail split */
TEST(the_store_line_prints_read_volume_and_the_io_fail_split) {
    /* 'N read(s) absent, 0 CRC refused' had no denominator; and the driver's read refusals and write
     * refusals had one counter between them. THE ORDER IS LOAD-BEARING: both extents are resident
     * before the ring file is truncated, so block 6's read is the one the driver refuses. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/false, /*wac=*/true, /*row_cache=*/false,
                      /*reserve=*/0, "s11", /*bell_keep=*/0, /*build_floor=*/-1, /*fill_keep=*/0,
                      /*read_threads=*/0), RAD_OK);
    const std::vector<int32_t> done = { 5, 6 };
    REQUIRE_EQ(f.complete(done), RAD_OK);
    REQUIRE(f.tier.store().resident(5));
    REQUIRE(f.tier.store().resident(6));
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);       /* the one successful store read */
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.store().reads.load(), int64_t{1});
    CHECK_EQ(f.tier.store().read_bytes.load(), int64_t{6144});
    CHECK_EQ(f.tier.store().bounced.load(), int64_t{0});
    const std::string r1 = f.tier.report();
    CHECK(r1.find("1 read(s) served") != std::string::npos);
    CHECK(r1.find("0 read failure(s)") != std::string::npos);
    CHECK(r1.find("CRC refused") != std::string::npos);
    CHECK(r1.find("nvme kv tier store:") != std::string::npos);

    REQUIRE_EQ(::truncate(f.path.c_str(), 0), 0);
    fetched = -1;
    REQUIRE_EQ(f.tier.ensure(6, &fetched), RAD_E_IO);
    CHECK_EQ(f.tier.io_fail.load(), int64_t{1});
    CHECK_EQ(f.tier.io_fail_write.load(), int64_t{0});
    CHECK_EQ(f.tier.store().read_io_fail.load(), int64_t{1});
    CHECK_EQ(f.tier.store().reads.load(), int64_t{1});
    const std::string r2 = f.tier.report();
    CHECK(r2.find("1 read failure(s)") != std::string::npos);
    CHECK(r2.find("io_fail 1 (a read)") != std::string::npos);
    CHECK(r2.find("write io_fail 0") != std::string::npos);
}

/* ------------------------ (29) every tier report line names its own store file */
TEST(every_tier_report_line_names_its_store_path) {
    /* Each rank opens its own ring file and the group's name is not reachable at the tier's layer, so
     * the path is the tier's only identity -- printed after each line's label, so the label's own
     * literal (and the assertions that find it) stay intact. */
    Fixture a, b;
    REQUIRE_EQ(a.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/2, "idA", /*bell_keep=*/0, /*build_floor=*/-1, /*fill_keep=*/0,
                      /*read_threads=*/0), RAD_OK);
    REQUIRE_EQ(b.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/2, "idB", /*bell_keep=*/0, /*build_floor=*/-1, /*fill_keep=*/0,
                      /*read_threads=*/0), RAD_OK);
    const std::string ra = a.tier.report();
    const std::string rb = b.tier.report();
    const std::string pa = "[" + a.path + "]", pb = "[" + b.path + "]";

    CHECK_EQ(ra.compare(0, ("nvme kv tier: " + pa).size(), "nvme kv tier: " + pa), 0);
    /* `row pool: ` is the line the AUDIT #8 fix added (g6) and the review found without the path
     * (finding #10's identity leg): it is named here so a regression of THAT line alone fails. */
    for (const char* label : { "nvme kv tier cache: ", "stage hold ", "nvme kv tier stage: ",
                               "row pool: ",
                               "nvme kv tier store: ", "nvme kv tier time: " })
        CHECK(ra.find(std::string(label) + pa) != std::string::npos);
    /* THE TWO EXISTING ASSERTIONS still find their labels. */
    CHECK(ra.find("nvme kv tier:") != std::string::npos);
    CHECK(ra.find("nvme kv tier store:") != std::string::npos);

    int64_t occurrences = 0;
    for (size_t at = ra.find(pa); at != std::string::npos; at = ra.find(pa, at + pa.size())) ++occurrences;
    CHECK_EQ(occurrences >= 7, true);
    /* EVERY LINE, NOT ONLY THE LABELS ABOVE: a label list only covers the lines armed in this fixture
     * (cache, stage, hot and read pool print by switch), so a NEW line added later with no `[%s]`
     * would sail through it -- the exact gap the review found. The g5 step is "every other report
     * line gains [%s]", so the check is per line: every non-empty line of the report names this
     * tier's file, whatever its label and whatever its switch. A line's path is the file's own text
     * ("[<path>]"), which every line carries after its label (the prof line inline). */
    size_t lines = 0;
    for (size_t at = 0; at < ra.size(); ) {
        const size_t end = ra.find('\n', at);
        const std::string line = ra.substr(at, end == std::string::npos ? std::string::npos : end - at);
        if (!line.empty()) {
            ++lines;
            CHECK(line.find(pa) != std::string::npos);
        }
        if (end == std::string::npos) break;
        at = end + 1;
    }
    CHECK_EQ(lines >= 7, true);   /* the header, cache, stage hold, stage, row pool, store, time */
    /* And no tier prints another tier's file: the pool's own lines carry theirs. */
    CHECK(ra.find(pb) == std::string::npos);
    CHECK(rb.find(pa) == std::string::npos);
}

/* ------------- (23d) REVIEW FIX: the commit's own parks are the fill's source too */
TEST(a_riding_fill_share_reads_the_commits_own_parks) {
    /* AUDIT #8 splits the parks made INSIDE complete_blocks (its reserve's maintenance and the
     * deferred-free apply's forget) into commit_parked_/commit_retiring_, and the riding fill's
     * share read parked_ alone: a ride whose margin was short and whose parked_ sat at the build's
     * floor got 0 with rows in hand and failed by name (finding 13's loud stop back for a ride).
     * Here the plane is that state -- 16 rows, 16 live blocks, free 0 -- and the ONLY parks are the
     * last commit's: a second complete_blocks' maintenance lowers 8 of them into commit_parked_. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/16, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/8, "s3pd", /*bell_keep=*/0, /*build_floor=*/1, /*fill_keep=*/0), RAD_OK);
    std::vector<int32_t> all;
    for (int32_t b = 0; b <= 16; ++b) all.push_back(b);   /* block 16 is the fetch target: FINAL */
    REQUIRE_EQ(f.complete(all), RAD_OK);
    std::vector<int32_t> live;
    for (int32_t b = 0; b < 16; ++b) live.push_back(b);
    for (int32_t b : live) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});

    /* THE COMMIT ITSELF parks the reserve (its maintain_reserve runs inside the commit's scope), so
     * every one of the 8 is the commit's own -- parked_ stays empty. */
    REQUIRE_EQ(f.complete(std::vector<int32_t>{}), RAD_OK);
    CHECK_EQ(f.tier.parked_rows(), int64_t{8});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});

    /* The riding pass's share serves them: 7 above the build's floor of 1, from the commit's list. */
    CHECK_EQ(f.tier.stage_ride_open(), int64_t{0});
    CHECK_EQ(f.tier.stage_return_any(4096), int64_t{7});
    CHECK_EQ(f.tier.stage_ride_takes.load(), int64_t{7});
    CHECK_EQ(f.tier.free_rows(), int64_t{7});
    CHECK_EQ(f.tier.parked_rows(), int64_t{1});   /* the build's floor untouched */
    /* A ride never falls through to the live scan, and nothing it took came from one. */
    CHECK_EQ(f.tier.stage_live_takes.load(), int64_t{0});
    CHECK_EQ(f.tier.stage_return_any(4096), int64_t{0});
    CHECK_EQ(f.tier.stage_live_takes.load(), int64_t{0});

    /* The share's rows fund the fetch: block 16 comes from the store, byte-exact. */
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(16, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK(f.tier.row_of(16) >= 0);
    CHECK_EQ(f.mismatch(16), int64_t{0});
    CHECK_EQ(f.tier.absent.load(), int64_t{0});
    f.tier.stage_ride_close();
}

/* ------------- (23e) REVIEW FIX: a staged fill re-adopts the commit's own parks */
TEST(a_staged_pass_readopts_the_commits_own_parks) {
    /* The other half of the same split: stage_open re-adopted parked_ alone, so the reserve the
     * LAST commit parked was re-adopted one commit behind and a full-plane fill was pushed onto the
     * live scan. With the tier's whole pool parked by a commit's own maintenance, the pass adopts
     * it, byte-for-byte (no read from the store: re-publishing a parked row scatters nothing). */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/16, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/8, "s3pe", /*bell_keep=*/0, /*build_floor=*/0, /*fill_keep=*/0), RAD_OK);
    std::vector<int32_t> all;
    for (int32_t b = 0; b <= 16; ++b) all.push_back(b);
    REQUIRE_EQ(f.complete(all), RAD_OK);
    std::vector<int32_t> live;
    for (int32_t b = 0; b < 16; ++b) live.push_back(b);
    for (int32_t b : live) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    REQUIRE_EQ(f.complete(std::vector<int32_t>{}), RAD_OK);
    CHECK_EQ(f.tier.parked_rows(), int64_t{8});
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    const int64_t reads0 = f.tier.store().reads.load();
    const int64_t store0 = f.tier.from_store.load();

    /* The whole-pool adopt (build_floor 0): 8 rows, no byte moved, no store read. */
    CHECK_EQ(f.tier.stage_open(), int64_t{8});
    CHECK_EQ(f.tier.stage_readopts.load(), int64_t{8});
    CHECK_EQ(f.tier.parked_rows(), int64_t{0});
    CHECK_EQ(f.tier.from_store.load(), store0);
    CHECK_EQ(f.tier.store().reads.load(), reads0);
    for (int32_t b = 0; b < 16; ++b) CHECK(f.tier.row_of(b) >= 0);
    /* ...and the adopted rows serve their own bytes. */
    CHECK_EQ(f.mismatch(3), int64_t{0});
    f.tier.stage_close();
}

/* ---- (36) THE EXCLUSION LIST'S RELEASE RE-INSERTS IN ONE ORDERED PASS (17.12. lrufix) ----
 * Cell 6 (accepted form, tier on): prefill p50 1284.8 ms against the 16.12 core's 417.6 ms, ranks
 * wait p50 583.8 ms against 0.2 ms, decode normal, tier idle. The digest named the exclusion list's
 * release: clear_protected_locked() cleared each named row's bit and called lru_refresh(), which
 * re-inserted the row with its ORIGINAL stamp; lru_insert walks the linked list from the nearer end,
 * so re-inserting a piece's tens of thousands of rows (whose stamps sit in one band) one at a time
 * cost O(N x L) -- the report's `lru insert walk` read 274,392,474,350 steps over the cell, 1.13e9
 * in the largest release (36,670 named rows). The release is now one sorted merge per list
 * (lru_release_locked / lru_merge_sorted): O(N log N + L) at worst, O(N) for a batch wholly older
 * or newer than the list. This case reproduces the shape on the host: 4,096 rows named in one hold,
 * with 64 older rows and one newer row left in the list so the batch straddles it and the release
 * cannot take a zero-walk shortcut. Before the fix the release walks ~N^2/2 steps and fails the
 * bound; after it the walk is bounded by 16*N + list length. The whole victim order is then checked,
 * entry by entry, against the order the rows' ORIGINAL stamps dictate (oldest first; the batch was
 * unpinned in a scrambled order, so the sort -- not registration order -- is what has to place it). */
TEST(the_exclusion_list_release_reinserts_in_one_ordered_pass) {
    constexpr int64_t N = 4096;       /* rows one piece names in one release (cell 6: up to 36,670) */
    constexpr int64_t kOlder = 64;    /* rows older than the piece's: the list's tail side */
    constexpr int64_t kNewer = 1;     /* a row newer than the piece's: the list's head side */
    const int64_t total = N + kOlder + kNewer;
    const int64_t list_len = kOlder + kNewer;              /* rows in the index during the release */
    const int64_t bound = 16 * N + list_len;               /* the release's walk bound */

    KVNvmeTier tier;
    KVNvmeTier::Cfg c;
    c.path           = radtest::tmp_path("kvnvmes3lru.ring");
    c.cap_bytes      = 4096;
    c.blocks         = total;
    c.block_bytes    = 64;
    c.n_layers       = 1;
    c.rows           = total;
    c.generation     = 1;
    c.allow_buffered = true;
    c.nomirror       = true;
    c.row_cache      = true;
    c.row_reserve    = 0;
    c.read_threads   = 0;
    c.build_wait_ms  = 10;
    REQUIRE_EQ(tier.open(c), RAD_OK);
    std::unique_ptr<Aligned> plane(new Aligned(tier.plane_bytes()));
    REQUIRE(static_cast<bool>(*plane));
    REQUIRE_EQ(tier.bind_plane(plane->p, tier.plane_bytes()), RAD_OK);

    /* Every block takes its own row (reserve_rows pins it; unpin() makes it a candidate with a
     * fresh stamp). The unpin order IS the recency order, oldest first: the 64 older anchors, then
     * the 4,096-row batch in a scrambled order (block order != stamp order, so a release that
     * merely appended the rows in registration order would land in the wrong place), then the one
     * newer anchor. Row indices are not assumed: each is read back through row_of(). */
    std::vector<int32_t> all((size_t)total);
    for (int64_t b = 0; b < total; ++b) all[(size_t)b] = (int32_t)b;
    int64_t got = -1;
    REQUIRE_EQ(tier.reserve_rows(all.data(), total, &got), RAD_OK);
    REQUIRE_EQ(got, total);
    std::vector<int32_t> unpin_order;
    unpin_order.reserve((size_t)total);
    for (int64_t b = 0; b < kOlder; ++b) unpin_order.push_back((int32_t)b);
    for (int64_t k = 0; k < N; ++k) {
        const int64_t j = (k % 2 == 0) ? (k / 2) : (N - 1 - k / 2);
        unpin_order.push_back((int32_t)(kOlder + j));
    }
    unpin_order.push_back((int32_t)(total - 1));
    for (int32_t b : unpin_order) REQUIRE_EQ(tier.unpin(b), RAD_OK);

    /* Register the batch by block order (one interval a row, as the fill's descriptors do), not
     * in stamp order. */
    tier.stage_hold(1);
    for (int64_t k = 0; k < N; ++k) {
        const int32_t r = tier.row_of((int32_t)(kOlder + k));
        REQUIRE(r >= 0);
        REQUIRE_EQ(tier.stage_protect_rows(r, 1), int64_t{1});
    }
    CHECK_EQ(tier.protected_rows(), N);
    /* While named, the batch is out of the index: the oldest anchor is the victim, never a named
     * row (victim_row is O(1) -- the named rows are not in the walk at all). */
    CHECK_EQ(tier.victim_row(), tier.row_of(unpin_order.front()));

    const int64_t walk0 = tier.lru_walk_steps.load();
    tier.stage_hold(0);
    const int64_t walk1 = tier.lru_walk_steps.load();
    const int64_t steps = walk1 - walk0;
    std::fprintf(stderr, "lru release: %lld walk step(s) for %lld named row(s) (bound %lld)\n",
                 (long long)steps, (long long)N, (long long)bound);
    if (steps > bound)
        std::fprintf(stderr, "lru release walk %lld step(s) exceeded the bound %lld\n",
                     (long long)steps, (long long)bound);
    CHECK(steps <= bound);
    CHECK(!tier.stage_hold_live());
    CHECK_EQ(tier.protected_rows(), int64_t{0});
    int64_t prot_left = 0;
    for (int64_t b = 0; b < total; ++b)
        if (tier.row_protected(tier.row_of((int32_t)b))) ++prot_left;
    CHECK_EQ(prot_left, int64_t{0});

    /* THE RECENCY RULE after the release: every row is a candidate again with its ORIGINAL stamp,
     * so the victim sequence is the unpin order -- older anchors, the batch in its (scrambled)
     * stamp order, the newer anchor. Walk it without evicting: name each victim (unlink, O(1)),
     * then ask again. */
    int64_t wrong = 0;
    for (int32_t b : unpin_order) {
        const int32_t want = tier.row_of(b);
        const int32_t v = tier.victim_row();
        if (v != want) {
            if (wrong++ < 8)
                std::fprintf(stderr, "release recency: victim row %d, expected block %d's row %d\n",
                             v, b, want);
        }
        CHECK_EQ(tier.victim_row_scan(), v);
        REQUIRE_EQ(tier.stage_protect_rows(want, 1), int64_t{1});
    }
    CHECK_EQ(wrong, int64_t{0});
    CHECK_EQ(tier.protected_rows(), total);
    CHECK_EQ(tier.victim_row(), int32_t{-1});   /* every row named: no candidate left in the index */

    /* The second release (now into an EMPTY index: the direct-link arm) and the order it leaves. */
    const int64_t walk2 = tier.lru_walk_steps.load();
    tier.stage_hold(0);
    CHECK_EQ(tier.protected_rows(), int64_t{0});
    CHECK(tier.lru_walk_steps.load() - walk2 <= bound);
    CHECK_EQ(tier.victim_row(), tier.row_of(unpin_order.front()));
    CHECK_EQ(tier.victim_row(), tier.victim_row_scan());
}

/* ---- (36) THE RELEASE KEEPS THE ORIGINAL STAMPS AND THE HELD LIST (17.12. lrufix) ----
 * The old one-at-a-time release re-inserted a named row with its ORIGINAL stamp (the release moved
 * nothing), and lru_insert classified it into the held list when the selection table names its block
 * (held_ref_ > 0) or the ordinary list otherwise. The batch merge must state the same index: an
 * ordinary row named in the middle of the recency order comes back between its older and newer
 * neighbours, and a held row comes back to the HELD list -- where victim_row() takes from only after
 * the ordinary list is empty -- not to the ordinary one. Eight completed, ensured rows: blocks 0 and
 * 1 are held by the selection table, blocks 2..7 are ordinary (stamps ascend 3..8); the hold names
 * blocks 0, 1 and 3, so the release merges one ordinary row between older (2) and newer (4..7)
 * ordinary rows and re-links two held rows. Evicting in victim_row() order then states both rules:
 * 2, 3, 4, 5, 6, 7 (ordinary, original stamps), then 0, 1 (held). */
TEST(the_exclusion_list_release_keeps_the_original_stamps_and_the_held_list) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, /*row_cache=*/true,
                      /*reserve=*/4, "lruo"), RAD_OK);
    const std::vector<int32_t> done = {0, 1, 2, 3, 4, 5, 6, 7};
    REQUIRE_EQ(f.complete(done), RAD_OK);
    for (int32_t b : done) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
    CHECK_EQ(f.tier.free_rows(), int64_t{0});
    /* The selection table names blocks 0 and 1: their rows leave the ordinary list for the held
     * list (S4-LRUO4), stamped fresh -- newer than every ordinary row. */
    const int32_t table[2] = {0, 1};
    int64_t fetched = -1, missing = -1;
    REQUIRE_EQ(f.tier.ensure_ids_table(table, 2, &fetched, &missing, nullptr), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});     /* both hits */
    CHECK_EQ(missing, int64_t{0});

    f.tier.stage_hold(1);
    for (int32_t b : {0, 1, 3}) {
        const int32_t r = f.tier.row_of(b);
        REQUIRE(r >= 0);
        REQUIRE_EQ(f.tier.stage_protect_rows(r, 1), int64_t{1});
    }
    CHECK_EQ(f.tier.protected_rows(), int64_t{3});
    /* Block 3 is named and out of the ordinary list; blocks 0/1 are in the held list; the ordinary
     * tail is block 2 (stamp 3). */
    CHECK_EQ(f.tier.victim_row(), f.tier.row_of(2));

    const int64_t walk0 = f.tier.lru_walk_steps.load();
    f.tier.stage_hold(0);
    const int64_t release_steps = f.tier.lru_walk_steps.load() - walk0;
    CHECK(release_steps <= 16 * 3 + 8);
    CHECK(!f.tier.stage_hold_live());
    CHECK_EQ(f.tier.protected_rows(), int64_t{0});
    for (int32_t b = 0; b < 8; ++b) CHECK(!f.tier.row_protected(f.tier.row_of(b)));

    /* The eviction order is the old index's: block 3 back between 2 and 4 (ORIGINAL stamp), then
     * the held rows 0, 1 after every ordinary row. */
    const int32_t order[8] = {2, 3, 4, 5, 6, 7, 0, 1};
    for (int32_t b : order) {
        const int32_t r = f.tier.row_of(b);
        REQUIRE(r >= 0);
        CHECK_EQ(f.tier.victim_row(), r);
        CHECK_EQ(f.tier.victim_row_scan(), r);
        REQUIRE_EQ(f.tier.evict(b), RAD_OK);
        CHECK_EQ(f.tier.row_of(b), int32_t{-1});
    }
    CHECK_EQ(f.tier.victim_row(), int32_t{-1});
}

RAD_TEST_MAIN()
