/* kvnvmes5_test.cpp -- stage S5's last mile of the NVMe KV tier (design/NVME-KV-DESIGN-1206.md §2
 * "Ownership", §4 S4/S5): the WRITE-AT-COMPLETION path and the ADMISSION bound from the store. Host
 * only, no device, no engine: the tier through a fake block table and a fake step (a block's bytes
 * appear in the mirror, then the step "completes" it), exactly the two seams the engine calls.
 *
 * What is proved, case by case:
 *
 *   1. THE ADMISSION BOUND IS min(host, store). core/kvstream/tierfit.h kv_tier_admission_tokens:
 *      tokens_store = (store_bytes / pitch) x block_tokens; the host fit wins when it is smaller,
 *      the store when it is, and neither bound (no store, no host) leaves the other. This is the
 *      value a start hands to KVManager::available_blocks.
 *   2. THE ADMISSION PATH READS IT. A real KVManager with a streamed group, carved as a start
 *      carves it, hands out at most the store's blocks once the bound is set (the blocks above it
 *      stay carved and are never handed out); can_ever_fit refuses a sequence longer than the
 *      store can hold instead of letting it wait. With the bound cleared, today's answer.
 *   3. COMPLETION PUBLISHES BEFORE A SELECTION CAN NAME THE BLOCK. complete_blocks() returns with
 *      the store's index saying resident (extent_of >= 0) -- the presence fence -- for a block no
 *      fetch has ever seen; the read path then serves it from the store, byte-exact, and the seam's
 *      address is the row. A completion also rewrites a block whose id the allocator has reused:
 *      the store serves the NEW incarnation's bytes, never the old one's (a resident extent is not
 *      a reason to skip a completion write).
 *   4. NOMIRROR + WRITE_AT_COMPLETION KEEPS `absent` AT 0 ACROSS A FAKE MULTI-STEP RUN: every step
 *      completes its blocks and the step's selection names every block completed so far; every
 *      fetch is served, `absent` stays 0, and every block's bytes equal the mirror's at every layer
 *      (rule A). The control -- NOMIRROR without the switch -- is S4's rule: a first-seen block is
 *      `absent` and makes no row, which is what the switch exists to prevent.
 *   5. THE SWITCH IS OFF BY DEFAULT. A tier opened without Cfg::write_at_completion writes nothing
 *      from complete_blocks (today's path: the store is fed by eviction), and its counters say so.
 *   6. A ROW HOLDS ONLY A FINAL BLOCK (the 07.12 gate A rule-A defect). The ring feeds ids whose
 *      blocks may still be written and ids the allocator reuses, so a row (or extent) of an id's
 *      previous block must never be served as the new block's bytes: forget_block clears the id (the
 *      KV manager's free hook calls it), no row is filled until the new block completes, the row
 *      parked by the forget is re-handed only at the next per-commit call (THE GUARD), and the
 *      bytes served afterwards are the new block's.
 *   7. THE MANAGER'S FREE REACHES THE TIER through nvmetier_hooks (the slot hook's pattern): a
 *      sequence's free drops each of its blocks' ids, and the hook fires for the streamed group and
 *      its dense-read sibling (the ids they share).
 *   8. THE TAIL IS WRITTEN AT EVERY COMMIT, NEVER FINAL, NEVER A ROW. A sequence's partial block is
 *      named by every decode selection and its bytes change every step, so under write-at-completion
 *      the store holds its current bytes at each commit; it is not final, gets no row, and a fetch
 *      of it counts `not_final` -- `absent` is reserved for a FINAL block the store cannot serve.
 *  10. S6: THE DEVICE WRITES THE ROW. reserve_rows publishes a block's presence word before the
 *      step is released and leaves the bytes to the device; the completion gathers its extent FROM
 *      that row (not the mirror), and the row joins the ordinary rows; a full plane refuses by name.
 *   9. AN EXTENT IS READABLE ONLY FOR THE INCARNATION THE TIER WROTE IT FOR. The store's CRC cannot
 *      tell whose bytes an extent holds; every write claim bumps its incarnation, the tier publishes
 *      the one it wrote, and a read that validates against another is refused (the mirror serves
 *      the block, `stale_extent` counts it) -- never served as the block's bytes.
 *
 * Geometry is kvnvmetier_test's miniature: three layers of 2 KiB a block, extent 8,192 B.
 */
#include "rad_test.h"

#include "kvstream/nvmetier.h"
#include "kvstream/plan.h"
#include "kvstream/tierfit.h"
#include "mem/kv.h"
#include "mem/kvnvmetier.h"
#include "mem/pools.h"
#include "rad_internal.h"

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
constexpr int64_t kPitch       = 8192;   /* align_up(3 x 2048, 4096) */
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

struct Fixture {
    KVNvmeTier tier;
    std::unique_ptr<Aligned> plane;
    FakeMirror mirror;
    std::string path;

    int open(int64_t rows, bool nomirror, bool wac, const std::string& tag = "", bool verify = false,
             bool placeholder = false) {
        path = radtest::tmp_path("kvnvmes5" + tag + ".ring");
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
        c.verify              = verify;
        c.mirror_placeholder  = placeholder;
        const int rc = tier.open(c);
        if (rc != RAD_OK) return rc;
        tier.bind_mirror(mirror.bytes.data(), kLayerStride);
        plane.reset(new Aligned(tier.plane_bytes()));
        if (!*plane) return RAD_E_NOMEM;
        return tier.bind_plane(plane->p, tier.plane_bytes());
    }

    /* THE SEAM (arch/common/rad_arch.h's expression): a row when the map names one, the mirror
     * otherwise (today), or no address at all under NOMIRROR. */
    const uint8_t* seam(int32_t block, int64_t layer, int32_t* row) const {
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

/* The admission bound a start would set, in tokens (core/kvstream/plan.h), restored on scope exit. */
struct StoreAdmit {
    explicit StoreAdmit(int64_t tokens) { kvstream_store_admit_test().store(tokens); }
    ~StoreAdmit() { kvstream_store_admit_test().store(-1); }
};

/* The KV model the tier serves on the Qwen 4 1M form: the streamed FULL attention group (`kv_attn`)
 * AND its dense-read block-key sibling (`kv_qsa_bkey`), which share one id space (design §1). Both
 * matter to this case. The streamed group is the one admission's bound is measured on; the sibling is
 * what makes the manager's token split well defined -- with the only paged group windowed, paged_split
 * has no open group to size and no dense floor to fall back on, so pool_mib_for_tokens() cannot price
 * a pool at all (it returns -1, which is a rig with no resident KV, not a real model). The sibling is
 * also the second consumer the bound must cover: its blocks are the same ids (kvstream_dense). */
std::vector<KVGroupInfo> groups() {
    std::vector<KVGroupInfo> g;
    g.push_back(KVGroupInfo{});
    {
        KVGroupInfo k;                 /* the streamed sibling (kv_attn): the tier's id space */
        k.name = "attn";
        k.decl.kind = RAD_KV_FULL;
        k.decl.dtype = RAD_BF16;
        k.decl.n_head_kv = 1;
        k.decl.head_dim = 8;
        k.block_size = 4;
        k.layers = { 0, 1 };
        g.push_back(k);
    }
    {
        KVGroupInfo k;                 /* the block keys: one bf16 key of 128 a block = head_dim 16 at block 4 */
        k.name = "bkey";
        k.decl.kind = RAD_KV_FULL;
        k.decl.dtype = RAD_BF16;
        k.decl.n_head_kv = 1;
        k.decl.head_dim = 16;
        k.block_size = 4;
        k.layers = { 2, 3, 4 };
        k.dense_read = true;
        g.push_back(k);
    }
    return g;
}

struct Rig {
    Config cfg;
    Pools pools;
    KVManager kv;
    int setup(int64_t max_seqs, int64_t max_ctx) {
        cfg.vram_weights_mib = 1;
        cfg.vram_kv_mib = 1;
        cfg.gpu_headroom_mib = 1;
        cfg.host_pool_mib = 0;
        cfg.max_seqs = max_seqs;
        cfg.max_ctx = max_ctx;
        cfg.max_tok = 64;
        cfg.checkpoint_interval = 64;
        cfg.checkpoint_slots = 0;
        cfg.prefix_cache = false;
        RAD_TRY(kv.plan_groups(groups(), cfg));
        kv.cap_resident_tokens(1, 32);   /* the ring: 8 blocks of 4 tokens, under the 32-block id space */
        const int64_t need = kv.pool_mib_for_tokens(cfg.max_ctx, 1024);
        if (need <= 0) return RAD_E_NOMEM;
        cfg.vram_kv_mib = need;
        RAD_TRY(pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()));
        RAD_TRY(kv.alloc_stream(rad_malloc_allocator(), pools.kv()));
        RAD_TRY(kv.carve(pools.kv()));
        return RAD_OK;
    }
};

/* Rewrite `block`'s extent BEHIND the tier's back (case 10's move): a fresh claim bumps the store's
 * incarnation and the payload is another block's bytes with a CRC of its own, so the store alone
 * cannot tell whose extent it reads -- only the stamp the tier published can refuse it. */
int32_t publish_foreign_extent(KVNvmeTier& tier, int32_t block, uint64_t tag) {
    Aligned buf(kPitch);
    if (!buf) return -1;
    fill(buf.p, kBbytes * kLayers, tag);
    uint64_t ev = KVNvmeStore::kNoneTag;
    const int32_t ext = tier.store().claim(block, &ev);
    if (ext < 0) return -1;
    tier.store().write_async(ext, block, buf.p);
    tier.store().flush();
    (void)tier.store().done();   /* applied at the STORE: the tier's published stamp is now stale */
    return ext;
}

}  /* namespace */

/* ------------------------------------------------------------- (1) the bound is min(host, store) */
TEST(the_admission_bound_is_min_of_host_and_store) {
    const int64_t pitch = kPitch, bt = 4;
    const int64_t store_bytes = (int64_t)8 << 30;   /* 8 GiB */
    const int64_t store_tokens = kv_tier_blocks_for(store_bytes, pitch) * bt;   /* 4,194,304 */
    CHECK_EQ(store_tokens, int64_t{4194304});

    /* The store wins when the host fit is larger (or absent: 0 = no host bound). */
    CHECK_EQ(kv_tier_admission_tokens(0, store_bytes, pitch, bt), store_tokens);
    CHECK_EQ(kv_tier_admission_tokens(store_tokens * 2, store_bytes, pitch, bt), store_tokens);
    /* The host fit wins when it is the smaller: the kit still sizes against RAM. */
    CHECK_EQ(kv_tier_admission_tokens(1048576, store_bytes, pitch, bt), int64_t{1048576});
    /* A bigger ring buys more sessions, linearly: blocks = store / pitch, tokens = blocks x 4. */
    const int64_t big = (int64_t)16 << 30;
    CHECK_EQ(kv_tier_admission_tokens(0, big, pitch, bt), store_tokens * 2);
    /* No store, no pitch or no block size: the host fit is unchanged (today's answer). */
    CHECK_EQ(kv_tier_admission_tokens(777, 0, pitch, bt), int64_t{777});
    CHECK_EQ(kv_tier_admission_tokens(777, store_bytes, 0, bt), int64_t{777});
    CHECK_EQ(kv_tier_admission_tokens(777, store_bytes, pitch, 0), int64_t{777});
    /* The kit's own fit agrees with the same rule (KVTierFitOut::tokens with NOMIRROR). */
    KVTierFitIn in;
    in.token_unit   = 1000000;
    in.block_tokens = bt;
    in.pitch        = pitch;
    in.row_bytes    = 2 * kBbytes;
    in.store_bytes  = store_bytes;
    in.rows         = 64;
    in.mirror       = false;
    const KVTierFitOut f = kv_tier_fit(in);
    CHECK_EQ(f.tokens_store, store_tokens);
    CHECK_EQ(kv_tier_admission_tokens(0, store_bytes, pitch, bt), f.tokens);
}

/* ------------------------------------------------------- (2) the admission path reads that value */
TEST(the_admission_path_hands_out_at_most_the_stores_blocks) {
    Rig rig;
    REQUIRE_EQ(rig.setup(/*max_seqs=*/2, /*max_ctx=*/64), RAD_OK);
    const KVGroupPlan* p = rig.kv.plan(1);
    REQUIRE(p != nullptr);
    CHECK(p->streamed());
    const int64_t n_blocks = p->n_blocks;
    CHECK_EQ(n_blocks, int64_t{32});   /* 2 sequences x 64 tokens / 4 */

    /* Today (no cap): everything the carve holds can be handed out. */
    StoreAdmit none(0);
    CHECK_EQ(rig.kv.available_blocks(1), n_blocks);
    CHECK_EQ(rig.kv.available_blocks(1), rig.kv.free_blocks(1));

    /* The store's bound: 40 tokens = 10 blocks. The scheduler may hand out 10 and no more, whatever
     * the host fit carved; the blocks above it are never handed out, never a refusal mid-sequence. */
    const int64_t store_blocks = 10;
    {
        StoreAdmit cap(store_blocks * 4);
        CHECK_EQ(rig.kv.available_blocks(1), store_blocks);
        /* A sequence no longer than the store can hold is still admitted; a longer one can never
         * run and must fail at admission rather than wait (can_ever_fit). */
        CHECK(rig.kv.can_ever_fit(store_blocks * 4));
        CHECK(rig.kv.can_ever_fit(store_blocks * 4 - 1));
        CHECK(!rig.kv.can_ever_fit((store_blocks + 1) * 4));
        CHECK(!rig.kv.can_ever_fit(n_blocks * 4));
    }
    /* Cleared: today's answer, byte for byte. */
    CHECK_EQ(rig.kv.available_blocks(1), n_blocks);
    CHECK(rig.kv.can_ever_fit(n_blocks * 4));

    /* Once blocks are held, the cap is a ceiling on what is live, not a second pool: handing out
     * the remaining `store_blocks - held` is what the scheduler sees. */
    {
        StoreAdmit cap(store_blocks * 4);
        REQUIRE_EQ(rig.kv.add_sequence(1001), RAD_OK);
        REQUIRE_EQ(rig.kv.ensure(1001, /*n_tokens=*/8), RAD_OK);   /* two blocks held */
        CHECK_EQ((int64_t)rig.kv.block_table(1001, 1).size(), int64_t{2});
        CHECK_EQ(rig.kv.available_blocks(1), store_blocks - 2);
    }
}

/* --------------------------- (3) completion publishes before a selection can name the block */
TEST(completion_publishes_before_a_selection_can_name_the_block) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true), RAD_OK);
    CHECK(f.tier.write_at_completion());

    /* The step wrote the block's bytes into the mirror (that is what kv_store_streamed does); the
     * commit completes it. No fetch has ever seen the block: no row, no extent before the call. */
    CHECK_EQ(f.tier.store().extent_of(5), int32_t{-1});
    CHECK_EQ(f.tier.row_map()[5], int32_t{-1});

    int64_t queued = -1, failed = -1;
    const int32_t one[1] = { 5 };
    REQUIRE_EQ(f.tier.complete_blocks(one, 1, &queued, &failed), RAD_OK);
    CHECK_EQ(queued, int64_t{1});
    CHECK_EQ(failed, int64_t{0});
    /* THE PRESENCE FENCE: the call returns only with the store's index naming the extent. */
    CHECK_EQ(f.tier.store().extent_of(5) >= 0, true);
    CHECK(f.tier.store().resident(5));
    CHECK_EQ(f.tier.completed.load(), int64_t{1});

    /* The selection then names it, and the read path serves it from the store: byte-exact, a row's
     * address, and `absent` never counted. */
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.from_store.load(), int64_t{1});
    CHECK(f.tier.row_map()[5] >= 0);
    CHECK_EQ(f.mismatch(5), int64_t{0});
    CHECK_EQ(f.tier.absent.load(), int64_t{0});

    /* The stored bytes ARE the mirror's: one read straight out of the store equals the mirror's
     * payload, every layer. */
    std::unique_ptr<Aligned> buf(new Aligned(kPitch));
    REQUIRE(bool(*buf));
    int64_t bytes = kPitch;
    REQUIRE_EQ(f.tier.store().read(f.tier.store().extent_of(5), 5, buf->p, &bytes), RAD_OK);
    CHECK_EQ(bytes, kBbytes * kLayers);
    for (int64_t l = 0; l < kLayers; ++l)
        CHECK_EQ(std::memcmp(buf->p + l * kBbytes, f.mirror.at(l, 5), (size_t)kBbytes), 0);

    /* A REUSED BLOCK ID: the allocator hands id 5 to another block and the mirror's bytes change.
     * A completion writes the new payload even though an extent for the id was resident -- the
     * store knows a block id, not the allocator's incarnation, so "it is already there" is not a
     * reason to skip a completion write. The store then serves the NEW bytes, never the old
     * incarnation's (which still had a matching CRC of their own). */
    /* S6: the completion's extent comes from the block's ROW (the device writes it at every store
     * pass), so the fixture stands in for the device and writes the row too -- the mirror alone is
     * the pre-S6 source. */
    const int32_t row5 = f.tier.row_of(5);
    REQUIRE(row5 >= 0);
    for (int64_t l = 0; l < kLayers; ++l) {
        fill(f.mirror.bytes.data() + l * kLayerStride + 5 * kBbytes, kBbytes, uint64_t{999});
        fill(f.tier.plane_layer(l) + (int64_t)row5 * kBbytes, kBbytes, uint64_t{999});
    }
    queued = 0;
    REQUIRE_EQ(f.tier.complete_blocks(one, 1, &queued, &failed), RAD_OK);
    CHECK_EQ(queued, int64_t{1});
    CHECK_EQ(f.tier.completed.load(), int64_t{2});
    REQUIRE_EQ(f.tier.evict(5), RAD_OK);   /* the row holds the old incarnation: read the store */
    fetched = 0;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);
    CHECK_EQ(f.tier.from_store.load(), int64_t{2});
    CHECK_EQ(f.mismatch(5), int64_t{0});
    CHECK_EQ(f.tier.absent.load(), int64_t{0});
}

/* -------------------- (4) NOMIRROR + write at completion: absent stays 0 over a multi-step run */
TEST(absent_stays_zero_across_a_fake_multi_step_run) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/32, /*nomirror=*/true, /*wac=*/true, "a"), RAD_OK);

    /* A fake run: a step completes two blocks (their bytes are in the mirror by then), and the
     * step's selection names every block completed so far -- the worst case for a first-seen block.
     * The rows are given back between steps, so later steps refill from the store. */
    std::vector<int32_t> selected;
    for (int32_t step = 0; step < 10; ++step) {
        const int32_t a = step * 2, b = step * 2 + 1;
        /* the step's store wrote the blocks into the mirror */
        for (int64_t l = 0; l < kLayers; ++l) {
            fill(f.mirror.bytes.data() + l * kLayerStride + a * kBbytes, kBbytes, (uint64_t)(7000 + a));
            fill(f.mirror.bytes.data() + l * kLayerStride + b * kBbytes, kBbytes, (uint64_t)(7000 + b));
        }
        const int32_t done[2] = { a, b };
        int64_t queued = 0, failed = 0;
        REQUIRE_EQ(f.tier.complete_blocks(done, 2, &queued, &failed), RAD_OK);
        CHECK_EQ(queued, int64_t{2});
        CHECK_EQ(failed, int64_t{0});
        selected.push_back(a);
        selected.push_back(b);

        /* The selection (the ring's ids): every block completed so far, fetched now as the step
         * after it would fetch them. Every one is served, and none is `absent`. */
        REQUIRE_EQ(f.tier.ensure_ids(selected.data(), (int64_t)selected.size()), RAD_OK);
        for (int32_t x : selected) CHECK_EQ(f.mismatch(x), int64_t{0});
        CHECK_EQ(f.tier.absent.load(), int64_t{0});

        /* Give rows back between steps (the engine's evict), so later steps reuse the plane. A row's
         * block is already in the store, so this costs no second write. */
        for (int32_t x : selected) REQUIRE_EQ(f.tier.evict(x), RAD_OK);
    }
    CHECK_EQ(f.tier.absent.load(), int64_t{0});
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
    CHECK_EQ(f.tier.completed.load(), int64_t{20});

    /* THE CONTROL: the same run without the switch writes nothing at completion (today's
     * write-on-eviction path), so a block the tier was never told about has no extent. That block
     * is NOT FINAL, so it is not a miss of the store's contract: no row, `not_final` counted, the
     * mirror is read, and `absent` stays 0 -- `absent` means a FINAL block the store cannot serve
     * (S4's rule), which is the state the switch prevents. */
    Fixture g;
    REQUIRE_EQ(g.open(/*rows=*/4, /*nomirror=*/true, /*wac=*/false, "b"), RAD_OK);
    const int32_t one[1] = { 3 };
    CHECK_EQ(g.tier.complete_blocks(one, 1), RAD_OK);   /* marks it final; writes nothing */
    CHECK_EQ(g.tier.store().extent_of(3), int32_t{-1});
    CHECK_EQ(g.tier.completed.load(), int64_t{0});
    CHECK(g.tier.is_final(3));
    int64_t fetched = -1;
    CHECK_EQ(g.tier.ensure(3, &fetched), RAD_E_STATE);   /* FINAL with no row and no extent: absent */
    CHECK_EQ(g.tier.absent.load(), int64_t{1});
    CHECK_EQ(g.tier.row_map()[3], int32_t{-1});

    /* A block the tier was never told about is not final: no row, no failure, `not_final` counted. */
    Fixture h;
    REQUIRE_EQ(h.open(/*rows=*/4, /*nomirror=*/true, /*wac=*/false, "c"), RAD_OK);
    fetched = -1;
    CHECK_EQ(h.tier.ensure(9, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(h.tier.row_map()[9], int32_t{-1});
    CHECK_EQ(h.tier.not_final.load(), int64_t{1});
    CHECK_EQ(h.tier.absent.load(), int64_t{0});
}

/* ------------------------ (9) the tail: written at every commit, never final, never rowed, never absent */
TEST(the_tail_is_written_at_every_commit_and_is_never_a_row) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/4, /*nomirror=*/true, /*wac=*/true, "t"), RAD_OK);
    const int32_t tail[1] = { 6 };

    /* Step 1: the block has its first token's bytes in the mirror. The per-commit tail write puts
     * them in the store (the fetch and the resolve need a source under NOMIRROR), published. */
    int64_t written = -1;
    REQUIRE_EQ(f.tier.write_partials(tail, 1, &written), RAD_OK);
    CHECK_EQ(written, int64_t{1});
    CHECK(f.tier.store().resident(6));
    CHECK_EQ(f.tier.partials.load(), int64_t{1});
    /* The tail is not a complete block: never marked final, never copied into a row, and a fetch of
     * it counts `not_final` -- not `absent`, which is a FINAL block the store cannot serve. */
    CHECK(!f.tier.is_final(6));
    int64_t fetched = -1;
    CHECK_EQ(f.tier.ensure(6, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(f.tier.row_map()[6], int32_t{-1});
    CHECK_EQ(f.tier.not_final.load(), int64_t{1});
    CHECK_EQ(f.tier.absent.load(), int64_t{0});

    /* Step 2: S4-WALL3 (15.12.): A ROWLESS TAIL IS NOT REWRITTEN BY write_partials. Under NOMIRROR a
     * tail's tokens are written into ITS ROW by the step's device pass, so a rowless tail is one no
     * pass wrote since the store last took its bytes -- the store's current extent IS the block's
     * bytes (resident + the id's incarnation), and the force rewrite is skipped. The host mirror's
     * edit below is not a write: the store keeps the step-1 bytes until the block completes. */
    for (int64_t l = 0; l < kLayers; ++l)
        fill(f.mirror.bytes.data() + l * kLayerStride + 6 * kBbytes, kBbytes, uint64_t{7777});
    REQUIRE_EQ(f.tier.write_partials(tail, 1, &written), RAD_OK);
    CHECK_EQ(written, int64_t{1});
    CHECK_EQ(f.tier.partials.load(), int64_t{2});
    std::unique_ptr<Aligned> buf(new Aligned(kPitch));
    REQUIRE(bool(*buf));
    int64_t bytes = kPitch;
    REQUIRE_EQ(f.tier.store().read(f.tier.store().extent_of(6), 6, buf->p, &bytes), RAD_OK);
    for (int64_t l = 0; l < kLayers; ++l)
        CHECK(std::memcmp(buf->p + l * kBbytes, f.mirror.at(l, 6), (size_t)kBbytes) != 0);

    /* The block then completes: it is marked final (and, with the switch on, re-written by the
     * completion from the mirror/row), so the final payload is the new bytes and a fetch serves it
     * from the store into a row. */
    REQUIRE_EQ(f.tier.complete_blocks(tail, 1), RAD_OK);
    CHECK(f.tier.is_final(6));
    REQUIRE_EQ(f.tier.store().read(f.tier.store().extent_of(6), 6, buf->p, &bytes), RAD_OK);
    for (int64_t l = 0; l < kLayers; ++l)
        CHECK_EQ(std::memcmp(buf->p + l * kBbytes, f.mirror.at(l, 6), (size_t)kBbytes), 0);
    fetched = 0;
    REQUIRE_EQ(f.tier.ensure(6, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK(f.tier.row_map()[6] >= 0);
    CHECK_EQ(f.mismatch(6), int64_t{0});

    /* With the write-at-completion switch off the tail is not written (the mirror is the authority
     * and the fetch of a not-final block never asks the store). */
    Fixture g;
    REQUIRE_EQ(g.open(/*rows=*/4, /*nomirror=*/true, /*wac=*/false, "t2"), RAD_OK);
    written = -1;
    CHECK_EQ(g.tier.write_partials(tail, 1, &written), RAD_OK);
    CHECK_EQ(written, int64_t{0});
    CHECK_EQ(g.tier.store().extent_of(6), int32_t{-1});
}

/* ------------------ (10) an extent from another incarnation is refused, never served (read invariant) */
TEST(a_store_extent_from_another_incarnation_is_refused) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/false, /*wac=*/false, "x"), RAD_OK);
    const int32_t one[1] = { 5 };
    REQUIRE_EQ(f.tier.complete_blocks(one, 1), RAD_OK);

    /* Write the block's extent through the eviction path (the tier publishes its incarnation), then
     * give its row back: the next read comes from the store. */
    REQUIRE_EQ(f.tier.ensure(5), RAD_OK);
    REQUIRE_EQ(f.tier.evict(5), RAD_OK);
    f.tier.flush();
    REQUIRE(f.tier.store().resident(5));
    CHECK_EQ(f.tier.from_store.load(), int64_t{0});

    /* Rewrite the extent BEHIND the tier's back: a new claim bumps the store's incarnation and the
     * payload is another block's bytes, with a CRC of its own -- the store alone cannot tell. */
    std::unique_ptr<Aligned> buf(new Aligned(kPitch));
    REQUIRE(bool(*buf));
    fill(buf->p, kBbytes * kLayers, uint64_t{4242});
    uint64_t ev = KVNvmeStore::kNoneTag;
    const int32_t ext = f.tier.store().claim(5, &ev);
    REQUIRE(ext >= 0);
    f.tier.store().write_async(ext, 5, buf->p);
    f.tier.store().flush();
    (void)f.tier.store().done();   /* applied at the STORE; the tier's published stamp is now stale */

    /* The read is refused and the mirror serves the block: the row's bytes are the mirror's, the
     * block is not condemned, and `stale_extent` is the record. */
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.stale_extent.load(), int64_t{1});
    CHECK_EQ(f.tier.from_store.load(), int64_t{0});
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
    CHECK(!f.tier.bad(5));
    CHECK(f.tier.row_map()[5] >= 0);
    CHECK_EQ(f.mismatch(5), int64_t{0});
}

/* -------------- (11) VERIFY: a store fill that differs from the mirror is caught and the mirror served */
TEST(verify_catches_a_store_payload_that_is_not_the_blocks_final_bytes) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/false, /*wac=*/true, "v", /*verify=*/true), RAD_OK);
    const int32_t one[1] = { 5 };
    REQUIRE_EQ(f.tier.complete_blocks(one, 1), RAD_OK);   /* written at completion, published */
    CHECK(f.tier.store().resident(5));
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);       /* matches the mirror: no verdict */
    CHECK_EQ(f.tier.verify_fail.load(), int64_t{0});
    REQUIRE_EQ(f.tier.evict(5), RAD_OK);

    /* The mirror now holds different bytes for the block than the extent does (the state a wrong
     * write leaves behind; only a test can make it, since a complete block is immutable): the
     * audit names it and the mirror is served, never the extent. */
    for (int64_t l = 0; l < kLayers; ++l)
        fill(f.mirror.bytes.data() + l * kLayerStride + 5 * kBbytes, kBbytes, uint64_t{31337});
    fetched = 0;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.verify_fail.load(), int64_t{1});
    CHECK_EQ(f.mismatch(5), int64_t{0});
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
    CHECK_EQ(f.tier.from_store.load(), int64_t{1});   /* only the first fill came from the store */
}

/* ---------- (12) S6: the device writes the row; the extent is gathered FROM it, not the mirror */
TEST(the_device_writes_the_row_and_the_extent_comes_from_the_row) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, "s6"), RAD_OK);
    const int32_t one[1] = { 5 };

    /* The mirror holds one thing (the old host copy), the device would write another into the row:
     * the test writes the row itself, which is what `kv_store_streamed_rows` does in the pass. */
    for (int64_t l = 0; l < kLayers; ++l)
        fill(f.mirror.bytes.data() + l * kLayerStride + 5 * kBbytes, kBbytes, uint64_t{1111});
    int64_t reserved = 0;
    REQUIRE_EQ(f.tier.reserve_rows(one, 1, &reserved), RAD_OK);
    CHECK_EQ(reserved, int64_t{1});
    const int32_t row = f.tier.row_of(5);
    REQUIRE(row >= 0);
    CHECK_EQ(f.tier.row_map()[5], row);          /* THE PRESENCE WORD, before the step is released */
    CHECK(!f.tier.is_final(5));
    /* S6 (07.12 gate C): a plan reservation is its own class -- the hot policy leaves it alone,
     * and a free of the id is deferred one commit while the recorded step still reads it. */
    CHECK(f.tier.kind_of(5) == (uint8_t)KVRowKind::Reserved);
    for (int64_t l = 0; l < kLayers; ++l)
        fill(f.tier.plane_layer(l) + (int64_t)row * kBbytes, kBbytes, uint64_t{2222});

    /* A second reservation of the same block costs nothing (a tail keeps its row across steps). */
    reserved = -1;
    REQUIRE_EQ(f.tier.reserve_rows(one, 1, &reserved), RAD_OK);
    CHECK_EQ(reserved, int64_t{0});
    CHECK_EQ(f.tier.row_of(5), row);

    /* The block completes: the extent is written from the ROW, published, and the row stops being a
     * pinned tail (its bytes are final and immutable now). */
    REQUIRE_EQ(f.tier.complete_blocks(one, 1), RAD_OK);
    CHECK(f.tier.store().resident(5));
    CHECK(f.tier.is_final(5));
    CHECK(f.tier.kind_of(5) == (uint8_t)KVRowKind::Selected);
    std::unique_ptr<Aligned> buf(new Aligned(kPitch));
    REQUIRE(bool(*buf));
    int64_t bytes = kPitch;
    REQUIRE_EQ(f.tier.store().read(f.tier.store().extent_of(5), 5, buf->p, &bytes), RAD_OK);
    for (int64_t l = 0; l < kLayers; ++l) {
        CHECK_EQ(std::memcmp(buf->p + l * kBbytes, f.tier.plane_layer(l) + (int64_t)row * kBbytes,
                             (size_t)kBbytes), 0);
        CHECK(std::memcmp(buf->p + l * kBbytes, f.mirror.at(l, 5), (size_t)kBbytes) != 0);
    }

    /* A RANK THAT OWNS NO STORE: note_complete marks the block final and retires its row without
     * writing an extent (the engine calls it for every rank but the writer). */
    Fixture h;
    REQUIRE_EQ(h.open(/*rows=*/4, /*nomirror=*/true, /*wac=*/true, "s6c"), RAD_OK);
    const int32_t bid[1] = { 9 };
    REQUIRE_EQ(h.tier.reserve_rows(bid, 1), RAD_OK);
    REQUIRE_EQ(h.tier.note_complete(bid, 1), RAD_OK);
    CHECK(h.tier.is_final(9));
    CHECK_EQ(h.tier.store().extent_of(9), int32_t{-1});   /* no store work on this rank */
    CHECK(h.tier.kind_of(9) == (uint8_t)KVRowKind::Selected);
    CHECK(h.tier.row_of(9) >= 0);                          /* the row is kept: immutable bytes */

    /* THE PLANE IS THE BOUND: with two rows, three blocks have none and the build fails by name. */
    Fixture g;
    REQUIRE_EQ(g.open(/*rows=*/2, /*nomirror=*/true, /*wac=*/false, "s6b"), RAD_OK);
    const int32_t three[3] = { 1, 2, 3 };
    CHECK_EQ(g.tier.reserve_rows(three, 3), RAD_E_NOMEM);
    CHECK_EQ(g.tier.row_of(1) >= 0 && g.tier.row_of(2) >= 0, true);
    CHECK_EQ(g.tier.row_of(3), int32_t{-1});
}

/* ---------------- (13) S6: the mirror carve is skipped under NOMIRROR (a placeholder keeps its geometry) */
namespace {
struct RowsMode {
    explicit RowsMode(bool on) { KVNvmeTier::test_tier() = on ? 1 : 0; KVNvmeTier::test_nomirror() = on ? 1 : 0; }
    ~RowsMode() { KVNvmeTier::test_tier() = -1; KVNvmeTier::test_nomirror() = -1; }
};
}  /* namespace */

TEST(rows_mode_skips_the_mirror_carve) {
    /* Mirror mode: the mirror is charged and allocated (today, byte for byte). */
    {
        RowsMode off(false);
        Rig rig;
        REQUIRE_EQ(rig.setup(/*max_seqs=*/2, /*max_ctx=*/64), RAD_OK);
        const KVStreamCost c = rig.kv.stream_cost();
        CHECK(c.host_bytes > 0);
        const RadKVStream* v = rig.kv.stream_view(1);
        REQUIRE(v != nullptr);
        CHECK(v->host != nullptr);
        CHECK_EQ(v->host_layer_stride, int64_t{32} * 128);   /* the geometry: 32 blocks x 128 B a layer */
    }
    /* NOMIRROR: no mirror term at all, and the view keeps the geometry with a placeholder pointer. */
    {
        RowsMode on(true);
        Rig rig;
        REQUIRE_EQ(rig.setup(/*max_seqs=*/2, /*max_ctx=*/64), RAD_OK);
        const KVStreamCost c = rig.kv.stream_cost();
        CHECK_EQ(c.host_bytes, int64_t{0});
        const RadKVStream* v = rig.kv.stream_view(1);
        REQUIRE(v != nullptr);
        CHECK(v->host != nullptr);                            /* the placeholder the declares read */
        CHECK_EQ(v->host_layer_stride, int64_t{32} * 128);
        CHECK_EQ(v->host_bytes, int64_t{32} * 256);           /* the geometry, not the allocation */
    }
}

/* ------------------------------------------------------ (5) off by default: today's store feeding */
TEST(write_at_completion_off_is_todays_path) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/false, /*wac=*/false), RAD_OK);
    CHECK(!f.tier.write_at_completion());
    int64_t queued = -1;
    const int32_t ids[2] = { 1, 2 };
    REQUIRE_EQ(f.tier.complete_blocks(ids, 2, &queued), RAD_OK);
    CHECK_EQ(queued, int64_t{0});
    CHECK_EQ(f.tier.store().extent_of(1), int32_t{-1});
    CHECK_EQ(f.tier.store().extent_of(2), int32_t{-1});
    /* With the switch off the store is still fed the way S2/S3/S4 feed it: write-on-eviction. */
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(1, &fetched), RAD_OK);   /* mirror */
    REQUIRE_EQ(f.tier.evict(1), RAD_OK);              /* write-on-eviction */
    f.tier.flush();
    CHECK_EQ(f.tier.store().extent_of(1) >= 0, true);
    CHECK_EQ(f.tier.write_backs.load(), int64_t{1});
    REQUIRE_EQ(f.tier.ensure(1, &fetched), RAD_OK);
    CHECK_EQ(f.tier.from_store.load(), int64_t{1});
    CHECK_EQ(f.mismatch(1), int64_t{0});
}

/* ------------------------------------- (7) a row holds only a final block; a freed id starts clean */
TEST(a_freed_and_reused_block_id_gets_no_row_from_the_old_block) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/4, /*nomirror=*/false, /*wac=*/false, "r"), RAD_OK);

    /* Block 5 completed long ago: a selection fills a row from the mirror, byte-exact. */
    const int32_t one[1] = { 5 };
    REQUIRE_EQ(f.tier.complete_blocks(one, 1), RAD_OK);
    REQUIRE(f.tier.is_final(5));
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK(f.tier.row_map()[5] >= 0);
    CHECK_EQ(f.mismatch(5), int64_t{0});

    /* The allocator frees the id and hands it out for another block. The old row is lowered at once
     * (a launch in flight may still have read its presence word) but parked, not re-handed; and the
     * id is not final any more, so no row may be filled for it until the new block completes. */
    REQUIRE_EQ(f.tier.forget_block(5), RAD_OK);
    CHECK(!f.tier.is_final(5));
    CHECK_EQ(f.tier.row_map()[5], int32_t{-1});
    CHECK_EQ(f.tier.forgotten.load(), int64_t{1});
    fetched = 1;
    CHECK_EQ(f.tier.ensure(5, &fetched), RAD_OK);   /* mirror mode: no row, no error, the mirror is read */
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(f.tier.row_map()[5], int32_t{-1});
    CHECK_EQ(f.tier.not_final.load(), int64_t{1});
    CHECK_EQ(f.tier.from_mirror.load(), int64_t{1});   /* still the one fill of the old incarnation */

    /* THE GUARD: the parked row is not re-handed in the same commit. The plane has 4 rows; take the
     * other three, then a fourth block must be refused rather than steal the parked row. */
    {
        const int32_t others[3] = { 1, 2, 3 };
        REQUIRE_EQ(f.tier.complete_blocks(others, 3), RAD_OK);
        for (int32_t b : others) REQUIRE_EQ(f.tier.ensure(b), RAD_OK);
        const int32_t extra[1] = { 4 };
        REQUIRE_EQ(f.tier.complete_blocks(extra, 1), RAD_OK);
        /* THE GUARD's duration: the row parked by forget_block is re-handed at the NEXT
         * per-commit call, and complete_blocks(others, 3) above is one -- so by now the plane
         * holds 1/2/3 and the re-handed fourth row, and (4) takes it. */
        CHECK_EQ(f.tier.ensure(4), RAD_OK);
        CHECK_EQ(f.tier.rows_full.load(), int64_t{0});
        /* The plane is full (4 of 4); the next per-commit call has nothing parked to re-hand. */
        REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
        REQUIRE_EQ(f.tier.ensure(4), RAD_OK);
        CHECK_EQ(f.mismatch(4), int64_t{0});
    }

    /* The new block's bytes (the step wrote them; the id completed): a row may hold it again, and the
     * bytes served are the NEW ones -- never the old block's. One row is given back so the plane has
     * room (blocks 1..4 hold the other four). */
    for (int64_t l = 0; l < kLayers; ++l)
        fill(f.mirror.bytes.data() + l * kLayerStride + 5 * kBbytes, kBbytes, uint64_t{4242});
    REQUIRE_EQ(f.tier.evict(1), RAD_OK);
    REQUIRE_EQ(f.tier.complete_blocks(one, 1), RAD_OK);
    CHECK(f.tier.is_final(5));
    fetched = 0;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.mismatch(5), int64_t{0});
    /* and it really is the new payload: one byte of the old block's tag would differ */
    {
        int32_t row = -1;
        const uint8_t* src = f.tier.source(5, 0, &row);
        REQUIRE(row >= 0);
        std::vector<uint8_t> old_bytes((size_t)kBbytes);
        fill(old_bytes.data(), kBbytes, 5);   /* the fixture's original tag for block 5, layer 0 */
        CHECK(src != nullptr);
        CHECK(std::memcmp(src, old_bytes.data(), (size_t)kBbytes) != 0);
    }
}

/* ------------------------------- (8) the manager's free reaches the tier (the slot hook's pattern) */
namespace {
int g_freed_calls = 0;
void count_freed(void* /*self*/, int32_t /*block*/) { ++g_freed_calls; }
}  /* namespace */

TEST(the_kv_managers_free_reaches_the_tier) {
    /* The tier registers this hook when it opens (core/kvstream/nvmetier.cpp); the test sets it
     * itself so the manager and the tier stay apart here. */
    const NVMeTierHooks saved = nvmetier_hooks();
    nvmetier_hooks().freed = &count_freed;
    nvmetier_hooks().self  = nullptr;
    g_freed_calls = 0;
    {
        Rig rig;
        REQUIRE_EQ(rig.setup(/*max_seqs=*/2, /*max_ctx=*/64), RAD_OK);
        REQUIRE_EQ(rig.kv.add_sequence(1001), RAD_OK);
        REQUIRE_EQ(rig.kv.ensure(1001, /*n_tokens=*/8), RAD_OK);   /* two blocks in every paged group */
        CHECK_EQ((int64_t)rig.kv.block_table(1001, 1).size(), int64_t{2});
        CHECK_EQ((int64_t)rig.kv.block_table(1001, 2).size(), int64_t{2});
        g_freed_calls = 0;
        rig.kv.free_sequence(1001);
        /* The streamed group's two ids and its dense-read sibling's two (the same id space: the hook
         * fires for both, exactly once a block). */
        CHECK_EQ(g_freed_calls, 4);
    }
    nvmetier_hooks() = saved;
}

/* ----------------------------------------------- (6) the engine's blocks are the commit's, exactly */
TEST(the_completed_range_is_whole_blocks_of_the_committed_length) {
    /* The arithmetic stream_complete_blocks uses: (before, after] in token positions -> whole blocks
     * [before / bs, after / bs). A rejected draft's positions are not in the range because `after`
     * is the accepted end, and a partial tail never is. */
    const int64_t bs = 4;
    struct Case { int64_t before, after, k0, k1; };
    const Case cases[] = {
        { 0,  4, 0, 1 },   /* the first block completes */
        { 4,  8, 1, 2 },
        { 3,  4, 0, 1 },   /* a block completed by one committed token */
        { 4,  5, 1, 1 },   /* nothing completed */
        { 5,  9, 1, 2 },   /* 7 is in [5, 9), 11 is not */
        { 6, 12, 1, 3 },   /* two blocks inside one prefill chunk */
        { 0,  0, 0, 0 },
    };
    for (const Case& c : cases) {
        CHECK_EQ(c.before / bs, c.k0);
        CHECK_EQ(c.after / bs, c.k1);
        /* Every claimed block's last position really is in [before, after) ... */
        for (int64_t k = c.k0; k < c.k1; ++k) {
            const int64_t last = k * bs + bs - 1;
            CHECK(last >= c.before && last < c.after);
        }
        /* ... and the block just before the range is not, the block at its end is not. */
        if (c.k0 > 0) CHECK_EQ((c.k0 - 1) * bs + bs - 1 >= c.before && (c.k0 - 1) * bs + bs - 1 < c.after, false);
        CHECK_EQ(c.k1 * bs + bs - 1 >= c.before && c.k1 * bs + bs - 1 < c.after, false);
    }
}

/* ---------- (14) F7: a re-armed row is PINNED, so no taker can have it while its step runs */
TEST(a_rearmed_row_is_pinned_so_no_taker_can_have_it) {
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/4, /*nomirror=*/true, /*wac=*/false, "rearm"), RAD_OK);
    const int32_t five[1] = { 5 };

    /* The build (S6) takes the row for a block the step is about to write; the block then completes,
     * so its row stops being a pinned tail and joins the ordinary rows. The reservation comes FIRST:
     * a block that is already final is skipped by complete_blocks, so it could not unpin a row that
     * was reserved after its completion. */
    int64_t reserved = -1;
    REQUIRE_EQ(f.tier.reserve_rows(five, 1, &reserved), RAD_OK);
    CHECK_EQ(reserved, int64_t{1});
    const int32_t r = f.tier.row_of(5);
    REQUIRE(r >= 0);
    CHECK_EQ(f.tier.kind_of(5), (uint8_t)KVRowKind::Reserved);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{1});
    CHECK_EQ(f.tier.rows_reserved.load(), int64_t{1});
    REQUIRE_EQ(f.tier.complete_blocks(five, 1), RAD_OK);   /* the block completes: unpinned, Selected */
    CHECK_EQ(f.tier.kind_of(5), (uint8_t)KVRowKind::Selected);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});
    CHECK_EQ(f.tier.row_of(5), r);                         /* the word is kept: the bytes are its own */

    /* The id's incarnation ends. NOMIRROR defers the free one commit, so the rowed word stands and
     * the row is still the id's -- present, and UNPINNED: the window finding 7 is about. */
    REQUIRE_EQ(f.tier.forget_block(5), RAD_OK);
    CHECK_EQ(f.tier.deferred_frees(), int64_t{1});
    CHECK_EQ(f.tier.row_of(5), r);

    /* THE RE-ARM: the same block is reserved again. It hands out no row and costs no new
     * reservation, but the id's presence word is published again for a step that is about to write
     * the row -- so the row is that step's until its device store has landed. */
    reserved = -1;
    REQUIRE_EQ(f.tier.reserve_rows(five, 1, &reserved), RAD_OK);
    CHECK_EQ(reserved, int64_t{0});
    CHECK_EQ(f.tier.rows_reserved.load(), int64_t{1});
    CHECK_EQ(f.tier.row_of(5), r);
    CHECK_EQ(f.tier.rearm_pinned.load(), int64_t{1});
    CHECK_EQ(f.tier.rearm_stale.load(), int64_t{0});
    /* THE CLAIM, as every taker reads it: Reserved and pinned... */
    CHECK_EQ(f.tier.kind_of(5), (uint8_t)KVRowKind::Reserved);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{1});
    /* ...so the policy has no victim (the re-armed row is not free to be taken) ... */
    CHECK_EQ(f.tier.victim_row(), int32_t{-1});
    /* ...and the caller cannot give the row back while the step it was re-armed for may read it. */
    CHECK_EQ(f.tier.evict(5), RAD_E_STATE);
    CHECK_EQ(f.tier.row_of(5), r);

    /* The new incarnation completes: the row joins the ordinary rows, and the OLDER incarnation's
     * deferred free is cancelled by the newer reservation's epoch (it would clear the wrong life). */
    REQUIRE_EQ(f.tier.complete_blocks(five, 1), RAD_OK);
    CHECK_EQ(f.tier.kind_of(5), (uint8_t)KVRowKind::Selected);
    CHECK_EQ(f.tier.pinned_rows(), int64_t{0});
    REQUIRE_EQ(f.tier.complete_blocks(nullptr, 0), RAD_OK);
    CHECK_EQ(f.tier.deferred_frees(), int64_t{0});
    CHECK_EQ(f.tier.forgotten.load(), int64_t{0});

    /* Nothing pins it any more: the caller's statement frees the row, and the plane is whole. */
    CHECK_EQ(f.tier.evict(5), RAD_OK);
    CHECK_EQ(f.tier.row_of(5), int32_t{-1});
    CHECK_EQ(f.tier.free_rows(), int64_t{4});
}

/* ---------------- (15) the refusal's CLASS reaches the engine: a stale read is named (verdict 3) */
TEST(a_nomirror_stale_extent_refusal_is_named_class_3) {
    /* The shape the engine actually runs under NOMIRROR: the mirror is the one-block carve-skip
     * placeholder, so a stale extent has no fall-back and the step fails -- and until now the failure
     * reached the engine as "neither a resident row nor a store extent", which is false (the extent is
     * there, it is another incarnation's). block_verdict() names the third cause. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, "ph", /*verify=*/false,
                      /*placeholder=*/true), RAD_OK);
    const int32_t one[1] = { 5 };

    /* The build takes the row, the device writes it, the completion publishes the extent. */
    int64_t reserved = -1;
    REQUIRE_EQ(f.tier.reserve_rows(one, 1, &reserved), RAD_OK);
    CHECK_EQ(reserved, int64_t{1});
    const int32_t row5 = f.tier.row_of(5);
    REQUIRE(row5 >= 0);
    for (int64_t l = 0; l < kLayers; ++l)
        fill(f.tier.plane_layer(l) + (int64_t)row5 * kBbytes, kBbytes, uint64_t{5105});
    REQUIRE_EQ(f.tier.complete_blocks(one, 1), RAD_OK);
    REQUIRE(f.tier.store().extent_of(5) >= 0);
    REQUIRE_EQ(f.tier.evict(5), RAD_OK);

    /* The extent becomes another incarnation's, behind the tier's back. */
    REQUIRE(publish_foreign_extent(f.tier, 5, uint64_t{4242}) >= 0);

    /* The read is refused (NOMIRROR: no mirror to fall through to) and the class is named. */
    int64_t fetched = -1;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_E_STATE);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(f.tier.row_of(5), int32_t{-1});
    CHECK(f.tier.store().extent_of(5) >= 0);
    CHECK_EQ(f.tier.stale_extent.load(), int64_t{1});
    CHECK_EQ(f.tier.absent.load(), int64_t{0});
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
    CHECK_EQ(f.tier.io_fail.load(), int64_t{0});
    CHECK_EQ(f.tier.io_fail_write.load(), int64_t{0});
    CHECK_EQ(f.tier.fills_failed.load(), int64_t{1});
    CHECK_EQ(f.tier.store().crc_fail.load(), int64_t{0});
    CHECK_EQ(f.tier.store().read_io_fail.load(), int64_t{0});
    CHECK_EQ(f.tier.store().reads.load(), int64_t{1});
    CHECK_EQ(f.tier.block_verdict(5), 3);
    CHECK(f.tier.report().find("stale extent 1") != std::string::npos);
}

/* ------------- (16) the control: a stale read the tier RECOVERED from is no class at all */
TEST(a_served_stale_refusal_reports_no_class) {
    /* The same sequence with a real mirror bound: the stale read falls through to the mirror, the row
     * is published and the block is served -- `stale_extent` counts it, but no refusal reached a step,
     * so no class may survive it. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/false, /*wac=*/true, "ctl"), RAD_OK);
    const int32_t one[1] = { 5 };
    int64_t reserved = -1;
    REQUIRE_EQ(f.tier.reserve_rows(one, 1, &reserved), RAD_OK);
    CHECK_EQ(reserved, int64_t{1});
    const int32_t row5 = f.tier.row_of(5);
    REQUIRE(row5 >= 0);
    for (int64_t l = 0; l < kLayers; ++l)
        fill(f.tier.plane_layer(l) + (int64_t)row5 * kBbytes, kBbytes, uint64_t{5105});
    REQUIRE_EQ(f.tier.complete_blocks(one, 1), RAD_OK);
    REQUIRE_EQ(f.tier.evict(5), RAD_OK);
    REQUIRE(publish_foreign_extent(f.tier, 5, uint64_t{4242}) >= 0);

    int64_t fetched = -1;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);
    CHECK_EQ(fetched, int64_t{1});
    CHECK(f.tier.row_of(5) >= 0);
    CHECK_EQ(f.mismatch(5), int64_t{0});
    CHECK_EQ(f.tier.stale_extent.load(), int64_t{1});
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
    CHECK_EQ(f.tier.io_fail.load(), int64_t{0});
    CHECK_EQ(f.tier.block_verdict(5), 0);
}

/* ------- (17) the clear holds: a later foreign extent cannot resurrect an old stale class */
TEST(a_cleared_mark_never_reports_a_stale_class) {
    /* The mark is written by every read attempt (cleared at its start), so a read that refused for
     * ANOTHER reason cannot leave the previous refusal's class behind -- and the state alone would
     * not tell them apart: after a released extent and a fresh foreign write, row < 0, ext >= 0,
     * ext_inc_ != 0 and the incarnation differs, so the class-3 gate passes on the state. */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/true, /*wac=*/true, "clr", /*verify=*/false,
                      /*placeholder=*/true), RAD_OK);
    const int32_t one[1] = { 5 };
    int64_t reserved = -1;
    REQUIRE_EQ(f.tier.reserve_rows(one, 1, &reserved), RAD_OK);
    const int32_t row5 = f.tier.row_of(5);
    REQUIRE(row5 >= 0);
    for (int64_t l = 0; l < kLayers; ++l)
        fill(f.tier.plane_layer(l) + (int64_t)row5 * kBbytes, kBbytes, uint64_t{5105});
    REQUIRE_EQ(f.tier.complete_blocks(one, 1), RAD_OK);
    REQUIRE_EQ(f.tier.evict(5), RAD_OK);
    REQUIRE(publish_foreign_extent(f.tier, 5, uint64_t{4242}) >= 0);
    int64_t fetched = -1;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_E_STATE);
    REQUIRE_EQ(f.tier.block_verdict(5), 3);     /* the first refusal's class */
    CHECK_EQ(f.tier.stale_extent.load(), int64_t{1});

    /* The extent goes back: the next read is the NOMIRROR ABSENT arm, and that read must clear. */
    const int32_t ext0 = f.tier.store().extent_of(5);
    REQUIRE(ext0 >= 0);
    f.tier.store().release(ext0, 5);
    REQUIRE_EQ(f.tier.store().extent_of(5), int32_t{-1});
    fetched = -1;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_E_STATE);
    CHECK_EQ(f.tier.absent.load(), int64_t{1});
    CHECK_EQ(f.tier.stale_extent.load(), int64_t{1});

    /* A foreign extent lands again: the state is the class-3 gate's, the mark is not. */
    REQUIRE(publish_foreign_extent(f.tier, 5, uint64_t{7777}) >= 0);
    CHECK(f.tier.store().extent_of(5) >= 0);
    CHECK_EQ(f.tier.block_verdict(5), 0);

    /* A fresh read of the same block names it again. */
    fetched = -1;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_E_STATE);
    CHECK_EQ(f.tier.stale_extent.load(), int64_t{2});
    CHECK_EQ(f.tier.block_verdict(5), 3);
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
    CHECK_EQ(f.tier.io_fail.load(), int64_t{0});
    CHECK_EQ(f.tier.io_fail_write.load(), int64_t{0});
}

/* ----------------------- (18) a driver read refusal is named (verdict 4) and counted apart */
TEST(a_driver_read_refusal_is_named_class_4) {
    /* THE ORDER IS LOAD-BEARING: both blocks' extents are resident before the ring file is truncated,
     * so the read of block 6 is the one the driver refuses (a pwrite past the end of a truncated file
     * re-extends it, which would take the absent/CRC arm instead). */
    Fixture f;
    REQUIRE_EQ(f.open(/*rows=*/8, /*nomirror=*/false, /*wac=*/true, "io"), RAD_OK);
    const int32_t one[1] = { 5 };
    REQUIRE_EQ(f.tier.complete_blocks(one, 1), RAD_OK);
    int64_t fetched = 0;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_OK);   /* the one successful store read */
    CHECK_EQ(fetched, int64_t{1});
    CHECK_EQ(f.tier.store().reads.load(), int64_t{1});
    REQUIRE_EQ(f.tier.evict(5), RAD_OK);

    /* The ring file goes behind the store's back: a resident extent's transfer now fails. */
    REQUIRE_EQ(::truncate(f.path.c_str(), 0), 0);
    fetched = -1;
    REQUIRE_EQ(f.tier.ensure(5, &fetched), RAD_E_IO);
    CHECK_EQ(fetched, int64_t{0});
    CHECK_EQ(f.tier.fills_failed.load(), int64_t{1});
    CHECK_EQ(f.tier.absent.load(), int64_t{0});
    CHECK_EQ(f.tier.bad_blocks.load(), int64_t{0});
    CHECK_EQ(f.tier.io_fail.load(), int64_t{1});
    CHECK_EQ(f.tier.io_fail_write.load(), int64_t{0});   /* the read's counter, not the write's */
    CHECK_EQ(f.tier.store().read_io_fail.load(), int64_t{1});
    CHECK_EQ(f.tier.store().reads.load(), int64_t{1});
    CHECK_EQ(f.tier.block_verdict(5), 4);
    const std::string report = f.tier.report();
    CHECK(report.find("io_fail 1 (a read)") != std::string::npos);
    CHECK(report.find("write io_fail 0") != std::string::npos);
}

/* ----------------------- (19) the engine's by-name text names the tier's verdict class */
TEST(the_engine_refusal_text_names_the_tier_verdict_class) {
    /* g5's engine hand-off (review fix, 17.12.): the tier states classes 3 and 4 (block_verdict,
     * cases 17-18 above) and the engine's three refusal sites (the group fetch's stage run, rank 0's
     * strict latch, a follower's) render them through rad::kvstream::block_verdict_text. Until this
     * landed every site printed the class-2 sentence -- "it has neither a resident row nor a store
     * extent" -- for a stale or driver-refused read, a false cause that sends the operator to the
     * wrong fix (raise the row count, check adoption) instead of the incarnation/IO one.
     *
     * The strings are the spec's three mappings, exact: a site that swapped two of them, or that
     * folded 3/4 back into the absence sentence, fails here. */
    using rad::kvstream::block_verdict_text;
    const std::string c1 = "its store extent was refused by the checksum (a condemned block)";
    const std::string c3 = "its store extent belongs to an earlier incarnation of the id (the read was refused)";
    const std::string c4 = "the driver refused the transfer of its store extent (a read error, retried)";
    const std::string c2 = "it has neither a resident row nor a store extent";
    CHECK_EQ(std::string(block_verdict_text(1)), c1);
    /* CLASS 3 NAMES THE STALE READ, never the absence sentence. */
    CHECK_EQ(std::string(block_verdict_text(3)), c3);
    CHECK(std::string(block_verdict_text(3)).find("neither a resident row") == std::string::npos);
    /* CLASS 4 NAMES THE DRIVER'S REFUSAL. */
    CHECK_EQ(std::string(block_verdict_text(4)), c4);
    CHECK(std::string(block_verdict_text(4)).find("neither a resident row") == std::string::npos);
    /* Classes 0/2 keep the text they had, and the shim's -1 (no tier, or no verdict) too: the
     * fallthrough can never claim a class it was not given. */
    CHECK_EQ(std::string(block_verdict_text(0)), c2);
    CHECK_EQ(std::string(block_verdict_text(2)), c2);
    CHECK_EQ(std::string(block_verdict_text(-1)), c2);
    /* The S6 strict site's note is added to the fallthrough ONLY (an adopted block has no row until
     * the store backs it -- never true of a stale or IO refusal). */
    CHECK_EQ(std::string(block_verdict_text(2, /*adoption_hint=*/false)), c2);
    CHECK_EQ(std::string(block_verdict_text(2, /*adoption_hint=*/true)),
             c2 + " (an adopted block has no row until the store backs it)");
    CHECK_EQ(std::string(block_verdict_text(3, /*adoption_hint=*/true)), c3);
    CHECK_EQ(std::string(block_verdict_text(4, /*adoption_hint=*/true)), c4);
    /* Four classes, four different sentences: no two classes can be read as one cause. */
    CHECK(c1 != c2 && c1 != c3 && c1 != c4 && c2 != c3 && c2 != c4 && c3 != c4);
}

RAD_TEST_MAIN()
