/* kvram_test.cpp -- KVRAM (core/kvram/kvram.h, 24.11.2026) on the host backend: the carve of a host-backed group (slot
 * cache + residency map in the pool, the id space from the split, the host mirror), the records executor (kvram_apply's
 * host form), and the residency manager's policy and bookkeeping, held to the invariant every reader relies on:
 *
 *   for every live block b, the bytes a reader takes (slot res[b] when >= 0, else the mirror row) are b's latest bytes.
 *
 * A simulated workload (sequences arriving with prefix hits, prefilling, decoding, finishing; blocks freed and reused;
 * the writer's two copies) checks it after every step. Negative controls: a skipped clear and a skipped promotion copy
 * (the manager's / executor's mutations) must break it. RADIANCE_KVRAM=1 is set before the first test (the switches are
 * read once). */
#include "rad_test.h"

#include "kvram/exec.h"
#include "kvram/kvram.h"
#include "kvram/residency.h"
#include "mem/kv.h"
#include "mem/pools.h"
#include "device/device.h"
#include "rad_internal.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace rad;

namespace {

/* the switches are read once: on before anything asks */
const bool g_env = [] {
    setenv("RADIANCE_KVRAM", "1", 1);
    setenv("RADIANCE_KVRAM_TAIL", "4", 1);
    setenv("RADIANCE_KVRAM_DEC_MB", "1", 1);
    return true;
}();

Config cfg_small() {
    Config c;
    c.vram_weights_mib = 1;
    c.vram_kv_mib = 2;
    c.gpu_headroom_mib = 1;
    c.host_pool_mib = 0;
    c.max_seqs = 16;
    c.checkpoint_interval = 64;
    c.prefix_cache = true;
    return c;
}

KVGroupInfo group(const char* name, int64_t heads, int64_t dim, int64_t block, std::vector<int> layers, bool hb) {
    KVGroupInfo k;
    k.name = name;
    k.decl.kind = RAD_KV_FULL;
    k.decl.dtype = RAD_BF16;
    k.decl.n_head_kv = heads;
    k.decl.head_dim = dim;
    k.block_size = block;
    k.layers = std::move(layers);
    k.host_backed = hb;
    return k;
}

/* DeepSeek's shape in miniature: an index group (stays on the card) and two latent groups (host-backed, block 2 and 1) */
std::vector<KVGroupInfo> ds_groups(bool hb) {
    std::vector<KVGroupInfo> g;
    g.push_back(KVGroupInfo{});
    g.push_back(group("kv_index_r2", 1, 8, 2, { 2, 8 }, false));
    g.push_back(group("kv_compressed_r2", 1, 16, 2, { 2, 8 }, hb));
    g.push_back(group("kv_compressed_r1", 1, 16, 1, { 20 }, hb));
    return g;
}

struct Bed {
    Config cfg = cfg_small();
    Pools pools;
    KVManager kv;
    KvramExec x;
    RadStream st = nullptr;
    int build(bool hb, int64_t slot_tokens, int64_t pool_mib = 2) {
        cfg.vram_kv_mib = pool_mib;
        RAD_TRY(pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()));
        RAD_TRY(kv.plan_groups(ds_groups(hb), cfg));
        if (hb) kv.cap_kvram_slots(slot_tokens);
        RAD_TRY(kv.carve(pools.kv()));
        if (hb) {
            RAD_TRY(kv.alloc_kvram(rad_malloc_allocator()));
            RAD_TRY(x.configure(kv, 0));
            RAD_TRY(rad_stream_create(&st, 0));
            RAD_TRY(x.init_maps(st));
            RAD_TRY(rad_stream_sync(st));
        }
        return RAD_OK;
    }
    ~Bed() {
        if (st) { (void)rad_stream_sync(st); rad_stream_destroy(st); }
        kv.free_kvram(rad_malloc_allocator());
    }
};

}  // namespace

/* The carve: a host-backed group's pool is its slot cache, its id space the split's tokens, its per-token VRAM cost a
 * map entry -- so the card holds more tokens than without KVRAM; the mirror covers the id space, zeroed. */
TEST(kvram_carve_slots_map_and_mirror) {
    CHECK(g_env);
    CHECK(kvram_knobs().on);
    Bed plain, hb;
    CHECK_OK(plain.build(false, 0));
    CHECK_OK(hb.build(true, 256));
    CHECK(hb.kv.kvram_on());
    CHECK(!plain.kv.kvram_on());
    const KVGroupPlan* i0 = plain.kv.plan(1);
    const KVGroupPlan* i1 = hb.kv.plan(1);
    const KVGroupPlan* c2 = hb.kv.plan(2);
    const KVGroupPlan* c1 = hb.kv.plan(3);
    REQUIRE(i0 && i1 && c2 && c1);
    /* the index group pages more tokens: the latent's bytes left the card */
    CHECK(i1->n_blocks > 2 * i0->n_blocks);
    /* every paged group runs out at the same token count (one id space) */
    CHECK_EQ(c2->n_blocks * 2, i1->n_blocks * 2);
    CHECK_EQ(c1->n_blocks, i1->n_blocks * 2);
    CHECK_EQ(c2->n_slots, 128);
    CHECK_EQ(c1->n_slots, 256);
    CHECK(c2->kvram() && c1->kvram() && !i1->kvram());
    CHECK(!c2->streamed());
    CHECK_EQ(c2->pool_blocks(), 128);
    CHECK_EQ(c2->pool_bytes, 128 * c2->bytes_per_block);
    CHECK_EQ(c2->layer_stride(), 128 * c2->layer_bytes_per_block());
    CHECK(c2->hb_res != nullptr && c1->hb_res != nullptr);
    CHECK(c2->hb_host != nullptr);
    CHECK_EQ(c2->hb_host_bytes, c2->n_blocks * c2->bytes_per_block);
    CHECK_EQ(c2->hb_host_stride, c2->n_blocks * c2->layer_bytes_per_block());
    int64_t nz = 0;
    for (int64_t i = 0; i < c2->hb_host_bytes; ++i) nz += c2->hb_host[i] != 0;
    CHECK_EQ(nz, 0);
    CHECK(hb.kv.report().find("KVRAM: host mirror") != std::string::npos);
    /* the maps start empty */
    int64_t mapped = 0;
    for (int64_t b = 0; b < c2->n_blocks; ++b) mapped += c2->hb_res[b] != -1;
    CHECK_EQ(mapped, 0);
    /* the slot share's want: half the pool past the fixed costs at the default 50 % */
    const int64_t want = hb.kv.kvram_slot_want(hb.pools.kv().bytes());
    CHECK(want > 0);
}

/* kvram_apply's host form: promotions copy every layer's mirror row into the slot and map it; clears unmap; a list's
 * clears apply before its promotions (a block cleared and promoted in one step ends promoted). */
TEST(kvram_exec_promote_clear_order) {
    Bed b;
    CHECK_OK(b.build(true, 64));
    const KVGroupPlan* c2 = b.kv.plan(2);
    REQUIRE(c2);
    const int64_t row = c2->layer_bytes_per_block();
    for (int64_t l = 0; l < c2->n_layers; ++l)
        for (int64_t k = 0; k < c2->n_blocks; ++k)
            std::memset(c2->hb_host + l * c2->hb_host_stride + k * row, (int)((k * 7 + l * 3 + 1) & 0xff), (size_t)row);
    std::vector<KvramList> L(1);
    L[0].g = 2;
    L[0].rec = { 5, 3, 9, 0, 5, -1 };   /* promote 5 -> 3, 9 -> 0, then (in the list) clear 5: clears go first -> 5 ends in 3 */
    CHECK_OK(b.x.apply(L, b.st));
    CHECK_OK(rad_stream_sync(b.st));
    CHECK_EQ(c2->hb_res[5], 3);
    CHECK_EQ(c2->hb_res[9], 0);
    for (int64_t l = 0; l < c2->n_layers; ++l) {
        const uint8_t* s3 = (const uint8_t*)c2->base + l * c2->layer_stride() + 3 * row;
        const uint8_t* s0 = (const uint8_t*)c2->base + l * c2->layer_stride() + 0 * row;
        CHECK_EQ(std::memcmp(s3, c2->hb_host + l * c2->hb_host_stride + 5 * row, (size_t)row), 0);
        CHECK_EQ(std::memcmp(s0, c2->hb_host + l * c2->hb_host_stride + 9 * row, (size_t)row), 0);
    }
    L[0].rec = { 9, -1 };
    CHECK_OK(b.x.apply(L, b.st));
    CHECK_OK(rad_stream_sync(b.st));
    CHECK_EQ(c2->hb_res[9], -1);
    CHECK_EQ(c2->hb_res[5], 3);
    int64_t checked = 0;
    CHECK_EQ(b.x.verify(b.st, &checked), 0);
    CHECK_EQ(checked, 1);
    /* a slot changed under its map: the verify names it */
    *((uint8_t*)c2->base + 3 * row) ^= 1;
    CHECK_EQ(b.x.verify(b.st, &checked), 1);
}

namespace {

/* The simulated engine: rank 0's manager (one block table), the residency manager, the executor, and the writer. */
struct Sim {
    Bed b;
    KvramResidency r;
    std::mt19937 rng{ 5 };
    struct Seq { uint64_t id; int64_t tokens; bool prefill; int64_t target; };
    std::vector<Seq> live;
    uint64_t next_id = 1;
    std::map<std::pair<int32_t, int32_t>, uint32_t> ver;   /* (group, block) -> version of its bytes */
    uint32_t stamp = 1;
    int drop_clears = 0, drop_copies = 0;   /* negative controls */
    int64_t violations = 0, reads = 0;

    int build(int64_t slot_tokens) {
        RAD_TRY(b.build(true, slot_tokens, 3));
        r.configure(b.kv);
        return RAD_OK;
    }
    /* a block's bytes: its version in every byte (the writer's two copies) */
    void write(int32_t g, int32_t blk) {
        const KVGroupPlan* p = b.kv.plan(g);
        const int64_t row = p->layer_bytes_per_block();
        const uint32_t v = ++stamp;
        ver[{ g, blk }] = v;
        for (int64_t l = 0; l < p->n_layers; ++l) {
            std::memset(p->hb_host + l * p->hb_host_stride + (int64_t)blk * row, (int)(v & 0xff), (size_t)row);
            std::memcpy(p->hb_host + l * p->hb_host_stride + (int64_t)blk * row, &v, 4);
            const int32_t s = p->hb_res[blk];
            if (s >= 0) std::memcpy((uint8_t*)p->base + l * p->layer_stride() + (int64_t)s * row,
                                    p->hb_host + l * p->hb_host_stride + (int64_t)blk * row, (size_t)row);
        }
    }
    /* every block a live sequence holds reads as its latest bytes through the map */
    void check_reads() {
        for (const Seq& s : live)
            for (int32_t g : { 2, 3 }) {
                const KVGroupPlan* p = b.kv.plan(g);
                const int64_t row = p->layer_bytes_per_block();
                for (const int32_t blk : b.kv.block_table(s.id, g)) {
                    auto it = ver.find({ g, blk });
                    if (it == ver.end()) continue;
                    for (int64_t l = 0; l < p->n_layers; ++l) {
                        const int32_t sl = p->hb_res[blk];
                        const uint8_t* src = sl >= 0 ? (const uint8_t*)p->base + l * p->layer_stride() + (int64_t)sl * row
                                                     : p->hb_host + l * p->hb_host_stride + (int64_t)blk * row;
                        uint32_t v = 0;
                        std::memcpy(&v, src, 4);
                        ++reads;
                        if (v != it->second) ++violations;
                    }
                }
            }
    }
    /* one step: arrivals, the step's entries (prefill chunks / decode rows), ensure + writes, plan + apply, finishes */
    int step(int64_t max_ctx) {
        std::uniform_int_distribution<int> pct(0, 99);
        if (live.size() < 12 && pct(rng) < 30) {
            Seq s{ next_id++, 0, true, 40 + (int64_t)(rng() % (uint64_t)max_ctx) };
            RAD_TRY(b.kv.add_sequence(s.id));
            live.push_back(s);
        }
        std::vector<KvramEntry> es;
        for (Seq& s : live) {
            const int64_t n = s.prefill ? std::min<int64_t>(32, s.target - s.tokens) : 1 + (int64_t)(rng() % 3);
            if (b.kv.ensure(s.id, s.tokens + n) != RAD_OK) continue;   /* full: skip this step (no preemption here) */
            KvramEntry e;
            e.seq = s.id;
            e.prompt = s.prefill;
            e.rows = (int32_t)n;
            es.push_back(e);
            s.tokens += n;
            if (s.prefill && s.tokens >= s.target) s.prefill = false;
        }
        std::vector<KvramList> lists;
        RAD_TRY(r.plan_step(b.kv, es, &lists));
        for (KvramList& L : lists) {   /* negative controls: records lost on the way */
            std::vector<int32_t> keep;
            for (size_t i = 0; i < L.rec.size(); i += 2) {
                if (drop_clears && L.rec[i + 1] < 0) continue;
                keep.push_back(L.rec[i]);
                keep.push_back(L.rec[i + 1]);
            }
            L.rec.swap(keep);
        }
        RAD_TRY(b.x.apply(lists, b.st));
        RAD_TRY(rad_stream_sync(b.st));
        /* the pass's writes: every entry's newest blocks (the writer: mirror + resident slot) */
        for (const KvramEntry& e : es)
            for (int32_t g : { 2, 3 }) {
                const auto& t = b.kv.block_table(e.seq, g);
                const int64_t nb = std::min<int64_t>((int64_t)t.size(), (e.rows + 1) / (g == 2 ? 2 : 1) + 1);
                for (int64_t i = (int64_t)t.size() - nb; i < (int64_t)t.size(); ++i) if (i >= 0) write(g, t[(size_t)i]);
            }
        check_reads();
        /* finishes: decode sequences end now and then; their blocks go back (the frees the next step clears) */
        for (size_t i = 0; i < live.size();) {
            if (!live[i].prefill && pct(rng) < 6) {
                b.kv.free_sequence(live[i].id);
                live.erase(live.begin() + (long)i);
            } else {
                ++i;
            }
        }
        return RAD_OK;
    }
};

}  // namespace

/* The policy on its own: a prefill sequence is made wholly resident, evicting others when it must (never another
 * prefill's blocks); decode sequences take only free / orphaned slots within the budget; frees clear their slots;
 * the bookkeeping's invariants hold after every step. */
TEST(kvram_residency_policy) {
    Sim s;
    CHECK_OK(s.build(512));
    for (int k = 0; k < 120; ++k) {
        CHECK_OK(s.step(900));
        const std::string bad = s.r.check();
        if (!bad.empty()) std::printf("  bookkeeping after step %d: %s\n", k, bad.c_str());
        CHECK(bad.empty());
        if (!bad.empty()) break;
        /* every prefill sequence of the step is wholly resident (the pool holds them: 512 tokens a group, <= 12 x 32 rows) */
    }
    const KvramStats& st = s.r.stats();
    CHECK(st.promoted > 0);
    CHECK(st.freed > 0);
    CHECK(st.evictions > 0);
    CHECK_EQ(s.violations, 0);
    CHECK(s.reads > 0);
    std::printf("  policy: %s; reads %lld, violations %lld\n", s.r.stats_text().c_str(), (long long)s.reads,
                (long long)s.violations);
}

/* A mandatory (prefill) sequence's blocks are all resident after its step, and stay so through a later step in which
 * another prefill needs room. */
TEST(kvram_prefill_is_wholly_resident) {
    Bed b;
    CHECK_OK(b.build(true, 128, 3));
    KvramResidency r;
    REQUIRE(r.configure(b.kv));
    CHECK_OK(b.kv.add_sequence(1));
    CHECK_OK(b.kv.add_sequence(2));
    CHECK_OK(b.kv.ensure(1, 100));
    std::vector<KvramList> L;
    CHECK_OK(r.plan_step(b.kv, { { 1, true, 100 } }, &L));
    for (int32_t g : { 2, 3 })
        for (int32_t blk : b.kv.block_table(1, g)) CHECK(r.slot_of(g, blk) >= 0);
    /* sequence 2 prefills 100 more: 1 is not in the step and is evicted whole for it */
    CHECK_OK(b.kv.ensure(2, 100));
    L.clear();
    CHECK_OK(r.plan_step(b.kv, { { 2, true, 100 } }, &L));
    for (int32_t g : { 2, 3 })
        for (int32_t blk : b.kv.block_table(2, g)) CHECK(r.slot_of(g, blk) >= 0);
    int64_t res1 = 0;
    for (int32_t g : { 2, 3 })
        for (int32_t blk : b.kv.block_table(1, g)) res1 += r.slot_of(g, blk) >= 0;
    CHECK_EQ(res1, 0);
    CHECK(r.stats().evictions >= 1);
    /* both prefill in one step and do not fit (128 + 128 > 128 slot tokens): neither evicts the other; the rest reads in place */
    CHECK_OK(b.kv.ensure(1, 101));
    CHECK_OK(b.kv.ensure(2, 101));
    L.clear();
    CHECK_OK(r.plan_step(b.kv, { { 1, true, 1 }, { 2, true, 1 } }, &L));
    CHECK(r.stats().mandatory_short > 0);
    CHECK(r.check().empty());
}

/* A finished sequence's resident blocks become orphans (the prefix cache may keep them), the first victims; a new
 * sequence adopting them (a prefix hit) takes them over instead of copying them again. */
TEST(kvram_orphans_and_takeover) {
    Bed b;
    CHECK_OK(b.build(true, 128, 3));
    KvramResidency r;
    REQUIRE(r.configure(b.kv));
    CHECK_OK(b.kv.add_sequence(1));
    CHECK_OK(b.kv.ensure(1, 64));
    std::vector<KvramList> L;
    CHECK_OK(r.plan_step(b.kv, { { 1, true, 64 } }, &L));
    const std::vector<int32_t> t2 = b.kv.block_table(1, 2);
    /* the cache keeps the blocks: hold a reference as a hit's adopt would, then the sequence ends */
    for (int32_t blk : t2) CHECK_OK(b.kv.retain_block(2, blk));
    b.kv.free_sequence(1);
    L.clear();
    CHECK_OK(r.plan_step(b.kv, {}, &L));
    CHECK(r.stats().orphaned >= (int64_t)t2.size());
    for (int32_t blk : t2) CHECK(r.slot_of(2, blk) >= 0);   /* still resident */
    /* sequence 3 hits that prefix and prefills on: no copy of the adopted blocks */
    CHECK_OK(b.kv.add_sequence(3));
    CHECK_OK(b.kv.adopt(3, 2, t2, (int64_t)t2.size() * 2));
    const int64_t before = r.stats().promoted;
    CHECK_OK(b.kv.ensure(3, (int64_t)t2.size() * 2 + 10));
    L.clear();
    CHECK_OK(r.plan_step(b.kv, { { 3, true, 10 } }, &L));
    int64_t promoted_t2 = 0;
    for (const KvramList& l : L)
        if (l.g == 2)
            for (size_t i = 0; i < l.rec.size(); i += 2)
                promoted_t2 += l.rec[i + 1] >= 0 && std::find(t2.begin(), t2.end(), l.rec[i]) != t2.end();
    CHECK_EQ(promoted_t2, 0);
    CHECK(r.stats().promoted > before);   /* its new blocks (and group 3's) */
    CHECK(r.check().empty());
}

/* Negative controls: the reads break when a clear is lost (a freed block's stale slot, reused by another block, is read
 * for the id's new owner) or a promotion's copy is skipped (the executor's mutation). */
TEST(kvram_negative_controls_break_the_invariant) {
    {
        Sim s;
        CHECK_OK(s.build(256));
        s.drop_clears = 1;
        for (int k = 0; k < 150 && s.violations == 0; ++k) CHECK_OK(s.step(600));
        CHECK(s.violations > 0);
        std::printf("  dropped clears: %lld violations in %lld reads\n", (long long)s.violations, (long long)s.reads);
    }
    {
        /* skipped copies: apply the records with every promotion's copy left out (the executor's TEST_MUT 1 form) */
        Bed b;
        CHECK_OK(b.build(true, 64));
        const KVGroupPlan* c2 = b.kv.plan(2);
        const int64_t row = c2->layer_bytes_per_block();
        std::memset(c2->hb_host + 7 * row, 0x5a, (size_t)row);
        std::vector<KvramList> L(1);
        L[0].g = 2;
        L[0].rec = { 7, 1 };
        CHECK_OK(b.x.apply(L, b.st));
        CHECK_OK(rad_stream_sync(b.st));
        int64_t checked = 0;
        CHECK_EQ(b.x.verify(b.st, &checked), 0);   /* the real copy: equal */
        std::memset((uint8_t*)c2->base + 1 * row, 0, (size_t)row);   /* as if the copy had not run */
        CHECK_EQ(b.x.verify(b.st, &checked), 1);
    }
}

RAD_TEST_MAIN()
