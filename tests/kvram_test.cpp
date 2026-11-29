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
#include <functional>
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

/* KVIX (28.11.2026): the index group host-backed too, in the STRICT class (rad_kv_group_host_backed_all) */
std::vector<KVGroupInfo> ds_groups_ix() {
    std::vector<KVGroupInfo> g = ds_groups(true);
    g[1].host_backed = true;
    g[1].hb_all = true;
    return g;
}

struct Bed {
    Config cfg = cfg_small();
    Pools pools;
    KVManager kv;
    KvramExec x;
    RadStream st = nullptr;
    int build(bool hb, int64_t slot_tokens, int64_t pool_mib = 2, int64_t ix_tokens = 0) {
        cfg.vram_kv_mib = pool_mib;
        RAD_TRY(pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()));
        RAD_TRY(kv.plan_groups(ix_tokens > 0 ? ds_groups_ix() : ds_groups(hb), cfg));
        if (hb) kv.cap_kvram_slots(slot_tokens);
        if (ix_tokens > 0) kv.cap_kvram_ix_slots(ix_tokens);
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

/* VRAM audit 26.11.: one sequence's pool counts the slot cache configure_kv will carve. On a plan whose slots are not set (the
 * budget's throwaway probe), pool_mib_for_tokens sizes them from the pool it tries (kvram_slot_want, 50 % of the pool past the
 * fixed costs), so the pool it returns, once configure_kv gives it that slot cache, still pages the tokens asked; the old probe
 * charged no slot cache and returned a pool whose carve paged fewer (MR-a's 16-27k-token caps on the pair). */
TEST(kvram_one_sequence_pool_counts_the_slot_cache) {
    CHECK(g_env);
    Config c = cfg_small();
    KVManager probe;
    CHECK_OK(probe.plan_groups(ds_groups(true), c));
    REQUIRE(probe.kvram_on());
    const int64_t MiB = 1ll << 20;
    for (int64_t want : { 4096ll, 65536ll, 262144ll }) {
        const int64_t mib = probe.pool_mib_for_tokens(want, 1 << 16);
        REQUIRE(mib > 0);
        /* configure_kv's order: the slot cache from this pool, then the paged split */
        const int64_t slots = probe.kvram_slot_want(mib * MiB);
        CHECK(slots > 0);
        KVManager k;
        CHECK_OK(k.plan_groups(ds_groups(true), c));
        k.cap_kvram_slots(slots);
        CHECK(k.paged_tokens(mib * MiB) >= want);
        /* the least such pool: one MiB less does not reach it */
        if (mib > 1) {
            KVManager k2;
            CHECK_OK(k2.plan_groups(ds_groups(true), c));
            k2.cap_kvram_slots(probe.kvram_slot_want((mib - 1) * MiB));
            CHECK(k2.paged_tokens((mib - 1) * MiB) < want);
        }
        /* the old probe (no slot cache charged) asks for less pool than the carve needs */
        KVManager old;
        CHECK_OK(old.plan_groups(ds_groups(true), c));
        int64_t lo = 0, hi = mib;
        while (hi - lo > 1) { const int64_t m = (lo + hi) / 2; if (old.paged_split_slots(m * MiB, 0, nullptr) >= want) hi = m; else lo = m; }
        CHECK(want < 65536 ? hi <= mib : hi < mib);   /* the miniature's MiB grain hides it at 4k tokens */
        fprintf(stderr, "  [vram audit] %lld tokens: pool %lld MiB with its slot cache (%lld slot tokens), %lld MiB without\n",
                (long long)want, (long long)mib, (long long)slots, (long long)hi);
    }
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
    /* lever KSL (tp8 loop D138): the slot cache's loan to a HOSTILE slab -- after every step's records and writes it puts 0xEE in
     * every slot the loan covers (every layer of both host-backed groups), as expert units would; the loan follows the spare at the end
     * of each step; a reclaim gives everything asked back at once */
    bool lend = false;
    int64_t keep = 16, lend_max = 0, hostile_slots = 0;
    int reclaims = 0;
    /* VRAM audit 26.11. (track K, RADIANCE_KVRAM_LEND_PAIR=1): a FOLLOWER node beside this leader -- its own carve of the same plan,
     * executor and residency in FOLLOW mode fed the leader's lists, its own writer copies, its own HOSTILE slab over the slots IT
     * lends (the free top of what the records left it), and its drain before each list (follow_need). f_skip_drain: the negative
     * control (Engine's RADIANCE_KVRAM_TEST_MUT=5). */
    bool fol = false, f_skip_drain = false;
    Bed fb;
    KvramResidency fr;
    int64_t f_violations = 0, f_reads = 0, f_hostile = 0, f_drains = 0, f_lend_max = 0, f_map_differs = 0, f_view_differs = 0;
    /* KVIX: the host-backed groups the writer / readers cover ({1, 2, 3} with the index group strict), and the strict group's
     * blocks of a step sequence NOT resident after the step's records (0 while the strict slot cache holds every live table) */
    std::vector<int32_t> hg = { 2, 3 };
    int64_t ix_nonres = 0, ix_checked = 0;
    /* lanes > 1: a step holds only the live sequences of lane (step number % lanes), a sequence's lane its id % lanes */
    int lanes = 1;
    int64_t stepno = 0;
    /* lever PSR (dev1129 KVS): a look at each step's entries + records right after the plan, and at the card's maps right after the
     * records are applied (before the pass's writes and the step's finishes) */
    std::function<void(const std::vector<KvramEntry>&, const std::vector<KvramList>&)> on_plan;
    std::function<void(const std::vector<KvramEntry>&)> after_apply;

    int build(int64_t slot_tokens, bool lend_mode = false, bool follower = false, int64_t ix_tokens = 0) {
        RAD_TRY(b.build(true, slot_tokens, 3, ix_tokens));
        if (ix_tokens > 0) hg = { 1, 2, 3 };
        lend = lend_mode;
        r.configure(b.kv, lend);
        if (lend) {
            r.set_lend_step(keep);
            r.set_reclaim([this](int64_t) -> int { ++reclaims; return RAD_OK; });
        }
        fol = follower;
        if (fol) {
            RAD_TRY(fb.build(true, slot_tokens, 3));
            if (!fr.configure(fb.kv, true, true)) return RAD_E_STATE;
        }
        return RAD_OK;
    }
    void hostile_fill_bed(Bed& bd, const KvramResidency& rr, int64_t* count) {
        for (int32_t g : { 2, 3 }) {
            const KVGroupPlan* p = bd.kv.plan(g);
            const int64_t row = p->layer_bytes_per_block();
            const int64_t lent = std::min<int64_t>(p->n_slots, rr.lend_tokens() / p->block_size);
            for (int64_t s = p->n_slots - lent; s < p->n_slots; ++s) {
                ++*count;
                for (int64_t l = 0; l < p->n_layers; ++l)
                    std::memset((uint8_t*)p->base + l * p->layer_stride() + s * row, 0xEE, (size_t)row);
            }
        }
    }
    void hostile_fill() { hostile_fill_bed(b, r, &hostile_slots); }
    int loan_tick() {
        const int64_t sp = r.spare_tokens(keep);
        RAD_TRY(r.set_lend(sp));
        lend_max = std::max(lend_max, r.lend_tokens());
        /* growing one block past the spare (with no keep) must be refused whenever a block sits right below it */
        return RAD_OK;
    }
    /* a block's bytes: its version in every byte (the writer's two copies; on the follower too, the same bytes) */
    void write(int32_t g, int32_t blk) {
        const uint32_t v = ++stamp;
        ver[{ g, blk }] = v;
        write_bed(b, g, blk, v);
        if (fol) write_bed(fb, g, blk, v);
    }
    void write_bed(Bed& bd, int32_t g, int32_t blk, uint32_t v) {
        const KVGroupPlan* p = bd.kv.plan(g);
        const int64_t row = p->layer_bytes_per_block();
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
        check_reads_bed(b, &reads, &violations);
        if (fol) check_reads_bed(fb, &f_reads, &f_violations);
    }
    void check_reads_bed(Bed& bd, int64_t* n_reads, int64_t* n_bad) {
        for (const Seq& s : live)
            for (int32_t g : hg) {
                const KVGroupPlan* p = bd.kv.plan(g);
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
                        ++*n_reads;
                        if (v != it->second) ++*n_bad;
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
        const int64_t lane = stepno++ % lanes;
        for (Seq& s : live) {
            if (lanes > 1 && (int64_t)(s.id % (uint64_t)lanes) != lane) continue;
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
        if (on_plan) on_plan(es, lists);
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
        if (after_apply) after_apply(es);
        if (hg.size() == 3)   /* KVIX: every step sequence's index blocks resident on the card's map */
            for (const KvramEntry& e : es) {
                const KVGroupPlan* p = b.kv.plan(1);
                for (const int32_t blk : b.kv.block_table(e.seq, 1)) {
                    ++ix_checked;
                    if (p->hb_res[blk] < 0) ++ix_nonres;
                }
            }
        if (fol) {   /* the follower: drain below the list's top promotion first (Engine::kvram_apply_words), apply, follow */
            const int64_t need = fr.follow_need(lists);
            if (need < fr.lend_tokens() && !f_skip_drain) {
                RAD_TRY(fr.set_lend(need));
                fr.note_reclaim();
                ++f_drains;
            }
            RAD_TRY(fb.x.apply(lists, fb.st));
            RAD_TRY(rad_stream_sync(fb.st));
            fr.follow(lists);
            /* its view = its card's map = the leader's view */
            for (int32_t g : { 2, 3 }) {
                const KVGroupPlan* p = fb.kv.plan(g);
                std::vector<int32_t> res(p->hb_res, p->hb_res + p->n_blocks);
                f_map_differs += fr.follow_differs(g, res);
                for (int64_t blk = 0; blk < p->n_blocks; ++blk) f_view_differs += fr.slot_of(g, (int32_t)blk) != r.slot_of(g, (int32_t)blk);
            }
        }
        /* the pass's writes: every entry's newest blocks (the writer: mirror + resident slot) */
        for (const KvramEntry& e : es)
            for (int32_t g : hg) {
                const auto& t = b.kv.block_table(e.seq, g);
                const int64_t bsz = b.kv.plan(g)->block_size;
                const int64_t nb = std::min<int64_t>((int64_t)t.size(), (e.rows + 1) / bsz + 1);
                for (int64_t i = (int64_t)t.size() - nb; i < (int64_t)t.size(); ++i) if (i >= 0) write(g, t[(size_t)i]);
            }
        /* lever KSL: the slab's fills land at any time while the loan covers a slot -- here after the step's records AND
         * writes, just before the readers, so a resident block in a lent slot cannot hide behind a fresh write */
        if (lend) hostile_fill();
        if (fol) hostile_fill_bed(fb, fr, &f_hostile);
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
        if (lend) RAD_TRY(loan_tick());
        if (fol) {   /* the follower's own loan: the free run above ITS highest occupied slot, less the keep */
            RAD_TRY(fr.set_lend(fr.spare_tokens(keep)));
            f_lend_max = std::max(f_lend_max, fr.lend_tokens());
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

/* Lever KSL (RADIANCE_KVRAM_LEND=1, tp8 loop D138): the slot cache lends its free top slots to a hostile slab that overwrites
 * every lent slot after each step's records; no reader ever takes a lent slot (0 violations), the bookkeeping's invariants hold
 * after every step (nothing at or above the live mark holds a block; the free slots are a min-heap), the loan really grows
 * (most of the cache lent at times) and prompts take lent slots back (reclaims) before evicting. */
TEST(kvram_lend_slots_to_a_hostile_slab) {
    Sim s;
    CHECK_OK(s.build(512, true));
    REQUIRE(s.r.lend_on());
    CHECK_EQ(s.r.lend_ceiling(), (int64_t)512);
    for (int k = 0; k < 160; ++k) {
        CHECK_OK(s.step(900));
        const std::string bad = s.r.check();
        if (!bad.empty()) std::printf("  bookkeeping after step %d: %s\n", k, bad.c_str());
        CHECK(bad.empty());
        if (!bad.empty()) break;
    }
    const KvramStats& st = s.r.stats();
    CHECK(st.promoted > 0);
    CHECK(st.freed > 0);
    CHECK(s.lend_max >= 256);          /* half of the 512-token cache lent at least once */
    CHECK(s.hostile_slots > 1000);     /* the slab really wrote lent slots */
    CHECK(s.reclaims > 0);             /* prompts took lent slots back */
    CHECK_EQ(st.lend_reclaims, (int64_t)s.reclaims);
    CHECK(s.reads > 0);
    CHECK_EQ(s.violations, 0);
    CHECK(s.r.stats_text().find("lever KSL: lent now ") != std::string::npos);
    std::printf("  KSL: %s; reads %lld, violations %lld, hostile slot writes %lld, the most lent %lld tokens, reclaims %d\n",
                s.r.stats_text().c_str(), (long long)s.reads, (long long)s.violations, (long long)s.hostile_slots,
                (long long)s.lend_max, s.reclaims);
}

/* The mark's rules on their own: slots go lowest first, the spare is the free run above the highest occupied slot less the keep,
 * a loan grows only over empty slots (one block past the spare is refused), shrinking always succeeds, and without lend mode
 * nothing can be lent (the stack order and today's stop line). */
TEST(kvram_lend_mark_rules) {
    Bed b;
    CHECK_OK(b.build(true, 128, 3));
    KvramResidency r;
    REQUIRE(r.configure(b.kv, true));
    CHECK_OK(b.kv.add_sequence(1));
    CHECK_OK(b.kv.ensure(1, 20));
    std::vector<KvramList> L;
    CHECK_OK(r.plan_step(b.kv, { { 1, true, 20 } }, &L));
    /* group 2 (block 2): 10 blocks in slots 0..9; group 3 (block 1): 20 blocks in slots 0..19 -- lowest first */
    for (int32_t g : { 2, 3 }) {
        const std::vector<int32_t>& t = b.kv.block_table(1, g);
        for (size_t i = 0; i < t.size(); ++i) CHECK_EQ(r.slot_of(g, t[i]), (int32_t)i);
    }
    /* free above: group 2 has 64 - 10 = 54 slots = 108 tokens, group 3 128 - 20 = 108 tokens */
    CHECK_EQ(r.spare_tokens(0), (int64_t)108);
    CHECK_EQ(r.spare_tokens(8), (int64_t)100);
    CHECK_EQ(r.spare_tokens(1000), (int64_t)0);
    CHECK_EQ(r.set_lend(110), RAD_E_STATE);   /* one group-2 slot (2 tokens) past the free run */
    CHECK_OK(r.set_lend(108));
    CHECK(r.check().empty());
    /* the sequence grows: no free slot below the mark and no reclaim hook -> its new blocks are read in place (mandatory short) */
    CHECK_OK(b.kv.ensure(1, 30));
    L.clear();
    CHECK_OK(r.plan_step(b.kv, { { 1, true, 10 } }, &L));
    CHECK(r.stats().mandatory_short > 0);
    CHECK(r.check().empty());
    /* with a hook, the same need takes the loan back first: the blocks land, nothing evicted -- in ONE drain: the walk's whole
     * remaining need (group 2: 10 tokens short of slots + the step) is asked at once, not a step at a time */
    int asked = 0;
    std::vector<int64_t> asks;
    r.set_reclaim([&](int64_t t) -> int { ++asked; asks.push_back(t); return RAD_OK; });
    r.set_lend_step(4);
    CHECK_OK(b.kv.ensure(1, 40));
    L.clear();
    const int64_t ev0 = r.stats().evictions;
    CHECK_OK(r.plan_step(b.kv, { { 1, true, 10 } }, &L));
    CHECK(asked > 0);
    CHECK(asked <= 2);   /* one a group at most */
    CHECK(r.lend_tokens() < 108);
    CHECK_EQ(r.stats().evictions, ev0);
    std::printf("  KSL reclaims for a 10-row step after 10 short: %d (asked down to", asked);
    for (int64_t t : asks) std::printf(" %lld", (long long)t);
    std::printf(" tokens)\n");
    for (int32_t g : { 2, 3 }) for (int32_t blk : b.kv.block_table(1, g)) CHECK(r.slot_of(g, blk) >= 0);
    CHECK(r.check().empty());
    /* shrinking always succeeds */
    CHECK_OK(r.set_lend(0));
    CHECK_EQ(r.lend_tokens(), (int64_t)0);
    /* no lend mode: nothing can be lent; the stop line has no KSL part */
    KvramResidency off;
    REQUIRE(off.configure(b.kv, false));
    CHECK(!off.lend_on());
    CHECK_OK(off.set_lend(0));
    CHECK_EQ(off.set_lend(2), RAD_E_STATE);
    CHECK_EQ(off.spare_tokens(0), (int64_t)0);
    CHECK(off.stats_text().find("lever KSL") == std::string::npos);
}

/* Negative control for KSL: a residency that ignores the live mark (test mutation 1) promotes into a lent slot when the cache
 * runs short; the hostile slab's writes then reach a reader -- violations > 0, or the bookkeeping check names the lent slot. */
TEST(kvram_lend_negative_control_is_caught) {
    Sim s;
    CHECK_OK(s.build(256, true));
    s.r.set_reclaim(nullptr);   /* no reclaim: the mutation's only way to a slot is a lent one */
    s.r.set_lend_test_mut(1);
    int64_t bad_checks = 0;
    for (int k = 0; k < 200 && s.violations == 0 && bad_checks == 0; ++k) {
        CHECK_OK(s.step(600));
        if (!s.r.check().empty()) ++bad_checks;
    }
    CHECK(s.violations > 0 || bad_checks > 0);
    std::printf("  KSL mutation 1 (live mark ignored): %lld violations in %lld reads, %lld failed checks\n", (long long)s.violations,
                (long long)s.reads, (long long)bad_checks);
}

/* VRAM audit 26.11. (track K, RADIANCE_KVRAM_LEND_PAIR=1): lever KSL on a pipeline. A follower in FOLLOW mode mirrors a lend-mode
 * leader's records under the same churn: after every list its view equals its card's map and the leader's view; it lends the free
 * top of its own slots to a hostile slab and drains below each list's highest promotion first, so no reader on either node ever
 * takes a lent slot (0 violations on both), its bookkeeping holds, and the loan is real (most of the cache lent at times). */
TEST(kvram_lend_pair_follower_mirrors_the_leader) {
    Sim s;
    CHECK_OK(s.build(512, true, true));
    REQUIRE(s.fr.follow_mode());
    REQUIRE(s.fr.lend_on());
    for (int k = 0; k < 160; ++k) {
        CHECK_OK(s.step(900));
        const std::string bad = s.r.check(), fbad = s.fr.check();
        if (!bad.empty() || !fbad.empty()) std::printf("  bookkeeping after step %d: leader '%s', follower '%s'\n", k, bad.c_str(), fbad.c_str());
        CHECK(bad.empty());
        CHECK(fbad.empty());
        if (!bad.empty() || !fbad.empty()) break;
    }
    CHECK_EQ(s.f_map_differs, 0);
    CHECK_EQ(s.f_view_differs, 0);
    CHECK(s.f_reads > 0);
    CHECK_EQ(s.f_violations, 0);
    CHECK_EQ(s.violations, 0);
    CHECK(s.f_hostile > 1000);       /* the follower's slab really wrote lent slots */
    CHECK(s.f_lend_max >= 256);      /* half of the cache lent at least once */
    CHECK(s.f_drains > 0);           /* lists promoted into lent slots: drained first */
    CHECK_EQ(s.fr.stats().lend_reclaims, s.f_drains);
    CHECK(s.fr.stats().promoted == s.r.stats().promoted);
    CHECK(s.fr.stats_text().find("follower (the leader's records") != std::string::npos);
    std::printf("  KSL pair: leader %s\n  follower %s; follower reads %lld, violations %lld, hostile slot writes %lld, the most lent %lld, "
                "drains %lld; view vs card %lld / vs leader %lld differing\n",
                s.r.stats_text().c_str(), s.fr.stats_text().c_str(), (long long)s.f_reads, (long long)s.f_violations,
                (long long)s.f_hostile, (long long)s.f_lend_max, (long long)s.f_drains, (long long)s.f_map_differs,
                (long long)s.f_view_differs);
}

/* VRAM audit 26.11. (track K, RADIANCE_KVRAM_ORPHAN_DROP=1): an ended sequence's resident blocks are cleared at its end (records
 * name them) instead of staying as orphans, the slots go back free (in lend mode the spare grows by them), a FOLLOWER mirrors the
 * clears, and a later prefix hit on the kept blocks promotes them again (the reads stay exact: the mirror holds every byte). */
TEST(kvram_orphan_drop_frees_the_slots_and_a_hit_promotes_again) {
    Bed b, fb;
    CHECK_OK(b.build(true, 128, 3));
    CHECK_OK(fb.build(true, 128, 3));
    KvramResidency r, fr;
    REQUIRE(r.configure(b.kv, true));
    REQUIRE(fr.configure(fb.kv, true, true));
    r.set_orphan_drop(true);
    fr.set_orphan_drop(true);   /* a follower never drops on its own: refused (it follows the records) */
    CHECK_OK(b.kv.add_sequence(1));
    CHECK_OK(b.kv.ensure(1, 64));
    std::vector<KvramList> L;
    CHECK_OK(r.plan_step(b.kv, { { 1, true, 64 } }, &L));
    fr.follow(L);
    const std::vector<int32_t> t2 = b.kv.block_table(1, 2);
    for (int32_t blk : t2) CHECK(r.slot_of(2, blk) >= 0);
    const int64_t spare0 = r.spare_tokens(0);
    for (int32_t blk : t2) CHECK_OK(b.kv.retain_block(2, blk));   /* the prefix cache keeps group 2's blocks */
    b.kv.free_sequence(1);
    L.clear();
    CHECK_OK(r.plan_step(b.kv, {}, &L));
    fr.follow(L);
    int64_t clears = 0;
    for (const KvramList& l : L)
        for (size_t i = 0; i < l.rec.size(); i += 2) clears += l.rec[i + 1] < 0;
    CHECK(clears >= (int64_t)t2.size());
    CHECK_EQ(r.stats().orphaned, (int64_t)0);
    CHECK(r.stats().orphans_dropped >= (int64_t)t2.size());
    for (int32_t blk : t2) { CHECK_EQ(r.slot_of(2, blk), -1); CHECK_EQ(fr.slot_of(2, blk), -1); }
    CHECK(r.spare_tokens(0) > spare0);
    CHECK_EQ(r.spare_tokens(0), (int64_t)128);   /* every slot free again */
    CHECK(r.check().empty());
    CHECK(fr.check().empty());
    CHECK(r.stats_text().find("orphans dropped at their sequence's end") != std::string::npos);
    CHECK(fr.stats_text().find("orphans dropped") == std::string::npos);
    /* a prefix hit on the kept blocks: they are promoted again from the mirror */
    CHECK_OK(b.kv.add_sequence(3));
    CHECK_OK(b.kv.adopt(3, 2, t2, (int64_t)t2.size() * 2));
    CHECK_OK(b.kv.ensure(3, (int64_t)t2.size() * 2 + 10));
    L.clear();
    CHECK_OK(r.plan_step(b.kv, { { 3, true, 10 } }, &L));
    fr.follow(L);
    int64_t again = 0;
    for (const KvramList& l : L)
        if (l.g == 2)
            for (size_t i = 0; i < l.rec.size(); i += 2)
                again += l.rec[i + 1] >= 0 && std::find(t2.begin(), t2.end(), l.rec[i]) != t2.end();
    CHECK_EQ(again, (int64_t)t2.size());
    for (int32_t blk : t2) { CHECK(r.slot_of(2, blk) >= 0); CHECK_EQ(fr.slot_of(2, blk), r.slot_of(2, blk)); }
    CHECK(r.check().empty());
    CHECK(fr.check().empty());
    std::printf("  orphan drop: %lld clears at the end, %lld re-promoted by the hit; %s\n", (long long)clears, (long long)again,
                r.stats_text().c_str());
}

/* Negative control for the pair form: the follower skips its drain (RADIANCE_KVRAM_TEST_MUT=5's rule) -- a promotion lands in a slot
 * its slab still writes, and a reader on the follower takes the slab's bytes (violations > 0) or its bookkeeping names a block at or
 * above the live mark. */
TEST(kvram_lend_pair_skipped_drain_is_caught) {
    Sim s;
    CHECK_OK(s.build(256, true, true));
    s.f_skip_drain = true;
    int64_t bad_checks = 0;
    for (int k = 0; k < 200 && s.f_violations == 0 && bad_checks == 0; ++k) {
        CHECK_OK(s.step(600));
        if (!s.fr.check().empty()) ++bad_checks;
    }
    CHECK(s.f_violations > 0 || bad_checks > 0);
    CHECK_EQ(s.violations, 0);   /* the leader is untouched */
    std::printf("  KSL pair, follower drain skipped: %lld violations in %lld follower reads, %lld failed checks\n",
                (long long)s.f_violations, (long long)s.f_reads, (long long)bad_checks);
}

/* ---------------------------------------------------------------- KVIX (28.11.2026): the index keys host-backed, the strict class */

/* The carve: the strict group's pool is ITS slot cache (cap_kvram_ix_slots' tokens, not the latent's), with a map and a mirror; per
 * token it costs a map entry, so the id space grows again past KVRAM's (the index keys were the card's last per-token cost). */
TEST(kvix_carve_strict_slots_map_and_mirror) {
    CHECK(g_env);
    Bed kvram, kvix;
    CHECK_OK(kvram.build(true, 256, 3));
    CHECK_OK(kvix.build(true, 256, 3, 1024));
    const KVGroupPlan* i0 = kvram.kv.plan(1);
    const KVGroupPlan* i1 = kvix.kv.plan(1);
    const KVGroupPlan* c2 = kvix.kv.plan(2);
    REQUIRE(i0 && i1 && c2);
    CHECK(!i0->kvram() && i1->kvram());
    CHECK(i1->hb_all && !c2->hb_all);
    CHECK(kvix.kv.kvram_ix_on() && !kvram.kv.kvram_ix_on());
    CHECK_EQ(i1->n_slots, 512);    /* 1024 strict tokens / block 2 */
    CHECK_EQ(c2->n_slots, 128);    /* the latent's 256 tokens / block 2 */
    CHECK_EQ(i1->pool_bytes, 512 * i1->bytes_per_block);
    CHECK(i1->hb_res != nullptr && i1->hb_host != nullptr);
    CHECK_EQ(i1->hb_host_bytes, i1->n_blocks * i1->bytes_per_block);
    CHECK(i1->n_blocks > i0->n_blocks);   /* more tokens: the index keys left the card */
    CHECK_EQ(i1->n_blocks, c2->n_blocks);
    std::printf("  KVIX carve: id space %lld blocks (KVRAM alone %lld), strict slots %lld, latent slots %lld\n", (long long)i1->n_blocks,
                (long long)i0->n_blocks, (long long)i1->n_slots, (long long)c2->n_slots);
}

/* The policy with a strict slot cache that holds every live table: after every step's records EVERY step sequence (prefill or
 * decode) has all its index blocks resident; the reads of all three groups are their latest bytes; the bookkeeping (pins = live
 * cov entries, maps agree, free slots empty) holds after every step; no live sequence is unpinned for room. */
TEST(kvix_policy_every_step_sequence_wholly_resident) {
    Sim s;
    CHECK_OK(s.build(256, false, false, 12 * 1000));
    for (int k = 0; k < 160; ++k) {
        CHECK_OK(s.step(900));
        const std::string bad = s.r.check();
        if (!bad.empty()) std::printf("  bookkeeping after step %d: %s\n", k, bad.c_str());
        CHECK(bad.empty());
        if (!bad.empty()) break;
    }
    const KvramStats& st = s.r.stats();
    CHECK(st.ix_promoted > 0);
    CHECK(st.ix_cleared > 0);
    CHECK_EQ(st.ix_unpins, 0);
    CHECK_EQ(st.ix_short, 0);
    CHECK_EQ(st.ix_rows_host, 0);
    CHECK_EQ(s.ix_nonres, 0);
    CHECK(s.ix_checked > 0);
    CHECK_EQ(s.violations, 0);
    CHECK(s.reads > 0);
    std::printf("  KVIX policy (strict cache holds all): %s; reads %lld, violations %lld, step index blocks checked %lld, not resident %lld\n",
                s.r.stats_text().c_str(), (long long)s.reads, (long long)s.violations, (long long)s.ix_checked, (long long)s.ix_nonres);
}

/* A strict slot cache smaller than the live tables, two lanes: sequences not in the step (the other lane's) are unpinned for room
 * (least recently stepped first) and, past that, rows are left in place -- the reads stay exact (the mirror's bytes), the
 * bookkeeping holds. */
TEST(kvix_tight_cache_unpins_and_reads_in_place_exactly) {
    Sim s;
    CHECK_OK(s.build(256, false, false, 1536));
    s.lanes = 2;
    for (int k = 0; k < 160; ++k) {
        CHECK_OK(s.step(900));
        const std::string bad = s.r.check();
        if (!bad.empty()) std::printf("  bookkeeping after step %d: %s\n", k, bad.c_str());
        CHECK(bad.empty());
        if (!bad.empty()) break;
    }
    const KvramStats& st = s.r.stats();
    CHECK(st.ix_unpins > 0);
    CHECK(st.ix_short > 0);
    CHECK_EQ(s.violations, 0);
    std::printf("  KVIX tight (1536 strict tokens, two lanes): %s; violations %lld in %lld reads\n", s.r.stats_text().c_str(), (long long)s.violations,
                (long long)s.reads);
}

/* Lanes: a sequence's pins survive the steps it is not in (another lane's), so its next step promotes only its new blocks; a
 * sequence that ends leaves its blocks resident and unpinned, and a prefix hit pins them again without a copy. */
TEST(kvix_pins_survive_other_lanes_and_a_hit_reuses_them) {
    Bed b;
    CHECK_OK(b.build(true, 128, 3, 512));
    KvramResidency r;
    REQUIRE(r.configure(b.kv));
    CHECK_OK(b.kv.add_sequence(1));
    CHECK_OK(b.kv.add_sequence(2));
    CHECK_OK(b.kv.ensure(1, 100));
    CHECK_OK(b.kv.ensure(2, 100));
    std::vector<KvramList> L;
    CHECK_OK(r.plan_step(b.kv, { { 1, true, 100 } }, &L));   /* lane A */
    CHECK_OK(r.plan_step(b.kv, { { 2, true, 100 } }, &L));   /* lane B */
    for (uint64_t q : { 1ull, 2ull })
        for (int32_t blk : b.kv.block_table(q, 1)) CHECK(r.slot_of(1, blk) >= 0);
    /* decode: one new token each, alternating lanes -- only the new blocks are promoted (block 2: one every other token) */
    const int64_t p0 = r.stats().ix_promoted;
    for (int k = 0; k < 8; ++k) {
        const uint64_t q = 1 + (uint64_t)(k & 1);
        CHECK_OK(b.kv.ensure(q, 100 + k / 2 + 1));
        L.clear();
        CHECK_OK(r.plan_step(b.kv, { { q, false, 1 } }, &L));
    }
    CHECK(r.stats().ix_promoted - p0 <= 4);
    CHECK_EQ(r.stats().ix_unpins, 0);
    for (uint64_t q : { 1ull, 2ull })
        for (int32_t blk : b.kv.block_table(q, 1)) CHECK(r.slot_of(1, blk) >= 0);
    /* sequence 1 ends, the cache keeps its index blocks: they stay resident, unpinned */
    const std::vector<int32_t> t1 = b.kv.block_table(1, 1);
    for (int32_t blk : t1) CHECK_OK(b.kv.retain_block(1, blk));
    b.kv.free_sequence(1);
    L.clear();
    CHECK_OK(r.plan_step(b.kv, {}, &L));
    for (int32_t blk : t1) CHECK(r.slot_of(1, blk) >= 0);
    CHECK(r.check().empty());
    /* a hit adopts them: pinned again, no promotion of an adopted block */
    CHECK_OK(b.kv.add_sequence(3));
    CHECK_OK(b.kv.adopt(3, 1, t1, (int64_t)t1.size() * 2));
    CHECK_OK(b.kv.ensure(3, (int64_t)t1.size() * 2 + 6));
    L.clear();
    CHECK_OK(r.plan_step(b.kv, { { 3, true, 6 } }, &L));
    int64_t again = 0;
    for (const KvramList& l : L)
        if (l.g == 1)
            for (size_t i = 0; i < l.rec.size(); i += 2)
                again += l.rec[i + 1] >= 0 && std::find(t1.begin(), t1.end(), l.rec[i]) != t1.end();
    CHECK_EQ(again, 0);
    for (int32_t blk : b.kv.block_table(3, 1)) CHECK(r.slot_of(1, blk) >= 0);
    CHECK(r.check().empty());
    std::printf("  KVIX lanes + hit: %s\n", r.stats_text().c_str());
}

/* Negative control: a lost clear (a freed index block's stale slot, reused for another block) is read for the id's new owner. */
TEST(kvix_negative_control_lost_clears_break_the_reads) {
    Sim s;
    CHECK_OK(s.build(256, false, false, 512));
    s.drop_clears = 1;
    for (int k = 0; k < 200 && s.violations == 0; ++k) CHECK_OK(s.step(600));
    CHECK(s.violations > 0);
    std::printf("  KVIX dropped clears: %lld violations in %lld reads\n", (long long)s.violations, (long long)s.reads);
}

RAD_TEST_MAIN()

/* ================================================================== lever PSR (dev1129 KVS track, 29.11.2026)
 * RADIANCE_KVRAM_PSR=1 (KvramResidency::set_psr): the latent slot cache serves prompt steps only. Held here: (1) on the simulated
 * workload (two lanes, a cache that churns) every reader still takes its block's latest bytes (0 violations), the bookkeeping holds,
 * NO record promotes a block of a sequence without prompt rows in that step (the base policy's decode promotions, counted on the same
 * seed, are > 0), and every prompt sequence is wholly resident on the card's map after its step's records whenever the step's need
 * fits the cache; (2) the victim order keeps a sequence still prefilling over one whose prompt is done (the base policy evicts the
 * least recently stepped, the prefilling one here); (3) a decode-only sequence is never promoted (base: from free slots within
 * RADIANCE_KVRAM_DEC_MB); (4) the dropped-clears control still breaks the reads under PSR. */
namespace {
struct PsrRun {
    int64_t violations = 0, reads = 0, dec_promotions = 0, pf_nonres = 0, pf_checked = 0, steps = 0;
    KvramStats st;
    std::string text, bad;
};
PsrRun psr_run(bool psr, int64_t slot_tokens, int lanes, int n_steps, int drop_clears = 0) {
    PsrRun out;
    Sim s;
    if (s.build(slot_tokens) != RAD_OK) { out.bad = "build"; return out; }
    s.r.set_psr(psr);
    s.lanes = lanes;
    s.drop_clears = drop_clears;
    int64_t over_before = 0, short_before = 0;
    s.on_plan = [&](const std::vector<KvramEntry>& es, const std::vector<KvramList>& lists) {
        for (const KvramList& L : lists)
            for (size_t i = 0; i + 1 < L.rec.size(); i += 2) {
                if (L.rec[i + 1] < 0) continue;
                bool prompt_block = false;
                for (const KvramEntry& e : es) {
                    if (!e.prompt) continue;
                    const auto& t = s.b.kv.block_table(e.seq, L.g);
                    if (std::find(t.begin(), t.end(), L.rec[i]) != t.end()) { prompt_block = true; break; }
                }
                if (!prompt_block) ++out.dec_promotions;
            }
    };
    s.after_apply = [&](const std::vector<KvramEntry>& es) {
        /* this step's need passed the cache (or a walk found no slot): its prompt rows read the rest in place, as counted */
        const bool over = s.r.stats().psr_over > over_before || s.r.stats().mandatory_short > short_before;
        over_before = s.r.stats().psr_over;
        short_before = s.r.stats().mandatory_short;
        if (over) return;
        for (const KvramEntry& e : es) {
            if (!e.prompt) continue;
            for (int32_t g : { 2, 3 }) {
                const KVGroupPlan* p = s.b.kv.plan(g);
                for (const int32_t blk : s.b.kv.block_table(e.seq, g)) {
                    ++out.pf_checked;
                    if (p->hb_res[blk] < 0) ++out.pf_nonres;
                }
            }
        }
    };
    for (int k = 0; k < n_steps; ++k) {
        if (s.step(900) != RAD_OK) { out.bad = "step"; break; }
        ++out.steps;
        const std::string bad = s.r.check();
        if (!bad.empty()) { out.bad = bad; break; }
        if (drop_clears && s.violations > 0) break;
    }
    out.violations = s.violations;
    out.reads = s.reads;
    out.st = s.r.stats();
    out.text = s.r.stats_text();
    return out;
}
}  // namespace

TEST(kvram_psr_prompt_steps_only_reads_exact) {
    for (const int lanes : { 1, 2 }) {
        const PsrRun base = psr_run(false, 512, lanes, 240), psr = psr_run(true, 512, lanes, 240);
        std::printf("  lanes %d, 512 slot tokens, 240 steps -- base: %lld decode promotions, decode rows %lld (%lld on a sequence not "
                    "wholly resident), evictions %lld, promoted %lld; PSR: %lld decode promotions, decode rows %lld (%lld not wholly "
                    "resident), evictions %lld, promoted %lld, prompt blocks checked resident %lld (%lld not), reads %lld, violations %lld\n"
                    "  PSR stop text: %s\n",
                    lanes, (long long)base.dec_promotions, (long long)base.st.dec_rows, (long long)base.st.dec_rows_host,
                    (long long)base.st.evictions, (long long)base.st.promoted, (long long)psr.dec_promotions, (long long)psr.st.dec_rows,
                    (long long)psr.st.dec_rows_host, (long long)psr.st.evictions, (long long)psr.st.promoted, (long long)psr.pf_checked,
                    (long long)psr.pf_nonres, (long long)psr.reads, (long long)psr.violations, psr.text.c_str());
        CHECK(base.bad.empty());
        CHECK(psr.bad.empty());
        CHECK_EQ(base.steps, 240);
        CHECK_EQ(psr.steps, 240);
        CHECK_EQ(base.violations, 0);
        CHECK_EQ(psr.violations, 0);
        CHECK(psr.reads > 0);
        CHECK(base.dec_promotions > 0);      /* the base policy promotes decode sequences ... */
        CHECK_EQ(psr.dec_promotions, 0);     /* ... PSR never */
        CHECK(psr.pf_checked > 0);
        CHECK_EQ(psr.pf_nonres, 0);          /* every prompt sequence wholly resident after its step's records */
        CHECK(psr.st.promoted > 0);
        CHECK(psr.st.evictions > 0);
        CHECK(psr.st.psr_need_max > 0);
        CHECK(psr.st.psr_need_steps > 0);
        CHECK(psr.st.psr_dec_skipped > 0);
        CHECK(psr.st.dec_rows_host > 0);
        CHECK(psr.text.find("; lever PSR (prompt steps only): the largest step's mandatory need ") != std::string::npos);
        CHECK(base.text.find("lever PSR") == std::string::npos);
    }
    /* a cache that holds most steps' prompt sequences (4096 slot tokens; the workload's tables reach ~940 tokens, 12 live): few
     * steps past it, so the wholly-resident claim is held on most steps */
    {
        const PsrRun roomy = psr_run(true, 4096, 2, 240);
        std::printf("  PSR at 4096 slot tokens, 2 lanes: steps past the cache %lld of %lld, prompt blocks checked resident %lld (%lld not), "
                    "decode promotions %lld, reads %lld, violations %lld; %s\n",
                    (long long)roomy.st.psr_over, (long long)roomy.st.psr_need_steps, (long long)roomy.pf_checked, (long long)roomy.pf_nonres,
                    (long long)roomy.dec_promotions, (long long)roomy.reads, (long long)roomy.violations, roomy.text.c_str());
        CHECK(roomy.bad.empty());
        CHECK_EQ(roomy.violations, 0);
        CHECK_EQ(roomy.dec_promotions, 0);
        CHECK_EQ(roomy.pf_nonres, 0);
        CHECK(roomy.pf_checked > 0);
        CHECK(roomy.st.psr_over * 4 < roomy.st.psr_need_steps);   /* most steps fit */
    }
    /* a cache that one step's prompts can pass (64 slot tokens against up to 12 prompts of 32 rows): over-steps are counted, the
     * rest is read in place, every read still the latest bytes */
    const PsrRun tight = psr_run(true, 64, 2, 200);
    std::printf("  PSR at 64 slot tokens: steps past the cache %lld of %lld, prompt blocks left in place %lld, reads %lld, violations %lld\n",
                (long long)tight.st.psr_over, (long long)tight.st.psr_need_steps, (long long)tight.st.mandatory_short,
                (long long)tight.reads, (long long)tight.violations);
    CHECK(tight.bad.empty());
    CHECK_EQ(tight.violations, 0);
    CHECK(tight.st.psr_over > 0);
    CHECK(tight.st.mandatory_short > 0);
}

TEST(kvram_psr_victims_keep_a_prefilling_sequence) {
    for (const bool psr : { false, true }) {
        Bed b;
        CHECK_OK(b.build(true, 128, 3));
        KvramResidency r;
        REQUIRE(r.configure(b.kv));
        r.set_psr(psr);
        REQUIRE(r.psr() == psr);
        std::vector<KvramList> L;
        for (uint64_t id : { 1u, 2u, 3u }) CHECK_OK(b.kv.add_sequence(id));
        CHECK_OK(b.kv.ensure(1, 60));
        CHECK_OK(r.plan_step(b.kv, { { 1, true, 60 } }, &L));   /* 1 prefills (step 1) */
        CHECK_OK(b.kv.ensure(2, 50));
        CHECK_OK(r.plan_step(b.kv, { { 2, true, 50 } }, &L));   /* 2 prefills its first chunk (step 2) */
        CHECK_OK(b.kv.ensure(1, 61));
        CHECK_OK(r.plan_step(b.kv, { { 1, false, 1 } }, &L));   /* 1 decodes (step 3): its prompt is done */
        CHECK_OK(b.kv.ensure(3, 60));
        CHECK_OK(r.plan_step(b.kv, { { 3, true, 60 } }, &L));   /* 3 prefills: 60 + 50 + 60 > 128 tokens -> one victim */
        auto resident = [&](uint64_t id) {
            int64_t res = 0, n = 0;
            for (int32_t g : { 2, 3 })
                for (int32_t blk : b.kv.block_table(id, g)) { ++n; res += r.slot_of(g, blk) >= 0; }
            return std::make_pair(res, n);
        };
        const auto r1 = resident(1), r2 = resident(2), r3 = resident(3);
        std::printf("  %s: resident blocks -- 1 (prompt done) %lld / %lld, 2 (still prefilling) %lld / %lld, 3 (this step's prompt) %lld / %lld; "
                    "evictions %lld (PSR: %lld done, %lld prefilling)\n",
                    psr ? "PSR" : "base", (long long)r1.first, (long long)r1.second, (long long)r2.first, (long long)r2.second,
                    (long long)r3.first, (long long)r3.second, (long long)r.stats().evictions, (long long)r.stats().psr_victims_done,
                    (long long)r.stats().psr_victims_pf);
        CHECK_EQ(r3.first, r3.second);
        CHECK_EQ(r.stats().evictions, 1);
        if (psr) {
            CHECK_EQ(r2.first, r2.second);   /* the prefilling sequence kept */
            CHECK_EQ(r1.first, 0);           /* the one whose prompt is done evicted, though stepped more recently */
            CHECK_EQ(r.stats().psr_victims_done, 1);
            CHECK_EQ(r.stats().psr_victims_pf, 0);
        } else {
            CHECK_EQ(r2.first, 0);           /* the base policy: the least recently stepped */
            CHECK(r1.first > 0);
        }
        CHECK(r.check().empty());
    }
}

/* dev1129 KVS round 2 (lever PSG's reading): the PSR part's 'steps past with two or more prompt sequences' and 'the most prompt
 * sequences a step' -- a 128-token cache: a lone 160-token prompt passes the slots (over 1, multi 0), two prompts of 60 + 90 tokens in one
 * step pass them (over 2, multi 1), two of 40 + 50 do not (over 2, multi 1); the most prompt sequences a step 2; off without PSR */
TEST(kvram_psr_counts_steps_past_the_slots_with_two_or_more_prompts) {
    for (const bool psr : { false, true }) {
        Bed b;
        CHECK_OK(b.build(true, 128, 3));
        KvramResidency r;
        REQUIRE(r.configure(b.kv));
        r.set_psr(psr);
        std::vector<KvramList> L;
        for (uint64_t id : { 1u, 2u, 3u, 4u, 5u }) CHECK_OK(b.kv.add_sequence(id));
        CHECK_OK(b.kv.ensure(1, 160));
        CHECK_OK(r.plan_step(b.kv, { { 1, true, 160 } }, &L));
        CHECK_OK(b.kv.ensure(2, 60));
        CHECK_OK(b.kv.ensure(3, 90));
        CHECK_OK(r.plan_step(b.kv, { { 2, true, 60 }, { 3, true, 90 } }, &L));
        CHECK_OK(b.kv.ensure(4, 40));
        CHECK_OK(b.kv.ensure(5, 50));
        CHECK_OK(r.plan_step(b.kv, { { 4, true, 40 }, { 5, true, 50 }, { 1, false, 1 } }, &L));
        const KvramStats& st = r.stats();
        std::printf("  %s: steps past the slots %lld, of them with two or more prompt sequences %lld; the most prompt sequences a step %lld\n",
                    psr ? "PSR" : "base", (long long)st.psr_over, (long long)st.psr_over_multi, (long long)st.psr_prompt_seqs_max);
        if (psr) {
            CHECK_EQ(st.psr_over, 2);
            CHECK_EQ(st.psr_over_multi, 1);
            CHECK_EQ(st.psr_prompt_seqs_max, 2);
            CHECK(r.stats_text().find("steps past with two or more prompt sequences 1, the most prompt sequences a step 2") != std::string::npos);
        } else {
            CHECK_EQ(st.psr_over, 0);
            CHECK_EQ(st.psr_over_multi, 0);
            CHECK(r.stats_text().find("two or more prompt sequences") == std::string::npos);
        }
        CHECK(r.check().empty());
    }
}

TEST(kvram_psr_decode_sequence_never_promoted) {
    for (const bool psr : { false, true }) {
        Bed b;
        CHECK_OK(b.build(true, 512, 3));
        KvramResidency r;
        REQUIRE(r.configure(b.kv));
        r.set_psr(psr);
        CHECK_OK(b.kv.add_sequence(7));
        CHECK_OK(b.kv.ensure(7, 40));   /* e.g. a resumed sequence whose history came from the cache: decode rows only */
        std::vector<KvramList> L;
        CHECK_OK(r.plan_step(b.kv, { { 7, false, 3 } }, &L));
        int64_t promos = 0;
        for (const KvramList& l : L)
            for (size_t i = 0; i + 1 < l.rec.size(); i += 2) promos += l.rec[i + 1] >= 0;
        std::printf("  %s: a decode-only 40-token sequence -> %lld promotions, decode rows %lld of which %lld not wholly resident\n",
                    psr ? "PSR" : "base", (long long)promos, (long long)r.stats().dec_rows, (long long)r.stats().dec_rows_host);
        if (psr) {
            CHECK_EQ(promos, 0);
            CHECK_EQ(r.stats().dec_rows_host, 3);
            CHECK(r.stats().psr_dec_skipped > 0);
        } else {
            CHECK(promos > 0);
        }
        CHECK(r.check().empty());
    }
}

TEST(kvram_psr_negative_control_dropped_clears_caught) {
    const PsrRun c = psr_run(true, 256, 2, 200, 1);
    std::printf("  PSR + dropped clears: %lld violations in %lld reads (%lld steps)\n", (long long)c.violations, (long long)c.reads,
                (long long)c.steps);
    CHECK(c.violations > 0);
}

/* Lever PSR's KVIX sizing stat: under PSR the stop text names the most strict slots pinned at once; check() holds the running count
 * against the slots' pins after every step (a KVIX workload at two lanes, the strict cache roomy and tight). */
TEST(kvram_psr_kvix_pinned_max_is_counted_exactly) {
    for (const int64_t ix : { 4096ll, 512ll }) {
        Sim s;
        CHECK_OK(s.build(512, false, false, ix));
        s.r.set_psr(true);
        s.lanes = 2;
        std::string bad;
        for (int k = 0; k < 200 && bad.empty(); ++k) {
            CHECK_OK(s.step(900));
            bad = s.r.check();
        }
        if (!bad.empty()) std::printf("  bookkeeping: %s\n", bad.c_str());
        CHECK(bad.empty());
        CHECK_EQ(s.violations, 0);
        const KvramStats& st = s.r.stats();
        const std::string t = s.r.stats_text();
        std::printf("  KVIX %lld strict tokens + PSR: pinned at most %lld of %lld strict slots (now %lld), unpins for room %lld, reads %lld, "
                    "violations %lld\n", (long long)ix, (long long)st.ix_pinned_max, (long long)st.ix_slots, (long long)st.ix_pinned_now,
                    (long long)st.ix_unpins, (long long)s.reads, (long long)s.violations);
        CHECK(st.ix_pinned_max > 0);
        CHECK(st.ix_pinned_max <= st.ix_slots);
        CHECK(st.ix_pinned_max >= st.ix_pinned_now);
        CHECK(t.find("; KVIX strict slots pinned at most ") != std::string::npos);
    }
}
