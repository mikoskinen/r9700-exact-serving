/* kvslot_test.cpp -- Qwen build lane, lever KVSC (core/kvstream/slotc.h): the slot cache's one promise, held byte for byte
 * on the host backend: every byte a slot-view pass reads equals the byte today's one-layer stage would give it -- the
 * mirror's for its history, the identity store's for its own tokens -- under random schedules of conversations, prefill
 * pieces, their MTP history passes, decode (ring) steps with device rows, MIXED (stage-view) steps, frees and id reuse, at a
 * slot count that forces evictions. The identity store writes bytes DIFFERENT from the streamed store's on purpose (the
 * worst case: today's design does not need the two to agree, so neither may the cache). Each rule of the cache has a
 * mutation (KVSlotCache::test_mutation) that this test must catch, and the translated arrays are checked entry by entry.
 * The arch side (the identity store's operand) is in arch_test (a_slot_view_pass_..). */
#include "rad_test.h"

#include "device/device.h"
#include "kvstream/bind.h"
#include "kvstream/plan.h"
#include "kvstream/slotc.h"
#include "runtime/ctx.h"
#include "runtime/wtab.h"

#include <chrono>

#include <algorithm>
#include <cstring>
#include <map>
#include <random>
#include <vector>

using namespace rad;

namespace {

/* REQUIRE returns from a void function; the helpers below return values, so they stop here instead. */
#define MUST(x) do { if (!(x)) { fprintf(stderr, "MUST failed %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

constexpr int     L  = 3;          /* bound layers: 0..1 the trunk's, 2 the MTP head's */
constexpr int64_t BS = 4;          /* tokens a block */
constexpr int64_t BB = BS * 4;     /* bytes a block a layer: one uint32 a token */
constexpr int64_t NB = 4096;       /* the id space */
constexpr int64_t MB = 600;        /* the widest table (max_ctx / BS + 1) */
constexpr int64_t T  = 256;        /* max_tok */

struct World {
    std::vector<uint32_t> mirror;      /* [L][NB][BS] */
    std::vector<uint8_t>  pool;        /* the stage allocation: slots + the translated arrays */
    RadKVStream           m{};
    KVPoolBinding         kb;
    KVSlotCache           cache;
    RadStream             s = nullptr;
    uint32_t              ver = 1;
    std::mt19937          rng;
    std::vector<int32_t>  free_ids;
    int64_t               reads = 0, bad = 0, own_reads = 0;
    std::string           first_bad;

    explicit World(uint32_t seed, int mode) : rng(seed) {
        mirror.assign((size_t)(L * NB * BS), 0);
        pool.assign((size_t)(NB * BB), 0);   /* the one-layer stage's bytes: what kv_bind_slots lays the slots over */
        m.host = (uint8_t*)mirror.data();
        m.block_bytes = BB;
        m.host_layer_stride = NB * BB;
        m.host_bytes = L * NB * BB;
        kb.has_stage = true;
        kb.stage_apart = true;
        kb.pool_base = pool.data();
        kb.stage.bytes = NB * BB;
        kb.stage.layer_stride = NB * BB;
        kb.stage.depth = 1;
        kb.stage.shape0 = NB;
        kb.stage.base_off = 0;
        REQUIRE_EQ(kv_bind_slots(&kb, L, BB, 4, MB, T), RAD_OK);
        for (RadEvent& e : kb.slot_ev) REQUIRE(rad_event_create_local(&e) >= 0);
        REQUIRE(rad_stream_create(&s, 0) >= 0);
        std::vector<KVSlotRankIO> io{ KVSlotRankIO{ 0, s, &kb, &m } };
        REQUIRE_EQ(cache.configure(0, NB, L, BB, BS, kb.slot_n, 4, MB, T, mode, io), RAD_OK);
        for (int32_t i = (int32_t)NB - 1; i >= 0; --i) free_ids.push_back(i);
        std::shuffle(free_ids.begin(), free_ids.end() - 64, rng);   /* not always ascending: runs break */
    }
    ~World() { cache.fini(); if (s) rad_stream_destroy(s); }

    uint32_t& mir(int l, int32_t blk, int64_t off) { return mirror[(size_t)(((int64_t)l * NB + blk) * BS + off)]; }
    uint32_t& slotv(int l, int32_t slot, int64_t off) {
        return reinterpret_cast<uint32_t*>(pool.data())[(size_t)(((int64_t)l * kb.slot_n + slot) * BS + off)];
    }
    int32_t take_id() {
        if (free_ids.empty()) return -1;
        const int32_t id = free_ids.back();
        free_ids.pop_back();
        return id;
    }
    void give_id(int32_t id) {
        free_ids.insert(free_ids.begin() + (int64_t)(rng() % (free_ids.size() + 1)), id);
        cache.freed(0, id);   /* the KV manager's free hook */
    }
};

struct Conv {
    uint64_t             seq = 0;
    std::vector<int32_t> table;
    int32_t              len = 0;       /* tokens written */
    int32_t              lo = 0;        /* the lowest position a device row of it may write */
};

void ensure(World& w, Conv& c, int64_t upto) {
    while ((int64_t)c.table.size() * BS < upto) {
        const int32_t id = w.take_id();
        MUST(id >= 0);
        c.table.push_back(id);
    }
}

KVSlotBuild mk(int step, int phase, int dp, int64_t ntok, std::vector<KVSlotSeq> seqs, int64_t ndec,
               const std::vector<int32_t>* flat, int n_spec) {
    KVSlotBuild b;
    b.step = step; b.phase = phase; b.draft_pass = dp; b.n_tok = ntok; b.n_seq = (int64_t)seqs.size();
    b.n_spec = n_spec; b.n_seq_decode = ndec;
    int64_t pitch = 1;
    for (const KVSlotSeq& q : seqs) pitch = std::max<int64_t>(pitch, (int64_t)q.table->size() + 2);
    b.pitch = pitch;
    b.slot_h = flat ? flat->data() : nullptr;
    b.seqs = std::move(seqs);
    return b;
}

/* A slot-view (or stage-view) pass over one sequence's chunk [ctx, ctx + n) on layers [l0, l1): the stores, then the reads
 * of every position < ctx + n. Returns whether the build took the slot view. */
bool piece(World& w, Conv& c, int step, int dp, int32_t ctx, int32_t n, bool more, int l0, int l1) {
    ensure(w, c, ctx + n);
    std::vector<int32_t> flat((size_t)n);
    for (int32_t k = 0; k < n; ++k) {
        const int64_t p = ctx + k;
        flat[(size_t)k] = (int32_t)(c.table[(size_t)(p / BS)] * BS + p % BS);
    }
    KVSlotSeq q;
    q.seq = c.seq; q.ctx = ctx; q.n = n; q.more_prompt = more; q.table = &c.table;
    const int phase = dp == 0 ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
    KVSlotBuild b = mk(step, phase, dp, n, { q }, 0, &flat, 1);
    /* a history pass no wider than a verify takes the ring (kv_pass_view): no stage, nothing of the cache's to check */
    const bool ring = kv_pass_view(phase, n, 1, 1) == KVView::Ring;
    const int sv = w.cache.on_build(b);
    if (sv < 0) fprintf(stderr, "on_build -> %d (%s): %s\n", sv, rad_strerror(sv), rad_dev_last_error());
    MUST(sv >= 0);
    MUST((rad_stream_sync(w.s)) == (RAD_OK));
    /* the streamed store: the mirror, every layer of the pass */
    std::vector<uint32_t> own((size_t)(n * (l1 - l0)));
    for (int32_t k = 0; k < n; ++k)
        for (int l = l0; l < l1; ++l) {
            const int64_t p = ctx + k;
            const uint32_t v = w.ver++;
            w.mir(l, c.table[(size_t)(p / BS)], p % BS) = v;
            own[(size_t)(k * (l1 - l0) + (l - l0))] = v ^ 0x80000000u;   /* the identity store's bytes differ */
        }
    if (sv == 1) {
        /* the translated arrays: the table names slots, the flat slots follow them */
        const std::vector<int32_t>& tt = w.cache.last_table();
        const std::vector<int32_t>& tf = w.cache.last_flat();
        MUST(((int64_t)tf.size()) == ((int64_t)n));
        for (size_t i = 0; i < c.table.size(); ++i) {
            const int32_t sl = tt[i];
            CHECK(sl >= 0 && sl < w.kb.slot_n);
            CHECK_EQ(w.cache.block_of(sl), c.table[i]);
        }
        for (int32_t k = 0; k < n; ++k) {
            const int64_t p = ctx + k;
            CHECK_EQ(tf[(size_t)k], (int32_t)(tt[(size_t)(p / BS)] * BS + p % BS));
        }
        /* the identity store into the slots, then every read of the pass */
        for (int32_t k = 0; k < n; ++k)
            for (int l = l0; l < l1; ++l)
                w.slotv(l, tf[(size_t)k] / (int32_t)BS, tf[(size_t)k] % BS) = own[(size_t)(k * (l1 - l0) + (l - l0))];
        for (int64_t p = 0; p < ctx + n; ++p)
            for (int l = l0; l < l1; ++l) {
                const int32_t sl = tt[(size_t)(p / BS)];
                const uint32_t got = w.slotv(l, sl, p % BS);
                const uint32_t want = p >= ctx ? own[(size_t)((p - ctx) * (l1 - l0) + (l - l0))]
                                               : w.mir(l, c.table[(size_t)(p / BS)], p % BS);
                ++w.reads;
                if (p >= ctx) ++w.own_reads;
                if (got != want) {
                    if (!w.bad++)
                        w.first_bad = "step " + std::to_string(step) + " seq " + std::to_string(c.seq) + " pos " +
                                      std::to_string(p) + " layer " + std::to_string(l) + " ctx " + std::to_string(ctx);
                }
            }
    } else if (!ring) {
        /* today's one-layer stage view writes the allocation: what the cache held is gone */
        for (size_t i = 0; i < w.pool.size(); ++i) w.pool[i] = (uint8_t)(w.rng() & 0xff);
    }
    if (ctx + n > c.len) c.len = ctx + n;
    return sv == 1;
}

/* A decode (ring) step of `cs`: each writes [at, at + q) where `at` is its position on the card; `dev` rows pass an upper
 * bound as ctx (advance.h). The mirror only (the ring is not this cache's). */
void decode(World& w, std::vector<Conv*>& cs, int step, bool dev, int rewind) {
    std::vector<KVSlotSeq> qs;
    const int q = 2;
    std::vector<int32_t> at(cs.size());
    for (size_t i = 0; i < cs.size(); ++i) {
        Conv& c = *cs[i];
        at[i] = std::max<int32_t>(c.lo, c.len - rewind);
        ensure(w, c, at[i] + q + 4);
        KVSlotSeq s;
        s.seq = c.seq; s.ctx = dev ? at[i] + 3 : at[i]; s.n = q; s.dev = dev; s.table = &c.table;
        qs.push_back(s);
    }
    KVSlotBuild b = mk(step, RAD_PHASE_DECODE, 0, (int64_t)cs.size() * q, qs, (int64_t)cs.size(), nullptr, 1);
    MUST((w.cache.on_build(b)) == (0));
    for (size_t i = 0; i < cs.size(); ++i) {
        Conv& c = *cs[i];
        for (int k = 0; k < q; ++k)
            for (int l = 0; l < L; ++l) w.mir(l, c.table[(size_t)((at[i] + k) / BS)], (at[i] + k) % BS) = w.ver++;
        c.len = std::max(c.len, at[i] + q);
        if (!dev) c.lo = at[i];
    }
}

struct Result { int64_t reads = 0, bad = 0, slot_builds = 0, promoted = 0, kept = 0, wipes = 0, evicted = 0; bool free_ok = true;
                std::string first; };

Result run(uint32_t seed, int mode, int mutation, int turns) {
    KVSlotCache::test_mutation().store(mutation);
    Result r;
    {
        World w(seed, mode);
        std::vector<Conv> cv(10);
        for (size_t i = 0; i < cv.size(); ++i) cv[i].seq = 100 + i;
        int step = 0;
        for (int t = 0; t < turns; ++t) {
            Conv& c = cv[(size_t)(w.rng() % cv.size())];
            /* sometimes a conversation ends for good: its ids go back (and are reused by others) */
            if (c.len > 900 || (w.rng() % 23) == 0) {
                for (int32_t id : c.table) {
                    w.give_id(id);
                    if (w.cache.slot_of(id) != -1) r.free_ok = false;
                }
                c.table.clear(); c.len = 0; c.lo = 0; c.seq += 1000;
            }
            /* a prompt in pieces: each its trunk pass, then the history pass of the same step on the MTP layer */
            int32_t left = 1 + (int32_t)(w.rng() % 300);
            while (left > 0) {
                const int32_t n = std::min<int32_t>(left, 1 + (int32_t)(w.rng() % 120));
                left -= n;
                const int32_t ctx = c.len;
                ++step;
                if ((w.rng() % 11) == 0) {
                    /* a MIXED step: decode rows beside the piece -> today's stage view */
                    std::vector<int32_t> flat((size_t)n, 0);
                    ensure(w, c, ctx + n);
                    KVSlotSeq q; q.seq = c.seq; q.ctx = ctx; q.n = n; q.table = &c.table;
                    Conv& o = cv[(size_t)(w.rng() % cv.size())];
                    if (&o == &c || o.table.empty()) continue;
                    KVSlotSeq d; d.seq = o.seq; d.ctx = o.len; d.n = 2; d.table = &o.table;
                    ensure(w, o, o.len + 6);
                    KVSlotBuild b = mk(step, RAD_PHASE_MIXED, 0, n + 2, { d, q }, 1, &flat, 1);
                    MUST((w.cache.on_build(b)) == (0));
                    for (size_t i = 0; i < w.pool.size(); ++i) w.pool[i] = (uint8_t)(w.rng() & 0xff);
                    for (int32_t k = 0; k < n; ++k)
                        for (int l = 0; l < L; ++l)
                            w.mir(l, c.table[(size_t)((ctx + k) / BS)], (ctx + k) % BS) = w.ver++;
                    for (int k = 0; k < 2; ++k)
                        for (int l = 0; l < L; ++l)
                            w.mir(l, o.table[(size_t)((o.len + k) / BS)], (o.len + k) % BS) = w.ver++;
                    c.len = ctx + n; o.len += 2; o.lo = o.len;
                    continue;
                }
                piece(w, c, step, 0, ctx, n, left > 0, 0, L - 1);
                piece(w, c, step, -1, ctx, n, left > 0, L - 1, L);
                /* sometimes another conversation's decode step between the pieces */
                if (w.rng() % 2) {
                    std::vector<Conv*> ds;
                    for (Conv& o : cv) if (&o != &c && !o.table.empty() && (w.rng() % 3) == 0) ds.push_back(&o);
                    if (!ds.empty()) { ++step; decode(w, ds, step, (w.rng() % 3) == 0, 0); }
                }
            }
            c.lo = c.len;
            /* the reply: decode steps of this conversation, device rows among them */
            const int steps = 1 + (int)(w.rng() % 20);
            for (int k = 0; k < steps; ++k) {
                std::vector<Conv*> ds{ &c };
                ++step;
                decode(w, ds, step, k > 0 && (w.rng() % 2), 0);
            }
            /* rare: a ring pass rewriting the tail it holds in the cache (what rule R3 is for) */
            if ((w.rng() % 9) == 0 && c.len > 16) {
                std::vector<Conv*> ds{ &c };
                ++step;
                c.lo = std::max<int32_t>(0, c.len - 12);
                decode(w, ds, step, false, 12);
            }
        }
        r.reads = w.reads; r.bad = w.bad; r.first = w.first_bad;
        const KVSlotCache::Stats& st = w.cache.stats();
        r.slot_builds = st.slot_builds; r.promoted = st.promoted_blocks; r.kept = st.kept_blocks; r.wipes = st.wipes;
        r.evicted = st.evicted_blocks;
    }
    KVSlotCache::test_mutation().store(0);
    return r;
}

}  /* namespace */

TEST(a_slot_view_pass_reads_today_s_bytes_under_random_schedules) {
    if (!device_is_host()) SKIP("host backend only (the pool and the mirror are host arrays)");
    for (int mode : { 1, 2 })
        for (uint32_t seed : { 1u, 2u, 3u, 4u, 5u, 6u }) {
            const Result r = run(seed, mode, 0, 400);
            CHECK(r.reads > 100000);
            CHECK_EQ(r.bad, 0);
            if (r.bad) fprintf(stderr, "seed %u mode %d: %lld of %lld reads differ, first %s\n", seed, mode,
                               (long long)r.bad, (long long)r.reads, r.first.c_str());
            CHECK(r.free_ok);
            /* the schedule exercised what it is for */
            CHECK(r.slot_builds > 500);
            CHECK(r.kept > r.promoted);       /* most history stays on the card between pieces */
            CHECK(r.evicted > 0);             /* the slot count forced evictions */
            CHECK(r.wipes > 0);               /* MIXED steps dropped the cache */
        }
}

/* Every rule is load-bearing: break it and the reads (or the free check) say so. */
TEST(each_slot_cache_rule_has_a_mutation_the_model_catches) {
    if (!device_is_host()) SKIP("host backend only");
    for (int mut : { 1, 2, 3, 4, 5 }) {
        int64_t bad = 0;
        bool free_bad = false;
        for (uint32_t seed : { 1u, 2u, 3u, 4u, 5u, 6u }) {
            const Result r = run(seed, 1, mut, 400);
            bad += r.bad;
            free_bad = free_bad || !r.free_ok;
        }
        if (mut == 2) CHECK(free_bad);       /* the free hook: a freed id keeps no slot */
        else CHECK(bad > 0);
        fprintf(stderr, "mutation %d: %lld reads differ%s\n", mut, (long long)bad, free_bad ? ", a freed id kept its slot" : "");
    }
}

/* The layout: slots of every layer from the stage's base, the arrays past them, inside the stage's bytes. */
TEST(the_slot_view_is_carved_inside_the_stage_and_refused_without_a_stage_beside_the_ring) {
    KVPoolBinding kb;
    std::vector<uint8_t> pool((size_t)(NB * BB));
    kb.has_stage = true; kb.stage_apart = true; kb.pool_base = pool.data();
    kb.stage.bytes = NB * BB; kb.stage.base_off = 0;
    REQUIRE_EQ(kv_bind_slots(&kb, L, BB, 4, MB, T), RAD_OK);
    CHECK(kb.has_slots);
    CHECK_EQ(kb.slots.layer_stride, kb.slot_n * BB);
    CHECK_EQ(kb.slots.bytes, (int64_t)L * kb.slot_n * BB);
    CHECK((uint8_t*)kb.slot_table >= pool.data() + kb.slots.bytes);
    CHECK((uint8_t*)(kb.slot_flat + T) <= pool.data() + pool.size());
    CHECK((uint8_t*)kb.slot_flat >= (uint8_t*)(kb.slot_table + 4 * MB));
    CHECK(kb.slot_n > (NB * BB - 4 * MB * 4 - T * 4 - 512) / (L * BB) - 1);
    KVPoolBinding nb2;
    nb2.has_stage = true; nb2.stage_apart = false; nb2.pool_base = pool.data(); nb2.stage.bytes = NB * BB;
    CHECK(kv_bind_slots(&nb2, L, BB, 4, MB, T) < 0);   /* an aliased stage overwrites the ring: refused */
}

/* Unset = today: the switch reads 0, and a build is never told the slot view without a configured cache. */
TEST(the_lever_is_off_unless_the_start_sets_it) {
    kvstream_slot_test().store(-1);
    CHECK_EQ(kvstream_slot_mode(), 0);
    KVSlotCache c;
    KVSlotBuild b;
    CHECK_EQ(c.on_build(b), 0);
    CHECK(kvslot() == nullptr);
}

/* ON A CARD (skipped on the host backend; run on one card with ROCR_VISIBLE_DEVICES=<card>): the promotion path for real --
 * one DMA list a layer into the slots behind a ride (form 1) or at once on host-armed signals (form 2), each layer's event
 * waited on the compute stream as a pass's stores wait -- at the served geometry (13 bound layers of 2 KiB blocks, 4-token
 * blocks): a first piece's history of 7,168 blocks (28k tokens), then the continuation piece (its predecessor's 1,024 blocks
 * again), then a stage-like copy of the same history (13 lists of one contiguous range, what today's stage moves for a
 * contiguous history). Every promoted byte is read back and compared with the mirror. Prints the times (the one-card numbers
 * of READY's KVSC entry). */
TEST(on_a_card_promotion_lists_fill_the_slots_with_the_mirror_s_bytes) {
    if (device_is_host()) SKIP("needs a card (ROCR_VISIBLE_DEVICES=<card>)");
    const int Lc = 13;
    const int64_t BBc = 2048, BSc = 4, NBc = 131072, MBc = 65537, Tc = 4096, HIST = 7168;
    for (int mode : { 1, 2 }) {
        REQUIRE_EQ(rad_dev_set(0), RAD_OK);
        void* pool = rad_dev_alloc(NBc * BBc, RAD_MEM_DEVICE);
        void* mir = rad_dev_alloc((int64_t)Lc * NBc * BBc, RAD_MEM_HOST_MAPPED);
        REQUIRE(pool && mir);
        uint8_t* mh = (uint8_t*)rad_dev_host_ptr(mir);
        REQUIRE(mh != nullptr);
        for (int64_t i = 0; i < (int64_t)Lc * NBc * BBc / 8; ++i) ((uint64_t*)mh)[i] = (uint64_t)i * 0x9e3779b97f4a7c15ull + (uint64_t)mode;
        RadKVStream m{};
        m.host = (uint8_t*)rad_dev_device_ptr(mir);
        if (!m.host) m.host = mh;
        m.block_bytes = BBc; m.host_layer_stride = NBc * BBc; m.host_bytes = Lc * NBc * BBc;
        KVPoolBinding kb;
        kb.has_stage = true; kb.stage_apart = true; kb.pool_base = pool;
        kb.stage.bytes = NBc * BBc; kb.stage.layer_stride = NBc * BBc; kb.stage.depth = 1; kb.stage.shape0 = NBc;
        REQUIRE_EQ(kv_bind_slots(&kb, Lc, BBc, 4, MBc, Tc), RAD_OK);
        for (RadEvent& e : kb.slot_ev) REQUIRE(rad_event_create_local(&e) >= 0);
        RadStream st = nullptr;
        REQUIRE(rad_stream_create(&st, 0) >= 0);
        KVSlotCache cache;
        std::vector<KVSlotRankIO> io{ KVSlotRankIO{ 0, st, &kb, &m } };
        REQUIRE_EQ(cache.configure(0, NBc, Lc, BBc, BSc, kb.slot_n, 4, MBc, Tc, mode, io), RAD_OK);
        /* the history: runs of ~1,024 ascending ids at scattered places, as the allocator hands them out */
        std::mt19937 g(5);
        std::vector<int32_t> table;
        std::vector<int32_t> starts;
        for (int32_t b0 = 0; b0 + 1024 <= NBc; b0 += 2048) starts.push_back(b0);
        std::shuffle(starts.begin(), starts.end(), g);
        for (size_t i = 0; (int64_t)table.size() < HIST + 2048; ++i)
            for (int32_t k = 0; k < 1024; ++k) table.push_back(starts[i] + k);
        std::vector<int32_t> flat((size_t)Tc);
        auto build = [&](int step, int32_t ctx) {
            for (int64_t k = 0; k < Tc; ++k) {
                const int64_t p = ctx + k;
                flat[(size_t)k] = (int32_t)(table[(size_t)(p / BSc)] * BSc + p % BSc);
            }
            KVSlotSeq q; q.seq = 7; q.ctx = ctx; q.n = (int32_t)Tc; q.more_prompt = true; q.table = &table;
            KVSlotBuild b; b.step = step; b.phase = RAD_PHASE_PREFILL; b.n_tok = Tc; b.n_seq = 1; b.n_spec = 3;
            b.pitch = (int64_t)table.size() + 2; b.slot_h = flat.data(); b.seqs = { q };
            const auto t0 = std::chrono::steady_clock::now();
            const int sv = cache.on_build(b);
            /* the pass: every layer's store waits for its list */
            for (int l = 0; l < Lc; ++l) if (kb.slot_ev_live[(size_t)l]) MUST(rad_event_wait(st, kb.slot_ev[(size_t)l]) >= 0);
            MUST((rad_stream_sync(st)) == (RAD_OK));
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            MUST(sv == 1);
            return ms;
        };
        const double t1 = build(1, (int32_t)(HIST * BSc));
        const int64_t p1 = (int64_t)cache.last_promotions().size();
        /* read every promoted block back: its 13 rows are the mirror's */
        std::vector<uint8_t> back((size_t)(kb.slots.bytes));
        REQUIRE_EQ(rad_memcpy_async(back.data(), pool, kb.slots.bytes, st), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(st), RAD_OK);
        int64_t bad = 0;
        for (const auto& pr : cache.last_promotions())
            for (int l = 0; l < Lc; ++l)
                bad += std::memcmp(back.data() + ((int64_t)l * kb.slot_n + pr.second) * BBc,
                                   mh + (int64_t)l * NBc * BBc + (int64_t)pr.first * BBc, (size_t)BBc) != 0;
        CHECK_EQ(bad, 0);
        const double t2 = build(2, (int32_t)((HIST + 1024) * BSc));
        const int64_t p2 = (int64_t)cache.last_promotions().size();
        /* the stage-like copy: 13 lists of one contiguous HIST-block range each, behind a ride, the last waited */
        double t3 = 0;
        if (rad_xp_supported(0)) {
            std::vector<RadEvent> ev((size_t)Lc);
            for (RadEvent& e : ev) REQUIRE(rad_event_create_local(&e) >= 0);
            const auto t0 = std::chrono::steady_clock::now();
            void* mark = nullptr;
            REQUIRE_EQ(rad_ride(st, &mark), RAD_OK);
            WtabPatch arm;
            std::vector<uint32_t*> word((size_t)Lc);
            for (int l = 0; l < Lc; ++l) {
                REQUIRE_EQ(rad_event_dma(ev[(size_t)l], st, &word[(size_t)l]), RAD_OK);
                arm.dst[arm.n] = (void**)(void*)word[(size_t)l]; arm.val[arm.n] = (void*)(uintptr_t)1; ++arm.n;
            }
            REQUIRE(wtab_patch(arm, st) >= 0);
            for (int l = 0; l < Lc; ++l) {
                const uint64_t src = (uint64_t)(uintptr_t)(m.host + (int64_t)l * NBc * BBc);
                const uint64_t dst = (uint64_t)(uintptr_t)pool;
                const uint64_t len = (uint64_t)(HIST * BBc);
                REQUIRE_EQ(rad_xp_list(0, l == 0 ? mark : nullptr, 1, &src, &dst, &len, word[(size_t)l], 0, RAD_XP_NO_YIELD), RAD_OK);
            }
            rad_ride_release(mark, nullptr, 0);
            for (int l = 0; l < Lc; ++l) REQUIRE(rad_event_wait(st, ev[(size_t)l]) >= 0);
            REQUIRE_EQ(rad_stream_sync(st), RAD_OK);
            t3 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            for (RadEvent e : ev) rad_event_destroy(e);
        }
        const double mib1 = (double)(p1 * Lc * BBc) / (1024.0 * 1024.0), mib2 = (double)(p2 * Lc * BBc) / (1024.0 * 1024.0);
        const double mib3 = (double)(HIST * Lc * BBc) / (1024.0 * 1024.0);
        fprintf(stderr, "KVSC card form %d: slots %lld; first piece %lld blocks (%.1f MiB) %.2f ms = %.2f GB/s; continuation %lld "
                        "blocks (%.1f MiB) %.2f ms; stage-like 13 x %lld contiguous blocks (%.1f MiB) %.2f ms = %.2f GB/s; bytes "
                        "differing %lld\n", mode, (long long)kb.slot_n, (long long)p1, mib1, t1, mib1 * 1.048576 / t1,
                (long long)p2, mib2, t2, (long long)HIST, mib3, t3, t3 > 0 ? mib3 * 1.048576 / t3 : 0.0, (long long)bad);
        CHECK_EQ(p1, HIST);           /* the history, not the fresh blocks of the chunk */
        CHECK_EQ(p2, 1024);           /* the continuation re-copies its predecessor's blocks only */
        cache.fini();
        for (RadEvent e : kb.slot_ev) rad_event_destroy(e);
        rad_stream_destroy(st);
        rad_dev_free(pool, RAD_MEM_DEVICE);
        rad_dev_free(mir, RAD_MEM_HOST_MAPPED);
    }
}

RAD_TEST_MAIN()
