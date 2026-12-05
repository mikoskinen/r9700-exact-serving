/* kvbksr_replay_test.cpp -- lever BKSR on the Qwen 4 core at Qwen 4's 1M geometry (1M-AUDIT-1204 row 2b; branch
 * qwen4-prelim-core-bksr, 04.12.2026): a host REPLAY of AgentX full-data conversations (BKSR_REPLAY_IN, written by
 * ~/gpu/qwen-port/qwen4/scripts/bksr_trace.py from the DATASET=full trace cc-traces-weka-062126: lines 'user turn in out hit')
 * through TWO worlds of the REAL KVManager + KVBks run in lockstep -- A with today's copies (RADIANCE_FN4_BKS_RANGES unset: one
 * rad_memcpy_async a (run, layer) segment) and B with lever BKSR (one rad_memcpy_ranges_async a list a rank) -- on host-backend
 * streams, at Qwen 4's block-key group (kv_qsa_bkey: 11 layers = 10 QSA + MTP, a bf16 128-dim key a 4-token block = 256 B a
 * layer), --max-model-len 1,048,576, a KVS_CTX id-space budget, BKS slots under the conversations' total (so a returning
 * session's evicted prefix is reloaded, the 1M stall) and lever HSHARE's shared block-key host copy (every rank reads and
 * writes rank 0's, as FORM.q4g3's HSHARE 2 / 3).
 *
 * The driver makes every decision once and applies it to both worlds: users replay their windows' turns in order (a turn
 * adopts the cached prefix its hash_ids share with the user's previous turn, prefills the rest in pieces of at most
 * BKSR_PIECE rows a step beside the decoders, decodes min(out, BKSR_OUTCAP) tokens with 0-3 drafts and rejection, publishes
 * its whole blocks to the cache, finishes); admission is first fit in ready order while the running set's worst case stays
 * under the slots (a head waiting BKSR_AGE steps blocks the others), and the cache gives up its least recently used
 * conversation when the id space would not hold a new turn.
 *
 * Rule A, checked at EVERY build: the copy decisions (rank 0's write-back and load lists as offsets) equal A vs B; every
 * block table a pass reads translates to the same slots; after the copies every byte a write-back or load wrote equals A vs
 * B on every rank, and equals the bytes the block was written with (each block's bytes derive from a tag); sampled reads of
 * every row's complete blocks through the translated table equal their written bytes; every pool and the host copy equal A
 * vs B every BKSR_FULLCMP builds and at the end; the KVBks counters equal A vs B. Plan hash = FNV over every build's lists
 * and the tables its passes read (A and B printed). BKSR_MUT=<m> breaks rule m (KVBks::test_mutation) in B's copies only
 * and BKSR_EXPECT_DIFF=1 then wants a difference (the control: the comparison has teeth).
 * qwen4-bksh lever BKSH (BKSR_BKSH=1|3, 05.12.2026): both worlds shard the block keys over the ranks (kvstream/plan.h): a pass writes a
 * completed block j only on its owner rank (slot % ranks) at the compact row (mode 3: also every rank's today's row), every rank's
 * lists carry its class (KVBks::lists ri), the checks read a block on its owner at the compact row (block j's slot must be of class
 * (j / 16) % ranks), and the per-class pinned counts are printed (the capacity read: BKSR_BKS x ranks at the same bytes a card).
 * Without BKSR_REPLAY_IN: nothing (passes). */
#include "rad_test.h"

#include "kvstream/bks.h"
#include "kvstream/plan.h"
#include "mem/kv.h"
#include "mem/pools.h"
#include "rad_internal.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace rad;

namespace {

enum : int32_t { G_NULL = 0, G_ATTN = 1, G_BKEY = 2 };
constexpr int64_t BS = 4;    /* tokens a block (Qwen 4's QSA compress ratio) */
constexpr int     NL = 11;   /* kv_qsa_bkey's layers on Qwen4-35B-A3B: 10 QSA + MTP */

int64_t envi(const char* k, int64_t d) {
    const char* e = std::getenv(k);
    return e && *e ? (int64_t)std::atoll(e) : d;
}

std::vector<KVGroupInfo> groups() {
    std::vector<KVGroupInfo> g;
    g.push_back(KVGroupInfo{});
    {
        KVGroupInfo k;                 /* the streamed sibling (kv_attn) */
        k.name = "attn";
        k.decl.kind = RAD_KV_FULL;
        k.decl.dtype = RAD_BF16;
        k.decl.n_head_kv = 1;
        k.decl.head_dim = 8;
        k.block_size = BS;
        k.layers = { 0, 1 };
        g.push_back(k);
    }
    {
        KVGroupInfo k;                 /* the block keys: one bf16 key of 128 a block = head_dim 16 at block 4 (256 B a layer) */
        k.name = "bkey";
        k.decl.kind = RAD_KV_FULL;
        k.decl.dtype = RAD_BF16;
        k.decl.n_head_kv = 1;
        k.decl.head_dim = 16;
        k.block_size = BS;
        for (int l = 0; l < NL; ++l) k.layers.push_back(2 + l);
        k.dense_read = true;
        g.push_back(k);
    }
    return g;
}

Config cfg_for(int64_t max_seqs, int64_t max_ctx) {
    Config c;
    c.vram_weights_mib = 1;
    c.vram_kv_mib = 1;
    c.gpu_headroom_mib = 1;
    c.host_pool_mib = 0;
    c.max_seqs = max_seqs;
    c.max_ctx = max_ctx;
    c.max_tok = 8192;
    c.checkpoint_interval = 2048;
    c.checkpoint_slots = 0;
    c.prefix_cache = true;
    return c;
}

/* A block-layer's bytes, from the tag it was written with (fast: 8-byte words). */
void gen(uint8_t* p, int64_t n, uint64_t tag, int l) {
    uint64_t x = tag * 0x9e3779b97f4a7c15ull + (uint64_t)(l + 1) * 0xbf58476d1ce4e5b9ull;
    for (int64_t i = 0; i + 8 <= n; i += 8) {
        x += 0x9e3779b97f4a7c15ull;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        std::memcpy(p + i, &z, 8);
    }
}

int g_bksh = 0;   /* qwen4-bksh: BKSR_BKSH */

struct Rig {
    Config cfg;
    Pools pools;
    KVManager kv;
    KVBks bks;
    bool lever = false;
    int ranks = 0;
    int64_t n_ids = 0, n_slots = 0, lbb = 0, rows = 0, first = 0;   /* lever BKSH: a rank's rows a layer, the compact rows' first */
    std::vector<std::vector<uint8_t>> dev_own;   /* ranks >= 1: their pools (rank 0's is the carve's) */
    std::vector<KVBksRank> io;
    std::vector<RadStream> streams;
    ~Rig() {
        if (lever) bks.reset();
        for (RadStream st : streams) if (st) rad_stream_destroy(st);
    }
    int setup(int64_t max_seqs, int64_t max_ctx, int nranks) {
        cfg = cfg_for(max_seqs, max_ctx);
        ranks = nranks;
        kvstream_bksh_test().store(g_bksh);   /* lever BKSH: the plan and the carve read it */
        kvstream_bksh_parts_v().store(g_bksh ? nranks : 1);
        RAD_TRY(kv.plan_groups(groups(), cfg));
        kv.cap_resident_tokens(G_ATTN, 64);   /* the sibling streams */
        const int64_t need = kv.pool_mib_for_tokens(cfg.max_ctx, 1 << 20);
        if (need <= 0) return RAD_E_NOMEM;
        cfg.vram_kv_mib = need;
        RAD_TRY(pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()));
        RAD_TRY(kv.alloc_stream(rad_malloc_allocator(), pools.kv()));
        RAD_TRY(kv.carve(pools.kv()));
        const KVGroupPlan* p = kv.plan(G_BKEY);
        if (!p || !p->bks) return RAD_E_STATE;
        n_ids = p->n_blocks;
        n_slots = p->n_slots;
        rows = p->pool_blocks();
        first = p->bksh_first();
        lbb = p->layer_bytes_per_block();
        if (g_bksh && (p->bksh_parts != nranks || p->bksh_mode != g_bksh)) return RAD_E_STATE;
        lever = true;
        const KVBksHost* h = kv.bks_host(G_BKEY);
        if (!h || h->blocks != n_ids) return RAD_E_STATE;
        KVBksRank r0;
        r0.dev = static_cast<uint8_t*>(p->base);
        r0.dev_layer_stride = p->layer_stride();
        r0.host = h->host;
        r0.host_layer_stride = h->layer_stride;
        io.push_back(r0);
        for (int r = 1; r < ranks; ++r) {   /* lever HSHARE bit 2: every rank's copies go to and from rank 0's host copy */
            dev_own.emplace_back((size_t)(NL * rows * lbb), (uint8_t)0);
            KVBksRank x = r0;
            x.dev = dev_own.back().data();
            x.dev_layer_stride = rows * lbb;
            io.push_back(x);
        }
        for (int r = 0; r < ranks; ++r)   /* stale bytes in every slot */
            for (int64_t l = 0; l < NL; ++l)
                std::memset(io[(size_t)r].dev + l * io[(size_t)r].dev_layer_stride, 0x70 + r, (size_t)(rows * lbb));
        for (KVBksRank& x : io) {
            RadStream st = nullptr;
            RAD_TRY(rad_stream_create(&st, 0));
            streams.push_back(st);
            x.stream = st;
        }
        RAD_TRY(bks.configure(G_BKEY, n_ids, n_slots, NL, lbb, BS));
        bks.set_ranks(io);
        if (g_bksh) RAD_TRY(bks.set_shard(nranks, g_bksh));   /* lever BKSH */
        kv.set_bks(&bks, G_BKEY);
        return RAD_OK;
    }
    uint8_t* dev_at(int r, int64_t row, int l) { return io[(size_t)r].dev + l * io[(size_t)r].dev_layer_stride + row * lbb; }
    int64_t crow(int64_t slot) const { return first + slot / ranks; }   /* lever BKSH: slot's compact row on its owner */
    uint8_t* host_at(int64_t id, int l) { return io[0].host + l * io[0].host_layer_stride + id * lbb; }
    /* the builder's KVBks::issue() on every rank's stream, then the streams drained */
    int copies() {
        const int st = bks.issue();
        for (RadStream s : streams) if (rad_stream_sync(s) != RAD_OK) return RAD_E_DEVICE;
        return st;
    }
};

struct Req { int user = 0, turn = 0; int64_t in = 0, out = 0, hit = 0; };

struct User {
    std::vector<Req> reqs;
    size_t next = 0;
    uint64_t seq = 0;
    std::vector<int32_t> c_attn, c_bkey;   /* the cache's whole blocks of this conversation (one reference each) */
    int64_t len = 0, target = 0, decode_left = 0, need = 0, last_use = 0, ready_at = 0;
    bool done() const { return !seq && next >= reqs.size(); }
};

struct Seg { int64_t src, dst, bytes; };

/* rank r's two lists as offsets from its bases (write-backs: dev -> host; loads: host -> dev) */
void offsets(const Rig& g, int r, std::vector<Seg>* wb, std::vector<Seg>* ld) {
    std::vector<RadCopySeg> w, l;
    g.bks.lists(g.io[(size_t)r], &w, &l, g.bks.parts() > 1 ? r : -1);   /* lever BKSH: rank r's own lists */
    wb->clear();
    ld->clear();
    const KVBksRank& x = g.io[(size_t)r];
    for (const RadCopySeg& s : w)
        wb->push_back(Seg{ (int64_t)((const uint8_t*)s.src - x.dev), (int64_t)((uint8_t*)s.dst - x.host), (int64_t)s.bytes });
    for (const RadCopySeg& s : l)
        ld->push_back(Seg{ (int64_t)((const uint8_t*)s.src - x.host), (int64_t)((uint8_t*)s.dst - x.dev), (int64_t)s.bytes });
}

struct Fnv {
    uint64_t h = 1469598103934665603ull;
    void add(const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    }
    template <class T> void val(const T& v) { add(&v, sizeof v); }
};

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  /* namespace */

TEST(qwen4_bksr_replay_of_agentx_full_conversations_blits_vs_ranged_at_1m) {
    const char* in = std::getenv("BKSR_REPLAY_IN");
    if (!in || !*in) return;
    const int64_t MAX_CTX = envi("BKSR_MAX_CTX", 1048576), MAX_SEQS = envi("BKSR_MAX_SEQS", 8);
    const int64_t KVS_CTX = envi("BKSR_KVS_CTX", 4194304), BKS_TOK = envi("BKSR_BKS", 1179648);
    const int RANKS = (int)envi("BKSR_RANKS", 2);
    const int64_t OUTCAP = envi("BKSR_OUTCAP", 32), PIECE = envi("BKSR_PIECE", 8192), FULLCMP = envi("BKSR_FULLCMP", 128);
    const int64_t AGE = envi("BKSR_AGE", 400), SAMPLE = envi("BKSR_SAMPLE", 16);
    const int MUT = (int)envi("BKSR_MUT", 0);
    const bool EXPECT_DIFF = envi("BKSR_EXPECT_DIFF", 0) == 1;
    const uint32_t SEED = (uint32_t)envi("BKSR_SEED", 1);
    const int64_t CHUNK = envi("BKSR_CHUNK", 0);   /* > 0: KVBks::range_chunk() forced (lever BKSR's launch split on the host) */
    g_bksh = (int)envi("BKSR_BKSH", 0);            /* qwen4-bksh lever BKSH: 1 / 3 (both worlds sharded) */
    if (g_bksh != 1 && g_bksh != 3) g_bksh = 0;

    /* the trace */
    std::vector<User> us;
    {
        FILE* f = std::fopen(in, "r");
        REQUIRE(f != nullptr);
        char line[512];
        while (std::fgets(line, sizeof line, f)) {
            if (line[0] == '#' || line[0] == '\n') continue;
            Req r;
            long long a, b, c, d, e;
            if (std::sscanf(line, "%lld %lld %lld %lld %lld", &a, &b, &c, &d, &e) != 5) continue;
            r.user = (int)a; r.turn = (int)b; r.in = c; r.out = d; r.hit = e;
            if ((size_t)r.user >= us.size()) us.resize((size_t)r.user + 1);
            us[(size_t)r.user].reqs.push_back(r);
        }
        std::fclose(f);
    }
    REQUIRE(!us.empty());
    int64_t n_req = 0, max_in = 0;
    for (const User& u : us) {
        n_req += (int64_t)u.reqs.size();
        for (const Req& r : u.reqs) max_in = std::max(max_in, r.in);
    }
    REQUIRE(max_in + OUTCAP + 8 <= MAX_CTX);

    /* the two worlds: A today's blits, B lever BKSR */
    const int64_t chunk_was = KVBks::range_chunk().load();
    if (CHUNK > 0) KVBks::range_chunk().store(CHUNK);
    const int64_t cmax = std::max<int64_t>(1, std::min<int64_t>(KVBks::range_chunk().load(), KVBks::kRangeChunk));
    kvstream_bks_test().store(BKS_TOK);
    kvstream_ctx_test().store(KVS_CTX);
    KVBks::test_mutation().store(0);
    Rig A, B;
    KVBks::ranged_form().store(0);
    REQUIRE_EQ(A.setup(MAX_SEQS, MAX_CTX, RANKS), RAD_OK);
    KVBks::ranged_form().store(1);   /* B's declare line, as the engine's start prints it under RADIANCE_FN4_BKS_RANGES=1 */
    REQUIRE_EQ(B.setup(MAX_SEQS, MAX_CTX, RANKS), RAD_OK);
    KVBks::ranged_form().store(0);
    REQUIRE_EQ(A.n_ids, B.n_ids);
    REQUIRE_EQ(A.n_slots, B.n_slots);
    REQUIRE_EQ(A.lbb, (int64_t)256);
    const int64_t n_ids = A.n_ids, n_slots = A.n_slots, lbb = A.lbb, rows_a = A.rows;
    fprintf(stderr, "  replay %s: %zu users, %lld requests (deepest %lld tokens); Qwen 4 block keys %d layers x %lld B a 4-token "
                    "block, %d ranks on one host copy, max_ctx %lld, ids %lld blocks (KVS_CTX %lld), BKS %lld slots (%lld tokens), "
                    "decode cap %lld, piece %lld%s\n",
            in, us.size(), (long long)n_req, (long long)max_in, NL, (long long)lbb, RANKS, (long long)MAX_CTX,
            (long long)n_ids, (long long)KVS_CTX, (long long)n_slots, (long long)(n_slots * BS), (long long)OUTCAP,
            (long long)PIECE, MUT ? (" -- CONTROL: mutation " + std::to_string(MUT) + " in B's copies").c_str() : "");
    if (g_bksh)
        fprintf(stderr, "  lever BKSH %d: the block keys sharded over %d ranks -- a rank's rows a layer %lld (%s), %.1f B a token a card "
                        "(today %.1f); the %lld slots in %d classes of %lld\n", g_bksh, RANKS, (long long)rows_a,
                g_bksh == 1 ? "the compact rows" : "today's + the compact rows", (double)(lbb * NL) / BS / RANKS, (double)(lbb * NL) / BS,
                (long long)n_slots, RANKS, (long long)(n_slots / RANKS));

    std::vector<uint64_t> tags((size_t)n_ids, 0);   /* the tag each id's bytes were last written with (0: never) */
    std::mt19937 rng(SEED);
    auto rnd = [&](int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); };
    uint64_t next_seq = 1, tag = 1;
    Fnv planA, planB;
    int64_t diff = 0, bad = 0, refused = 0, waits = 0, cache_evicts = 0, cold = 0, hits_tok = 0, finished = 0;
    int64_t builds = 0, copy_builds = 0, segs_total = 0, segs_max = 0, segs_10k = 0, segs_100k = 0, ld_blocks_max = 0;
    int64_t wb_checked = 0, ld_checked = 0, reads = 0, fullcmps = 0, steps = 0, max_ctx_seen = 0, max_running = 0;
    int64_t rng_disp_prev = 0, disp_max = 0, disp_bad = 0, split_builds = 0;
    double tA = 0, tB = 0, tAmax = 0, tBmax = 0;
    int64_t pinned_bound = 0;   /* the running set's worst case, blocks */
    std::vector<uint8_t> want((size_t)lbb);
    std::vector<int> ready;     /* users waiting to run their next turn, in ready order */
    for (int i = 0; i < (int)us.size(); ++i) ready.push_back(i);

    auto both = [&](auto&& f) {
        const int a = f(A), b = f(B);
        CHECK_EQ(a, b);
        return a;
    };
    auto ids_held = [&]() {   /* a running turn's cached prefix is inside its worst case (adopted) */
        int64_t n = 0;
        for (const User& u : us) n += u.seq ? u.need : (int64_t)u.c_bkey.size();
        return n;
    };
    auto drop_cache = [&](User& u, size_t keep) {   /* the cache gives up the conversation's blocks past `keep` */
        for (size_t j = keep; j < u.c_bkey.size(); ++j) {
            const int32_t ba = u.c_attn[j], bb = u.c_bkey[j];
            both([&](Rig& g) { g.kv.release_block(G_ATTN, ba); g.kv.release_block(G_BKEY, bb); return 0; });
        }
        u.c_attn.resize(keep);
        u.c_bkey.resize(keep);
    };
    auto full_compare = [&]() {
        ++fullcmps;
        for (int r = 0; r < RANKS; ++r)
            for (int l = 0; l < NL; ++l)
                if (std::memcmp(A.dev_at(r, 0, l), B.dev_at(r, 0, l), (size_t)(rows_a * lbb)) != 0) ++diff;
        for (int l = 0; l < NL; ++l)
            if (std::memcmp(A.host_at(0, l), B.host_at(0, l), (size_t)(n_ids * lbb)) != 0) ++diff;
    };
    /* every layer, every rank: its written bytes (lever BKSH: `slot` is a slot -- the owner's compact row, and under mode 3 every rank's
     * today's row; `at_rank` >= 0: a load's row on that rank only) */
    auto check_block = [&](Rig& g, int64_t id, int64_t slot, bool host, int at_rank = -1) {
        if (tags[(size_t)id] == 0) return;   /* never written (a fresh block's slot before its pass) */
        for (int l = 0; l < NL; ++l) {
            gen(want.data(), lbb, tags[(size_t)id], l);
            if (host) {
                if (std::memcmp(g.host_at(id, l), want.data(), (size_t)lbb) != 0) ++bad;
            } else if (at_rank >= 0) {
                if (std::memcmp(g.dev_at(at_rank, slot, l), want.data(), (size_t)lbb) != 0) ++bad;
            } else if (g_bksh) {
                if (std::memcmp(g.dev_at((int)(slot % RANKS), g.crow(slot), l), want.data(), (size_t)lbb) != 0) ++bad;
                if (g_bksh == 3)
                    for (int r = 0; r < RANKS; ++r)
                        if (std::memcmp(g.dev_at(r, slot, l), want.data(), (size_t)lbb) != 0) ++bad;
            } else {
                for (int r = 0; r < RANKS; ++r)
                    if (std::memcmp(g.dev_at(r, slot, l), want.data(), (size_t)lbb) != 0) ++bad;
            }
        }
    };

    const double t_start = now_s();
    struct Row { int u; int64_t ctx, q; bool prefill; };
    for (int64_t it = 0;; ++it) {
        bool all_done = true;
        for (const User& u : us) all_done = all_done && u.done();
        if (all_done) break;
        REQUIRE(it < 50000000);
        /* ---- admission: first fit in ready order (a head that waited AGE steps blocks the rest) */
        int running = 0;
        for (const User& u : us) running += u.seq ? 1 : 0;
        for (size_t k = 0; k < ready.size() && running < MAX_SEQS;) {
            User& u = us[(size_t)ready[k]];
            const Req& r = u.reqs[u.next];
            const int64_t need = (r.in + OUTCAP + 8) / BS + 2;
            const int64_t keep = std::min<int64_t>(r.hit / BS, (int64_t)u.c_bkey.size());
            bool fits = pinned_bound + need <= n_slots;
            if (fits) {   /* the id space: give up the least recently used conversations that do not run */
                while (ids_held() - (int64_t)u.c_bkey.size() + need > n_ids - 64) {
                    User* lru = nullptr;
                    for (User& v : us)
                        if (&v != &u && !v.seq && !v.c_bkey.empty() && (!lru || v.last_use < lru->last_use)) lru = &v;
                    if (!lru) { fits = false; break; }
                    drop_cache(*lru, 0);
                    ++cache_evicts;
                }
            }
            if (!fits) {
                ++waits;
                if (k == 0 && it - u.ready_at > AGE) break;   /* the aged head goes first */
                ++k;
                continue;
            }
            drop_cache(u, (size_t)keep);   /* the cache keeps only the prefix this turn shares */
            const uint64_t seq = next_seq++;
            both([&](Rig& g) { return g.kv.add_sequence(seq); });
            int st = RAD_OK;
            if (keep > 0) {
                st = both([&](Rig& g) {
                    int s = g.kv.adopt(seq, G_ATTN, u.c_attn, keep * BS);
                    if (s == RAD_OK) s = g.kv.adopt(seq, G_BKEY, u.c_bkey, keep * BS);
                    return s;
                });
            }
            if (st != RAD_OK) {
                ++refused;
                both([&](Rig& g) { g.kv.free_sequence(seq); return 0; });
                ++k;
                continue;
            }
            if (keep > 0) hits_tok += keep * BS; else ++cold;
            u.seq = seq;
            u.len = keep * BS;
            u.target = r.in;
            u.decode_left = std::min<int64_t>(r.out, OUTCAP);
            u.need = need;
            pinned_bound += need;
            ++running;
            max_running = std::max<int64_t>(max_running, running);
            ready.erase(ready.begin() + (long)k);
        }
        /* ---- one step: decoders first (1 + 0..3 drafts), then prefill pieces in user order within the budget */
        std::vector<Row> rows;
        int64_t budget = PIECE;
        for (int i = 0; i < (int)us.size(); ++i) {
            User& u = us[(size_t)i];
            if (!u.seq || u.len < u.target || u.decode_left <= 0) continue;
            const int64_t k = rnd(0, 3);
            rows.push_back(Row{ i, u.len, 1 + k, false });
            budget -= 1 + k;
        }
        for (int i = 0; i < (int)us.size() && budget > 0; ++i) {
            User& u = us[(size_t)i];
            if (!u.seq || u.len >= u.target) continue;
            const int64_t q = std::min<int64_t>(u.target - u.len, budget);
            rows.push_back(Row{ i, u.len, q, true });
            budget -= q;
        }
        for (Row& w : rows) {   /* a refusal: the cache gives up its least recently used idle conversation, then again */
            User& u = us[(size_t)w.u];
            int st = both([&](Rig& g) { return g.kv.ensure(u.seq, w.ctx + w.q); });
            while (st != RAD_OK) {
                ++refused;
                User* lru = nullptr;
                for (User& v : us)
                    if (!v.seq && !v.c_bkey.empty() && (!lru || v.last_use < lru->last_use)) lru = &v;
                if (!lru) break;
                drop_cache(*lru, 0);
                ++cache_evicts;
                st = both([&](Rig& g) { return g.kv.ensure(u.seq, w.ctx + w.q); });
            }
            if (st != RAD_OK) w.q = 0;
        }
        bool any_row = false;
        for (const Row& w : rows) any_row = any_row || w.q > 0;
        bool finishing = false;
        for (const User& u : us) finishing = finishing || (u.seq && u.len >= u.target && u.decode_left <= 0);
        if (!any_row) {
            /* no pass (the engine builds nothing): finished turns leave below; nothing at all to do = stuck */
            REQUIRE(finishing);
            rows.clear();
        }
        /* ---- the build: rank 0's decisions equal A vs B, then the copies (A blits, B ranged), then their bytes */
        if (any_row) {
            ++builds;
            std::vector<Seg> awb, ald, bwb, bld;
            offsets(A, 0, &awb, &ald);
            offsets(B, 0, &bwb, &bld);
            /* lever BKSH: every other rank's lists too (its class), compared A vs B and checked after the copies */
            std::vector<std::vector<Seg>> rwb((size_t)RANKS), rld((size_t)RANKS);
            if (g_bksh)
                for (int r = 1; r < RANKS; ++r) {
                    std::vector<Seg> b2w, b2l;
                    offsets(A, r, &rwb[(size_t)r], &rld[(size_t)r]);
                    offsets(B, r, &b2w, &b2l);
                    auto eq = [](const std::vector<Seg>& x, const std::vector<Seg>& y) {
                        return x.size() == y.size() && std::equal(x.begin(), x.end(), y.begin(), [](const Seg& a, const Seg& b) {
                            return a.src == b.src && a.dst == b.dst && a.bytes == b.bytes; }); };
                    if (!eq(rwb[(size_t)r], b2w) || !eq(rld[(size_t)r], b2l)) ++diff;
                    for (const Seg& sg : rwb[(size_t)r]) { planA.val(sg.src); planA.val(sg.dst); planA.val(sg.bytes); }
                    for (const Seg& sg : rld[(size_t)r]) { planA.val(sg.src); planA.val(sg.dst); planA.val(sg.bytes); }
                    for (const Seg& sg : b2w) { planB.val(sg.src); planB.val(sg.dst); planB.val(sg.bytes); }
                    for (const Seg& sg : b2l) { planB.val(sg.src); planB.val(sg.dst); planB.val(sg.bytes); }
                }
            if (g_bksh) { rwb[0] = awb; rld[0] = ald; }
            const bool same_lists = awb.size() == bwb.size() && ald.size() == bld.size() &&
                                    std::equal(awb.begin(), awb.end(), bwb.begin(), [](const Seg& x, const Seg& y) {
                                        return x.src == y.src && x.dst == y.dst && x.bytes == y.bytes; }) &&
                                    std::equal(ald.begin(), ald.end(), bld.begin(), [](const Seg& x, const Seg& y) {
                                        return x.src == y.src && x.dst == y.dst && x.bytes == y.bytes; });
            if (!same_lists) ++diff;
            for (const Seg& s : awb) { planA.val(s.src); planA.val(s.dst); planA.val(s.bytes); }
            for (const Seg& s : ald) { planA.val(s.src); planA.val(s.dst); planA.val(s.bytes); }
            for (const Seg& s : bwb) { planB.val(s.src); planB.val(s.dst); planB.val(s.bytes); }
            for (const Seg& s : bld) { planB.val(s.src); planB.val(s.dst); planB.val(s.bytes); }
            const int64_t segs = (int64_t)(awb.size() + ald.size());
            int64_t ld_blocks = 0;
            for (const Seg& s : ald) ld_blocks += s.bytes / lbb;
            ld_blocks /= NL;
            if (segs > 0) {
                ++copy_builds;
                segs_total += segs;
                segs_max = std::max(segs_max, segs);
                segs_10k += segs >= 10000 ? 1 : 0;
                segs_100k += segs >= 100000 ? 1 : 0;
                ld_blocks_max = std::max(ld_blocks_max, ld_blocks);
            }
            int64_t want_disp = 0;   /* B's launches this build: every rank, each list in pieces of <= cmax ranges */
            if (g_bksh) {   /* lever BKSH: every rank its own ranges */
                for (int r = 0; r < RANKS; ++r) {
                    std::vector<RadCopyRange> rw, rl;
                    B.bks.ranges_rank(r, &rw, &rl, 4096);
                    const int64_t per = ((int64_t)rw.size() + cmax - 1) / cmax + ((int64_t)rl.size() + cmax - 1) / cmax;
                    want_disp += per;
                    if (per > 2) ++split_builds;
                }
            } else {
                std::vector<RadCopyRange> rw, rl;
                B.bks.ranges(&rw, &rl, 4096);
                const int64_t per = ((int64_t)rw.size() + cmax - 1) / cmax + ((int64_t)rl.size() + cmax - 1) / cmax;
                want_disp = per * RANKS;
                if (per > 2) ++split_builds;
            }
            {
                KVBks::ranged_form().store(0);
                double t0 = now_s();
                CHECK_EQ(A.copies(), (int)RAD_OK);
                const double ta = now_s() - t0;
                KVBks::ranged_form().store(1);
                if (MUT) KVBks::test_mutation().store(MUT);
                t0 = now_s();
                CHECK_EQ(B.copies(), (int)RAD_OK);
                const double tb = now_s() - t0;
                KVBks::test_mutation().store(0);
                KVBks::ranged_form().store(0);
                tA += ta; tB += tb; tAmax = std::max(tAmax, ta); tBmax = std::max(tBmax, tb);
                const int64_t d = B.bks.stats().rng_dispatches - rng_disp_prev;
                rng_disp_prev = B.bks.stats().rng_dispatches;
                disp_max = std::max(disp_max, d);
                if (d != want_disp) ++disp_bad;
            }
            for (int r = 0; r < RANKS; ++r) {   /* every byte the copies wrote, A vs B (the host copy is shared: rank 0's) */
                const std::vector<Seg>& mw = g_bksh ? rwb[(size_t)r] : awb;
                const std::vector<Seg>& ml = g_bksh ? rld[(size_t)r] : ald;
                if (r == 0 || g_bksh)
                    for (const Seg& s : mw)
                        if (std::memcmp(A.io[0].host + s.dst, B.io[0].host + s.dst, (size_t)s.bytes) != 0) ++diff;
                for (const Seg& s : ml)
                    if (std::memcmp(A.io[(size_t)r].dev + s.dst, B.io[(size_t)r].dev + s.dst, (size_t)s.bytes) != 0) ++diff;
            }
            /* the written-back host rows and the loaded slots hold the blocks' bytes (both worlds) */
            for (int r = 0; r < (g_bksh ? RANKS : 1); ++r) {   /* lever BKSH: every rank's lists (its class) */
            const std::vector<Seg>& cw = g_bksh ? rwb[(size_t)r] : awb;
            const std::vector<Seg>& cl = g_bksh ? rld[(size_t)r] : ald;
            for (const Seg& s : cw) {
                const int64_t l = s.dst / A.io[0].host_layer_stride;
                if (l != 0) continue;   /* each run once (layer 0's segment); check_block covers every layer */
                const int64_t id0 = s.dst % A.io[0].host_layer_stride / lbb;
                for (int64_t j = 0; j < s.bytes / lbb; ++j) {
                    check_block(A, id0 + j, -1, true);
                    check_block(B, id0 + j, -1, true);
                    ++wb_checked;
                }
            }
            for (const Seg& s : cl) {
                const int64_t l = s.src / A.io[0].host_layer_stride;
                if (l != 0) continue;
                const int64_t id0 = s.src % A.io[0].host_layer_stride / lbb, sl0 = s.dst % A.io[(size_t)r].dev_layer_stride / lbb;
                for (int64_t j = 0; j < s.bytes / lbb; ++j) {
                    check_block(A, id0 + j, sl0 + j, false, g_bksh ? r : -1);
                    check_block(B, id0 + j, sl0 + j, false, g_bksh ? r : -1);
                    ++ld_checked;
                }
            }
            }
            /* ---- the pass: the blocks it completes written at their translated slots, then sampled reads */
            for (const Row& w : rows) {
                if (w.q <= 0) continue;
                User& u = us[(size_t)w.u];
                const std::vector<int32_t>& ta = A.kv.block_table(u.seq, G_BKEY);
                const std::vector<int32_t>& tb = B.kv.block_table(u.seq, G_BKEY);
                if (ta != tb) ++diff;
                const int64_t lo = w.ctx / BS, hi = (w.ctx + w.q) / BS - 1;
                for (int64_t b = lo; b <= hi; ++b) {
                    if (b >= (int64_t)ta.size()) { ++bad; continue; }
                    const int32_t id = ta[(size_t)b];
                    const int32_t fa = A.bks.translate_flat((int32_t)(id * BS + 1)), fb = B.bks.translate_flat((int32_t)(id * BS + 1));
                    if (fa < 0 || fa != fb) { ++diff; continue; }
                    const int64_t slot = fa / BS;
                    const uint64_t t = tag++;
                    tags[(size_t)id] = t;
                    for (int l = 0; l < NL; ++l) {
                        gen(want.data(), lbb, t, l);
                        if (g_bksh) {   /* lever BKSH: qsa_block_key_shard on the owner (slot % ranks) at its compact row */
                            std::memcpy(A.dev_at((int)(slot % RANKS), A.crow(slot), l), want.data(), (size_t)lbb);
                            std::memcpy(B.dev_at((int)(slot % RANKS), B.crow(slot), l), want.data(), (size_t)lbb);
                            if (g_bksh != 3) continue;
                        }
                        for (int r = 0; r < RANKS; ++r) {
                            std::memcpy(A.dev_at(r, slot, l), want.data(), (size_t)lbb);
                            std::memcpy(B.dev_at(r, slot, l), want.data(), (size_t)lbb);
                        }
                    }
                }
            }
            for (const Row& w : rows) {
                if (w.q <= 0) continue;
                User& u = us[(size_t)w.u];
                const std::vector<int32_t>& tb = A.kv.block_table(u.seq, G_BKEY);
                std::vector<int32_t> xa(tb), xb(tb);
                const bool oka = A.bks.translate_row(xa.data(), (int64_t)xa.size()), okb = B.bks.translate_row(xb.data(), (int64_t)xb.size());
                planA.add(xa.data(), xa.size() * sizeof(int32_t));
                planB.add(xb.data(), xb.size() * sizeof(int32_t));
                if (!oka || !okb || xa != xb) { ++diff; continue; }
                const int64_t nc = std::min<int64_t>((w.ctx + w.q) / BS, (int64_t)tb.size());
                max_ctx_seen = std::max(max_ctx_seen, w.ctx + w.q);
                for (int64_t k = 0; k < SAMPLE && nc > 0; ++k) {
                    const int64_t j = k == 0 ? 0 : k == 1 ? nc - 1 : rnd(0, nc - 1);
                    const int32_t id = tb[(size_t)j];
                    if (tags[(size_t)id] == 0) { ++bad; continue; }   /* a complete block nobody wrote */
                    if (g_bksh && xa[(size_t)j] % RANKS != (int32_t)((j / 16) % RANKS)) { ++bad; continue; }   /* lever BKSH: the owner's class */
                    check_block(A, id, xa[(size_t)j], false);
                    check_block(B, id, xb[(size_t)j], false);
                    ++reads;
                }
            }
            ++steps;
        }   /* any_row */
        /* ---- commit: pieces advance; a verify keeps a prefix and rolls the rest back; finished turns leave */
        for (const Row& w : rows) {
            if (w.q <= 0) continue;
            User& u = us[(size_t)w.u];
            if (w.prefill) { u.len += w.q; continue; }
            const int64_t acc = w.q > 1 ? rnd(1, w.q) : 1;
            u.len += acc;
            if (acc < w.q) both([&](Rig& g) { return g.kv.rollback(u.seq, u.len); });
            --u.decode_left;
        }
        for (int i = 0; i < (int)us.size(); ++i) {
            User& u = us[(size_t)i];
            if (!u.seq || u.len < u.target || u.decode_left > 0) continue;
            const std::vector<int32_t>& ta = A.kv.block_table(u.seq, G_ATTN);
            const std::vector<int32_t>& tb = A.kv.block_table(u.seq, G_BKEY);
            if (tb != B.kv.block_table(u.seq, G_BKEY) || ta != B.kv.block_table(u.seq, G_ATTN)) ++diff;
            const int64_t whole = std::min<int64_t>(u.len / BS, (int64_t)tb.size());
            for (int64_t j = (int64_t)u.c_bkey.size(); j < whole; ++j) {
                const int32_t xa = ta[(size_t)j], xb = tb[(size_t)j];
                both([&](Rig& g) { return std::min(g.kv.retain_block(G_ATTN, xa), g.kv.retain_block(G_BKEY, xb)); });
                u.c_attn.push_back(xa);
                u.c_bkey.push_back(xb);
            }
            const uint64_t seq = u.seq;
            both([&](Rig& g) { g.kv.free_sequence(seq); return 0; });
            pinned_bound -= u.need;
            u.seq = 0;
            u.last_use = it;
            u.ready_at = it;
            ++u.next;
            ++finished;
            if (u.next < u.reqs.size()) ready.push_back(i);
        }
        if (any_row && FULLCMP > 0 && builds % FULLCMP == 0) full_compare();
        if (any_row && builds % 2000 == 0)
            fprintf(stderr, "    build %lld: %lld requests finished, %lld copy builds, most segments a rank in one build %lld, "
                            "diff %lld bad %lld, %.0f s\n", (long long)builds, (long long)finished, (long long)copy_builds,
                    (long long)segs_max, (long long)diff, (long long)bad, now_s() - t_start);
    }
    full_compare();
    const KVBks::Stats& sa = A.bks.stats();
    const KVBks::Stats& sb = B.bks.stats();
    const bool same_stats = sa.pins == sb.pins && sa.fresh == sb.fresh && sa.loads == sb.loads && sa.writebacks == sb.writebacks &&
                            sa.clean_evictions == sb.clean_evictions && sa.evictions == sb.evictions && sa.frees == sb.frees &&
                            sa.issues == sb.issues && sa.wb_segs == sb.wb_segs && sa.ld_segs == sb.ld_segs &&
                            sa.max_wb == sb.max_wb && sa.max_ld == sb.max_ld && sa.max_pinned == sb.max_pinned &&
                            sa.refused == sb.refused && sa.full == sb.full;
    if (!same_stats) ++diff;
    fprintf(stderr, "  %lld requests finished (%lld cold, %lld tokens adopted from the cache), %lld steps = builds, %lld with "
                    "BKS copies; deepest row end %lld; most running %lld; %lld admission waits, %lld cache conversations given "
                    "up, %lld refusals\n",
            (long long)finished, (long long)cold, (long long)hits_tok, (long long)builds, (long long)copy_builds,
            (long long)max_ctx_seen, (long long)max_running, (long long)waits, (long long)cache_evicts, (long long)refused);
    fprintf(stderr, "  KVBks (A = B): %lld pins (%lld fresh), %lld blocks loaded back (%lld segments a rank), %lld written back "
                    "(%lld segments), %lld evictions (%lld clean), most pinned %lld of %lld slots, most loaded / written back in "
                    "one build %lld / %lld blocks\n",
            (long long)sa.pins, (long long)sa.fresh, (long long)sa.loads, (long long)sa.ld_segs, (long long)sa.writebacks,
            (long long)sa.wb_segs, (long long)sa.evictions, (long long)sa.clean_evictions, (long long)sa.max_pinned,
            (long long)n_slots, (long long)sa.max_ld, (long long)sa.max_wb);
    fprintf(stderr, "  today's blits (A): %lld segments a rank in %lld copy builds, most %lld in one build (%lld blocks loaded "
                    "back in it at most), %lld builds >= 10k segments, %lld >= 100k; at FX1F4's ~20-30 us a segment (est.) the "
                    "worst build = %.1f-%.1f s of stall, all builds %.0f-%.0f s\n",
            (long long)segs_total, (long long)copy_builds, (long long)segs_max, (long long)ld_blocks_max, (long long)segs_10k,
            (long long)segs_100k, segs_max * 20e-6, segs_max * 30e-6, segs_total * 20e-6, segs_total * 30e-6);
    fprintf(stderr, "  lever BKSR (B): %lld ranged builds, %lld dispatches (%lld a rank a build at most; launches of <= %lld "
                    "ranges, %lld builds split past 2 a rank, %lld builds off the expected launch count), %lld ranges a rank (most "
                    "%lld in one build), %.1f MiB a rank; A ranged builds %lld\n",
            (long long)sb.rng_issues, (long long)sb.rng_dispatches, (long long)(disp_max / std::max(1, RANKS)), (long long)cmax,
            (long long)split_builds, (long long)disp_bad, (long long)sb.rng_ranges, (long long)sb.max_rng,
            (double)sb.rng_bytes / 1048576.0, (long long)sa.rng_issues);
    fprintf(stderr, "  host backend (not card time): copies A %.1f s (most %.2f s a build), B %.1f s (most %.2f s)\n", tA, tAmax,
            tB, tBmax);
    if (g_bksh) {
        int64_t mn = INT64_MAX, mx = 0;
        for (int c = 0; c < RANKS; ++c) { const int64_t pc = n_slots / RANKS - A.bks.class_room(c); mn = std::min(mn, pc); mx = std::max(mx, pc); }
        fprintf(stderr, "  lever BKSH %d: %d classes of %lld slots; at the end pinned %lld..%lld a class; most pinned (all classes) %lld of %lld\n",
                g_bksh, RANKS, (long long)(n_slots / RANKS), (long long)mn, (long long)mx, (long long)sa.max_pinned, (long long)n_slots);
    }
    fprintf(stderr, "  rule A: plan hash A %016llx B %016llx; %lld written-back + %lld loaded blocks checked (every layer, every "
                    "rank, both worlds), %lld sampled reads, %lld full compares; %lld differ A vs B, %lld bad bytes; %.0f s\n",
            (unsigned long long)planA.h, (unsigned long long)planB.h, (long long)wb_checked, (long long)ld_checked,
            (long long)reads, (long long)fullcmps, (long long)diff, (long long)bad, now_s() - t_start);
    if (EXPECT_DIFF) {
        CHECK(diff + bad > 0);
    } else {
        CHECK_EQ(diff, (int64_t)0);
        CHECK_EQ(bad, (int64_t)0);
        CHECK_EQ(planA.h, planB.h);
        CHECK(same_stats);
        CHECK(sb.rng_issues > 0);
        CHECK_EQ(sb.rng_issues, sb.issues);   /* every build of B took the ranged form (no fall-back to blits) */
        CHECK_EQ(sa.rng_issues, (int64_t)0);
        CHECK_EQ(disp_bad, (int64_t)0);   /* every build: the launches the split gives, no more, no fewer */
        if (CHUNK > 0) CHECK(split_builds > 0);
        CHECK(finished == n_req);
        CHECK(sa.loads > 0);
        CHECK(wb_checked > 0);
        CHECK(ld_checked > 0);
    }
    kvstream_bks_test().store(-1);
    kvstream_ctx_test().store(-1);
    kvstream_bksh_test().store(-1);
    kvstream_bksh_parts_v().store(1);
    KVBks::range_chunk().store(chunk_was);
}

RAD_TEST_MAIN()
