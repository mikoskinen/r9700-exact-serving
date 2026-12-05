/* kvbksh_test.cpp -- qwen4-bksh lever BKSH (core/kvstream/bks.h, kvstream/plan.h kvstream_bksh_mode): lever BKS's block keys SHARDED
 * by rank, held byte for byte against today. kvbks_test.cpp's model (copied; that file is unchanged) at W = 2 and 4 ranks and the
 * lever's two forms: every pass writes a completed block j where the shard store writes it (mode 1: only rank (slot % W) at its
 * compact row slot / W; mode 3: every rank at today's row slot AND the owner at the compact row n_slots + slot / W) and reads every
 * complete block of every sequence the way the shard ops read it -- block j on rank (j / 16) % W, whose slot must be of that class,
 * at the compact row -- (and, mode 3, today's way on every rank); each read must equal the reference's bytes at the id. Mutations 6
 * (a block's position ignored) and 7 (a rank's lists carrying every class) must be caught, and 1..5 still are. The rest of the
 * original header:
 *
 * Qwen KV-capacity step L3, lever BKS (core/kvstream/bks.h): the block keys of a dense-read group resident for
 * the active set only, held byte for byte against today. The model: the REAL KVManager (rank 0's id authority, its refcounts and
 * the lever's hooks) carved with RADIANCE_FN4_KVS_BKS's slots, two ranks' device pools and host copies in host memory, and a
 * reference store addressed by block id (today's pool: a block's bytes at its id). Random conversations run prefill pieces,
 * decode steps and speculative verifies with rejection (rollback), publish their whole blocks to a cache (retain), finish
 * (free), come back as later turns that adopt the cached prefix (a reactivated prefix: its blocks copied back where they left
 * the card), are preempted keeping their partial block and rejoin, and are evicted from the cache. Every pass writes the
 * blocks it completes through the translated flat slot (qsa_work's page) on both ranks and in the reference, and reads every
 * complete block of every sequence it runs through the translated table (qsa_score) -- each read must equal the reference's
 * bytes at the id. Before each pass the lever's queued copies run as the builder issues them (write-backs, then loads). The
 * slots are small, so slots are taken from cached blocks all the time and room refusals happen. Each rule has a mutation
 * (KVBks::test_mutation) that must make reads differ. */
#include "rad_test.h"

#include "kvstream/bks.h"
#include "kvstream/plan.h"
#include "mem/kv.h"
#include "mem/pools.h"
#include "rad_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace rad;

#define MUST(x) do { if (!(x)) { fprintf(stderr, "MUST failed %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {

enum : int32_t { G_NULL = 0, G_ATTN = 1, G_BKEY = 2 };
constexpr int64_t BS = 4;      /* tokens a block (the compress ratio) */
constexpr int     NL = 3;      /* the block-key group's layers here */
int g_ranks = 2;   /* lever BKSH: W */
int g_bmode = 1;   /* lever BKSH: 1 or 3 */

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
        KVGroupInfo k;                 /* the block keys: one bf16 key of 128 a block = head_dim 16 at block 4 (256 B) */
        k.name = "bkey";
        k.decl.kind = RAD_KV_FULL;
        k.decl.dtype = RAD_BF16;
        k.decl.n_head_kv = 1;
        k.decl.head_dim = 16;
        k.block_size = BS;
        k.layers = { 2, 3, 4 };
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
    c.max_tok = 512;
    c.checkpoint_interval = 64;
    c.checkpoint_slots = 0;
    c.prefix_cache = true;
    return c;
}

/* The lever's switch for one scope (the plan, alloc and carve read it); lever BKSH's mode and ranks with it */
struct BksTokens {
    explicit BksTokens(int64_t t) {
        kvstream_bks_test().store(t);
        kvstream_bksh_test().store(t > 0 ? g_bmode : 0);
        kvstream_bksh_parts_v().store(g_ranks);
    }
    ~BksTokens() { kvstream_bks_test().store(-1); kvstream_bksh_test().store(-1); kvstream_bksh_parts_v().store(1); }
};

struct Mut {
    explicit Mut(int m) { KVBks::test_mutation().store(m); }
    ~Mut() { KVBks::test_mutation().store(0); }
};

/* lever BKSR (qamd-bksr): how run_copies() moves the builder's copies -- 0 the lists' segments by memmove (the model above),
 * 1 KVBks::issue()'s blits on a host-backend stream a rank, 2 KVBks::issue()'s RANGED form (one rad_memcpy_ranges_async a list a
 * rank) on those streams, 3 KVBks::ranges() by memmove with each list's ranges in a SHUFFLED order (the card kernel's workgroups
 * are unordered). */
int g_mode = 0;
struct Mode {
    explicit Mode(int m) { g_mode = m; KVBks::ranged_form().store(m == 2 ? 1 : 0); }
    ~Mode() { g_mode = 0; KVBks::ranged_form().store(0); }
};

struct Rig {
    Config cfg;
    Pools pools;
    KVManager kv;
    KVBks bks;
    bool lever = false;
    int64_t n_ids = 0, n_slots = 0, lbb = 0, rows = 0, first = 0;   /* lever BKSH: rows a layer of a rank's pool, the compact rows' first */
    std::vector<std::vector<uint8_t>> dev_own, host_own;   /* rank 1's pool and host copy (rank 0's are the carve's) */
    std::vector<KVBksRank> io;
    std::vector<RadStream> streams;   /* modes 1 / 2: a host-backend stream a rank */
    std::mt19937 shuf{ 12345 };       /* mode 3's shuffle */
    ~Rig() {
        if (lever) bks.reset();       /* the ranged form's pinned buffers and events */
        for (RadStream st : streams) if (st) rad_stream_destroy(st);
    }
    std::vector<uint8_t> ref;   /* today: [NL][n_ids][lbb] */

    /* slots_tokens 0: the lever off (today's carve) */
    int setup(int64_t max_seqs, int64_t max_ctx, int64_t slots_tokens) {
        BksTokens bt(slots_tokens);
        cfg = cfg_for(max_seqs, max_ctx);
        RAD_TRY(kv.plan_groups(groups(), cfg));
        kv.cap_resident_tokens(G_ATTN, 64);   /* the sibling streams */
        const int64_t need = kv.pool_mib_for_tokens(cfg.max_ctx, 1024);
        if (need <= 0) return RAD_E_NOMEM;
        cfg.vram_kv_mib = need;
        RAD_TRY(pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()));
        RAD_TRY(kv.alloc_stream(rad_malloc_allocator(), pools.kv()));
        RAD_TRY(kv.carve(pools.kv()));
        const KVGroupPlan* p = kv.plan(G_BKEY);
        if (!p) return RAD_E_STATE;
        n_ids = p->n_blocks;
        n_slots = p->n_slots;
        rows = p->pool_blocks();
        first = p->bksh_first();
        lbb = p->layer_bytes_per_block();
        if (slots_tokens > 0 && (p->bksh_parts != g_ranks || p->bksh_mode != g_bmode)) return RAD_E_STATE;
        ref.assign((size_t)(NL * n_ids * lbb), 0);
        lever = p->bks;
        KVBksRank r0;
        r0.dev = static_cast<uint8_t*>(p->base);
        r0.dev_layer_stride = p->layer_stride();
        if (lever) {
            const KVBksHost* h = kv.bks_host(G_BKEY);
            if (!h || h->blocks != n_ids) return RAD_E_STATE;
            r0.host = h->host;
            r0.host_layer_stride = h->layer_stride;
        }
        io.push_back(r0);
        dev_own.reserve((size_t)g_ranks);
        host_own.reserve((size_t)g_ranks);
        for (int r = 1; r < g_ranks; ++r) {
            dev_own.emplace_back((size_t)(NL * rows * lbb), (uint8_t)(0x5a + r));
            host_own.emplace_back((size_t)(NL * n_ids * lbb), (uint8_t)(0xa5 + r));
            KVBksRank x;
            x.dev = dev_own.back().data();
            x.dev_layer_stride = rows * lbb;
            x.host = host_own.back().data();
            x.host_layer_stride = n_ids * lbb;
            io.push_back(x);
        }
        /* stale bytes in every slot (a slot handed out fresh holds whatever was there) */
        for (int64_t l = 0; l < NL; ++l) std::memset(r0.dev + l * r0.dev_layer_stride, 0x77, (size_t)(rows * lbb));
        if (lever && (g_mode == 1 || g_mode == 2))
            for (KVBksRank& x : io) {
                RadStream st = nullptr;
                RAD_TRY(rad_stream_create(&st, 0));
                streams.push_back(st);
                x.stream = st;
            }
        if (lever) {
            RAD_TRY(bks.configure(G_BKEY, n_ids, n_slots, NL, lbb, BS));
            bks.set_ranks(io);
            RAD_TRY(bks.set_shard(g_ranks, g_bmode));   /* lever BKSH */
            kv.set_bks(&bks, G_BKEY);
        }
        return RAD_OK;
    }

    uint8_t* dev_at(int r, int64_t row, int l) { return io[(size_t)r].dev + l * io[(size_t)r].dev_layer_stride + row * lbb; }
    /* lever BKSH: slot s's compact row on its owner rank */
    int64_t crow(int64_t slot) const { return first + slot / g_ranks; }
    uint8_t* ref_at(int64_t id, int l) { return ref.data() + ((int64_t)l * n_ids + id) * lbb; }

    /* the builder's copies: write-backs then loads on every rank (mutation 4: loads first, as issue() would) */
    void run_copies() {
        if (!lever) return;
        if (g_mode == 1 || g_mode == 2) {
            MUST(bks.issue() == RAD_OK);
            for (RadStream st : streams) MUST(rad_stream_sync(st) == RAD_OK);
            return;
        }
        if (g_mode == 3) {
            const bool lf = KVBks::test_mutation().load() == 4;
            for (size_t ri = 0; ri < io.size(); ++ri) {
                const KVBksRank& r = io[ri];
                std::vector<RadCopyRange> rw, rl;
                bks.ranges_rank((int)ri, &rw, &rl, 4096);
                std::shuffle(rw.begin(), rw.end(), shuf);
                std::shuffle(rl.begin(), rl.end(), shuf);
                for (int k = 0; k < 2; ++k) {
                    const bool w = (k == 0) != lf;
                    for (const RadCopyRange& x : w ? rw : rl)
                        if (w) std::memmove(r.host + x.dst, r.dev + x.src, (size_t)x.bytes);
                        else   std::memmove(r.dev + x.dst, r.host + x.src, (size_t)x.bytes);
                }
            }
            bks.clear_queue();
            return;
        }
        std::vector<RadCopySeg> wb, ld;
        const bool loads_first = KVBks::test_mutation().load() == 4;
        for (size_t ri = 0; ri < io.size(); ++ri) {
            bks.lists(io[ri], &wb, &ld, (int)ri);
            for (const std::vector<RadCopySeg>* v : { loads_first ? &ld : &wb, loads_first ? &wb : &ld })
                for (const RadCopySeg& s : *v) std::memmove(s.dst, s.src, (size_t)s.bytes);
        }
        bks.clear_queue();
    }
};

void fill(uint8_t* p, int64_t n, uint64_t tag, int l) {
    uint64_t x = tag * 0x9e3779b97f4a7c15ull + (uint64_t)l * 0xbf58476d1ce4e5b9ull + 1;
    for (int64_t i = 0; i < n; ++i) {
        x ^= x >> 31; x *= 0x94d049bb133111ebull; x ^= x >> 29;
        p[i] = (uint8_t)x;
    }
}

struct Conv {
    std::vector<int32_t> c_attn, c_bkey;   /* the cache's whole blocks of this conversation (it holds one reference each) */
    int64_t cached = 0;                    /* tokens they cover */
    uint64_t seq = 0;                      /* a running sequence, 0 none */
    int64_t len = 0;                       /* tokens computed */
    int64_t target = 0;                    /* the prompt's end */
    int64_t decode_left = 0;
    bool    kept = false;                  /* preempt_keep'd, waiting to rejoin */
    bool    busy = false;                  /* a row of the step being built (relieve leaves it alone) */
    int64_t kept_whole = 0;
};

struct Run {
    int64_t reads = 0, bad = 0, untranslated = 0, steps = 0, prefill = 0, decode = 0, verify = 0, rollbacks = 0;
    int64_t turns = 0, reactivated = 0, keeps = 0, rejoins = 0, evicted_convs = 0, refused = 0, finishes = 0;
    int64_t loads = 0, writebacks = 0, clean_ev = 0, evictions = 0;
    int64_t rng_dispatches = 0, rng_ranges = 0, rng_issues = 0, segs = 0;
    uint64_t hash = 0;   /* every rank's pool and host copy at the end (lever BKSR: one value across the copy modes) */
    std::string first_bad;
};

/* One random world: `steps` passes. RAD_BKS_TRACE=<seed>:<id> prints that block's state after every action of that seed. */
Run drive(uint32_t seed, int64_t steps, int64_t slots_tokens) {
    Run R;
    Rig g;
    if (g.setup(6, 1024, slots_tokens) < 0) { R.bad = -1; return R; }
    int tr_seed = -1, tr_id = -1;
    if (const char* e = std::getenv("RAD_BKS_TRACE")) sscanf(e, "%d:%d", &tr_seed, &tr_id);
    const bool tron = tr_seed == (int)seed && tr_id >= 0;
    std::string tr_last;
    auto trace = [&](const char* what, int64_t it) {
        if (!tron) return;
        char b[256];
        snprintf(b, sizeof b, "rc %d mark? slot %d pinned %d", (int)g.kv.block_refcount(G_BKEY, tr_id),
                 g.lever ? (int)g.bks.slot_of(tr_id) : -9, g.lever ? (int)g.bks.pinned(tr_id) : -9);
        if (tr_last != b) fprintf(stderr, "    trace it %lld %s: id %d %s\n", (long long)it, what, tr_id, b);
        tr_last = b;
    };
    std::mt19937 rng(seed);
    auto rnd = [&](int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); };
    std::vector<Conv> cv(14);
    uint64_t next_seq = 1, tag = 1;
    KVManager& kv = g.kv;

    auto running = [&]() { int n = 0; for (const Conv& c : cv) if (c.seq && !c.kept) ++n; return n; };
    /* the cache takes the sequence's whole blocks it does not hold yet (one reference a block, as an entry) */
    auto publish = [&](Conv& c) {
        const int64_t whole = c.len / BS;
        const std::vector<int32_t>& ta = kv.block_table(c.seq, G_ATTN);
        const std::vector<int32_t>& tb = kv.block_table(c.seq, G_BKEY);
        for (int64_t j = (int64_t)c.c_bkey.size(); j < whole && j < (int64_t)tb.size(); ++j) {
            kv.retain_block(G_ATTN, ta[(size_t)j]);
            kv.retain_block(G_BKEY, tb[(size_t)j]);
            c.c_attn.push_back(ta[(size_t)j]);
            c.c_bkey.push_back(tb[(size_t)j]);
        }
        c.cached = (int64_t)c.c_bkey.size() * BS;
    };
    auto evict_conv = [&](Conv& c) {
        for (int32_t b : c.c_attn) kv.release_block(G_ATTN, b);
        for (int32_t b : c.c_bkey) kv.release_block(G_BKEY, b);
        c.c_attn.clear(); c.c_bkey.clear(); c.cached = 0;
        ++R.evicted_convs;
    };
    auto finish = [&](Conv& c) {
        /* a kept sequence's table starts at its partial block (preempt_keep gave the whole ones to the cache): nothing to add */
        if (!c.kept) publish(c);
        kv.free_sequence(c.seq);
        c.seq = 0; c.kept = false; c.len = 0;
        ++R.finishes;
    };
    /* make room for a refused grow: finish another running conversation, or evict a cached one */
    auto relieve = [&](const Conv* self) {
        std::vector<Conv*> run, cached;
        for (Conv& c : cv) {
            if (&c == self || c.busy) continue;
            if (c.seq) run.push_back(&c);
            else if (!c.c_bkey.empty()) cached.push_back(&c);
        }
        if (!cached.empty() && (run.empty() || rnd(0, 1))) evict_conv(*cached[(size_t)rnd(0, (int64_t)cached.size() - 1)]);
        else if (!run.empty()) finish(*run[(size_t)rnd(0, (int64_t)run.size() - 1)]);
        else return false;
        return true;
    };
    auto ensure = [&](Conv& c, int64_t n) {
        for (int tries = 0; tries < 6; ++tries) {
            const int st = kv.ensure(c.seq, n);
            if (st == RAD_OK) return true;
            ++R.refused;
            if (!relieve(&c)) break;
        }
        return false;
    };

    /* one pass over the rows a step runs: the copies first, then the writes of the completed blocks and the reads */
    struct Row { Conv* c; int64_t ctx, q; };
    auto pass = [&](std::vector<Row>& rows) {
        if (tron && g.lever) {
            std::vector<RadCopySeg> wb, ld;
            g.bks.lists(g.io[0], &wb, &ld, 0);
            const uint8_t* row = g.io[0].host + (int64_t)tr_id * g.lbb;   /* layer 0's host row */
            for (const RadCopySeg& x : wb)
                if ((const uint8_t*)x.dst <= row && row < (const uint8_t*)x.dst + x.bytes)
                    fprintf(stderr, "    trace step %lld: write-back of id %d from slot %lld\n", (long long)R.steps, tr_id,
                            (long long)(((const uint8_t*)x.src - g.io[0].dev) / g.lbb + (row - (const uint8_t*)x.dst) / g.lbb));
            for (const RadCopySeg& x : ld)
                if ((const uint8_t*)x.src <= row && row < (const uint8_t*)x.src + x.bytes)
                    fprintf(stderr, "    trace step %lld: load of id %d into slot %lld\n", (long long)R.steps, tr_id,
                            (long long)(((uint8_t*)x.dst - g.io[0].dev) / g.lbb + (row - (const uint8_t*)x.src) / g.lbb));
        }
        g.run_copies();
        for (const Row& w : rows) {
            const std::vector<int32_t>& tb = kv.block_table(w.c->seq, G_BKEY);
            /* qsa_work / qsa_block_key: the blocks this pass completes, written at their page (the translated flat slot) */
            const int64_t lo = w.ctx / BS, hi = (w.ctx + w.q) / BS - 1;
            for (int64_t b = lo; b <= hi; ++b) {
                if (b >= (int64_t)tb.size()) { ++R.bad; continue; }
                const int32_t id = tb[(size_t)b];
                int32_t slot = id;
                if (g.lever) {
                    const int32_t f = g.bks.translate_flat((int32_t)(id * BS + 1));
                    if (f < 0) { ++R.untranslated; ++R.bad; continue; }
                    slot = f / (int32_t)BS;
                }
                const uint64_t t = tag++;
                if (tron && id == tr_id)
                    fprintf(stderr, "    trace step %lld: seq %llu writes block %lld = id %d at slot %d (tag %llu)\n",
                            (long long)R.steps, (unsigned long long)w.c->seq, (long long)b, id, slot, (unsigned long long)t);
                for (int l = 0; l < NL; ++l) {
                    fill(g.ref_at(id, l), g.lbb, t, l);
                    if (!g.lever) { for (int r = 0; r < g_ranks; ++r) fill(g.dev_at(r, slot, l), g.lbb, t, l); continue; }
                    /* lever BKSH: qsa_block_key_shard on rank slot % W at its compact row; mode 3 also today's store on every rank */
                    fill(g.dev_at(slot % g_ranks, g.crow(slot), l), g.lbb, t, l);
                    if (g_bmode == 3) for (int r = 0; r < g_ranks; ++r) fill(g.dev_at(r, slot, l), g.lbb, t, l);
                }
            }
        }
        for (const Row& w : rows) {
            /* qsa_score: every complete block through the translated table */
            const std::vector<int32_t>& tb = kv.block_table(w.c->seq, G_BKEY);
            std::vector<int32_t> tr(tb);
            if (g.lever && !g.bks.translate_row(tr.data(), (int64_t)tr.size())) {
                ++R.untranslated; ++R.bad;
                if (R.first_bad.empty()) R.first_bad = "a table names a block that is not pinned";
                continue;
            }
            const int64_t nc = std::min<int64_t>((w.ctx + w.q) / BS, (int64_t)tb.size());
            for (int64_t j = 0; j < nc; ++j) {
                if (!g.lever) continue;
                /* lever BKSH: qsa_score_shard reads block j on its owner rank (j / 16) % W at the compact row of its slot -- the
                 * slot must be of the owner's class (the kernels read another rank's slot as absent) */
                const int o = (int)((j / 16) % g_ranks), slot = tr[(size_t)j];
                if (slot % g_ranks != o) {
                    ++R.bad;
                    if (R.first_bad.empty())
                        R.first_bad = "step " + std::to_string(R.steps) + " block " + std::to_string(j) + " (owner " + std::to_string(o) +
                                      ") in slot " + std::to_string(slot) + " of class " + std::to_string(slot % g_ranks);
                    continue;
                }
                for (int l = 0; l < NL; ++l) {
                    for (int r = 0; r < g_ranks; ++r) {
                        if (r != o && g_bmode != 3) continue;
                        /* the owner's compact row, and (mode 3) every rank's today's row */
                        for (int form = 0; form < 2; ++form) {
                            if (form == 0 && r != o) continue;
                            if (form == 1 && g_bmode != 3) continue;
                            ++R.reads;
                            const int64_t row = form == 0 ? g.crow(slot) : slot;
                            if (std::memcmp(g.dev_at(r, row, l), g.ref_at(tb[(size_t)j], l), (size_t)g.lbb) != 0) {
                                if (R.first_bad.empty())
                                    R.first_bad = "step " + std::to_string(R.steps) + " seq " + std::to_string(w.c->seq) +
                                                  " block " + std::to_string(j) + " id " + std::to_string(tb[(size_t)j]) +
                                                  " slot " + std::to_string(slot) + " layer " + std::to_string(l) + " rank " +
                                                  std::to_string(r) + (form == 0 ? " (compact row)" : " (today's row)");
                                ++R.bad;
                            }
                        }
                    }
                }
            }
        }
        ++R.steps;
    };

    const char* act = "start";
    for (int64_t it = 0; it < steps; ++it) {
        trace(act, it - 1);
        const int64_t a = rnd(0, 99);
        act = a < 10 ? "admit/turn" : a < 14 ? "cache-evict" : a < 17 ? "keep/rejoin" : "step";
        if (a < 10 && running() < 3) {
            /* a conversation starts or comes back: a later turn adopts its cached prefix (reactivated where it left the card) */
            Conv& c = cv[(size_t)rnd(0, (int64_t)cv.size() - 1)];
            if (c.seq) continue;
            c.seq = next_seq++;
            CHECK_OK(kv.add_sequence(c.seq));
            c.len = 0;
            if (c.cached > 0) {
                const int64_t ld0 = g.lever ? g.bks.stats().loads : 0;
                int st = kv.adopt(c.seq, G_ATTN, c.c_attn, c.cached);
                if (st == RAD_OK) st = kv.adopt(c.seq, G_BKEY, c.c_bkey, c.cached);
                if (st == RAD_OK) {
                    c.len = c.cached;
                    ++R.turns;
                    if (g.lever && g.bks.stats().loads > ld0) ++R.reactivated;
                } else {
                    ++R.refused;
                    kv.free_sequence(c.seq);
                    c.seq = 0;
                    continue;
                }
            }
            c.target = c.len + rnd(8, 700);
            if (c.target > 1000) c.target = 1000;
            if (c.target <= c.len) c.target = c.len + 1;
            c.decode_left = rnd(1, 60);
            continue;
        }
        if (a < 14) {   /* the cache gives a conversation up */
            Conv& c = cv[(size_t)rnd(0, (int64_t)cv.size() - 1)];
            if (!c.c_bkey.empty()) evict_conv(c);
            continue;
        }
        if (a < 17) {   /* preempt keeping the partial block, or rejoin */
            Conv& c = cv[(size_t)rnd(0, (int64_t)cv.size() - 1)];
            if (!c.seq) continue;
            if (!c.kept && c.len >= c.target && c.len % BS != 0) {
                publish(c);
                const int64_t w = kv.preempt_keep(c.seq, c.len);
                if (w >= 0) { c.kept = true; c.kept_whole = w; ++R.keeps; }
            } else if (c.kept) {
                const std::vector<int32_t> wa(c.c_attn.begin(), c.c_attn.begin() + c.kept_whole / BS);
                const std::vector<int32_t> wb(c.c_bkey.begin(), c.c_bkey.begin() + c.kept_whole / BS);
                if ((int64_t)c.c_bkey.size() * BS < c.kept_whole) {   /* the cache gave it up meanwhile: start over */
                    kv.free_sequence(c.seq);
                    c.seq = 0; c.kept = false; c.len = 0;
                    continue;
                }
                if (g.lever && !g.bks.fits(wb)) continue;   /* not now (lever BKSH: class by class) */
                if (kv.rejoin(c.seq, G_ATTN, wa) == RAD_OK && kv.rejoin(c.seq, G_BKEY, wb) == RAD_OK) {
                    c.kept = false;
                    ++R.rejoins;
                } else {
                    ++R.refused;
                    kv.free_sequence(c.seq);
                    c.seq = 0; c.kept = false; c.len = 0;
                }
            }
            continue;
        }
        /* a step: every running conversation a piece, a decode step or a verify */
        std::vector<Row> rows;
        for (Conv& c : cv) {
            if (!c.seq || c.kept) continue;
            if (c.len < c.target) {
                const int64_t q = std::min<int64_t>(c.target - c.len, rnd(1, 300));
                if (!ensure(c, c.len + q)) { if (c.seq) finish(c); continue; }
                if (!c.seq) continue;
                rows.push_back(Row{ &c, c.len, q });
                c.busy = true;
                ++R.prefill;
            } else if (c.decode_left > 0) {
                const int64_t k = rnd(0, 3);   /* drafts */
                if (c.len + 1 + k > 1020) { finish(c); continue; }
                if (!ensure(c, c.len + 1 + k)) { if (c.seq) finish(c); continue; }
                if (!c.seq) continue;
                rows.push_back(Row{ &c, c.len, 1 + k });
                c.busy = true;
                if (k) ++R.verify; else ++R.decode;
            } else {
                finish(c);
            }
        }
        if (rows.empty()) continue;
        pass(rows);
        /* commit: prefill pieces and decodes advance; a verify accepts a prefix and rolls the rest back */
        for (Row& w : rows) {
            Conv& c = *w.c;
            c.busy = false;
            if (!c.seq) continue;
            if (c.len < c.target) { c.len += w.q; continue; }
            const int64_t acc = w.q > 1 ? rnd(1, w.q) : 1;
            c.len += acc;
            if (acc < w.q) { CHECK_OK(kv.rollback(c.seq, c.len)); ++R.rollbacks; }
            --c.decode_left;
        }
    }
    if (g.lever) {
        const KVBks::Stats& s = g.bks.stats();
        R.loads = s.loads; R.writebacks = s.writebacks; R.clean_ev = s.clean_evictions; R.evictions = s.evictions;
        R.rng_dispatches = s.rng_dispatches; R.rng_ranges = s.rng_ranges; R.rng_issues = s.rng_issues; R.segs = s.wb_segs + s.ld_segs;
        uint64_t h = 1469598103934665603ull;
        auto mix = [&h](const uint8_t* p, int64_t n) { for (int64_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; } };
        for (const KVBksRank& r : g.io)
            for (int l = 0; l < NL; ++l) {
                mix(r.dev + l * r.dev_layer_stride, g.rows * g.lbb);
                mix(r.host + l * r.host_layer_stride, g.n_ids * g.lbb);
            }
        R.hash = h;
    }
    return R;
}

void report(const char* what, const Run& r) {
    fprintf(stderr, "  %s: %lld steps (%lld prefill pieces, %lld decode, %lld verify, %lld rollbacks), %lld turns (%lld "
                    "reactivated), %lld keeps / %lld rejoins, %lld finishes, %lld cache evictions, %lld refusals; lever: %lld "
                    "loads, %lld write-backs, %lld evictions (%lld clean); %lld reads, %lld differ, %lld untranslated%s%s\n",
            what, (long long)r.steps, (long long)r.prefill, (long long)r.decode, (long long)r.verify, (long long)r.rollbacks,
            (long long)r.turns, (long long)r.reactivated, (long long)r.keeps, (long long)r.rejoins, (long long)r.finishes,
            (long long)r.evicted_convs, (long long)r.refused, (long long)r.loads, (long long)r.writebacks,
            (long long)r.evictions, (long long)r.clean_ev, (long long)r.reads, (long long)r.bad, (long long)r.untranslated,
            r.first_bad.empty() ? "" : " -- first: ", r.first_bad.c_str());
}


}  /* namespace */

/* The carve under lever BKSH: a rank's rows a layer are n_slots / W (mode 1) or n_slots + n_slots / W (mode 3), the slots whole
 * classes, the host copy the id space; the probe prices the same rows; ensure() puts block j in class (j / 16) % W and its slot in
 * that class; the room is the smallest class's; a hit's blocks are checked class by class. */
TEST(lever_bksh_carves_compact_rows_and_classes_by_position) {
    for (int w : { 2, 4 }) for (int m : { 1, 3 }) {
        g_ranks = w; g_bmode = m;
        Rig on;
        REQUIRE_EQ(on.setup(6, 1024, 2048), RAD_OK);
        const KVGroupPlan* b = on.kv.plan(G_BKEY);
        REQUIRE(b);
        CHECK(b->bks);
        CHECK_EQ(b->bksh_parts, w);
        CHECK_EQ(b->bksh_mode, m);
        CHECK_EQ(b->n_slots, (int64_t)512);
        CHECK_EQ(b->pool_blocks(), m == 1 ? (int64_t)(512 / w) : (int64_t)(512 + 512 / w));
        CHECK_EQ(b->bksh_first(), m == 1 ? (int64_t)0 : (int64_t)512);
        CHECK_EQ(b->bksh_local(), (int64_t)(512 / w));
        CHECK_EQ(b->layer_stride(), b->pool_blocks() * b->layer_bytes_per_block());
        CHECK_EQ(b->pool_bytes, b->pool_blocks() * b->bytes_per_block);
        {
            int64_t c_on = 0;
            { BksTokens bt(2048); c_on = on.kv.ceiling(1024); }
            int64_t c_today = 0;
            { const int keep = g_bmode; g_bmode = 0; { BksTokens bt(2048); c_today = on.kv.ceiling(1024); } g_bmode = keep; }
            CHECK_EQ(c_today - c_on, (512 - b->pool_blocks()) * b->bytes_per_block);
        }
        const KVBksHost* h = on.kv.bks_host(G_BKEY);
        REQUIRE(h != nullptr);
        CHECK_EQ(h->blocks, b->n_blocks);
        CHECK_EQ(on.bks.parts(), w);
        CHECK_EQ(on.bks.shard_mode(), m);
        CHECK_EQ(on.kv.available_blocks(G_BKEY), (int64_t)(w * (512 / w - KVBks::kShardSlack)));
        /* a 1000-token sequence: 250 blocks, block j in class (j / 16) % w, its slot of that class */
        CHECK_OK(on.kv.add_sequence(1));
        CHECK_OK(on.kv.ensure(1, 1000));
        const std::vector<int32_t> t1 = on.kv.block_table(1, G_BKEY);
        int64_t badc = 0;
        for (size_t j = 0; j < t1.size(); ++j) {
            const int c = (int)((j / 16) % w);
            badc += on.bks.class_of(t1[j]) != c || on.bks.slot_of(t1[j]) % w != c;
        }
        CHECK_EQ(badc, (int64_t)0);
        CHECK_EQ(on.bks.pinned_count(), (int64_t)250);
        int64_t mn = INT64_MAX, mx = 0;
        for (int c = 0; c < w; ++c) { mn = std::min(mn, 512 / w - on.bks.class_room(c)); mx = std::max(mx, 512 / w - on.bks.class_room(c)); }
        CHECK(mx - mn <= 16);   /* within one tile */
        CHECK(!on.bks.queued());
        /* class 0 filled by a second sequence's first tiles: room() follows the smallest class */
        CHECK_OK(on.kv.add_sequence(2));
        CHECK_OK(on.kv.ensure(2, 64));
        {
            int64_t least = INT64_MAX;
            for (int c = 0; c < w; ++c) least = std::min(least, on.bks.class_room(c));
            CHECK_EQ(on.kv.available_blocks(G_BKEY), (int64_t)(w * std::max<int64_t>(0, least - KVBks::kShardSlack)));
        }
        on.kv.free_sequence(1);
        on.kv.free_sequence(2);
        CHECK_EQ(on.bks.pinned_count(), (int64_t)0);
        for (int c = 0; c < w; ++c) CHECK_EQ(on.bks.class_room(c), (int64_t)(512 / w));
    }
    g_ranks = 2; g_bmode = 1;
}

/* The byte model at W = 2 and 4, both forms: random conversations, every read (the owner's compact row; mode 3 also every rank's
 * today's row) equal to the reference; the slots of a block always its owner's class; no pin refused; mutations 1..7 caught. */
TEST(lever_bksh_reads_today_s_bytes_on_the_owner_rank_and_catches_every_mutation) {
    for (int w : { 2, 4 }) for (int m : { 1, 3 }) {
        g_ranks = w; g_bmode = m;
        int64_t reads = 0, bad = 0, loads = 0, wbs = 0, react = 0, rejoins = 0, refused = 0;
        for (uint32_t seed = 1; seed <= 6; ++seed) {
            const Run r = drive(seed, 3000, 2048);
            if (seed == 1 || r.bad) report(("W " + std::to_string(w) + " mode " + std::to_string(m) + " seed " + std::to_string(seed)).c_str(), r);
            CHECK_EQ(r.bad, (int64_t)0);
            reads += r.reads; bad += r.bad; loads += r.loads; wbs += r.writebacks; react += r.reactivated; rejoins += r.rejoins;
            refused += r.refused;
        }
        fprintf(stderr, "  W %d mode %d, 6 seeds: %lld reads, %lld differ; %lld loaded back (%lld reactivated turns), %lld written "
                        "back, %lld rejoins, %lld refusals\n", w, m, (long long)reads, (long long)bad, (long long)loads, (long long)react,
                (long long)wbs, (long long)rejoins, (long long)refused);
        CHECK(reads > 100000);
        CHECK(loads > 300);
        CHECK(wbs > 300);
        CHECK(react > 20);
        const char* name[] = { "", "a load not queued", "a write-back not queued", "a pinned block also evictable",
                               "loads before write-backs", "the clean mark kept across a free", "a block's position ignored",
                               "a rank's lists carrying every class" };
        for (int mu = 1; mu <= 7; ++mu) {
            Mut mt(mu);
            int64_t mb = 0;
            Run first;
            for (uint32_t seed = 1; seed <= 8 && mb == 0; ++seed) {
                const Run r = drive(seed, 3000, 2048);
                mb += r.bad;
                if (r.bad) first = r;
            }
            fprintf(stderr, "  W %d mode %d mutation %d (%s): %lld bad%s%s\n", w, m, mu, name[mu], (long long)mb,
                    first.first_bad.empty() ? "" : " -- first: ", first.first_bad.c_str());
            CHECK(mb > 0);
        }
    }
    g_ranks = 2; g_bmode = 1;
}

/* lever BKSH x BKSR: the per-rank lists as blits (issue on host-backend streams), as ONE ranged copy a list a rank, and as each rank's
 * ranges by memmove in a shuffled order give the same bytes: every read equal, every rank's rows and host copy equal at the end. */
TEST(lever_bksh_copy_forms_give_the_same_bytes) {
    for (int w : { 2, 4 }) for (int m : { 1, 3 }) {
        g_ranks = w; g_bmode = m;
        int64_t reads = 0, dispatches = 0;
        for (uint32_t seed = 1; seed <= 4; ++seed) {
            Run r[4];
            for (int md = 0; md < 4; ++md) {
                Mode mm(md);
                r[md] = drive(seed, 2500, 2048);
                CHECK_EQ(r[md].bad, (int64_t)0);
                CHECK_EQ(r[md].reads, r[0].reads);
                CHECK_EQ(r[md].hash, r[0].hash);
            }
            CHECK(r[2].rng_issues > 0);
            reads += r[2].reads; dispatches += r[2].rng_dispatches;
        }
        fprintf(stderr, "  W %d mode %d, 4 seeds x 4 copy forms: %lld reads a form, every rank's rows and host copy equal; ranged: %lld "
                        "dispatches\n", w, m, (long long)reads, (long long)dispatches);
        {
            Mode mm(2);
            Mut mt(4);
            int64_t mb = 0;
            for (uint32_t seed = 1; seed <= 8 && mb == 0; ++seed) mb += drive(seed, 2500, 2048).bad;
            fprintf(stderr, "  W %d mode %d ranged, mutation 4 (loads before write-backs): %lld bad\n", w, m, (long long)mb);
            CHECK(mb > 0);
        }
    }
    g_ranks = 2; g_bmode = 1;
}

RAD_TEST_MAIN()
