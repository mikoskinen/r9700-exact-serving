/* kvidcap_test.cpp -- Qwen KV-capacity step L3g, lever IDCAP (RADIANCE_FN4_KVS_IDCAP=1, core/kvstream/plan.h + idcap.h): the
 * streamed group's id space is RADIANCE_FN4_KVS_CTX / block_size also above max_seqs x max_ctx.
 *
 *   1. Sizing: unset, a budget at most the cap, and the switch without a budget are today's carve in every number; above the
 *      cap every consumer takes the budget's id space (the allocator, the mirror, the ring maps, the dense-read sibling and
 *      lever BKS's id space / host copy, the probe's ceiling by exactly the maps + stage + floor it adds) and the real
 *      KVManager hands out every id of it.
 *   2. The architecture's kv_resolve `blocks` (arch/common/rad_arch.h kv_resolve_declare, copied below as the plugin's rule) is
 *      lifted by the builder's rule (kvstream_idcap_decl_blocks) and the start check (kvstream_idcap_check) names every
 *      consumer left at the cap.
 *   3. The byte model across the larger space: the REAL KVManager (the id authority) carved with the lever, the group's real
 *      host mirror (kv_store_streamed's rows: id x row bytes) and lever BKS's slots / host copy (KVBks lists executed as the
 *      builder issues them), a reference addressed by block id. Conversations run turns (prefill pieces, decode and verify with
 *      rollback), publish their whole blocks to a cache that evicts least recently used prefixes when the pool is full, and
 *      later turns adopt their cached prefix -- prefixes whose ids lie above the old cap -- or re-prefill into freed ids.
 *      Every read of a block (attention through the resolve's declared id range, the block keys through BKS's translated
 *      table) must equal the reference at its id. Scaled runs (4 x 1024 tokens, 4x the cap) and one at the served sizes
 *      (32 x 262,144 = 8,388,608 tokens cap, RADIANCE_FN4_KVS_CTX 12,582,912) with more than 8.39 M tokens written.
 *      Mutations that must FAIL: an id above the old cap aliased to id mod cap in the mirror, the same in BKS's host copy, and
 *      the kv_resolve declaration left at the cap. */
#include "rad_test.h"

#include "kvstream/bks.h"
#include "kvstream/idcap.h"
#include "kvstream/mirror.h"
#include "kvstream/plan.h"
#include "mem/kv.h"
#include "mem/pools.h"
#include "rad_core.h"
#include "rad_internal.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace rad;

namespace {

enum : int32_t { G_NULL = 0, G_ATTN = 1, G_BKEY = 2 };
constexpr int64_t BS = 4;      /* tokens a block (the served groups' page) */

struct Shape { int64_t ahd, bhd; int nla, nlk; };
const Shape kSmall{ 8, 16, 2, 3 };   /* kvbks_test's: 128 B / 256 B a layer */
const Shape kLean{ 4, 8, 1, 1 };     /* the served-size run: 64 B / 128 B a layer, one layer each */

std::vector<KVGroupInfo> groups(const Shape& s) {
    std::vector<KVGroupInfo> g;
    g.push_back(KVGroupInfo{});
    KVGroupInfo a;                 /* the streamed group (kv_attn) */
    a.name = "attn";
    a.decl.kind = RAD_KV_FULL;
    a.decl.dtype = RAD_BF16;
    a.decl.n_head_kv = 1;
    a.decl.head_dim = (int)s.ahd;
    a.block_size = BS;
    for (int l = 0; l < s.nla; ++l) a.layers.push_back(l);
    g.push_back(a);
    KVGroupInfo k;                 /* its dense-read sibling (kv_qsa_bkey) */
    k.name = "bkey";
    k.decl.kind = RAD_KV_FULL;
    k.decl.dtype = RAD_BF16;
    k.decl.n_head_kv = 1;
    k.decl.head_dim = (int)s.bhd;
    k.block_size = BS;
    for (int l = 0; l < s.nlk; ++l) k.layers.push_back(s.nla + l);
    k.dense_read = true;
    g.push_back(k);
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

/* The start switches for one scope: RADIANCE_FN4_KVS_CTX (0 unset), RADIANCE_FN4_KVS_IDCAP, RADIANCE_FN4_KVS_BKS (0 off). */
struct Sw {
    Sw(int64_t ctx, int idcap, int64_t bks) {
        kvstream_ctx_test().store(ctx);
        kvstream_idcap_test().store(idcap);
        kvstream_bks_test().store(bks);
    }
    ~Sw() {
        kvstream_ctx_test().store(-1);
        kvstream_idcap_test().store(-1);
        kvstream_bks_test().store(-1);
    }
};

/* arch/common/rad_arch.h kv_resolve_declare's `blocks` (the plugin's rule, 02.12.2026): max_seqs full contexts, at most
 * RADIANCE_FN4_KVS_CTX's blocks, at least one full context. */
int64_t plugin_rule(int64_t bs, int64_t max_ctx, int64_t max_seqs, int64_t kvs_ctx) {
    int64_t blocks = bs > 0 ? max_seqs * ((max_ctx + bs - 1) / bs) : 0;
    if (bs > 0) {
        const int64_t one = (max_ctx + bs - 1) / bs;
        if (kvs_ctx > 0) { int64_t c = (kvs_ctx + bs - 1) / bs; if (c < one) c = one; if (c < blocks) blocks = c; }
    }
    return blocks;
}

/* A program holding the architecture's kv_resolve for the streamed group, as the builder records it: `blocks` in the base and
 * in the resolved band's frozen geometry. */
KernelRow& a_resolved_row() {
    static KernelRow row;
    return row;
}
Program resolve_program(int64_t base_blocks, int64_t band_blocks, int64_t block_bytes, int n_ops = 1) {
    Program p;
    p.meta.arch_id = "test-arch";
    for (int i = 0; i < n_ops; ++i) {
        OpInfo oi;
        oi.op = "kv_resolve";
        oi.bands.resize(1);
        oi.bands[0].dom[RAD_DOMAIN_DEVICE].row = &a_resolved_row();
        oi.bands[0].dom[RAD_DOMAIN_DEVICE].geom.set_i("blocks", band_blocks);
        oi.base.set_i("blocks", base_blocks);
        oi.base.set_i("block_bytes", block_bytes);
        oi.base.set_i("sel_pitch", 513);
        p.ops.push_back(std::move(oi));
    }
    return p;
}

struct Rig {
    Config cfg;
    Pools pools;
    KVManager kv;
    KVBks bks;
    std::vector<KVGroupInfo> gs;
    int64_t max_seqs = 0, max_ctx = 0;
    int64_t ids_a = 0, ids_k = 0, slots_k = 0, lba = 0, lbk = 0, nla = 0, nlk = 0, ceiling = 0, maps = 0;
    const RadKVStream* mv = nullptr;
    KVBksRank io{};
    bool lever_bks = false;

    /* the switches must be set (Sw) around the whole life of the rig */
    int setup(const Shape& sh, int64_t seqs, int64_t ctx, int64_t ring_tokens = 64) {
        max_seqs = seqs;
        max_ctx = ctx;
        gs = groups(sh);
        cfg = cfg_for(seqs, ctx);
        RAD_TRY(kv.plan_groups(gs, cfg));
        kv.cap_resident_tokens(G_ATTN, ring_tokens);   /* the group streams */
        ceiling = kv.ceiling(ctx);
        const int64_t need = kv.pool_mib_for_tokens(cfg.max_ctx, (int64_t)1 << 16);
        if (need <= 0) return RAD_E_NOMEM;
        cfg.vram_kv_mib = need;
        RAD_TRY(pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()));
        RAD_TRY(kv.alloc_stream(rad_malloc_allocator(), pools.kv()));
        RAD_TRY(kv.carve(pools.kv()));
        const KVGroupPlan* a = kv.plan(G_ATTN);
        const KVGroupPlan* k = kv.plan(G_BKEY);
        if (!a || !k || !a->streamed()) return RAD_E_STATE;
        ids_a = a->n_blocks;
        ids_k = k->n_blocks;
        slots_k = k->pool_blocks();
        lba = a->layer_bytes_per_block();
        lbk = k->layer_bytes_per_block();
        nla = a->n_layers;
        nlk = k->n_layers;
        maps = kv.stream_store().cost(kv.plans(), ctx, seqs).map_bytes;
        mv = kv.stream_view(G_ATTN);
        if (!mv || !mv->host) return RAD_E_STATE;
        lever_bks = k->bks;
        io.dev = static_cast<uint8_t*>(k->base);
        io.dev_layer_stride = k->layer_stride();
        if (lever_bks) {
            const KVBksHost* h = kv.bks_host(G_BKEY);
            if (!h || !h->host) return RAD_E_STATE;
            io.host = h->host;
            io.host_layer_stride = h->layer_stride;
            RAD_TRY(bks.configure(G_BKEY, ids_k, slots_k, nlk, lbk, BS));
            bks.set_ranks({ io });
            kv.set_bks(&bks, G_BKEY);
        }
        return RAD_OK;
    }
    int64_t cap_blocks() const { return kv_context_blocks_rule(BS, max_ctx, max_seqs, kvstream_ctx_budget_tokens(), false); }
};

/* ------------------------------------------------------------------ the bytes */

void gen(uint8_t* p, int64_t n, uint64_t tag, int64_t l) {
    uint64_t x = tag * 0x9e3779b97f4a7c15ull + (uint64_t)l * 0xbf58476d1ce4e5b9ull + 1;
    for (int64_t i = 0; i < n; i += 8) {
        x += 0x9e3779b97f4a7c15ull;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        std::memcpy(p + i, &z, (size_t)std::min<int64_t>(8, n - i));
    }
}

struct P {
    const Shape* sh = &kSmall;
    int64_t max_seqs = 4, max_ctx = 1024, budget = 16384, slots = 2048;
    int idcap = 1;
    int n_convs = 24, run_max = 3;
    int64_t new_lo = 40, new_hi = 400, piece = 300;
    int64_t steps = 4000;
    int64_t stop_tokens = 0;   /* also stop once this many tokens were written */
    bool lean = false;         /* served sizes: reads of an adopted prefix, a pass's new blocks + a sample, a turn's history */
    int mut = 0;               /* 1 mirror alias id mod cap, 2 BKS host-copy alias id mod cap, 3 kv_resolve left at the cap */
    uint32_t seed = 1;
};

struct Out {
    int rc = 0;
    int64_t reads = 0, bad = 0, unresolved = 0, untranslated = 0, steps = 0, turns = 0, hits = 0, hits_above = 0;
    int64_t reprefills = 0, reads_above = 0, writes_above = 0, max_id = -1, max_cached = 0, evictions = 0, tokens = 0;
    int64_t refused = 0, rollbacks = 0, loads = 0, writebacks = 0, cap = 0, ids = 0, declared = 0;
    double secs = 0;
    std::string first_bad, check;
};

struct Conv {
    std::vector<int32_t> ca, ck;   /* the cache's whole blocks of this conversation (one reference each) */
    int64_t cached = 0;            /* tokens they cover */
    int64_t total = 0;             /* the conversation's context after its last turn */
    uint64_t seq = 0;
    int64_t len = 0, target = 0, decode_left = 0;
    uint64_t used = 0;             /* the cache's LRU stamp */
    bool busy = false, first = false;
};

Out drive(const P& prm) {
    Out R;
    const auto t0 = std::chrono::steady_clock::now();
    Sw sw(prm.budget, prm.idcap, prm.slots);
    Rig g;
    R.rc = g.setup(*prm.sh, prm.max_seqs, prm.max_ctx);
    if (R.rc < 0) return R;
    KVManager& kv = g.kv;
    const int64_t cap = g.cap_blocks();
    R.cap = cap;
    R.ids = g.ids_a;
    /* the architecture's declaration, lifted as the builder lifts it (mutation 3: left at today's rule) */
    const int64_t plug = plugin_rule(BS, prm.max_ctx, prm.max_seqs, prm.budget);
    const int64_t declared = prm.mut == 3 ? plug : kvstream_idcap_decl_blocks(g.gs, plug, g.lba, prm.max_ctx, prm.max_seqs);
    R.declared = declared;
    if (kvstream_idcap_engaged(BS, prm.max_ctx, prm.max_seqs)) {
        const Program pr = resolve_program(declared, declared, g.lba);
        const char* why = kvstream_idcap_check(pr, kv, G_ATTN, prm.max_ctx, prm.max_seqs, nullptr);
        R.check = why ? why : "ok";
    } else {
        R.check = "not engaged";
    }
    std::vector<uint64_t> ref_a((size_t)(g.nla * g.ids_a), 0), ref_k((size_t)(g.nlk * g.ids_k), 0);
    std::vector<uint8_t> want((size_t)std::max(g.lba, g.lbk));
    auto alias = [&](int64_t id) { return (prm.mut == 1 && id >= cap) ? id % cap : id; };
    auto mrow = [&](int64_t id, int64_t l) { return g.mv->host + l * g.mv->host_layer_stride + alias(id) * g.mv->block_bytes; };
    auto krow = [&](int64_t slot, int64_t l) { return g.io.dev + l * g.io.dev_layer_stride + slot * g.lbk; };

    /* the builder's copies (write-backs, then loads); mutation 2 sends a host row of an id above the cap to id mod cap */
    auto run_copies = [&]() {
        if (!g.lever_bks) return;
        std::vector<RadCopySeg> wb, ld;
        g.bks.lists(g.io, &wb, &ld);
        for (int pass = 0; pass < 2; ++pass)
            for (const RadCopySeg& s : pass == 0 ? wb : ld) {
                if (prm.mut != 2) { std::memmove(s.dst, s.src, (size_t)s.bytes); continue; }
                const uint8_t* hp = pass == 0 ? (const uint8_t*)s.dst : (const uint8_t*)s.src;
                const int64_t off = hp - g.io.host, l = off / g.io.host_layer_stride;
                const int64_t id0 = (off - l * g.io.host_layer_stride) / g.lbk;
                for (int64_t b = 0; b * g.lbk < s.bytes; ++b) {
                    int64_t id = id0 + b;
                    if (id >= cap) id %= cap;
                    uint8_t* h = g.io.host + l * g.io.host_layer_stride + id * g.lbk;
                    if (pass == 0) std::memmove(h, (const uint8_t*)s.src + b * g.lbk, (size_t)g.lbk);
                    else std::memmove((uint8_t*)s.dst + b * g.lbk, h, (size_t)g.lbk);
                }
            }
        g.bks.clear_queue();
    };

    std::mt19937 rng(prm.seed);
    auto rnd = [&](int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); };
    std::vector<Conv> cv((size_t)prm.n_convs);
    uint64_t next_seq = 1, tag = 1, clock = 0;

    auto running = [&]() { int n = 0; for (const Conv& c : cv) if (c.seq) ++n; return n; };
    auto cached_now = [&]() { int64_t t = 0; for (const Conv& c : cv) t += c.cached; return t; };
    auto publish = [&](Conv& c) {
        const int64_t whole = c.len / BS;
        const std::vector<int32_t>& ta = kv.block_table(c.seq, G_ATTN);
        const std::vector<int32_t>& tb = kv.block_table(c.seq, G_BKEY);
        for (int64_t j = (int64_t)c.ck.size(); j < whole && j < (int64_t)tb.size() && j < (int64_t)ta.size(); ++j) {
            kv.retain_block(G_ATTN, ta[(size_t)j]);
            kv.retain_block(G_BKEY, tb[(size_t)j]);
            c.ca.push_back(ta[(size_t)j]);
            c.ck.push_back(tb[(size_t)j]);
        }
        c.cached = (int64_t)c.ck.size() * BS;
        R.max_cached = std::max(R.max_cached, cached_now());
    };
    auto evict = [&](Conv& c) {
        for (int32_t b : c.ca) kv.release_block(G_ATTN, b);
        for (int32_t b : c.ck) kv.release_block(G_BKEY, b);
        c.ca.clear(); c.ck.clear(); c.cached = 0;
        ++R.evictions;
    };
    /* a read of one complete block j of a running sequence: the attention through the resolve's id range and the mirror row
     * at its id, the block keys through BKS's translated entry (`tk`, null without the lever: the id is the page) */
    auto read_block = [&](uint64_t seq, int64_t j, const std::vector<int32_t>* tk) {
        const std::vector<int32_t>& ta = kv.block_table(seq, G_ATTN);
        const std::vector<int32_t>& tb = kv.block_table(seq, G_BKEY);
        if (j >= (int64_t)ta.size() || j >= (int64_t)tb.size()) { ++R.bad; return; }
        const int32_t ia = ta[(size_t)j], ik = tb[(size_t)j];
        const int32_t sk = tk ? (*tk)[(size_t)j] : ik;
        R.reads_above += (ia >= cap) + (ik >= cap);
        auto fail = [&](const char* what, int64_t id, int64_t l) {
            ++R.bad;
            if (R.first_bad.empty())
                R.first_bad = std::string(what) + ": step " + std::to_string(R.steps) + " seq " + std::to_string(seq) +
                              " block " + std::to_string(j) + " id " + std::to_string(id) + " layer " + std::to_string(l);
        };
        if ((uint32_t)ia >= (uint32_t)declared) {   /* libr4d's resolve: an id at or past `blocks` stays unresolved */
            ++R.unresolved;
            fail("unresolved by kv_resolve", ia, -1);
        } else {
            for (int64_t l = 0; l < g.nla; ++l) {
                ++R.reads;
                const uint64_t t = ref_a[(size_t)(l * g.ids_a + ia)];
                gen(want.data(), g.lba, t, l);
                if (!t || std::memcmp(mrow(ia, l), want.data(), (size_t)g.lba) != 0) fail("attention", ia, l);
            }
        }
        for (int64_t l = 0; l < g.nlk; ++l) {
            ++R.reads;
            const uint64_t t = ref_k[(size_t)(l * g.ids_k + ik)];
            gen(want.data(), g.lbk, t, l);
            if (sk < 0 || !t || std::memcmp(krow(sk, l), want.data(), (size_t)g.lbk) != 0) fail("block keys", ik, l);
        }
    };
    auto translated = [&](uint64_t seq, std::vector<int32_t>* tr) {
        *tr = kv.block_table(seq, G_BKEY);
        if (g.lever_bks && !g.bks.translate_row(tr->data(), (int64_t)tr->size())) {
            ++R.untranslated; ++R.bad;
            if (R.first_bad.empty()) R.first_bad = "a block-key table names a block that is not pinned";
            return false;
        }
        return true;
    };
    /* make room: the least recently used cached prefix not running, else finish a running conversation */
    std::function<bool(const Conv*)> relieve;
    auto finish = [&](Conv& c) {
        /* the reads of its last pass: behind the copies a build issues first (a turn admitted this step and finished to
         * make room never ran a pass: its loads are still queued) */
        run_copies();
        std::vector<int32_t> tr;
        if (translated(c.seq, &tr)) {
            const int64_t nc = c.len / BS;
            for (int64_t j = 0; j < nc; ++j) read_block(c.seq, j, g.lever_bks ? &tr : nullptr);
        }
        publish(c);
        c.total = c.len;
        c.used = ++clock;
        kv.free_sequence(c.seq);
        c.seq = 0;
        c.len = 0;
    };
    relieve = [&](const Conv* self) {
        Conv* lru = nullptr;
        for (Conv& c : cv)
            if (&c != self && !c.seq && !c.ck.empty() && (!lru || c.used < lru->used)) lru = &c;
        if (lru) { evict(*lru); return true; }
        for (Conv& c : cv)
            if (&c != self && c.seq && !c.busy) { finish(c); return true; }
        return false;
    };
    auto ensure = [&](Conv& c, int64_t n) {
        for (int tries = 0; tries < 64; ++tries) {
            if (kv.ensure(c.seq, n) == RAD_OK) return true;
            ++R.refused;
            if (!relieve(&c)) break;
        }
        return false;
    };

    struct Row { Conv* c; int64_t ctx, q; };
    for (int64_t it = 0; it < prm.steps; ++it) {
        if (prm.stop_tokens > 0 && R.tokens >= prm.stop_tokens) break;
        /* admissions: a conversation's next turn adopts its cached prefix (reactivated where it left) or re-prefills */
        while (running() < prm.run_max) {
            Conv& c = cv[(size_t)rnd(0, (int64_t)cv.size() - 1)];
            if (c.seq) break;
            const int64_t add = rnd(prm.new_lo, prm.new_hi);
            if (c.total + add + 64 > prm.max_ctx) {   /* the conversation is done: a new one in its place */
                if (!c.ck.empty()) evict(c);
                c.total = 0;
            }
            c.seq = next_seq++;
            CHECK_OK(kv.add_sequence(c.seq));
            c.len = 0;
            if (c.cached > 0) {
                int st = RAD_E_FULL;
                for (int tries = 0; tries < 64; ++tries) {
                    st = kv.adopt(c.seq, G_ATTN, c.ca, c.cached);
                    if (st == RAD_OK) st = kv.adopt(c.seq, G_BKEY, c.ck, c.cached);
                    if (st == RAD_OK) break;
                    ++R.refused;
                    kv.free_sequence(c.seq);
                    CHECK_OK(kv.add_sequence(c.seq));
                    if (!relieve(&c)) break;
                }
                if (st != RAD_OK) { kv.free_sequence(c.seq); c.seq = 0; break; }
                c.len = c.cached;
                ++R.hits;
                bool above = false;
                for (int32_t b : c.ca) above = above || b >= cap;
                for (int32_t b : c.ck) above = above || b >= cap;
                R.hits_above += above;
            } else if (c.total > 0) {
                ++R.reprefills;   /* the cache gave its prefix up: recomputed into freed ids */
            }
            c.target = c.total + add;
            c.decode_left = rnd(1, 8);
            c.first = true;
            ++R.turns;
        }
        /* a step: every running conversation a piece, a decode step or a verify */
        std::vector<Row> rows;
        for (Conv& c : cv) {
            if (!c.seq) continue;
            if (c.len < c.target) {
                const int64_t q = std::min<int64_t>(c.target - c.len, rnd(1, prm.piece));
                if (!ensure(c, c.len + q)) { if (c.seq) finish(c); continue; }
                if (!c.seq) continue;
                rows.push_back(Row{ &c, c.len, q });
                c.busy = true;
            } else if (c.decode_left > 0) {
                const int64_t k = rnd(0, 3);
                if (c.len + 1 + k > prm.max_ctx) { finish(c); continue; }
                if (!ensure(c, c.len + 1 + k)) { if (c.seq) finish(c); continue; }
                if (!c.seq) continue;
                rows.push_back(Row{ &c, c.len, 1 + k });
                c.busy = true;
            } else {
                finish(c);
            }
        }
        if (rows.empty()) continue;
        run_copies();
        /* the writes: the blocks each row completes, the attention at its mirror row, the block keys at their slot */
        for (const Row& w : rows) {
            const std::vector<int32_t>& ta = kv.block_table(w.c->seq, G_ATTN);
            const std::vector<int32_t>& tb = kv.block_table(w.c->seq, G_BKEY);
            for (int64_t b = w.ctx / BS; b < (w.ctx + w.q) / BS; ++b) {
                if (b >= (int64_t)ta.size() || b >= (int64_t)tb.size()) { ++R.bad; continue; }
                const int32_t ia = ta[(size_t)b], ik = tb[(size_t)b];
                int32_t sk = ik;
                if (g.lever_bks) {
                    const int32_t f = g.bks.translate_flat((int32_t)(ik * BS + 1));
                    if (f < 0) { ++R.untranslated; ++R.bad; continue; }
                    sk = f / (int32_t)BS;
                }
                const uint64_t t = tag++;
                R.writes_above += (ia >= cap) + (ik >= cap);
                R.max_id = std::max<int64_t>(R.max_id, std::max(ia, ik));
                for (int64_t l = 0; l < g.nla; ++l) {
                    gen(mrow(ia, l), g.lba, t, l);
                    ref_a[(size_t)(l * g.ids_a + ia)] = t;
                }
                for (int64_t l = 0; l < g.nlk; ++l) {
                    gen(krow(sk, l), g.lbk, t, l);
                    ref_k[(size_t)(l * g.ids_k + ik)] = t;
                }
                R.tokens += BS;
            }
        }
        /* the reads */
        for (const Row& w : rows) {
            std::vector<int32_t> tr;
            if (!translated(w.c->seq, &tr)) continue;
            const std::vector<int32_t>* tk = g.lever_bks ? &tr : nullptr;
            const int64_t nc = std::min<int64_t>((w.ctx + w.q) / BS, (int64_t)tr.size());
            if (!prm.lean) {
                for (int64_t j = 0; j < nc; ++j) read_block(w.c->seq, j, tk);
            } else {
                const int64_t lo = w.c->first ? 0 : w.ctx / BS;   /* a turn's first pass reads the whole adopted prefix */
                for (int64_t j = lo; j < nc; ++j) read_block(w.c->seq, j, tk);
                for (int s = 0; s < 8 && nc > 0; ++s) read_block(w.c->seq, rnd(0, nc - 1), tk);
            }
            w.c->first = false;
        }
        ++R.steps;
        /* commit: pieces advance, a verify accepts a prefix and rolls the rest back */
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
    if (g.lever_bks) { R.loads = g.bks.stats().loads; R.writebacks = g.bks.stats().writebacks; }
    R.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return R;
}

void report(const char* what, const Out& r) {
    fprintf(stderr, "  %s: ids %lld (cap %lld, resolve declared %lld, check '%s'); %lld steps, %lld turns, %lld hits (%lld on "
                    "prefixes holding ids above the cap), %lld re-prefills, %lld prefix evictions, %lld refusals, %lld "
                    "rollbacks; %lld tokens written, the cache at most %lld tokens, the largest id %lld; %lld writes / %lld "
                    "reads at ids above the cap; BKS %lld loads, %lld write-backs; %lld reads, %lld differ (%lld unresolved, "
                    "%lld untranslated), %.1f s%s%s\n",
            what, (long long)r.ids, (long long)r.cap, (long long)r.declared, r.check.c_str(), (long long)r.steps,
            (long long)r.turns, (long long)r.hits, (long long)r.hits_above, (long long)r.reprefills, (long long)r.evictions,
            (long long)r.refused, (long long)r.rollbacks, (long long)r.tokens, (long long)r.max_cached, (long long)r.max_id,
            (long long)r.writes_above, (long long)r.reads_above, (long long)r.loads, (long long)r.writebacks,
            (long long)r.reads, (long long)r.bad, (long long)r.unresolved, (long long)r.untranslated, r.secs,
            r.first_bad.empty() ? "" : " -- first: ", r.first_bad.c_str());
}

/* ------------------------------------------------------------------ sizing facts */

struct Facts {
    int rc = 0;
    int64_t a_blocks = 0, k_blocks = 0, k_slots = 0, a_pool = 0, k_pool = 0, mirror_bytes = 0, mirror_stride = 0, maps = 0;
    int64_t bks_blocks = 0, bks_bytes = 0, ceiling = 0, avail_a = 0, avail_k = 0, host_cost = 0, stage = 0;
    bool engaged = false;
    std::string check;
    KVIdcapFacts f;
    bool operator==(const Facts& o) const {
        return rc == o.rc && a_blocks == o.a_blocks && k_blocks == o.k_blocks && k_slots == o.k_slots && a_pool == o.a_pool &&
               k_pool == o.k_pool && mirror_bytes == o.mirror_bytes && mirror_stride == o.mirror_stride && maps == o.maps &&
               bks_blocks == o.bks_blocks && bks_bytes == o.bks_bytes && ceiling == o.ceiling && avail_a == o.avail_a &&
               avail_k == o.avail_k && host_cost == o.host_cost && engaged == o.engaged;
    }
};

Facts facts(int64_t budget, int idcap, int64_t bks, int64_t seqs = 4, int64_t ctx = 1024) {
    Sw sw(budget, idcap, bks);
    Rig g;
    Facts x;
    x.rc = g.setup(kSmall, seqs, ctx);
    if (x.rc < 0) return x;
    const KVGroupPlan* a = g.kv.plan(G_ATTN);
    const KVGroupPlan* k = g.kv.plan(G_BKEY);
    x.a_blocks = a->n_blocks;
    x.k_blocks = k->n_blocks;
    x.k_slots = k->pool_blocks();
    x.a_pool = a->pool_bytes;
    x.k_pool = k->pool_bytes;
    x.mirror_bytes = g.mv->host_bytes;
    x.mirror_stride = g.mv->host_layer_stride;
    x.maps = g.maps;
    if (const KVBksHost* h = g.kv.bks_host(G_BKEY)) { x.bks_blocks = h->blocks; x.bks_bytes = h->bytes; }
    x.ceiling = g.ceiling;
    x.avail_a = g.kv.available_blocks(G_ATTN);
    x.avail_k = g.kv.available_blocks(G_BKEY);
    x.host_cost = g.kv.stream_store().cost(g.kv.plans(), ctx, seqs).host_bytes;
    x.stage = a->pool_bytes - kv_ring_bytes(*a, a->pool_blocks());
    x.engaged = kvstream_idcap_engaged(BS, ctx, seqs);
    if (x.engaged) {
        const int64_t lifted = kvstream_idcap_decl_blocks(g.gs, plugin_rule(BS, ctx, seqs, budget), g.lba, ctx, seqs);
        const Program pr = resolve_program(lifted, lifted, g.lba);
        const char* why = kvstream_idcap_check(pr, g.kv, G_ATTN, ctx, seqs, &x.f);
        x.check = why ? why : "ok";
    }
    return x;
}

}  /* namespace */

/* Sizing: today's carve without the lever, without a budget and with a budget at most the cap; above the cap every consumer
 * takes the budget's id space, the probe's ceiling grows by exactly what it adds, and the manager hands out every id. */
TEST(lever_idcap_sizes_every_consumer_from_the_budget_above_the_cap_and_nothing_below_it) {
    /* 4 x 1024 tokens of 4-token blocks: the cap is 1024 blocks */
    for (int64_t bks : { (int64_t)0, (int64_t)2048 }) {
        const Facts base = facts(0, 0, bks);
        REQUIRE_EQ(base.rc, RAD_OK);
        CHECK_EQ(base.a_blocks, (int64_t)1024);
        CHECK(facts(0, 1, bks) == base);                          /* the switch alone: today */
        const Facts lo0 = facts(2048, 0, bks), lo1 = facts(2048, 1, bks);
        CHECK(lo0 == lo1);                                         /* a budget under the cap: today */
        CHECK_EQ(lo1.a_blocks, (int64_t)512);
        CHECK(!lo1.engaged);
        const Facts eq1 = facts(4096, 1, bks);                     /* the budget at the cap: today */
        CHECK(eq1 == facts(4096, 0, bks));
        CHECK(!eq1.engaged);
        const Facts hi0 = facts(16384, 0, bks), hi1 = facts(16384, 1, bks);
        CHECK(hi0 == base);                                        /* without the lever the cap binds (today) */
        CHECK(hi1.engaged);
        CHECK_EQ(hi1.check, std::string("ok"));
        CHECK_EQ(hi1.f.resolves, (int64_t)1);
        CHECK_EQ(hi1.f.siblings, (int64_t)1);
        CHECK_EQ(hi1.f.bks_copies, bks > 0 ? (int64_t)1 : (int64_t)0);
        CHECK_EQ(hi1.a_blocks, (int64_t)4096);                     /* the budget's id space */
        CHECK_EQ(hi1.k_blocks, (int64_t)4096);
        CHECK_EQ(hi1.avail_a, (int64_t)4096);
        CHECK_EQ(hi1.mirror_bytes, (int64_t)4096 * 2 * 128);       /* every layer's row of every id */
        CHECK_EQ(hi1.mirror_stride, (int64_t)4096 * 128);
        CHECK_EQ(hi1.maps - base.maps, kvstream_map_bytes(4096, 16, 2) - kvstream_map_bytes(1024, 16, 2));
        CHECK_EQ(hi1.stage - base.stage, (int64_t)(4096 - 1024) * 128);   /* one layer of the id space (not apart, no CST) */
        if (bks > 0) {
            CHECK_EQ(hi1.k_slots, base.k_slots);                   /* BKS's slots: the device stays */
            CHECK_EQ(hi1.k_slots, (int64_t)512);
            CHECK_EQ(hi1.k_pool, base.k_pool);
            CHECK_EQ(hi1.bks_blocks, (int64_t)4096);               /* its host copy over the id space */
            CHECK_EQ(hi1.bks_bytes, (int64_t)4096 * 3 * 256);
            CHECK_EQ(hi1.avail_k, (int64_t)512);
            CHECK_EQ(hi1.host_cost - base.host_cost, (int64_t)(4096 - 1024) * (2 * 128 + 3 * 256));
            /* the ceiling: the maps and the stage, nothing on the slots */
            CHECK_EQ(hi1.ceiling - base.ceiling, (hi1.maps - base.maps) + (hi1.stage - base.stage));
        } else {
            CHECK_EQ(hi1.k_slots, (int64_t)4096);                  /* the dense floor is the id space */
            CHECK_EQ(hi1.k_pool - base.k_pool, (int64_t)(4096 - 1024) * 3 * 256);
            CHECK_EQ(hi1.host_cost - base.host_cost, (int64_t)(4096 - 1024) * 2 * 128);
            CHECK_EQ(hi1.ceiling - base.ceiling,
                     (hi1.maps - base.maps) + (hi1.stage - base.stage) + (int64_t)(4096 - 1024) * 3 * 256);
        }
        /* the budget not a multiple of a block rounds up as today's rule */
        CHECK_EQ(facts(16383, 1, bks).a_blocks, (int64_t)4096);
    }
    /* the real manager hands out every id of the space: whole conversations held by the cache until the pool is full */
    for (int idcap : { 0, 1 }) {
        Sw sw(16384, idcap, 2048);
        Rig g;
        REQUIRE_EQ(g.setup(kSmall, 4, 1024), RAD_OK);
        int held = 0;
        int32_t top = -1;
        for (uint64_t s = 1; s <= 32; ++s) {
            CHECK_OK(g.kv.add_sequence(s));
            if (g.kv.ensure(s, 1024) != RAD_OK) { g.kv.free_sequence(s); break; }
            for (int32_t gi : { (int32_t)G_ATTN, (int32_t)G_BKEY })
                for (int32_t b : g.kv.block_table(s, gi)) { g.kv.retain_block(gi, b); top = std::max(top, b); }
            g.kv.free_sequence(s);
            g.bks.clear_queue();
            ++held;
        }
        fprintf(stderr, "  lever %s: the cache held %d conversations of 1024 tokens (%d tokens), the largest id %d\n",
                idcap ? "on" : "off", held, held * 1024, (int)top);
        CHECK_EQ(held, idcap ? 16 : 4);
        CHECK_EQ(top, idcap ? 4095 : 1023);
    }
    /* the switch's own truth table */
    {
        Sw sw(16384, 1, 0);
        CHECK(kvstream_idcap_engaged(BS, 1024, 4));
        CHECK(!kvstream_idcap_engaged(BS, 4096, 4));               /* 4 x 4096 = the budget: nothing above the cap */
        CHECK_EQ(kv_context_blocks(BS, 1024, 4), (int64_t)4096);
        CHECK_EQ(kv_context_blocks(BS, 64, 4), (int64_t)4096);
    }
    {
        Sw sw(100, 1, 0);                                          /* a budget under one context: one context, as today */
        CHECK_EQ(kv_context_blocks(BS, 1024, 4), (int64_t)256);
        CHECK(!kvstream_idcap_engaged(BS, 1024, 4));
    }
}

/* The architecture's kv_resolve `blocks`: the builder lifts the plugin's value for the streamed group's layer bytes only,
 * leaves any other value and any other group alone, and the start check refuses every consumer left at the cap. */
TEST(lever_idcap_lifts_the_kv_resolve_declaration_and_the_start_check_names_each_consumer_left_at_the_cap) {
    const std::vector<KVGroupInfo> gs = groups(kSmall);   /* attn 128 B a layer block, bkey 256 B */
    /* the served shape: 32 x 262,144 at 12,582,912 */
    {
        Sw sw(12582912, 1, 0);
        const int64_t plug = plugin_rule(BS, 262144, 32, 12582912);
        CHECK_EQ(plug, (int64_t)2097152);                       /* the cap the plugin declares today */
        CHECK_EQ(kvstream_idcap_decl_blocks(gs, plug, 128, 262144, 32), (int64_t)3145728);
        CHECK_EQ(kvstream_idcap_decl_blocks(gs, plug, 256, 262144, 32), (int64_t)3145728);   /* bkey's bytes: its own bs 4 */
        CHECK_EQ(kvstream_idcap_decl_blocks(gs, plug, 192, 262144, 32), plug);   /* no group of those bytes */
        CHECK_EQ(kvstream_idcap_decl_blocks(gs, 12345, 128, 262144, 32), (int64_t)12345);   /* another rule: left */
        CHECK_EQ(kvstream_idcap_decl_blocks(gs, 3145728, 128, 262144, 32), (int64_t)3145728);   /* already lifted */
    }
    {
        Sw sw(12582912, 0, 0);                                  /* the lever off: the plugin's value */
        CHECK_EQ(kvstream_idcap_decl_blocks(gs, 2097152, 128, 262144, 32), (int64_t)2097152);
    }
    {
        Sw sw(7602176, 1, 0);                                   /* a budget under the cap: the plugin's value = the carve */
        const int64_t plug = plugin_rule(BS, 262144, 32, 7602176);
        CHECK_EQ(plug, (int64_t)1900544);
        CHECK_EQ(kvstream_idcap_decl_blocks(gs, plug, 128, 262144, 32), plug);
        CHECK_EQ(kv_context_blocks(BS, 262144, 32), plug);
    }
    {
        Sw sw(0, 1, 0);                                         /* no budget */
        CHECK_EQ(kvstream_idcap_decl_blocks(gs, 2097152, 128, 262144, 32), (int64_t)2097152);
    }
    /* the start check on a carved rig */
    {
        Sw sw(16384, 1, 2048);
        Rig g;
        REQUIRE_EQ(g.setup(kSmall, 4, 1024), RAD_OK);
        KVIdcapFacts f;
        CHECK(kvstream_idcap_check(resolve_program(4096, 4096, 128, 13), g.kv, G_ATTN, 1024, 4, &f) == nullptr);
        CHECK_EQ(f.resolves, (int64_t)13);
        CHECK_EQ(f.id_blocks, (int64_t)4096);
        CHECK_EQ(f.cap_blocks, (int64_t)1024);
        /* a declaration left at the cap, in the base or in a band's frozen geometry */
        const char* w1 = kvstream_idcap_check(resolve_program(1024, 1024, 128), g.kv, G_ATTN, 1024, 4, nullptr);
        CHECK(w1 && std::string(w1).find("'blocks'") != std::string::npos);
        const char* w2 = kvstream_idcap_check(resolve_program(4096, 1024, 128), g.kv, G_ATTN, 1024, 4, nullptr);
        CHECK(w2 && std::string(w2).find("frozen geometry") != std::string::npos);
        /* another group's resolve is not this one's; no resolve at all is refused */
        const char* w3 = kvstream_idcap_check(resolve_program(1024, 1024, 256), g.kv, G_ATTN, 1024, 4, nullptr);
        CHECK(w3 && std::string(w3).find("no resolved kv_resolve") != std::string::npos);
        /* the group named is not the streamed one */
        CHECK(kvstream_idcap_check(resolve_program(4096, 4096, 128), g.kv, G_BKEY, 1024, 4, nullptr) != nullptr);
    }
    {
        /* a carve left at the cap (planned without the lever) under a start that has it: refused */
        Rig g;
        {
            Sw sw(16384, 0, 2048);
            REQUIRE_EQ(g.setup(kSmall, 4, 1024), RAD_OK);
        }
        Sw sw(16384, 1, 2048);
        const char* w = kvstream_idcap_check(resolve_program(4096, 4096, 128), g.kv, G_ATTN, 1024, 4, nullptr);
        CHECK(w && std::string(w).find("carve") != std::string::npos);
    }
    {
        Sw sw(4096, 1, 2048);                                   /* not engaged: the engine never asks; the check says so */
        Rig g;
        REQUIRE_EQ(g.setup(kSmall, 4, 1024), RAD_OK);
        const char* w = kvstream_idcap_check(resolve_program(1024, 1024, 128), g.kv, G_ATTN, 1024, 4, nullptr);
        CHECK(w && std::string(w).find("changes nothing") != std::string::npos);
    }
}

/* The byte model across the larger space (scaled): every read is the reference's at the block id; the cache holds more than
 * the cap's tokens; turns adopt prefixes holding ids above the cap; the lever off on the same driver is today's; each
 * mutation fails. */
TEST(lever_idcap_reads_every_block_at_its_id_across_the_larger_space_and_catches_each_alias) {
    int64_t reads = 0, bad = 0, above = 0, hits_above = 0, reprefills = 0, evictions = 0, loads = 0, wbs = 0, max_cached = 0;
    for (uint32_t seed = 1; seed <= 8; ++seed) {
        P p;
        p.seed = seed;
        const Out r = drive(p);
        REQUIRE_EQ(r.rc, RAD_OK);
        if (seed <= 2 || r.bad) report(("seed " + std::to_string(seed)).c_str(), r);
        CHECK_EQ(r.check, std::string("ok"));
        CHECK_EQ(r.bad, (int64_t)0);
        CHECK_EQ(r.ids, (int64_t)4096);
        CHECK(r.max_id >= 2048);                                   /* the upper half of the space is used */
        reads += r.reads; bad += r.bad; above += r.reads_above; hits_above += r.hits_above; reprefills += r.reprefills;
        evictions += r.evictions; loads += r.loads; wbs += r.writebacks; max_cached = std::max(max_cached, r.max_cached);
    }
    fprintf(stderr, "  8 seeds: %lld reads, %lld differ, %lld of them at ids above the cap; %lld turns on prefixes holding "
                    "ids above the cap, %lld re-prefills, %lld prefix evictions; BKS %lld loads / %lld write-backs; the cache "
                    "held at most %lld tokens (the cap: 4096)\n", (long long)reads, (long long)bad, (long long)above,
            (long long)hits_above, (long long)reprefills, (long long)evictions, (long long)loads, (long long)wbs,
            (long long)max_cached);
    CHECK(reads > 1000000);
    CHECK(above > 100000);
    CHECK(hits_above > 100);
    CHECK(reprefills > 10);
    CHECK(evictions > 100);
    CHECK(loads > 1000);
    CHECK(wbs > 1000);
    CHECK(max_cached > 4 * 4096 / 2);                              /* well past the cap */
    /* the lever off, the same budget: the cap binds, the cache never holds more than it */
    {
        P p;
        p.idcap = 0;
        p.seed = 3;
        const Out r = drive(p);
        report("lever off", r);
        CHECK_EQ(r.bad, (int64_t)0);
        CHECK_EQ(r.ids, (int64_t)1024);
        CHECK(r.max_cached <= 4096);
        CHECK_EQ(r.reads_above, (int64_t)0);
        CHECK(r.reads > 100000);
    }
    /* the lever without BKS (the block keys' dense pool over the whole space) */
    {
        P p;
        p.slots = 0;
        p.seed = 5;
        const Out r = drive(p);
        report("lever on, BKS off", r);
        CHECK_EQ(r.bad, (int64_t)0);
        CHECK(r.reads_above > 10000);
    }
    /* every alias / left-at-the-cap mutation must make reads differ */
    const char* name[] = { "", "mirror row of an id above the cap at id mod cap", "BKS host row of an id above the cap at id mod cap",
                           "kv_resolve declared at the cap" };
    for (int m = 1; m <= 3; ++m) {
        int64_t mb = 0;
        Out first;
        for (uint32_t seed = 1; seed <= 4 && mb == 0; ++seed) {
            P p;
            p.mut = m;
            p.seed = seed;
            const Out r = drive(p);
            mb += r.bad;
            if (r.bad) first = r;
        }
        fprintf(stderr, "  mutation %d (%s): %lld bad%s%s%s\n", m, name[m], (long long)mb,
                first.first_bad.empty() ? "" : " -- first: ", first.first_bad.c_str(),
                m == 3 ? (" -- start check: " + first.check).c_str() : "");
        CHECK(mb > 0);
        if (m == 3) CHECK(first.check != "ok");
    }
}

/* The byte model at the served sizes: 32 x 262,144 (the cap 8,388,608 tokens = 2,097,152 blocks), RADIANCE_FN4_KVS_CTX
 * 12,582,912, BKS 2,097,152: conversations write well over 8.39 M tokens, the cache evicts, later turns adopt prefixes whose
 * ids lie above the cap; every read is the reference's; the mirror alias fails. */
TEST(lever_idcap_at_the_served_sizes_reuses_prefixes_above_8_39_m_tokens_byte_for_byte) {
    P p;
    p.sh = &kLean;
    p.max_seqs = 32;
    p.max_ctx = 262144;
    p.budget = 12582912;
    p.slots = 2097152;
    p.n_convs = 96;
    p.run_max = 4;
    p.new_lo = 16384;
    p.new_hi = 98304;
    p.piece = 8192;
    p.steps = 1000000;
    p.stop_tokens = 30000000;
    p.lean = true;
    p.seed = 11;
    const Out r = drive(p);
    REQUIRE_EQ(r.rc, RAD_OK);
    report("served sizes", r);
    CHECK_EQ(r.check, std::string("ok"));
    CHECK_EQ(r.ids, (int64_t)3145728);
    CHECK_EQ(r.cap, (int64_t)2097152);
    CHECK_EQ(r.bad, (int64_t)0);
    CHECK(r.tokens >= 30000000);
    CHECK(r.max_cached > 8388608);                                 /* the cache held more than the old cap */
    CHECK(r.max_id >= 3000000);
    CHECK(r.hits_above > 20);
    CHECK(r.reads_above > 1000000);
    CHECK(r.evictions > 20);
    CHECK(r.reprefills > 5);
    /* the alias above the cap: caught at this size too */
    {
        P m = p;
        m.mut = 1;
        m.stop_tokens = 16000000;
        const Out x = drive(m);
        report("served sizes, mutation 1", x);
        CHECK(x.bad > 0);
    }
}

RAD_TEST_MAIN()
