/* kvcst_test.cpp -- Qwen CORUN-STRUCT lane, lever CST (core/kvstream/cst.h): the translated stage's one promise, held byte for
 * byte: every read a translated pass makes equals the read today's identity stage gives the same pass -- the mirror's bytes
 * for every block its table names, its own tokens from the identity store -- under random builds of conversations with shared
 * prefixes: lone prefill pieces, multi-sequence prefill steps, MIXED steps whose decode rows ride the ring (their table rows
 * must keep their ids, their tokens store nowhere on the stage), MIXED steps that do not ride (every row staged), MTP history
 * passes whose verified rows' positions the card sets (their slots come from the advance's twin of the group), builds at the
 * capacity edge and builds past it (refused). Both models run the same order (the copy, the identity store, the reads) over a
 * stage left holding the previous pass's bytes. The identity store writes bytes DIFFERENT from the mirror's (the worst case).
 * Each rule of the translation has a mutation (KVCstMap::test_mutation) this test must catch. */
#include "rad_test.h"

#include "kvstream/bind.h"
#include "kvstream/cst.h"
#include "kvstream/plan.h"
#include "sched/advance_impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace rad;

namespace {

/* kv_pool_bytes / kv_bind_views read kvs_apart from the environment once: the lever is a stage beside the ring. */
const int g_apart_env = (setenv("RADIANCE_FN4_KVS_APART", "1", 1), 0);

#define MUST(x) do { if (!(x)) { fprintf(stderr, "MUST failed %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

constexpr int     L  = 2;          /* layers the model stages (each pass copies each layer) */
constexpr int64_t BS = 4;          /* tokens a block */
constexpr int64_t BB = BS * 4;     /* bytes a block a layer: one uint32 a token */
constexpr int64_t NB = 4096;       /* the id space */

struct Conv {
    std::vector<int32_t> table;
    int32_t len = 0;               /* tokens written (the mirror holds them) */
};

struct World {
    std::mt19937 rng;
    std::vector<uint32_t> mirror;          /* [L][NB][BS] */
    std::vector<uint32_t> ids;             /* today's identity stage: [NB][BS], one layer (reused across layers) */
    std::vector<uint32_t> cst;             /* the translated stage: [cap][BS] */
    std::vector<int32_t>  free_ids;
    std::vector<Conv>     cv;
    KVCstMap              map;
    uint32_t              ver = 1;
    int64_t reads = 0, bad = 0, own = 0, builds = 0, refused = 0, edge = 0, ridden = 0, dev_rows = 0, multi = 0, shared = 0;
    std::string first_bad;

    explicit World(uint32_t seed) : rng(seed) {
        mirror.assign((size_t)(L * NB * BS), 0);
        ids.assign((size_t)(NB * BS), 0xdeadbeefu);
        for (int32_t i = (int32_t)NB - 1; i >= 0; --i) free_ids.push_back(i);
        std::shuffle(free_ids.begin(), free_ids.end() - 256, rng);   /* not always ascending: runs break */
        cv.resize(12);
    }
    uint32_t& mir(int l, int32_t b, int64_t o) { return mirror[(size_t)(((int64_t)l * NB + b) * BS + o)]; }
    void grow(Conv& c, int64_t upto) {
        while ((int64_t)c.table.size() * BS < upto) { MUST(!free_ids.empty()); c.table.push_back(free_ids.back()); free_ids.pop_back(); }
    }
    void retire(Conv& c) {
        /* a shared prefix block stays with its other holder: only ids nobody else names go back */
        for (int32_t id : c.table) {
            bool held = false;
            for (const Conv& o : cv) if (&o != &c) for (int32_t x : o.table) held = held || x == id;
            if (!held) free_ids.insert(free_ids.begin() + (int64_t)(rng() % (free_ids.size() + 1)), id);
        }
        c.table.clear(); c.len = 0;
    }
    void fail(const std::string& why) { if (!bad++) first_bad = why; }
};

/* One row of a build as both models see it. */
struct Row {
    Conv*   c = nullptr;
    int32_t ctx = 0, n = 0;        /* host plan: positions [ctx, ctx + n) (an upper bound for a card row) */
    bool    staged = true, dev = false;
    std::vector<int32_t> pos;      /* the positions the pass really writes (the card's for a card row) */
};

/* The real flat slot of position p of a row (the group's own table), -1 past it. */
int32_t real_slot(const Conv& c, int64_t p) {
    const int64_t bi = p / BS;
    return bi < (int64_t)c.table.size() && c.table[(size_t)bi] >= 0 ? (int32_t)(c.table[(size_t)bi] * BS + p % BS) : -1;
}

/* One staged pass. `cap_delta`: the capacity relative to the union (0 = exactly the union, -1 one short, else roomy). */
void pass(World& w, std::vector<Row>& rows, int cap_mode) {
    ++w.builds;
    /* the host build: tables, real flat slots at the host positions */
    KVCstBuild in;
    in.bs = BS; in.bb = BB; in.n_blocks = NB;
    int64_t pitch = 1, ntok = 0;
    for (const Row& r : rows) { pitch = std::max<int64_t>(pitch, (int64_t)r.c->table.size() + 3); ntok += r.n; }
    in.pitch = pitch;
    std::vector<int32_t> slot((size_t)ntok, -1);
    int64_t k = 0;
    for (const Row& r : rows) {
        for (int32_t j = 0; j < r.n; ++j) slot[(size_t)(k + j)] = real_slot(*r.c, (int64_t)r.ctx + j);
        KVCstRow cr; cr.table = &r.c->table; cr.staged = r.staged; cr.dev = r.dev; cr.tok0 = k; cr.n_tok = r.n;
        in.rows.push_back(cr);
        k += r.n;
    }
    in.slot = slot.data();
    in.n_tok = ntok;
    /* the union, for the capacity */
    std::vector<int32_t> uni;
    for (const Row& r : rows) if (r.staged) for (int32_t id : r.c->table) uni.push_back(id);
    std::sort(uni.begin(), uni.end());
    uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
    const int64_t U = (int64_t)uni.size();
    in.cap = cap_mode == 0 ? U : cap_mode < 0 ? U - 1 : U + 1 + (int64_t)(w.rng() % 64);
    if (in.cap < 1) in.cap = 1;
    KVCstOut out;
    const int rc = w.map.translate(in, &out);
    if (rc < 0) { w.fail("translate -> " + std::to_string(rc)); return; }
    if (U > in.cap) {
        /* past the capacity: refused, never run */
        if (rc == 1) { ++w.refused; return; }
        /* (mutation 5) translated anyway: the pass below runs on a stage of `cap` slots */
    } else if (rc != 0) {
        w.fail("a build within the capacity refused");
        return;
    }
    if (cap_mode == 0) ++w.edge;
    w.cst.resize((size_t)(in.cap * BS));
    for (size_t i = 0; i < w.cst.size(); ++i) w.cst[i] = (uint32_t)w.rng();   /* the previous pass's bytes */
    MUST((int64_t)out.table.size() == (int64_t)rows.size() * pitch);
    MUST((int64_t)out.flat.size() == ntok);

    /* a riding decode row keeps its ids (its ring resolve maps them) and stores nowhere on the stage */
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].staged) continue;
        for (size_t j = 0; j < rows[i].c->table.size(); ++j)
            if (out.table[i * (size_t)pitch + j] != rows[i].c->table[j]) { w.fail("a riding row's table entry is not its id"); break; }
    }
    /* the flat slots each model's identity store writes: the real ones (today), the translated ones (host rows: the build's;
     * card rows: the advance's twin over the translated table, from the positions the card set) */
    std::vector<int32_t> fl_id((size_t)ntok, -1), fl_cst((size_t)ntok, -1);
    k = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        const Row& r = rows[i];
        for (int32_t j = 0; j < r.n; ++j) {
            const int64_t p = r.pos[(size_t)j];
            fl_id[(size_t)(k + j)] = real_slot(*r.c, p);
            if (r.dev) {
                const int32_t* tr = out.table.data() + i * (size_t)pitch;
                const int64_t bi = p / BS;
                fl_cst[(size_t)(k + j)] = bi < pitch && tr[bi] >= 0 ? (int32_t)(tr[bi] * BS + p % BS) : -1;
                if (!r.staged) fl_cst[(size_t)(k + j)] = -1;
            } else {
                fl_cst[(size_t)(k + j)] = out.flat[(size_t)(k + j)];
            }
            if (!r.staged && out.flat[(size_t)(k + j)] != -1) w.fail("a riding row's token stores on the stage");
        }
        k += r.n;
    }
    for (int l = 0; l < L; ++l) {
        /* 1. the stage copy: today every staged block at its id; translated, the build's ranges */
        std::fill(w.ids.begin(), w.ids.end(), 0xdeadbeefu ^ (uint32_t)l ^ w.ver);
        for (int32_t b : uni) std::memcpy(&w.ids[(size_t)(b * BS)], &w.mir(l, b, 0), (size_t)BB);
        for (const KVStageRun& x : out.runs) {
            if (x.dst < 0 || x.off % BB || x.dst % BB || x.bytes % BB || x.off + x.bytes > NB * BB ||
                x.dst + x.bytes > in.cap * BB) { w.fail("a range outside the mirror row or the stage"); continue; }
            std::memcpy((uint8_t*)w.cst.data() + x.dst, (const uint8_t*)&w.mir(l, 0, 0) + x.off, (size_t)x.bytes);
        }
        /* 2. the identity store: this pass's tokens, bytes the mirror does not hold yet */
        k = 0;
        std::vector<uint32_t> vals((size_t)ntok);
        for (size_t i = 0; i < rows.size(); ++i)
            for (int32_t j = 0; j < rows[i].n; ++j, ++k) {
                vals[(size_t)k] = (w.ver++) ^ 0x80000000u;
                if (fl_id[(size_t)k] >= 0) w.ids[(size_t)fl_id[(size_t)k]] = vals[(size_t)k];
                const int32_t f = fl_cst[(size_t)k];
                if (f < 0) continue;
                if ((int64_t)f >= in.cap * BS) { w.fail("an identity store past the stage"); continue; }
                w.cst[(size_t)f] = vals[(size_t)k];
            }
        /* 3. the reads: every staged row reads every position of its table up to its end through its own table */
        for (size_t i = 0; i < rows.size(); ++i) {
            const Row& r = rows[i];
            if (!r.staged) continue;   /* a riding decode row reads the ring, not the stage */
            int64_t end = 0;
            for (int64_t p : r.pos) end = std::max<int64_t>(end, p + 1);
            const int32_t* tr = out.table.data() + i * (size_t)pitch;
            for (int64_t p = 0; p < end; ++p) {
                const int32_t idb = r.c->table[(size_t)(p / BS)];
                const uint32_t want = w.ids[(size_t)(idb * BS + p % BS)];
                const int32_t sl = tr[p / BS];
                ++w.reads;
                if (sl < 0 || sl >= in.cap) { w.fail("a staged row's table entry outside the stage"); continue; }
                const uint32_t got = w.cst[(size_t)(sl * BS + p % BS)];
                if (got != want) w.fail("pos " + std::to_string(p) + " layer " + std::to_string(l) + " row " + std::to_string(i));
            }
        }
        /* 4. the streamed store: the mirror, for the passes after */
        k = 0;
        for (size_t i = 0; i < rows.size(); ++i)
            for (int32_t j = 0; j < rows[i].n; ++j, ++k)
                if (fl_id[(size_t)k] >= 0) w.mir(l, (int32_t)(fl_id[(size_t)k] / BS), fl_id[(size_t)k] % BS) = vals[(size_t)k] ^ 0x80000000u;
    }
    for (Row& r : rows) {
        int32_t e = 0;
        for (int64_t p : r.pos) e = std::max<int32_t>(e, (int32_t)p + 1);
        if (e > r.c->len) r.c->len = e;
    }
}

Row prefill_row(World& w, Conv& c, int32_t n) {
    Row r; r.c = &c; r.ctx = c.len; r.n = n;
    w.grow(c, (int64_t)c.len + n);
    for (int32_t j = 0; j < n; ++j) r.pos.push_back(c.len + j);
    return r;
}

/* A decode / verify row: 2 rows (1 + n_spec); a card row's positions are the card's (the host ctx an upper bound) */
Row decode_row(World& w, Conv& c, bool staged, bool dev) {
    Row r; r.c = &c; r.n = 2; r.staged = staged; r.dev = dev;
    const int32_t at = c.len;
    w.grow(c, (int64_t)at + 2 + 3);   /* a lookahead block, as the drafter's ensure leaves it */
    r.ctx = dev ? at + 1 : at;
    /* the card's acceptance: the history rows past the last committed position repeat it (ADV_HIST) */
    const int32_t acc = dev ? (int32_t)(w.rng() % 2) : 1;
    for (int32_t j = 0; j < 2; ++j) r.pos.push_back(at + std::min<int32_t>(j, acc));
    if (dev) ++w.dev_rows;
    return r;
}

struct Result { int64_t reads = 0, bad = 0, builds = 0, refused = 0, edge = 0, ridden = 0, dev_rows = 0, multi = 0, shared = 0;
                std::string first; };

Result run(uint32_t seed, int mutation, int turns) {
    KVCstMap::test_mutation().store(mutation);
    World w(seed);
    for (int t = 0; t < turns; ++t) {
        /* a conversation ends now and then; a new one may adopt another's prefix (whole blocks, read-only) */
        for (Conv& c : w.cv) {
            if (c.len > 600 || (c.len > 0 && w.rng() % 29 == 0)) w.retire(c);
            if (c.len == 0 && c.table.empty() && w.rng() % 3 == 0) {
                Conv& o = w.cv[w.rng() % w.cv.size()];
                if (&o != &c && o.len >= 4 * BS) {
                    const int64_t nb = 1 + (int64_t)(w.rng() % (o.len / BS - 1));
                    c.table.assign(o.table.begin(), o.table.begin() + nb);
                    c.len = (int32_t)(nb * BS);
                    ++w.shared;
                }
            }
        }
        std::vector<Conv*> live, fresh;
        for (Conv& c : w.cv) (c.len > 0 ? live : fresh).push_back(&c);
        std::vector<Row> rows;
        const int kind = (int)(w.rng() % 6);
        auto pick = [&](std::vector<Conv*>& v) -> Conv* {
            if (v.empty()) return nullptr;
            const size_t i = w.rng() % v.size();
            Conv* c = v[i];
            v.erase(v.begin() + (int64_t)i);
            return c;
        };
        std::vector<Conv*> all = live;
        all.insert(all.end(), fresh.begin(), fresh.end());
        std::shuffle(all.begin(), all.end(), w.rng);
        int cap_mode = 1;
        if (kind == 0) {
            /* a lone prefill piece */
            Conv* c = pick(all);
            rows.push_back(prefill_row(w, *c, 1 + (int32_t)(w.rng() % 90)));
        } else if (kind == 1) {
            /* a multi-sequence prefill step */
            const int n = 2 + (int)(w.rng() % 3);
            for (int i = 0; i < n && !all.empty(); ++i) rows.push_back(prefill_row(w, *pick(all), 1 + (int32_t)(w.rng() % 60)));
            ++w.multi;
        } else if (kind == 2 || kind == 3) {
            /* a MIXED step: decode rows first (batch_split), then a prefill piece; kind 2 rides (the decode rows on the ring) */
            const bool ride = kind == 2;
            std::vector<Conv*> dec;
            for (Conv* c : live) if (w.rng() % 2) dec.push_back(c);
            for (Conv* c : dec) all.erase(std::find(all.begin(), all.end(), c));
            for (Conv* c : dec) rows.push_back(decode_row(w, *c, !ride, false));
            if (all.empty()) continue;
            rows.push_back(prefill_row(w, *pick(all), 1 + (int32_t)(w.rng() % 80)));
            if (ride && !dec.empty()) ++w.ridden;
        } else if (kind == 4) {
            /* an MTP history pass of a MIXED step: the decoders' verified rows at the card's positions, the piece's host rows */
            std::vector<Conv*> dec;
            for (Conv* c : live) if (w.rng() % 2) dec.push_back(c);
            for (Conv* c : dec) all.erase(std::find(all.begin(), all.end(), c));
            for (Conv* c : dec) rows.push_back(decode_row(w, *c, true, true));
            if (all.empty()) continue;
            rows.push_back(prefill_row(w, *pick(all), 5 + (int32_t)(w.rng() % 60)));
        } else {
            /* the capacity edge: exactly the union, or one short (refused) */
            const int n = 1 + (int)(w.rng() % 3);
            for (int i = 0; i < n && !all.empty(); ++i) rows.push_back(prefill_row(w, *pick(all), 1 + (int32_t)(w.rng() % 40)));
            cap_mode = (w.rng() % 2) ? 0 : -1;
        }
        if (rows.empty()) continue;
        pass(w, rows, cap_mode);
    }
    KVCstMap::test_mutation().store(0);
    Result r;
    r.reads = w.reads; r.bad = w.bad; r.builds = w.builds; r.refused = w.refused; r.edge = w.edge; r.ridden = w.ridden;
    r.dev_rows = w.dev_rows; r.multi = w.multi; r.shared = w.shared; r.first = w.first_bad;
    return r;
}

}  /* namespace */

TEST(a_translated_pass_reads_today_s_identity_bytes_under_random_builds) {
    for (uint32_t seed : { 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u }) {
        const Result r = run(seed, 0, 500);
        CHECK_EQ(r.bad, 0);
        if (r.bad) fprintf(stderr, "seed %u: %lld bad of %lld reads, first %s\n", seed, (long long)r.bad, (long long)r.reads,
                           r.first.c_str());
        CHECK(r.reads > 50000);
        /* the schedule exercised what it is for */
        CHECK(r.ridden > 20);
        CHECK(r.dev_rows > 50);
        CHECK(r.multi > 20);
        CHECK(r.edge > 10);
        CHECK(r.refused > 10);
        CHECK(r.shared > 5);
        fprintf(stderr, "seed %u: %lld builds, %lld reads, %lld at the edge, %lld refused, %lld riding, %lld card rows, %lld shared\n",
                seed, (long long)r.builds, (long long)r.reads, (long long)r.edge, (long long)r.refused, (long long)r.ridden,
                (long long)r.dev_rows, (long long)r.shared);
    }
}

/* Every rule is load-bearing: break it and the reads (or the riding rows' check) say so. */
TEST(each_translation_rule_has_a_mutation_the_model_catches) {
    for (int mut : { 1, 2, 3, 4, 5 }) {
        int64_t bad = 0;
        std::string first;
        for (uint32_t seed : { 1u, 2u, 3u, 4u }) {
            const Result r = run(seed, mut, 300);
            if (r.bad && first.empty()) first = r.first;
            bad += r.bad;
        }
        CHECK(bad > 0);
        fprintf(stderr, "mutation %d: %lld bad (first: %s)\n", mut, (long long)bad, first.c_str());
    }
}

/* The ranges: dense slots in table order, consecutive (block, slot) pairs joined, a shared block one slot. */
TEST(the_ranges_join_consecutive_pairs_and_a_shared_block_takes_one_slot) {
    KVCstMap m;
    KVCstOut o;
    const std::vector<int32_t> a = { 10, 11, 12, 40, 41 }, b = { 10, 11, 7, 8 };
    KVCstBuild in;
    in.bs = BS; in.bb = BB; in.n_blocks = NB; in.cap = 7; in.pitch = 8;
    KVCstRow r0; r0.table = &a; r0.staged = true;
    KVCstRow r1; r1.table = &b; r1.staged = true;
    in.rows = { r0, r1 };
    REQUIRE_EQ(m.translate(in, &o), 0);
    CHECK_EQ(o.blocks, (int64_t)7);
    REQUIRE_EQ((int)o.runs.size(), 3);
    CHECK_EQ(o.runs[0].off, 10 * BB); CHECK_EQ(o.runs[0].dst, (int64_t)0);      CHECK_EQ(o.runs[0].bytes, 3 * BB);
    CHECK_EQ(o.runs[1].off, 40 * BB); CHECK_EQ(o.runs[1].dst, 3 * BB);          CHECK_EQ(o.runs[1].bytes, 2 * BB);
    CHECK_EQ(o.runs[2].off, 7 * BB);  CHECK_EQ(o.runs[2].dst, 5 * BB);          CHECK_EQ(o.runs[2].bytes, 2 * BB);
    const int32_t want[16] = { 0, 1, 2, 3, 4, -1, -1, -1,   0, 1, 5, 6, -1, -1, -1, -1 };
    for (int i = 0; i < 16; ++i) CHECK_EQ(o.table[(size_t)i], want[i]);
    /* one block over: refused, nothing filled */
    in.cap = 6;
    CHECK_EQ(m.translate(in, &o), 1);
    CHECK(o.runs.empty());
    CHECK_EQ(o.blocks, (int64_t)7);
    /* a table wider than the pitch, an id past the id space: refused as errors */
    in.cap = 64; in.pitch = 4;
    CHECK(m.translate(in, &o) < 0);
    in.pitch = 8; in.n_blocks = 20;
    CHECK(m.translate(in, &o) < 0);
}

/* The advance's twin (sched/advance_impl.h adv_slot): a card row's translated flat slot from the position the card set, over
 * the translated table, is the build's slot of the block the real table maps the same position to. */
TEST(the_twin_group_gives_a_card_row_the_slot_of_its_real_block) {
    KVCstMap m;
    KVCstOut o;
    const std::vector<int32_t> t = { 900, 33, 34, 35, 2048 };
    KVCstBuild in;
    in.bs = BS; in.bb = BB; in.n_blocks = NB; in.cap = 16; in.pitch = 6;
    KVCstRow r; r.table = &t; r.staged = true; r.dev = true; r.tok0 = 0; r.n_tok = 4;
    std::vector<int32_t> host = { -1, -1, -1, -1 };   /* a card row's host slots past its table */
    in.rows = { r }; in.slot = host.data(); in.n_tok = 4;
    REQUIRE_EQ(m.translate(in, &o), 0);
    /* a slab: [pitch] real table, [pitch] translated table, [4] slots, [4] translated slots, [1] first, [2] used */
    std::vector<int32_t> slab(64, -7);
    for (int j = 0; j < 6; ++j) { slab[(size_t)j] = j < 5 ? t[(size_t)j] : -1; slab[(size_t)(6 + j)] = o.table[(size_t)j]; }
    slab[20] = 0;
    AdvGroup g[2] = {};
    for (AdvGroup& x : g) { x.block_size = (int32_t)BS; x.paged = 1; x.pitch = 6; x.first_off = 20 * 4; }
    g[0].bt_off = 0;      g[0].slot_off = 12 * 4; g[0].used_off = 21 * 4;
    g[1].bt_off = 6 * 4;  g[1].slot_off = 16 * 4; g[1].used_off = 22 * 4;
    AdvanceArgs a;
    a.slab = (char*)slab.data();
    std::vector<int32_t> pos = { 9, 10, 11, 11 };   /* the card's positions: a repeat past the last committed one */
    std::vector<char> big(4096, 0);
    std::memcpy(big.data(), slab.data(), slab.size() * 4);
    std::memcpy(big.data() + 1024, g, sizeof g);
    std::memcpy(big.data() + 2048, pos.data(), pos.size() * 4);
    a.slab = big.data();
    a.grp_off = 1024;
    a.pos_off = 2048;
    a.n_groups = 2;
    adv_groups(a, 0, 0, 9, 4, 3);
    const int32_t* s = (const int32_t*)big.data();
    for (int j = 0; j < 4; ++j) {
        const int32_t real = s[12 + j], tr = s[16 + j];
        CHECK_EQ(real, (int32_t)(t[(size_t)(pos[(size_t)j] / BS)] * BS + pos[(size_t)j] % BS));
        CHECK(tr >= 0 && tr < in.cap * BS);
        /* the same block's slot, the same offset */
        int32_t slot_of_real = -1;
        for (const auto& pr : o.pairs) if (pr.first == real / BS) slot_of_real = pr.second;
        CHECK_EQ(tr / (int32_t)BS, slot_of_real);
        CHECK_EQ(tr % (int32_t)BS, real % (int32_t)BS);
    }
    /* the negative control: without the twin (n_groups 1) the translated slots stay as the build left them */
    std::memcpy(big.data() + 16 * 4, o.flat.data(), 16);
    a.n_groups = 1;
    adv_groups(a, 0, 0, 9, 4, 3);
    CHECK_EQ(s[16], -1);
}

/* Unset = today: the stage spans the id space; set, the plan's stage is the capacity in whole blocks, at most the id space, and
 * the pool beside the ring is ring + that. */
TEST(the_stage_is_the_capacity_only_when_the_lever_is_set) {
    (void)g_apart_env;
    REQUIRE(kvstream_stage_apart());
    kvstream_cst_test().store(0);   /* the lever off, whatever the environment says */
    CHECK_EQ(kvstream_stage_blocks(4, 1000000), (int64_t)1000000);
    KVGroupPlan p;
    p.kind = RAD_KV_FULL; p.block_size = 4; p.n_layers = 13; p.bytes_per_block = 13 * 2048;
    const int64_t ring = 82080, ctx = 2359296;
    const int64_t off = kv_pool_bytes(p, ring, ctx);
    CHECK_EQ(off, ring * p.bytes_per_block + ctx * 2048);
    kvstream_cst_test().store(524288);
    CHECK_EQ(kvstream_stage_blocks(4, 1000000), (int64_t)131072);
    CHECK_EQ(kvstream_stage_blocks(4, 1000), (int64_t)1000);
    CHECK_EQ(kvstream_stage_blocks(4, 131071), (int64_t)131071);
    CHECK_EQ(kv_pool_bytes(p, ring, ctx), ring * p.bytes_per_block + 131072 * 2048);
    /* the views: the stage beside the ring at the capacity, one layer deep */
    p.n_blocks = ctx; p.n_slots = ring; p.depth = 1;
    std::vector<uint8_t> dummy(16);
    p.base = dummy.data();
    KVPoolBinding b;
    kv_bind_views(p, &b);
    CHECK(b.has_stage);
    CHECK_EQ(b.stage.shape0, (int64_t)131072);
    CHECK_EQ(b.stage.bytes, (int64_t)131072 * 2048);
    CHECK_EQ(b.stage.base_off, b.ring.bytes);
    kvstream_cst_test().store(-1);
    const char* env = std::getenv("RADIANCE_FN4_KVS_CST");
    CHECK_EQ(kvstream_cst_tokens(), (int64_t)(env && std::atoll(env) > 0 ? std::atoll(env) : 0));   /* unset: 0, today */
    CHECK(!kvcst_on());
    CHECK(kvcst_fits(1ll << 40));
}

RAD_TEST_MAIN()
