/* kvhshare_test.cpp -- Qwen KV-capacity steps L3c / L3d, lever HSHARE (RADIANCE_FN4_KVS_HSHARE, core/kvstream/hshare.h): host
 * copies with the same bytes on several ranks pinned once, held byte for byte against today.
 *
 *   - the decision (kvhshare_plan) on the ranks' declarations: the head mapping, the k / v slice check, the replicated
 *     block-key projection, every refusal;
 *   - the stores: four ranks' real KVManagers planning, taking (or borrowing) their host copies and carving as the engine does
 *     -- the costs the host gate sums and the start line prints, the shared addresses, the owners freeing and the borrowers not;
 *   - the BYTE MODEL: four ranks in two KV-head pairs, each running its own program of today's accesses (rank 0's manager hands
 *     out the ids: random conversations with prefill pieces, decode, verify + rollback, later turns adopting cached prefixes,
 *     cache evictions, preempt-keep + rejoin, lever BKS's write-backs and loads) on its own stream, INTERLEAVED at random with
 *     the other ranks' at copy-chunk / token granularity, coupled only where the engine couples them (every layer's and every
 *     pass's all-reduce: a barrier) and with the host running builds ahead of the cards. Each pair shares one mirror, all four
 *     one block-key host copy. Every read (a staged pass's attention over the stage, a decode pass's over the ring after its
 *     resolve, qsa_score over the block-key slots) is compared with the same rank's program run alone on PRIVATE copies (today).
 *     Mutations that must make reads differ: a pair rank writing other bytes, a resolve before its own store, a mirror shared
 *     across KV heads, BKS loads before the rank's own write-backs, no collective between passes. */
#include "rad_test.h"

#include "kvstream/bks.h"
#include "kvstream/bringup.h"
#include "kvstream/hshare.h"
#include "kvstream/plan.h"
#include "mem/kv.h"
#include "mem/pools.h"
#include "rad_core.h"
#include "rad_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <vector>

using namespace rad;

namespace {

enum : int32_t { G_NULL = 0, G_ATTN = 1, G_BKEY = 2 };
constexpr int64_t BS = 4;      /* tokens a block */
constexpr int     NLA = 2;     /* the streamed group's layers */
constexpr int     NLB = 3;     /* the block keys' layers */
constexpr int     RANKS = 4;   /* two KV heads over four ranks */

std::vector<KVGroupInfo> groups() {
    std::vector<KVGroupInfo> g;
    g.push_back(KVGroupInfo{});
    {
        KVGroupInfo k;                 /* kv_attn: streamed */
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
        KVGroupInfo k;                 /* kv_qsa_bkey: dense-read, lever BKS's slots */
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

struct Switches {
    Switches(int64_t bks, int hs) { kvstream_bks_test().store(bks); kvstream_hshare_test().store(hs); }
    ~Switches() { kvstream_bks_test().store(-1); kvstream_hshare_test().store(-1); }
};
struct HMut {
    explicit HMut(int m) { kvhshare_test_mutation().store(m); }
    ~HMut() { kvhshare_test_mutation().store(0); }
};
struct BMut {
    explicit BMut(int m) { KVBks::test_mutation().store(m); }
    ~BMut() { KVBks::test_mutation().store(0); }
};

/* An allocator that counts what it hands out and takes back. */
struct Counting : MemAllocator {
    int64_t allocs = 0, frees = 0, bytes = 0;
    void* alloc(int64_t b, int k) override { ++allocs; bytes += b; return rad_malloc_allocator().alloc(b, k); }
    void free(void* p, int k) override { ++frees; rad_malloc_allocator().free(p, k); }
    const char* name() const override { return "counting"; }
};

/* Four ranks' managers as the engine brings them up: each plans; the share is set (an owner is a lower rank); in rank order each
 * takes or borrows its host copies and carves. `across` forces every rank onto rank 0's mirror (a share across KV heads). */
struct World {
    Config cfg[RANKS];
    Pools pools[RANKS];
    KVManager kv[RANKS];
    int mown[RANKS] = {0, 1, 2, 3}, bown[RANKS] = {0, 1, 2, 3};
    int setup(int64_t max_seqs, int64_t max_ctx, int64_t bks_tokens, int hs, MemAllocator& host, bool across = false) {
        Switches sw(bks_tokens, hs);
        for (int r = 0; r < RANKS; ++r) {
            mown[r] = (hs & 1) ? (across ? 0 : kvhshare_mirror_owner(r, RANKS, 2)) : r;
            bown[r] = (hs & 2) ? 0 : r;
        }
        for (int r = 0; r < RANKS; ++r) {
            cfg[r] = cfg_for(max_seqs, max_ctx);
            RAD_TRY(kv[r].plan_groups(groups(), cfg[r]));
            kv[r].cap_resident_tokens(G_ATTN, 64);   /* kv_attn streams */
            const int64_t need = kv[r].pool_mib_for_tokens(cfg[r].max_ctx, 1024);
            if (need <= 0) return RAD_E_NOMEM;
            cfg[r].vram_kv_mib = need;
            RAD_TRY(pools[r].configure(cfg[r], 0, &rad_malloc_allocator(), &rad_malloc_allocator()));
            KVHostShare s;
            if (mown[r] != r) { s.mirror = &kv[mown[r]].stream_store(); s.mirror_rank = mown[r]; }
            if (bown[r] != r) { s.bks = &kv[bown[r]].stream_store(); s.bks_rank = bown[r]; }
            kv[r].share_stream(s);
        }
        for (int r = 0; r < RANKS; ++r) {
            RAD_TRY(kv[r].alloc_stream(host, pools[r].kv()));
            RAD_TRY(kv[r].carve(pools[r].kv()));
        }
        return RAD_OK;
    }
    void release(MemAllocator& host) { for (int r = 0; r < RANKS; ++r) kv[r].free_stream(host); }
};

/* ---------------------------------------------------------------- the decision on synthetic declarations */
const std::string kPlug = "qwen4exp_fp8";   /* the plugin the loader selects for model arch qwen4exp (kvstream/bks_gate.h) */
Program mk_prog(int rank, const char* arch = "qwen4exp") {
    Program p;
    p.weights.push_back(WeightInfo{});   /* the sentinel: handles are 1-based */
    p.meta.arch_id = arch;
    p.meta.n_head_kv = 2;
    auto add = [&](const std::string& n, int shard, int64_t lo, int64_t hi) {
        WeightInfo w;
        w.name = n;
        w.decl.shard = shard;
        w.shard_lo = lo;
        w.shard_hi = hi;
        p.weights.push_back(w);
    };
    for (int l : { 3, 7, 47, 48 }) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const int64_t lo = (rank / 2) * 256;
        for (const char* t : { "attn_k.weight", "attn_k.scale", "attn_v.weight", "attn_v.scale" })
            add(b + t, RAD_SHARD_ROW, lo, lo + 256);
        add(b + "attn_k_norm.weight", RAD_SHARD_NONE, 0, 0);
        add(b + "attn_qg.weight", RAD_SHARD_ROW, 0, 0);          /* the rank's own q heads: not a K / V weight */
        add(b + "qsa_qk.weight", RAD_SHARD_NONE, 0, 0);
        add(b + "qsa_qk.scale", RAD_SHARD_NONE, 0, 0);
        add(b + "qsa_k_norm.weight", RAD_SHARD_NONE, 0, 0);
    }
    return p;
}
WeightInfo* find_w(Program& p, const std::string& n) {
    for (auto& w : p.weights) if (w.name == n) return &w;
    return nullptr;
}

}  /* namespace */

TEST(lever_hshare_shares_only_what_the_declarations_prove_identical) {
    std::vector<Program> P;
    for (int r = 0; r < RANKS; ++r) P.push_back(mk_prog(r));
    auto progs = [&](std::vector<Program>& v) { std::vector<const Program*> o; for (auto& p : v) o.push_back(&p); return o; };
    {
        const KVHSharePlan h = kvhshare_plan(progs(P), 3, true, true, kPlug);
        CHECK(h.mirror_why.empty());
        CHECK(h.bks_why.empty());
        CHECK(h.mirror_owner == std::vector<int>({ 0, 0, 2, 2 }));
        CHECK(h.bks_owner == std::vector<int>({ 0, 0, 0, 0 }));
        CHECK_EQ(h.mirror_borrowers, 2);
        CHECK_EQ(h.bks_borrowers, 3);
        CHECK_EQ(h.kv_weights_checked, (int64_t)2 * 4 * 5);   /* two borrowers x four layers x (k, k scale, v, v scale, k norm) */
        CHECK_EQ(h.bkey_weights_checked, (int64_t)4 * 3);
        fprintf(stderr, "  granted: mirror owners {0,0,2,2} (%lld k / v slices compared), block-key copy owner 0 (%lld replicated)\n",
                (long long)h.kv_weights_checked, (long long)h.bkey_weights_checked);
    }
    {   /* one part only */
        const KVHSharePlan a = kvhshare_plan(progs(P), 1, true, false, kPlug);
        CHECK(a.mirror_why.empty());
        CHECK(a.bks_why.empty());
        CHECK(a.bks_owner == std::vector<int>({ 0, 1, 2, 3 }));
        const KVHSharePlan b = kvhshare_plan(progs(P), 2, false, true, kPlug);
        CHECK(b.bks_why.empty());
        CHECK(b.mirror_owner == std::vector<int>({ 0, 1, 2, 3 }));
    }
    {   /* nothing to share: no streamed group / no BKS copy */
        const KVHSharePlan h = kvhshare_plan(progs(P), 3, false, false, kPlug);
        CHECK(!h.mirror_why.empty());
        CHECK(!h.bks_why.empty());
        fprintf(stderr, "  refused (no stream): %s\n  refused (no BKS): %s\n", h.mirror_why.c_str(), h.bks_why.c_str());
    }
    {   /* MUTATION 1 at the start: every rank onto rank 0's mirror -> the slice check refuses */
        HMut m(1);
        const KVHSharePlan h = kvhshare_plan(progs(P), 1, true, false, kPlug);
        CHECK(!h.mirror_why.empty());
        CHECK(h.mirror_owner == std::vector<int>({ 0, 1, 2, 3 }));
        fprintf(stderr, "  refused (mutation 1, a share across KV heads): %s\n", h.mirror_why.c_str());
    }
    {   /* a pair rank taking another slice of one plane */
        std::vector<Program> Q = P;
        WeightInfo* w = find_w(Q[1], "blk.47.attn_v.scale");
        REQUIRE(w != nullptr);
        w->shard_lo = 256; w->shard_hi = 512;
        const KVHSharePlan h = kvhshare_plan(progs(Q), 3, true, true, kPlug);
        CHECK(!h.mirror_why.empty());
        CHECK(h.bks_why.empty());
        fprintf(stderr, "  refused (a pair rank's other slice): %s\n", h.mirror_why.c_str());
        HMut m(2);   /* the check skipped: granted -- the check is what refuses */
        CHECK(kvhshare_plan(progs(Q), 1, true, false, kPlug).mirror_why.empty());
    }
    {   /* every rank the same slices: the plugin's mapping is not geom_from's */
        std::vector<Program> Q;
        for (int r = 0; r < RANKS; ++r) Q.push_back(mk_prog(0));
        const KVHSharePlan h = kvhshare_plan(progs(Q), 1, true, false, kPlug);
        CHECK(!h.mirror_why.empty());
        fprintf(stderr, "  refused (groups with one slice): %s\n", h.mirror_why.c_str());
    }
    {   /* a sharded block-key projection */
        std::vector<Program> Q = P;
        WeightInfo* w = find_w(Q[2], "blk.48.qsa_qk.scale");
        REQUIRE(w != nullptr);
        w->decl.shard = RAD_SHARD_ROW;
        const KVHSharePlan h = kvhshare_plan(progs(Q), 3, true, true, kPlug);
        CHECK(h.mirror_why.empty());
        CHECK(!h.bks_why.empty());
        fprintf(stderr, "  refused (a sharded block-key weight): %s\n", h.bks_why.c_str());
    }
    {   /* another architecture (model arch and plugin), the plugin's name given as the model arch (the first BKS gate's error),
         * another plugin for qwen4exp; one KV head a rank */
        std::vector<Program> Q;
        for (int r = 0; r < RANKS; ++r) Q.push_back(mk_prog(r, "qwen35"));
        const KVHSharePlan h = kvhshare_plan(progs(Q), 3, true, true, std::string("qwen35_fp8"));
        CHECK(!h.mirror_why.empty());
        CHECK(!h.bks_why.empty());
        fprintf(stderr, "  refused (another architecture): %s\n", h.mirror_why.c_str());
        std::vector<Program> Q2;
        for (int r = 0; r < RANKS; ++r) Q2.push_back(mk_prog(r, "qwen4exp_fp8"));
        CHECK(!kvhshare_plan(progs(Q2), 3, true, true, kPlug).mirror_why.empty());
        CHECK(!kvhshare_plan(progs(P), 3, true, true, std::string("qwen4exp_x3")).mirror_why.empty());
        std::vector<Program> T2 = { mk_prog(0), mk_prog(2) };
        const KVHSharePlan t = kvhshare_plan(progs(T2), 1, true, false, kPlug);
        CHECK(!t.mirror_why.empty());
        fprintf(stderr, "  refused (TP2, two heads): %s\n", t.mirror_why.c_str());
    }
    CHECK_EQ(kvhshare_mirror_owner(3, 4, 2), 2);
    CHECK_EQ(kvhshare_mirror_owner(1, 4, 2), 0);
    CHECK_EQ(kvhshare_mirror_owner(5, 8, 2), 4);
    CHECK_EQ(kvhshare_mirror_owner(1, 2, 2), 1);
    CHECK_EQ(kvhshare_mirror_owner(3, 4, 4), 3);
}

/* The stores: what each rank pins and borrows, the sums the host gate checks and the start line prints, the shared addresses,
 * and who frees. */
TEST(lever_hshare_pins_one_copy_per_identical_group_and_the_gate_counts_it) {
    const int64_t bt = 2048;
    for (int hs : { 0, 1, 2, 3 }) {
        Counting host;
        World w;
        REQUIRE_EQ(w.setup(6, 1024, bt, hs, host), RAD_OK);
        const KVGroupPlan* pa = w.kv[0].plan(G_ATTN);
        const KVGroupPlan* pb = w.kv[0].plan(G_BKEY);
        REQUIRE(pa && pb && pa->streamed() && pb->bks);
        const int64_t M = pa->n_blocks * pa->bytes_per_block, B = pb->n_blocks * pb->bytes_per_block;
        KVStreamHostUse use;
        {
            Switches sw(bt, hs);   /* cost() reads the switches as the engine's gate does */
            for (int r = 0; r < RANKS; ++r) kvstream_host_add(&use, w.kv[r]);
            for (int r = 0; r < RANKS; ++r) {
                const KVStreamCost c = w.kv[r].stream_cost();
                const int64_t own_m = (hs & 1) && w.mown[r] != r ? 0 : M, own_b = (hs & 2) && w.bown[r] != r ? 0 : B;
                CHECK_EQ(c.host_bytes, own_m + own_b);
                CHECK_EQ(c.shared_bytes, (M - own_m) + (B - own_b));
                CHECK_EQ(c.bks_bytes, B);
                CHECK_EQ(c.groups, (int64_t)1);
            }
        }
        const int64_t want = ((hs & 1) ? 2 : 4) * M + ((hs & 2) ? 1 : 4) * B;
        CHECK_EQ(use.sum.host_bytes, want);
        CHECK_EQ(use.sum.host_bytes + use.sum.shared_bytes, 4 * (M + B));
        CHECK_EQ(host.allocs, (int64_t)(((hs & 1) ? 2 : 4) + ((hs & 2) ? 1 : 4)));
        CHECK_EQ(host.bytes, want);
        /* the addresses: a pair one mirror, the pairs different; every rank the same block-key copy */
        const uint8_t* m[RANKS];
        const KVBksHost* h[RANKS];
        for (int r = 0; r < RANKS; ++r) {
            m[r] = w.kv[r].stream_view(G_ATTN) ? w.kv[r].stream_view(G_ATTN)->host : nullptr;
            h[r] = w.kv[r].bks_host(G_BKEY);
            REQUIRE(m[r] != nullptr && h[r] != nullptr);
            CHECK_EQ(w.kv[r].stream_store().mirror_owned(G_ATTN), !((hs & 1) && w.mown[r] != r));
            CHECK_EQ(h[r]->owned, !((hs & 2) && r != 0));
            CHECK_EQ(h[r]->bytes, B);
        }
        CHECK_EQ(m[1] == m[0], (hs & 1) != 0);
        CHECK_EQ(m[3] == m[2], (hs & 1) != 0);
        CHECK(m[0] != m[2]);
        CHECK_EQ(h[3]->host == h[0]->host, (hs & 2) != 0);
        CHECK_EQ(h[1]->host == h[0]->host, (hs & 2) != 0);
        /* the start lines (kvstream_report): what is pinned over the ranks and what is read from another rank's copy */
        KVStreamSetup s;
        s.group = G_ATTN; s.group_name = "attn"; s.block_size = BS; s.ctx_blocks = pa->n_blocks;
        fprintf(stderr, "  RADIANCE_FN4_KVS_HSHARE=%d: pinned %lld B over 4 ranks (mirror %lld B, block-key copy %lld B a copy), %lld B "
                        "borrowed; host allocations %lld\n", hs, (long long)use.sum.host_bytes, (long long)M, (long long)B,
                (long long)use.sum.shared_bytes, (long long)host.allocs);
        {
            Switches sw(bt, hs);
            kvstream_report(s, use, RANKS);
        }
        w.release(host);
        CHECK_EQ(host.frees, host.allocs);   /* the owners free theirs; the borrowers nothing */
        w.release(host);
        CHECK_EQ(host.frees, host.allocs);   /* twice is a no-op */
    }
    {   /* a borrower whose owner holds no mirror: refused, nothing taken */
        Counting host;
        KVManager lone;
        Config c = cfg_for(6, 1024);
        Switches sw(2048, 1);
        REQUIRE_EQ(lone.plan_groups(groups(), c), RAD_OK);   /* planned, never allocated */
        World w;
        Pools p;
        Config c1 = cfg_for(6, 1024);
        REQUIRE_EQ(w.kv[1].plan_groups(groups(), c1), RAD_OK);
        w.kv[1].cap_resident_tokens(G_ATTN, 64);
        c1.vram_kv_mib = w.kv[1].pool_mib_for_tokens(c1.max_ctx, 1024);
        REQUIRE_EQ(p.configure(c1, 0, &rad_malloc_allocator(), &rad_malloc_allocator()), RAD_OK);
        KVHostShare s;
        s.mirror = &lone.stream_store();
        s.mirror_rank = 0;
        w.kv[1].share_stream(s);
        CHECK_EQ(w.kv[1].alloc_stream(host, p.kv()), RAD_E_STATE);
        CHECK_EQ(host.allocs, host.frees);
    }
}

/* ======================================================================== the byte model */
namespace {

enum Space : uint8_t { S_MIRROR = 0, S_BHOST, S_BDEV, S_STAGE, S_RING, S_N };
enum Kind : uint8_t { K_COPY = 0, K_WRITE, K_READ, K_BAR };
struct MOp {
    Kind k;
    Space ds, ss;
    uint32_t n;
    int64_t doff, soff;
    uint64_t val;     /* K_WRITE: the bytes' seed; K_READ: the reference's checksum */
    int32_t what;     /* K_READ: 0 attention over the stage, 1 over the ring, 2 block keys */
};

void gen_bytes(uint8_t* p, uint32_t n, uint64_t seed) {
    uint64_t x = seed * 0x9e3779b97f4a7c15ull + 0x632be59bd9b4e019ull;
    for (uint32_t i = 0; i < n; ++i) {
        x ^= x >> 31; x *= 0x94d049bb133111ebull; x ^= x >> 29;
        p[i] = (uint8_t)x;
    }
}
uint64_t fnv(const uint8_t* p, uint32_t n) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

/* One world's memory: rank r's base of each space. The shared world's mirror and block-key copy come from the stores (shared per
 * the lever); the reference world's are private arrays a rank, today's layout. */
struct Mem {
    uint8_t* base[RANKS][S_N] = {};
    int64_t  size[S_N] = {};   /* each space's bytes (a rank) */
    int64_t  oob = 0;          /* accesses outside a space: a model bug, counted as differing reads */
    int64_t  copy_diff[S_N] = {};   /* copies whose source bytes differed from the reference's, by source space */
    void exec(int r, MOp& o, bool check, int64_t* bad, int64_t* reads, std::string* first, int64_t step) {
        if (o.k != K_BAR && (o.doff < 0 || o.doff + (int64_t)o.n > size[o.ds] ||
                             (o.k == K_COPY && (o.soff < 0 || o.soff + (int64_t)o.n > size[o.ss])))) {
            ++oob;
            if (bad) ++*bad;
            if (first && first->empty())
                *first = "model access outside space " + std::to_string((int)o.ds) + " at +" + std::to_string(o.doff) +
                         " (kind " + std::to_string((int)o.k) + ", src space " + std::to_string((int)o.ss) + " +" +
                         std::to_string(o.soff) + ", " + std::to_string(o.n) + " B)";
            return;
        }
        switch (o.k) {
        case K_COPY: {
            /* the source's bytes against what the rank's private reference copied there: a difference is a copy that read
             * another rank's write before the rank's own (the stage copy of the pass's own tokens -- overwritten by the rank's
             * own identity store before any read -- or a model mutation) */
            const uint64_t h = fnv(base[r][o.ss] + o.soff, o.n);
            if (!check) o.val = h;
            else if (h != o.val) ++copy_diff[o.ss];
            std::memmove(base[r][o.ds] + o.doff, base[r][o.ss] + o.soff, o.n);
            break;
        }
        case K_WRITE: gen_bytes(base[r][o.ds] + o.doff, o.n, o.val); break;
        case K_READ: {
            const uint64_t h = fnv(base[r][o.ds] + o.doff, o.n);
            if (!check) { o.val = h; break; }
            ++*reads;
            if (h != o.val) {
                ++*bad;
                if (first->empty())
                    *first = "step " + std::to_string(step) + " rank " + std::to_string(r) + " " +
                             (o.what == 0 ? "stage" : o.what == 1 ? "ring" : "block key") + " read at +" + std::to_string(o.doff);
            }
            break;
        }
        case K_BAR: break;
        }
    }
};

struct Conv {
    std::vector<int32_t> c_attn, c_bkey;
    int64_t cached = 0;
    uint64_t seq = 0;
    int64_t len = 0, target = 0, decode_left = 0;
    bool kept = false, busy = false;
    int64_t kept_whole = 0;
};

struct Run {
    int64_t reads = 0, bad = 0, steps = 0, ops = 0, staged = 0, ring = 0, rollbacks = 0, turns = 0, reactivated = 0;
    int64_t loads = 0, writebacks = 0, rejoins = 0, refused = 0, max_lead = 0, bars = 0;
    int64_t early_mirror = 0, early_bhost = 0;   /* copies that read a partner's write before the rank's own (benign, see Mem) */
    std::string first_bad;
};

/* Model mutations (beside KVBks::test_mutation / kvhshare_test_mutation): */
enum { M_NONE = 0, M_PAIR_BYTES = 1, M_RESOLVE_EARLY = 2, M_ACROSS = 3, M_LOADS_FIRST = 4, M_NO_BARRIER = 5, M_SKIP_STORE = 6,
       M_SKIP_WB = 7 };

Run drive(uint32_t seed, int64_t steps, int hs, int mut) {
    Run R;
    World w;
    const int64_t bt = 2048;
    {
        HMut hm(mut == M_ACROSS ? 1 : 0);
        if (w.setup(6, 1024, bt, hs, rad_malloc_allocator(), mut == M_ACROSS) < 0) { R.bad = -1; return R; }
    }
    KVManager& kv = w.kv[0];   /* rank 0's manager hands out every rank's ids */
    const KVGroupPlan* pa = kv.plan(G_ATTN);
    const KVGroupPlan* pb = kv.plan(G_BKEY);
    const int64_t n_ids = pa->n_blocks, bb = pa->layer_bytes_per_block(), tb = bb / BS;
    const int64_t hls = n_ids * bb;                       /* the mirror's layer stride */
    const int64_t nb_ids = pb->n_blocks, n_slots = pb->n_slots, lbb = pb->layer_bytes_per_block();
    KVBks bks;
    if (bks.configure(G_BKEY, nb_ids, n_slots, NLB, lbb, BS) != RAD_OK) { R.bad = -1; return R; }
    kv.set_bks(&bks, G_BKEY);
    /* lists() is pointer arithmetic: give it fake bases and read offsets back */
    uint8_t* const fdev = reinterpret_cast<uint8_t*>((uintptr_t)1 << 40);
    uint8_t* const fhost = reinterpret_cast<uint8_t*>((uintptr_t)3 << 40);
    KVBksRank fake;
    fake.dev = fdev; fake.dev_layer_stride = n_slots * lbb; fake.host = fhost; fake.host_layer_stride = nb_ids * lbb;

    /* the two worlds */
    Mem S, F;
    std::vector<std::vector<uint8_t>> own;   /* backing of the private / per-rank arrays */
    auto arr = [&](int64_t n, uint8_t fillv) { own.emplace_back((size_t)n, fillv); return own.back().data(); };
    for (int r = 0; r < RANKS; ++r) {
        const RadKVStream* v = w.kv[r].stream_view(G_ATTN);
        const KVBksHost* h = w.kv[r].bks_host(G_BKEY);
        const KVGroupPlan* p = w.kv[r].plan(G_BKEY);
        if (!v || !h || !p) { R.bad = -1; return R; }
        S.base[r][S_MIRROR] = v->host;
        S.base[r][S_BHOST] = h->host;
        S.base[r][S_BDEV] = static_cast<uint8_t*>(p->base);
        S.base[r][S_STAGE] = arr(hls, 0x11);   /* one layer deep, by id */
        S.base[r][S_RING] = arr(hls, 0x22);
        F.base[r][S_MIRROR] = arr(NLA * hls, 0);   /* today's mirror: zeroed at bring-up */
        F.base[r][S_BHOST] = arr(NLB * nb_ids * lbb, 0x5a);
        F.base[r][S_BDEV] = arr(NLB * n_slots * lbb, 0x77);
        F.base[r][S_STAGE] = arr(hls, 0x11);
        F.base[r][S_RING] = arr(hls, 0x22);
        std::memset(S.base[r][S_BDEV], 0x77, (size_t)(NLB * n_slots * lbb));
    }
    for (int r = 0; r < RANKS; ++r) std::memset(S.base[r][S_BHOST], 0x5a, (size_t)(NLB * nb_ids * lbb));
    for (Mem* m : { &S, &F }) {
        m->size[S_MIRROR] = NLA * hls;
        m->size[S_BHOST] = NLB * nb_ids * lbb;
        m->size[S_BDEV] = NLB * n_slots * lbb;
        m->size[S_STAGE] = m->size[S_RING] = hls;
    }

    std::mt19937 rng(seed);
    auto rnd = [&](int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); };
    std::deque<MOp> q[RANKS];
    int64_t qstep[RANKS] = {};                  /* steps each rank has finished */
    std::deque<int64_t> step_ops[RANKS];        /* ops of each queued step not yet run */
    uint64_t tag = 1;
    int64_t gen_steps = 0;

    /* emit one op to every rank: the reference world runs it now, in the rank's program order */
    auto emit = [&](int r, MOp o) {
        F.exec(r, o, false, &R.bad, &R.reads, &R.first_bad, gen_steps);
        q[r].push_back(o);
    };
    auto copy_chunks = [&](int r, Space ds, int64_t doff, Space ss, int64_t soff, int64_t n) {
        for (int64_t c = 0; c < n; c += 32) {
            const uint32_t m = (uint32_t)std::min<int64_t>(32, n - c);
            emit(r, MOp{ K_COPY, ds, ss, m, doff + c, soff + c, 0, 0 });
        }
    };
    auto head_of = [&](int r) { return (mut == M_PAIR_BYTES && r == 1) ? 5 : r / 2; };
    auto bar = [&]() {
        if (mut == M_NO_BARRIER) return;
        for (int r = 0; r < RANKS; ++r) q[r].push_back(MOp{ K_BAR, S_MIRROR, S_MIRROR, 0, 0, 0, 0, 0 });
    };

    std::vector<Conv> cv(14);
    uint64_t next_seq = 1;
    auto running = [&]() { int n = 0; for (const Conv& c : cv) if (c.seq && !c.kept) ++n; return n; };
    auto publish = [&](Conv& c) {
        const int64_t whole = c.len / BS;
        const std::vector<int32_t>& ta = kv.block_table(c.seq, G_ATTN);
        const std::vector<int32_t>& tbk = kv.block_table(c.seq, G_BKEY);
        for (int64_t j = (int64_t)c.c_bkey.size(); j < whole && j < (int64_t)tbk.size(); ++j) {
            kv.retain_block(G_ATTN, ta[(size_t)j]);
            kv.retain_block(G_BKEY, tbk[(size_t)j]);
            c.c_attn.push_back(ta[(size_t)j]);
            c.c_bkey.push_back(tbk[(size_t)j]);
        }
        c.cached = (int64_t)c.c_bkey.size() * BS;
    };
    auto evict_conv = [&](Conv& c) {
        for (int32_t b : c.c_attn) kv.release_block(G_ATTN, b);
        for (int32_t b : c.c_bkey) kv.release_block(G_BKEY, b);
        c.c_attn.clear(); c.c_bkey.clear(); c.cached = 0;
    };
    auto finish = [&](Conv& c) {
        if (!c.kept) publish(c);
        kv.free_sequence(c.seq);
        c.seq = 0; c.kept = false; c.len = 0;
    };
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
            if (kv.ensure(c.seq, n) == RAD_OK) return true;
            ++R.refused;
            if (!relieve(&c)) break;
        }
        return false;
    };

    struct Row { Conv* c; int64_t ctx, qn; };
    /* one pass's programs: lever BKS's copies, then every layer of the streamed group (stage copies or nothing, the stores, the
     * resolve or nothing, the attention's reads, the layer's all-reduce), then the block keys' writes and reads, the pass's
     * all-reduce */
    auto pass = [&](std::vector<Row>& rows) {
        size_t before[RANKS];
        for (int r = 0; r < RANKS; ++r) before[r] = q[r].size();
        for (int r = 0; r < RANKS; ++r) {
            std::vector<RadCopySeg> wb, ld;
            bks.lists(fake, &wb, &ld);
            const bool lf = mut == M_LOADS_FIRST;
            for (const std::vector<RadCopySeg>* v : { lf ? &ld : &wb, lf ? &wb : &ld }) {
                const bool is_wb = v == &wb;
                if (is_wb && mut == M_SKIP_WB && r > 0) continue;   /* a rank relying on rank 0's write-backs */
                for (const RadCopySeg& s : *v) {
                    const uint8_t* src = static_cast<const uint8_t*>(s.src);
                    uint8_t* dst = static_cast<uint8_t*>(s.dst);
                    if (is_wb) copy_chunks(r, S_BHOST, dst - fhost, S_BDEV, src - fdev, s.bytes);
                    else       copy_chunks(r, S_BDEV, dst - fdev, S_BHOST, src - fhost, s.bytes);
                }
            }
        }
        bks.clear_queue();
        bool staged = false;
        for (const Row& x : rows) staged |= x.qn > 4;
        (staged ? R.staged : R.ring)++;
        std::vector<uint64_t> row_tag(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) { row_tag[i] = tag; tag += (uint64_t)(rows[i].qn * NLA + 1); }
        for (int l = 0; l < NLA; ++l) {
            for (int r = 0; r < RANKS; ++r)
                for (size_t i = 0; i < rows.size(); ++i) {
                    const Row& x = rows[i];
                    const std::vector<int32_t>& t = kv.block_table(x.c->seq, G_ATTN);
                    const int64_t end = x.ctx + x.qn, nblk = (end + BS - 1) / BS;
                    auto resolve = [&] {
                        for (int64_t j = 0; j < nblk; ++j)
                            copy_chunks(r, S_RING, t[(size_t)j] * bb, S_MIRROR, l * hls + t[(size_t)j] * bb, bb);
                    };
                    if (staged)
                        for (int64_t j = 0; j < nblk; ++j)
                            copy_chunks(r, S_STAGE, t[(size_t)j] * bb, S_MIRROR, l * hls + t[(size_t)j] * bb, bb);
                    if (!staged && mut == M_RESOLVE_EARLY) resolve();
                    for (int64_t pos = x.ctx; pos < end; ++pos) {
                        const int32_t id = t[(size_t)(pos / BS)];
                        const int64_t off = id * bb + (pos % BS) * tb;
                        const uint64_t v = ((row_tag[i] + (uint64_t)((pos - x.ctx) * NLA + l)) << 4) ^ (uint64_t)head_of(r);
                        if (!(mut == M_SKIP_STORE && r == 1))   /* (the mutation: a pair rank relying on its partner's store) */
                            emit(r, MOp{ K_WRITE, S_MIRROR, S_MIRROR, (uint32_t)tb, l * hls + off, 0, v, 0 });   /* kv_store_streamed */
                        if (staged) emit(r, MOp{ K_WRITE, S_STAGE, S_STAGE, (uint32_t)tb, off, 0, v, 0 });  /* the identity store */
                    }
                    if (!staged && mut != M_RESOLVE_EARLY) resolve();
                    for (int64_t j = 0; j < nblk; ++j) {
                        const int64_t nv = std::min<int64_t>(BS, end - j * BS);
                        emit(r, MOp{ K_READ, staged ? S_STAGE : S_RING, S_MIRROR, (uint32_t)(nv * tb), t[(size_t)j] * bb, 0, 0,
                                     staged ? 0 : 1 });
                    }
                }
            bar();
        }
        /* the block keys: the blocks the pass completes written at their translated slot, every complete block read */
        for (int r = 0; r < RANKS; ++r)
            for (size_t i = 0; i < rows.size(); ++i) {
                const Row& x = rows[i];
                const std::vector<int32_t>& tbk = kv.block_table(x.c->seq, G_BKEY);
                const int64_t lo = x.ctx / BS, hi = (x.ctx + x.qn) / BS - 1;
                for (int64_t b = lo; b <= hi && b < (int64_t)tbk.size(); ++b) {
                    const int32_t f = bks.translate_flat((int32_t)(tbk[(size_t)b] * BS + 1));
                    if (f < 0) { ++R.bad; continue; }
                    for (int l = 0; l < NLB; ++l)
                        emit(r, MOp{ K_WRITE, S_BDEV, S_BDEV, (uint32_t)lbb, l * n_slots * lbb + (f / BS) * lbb, 0,
                                     ((row_tag[i] + (uint64_t)b) << 8) ^ (uint64_t)(l + 1) ^ 0xb0000000ull, 2 });
                }
                std::vector<int32_t> tr(tbk);
                if (!bks.translate_row(tr.data(), (int64_t)tr.size())) { ++R.bad; continue; }
                const int64_t nc = std::min<int64_t>((x.ctx + x.qn) / BS, (int64_t)tbk.size());
                for (int64_t j = 0; j < nc; ++j)
                    for (int l = 0; l < NLB; ++l)
                        emit(r, MOp{ K_READ, S_BDEV, S_BDEV, (uint32_t)lbb, l * n_slots * lbb + tr[(size_t)j] * lbb, 0, 0, 2 });
            }
        bar();
        for (int r = 0; r < RANKS; ++r) {
            const int64_t n = (int64_t)(q[r].size() - before[r]);
            if (n > 0) step_ops[r].push_back(n); else ++qstep[r];
        }
        ++gen_steps;
    };

    /* the host: actions until one pass is built (kvbks_test's driver) */
    int64_t actions = 0;
    auto host_one = [&]() -> bool {
        for (int guard = 0; guard < 400; ++guard) {
            ++actions;
            const int64_t a = rnd(0, 99);
            if (a < 10 && running() < 3) {
                Conv& c = cv[(size_t)rnd(0, (int64_t)cv.size() - 1)];
                if (c.seq) continue;
                c.seq = next_seq++;
                if (kv.add_sequence(c.seq) != RAD_OK) { c.seq = 0; continue; }
                c.len = 0;
                if (c.cached > 0) {
                    const int64_t ld0 = bks.stats().loads;
                    int st = kv.adopt(c.seq, G_ATTN, c.c_attn, c.cached);
                    if (st == RAD_OK) st = kv.adopt(c.seq, G_BKEY, c.c_bkey, c.cached);
                    if (st == RAD_OK) { c.len = c.cached; ++R.turns; if (bks.stats().loads > ld0) ++R.reactivated; }
                    else { ++R.refused; kv.free_sequence(c.seq); c.seq = 0; continue; }
                }
                c.target = std::min<int64_t>(c.len + rnd(8, 700), 1000);
                if (c.target <= c.len) c.target = c.len + 1;
                c.decode_left = rnd(1, 60);
                continue;
            }
            if (a < 14) { Conv& c = cv[(size_t)rnd(0, (int64_t)cv.size() - 1)]; if (!c.c_bkey.empty()) evict_conv(c); continue; }
            if (a < 17) {
                Conv& c = cv[(size_t)rnd(0, (int64_t)cv.size() - 1)];
                if (!c.seq) continue;
                if (!c.kept && c.len >= c.target && c.len % BS != 0) {
                    publish(c);
                    const int64_t kw = kv.preempt_keep(c.seq, c.len);
                    if (kw >= 0) { c.kept = true; c.kept_whole = kw; }
                } else if (c.kept) {
                    if ((int64_t)c.c_bkey.size() * BS < c.kept_whole) { kv.free_sequence(c.seq); c.seq = 0; c.kept = false; c.len = 0; continue; }
                    const std::vector<int32_t> wa(c.c_attn.begin(), c.c_attn.begin() + c.kept_whole / BS);
                    const std::vector<int32_t> wbk(c.c_bkey.begin(), c.c_bkey.begin() + c.kept_whole / BS);
                    if (bks.room() < (int64_t)wbk.size()) continue;
                    if (kv.rejoin(c.seq, G_ATTN, wa) == RAD_OK && kv.rejoin(c.seq, G_BKEY, wbk) == RAD_OK) { c.kept = false; ++R.rejoins; }
                    else { ++R.refused; kv.free_sequence(c.seq); c.seq = 0; c.kept = false; c.len = 0; }
                }
                continue;
            }
            std::vector<Row> rows;
            for (Conv& c : cv) {
                if (!c.seq || c.kept) continue;
                if (c.len < c.target) {
                    const int64_t qn = std::min<int64_t>(c.target - c.len, rnd(1, 300));
                    if (!ensure(c, c.len + qn)) { if (c.seq) finish(c); continue; }
                    if (!c.seq) continue;
                    rows.push_back(Row{ &c, c.len, qn });
                    c.busy = true;
                } else if (c.decode_left > 0) {
                    const int64_t k = rnd(0, 3);
                    if (c.len + 1 + k > 1020) { finish(c); continue; }
                    if (!ensure(c, c.len + 1 + k)) { if (c.seq) finish(c); continue; }
                    if (!c.seq) continue;
                    rows.push_back(Row{ &c, c.len, 1 + k });
                    c.busy = true;
                } else {
                    finish(c);
                }
            }
            if (rows.empty()) continue;
            pass(rows);
            for (Row& x : rows) {
                Conv& c = *x.c;
                c.busy = false;
                if (!c.seq) continue;
                if (c.len < c.target) { c.len += x.qn; continue; }
                const int64_t acc = x.qn > 1 ? rnd(1, x.qn) : 1;
                c.len += acc;
                if (acc < x.qn) { (void)kv.rollback(c.seq, c.len); ++R.rollbacks; }
                --c.decode_left;
            }
            return true;
        }
        return false;
    };

    /* the cards: each rank runs its queue at its own pace; a barrier holds a rank until every rank has reached it */
    int64_t arrived[RANKS] = {}, passed[RANKS] = {};
    double speed[RANKS] = { 1, 1, 1, 1 };
    int64_t picks = 0;
    for (;;) {
        /* the host keeps up to three builds ahead of the slowest rank */
        int64_t slow = INT64_MAX;
        for (int r = 0; r < RANKS; ++r) slow = std::min(slow, qstep[r]);
        while (gen_steps < steps && gen_steps - slow < 3) if (!host_one()) break;
        bool any = false;
        for (int r = 0; r < RANKS; ++r) any |= !q[r].empty();
        if (!any) break;
        if (picks++ % 64 == 0)
            for (int r = 0; r < RANKS; ++r) speed[r] = (double)rnd(1, 100) * (rnd(0, 7) == 0 ? 20.0 : 1.0);
        /* a runnable rank, by speed */
        double tot = 0;
        bool run_ok[RANKS];
        int64_t minarr = INT64_MAX;
        for (int r = 0; r < RANKS; ++r) minarr = std::min(minarr, arrived[r]);
        for (int r = 0; r < RANKS; ++r) {
            run_ok[r] = !q[r].empty() && !(q[r].front().k == K_BAR && arrived[r] > passed[r] && minarr < arrived[r]);
            if (run_ok[r]) tot += speed[r];
        }
        if (tot <= 0) { R.bad = -2; R.first_bad = "deadlock"; break; }   /* identical barrier sequences: cannot happen */
        double pick = std::uniform_real_distribution<double>(0, tot)(rng);
        int r = 0;
        for (; r < RANKS; ++r) { if (!run_ok[r]) continue; if (pick < speed[r]) break; pick -= speed[r]; }
        if (r == RANKS) for (r = 0; r < RANKS && !run_ok[r]; ++r) {}
        const int64_t burst = rnd(1, 24);
        for (int64_t k = 0; k < burst && !q[r].empty(); ++k) {
            MOp& o = q[r].front();
            if (o.k == K_BAR) {
                if (arrived[r] == passed[r]) { ++arrived[r]; ++R.bars; }
                int64_t mn = INT64_MAX;
                for (int x = 0; x < RANKS; ++x) mn = std::min(mn, arrived[x]);
                if (mn < arrived[r]) break;   /* wait */
                ++passed[r];
            } else {
                S.exec(r, o, true, &R.bad, &R.reads, &R.first_bad, qstep[r]);
                ++R.ops;
            }
            q[r].pop_front();
            if (!step_ops[r].empty() && --step_ops[r].front() == 0) {   /* the step's last op ran */
                step_ops[r].pop_front();
                ++qstep[r];
            }
        }
        int64_t lo = INT64_MAX, hi = 0;
        for (int x = 0; x < RANKS; ++x) { lo = std::min(lo, qstep[x]); hi = std::max(hi, qstep[x]); }
        R.max_lead = std::max(R.max_lead, hi - lo);
    }
    R.steps = gen_steps;
    R.early_mirror = S.copy_diff[S_MIRROR];
    R.early_bhost = S.copy_diff[S_BHOST];
    R.loads = bks.stats().loads;
    R.writebacks = bks.stats().writebacks;
    w.release(rad_malloc_allocator());
    return R;
}

void report(const char* what, const Run& r) {
    fprintf(stderr, "  %s: %lld passes (%lld staged, %lld ring), %lld rollbacks, %lld turns (%lld reactivated), %lld rejoins, "
                    "%lld refusals; BKS %lld loads, %lld write-backs; %lld card ops, %lld barriers, a rank up to %lld passes "
                    "ahead of another; %lld copy chunks read a partner's bytes first (stage / ring %lld, BKS loads %lld); %lld reads, "
                    "%lld differ%s%s\n",
            what, (long long)r.steps, (long long)r.staged, (long long)r.ring, (long long)r.rollbacks, (long long)r.turns,
            (long long)r.reactivated, (long long)r.rejoins, (long long)r.refused, (long long)r.loads, (long long)r.writebacks,
            (long long)r.ops, (long long)r.bars, (long long)r.max_lead, (long long)(r.early_mirror + r.early_bhost),
            (long long)r.early_mirror, (long long)r.early_bhost, (long long)r.reads, (long long)r.bad,
            r.first_bad.empty() ? "" : " -- first: ", r.first_bad.c_str());
}

}  /* namespace */

TEST(lever_hshare_reads_today_s_bytes_under_interleaved_ranks_and_catches_every_mutation) {
    const int64_t steps = 900;
    int64_t reads = 0, bad = 0, ops = 0, loads = 0, wbs = 0, rb = 0, react = 0, lead = 0, early = 0;
    for (uint32_t seed = 1; seed <= 6; ++seed) {
        const Run r = drive(seed, steps, 3, M_NONE);
        if (seed <= 2 || r.bad) report(("HSHARE=3 seed " + std::to_string(seed)).c_str(), r);
        CHECK_EQ(r.bad, (int64_t)0);
        reads += r.reads; bad += r.bad; ops += r.ops; loads += r.loads; wbs += r.writebacks; rb += r.rollbacks;
        react += r.reactivated; lead = std::max(lead, r.max_lead); early += r.early_mirror + r.early_bhost;
    }
    fprintf(stderr, "  HSHARE=3, 6 seeds: %lld card ops, %lld reads, %lld differ; %lld BKS loads, %lld write-backs, %lld "
                    "reactivated turns, %lld rollbacks; ranks up to %lld passes apart; %lld copy chunks read a partner's bytes "
                    "before the rank's own write (all overwritten by its own store before a read)\n", (long long)ops, (long long)reads,
            (long long)bad, (long long)loads, (long long)wbs, (long long)react, (long long)rb, (long long)lead, (long long)early);
    CHECK(early > 0);   /* the race the argument's (2) calls harmless is exercised */
    CHECK(reads > 1000000);
    CHECK(loads > 1000);
    CHECK(wbs > 1000);
    CHECK(react > 10);
    CHECK(rb > 50);
    for (int hs : { 1, 2, 0 }) {
        const Run r = drive(7, steps, hs, M_NONE);
        report(("HSHARE=" + std::to_string(hs) + " seed 7").c_str(), r);
        CHECK_EQ(r.bad, (int64_t)0);
        CHECK(r.reads > 100000);
    }
    /* every mutation must make reads differ (the lever on) */
    struct MutDef { int m; int bks; const char* name; };
    const MutDef ms[] = { { M_PAIR_BYTES, 0, "a pair rank writes other bytes" },
                          { M_RESOLVE_EARLY, 0, "a ring resolve before its own store (a read before its own write)" },
                          { M_SKIP_STORE, 0, "rank 1 skips its mirror stores (reads rows only its partner wrote)" },
                          { M_SKIP_WB, 0, "ranks 1-3 skip their BKS write-backs (load rows only rank 0 wrote back)" },
                          { M_ACROSS, 0, "one mirror across the KV heads (a share across non-identical spans)" },
                          { M_NO_BARRIER, 0, "no collective between passes (old and new bytes of a reused row overlap)" } };
    {   /* BKS loads before the write-backs (kvbks_test's mutation 4): every rank corrupts the shared row exactly as each rank's
         * private reference does (the slot's next occupant written back over the evicted id's row), so against the per-rank
         * reference it shows only where a rank loads a block it writes back in the same build -- which BKS's adopt avoids
         * (on-card blocks are pinned first); kvbks_test catches the mutation against the by-id truth. Informational. */
        int64_t mb = 0;
        for (uint32_t seed = 1; seed <= 2; ++seed) { const Run r = drive(seed, steps, 3, M_LOADS_FIRST); mb += r.bad > 0 ? r.bad : 0; }
        fprintf(stderr, "  (informational) BKS loads before write-backs under the lever, 2 seeds: %lld reads differ from the per-rank "
                        "reference\n", (long long)mb);
    }
    for (const MutDef& md : ms) {
        int64_t mb = 0;
        Run first;
        for (uint32_t seed = 1; seed <= 6 && mb == 0; ++seed) {
            const Run r = drive(seed, steps, 3, md.m);
            mb += r.bad > 0 ? r.bad : 0;
            if (r.bad) first = r;
        }
        fprintf(stderr, "  mutation %d (%s): %lld bad%s%s\n", md.m, md.name, (long long)mb,
                first.first_bad.empty() ? "" : " -- first: ", first.first_bad.c_str());
        CHECK(mb > 0);
    }
}

RAD_TEST_MAIN()
