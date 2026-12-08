/* nvmetier.cpp -- the process's NVMe KV tiers (see nvmetier.h; the tier itself is
 * core/mem/kvnvmetier.cpp, the store core/mem/kvnvme.cpp).
 *
 * One entry per streamed group and rank, keyed by WHAT its view names (kvstream_view_key: the mirror,
 * the maps, the geometry -- ctx.cpp's program cache keys the same way), never by the view's address:
 * the engine hands the resolve a per-step view (kvstream_step_view, the group's maps rebased for the
 * rank), so the address changes every step while the group does not. Keyed by the address, the tier
 * opened a new group -- a fresh row plane and a fresh store handle -- every step (the 07.12 card
 * gate: ~7 opens a request and the kit's RAM stop at the extra planes). Opened on the first call
 * that names it -- the resolve's issue under the switch, or the engine's fetch driver -- and closed
 * with the process. A failed open is logged once and remembered, so a
 * start either runs with the tier or fails the step by name; it never silently half-runs.
 */
#include "kvstream/nvmetier.h"

#include "kvstream/bind.h"
#include "kvstream/plan.h"
#include "kvstream/tierfit.h"
#include "mem/kv.h"
#include "mem/kvnvmetier.h"
#include "mem/pools.h"
#include "rad_internal.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

namespace rad {

namespace {

struct Entry {
    KVNvmeTier tier;
    uint8_t*   plane = nullptr;
    int64_t    plane_bytes = 0;
    bool       plane_dev = false;   /* the plane came from the device allocator (else rad_malloc's) */
    bool       failed = false;      /* the open was refused: every call answers empty */
    std::string why;
    ~Entry() {
        if (plane) {
            if (plane_dev) rad_device_allocator().free(plane, RAD_MEM_HOST_PINNED);
            else           rad_malloc_allocator().free(plane, RAD_MEM_HOST_PINNED);
        }
        plane = nullptr;
    }
};

std::mutex                                 g_mu;
std::map<uint64_t, std::unique_ptr<Entry>> g_e;   /* by kvstream_view_key, not a per-step view's address */
/* The rank each step view belongs to (nvmetier_view_rank): the store's file is per rank under
 * NOMIRROR. Absent = rank 0. */
std::map<uint64_t, int>                    g_rank;

/* ============================================================ S3's doorbell service
 *
 * The resolve kernel rings a group's doorbell when a FINAL block has no row (core/mem/kvnvmetier.h,
 * "the doorbell"); this thread is what answers. It polls every bell-armed tier -- one per streamed
 * group and rank -- and each pass is the tier's bell_service(): the extent's CRC-checked read into a
 * free row, the map's publication, the answer the kernel polls for. Nothing here waits on the card
 * and the card waits only for this thread's next pass (the kernel's spin is bounded and its timeout
 * is the strict latch, so a service that never came fails the step by name instead of hanging it).
 *
 * The tier's lifetime: a pass holds bell_refs on each tier it is inside, and the tier's close()
 * calls the detach hook BEFORE it tears anything down -- the hook removes the tier from the list and
 * waits for that count to reach zero. The thread itself lives until the process's static destructors
 * (where it is joined), so a process that opens its last tier keeps the loop idle-ish rather than
 * tearing it down under a reopen. */
struct BellRegistry {
    std::mutex               mu;
    std::vector<KVNvmeTier*> tiers;
    std::thread              th;
    std::atomic<bool>        stop{false};
    bool                     started = false;
};

BellRegistry& bell_registry() {
    /* LEAKED on purpose: the tiers live in another static map (g_e) whose destructors run at process
     * exit and call close() -- which calls the detach hook. A registry that died first would be used
     * after its destruction; one that outlives the process is never used again (the thread is killed
     * with the process, and the tiers are detached as they close). */
    static BellRegistry* const r = new BellRegistry;
    return *r;
}

void bell_loop() {
    BellRegistry& r = bell_registry();
    std::vector<KVNvmeTier*> snap;
    while (!r.stop.load(std::memory_order_relaxed)) {
        int64_t served = 0;
        {
            std::lock_guard<std::mutex> lk(r.mu);
            snap = r.tiers;
            for (KVNvmeTier* t : snap) t->bell_refs.fetch_add(1, std::memory_order_acq_rel);
        }
        for (KVNvmeTier* t : snap) served += t->bell_service();
        {
            std::lock_guard<std::mutex> lk(r.mu);
            for (KVNvmeTier* t : snap) t->bell_refs.fetch_sub(1, std::memory_order_acq_rel);
        }
        /* A pass that answered something is followed up at once (a launch's misses arrive together);
         * an idle pass backs off. The kernel's bound is 2 s, so the cadence only decides latency. */
        std::this_thread::sleep_for(std::chrono::microseconds(served > 0 ? 20 : 200));
    }
}

void bell_detach(KVNvmeTier* t) {
    if (!t) return;
    BellRegistry& r = bell_registry();
    {
        std::lock_guard<std::mutex> lk(r.mu);
        auto it = std::find(r.tiers.begin(), r.tiers.end(), t);
        if (it != r.tiers.end()) r.tiers.erase(it);
    }
    while (t->bell_refs.load(std::memory_order_acquire) > 0)
        std::this_thread::sleep_for(std::chrono::microseconds(50));
}

/* Register a bell-armed tier and start the loop on the first one. Called under g_mu. */
void bell_attach(KVNvmeTier* t) {
    BellRegistry& r = bell_registry();
    kvnvme_bell_hooks().detach = &bell_detach;   /* before the tier can close */
    std::lock_guard<std::mutex> lk(r.mu);
    if (std::find(r.tiers.begin(), r.tiers.end(), t) == r.tiers.end()) r.tiers.push_back(t);
    if (!r.started) {
        r.started = true;
        r.th = std::thread(bell_loop);
    }
}

/* The KV manager's free hook (nvmetier.h NVMeTierHooks): every open tier forgets the id. Under g_mu,
 * as every other entry lookup; the tier takes its own lock inside. */
void freed_cb(void* /*self*/, int32_t block) {
    std::lock_guard<std::mutex> lk(g_mu);
    for (auto& kv : g_e)
        if (!kv.second->failed) (void)kv.second->tier.forget_block(block);
}

int64_t envi(const char* k, int64_t d) {
    const char* e = std::getenv(k);
    if (!e || !*e) return d;
    const long long v = std::atoll(e);
    return v > 0 ? (int64_t)v : d;
}

bool env_on(const char* k) {
    const char* e = std::getenv(k);
    return e && *e && std::atoi(e) > 0;
}

/* The group's geometry out of its own view, or 0 when the view cannot describe one. */
struct Geom {
    int64_t blocks = 0, block_bytes = 0, n_layers = 0;
};
Geom geom_of(const RadKVStream* st) {
    Geom g;
    if (!st || !st->host || st->block_bytes <= 0 || st->host_layer_stride <= 0 || st->host_bytes <= 0)
        return g;
    g.block_bytes = st->block_bytes;
    g.blocks      = st->host_layer_stride / st->block_bytes;
    g.n_layers    = st->host_bytes / st->host_layer_stride;
    if (g.blocks <= 0 || g.n_layers <= 0) return Geom{};
    return g;
}

std::string tier_path() {
    const char* e = std::getenv("RADIANCE_KV_NVME_PATH");
    return std::string(e && *e ? e : "/data/kvnvme/kvnvme.ring");
}

/* The rank's own store file: the base path for rank 0 (every existing start's file, byte for byte),
 * `<path>.r<rank>` above it. A restart's generation still truncates: the suffix is part of the name,
 * not of the store's contract. */
std::string tier_path_rank(int rank) {
    const std::string base = tier_path();
    return rank > 0 ? base + fmt(".r%d", rank) : base;
}

/* The group's open tier, or null (off, or refused). Caller holds g_mu. */
Entry* entry_locked(const RadKVStream* st, const Geom& g) {
    /* The key is the group's memory, not this step's view: see the file header. */
    const uint64_t key = kvstream_view_key(st);
    auto it = g_e.find(key);
    if (it != g_e.end()) return it->second->failed ? nullptr : it->second.get();
    std::unique_ptr<Entry> e(new Entry);
    KVNvmeTier::Cfg c;
    /* Under NOMIRROR each rank's tier has its own store file and writes its own extents (the engine's
     * completion calls every rank's tier); the rank is the one the engine stated with the view. With
     * the mirror the store is one cache beside rank 0 (its old role) and the path is the base one. */
    const bool nm = KVNvmeTier::nomirror_on();
    int rank = 0;
    if (nm) {
        auto rit = g_rank.find(key);
        if (rit != g_rank.end()) rank = rit->second;
    }
    c.path       = tier_path_rank(rank);
    c.cap_bytes  = envi("RADIANCE_KV_NVME_GIB", 8) << 30;
    c.blocks     = g.blocks;
    c.block_bytes = g.block_bytes;
    c.n_layers   = g.n_layers;
    int64_t rows = envi("RADIANCE_KV_NVME_ROWS", st->slots > 0 ? st->slots + 128 : 0);
    if (rows > g.blocks) rows = g.blocks;              /* a plane never exceeds the id space */
    c.rows       = rows;
    c.generation = 1;
    c.allow_buffered = env_on("RADIANCE_KV_NVME_BUFFERED");
    c.nomirror   = nm;
    /* S3: under NOMIRROR the plane is a cache (a resolve's miss rings the doorbell); with the mirror
     * it stays S2's plane of rows and nothing below runs. Every rank arms it: each rank writes and
     * reads its OWN extents (the completion calls every rank's tier), so every rank's misses are
     * servable from its own store. */
    c.row_cache  = c.nomirror;
    /* the engine's NOMIRROR binds the carve-skip placeholder as `host`, never a payload source */
    c.mirror_placeholder = c.nomirror;
    c.write_at_completion = KVNvmeTier::write_at_completion_on();
    c.verify      = KVNvmeTier::verify_on();
    int rc = e->tier.open(c);
    if (rc == RAD_OK) {
        /* A block's incarnation ends in the KV manager; its frees reach the tier from there. */
        nvmetier_hooks().freed = &freed_cb;
        e->plane_bytes = e->tier.plane_bytes();
        e->plane = (uint8_t*)rad_device_allocator().alloc(e->plane_bytes, RAD_MEM_HOST_PINNED);
        e->plane_dev = e->plane != nullptr;
        if (!e->plane) e->plane = (uint8_t*)rad_malloc_allocator().alloc(e->plane_bytes, RAD_MEM_HOST_PINNED);
        if (!e->plane) {
            rc = RAD_E_NOMEM;
        } else {
            rc = e->tier.bind_plane(e->plane, e->plane_bytes);
        }
    }
    if (rc == RAD_OK) {
        e->tier.bind_mirror(st->host, st->host_layer_stride);
        /* The policy and the prefetch (S3): armed by the switch family, read once at the group's
         * open, so a live program's policy cannot change under it. */
        const KVNvmeTier::HotCfg hc = KVNvmeTier::HotCfg::from_env();
        (void)e->tier.hot_cfg(hc);
        /* S3: a NOMIRROR tier's rows are a cache and a resolve miss rings; give it the service. */
        if (e->tier.bell_armed()) bell_attach(&e->tier);
        RAD_INFO("nvme kv tier: group at %p: %lld blocks, %lld layers x %lld B a block, %lld rows "
                 "(%lld MiB), %lld extents of %lld B at %s%s%s%s%s%s",
                 (const void*)st, (long long)g.blocks, (long long)g.n_layers, (long long)g.block_bytes,
                 (long long)e->tier.rows(), (long long)(e->plane_bytes >> 20),
                 (long long)e->tier.store().extents(), (long long)e->tier.store().pitch(),
                 c.path.c_str(), e->tier.store().direct() ? "" : " (buffered)",
                 e->tier.hot_on() ? "; hot policy: selection pinned, rest LRU" : "",
                 e->tier.hot_on() && hc.prefetch ? ", prefetch on" : "",
                 e->tier.nomirror() ? "; NOMIRROR: the store is the authority (a block in neither a row nor an extent fails the step)" : "",
                 e->tier.write_at_completion() ? "; write at completion: a step's completed blocks are in the store before it commits" : "");
    } else {
        e->failed = true;
        e->why = fmt("the NVMe KV tier could not open %s (%lld GiB, %lld blocks): %s",
                     c.path.c_str(), (long long)(c.cap_bytes >> 30), (long long)g.blocks,
                     rad_strerror(rc));
        RAD_ERR("%s", e->why.c_str());
    }
    Entry* out = e->failed ? nullptr : e.get();
    g_e[key] = std::move(e);
    return out;
}

}  /* namespace */

bool nvmetier_on() { return KVNvmeTier::switch_on(); }

bool nvmetier_nomirror() { return KVNvmeTier::switch_on() && KVNvmeTier::nomirror_on(); }

bool nvmetier_write_at_completion() {
    return KVNvmeTier::switch_on() && KVNvmeTier::write_at_completion_on();
}

int64_t nvmetier_admit_tokens(int64_t block_bytes, int64_t block_tokens) {
    /* The store's tokens at this group's extent (core/mem/kvnvme.h row_pitch: one block, every
     * layer, rounded to 4 KiB), against the kit's host fit. The ring's size is the one the group's
     * tier will open with (entry_locked reads the same variable). */
    const int64_t pitch = KVNvmeStore::row_pitch(block_bytes);
    const int64_t store_bytes = envi("RADIANCE_KV_NVME_GIB", 8) << 30;
    return kv_tier_admission_tokens(kvstream_ctx_budget_host_tokens(), store_bytes, pitch, block_tokens);
}

void nvmetier_view_rank(const RadKVStream* st, int rank) {
    if (!st || rank < 0) return;
    std::lock_guard<std::mutex> lk(g_mu);
    const uint64_t key = kvstream_view_key(st);
    if (rank == 0) g_rank.erase(key);   /* the default: no entry, the base path */
    else           g_rank[key] = rank;
}

bool nvmetier_ready(const RadKVStream* st) {
    if (!nvmetier_on()) return false;
    const Geom g = geom_of(st);
    if (g.blocks <= 0) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    return entry_locked(st, g) != nullptr;
}

NVMeTierView nvmetier_view(const RadKVStream* st, int64_t layer) {
    NVMeTierView v;
    if (!nvmetier_on()) return v;
    const Geom g = geom_of(st);
    if (g.blocks <= 0 || layer < 0 || layer >= g.n_layers) return v;
    std::lock_guard<std::mutex> lk(g_mu);
    Entry* e = entry_locked(st, g);
    if (!e) return v;
    v.rows        = e->tier.row_map();
    v.n_rows      = e->tier.rows();
    v.plane       = e->tier.plane_layer(layer);
    v.block_bytes = e->tier.block_bytes();
    return v;
}

/* The id a failed fetch left without a row, named for the caller: a FINAL block first (the one the
 * stage fill and the strict resolve refuse; a non-final id is a pass's own tail or a gap block the
 * fill skips by design, so it is named only when the failure was a full plane), then any. */
static int32_t first_unserved(const Entry* e, const int32_t* ids, int64_t n) {
    if (!e) return -1;
    int32_t any = -1;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = ids[i];
        if (b < 0 || b >= (int32_t)e->tier.blocks()) continue;
        if (e->tier.row_of(b) >= 0) continue;
        if (any < 0) any = b;
        if (e->tier.is_final(b)) return b;
    }
    return any;
}

int nvmetier_fetch(const RadKVStream* st, const int32_t* ids, int64_t n, int64_t* fetched,
                   int64_t* missing, const NVMeTierFeed* feed, std::vector<int32_t>* filled) {
    if (fetched) *fetched = 0;
    if (missing) *missing = 0;
    if (!nvmetier_on()) return RAD_OK;
    const Geom g = geom_of(st);
    if (g.blocks <= 0) return RAD_OK;
    std::lock_guard<std::mutex> lk(g_mu);
    Entry* e = entry_locked(st, g);
    if (!e) return RAD_E_STATE;
    int64_t f = 0;
    int rc;
    if (e->tier.hot_on()) {
        /* S3: the ring's ids are the step's selection and its prediction. S4 adds the caller's feed
         * -- each sequence's sink and last complete blocks from the scheduler's block tables -- which
         * the tier pins with the selection. */
        KVNvmeTier::HotSet s;
        s.sel  = ids; s.n_sel  = n;
        s.next = ids; s.n_next = n;
        if (feed) {
            s.sink  = feed->sink.empty()  ? nullptr : feed->sink.data();
            s.n_sink = (int64_t)feed->sink.size();
            s.local = feed->local.empty() ? nullptr : feed->local.data();
            s.n_local = (int64_t)feed->local.size();
            s.sink_per_seq  = true;   /* the feed already holds every sequence's sink */
            s.local_per_seq = true;   /* ...and the last cfg.local complete blocks of every sequence */
        }
        rc = e->tier.hot_step(s, &f, missing);
    } else {
        int64_t m = 0;
        rc = e->tier.ensure_ids(ids, n, &f, &m, filled);
        if (missing) *missing = m;
    }
    /* S3: the fetch just took rows from the plane's reserve; lower the least recently used ones back
     * into it, one step ahead of the launches that may still name them (THE GUARD). A no-op for a
     * tier without the row cache. */
    (void)e->tier.maintain_reserve();
    if (fetched) *fetched = f;
    if (rc != RAD_OK) {
        /* With the mirror this is a CACHE event (the plane had no row: the kernel reads the mirror),
         * not a step failure; under NOMIRROR it is the fatal one. Counted always (fills failed /
         * rows full in the report), printed once a minute -- 21,292 of these in the 07.12 AgentX
         * drowned the log -- or every time under RADIANCE_KV_NVME_VERBOSE=1. */
        static const bool verbose = [] {
            const char* e = std::getenv("RADIANCE_KV_NVME_VERBOSE");
            return e && *e && std::atoi(e) > 0;
        }();
        static auto last = std::chrono::steady_clock::time_point{};
        const auto now = std::chrono::steady_clock::now();
        if (verbose || now - last >= std::chrono::seconds(60)) {
            last = now;
            RAD_ERR("nvme kv tier: a block could not be served (%s): rows %lld from store %lld, "
                    "from mirror %lld, bad %lld, absent %lld, io_fail %lld -- the step must not run on it",
                    rad_strerror(rc), (long long)e->tier.row_hits.load(),
                    (long long)e->tier.from_store.load(), (long long)e->tier.from_mirror.load(),
                    (long long)e->tier.bad_blocks.load(), (long long)e->tier.absent.load(),
                    (long long)e->tier.io_fail.load());
        }
    }
    return rc;
}

int nvmetier_fetch_ids(const RadKVStream* st, const int32_t* ids, int64_t n) {
    if (!nvmetier_on() || !ids || n <= 0) return RAD_OK;
    const Geom g = geom_of(st);
    if (g.blocks <= 0) return RAD_OK;
    std::lock_guard<std::mutex> lk(g_mu);
    Entry* e = entry_locked(st, g);
    if (!e) return RAD_E_STATE;
    int64_t f = 0, m = 0;
    const int rc = e->tier.ensure_ids(ids, n, &f, &m);
    (void)e->tier.maintain_reserve();
    return rc;
}

/* The group fetch's naming of a failure. Caller holds g_mu. */
static int32_t first_unserved_locked(const RadKVStream* st, const int32_t* ids, int64_t n) {
    const Geom g = geom_of(st);
    if (g.blocks <= 0) return -1;
    return first_unserved(entry_locked(st, g), ids, n);
}

int nvmetier_fetch_group(const RadKVStream* const* sv, int n_ranks, const int32_t* ids, int64_t n,
                         int64_t* fetched, int64_t* missing, int* bad_rank, int32_t* bad_block) {
    if (fetched) *fetched = 0;
    if (missing) *missing = 0;
    if (bad_rank) *bad_rank = -1;
    if (bad_block) *bad_block = -1;
    if (!sv || n_ranks <= 0 || !ids || n <= 0) return RAD_OK;
    int rc = RAD_OK, failed_rank = -1;
    int32_t failed_block = -1;
    int64_t f = 0, m = 0;
    for (int r = 0; r < n_ranks; ++r) {
        if (!sv[r]) continue;   /* a rank with no view of the group: nothing it could hold */
        int64_t fr = 0, mr = 0;
        const int rrc = nvmetier_fetch(sv[r], ids, n, &fr, &mr);
        f += fr;
        m += mr;
        if (rrc != RAD_OK && failed_rank < 0) {
            /* The rank and the block that stopped the group, named once. A later rank's failure
             * does not change the verdict: the lowest failing rank is the answer every rank gets. */
            failed_rank = r;
            std::lock_guard<std::mutex> lk(g_mu);
            failed_block = first_unserved_locked(sv[r], ids, n);
            rc = rrc;
        }
    }
    if (fetched) *fetched = f;
    if (missing) *missing = m;
    if (bad_rank) *bad_rank = failed_rank;
    if (bad_block) *bad_block = failed_block;
    return rc;
}

bool nvmetier_stage_return_on() {
    /* Read once: a start-time knob. On by default in the rows mode (S3's own mode); =0 turns the
     * staged pass's row return off and every line of the fill runs as before. */
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_KV_NVME_STAGE_RETURN");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return on && nvmetier_rows_mode();
}

void nvmetier_stage_pass(const RadKVStream* st, int on) {
    if (!nvmetier_stage_return_on() || !st) return;
    const Geom g = geom_of(st);
    if (g.blocks <= 0) return;
    std::lock_guard<std::mutex> lk(g_mu);
    Entry* e = entry_locked(st, g);
    if (!e) return;
    if (on) {
        const int64_t n = e->tier.stage_open();
        if (n > 0)
            RAD_INFO("nvme kv tier S3-P: a staged pass's fill begins: %lld row(s) the policy had parked "
                     "are re-adopted (their bytes unmoved); the reserve waits for the commit",
                     (long long)n);
    } else {
        e->tier.stage_close();
    }
}

int64_t nvmetier_stage_return(const RadKVStream* st, const int32_t* blocks, int64_t n) {
    if (!nvmetier_stage_return_on() || !st || !blocks || n <= 0) return 0;
    const Geom g = geom_of(st);
    if (g.blocks <= 0) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    Entry* e = entry_locked(st, g);
    return e ? e->tier.stage_return(blocks, n) : 0;
}

int64_t nvmetier_free_above_floor(const RadKVStream* st) {
    if (!nvmetier_on() || !st) return INT64_MAX;   /* no tier: nothing to leave */
    const Geom g = geom_of(st);
    if (g.blocks <= 0) return INT64_MAX;
    std::lock_guard<std::mutex> lk(g_mu);
    Entry* e = entry_locked(st, g);
    return e ? e->tier.free_above_floor() : INT64_MAX;
}

int64_t nvmetier_stage_return_any(const RadKVStream* st, int64_t n) {
    if (!nvmetier_stage_return_on() || !st || n <= 0) return 0;
    const Geom g = geom_of(st);
    if (g.blocks <= 0) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    Entry* e = entry_locked(st, g);
    return e ? e->tier.stage_return_any(n) : 0;
}

int nvmetier_complete(const RadKVStream* st, const int32_t* blocks, int64_t n, int64_t* queued,
                      int64_t* failed) {
    if (queued) *queued = 0;
    if (failed) *failed = 0;
    if (!nvmetier_on()) return RAD_OK;   /* off: today, byte for byte */
    const Geom g = geom_of(st);
    if (g.blocks <= 0) return RAD_OK;
    std::lock_guard<std::mutex> lk(g_mu);
    Entry* e = entry_locked(st, g);
    if (!e) return RAD_E_STATE;
    /* Every mode: mark the step's completed blocks final (a row may hold them) and re-hand the rows
     * parked since the previous call. The store write is the tier's own switch. */
    const int rc = e->tier.complete_blocks(blocks, n, queued, failed);
    if (rc != RAD_OK) {
        RAD_ERR("nvme kv tier: the blocks a step completed could not be published to the store (%s): "
                "completed %lld, failed %lld, from store %lld, absent %lld -- the step must not run on "
                "a block the store does not hold", rad_strerror(rc),
                (long long)e->tier.completed.load(), (long long)e->tier.complete_fail.load(),
                (long long)e->tier.from_store.load(), (long long)e->tier.absent.load());
    }
    return rc;
}

bool nvmetier_rows_mode() { return nvmetier_on() && nvmetier_nomirror(); }

const int32_t* nvmetier_row_map(const RadKVStream* st) {
    if (!nvmetier_on()) return nullptr;
    const Geom g = geom_of(st);
    if (g.blocks <= 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    Entry* e = entry_locked(st, g);
    return e ? e->tier.row_map() : nullptr;
}

const uint8_t* nvmetier_plane_layer(const RadKVStream* st, int64_t layer, int64_t* rows) {
    if (rows) *rows = 0;
    if (!nvmetier_on()) return nullptr;
    const Geom g = geom_of(st);
    if (g.blocks <= 0 || layer < 0 || layer >= g.n_layers) return nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    Entry* e = entry_locked(st, g);
    if (!e) return nullptr;
    if (rows) *rows = e->tier.rows();
    return e->tier.plane_layer(layer);
}

int nvmetier_reserve_rows(const RadKVStream* st, const int32_t* blocks, int64_t n,
                          int64_t* reserved) {
    if (reserved) *reserved = 0;
    if (!nvmetier_on() || n <= 0 || !blocks) return RAD_OK;
    const Geom g = geom_of(st);
    if (g.blocks <= 0) return RAD_OK;
    std::lock_guard<std::mutex> lk(g_mu);
    Entry* e = entry_locked(st, g);
    if (!e) return RAD_E_STATE;
    return e->tier.reserve_rows(blocks, n, reserved);
}

int nvmetier_note_complete(const RadKVStream* st, const int32_t* blocks, int64_t n) {
    if (!nvmetier_on() || n <= 0 || !blocks) return RAD_OK;
    const Geom g = geom_of(st);
    if (g.blocks <= 0) return RAD_OK;
    std::lock_guard<std::mutex> lk(g_mu);
    Entry* e = entry_locked(st, g);
    if (!e) return RAD_OK;
    return e->tier.note_complete(blocks, n);
}

int nvmetier_write_partials(const RadKVStream* st, const int32_t* blocks, int64_t n,
                            int64_t* written) {
    if (written) *written = 0;
    if (!nvmetier_on() || n <= 0 || !blocks) return RAD_OK;
    const Geom g = geom_of(st);
    if (g.blocks <= 0) return RAD_OK;
    std::lock_guard<std::mutex> lk(g_mu);
    Entry* e = entry_locked(st, g);
    if (!e) return RAD_E_STATE;
    return e->tier.write_partials(blocks, n, written);
}

NVMeTierHotCfg nvmetier_hot_cfg() {
    /* Read once: the family is a start-time knob (KVNvmeTier::HotCfg::from_env). */
    static const KVNvmeTier::HotCfg hc = KVNvmeTier::HotCfg::from_env();
    NVMeTierHotCfg out;
    out.on    = hc.on;
    out.sink  = hc.sink;
    out.local = hc.local;
    return out;
}

void nvmetier_feed_seq(const std::vector<int32_t>& table, int64_t block_tokens, int64_t seq_tokens,
                       int64_t first_block_pos, int64_t want_sink, int64_t want_local,
                       NVMeTierFeed* feed) {
    if (!feed || table.empty() || block_tokens <= 0) return;
    /* COMPLETE blocks only: the partial block a decode step is still writing is never pinned as a
     * local id, and the block at position 0 (the sink) is pinned only once it is complete -- a
     * pinned row is a clean copy and must not be a snapshot of a block still being written. */
    const int64_t about = seq_tokens - first_block_pos;
    const int64_t complete = about > 0 ? about / block_tokens : 0;
    /* The sink: block at absolute position 0, i.e. table[0] while the table still starts there (a
     * FULL group's does; a window group's recycled prefix does not, and the tier does not stream it).
     * `want_sink` is the configured count: any positive value takes this sequence's sink (there is
     * exactly one such id a sequence). */
    if (want_sink > 0 && complete >= 1 && first_block_pos == 0 && table[0] >= 0)
        feed->sink.push_back(table[0]);
    /* The local tail: the last want_local of the complete blocks. */
    const int64_t n = std::min<int64_t>(complete, (int64_t)table.size());
    if (want_local <= 0 || n <= 0) return;
    const int64_t first = n - std::min<int64_t>(want_local, n);
    for (int64_t i = first; i < n; ++i)
        if (table[(size_t)i] >= 0) feed->local.push_back(table[(size_t)i]);
}

std::string nvmetier_report() {
    std::lock_guard<std::mutex> lk(g_mu);
    std::string out;
    for (auto& kv : g_e) {
        if (kv.second->failed) { out += kv.second->why; out += '\n'; continue; }
        out += kv.second->tier.report();
        out += '\n';
    }
    return out;
}

std::string nvmetier_fit_report(const KVManager& kv) {
    if (!nvmetier_on()) return std::string();
    const int64_t unit = 1000000;   /* the kit's "1M" (hostfit multiplies by 1e6 / 1048576) */
    const int64_t store_bytes = envi("RADIANCE_KV_NVME_GIB", 8) << 30;
    const bool nomirror = KVNvmeTier::nomirror_on();
    std::string out;
    for (const KVGroupPlan& p : kv.plans()) {
        if (!p.streamed() || p.block_size <= 0 || p.bytes_per_block <= 0) continue;
        const RadKVStream* sv = kv.stream_view(p.index);
        const int64_t slots = sv && sv->slots > 0 ? sv->slots : p.n_slots;
        int64_t rows = envi("RADIANCE_KV_NVME_ROWS", slots > 0 ? slots + 128 : 0);
        if (rows <= 0) rows = p.n_blocks < 1024 ? p.n_blocks : 1024;   /* KVNvmeTier::open's default */
        if (rows > p.n_blocks) rows = p.n_blocks;
        KVTierFitIn in;
        in.token_unit  = unit;
        in.block_tokens = p.block_size;
        in.pitch       = KVNvmeStore::row_pitch(p.bytes_per_block);
        in.row_bytes   = p.bytes_per_block;
        in.store_bytes = store_bytes;
        in.rows        = rows;
        in.mirror      = !nomirror;
        const KVTierFitOut f = kv_tier_fit(in);
        out += fmt("nvme kv tier fit: group '%s', mirror %s; block %lld tokens, pitch %lld B "
                   "(a row %lld B); TIER_CACHE_GiB %.3f (rows %lld x %lld B + index %lld B x %lld ids), "
                   "store %lld GiB -> %lld blocks = %lld tokens (%.2f x 1M; %.3f GiB a 1M); the plan's "
                   "%lld block(s) are the old rule's rows (admitted tokens / %lld) -- with the row cache "
                   "the requirement is the ring's %lld block(s) + one row a sequence + "
                   "RADIANCE_KV_NVME_RESERVE, the rest lives in the store%s\n",
                   p.name.c_str(),
                   in.mirror ? "on -- the tier is a cache; the kit keeps its mirror term"
                             : "off -- the host term loses the mirror and gains TIER_CACHE",
                   (long long)p.block_size, (long long)in.pitch, (long long)in.row_bytes,
                   (double)f.cache_bytes / (double)((int64_t)1 << 30),
                   (long long)in.rows, (long long)in.row_bytes,
                   (long long)in.index_bytes_per_id, (long long)f.blocks,
                   (long long)(store_bytes >> 30), (long long)f.blocks, (long long)f.tokens_store,
                   (double)f.tokens_store / (double)unit,
                   (double)f.store_bytes_per_1m / (double)((int64_t)1 << 30),
                   (long long)p.n_blocks, (long long)(p.block_size > 0 ? p.block_size : 1),
                   (long long)p.n_slots,
                   in.mirror ? " (the store bound is informational until NOMIRROR; the kit still subtracts "
                               "TIER_CACHE_GiB, the row cache exists with the mirror on)"
                             : "; the kit: KVS_CTX <= the store's tokens, host term fixed at TIER_CACHE");
    }
    return out;
}

}  /* namespace rad */

/* ---- the architecture's hooks (weak on its side) ---- */

extern "C" int rad_kv_nvme_on(void) { return rad::nvmetier_on() ? 1 : 0; }

extern "C" int rad_kv_nvme_nomirror(void) { return rad::nvmetier_nomirror() ? 1 : 0; }

extern "C" const int32_t* rad_kv_nvme_rows(const void* st, long long layer, long long* rows,
                                           const void** plane) {
    const rad::NVMeTierView v = rad::nvmetier_view((const RadKVStream*)st, (int64_t)layer);
    if (rows) *rows = v.n_rows;
    if (plane) *plane = v.plane;
    return v.rows;
}

/* The tier's per-block finality map, for the resolve's optional `final` operand. The pointer is the
 * tier's pinned array, stable for its lifetime (like row_map); its length is the group's id space. */
extern "C" const uint8_t* rad_kv_nvme_final_map(const void* st, long long* blocks) {
    if (blocks) *blocks = 0;
    if (!rad::nvmetier_on()) return nullptr;
    const rad::Geom g = rad::geom_of((const RadKVStream*)st);
    if (g.blocks <= 0) return nullptr;
    std::lock_guard<std::mutex> lk(rad::g_mu);
    rad::Entry* e = rad::entry_locked((const RadKVStream*)st, g);
    if (!e || e->tier.blocks() < g.blocks || !e->tier.final_map()) return nullptr;
    if (blocks) *blocks = e->tier.blocks();
    return e->tier.final_map();
}

/* BLKDBG: the block's whole row-map history, printed for the block a strict refusal stops on. */
extern "C" int rad_kv_nvme_is_final(const void* st, long long block) {
    if (!rad::nvmetier_on()) return 1;
    const rad::Geom g = rad::geom_of((const RadKVStream*)st);
    if (g.blocks <= 0 || block < 0 || block >= g.blocks) return 1;
    std::lock_guard<std::mutex> lk(rad::g_mu);
    rad::Entry* e = rad::entry_locked((const RadKVStream*)st, g);
    return e ? (e->tier.is_final((int32_t)block) ? 1 : 0) : 1;
}

extern "C" void rad_kv_nvme_dump_block(const void* st, long long block) {
    if (!rad::nvmetier_on()) return;
    const rad::Geom g = rad::geom_of((const RadKVStream*)st);
    if (g.blocks <= 0 || block < 0) return;
    std::lock_guard<std::mutex> lk(rad::g_mu);
    rad::Entry* e = rad::entry_locked((const RadKVStream*)st, g);
    if (e) e->tier.dump_block((int32_t)block);
}

extern "C" int rad_kv_nvme_fetch(const void* st, const int32_t* ids, long long n) {
    return rad::nvmetier_fetch((const RadKVStream*)st, ids, (int64_t)n);
}


/* The block a strict refusal named. The kernel writes it into the doorbell's header (word 1), NOT
 * into ctl[14] -- that word is kvs_flat 2/3's claim counter, read and zeroed by the resolve's own
 * step 1, so a block id there corrupted the next launch's claim count. -1 when the tier has no bell
 * (the engine then keeps the ctl word it read). */
extern "C" int32_t rad_kv_nvme_refused_block(const void* st) {
    if (!rad::nvmetier_on()) return -1;
    const rad::Geom g = rad::geom_of((const RadKVStream*)st);
    if (g.blocks <= 0) return -1;
    std::lock_guard<std::mutex> lk(rad::g_mu);
    rad::Entry* e = rad::entry_locked((const RadKVStream*)st, g);
    return e ? e->tier.last_refused_block() : -1;
}
