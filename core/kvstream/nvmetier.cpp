/* nvmetier.cpp -- the process's NVMe KV tiers (see nvmetier.h; the tier itself is
 * core/mem/kvnvmetier.cpp, the store core/mem/kvnvme.cpp).
 *
 * One entry per streamed group, keyed by its RadKVStream view: the view's addresses are fixed at
 * bring-up (kvstream/bind.h), so the pointer is a stable identity for the group's mirror and maps.
 * Opened on the first call that names it -- the resolve's issue under the switch, or the engine's
 * fetch driver -- and closed with the process. A failed open is logged once and remembered, so a
 * start either runs with the tier or fails the step by name; it never silently half-runs.
 */
#include "kvstream/nvmetier.h"

#include "mem/kvnvmetier.h"
#include "mem/pools.h"
#include "rad_internal.h"

#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>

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
std::map<const void*, std::unique_ptr<Entry>> g_e;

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

/* The group's open tier, or null (off, or refused). Caller holds g_mu. */
Entry* entry_locked(const RadKVStream* st, const Geom& g) {
    auto it = g_e.find(st);
    if (it != g_e.end()) return it->second->failed ? nullptr : it->second.get();
    std::unique_ptr<Entry> e(new Entry);
    KVNvmeTier::Cfg c;
    c.path       = tier_path();
    c.cap_bytes  = envi("RADIANCE_KV_NVME_GIB", 8) << 30;
    c.blocks     = g.blocks;
    c.block_bytes = g.block_bytes;
    c.n_layers   = g.n_layers;
    int64_t rows = envi("RADIANCE_KV_NVME_ROWS", st->slots > 0 ? st->slots + 128 : 0);
    if (rows > g.blocks) rows = g.blocks;              /* a plane never exceeds the id space */
    c.rows       = rows;
    c.generation = 1;
    c.allow_buffered = env_on("RADIANCE_KV_NVME_BUFFERED");
    int rc = e->tier.open(c);
    if (rc == RAD_OK) {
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
        RAD_INFO("nvme kv tier: group at %p: %lld blocks, %lld layers x %lld B a block, %lld rows "
                 "(%lld MiB), %lld extents of %lld B at %s%s%s%s",
                 (const void*)st, (long long)g.blocks, (long long)g.n_layers, (long long)g.block_bytes,
                 (long long)e->tier.rows(), (long long)(e->plane_bytes >> 20),
                 (long long)e->tier.store().extents(), (long long)e->tier.store().pitch(),
                 c.path.c_str(), e->tier.store().direct() ? "" : " (buffered)",
                 e->tier.hot_on() ? "; hot policy: selection pinned, rest LRU" : "",
                 e->tier.hot_on() && hc.prefetch ? ", prefetch on" : "");
    } else {
        e->failed = true;
        e->why = fmt("the NVMe KV tier could not open %s (%lld GiB, %lld blocks): %s",
                     c.path.c_str(), (long long)(c.cap_bytes >> 30), (long long)g.blocks,
                     rad_strerror(rc));
        RAD_ERR("%s", e->why.c_str());
    }
    Entry* out = e->failed ? nullptr : e.get();
    g_e[st] = std::move(e);
    return out;
}

}  /* namespace */

bool nvmetier_on() { return KVNvmeTier::switch_on(); }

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

int nvmetier_fetch(const RadKVStream* st, const int32_t* ids, int64_t n, int64_t* fetched,
                   int64_t* missing) {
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
        /* S3: the ring's ids are the step's hot set and its only prediction (see the header). The
         * sink and local lists are the caller's to state; this branch has no source for them yet
         * (S4 gives the tier the sequences' block tables), and the policy runs on the rest as it is
         * specified: the selection pinned, everything else LRU. */
        KVNvmeTier::HotSet s;
        s.sel  = ids; s.n_sel  = n;
        s.next = ids; s.n_next = n;
        rc = e->tier.hot_step(s, &f, missing);
    } else {
        int64_t m = 0;
        rc = e->tier.ensure_ids(ids, n, &f, &m);
        if (missing) *missing = m;
    }
    if (fetched) *fetched = f;
    if (rc != RAD_OK) {
        RAD_ERR("nvme kv tier: a block's payload was refused (%s): rows %lld from store %lld, "
                "from mirror %lld, bad %lld, io_fail %lld -- the step must not run on it",
                rad_strerror(rc), (long long)e->tier.row_hits.load(),
                (long long)e->tier.from_store.load(), (long long)e->tier.from_mirror.load(),
                (long long)e->tier.bad_blocks.load(), (long long)e->tier.io_fail.load());
    }
    return rc;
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

}  /* namespace rad */

/* ---- the architecture's hooks (weak on its side) ---- */

extern "C" int rad_kv_nvme_on(void) { return rad::nvmetier_on() ? 1 : 0; }

extern "C" const int32_t* rad_kv_nvme_rows(const void* st, long long layer, long long* rows,
                                           const void** plane) {
    const rad::NVMeTierView v = rad::nvmetier_view((const RadKVStream*)st, (int64_t)layer);
    if (rows) *rows = v.n_rows;
    if (plane) *plane = v.plane;
    return v.rows;
}

extern "C" int rad_kv_nvme_fetch(const void* st, const int32_t* ids, long long n) {
    return rad::nvmetier_fetch((const RadKVStream*)st, ids, (int64_t)n);
}
