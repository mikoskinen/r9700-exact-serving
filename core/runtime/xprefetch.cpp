/* xprefetch.cpp -- the expert prefetch's host half: Ctx::xp_*. See xprefetch.h for what it does. */
#include "ctx.h"
#include "xp_state.h"
#include "fn4_switch.h"   /* tp8 loop D156: pp_xo_skip */
#include "diag/hostthreads.h"   /* tp8 loop D156: thread roles for RADIANCE_PP_PLAY_HOST */
#include "rad_internal.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <dlfcn.h>
#include <immintrin.h>
#include <link.h>
#include <string>

#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
/* A build without HIP has no kernels to launch: rad_xp_supported is 0 there, so nothing calls these. */
extern "C" int rad_xp_logits_launch(const uint16_t*, const uint16_t*, float*, uint32_t, uint32_t, uint32_t, void*) {
    return -1;
}
extern "C" int rad_xp_logits2_launch(const uint16_t*, const void*, int, float*, uint32_t, uint32_t, uint32_t, void*) {
    return -1;
}
extern "C" int rad_xp_plan_launch(const float*, uint32_t, uint32_t, uint32_t, void** const*, const int32_t*,
                                  const int32_t*, rad::XpPools, uint64_t, uint64_t, rad::XpRec*, int32_t*,
                                  rad::XpBox*, uint32_t, rad::XpStats*, int, const float*, int, void*) {
    return -1;
}
extern "C" int rad_xp_step_launch(const rad::XpRec*, const int32_t*, const rad::XpRec*, const int32_t*,
                                  const uint32_t*, uint32_t, void*) {
    return -1;
}
extern "C" int rad_xo_begin_launch(const int32_t*, const int32_t*, uint32_t, void** const*, rad::XpPools, uint64_t, uint64_t,
                                   rad::XpRec*, int32_t*, rad::XpBox*, uint32_t, int, int32_t*, uint64_t*, int32_t*,
                                   rad::XoStats*, void*) {
    return -1;
}
extern "C" int rad_xo_mid_launch(void** const*, uint32_t, const rad::XpRec*, const uint32_t*, uint32_t, const int32_t*,
                                 uint64_t*, int32_t*, rad::XoStats*, int, void*) {
    return -1;
}
extern "C" int rad_xo_end_launch(void** const*, uint32_t, const rad::XpRec*, const int32_t*, const uint64_t*, const int32_t*,
                                 void*) {
    return -1;
}
#endif

namespace rad {

namespace {

/* A pool class wider than this holds whole tables (the token embedding read in place), not experts. */
constexpr uint64_t kXpMaxUnit = (uint64_t)64 << 20;
/* Lists the queue may be behind before a request is dropped. Nothing else throttles a lagging
 * queue: its copies would land too late anyway, and an ever-growing queue would end up polling
 * marks already returned to the pool. */
constexpr int64_t kXpBehind = 3;
/* Dispatches after a dropped request's mark before its signal may be reused; far more than the
 * pass that completes it. */
constexpr int64_t kXpMarkHold = 4096;
/* Payoff. A used copy saves link time under the GEMM; an unused one costs link time the GEMMs
 * wanted, and the prediction always costs a little. On Qwen3.8-Flash-Next break-even is near a
 * quarter of copies used (--tp 1 used half and decode was 3.6% faster; --tp 2, where the pool holds
 * rarely routed experts, used a sixth and was 4-6% slower). Every kXpWindow predictions the share
 * used over the last window is judged; below kXpMinUse the prefetch rests for kXpRest passes. */
constexpr int64_t  kXpWindow    = 2048;
constexpr double   kXpMinUse    = 0.30;
constexpr uint32_t kXpMinJudged = 512;
constexpr int64_t  kXpRest      = 8192;

/* Lever XOD (DRAFTER round 281): RADIANCE_XO_DEV=1 (read once) -- with XO on (RADIANCE_XO_SLOTS) and libr4d's copy blocks on
 * (R4D_MXF_XOD=XB), XO's stage copies run inside the layer's resident MXF launches instead of the serve thread's SDMA lists. */
bool xo_dev_env() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_XO_DEV");
        return e && *e && *e != '0';
    }();
    return on;
}
/* libr4d's r4d_mxf_xod_bind, from the loaded libr4d.so (any path), else RADIANCE_HOME's, else the global scope; null if none. */
using XodBindFn = int (*)(int, const void*, const int32_t*, uint32_t*);
XodBindFn xod_bind_fn() {
    std::string path;
    dl_iterate_phdr([](struct dl_phdr_info* i, size_t, void* p) {
        const char* n = i->dlpi_name;
        const size_t l = n ? std::strlen(n) : 0;
        if (l >= 10 && std::strcmp(n + l - 10, "/libr4d.so") == 0) { *(std::string*)p = n; return 1; }
        return 0;
    }, &path);
    if (path.empty())
        if (const char* home = std::getenv("RADIANCE_HOME")) path = std::string(home) + "/kernels/libr4d.so";
    void* h = path.empty() ? nullptr : dlopen(path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
    void* f = h ? dlsym(h, "r4d_mxf_xod_bind") : nullptr;
    if (!f) f = dlsym(RTLD_DEFAULT, "r4d_mxf_xod_bind");
    if (h) dlclose(h);   /* NOLOAD: drops only the reference this took */
    return reinterpret_cast<XodBindFn>(f);
}

}  // namespace

void Ctx::xp_free(XpState& x) {
    if (x.stream) rad_stream_sync(x.stream);
    if (x.ring) rad_dev_free_uncached(x.ring);
    if (x.sring) rad_dev_free_uncached(x.sring);
    for (void* p : {(void*)x.srec, (void*)x.snrec, (void*)x.sidx, (void*)x.ssaved, (void*)x.scls, (void*)x.xstats})
        if (p) rad_dev_free(p, RAD_MEM_DEVICE);
    for (void* p : {(void*)x.sbox, (void*)x.sdone, (void*)x.xstats_h})
        if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    for (void* p : {(void*)x.rec, (void*)x.nrec, (void*)x.stats, (void*)x.logits, (void*)x.maps,
                    (void*)x.places})
        if (p) rad_dev_free(p, RAD_MEM_DEVICE);
    for (void* p : {(void*)x.box, (void*)x.done, (void*)x.stats_h})
        if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    if (x.tail) rad_event_destroy(x.tail);
    if (x.sync) rad_event_destroy(x.sync);
    if (x.stream) rad_stream_destroy(x.stream);
}

/* At bringup, after placement has made its pinned pools: allocates everything, or nothing and logs
 * why the prefetch is off. */
void Ctx::xp_open(const uint64_t* lo, const uint64_t* hi, const uint64_t* stride, int n) {
    if (xp_ || device_is_host() || route_.empty()) return;
    if (!rad_xp_supported(device_)) {
        RAD_INFO("rank %d: expert prefetch off: the device backend has no DMA engine to spare for it",
                 rank_);
        return;
    }
    auto x = std::make_unique<XpState>();
    x->device = device_;
    for (int i = 0; i < n && x->pools.n < kXpMaxPools; ++i) {
        if (stride[i] == 0 || stride[i] > kXpMaxUnit || hi[i] <= lo[i]) continue;
        x->pools.lo[x->pools.n] = lo[i];
        x->pools.hi[x->pools.n] = hi[i];
        x->pools.stride[x->pools.n] = stride[i];
        x->slot = std::max(x->slot, stride[i]);
        ++x->pools.n;
    }
    if (x->pools.n == 0) return;
    const int64_t nl = (int64_t)route_.size();
    x->nslots = xp_slots();
    x->max_rows = xp_rows();
    {
        const char* e = getenv("RADIANCE_XP_LOG");
        x->log_windows = e && *e && *e != '0';
    }
    const int64_t ring = (int64_t)(kXpGroups * x->nslots * x->slot);
    if (rad_dev_set(device_) < 0) return;
    x->ring   = (char*)rad_dev_alloc_uncached(ring);
    x->rec    = (XpRec*)rad_dev_alloc((int64_t)sizeof(XpRec) * kXpGroups * kXpSlotsMax, RAD_MEM_DEVICE);
    x->nrec   = (int32_t*)rad_dev_alloc(4 * kXpGroups, RAD_MEM_DEVICE);
    x->stats  = (XpStats*)rad_dev_alloc((int64_t)sizeof(XpStats), RAD_MEM_DEVICE);
    x->logits = (float*)rad_dev_alloc(4 * (int64_t)kXpGroups * kXpMaxRows * kXpMaxNe, RAD_MEM_DEVICE);
    x->maps   = (void**)rad_dev_alloc(nl * kXpMaxNe * kXpParts * (int64_t)sizeof(void*), RAD_MEM_DEVICE);
    x->places = (int32_t*)rad_dev_alloc(nl * kXpMaxNe * 4, RAD_MEM_DEVICE);
    x->box    = (XpBox*)rad_dev_alloc((int64_t)sizeof(XpBox) * kXpGroups, RAD_MEM_HOST_PINNED);
    x->done   = (uint32_t*)rad_dev_alloc(4 * kXpGroups * kXpSlotsMax, RAD_MEM_HOST_PINNED);
    x->stats_h = (XpStats*)rad_dev_alloc((int64_t)sizeof(XpStats), RAD_MEM_HOST_PINNED);
    const bool ok = x->ring && x->rec && x->nrec && x->stats && x->logits && x->maps && x->places && x->box &&
                    x->done && x->stats_h && rad_xp_stream_create(&x->stream) >= 0 &&
                    rad_event_create_local(&x->tail) >= 0 && rad_event_create_local(&x->sync) >= 0 &&
                    rad_memset_async(x->nrec, 0, 4 * kXpGroups, stream_) >= 0 &&
                    rad_memset_async(x->stats, 0, sizeof(XpStats), stream_) >= 0 && rad_stream_sync(stream_) >= 0;
    if (!ok) {
        const char* why = rad_dev_last_error();
        RAD_WARN("rank %d: expert prefetch off: %s", rank_, why && *why ? why : "no memory for it");
        xp_free(*x);
        return;
    }
    x->xo_n = xo_slots();
    if (x->xo_n > 0) {
        x->sring  = (char*)rad_dev_alloc_uncached((int64_t)x->xo_n * (int64_t)x->slot);
        x->srec   = (XpRec*)rad_dev_alloc((int64_t)sizeof(XpRec) * kXpSlotsMax, RAD_MEM_DEVICE);
        x->snrec  = (int32_t*)rad_dev_alloc(4, RAD_MEM_DEVICE);
        x->sidx   = (int32_t*)rad_dev_alloc(4 * (int64_t)kXpMaxNe, RAD_MEM_DEVICE);
        x->ssaved = (uint64_t*)rad_dev_alloc(8 * 4 * (int64_t)kXpMaxNe, RAD_MEM_DEVICE);
        x->scls   = (int32_t*)rad_dev_alloc(4 * (int64_t)kXpMaxNe, RAD_MEM_DEVICE);
        x->xstats = (XoStats*)rad_dev_alloc((int64_t)sizeof(XoStats), RAD_MEM_DEVICE);
        x->sbox   = (XpBox*)rad_dev_alloc((int64_t)sizeof(XpBox), RAD_MEM_HOST_PINNED);
        x->sdone  = (uint32_t*)rad_dev_alloc(4 * kXpSlotsMax, RAD_MEM_HOST_PINNED);
        x->xstats_h = (XoStats*)rad_dev_alloc((int64_t)sizeof(XoStats), RAD_MEM_HOST_PINNED);
        const bool xok = x->sring && x->srec && x->snrec && x->sidx && x->ssaved && x->scls && x->xstats && x->sbox &&
                         x->sdone && x->xstats_h && rad_memset_async(x->snrec, 0, 4, stream_) >= 0 &&
                         rad_memset_async(x->scls, 0xff, 4 * kXpMaxNe, stream_) >= 0 &&
                         rad_memset_async(x->xstats, 0, sizeof(XoStats), stream_) >= 0 && rad_stream_sync(stream_) >= 0;
        if (!xok) {
            RAD_WARN("rank %d: in-layer expert staging (lever XO) off: no memory for its ring of %d units", rank_, x->xo_n);
            x->xo_n = 0;
        } else {
            std::memset((void*)x->sbox, 0, sizeof(XpBox));
            std::memset(x->sdone, 0, 4 * kXpSlotsMax);
            RAD_INFO("rank %d: in-layer expert staging (lever XO) on: up to %d copies a routed layer, ring %s", rank_, x->xo_n,
                     humanb((int64_t)x->xo_n * (int64_t)x->slot).c_str());
            /* Lever XOD: bind this card (current: rad_dev_set above) to XO's mailbox, planned count and done words, so the
             * resident MXF launches' copy blocks stage the plan and write the done words the splits read; then xo_stage_run
             * hands the serve thread nothing. A lib without the entry, or a refused bind, keeps XO's serve thread (logged).
             * Rule A: a slot is read only after its done word names the plan, and the copy blocks run in a launch that
             * precedes the reading split in stream order. The binding outlives nothing: xp_close runs at shutdown only. */
            if (xo_dev_env()) {
                const XodBindFn fn = xod_bind_fn();
                const int rc = fn ? fn(-1, rad_dev_device_ptr(x->sbox), x->snrec, (uint32_t*)rad_dev_device_ptr(x->sdone))
                                  : RAD_E_DEVICE;
                x->xo_dev = rc == RAD_OK;
                if (x->xo_dev)
                    RAD_INFO("rank %d: lever XOD on (RADIANCE_XO_DEV=1): XO's copies run in libr4d's MXF launches "
                             "(R4D_MXF_XOD), no serve-thread lists", rank_);
                else
                    RAD_WARN("rank %d: lever XOD off: %s; XO's serve thread stages the copies", rank_,
                             fn ? "libr4d refused the bind" : "libr4d has no r4d_mxf_xod_bind");
            }
        }
    }
    std::memset((void*)x->box, 0, sizeof(XpBox) * kXpGroups);
    std::memset(x->done, 0, 4 * kXpGroups * kXpSlotsMax);
    x->layers.resize((size_t)nl);
    XpState* xs = x.get();
    x->thr = std::thread([this, xs] { xp_serve(*xs); });
    RAD_INFO("rank %d: expert prefetch on: %d copies a routed layer by DMA, ring %s, passes of up to %d rows", rank_,
             x->nslots, humanb(ring).c_str(), x->max_rows);
    xp_ = std::move(x);
}

void Ctx::xp_close() {
    if (!xp_) return;
    XpState& x = *xp_;
    /* Nothing may touch the ring when it is freed: issued compute work can read it through entries
     * still pointing at it, and queued DMA lists write it until they finish. */
    if (stream_) rad_stream_sync(stream_);
    if (lane1_) rad_stream_sync(lane1_);
    {
        std::lock_guard<std::mutex> lk(x.mu);
        x.stop = true;
    }
    x.cv.notify_all();
    if (x.thr.joinable()) x.thr.join();
    const auto t0 = std::chrono::steady_clock::now();
    while (rad_xp_behind(x.device) > 0) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) {
            RAD_WARN("rank %d: the prefetch DMA queue still has %lld lists after 5 s; its ring is freed anyway",
                     rank_, (long long)rad_xp_behind(x.device));
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    /* Summary: copies planned, and how many restored copies the step routed. */
    if (x.stream && rad_memcpy_async(x.stats_h, x.stats, sizeof(XpStats), x.stream) >= 0 &&
        rad_stream_sync(x.stream) >= 0 && x.stats_h->planned)
        RAD_INFO("rank %d: expert prefetch: %u copies planned, %u of %u looked back on routed (%.1f%%), %lld "
                 "requests dropped behind a slow queue, %lld rests", rank_, x.stats_h->planned, x.stats_h->routed,
                 x.stats_h->copied, x.stats_h->copied ? 100.0 * x.stats_h->routed / x.stats_h->copied : 0.0,
                 (long long)x.dropped.load(), (long long)x.rests);
    if (x.xo_n > 0 && x.stream && rad_memcpy_async(x.xstats_h, x.xstats, sizeof(XoStats), x.stream) >= 0 &&
        rad_stream_sync(x.stream) >= 0)
        RAD_INFO("rank %d: in-layer expert staging: %u routed pooled units, %u planned, gate_up landed in time %u (%.1f%%), down "
                 "%u (%.1f%%)", rank_, x.xstats_h->routed, x.xstats_h->planned, x.xstats_h->landed,
                 x.xstats_h->routed ? 100.0 * x.xstats_h->landed / x.xstats_h->routed : 0.0, x.xstats_h->landed_dn,
                 x.xstats_h->routed ? 100.0 * x.xstats_h->landed_dn / x.xstats_h->routed : 0.0);
    xp_free(x);
    xp_.reset();
}

/* Host thread: hands each request's mailbox to the DMA queue once the plan has written it. */
void Ctx::xp_serve(XpState& x) {
    host_thread_role("xp serve", rank_);   /* tp8 loop D156 */
    for (;;) {
        XpReq r;
        {
            std::unique_lock<std::mutex> lk(x.mu);
            x.cv.wait(lk, [&] { return x.stop.load() || !x.q.empty(); });
            if (x.stop) return;
            r = x.q.front();
            x.q.pop_front();
        }
        /* Return the marks of finished lists to the pool. */
        const int64_t behind = rad_xp_behind(x.device);
        while (!x.marks.empty() && x.marks.front().second <= x.lists - behind) {
            rad_ride_release(x.marks.front().first, nullptr, 0);
            x.marks.pop_front();
        }
        /* The mailbox reaches the request number once the plan has run; a higher number means a
         * later request overwrote it and this one is stale. */
        volatile XpBox* b = r.stage ? x.sbox : x.box + r.g;
        const int cap = r.stage ? 2 * x.xo_n : x.nslots;
        const auto t0 = std::chrono::steady_clock::now();
        bool got = true;
        while ((int32_t)(b->seq - r.seq) < 0) {
            _mm_pause();
            if (x.stop || std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) {
                got = false;
                break;
            }
        }
        if (got && b->seq != r.seq) got = false;
        std::atomic_thread_fence(std::memory_order_acquire);
        uint64_t src[kXpSlotsMax], dst[kXpSlotsMax], bytes[kXpSlotsMax];
        int n = 0;
        if (got) {
            n = std::min<int>((int)b->n, cap);
            for (int i = 0; i < n && got; ++i) {
                /* A job seen before its own stores landed carries an older tag. */
                const auto t1 = std::chrono::steady_clock::now();
                while (b->jobs[i].tag != r.seq &&
                       std::chrono::steady_clock::now() - t1 < std::chrono::milliseconds(100))
                    _mm_pause();
                if (b->jobs[i].tag != r.seq) { got = false; break; }
                std::atomic_thread_fence(std::memory_order_acquire);
                src[i] = b->jobs[i].src;
                dst[i] = b->jobs[i].dst;
                bytes[i] = b->jobs[i].bytes;
            }
        }
        if (!got || n == 0 || behind > kXpBehind * cap) {
            if (got && n > 0) ++x.dropped;
            if (r.mark) rad_ride_release(r.mark, r.ms, kXpMarkHold);
            continue;
        }
        /* One list a copy, each with its own done word: the queue runs them in order behind the first
         * one's mark, and a copy that lands late leaves the earlier ones usable. */
        int64_t first = -1;
        for (int i = 0; i < n; ++i) {
            if (rad_xp_list(x.device, i == 0 ? r.mark : nullptr, 1, src + i, dst + i, bytes + i,
                            (r.stage ? x.sdone : x.done + (size_t)r.g * kXpSlotsMax) + i, r.seq, 0) != RAD_OK) {
                RAD_WARN("rank %d: the prefetch DMA queue refused a list", rank_);
                break;
            }
            ++x.lists;
            if (i == 0) first = x.lists;
        }
        if (r.mark) {
            if (first > 0) x.marks.emplace_back(r.mark, first);
            else rad_ride_release(r.mark, r.ms, kXpMarkHold);
        }
    }
}

/* Builds the layer's expert -> table-entry map; false until all its tables are bound. An expert
 * whose weights are not each in exactly one table is left out. */
bool Ctx::xp_bind(XpLayer& L, int layer) {
    const RadPrefetchNext& nx = L.next;
    std::vector<void**> hm((size_t)kXpMaxNe * kXpParts, nullptr);
    std::vector<int32_t> hp((size_t)kXpMaxNe, -1);
    for (int64_t e = 0; e < nx.n_expert; ++e) {
        void** ent[kXpParts] = {};
        bool usable = true;
        for (int64_t k = 0; k < nx.n_parts && usable; ++k) {
            const rad_weight w = nx.parts[e * nx.n_parts + k];
            if (!w) continue;
            if ((size_t)w >= wmemb_head_.size() || wmemb_head_[w] < 0) { usable = false; break; }
            const WMemb& m = wmemb_[(size_t)wmemb_head_[w]];
            if (m.next >= 0) { usable = false; break; }
            const WeightTable& t = wtabs_[(size_t)m.slot];
            if (!t.dev) return false;
            ent[k] = (void**)t.dev + m.entry;
        }
        if (usable)
            for (int k = 0; k < kXpParts; ++k) hm[(size_t)(e * kXpParts + k)] = ent[k];
        hp[(size_t)e] = nx.count_at ? nx.count_at[e] : (int32_t)e;
    }
    XpState& x = *xp_;
    void** map = x.maps + (size_t)layer * kXpMaxNe * kXpParts;
    int32_t* place = x.places + (size_t)layer * kXpMaxNe;
    /* Runs once per layer at first issue, so this host wait is off the step path. */
    if (rad_memcpy_async(map, hm.data(), (int64_t)hm.size() * (int64_t)sizeof(void*), stream_) < 0 ||
        rad_memcpy_async(place, hp.data(), (int64_t)hp.size() * 4, stream_) < 0 || rad_stream_sync(stream_) < 0)
        return false;
    L.map = map;
    L.place = place;
    L.bound = true;
    return true;
}

/* Judges the share of copies used from the counters sent to the host one window ago, then sends the
 * next window's. The first window after a rest is not judged (its counters predate the rest), so
 * each rest is followed by one full fresh window. */
void Ctx::xp_judge(XpState& x) {
    if (x.have_snap) {
        const volatile XpStats* h = x.stats_h;
        const uint32_t copied = h->copied, routed = h->routed;
        const uint32_t dc = copied - x.snap_copied, dr = routed - x.snap_routed;
        x.snap_copied = copied;
        x.snap_routed = routed;
        if (x.log_windows && dc > 0)
            RAD_INFO("rank %d: expert prefetch window: %u copies looked back on, %u routed (%.1f%%), %u planned in all, "
                     "%lld dropped behind a slow queue, %lld rests", rank_, dc, dr, 100.0 * dr / dc, h->planned,
                     (long long)x.dropped.load(), (long long)x.rests);
        if (x.judge && dc >= kXpMinJudged && (double)dr < kXpMinUse * (double)dc) {
            x.rest_until = x.passes + kXpRest;
            x.judge = false;
            if (x.rests++ == 0)
                RAD_INFO("rank %d: expert prefetch resting: the steps used %.0f%% of its last %u copies, under the "
                         "%.0f%% that pays for them; it measures again every %lld passes", rank_,
                         100.0 * dr / dc, dc, 100.0 * kXpMinUse, (long long)kXpRest);
        } else {
            x.judge = true;
        }
    }
    if (rad_memcpy_async(x.stats_h, x.stats, sizeof(XpStats), x.stream) >= 0) x.have_snap = true;
}

/* When recording, each of the three calls becomes its own tape step and is re-run at every play:
 * its stream work and rides are issued afresh, not recorded. */
int Ctx::xp_predict(const RadPrefetchNext* nx, rad_buf h, int64_t r0, int64_t rows, int64_t n_embd,
                    const RadPrefetchScore* score) {
    /* Too wide to predict; keep the tape free of an empty step. */
    if (!xp_ || !nx || rows <= 0 || rows > xp_->max_rows) return RAD_OK;
    const RadPrefetchScore sc = score ? *score : RadPrefetchScore{};
    if (!rec_) return xp_predict_run(*nx, h, r0, rows, n_embd, sc);
    TapeXp p;
    p.next = *nx;
    p.sc = sc;
    p.h = h;
    p.r0 = r0;
    p.rows = rows;
    p.n_embd = n_embd;
    TapeStep st;
    st.kind = kTapeXp;
    st.a = (int32_t)rec_->xp.size();
    rec_->xp.push_back(p);
    return tape_host(st, [&] { return xp_predict_run(*nx, h, r0, rows, n_embd, sc); });
}

int Ctx::xp_mark() {
    if (!xp_) return RAD_OK;
    if (!rec_) return xp_mark_run();
    TapeStep st;
    st.kind = kTapeXpMark;
    return tape_host(st, [&] { return xp_mark_run(); });
}

int Ctx::xp_step(int layer) {
    if (!xp_) return RAD_OK;
    if (!rec_) return xp_step_run(layer);
    TapeStep st;
    st.kind = kTapeXpStep;
    st.a = layer;
    return tape_host(st, [&] { return xp_step_run(layer); });
}

int Ctx::xp_predict_run(const RadPrefetchNext& nx, rad_buf h, int64_t r0, int64_t rows, int64_t n_embd,
                        const RadPrefetchScore& sc) {
    XpState& x = *xp_;
    const int layer = nx.layer;
    /* tp8 loop D156 (fn4 pp_xo_skip bit 2, lever XSK): predict nothing for the next layer -- no xp_logits / xp_plan, no list; the
     * next xp_step only restores what an earlier prediction patched (rule A) */
    if (fn4::pp_xo_skip() & 2) return RAD_OK;
    /* The first form (xp_logits) is a softmax router's bf16 projection at <= 4096 columns and <= kXpRows
     * rows, as before; a scored router (rad_expert_prefetch_scored), an f32 projection, a wider input or a
     * wider pass takes the wide form (xp_logits2: <= 8192 columns, <= kXpMaxRows rows). */
    const bool first = sc.score == 0 && !sc.router_f32 && !sc.correction && n_embd <= 4096 && rows <= kXpRows;
    const int64_t max_embd = first ? 4096 : 8192;
    if (rows <= 0 || rows > x.max_rows || nx.top_k <= 0 || nx.top_k > kXpMaxK || nx.n_expert <= 0 ||
        nx.n_expert > kXpMaxNe || nx.n_parts <= 0 || nx.n_parts > kXpParts || !nx.parts || n_embd % 256 ||
        n_embd > max_embd || sc.score < 0 || sc.score > 2 || layer < 0 || layer >= (int)x.layers.size()) {
        /* Said once a rank (lever VA "xpoff"): a router input this predictor never takes means the
         * prefetch copies nothing for the model, and its ring is VRAM the slab could hold. */
        if ((n_embd % 256 || n_embd > max_embd) && !x.said_width) {
            x.said_width = true;
            RAD_INFO("rank %d: expert prefetch: the router input is %lld columns, which the predictor does not "
                     "take (a multiple of 256, at most %lld%s): it copies nothing for this model "
                     "(RADIANCE_XPREFETCH=0 returns its ring to the slab)", rank_, (long long)n_embd,
                     (long long)max_embd, first ? "; a scored router reaches 8192" : "");
        }
        return RAD_OK;
    }
    XpLayer& L = x.layers[(size_t)layer];
    if (!L.bound) {
        L.next = nx;
        if (!xp_bind(L, layer)) return RAD_OK;
    }
    const void* w = weight_ptr(nx.router);
    const char* hb = (const char*)buf_ptr(h);
    if (!w || !hb) return RAD_OK;
    const float* bias = sc.correction ? (const float*)weight_ptr(sc.correction) : nullptr;
    if (sc.correction && !bias) return RAD_OK;
    const RadStream cs = cur_stream();
    /* A new pass waits for the prefetch stream's work from the last pass, so that stream is never a
     * pass behind: the records and mailboxes a request reuses are three layers old. */
    if (layer <= x.last_layer) {
        if (x.tail_live) {
            RAD_TRY(rad_event_record(x.tail, x.stream));
            RAD_TRY(rad_event_wait(cs, x.tail));
            x.tail_live = false;
        }
        ++x.passes;
    }
    x.last_layer = layer;
    if (x.passes < x.rest_until) return RAD_OK;
    /* The router input is read in place, riding behind the next compute dispatch (the router, which
     * reads it) rather than via a barrier packet between two kernels. */
    void* rt = nullptr;
    if (rad_ride(cs, &rt) == RAD_OK) {
        RAD_TRY(rad_ride_wait(x.stream, rt));
    } else {
        RAD_TRY(rad_event_record(x.sync, cs));
        RAD_TRY(rad_event_wait(x.stream, x.sync));
    }
    /* An earlier request still waiting for its mark is sent now, unmarked. */
    if (x.pend.valid) {
        {
            std::lock_guard<std::mutex> lk(x.mu);
            x.q.push_back(x.pend);
        }
        x.cv.notify_one();
        x.pend.valid = false;
    }
    const int g = layer % kXpGroups;
    const uint32_t seq = ++x.seq[g];
    const uint16_t* hg = (const uint16_t*)(hb + r0 * n_embd * 2);
    float* lg = x.logits + (size_t)g * kXpMaxRows * kXpMaxNe;
    const int32_t* cnt = route_n_expert_ > 0 && nx.n_expert <= route_n_expert_
                             ? route_dev_ + (int64_t)layer * route_n_expert_ : nullptr;
    const uint64_t ring = (uint64_t)(uintptr_t)(x.ring + (size_t)g * x.nslots * x.slot);
    const int lrc = first ? rad_xp_logits_launch(hg, (const uint16_t*)w, lg, (uint32_t)rows, (uint32_t)n_embd,
                                                 (uint32_t)nx.n_expert, (void*)x.stream)
                          : rad_xp_logits2_launch(hg, w, sc.router_f32 ? 1 : 0, lg, (uint32_t)rows, (uint32_t)n_embd,
                                                  (uint32_t)nx.n_expert, (void*)x.stream);
    if (lrc ||
        rad_xp_plan_launch(lg, (uint32_t)rows, (uint32_t)nx.n_expert, (uint32_t)nx.top_k, (void** const*)L.map,
                           L.place, cnt, x.pools, ring, x.slot, x.rec + (size_t)g * kXpSlotsMax, x.nrec + g,
                           (XpBox*)rad_dev_device_ptr(x.box + g), seq, x.stats, sc.score, bias, x.nslots,
                           (void*)x.stream))
        return RAD_E_DEVICE;
    x.tail_live = true;
    if (++x.calls % kXpWindow == 0) xp_judge(x);
    x.pend.g = g;
    x.pend.seq = seq;
    x.pend.mark = nullptr;
    x.pend.ms = nullptr;
    x.pend.valid = true;
    L.want = true;
    L.g = g;
    L.seq = seq;
    return RAD_OK;
}

int Ctx::xp_mark_run() {
    XpState& x = *xp_;
    if (!x.pend.valid) return RAD_OK;
    /* Refused only while another ride waits on the stream; the list then starts unmarked. */
    void* mark = nullptr;
    if (rad_ride(cur_stream(), &mark) == RAD_OK) {
        x.pend.mark = mark;
        x.pend.ms = cur_stream();
    }
    {
        std::lock_guard<std::mutex> lk(x.mu);
        x.q.push_back(x.pend);
    }
    x.cv.notify_one();
    x.pend.valid = false;
    return RAD_OK;
}

int Ctx::xp_step_run(int layer) {
    XpState& x = *xp_;
    XpLayer* L = layer >= 0 && (size_t)layer < x.layers.size() ? &x.layers[(size_t)layer] : nullptr;
    const bool patch = L && L->want;
    if (!patch && x.restore_g < 0) return RAD_OK;
    const XpRec* rrec = x.restore_g >= 0 ? x.rec + (size_t)x.restore_g * kXpSlotsMax : nullptr;
    const int32_t* rn = x.restore_g >= 0 ? x.nrec + x.restore_g : nullptr;
    const XpRec* prec = patch ? x.rec + (size_t)L->g * kXpSlotsMax : nullptr;
    const int32_t* pn = patch ? x.nrec + L->g : nullptr;
    const uint32_t* done = patch ? (const uint32_t*)rad_dev_device_ptr(x.done + (size_t)L->g * kXpSlotsMax) : nullptr;
    if (rad_xp_step_launch(rrec, rn, prec, pn, done, patch ? L->seq : 0, (void*)cur_stream())) return RAD_E_DEVICE;
    x.restore_g = patch ? L->g : -1;
    if (L) L->want = false;
    return RAD_OK;
}

/* ---- lever XO: a routed layer's own pooled experts, staged inside the layer (rad_expert_stage). ---------------- */
int Ctx::xo_stage(const RadPrefetchNext* nx, rad_buf counts) {
    /* Lane 0 only: the staging patches the layer's shared weight tables, so a layer issued on the second lane (a piece that
     * can run beside lane 0) is left as before. */
    if (!xp_ || !nx || xp_->xo_n <= 0 || !counts || lane_ != 0) return 0;
    if (!rec_) return xo_stage_run(*nx, counts);
    TapeXp p;
    p.next = *nx;
    p.counts = counts;
    TapeStep st;
    st.kind = kTapeXo;
    st.a = (int32_t)rec_->xp.size();
    rec_->xp.push_back(p);
    int got = 0;
    const int rc = tape_host(st, [&] {
        got = xo_stage_run(*nx, counts);
        return got < 0 ? got : RAD_OK;
    });
    return rc < 0 ? rc : got;
}

int Ctx::xo_split(int layer, int part) {
    if (!xp_ || xp_->xo_n <= 0) return RAD_OK;
    if (!rec_) return xo_split_run(layer, part);
    TapeStep st;
    st.kind = kTapeXoSplit;
    st.a = layer;
    st.b = part;
    return tape_host(st, [&] { return xo_split_run(layer, part); });
}

int Ctx::xo_stage_run(const RadPrefetchNext& nx, rad_buf counts) {
    XpState& x = *xp_;
    const int layer = nx.layer;
    x.xo_layer = -1;
    /* tp8 loop D156 (fn4 pp_xo_skip bit 1, lever XSK): stage nothing -- no xo_begin, no list for the serve thread; the layer's
     * splits key on xo_layer (-1), so they launch nothing and its pooled units are read in place (rule A) */
    if (fn4::pp_xo_skip() & 1) return 0;
    if (nx.n_expert <= 0 || nx.n_expert > kXpMaxNe || nx.n_parts <= 0 || nx.n_parts > kXpParts || !nx.parts || layer < 0 ||
        layer >= (int)x.layers.size())
        return 0;
    XpLayer& L = x.layers[(size_t)layer];
    if (!L.bound) {
        L.next = nx;
        if (!xp_bind(L, layer)) return 0;
    }
    const int32_t* cnt = (const int32_t*)buf_ptr(counts);
    if (!cnt) return 0;
    /* A copy still in flight from the last layer's request is harmless (its done word only names its own request), but a
     * queue far behind means the copies would land after the GEMMs: the request is then dropped by the serve thread. */
    const uint32_t seq = ++x.sseq;
    if (rad_xo_begin_launch(cnt, L.place, (uint32_t)nx.n_expert, (void** const*)L.map, x.pools,
                            (uint64_t)(uintptr_t)x.sring, x.slot, x.srec, x.snrec,
                            (XpBox*)rad_dev_device_ptr(x.sbox), seq, x.xo_n, x.sidx, x.ssaved, x.scls, x.xstats,
                            (fn4::pp_xo_skip() & 4) ? kXoCutAlign : 0, (void*)cur_stream()))   /* tp8 loop D158: bit 4 */
        return RAD_E_DEVICE;
    if (!x.xo_dev) {   /* lever XOD: the bound card's MXF launches copy the plan themselves */
        {
            XpReq r;
            r.g = 0;
            r.seq = seq;
            r.valid = true;
            r.stage = true;
            std::lock_guard<std::mutex> lk(x.mu);
            x.q.push_back(r);
        }
        x.cv.notify_one();
    }
    x.xo_layer = layer;
    x.xo_ne = (uint32_t)nx.n_expert;
    if (x.log_windows && ++x.xo_calls % kXpWindow == 0 &&
        rad_memcpy_async(x.xstats_h, x.xstats, sizeof(XoStats), x.stream) >= 0) {
        /* stats_h lags: the copy lands with the side stream's next sync; what it says is one window old */
        const volatile XoStats* h = x.xstats_h;
        RAD_INFO("rank %d: in-layer expert staging window: %u routed pooled units, %u planned, gate_up landed in time %u "
                 "(%.1f%%), down %u (%.1f%%), %lld dropped behind a slow queue", rank_, h->routed, h->planned, h->landed,
                 h->routed ? 100.0 * h->landed / h->routed : 0.0, h->landed_dn, h->routed ? 100.0 * h->landed_dn / h->routed : 0.0,
                 (long long)x.dropped.load());
    }
    return 1;
}

int Ctx::xo_split_run(int layer, int part) {
    XpState& x = *xp_;
    if (x.xo_layer < 0 || layer != x.xo_layer || part < 1 || part > 3) return RAD_OK;
    XpLayer& L = x.layers[(size_t)layer];
    const RadStream cs = cur_stream();
    if (part == 1 || part == 2) {   /* 1: before the pooled gate_up; 2: before the pooled down */
        if (rad_xo_mid_launch((void** const*)L.map, x.xo_ne, x.srec, (const uint32_t*)rad_dev_device_ptr(x.sdone), x.sseq,
                              x.sidx, x.ssaved, x.scls, x.xstats, part == 2 ? 1 : 0, (void*)cs))
            return RAD_E_DEVICE;
        return RAD_OK;
    }
    if (rad_xo_end_launch((void** const*)L.map, x.xo_ne, x.srec, x.sidx, x.ssaved, x.scls, (void*)cs)) return RAD_E_DEVICE;
    x.xo_layer = -1;
    return RAD_OK;
}

}  /* namespace rad */
