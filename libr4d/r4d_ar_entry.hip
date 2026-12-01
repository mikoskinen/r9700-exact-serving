/* The all-reduce shims, and the init/fini they need.
 *
 * init/fini exist in the ABI for this (spec §2.1): libr4d's all-reduces handshake through peer
 * signal buffers and a scratch region that must be allocated on every rank, published to every
 * other rank and made peer-accessible before the first launch. That allocates, synchronises and
 * needs every rank, so it cannot run on the step path.
 *
 * No IPC handles: radiance runs one process with a thread per rank sharing an address space
 * (spec §1). Once hipDeviceEnablePeerAccess has run, a device pointer from rank 0's card is valid
 * on rank 1's card (unified virtual addressing), so the exchange is a pointer written to a shared
 * array plus a barrier (`r4d_ar_ipc_enable_peer`). This avoids handle marshalling and
 * hipIpcOpenMemHandle, which maps a second VA range for the same pages and must be closed in order
 * at shutdown.
 *
 * The barrier assumes every rank runs the same declare: rad_arch_declare runs once per rank with
 * the same plugin and model, so the Nth all-reduce instance is the Nth on every rank and the
 * rendezvous is keyed on arrival order alone. A rank declaring a different graph fails at startup
 * with a 60-second timeout and a named error.
 */

#include "r4d_chain.h"
#include "r4d_ar_wide_chain.h"
#include "r4d_args.h"
#include "r4d_ar_gather_admit.h"
#include "r4d.h"
#include "r4d_ar_shards.h"
#include "r4d_ar_links.h"
#include "r4d_ar_coded.h"   /* qwen-amd lever CWE: r4d_arc_region_bytes (the staging size) */
#include "r4d_ar_arc.h"     /* lever ARC (ds41-int10): the coded wire at overlap 0, fn4 ds41_arcoded */

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <vector>
#include <chrono>
#include <dlfcn.h>
#include <hip/hip_runtime.h>

/* fn4 SDMA-AR (r4d_ar_sdma.hip): the exact collectives with the peer bytes on the copy engines. */
extern "C" {
void* r4d_sdma_ar_create(int world, int rank, int dev, int engine, long long max_numel, int scr_mode, char* why, int cap);
void  r4d_sdma_ar_destroy(void* p);
int   r4d_sdma_ar_launch_tab(void* p, const void* in, void* out, long long numel, const long long* tab, int mode,
                             hipStream_t st);
int   r4d_sdma_untaped_ok(void);
}

/* fn4 SDMA-AR (12.11.2026; RADIANCE_FN4_AR_SDMA, rad_fn4_switch("ar_sdma")): 1 = a prefill piece's collectives at
 * `overlap` 1 -- the lane all-reduce (ar_twoshot_4rank_exact_lane: the coded / plain CU two-shot otherwise) and SP's raw
 * reduce_scatter_rows / all_gather_rows -- move their peer bytes on each card's SDMA engine; the compute units only
 * fold (the same fp32 ascending-rank sum, the same rounding) and copy the gathered shards out of the scratch: the same
 * bytes, with the CUs left to the compute beside them (sdma1 12.11.: a VRAM-bound kernel stream lost 162-199 us an
 * all-reduce at 10.5 MB against 486 us beside the CU xpush two-shot). Declared by setting the variable (0 or 1, its
 * start value): build() then gives every four-rank P2P bf16 instance whose bound lies in [sdma_min, R4D_SDMA_CAP_MB] a
 * copy-engine context (collective; ~4x the bound's bytes of fine-grained scratch a card). Messages under sdma_min
 * (R4D_SDMA_MIN_ELEMS, 1048576: above every decode and verify height) keep the CU forms. A pass recording a tape
 * cannot replay copy-engine lists, so such a pass's tape is refused (rad_tape_refuse, core/device/aql.cpp) and the pass
 * stays live: every rank always takes the same path. -1 until the environment is read; a launch parameter `sdma`
 * overrides the switch (r4d_selftest --sdmaeng4). */
static std::atomic<int> g_ar_sdma{-1};
static int sdma_declared() {
    const char* e = std::getenv("RADIANCE_FN4_AR_SDMA");
    return e && *e ? 1 : 0;
}
static int ar_sdma_switch() {
    int v = g_ar_sdma.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_AR_SDMA");
        const int on = (e && *e && std::atoi(e) > 0) ? 1 : 0;
        int want = -1;
        g_ar_sdma.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_ar_sdma.load(std::memory_order_relaxed);
    }
    return v;
}
extern "C" int r4d_ar_sdma_set(int on) {
    if (on < 0 || on > 1) return -1;
    if (on && !sdma_declared()) return -1;   /* no context was built: declare with RADIANCE_FN4_AR_SDMA */
    g_ar_sdma.store(on, std::memory_order_relaxed);
    return 1;
}
static long long sdma_min() {
    static const long long m = [] {
        const char* e = std::getenv("R4D_SDMA_MIN_ELEMS");
        const long long v = e && *e ? std::atoll(e) : 0;
        return v > 0 ? v : 1048576LL;
    }();
    return m;
}
static long long sdma_cap_bytes() {
    static const long long m = [] {
        const char* e = std::getenv("R4D_SDMA_CAP_MB");
        const long long v = e && *e ? std::atoll(e) : 0;
        return (v > 0 ? v : 32LL) << 20;
    }();
    return m;
}
/* Whether a copy-engine launch may run now: the core's rad_tape_refuse (an open tape is marked unplayable, so the pass
 * stays live on every rank), or no tapes in this process at all (r4d_selftest). Without either, never. */
static int sdma_tape_ok() {
    using RefuseFn = int (*)(const char*);
    static RefuseFn refuse = [] { return (RefuseFn)dlsym(RTLD_DEFAULT, "rad_tape_refuse"); }();
    if (refuse) { refuse("fn4 SDMA all-reduce: copy-engine lists a tape cannot replay"); return 1; }
    if (r4d_sdma_untaped_ok()) return 1;
    static std::once_flag said;
    std::call_once(said, [] {
        std::fprintf(stderr, "[r4d] fn4 SDMA-AR: this engine exports no rad_tape_refuse, so the copy-engine path "
                             "stays off (the CU collectives serve)\n");
    });
    return 0;
}

static_assert(R4D_AR_TWOSHOT_WIDE_MAX_ELEMS == 268435456,
              "r4d_rows.cpp restates this bound; libr4d changed it");
static_assert(R4D_MAX_RANKS == 8, "the 8-rank entry point names exactly seven peers");

/* ------------------------------------------------------------------ throw conversion
 *
 * The all-reduce entry points throw; the ABI returns error codes, so every call is wrapped. The
 * shim pre-checks everything the entry points throw about, so an escaping throw is a library or
 * device fault: it becomes RAD_E_DEVICE and is printed once. */
static int r4d_caught(const char* who, const char* what) {
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "[r4d] %s threw: %s\n", who, what ? what : "(null)");
    }
    return RAD_E_DEVICE;
}

#define R4D_TRY(who, ...)                                                       \
    do {                                                                        \
        try { __VA_ARGS__; }                                                    \
        catch (const std::exception& e_) { return r4d_caught(who, e_.what()); } \
        catch (...) { return r4d_caught(who, "unknown exception"); }            \
    } while (0)

/* ------------------------------------------------------------------ the rendezvous */

namespace {

struct Rendezvous {
    std::mutex              m;
    std::condition_variable cv;
    int  arrived = 0;
    int  epoch   = 0;
    long scratch[R4D_MAX_RANKS] = { 0 };
    long flags  [R4D_MAX_RANKS] = { 0 };
    long seq    [R4D_MAX_RANKS] = { 0 };
    int  dev    [R4D_MAX_RANKS] = { 0 };
    /* Each rank's card's link, which the eight-rank two-shot's weights are derived from. */
    R4DArLink ar8_link[R4D_MAX_RANKS];
    int  failed = 0;
};

Rendezvous g_rv;

/* Sense-reversing barrier on a monotone epoch, so a rank that wakes and re-enters for the next
 * instance cannot be counted twice. The timeout is not recovery; it turns a startup deadlock into
 * a named error instead of a silent hang. */
int rv_barrier(int world) {
    std::unique_lock<std::mutex> lk(g_rv.m);
    const int e = g_rv.epoch;
    if (++g_rv.arrived == world) {
        g_rv.arrived = 0;
        g_rv.epoch++;
        g_rv.cv.notify_all();
        return RAD_OK;
    }
    const bool ok = g_rv.cv.wait_for(lk, std::chrono::seconds(60),
                                     [&] { return g_rv.epoch != e; });
    return ok ? RAD_OK : RAD_E_STATE;
}

/* qwen-amd profiling (01.12.2026): SAMPLED per-phase stamps of the SP rows' raw reduce-scatter / all-gather IN THE ENGINE -- the
 * selftest's --timeline is one traced launch (GO27: raw RS 520-570 us there vs 347 us a launch in steady state), so the kernels' own
 * block stamps (start, push done = the handshake's arrive, the flag seen, end: r4d_ar_tl_stamp) are taken here on every Nth launch of
 * an instance that carries the sample flag (ar_fence bit 9 = 512 -> acq bit 10, kernels ignore it) into a host-mapped ring, and each
 * completed sample is written as one line by the launching thread at a later sample (no thread of its own, line-buffered):
 *   SPTL <rank> <RS|AG> rows <n> nb <blocks> k <launch> push <us> wait <us> fold <us> total <us>   (push = start -> the last block's
 *   arrive; wait = -> the last block's flag; fold = -> the last block's end; the card's wall clock).
 * Declared by R4D_SP_TL=<N> at start (every Nth flagged launch of an instance; four-rank P2P instances), R4D_SP_TL_OUT=<pattern %d =
 * rank> (default /tmp/sptl-r%d.txt). Timing only: the stamps are one store a block a phase on a sampled launch. */
struct SpTl {
    std::mutex m;
    int every = 0, rank = 0;
    static constexpr int kSlots = 64;
    long long cnt = 0, k = 0;
    long long* host = nullptr;
    long long* dev = nullptr;
    int op[kSlots] = {0}, nb[kSlots] = {0};
    long rows[kSlots] = {0};
    long long launch[kSlots] = {0};
    bool pending[kSlots] = {false};
    FILE* f = nullptr;
    double us_tick = 0.01;
};
static constexpr size_t kSpTlSlotWords = (size_t)R4D_AR_TL_BLOCKS * R4D_AR_TL_WORDS;
static void sptl_flush(SpTl* t, int j, bool force) {
    if (!t->pending[j]) return;
    const long long* v = t->host + (size_t)j * kSpTlSlotWords;
    const int nb = t->nb[j];
    long long t0 = -1, arr = -1, rel = -1, end = -1;
    for (int b = 0; b < nb; ++b) {
        const long long* w = v + (size_t)b * R4D_AR_TL_WORDS;
        if (w[0] < 0 || w[1] < 0 || w[2] < 0 || w[3] < 0) { if (!force) return; t->pending[j] = false; return; }
        t0 = t0 < 0 || w[0] < t0 ? w[0] : t0;
        arr = w[1] > arr ? w[1] : arr; rel = w[2] > rel ? w[2] : rel; end = w[3] > end ? w[3] : end;
    }
    if (t->f && nb > 0)
        std::fprintf(t->f, "SPTL %d %s rows %ld nb %d k %lld push %.1f wait %.1f fold %.1f total %.1f\n", t->rank,
                     t->op[j] == 3 ? "RS" : "AG", t->rows[j], nb, t->launch[j], (arr - t0) * t->us_tick, (rel - arr) * t->us_tick,
                     (end - rel) * t->us_tick, (end - t0) * t->us_tick);
    t->pending[j] = false;
}
/* a sampled launch's stamp buffer (device view), or 0 */
static long sptl_take(SpTl* t, int op, long rows, int nb) {
    std::lock_guard<std::mutex> lk(t->m);
    if (++t->cnt % t->every) return 0;
    for (int i = 0; i < SpTl::kSlots; ++i) sptl_flush(t, i, false);
    const int j = (int)(t->k++ % SpTl::kSlots);
    if (t->pending[j]) return 0;   /* still in flight: skip this sample */
    if (nb > R4D_AR_TL_BLOCKS) return 0;
    std::memset(t->host + (size_t)j * kSpTlSlotWords, 0xFF, kSpTlSlotWords * sizeof(long long));
    t->op[j] = op; t->rows[j] = rows; t->nb[j] = nb; t->launch[j] = t->cnt; t->pending[j] = true;
    return (long)(uintptr_t)(t->dev + (size_t)j * kSpTlSlotWords);
}

/* One resolved instance's view of the world: its own buffers and its peers', the latter in
 * ascending global rank with this rank removed (the order libr4d's wide entry points take). */
struct ArInst {
    int  rank = 0, world = 0;
    long my_scratch = 0, my_flags = 0, my_seq = 0, locpack = 0;
    /* A 2-rank host-mailbox instance's VRAM mirror of its slots, 0 otherwise (r4d_ar_seq.h). */
    long my_stage = 0;
    /* qwen-amd lever CWE: the coded reduce-scatter's local staging (three coded regions of the longest shard), coarse-grained,
     * allocated only where RADIANCE_FN4_AR_CWE is set at start (a four-rank bf16 P2P instance); 0 = the form never applies */
    long cwe_stage = 0, cwe_stage_bytes = 0;
    /* qwen-amd profiling: the SP rows' sampled per-phase stamps (R4D_SP_TL at start; see sptl_take), nullptr = off */
    struct SpTl* sptl = nullptr;
    long peer_scratch[R4D_MAX_PEERS] = { 0 };
    long peer_flags  [R4D_MAX_PEERS] = { 0 };
    long slot_bytes = 0;      /* per-slot capacity, 16-byte aligned                  */
    long slot16     = 0;      /* the same in 16-byte words                           */
    long max_numel  = 0;      /* the declared bound the sizing was computed from     */
    int  esize      = 2;
    int  dtype      = 0;      /* libr4d code: 0 bf16, 1 fp16, 2 fp32                 */
    int  max_blocks = 0;      /* what the flag array was sized for; a hard bound      */
    /* Block count a launch may use: a tuning, unlike the max_blocks capacity. Each block drives its
     * own flag handshake, so more blocks help only until the link saturates, then add round trips
     * (at a 2048-token chunk the capacity allows 936 blocks; 24 is used). */
    int  nb_cap     = 0;
    /* Exchange buffers: 0 in each rank's VRAM, written by peers over P2P; 1 in pinned host memory
     * each card reaches over its own link (see build). */
    int  host       = 0;
    long gate_ctr   = 0;      /* the blocks that have seen their peer's bytes land (r4d_ar_seq.h) */
    /* The eight-rank two-shot's per-rank shard weights (r4d_ar_shards.h), fixed at build so the
     * scratch was sized for them and a recorded launch keeps its table. */
    int  shard_weighted = 0;
    int  shard_w[R4D_MAX_RANKS] = { 0 };
    /* Its piece count, 0 for the size rule (r4d_ar8_auto_pieces); a launch's `pieces` parameter
     * overrides it. */
    int  pieces = 0;
    /* Messages under these sizes (elements) run even and in one piece, whatever is configured. */
    long long weights_min = R4D_AR8_MIN_ELEMS_DEFAULT;
    long long pieces_min  = R4D_AR8_MIN_ELEMS_DEFAULT;
    /* fn4 SDMA-AR: the copy-engine context (r4d_ar_sdma.hip), or null (see g_ar_sdma). */
    void* sdma = nullptr;
};

/* A parameter that may be declared as a range: init gets one band's frozen geometry, and buffers
 * are sized for the band's upper bound. */
long long pgeti_hi(const RadParam* p, int n_p, const char* k, long long dflt) {
    if (!p || !k) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (std::strcmp(p[i].key, k) != 0) continue;
        if (p[i].kind == RAD_P_INT)   return p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return p[i].ihi;
    }
    return dflt;
}

long align16(long v) { return (v + 15) & ~15L; }

/* The eight-rank two-shot's settings for the next build: the engine's defaults unless
 * r4d_ar8_test_settings set others. */
std::mutex     g_ar8_m;
R4DAr8Settings g_ar8;

R4DAr8Settings ar8_settings() {
    std::lock_guard<std::mutex> lk(g_ar8_m);
    return g_ar8;
}

/* This rank's card's slowest PCIe hop, from sysfs by the runtime's bus id. */
bool ar8_own_link(R4DArLink* l) {
    int dev = 0;
    char bus[64] = { 0 };
    if (hipGetDevice(&dev) != hipSuccess ||
        hipDeviceGetPCIBusId(bus, (int)sizeof bus, dev) != hipSuccess)
        return false;
    unsigned dom = 0, b = 0, d = 0, f = 0;
    if (std::sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &f) != 4) return false;
    char bdf[32];
    std::snprintf(bdf, sizeof bdf, "%04x:%02x:%02x.%x", dom, b, d, f);
    return r4d_ar_link_bottleneck("", bdf, l);
}

/* The eight-rank two-shot's choice for one message, a function of its size and the instance
 * alone: a recorded launch keeps the table and piece count it was recorded with, and replays of
 * the same size agree with it. */
const int* ar8_weights_for(const ArInst* in, long numel) {
    return in->shard_weighted && numel >= in->weights_min ? in->shard_w : nullptr;
}
long long ar8_pieces_for(const ArInst* in, long numel, long long asked) {
    if (numel < in->pieces_min) return 1;
    return asked > 0 ? asked : r4d_ar8_auto_pieces(numel);
}

/* The eight-rank two-shot's settings, fixed before anything is sized: each rank publishes its own
 * card's link, and after one barrier every rank derives the same weights from the same eight
 * entries. */
int ar8_settle(ArInst* in, int rank, int world) {
    static std::once_flag said_links, said_unknown, said_set;
    const R4DAr8Settings set = ar8_settings();
    R4DArLink own;
    if (set.weights == R4D_AR8_WEIGHTS_AUTO && !ar8_own_link(&own)) own = R4DArLink();
    {
        std::lock_guard<std::mutex> lk(g_rv.m);
        g_rv.ar8_link[rank] = own;
    }
    const int rc = rv_barrier(world);
    if (rc != RAD_OK) return rc;

    const R4DArLink* all = g_rv.ar8_link;
    in->pieces = set.pieces;
    in->weights_min = set.weights_min;
    in->pieces_min = set.pieces_min;

    int w[R4D_MAX_RANKS] = { 0 };
    if (set.weights == R4D_AR8_WEIGHTS_SET) {
        std::memcpy(w, set.w, sizeof(set.w));
        std::call_once(said_set, [&w] {
            std::fprintf(stderr, "[r4d] eight-rank two-shot shards weighted "
                         "%d,%d,%d,%d,%d,%d,%d,%d (r4d_ar8_test_settings)\n", w[0], w[1], w[2],
                         w[3], w[4], w[5], w[6], w[7]);
        });
    } else if (set.weights == R4D_AR8_WEIGHTS_AUTO) {
        double gbs[R4D_MAX_RANKS] = { 0 };
        for (int r = 0; r < world; ++r) gbs[r] = r4d_ar_link_gbs(all[r]);
        if (!r4d_ar_weights_from_rates(gbs, world, w)) {
            std::call_once(said_unknown, [all, world] {
                std::string who;
                for (int r = 0; r < world; ++r)
                    if (r4d_ar_link_gbs(all[r]) <= 0.0) who += " " + std::to_string(r);
                std::fprintf(stderr, "[r4d] eight-rank two-shot: no PCIe link speed in sysfs for "
                             "rank%s; shards stay even\n", who.c_str());
            });
            return RAD_OK;
        }
        std::call_once(said_links, [all, world, &w] {
            std::string l;
            for (int r = 0; r < world; ++r) {
                char one[96];
                std::snprintf(one, sizeof one, "%s r%d %.1f GT/s x%d %.1f GB/s w%d",
                              r ? "," : "", r, all[r].gts, all[r].width,
                              r4d_ar_link_gbs(all[r]), w[r]);
                l += one;
            }
            std::fprintf(stderr, "[r4d] eight-rank two-shot shard weights from the slowest PCIe "
                         "hop of each card:%s\n", l.c_str());
        });
        bool same = true;
        for (int r = 1; r < world; ++r) same = same && w[r] == w[0];
        if (same) return RAD_OK;   /* equal links: the even split, on the unweighted path */
    } else {
        return RAD_OK;
    }
    in->shard_weighted = 1;
    std::memcpy(in->shard_w, w, sizeof(in->shard_w));
    return RAD_OK;
}

/* Sequence counter allocation in words: 2 * nbw (r4d_ar_seq.h), then r4d_ar_link_landed's block
 * counter, padded to a cache line. */
long kSeqWords(long nbw) { return 2L * nbw + 32; }

/* Build the world. `max_numel` is the largest message any launch on this instance carries.
 *
 * One sizing rule for the whole family: a slot holds a full message. The one-shots need exactly
 * that; the two-shot's two regions (2 * message / world_size) and the tiered-int8 wire's two
 * images (2 * ceil(shard/32) * 38 bytes) are smaller. RadInitFn is not told which row resolved,
 * so sizing for the maximum avoids reconstructing which kernel this instance serves. The one
 * exception is a weighted eight-rank two-shot whose largest weight is over half the sum: its two
 * regions of the longest shard outgrow a message, and the slot grows to hold them.
 *
 * Cost: at a 4096-token chunk on a 5120-wide residual, 40 MiB a slot and 80 MiB for the pair. One
 * set serves every op with the same (rank, world, dtype, bound); see the cache below. */
int build(ArInst* in, int rank, int world, long long max_numel, int dtype_code, int host) {
    if (world < 2 || world > R4D_MAX_RANKS) return RAD_E_SHAPE;
    if (rank < 0 || rank >= world) return RAD_E_INVAL;
    if (max_numel <= 0) return RAD_E_INVAL;

    in->rank = rank;
    in->world = world;
    in->host = host;
    in->dtype = dtype_code;
    in->esize = r4d_ar_esize(dtype_code);
    in->max_numel = (long)max_numel;
    in->slot_bytes = align16((long)max_numel * in->esize);
    in->slot16 = in->slot_bytes / 16;
    if (world == 8) {
        const int rc8 = ar8_settle(in, rank, world);
        if (rc8 != RAD_OK) return rc8;
    }
    if (in->shard_weighted) {
        const long need16 =
            2 * r4d_ar_shard_max_bound((long)max_numel * in->esize / 16, 8, in->shard_w);
        /* Sized only if some message this instance carries is weighted. */
        if (max_numel >= in->weights_min && need16 > in->slot16) {
            in->slot16 = need16;
            in->slot_bytes = need16 * 16;
        }
    }

    int maxb = 0, nb_design = 0, max_peers = 0;
    if (world == 2) {
        maxb = r4d_ar_max_blocks();
    } else {
        r4d_ar_wide_dims(&maxb, &nb_design, &max_peers);
        if (world - 1 > max_peers) return RAD_E_SHAPE;
    }
    if (maxb <= 0) return RAD_E_DEVICE;
    in->max_blocks = maxb;
    /* R4D_AR_MAX_BLOCKS: a ceiling on every collective's block count, for two engines sharing one
     * set of cards. Each block of a collective spins until its twin on the peer card has pushed, and
     * a prefill-sized ar_rmsnorm_quant_fp8 launches up to 256 blocks of 16 waves, twice what an
     * R9700 holds. One engine survives that (both cards dispatch blocks in the same order, so the
     * lowest unfinished block is resident on both); two engines do not: one engine's spinning blocks
     * fill a card while their twins wait behind the other engine's kernel on the peer card, which
     * waits for a slot on the full card. Not capped: the hyper-connection gathers of the MoE paths
     * (r4d_ar_gather_hc_write without its inverse scratch, r4d_ar_hc_write_wht6), whose LDS table
     * needs a minimum block count, which may exceed the ceiling (dense models do not use them).
     * Two TP2 engines on two R9700s (Qwen3.8-27B and Gemma 3 27B) hung within a minute of
     * concurrent prefill; MES then failed to evict the queues and the failed reset froze the
     * host. Capped in both engines so that their spinners together cannot
     * fill a card, the cycle cannot close. The flag and counter arrays keep their full size (maxb);
     * only the launch counts shrink, and each element's sum is the same. Unset, nothing changes. */
    if (const char* e = std::getenv("R4D_AR_MAX_BLOCKS")) {
        const int cap = std::atoi(e);
        if (cap > 0 && cap < in->max_blocks) in->max_blocks = cap;
    }
    /* Launch ceilings: 24 at two ranks, the library's design count at width. The compressed
     * 2-rank wire uses up to 48, set at its own call site: it moves three eighths of the bytes, so
     * it needs more blocks to saturate the link. */
    in->nb_cap = (world == 2) ? 24 : (nb_design > 0 ? nb_design : maxb);
    if (in->nb_cap > in->max_blocks) in->nb_cap = in->max_blocks;

    /* Slots: one per (parity, source rank) at width; two at world 2, where there is one remote
     * writer. Flags: one word per (block, source rank) at width, one per block at world 2.
     * Sequence counters: a handshake and a parity word per block of capacity (r4d_ar_seq.h),
     * device-resident so a captured graph replays. */
    const int  nslots     = (world == 2) ? 2 : 2 * world;
    const long flag_words = (long)maxb * ((world == 2) ? 1 : world);

    char handle[R4D_AR_HANDLE_BYTES];
    int  hlen = 0;
    long sc = 0, fl = 0, sq = 0, lp = 0;
    int  dev = 0;

    /* Fine-grained: the peer writes the scratch and this rank reads it bypassing L2, so a
     * coarse-grained allocation could leave the peer's bytes in a cache this rank never
     * invalidates, and the launches run without an acquire fence. r4d_ar_ipc_alloc throws when it
     * cannot allocate fine-grained memory; there is no coarse fallback.
     *
     * Without peer access the scratch and flags move to pinned host memory and nothing else
     * changes: kernels touch other ranks only through those two, so no card addresses another's
     * VRAM. A message then crosses two links instead of one; only rows requiring device.p2p == 0
     * take this path (r4d_rows.cpp). Sequence counters stay in VRAM, since only their own rank
     * reads them, and coarse-grained: only this rank's kernels touch them, with device- and
     * agent-scope atomics, which then complete in L2 rather than past it -- the first returning
     * atomic of every launch (r4d_ar_seq_take) is on the push's path. */
    R4D_TRY("ar_ipc_alloc",
        if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
        if (host) {
            sc = r4d_ar_host_alloc((long)nslots * in->slot_bytes);
            fl = r4d_ar_host_alloc((flag_words + 2L * maxb) * 4);
        } else {
            sc = r4d_ar_ipc_alloc((long)nslots * in->slot_bytes, 1, handle, &hlen);
            fl = r4d_ar_ipc_alloc((flag_words + 2L * maxb) * 4, 1, handle, &hlen);
        }
        sq = r4d_ar_ipc_alloc(kSeqWords(maxb) * 4, 0, handle, &hlen));

    /* A host mailbox is read over the link past every cache, so the 2-rank kernels' push check
     * copies what it reads into this VRAM mirror for the reduce, crossing the link once
     * (r4d_ar_seq.h). Coarse-grained: only this rank's kernels touch it, each block its own words.
     * The wide family has no push check and reads its slots once. Host-memory slots free the same
     * VRAM over P2P, so the mirror keeps the footprint where the P2P instance has it. */
    long stg = 0;
    if (host && world == 2) {
        R4D_TRY("ar_ipc_alloc(stage)",
            stg = r4d_ar_ipc_alloc((long)nslots * in->slot_bytes, 0, handle, &hlen));
    }

    /* This rank's own packed copy, for the rotated 6-bit wire only: the reduce must fold exactly
     * the bytes it sent. The 6-bit payload is 3/8 of the bf16 message and the f32 scales 1/32 of
     * it, laid out from half the slot; a row padded to whole 512-element chunks
     * (ar_rmsnorm_quant_fp8) adds up to 7 groups' scales a row, so the scales get a sixteenth
     * (enough for any row of 512 or more) plus a page. ar_rmsnorm_quant checks the fit. */
    if (in->dtype != 2) {
        R4D_TRY("ar_ipc_alloc(locpack)",
            lp = r4d_ar_ipc_alloc(in->slot_bytes / 2 + in->slot_bytes / 16 + 4096, 0,
                                  handle, &hlen));
    }

    /* qwen-amd lever CWE: declared by RADIANCE_FN4_AR_CWE (any value but 0) -- three coded regions (r4d_arc_region_bytes) of a
     * shard of up to a quarter of the bound + a row's slack: ~1.31 x the bound's bytes, local and coarse-grained */
    if (world == 4 && !host && in->dtype == 0) {
        const char* ce = std::getenv("RADIANCE_FN4_AR_CWE");
        if (ce && *ce && std::strcmp(ce, "0") != 0) {
            const long slc = (long)max_numel / 32 + 4096;
            const long sb = 3L * (long)r4d_arc_region_bytes(slc);
            R4D_TRY("ar_ipc_alloc(cwe_stage)", in->cwe_stage = r4d_ar_ipc_alloc(sb, 0, handle, &hlen));
            in->cwe_stage_bytes = in->cwe_stage ? sb : 0;
        }
    }
    /* qwen-amd profiling: the SP rows' sampled stamps, declared by R4D_SP_TL=<N> */
    if (world == 4 && !host) {
        const char* te = std::getenv("R4D_SP_TL");
        const int every = te && *te ? std::atoi(te) : 0;
        if (every > 0) {
            SpTl* t = new SpTl();
            void* hp = nullptr;
            if (hipHostMalloc(&hp, SpTl::kSlots * kSpTlSlotWords * sizeof(long long), hipHostMallocMapped) == hipSuccess &&
                hipHostGetDevicePointer((void**)&t->dev, hp, 0) == hipSuccess) {
                t->host = (long long*)hp;
                t->every = every; t->rank = rank;
                int dev = 0, khz = 0;
                (void)hipGetDevice(&dev);
                if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) == hipSuccess && khz > 0) t->us_tick = 1000.0 / khz;
                const char* oe = std::getenv("R4D_SP_TL_OUT");
                char fn[512];
                std::snprintf(fn, sizeof fn, oe && *oe ? oe : "/tmp/sptl-r%d.txt", rank);
                t->f = std::fopen(fn, "a");
                if (t->f) setvbuf(t->f, nullptr, _IOLBF, 0);
                in->sptl = t;
            } else {
                if (hp) (void)hipHostFree(hp);
                delete t;
            }
        }
    }
    in->my_scratch = sc;
    in->my_flags   = fl;
    in->my_seq     = sq;
    in->locpack    = lp;
    in->my_stage   = stg;
    in->gate_ctr   = sq + 2L * maxb * 4;   /* the word after the sequence counters (r4d_ar_seq.h) */

    {
        std::lock_guard<std::mutex> lk(g_rv.m);
        g_rv.scratch[rank] = sc;
        g_rv.flags[rank]   = fl;
        g_rv.seq[rank]     = sq;
        g_rv.dev[rank]     = dev;
    }
    int rc = rv_barrier(world);
    if (rc != RAD_OK) return rc;

    /* Peer access is per context, so each rank enables its own, after the publish barrier where
     * peer device ordinals are known. A host can expose more HIP devices than ranks (e.g. an
     * integrated GPU), so the ordinal comes from the peer rather than the rank. A peer on this
     * rank's own card needs none (the runtime refuses to enable it): r4d_selftest runs eight ranks
     * on one card that way, each on its own stream. */
    int j = 0;
    for (int r = 0; r < world; ++r) {
        if (r == rank) continue;
        if (!g_rv.scratch[r] || !g_rv.flags[r]) return RAD_E_STATE;
        in->peer_scratch[j] = g_rv.scratch[r];
        in->peer_flags[j]   = g_rv.flags[r];
        ++j;
        if (!host && g_rv.dev[r] != dev)
            R4D_TRY("ar_ipc_enable_peer", r4d_ar_ipc_enable_peer((long)g_rv.dev[r]));
    }

    /* Second barrier: no rank may launch until every rank has enabled peer access, or the first
     * message would be pushed into a mapping the receiver has not opened. */
    rc = rv_barrier(world);
    if (rc != RAD_OK) return rc;

    /* fn4 SDMA-AR: the copy-engine context, collective (every rank's conditions are the same: the environment, the world,
     * the dtype and the bound). A failure leaves every rank without one; the CU forms then serve. */
    if (sdma_declared() && world == 4 && !host && dtype_code == 0 && max_numel >= sdma_min() &&
        max_numel * in->esize <= sdma_cap_bytes() && max_numel % 8 == 0) {
        const char* ee = std::getenv("R4D_SDMA_ENGINE");
        const int engine = ee && *ee ? std::atoi(ee) : 1;   /* the core's DMA lane has engine 0 */
        char why[256] = { 0 };
        in->sdma = r4d_sdma_ar_create(world, rank, dev, engine, max_numel, 1, why, (int)sizeof why);
        if (rank == 0)
            std::fprintf(stderr, in->sdma ? "[r4d] fn4 SDMA-AR: copy-engine context (engine %d) for messages of %lld to "
                                            "%lld elements%s\n"
                                          : "[r4d] fn4 SDMA-AR: no copy-engine context (engine %d, %lld..%lld elements): "
                                            "%s; the CU forms serve\n",
                         engine, sdma_min(), max_numel, in->sdma ? "" : why);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ one world, shared
 *
 * One instance per (rank, world, dtype, message bound), not per op. The core calls init per
 * resolved instance, and a 64-layer tensor-parallel model declares 128 identical all-reduces.
 * Scratch is sized by the largest message (at a 2048-token chunk on a 5120-wide residual, ~53 MiB
 * per instance), so per-op instances would cost 6.7 GiB a card. It comes from hipMalloc, outside
 * the VRAM budget, so over-allocation shows up as the KV cache or a prefill chunk failing to fit.
 *
 * Sharing is safe. Slots are double-buffered by the parity of the launch on this instance, and a
 * rank's all-reduces run on one stream in declared order, so all-reduce k+2 (the next user of k's
 * slot) cannot launch until k+1 completed, which needed the peer's k+1 flag, set only after the
 * peer's k kernel finished reading that slot. This needs the launch's parity, not a block's: ops
 * sharing an instance use different block counts (r4d_ar_seq.h).
 *
 * The rendezvous stays symmetric because every rank declares the same graph in the same order:
 * the Nth all-reduce misses the cache on every rank or on none. */
/* `set` (tp8 loop M6F, the core's second collective instance set): the geometry's `ar_set` parameter, 0 when absent --
 * the core inits a collective row a second time with ar_set 1 for passes issued on its second stream, so two passes in
 * flight on two streams never share a slot's parity or flags (the sharing argument above holds a stream at a time).
 * Every rank inits set 1 in the same declared order, so the rendezvous stays symmetric. */
struct CacheKey {
    int       rank, world, dtype;
    long long numel;
    int       host;
    int       set = 0;
    bool operator==(const CacheKey& o) const {
        return rank == o.rank && world == o.world && dtype == o.dtype && numel == o.numel &&
               host == o.host && set == o.set;
    }
};
int ar_set_of(const RadParam* p, int n_p) { return (int)pgeti_hi(p, n_p, "ar_set", 0); }

struct CacheSlot {
    CacheKey key;
    ArInst*  in   = nullptr;
    int      refs = 0;
};

std::mutex             g_cache_mu;
std::vector<CacheSlot> g_cache;

int acquire(const CacheKey& k, ArInst** out) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache)
            if (s.key == k && s.in) { ++s.refs; *out = s.in; return RAD_OK; }
    }
    /* Built outside the lock: build() rendezvouses with the other ranks, and holding the mutex
     * across that barrier would deadlock with the peer's lookup. Keys include the rank and each
     * rank has one declare thread, so no two builders race for one key. */
    ArInst* in = new (std::nothrow) ArInst();
    if (!in) return RAD_E_NOMEM;
    int rc = build(in, k.rank, k.world, k.numel, k.dtype, k.host);
    if (rc != RAD_OK) { delete in; return rc; }
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        g_cache.push_back(CacheSlot{ k, in, 1 });
    }
    *out = in;
    return RAD_OK;
}

void release(ArInst* in) {
    if (!in) return;
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (size_t i = 0; i < g_cache.size(); ++i) {
            if (g_cache[i].in != in) continue;
            if (--g_cache[i].refs > 0) return;
            g_cache.erase(g_cache.begin() + (long)i);
            break;
        }
    }
    /* Free only this rank's own allocations; peer pointers belong to the peer. */
    if (in->host) {
        r4d_ar_host_free(in->my_scratch);
        r4d_ar_host_free(in->my_flags);
    } else {
        r4d_ar_ipc_free(in->my_scratch);
        r4d_ar_ipc_free(in->my_flags);
    }
    r4d_ar_ipc_free(in->my_seq);
    r4d_ar_ipc_free(in->locpack);
    r4d_ar_ipc_free(in->my_stage);
    r4d_ar_ipc_free(in->cwe_stage);   /* qwen-amd lever CWE */
    if (in->sptl) {   /* qwen-amd profiling: the last complete samples, then the ring */
        for (int i = 0; i < SpTl::kSlots; ++i) sptl_flush(in->sptl, i, true);
        if (in->sptl->f) std::fclose(in->sptl->f);
        if (in->sptl->host) (void)hipHostFree(in->sptl->host);
        delete in->sptl;
    }
    r4d_sdma_ar_destroy(in->sdma);
    delete in;
}

}  /* namespace */

/* ------------------------------------------------------------------ init / fini */

static int ar_init(const RadParam* p, int n_p, int rank, int world, int host, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;

    /* world_size is both an ABI argument and a declared parameter. The parameter is what the
     * constraint matched; the argument is what the engine runs. A mismatch means the graph and the
     * process describe different deployments, so refuse here instead of at the first handshake. */
    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;

    const int dt = r4d_ar_dtype_code(r4d_pgets(p, n_p, "dtype"));
    if (dt < 0) return RAD_E_DTYPE;

    const long long numel = pgeti_hi(p, n_p, "numel", 0);
    if (numel <= 0) return RAD_E_INVAL;

    ArInst* in = nullptr;
    int rc = acquire(CacheKey{ rank, world, dt, numel, host, ar_set_of(p, n_p) }, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

extern "C" void r4d_ar8_test_settings(const R4DAr8Settings* s) {
    std::lock_guard<std::mutex> lk(g_ar8_m);
    g_ar8 = s ? *s : R4DAr8Settings();
}

extern "C" int r4d_rad_ar_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_init(p, n_p, rank, world, 0, out);
}
extern "C" int r4d_rad_ar_host_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_init(p, n_p, rank, world, 1, out);
}

/* The fused all-reduce + norm declares `M` (range) and `n` instead of `numel`; the bound is
 * M * n, over the same world and buffers. */
static int ar_mn_acquire(const RadParam* p, int n_p, int rank, int world, int host,
                         void** out) {
    const long long M = pgeti_hi(p, n_p, "M", 0);
    const long long K = pgeti_hi(p, n_p, "n", 0);
    if (M <= 0 || K <= 0) return RAD_E_INVAL;

    ArInst* in = nullptr;
    int rc = acquire(CacheKey{ rank, world, 0 /* bf16 */, M * K, host, ar_set_of(p, n_p) }, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

static int ar_ln_init(const RadParam* p, int n_p, int rank, int world, int host, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;

    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    if (world != 2) return RAD_E_SHAPE;   /* the handshake is one peer flag per block */

    return ar_mn_acquire(p, n_p, rank, world, host, out);
}

extern "C" int r4d_rad_ar_ln_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_ln_init(p, n_p, rank, world, 0, out);
}
extern "C" int r4d_rad_ar_ln_host_init(const RadParam* p, int n_p, int rank, int world,
                                       void** out) {
    return ar_ln_init(p, n_p, rank, world, 1, out);
}

/* The four-rank ar_hc_write, ar_gather_hc_write and ar_rmsnorm_quant_i8 (the norm declares no
 * `wire`). The key is {rank, 4, bf16, M_hi * n}, shared with a standalone all_reduce band only where
 * the bounds agree. Either way is safe on one stream: every wide kernel advances the instance's seq
 * counters once per all-reduce and writes only its (parity, source) slot (r4d_ar_wide.h), so ops on
 * one instance interleave in any order all ranks share. Exact wire only; `wire` 6 is refused. */
static int ar_hc_wide_init(const RadParam* p, int n_p, int rank, int world, int host,
                           void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;

    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    if (world != 4) return RAD_E_SHAPE;   /* the peer bundle is compiled for four */
    if (pgeti_hi(p, n_p, "wire", 0) != 0) return RAD_E_UNSUPPORTED;

    return ar_mn_acquire(p, n_p, rank, world, host, out);
}

extern "C" int r4d_rad_ar_hc_wide_init(const RadParam* p, int n_p, int rank, int world,
                                       void** out) {
    return ar_hc_wide_init(p, n_p, rank, world, 0, out);
}
extern "C" int r4d_rad_ar_hc_wide_host_init(const RadParam* p, int n_p, int rank, int world,
                                            void** out) {
    return ar_hc_wide_init(p, n_p, rank, world, 1, out);
}

extern "C" void r4d_rad_ar_fini(void* instance) {
    /* One fini per successful init; the instance is shared, so the last release frees it. */
    release((ArInst*)instance);
}

/* ------------------------------------------------------------------ launch helpers */

/* The engine's link word, if it passed one (rad_abi.h, `link_gate`). Over P2P the fused kernels
 * end the hold when the peer's push lands, on either wire, and return RAD_LINK_ENDED. Through the
 * host mailbox the reduce itself reads across the link, so those launches return RAD_OK and leave
 * the hold to the engine. */
static long link_gate(const RadArgs* a) {
    long long g = 0;
    return rad_args_geti(a, "link_gate", &g) ? (long)g : 0L;
}

enum { AR_X = 0, AR_Y };

struct ArCall {
    const ArInst* in;
    long inp, out;
    long numel;
    int  nblocks, nthreads, drain, acq, pub;
};

/* Block count. PCIe saturates with very few blocks and more only help the local reduce, so the
 * count scales with the message and then stops: 1400 sixteen-byte words per block, floor 4,
 * ceiling max_nb. A tuned `nblocks` overrides it. */
static int nb_for(long words16, int max_nb) {
    long nb = words16 / 1400;
    if (nb < 4) nb = 4;
    if (nb > max_nb) nb = max_nb;
    if (nb > words16) nb = words16 > 0 ? words16 : 1;
    return (int)nb;
}

/* The four-rank exact two-shot at decode and verify heights (the one-shot row's band from ts_min,
 * the junction's tail form, the two-shot row up to kTsDecodeShard words a shard), over the words of
 * one shard: one block per 2688 words, floor 2, ceiling 8 (and max_nb). A two-shot takes two
 * handshakes, each a PCIe round trip a block, so a block more costs more than its share of the
 * bytes saves until the shards are large. On 4x R9700, one launch at a time on the 31B's payload,
 * 64 rows of 5376 (8 users x DFlash2's 8 rows) took 85.6 us at 16 blocks against 75.3 at 4, 32
 * rows 47.1 at 8 against 44.2 at 4, and 128 rows 143.5 at 16 against 137.9 at 8. The block count
 * moves no byte: every word is folded by one thread in ascending rank order whatever the grid. */
/* The chained two-shot (r4d_chain.h) where the row resolved with `chain`, for a decode-sized
 * message only (64 rows of an 8192-wide residual): DFlash2's verify-height reductions. */
static long ar_chain(const RadArgs* a, long numel) {
    return r4d_geti_or(a, "chain", 0) != 0 && numel <= 64L * 8192L ? 1L : 0L;
}

static constexpr long kTsDecodeShard = 43008;   /* 256 rows of 5376 at tp 4 */
static int nb_for_shard(long shard16, int max_nb) {
    long nb = shard16 / 2688;
    if (nb < 2) nb = 2;
    if (nb > 8) nb = 8;
    if (nb > max_nb) nb = max_nb;
    if (nb > shard16) nb = shard16 > 0 ? shard16 : 1;
    return (int)nb;
}

/* Shared front half of every all-reduce launch: find the instance, check the message against
 * init's sizing, resolve the tuned point. Every kernel of the family is safe in place (`y` absent
 * or equal to `x`); each entry point says why. */
/* `slot_checked` (tp8 loop P20 round 2, reduce_scatter_rows / all_gather_rows): the caller checks its longest shard
 * against the slot itself, so a message past the instance's bound (a wide row's gather on the all-reduce's instance,
 * `bound`) is not refused here */
static int ar_setup(const RadArgs* a, ArCall* c, int shard_nb, bool slot_checked = false) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;                  /* init did not run: a core sequencing bug */
    const RadTensor* x = r4d_opt(a, AR_X);
    if (!x) return RAD_E_INVAL;
    if (!r4d_contig(x)) return RAD_E_STRIDE;

    const RadTensor* y = r4d_opt(a, AR_Y);
    if (y) {
        if (!r4d_contig(y)) return RAD_E_STRIDE;
        if (r4d_numel(y) != r4d_numel(x)) return RAD_E_SHAPE;
    }

    const long n = (long)r4d_numel(x);
    if (n <= 0) return RAD_E_SHAPE;
    if (n > in->max_numel && !slot_checked) return RAD_E_SHAPE;    /* the peer scratch was sized for max_numel */

    /* The push uses 16-byte vector stores and libr4d throws on a partial word; check it here. */
    if (((long long)n * in->esize) % 16) return RAD_E_ALIGN;
    if (!r4d_aligned(x->data, 16)) return RAD_E_ALIGN;
    if (y && !r4d_aligned(y->data, 16)) return RAD_E_ALIGN;

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);

    c->in    = in;
    c->inp   = r4d_addr(x);
    c->out   = y ? r4d_addr(y) : r4d_addr(x);
    c->numel = n;
    c->nthreads = cfgv.nthreads;
    c->drain    = cfgv.drain;
    c->acq      = cfgv.acq;
    c->pub      = cfgv.pub;

    const long words16 = (long)n * in->esize / 16;
    long basis = shard_nb ? words16 / in->world : words16;
    if (shard_nb && ar8_weights_for(in, n)) {
        long off[R4D_MAX_RANKS + 1];
        basis = r4d_ar_shard_table(words16, in->world, in->shard_w, off);
    }
    /* The two-shots move shards, so they use the smaller basis and a tighter ceiling; the
     * full-message rule over-launches across the mid band. */
    int cap = in->nb_cap;
    if (shard_nb && cap > 24) cap = 24;
    /* Every block handshakes with all seven peers at eight ranks; past eight blocks the extra
     * flag rounds cost more than the added reduce bandwidth (8 against 16 blocks measured up to 3 %
     * faster from 2097152 elements on). */
    if (shard_nb && in->world == 8 && cap > 8) cap = 8;
    /* a decode-sized shard takes the decode rule (nb_for_shard), a prompt-sized one nb_for's */
    c->nblocks = cfgv.nblocks > 0 ? cfgv.nblocks
               : (shard_nb && basis <= kTsDecodeShard) ? nb_for_shard(basis, cap) : nb_for(basis, cap);
    if (c->nblocks > in->max_blocks) c->nblocks = in->max_blocks;
    return RAD_OK;
}

/* ------------------------------------------------------------------ all-gather
 *
 * The instance, scratch and flags are the all-reduce's; a slot holds a full input message, so
 * r4d_rad_ar_init sizes it from the same `numel` parameter. The wide form uses the wide family's
 * peer arrays and r4d_ar_handshake (r4d_ar_wide.h), as the wide one-shots do. Its launchers live in
 * r4d_ar_gather_Nrank.hip and are declared here, not in r4d.h, since their only caller is this
 * plugin. */
extern "C" void r4d_ar_gather_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                    long peer_flags0, long peer_flags1, long peer_flags2,
                                    long my_scratch, long my_flags, long seq_ctrs,
                                    long slot_stride16, long inp, long out, long n_elem,
                                    long dtype, long rank, long row_elems, long stream,
                                    long nblocks, long nthreads, long drain, long acq, long pub,
                                    long gate, long gate_ctr, long dpitch, long spitch, long chain);
extern "C" void r4d_ar_gather_8rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                    long peer_scratch3, long peer_scratch4, long peer_scratch5,
                                    long peer_scratch6, long peer_flags0, long peer_flags1,
                                    long peer_flags2, long peer_flags3, long peer_flags4,
                                    long peer_flags5, long peer_flags6, long my_scratch,
                                    long my_flags, long seq_ctrs, long slot_stride16, long inp,
                                    long out, long n_elem, long dtype, long rank, long row_elems,
                                    long stream, long nblocks, long nthreads, long drain, long acq,
                                    long pub, long dpitch, long spitch);

/* Not ar_setup: an all-gather's output is world_size times its input. With `row`, `y` may also be
 * the leading world_size * row columns of a wider buffer and `x` a row-wide window of one
 * (docs/OPS.md); `*dpitch_out` and `*spitch_out` are then their row pitches in elements, else 0. */
static int ar_gather_wide_setup(const RadArgs* a, int ws, const ArInst** out_in, ArCall* c,
                                long long* row_out, long long* dpitch_out,
                                long long* spitch_out) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;                  /* init did not run: a core sequencing bug */
    if (in->world != ws) return RAD_E_SHAPE;      /* the peer bundle is compiled for this width */

    const RadTensor* x = r4d_opt(a, AR_X);
    const RadTensor* y = r4d_opt(a, AR_Y);
    /* The operand rules (r4d_ar_gather_admit.h: host-callable, so a test holds an architecture's issued
     * gather to them without a card). */
    const long long row = r4d_pgeti_or(a->p, a->n_p, "row", 0);
    long long dpitch = 0, spitch = 0;
    const int adm = r4d_ar_gather_admit(x, y, in->world, in->max_numel, in->esize, row, &dpitch, &spitch);
    if (adm != RAD_OK) return adm;
    const long n = (long)r4d_numel(x);

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long words16 = (long)n * in->esize / 16;
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;

    *out_in = in;
    c->in = in;
    c->inp = r4d_addr(x);
    c->out = r4d_addr(y);
    c->numel = n;
    c->nblocks = nblocks;
    c->nthreads = cfgv.nthreads;
    c->drain = cfgv.drain;
    c->acq = cfgv.acq;
    c->pub = cfgv.pub;
    *row_out = row;
    *dpitch_out = dpitch;
    *spitch_out = spitch;
    return RAD_OK;
}

extern "C" int r4d_rad_ar_gather_2rank(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 2, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
    R4D_TRY("ar_gather_2rank",
        r4d_ar_gather_2rank(in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags,
                            in->my_seq, in->slot16, c.inp, c.out, c.numel, in->dtype, in->rank,
                            (long)row, (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain,
                            c.acq, (long)dpitch, (long)spitch, in->my_stage));
    return RAD_OK;
}

extern "C" int r4d_rad_ar_gather_3rank(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 3, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
    R4D_TRY("ar_gather_3rank",
        r4d_ar_gather_3rank(in->peer_scratch[0], in->peer_scratch[1],
                            in->peer_flags[0], in->peer_flags[1],
                            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                            c.inp, c.out, c.numel, in->dtype, in->rank, (long)row,
                            (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq, c.pub,
                            (long)dpitch, (long)spitch));
    return RAD_OK;
}

extern "C" int r4d_rad_ar_gather_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 4, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
    /* One handshake, placement after it local: the release is the one-shot's. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    R4D_TRY("ar_gather_4rank",
        r4d_ar_gather_4rank(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                            c.inp, c.out, c.numel, in->dtype, in->rank, (long)row,
                            (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq, c.pub,
                            early, early ? in->gate_ctr : 0L, (long)dpitch, (long)spitch,
                            ar_chain(a, c.numel)));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_ar_gather_8rank(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 8, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
    R4D_TRY("ar_gather_8rank",
        r4d_ar_gather_8rank(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                            in->peer_scratch[3], in->peer_scratch[4], in->peer_scratch[5],
                            in->peer_scratch[6],
                            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                            in->peer_flags[3], in->peer_flags[4], in->peer_flags[5],
                            in->peer_flags[6],
                            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                            c.inp, c.out, c.numel, in->dtype, in->rank, (long)row,
                            (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq, c.pub,
                            (long)dpitch, (long)spitch));
    return RAD_OK;
}

/* ------------------------------------------------------------------ 2-rank one-shot */

extern "C" int r4d_rad_ar_oneshot_2rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 2) return RAD_E_SHAPE;
    R4D_TRY("ar_oneshot_2rank_exact",
        r4d_ar_oneshot_2rank_exact(c.in->peer_scratch[0], c.in->my_scratch,
                                   c.in->peer_flags[0], c.in->my_flags, c.in->my_seq,
                                   c.in->slot16, c.inp, c.out, c.numel, c.in->dtype,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.in->my_stage));
    return RAD_OK;
}

/* Below this size the compressed wire does not pay. A decode all-reduce (eight residual rows,
 * 80 KiB) already runs at ~92% of one-way link bandwidth on the exact kernel, leaving nothing for a
 * 2.4x smaller payload to recover against rotate, pack and unpack. A prefill chunk is 40x larger
 * and bandwidth-bound. So the row is chosen at declare and the wire per launch. */
enum { R4D_AR_WHT6_MIN_BYTES = 128 * 1024 };

/* Block ceiling for the compressed path: it moves three eighths of the bytes, so it needs more
 * blocks to saturate the same link. */
enum { R4D_AR_WHT6_NB_CAP = 48 };

/* The rotated wire's fused writes run 512 threads per block, not 1024. Their waves are
 * latency-bound on the gather's routed rows and the write's streams; at a 2048-row chunk, twice as
 * many resident blocks of half the size is 5-9% faster per call, while 96 or 192 blocks of 1024
 * do not help. */
enum { R4D_AR_WHT6_FUSED_THREADS = 512 };

extern "C" int r4d_rad_ar_oneshot_2rank_wht6(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 2) return RAD_E_SHAPE;
    if (c.in->dtype == 2) return RAD_E_DTYPE;      /* the rotated wire is bf16/fp16 only */
    if (!c.in->locpack) return RAD_E_STATE;

    int group = 0, bits = 0, chunk = 0;
    r4d_ar_wht6_dims(&group, &bits, &chunk);

    /* Size gate: below the floor, or when the rotation's group does not tile the message, use the
     * exact kernel. Both share this instance's scratch, flags and sequence counters and one flag
     * value space, so mixing them on a stream is protocol-safe. A floor of 0 forces the rotated
     * wire. */
    const long long floor_b = r4d_pgeti_or(a->p, a->n_p, "min_bytes", R4D_AR_WHT6_MIN_BYTES);
    const long long msg_b   = (long long)c.numel * c.in->esize;
    if (group <= 0 || c.numel % group || msg_b < floor_b) {
        R4D_TRY("ar_oneshot_2rank_exact",
            r4d_ar_oneshot_2rank_exact(c.in->peer_scratch[0], c.in->my_scratch,
                                       c.in->peer_flags[0], c.in->my_flags, c.in->my_seq,
                                       c.in->slot16, c.inp, c.out, c.numel, c.in->dtype,
                                       (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                       c.in->my_stage));
        return RAD_OK;
    }

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    if (cfgv.nblocks <= 0) {
        int nb = nb_for((long)msg_b / 16, R4D_AR_WHT6_NB_CAP);
        if (nb > c.in->max_blocks) nb = c.in->max_blocks;
        c.nblocks = nb;
    }

    R4D_TRY("ar_oneshot_2rank_wht6",
        r4d_ar_oneshot_2rank_wht6(c.in->peer_scratch[0], c.in->my_scratch,
                                  c.in->peer_flags[0], c.in->my_flags, c.in->my_seq,
                                  c.in->locpack, c.in->slot_bytes, c.in->slot_bytes / 2,
                                  c.inp, c.out, c.numel, c.in->dtype,
                                  (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                  c.in->my_stage));
    return RAD_OK;
}

/* ------------------------------------------------------------------ wide (3 / 4 / 8 rank)
 *
 * Peer arguments are in ascending global rank with the current rank removed, the order build()
 * filled peer_scratch/peer_flags in. */

/* The one-shots are safe in place: the thread that stores output word k is the one that read
 * input word k (for its push and its own term of the fold), and peers read only their own scratch
 * (r4d_ar_oneshot_Nrank_exact.hip). */
extern "C" int r4d_rad_ar_oneshot_3rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 3) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    R4D_TRY("ar_oneshot_3rank_exact",
        r4d_ar_oneshot_3rank_exact(in->peer_scratch[0], in->peer_scratch[1],
                                   in->peer_flags[0], in->peer_flags[1],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub));
    return RAD_OK;
}

/* ds41-int13 XPUSH (ported from fn4-x3-sp3 808866c2, FN RSF item 204): libr4d's fn4 switch "ar_xpush" (r4d_ds41_ggml.hip's
 * rad_fn4_*), 0 = off (lockstep, as before) or 1 = the four-rank exact two-shot's PLAIN launch (this entry's two-shot hand-off
 * and r4d_rad_ar_twoshot_4rank_exact's plain launch) pushes its first hop interleaved over the peers (R4D_AR8_FORM_XPUSH, all
 * three links at once) for a message of at least R4D_AR_XPUSH_MIN_ELEMS elements; smaller messages keep lockstep. The same
 * stores and the same fp32 ascending-rank fold: the same bytes. FN 204 (gpu02, 4x R9700): 4096 x 5120 3436 -> 2508 us (-27 %),
 * 2048 x 2560 871 -> 653 us; 16 / 48 x 2560 ~+0.8 us slower, hence the floor. The coded wires (overlap 1, ds41_arcoded) are
 * untouched. The start value is RADIANCE_FN4_AR_XPUSH (> 0: 1; unset / empty / 0: 0), read at the first launch; a change
 * applies at a step release, every rank parked, and re-records every pass (fn4's epoch). A process's first XPUSH launch says
 * so on stderr, once, with the bound.
 * ds41-int14c (ported from FN fn4-x3-sp3 5f0352a8, 13.11.): the floor is 1048576 elements (was 131072, which deepseek41's
 * decode steps of >= 26 rows at 5120 cross -- c16's drafted steps up to 48 rows, c4's > 16-row steps; the int13 screen's c16
 * decode step +0.43 % fits the ~0.8 us an AR there). 1048576 = ~205 rows at 5120: above every decode / verify height (<= 48
 * rows = 245760), below a newcomer's ~1100-row mixed step (~5.6 M) and every cold-prefill chunk (4160 rows), which keep XPUSH;
 * the band in between keeps the lockstep form. RADIANCE_FN4_AR_XPUSH_MIN (start, a count > 0) overrides the bound for an A/B
 * (FN's name); when it is set the load says so, unset it is silent (int12's start log). */
enum { R4D_AR_XPUSH_MIN_ELEMS = 1048576 };
static long long ar_xpush_min_load() {
    const char* e = std::getenv("RADIANCE_FN4_AR_XPUSH_MIN");
    const long long m = (e && *e) ? std::atoll(e) : 0;
    const long long v = m > 0 ? m : (long long)R4D_AR_XPUSH_MIN_ELEMS;
    if (e && *e)
        std::fprintf(stderr, "radiance: libr4d: RADIANCE_FN4_AR_XPUSH_MIN=%s: ar_xpush's XPUSH form from %lld elements (%s; "
                             "the default %d)\n", e, v, m > 0 ? "the env's bound" : "not a count > 0: the default",
                     (int)R4D_AR_XPUSH_MIN_ELEMS);
    return v;
}
static const long long g_ar_xpush_min = ar_xpush_min_load();
static std::atomic<int> g_ar_xpush{-1};
static int ar_xpush_on() {
    int v = g_ar_xpush.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_AR_XPUSH");
        int unread = -1;
        g_ar_xpush.compare_exchange_strong(unread, (e && *e && std::atoi(e) > 0) ? 1 : 0, std::memory_order_relaxed);
        v = g_ar_xpush.load(std::memory_order_relaxed);
    }
    return v;
}
static long ar_xpush_form(long numel) {
    if (ar_xpush_on() != 1 || (long long)numel < g_ar_xpush_min) return (long)R4D_AR8_FORM_LOCKSTEP;
    static std::atomic<int> said{0};
    if (said.exchange(1, std::memory_order_relaxed) == 0)
        std::fprintf(stderr, "[r4d] ar_xpush 1: the four-rank exact two-shot's first hop interleaved over the peers (XPUSH) "
                             "from %lld elements; the first at %ld\n", g_ar_xpush_min, numel);
    return (long)R4D_AR8_FORM_XPUSH;
}
int r4d_ar_xpush_get() { return ar_xpush_on(); }
/* qfn-on-ds: one setter for both lines' switch handlers (libr4d's rad_fn4_switch, ds41 and fn4 names): 1 applied, -1 a value
 * other than 0 / 1 */
extern "C" int r4d_ar_xpush_set(int on) {
    if (on < 0 || on > 1) return -1;
    g_ar_xpush.store(on, std::memory_order_relaxed);
    return 1;
}
/* The Qwen line's form of the same rule (fn4 RSF, fn4-x3-sp3 808866c2 / 5f0352a8): 1 where the message is at least the
 * bound and the switch is on, or the launch's `xpush` parameter where it names one (r4d_selftest --perfar4); else 0. */
static int ar_xpush(const RadArgs* a, long long numel) {
    if (numel < g_ar_xpush_min) return 0;
    const int v = (int)r4d_geti_or(a, "xpush", ar_xpush_on());
    if (v == 1) (void)ar_xpush_form((long)numel);   /* the process's first XPUSH line, as ar_xpush_form says it */
    return v;
}

/* fn4 PFF (16.11.2026, qwen/prefill; RADIANCE_FN4_AR_FENCE at start, rad_fn4_switch("ar_fence"); 0 = today): the cache
 * maintenance of a four-rank prefill-sized collective (the rule in r4d_rows.cpp r4d_cfg_ar: from kArFenceFromElems
 * elements every thread's __threadfence_system() before the flag, drain 1, and every wave's system-scope invalidate after
 * it, acq 0 -- per launch of 4 x 1024 threads 128 L2 writebacks and 256 L2 invalidates on the card while the compute lane
 * runs beside it). The forms (drain, acq), for the four-rank exact two-shot (lane and wide) and SP's rows halves:
 *   1  (3, 0)  every wave's store wait (s_wait_storecnt 0) and ONE system writeback a block (the publisher's release,
 *              pub 1), the system invalidate a wave after the flag -- the form before the drain-1 rule (16.11. 23:40
 *              qwen/prefill s1c: global_wb scope:SYS is the costly instruction, 2-14 us a wave beside compute, an
 *              L2-resident kernel +60 % at 128 of them a ms; the invalidates cost nothing measurable);
 *   2  (3, 4)  as 1 with every wave's device-scope invalidate;
 *   3  (5, 4)  every wave's release half (global_wb SYS + store wait), device-scope invalidates;
 *   4  (7, 4)  SP's raw rows: the pushes as system-scope stores, every wave's store wait, device-scope invalidates
 *              (other kernels: form 3);
 *   5  (7, 3)  as 4 with form 2's acquire (other kernels: form 2).
 *   8  lever FAS (qfn-on-ds Qwen loop round 15, 21.11.2026): the drain-1 rule at EVERY four-rank size, and no form above
 *      for the >= 1048576-element messages -- every four-rank collective's flag goes out behind every thread's
 *      __threadfence_system() (r4d_rows.cpp r4d_cfg_ar reads it through r4d_ar_fence_every). Why: the four-rank wide /
 *      two-shot / SP-rows kernels carry no push check (r4d_ar_seq.h's archk, which the two-rank family has: a peer's P2P
 *      push can land after its release flag, so a reader can find the slot's previous bytes), so below 131072 elements
 *      (Qwen: < 52 rows -- decode and short prompt passes) and, under forms 1..7, at prefill sizes, only timing keeps the
 *      reader behind the bytes. The same bytes when the push has landed; a stale read becomes impossible.
 * The bytes each launch moves and folds are the same in every form; what changes is when the flag may go out and what an
 * acquire drops. A launch parameter `fence` overrides it (r4d_selftest's stress / contention arms). Only messages that
 * the drain-1 rule caught (drain 1 at >= 131072 elements) move. -1 until the environment is read. */
static std::atomic<int> g_ar_fence{-1};
/* lever L2P (Qwen loop round 86, QUEUE Q170): the value is FORM + 16 x PUSH -- form 0..8 as above, push 0..4 the SP rows'
 * raw push words' store form (r4d_ar_wide.h r4d_ar_push16: 1 th:TH_STORE_NT, 2 scope:SCOPE_SYS, 3 NT + SYS, 4 BYPASS + SYS;
 * 0 today's store). Push 0 = every value of before this lever, byte for byte. */
static bool ar_fence_ok(int v) {   /* qwen-amd levers ARR: forms 9 / 10, CWE: 11; profiling: form 12 (= form 1 + the SP rows' stamp sample flag) */
    return v >= 0 && (v & 15) <= 12 && ((v >> 4) & 7) <= 4 && (v & ~(127 | 512)) == 0;
}
static int ar_fence(const RadArgs* a) {
    int v = g_ar_fence.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_AR_FENCE");
        int on = (e && *e) ? std::atoi(e) : 0;
        if (!ar_fence_ok(on)) on = 0;
        int want = -1;
        g_ar_fence.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_ar_fence.load(std::memory_order_relaxed);
    }
    return (int)r4d_geti_or(a, "fence", v);
}
static void ar_fence_apply(const RadArgs* a, ArCall* c, bool sys_push) {
    /* prefill messages only: from 1048576 elements (XPUSH's gate: above every decode / verify height -- Qwen's c32 verify
     * is 128 x 2560 = 327680, which the drain-1 rule also catches; d1 16.11.: fence 1 there +0.2..0.3 % a c32 step) */
    if (c->drain != 1 || c->numel < 1048576) return;
    const int fv = ar_fence(a);
    switch (fv & 15) {
        case 1: c->drain = 3; break;
        case 2: c->drain = 3; c->acq = 4; break;
        case 3: c->drain = 5; c->acq = 4; break;
        case 4: c->drain = sys_push ? 7 : 5; c->acq = 4; break;
        case 5: c->drain = sys_push ? 7 : 5; c->acq = 3; break;
        case 6: c->drain = 3; c->acq = 0 | 8; break;   /* fn4 PF prio: form 1 + the waves at s_setprio 3 */
        case 7: c->drain = 3; c->acq = 4 | 8; break;   /* form 2 + s_setprio 3 */
        /* qwen-amd lever ARR (01.12.2026): form 1 + ARRIVE BEFORE PUSHING on the SP rows' raw halves (r4d_ar_sp_rows.hip sp_arrive):
         * 9 = the raw RS and the raw AG, 10 = the raw RS only (acq bits 7 / 8; every other kernel ignores them) */
        case 9: c->drain = 3; c->acq |= 128; break;
        case 10: c->drain = 3; c->acq |= 256; break;
        /* qwen-amd lever CWE (01.12.2026): form 1 + the SP rows' raw REDUCE-SCATTER on the lossless coded wire, the coding off the
         * lane (r4d_ar_sp_rows.hip r4d_ar_sp_rs_cwe_4rank; acq bit 9, read by sp_rows only; every kernel ignores it) */
        case 11: c->drain = 3; c->acq |= 512; break;
        /* qwen-amd profiling: form 1 + the SP rows' stamp sample flag (the core's POST range for ar_fence is 0..72, so the flag rides a
         * form nibble: 28 = form 12 + 16 x the NT push = L7 sampled) */
        case 12: c->drain = 3; c->acq |= 1024; break;
        default: break;
    }
    if (fv & 512) c->acq |= 1024;   /* qwen-amd profiling: the SP rows' stamp sample flag (acq bit 10, read by sp_rows only) */
    /* lever L2P: the raw halves' push store form in acq bits 4-6 (only kernels whose pushes go through r4d_ar_push16 read
     * it). Under drain 7 (forms 4 / 5: no writeback before the flag) a non-temporal store may still sit in this card's L2,
     * so push 1 takes NT + SYS there. */
    int pf = sys_push ? (fv >> 4) & 7 : 0;
    if (pf == 1 && c->drain == 7) pf = 3;
    if (pf > 0) {
        c->acq |= pf << 4;
        static std::atomic<int> said{0};
        if (said.exchange(fv, std::memory_order_relaxed) != fv)
            std::fprintf(stderr, "[r4d] lever L2P: ar_fence %d = form %d + push %d (%s) on the SP rows' raw RS / AG from "
                                 "1048576 elements; first at %ld\n", fv, fv & 15, pf,
                         pf == 1 ? "th:TH_STORE_NT" : pf == 2 ? "scope:SCOPE_SYS" : pf == 3 ? "th:TH_STORE_NT scope:SCOPE_SYS"
                                                                     : "th:TH_STORE_BYPASS scope:SCOPE_SYS",
                         c->numel);
    }
}
/* lever FAS (ar_fence 8): r4d_cfg_ar takes the drain-1 rule at every four-rank size */
extern "C" int r4d_ar_fence_every(const RadArgs* a) { return (ar_fence(a) & 15) == 8 ? 1 : 0; }
extern "C" int r4d_ar_fence_set(int v) {
    if (!ar_fence_ok(v)) return -1;
    g_ar_fence.store(v, std::memory_order_relaxed);
    return 1;
}

/* r4d_selftest --sdmaeng4: whether an instance got a copy-engine context at build. */
extern "C" int r4d_ar_inst_sdma(const void* inst) { return inst && ((const ArInst*)inst)->sdma ? 1 : 0; }

/* fn4 SDMA-AR: whether this launch takes the copy-engine path (see g_ar_sdma): a context, the switch (or the launch's
 * `sdma`), a prefill-sized message at `overlap` 1, and a tape that may be refused. The same answer on every rank. */
static bool sdma_route(const RadArgs* a, const ArInst* in, long long numel) {
    if (!in->sdma || in->world != 4 || in->dtype != 0 || in->host) return false;
    if (numel < sdma_min() || numel > in->max_numel) return false;
    if (r4d_geti_or(a, "overlap", 0) != 1) return false;
    if (r4d_geti_or(a, "sdma", ar_sdma_switch()) <= 0) return false;
    return sdma_tape_ok() != 0;
}
extern "C" int r4d_rad_ar_oneshot_4rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 4) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    /* From `ts_min` elements, the exact two-shot on this instance: the same fold per element, so
     * the same bytes, for half the bytes a rank (a 16-row verify's message, 516 KiB a card at
     * 3x, is what the link waits on). It shares the wide family's flags, counters and slots, and
     * a shard pair fits any slot that holds the whole message. */
    const long ts_min = r4d_cfg_ar_ts_min(a);
    const long words16 = c.numel * in->esize / 16;
    if (ts_min > 0 && c.numel >= ts_min && words16 % in->world == 0 &&
        2 * (c.numel * in->esize) / in->world <= in->slot_bytes &&
        c.numel <= R4D_AR_TWOSHOT_WIDE_MAX_ELEMS) {
        R4dArCfg cfgv;
        r4d_cfg_ar(a, &cfgv);
        int nb = cfgv.nblocks > 0 ? cfgv.nblocks
                                  : nb_for_shard(words16 / in->world,
                                                 in->nb_cap > 24 ? 24 : in->nb_cap);
        if (nb > in->max_blocks) nb = in->max_blocks;
        const long gate = link_gate(a), early = in->host ? 0L : gate;
        R4D_TRY("ar_oneshot_4rank_exact (two-shot)",
            r4d_ar_twoshot_4rank_exact(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                       in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                       in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                       c.inp, c.out, c.numel, in->dtype, in->rank,
                                       (long)(uintptr_t)s, nb, c.nthreads, c.drain, c.acq,
                                       c.pub, early, early ? in->gate_ctr : 0L,
                                       ar_chain(a, c.numel), ar_xpush(a, c.numel) ? (long)R4D_AR8_FORM_XPUSH : 0L,
                                       r4d_geti_or(a, "timeline", 0)));
        return early ? RAD_LINK_ENDED : RAD_OK;
    }
    /* The wide release, the two-rank family's rule: over P2P the kernel ends the engine's hold
     * itself once the peers' pushes have landed (the kernel after the handshake is local VRAM
     * traffic); through the host mailbox the reduce reads the bytes across the link, so early
     * stays 0 and the engine releases by barrier. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    R4D_TRY("ar_oneshot_4rank_exact",
        r4d_ar_oneshot_4rank_exact(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                   in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub, early, early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_ar_oneshot_8rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 8) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    R4D_TRY("ar_oneshot_8rank_exact",
        r4d_ar_oneshot_8rank_exact(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                   in->peer_scratch[3], in->peer_scratch[4], in->peer_scratch[5],
                                   in->peer_scratch[6],
                                   in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                   in->peer_flags[3], in->peer_flags[4], in->peer_flags[5],
                                   in->peer_flags[6],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub));
    return RAD_OK;
}

/* The two-shots shard the message, so their block count scales with the shard.
 *
 * In place is safe (r4d_ar_twoshot_Nrank_exact.hip): a thread uses the same word offsets k in all
 * three phases (push reads word k of every peer's shard, reduce overwrites word k of its own,
 * assemble writes word k of every peer's shard), so each input word is overwritten only by the
 * thread that already read it, and peers read only their own scratch. The selector gives the
 * two-shot messages above the one-shot's size bound (r4d_rows.cpp, cArTsExact4). */
/* At three ranks the shards are uneven, so there is no divisibility check: the first
 * (words % 3) shards get one extra word and the slot holds two of the longest. The fold is the
 * one-shot's (fp32, ascending rank), so the band edge between the two rows changes no bits. */
extern "C" int r4d_rad_ar_twoshot_3rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 3) return RAD_E_SHAPE;
    if (c.numel > R4D_AR_TWOSHOT_WIDE_MAX_ELEMS) return RAD_E_SHAPE;
    const long words16 = c.numel * c.in->esize / 16;
    if (words16 < c.in->world) return RAD_E_SHAPE;
    const long sh_max = (words16 + c.in->world - 1) / c.in->world;
    if (2 * sh_max * 16 > c.in->slot_bytes) return RAD_E_SCRATCH;
    const ArInst* in = c.in;
    R4D_TRY("ar_twoshot_3rank_exact",
        r4d_ar_twoshot_3rank_exact(in->peer_scratch[0], in->peer_scratch[1],
                                   in->peer_flags[0], in->peer_flags[1],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub));
    return RAD_OK;
}

/* Lever ARC (ds41-int10, r4d_ar_arc.h): libr4d's fn4 switch "ds41_arcoded" (r4d_ds41_ggml.hip's rad_fn4_*), 0 = off (the
 * plain wire at overlap 0, as before) or N = the coded wire for a launch at overlap 0 of at least N rows. The start value is
 * RADIANCE_DS41_ARCODED (0 .. R4D_ARC_MAX, a decimal integer; unset: 0; anything else: 0, named on stderr once), read at the
 * first launch; read at every launch after (a change applies at a step release, every rank parked, and re-records every
 * pass: fn4's epoch). Counters (rad_arc_stats; launches of the two-shot entry at overlap 0, counted when issued -- a recorded
 * pass when it is recorded): rank 0's coded launches and rows, plain launches and rows, plain launches below the threshold
 * and those the coded form declined at or above it; coded launches summed over every rank. */
static std::atomic<int> g_arc{-1};
static std::atomic<long long> g_arc_ctr[7];
static int arc_env() {
    const char* e = std::getenv("RADIANCE_DS41_ARCODED");
    if (!e || !*e) return 0;
    char* end = nullptr;
    const long long v = std::strtoll(e, &end, 10);
    if (end && !*end && r4d_arc_known(v)) return (int)v;
    std::fprintf(stderr, "[r4d] RADIANCE_DS41_ARCODED='%s' is not 0 .. %d: lever ARC starts off (ds41_arcoded 0)\n", e,
                 (int)R4D_ARC_MAX);
    return 0;
}
static int arc_on() {
    int v = g_arc.load(std::memory_order_relaxed);
    if (v < 0) {
        int unread = -1;
        g_arc.compare_exchange_strong(unread, arc_env());
        v = g_arc.load(std::memory_order_relaxed);
    }
    return v;
}
int r4d_arc_get() { return arc_on(); }
void r4d_arc_set(int v) { g_arc.store(r4d_arc_known(v) ? v : 0, std::memory_order_relaxed); }
/* out[0] coded launches (rank 0), [1] their rows, [2] plain launches at overlap 0 (rank 0, any switch value), [3] their
 * rows, [4] plain launches below the threshold (switch on), [5] plain launches at or above it (the coded form declined:
 * not bf16, shards not whole waves, the slot, or `coded` 0), [6] coded launches over every rank. Cumulative. Returns 7. */
extern "C" int rad_arc_stats(long long* out, int n) {
    if (!out || n < 7) return 0;
    for (int i = 0; i < 7; ++i) out[i] = g_arc_ctr[i].load(std::memory_order_relaxed);
    return 7;
}

extern "C" int r4d_rad_ar_twoshot_4rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 4) return RAD_E_SHAPE;
    ar_fence_apply(a, &c, false);   /* fn4 PFF */
    if (c.numel > R4D_AR_TWOSHOT_WIDE_MAX_ELEMS) return RAD_E_SHAPE;
    /* The message must shard evenly in whole 16-byte words and 2*shard must fit the slot. */
    const long words16 = c.numel * c.in->esize / 16;
    if (words16 % c.in->world) return RAD_E_SHAPE;
    if (2 * (c.numel * c.in->esize) / c.in->world > c.in->slot_bytes) return RAD_E_SCRATCH;
    const ArInst* in = c.in;
    /* A reduction beside compute (overlap 1) carries its pushes coded at ~12.2 bits a bf16 value
     * (r4d_ar_twoshot_Nrank_exact.hip, the coded form), at 4 blocks of 1024 threads, wherever the
     * message fits that form; the same bytes either way. On 4x R9700 4 x 1024 gave the 31B's
     * prefill the most (+3.9%) against 8 x 512, 16 x 256 and 6 x 1024, whose blocks crowd the GEMM
     * beside them. `coded` 0, a launch parameter no declaration carries, keeps the plain wire:
     * r4d_selftest's plain arm. */
    const bool lane = r4d_geti_or(a, "overlap", 0) == 1;
    /* fn4 SDMA-AR: a prefill piece's lane all-reduce on the copy engines (the even shard table, the same fold); the
     * engine ends the link hold behind the launch (RAD_OK). */
    if (lane && sdma_route(a, in, c.numel)) {
        const int src = r4d_sdma_ar_launch_tab(in->sdma, (const void*)c.inp, (void*)c.out, c.numel, nullptr, 0,
                                               (hipStream_t)s);
        if (src != RAD_OK) return src;
        return RAD_OK;
    }
    if (lane && r4d_geti_or(a, "coded", 1) != 0 &&
        r4d_ar_twoshot_coded_ok(c.numel, in->dtype, 4, in->slot16)) {
        const long gate = link_gate(a), early = in->host ? 0L : gate;
        R4D_TRY("ar_twoshot_4rank_exact (coded)",
            r4d_ar_twoshot_4rank_exact_coded(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                             in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                             in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                             c.inp, c.out, c.numel, in->rank, (long)(uintptr_t)s,
                                             4, 1024, c.drain, c.acq, c.pub, early,
                                             early ? in->gate_ctr : 0L, ar_chain(a, c.numel),
                                             ar_xpush(a, c.numel) ? 1L : 0L));
        return early ? RAD_LINK_ENDED : RAD_OK;
    }
    /* Lever ARC (ds41-int10, fn4 ds41_arcoded, r4d_ar_arc.h): at overlap 0, a launch of at least ds41_arcoded rows takes
     * the coded wire above at the measured grid (8 / 16 / 24 blocks of 1024 threads by the message); the same bytes. Off
     * (0), and below the threshold, the plain launch below as before. */
    if (!lane) {
        const int thr = arc_on();
        const RadTensor* x = r4d_opt(a, AR_X);
        const long long rows = r4d_arc_rows(c.numel, x ? (int)x->rank : 1, x && x->rank >= 1 ? x->shape[x->rank - 1] : 0);
        const int nb = thr > 0 ? r4d_arc_pick(thr, rows, c.numel,
                                              r4d_ar_twoshot_coded_ok(c.numel, in->dtype, 4, in->slot16),
                                              r4d_geti_or(a, "coded", 1), in->max_blocks)
                               : 0;
        const bool r0 = in->rank == 0;
        if (nb > 0) {
            if (r0) {
                g_arc_ctr[0].fetch_add(1, std::memory_order_relaxed);
                g_arc_ctr[1].fetch_add(rows, std::memory_order_relaxed);
            }
            g_arc_ctr[6].fetch_add(1, std::memory_order_relaxed);
            const long gate = link_gate(a), early = in->host ? 0L : gate;
            R4D_TRY("ar_twoshot_4rank_exact (coded, ds41_arcoded)",
                r4d_ar_twoshot_4rank_exact_coded(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                                 in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                                 in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                                 c.inp, c.out, c.numel, in->rank, (long)(uintptr_t)s,
                                                 nb, R4D_ARC_THREADS, c.drain, c.acq, c.pub, early,
                                                 early ? in->gate_ctr : 0L, ar_chain(a, c.numel)));
            return early ? RAD_LINK_ENDED : RAD_OK;
        }
        if (r0) {
            g_arc_ctr[2].fetch_add(1, std::memory_order_relaxed);
            g_arc_ctr[3].fetch_add(rows, std::memory_order_relaxed);
            if (thr > 0) g_arc_ctr[rows < thr ? 4 : 5].fetch_add(1, std::memory_order_relaxed);
        }
    }
    /* The kernel ends the hold after its second handshake (its reduce is fused with the phase-2
     * push); through the host mailbox early stays 0 and the engine releases by barrier. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    R4D_TRY("ar_twoshot_4rank_exact",
        r4d_ar_twoshot_4rank_exact(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                   in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub, early, early ? in->gate_ctr : 0L,
                                   ar_chain(a, c.numel), ar_xpush(a, c.numel) ? (long)R4D_AR8_FORM_XPUSH : 0L,
                                   r4d_geti_or(a, "timeline", 0)));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_ar_twoshot_8rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 8) return RAD_E_SHAPE;
    if (c.numel > R4D_AR_TWOSHOT_WIDE_MAX_ELEMS) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    const int* weights = ar8_weights_for(in, c.numel);
    /* Even shards keep the four-rank rule (whole words a rank); weighted ones are uneven anyway. */
    const long words16 = c.numel * in->esize / 16;
    if (!weights && words16 % in->world) return RAD_E_SHAPE;
    long off[R4D_MAX_RANKS + 1];
    const long sh_max = r4d_ar_shard_table(words16, in->world, weights, off);
    if (2 * sh_max * 16 > in->slot_bytes) return RAD_E_SCRATCH;
    /* Pieces only move the handshakes; the regions stay at 0 and sh_max, so scratch is as above. */
    const long long asked = r4d_pgeti_or(a->p, a->n_p, "pieces", in->pieces);
    if (asked < 0 || asked > R4D_AR_TS_MAX_PIECES) return RAD_E_INVAL;
    const long long pieces = ar8_pieces_for(in, c.numel, asked);
    /* Both for measuring a board (r4d_selftest --perfar8), never set by the engine: `timeline` a
     * device buffer of nblocks * R4D_AR_TL_WORDS int64 stamps (r4d.h), `form` a schedule other than
     * lockstep (r4d_ar_shards.h). Lockstep is the serving form: on eight R9700 the ring form takes
     * 2-6% less time for 8 and 16 MiB messages, but at TP8 the split form, which includes the ring
     * order, moves neither prefill nor decode beyond run-to-run noise. */
    const long long timeline = r4d_pgeti_or(a->p, a->n_p, "timeline", 0);
    const long long form = r4d_pgeti_or(a->p, a->n_p, "form", R4D_AR8_FORM_LOCKSTEP);
    if (form < R4D_AR8_FORM_LOCKSTEP || form > R4D_AR8_FORM_SPLIT) return RAD_E_INVAL;
    R4D_TRY("ar_twoshot_8rank_exact",
        r4d_ar_twoshot_8rank_exact(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                   in->peer_scratch[3], in->peer_scratch[4], in->peer_scratch[5],
                                   in->peer_scratch[6],
                                   in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                   in->peer_flags[3], in->peer_flags[4], in->peer_flags[5],
                                   in->peer_flags[6],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub, weights, (long)pieces, (long)timeline, (long)form));
    return RAD_OK;
}

/* The tiered-int8 wire. Its slot stride is in bytes, not 16-byte words: the wire is 38 bytes per
 * group of 32.
 *
 * It is the only lossy row at three and four ranks, so a lossy request resolves it at every size.
 * As in r4d_rad_ar_oneshot_2rank_wht6, a message under `min_bytes` (or not whole groups) goes to
 * the exact one-shot. The default floor is the two-rank wire's; blocks declare `min_bytes` from
 * --tp-wire-min-kb, and no four-rank crossover has been measured. In place is safe for the exact
 * two-shot's reason: a thread owns the same 8 elements of a shard in all phases and reads them
 * before writing them, and no peer reads this rank's input. */
/* Three ranks run over the uneven two-shot (r4d_ar_twoshot_Nrank_ti8.hip), so the group count
 * need not divide by three. */
extern "C" int r4d_rad_ar_twoshot_3rank_ti8(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 3) return RAD_E_SHAPE;
    if (c.in->dtype == 2) return RAD_E_DTYPE;

    int group = 0, group_bytes = 0;
    r4d_ar_ti8_dims(&group, &group_bytes);
    if (group <= 0) return RAD_E_DEVICE;
    const long long floor_b = r4d_pgeti_or(a->p, a->n_p, "min_bytes", R4D_AR_WHT6_MIN_BYTES);
    const long n_groups = c.numel / group;
    if ((long long)c.numel * c.in->esize < floor_b || c.numel % group || n_groups < c.in->world)
        return r4d_rad_ar_oneshot_3rank_exact(a, s);
    /* The slot holds two wire images of the longest shard. */
    const long sg = (n_groups + c.in->world - 1) / c.in->world;
    const long wire = (sg * group_bytes + 15) / 16 * 16;
    if (2 * wire > c.in->slot_bytes) return RAD_E_SCRATCH;
    /* nthreads must be a multiple of the encoder's group width; the entry point throws otherwise. */
    if (c.nthreads % 32) return RAD_E_INVAL;

    const ArInst* in = c.in;
    R4D_TRY("ar_twoshot_3rank_ti8",
        r4d_ar_twoshot_3rank_ti8(in->peer_scratch[0], in->peer_scratch[1],
                                 in->peer_flags[0], in->peer_flags[1],
                                 in->my_scratch, in->my_flags, in->my_seq, in->slot_bytes,
                                 c.inp, c.out, c.numel, in->dtype, in->rank,
                                 (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                 c.pub));
    return RAD_OK;
}

/* fn4 ar_lanethreads (r4d_ar_lane_threads_set): the block width of the four-rank tiered-int8 two-shot
 * at `overlap` 1 -- the pipelined prefill's all-reduce, beside the compute lane -- in place of the
 * resolved tunable (4 x 1024 by default). The grid and the shards are unchanged, so every rank still
 * pairs block b with block b, and each element's fold over the ranks is the same. -1 until read. */
static std::atomic<int> g_ar_lane_threads{-1};
/* qwen-amd lever PCP (01.12.2026): ar_lanethreads 257 .. 511 = 256 threads a block AND a PACED PUSH at (value - 256) GB/s a card a
 * direction (the SP rows' raw RS / AG at prefill sizes: ar_lane_pace below; 0 = unpaced = today). The core forwards 0..1024. */
static bool ar_lane_threads_ok(int t) { return t == 0 || t == 256 || t == 512 || t == 1024 || (t > 256 && t < 512); }
static int ar_lane_threads_raw() {
    int v = g_ar_lane_threads.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_AR_LANE_THREADS");
        int t = (e && *e) ? std::atoi(e) : 0;
        if (!ar_lane_threads_ok(t)) t = 0;
        int want = -1;
        g_ar_lane_threads.compare_exchange_strong(want, t, std::memory_order_relaxed);
        v = g_ar_lane_threads.load(std::memory_order_relaxed);
    }
    return v;
}
static int ar_lane_threads() { const int v = ar_lane_threads_raw(); return v > 256 && v < 512 ? 256 : v; }
static int ar_lane_pace() { const int v = ar_lane_threads_raw(); return v > 256 && v < 512 ? v - 256 : 0; }
extern "C" int r4d_ar_lane_threads_set(int threads) {
    if (!ar_lane_threads_ok(threads)) return -1;
    g_ar_lane_threads.store(threads, std::memory_order_relaxed);
    return 1;
}
/* fn4 ar_laneblocks (r4d_ar_lane_blocks_set): the same lane's block count (4 by default, the tunable's
 * axis offers 4 / 8 / 16 / 24) -- 0 the resolved tunable, else 4..24 in steps of 4, still under the flag
 * array's capacity. Every rank switches at the same step release, so block b still pairs with block b;
 * the shards and each element's rank fold do not depend on the count. -1 until read. */
static std::atomic<int> g_ar_lane_blocks{-1};
static int ar_lane_blocks() {
    int v = g_ar_lane_blocks.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_AR_LANE_BLOCKS");
        int b = (e && *e) ? std::atoi(e) : 0;
        if (b < 0 || b > 24 || (b > 2 && (b % 4))) b = 0;   /* 13.11.: 1 / 2 too (227: more lane blocks cost prefill) */
        int want = -1;
        g_ar_lane_blocks.compare_exchange_strong(want, b, std::memory_order_relaxed);
        v = g_ar_lane_blocks.load(std::memory_order_relaxed);
    }
    return v;
}
extern "C" int r4d_ar_lane_blocks_set(int blocks) {
    if (blocks < 0 || blocks > 24 || (blocks > 2 && (blocks % 4))) return -1;   /* 1 / 2: below the tunable's 4 (227) */
    g_ar_lane_blocks.store(blocks, std::memory_order_relaxed);
    return 1;
}
/* qfn-on-ds lever LSK (Qwen loop round 27, QUEUE Q51; rows lane5 / lane6 / lanm1): the lane form's SECOND pair, taken by a
 * launch whose op declares `lane_kind` 1 (qwen4exp's SP-serial ops under RADIANCE_FN4_SPSER_LANE=1: MIXED and serial prefill
 * steps), so lone pipelined prefill and MIXED steps can run different lane forms. A per-step flip of the first pair would race
 * the four rank threads issuing ahead (a block-count mismatch across ranks = a hang); a declared param is fixed per op, and
 * these values change only between steps with every rank thread parked (rad_fn4_switch), as the first pair's. 0 = follow
 * the first pair (today); the same values the first pair takes. -1 until read (RADIANCE_FN4_AR_LANE_THREADS_S / _BLOCKS_S). */
static std::atomic<int> g_ar_lane_threads_s{-1};
static std::atomic<int> g_ar_lane_blocks_s{-1};
static int ar_lane_threads_s() {
    int v = g_ar_lane_threads_s.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_AR_LANE_THREADS_S");
        int t = (e && *e) ? std::atoi(e) : 0;
        if (t != 256 && t != 512 && t != 1024) t = 0;
        int want = -1;
        g_ar_lane_threads_s.compare_exchange_strong(want, t, std::memory_order_relaxed);
        v = g_ar_lane_threads_s.load(std::memory_order_relaxed);
    }
    return v;
}
static int ar_lane_blocks_s() {
    int v = g_ar_lane_blocks_s.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_AR_LANE_BLOCKS_S");
        int b = (e && *e) ? std::atoi(e) : 0;
        if (b < 0 || b > 24 || (b > 2 && (b % 4))) b = 0;
        int want = -1;
        g_ar_lane_blocks_s.compare_exchange_strong(want, b, std::memory_order_relaxed);
        v = g_ar_lane_blocks_s.load(std::memory_order_relaxed);
    }
    return v;
}
extern "C" int r4d_ar_lane_threads_s_set(int threads) {
    if (threads != 0 && threads != 256 && threads != 512 && threads != 1024) return -1;
    g_ar_lane_threads_s.store(threads, std::memory_order_relaxed);
    return 1;
}
extern "C" int r4d_ar_lane_blocks_s_set(int blocks) {
    if (blocks < 0 || blocks > 24 || (blocks > 2 && (blocks % 4))) return -1;
    g_ar_lane_blocks_s.store(blocks, std::memory_order_relaxed);
    return 1;
}
/* The lane form of one `overlap` 1 launch: the second pair where its op declares lane_kind 1 and the pair is set, else the
 * first; 0 = the resolved tunable's (the caller keeps c.nthreads / c.nblocks). */
static void ar_lane_form(const RadArgs* a, int* threads, int* blocks) {
    const bool s = r4d_geti_or(a, "lane_kind", 0) == 1;
    const int ts = s ? ar_lane_threads_s() : 0, bs = s ? ar_lane_blocks_s() : 0;
    *threads = ts > 0 ? ts : ar_lane_threads();
    *blocks = bs > 0 ? bs : ar_lane_blocks();
}

extern "C" int r4d_rad_ar_twoshot_4rank_ti8(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 4) return RAD_E_SHAPE;
    if (c.in->dtype == 2) return RAD_E_DTYPE;

    int group = 0, group_bytes = 0;
    r4d_ar_ti8_dims(&group, &group_bytes);
    if (group <= 0) return RAD_E_DEVICE;
    const long long floor_b = r4d_pgeti_or(a->p, a->n_p, "min_bytes", R4D_AR_WHT6_MIN_BYTES);
    if ((long long)c.numel * c.in->esize < floor_b || c.numel % ((long)group * c.in->world))
        return r4d_rad_ar_oneshot_4rank_exact(a, s);
    /* The slot holds two wire images of one shard, each 16-byte aligned. */
    const long wire = ((c.numel / c.in->world / group) * group_bytes + 15) / 16 * 16;
    if (2 * wire > c.in->slot_bytes) return RAD_E_SCRATCH;
    if (r4d_geti_or(a, "overlap", 0) == 1) {
        const int lt = ar_lane_threads();
        if (lt > 0) c.nthreads = lt;
        const int lb = ar_lane_blocks();
        if (lb > 0) c.nblocks = lb < c.in->max_blocks ? lb : c.in->max_blocks;
    }
    if (c.nthreads % 32) return RAD_E_INVAL;

    const ArInst* in = c.in;
    /* Released after the second handshake, as in the exact two-shot. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    R4D_TRY("ar_twoshot_4rank_ti8",
        r4d_ar_twoshot_4rank_ti8(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                 in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                 in->my_scratch, in->my_flags, in->my_seq, in->slot_bytes,
                                 c.inp, c.out, c.numel, in->dtype, in->rank,
                                 (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                 c.pub, early, early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* ------------------------------------------------------------------ tp8 loop P20: the two-shot's halves
 * reduce_scatter_rows / all_gather_rows (r4d_ar_sp_rows.hip, fn4 SP-hc's kernels unchanged): x [rows][row] in place (`y`
 * absent or x), `row` the row length in elements; whole-row shards of ceil(rows / 4), rank r's rows [r q, (r + 1) q). `raw`
 * 1 is the exact form: the reduce-scatter folds every rank's words in fp32 in ascending source rank and rounds once (the
 * four-rank exact all-reduce's per-element arithmetic, whichever wire that all-reduce takes: plain, XPUSH or coded), the
 * all-gather moves the words as they are; `raw` 0 is the ti8 wire (lossy: no exact caller declares it). One handshake a
 * launch; each op its own instance (its own declare). The raw reduce-scatter pushes interleaved over the peers where this
 * fork's all-reduce would (ar_xpush_form: fn4 ar_xpush 1 from RADIANCE_FN4_AR_XPUSH_MIN elements). */
int r4d_ar_sp_rs_cwe_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2, long peer_flags0, long peer_flags1,
                           long peer_flags2, long my_scratch, long my_flags, long seq_ctrs, long slot_stride_bytes, long buf,
                           long n_rows, long row, long dtype, long rank, long stream, long nblocks, long nthreads, long drain,
                           long acq, long pub, long gate, long gate_ctr, long stage, long stage_bytes, long tl);
static int sp_rows(const RadArgs* a, RadStream s, int op_kind) {
    ArCall c;
    int rc = ar_setup(a, &c, 1, true);   /* the longest shard is checked against the slot below */
    if (rc != RAD_OK) return rc;
    if (c.in->world != 4) return RAD_E_SHAPE;
    if (c.in->dtype == 2) return RAD_E_DTYPE;
    if (c.out != c.inp) return RAD_E_INVAL;                  /* in place only */
    long long row = 0;
    if (!rad_args_geti(a, "row", &row) || row <= 0 || row % 32) return RAD_E_SHAPE;
    if (c.numel % row) return RAD_E_SHAPE;
    const long rows = c.numel / (long)row;
    if (rows < 4) return RAD_E_SHAPE;
    long long raw = 0;
    (void)rad_args_geti(a, "raw", &raw);
    /* qfn-on-ds lever GTO (Qwen loop round 94): all_gather_rows raw 1 with pieces 4 = the transpose form (op 4): x = 4 equal
     * pieces, rank s's quarter of piece p to rank p only (r4d_ar_tr_rows_kernel); refused on the reduce-scatter and the ti8 wire */
    long long pieces = 0;
    (void)rad_args_geti(a, "pieces", &pieces);
    if (pieces != 0 && (pieces != 4 || op_kind != 1 || !raw || rows % 4 || rows / 4 < 4)) return RAD_E_INVAL;
    const int op = pieces ? 4 : op_kind == 0 ? (raw ? 3 : 0) : raw ? 2 : 1;
    /* The longest shard (ceil(rows / 4) rows; the transpose's: ceil(rows / 16)) must fit a slot: raw words, or the ti8 image
     * (38 bytes a 32-element group). */
    const long q = op == 4 ? (rows / 4 + 3) / 4 : (rows + 3) / 4;
    const long need = (op == 2 || op == 3 || op == 4) ? q * (long)row * c.in->esize : q * ((long)row / 32) * 38;
    if (need > c.in->slot_bytes) return RAD_E_SCRATCH;
    /* qfn-on-ds: the Qwen line's fn4 PFF fence forms, its lane block shape and its SDMA route (all off unless switched) */
    ar_fence_apply(a, &c, op == 2 || op == 3 || op == 4);   /* fn4 PFF: the raw halves push through r4d_ar_push16 */
    if (r4d_geti_or(a, "overlap", 0) == 1) {
        int lt = 0, lb = 0;
        ar_lane_form(a, &lt, &lb);   /* lever LSK: lane_kind 1 -> the second pair where set */
        if (lt > 0) c.nthreads = lt;
        if (lb > 0) c.nblocks = lb < c.in->max_blocks ? lb : c.in->max_blocks;
        /* qwen-amd lever PCP: a paced push on the raw RS / AG at prefill sizes -- every thread's push iteration i not before its
         * first + i x pace ticks (wall_clock64, 100 MHz): pace = the block grid's bytes an iteration (nblocks x nthreads x 16 B x 3
         * peers) at P GB/s, in acq bits 12-23 (every other reader masks its own bits). The same words, addresses, fold. */
        const int P = r4d_geti_or(a, "lane_kind", 0) == 1 ? 0 : ar_lane_pace();
        if (P > 0 && (op == 2 || op == 3) && c.numel >= 1048576) {
            const double ns = (double)c.nblocks * (double)c.nthreads * 16.0 * 3.0 / (double)P;   /* bytes / (GB/s) = ns */
            long t = (long)(ns / 10.0 + 0.5);
            if (t < 1) t = 1;
            if (t > 4095) t = 4095;
            c.acq |= (int)(t << 12);
        }
    }
    if (c.nthreads % 32) return RAD_E_INVAL;
    const ArInst* in = c.in;
    /* fn4 SDMA-AR: the raw halves of a prefill piece on the copy engines, over the same whole-row shards (q = ceil(rows /
     * 4) rows a rank); the reduce-scatter's fold is the raw kernel's (fp32 from 0, ascending rank, one rounding). */
    if ((op == 2 || op == 3) && in->dtype == 0 && sdma_route(a, in, c.numel)) {
        long long tab[5];
        for (int sh = 0; sh <= 4; ++sh) {
            const long lo = sh * q < rows ? sh * q : rows;
            tab[sh] = (long long)lo * row * 2 / 16;
        }
        const int src = r4d_sdma_ar_launch_tab(in->sdma, (const void*)c.inp, (void*)c.out, c.numel, tab,
                                               op == 3 ? 1 : 2, (hipStream_t)s);
        if (src != RAD_OK) return src;
        return RAD_OK;
    }
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    /* the raw reduce-scatter pushes interleaved over the peers where the all-reduce would (ar_xpush: fn4 ar_xpush 1 from
     * RADIANCE_FN4_AR_XPUSH_MIN elements, or the launch's `xpush`) */
    const long xp = op == 3 && ar_xpush(a, c.numel) ? 1L : 0L;
    /* qwen-amd profiling: a sampled launch's per-phase stamps (the raw RS / AG; the launch's own `timeline` wins) */
    long tlp = (op == 2 || op == 3 || op == 4) ? (long)r4d_geti_or(a, "timeline", 0) : 0L;
    if (!tlp && (c.acq & 1024) && in->sptl && (op == 2 || op == 3)) {
        const long sg = q * ((long)row / 32);
        int nbu = c.nblocks < 1 ? 16 /* R4D_AR_NB_DESIGN (r4d_ar_wide.h) */ : c.nblocks;
        if (nbu > sg) nbu = (int)sg;
        if (nbu > R4D_AR_TL_BLOCKS) nbu = R4D_AR_TL_BLOCKS;   /* = R4D_AR_WIDE_MAX_BLOCKS (r4d_ar_wide.h's static_assert) */
        tlp = sptl_take(in->sptl, op, rows, nbu);
    }
    /* qwen-amd lever CWE: ar_fence form 11 -> the raw reduce-scatter on the lossless coded wire (a whole-card coding pre-pass into
     * this rank's coarse-grained staging (declared by RADIANCE_FN4_AR_CWE at start), the lane kernel pushes the coded bytes, the
     * owner's fold decodes: the raw form's bytes); the raw form wherever it does not apply (undeclared, not bf16 P2P, the coded
     * regions past a slot or the staging) */
    if (op == 3 && (c.acq & 512) && in->dtype == 0 && in->cwe_stage && !in->host) {
        int cr = 0;
        R4D_TRY("sp_rs_cwe_4rank",
            cr = r4d_ar_sp_rs_cwe_4rank(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                        in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                        in->my_scratch, in->my_flags, in->my_seq, in->slot_bytes,
                                        c.inp, rows, (long)row, in->dtype, in->rank,
                                        (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                        c.pub, early, early ? in->gate_ctr : 0L, in->cwe_stage, in->cwe_stage_bytes, tlp));
        if (cr) return early ? RAD_LINK_ENDED : RAD_OK;
    }
    R4D_TRY("sp_rows_4rank",
        r4d_ar_sp_rows_4rank(op, in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                             in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                             in->my_scratch, in->my_flags, in->my_seq, in->slot_bytes,
                             c.inp, rows, (long)row, in->dtype, in->rank,
                             (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                             c.pub, early, early ? in->gate_ctr : 0L, xp, tlp));
    return early ? RAD_LINK_ENDED : RAD_OK;
}
/* tp8 loop P20 round 2: the instance of a rows collective -- the all-reduce's key {rank, world, dtype, bound}, `bound`
 * the declared bound in elements where given (default numel's top, as ar_init): deepseek41's streams gather (rows of
 * 4 x 5120) names the all-reduce's bound (rows x 5120) and shares its instance, whose slot holds the gather's longest
 * shard (ceil(rows / 4) x 4 x 5120 <= rows x 5120 where the rows are a multiple of four: sp_rows checks it a launch). */
extern "C" int r4d_rad_sp_rows_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    const int dt = r4d_ar_dtype_code(r4d_pgets(p, n_p, "dtype"));
    if (dt < 0) return RAD_E_DTYPE;
    const long long numel = pgeti_hi(p, n_p, "numel", 0);
    const long long bound = pgeti_hi(p, n_p, "bound", numel);
    if (numel <= 0 || bound <= 0) return RAD_E_INVAL;
    ArInst* in = nullptr;
    int rc = acquire(CacheKey{ rank, world, dt, bound, 0, ar_set_of(p, n_p) }, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}
extern "C" int r4d_rad_ar_rs_rows_4rank(const RadArgs* a, RadStream s) { return sp_rows(a, s, 0); }
extern "C" int r4d_rad_ar_ag_rows_4rank(const RadArgs* a, RadStream s) { return sp_rows(a, s, 1); }

/* tp8 loop P26b: all_gather_rows raw 1 of an f32 payload (deepseek41's compressor output kvs, f32 [rows][2 x 512]) -- the raw
 * gather moves 16-byte words whatever they hold, so an f32 row of `row` elements is the bf16 kernel's row of 2 x row words, on
 * the bf16 instance of twice the declared bound (the f32 declare's `bound` in f32 elements names the all-reduce's T x D bf16
 * instance as T x D / 2): no instance of its own, the same slot. Exact: the words as they are. */
extern "C" int r4d_rad_sp_rows_f32_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    if (r4d_ar_dtype_code(r4d_pgets(p, n_p, "dtype")) != 2) return RAD_E_DTYPE;
    const long long numel = pgeti_hi(p, n_p, "numel", 0);
    const long long bound = pgeti_hi(p, n_p, "bound", numel);
    if (numel <= 0 || bound <= 0) return RAD_E_INVAL;
    ArInst* in = nullptr;
    int rc = acquire(CacheKey{ rank, world, 0, 2 * bound, 0, ar_set_of(p, n_p) }, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}
extern "C" int r4d_rad_ar_ag_rows_4rank_f32(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1, true);   /* c.numel counts f32 elements (the tensor's); the slot is checked below in words */
    if (rc != RAD_OK) return rc;
    if (c.in->world != 4 || c.in->dtype != 0) return RAD_E_SHAPE;
    if (c.out != c.inp) return RAD_E_INVAL;
    const RadTensor* xt = r4d_opt(a, AR_X);
    if (!xt || xt->dtype != RAD_F32) return RAD_E_DTYPE;
    long long row = 0, raw = 0;
    if (!rad_args_geti(a, "row", &row) || row <= 0 || row % 16) return RAD_E_SHAPE;
    (void)rad_args_geti(a, "raw", &raw);
    if (!raw) return RAD_E_INVAL;   /* no ti8 wire for f32 */
    if (c.numel % row) return RAD_E_SHAPE;
    const long rows = c.numel / (long)row;
    if (rows < 4) return RAD_E_SHAPE;
    const long wrow = 2 * (long)row;                         /* bf16 words a row */
    const long q = (rows + 3) / 4;
    if (q * wrow * 2 > c.in->slot_bytes) return RAD_E_SCRATCH;
    if (c.nthreads % 32) return RAD_E_INVAL;
    const ArInst* in = c.in;
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    R4D_TRY("sp_rows_4rank_f32",
        r4d_ar_sp_rows_4rank(2, in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                             in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                             in->my_scratch, in->my_flags, in->my_seq, in->slot_bytes,
                             c.inp, rows, wrow, 0, in->rank,
                             (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                             c.pub, early, early ? in->gate_ctr : 0L, 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}
/* qfn-on-ds lever QCG (Qwen loop round 96, QUEUE Q181): all_gather_rows raw 1 of a ONE-BYTE payload (the delta-net mixers'
 * int8 / e4m3 codes, [rows][n_embd]) -- P26b's f32 form the other way: a row of `row` bytes is the bf16 kernel's row of
 * row / 2 words, on the bf16 instance of half the declared bound (the i8 declare's `bound` in bytes names the T x D bf16
 * instance as 2 x T x D): no instance of its own, the same slot. Exact: the words as they are. */
extern "C" int r4d_rad_sp_rows_i8_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    const char* dts = r4d_pgets(p, n_p, "dtype");
    if (!dts || (std::strcmp(dts, "i8") != 0 && std::strcmp(dts, "int8") != 0 && std::strcmp(dts, "fp8_e4m3") != 0))
        return RAD_E_DTYPE;
    const long long numel = pgeti_hi(p, n_p, "numel", 0);
    const long long bound = pgeti_hi(p, n_p, "bound", numel);
    if (numel <= 0 || bound <= 0 || bound % 2) return RAD_E_INVAL;
    ArInst* in = nullptr;
    int rc = acquire(CacheKey{ rank, world, 0, bound / 2, 0, ar_set_of(p, n_p) }, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}
extern "C" int r4d_rad_ar_ag_rows_4rank_i8(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1, true);   /* c.numel counts bytes (the tensor's elements); the slot is checked below in words */
    if (rc != RAD_OK) return rc;
    if (c.in->world != 4 || c.in->dtype != 0) return RAD_E_SHAPE;
    if (c.out != c.inp) return RAD_E_INVAL;
    const RadTensor* xt = r4d_opt(a, AR_X);
    if (!xt || (xt->dtype != RAD_I8 && xt->dtype != RAD_F8E4M3)) return RAD_E_DTYPE;
    long long row = 0, raw = 0;
    if (!rad_args_geti(a, "row", &row) || row <= 0 || row % 64) return RAD_E_SHAPE;
    (void)rad_args_geti(a, "raw", &raw);
    if (!raw) return RAD_E_INVAL;   /* no ti8 wire for codes */
    if (c.numel % row) return RAD_E_SHAPE;
    const long rows = c.numel / (long)row;
    if (rows < 4) return RAD_E_SHAPE;
    const long wrow = (long)row / 2;                         /* bf16 words a row */
    const long q = (rows + 3) / 4;
    if (q * wrow * 2 > c.in->slot_bytes) return RAD_E_SCRATCH;
    ar_fence_apply(a, &c, true);   /* fn4 PFF / L2P: the raw push form, as sp_rows' bf16 gather takes it */
    if (r4d_geti_or(a, "overlap", 0) == 1) {   /* the lane form, as sp_rows takes it */
        int lt = 0, lb = 0;
        ar_lane_form(a, &lt, &lb);
        if (lt > 0) c.nthreads = lt;
        if (lb > 0) c.nblocks = lb < c.in->max_blocks ? lb : c.in->max_blocks;
    }
    if (c.nthreads % 32) return RAD_E_INVAL;
    const ArInst* in = c.in;
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    R4D_TRY("sp_rows_4rank_i8",
        r4d_ar_sp_rows_4rank(2, in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                             in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                             in->my_scratch, in->my_flags, in->my_seq, in->slot_bytes,
                             c.inp, rows, wrow, 0, in->rank,
                             (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                             c.pub, early, early ? in->gate_ctr : 0L, 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}
/* qfn-on-ds lever QCM (Qwen loop round 99, QUEUE Q193): all_gather_rows raw 1 of an f32 payload whose row is a multiple of 4
 * f32 (16 bytes) but not of 16 -- the delta-net mixers' int8 code scales of an SP-serial run, [rows][n_embd / 128] = 20 f32 a
 * row at Flash-Next's 2,560 -- in 16-byte units (r4d_ar_sp_rows.hip op 5: the raw gather kernel walking units instead of
 * 32-element groups; the shard is whole rows as every rows form), on the bf16 instance of twice the bound as P26b's f32 row
 * (r4d_rad_sp_rows_f32_init). The raw push form (ar_fence) and the lane form at overlap 1 as the one-byte row takes them.
 * Exact: the words as they are. A row that is a multiple of 16 f32 is P26b's row's (its priority is higher). */
extern "C" int r4d_rad_ar_ag_rows_4rank_f32n(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1, true);   /* c.numel counts f32 elements (the tensor's); the slot is checked below in words */
    if (rc != RAD_OK) return rc;
    if (c.in->world != 4 || c.in->dtype != 0) return RAD_E_SHAPE;
    if (c.out != c.inp) return RAD_E_INVAL;
    const RadTensor* xt = r4d_opt(a, AR_X);
    if (!xt || xt->dtype != RAD_F32) return RAD_E_DTYPE;
    long long row = 0, raw = 0;
    if (!rad_args_geti(a, "row", &row) || row <= 0 || row % 4) return RAD_E_SHAPE;
    (void)rad_args_geti(a, "raw", &raw);
    if (!raw) return RAD_E_INVAL;   /* no ti8 wire for f32 */
    if (c.numel % row) return RAD_E_SHAPE;
    const long rows = c.numel / (long)row;
    if (rows < 4) return RAD_E_SHAPE;
    const long wrow = 2 * (long)row;                         /* bf16 words a row: a multiple of 8 */
    const long q = (rows + 3) / 4;
    if (q * wrow * 2 > c.in->slot_bytes) return RAD_E_SCRATCH;
    ar_fence_apply(a, &c, true);   /* fn4 PFF / L2P: the raw push form, as sp_rows' bf16 gather takes it */
    if (r4d_geti_or(a, "overlap", 0) == 1) {   /* the lane form, as sp_rows takes it */
        int lt = 0, lb = 0;
        ar_lane_form(a, &lt, &lb);
        if (lt > 0) c.nthreads = lt;
        if (lb > 0) c.nblocks = lb < c.in->max_blocks ? lb : c.in->max_blocks;
    }
    if (c.nthreads % 32) return RAD_E_INVAL;
    const ArInst* in = c.in;
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    R4D_TRY("sp_rows_4rank_f32n",
        r4d_ar_sp_rows_4rank(5, in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                             in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                             in->my_scratch, in->my_flags, in->my_seq, in->slot_bytes,
                             c.inp, rows, wrow, 0, in->rank,
                             (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                             c.pub, early, early ? in->gate_ctr : 0L, 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}
/* ------------------------------------------------------------------ the fused all-reduce + norm */

enum { AL_X = 0, AL_RESID, AL_W, AL_Q, AL_SCALE, AL_OUTBF16, AL_WPOST };

extern "C" int r4d_rad_ar_ln_had_quant_i8(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;

    const RadTensor* x  = r4d_opt(a, AL_X);
    const RadTensor* rs = r4d_opt(a, AL_RESID);
    const RadTensor* w  = r4d_opt(a, AL_W);
    const RadTensor* q  = r4d_opt(a, AL_Q);
    const RadTensor* sc = r4d_opt(a, AL_SCALE);
    const RadTensor* ob = r4d_opt(a, AL_OUTBF16);
    if (!x || !w || !q || !sc) return RAD_E_INVAL;
    if (x->rank < 2 || q->rank < 2) return RAD_E_SHAPE;
    /* A workgroup owns whole rows and walks them with vector loads, so nothing may be pitched. */
    if (!r4d_contig(x) || !r4d_contig(q) || !r4d_contig(w) || !r4d_contig(sc))
        return RAD_E_STRIDE;
    if (rs && !r4d_contig(rs)) return RAD_E_STRIDE;
    if (ob && !r4d_contig(ob)) return RAD_E_STRIDE;

    const long long K = x->shape[x->rank - 1];
    long long M = 1;
    for (uint32_t i = 0; i + 1 < x->rank; ++i) M *= x->shape[i];
    if (M < 1 || K < 1) return RAD_E_SHAPE;
    if (M * K > in->max_numel) return RAD_E_SHAPE;

    const long long had  = r4d_geti_or(a, "group", 0);
    const int       wire = (int)r4d_geti_or(a, "wire", 0);
    const float     eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float     wadd = (float)r4d_getf(a, "wadd", 0.0);

    /* Everything the entry point throws about, checked here. */
    if (K % 16) return RAD_E_SHAPE;
    if (had < 2 || (had & (had - 1))) return RAD_E_INVAL;
    if (had != 128 && had != 256 && had != 512) return RAD_E_SHAPE;
    if (K % had) return RAD_E_SHAPE;
    if (wire != 0 && wire != 6) return RAD_E_INVAL;
    if (wire == 6) {
        int stage_bits = 0, chunk_elems = 0, chunk_bytes = 0, scale_bytes = 0;
        r4d_ar_ln_wire_dims(&stage_bits, &chunk_elems, &chunk_bytes, &scale_bytes);
        if (chunk_elems <= 0 || K % chunk_elems) return RAD_E_SHAPE;
    }

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    int nthreads = cfgv.nthreads;
    if (nthreads != 128 && nthreads != 256 && nthreads != 512 && nthreads != 1024)
        return RAD_E_INVAL;
    /* The entry point clamps nblocks to M (a block owns whole rows); clamping here too keeps the
     * shim's count equal to the kernel's. */
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(M * K * 2 / 16, in->max_blocks);
    if (nblocks > (int)M) nblocks = (int)M;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;   // a tuned count under R4D_AR_MAX_BLOCKS too
    /* LDS floor on the block count. The compressed wire stages every row a block owns, so a count
     * chosen for the push alone can exceed LDS (at K = 5120, more than two rows per block). Raise
     * the count to the kernel's floor; refuse shapes no count within the flag capacity serves.
     * Block count changes no bytes, since every reduction closes over one row. */
    const int nb_min = r4d_ar_ln_blocks_min((int)M, (int)K, (int)had, nthreads, wire);
    if (nb_min < 1 || nb_min > in->max_blocks) return RAD_E_SHAPE;
    if (nblocks < nb_min) nblocks = nb_min;

    R4D_TRY("ar_ln_had_quant_i8",
        r4d_ar_ln_had_quant_i8(in->peer_scratch[0], in->my_scratch, in->peer_flags[0],
                               in->my_flags, in->my_seq, in->slot16,
                               r4d_addr(x), r4d_addr(rs), r4d_addr(w), r4d_addr(ob),
                               r4d_addr(q), r4d_addr(sc),
                               (int)M, (int)K, (int)had, eps, wadd,
                               (long)(uintptr_t)s, nblocks, nthreads, cfgv.drain, cfgv.acq,
                               wire, in->my_stage));
    return RAD_OK;
}

/* The fp8 counterpart: the int8 shim without the Hadamard rotation.
 *
 * `x` is inout here, unlike the int8 form (which keeps the reduced row in LDS): the reduced row is
 * stored back as the standalone all-reduce does, so other readers of `x` see the unfused pair's
 * bytes. This holds on both wires.
 *
 * `wire` is passed through: 0 for exact bf16, 6 for the rotated 6-bit payload. The architecture
 * chooses it as the standalone `all_reduce` row would (lossy wire allowed, group tiles the message,
 * size above --tp-wire-min-kb), and both ranks decide on the same T. A wire-6 chunk that would
 * straddle a row is refused as a shape. */
/* `hi8`: ar_rmsnorm_had_quant_i8g, the same with had_quant_act_i8g's quantiser on the norm's pass
 * (int8 codes, K whole 128s, no post-norm). */
static int rad_ar_rmsnorm_quant(const RadArgs* a, RadStream s, bool hi8) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;

    const RadTensor* x  = r4d_opt(a, AL_X);
    const RadTensor* rs = r4d_opt(a, AL_RESID);
    const RadTensor* w  = r4d_opt(a, AL_W);
    const RadTensor* q  = r4d_opt(a, AL_Q);
    const RadTensor* sc = r4d_opt(a, AL_SCALE);
    const RadTensor* ob = r4d_opt(a, AL_OUTBF16);
    /* ar_rmsnorm_quant_fp8's optional post-norm (Gemma 3's sandwich); ar_ln_had_quant_i8 has no
     * seventh operand, and this function serves only the fp8 op and its rotated int8 twin. */
    const RadTensor* wpo = r4d_opt(a, AL_WPOST);
    if (!x || !w || !q || !sc) return RAD_E_INVAL;
    if (hi8 && q->dtype != RAD_I8) return RAD_E_DTYPE;
    if (hi8 && wpo) return RAD_E_UNSUPPORTED;
    if (!r4d_contig(w)) return RAD_E_STRIDE;
    if (wpo && (!rs || !r4d_contig(wpo) || r4d_numel(wpo) != r4d_numel(w) || wpo->dtype != w->dtype))
        return RAD_E_SHAPE;

    /* Rank 2 everywhere, as in rmsnorm_quant_fp8: a norm has a gain per channel, so flattening
     * everything after dim 0 into the row would put one gain across several heads. */
    if (x->rank != 2 || q->rank != 2 || sc->rank != 2) return RAD_E_SHAPE;
    if (ob && ob->rank != 2) return RAD_E_SHAPE;
    const long long M = x->shape[0], K = x->shape[1];
    if (M < 1 || K < 1) return RAD_E_SHAPE;
    if (M * K > in->max_numel) return RAD_E_SHAPE;
    /* A row must be whole 16B words, since a block pushes its rows as words. */
    if (K % 8) return RAD_E_SHAPE;

    const long long grp = r4d_quant_act_fp8_group();
    const long long nkb = (K + grp - 1) / grp;
    if (r4d_geti_or(a, "group", grp) != grp) return RAD_E_SHAPE;
    if (hi8 && K % grp) return RAD_E_SHAPE;
    if (r4d_numel(w) != K) return RAD_E_SHAPE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (q->shape[0] != M || q->shape[1] != K) return RAD_E_SHAPE;
    if (sc->shape[0] != M || sc->shape[1] != nkb) return RAD_E_SHAPE;
    if (ob && (ob->shape[0] != M || ob->shape[1] != K)) return RAD_E_SHAPE;
    if (rs && (rs->rank != 2 || rs->shape[0] != M || rs->shape[1] != K)) return RAD_E_SHAPE;
    /* x is the message, so it must be tight; other operands may be pitched. */
    const long long xp = r4d_row_pitch(x), qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    const long long yp = ob ? r4d_row_pitch(ob) : 0, rp = rs ? r4d_row_pitch(rs) : 0;
    if (xp < 0 || qp < 0 || sp < 0 || yp < 0 || rp < 0) return RAD_E_STRIDE;
    if (xp != K) return RAD_E_STRIDE;

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    /* Gain dtype comes from the operand, as in rmsnorm_quant_fp8's shim. */
    const int w_f32 = w->dtype == RAD_F32;

    const int wire = (int)r4d_geti_or(a, "wire", 0);
    if (wire != 0 && wire != 6) return RAD_E_INVAL;
    if (wire == 6) {
        const int ce = r4d_ar_rmsnorm_quant_fp8_chunk_elems();
        /* Whole 64-element groups a row; the last 512-element chunk may be partial (padded). */
        if (ce <= 0 || K % 64) return RAD_E_SHAPE;
        /* This rank's packed-half side buffer exists for every bf16 instance; missing means a
         * broken init. */
        if (!in->locpack) return RAD_E_STATE;
        /* The padded message must fit: payload (3/4 byte an element) in the peer slot's half and
         * in locpack's, the bf16 scales in the slot's other half, the f32 ones in locpack after
         * half the slot (its allocation: a sixteenth of the slot plus a page). */
        const long long chunks = M * ((K + ce - 1) / ce), groups = chunks * (ce / 64);
        if (chunks * (ce * 6 / 8) > in->slot_bytes / 2 || groups * 2 > in->slot_bytes / 2 ||
            groups * 4 > in->slot_bytes / 16 + 4096)
            return RAD_E_SHAPE;
    }

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    /* The width is the standalone rmsnorm_quant_fp8's, r4d_act_threads(M, n) (1024 up to 32 rows,
     * 512 above): zero means that, resolved from M by the entry point. The sums fold in
     * kR4dSumLanes' partition at every width, so the width changes no bytes; it is not tuned here.
     * The tuned block count, drain and acq change no bytes either and are honoured. */
    const int nthreads = 0;
    /* One block per row, the norm's shape rather than the all-reduce's. The push saturates the
     * fabric at four blocks, but the norm serialises the rows a block owns, which costs more than
     * the saved dispatch; M is 8 to 64 at decode, a block count the fabric handles. nb_cap (24, the
     * push's number) is the wrong ceiling: at M = 64 it would serialise three rows per block.
     *
     * Cap at 256. The wire alone prefers ~64 blocks, but a 2048-row chunk at 64 gives each block 32
     * serial rows, costing several times what the wire gains; 256 is the combined knee and 512 is
     * within noise. At decode, nblocks is simply M.
     *
     * Block count changes no bytes: a block owns whole rows, the wire's 512-element chunk tiles a
     * row, and every reduction closes over one row. A tuned `nblocks` may name a smaller count; the
     * entry point refuses one whose LDS does not fit. The caps bound the flag array. */
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)M;
    if (nblocks > (int)M) nblocks = (int)M;
    constexpr int kNbCap = 256;
    if (nblocks > kNbCap) nblocks = kNbCap;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (nblocks < 1) nblocks = 1;

    const int e = hi8
        ? r4d_ar_rmsnorm_had_quant_i8g(
              in->peer_scratch[0], in->my_scratch,
              in->peer_flags[0], in->my_flags, in->my_seq,
              in->slot16, r4d_addr(x), r4d_addr(rs), r4d_addr(w), r4d_addr(ob), r4d_addr(q),
              r4d_addr(sc), (int)M, (int)K, eps, wadd, w_f32,
              (int)rp, (int)yp, (int)qp, (int)sp,
              (long)(uintptr_t)s, nblocks, nthreads, cfgv.drain, cfgv.acq, wire,
              in->locpack, in->slot_bytes / 2, in->my_stage)
        : r4d_ar_rmsnorm_quant_fp8(
              in->peer_scratch[0], in->my_scratch,
              in->peer_flags[0], in->my_flags, in->my_seq,
              in->slot16, r4d_addr(x), r4d_addr(rs), r4d_addr(w), r4d_addr(ob), r4d_addr(q),
              r4d_addr(sc), (int)M, (int)K, eps, wadd, w_f32,
              (int)rp, (int)yp, (int)qp, (int)sp,
              (long)(uintptr_t)s, nblocks, nthreads, cfgv.drain, cfgv.acq, wire,
              in->locpack, in->slot_bytes / 2, wpo ? r4d_addr(wpo) : 0, in->my_stage);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r4d_rad_ar_rmsnorm_quant_fp8(const RadArgs* a, RadStream s) {
    return rad_ar_rmsnorm_quant(a, s, false);
}

extern "C" int r4d_rad_ar_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    return rad_ar_rmsnorm_quant(a, s, true);
}

/* The all-reduce and the sandwich-norm junction after it, int8 out: exact `all_reduce` of `x`, then
 * `rmsnorm_quant_i8` (post-norm of the reduced x, residual add, scalar, norm and the per-row int8
 * quantiser the w4a8 skinny GEMM reads). Operands are rmsnorm_quant_i8's with `x` inout, since the
 * reduced sum lands back in it. Exact wire only; a lossy deployment keeps the standalone
 * all-reduce. Width and block count as in ar_rmsnorm_quant_fp8. */
enum { AQ8_X = 0, AQ8_RES, AQ8_W, AQ8_Q, AQ8_S, AQ8_Y, AQ8_WP, AQ8_SC };

/* The operands and their rules, the same at every width. `grp`: quant_act_i8g's grid
 * (ar_rmsnorm_quant_i8g), a scale per (row, 128 columns) and K in whole groups. */
struct ArQ8Args {
    const RadTensor *x = nullptr, *rs = nullptr, *w = nullptr, *q = nullptr, *sc = nullptr;
    const RadTensor *ob = nullptr, *wp = nullptr, *sl = nullptr;
    long long M = 0, K = 0, yp = 0, rp = 0;
};

static int ar_q8_args(const RadArgs* a, const ArInst* in, ArQ8Args* o, bool grp = false) {
    const RadTensor* x  = o->x  = r4d_opt(a, AQ8_X);
    const RadTensor* rs = o->rs = r4d_opt(a, AQ8_RES);
    const RadTensor* w  = o->w  = r4d_opt(a, AQ8_W);
    const RadTensor* q  = o->q  = r4d_opt(a, AQ8_Q);
    const RadTensor* sc = o->sc = r4d_opt(a, AQ8_S);
    const RadTensor* ob = o->ob = r4d_opt(a, AQ8_Y);
    const RadTensor* wp = o->wp = r4d_opt(a, AQ8_WP);
    const RadTensor* sl = o->sl = r4d_opt(a, AQ8_SC);
    if (!x || !w || !q || !sc) return RAD_E_INVAL;
    if ((wp || sl) && !rs) return RAD_E_INVAL;
    if (!r4d_contig(w) || (wp && !r4d_contig(wp))) return RAD_E_STRIDE;
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32) return RAD_E_DTYPE;
    long long M = 0, K = 0;
    if (r4d_rows_of(x, &M, &K) != RAD_OK) return RAD_E_SHAPE;
    if (M * K > in->max_numel) return RAD_E_SHAPE;
    if (K % 16 || (grp && K % 128)) return RAD_E_SHAPE;
    if (r4d_numel(w) != K || (w->dtype != RAD_F32 && w->dtype != RAD_BF16)) return RAD_E_DTYPE;
    if (wp && (r4d_numel(wp) != K || wp->dtype != w->dtype)) return RAD_E_SHAPE;
    if (sl && (r4d_numel(sl) != 1 || (sl->dtype != RAD_F32 && sl->dtype != RAD_BF16))) return RAD_E_SHAPE;
    if (r4d_numel(q) != M * K || !r4d_contig(q)) return RAD_E_SHAPE;
    if (r4d_numel(sc) != M * (grp ? K / 128 : 1) || !r4d_contig(sc)) return RAD_E_SHAPE;
    if (ob && r4d_numel(ob) != M * K) return RAD_E_SHAPE;
    if (rs && r4d_numel(rs) != M * K) return RAD_E_SHAPE;
    const long long xp = r4d_row_pitch(x), yp = ob ? r4d_row_pitch(ob) : 0, rp = rs ? r4d_row_pitch(rs) : 0;
    if (xp != K || yp < 0 || rp < 0) return RAD_E_STRIDE;   /* x is the message: tight */
    if (r4d_geti_or(a, "wire", 0) != 0) return RAD_E_INVAL;
    o->M = M; o->K = K; o->yp = yp; o->rp = rp;
    return RAD_OK;
}

static int rad_ar_rmsnorm_quant_i8(const RadArgs* a, RadStream s, bool grp) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    ArQ8Args v;
    const int arc = ar_q8_args(a, in, &v, grp);
    if (arc != RAD_OK) return arc;
    const long long M = v.M, K = v.K;

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)M;
    if (nblocks > (int)M) nblocks = (int)M;
    if (nblocks > 256) nblocks = 256;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    if (nblocks < 1) nblocks = 1;
    const int e = r4d_ar_rmsnorm_quant_i8(
        in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
        in->slot16, r4d_addr(v.x), r4d_addr(v.rs), r4d_addr(v.w), r4d_addr(v.wp), r4d_addr(v.sl),
        v.sl ? (v.sl->dtype == RAD_F32) : 0, r4d_addr(v.ob), r4d_addr(v.q), r4d_addr(v.sc), (int)M,
        (int)K, (float)r4d_getf(a, "eps", 1e-6), (float)r4d_getf(a, "wadd", 0.0),
        v.w->dtype == RAD_F32, (int)v.rp, (int)v.yp, (long)(uintptr_t)s, nblocks, cfgv.drain,
        cfgv.acq, grp ? 1 : 0, in->my_stage);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r4d_rad_ar_rmsnorm_quant_i8(const RadArgs* a, RadStream s) {
    return rad_ar_rmsnorm_quant_i8(a, s, false);
}

/* The same at quant_act_i8g's grid (rmsnorm_quant_i8g's junction): two ranks only. A four-rank
 * deployment declares it, finds no row, and issues the all-reduce apart. */
extern "C" int r4d_rad_ar_rmsnorm_quant_i8g(const RadArgs* a, RadStream s) {
    return rad_ar_rmsnorm_quant_i8(a, s, true);
}

/* The same at four ranks, on the wide family's one-shot transport (r4d_rmsnorm_quant_i8.hip's
 * ar_rmsnorm_quant_i8_wide_kernel), the one ar_hc_write_4rank rides, with the junction as its
 * epilogue. The operands and the norm's width are the two-rank form's. The block count is one per
 * row, capped by the wide family's flag array in the launcher and by the instance here. The
 * instance is the four-rank family's {rank, 4, bf16, M_hi * n} (ar_hc_wide_init), so it is a
 * standalone all_reduce band's where the two bounds agree, which is safe on one stream for the
 * reason that init gives. The plugin issues it only at one-shot heights: each rank sends three
 * times the message, which the two-shot the standalone takes above them does not. */
extern "C" int r4d_rad_ar_rmsnorm_quant_i8_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    ArQ8Args v;
    const int arc = ar_q8_args(a, in, &v);
    if (arc != RAD_OK) return arc;

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : (int)v.M;
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    /* Above one-shot heights (the plugin's fold band at 5 rows and up), the `tail` axis's form:
     * the standalone two-shot over words on the blocks the standalone all_reduce would take for
     * this message (nb_for_shard), with the junction as its tail; its two counters are words of the
     * instance's zeroed sequence allocation past the landed counter (r4d_ar_seq.h). P2P only. */
    int tail_nbt = 0;
    if (r4d_cfg_ar_tail(a) && v.M >= 5 && !in->host) {
        const long words16 = (long)v.M * v.K / 8;
        tail_nbt = nb_for_shard(words16 / in->world, in->nb_cap > 24 ? 24 : in->nb_cap);
        if (tail_nbt > in->max_blocks) tail_nbt = in->max_blocks;
    }
    const long tail_ctr = in->my_seq + (2L * in->max_blocks + 8) * 4;
    /* `sp` (0 unless asked): the all-reduce split around the junction, P2P only. The host mailbox
     * runs the whole form, which leaves every byte the split one does. */
    const long long sp = r4d_geti_or(a, "sp", 0);
    if (sp < 0 || sp > 2) return RAD_E_INVAL;
    /* The junction after the last handshake is local, so either form releases there. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const int e = r4d_ar_rmsnorm_quant_i8_4rank(
        in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
        in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
        in->my_scratch, in->my_flags, in->my_seq, in->slot16,
        r4d_addr(v.x), r4d_addr(v.rs), r4d_addr(v.w), r4d_addr(v.wp), r4d_addr(v.sl),
        v.sl ? (v.sl->dtype == RAD_F32) : 0, r4d_addr(v.ob), r4d_addr(v.q), r4d_addr(v.sc),
        (int)v.M, (int)v.K, (float)r4d_getf(a, "eps", 1e-6), (float)r4d_getf(a, "wadd", 0.0),
        v.w->dtype == RAD_F32, (int)v.rp, (int)v.yp, (int)in->rank, (long)(uintptr_t)s, nblocks,
        cfgv.drain, cfgv.acq, cfgv.pub, early, early ? in->gate_ctr : 0L, tail_ctr, tail_nbt,
        r4d_geti_or(a, "chain", 0) != 0 ? 1 : 0, in->host ? 0 : (int)sp);
    if (e != 0) return RAD_E_SHAPE;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* The all-reduce with the gated residual write: `all_reduce` of `y`, then `hc_write` of the reduced
 * `y` into `h`, in one kernel. A block whose output feeds a hyper-connection write skips its own
 * collective when this runs.
 *
 * `y` is the message, pushed as 16B words, so it must be tight. The streams may be pitched; n and
 * the pitch being multiples of eight keep every write whole 16B words.
 *
 * `wire` (0 exact bf16, 6 rotated 6-bit) belongs to the op, not the message: the architecture
 * declares one op per wire and issues the one ar_wire_is_exact picks for the step, decided on both
 * ranks from the same T. A wire-6 op is 6 at every size, with no floor. */
enum { AH_Y = 0, AH_INJ, AH_H };

/* ---- ar_gather_hc_write: moe_gather, then ar_hc_write, in one kernel. Operands:
 *   [0] y_expert  [1] expert_w  [2] sorted_tok  [3] shared?  [4] shared_gate?  [5] y  [6] inj  [7] h
 * The first five are moe_gather's and the last three ar_hc_write's. `wire` is as in ar_hc_write;
 * wire 6 builds its slot table in LDS at every size and needs no scratch. */
enum { AG_YE = 0, AG_EW, AG_SORTED, AG_SH, AG_SG, AG_Y, AG_INJ, AG_H };

/* ar_gather_hc_write's operand and shape rules at every width: moe_gather's five operands,
 * ar_hc_write's three, and the inverse table's scratch. */
struct GatherHcWriteArgs {
    const RadTensor *ye = nullptr, *ew = nullptr, *so = nullptr, *sh = nullptr, *sg = nullptr;
    const RadTensor *y = nullptr, *inj = nullptr, *h = nullptr;
    long long M = 0, n = 0, hc = 0, top_k = 0, irow = 0, hrow = 0;
    long long ye_ld = 0, ew_ld = 0, sh_ld = 0, sg_ld = 0;
    int sig = 0, wire = 0;
    bool has_inv = false;
};

static int ar_gather_hc_write_args(const RadArgs* a, const ArInst* in, GatherHcWriteArgs* o) {
    const RadTensor* ye  = r4d_opt(a, AG_YE);
    const RadTensor* ew  = r4d_opt(a, AG_EW);
    const RadTensor* so  = r4d_opt(a, AG_SORTED);
    const RadTensor* sh  = r4d_opt(a, AG_SH);
    const RadTensor* sg  = r4d_opt(a, AG_SG);
    const RadTensor* y   = r4d_opt(a, AG_Y);
    const RadTensor* inj = r4d_opt(a, AG_INJ);
    const RadTensor* h   = r4d_opt(a, AG_H);
    if (!ye || !ew || !so || !y || !inj || !h) return RAD_E_INVAL;
    if ((sh != nullptr) != (sg != nullptr)) return RAD_E_INVAL;
    if (y->rank != 2 || inj->rank != 2 || h->rank != 2) return RAD_E_SHAPE;
    const long long M = y->shape[0], n = y->shape[1];
    const long long hc = r4d_geti_or(a, "hc", 0);
    const long long top_k = r4d_geti_or(a, "top_k", 0);
    if (M < 1 || n < 1 || hc < 1 || hc > 8 || top_k < 1) return RAD_E_SHAPE;
    if (M * n > in->max_numel) return RAD_E_SHAPE;
    if (n % 8) return RAD_E_SHAPE;
    if (inj->shape[0] < M || inj->shape[1] != hc) return RAD_E_SHAPE;
    if (h->shape[0] < M || h->shape[1] != hc * n) return RAD_E_SHAPE;
    if (!r4d_contig(y)) return RAD_E_STRIDE;
    const long long irow = r4d_row_pitch(inj), hrow = r4d_row_pitch(h);
    if (irow < 0 || hrow < 0) return RAD_E_STRIDE;
    if (hrow % 8) return RAD_E_ALIGN;
    if (!r4d_aligned(y->data, 16) || !r4d_aligned(h->data, 16)) return RAD_E_ALIGN;

    /* moe_gather's side: its pitches and the shared-arm pair. */
    const long long T = M * top_k;
    long long Te = 0, Mw = 0;
    const long long ye_ld = r4d_rows_pitch(ye, n, &Te);
    const long long ew_ld = r4d_rows_pitch(ew, top_k, &Mw);
    if (ye_ld < 0 || ew_ld < 0 || Te < T || Mw < M) return RAD_E_STRIDE;
    if (so->dtype != RAD_I32 || !r4d_contig(so) || r4d_numel(so) < T) return RAD_E_SHAPE;
    if (ye->dtype != RAD_BF16 || ew->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (ye_ld % 8 || !r4d_aligned(ye->data, 16)) return RAD_E_ALIGN;
    long long sh_ld = 0, sg_ld = 0, shrows = 0, sgrows = 0;
    int sig = 0;
    if (sh) {
        if (sh->dtype != RAD_BF16 || sg->dtype != RAD_BF16) return RAD_E_DTYPE;
        sh_ld = r4d_rows_pitch(sh, n, &shrows);
        sg_ld = r4d_rows_pitch(sg, 1, &sgrows);
        if (sh_ld < 0 || sg_ld < 0 || shrows < M || sgrows < M) return RAD_E_STRIDE;
        const char* const act = r4d_gets(a, "act");
        if (act && !std::strcmp(act, "sigmoid"))  sig = 1;
        else if (act && std::strcmp(act, "none")) return RAD_E_UNSUPPORTED;
    }

    const int wire = (int)r4d_geti_or(a, "wire", 0);
    if (wire != 0 && wire != 6) return RAD_E_INVAL;

    o->ye = ye; o->ew = ew; o->so = so; o->sh = sh; o->sg = sg;
    o->y = y; o->inj = inj; o->h = h;
    o->M = M; o->n = n; o->hc = hc; o->top_k = top_k; o->irow = irow; o->hrow = hrow;
    o->ye_ld = ye_ld; o->ew_ld = ew_ld; o->sh_ld = sh_ld; o->sg_ld = sg_ld;
    o->sig = sig; o->wire = wire;
    o->has_inv = a->scratch && a->scratch_bytes >= T * (long long)sizeof(int);
    return RAD_OK;
}

extern "C" int r4d_rad_ar_gather_hc_write(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    GatherHcWriteArgs g;
    const int arc = ar_gather_hc_write_args(a, in, &g);
    if (arc != RAD_OK) return arc;
    const RadTensor* const ye = g.ye;
    const RadTensor* const ew = g.ew;
    const RadTensor* const so = g.so;
    const RadTensor* const sh = g.sh;
    const RadTensor* const sg = g.sg;
    const RadTensor* const y = g.y;
    const RadTensor* const inj = g.inj;
    const RadTensor* const h = g.h;
    const long long M = g.M, n = g.n, hc = g.hc, top_k = g.top_k, irow = g.irow, hrow = g.hrow;
    const long long ye_ld = g.ye_ld, ew_ld = g.ew_ld, sh_ld = g.sh_ld, sg_ld = g.sg_ld;
    const int sig = g.sig, wire = g.wire;
    const bool has_inv = g.has_inv;

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long words16 = (long)(M * n * 2 / 16);
    if (wire == 6) {
        if (!in->locpack) return RAD_E_STATE;
        int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, R4D_AR_WHT6_NB_CAP);
        if (nblocks > in->max_blocks) nblocks = in->max_blocks;
        const long gate = link_gate(a), early = in->host ? 0L : gate;
        const int rc = r4d_ar_hc_write_wht6(
            in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
            in->locpack, in->slot_bytes, in->slot_bytes / 2, r4d_addr(y), r4d_addr(inj),
            r4d_addr(h), (long)M, (long)n, (long)hc, (long)irow, (long)hrow, r4d_addr(ye),
            r4d_addr(ew), r4d_addr(so), sh ? r4d_addr(sh) : 0L, sh ? r4d_addr(sg) : 0L,
            (long)ye_ld, (long)ew_ld, (long)sh_ld, (long)sg_ld, (long)top_k, (long)sig,
            (long)(uintptr_t)s, nblocks, R4D_AR_WHT6_FUSED_THREADS, cfgv.drain, cfgv.acq,
            early, early ? in->gate_ctr : 0L, in->my_stage);
        if (rc != 0) return RAD_E_SHAPE;
        return early ? RAD_LINK_ENDED : RAD_OK;
    }
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;

    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const int rc = r4d_ar_gather_hc_write(
        in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
        in->slot16, r4d_addr(y), r4d_addr(inj), r4d_addr(h), (long)M, (long)n, (long)hc,
        (long)irow, (long)hrow, r4d_addr(ye), r4d_addr(ew), r4d_addr(so),
        sh ? r4d_addr(sh) : 0L, sh ? r4d_addr(sg) : 0L, (long)ye_ld, (long)ew_ld, (long)sh_ld,
        (long)sg_ld, (long)top_k, (long)sig, (long)(uintptr_t)s, nblocks, cfgv.nthreads,
        cfgv.drain, cfgv.acq, has_inv ? (long)(uintptr_t)a->scratch : 0L, early,
        early ? in->gate_ctr : 0L, in->my_stage,
        r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M, kChainFamAr) ? 1L : 0L);
    if (rc != 0) return RAD_E_SHAPE;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* Four ranks, exact wire only: r4d_rad_ar_hc_write_4rank with the gather in front, on an instance
 * from r4d_rad_ar_hc_wide_init. Issued only on steps whose write takes the exact fused form
 * (ar_exact_write_takes, arch/common/rad_fp8.h) and whose gather is a single pass. The block count
 * is the write's rule, widened by the launcher until a block's slot table fits in LDS, or, when
 * that needs more blocks and scratch is present, kept and served from the inverse table. */
extern "C" int r4d_rad_ar_gather_hc_write_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    GatherHcWriteArgs g;
    const int arc = ar_gather_hc_write_args(a, in, &g);
    if (arc != RAD_OK) return arc;
    if (g.wire != 0) return RAD_E_UNSUPPORTED;

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long words16 = (long)(g.M * g.n * 2 / 16);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    const long gate = link_gate(a), early = in->host ? 0L : gate;

    R4D_TRY("ar_gather_hc_write_4rank",
        r4d_ar_gather_hc_write_4rank_c(
            in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
            r4d_addr(g.y), r4d_addr(g.inj), r4d_addr(g.h), (long)g.M, (long)g.n, (long)g.hc,
            (long)g.irow, (long)g.hrow, r4d_addr(g.ye), r4d_addr(g.ew), r4d_addr(g.so),
            g.sh ? r4d_addr(g.sh) : 0L, g.sh ? r4d_addr(g.sg) : 0L, (long)g.ye_ld,
            (long)g.ew_ld, (long)g.sh_ld, (long)g.sg_ld, (long)g.top_k, (long)g.sig,
            (long)in->rank, (long)(uintptr_t)s, nblocks, cfgv.nthreads, cfgv.drain, cfgv.acq,
            cfgv.pub, g.has_inv ? (long)(uintptr_t)a->scratch : 0L, early,
            early ? in->gate_ctr : 0L,
            r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(g.M, kChainFamAr) ? 1L : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* moe_gather + the four-rank exact all-reduce (moe_gather_all_reduce): ar_gather_hc_write_4rank's
 * launch at hc 0, which writes no stream -- the kernel's write loop runs over no stream and never
 * reads `inj` or `h`. Operands as ar_gather_hc_write's first six; the same instance, block rule and
 * release (RAD_LINK_ENDED over P2P). */
extern "C" int r4d_rad_moe_gather_ar_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    const RadTensor* ye = r4d_opt(a, AG_YE);
    const RadTensor* ew = r4d_opt(a, AG_EW);
    const RadTensor* so = r4d_opt(a, AG_SORTED);
    const RadTensor* sh = r4d_opt(a, AG_SH);
    const RadTensor* sg = r4d_opt(a, AG_SG);
    const RadTensor* y  = r4d_opt(a, AG_Y);
    if (!ye || !ew || !so || !y) return RAD_E_INVAL;
    if ((sh != nullptr) != (sg != nullptr)) return RAD_E_INVAL;
    if (y->rank != 2) return RAD_E_SHAPE;
    const long long M = y->shape[0], n = y->shape[1];
    const long long top_k = r4d_geti_or(a, "top_k", 0);
    if (M < 1 || n < 1 || top_k < 1 || top_k > 64) return RAD_E_SHAPE;
    if (M * n > in->max_numel) return RAD_E_SHAPE;
    if (n % 8) return RAD_E_SHAPE;
    if (!r4d_contig(y)) return RAD_E_STRIDE;
    if (!r4d_aligned(y->data, 16)) return RAD_E_ALIGN;
    const long long T = M * top_k;
    long long Te = 0, Mw = 0;
    const long long ye_ld = r4d_rows_pitch(ye, n, &Te);
    const long long ew_ld = r4d_rows_pitch(ew, top_k, &Mw);
    if (ye_ld < 0 || ew_ld < 0 || Te < T || Mw < M) return RAD_E_STRIDE;
    if (so->dtype != RAD_I32 || !r4d_contig(so) || r4d_numel(so) < T) return RAD_E_SHAPE;
    /* The slot weights as moe_gather takes them: bf16, or f32 (DeepSeek-V4.1's router writes f32;
     * moe_gather then reads them as stored and fuses each product, gather_kernel<_, true>). */
    if (ye->dtype != RAD_BF16 || (ew->dtype != RAD_BF16 && ew->dtype != RAD_F32)) return RAD_E_DTYPE;
    const long ewf = ew->dtype == RAD_F32 ? 2L : 0L;   /* the launcher's `sig` bit 1 */
    if (ye_ld % 8 || !r4d_aligned(ye->data, 16)) return RAD_E_ALIGN;
    long long sh_ld = 0, sg_ld = 0, shrows = 0, sgrows = 0;
    int sig = 0;
    if (sh) {
        if (sh->dtype != RAD_BF16 || sg->dtype != RAD_BF16) return RAD_E_DTYPE;
        sh_ld = r4d_rows_pitch(sh, n, &shrows);
        sg_ld = r4d_rows_pitch(sg, 1, &sgrows);
        if (sh_ld < 0 || sg_ld < 0 || shrows < M || sgrows < M) return RAD_E_STRIDE;
        const char* const act = r4d_gets(a, "act");
        if (act && !std::strcmp(act, "sigmoid"))  sig = 1;
        else if (act && std::strcmp(act, "none")) return RAD_E_UNSUPPORTED;
    }
    const bool has_inv = a->scratch && a->scratch_bytes >= T * (long long)sizeof(int);

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long words16 = (long)(M * n * 2 / 16);
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    /* From `ts_min` elements, where the unfused all-reduce takes the exact two-shot
     * (r4d_rad_ar_oneshot_4rank_exact), the gather in front of the same two-shot: the same words and
     * the same fold, so the same bytes, for half the bytes a rank. A call the form does not take (a
     * slot list past LDS) keeps the one-shot below, as every call under ts_min does. Blocks: the
     * plain two-shot's decode rule over a shard (nb_for_shard), at least one per 8192 words of the
     * message, since every block also gathers its share of all four shards (ceiling 16). */
    const long ts_min = r4d_cfg_ar_ts_min(a);
    if (ts_min > 0 && (long)(M * n) >= ts_min &&
        r4d_ar_gather_twoshot_ok((long)M, (long)n, (long)top_k, in->slot16)) {
        int nb = cfgv.nblocks;
        if (nb <= 0) {
            nb = nb_for_shard(words16 / 4, in->nb_cap > 24 ? 24 : in->nb_cap);
            const int g = (int)((words16 + 8191) / 8192);
            if (nb < g) nb = g < 16 ? g : 16;
        }
        if (nb > in->max_blocks) nb = in->max_blocks;
        R4D_TRY("moe_gather_ar_4rank (two-shot)",
            r4d_ar_gather_twoshot_4rank(
                in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                r4d_addr(y), (long)M, (long)n, r4d_addr(ye), r4d_addr(ew), r4d_addr(so),
                sh ? r4d_addr(sh) : 0L, sh ? r4d_addr(sg) : 0L, (long)ye_ld, (long)ew_ld,
                (long)sh_ld, (long)sg_ld, (long)top_k, (long)sig | ewf, (long)in->rank,
                (long)(uintptr_t)s, nb, cfgv.nthreads, cfgv.drain, cfgv.acq, cfgv.pub, early,
                early ? in->gate_ctr : 0L));
        return early ? RAD_LINK_ENDED : RAD_OK;
    }
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;

    R4D_TRY("moe_gather_ar_4rank",
        r4d_ar_gather_hc_write_4rank(
            in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
            r4d_addr(y), 0L, 0L, (long)M, (long)n, 0L, 0L, 0L,
            r4d_addr(ye), r4d_addr(ew), r4d_addr(so),
            sh ? r4d_addr(sh) : 0L, sh ? r4d_addr(sg) : 0L, (long)ye_ld,
            (long)ew_ld, (long)sh_ld, (long)sg_ld, (long)top_k, (long)sig | ewf,
            (long)in->rank, (long)(uintptr_t)s, nblocks, cfgv.nthreads, cfgv.drain, cfgv.acq,
            cfgv.pub, has_inv ? (long)(uintptr_t)a->scratch : 0L, early,
            early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* Inverse slot table for the exact wire's prefill form: one int per (token, slot) at the band's M.
 * The rotated wire keeps its table in LDS. */
extern "C" int64_t r4d_rad_ar_gather_hc_write_scratch(const RadArgs* a) {
    if (r4d_geti_or(a, "wire", 0) == 6) return 0;
    const long long M = r4d_geti_or(a, "M", 0), k = r4d_geti_or(a, "top_k", 0);
    return M > 0 && k > 0 ? M * k * (int64_t)sizeof(int) : 0;
}

/* ar_hc_write's operand and shape rules at every width. */
struct HcWriteArgs {
    const RadTensor* y = nullptr;
    const RadTensor* inj = nullptr;
    const RadTensor* h = nullptr;
    long long M = 0, n = 0, hc = 0, irow = 0, hrow = 0;
    int wire = 0;
};

static int ar_hc_write_args(const RadArgs* a, const ArInst* in, HcWriteArgs* o) {
    const RadTensor* y   = r4d_opt(a, AH_Y);
    const RadTensor* inj = r4d_opt(a, AH_INJ);
    const RadTensor* h   = r4d_opt(a, AH_H);
    if (!y || !inj || !h) return RAD_E_INVAL;
    if (y->rank != 2 || inj->rank != 2 || h->rank != 2) return RAD_E_SHAPE;
    const long long M = y->shape[0], n = y->shape[1];
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (M < 1 || n < 1 || hc < 1 || hc > 8) return RAD_E_SHAPE;
    if (M * n > in->max_numel) return RAD_E_SHAPE;
    if (n % 8) return RAD_E_SHAPE;
    if (inj->shape[0] < M || inj->shape[1] != hc) return RAD_E_SHAPE;
    if (h->shape[0] < M || h->shape[1] != hc * n) return RAD_E_SHAPE;
    if (!r4d_contig(y)) return RAD_E_STRIDE;
    const long long irow = r4d_row_pitch(inj), hrow = r4d_row_pitch(h);
    if (irow < 0 || hrow < 0) return RAD_E_STRIDE;
    if (hrow % 8) return RAD_E_ALIGN;
    if (!r4d_aligned(y->data, 16) || !r4d_aligned(h->data, 16)) return RAD_E_ALIGN;

    const int wire = (int)r4d_geti_or(a, "wire", 0);
    if (wire != 0 && wire != 6) return RAD_E_INVAL;

    o->y = y; o->inj = inj; o->h = h;
    o->M = M; o->n = n; o->hc = hc; o->irow = irow; o->hrow = hrow;
    o->wire = wire;
    return RAD_OK;
}

extern "C" int r4d_rad_ar_hc_write(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    HcWriteArgs w;
    const int arc = ar_hc_write_args(a, in, &w);
    if (arc != RAD_OK) return arc;
    const RadTensor* const y = w.y;
    const RadTensor* const inj = w.inj;
    const RadTensor* const h = w.h;
    const long long M = w.M, n = w.n, hc = w.hc, irow = w.irow, hrow = w.hrow;
    const int wire = w.wire;

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long words16 = (long)(M * n * 2 / 16);
    if (wire == 6) {
        if (!in->locpack) return RAD_E_STATE;
        int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, R4D_AR_WHT6_NB_CAP);
        if (nblocks > in->max_blocks) nblocks = in->max_blocks;
        const long gate = link_gate(a), early = in->host ? 0L : gate;
        const int rc = r4d_ar_hc_write_wht6(
            in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
            in->locpack, in->slot_bytes, in->slot_bytes / 2, r4d_addr(y), r4d_addr(inj),
            r4d_addr(h), (long)M, (long)n, (long)hc, (long)irow, (long)hrow, 0L, 0L, 0L, 0L, 0L,
            0L, 0L, 0L, 0L, 0L, 0L, (long)(uintptr_t)s, nblocks, R4D_AR_WHT6_FUSED_THREADS,
            cfgv.drain, cfgv.acq, early, early ? in->gate_ctr : 0L, in->my_stage);
        if (rc != 0) return RAD_E_SHAPE;
        return early ? RAD_LINK_ENDED : RAD_OK;
    }
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;

    const long gate = link_gate(a), early = in->host ? 0L : gate;
    R4D_TRY("ar_hc_write",
        r4d_ar_hc_write(in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags,
                        in->my_seq, in->slot16, r4d_addr(y), r4d_addr(inj), r4d_addr(h),
                        (long)M, (long)n, (long)hc, (long)irow, (long)hrow, (long)(uintptr_t)s,
                        nblocks, cfgv.nthreads, cfgv.drain, cfgv.acq, early,
                        early ? in->gate_ctr : 0L, in->my_stage,
                        r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M, kChainFamAr) ? 1L : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* ---- ar_mhc_post_collapse_rmsnorm: the four-rank exact all-reduce of x, then DeepSeek-V4.1's mhc_post_collapse_rmsnorm
 * over the reduced x, in one kernel (r4d_ar_oneshot_Nrank_exact.hip r4d_ar_mhc_pcn_wide_kernel; r4d_ds41_pcn.h).
 * Operands: mhc_post_collapse_rmsnorm's, with x the message (inout): [0] x [1] h [2] post [3] comb [4] out [5] pre
 * [6] xc [7] w [8] y. The block count is the plain one-shot's rule, so the two share an instance. The row counters
 * are a split_ctr block of this stream and xc (zero, kept zero by each row's last arriver). */
enum { AP_X = 0, AP_H, AP_POST, AP_COMB, AP_OUT, AP_PRE, AP_XC, AP_W, AP_Y };
unsigned int* r4d_8a8_split_ctr(RadStream s, const void* out);
extern "C" int r4d_rad_ar_mhc_pcn_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    if ((int)r4d_geti_or(a, "wire", 0) != 0) return RAD_E_UNSUPPORTED;
    const RadTensor *x = r4d_opt(a, AP_X), *h = r4d_opt(a, AP_H), *po = r4d_opt(a, AP_POST),
                    *cb = r4d_opt(a, AP_COMB), *o = r4d_opt(a, AP_OUT), *pre = r4d_opt(a, AP_PRE),
                    *xc = r4d_opt(a, AP_XC), *w = r4d_opt(a, AP_W), *y = r4d_opt(a, AP_Y);
    if (!x || !h || !po || !cb || !o || !pre || !xc || !w || !y) return RAD_E_INVAL;
    if (x->rank != 2) return RAD_E_SHAPE;
    const long long M = x->shape[0], n = x->shape[1], hc = r4d_geti_or(a, "hc", 0);
    if (M < 1 || M > 65535 || n < 8 || n % 8 || n > 16384 || hc < 2 || hc > 8) return RAD_E_SHAPE;
    if (M * n > in->max_numel) return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 || h->dtype != RAD_BF16 || o->dtype != RAD_BF16 || xc->dtype != RAD_BF16 ||
        y->dtype != RAD_BF16 || po->dtype != RAD_F32 || cb->dtype != RAD_F32 || pre->dtype != RAD_F32 ||
        (w->dtype != RAD_F32 && w->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (!r4d_contig(x) || !r4d_aligned(x->data, 16)) return RAD_E_STRIDE;
    if (h->rank != 2 || h->shape[0] < M || h->shape[1] != hc * n || o->rank != 2 || o->shape[0] < M ||
        o->shape[1] != hc * n || o->data == h->data || po->shape[0] < M || cb->shape[0] < M ||
        pre->rank != 2 || pre->shape[0] < M || xc->rank != 2 || xc->shape[0] < M || xc->shape[1] != n ||
        y->shape[0] < M || r4d_numel(w) < n || !r4d_contig(w))
        return RAD_E_SHAPE;
    const long long hrow = r4d_row_pitch(h), orow = r4d_row_pitch(o), prow = r4d_row_pitch(po),
                    crow = r4d_row_pitch(cb), xrow = r4d_row_pitch(xc), yrow = r4d_row_pitch(y);
    if (hrow < 0 || orow < 0 || prow < 0 || crow < 0 || xrow < 0 || yrow < 0) return RAD_E_STRIDE;
    unsigned int* ctr = r4d_8a8_split_ctr(s, xc->data);
    if (!ctr || M > 8192) return RAD_E_STATE;   /* no counter block (or past its 8192 rows): the pair serves */
    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long words16 = (long)(M * n * 2 / 16);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    R4D_TRY("ar_mhc_pcn_4rank",
        r4d_ar_mhc_pcn_4rank(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                             in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                             in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                             r4d_addr(x), (long)M, (long)n, (long)hc, r4d_addr(h), (long)hrow, r4d_addr(po),
                             (long)prow, r4d_addr(cb), (long)crow, r4d_addr(o), (long)orow, r4d_addr(pre),
                             (long)pre->stride[0], (long)pre->stride[1], r4d_addr(xc), (long)xrow, r4d_addr(w),
                             w->dtype == RAD_F32 ? 1L : 0L, r4d_addr(y), (long)yrow,
                             r4d_getf(a, "eps", 1e-6), (long)(uintptr_t)ctr, (long)in->rank,
                             (long)(uintptr_t)s, nblocks, cfgv.nthreads, cfgv.drain, cfgv.acq, cfgv.pub,
                             early, early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* Four ranks, exact wire only: the wide one-shot with the write as its epilogue. The four-rank
 * lossy wire (the ti8 two-shot) has no fused form, so `wire` 6 is refused. Any message up to the
 * instance's bound is correct here as a one-shot; the architecture issues it on decode and verify
 * steps (ar_wide_write_exact, arch/common/rad_fp8.h), since a message the standalone bands would
 * send as a two-shot costs more traffic here.
 *
 * Block count follows the plain one-shot's rule (nb_for over the whole message under nb_cap);
 * words, flags and slot match the one-shot's, so the two can share an instance. */
extern "C" int r4d_rad_ar_hc_write_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    HcWriteArgs w;
    const int arc = ar_hc_write_args(a, in, &w);
    if (arc != RAD_OK) return arc;
    if (w.wire != 0) return RAD_E_UNSUPPORTED;

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long words16 = (long)(w.M * w.n * 2 / 16);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    /* The two-rank fused write's release, at width: the reduce and the write behind the
     * handshake are local VRAM traffic, so the kernel ends the hold once the pushes land. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;

    R4D_TRY("ar_hc_write_4rank",
        r4d_ar_hc_write_4rank_c(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                              in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                              in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                              r4d_addr(w.y), r4d_addr(w.inj), r4d_addr(w.h),
                              (long)w.M, (long)w.n, (long)w.hc, (long)w.irow, (long)w.hrow,
                              (long)in->rank, (long)(uintptr_t)s, nblocks, cfgv.nthreads,
                              cfgv.drain, cfgv.acq, cfgv.pub, early,
                              early ? in->gate_ctr : 0L,
                              r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(w.M, kChainFamAr) ? 1L : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}
