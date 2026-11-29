/* engine_node.cpp -- the two-node pipeline in the engine (tp8 S4; abi/rad_pp.h, core/net/).
 *
 * One engine on two machines, each a --tp group of its own. The leader (--pp-rank 0) runs what a
 * one-machine engine runs -- HTTP, the scheduler, the sampler, the drafter -- with the follower's
 * layers taken out of its program; the follower (--pp-rank 1) runs only the passes of its layers.
 * Per step:
 *
 *   leader: build the step (BatchBuilder) -> ship its staging span to the follower (kStep) ->
 *           release its ranks: embedding -> stage_send X1 ... stage_recv X2 -> its layers -> head,
 *           sampler; every drafter build is shipped too, upload-only, so both nodes' slabs see every
 *           build in order (BatchBuilder::Wire)
 *   follower: replay the span on its own ranks' slabs -> release them: stage_recv X1 -> its layers
 *           -> stage_send X2
 *
 * The plugin places the stage ops (it knows what is live at its cut); the core owns the rings and
 * the link and keeps every host-side decision on the leader. In this build a step is issued after
 * the previous one has committed (no issue-ahead: the next step's rows are built on the host, not
 * advanced on the leader's cards), one step is in flight (one lane), and the features whose state
 * lives on one node's host are off or refused: the prefix cache and its tiers, the KV-to-expert
 * loan, runtime LoRA, encoders, streamed KV (each named at start).
 *
 * Failure: any fault on either node takes the link down (node_link.h), the waiting stage_recv on
 * the other node fails its pass, the leader fails every request (fail_loop) and both processes
 * exit non-zero; a clean stop of the leader stops the follower with status 0. Either node can be
 * started again; they rendezvous afresh.
 */
#include "engine_priv.h"

#include "net/node_link.h"
#include "net/node_rendezvous.h"
#include "runtime/fn4_switch.h"
#include "util/stallwatch.h"
#include "device/device.h"
#include "pp_nodeidle.h"   /* tp8 dev D8 */
#include "place/prb_pie.h"  /* tp8 loop R113 (lever FEL) */
#include "place/fsb_pick.h"  /* tp8 loop D171 (lever FSB) */
#include "pp_pftl_fol.h"  /* tp8 loop P22 */

#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/file.h>
#include <dirent.h>
#include <poll.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <cstdlib>
#include <cstdio>
#include <cstring>

/* ================================================================== the plugin's view (rad_pp.h) */
namespace {
struct PpGlobal {
    std::atomic<int>     nodes{ 1 }, rank{ 0 }, cut_h{ 0 }, cut_t{ 0 }, link{ 0 };
    std::atomic<int64_t> row_bytes[RAD_PP_N_RINGS] = {};
    std::atomic<int>     parts[RAD_PP_N_RINGS] = {};
    /* tp8 S5: every lane's rings (ring index lane * RAD_PP_N_RINGS + crossing), the lanes, and the
     * lane and part of the pass the ranks issue now (Engine::pp_set_pass, with every rank parked). */
    std::atomic<RadPpRing*> ring[RAD_PP_MAX_RING_IX] = {};
    std::atomic<int>     lanes{ 1 }, lane{ 0 }, part{ RAD_PP_PART_WHOLE };
    /* tp8 dev M4: RAD_PP_PART_SEG's layers, and the segment boundaries the plugin declared on this node (rad_pp_segments) */
    std::atomic<int>     seg_l0{ 0 }, seg_l1{ 0 };
    std::mutex seg_mu;
    std::vector<int32_t> segs;
    /* tp8 dev D10 round 2: X1 carries the step's token ids and the receiver takes them before any read (rad_pp_x1_ids) */
    std::atomic<int>     x1_ids{ 0 };
    /* tp8 loop P28: the band the plugin declared (rad_pp_band) and the pass being issued's band word (0: not a band pass) */
    std::atomic<int>     band_k{ 0 }, band{ 0 };
    /* tp8 loop D39: the tail band the plugin declared (rad_pp_tail_band) and the pass being issued's tail band word */
    std::atomic<int>     tband_k{ 0 }, tband{ 0 };
    /* tp8 loop D46: the plugin keeps the tail band layers' state on the leader for every sequence (rad_pp_tail_copy) */
    std::atomic<int>     tcopy{ 0 };
    /* tp8 loop P41: the reverse (head) band layer the plugin declared (rad_pp_rband) and the pass being issued's word (0: none) */
    std::atomic<int>     rband_l{ 0 }, rband{ 0 };
    /* tp8 loop P41 step 5: the pass being issued crosses X1 in the keys form (the leader's rule asked for it: a lone prompt chunk
     * of a clean sequence while fn4 pp_rband > 0); 0 every other pass */
    std::atomic<int>     rkeys{ 0 };
    /* tp8 loop D40: the leader head / tail segment being issued's RAD_PP_LSEG_* bits (0 every other pass) */
    std::atomic<int>     lflags{ 0 };
    /* tp8 S6: the KV layers both nodes hold of one source (rad_pp_kv_copy): group, slot here, model layer */
    std::mutex kv_mu;
    std::vector<std::array<int32_t, 3>> kv_copies;
    /* P3 (--pp-stages): the chain's hops (rad_pp_chain; 0 = none) and the crossings a follower stage named by the layer they
     * enter (rad_pp_crossing_at: row bytes, parts; the largest of every declare) */
    std::atomic<int> n_hops{ 0 };
    int32_t hop_node[RAD_PP_MAX_HOPS] = {}, hop_lo[RAD_PP_MAX_HOPS] = {}, hop_hi[RAD_PP_MAX_HOPS] = {};
    std::mutex xat_mu;
    std::map<int, std::pair<int64_t, int>> xat;
};
PpGlobal& pp_g() { static PpGlobal g; return g; }
}  /* namespace */

extern "C" void rad_pp_kv_copy(int32_t group, int32_t slot, int32_t layer) {
    PpGlobal& g = pp_g();
    std::lock_guard<std::mutex> lk(g.kv_mu);
    for (const auto& c : g.kv_copies)
        if (c[0] == group && c[2] == layer) return;
    g.kv_copies.push_back({ group, slot, layer });
}

extern "C" int rad_pp_info(RadPpInfo* out) {
    if (!out) return RAD_E_INVAL;
    std::memset(out, 0, sizeof *out);
    PpGlobal& g = pp_g();
    out->nodes = g.nodes.load();
    out->rank = g.rank.load();
    out->cut_h = g.cut_h.load();
    out->cut_t = g.cut_t.load();
    out->link = g.link.load();
    out->lanes = g.lanes.load();
    const int lane = std::min(std::max(g.lane.load(), 0), RAD_PP_MAX_LANES - 1);
    out->lane = lane;
    out->part = g.part.load();
    out->seg_l0 = g.seg_l0.load();
    out->seg_l1 = g.seg_l1.load();
    out->reserved[0] = g.band.load();   /* tp8 loop P28: the pass's band k (abi/rad_pp.h rad_pp_band) */
    out->reserved[2] = g.tband.load();  /* tp8 loop D39: the pass's tail band j (abi/rad_pp.h rad_pp_tail_band) */
    out->reserved[1] = g.lflags.load();  /* tp8 loop D40: a leader segment's RAD_PP_LSEG_* bits */
    out->reserved[3] = g.rband.load();  /* tp8 loop P41: the pass's reverse band layer l (abi/rad_pp.h rad_pp_rband) */
    out->reserved[4] = g.rkeys.load();  /* tp8 loop P41 step 5: 1 = X1 in the keys form (layer l's window keys for the follower) */
    for (int i = 0; i < RAD_PP_N_RINGS; ++i) out->ring[i] = g.ring[lane * RAD_PP_N_RINGS + i].load();
    return 0;
}

/* P3: the chain of hops (abi/rad_pp.h RadPpChain), set by pp_check before any declare */
extern "C" int rad_pp_chain(RadPpChain* out) {
    if (!out) return RAD_E_INVAL;
    std::memset(out, 0, sizeof *out);
    PpGlobal& g = pp_g();
    const int n = g.n_hops.load(std::memory_order_acquire);
    out->n_hops = n;
    for (int j = 0; j < n && j < RAD_PP_MAX_HOPS; ++j) {
        out->node[j] = g.hop_node[j];
        out->lo[j] = g.hop_lo[j];
        out->hi[j] = g.hop_hi[j];
    }
    return 0;
}

extern "C" void rad_pp_crossing_at(int at, int64_t row_bytes, int parts) {
    if (at < 0 || row_bytes < 0) return;
    PpGlobal& g = pp_g();
    std::lock_guard<std::mutex> lk(g.xat_mu);
    auto& e = g.xat[at];
    e.first = std::max(e.first, row_bytes);
    e.second = std::max(e.second, parts);
}

extern "C" void rad_pp_segments(const int32_t* bounds, int n) {
    PpGlobal& g = pp_g();
    std::lock_guard<std::mutex> lk(g.seg_mu);
    g.segs.clear();
    for (int i = 0; bounds && i < n && i < RAD_PP_MAX_SEGS; ++i) g.segs.push_back(bounds[i]);
}

extern "C" void rad_pp_x1_ids(int on) { pp_g().x1_ids.store(on ? 1 : 0, std::memory_order_relaxed); }
extern "C" void rad_pp_band(int k) { pp_g().band_k.store(k > 0 ? k : 0, std::memory_order_relaxed); }
extern "C" void rad_pp_tail_band(int j) { pp_g().tband_k.store(j > 0 ? j : 0, std::memory_order_relaxed); }
extern "C" void rad_pp_tail_copy(int form) { pp_g().tcopy.store(form > 0 ? form : 0, std::memory_order_relaxed); }
extern "C" void rad_pp_rband(int l) { pp_g().rband_l.store(l > 0 ? l : 0, std::memory_order_relaxed); }

namespace rad {
/* The part of the leader's pass being issued (Ctx::pass_key keys recorded passes by it: a lane step's
 * head and tail share their batch). RAD_PP_PART_WHOLE on one machine and on one lane. */
int pp_pass_part() { return pp_g().part.load(std::memory_order_relaxed); }
/* tp8 loop D46: the pass being issued's band words (P28's k, D39's j x 16; 0 on every other pass), for Ctx::pass_key -- a
 * DECODE pass may now be a tail band pass (fn4 pp_tband 3), and decode passes are recorded: the band form is its own tape */
int pp_pass_bands() {
    const PpGlobal& g = pp_g();
    return g.band.load(std::memory_order_relaxed) + 16 * g.tband.load(std::memory_order_relaxed);
}
/* tp8 loop P10: passes of at least this many rows are issued live, never recorded (RADIANCE_PP_SEND_ASYNC on this node's
 * send ring: a payload of that many rows crosses from a side stream no tape would hold); 0 = no such rule */
std::atomic<int64_t> g_pp_live_rows{ 0 };
int64_t pp_live_rows() { return g_pp_live_rows.load(std::memory_order_relaxed); }
/* tp8 dev M4: a segment part's layers, for its key (each segment is its own recording) */
int pp_pass_seg() {
    const PpGlobal& g = pp_g();
    return g.seg_l0.load(std::memory_order_relaxed) * 256 + g.seg_l1.load(std::memory_order_relaxed);
}
/* ... and the boundaries the plugin declared on this node */
std::vector<int32_t> pp_segments() {
    PpGlobal& g = pp_g();
    std::lock_guard<std::mutex> lk(g.seg_mu);
    return g.segs;
}
/* tp8 dev D10 round 2: the plugin declared X1's token-ids part (rad_pp_x1_ids) */
bool pp_x1_ids() { return pp_g().x1_ids.load(std::memory_order_relaxed) != 0; }
/* tp8 loop P28: the band the plugin declared on this node (rad_pp_band), 0 none */
int pp_band_k() { return pp_g().band_k.load(std::memory_order_relaxed); }
/* tp8 loop D39: the tail band the plugin declared on this node (rad_pp_tail_band), 0 none */
int pp_tail_band_k() { return pp_g().tband_k.load(std::memory_order_relaxed); }
/* tp8 loop D46: the plugin's tail band copy form (rad_pp_tail_copy) on this node, 0 none (core/sched/tcopy.h) */
int pp_tail_copy() { return pp_g().tcopy.load(std::memory_order_relaxed); }
/* tp8 loop P41: the reverse band layer the plugin declared on this node (rad_pp_rband), 0 none */
int pp_rband_l() { return pp_g().rband_l.load(std::memory_order_relaxed); }
}  /* namespace rad */

extern "C" void rad_pp_crossing(int ring, int64_t row_bytes, int parts) {
    if (ring < 0 || ring >= RAD_PP_N_RINGS || row_bytes < 0) return;
    PpGlobal& g = pp_g();
    int64_t cur = g.row_bytes[ring].load();
    while (row_bytes > cur && !g.row_bytes[ring].compare_exchange_weak(cur, row_bytes)) {}
    int pc = g.parts[ring].load();
    while (parts > pc && !g.parts[ring].compare_exchange_weak(pc, parts)) {}
}

namespace rad {

namespace {

/* The step's extras beside its batch: what prepare_release decided on the leader that the
 * follower's plugin reads. */
constexpr uint32_t kStepMagic = 0x34535050u;   /* "PPS4" (review F2 / F4: requests + clears; tp8 S5: lane; tp8 S6: checkpoints) */
constexpr int      kMaxFn4 = 256;
static_assert(fn4::kSwitches <= kMaxFn4, "every fn4 switch fits the step header");
constexpr int      kMaxClears = 1 << 16;
struct StepHdr {
    uint32_t magic = kStepMagic;
    uint32_t run = 0;           /* 1: the follower runs the pass; 0: applies the uploads only */
    int32_t  step = 0;
    int32_t  n_fn4 = 0;
    int32_t  psk_valid = 0;
    int32_t  psk_n = 0;
    int64_t  psk_dec = 0;
    int32_t  n_clears = 0;      /* (group, slot) pairs after the PSK plan: state slots to zero first */
    int32_t  lane = 0;          /* tp8 S5: the lane whose builder and rings the step is (0 on one lane) */
    int32_t  n_ck = 0;          /* tp8 S6: int32 words of checkpoint restores / saves after the clears (pp_ck_list) */
    /* tp8 dev M4: bit 0 -- the step keeps its place on the follower: it has prompt rows (a chunk may read the KV of an
     * earlier chunk of its prompt still in flight in another lane: a lent chunk, or a home chunk planned behind one) or a
     * piece of another lane's sequence (StepEntry::home >= 0); 0 -- a decode step of this lane's own sequences, which reads
     * only committed KV and may run between another step's segments; tp8 dev D10 round 2: bit 1 -- the leader issued the
     * step ahead of its lane's collect (RADIANCE_PP_ISSUE_AHEAD=1): its X1 lands only after the leader's tail of the step
     * before it */
    int32_t  flags = 0;
    /* Review F2 / F3: the leader's switch REQUESTS (fn4::requests), not its applied values: a lever
     * the leader does not declare reads 0 there and must not turn the follower's off. */
    uint32_t fn4_n[kMaxFn4] = {};
    int32_t  fn4_v[kMaxFn4] = {};
};

const char* role(int rank) { return rank == 0 ? "leader" : "follower"; }

/* Options that are each node's own: they may differ between the two. */
const std::vector<std::string>& node_own_options() {
    static const std::vector<std::string> v = {
        "--pp-rank", "--pp-peer", "--pp-peers", "--host", "--port", "--model", "--radiance-home", "--download-dir",
        "--model-revision", "--gpu-memory-mib", "--gpu-headroom-mib", "--host-pool-mib",
        /* not --tp or --p2p (review F5): a TP2 node behind a TP4 one folds its sums over another rank
         * count, so its answers are neither build's; RADIANCE_PP_ALLOW_DIFF="option --tp" for a test */
        "-v", "-vv", "--live", "--http-threads", "--api-key", "--api-key-env", "--served-model-name",
        "--log-requests", "--kld-record", "--kld-ref", "--kld-out", "--kld-corpus", "--expert-stats",
        "--profile-ops",
        /* tp8 loop D20 (loop FINDINGS F57): the block drafter's short block runs on the leader only (the follower declares
         * no drafter: deepseek41 lr_settle), so its pick is the leader's own */
        "--draft-short-from",
    };
    return v;
}

/* RADIANCE_* settings that are each node's own. */
bool node_own_env(const std::string& k) {
    /* tp8 loop F66: RADIANCE_KV_PLACED(_TEST_MIB) sizes this node's own KV pool; the agreement after it is both nodes' */
    static const char* own[] = { "RADIANCE_PP_", "RADIANCE_HOST_DEVICES", "RADIANCE_HOST_VRAM_MIB",
                                 "RADIANCE_HOME", "RADIANCE_IMAGE_ID", "RADIANCE_DUMP_", "RADIANCE_LOG",
                                 "RADIANCE_PROFILE", "RADIANCE_KV_PLACED" };
    for (const char* o : own)
        if (k.rfind(o, 0) == 0) return true;
    /* tp8 loop D20 (loop FINDINGS F57): the leader's drafter knobs, whole keys (the follower declares no drafter: deepseek41
     * lr_settle; its engine runs no query pass) -- D18's short block, D19's tiers */
    /* tp8 loop item 7: the stuck-loop watchdog and its test hook are each process's own (they change no byte it computes) */
    /* tp8 loop P55: lever RPF (RADIANCE_RPF) is the leader's HTTP server's -- its warm request is an ordinary request through
     * the pair, and the follower serves no client */
    /* tp8 loop P57: lever PRD (RADIANCE_SCHED_PREEMPT_REPLAY) is the leader's scheduler's -- which step a preempted request's
     * rows ride; the follower plans nothing */
    /* tp8 loop P60: RADIANCE_PREFIX_RESET_TRIM is the leader's scheduler's -- when its reset hands the allocator's free lists back */
    static const char* own_key[] = { "RADIANCE_DS41_DSPARK_SHORT", "RADIANCE_DRAFT_SHORT_TIERS", "RADIANCE_STUCK_EXIT_S",
                                     "RADIANCE_DEBUG_HANG_STEP", "RADIANCE_RPF", "RADIANCE_SCHED_PREEMPT_REPLAY",
                                     "RADIANCE_PREFIX_RESET_TRIM",
                                     /* tp8 loop P97 round 91: the leader's debug of its own scheduler's frees (no byte changes) */
                                     "RADIANCE_DEBUG_PP_INFLIGHT",
                                     /* tp8 loop P97 round 92: the leader's write-back planning (which tick an entry is copied) */
                                     "RADIANCE_KV_TIER_WB_DEFER",
                                     /* tp8 loop P97 round 92: the planning node's write-back fence (the follower's frames fence already) */
                                     "RADIANCE_KV_TIER_WB_FENCE" };
    for (const char* o : own_key)
        if (k == o) return true;
    return false;
}

std::vector<std::string> allowed_differences() {
    std::vector<std::string> out;
    const char* e = std::getenv("RADIANCE_PP_ALLOW_DIFF");
    if (!e) return out;
    std::string s = e;
    size_t at = 0;
    while (at <= s.size()) {
        size_t c = s.find(',', at);
        if (c == std::string::npos) c = s.size();
        if (c > at) out.push_back(s.substr(at, c - at));
        at = c + 1;
    }
    return out;
}

/* An absolute path to a regular file (a setting that names one). */
bool is_regular_file(const std::string& v) {
    if (v.empty() || v[0] != '/') return false;
    struct stat st {};
    return ::stat(v.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

int env_ms(const char* k, int dflt) {
    const char* v = std::getenv(k);
    if (!v || !*v) return dflt;
    const long n = std::strtol(v, nullptr, 10);
    return n > 0 ? (int)std::min<long>(n, 86400000L) : dflt;
}

}  /* namespace */

/* ================================================================== start-up */
int Engine::pp_check() {
    if (!pp_on()) return RAD_OK;
    if (cfg_.pp_chain()) {
        RAD_TRY(pp_chain_check());
    } else if (cfg_.pp_nodes != 2) {
        RAD_ERR("--pp-nodes %d needs --pp-stages (P3): the stages' layer ranges, e.g. 0-6+35-39/7-13+21-27/14-20+28-34",
                cfg_.pp_nodes);
        return RAD_E_INVAL;
    }
    if (cfg_.pp_cut_t <= cfg_.pp_cut_h) {
        RAD_ERR("--pp-nodes 2 needs --pp-cut H,T: the follower's layers [H, T)");
        return RAD_E_INVAL;
    }
    if (cfg_.pp_peer.empty() && !cfg_.debug_graph && !cfg_.pp_chain()) {
        RAD_ERR("--pp-nodes 2 needs --pp-peer HOST[:PORT]: the other node");
        return RAD_E_INVAL;
    }
    struct Refusal { bool on; const char* what; };
    const Refusal no[] = {
        { cfg_.calib(), "--calib-corpus (the calibration tap runs on one machine)" },
        { cfg_.lora.enabled(), "runtime LoRA (--lora): the adapters' slots live on one node's cards" },
        { cfg_.kv_resident > 0, "--kv-resident (streamed KV): the stage runs are planned from the leader's tables" },
    };
    for (const Refusal& r : no)
        if (r.on) {
            RAD_ERR("two-node pipeline (tp8 S4): %s is not carried to the other node in this build; "
                    "start without it", r.what);
            return RAD_E_UNSUPPORTED;
        }
    /* tp8 S6: the prefix cache adopts blocks and restores snapshots on the leader's say. A hit's
     * blocks are the same ids on both nodes (one block table, the leader's), written there by the
     * steps that wrote them, the copied sources' entries included; each step frame carries the
     * step's checkpoint restores and saves, which the follower runs on its own state groups and
     * window pages (pp_ck_list / pp_ck_apply). The host KV tier's copies are not carried: the tier
     * is off on a pipeline node, so a cached prefix lives in VRAM only. With the cache on, the
     * prefill chunks are the one-machine start's plan (the --prefix-resume exact grid); S4 hw's
     * pp_plan_prefix (defect 3: a cache turned off moved the plan and a near tie's bits) still
     * records the start's value and plans the same. */
    cfg_.pp_plan_prefix = cfg_.prefix_cache;
    /* (review of S6) RADIANCE_PP_PREFIX_CACHE=0: S4's rule for a like-for-like card run -- the cache
     * off on both nodes (no hit, no snapshot, nothing mirrored), the chunk plan still the cache's
     * (pp_plan_prefix, defect 3). The rendezvous compares RADIANCE_* values, so both nodes take it. */
    if (const char* pc = std::getenv("RADIANCE_PP_PREFIX_CACHE"); pc && !std::strcmp(pc, "0") &&
        (cfg_.prefix_cache || cfg_.prefix_cache_mib > 0)) {
        cfg_.prefix_cache = false;
        cfg_.prefix_cache_mib = 0;
        decide("--no-prefix-cache", "prefix caching off",
               "a two-node pipeline node with RADIANCE_PP_PREFIX_CACHE=0 (tp8 S4's rule): no prefix hit "
               "or snapshot on either node; its prefill chunks are planned as the cache's (--prefix-resume "
               "exact grid), so a cold prompt is cut as on one machine");
        RAD_INFO("two-node pipeline: RADIANCE_PP_PREFIX_CACHE=0: prefix caching off on this node (tp8 S4's rule), the "
                 "prefill chunks planned as the cache's");
    }
    /* tp8 loop P85 (lever HKT): RADIANCE_KV_TIER_PAIR=1 (both nodes: the rendezvous compares it) keeps the host KV tier; its
     * copies cross as kTier frames (pp_tier_send / pp_tier_apply). Unset = the tier off, as before. */
    const char* hkt = std::getenv("RADIANCE_KV_TIER_PAIR");
    pp_kv_tier_ = hkt && !std::strcmp(hkt, "1") && cfg_.prefix_cache && cfg_.prefix_cache_mib > 0;
    if (hkt && !std::strcmp(hkt, "1") && !pp_kv_tier_)
        RAD_WARN("two-node pipeline: RADIANCE_KV_TIER_PAIR=1 is not taken: it needs the prefix cache on and --prefix-cache-mib "
                 "> 0 (tp8 loop P85)");
    if (pp_kv_tier_) {
        decide("--prefix-cache-mib", "the prefix cache's host KV tier on (RADIANCE_KV_TIER_PAIR=1)",
               "a two-node pipeline node with lever HKT (tp8 loop P85): the leader's tier copies cross as kTier frames in "
               "their issue order and the follower runs them on its own ranks; both nodes pin the same slot count");
        RAD_INFO("two-node pipeline: RADIANCE_KV_TIER_PAIR=1 -- the prefix cache's host KV tier stays on (--prefix-cache-mib "
                 "%lld): the leader plans it as one machine does, every copy its ranks issue crosses in issue order and the "
                 "follower runs it on its own layers' blocks (tp8 loop P85, lever HKT)", (long long)cfg_.prefix_cache_mib);
    } else if (cfg_.prefix_cache_mib > 0) {
        cfg_.prefix_cache_mib = 0;
        decide("--prefix-cache-mib 0", "the prefix cache's host KV tier off",
               "a two-node pipeline node (tp8 S6): the tier's block copies are not carried to the "
               "follower; prefix hits on VRAM blocks and checkpoint restores are");
    }
    PpGlobal& g = pp_g();
    g.nodes = cfg_.pp_nodes;   /* P3: 2 .. RAD_PP_MAX_NODES */
    g.rank = cfg_.pp_rank;
    g.cut_h = cfg_.pp_cut_h;
    g.cut_t = cfg_.pp_cut_t;
    g.link = cfg_.node_link;
    /* tp8 S5: lanes (core/sched/lanes.h) */
    n_lanes_ = cfg_.pp_lanes_now();
    if (n_lanes_ > 1) {
        if (cfg_.max_seqs < n_lanes_) {
            RAD_ERR("--pp-lanes %d needs at least as many sequences (--max-num-seqs %lld): every lane holds its own",
                    n_lanes_, (long long)cfg_.max_seqs);
            return RAD_E_INVAL;
        }
        /* tp8 dev F35: RADIANCE_PP_XSTATS=1 takes it anyway, for the per-layer histograms (selections, distinct experts a
         * layer-pass): each pass reports only its own layers, so those are right; the file's issued step / token counts are not
         * (a lane step's head and tail count twice) */
        const char* xv = std::getenv("RADIANCE_PP_XSTATS");
        if (!cfg_.expert_stats.empty() && xv && !std::strcmp(xv, "1")) {
            RAD_WARN("two-node pipeline: --expert-stats with --pp-lanes %d (RADIANCE_PP_XSTATS=1, tp8 dev F35): the per-layer histograms, "
                     "selections and distinct experts a layer-pass are each pass's; the issued steps / tokens count a lane step's "
                     "two leader passes twice", n_lanes_);
        } else if (!cfg_.expert_stats.empty()) {
            RAD_ERR("two-node pipeline (tp8 S5): --expert-stats counts a lane step's two leader passes as two steps; "
                    "start it with --pp-lanes 1 (or RADIANCE_PP_XSTATS=1 for the per-layer histograms alone)");
            return RAD_E_UNSUPPORTED;
        }
    }
    g.lanes = n_lanes_;
    if (cfg_.pp_chain()) {   /* P3 */
        std::string hops;
        for (const Config::PpHop& hp : cfg_.pp_hops) hops += fmt("%s%d:[%d,%d)", hops.empty() ? "" : " -> ", hp.node, hp.lo, hp.hi);
        std::string mine;
        for (const Config::PpHop& hp : cfg_.pp_hops)
            if (hp.node == cfg_.pp_rank) mine += fmt("%s[%d,%d)", mine.empty() ? "" : " + ", hp.lo, hp.hi);
        decide("pipeline chain", fmt("stage %d of %d (%s), link %s to the leader, %d lane%s", cfg_.pp_rank, cfg_.pp_nodes,
                                     mine.c_str(), cfg_.node_link ? "verbs" : "tcp", n_lanes_, n_lanes_ == 1 ? "" : "s"),
               fmt("--pp-stages %s: a lane step's hops %s; every crossing rides the link between its two nodes, the leader's "
                   "frames go to every stage (P3)", cfg_.pp_stages.c_str(), hops.c_str()));
        return RAD_OK;
    }
    decide("two-node pipeline", fmt("%s of W(%d,%d), link %s, %d lane%s", role(cfg_.pp_rank), cfg_.pp_cut_h,
                                    cfg_.pp_cut_t, cfg_.node_link ? "verbs" : "tcp", n_lanes_, n_lanes_ == 1 ? "" : "s"),
           fmt("the follower holds layers [%d, %d), the leader every other layer, the embedding and "
               "the head; a step crosses twice%s", cfg_.pp_cut_h, cfg_.pp_cut_t,
               n_lanes_ > 1 ? fmt("; %d lanes, each a scheduler with one step in flight, so both nodes work at "
                                  "once on different lanes (tp8 S5)", n_lanes_).c_str()
                            : "; one step in flight (--pp-lanes 1)"));
    return RAD_OK;
}

int Engine::pp_connect() {
    if (!pp_on() || cfg_.debug_graph) return RAD_OK;
    net::LinkOpts o = net::LinkOpts::from_env();
    /* tp8 dev 1a: RADIANCE_PP_FOLLOWER_EMBED=1 at W(0, t) -- the follower looks the embedding up itself, the leader sends
     * no X1 (the plugins; at h > 0 X1 is a layer's residual and stays) */
    const char* fe = std::getenv("RADIANCE_PP_FOLLOWER_EMBED");
    const bool fe_on = fe && !std::strcmp(fe, "1") && cfg_.pp_cut_h == 0;
    /* tp8 dev D10 round 2: with RADIANCE_PP_ISSUE_AHEAD=1 at W(0, t) the plugins' X1 carries the step's token ids, so the
     * leader sends X1 beside the follower's own lookup (read before declare: the plugins decide it from the same switch) */
    const char* iav = std::getenv("RADIANCE_PP_ISSUE_AHEAD");
    o.no_x1 = fe_on && !(iav && !std::strcmp(iav, "1"));
    if (fe && !std::strcmp(fe, "1"))
        RAD_INFO("two-node pipeline: RADIANCE_PP_FOLLOWER_EMBED=1 %s", fe_on
                     ? "-- the follower looks the step's embedding up itself; the leader sends no X1 (tp8 dev 1a)"
                     : fmt("is not taken at W(%d,%d): X1 is the residual after layer %d (it applies at W(0, t) only)",
                           cfg_.pp_cut_h, cfg_.pp_cut_t, cfg_.pp_cut_h - 1).c_str());
    /* Phase 1: everything both nodes must hold the same before either declares a weight. */
    net::Facts f;
    f.add("protocol", "tp8-s4 wire 1");
    f.add("role", role(cfg_.pp_rank));
    f.add("cut", fmt("%d,%d", cfg_.pp_cut_h, cfg_.pp_cut_t));
    f.add("link", cfg_.node_link ? "verbs" : "tcp");
    if (fe_on) f.add("follower embed", "on");   /* tp8 dev 1a: only when on, so the flags-off facts are as before */
    f.add("binary", net::file_identity("/proc/self/exe"));
    for (const std::string& p : net::loaded_plugin_identities()) {
        const size_t eq = p.find('=');
        f.add("plugin " + p.substr(0, eq), p.substr(eq + 1));
    }
    const char* img = std::getenv("RADIANCE_IMAGE_ID");
    f.add("image", img && *img ? img : "unset");
    /* The model by its bytes, not its path: the two machines hold their own copies (review F5: 17
     * pieces over the whole file, not its first 64 MiB). */
    f.add("model", net::sampled_identity(cfg_.model));
    f.add("model arch", plugins_.arch_id + " " + plugins_.arch_quant);
    {
        std::string sw;
        for (int i = 0; i < fn4::kSwitches; ++i)
            sw += fmt("%s%s=%d", i ? "," : "", fn4::switch_name(i), fn4::value(i));
        f.add("switches", sw);
    }
    {
        std::vector<std::string> env;
        for (char** e = environ; *e; ++e) {
            const std::string kv = *e;
            /* RADIANCE_* and the kernel library's R4D_* (review F5: the published env sets both) */
            if (kv.rfind("RADIANCE_", 0) != 0 && kv.rfind("R4D_", 0) != 0) continue;
            const std::string k = kv.substr(0, kv.find('='));
            if (node_own_env(k)) continue;
            env.push_back(kv);
        }
        std::sort(env.begin(), env.end());
        for (const std::string& kv : env) {
            const size_t eq = kv.find('=');
            const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
            f.add("env " + k, v);
            /* A setting that names a file: the file's bytes too, not only its path (review F5). */
            if (is_regular_file(v)) f.add("env file " + k, net::sampled_identity(v));
        }
    }
    {
        const std::vector<std::string>& own = node_own_options();
        for (const diag::ConfigRow& r : diag::config_rows(cfg_)) {
            f.add("option " + r.flag, r.value);
            if (std::find(own.begin(), own.end(), r.flag) == own.end() && is_regular_file(r.value))
                f.add("option file " + r.flag, net::sampled_identity(r.value));
        }
    }
    std::string err;
    if (cfg_.pp_chain()) {   /* P3: a link to every other node, rendezvous 1 on each */
        f.add("stages", cfg_.pp_stages);
        return pp_chain_connect(&f);
    }
    if (pp_follower()) {
        /* Robustness 4: listen where the leader reaches this node (the address the route to
         * --pp-peer leaves from) and take a connection only from --pp-peer's address.
         * RADIANCE_PP_BIND names the address instead; RADIANCE_PP_ANY_PEER=1 takes any peer. */
        const char* bind = std::getenv("RADIANCE_PP_BIND");
        std::string at = bind && *bind ? bind : net::local_address_for(cfg_.pp_peer, cfg_.pp_port);
        if (at.empty()) at = "0.0.0.0";
        const char* any = std::getenv("RADIANCE_PP_ANY_PEER");
        const bool any_peer = any && !std::strcmp(any, "1");
        pp_link_ = net::NodeLink::listen(at, cfg_.pp_port, o, &err, any_peer ? std::string() : cfg_.pp_peer);
    } else {
        pp_link_ = net::NodeLink::connect(cfg_.pp_peer, cfg_.pp_port, o, &err);
    }
    if (!pp_link_) {
        RAD_ERR("two-node pipeline: %s", err.c_str());
        return RAD_E_IO;
    }
    net::Facts theirs;
    if (net::exchange(*pp_link_, net::kHello, f, &theirs, o.connect_ms, &err) < 0) {
        RAD_ERR("two-node pipeline: the rendezvous failed: %s", err.c_str());
        return RAD_E_IO;
    }
    std::vector<std::string> own = { "role" };
    for (const std::string& k : node_own_options()) own.push_back("option " + k);
    for (const std::string& k : allowed_differences()) own.push_back(k);
    const std::vector<std::string> diff = net::differences(f, theirs, own);
    const std::string* peer_role = theirs.find("role");
    std::vector<std::string> bad = diff;
    if (!peer_role || *peer_role == role(cfg_.pp_rank))
        bad.push_back(fmt("role: both nodes are the %s (--pp-rank)", role(cfg_.pp_rank)));
    if (!bad.empty()) {
        for (const std::string& d : bad) RAD_ERR("two-node pipeline: the nodes differ: %s", d.c_str());
        RAD_ERR("two-node pipeline: %zu difference(s) between the nodes before declare: both refuse to "
                "start (RADIANCE_PP_ALLOW_DIFF=key,... accepts named ones)", bad.size());
        pp_link_->fail("the rendezvous found differences between the nodes");
        return RAD_E_STATE;
    }
    RAD_INFO("two-node pipeline: rendezvous 1 passed: %zu facts equal on both nodes (binary %s, model %s)",
             f.kv.size(), f.find("binary")->c_str(), f.find("model")->c_str());
    return RAD_OK;
}

/* KV capacity (review F1). The leader's scheduler hands out every block id both nodes use, and
 * each node carves its own groups -- the ones it holds for real and, zeroed, the other node's. A
 * cap set after the carve (a loan) is not a cap: the first allocation past it recalls the loan,
 * and a zeroed group is never lent, so it keeps the leader's own count. Capping before the carve
 * is the one-machine engine's rule for unequal ranks: each node pages at most the least of the two
 * counts, so every group -- zeroed or not -- holds the same blocks on both (rendezvous 2 checks). */
int Engine::pp_kv_agree(int64_t* least) {
    if (!pp_link_) return RAD_OK;
    if (cfg_.pp_chain()) return pp_agree_min(net::kKvCap, "kv tokens", least, "KV capacity (before the carve)");   /* P3 */
    const int64_t mine = *least;   /* -1: every rank of this node holds no paged cache */
    net::Facts f, theirs;
    f.add("kv tokens", std::to_string(mine < 0 ? -1 : mine));
    std::string err;
    if (net::exchange(*pp_link_, net::kKvCap, f, &theirs, pp_link_->opts().connect_ms, &err) < 0) {
        RAD_ERR("two-node pipeline: the KV capacities were not exchanged: %s", err.c_str());
        return RAD_E_IO;
    }
    const std::string* t = theirs.find("kv tokens");
    char* end = nullptr;
    const long long peer = t ? std::strtoll(t->c_str(), &end, 10) : -2;
    if (!t || !end || *end || peer < -1) {
        pp_link_->fail("the peer's KV capacity is not a token count");
        RAD_ERR("two-node pipeline: the peer's KV capacity is not a token count");
        return RAD_E_STATE;
    }
    int64_t agreed = mine;
    if (peer >= 0 && (agreed < 0 || peer < agreed)) agreed = peer;
    *least = agreed;
    RAD_INFO("two-node pipeline: KV capped on both nodes before the carve at %lld tokens (this node "
             "pages %lld, the %s %lld): every group, a zeroed one too, holds the same blocks on both",
             (long long)agreed, (long long)mine, pp_leader() ? "follower" : "leader", peer);
    return RAD_OK;
}

int Engine::pp_serve_setup() {
    if (!pp_on()) return RAD_OK;
    const Program& p0 = ranks_[0]->program;
    if (p0.encoder.modalities != 0 || p0.audio_encoder.modalities != 0) {
        RAD_ERR("two-node pipeline (tp8 S4): the program declares an encoder, whose rows are not "
                "shipped to the follower; serve text only (--mm-max-patches 0 or a text container)");
        return RAD_E_UNSUPPORTED;
    }
    PpGlobal& g = pp_g();
    /* ---- the rings: this node's ring of each crossing, sized for the plugin's rows; one pair a lane
     * (tp8 S5), so each ring has at most one payload in flight as with one lane. P3: a chain's crossings (pp_chain_rings). */
    if (cfg_.pp_chain()) RAD_TRY(pp_chain_rings());
    for (int id = 0; id < RAD_PP_N_RINGS && !cfg_.pp_chain(); ++id) {
        const int64_t rb = g.row_bytes[id].load();
        const int parts = std::max(1, g.parts[id].load());
        if (rb <= 0) {
            RAD_ERR("two-node pipeline: the '%s' plugin names no stage crossing X%d (rad_pp_crossing): it "
                    "cannot run as a node of a two-node pipeline", plugins_.arch_plugin.c_str(), id + 1);
            return RAD_E_UNSUPPORTED;
        }
        /* + each part's alignment + the payload's trailer (review F6) */
        const int64_t cap = rb * cfg_.max_tok + (int64_t)parts * RAD_PP_PART_ALIGN + RAD_PP_TRAILER;
        for (int lane = 0; lane < n_lanes_; ++lane) {
            const int ix = lane * RAD_PP_N_RINGS + id;
            pp_ring_cap_[ix] = cap;
            void* mem = rad_dev_alloc(RAD_PP_RING_HDR + cap, RAD_MEM_HOST_PINNED);
            if (!mem) {
                RAD_ERR("two-node pipeline: no pinned host memory for crossing X%d's ring of lane %d (%s)", id + 1,
                        lane, humanb(RAD_PP_RING_HDR + cap).c_str());
                return RAD_E_NOMEM;
            }
            RadPpRing* r = static_cast<RadPpRing*>(mem);
            /* X1 goes leader -> follower, X2 follower -> leader. */
            const bool sends = (id == RAD_PP_X1) == pp_leader();
            net::ring_init(r, id, (uint64_t)cap, sends ? 0 : cfg_.tp,
                           (uint64_t)env_ms("RADIANCE_PP_RECV_DEADLINE_MS", 600000));
            /* tp8 loop P8: RADIANCE_PP_SEND_SPLIT -- who copies this node's payloads into its send ring */
            if (sends && cfg_.tp >= 2) {
                r->send_split = (uint64_t)pp_send_split();
                r->send_ranks = (uint64_t)cfg_.tp;
            }
            (sends ? pp_send_ : pp_recv_)[ix] = r;
        }
    }
    /* ---- tp8 loop P10: RADIANCE_PP_SEND_ASYNC -- one card staging buffer on the sending rank (rank 0, `sender` of the
     * plugin's stage_send), kept by the budget beside the step staging; every send ring names it. P3: the leader only on a
     * chain (a follower stage's crossings go on the pass's stream) */
    /* P3 round 2: a chain stage takes them too (its crossings into and out of its ranges; host-gated issue: a receive's payload has
     * landed when its pass is issued, so the side stream never waits on a payload behind this node's own later work) */
    if (const int64_t arows = pp_send_async_rows(); arows > 0) {
        const int64_t sb = pp_send_async_bytes();
        if (sb <= 0) {
            RAD_ERR("two-node pipeline: RADIANCE_PP_SEND_ASYNC=%lld but this node's crossing has no row bytes",
                    (long long)arows);
            return RAD_E_STATE;
        }
        RAD_TRY(rad_dev_set(ranks_[0]->device));
        pp_stage_dev_ = rad_dev_alloc(sb, RAD_MEM_DEVICE);
        if (!pp_stage_dev_) {
            RAD_ERR("two-node pipeline: RADIANCE_PP_SEND_ASYNC: no device memory for the %s staging buffer on card %d "
                    "(raise --gpu-headroom-mib by %lld, or unset the switch)", humanb(sb).c_str(), ranks_[0]->device,
                    (long long)((sb + (1 << 20) - 1) >> 20));
            return RAD_E_NOMEM;
        }
        pp_stage_dev_bytes_ = sb;
        const int rings = (int)pp_my_rings(true).size();   /* written by pp_async_fill_sends below */
        g_pp_live_rows.store(arows, std::memory_order_relaxed);
        RAD_INFO("two-node pipeline: RADIANCE_PP_SEND_ASYNC=%lld -- a %s payload of >= %lld rows is packed into a %s "
                 "staging buffer on card %d on the pass's stream and crosses into the send ring from a side stream of that "
                 "card, so the next pass starts at once (%d send ring(s)); passes of >= %lld rows are issued live, never "
                 "recorded (tp8 loop P10)", (long long)arows, pp_leader() ? "X1" : "X2", (long long)arows,
                 humanb(sb).c_str(), ranks_[0]->device, rings, (long long)arows);
    }
    /* ---- tp8 loop P10b: RADIANCE_PP_RECV_ASYNC -- a card staging buffer on every rank of this node, kept by the budget
     * beside the step staging; every receive ring names them */
    if (const int64_t rrows = pp_recv_async_rows(); rrows > 0) {
        const int64_t rb = pp_recv_async_bytes();
        if (rb <= 0) {
            RAD_ERR("two-node pipeline: RADIANCE_PP_RECV_ASYNC=%lld but this node's crossing has no row bytes", (long long)rrows);
            return RAD_E_STATE;
        }
        if ((int)ranks_.size() > RAD_PP_MAX_RANKS) {
            RAD_ERR("two-node pipeline: RADIANCE_PP_RECV_ASYNC: more ranks than a ring names (%d)", RAD_PP_MAX_RANKS);
            return RAD_E_UNSUPPORTED;
        }
        std::vector<void*> st(ranks_.size(), nullptr);
        for (size_t q = 0; q < ranks_.size(); ++q) {
            RAD_TRY(rad_dev_set(ranks_[q]->device));
            st[q] = rad_dev_alloc(rb, RAD_MEM_DEVICE);
            if (!st[q]) {
                RAD_ERR("two-node pipeline: RADIANCE_PP_RECV_ASYNC: no device memory for the %s staging buffer on card %d "
                        "(raise --gpu-headroom-mib by %lld, or unset the switch)", humanb(rb).c_str(), ranks_[q]->device,
                        (long long)((rb + (1 << 20) - 1) >> 20));
                (void)rad_dev_set(ranks_[0]->device);
                return RAD_E_NOMEM;
            }
        }
        (void)rad_dev_set(ranks_[0]->device);
        int rings = 0;
        for (RadPpRing* r : pp_my_rings(false)) {   /* P3 round 2: a chain stage's every receive crossing (the receiver made them) */
            for (size_t q = 0; q < st.size(); ++q) r->recv_stage[q] = (uint64_t)(uintptr_t)st[q];
            r->recv_cap = (uint64_t)rb;
            r->recv_rows = (uint64_t)rrows;
            ++rings;
        }
        const int64_t prev = g_pp_live_rows.load(std::memory_order_relaxed);
        g_pp_live_rows.store(prev > 0 ? std::min(prev, rrows) : rrows, std::memory_order_relaxed);
        RAD_INFO("two-node pipeline: RADIANCE_PP_RECV_ASYNC=%lld -- a %s payload of >= %lld rows is copied from the ring into "
                 "a %s staging buffer on each of the %zu cards by a side stream issued with the pass (it waits on the card "
                 "for the payload to land, beside the previous pass) and unpacked on the pass's stream (%d receive ring(s)); "
                 "passes of >= %lld rows are issued live, never recorded (tp8 loop P10b)", (long long)rrows,
                 pp_leader() ? "X2" : "X1", (long long)rrows, humanb(rb).c_str(), st.size(), rings,
                 (long long)g_pp_live_rows.load(std::memory_order_relaxed));
    }
    /* ---- tp8 loop P46: RADIANCE_PP_SEND_ASH -- a card staging buffer on every rank of this node for its share of a row-sharded
     * payload, kept by the budget beside the step staging; every send ring names them, fn4 pp_send_ash turns the path on / off */
    if (const int64_t hrows = pp_send_ash_rows(); hrows > 0) {
        const int64_t hb = pp_send_ash_bytes();
        if (hb <= 0) {
            RAD_ERR("two-node pipeline: RADIANCE_PP_SEND_ASH=%lld but this node's crossing has no row bytes", (long long)hrows);
            return RAD_E_STATE;
        }
        if ((int)ranks_.size() > RAD_PP_MAX_RANKS) {
            RAD_ERR("two-node pipeline: RADIANCE_PP_SEND_ASH: more ranks than a ring names (%d)", RAD_PP_MAX_RANKS);
            return RAD_E_UNSUPPORTED;
        }
        std::vector<void*> st(ranks_.size(), nullptr);
        for (size_t q = 0; q < ranks_.size(); ++q) {
            RAD_TRY(rad_dev_set(ranks_[q]->device));
            st[q] = rad_dev_alloc(hb, RAD_MEM_DEVICE);
            if (!st[q]) {
                RAD_ERR("two-node pipeline: RADIANCE_PP_SEND_ASH: no device memory for the %s staging buffer on card %d "
                        "(raise --gpu-headroom-mib by %lld, or unset the switch)", humanb(hb).c_str(), ranks_[q]->device,
                        (long long)((hb + (1 << 20) - 1) >> 20));
                (void)rad_dev_set(ranks_[0]->device);
                return RAD_E_NOMEM;
            }
        }
        (void)rad_dev_set(ranks_[0]->device);
        pp_ash_stage_ = st;
        pp_ash_stage_bytes_ = hb;
        const int rings = (int)pp_my_rings(true).size();   /* written by pp_async_fill_sends below */
        const int64_t prev = g_pp_live_rows.load(std::memory_order_relaxed);
        g_pp_live_rows.store(prev > 0 ? std::min(prev, hrows) : hrows, std::memory_order_relaxed);
        RAD_INFO("two-node pipeline: RADIANCE_PP_SEND_ASH=%lld -- a row-sharded %s payload of >= %lld rows: every one of the %zu ranks "
                 "packs its share into its own %s staging buffer on the pass's stream and a side stream of its card copies it into "
                 "the send ring (the split send's handshake unchanged), so the pass's stream goes on with the next pass (%d send "
                 "ring(s); fn4 pp_send_ash %d); passes of >= %lld rows are issued live, never recorded (tp8 loop P46)",
                 (long long)hrows, pp_leader() ? "X1" : "X2", (long long)hrows, st.size(), humanb(hb).c_str(), rings,
                 fn4::pp_send_ash(), (long long)g_pp_live_rows.load(std::memory_order_relaxed));
    }
    pp_async_fill_sends();   /* P3 round 2: P10 / P46's words into the send rings there are (a chain stage again after mapping) */
    if (cfg_.pp_chain()) return pp_chain_setup();   /* P3: rendezvous 2 a link, the data paths, the threads, ready */
    /* ---- rendezvous 2: what both carved and laid out */
    net::Facts f;
    {
        const KVManager& kv = ranks_[0]->kv;
        int64_t tokens = 0;
        for (const KVGroupPlan& p : kv.plans()) {
            f.add(fmt("kv group %d", p.index),
                  fmt("%s kind %d block %lld window_blocks %lld states %lld", p.name.c_str(), p.kind,
                      (long long)p.block_size, (long long)p.window_blocks, (long long)p.n_states) +
                      /* KVRAM: the leader's residency lists name slots: both nodes' slot caches are one size */
                      (p.host_backed ? fmt(" kvram_slots %lld%s", (long long)p.n_slots, p.hb_all ? " kvix" : "") : std::string()));
            /* Review F1: each group's carve -- block (or state) count and whether this node holds it
             * -- checked below: an id the leader hands out must exist wherever the follower holds the
             * group (pp_kv_agree capped both before the carve, so the counts come out equal). */
            f.add(fmt("kv blocks %d", p.index),
                  fmt("%lld %d", (long long)(p.paged() ? p.n_blocks : p.n_states), p.zero ? 1 : 0));
            if (p.kind == RAD_KV_FULL && p.block_size > 0 && !p.zero) {
                const int64_t t = p.n_blocks * p.block_size;
                if (tokens == 0 || t < tokens) tokens = t;
            }
        }
        f.add("kv tokens", std::to_string(tokens));
        /* tp8 S6: the leader's checkpoint slot ids must exist on the follower (its snapshots of its own
         * state groups land in the same slots) */
        f.add("checkpoint slots", std::to_string((long long)kv.checkpoint_slots()));
    }
    f.add("step batch layout", fmt("%016llx", (unsigned long long)sched_.wire_layout()));
    f.add("lanes", std::to_string(n_lanes_));
    for (int id = 0; id < RAD_PP_N_RINGS; ++id)
        f.add(fmt("crossing X%d", id + 1), fmt("%lld bytes a row in %d part(s)", (long long)g.row_bytes[id].load(),
                                               g.parts[id].load()));
    net::Facts theirs;
    std::string err;
    if (net::exchange(*pp_link_, net::kHello2, f, &theirs, pp_link_->opts().connect_ms, &err) < 0) {
        RAD_ERR("two-node pipeline: the second rendezvous failed: %s", err.c_str());
        return RAD_E_IO;
    }
    std::vector<std::string> own2 = { "kv tokens", "checkpoint slots" };
    for (const KVGroupPlan& p : ranks_[0]->kv.plans()) own2.push_back(fmt("kv blocks %d", p.index));
    std::vector<std::string> diff = net::differences(f, theirs, own2);
    /* The carve rule (review F1), the same verdict on both nodes: wherever the follower holds a
     * group, the leader's count of it may not exceed the follower's. A group the follower zeroes
     * (the leader's own sources, the drafter's) it never reads or writes, so its count there is free. */
    for (const KVGroupPlan& p : ranks_[0]->kv.plans()) {
        const std::string k = fmt("kv blocks %d", p.index);
        const std::string* a = f.find(k);
        const std::string* t = theirs.find(k);
        long long n_me = -1, n_peer = -1;
        int z_me = 0, z_peer = 0;
        if (!a || !t || std::sscanf(a->c_str(), "%lld %d", &n_me, &z_me) != 2 ||
            std::sscanf(t->c_str(), "%lld %d", &n_peer, &z_peer) != 2) {
            diff.push_back(fmt("%s: this node '%s', the peer '%s'", k.c_str(), a ? a->c_str() : "none",
                               t ? t->c_str() : "none"));
            continue;
        }
        const long long lead_n = pp_leader() ? n_me : n_peer, fol_n = pp_leader() ? n_peer : n_me;
        const bool fol_holds = !(pp_leader() ? z_peer : z_me);
        if (fol_holds && lead_n > fol_n)
            diff.push_back(fmt("KV group '%s': the leader can hand out %lld blocks, the follower holds %lld: ids past "
                               "the follower's carve", p.name.c_str(), lead_n, fol_n));
        else if (lead_n != fol_n)
            RAD_INFO("two-node pipeline: KV group '%s' holds %lld blocks on the leader, %lld on the follower, which "
                     "%s", p.name.c_str(), lead_n, fol_n, fol_holds ? "holds it (more than enough)" : "zeroes it");
    }
    {
        const std::string* a = f.find("checkpoint slots");
        const std::string* t = theirs.find("checkpoint slots");
        const long long me = a ? std::atoll(a->c_str()) : 0, them = t ? std::atoll(t->c_str()) : 0;
        const long long lead_ck = pp_leader() ? me : them, fol_ck = pp_leader() ? them : me;
        if (cfg_.prefix_cache && fol_ck < lead_ck)
            diff.push_back(fmt("checkpoint slots: the leader hands out %lld, the follower holds %lld (give both nodes "
                               "the same --checkpoint-slots)", lead_ck, fol_ck));
    }
    if (!diff.empty()) {
        for (const std::string& d : diff) RAD_ERR("two-node pipeline: the nodes differ: %s", d.c_str());
        RAD_ERR("two-node pipeline: %zu difference(s) after the KV carve: both refuse to serve", diff.size());
        pp_link_->fail("the second rendezvous found differences between the nodes");
        return RAD_E_STATE;
    }
    /* KV: block ids are the leader's; neither node may hand out one the other has not carved. Both
     * capped before the carve (pp_kv_agree) and every group's block count is equal (above). "kv
     * tokens" is the least over this node's own groups, for the log. */
    const int64_t mine = std::atoll(f.find("kv tokens")->c_str());
    const int64_t peer = std::atoll(theirs.find("kv tokens") ? theirs.find("kv tokens")->c_str() : "0");
    /* The follower refuses a replayed block id or slot past its own carve instead of writing it
     * (BatchBuilder::set_wire_limits): loud where a cap broke, never a write outside the pool. */
    if (pp_follower()) {
        std::vector<int64_t> ids, slots;
        for (const KVGroupPlan& p : ranks_[0]->kv.plans()) {
            if (p.index < 0) continue;
            if ((size_t)p.index >= ids.size()) { ids.resize((size_t)p.index + 1, -1); slots.resize((size_t)p.index + 1, -1); }
            if (p.zero) continue;   /* nothing carved here, nothing written: no limit */
            if (p.paged() && p.n_blocks > 0 && p.block_size > 0) {
                ids[(size_t)p.index] = p.n_blocks;
                slots[(size_t)p.index] = p.n_blocks * p.block_size;
            } else if (p.stateful() && p.n_states > 0) {
                ids[(size_t)p.index] = slots[(size_t)p.index] = p.n_states;
            }
        }
        for (int lane = 1; lane < n_lanes_; ++lane) sched_of(lane).set_wire_limits(ids, slots);
        sched_.set_wire_limits(std::move(ids), std::move(slots));
    }
    /* ---- the verbs data path, then the link's threads */
    if (cfg_.node_link == 1) {
        sockaddr_storage a{};
        socklen_t al = sizeof a;
        char ip[INET6_ADDRSTRLEN] = "";
        if (getsockname(pp_link_->fd(), (sockaddr*)&a, &al) == 0 && a.ss_family == AF_INET)
            inet_ntop(AF_INET, &((sockaddr_in*)&a)->sin_addr, ip, sizeof ip);
        const char* dev = std::getenv("RADIANCE_PP_DEV");
        const char* gid = std::getenv("RADIANCE_PP_GID");
        std::unique_ptr<net::DataPath> dp =
            net::verbs_open_n(*pp_link_, dev ? dev : "auto", ip, gid ? std::atoi(gid) : -1, pp_send_,
                              pp_recv_, n_lanes_ * RAD_PP_N_RINGS, &err);
        if (!dp) {
            RAD_ERR("two-node pipeline: --node-link verbs: %s", err.c_str());
            return RAD_E_UNSUPPORTED;
        }
        RAD_INFO("two-node pipeline: %s", dp->describe().c_str());
        pp_link_->set_data_path(std::move(dp));
    }
    pp_link_->attach_n(pp_send_, pp_recv_, n_lanes_ * RAD_PP_N_RINGS);
    /* Review F2 / F3: the follower's answers to the leader's switch asks and its applied values are
     * taken off the leader's receive thread (nothing else reads the leader's control frames while it
     * serves). */
    if (pp_leader())
        pp_link_->on_control = [this](net::Msg& m) -> bool {
            if (m.h.kind == net::kFn4Ans) {
                std::lock_guard<std::mutex> lk(pp_ans_mu_);
                pp_ans_seq_ = m.h.seq;
                pp_ans_verdict_ = (int)(int64_t)m.h.aux;
                pp_ans_why_.assign(m.body.begin(), m.body.end());
                pp_ans_cv_.notify_all();
                return true;
            }
            if (m.h.kind == net::kFn4State) {
                std::vector<int32_t> v(m.body.size() / sizeof(int32_t));
                if (!v.empty()) std::memcpy(v.data(), m.body.data(), v.size() * sizeof(int32_t));
                fn4::note_peer(v.data(), (int)v.size());
                return true;
            }
            return false;
        };
    pp_link_->start();
    /* tp8 S5: RADIANCE_PP_STAMPS=PATH -- every stage pass's busy interval on this node into
     * PATH.leader / PATH.follower (Engine::pp_stamp), for the host backend's throughput check */
    if (const char* sp = std::getenv("RADIANCE_PP_STAMPS"); sp && *sp) {
        const std::string path = fmt("%s.%s", sp, pp_leader() ? "leader" : "follower");
        pp_stamps_ = std::fopen(path.c_str(), "w");
        if (pp_stamps_) RAD_INFO("two-node pipeline: stage busy stamps into %s", path.c_str());
    }
    for (int ix = 0; ix < n_lanes_ * RAD_PP_N_RINGS; ++ix)
        g.ring[ix] = pp_send_[ix] ? pp_send_[ix] : pp_recv_[ix];
    /* Ready on both sides before the leader serves. */
    if (pp_link_->send(net::kReady, 0, 0, role(cfg_.pp_rank), (int64_t)std::strlen(role(cfg_.pp_rank))) < 0) {
        RAD_ERR("two-node pipeline: %s", pp_link_->why().c_str());
        return RAD_E_IO;
    }
    net::Msg m;
    if (pp_link_->recv(&m, pp_link_->opts().connect_ms) < 0 || m.h.kind != net::kReady) {
        RAD_ERR("two-node pipeline: the peer did not report ready: %s", pp_link_->why().c_str());
        return RAD_E_IO;
    }
    if (pp_leader()) {
        for (int lane = 0; lane < n_lanes_; ++lane)
            sched_of(lane).set_build_hook([this, lane](const RadBatch* b) { pp_on_build(b, lane); });
        /* A switch request names a lever of the whole pipeline: one the leader does not declare (its
         * layers are the follower's) is taken when the follower takes it (fn4::check). */
        fn4::set_peer_check([this](const std::string& n, int v, std::string* why) { return pp_peer_check(n, v, why); });
    }
    /* tp8 S6: the KV-copy check (debug). Each copied layer's pool starts zeroed on both nodes, so a
     * block neither node has written compares equal and the CRC is over the blocks the leader has
     * handed out. */
    pp_kv_check_every_ = env_ms("RADIANCE_PP_KV_CHECK", 0);
    if (pp_kv_check_every_ > 0) {
        std::vector<std::array<int32_t, 3>> regs;
        {
            std::lock_guard<std::mutex> lk(g.kv_mu);
            regs = g.kv_copies;
        }
        std::string names;
        for (const auto& c : regs)
            for (auto& rk : ranks_) {
                const KVGroupPlan* p = rk->kv.plan(c[0]);
                if (!p || !p->base || p->zero || !p->paged() || c[1] < 0 || c[1] >= p->n_layers) continue;
                if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                (void)rad_memset_async((char*)p->base + (int64_t)c[1] * p->layer_stride(), 0, p->layer_stride(),
                                       rk->ctx.stream());
                (void)rad_stream_sync(rk->ctx.stream());
                if (p->kvram() && p->hb_host)   /* KVRAM: the copy layer's mirror rows too (what the check sums) */
                    std::memset(p->hb_host + (int64_t)c[1] * p->hb_host_stride, 0, (size_t)p->hb_host_stride);
                if (rk.get() == ranks_[0].get())
                    names += fmt("%s%s layer %d", names.empty() ? "" : ", ", p->name.c_str(), (int)c[2]);
            }
        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
        RAD_INFO("two-node pipeline: RADIANCE_PP_KV_CHECK=%d: the copied KV layers (%s) zeroed on every rank; the "
                 "leader sends their CRC-32C every %d trunk steps and the follower compares its own",
                 pp_kv_check_every_, names.empty() ? "none on this cut" : names.c_str(), pp_kv_check_every_);
        /* tp8 loop D85: the check's cost bounded (the leader names each check's block range; the follower follows the frame) */
        if (const int k = env_ms("RADIANCE_PP_KV_CHECK_ROLL", 0); k > 1 && cfg_.pp_rank == 0) {
            pp_kv_check_roll_ = std::min(k, 1 << 20);
            RAD_INFO("two-node pipeline: RADIANCE_PP_KV_CHECK_ROLL=%d (tp8 loop D85): each KV-copy check compares one %d-th of every "
                     "copied layer's held blocks, a cursor a layer walking them in order, so the whole pool is compared every %d "
                     "checks at a %d-th of the cost (the follower CRCs the range the frame names)",
                     pp_kv_check_roll_, pp_kv_check_roll_, pp_kv_check_roll_, pp_kv_check_roll_);
            /* tp8 loop D85b: the cursor paced to the pool's growth (unset = D85's cursor) */
            if (env_ms("RADIANCE_PP_KV_CHECK_ROLL_PACE", 0) == 1) {
                pp_kv_roll_pace_ = true;
                RAD_INFO("two-node pipeline: RADIANCE_PP_KV_CHECK_ROLL_PACE=1 (tp8 loop D85b): each check also takes the blocks a "
                         "layer's held top grew by since its last check, so a sweep of [0, held top) ends within %d checks however "
                         "fast the pool grows", pp_kv_check_roll_);
            }
        }
        /* tp8 loop P37: the check's timing under lanes (the leader plans; the follower compares whenever it arrives) */
        if (const char* v = std::getenv("RADIANCE_PP_KV_CHECK_DEFER"); v && std::atoi(v) > 0 && cfg_.pp_rank == 0) {
            pp_kv_check_defer_ = true;
            RAD_INFO("two-node pipeline: RADIANCE_PP_KV_CHECK_DEFER=1 (tp8 loop P37): under lanes a due KV-copy check waits for a "
                     "round with no prompt rows in flight or waiting, at most %d more trunk steps, instead of draining the "
                     "pipeline inside a prompt (the copies compared and the tokens are unchanged)", pp_kv_check_every_);
        }
    }
    RAD_INFO("two-node pipeline: the %s of W(%d,%d) is ready; link %s:%d (%s), crossings X1 %lld / X2 %lld "
             "bytes a row (rings %s / %s, %d lane%s), KV %lld tokens here, %lld on the peer",
             role(cfg_.pp_rank), cfg_.pp_cut_h, cfg_.pp_cut_t, cfg_.pp_peer.c_str(), cfg_.pp_port,
             cfg_.node_link ? "verbs" : "tcp", (long long)g.row_bytes[0].load(), (long long)g.row_bytes[1].load(),
             humanb(pp_ring_cap_[0]).c_str(), humanb(pp_ring_cap_[1]).c_str(), n_lanes_, n_lanes_ == 1 ? "" : "s",
             (long long)mine, (long long)peer);
    return RAD_OK;
}

/* ================================================================== the leader */
void Engine::pp_on_build(const RadBatch* b, int lane) {
    if (!pp_link_ || !b) return;
    if (pp_trunk_pending_[lane]) {
        pp_link_->fail(fmt("lane %d: the leader built a pass before its trunk step was released (a schedule this "
                           "build does not ship)", lane));
        return;
    }
    if (b->draft_pass == 0 && b->enc == 0) { pp_trunk_pending_[lane] = true; return; }
    /* A drafter's pass: its uploads, not its pass, on the follower. Its frame is made here -- the
     * span is the builder's until the next build -- and sent by the step loop before the next trunk
     * step (pp_ship), so no socket write runs inside the scheduler's lock, which every drafter build
     * holds (review robustness 1(e)). The follower needs it only before that trunk step. */
    std::vector<uint8_t> fr;
    const char* span = nullptr;
    int64_t n = 0;
    if (pp_frame(b, false, &fr, &span, &n, lane) < 0) return;
    const size_t at = fr.size();
    fr.resize(at + (size_t)n);
    if (n > 0) std::memcpy(fr.data() + at, span, (size_t)n);
    pp_draft_q_.emplace_back(b->step, lane, std::move(fr));
}

void Engine::pp_set_pass(int lane, int part, int seg_l0, int seg_l1, int band, int lflags, int tband, int rband, int rkeys) {
    PpGlobal& g = pp_g();
    g.lane.store(lane, std::memory_order_relaxed);
    g.part.store(part, std::memory_order_relaxed);
    g.band.store(band, std::memory_order_relaxed);   /* tp8 loop P28: every other pass resets it */
    g.tband.store(tband, std::memory_order_relaxed); /* tp8 loop D39: the same */
    g.rband.store(rband, std::memory_order_relaxed); /* tp8 loop P41: the same */
    g.rkeys.store(rkeys, std::memory_order_relaxed); /* tp8 loop P41 step 5: the same */
    /* tp8 dev M9: a leader's head / tail part names its segment too (seg_l1 > 0); 0 = the whole part, as before */
    const bool seg = part == RAD_PP_PART_SEG || ((part == RAD_PP_PART_HEAD || part == RAD_PP_PART_TAIL) && seg_l1 > 0);
    g.seg_l0.store(seg ? seg_l0 : 0, std::memory_order_relaxed);
    g.seg_l1.store(seg ? seg_l1 : 0, std::memory_order_relaxed);
    /* tp8 loop D40: only a leader head / tail segment carries RAD_PP_LSEG_* bits; every other pass resets them */
    g.lflags.store(seg && part != RAD_PP_PART_SEG ? lflags : 0, std::memory_order_relaxed);
}

int Engine::pp_frame(const RadBatch* b, bool run, std::vector<uint8_t>* out, const char** span, int64_t* span_n,
                     int lane) {
    BatchBuilder::Wire w;
    const char* sp = nullptr;
    if (!sched_of(lane).wire_last(&w, &sp) || w.step != b->step || w.draft_pass != b->draft_pass) {
        pp_link_->fail(fmt("step %d: the build to ship is not the batch's", b->step));
        return RAD_E_STATE;
    }
    StepHdr h;
    h.run = run ? 1 : 0;
    h.step = b->step;
    h.lane = lane;
    if (sched_of(lane).plan().phase != RAD_PHASE_DECODE) h.flags |= 1;
    for (const StepEntry& e : sched_of(lane).plan().e)
        if (e.home >= 0) h.flags |= 1;
    if (run && pp_ship_ahead_) h.flags |= 2;   /* tp8 dev D10 round 2 */
    if (run && pp_ship_band_) h.flags |= 4;    /* tp8 loop P28: a band pass (the follower's parts start at h + k) */
    if (run && pp_ship_tband_) h.flags |= 8;   /* tp8 loop D39: a tail band pass (the follower's parts end at t - j) */
    if (run && pp_ship_rband_) h.flags |= 32;  /* tp8 loop P41: a reverse pass (the follower's parts start at the band layer h - 1) */
    if (run && pp_ship_rkeys_) h.flags |= 64;  /* tp8 loop P41 step 5: X1 in the keys form (the follower stores layer h - 1's keys) */
    if (run && lane >= 0 && lane < 32 && ((pp_relay_mask_ >> lane) & 1u)) h.flags |= 16;   /* tp8 MERGE: a relay lane's BG step (bit 8 = D39's tail band on the dev line) */
    if (run && sched_of(lane).cold_bg_step()) h.flags |= 128;   /* tp8 loop P58 (lever CDP): a lone cold prompt's chunk on a BG lane, run whole */
    /* Lever PRB (PREFILL TEAM 1126): bit 12 -- the leader holds its prompt-resident body for this step (it left, or leaves at
     * this step's tail, when clear); the follower enters and leaves with it (Engine::prb_follow). */
    if (prb_mode_ && prb_on_ && prb_exit_step_ != b->step) h.flags |= 4096;
    if (run) {
        h.n_fn4 = fn4::kSwitches;
        fn4::requests(h.fn4_n, h.fn4_v);
        h.psk_valid = psk_last_valid_ ? 1 : 0;
        h.psk_dec = psk_last_dec_;
        h.psk_n = psk_last_valid_ ? (int32_t)psk_ahead_.size() : 0;
        if (pp_clears_.size() > (size_t)kMaxClears) {
            pp_link_->fail(fmt("step %d: %zu state slots to zero, past the step frame's %d", b->step,
                               pp_clears_.size(), kMaxClears));
            return RAD_E_STATE;
        }
        h.n_clears = (int32_t)pp_clears_.size();
    }
    static thread_local std::vector<int32_t> ck;
    ck.clear();
    if (run) {
        if (const int cs = pp_ck_list(&ck, lane); cs < 0) {
            pp_link_->fail(fmt("step %d: its checkpoint restores / saves could not be listed", b->step));
            return cs;
        }
        h.n_ck = (int32_t)ck.size();
    }
    out->assign(sizeof h + (size_t)h.psk_n * 3 * sizeof(int32_t) + (size_t)h.n_clears * 2 * sizeof(int32_t) +
                    (size_t)h.n_ck * sizeof(int32_t) + sizeof w, 0);
    uint8_t* q = out->data();
    std::memcpy(q, &h, sizeof h);
    q += sizeof h;
    if (h.psk_n > 0) {
        std::memcpy(q, psk_ahead_.data(), (size_t)h.psk_n * 4); q += (size_t)h.psk_n * 4;
        std::memcpy(q, psk_rows_.data(), (size_t)h.psk_n * 4);  q += (size_t)h.psk_n * 4;
        for (int i = 0; i < h.psk_n; ++i) {
            const int32_t fl = (size_t)i < psk_flags_.size() ? psk_flags_[(size_t)i] : 0;
            std::memcpy(q, &fl, 4); q += 4;
        }
    }
    for (int i = 0; i < h.n_clears; ++i) {
        const int32_t gs[2] = { pp_clears_[(size_t)i].first, pp_clears_[(size_t)i].second };
        std::memcpy(q, gs, sizeof gs);
        q += sizeof gs;
    }
    if (h.n_ck > 0) {
        std::memcpy(q, ck.data(), (size_t)h.n_ck * sizeof(int32_t));
        q += (size_t)h.n_ck * sizeof(int32_t);
    }
    std::memcpy(q, &w, sizeof w);
    if (run) pp_clears_.clear();
    *span = sp;
    *span_n = w.used;
    return RAD_OK;
}

/* The drafter builds since the last frame, in their order (each names its lane in its header: the follower replays it into that
 * lane's builder before that lane's next trunk step) -- pp_ship's first part, and (tp8 loop D79) a lane's drafter wait's. */
int Engine::pp_draft_flush() {
    if (!pp_link_) return RAD_OK;
    for (auto& [step, dlane, fr] : pp_draft_q_) {
        (void)dlane;
        if (const int st = pp_link_->send(net::kStep, (uint64_t)step, 0, fr.data(), (int64_t)fr.size()); st < 0) {
            pp_draft_q_.clear();
            return st;
        }
        ++pp_builds_shipped_;
    }
    if (pph_rm_ && pph_) pph_->rm_draft += (int64_t)pp_draft_q_.size();   /* tp8 loop D78: sent on the head's path */
    pp_draft_q_.clear();
    return RAD_OK;
}

int Engine::pp_ship(const RadBatch* b, bool run, int lane) {
    if (!pp_link_) return RAD_OK;
    /* The drafter builds since the last trunk step, in their order, before this one (each names its
     * lane in its header: the follower replays it into that lane's builder). */
    RAD_TRY(pp_draft_flush());
    if (pph_rm_) pph_rm_[PostPhases::kRDraftQ] = rad_mono_ns();   /* tp8 loop D78: the drafter builds sent (a log mark only) */
    /* tp8 S6 (RADIANCE_PP_KV_CHECK=N): every N trunk steps, the copied KV layers' CRCs after the last
     * one, before this step's frame (the follower compares them after its own last step) */
    if (pp_ship_kv_due(run)) pp_kv_check_send();
    std::vector<uint8_t> head;
    const char* span = nullptr;
    int64_t n = 0;
    RAD_TRY(pp_frame(b, run, &head, &span, &n, lane));
    if (pph_rm_ && pph_) {   /* tp8 loop D78 */
        pph_->rm_bytes += (int64_t)head.size() + n;
        pph_rm_[PostPhases::kRFrame] = rad_mono_ns();
    }
    const int st = pp_link_->send2(net::kStep, (uint64_t)b->step, run ? 1 : 0, head.data(), (int64_t)head.size(),
                                   span, n);
    if (pph_rm_) pph_rm_[PostPhases::kRSend] = rad_mono_ns();   /* tp8 loop D78 */
    if (st < 0) return st;
    ++pp_builds_shipped_;
    if (run) {
        ++pp_steps_shipped_;
        /* Robustness 2: the leader's own stage of this step has begun; its X1 is due. */
        pp_link_->note_released((uint64_t)pp_steps_shipped_);
    }
    return RAD_OK;
}

bool Engine::pp_ship_kv_due(bool run) const {
    return run && pp_kv_check_every_ > 0 && pp_steps_shipped_ > 0 && pp_steps_shipped_ % pp_kv_check_every_ == 0 && n_lanes_ <= 1;
}

/* tp8 loop D91 (lever SAI, fn4 host_spin + 4096, the leader): pp_ship(b, true, lane) around a whole head's issue (lane_head). The
 * frame is made here, where pp_ship makes it (the release's PSK plan, clears, checkpoint words and switch table: the same bytes);
 * its span is the lane builder's last build, which nothing rewrites before this lane's next build. The drafter builds queued and
 * the frame go out in pp_ship_after once the ranks are back, in pp_ship's order -- the host's ~0.3 ms of sends (lq268 c1: the
 * builds 0.21, the frame 0.10 ms a head) then run while the leader's card runs the head and the follower waits on its card for
 * X1 (~3.4 ms a c1 step, lq301), not between the drafter's end and the head. D78's marks: nothing sent on the head's path. */
int Engine::pp_ship_make(const RadBatch* b, int lane) {
    if (!pp_link_) return RAD_OK;
    if (pp_sai_.on) return RAD_E_STATE;
    if (pph_rm_) pph_rm_[PostPhases::kRDraftQ] = rad_mono_ns();   /* tp8 loop D78: no drafter build sent on the head's path */
    const char* span = nullptr;
    int64_t n = 0;
    RAD_TRY(pp_frame(b, true, &pp_sai_.head, &span, &n, lane));
    if (pph_rm_ && pph_) {   /* tp8 loop D78 */
        pph_->rm_bytes += (int64_t)pp_sai_.head.size() + n;
        pph_rm_[PostPhases::kRFrame] = rad_mono_ns();
        pph_rm_[PostPhases::kRSend] = pph_rm_[PostPhases::kRFrame];   /* not sent on the head's path */
    }
    pp_sai_.span = span;
    pp_sai_.span_n = n;
    pp_sai_.step = b->step;
    pp_sai_.on = true;
    return RAD_OK;
}

int Engine::pp_ship_after() {
    if (!pp_link_) return RAD_OK;
    if (!pp_sai_.on) return RAD_E_STATE;
    pp_sai_.on = false;
    const uint64_t s0 = rad_mono_ns();
    pp_sai_builds_ += (int64_t)pp_draft_q_.size();
    RAD_TRY(pp_draft_flush());
    const int st = pp_link_->send2(net::kStep, (uint64_t)pp_sai_.step, 1, pp_sai_.head.data(), (int64_t)pp_sai_.head.size(),
                                   pp_sai_.span, pp_sai_.span_n);
    pp_sai_.span = nullptr;
    pp_sai_.span_n = 0;
    if (st < 0) return st;
    ++pp_builds_shipped_;
    ++pp_steps_shipped_;
    pp_link_->note_released((uint64_t)pp_steps_shipped_);
    ++pp_sai_n_;
    pp_sai_ms_ += (double)(rad_mono_ns() - s0) / 1e6;
    return RAD_OK;
}

std::string Engine::pp_sai_text() const {
    return fmt("%lld whole heads issued before their frame was sent (lever SAI, fn4 host_spin + 4096, tp8 loop D91; host_spin %d now): "
               "the drafter builds + frame sent after the ranks' issue %.3f ms a head on average (%lld builds); %lld heads shipped first "
               "(a KV-copy check owed before the frame); %lld heads shipped first over the load bound (lever SAI's + 8192 x L, tp8 loop "
               "D91b; L %d now)", (long long)pp_sai_n_, fn4::host_spin(),
               pp_sai_n_ ? pp_sai_ms_ / (double)pp_sai_n_ : 0.0, (long long)pp_sai_builds_, (long long)pp_sai_kv_,
               (long long)pp_sai_over_, fn4::ship_after_bound());
}

/* tp8 loop D91b (lever SAI's load bound, fn4 host_spin + 8192 x L with + 4096): SAI acts on a head only while the decode lanes' last
 * steps decoded <= L sequences in all (Scheduler::decoded_seqs over the lanes that are not BG -- lever MLB's / D49b's load); above
 * it the head ships first, as without SAI, counted. L 0: no bound. Timing only (rule A, as SAI). */
bool Engine::pp_sai_load_ok() {
    const int L = fn4::ship_after_bound();
    if (L <= 0) return true;
    int64_t dec = 0;
    for (int q = 0; q < n_lanes_; ++q)
        if (!lanes_.is_bg(q)) dec += sched_of(q).decoded_seqs();
    if (dec <= L) return true;
    ++pp_sai_over_;
    return false;
}

/* tp8 dev M9: pp_ship(b, true, lane) in two halves -- the drafter builds queued and the step's frame made now (at the step's
 * first head segment: its release's PSK plan, clears and checkpoint list are this step's), the frame sent at its last
 * head segment, so the follower does not issue the pass (and spin on its card for X1) while the leader's head segments and
 * the other lanes' parts between them run. */
int Engine::pp_ship_hold(const RadBatch* b, int lane) {
    if (!pp_link_) return RAD_OK;
    if (lane < 0 || lane >= RAD_PP_MAX_LANES) return RAD_E_INVAL;
    RAD_TRY(pp_draft_flush());
    PpHeld& h = pp_held_[lane];
    const char* span = nullptr;
    int64_t n = 0;
    pp_frame_held_ = true;   /* tp8 loop D143: the KVRAM records go when the frame does (pp_ship_release) */
    const int fs = pp_frame(b, true, &h.head, &span, &n, lane);
    pp_frame_held_ = false;
    RAD_TRY(fs);
    h.span.assign(span, span + n);
    h.step = b->step;
    h.on = true;
    return RAD_OK;
}

int Engine::pp_ship_release(int lane) {
    if (!pp_link_) return RAD_OK;
    if (lane < 0 || lane >= RAD_PP_MAX_LANES || !pp_held_[lane].on) return RAD_E_STATE;
    PpHeld& h = pp_held_[lane];
    h.on = false;
    /* tp8 loop D143: the KVRAM records pending now (its own, unless a frame sent since its first segment carried them, and those of
     * steps after it whose frames have not gone), at the front of its checkpoint words -- where pp_ck_list puts them */
    if (!kvram_q_.empty() && kvram_knobs().test_mut != 6) {
        std::vector<int32_t> kw;
        kvram_take_words(lane, &kw);
        StepHdr fh;
        if (!kw.empty() && h.head.size() >= sizeof fh) {
            std::memcpy(&fh, h.head.data(), sizeof fh);
            const size_t at = sizeof fh + (size_t)std::max(0, fh.psk_n) * 3 * sizeof(int32_t) +
                              (size_t)std::max(0, fh.n_clears) * 2 * sizeof(int32_t);
            if (at > h.head.size()) return RAD_E_STATE;
            fh.n_ck += (int32_t)kw.size();
            std::memcpy(h.head.data(), &fh, sizeof fh);
            const uint8_t* kb = (const uint8_t*)kw.data();
            h.head.insert(h.head.begin() + (std::ptrdiff_t)at, kb, kb + kw.size() * sizeof(int32_t));
        }
    }
    const int st = pp_link_->send2(net::kStep, (uint64_t)h.step, 1, h.head.data(), (int64_t)h.head.size(), h.span.data(),
                                   (int64_t)h.span.size());
    if (st < 0) return st;
    ++pp_builds_shipped_;
    ++pp_steps_shipped_;
    pp_link_->note_released((uint64_t)pp_steps_shipped_);
    return RAD_OK;
}

/* The leader asks the follower whether it takes a switch value (fn4::check, on an HTTP thread). The
 * follower answers between its steps (follower_loop). */
int Engine::pp_peer_check(const std::string& name, int v, std::string* why) {
    if (!pp_link_ || !pp_link_->alive()) {
        *why = "the link to the follower is down";
        return 0;
    }
    std::lock_guard<std::mutex> one(pp_ask_mu_);
    uint64_t id = 0;
    {
        std::lock_guard<std::mutex> lk(pp_ans_mu_);
        id = ++pp_ask_seq_;
    }
    if (cfg_.pp_chain()) {   /* P3: the ask fans out to every stage; taken when no stage refuses and one takes it */
        const std::string body = name + "\t" + std::to_string(v);
        {   /* review F11: the answers' entry exists before the ask goes; an answer for an ask no longer waited for is dropped */
            std::lock_guard<std::mutex> lk(pp_ans_mu_);
            pp_ans_multi_[id];
        }
        if (pp_link_->send(net::kFn4Ask, id, 0, body.data(), (int64_t)body.size()) < 0) {
            std::lock_guard<std::mutex> lk(pp_ans_mu_);
            pp_ans_multi_.erase(id);
            *why = "the ask did not go out: " + pp_link_->why();
            return 0;
        }
        const size_t want = pp_peers_.size();
        const int wait_ms = env_ms("RADIANCE_PP_ASK_MS", 10000);
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
        std::unique_lock<std::mutex> lk(pp_ans_mu_);
        while (pp_ans_multi_[id].size() < want) {
            if (!pp_link_->alive()) { *why = "the link to a stage went down"; pp_ans_multi_.erase(id); return 0; }
            if (std::chrono::steady_clock::now() >= end) {
                *why = fmt("%zu of %zu stages answered within %d ms", pp_ans_multi_[id].size(), want, wait_ms);
                pp_ans_multi_.erase(id);
                return 0;
            }
            pp_ans_cv_.wait_for(lk, std::chrono::milliseconds(50));
        }
        int verdict = -1;
        std::string w;
        for (const auto& a : pp_ans_multi_[id]) {
            if (a.first < 0) { verdict = -1; w = a.second; break; }
            if (a.first > 0) verdict = 1;
            if (w.empty()) w = a.second;
        }
        pp_ans_multi_.erase(id);
        *why = w;
        return verdict > 0 ? 1 : -1;
    }
    const std::string body = name + "\t" + std::to_string(v);
    if (pp_link_->send(net::kFn4Ask, id, 0, body.data(), (int64_t)body.size()) < 0) {
        *why = "the ask did not go out: " + pp_link_->why();
        return 0;
    }
    const int wait_ms = env_ms("RADIANCE_PP_ASK_MS", 10000);
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
    std::unique_lock<std::mutex> lk(pp_ans_mu_);
    while (pp_ans_seq_ != id) {
        if (!pp_link_->alive()) { *why = "the link to the follower went down"; return 0; }
        if (std::chrono::steady_clock::now() >= end) {
            *why = fmt("the follower did not answer within %d ms", wait_ms);
            return 0;
        }
        pp_ans_cv_.wait_for(lk, std::chrono::milliseconds(50));
    }
    *why = pp_ans_why_;
    return pp_ans_verdict_ > 0 ? 1 : -1;
}

/* tp8 loop P8: RADIANCE_PP_SEND_SPLIT=0 (default: rank 0 copies a payload into the send ring), 1 (every rank its share), 2
 * (rank 0 copies it, every other rank compares its share of its own parts: a check of 1's premise, the parts replicated
 * over the ranks); read once, said once. */
int Engine::pp_send_split() {
    static const int mode = [] {
        const char* v = std::getenv("RADIANCE_PP_SEND_SPLIT");
        const int m = v && (v[0] == '1' || v[0] == '2') && !v[1] ? v[0] - '0' : 0;
        if (v && *v && !m && std::strcmp(v, "0"))
            RAD_WARN("two-node pipeline: RADIANCE_PP_SEND_SPLIT=%s is not 0 / 1 / 2: rank 0 copies each payload", v);
        return m;
    }();
    static bool said = false;
    if (mode && !said) {
        said = true;
        RAD_INFO("two-node pipeline: RADIANCE_PP_SEND_SPLIT=%d -- %s (tp8 loop P8)", mode,
                 mode == 1 ? "every rank copies its share of a crossing's payload into this node's send ring, rank 0 "
                             "publishes it (X1 on the leader, X2 on the follower)"
                           : "rank 0 copies each payload, every other rank compares its share of its own parts with "
                             "the ring's bytes (the check of RADIANCE_PP_SEND_SPLIT=1); the sums at stop");
    }
    return mode;
}

/* P3 round 2: this node's send (or receive) rings: two nodes and a chain's leader -- the X1 / X2 arrays (a chain's leader sends
 * its first crossing and receives its last, which they hold); a chain stage -- every crossing out of (into) one of its ranges,
 * every lane (a shared ring's sender's entry is null until it is mapped, pp_chain_map_peer) */
std::vector<RadPpRing*> Engine::pp_my_rings(bool sends) const {
    std::vector<RadPpRing*> v;
    if (cfg_.pp_chain() && pp_follower()) {
        for (const PpXing& x : pp_xing_)
            if ((sends ? x.from : x.to) == cfg_.pp_rank)
                for (int l = 0; l < n_lanes_; ++l)
                    if (x.ring[l]) v.push_back(x.ring[l]);
        return v;
    }
    for (int ix = 0; ix < RAD_PP_MAX_RING_IX; ++ix)
        if (RadPpRing* r = sends ? pp_send_[ix] : pp_recv_[ix]) v.push_back(r);
    return v;
}

/* ... and the row bytes and parts of its largest crossing that way, from the declares (false before them) */
bool Engine::pp_dir_max(bool sends, int64_t* row_bytes, int* parts) const {
    PpGlobal& g = pp_g();
    int64_t rb = 0;
    int pa = 1;
    if (cfg_.pp_chain() && pp_follower()) {
        std::map<int, std::pair<int64_t, int>> xat;
        {
            std::lock_guard<std::mutex> lk(g.xat_mu);
            xat = g.xat;
        }
        const auto& H = cfg_.pp_hops;
        for (size_t j = 1; j + 1 < H.size(); ++j) {
            if (H[j].node != cfg_.pp_rank) continue;
            const int at = sends ? H[j + 1].lo : H[j].lo;   /* out of the range into the next hop / into the range */
            if (const auto it = xat.find(at); it != xat.end()) {
                rb = std::max(rb, it->second.first);
                pa = std::max(pa, it->second.second);
            }
        }
    } else {
        const int id = pp_leader() == sends ? RAD_PP_X1 : RAD_PP_X2;
        rb = g.row_bytes[id].load();
        pa = std::max(1, g.parts[id].load());
    }
    if (rb <= 0) return false;
    *row_bytes = rb;
    *parts = pa;
    return true;
}

/* P3 round 2: the async send paths' words into every send ring of this node (pp_serve_setup; a chain stage again once its shared
 * rings are mapped): P10's node staging buffer (rank 0) and P46's every rank's */
void Engine::pp_async_fill_sends() {
    for (RadPpRing* r : pp_my_rings(true)) {
        if (pp_stage_dev_ && pp_send_async_rows() > 0) {
            r->stage_dev = (uint64_t)(uintptr_t)pp_stage_dev_;
            r->stage_cap = (uint64_t)pp_stage_dev_bytes_;
            r->async_rows = (uint64_t)pp_send_async_rows();
        }
        if (!pp_ash_stage_.empty() && pp_send_ash_rows() > 0) {
            for (size_t q = 0; q < pp_ash_stage_.size(); ++q) r->send_stage[q] = (uint64_t)(uintptr_t)pp_ash_stage_[q];
            r->send_stage_cap = (uint64_t)pp_ash_stage_bytes_;
            r->ash_rows = (uint64_t)pp_send_ash_rows();
        }
    }
    pp_ash_apply();
}

/* tp8 loop P10: RADIANCE_PP_SEND_ASYNC=N (rows; unset / 0 = off): a payload of >= N rows is packed into a
 * card staging buffer on the pass's stream and crosses PCIe from a side stream (abi/rad_pp.h RadPpRing::async_rows);
 * every pass of >= N rows is issued live. Read once. */
int64_t Engine::pp_send_async_rows() {
    static const int64_t rows = [] {
        const char* v = std::getenv("RADIANCE_PP_SEND_ASYNC");
        if (!v || !*v) return (int64_t)0;
        char* end = nullptr;
        const long long n = std::strtoll(v, &end, 10);
        if (!end || *end || n < 0) {
            RAD_WARN("two-node pipeline: RADIANCE_PP_SEND_ASYNC=%s is not a row count: every payload on the pass's stream", v);
            return (int64_t)0;
        }
        return (int64_t)n;
    }();
    return rows;
}

/* The staging buffer RADIANCE_PP_SEND_ASYNC needs on this node's sending card: the largest send ring's capacity (one
 * payload a node in flight on the side stream), 0 when off or before the crossings are declared. The budget keeps it
 * beside the step staging on rank 0 (engine_bringup.cpp), pp_serve_setup allocates it. */
int64_t Engine::pp_send_async_bytes() const {
    if (!pp_on() || pp_send_async_rows() <= 0) return 0;
    int64_t rb = 0;
    int parts = 1;
    if (!pp_dir_max(true, &rb, &parts)) return 0;
    return rb * cfg_.max_tok + (int64_t)parts * RAD_PP_PART_ALIGN + RAD_PP_TRAILER;
}

/* tp8 loop P10b: RADIANCE_PP_RECV_ASYNC=N (rows; unset / 0 = off): a payload of >= N rows is copied from the receive ring
 * into the rank's card staging buffer from a side stream issued with the pass, and unpacked on the pass's stream; every
 * pass of >= N rows is issued live. Read once. */
int64_t Engine::pp_recv_async_rows() {
    static const int64_t rows = [] {
        const char* v = std::getenv("RADIANCE_PP_RECV_ASYNC");
        if (!v || !*v) return (int64_t)0;
        char* end = nullptr;
        const long long n = std::strtoll(v, &end, 10);
        if (!end || *end || n < 0) {
            RAD_WARN("two-node pipeline: RADIANCE_PP_RECV_ASYNC=%s is not a row count: every payload on the pass's stream", v);
            return (int64_t)0;
        }
        return (int64_t)n;
    }();
    return rows;
}

/* The staging buffer RADIANCE_PP_RECV_ASYNC needs on every rank of this node: the receive ring's capacity. */
int64_t Engine::pp_recv_async_bytes() const {
    if (!pp_on() || pp_recv_async_rows() <= 0) return 0;
    int64_t rb = 0;
    int parts = 1;
    if (!pp_dir_max(false, &rb, &parts)) return 0;
    return rb * cfg_.max_tok + (int64_t)parts * RAD_PP_PART_ALIGN + RAD_PP_TRAILER;
}

/* tp8 loop P46: RADIANCE_PP_SEND_ASH=N (rows; unset / 0 = off): a row-sharded share of a payload of >= N rows crosses from its
 * card's side stream through the rank's staging buffer (abi/rad_pp.h RadPpRing::ash_rows); every pass of >= N rows is issued
 * live. Read once. */
int64_t Engine::pp_send_ash_rows() {
    static const int64_t rows = [] {
        const char* v = std::getenv("RADIANCE_PP_SEND_ASH");
        if (!v || !*v) return (int64_t)0;
        char* end = nullptr;
        const long long n = std::strtoll(v, &end, 10);
        if (!end || *end || n < 0) {
            RAD_WARN("two-node pipeline: RADIANCE_PP_SEND_ASH=%s is not a row count: every share on the pass's stream", v);
            return (int64_t)0;
        }
        return (int64_t)n;
    }();
    return rows;
}

/* The staging buffer RADIANCE_PP_SEND_ASH needs on every rank of this node: a rank's rows of the masked parts are at most
 * ceil(--max-num-batched-tokens / ranks) rows of the crossing's row bytes, and rank `sender`'s whole other parts (a
 * crossing's kv-source / keep words, a small share of its row bytes) fit the sixteenth on top; a share over it takes the pass's
 * stream (counted: RadPpRing::ash_over). 0 when off or before the crossings are declared. */
int64_t Engine::pp_send_ash_bytes() const {
    if (!pp_on() || pp_send_ash_rows() <= 0) return 0;
    int64_t rb = 0;
    int parts = 1;
    if (!pp_dir_max(true, &rb, &parts)) return 0;
    const int64_t tp = std::max(1, cfg_.tp);
    const int64_t q = (cfg_.max_tok + tp - 1) / tp;
    return rb * q + rb * cfg_.max_tok / 16 + (int64_t)parts * RAD_PP_PART_ALIGN;
}

/* fn4 pp_send_ash's value into this node's send rings (every rank thread parked: setup, or a switch change between steps) */
void Engine::pp_ash_apply() {
    if (pp_send_ash_rows() <= 0) return;
    const int v = fn4::pp_send_ash() == 1 ? 1 : 0;
    for (RadPpRing* r : pp_my_rings(true)) r->ash_on = (uint64_t)v;
    if (pp_ash_on_ >= 0 && pp_ash_on_ != v) {
        uint64_t sends = 0, over = 0;
        for (const RadPpRing* r : pp_my_rings(true))
            for (int q = 0; q < RAD_PP_MAX_RANKS; ++q) {
                sends += __atomic_load_n(&r->ash_sends[q], __ATOMIC_ACQUIRE);
                over += __atomic_load_n(&r->ash_over[q], __ATOMIC_ACQUIRE);
            }
        RAD_INFO("two-node pipeline: fn4 pp_send_ash %d -> %d on this node's send rings (%llu shares from the side streams so far, "
                 "%llu over the buffer; tp8 loop P46)", pp_ash_on_, v, (unsigned long long)sends, (unsigned long long)over);
    }
    pp_ash_on_ = v;
}

/* tp8 loop P8: what RADIANCE_PP_SEND_SPLIT=2's other ranks compared, summed over the lanes' send rings, a line a crossing. */
void Engine::pp_split_note() {
    /* tp8 loop P46: how many row-sharded shares crossed from the side streams, by rank */
    if (pp_send_ash_rows() > 0) {
        uint64_t all = 0, sends[RAD_PP_MAX_RANKS] = {}, over = 0;
        for (const RadPpRing* r : pp_my_rings(true)) {
            all += __atomic_load_n(&r->ready, __ATOMIC_ACQUIRE);
            for (int q = 0; q < RAD_PP_MAX_RANKS; ++q) {
                sends[q] += __atomic_load_n(&r->ash_sends[q], __ATOMIC_ACQUIRE);
                over += __atomic_load_n(&r->ash_over[q], __ATOMIC_ACQUIRE);
            }
        }
        std::string by;
        for (int q = 0; q < RAD_PP_MAX_RANKS && q < (int)ranks_.size(); ++q)
            by += fmt("%s%llu", q ? " / " : "", (unsigned long long)sends[q]);
        RAD_INFO("two-node pipeline: RADIANCE_PP_SEND_ASH=%lld -- of this node's %llu %s payloads, shares from the side streams by "
                 "rank %s, %llu share(s) over the staging buffer on the pass's stream (fn4 pp_send_ash %d; tp8 loop P46)",
                 (long long)pp_send_ash_rows(), (unsigned long long)all, pp_leader() ? "X1" : "X2", by.c_str(),
                 (unsigned long long)over, fn4::pp_send_ash());
    }
    /* tp8 loop P10: how many payloads crossed from the side stream */
    if (pp_send_async_rows() > 0) {
        uint64_t all = 0, async = 0;
        for (const RadPpRing* r : pp_my_rings(true)) {
            all += __atomic_load_n(&r->ready, __ATOMIC_ACQUIRE);
            async += __atomic_load_n(&r->async_sends, __ATOMIC_ACQUIRE);
        }
        RAD_INFO("two-node pipeline: RADIANCE_PP_SEND_ASYNC=%lld -- %llu of this node's %llu %s payloads crossed from the "
                 "side stream (tp8 loop P10)", (long long)pp_send_async_rows(), (unsigned long long)async,
                 (unsigned long long)all, pp_leader() ? "X1" : "X2");
    }
    /* tp8 loop P10b: how many payloads every rank took through its staging buffer */
    if (pp_recv_async_rows() > 0) {
        uint64_t all = 0, async = 0;
        for (const RadPpRing* r : pp_my_rings(false)) {
            for (int q = 0; q < RAD_PP_MAX_RANKS && (uint64_t)q < r->n_ranks; ++q) {
                all += __atomic_load_n(&r->taken[q], __ATOMIC_ACQUIRE);
                async += __atomic_load_n(&r->recv_async[q], __ATOMIC_ACQUIRE);
            }
        }
        RAD_INFO("two-node pipeline: RADIANCE_PP_RECV_ASYNC=%lld -- %llu of this node's %llu %s receives (all ranks) came "
                 "through the staging buffers from the side stream (tp8 loop P10b)", (long long)pp_recv_async_rows(),
                 (unsigned long long)async, (unsigned long long)all, pp_leader() ? "X2" : "X1");
    }
    for (int id = 0; id < RAD_PP_N_RINGS; ++id) {
        uint64_t payloads = 0, cmp = 0, diff = 0, mode = 0, by[RAD_PP_MAX_RANKS] = {}, part[RAD_PP_MAX_PARTS] = {};
        uint64_t pbytes[RAD_PP_MAX_PARTS] = {}, nparts = 0;
        for (int lane = 0; lane < n_lanes_; ++lane) {
            const RadPpRing* r = pp_send_[lane * RAD_PP_N_RINGS + id];
            if (!r || !r->send_split) continue;
            mode = r->send_split;
            payloads += __atomic_load_n(&r->ready, __ATOMIC_ACQUIRE);
            nparts = std::max<uint64_t>(nparts, std::min<uint64_t>(r->parts, RAD_PP_MAX_PARTS));
            for (int k = 0; k < RAD_PP_MAX_PARTS; ++k) pbytes[k] = std::max<uint64_t>(pbytes[k], r->part_bytes[k]);
            for (int q = 0; q < RAD_PP_MAX_RANKS && (uint64_t)q < r->send_ranks; ++q) {
                cmp += __atomic_load_n(&r->cmp_words[q], __ATOMIC_ACQUIRE);
                const uint64_t d = __atomic_load_n(&r->diff_words[q], __ATOMIC_ACQUIRE);
                by[q] += d;
                diff += d;
                for (int k = 0; k < RAD_PP_MAX_PARTS; ++k) part[k] += __atomic_load_n(&r->diff_part[q][k], __ATOMIC_ACQUIRE);
            }
        }
        if (mode != 2) continue;
        std::string per, parts;
        for (int q = 1; q < cfg_.tp && q < RAD_PP_MAX_RANKS; ++q) per += fmt("%srank %d %llu", q > 1 ? ", " : "", q,
                                                                          (unsigned long long)by[q]);
        for (uint64_t k = 0; k < nparts; ++k)
            parts += fmt("%spart %llu (%llu B in the last payload) %llu", k ? ", " : "", (unsigned long long)k,
                         (unsigned long long)pbytes[k], (unsigned long long)part[k]);
        RAD_INFO("two-node pipeline: RADIANCE_PP_SEND_SPLIT=2 check of X%d's %llu payloads: %llu 4-byte words compared, "
                 "%llu differ (%s; by part, in this node's crossing line's order: %s)%s", id + 1, (unsigned long long)payloads,
                 (unsigned long long)cmp, (unsigned long long)diff, per.c_str(), parts.c_str(),
                 diff ? " -- the parts are NOT replicated: do not use RADIANCE_PP_SEND_SPLIT=1" : " -- every share = rank 0's bytes");
    }
}

void Engine::pp_close(const char* why) {
    if (pp_stamps_) { std::fclose(pp_stamps_); pp_stamps_ = nullptr; }
    if (!pp_link_ || pp_closed_) return;
    pp_closed_ = true;
    pp_split_note();
    if (pp_leader()) fn4::set_peer_check(nullptr);
    if (cfg_.pp_chain() && pp_leader()) {   /* round 2 R2-D: the leader's own count (its head / tail passes) */
        int64_t ps[fn4::kPskStats] = {};
        if (fn4::psk_stats(ps) > 0)
            RAD_INFO("pipeline chain: the leader's lever PSK -- %lld pass(es) followed a plan, %lld plan(s) dropped as not matching the "
                     "pass, %lld step(s) found their plan slot taken by a newer step (round 2 R2-D)", (long long)ps[0], (long long)ps[5],
                     (long long)ps[15]);
    }
    pp_link_->close(why);
    for (PpPeer& P : pp_peers_)   /* P3: a chain's other links */
        if (P.own) {
            if (pp_leader() && P.own->fan_async_frames() > 0)   /* P3 round 2 */
                RAD_INFO("pipeline chain: %llu frame(s) to stage %d through its link's writer thread, its queue at most %s",
                         (unsigned long long)P.own->fan_async_frames(), P.peer, humanb(P.own->fan_async_peak()).c_str());
            P.own->close(why);
        }
    RAD_INFO("two-node pipeline: link closed (%s); %lld steps and %lld builds shipped", why,
             (long long)pp_steps_shipped_, (long long)pp_builds_shipped_);
    if (pp_kv_tier_ && pp_leader())   /* tp8 loop P85 */
        RAD_INFO("two-node pipeline: host KV tier (lever HKT, tp8 loop P85): %lld write-back batch(es) of %lld entries and %lld "
                 "restore chain(s) of %lld entries sent to the follower", (long long)pp_tier_frames_[0],
                 (long long)pp_tier_jobs_[0], (long long)pp_tier_frames_[1], (long long)pp_tier_jobs_[1]);
    if (pp_kv_tier_ && ranks_[0]->tierx.stats().restore_fenced > 0)   /* tp8 loop P97 round 90 */
        RAD_INFO("two-node pipeline: host KV tier: %lld restore(s) on rank 0 waited for its compute stream first "
                 "(RADIANCE_KV_TIER_RESTORE_FENCE=1 / 2, tp8 loop P97)", (long long)ranks_[0]->tierx.stats().restore_fenced);
}

/* ================================================================== tp8 S6: checkpoints, the KV-copy check */
/* The step's checkpoint restores (kind 0: before the pass) and saves (kind 1: behind it), as the leader's step
 * loop and save_checkpoints run them: each [kind, checkpoint slot, n state slots, n window rows, lever TI's first
 * row (-1: none), the sequence's state slots (per stateful group, plans() order), the window block ids], from the
 * leader's tables. The follower's
 * groups are the leader's in the same order, so the ids address its own pools and checkpoint store. */
int Engine::pp_ck_list(std::vector<int32_t>* out, int lane) {
    out->clear();
    /* KVRAM: the residency records not yet sent (kvram_step, before this frame), first -- the follower applies them before
     * its pass, like the restores (kind 2: [2, group, words, 0, seq, (block, slot) words]); tp8 loop D143: every step's, in the
     * leader's order, and none in a held frame when it is made (pp_ship_release adds what is pending when it is sent) */
    if (lane >= 0 && lane < RAD_PP_MAX_LANES && !kvram_q_.empty() && !(pp_frame_held_ && kvram_knobs().test_mut != 6))
        kvram_take_words(lane, out);
    /* tp8 S5 + S6: the lane's plan (its scheduler's lock is lane 0's: one lock for every lane) */
    Scheduler& ls = sched_of(lane);
    const StepPlan& plan = ls.plan();
    bool any = false;
    for (const StepEntry& e : plan.e) any = any || e.ckpt_restore >= 0 || (e.ckpt_slot >= 0 && e.ckpt_tok >= 0);
    if (!any) return RAD_OK;
    return ls.locked([&]() -> int {
        std::vector<int32_t> slots, win;
        for (const StepEntry& e : plan.e)
            for (int kind = 0; kind < 2; ++kind) {
                int32_t ck = -1;
                int64_t pos = 0;
                if (kind == 0) {
                    if (e.ckpt_restore < 0) continue;
                    ck = e.ckpt_restore;
                    pos = e.ctx_len;
                } else {
                    if (e.ckpt_slot < 0 || e.ckpt_tok < 0) continue;
                    ck = e.ckpt_slot;
                    pos = e.ctx_len + e.ckpt_tok + 1;
                }
                if (!state_slots_of(e.seq, &slots)) continue;
                win.clear();
                if (ranks_[0]->kv.has_window_snapshot() && !ranks_[0]->kv.window_rows(e.seq, pos, &win)) return RAD_E_STATE;
                /* lever TI (save_checkpoints): a snapshot inside the entry's chunk patches the CONV window with the
                 * plugin's mapped ids of the rows ending at it -- the step row after the snapshot, or -1 */
                int32_t first = -1;
                if (kind == 1 && e.ckpt_tok < e.n_tokens - 1) {
                    int64_t row0 = 0;
                    for (const StepEntry& o : plan.e) {
                        if (&o == &e) break;
                        row0 += o.n_tokens;
                    }
                    first = (int32_t)(row0 + e.ckpt_tok + 1);
                }
                out->push_back(kind);
                out->push_back(ck);
                out->push_back((int32_t)slots.size());
                out->push_back((int32_t)win.size());
                out->push_back(first);
                out->insert(out->end(), slots.begin(), slots.end());
                out->insert(out->end(), win.begin(), win.end());
            }
        return RAD_OK;
    });
}

int Engine::pp_ck_apply(const int32_t* q, int32_t n, bool save, const KVManager::RowParts* rows, bool whole) {
    int32_t i = 0;
    std::vector<int32_t> win;
    constexpr int32_t H = 5;   /* kind, slot, n state slots, n window rows, the TI patch's first row */
    while (i + H <= n) {
        const int32_t kind = q[i], ck = q[i + 1], ns = q[i + 2], nw = q[i + 3], first = q[i + 4];
        if (ns < 0 || nw < 0 || (int64_t)i + H + ns + nw > n) return RAD_E_STATE;
        if (kind == 2) {   /* KVRAM: the leader's residency records, before the pass (never with the saves) */
            if (!save) RAD_TRY(kvram_apply_words(q + i, H + ns + nw));
            i += H + ns + nw;
            continue;
        }
        if ((kind == 1) == save) {
            /* tp8 F2: the slot ids are the leader's (its store hands them out and gives them back); this node's store
             * mirrors them, so a save takes the leader's id here (it is never handed out on this node) and a restore
             * finds what the save behind an earlier pass wrote. A give-back is not mirrored: a slot the leader reuses
             * is simply written again. */
            if (save && ck_store_.enabled() && !ck_store_.in_use(ck) && !ck_store_.take(ck)) {
                RAD_ERR("follower: the leader's checkpoint slot %d is outside this node's store of %lld slots (start both "
                        "nodes with the same --checkpoint-slots)", (int)ck, (long long)ck_store_.capacity());
                return RAD_E_STATE;
            }
            win.assign(q + i + H + ns, q + i + H + ns + nw);
            if (whole) {
                ++pp_ck_done_[save ? 1 : 0];   /* tp8 loop H1 */
                pp_ck_rows_ += nw;
            }
            for (auto& rk : ranks_) {
                if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                int st = save ? rk->kv.checkpoint_save(q + i + H, ns, ck, rk->ctx.stream(), &win, rows)
                              : rk->kv.checkpoint_restore(q + i + H, ns, ck, rk->ctx.stream(), &win);
                /* lever TI: the CONV window of a snapshot inside the chunk, from this node's mapped ids -- only on a node that
                 * holds an Engram layer (ti_capable_: the plugin's rad_ckpt_conv_src probe). A node with none keeps the
                 * CONV group (every group of the published declare) but no layer of it reads the group, so its rows in a
                 * snapshot are never read here and stay the chunk end's (loop FINDINGS F27: W(15,35)'s follower, behind a
                 * TI-capable leader, failed the pair at the first such snapshot) */
                if (st >= 0 && save && whole && first >= 0 && rk->kv.has_conv_state() && ti_capable_) {
                    const void* ids = nullptr;
                    int ctx = 0;
                    if (fn4::ckpt_conv_src(rk->index, &ids, &ctx) <= 0 || !ids || ctx <= 0 || first < ctx) {
                        RAD_ERR("follower: rank %d has no source of the CONV window at row %d for a snapshot inside "
                                "the chunk", rk->index, (int)first);
                        st = RAD_E_STATE;
                    } else {
                        st = rk->kv.checkpoint_patch_conv(ck, (const char*)ids + (int64_t)(first - ctx) * 4, ctx,
                                                          rk->ctx.stream());
                    }
                }
                if (st < 0) {
                    RAD_ERR("follower: rank %d could not %s checkpoint slot %d: %s", rk->index,
                            save ? "save into" : "restore from", (int)ck, rad_strerror(st));
                    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                    return st;
                }
            }
            if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
        }
        i += H + ns + nw;
    }
    return i == n ? RAD_OK : RAD_E_STATE;
}

/* ================================================================== tp8 loop P85: the host KV tier on the pair (lever HKT) */
/* Both nodes, before the tier is pinned: each its slot count (--prefix-cache-mib over its own slot bytes: its own layers'
 * shards) and copy batch (TierExec::sizes over its own entry); both take the least, so a slot id and a batch the leader hands
 * out are this node's too. */
int Engine::pp_tier_agree(int64_t* slots, int64_t* max_copy) {
    if (!pp_link_) return RAD_OK;
    net::Facts f, theirs;
    f.add("tier slots", std::to_string(*slots));
    f.add("tier copy", std::to_string(*max_copy));
    std::string err;
    if (net::exchange(*pp_link_, net::kTierCap, f, &theirs, pp_link_->opts().connect_ms, &err) < 0) {
        RAD_ERR("two-node pipeline: the host KV tier's sizes were not exchanged (tp8 loop P85): %s", err.c_str());
        return RAD_E_IO;
    }
    auto num = [&](const char* k) -> long long {
        const std::string* t = theirs.find(k);
        char* end = nullptr;
        const long long v = t ? std::strtoll(t->c_str(), &end, 10) : -1;
        return t && end && !*end ? v : -1;
    };
    const long long ps = num("tier slots"), pc = num("tier copy");
    if (ps <= 0 || pc <= 0 || *slots <= 0 || *max_copy <= 0) {
        pp_link_->fail("the host KV tier's sizes do not agree");
        RAD_ERR("two-node pipeline: the host KV tier (RADIANCE_KV_TIER_PAIR=1, tp8 loop P85): this node %lld slots / %lld "
                "entries a copy, the %s %lld / %lld -- both need a host tier (--prefix-cache-mib on both nodes)",
                (long long)*slots, (long long)*max_copy, pp_leader() ? "follower" : "leader", ps, pc);
        return RAD_E_STATE;
    }
    const int64_t mine = *slots, mc = *max_copy;
    *slots = std::min<int64_t>(mine, (int64_t)ps);
    *max_copy = std::min<int64_t>(mc, (int64_t)pc);
    RAD_INFO("two-node pipeline: the host KV tier holds %lld slots on both nodes (this node's --prefix-cache-mib gives %lld, the "
             "%s's %lld), copies of up to %lld entries (tp8 loop P85, lever HKT)", (long long)*slots, (long long)mine,
             pp_leader() ? "follower" : "leader", ps, (long long)*max_copy);
    return RAD_OK;
}

/* The leader: a copy its ranks just issued -- a write-back batch (restore false) or a restore chain -- as one kTier frame:
 * [restore, jobs, groups, then per job its host slot and one block id a cached group], the jobs that carry blocks only (a
 * restore chain past rank 0's reservation cut carries none). Sent in issue order, before any step frame planned after it. */
int Engine::pp_tier_send(bool restore, const std::vector<TierJob>& jobs, const std::vector<char>* ok) {
    if (!pp_link_ || !pp_kv_tier_ || !pp_leader()) return RAD_OK;
    const size_t ng = ranks_[0]->prefix.entry_groups().size();
    std::vector<int32_t> w(3, 0);
    w[0] = restore ? 1 : 0;
    w[2] = (int32_t)ng;
    int32_t n = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        const TierJob& j = jobs[i];
        if (j.blocks.size() != ng || j.host_slot < 0 || (ok && (i >= ok->size() || !(*ok)[i]))) continue;
        w.push_back(j.host_slot);
        w.insert(w.end(), j.blocks.begin(), j.blocks.end());
        ++n;
    }
    if (n == 0) return RAD_OK;
    w[1] = n;
    const int k = restore ? 1 : 0;
    const int st = pp_link_->send(net::kTier, (uint64_t)(pp_tier_frames_[0] + pp_tier_frames_[1]), (uint64_t)k, w.data(),
                                  (int64_t)(w.size() * sizeof(int32_t)));
    if (st < 0) {
        RAD_ERR("two-node pipeline: a host KV tier %s of %d entries could not be sent to the follower: %s (tp8 loop P85)",
                restore ? "restore" : "write-back", (int)n, pp_link_->why().c_str());
        return st;
    }
    pp_tier_journal(restore ? 2 : 1, (int64_t)(pp_tier_frames_[0] + pp_tier_frames_[1]), pp_steps_shipped_, w.data(),
                    (int64_t)w.size());   /* tp8 loop P97 round 90 (debug; unset: nothing) */
    ++pp_tier_frames_[k];
    pp_tier_jobs_[k] += n;
    return RAD_OK;
}

/* The follower at its stop: each rank's write-back copies timed on its transfer stream (start past the compute wait -> landed),
 * the bound of its compute stream's wait at fence_copy (the lever's cost on this node); the last batch is read if landed. */
void Engine::pp_tier_fence_line() {
    int64_t n = 0;
    double sum = 0, mx = 0;
    for (auto& rk : ranks_) {
        if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
        (void)rk->tierx.copy_state();
        const TierExec::Stats& t = rk->tierx.stats();
        n = std::max(n, t.copy_timed);
        sum = std::max(sum, t.copy_ms_sum);
        mx = std::max(mx, t.copy_ms_max);
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    RAD_INFO("follower: host KV tier (lever HKT, tp8 loop P85): write-back copies timed %lld, %.1f ms summed on the slowest rank (max %.2f "
             "ms a copy) = the bound of this node's compute wait at the copies' fence", (long long)n, sum, mx);
    /* tp8 loop P97 round 93: H (pp_tier_apply) */
    const bool rep = ranks_.size() > 1 && ranks_[0]->tierx.rep_bytes() > 0;
    RAD_INFO("follower: host KV tier (tp8 loop P97 round 93, RADIANCE_PP_TIER_REP_WAIT=%d): %lld of %lld restored entries read a slot "
             "whose rank-0 write-back gather had not landed (H; %lld restore frame(s)), %lld wait(s) for it, %.1f ms waited -- %s",
             pp_tier_rep_wait_ < 0 ? 0 : pp_tier_rep_wait_, (long long)pp_tier_hz_jobs_, (long long)pp_tier_rep_jobs_,
             (long long)pp_tier_hz_frames_, (long long)pp_tier_hz_waits_, pp_tier_hz_ms_,
             rep ? fmt("the slot's replicated window (%lld B, written by rank 0, read back by all %zu ranks)",
                       (long long)ranks_[0]->tierx.rep_bytes(), ranks_.size()).c_str()
                 : pp_tier_rep_wait_ == 2 ? "the host control (one rank or no replicated window here)"
                                          : "no replicated window read by another rank here: nothing to count");
}

/* The follower, at the frame's receipt (in the leader's issue order, before every later frame's pass): the copy on each
 * of its ranks. A write-back reads only blocks the leader published (committed: their passes ran here before the leader
 * could plan it); the previous batch is landed first (one copy region a rank), and every later pass on the rank waits for
 * this one, since the leader frees and reuses a block once its own ranks' copies landed. A restore writes the ids the
 * leader reserved and makes the rank's stream wait for it, as on the leader. */
int Engine::pp_tier_apply(const std::vector<uint8_t>& body, uint64_t seq) {
    const size_t nw = body.size() / sizeof(int32_t);
    std::vector<int32_t> w(nw);
    if (nw) std::memcpy(w.data(), body.data(), nw * sizeof(int32_t));
    const size_t ng = ranks_[0]->prefix.entry_groups().size();
    if (!pp_kv_tier_ || !ranks_[0]->tierx.enabled()) {
        RAD_ERR("follower: a host KV tier frame %llu arrived, but this node's tier is off (RADIANCE_KV_TIER_PAIR=1 and "
                "--prefix-cache-mib on both nodes; tp8 loop P85)", (unsigned long long)seq);
        return RAD_E_STATE;
    }
    if (nw < 3 || w[2] != (int32_t)ng || w[1] < 0 || nw != 3 + (size_t)w[1] * (1 + ng)) {
        RAD_ERR("follower: host KV tier frame %llu is damaged (%zu words, %d entries of %d groups; this node's entry has %zu)",
                (unsigned long long)seq, nw, nw >= 3 ? (int)w[1] : -1, nw >= 3 ? (int)w[2] : -1, ng);
        return RAD_E_STATE;
    }
    const bool restore = w[0] != 0;
    pp_tier_journal(restore ? 2 : 1, (int64_t)seq, -1, w.data(), (int64_t)w.size());   /* tp8 loop P97 round 90 (debug) */
    /* RADIANCE_PP_TEST_TIER_SKIP=1 (this node, a test's negative control): the restores are dropped, so the follower's blocks
     * keep what was there -- the host case must then see other tokens */
    static const bool skip = [] { const char* v = std::getenv("RADIANCE_PP_TEST_TIER_SKIP"); return v && !std::strcmp(v, "1"); }();
    if (skip && restore) {
        ++pp_tier_frames_[1];
        pp_tier_jobs_[1] += w[1];
        return RAD_OK;
    }
    std::vector<TierJob> jobs((size_t)w[1]);
    const int32_t* q = w.data() + 3;
    for (TierJob& j : jobs) {
        j.kind = restore ? TierJob::Kind::ToDevice : TierJob::Kind::WriteBack;
        j.host_slot = *q++;
        /* tp8 loop P97 (TEST lq320): the frame carries no prefix key, and RADIANCE_DEBUG_TIER_VERIFY keys this node's round-trip
         * sums by it -- every job shared the zero key, so each restore was held against the LAST write-back's sum. The host slot
         * names the entry here (the leader reuses a slot only after its entry left the tier): the key is the slot's. */
        j.key.hi = 0x736c6f74ull;   /* "slot" */
        j.key.lo = (uint64_t)(uint32_t)j.host_slot;
        j.blocks.assign(q, q + ng);
        q += ng;
    }
    /* tp8 loop P97 round 93 (lever HKT beside lever KVR): every rank's restore reads the slot's replicated window, which rank 0's
     * write-back alone writes; a rank orders its restore only behind its own copies. H = restore jobs of a slot whose rank-0 gather
     * (the last write-back frame) has not landed; RADIANCE_PP_TIER_REP_WAIT=1 waits for it first, =2 is the host control. */
    if (pp_tier_rep_wait_ < 0) {
        pp_tier_rep_wait_ = 0;
        if (const char* v = std::getenv("RADIANCE_PP_TIER_REP_WAIT"); v && *v && std::strcmp(v, "0") != 0) {
            if (!std::strcmp(v, "1") || !std::strcmp(v, "2")) {
                pp_tier_rep_wait_ = v[0] - '0';
                RAD_INFO("follower: RADIANCE_PP_TIER_REP_WAIT=%d (tp8 loop P97 round 93): %s", pp_tier_rep_wait_,
                         pp_tier_rep_wait_ == 1 ? "a restore frame naming a slot whose rank-0 write-back gather has not landed waits for "
                                                  "it first (every rank reads the slot's replicated window back)"
                                                : "THE HOST CONTROL: every restore of a slot of the last write-back frame counts, landed "
                                                  "or not (no wait)");
            } else {
                RAD_WARN("follower: RADIANCE_PP_TIER_REP_WAIT=%s: only 1, or 2 (the host control) -- off (tp8 loop P97)", v);
            }
        }
    }
    const bool rep_hz = (ranks_.size() > 1 && ranks_[0]->tierx.rep_bytes() > 0) || pp_tier_rep_wait_ == 2;
    if (restore && rep_hz) {
        pp_tier_rep_jobs_ += (int64_t)jobs.size();
        if (!pp_tier_wb_last_.empty()) {
            const bool out = ranks_[0]->tierx.copy_in_flight();   /* sets rank 0's device */
            int64_t n = 0;
            if (out || pp_tier_rep_wait_ == 2)
                for (const TierJob& j : jobs) n += pp_tier_wb_last_.count(j.host_slot) ? 1 : 0;
            if (n > 0) {
                pp_tier_hz_jobs_ += n;
                ++pp_tier_hz_frames_;
                if (out && pp_tier_rep_wait_ == 1) {
                    const uint64_t t0 = rad_mono_ns();
                    ranks_[0]->tierx.copy_sync();   /* its answer (and any error) stays for the next write-back's copy_state */
                    pp_tier_hz_ms_ += (double)(rad_mono_ns() - t0) / 1e6;
                    ++pp_tier_hz_waits_;
                }
            }
            if (!out && pp_tier_rep_wait_ != 2) pp_tier_wb_last_.clear();
        }
    }
    int st = RAD_OK;
    for (auto& rk : ranks_) {
        if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
        RadStream s = rk->ctx.stream();
        if (!restore) {
            int cs = rk->tierx.copy_state();
            if (cs == 0) cs = rk->tierx.wait_copy();
            if (cs < 0) { st = cs; RAD_ERR("follower: rank %d's previous host KV tier copy failed", rk->index); break; }
            if ((st = rk->tierx.issue_copy(jobs, s)) < 0 || (st = rk->tierx.fence_copy(s)) < 0) {
                RAD_ERR("follower: rank %d could not copy %zu host KV tier entries out: %s", rk->index, jobs.size(),
                        rad_strerror(st));
                break;
            }
        } else {
            std::vector<char> ok;
            st = rk->tierx.issue_restore(jobs, s, &ok);
            size_t good = 0;
            while (good < ok.size() && ok[good]) ++good;
            if (st < 0 || good != jobs.size()) {
                RAD_ERR("follower: rank %d restored %zu of %zu host KV tier entries: %s", rk->index, good, jobs.size(),
                        rad_strerror(st < 0 ? st : RAD_E_STATE));
                st = st < 0 ? st : RAD_E_STATE;
                break;
            }
        }
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    if (st < 0) return st;
    if (!restore && rep_hz) {   /* tp8 loop P97 round 93: the slots rank 0's gather now writes (one batch out a rank) */
        if (pp_tier_rep_wait_ != 2) pp_tier_wb_last_.clear();   /* the control keeps every slot ever written back */
        for (const TierJob& j : jobs) pp_tier_wb_last_.insert(j.host_slot);
    }
    ++pp_tier_frames_[restore ? 1 : 0];
    pp_tier_jobs_[restore ? 1 : 0] += (int64_t)jobs.size();
    return RAD_OK;
}

/* CRC-32C of a copied layer's blocks [first, first + count) on rank 0 (its stream drained first); today's check passes
 * first 0 and count = the held top. */
int Engine::pp_kv_crc(int32_t group, int32_t slot, int64_t first, int64_t count, uint32_t* crc, int64_t* bytes) {
    const KVGroupPlan* p = ranks_[0]->kv.plan(group);
    if (!p || !p->base || p->zero || !p->paged() || slot < 0 || slot >= p->n_layers) return RAD_E_STATE;
    /* KVRAM: a host-backed group's bytes are its mirror's (always complete; a slot equals its row) */
    const bool hb = p->kvram() && p->hb_host;
    const int64_t pool = hb ? p->n_blocks : p->pool_blocks();
    if (first < 0 || first > pool) return RAD_E_STATE;
    const int64_t per = p->layer_bytes_per_block(), nb = std::max<int64_t>(0, std::min<int64_t>(count, pool - first));
    const char* base = hb ? (const char*)p->hb_host + (int64_t)slot * p->hb_host_stride + first * per
                          : (const char*)p->base + (int64_t)slot * p->layer_stride() + first * per;
    *bytes = nb * per;
    RadStream s = ranks_[0]->ctx.stream();
    if (rad_stream_sync(s) < 0) return RAD_E_DEVICE;
    /* RADIANCE_PP_KV_CHECK_DUMP=dir: each node also writes the bytes it hashed (debug of the debug) */
    const char* dd = std::getenv("RADIANCE_PP_KV_CHECK_DUMP");
    /* tp8 build lane (lever KVF, fn4 pp_kvf N >= 2): the same CRC over N threads (the dump keeps the serial form) */
    const int kvf = fn4::pp_kvf();
    if (kvf >= 2) kvf_seen_ = true;
    const uint64_t kvf_t0 = kvf_seen_ ? rad_mono_ns() : 0;
    auto kvf_note = [&](int form) {
        if (!kvf_seen_) return;
        const double ms = (double)(rad_mono_ns() - kvf_t0) / 1e6;
        kvf_ms_[form] += ms;
        kvf_max_ms_[form] = std::max(kvf_max_ms_[form], ms);
        ++kvf_n_[form];
        kvf_bytes_[form] += *bytes;
        if (++kvf_line_n_ % 64 == 0) {
            auto part = [&](int f) {
                return fmt("%lld CRCs, %.1f MiB, %.1f ms (%.1f ms a CRC, the longest %.1f; %.2f GiB/s)", (long long)kvf_n_[f],
                           (double)kvf_bytes_[f] / 1048576.0, kvf_ms_[f], kvf_n_[f] ? kvf_ms_[f] / (double)kvf_n_[f] : 0.0, kvf_max_ms_[f],
                           kvf_ms_[f] > 0 ? (double)kvf_bytes_[f] / 1073741824.0 / (kvf_ms_[f] / 1000.0) : 0.0);
            };
            RAD_INFO("two-node pipeline: KV-copy check CRC on this node's step thread so far (tp8 build lane, lever KVF, fn4 pp_kvf %d now): "
                     "serial %s | KVF %s; %lld of the KVF CRCs read a host mirror in place (KVRAM)", kvf, part(0).c_str(), part(1).c_str(),
                     (long long)kvf_hb_n_);
        }
    };
    if (kvf >= 2 && !(dd && *dd)) {
        uint32_t c = 0;
        if (const int rc = pp_kv_crc_kvf(kvf, hb, base, s, *bytes, &c); rc < 0) return rc;
        if (hb) ++kvf_hb_n_;
        *crc = c;
        pp_kv_dump_last_.clear();
        kvf_note(1);
        return RAD_OK;
    }
    std::vector<char> buf((size_t)std::min<int64_t>(std::max<int64_t>(*bytes, 1), 64ll << 20));
    uint32_t c = 0;
    FILE* df = nullptr;
    std::string dpath;
    pp_kv_dump_last_.clear();
    if (dd && *dd) {
        dpath = fmt("%s/kvcheck-%s-g%d-s%d-%lld.bin", dd, role(cfg_.pp_rank), (int)group, (int)slot, (long long)pp_kv_checks_);
        df = std::fopen(dpath.c_str(), "wb");
    }
    for (int64_t off = 0; off < *bytes; off += (int64_t)buf.size()) {
        const int64_t k = std::min<int64_t>((int64_t)buf.size(), *bytes - off);
        if (hb) {
            std::memcpy(buf.data(), base + off, (size_t)k);   /* the stream drained above: its writes are in */
        } else if (rad_memcpy_async(buf.data(), base + off, k, s) < 0 || rad_stream_sync(s) < 0) {
            if (df) std::fclose(df);
            return RAD_E_DEVICE;
        }
        c = net::crc32c(buf.data(), (size_t)k, c);
        if (df) std::fwrite(buf.data(), 1, (size_t)k, df);
    }
    if (df) std::fclose(df);
    *crc = c;
    if (df) {   /* tp8 loop P97: RADIANCE_PP_KV_CHECK_DUMP_KEEP=N -- this (group, slot)'s last N files stay, the held one too */
        pp_kv_dump_last_ = dpath;
        if (pp_kv_dump_keep_ < 0) {
            const char* k = std::getenv("RADIANCE_PP_KV_CHECK_DUMP_KEEP");
            pp_kv_dump_keep_ = k && *k && std::atoi(k) > 0 ? std::atoi(k) : 0;
            if (pp_kv_dump_keep_ > 0)
                RAD_INFO("two-node pipeline: RADIANCE_PP_KV_CHECK_DUMP_KEEP=%d (tp8 loop P97): each copied layer's last %d KV-check "
                         "dump files stay in %s%s", pp_kv_dump_keep_, pp_kv_dump_keep_, dd,
                         pp_follower() ? ", and this follower's latest differing check's" : "");
        }
        if (pp_kv_dump_keep_ > 0) {
            const auto key = std::make_pair(group, slot);
            std::vector<std::string>& ring = pp_kv_dump_ring_[key];
            ring.push_back(dpath);
            while ((int)ring.size() > pp_kv_dump_keep_) {
                const auto h = pp_kv_dump_held_.find(key);
                if (h == pp_kv_dump_held_.end() || h->second != ring.front()) {
                    (void)std::remove(ring.front().c_str());
                    /* tp8 loop P97 round 90: the leader's class map beside it (pp_kv_dump_ref; absent on the follower) */
                    const std::string& f = ring.front();
                    if (f.size() > 4) (void)std::remove((f.substr(0, f.size() - 4) + ".ref").c_str());
                }
                ring.erase(ring.begin());
            }
        }
    }
    kvf_note(0);   /* tp8 build lane KVF: the serial form's time (only once pp_kvf was set: an in-process A / B) */
    return RAD_OK;
}

/* tp8 build lane (lever KVF): the CRC of [base, base + bytes) over `threads` threads (rank 0's stream drained by the caller): a host
 * mirror in place; a card group's bytes in parts of the staging buffer's size, part k + 1's copy into the other buffer issued before
 * part k's CRC, then waited for. The value is crc32c's over the whole range (net::crc32c_par chains each part from the last). */
int Engine::pp_kv_crc_kvf(int threads, bool hb, const char* base, RadStream s, int64_t bytes, uint32_t* crc) {
    static const int mut = [] {   /* host tests' negative control (RADIANCE_PP_KVF_TEST_MUT=1): the last part left out */
        const char* v = std::getenv("RADIANCE_PP_KVF_TEST_MUT");
        return v && v[0] == '1' && !v[1] ? 1 : 0;
    }();
    /* host tests (the stand-in's copied layers are KiB, not MiB): RADIANCE_PP_KVF_TEST_PART=bytes the threads' part floor (4 MiB),
     * RADIANCE_PP_KVF_TEST_CHUNK=bytes the staging buffers' size (64 MiB), so a small bed runs several parts and staging turns */
    static const size_t part = [] {
        const char* v = std::getenv("RADIANCE_PP_KVF_TEST_PART");
        const long long x = v && *v ? std::atoll(v) : 0;
        return x >= 64 ? (size_t)x : (size_t)4 << 20;
    }();
    static const int64_t stage_bytes = [] {
        const char* v = std::getenv("RADIANCE_PP_KVF_TEST_CHUNK");
        const long long x = v && *v ? std::atoll(v) : 0;
        return x >= 64 ? (int64_t)x : 64ll << 20;
    }();
    if (hb) {
        *crc = net::crc32c_par(base, (size_t)bytes, threads, 0, mut, part);
        return RAD_OK;
    }
    if (!kvf_stage_.tried) {
        kvf_stage_.tried = true;
        const int64_t want = stage_bytes;
        void* a = rad_dev_alloc(want, RAD_MEM_HOST_PINNED);
        void* b = a ? rad_dev_alloc(want, RAD_MEM_HOST_PINNED) : nullptr;
        if (a && b) {
            kvf_stage_.buf[0] = a;
            kvf_stage_.buf[1] = b;
            kvf_stage_.bytes = want;
        } else {
            if (a) rad_dev_free(a, RAD_MEM_HOST_PINNED);
            RAD_WARN("two-node pipeline: lever KVF (fn4 pp_kvf): two pinned staging buffers were refused -- a card group's KV-copy "
                     "check copies through a pageable buffer, its CRC still over the threads");
        }
    }
    if (!kvf_stage_.bytes) {   /* the pageable form, the CRC threaded */
        std::vector<char> buf((size_t)std::min<int64_t>(std::max<int64_t>(bytes, 1), 64ll << 20));
        uint32_t c = 0;
        for (int64_t off = 0; off < bytes; off += (int64_t)buf.size()) {
            const int64_t k = std::min<int64_t>((int64_t)buf.size(), bytes - off);
            if (rad_memcpy_async(buf.data(), base + off, k, s) < 0 || rad_stream_sync(s) < 0) return RAD_E_DEVICE;
            c = net::crc32c_par(buf.data(), (size_t)k, threads, c, mut && off + k >= bytes ? 1 : 0, part);
        }
        *crc = c;
        return RAD_OK;
    }
    const int64_t chunk = kvf_stage_.bytes;
    uint32_t c = 0;
    int cur = 0;
    int64_t k0 = std::min<int64_t>(chunk, bytes);
    if (k0 > 0 && (rad_memcpy_async(kvf_stage_.buf[0], base, k0, s) < 0 || rad_stream_sync(s) < 0)) return RAD_E_DEVICE;
    for (int64_t off = 0; off < bytes;) {
        const int64_t k = std::min<int64_t>(chunk, bytes - off);
        const int64_t nxt = off + k;
        const int64_t kn = std::min<int64_t>(chunk, bytes - nxt);
        if (kn > 0 && rad_memcpy_async(kvf_stage_.buf[cur ^ 1], base + nxt, kn, s) < 0) return RAD_E_DEVICE;
        c = net::crc32c_par(kvf_stage_.buf[cur], (size_t)k, threads, c, mut && nxt >= bytes ? 1 : 0, part);
        if (kn > 0 && rad_stream_sync(s) < 0) return RAD_E_DEVICE;
        cur ^= 1;
        off = nxt;
    }
    *crc = c;
    return RAD_OK;
}

Engine::KvfStage::~KvfStage() {
    for (void*& b : buf)
        if (b) {
            rad_dev_free(b, RAD_MEM_HOST_PINNED);
            b = nullptr;
        }
}

/* tp8 loop P97 round 90 (debug): beside the leader's dump `bin` of blocks [first, first + count) of `group`, one byte a block -- its
 * class on this node at the check: 0 free, 1 held by a sequence only, 2 held by the prefix cache only (an on-device entry or a UNR3
 * overlay), 3 the cache's and a sequence's, 4 the cache names it at refcount 0 (an inconsistency) -- read under the scheduler's lock
 * (rank 0's block manager and cache are the scheduler's). The dump itself is unchanged. */
void Engine::pp_kv_dump_ref(int32_t group, int64_t first, int64_t count, const std::string& bin) {
    const KVGroupPlan* gp = ranks_[0]->kv.plan(group);
    if (gp) count = std::min<int64_t>(count, gp->pool_blocks() - first);
    if (bin.size() <= 4 || count <= 0) return;
    std::vector<uint8_t> cls((size_t)count, 0), cached((size_t)count, 0);
    {
        const auto lk = sched_.hold();
        ranks_[0]->prefix.for_each_device_block(group, [&](int32_t id) {
            if (id >= first && id < first + count) cached[(size_t)(id - first)] = 1;
        });
        for (int64_t i = 0; i < count; ++i) {
            const int32_t rc = ranks_[0]->kv.block_refcount(group, (int32_t)(first + i));
            const bool c = cached[(size_t)i] != 0;
            cls[(size_t)i] = c && rc <= 0 ? 4 : (uint8_t)((c ? 2 : 0) | (rc - (c ? 1 : 0) > 0 ? 1 : 0));
        }
    }
    const std::string path = bin.substr(0, bin.size() - 4) + ".ref";
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
        (void)std::fwrite(cls.data(), 1, cls.size(), f);
        std::fclose(f);
    }
}

/* tp8 loop P97 round 90 (RADIANCE_PP_TIER_JOURNAL=path, debug): one record = int64 tag, seq, trunk step (the leader's steps shipped;
 * the follower: the check's step, -1 on a tier frame), nw, then nw int32 words.
 * Tags: 1 a write-back frame / 2 a restore frame (w = the kTier frame's words: [restore, jobs, groups, per job host slot + one
 * block id a cached group]; the leader at send, the follower at its run); 3 a KV-copy check (w = per entry group, slot, layer,
 * first, count as int32; the leader at send, the follower at its compare); 0 the header (w = the cached groups of an entry, in
 * entry_groups order). Bounded by RADIANCE_PP_TIER_JOURNAL_MAX_MB (default 4096): past it the file stops, said once. */
void Engine::pp_tier_journal(int64_t tag, int64_t seq, int64_t step, const int32_t* w, int64_t nw) {
    if (pp_tj_state_ < 0) {
        pp_tj_state_ = 0;
        const char* p = std::getenv("RADIANCE_PP_TIER_JOURNAL");
        if (p && *p && pp_link_) {
            pp_tj_ = std::fopen(p, "ab");
            if (pp_tj_) {
                const char* m = std::getenv("RADIANCE_PP_TIER_JOURNAL_MAX_MB");
                pp_tj_cap_ = (int64_t)(m && *m && std::atoll(m) > 0 ? std::atoll(m) : 4096) << 20;
                pp_tj_state_ = 1;
                RAD_INFO("two-node pipeline: RADIANCE_PP_TIER_JOURNAL=%s (tp8 loop P97, debug): this %s appends every host KV tier frame "
                         "it %s and every KV-copy check it %s, up to %lld MiB", p, role(cfg_.pp_rank), pp_leader() ? "sends" : "runs",
                         pp_leader() ? "sends" : "compares", (long long)(pp_tj_cap_ >> 20));
                const std::vector<int32_t>& eg = ranks_[0]->prefix.entry_groups();
                pp_tier_journal(0, 0, -1, eg.data(), (int64_t)eg.size());
            } else {
                RAD_WARN("two-node pipeline: RADIANCE_PP_TIER_JOURNAL=%s cannot be opened: no journal", p);
            }
        }
    }
    if (pp_tj_state_ != 1 || !pp_tj_) return;
    const int64_t hdr[4] = { tag, seq, step, nw };
    const int64_t add = (int64_t)sizeof hdr + nw * (int64_t)sizeof(int32_t);
    if (pp_tj_bytes_ + add > pp_tj_cap_) {
        pp_tj_state_ = 2;
        std::fflush(pp_tj_);
        RAD_WARN("two-node pipeline: RADIANCE_PP_TIER_JOURNAL is full (%lld MiB, RADIANCE_PP_TIER_JOURNAL_MAX_MB): no more records",
                 (long long)(pp_tj_cap_ >> 20));
        return;
    }
    (void)std::fwrite(hdr, sizeof hdr, 1, pp_tj_);
    if (nw > 0) (void)std::fwrite(w, sizeof(int32_t), (size_t)nw, pp_tj_);
    std::fflush(pp_tj_);
    pp_tj_bytes_ += add;
}

/* ================================================================== tp8 loop P97 round 91: RADIANCE_DEBUG_PP_INFLIGHT (debug, leader) */
/* Reads the env once (the lane loop's start); on: every paged group the prefix cache's entries hold, a counter a block. */
void Engine::dbg_inf_init() {
    if (dbg_inf_mode_ >= 0) return;
    dbg_inf_mode_ = 0;
    const char* v = std::getenv("RADIANCE_DEBUG_PP_INFLIGHT");
    /* tp8 loop P97 round 92 (RADIANCE_KV_TIER_WB_DEFER=1, the leader; a switch, unset = today): a write-back batch's entry whose
     * blocks a lane step in flight writes is not gathered now -- reported back unmoved, so the tier plans it again at a later tick
     * (F88 shape A). It needs the in-flight write sets, so it turns the tracking on (=1 of the debug when that is unset); =2 is its
     * host control: every entry's first write-back is deferred once whatever is in flight. */
    if (const char* d = std::getenv("RADIANCE_KV_TIER_WB_DEFER"); d && *d && std::strcmp(d, "0") != 0) {
        if (std::strcmp(d, "1") != 0 && std::strcmp(d, "2") != 0) {
            RAD_WARN("two-node pipeline: RADIANCE_KV_TIER_WB_DEFER=%s: only 1, or 2 (the host control) -- off (tp8 loop P97)", d);
        } else if (!pp_link_ || !pp_leader() || !pp_kv_tier_) {
            RAD_WARN("two-node pipeline: RADIANCE_KV_TIER_WB_DEFER=%s is the leader's, with the pair's host KV tier (lever HKT) -- off "
                     "here (tp8 loop P97)", d);
        } else {
            dbg_inf_defer_ = d[0] - '0';
            if (!v || !*v || !std::strcmp(v, "0")) v = "1";
        }
    }
    if (!v || !*v || !std::strcmp(v, "0")) return;
    if (std::strcmp(v, "1") != 0 && std::strcmp(v, "2") != 0) {
        RAD_WARN("two-node pipeline: RADIANCE_DEBUG_PP_INFLIGHT=%s: only 1, or 2 (the control) -- off (tp8 loop P97)", v);
        return;
    }
    if (!pp_link_ || !pp_leader()) {
        RAD_WARN("two-node pipeline: RADIANCE_DEBUG_PP_INFLIGHT=%s is the leader's (its scheduler frees the blocks) -- off here", v);
        return;
    }
    KVManager& kv = ranks_[0]->kv;
    dbg_inf_gi_.assign(kv.plans().size(), -1);
    std::string names;
    for (int32_t g : ranks_[0]->prefix.entry_groups()) {
        if (g < 0 || (size_t)g >= dbg_inf_gi_.size() || dbg_inf_gi_[(size_t)g] >= 0) continue;
        const KVGroupPlan* p = kv.plan(g);
        if (!p || !p->paged() || p->block_size <= 0 || p->n_blocks <= 0) continue;
        dbg_inf_gi_[(size_t)g] = (int32_t)dbg_inf_g_.size();
        dbg_inf_g_.push_back(g);
        dbg_inf_cnt_.emplace_back((size_t)p->n_blocks, (uint16_t)0);
        names += (names.empty() ? "" : ", ") + p->name + (p->zero ? " (zero here)" : "");
    }
    if (dbg_inf_g_.empty()) {
        RAD_WARN("two-node pipeline: RADIANCE_DEBUG_PP_INFLIGHT=%s: no prefix-cache group to track -- off (tp8 loop P97)", v);
        return;
    }
    dbg_inf_mode_ = v[0] - '0';
    if (dbg_inf_mode_ == 2 && dbg_inf_defer_ > 0) {   /* the debug's control keeps every count: nothing would ever be gathered */
        RAD_WARN("two-node pipeline: RADIANCE_KV_TIER_WB_DEFER=%d beside RADIANCE_DEBUG_PP_INFLIGHT=2 (the control): the deferral is "
                 "off (tp8 loop P97)", dbg_inf_defer_);
        dbg_inf_defer_ = 0;
    }
    if (dbg_inf_defer_ > 0)
        RAD_INFO("two-node pipeline: RADIANCE_KV_TIER_WB_DEFER=%d (tp8 loop P97 round 92)%s: a write-back batch's entry whose blocks a "
                 "lane step in flight writes is deferred to a later tick (reported back unmoved) instead of gathered now", dbg_inf_defer_,
                 dbg_inf_defer_ == 2 ? " -- THE HOST CONTROL: every entry's first write-back is deferred once" : "");
    kv.set_free_hook(&Engine::dbg_inf_free_cb, this);
    RAD_INFO("two-node pipeline: RADIANCE_DEBUG_PP_INFLIGHT=%d (tp8 loop P97, debug)%s: the blocks of %s that each lane step in "
             "flight writes are held from its head to its collect; the stop line counts blocks freed, and blocks a host-tier restore "
             "chain wrote, while a step in flight writes them", dbg_inf_mode_,
             dbg_inf_mode_ == 2 ? " -- THE CONTROL: a step's blocks are never let go, so every reuse counts" : "", names.c_str());
}

/* The step's write set: each entry's rows [ctx_len, ctx_len + n_tokens) in every tracked group, from rank 0's tables (as planned). */
void Engine::dbg_inf_record(int lane, const RadBatch* b) {
    if (dbg_inf_mode_ <= 0 || !b) return;
    std::vector<std::pair<int32_t, int32_t>> w;
    std::string who = fmt("lane %d step %d (", lane, b->step);
    {
        const auto lk = sched_.hold();
        const KVManager& kv = ranks_[0]->kv;
        int n = 0;
        for (const StepEntry& e : sched_of(lane).plan().e) {
            if (e.n_tokens <= 0 || !kv.has_sequence(e.seq)) continue;
            if (n++ < 6) who += fmt("%srequest %llu rows [%d, %d)%s", n > 1 ? ", " : "", (unsigned long long)e.seq, e.ctx_len,
                                    e.ctx_len + e.n_tokens, e.is_prefill ? " prompt" : "");
            for (size_t gi = 0; gi < dbg_inf_g_.size(); ++gi) {
                const int32_t g = dbg_inf_g_[gi];
                const KVGroupPlan* p = kv.plan(g);
                const std::vector<int32_t>& t = kv.block_table(e.seq, g);
                const int64_t first = kv.first_block_pos(e.seq, g) / p->block_size;
                const int64_t lo = (int64_t)e.ctx_len / p->block_size - first;
                const int64_t hi = ((int64_t)e.ctx_len + e.n_tokens - 1) / p->block_size - first;
                for (int64_t i = std::max<int64_t>(0, lo); i <= hi && i < (int64_t)t.size(); ++i)
                    if (t[(size_t)i] >= 0 && (size_t)t[(size_t)i] < dbg_inf_cnt_[gi].size()) w.emplace_back((int32_t)gi, t[(size_t)i]);
            }
        }
        if (n > 6) who += fmt(", %d more", n - 6);
        who += ")";
    }
    std::lock_guard<std::mutex> lk(dbg_inf_mu_);
    for (const auto& x : w) {
        uint16_t& c = dbg_inf_cnt_[(size_t)x.first][(size_t)x.second];
        if (c < 65535) ++c;
        /* tp8 loop P97 round 92 (W2): a block whose write-back gather is issued and not landed */
        if (!dbg_inf_wbp_.empty() && dbg_inf_wbp_[(size_t)x.first][(size_t)x.second] > 0) {
            ++dbg_inf_wb2_;
            if (dbg_inf_logged_ < 16) {
                ++dbg_inf_logged_;
                const KVGroupPlan* p = ranks_[0]->kv.plan(dbg_inf_g_[(size_t)x.first]);
                RAD_ERR("two-node pipeline: RADIANCE_DEBUG_PP_INFLIGHT (tp8 loop P97): %s writes block %d of %s while its host-tier "
                        "write-back gather is not landed", who.c_str(), (int)x.second, p ? p->name.c_str() : "?");
            }
        }
    }
    ++dbg_inf_steps_;
    dbg_inf_max_ = std::max<int64_t>(dbg_inf_max_, (int64_t)w.size());
    auto& v = dbg_inf_step_[b->step];
    v.insert(v.end(), w.begin(), w.end());
    dbg_inf_who_[b->step] = who;
}

/* At the step's collect, before its commit frees anything (=2, the control: the counts stay). */
void Engine::dbg_inf_release(const RadBatch* b) {
    if (dbg_inf_mode_ <= 0 || !b) return;
    std::lock_guard<std::mutex> lk(dbg_inf_mu_);
    auto it = dbg_inf_step_.find(b->step);
    if (it == dbg_inf_step_.end()) return;
    if (dbg_inf_mode_ == 1)
        for (const auto& x : it->second) {
            uint16_t& c = dbg_inf_cnt_[(size_t)x.first][(size_t)x.second];
            if (c > 0) --c;
        }
    dbg_inf_step_.erase(it);
    dbg_inf_who_.erase(b->step);
}

std::string Engine::dbg_inf_owner(int32_t gi, int32_t block) {
    for (const auto& [step, v] : dbg_inf_step_)
        for (const auto& x : v)
            if (x.first == gi && x.second == block) {
                const auto w = dbg_inf_who_.find(step);
                return w == dbg_inf_who_.end() ? fmt("step %lld", (long long)step) : w->second;
            }
    return dbg_inf_mode_ == 2 ? std::string("a step collected before (the control keeps its count)") : std::string("a step in flight");
}

void Engine::dbg_inf_free_cb(void* ctx, int32_t group, int32_t block, const char* site) {
    Engine* e = static_cast<Engine*>(ctx);
    std::lock_guard<std::mutex> lk(e->dbg_inf_mu_);
    if (group < 0 || (size_t)group >= e->dbg_inf_gi_.size()) return;
    const int32_t gi = e->dbg_inf_gi_[(size_t)group];
    if (gi < 0 || block < 0 || (size_t)block >= e->dbg_inf_cnt_[(size_t)gi].size() || e->dbg_inf_cnt_[(size_t)gi][(size_t)block] == 0)
        return;
    ++e->dbg_inf_freed_;
    ++e->dbg_inf_sites_[site ? site : "?"];
    if (e->dbg_inf_logged_ < 16) {
        ++e->dbg_inf_logged_;
        const KVGroupPlan* p = e->ranks_[0]->kv.plan(group);
        RAD_ERR("two-node pipeline: RADIANCE_DEBUG_PP_INFLIGHT (tp8 loop P97): block %d of %s went free (KVManager::%s) while %s "
                "writes it", (int)block, p ? p->name.c_str() : "?", site ? site : "?", e->dbg_inf_owner(gi, block).c_str());
    }
}

/* tp8 loop P97 round 91b: a write-back batch about to be gathered (rank 0's jobs, one block id a cached group): the blocks a step in
 * flight writes -- its host copy would take them before that step's later stores (the leader's tail) land */
void Engine::dbg_inf_writeback_check(std::vector<TierJob>& jobs, std::vector<TierJob>* deferred) {
    if (dbg_inf_mode_ <= 0) return;
    const std::vector<int32_t>& cg = ranks_[0]->prefix.entry_groups();
    std::lock_guard<std::mutex> lk(dbg_inf_mu_);
    std::vector<char> out(jobs.size(), 0);   /* tp8 loop P97 round 92 (RADIANCE_KV_TIER_WB_DEFER): this entry waits for a later tick */
    for (size_t ji = 0; ji < jobs.size(); ++ji) {
        const TierJob& j = jobs[ji];
        if (j.blocks.size() != cg.size()) continue;
        if (dbg_inf_defer_ == 2 && deferred && dbg_inf_ctl_.insert(j.key.lo ^ (j.key.hi * 0x9e3779b97f4a7c15ull)).second) {
            out[ji] = 1;   /* the host control: the first write-back of every entry is deferred once */
            continue;
        }
        for (size_t k = 0; k < cg.size(); ++k) {
            const int32_t g = cg[k], b = j.blocks[k];
            if (g < 0 || (size_t)g >= dbg_inf_gi_.size() || b < 0) continue;
            const int32_t gi = dbg_inf_gi_[(size_t)g];
            if (gi < 0 || (size_t)b >= dbg_inf_cnt_[(size_t)gi].size() || dbg_inf_cnt_[(size_t)gi][(size_t)b] == 0) continue;
            if (dbg_inf_defer_ > 0 && deferred) {   /* not gathered now: no E line, the stop line counts the deferrals */
                out[ji] = 1;
                break;
            }
            ++dbg_inf_wb_;
            if (dbg_inf_logged_ < 16) {
                ++dbg_inf_logged_;
                const KVGroupPlan* p = ranks_[0]->kv.plan(g);
                RAD_ERR("two-node pipeline: RADIANCE_DEBUG_PP_INFLIGHT (tp8 loop P97): a host-tier write-back gathers block %d of %s "
                        "(host slot %d) while %s writes it", (int)b, p ? p->name.c_str() : "?", (int)j.host_slot,
                        dbg_inf_owner(gi, b).c_str());
            }
        }
    }
    if (!deferred) return;
    size_t keep = 0;
    for (size_t ji = 0; ji < jobs.size(); ++ji) {
        if (out[ji]) {
            ++dbg_inf_deferred_;
            deferred->push_back(std::move(jobs[ji]));
        } else {
            if (keep != ji) jobs[keep] = std::move(jobs[ji]);
            ++keep;
        }
    }
    jobs.resize(keep);
}

/* tp8 loop P97 round 92: a write-back batch issued (the copy_st of each rank: < 0 refused at issue) -- RADIANCE_KV_TIER_WB_FENCE=1 makes
 * every rank's compute stream wait for its gather (the follower's frames do so already: pp_tier_apply); with the in-flight check on,
 * its blocks are marked pending until dbg_inf_wb_landed. */
void Engine::wb_fence_issued(const std::vector<TierJob>& jobs, const std::vector<int>& st) {
    if (wb_fence_ < 0) {
        const char* v = std::getenv("RADIANCE_KV_TIER_WB_FENCE");
        wb_fence_ = v && !std::strcmp(v, "1") ? 1 : 0;
        if (v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "1") != 0)
            RAD_WARN("RADIANCE_KV_TIER_WB_FENCE=%s: only 1 or 0 -- off (tp8 loop P97)", v);
        if (wb_fence_)
            RAD_INFO("host KV tier: RADIANCE_KV_TIER_WB_FENCE=1 (tp8 loop P97 round 92): every rank's compute stream waits for its "
                     "write-back gather (later passes cannot write a block before it is read), as the pair's follower does");
    }
    if (jobs.empty()) return;
    if (wb_fence_ == 1 && std::none_of(st.begin(), st.end(), [](int v) { return v < 0; })) {
        for (size_t i = 0; i < ranks_.size(); ++i) {
            if (ranks_.size() > 1) (void)rad_dev_set(ranks_[i]->device);
            (void)ranks_[i]->tierx.fence_copy(ranks_[i]->ctx.stream());
        }
        ++wb_fenced_;
    }
    if (dbg_inf_mode_ <= 0) return;
    const std::vector<int32_t>& cg = ranks_[0]->prefix.entry_groups();
    std::lock_guard<std::mutex> lk(dbg_inf_mu_);
    if (dbg_inf_wbp_.empty())
        for (const auto& c : dbg_inf_cnt_) dbg_inf_wbp_.emplace_back(c.size(), (uint16_t)0);
    for (const TierJob& j : jobs) {
        if (j.blocks.size() != cg.size()) continue;
        for (size_t k = 0; k < cg.size(); ++k) {
            const int32_t g = cg[k], b = j.blocks[k];
            if (g < 0 || (size_t)g >= dbg_inf_gi_.size() || b < 0) continue;
            const int32_t gi = dbg_inf_gi_[(size_t)g];
            if (gi < 0 || (size_t)b >= dbg_inf_wbp_[(size_t)gi].size()) continue;
            uint16_t& c = dbg_inf_wbp_[(size_t)gi][(size_t)b];
            if (c < 65535) ++c;
        }
    }
}

void Engine::dbg_inf_wb_landed(const std::vector<TierJob>& jobs) {
    /* =2 (the control) keeps the marks too: a later step writing a block once written back counts, so W2 is seen to fire */
    if (dbg_inf_mode_ <= 0 || dbg_inf_mode_ == 2 || jobs.empty()) return;
    const std::vector<int32_t>& cg = ranks_[0]->prefix.entry_groups();
    std::lock_guard<std::mutex> lk(dbg_inf_mu_);
    if (dbg_inf_wbp_.empty()) return;
    for (const TierJob& j : jobs) {
        if (j.blocks.size() != cg.size()) continue;
        for (size_t k = 0; k < cg.size(); ++k) {
            const int32_t g = cg[k], b = j.blocks[k];
            if (g < 0 || (size_t)g >= dbg_inf_gi_.size() || b < 0) continue;
            const int32_t gi = dbg_inf_gi_[(size_t)g];
            if (gi < 0 || (size_t)b >= dbg_inf_wbp_[(size_t)gi].size()) continue;
            uint16_t& c = dbg_inf_wbp_[(size_t)gi][(size_t)b];
            if (c > 0) --c;
        }
    }
}

/* tp8 loop P97 round 92 (RADIANCE_KV_TIER_WB_DEFER): write-backs not gathered this tick go back to the tier unmoved (a failed copy:
 * its slot freed, the entry queued for a copy again); nothing was issued for them on any rank or sent to the follower. */
void Engine::dbg_inf_defer_report(std::vector<TierJob>& deferred, bool locked) {
    if (deferred.empty()) return;
    ++dbg_inf_defer_ticks_;
    const std::vector<char> no(deferred.size(), 0);
    if (locked) {   /* round 92 (p97g's first run hung here: flush_copies is called under the scheduler's lock) */
        ranks_[0]->tierx.report_pass(deferred, no, rad_mono_ns());
        return;
    }
    const auto lk = sched_.hold();
    ranks_[0]->tierx.report_pass(deferred, no, rad_mono_ns());
}

/* A restore chain rank 0 reserved (its jobs' block ids, one a cached group): the blocks a step in flight writes. */
void Engine::dbg_inf_restore_check(const std::vector<TierJob>& jobs, const std::vector<char>& ok) {
    if (dbg_inf_mode_ <= 0) return;
    const std::vector<int32_t>& cg = ranks_[0]->prefix.entry_groups();
    std::lock_guard<std::mutex> lk(dbg_inf_mu_);
    for (size_t i = 0; i < jobs.size(); ++i) {
        if (i >= ok.size() || !ok[i] || jobs[i].blocks.size() != cg.size()) continue;
        for (size_t k = 0; k < cg.size(); ++k) {
            const int32_t g = cg[k], b = jobs[i].blocks[k];
            if (g < 0 || (size_t)g >= dbg_inf_gi_.size() || b < 0) continue;
            const int32_t gi = dbg_inf_gi_[(size_t)g];
            if (gi < 0 || (size_t)b >= dbg_inf_cnt_[(size_t)gi].size() || dbg_inf_cnt_[(size_t)gi][(size_t)b] == 0) continue;
            ++dbg_inf_restored_;
            if (dbg_inf_logged_ < 16) {
                ++dbg_inf_logged_;
                const KVGroupPlan* p = ranks_[0]->kv.plan(g);
                RAD_ERR("two-node pipeline: RADIANCE_DEBUG_PP_INFLIGHT (tp8 loop P97): a host-tier restore chain wrote block %d of %s "
                        "(host slot %d) while %s writes it", (int)b, p ? p->name.c_str() : "?", (int)jobs[i].host_slot,
                        dbg_inf_owner(gi, b).c_str());
            }
        }
    }
}

/* The leader: [n, then per copied layer: group, layer, blocks, crc, bytes] after trunk step pp_steps_shipped_ (form 0:
 * blocks [0, held top)); under tp8 loop D85 (RADIANCE_PP_KV_CHECK_ROLL=K) [n, then per copied layer: group, layer, first,
 * count, held top, crc, bytes] (form 1, the frame's aux): the layer's cursor's next ceil(top / K) blocks, wrapping at top
 * (tp8 loop D85b, RADIANCE_PP_KV_CHECK_ROLL_PACE=1: + the blocks the layer's held top grew by since its last check). */
void Engine::pp_kv_check_send() {
    std::vector<std::array<int32_t, 3>> regs;
    {
        PpGlobal& g = pp_g();
        std::lock_guard<std::mutex> lk(g.kv_mu);
        regs = g.kv_copies;
    }
    const int K = pp_kv_check_roll_;
    if (K > 1 && pp_kv_roll_cur_.size() < regs.size()) pp_kv_roll_cur_.resize(regs.size(), 0);
    if (K > 1 && pp_kv_roll_pace_ && pp_kv_roll_top_.size() < regs.size()) pp_kv_roll_top_.resize(regs.size(), -1);
    std::vector<int64_t> body(1, 0);
    std::vector<int32_t> tj;   /* tp8 loop P97 round 90: the journal's record of this check (group, slot, layer, first, count a layer) */
    for (size_t i = 0; i < regs.size(); ++i) {
        const auto& c = regs[i];
        const int64_t top = ranks_[0]->kv.held_top_blocks(c[0]);
        int64_t first = 0, count = top;
        if (K > 1) {
            first = pp_kv_roll_cur_[i] < top ? pp_kv_roll_cur_[i] : 0;
            int64_t want = (top + K - 1) / K;
            /* tp8 loop D85b: + the growth since this layer's last check (none at its first check or after the top fell): the gap
             * top - cursor then shrinks by >= ceil(top / K) a check, so a sweep ends within K checks */
            if (pp_kv_roll_pace_) {
                const int64_t prev = pp_kv_roll_top_[i];
                if (prev >= 0 && top > prev) want += top - prev;
                pp_kv_roll_top_[i] = top;
            }
            count = std::min<int64_t>(want, top - first);
            pp_kv_roll_cur_[i] = first + count >= top ? 0 : first + count;
        }
        uint32_t crc = 0;
        int64_t bytes = 0;
        if (pp_kv_crc(c[0], c[1], first, count, &crc, &bytes) < 0) continue;
        if (!pp_kv_dump_last_.empty()) pp_kv_dump_ref(c[0], first, count, pp_kv_dump_last_);   /* tp8 loop P97 round 90 (debug) */
        tj.insert(tj.end(), { c[0], c[1], c[2], (int32_t)first, (int32_t)count });
        if (K > 1) body.insert(body.end(), { (int64_t)c[0], (int64_t)c[2], first, count, top, (int64_t)crc, bytes });
        else body.insert(body.end(), { (int64_t)c[0], (int64_t)c[2], top, (int64_t)crc, bytes });
        ++body[0];
    }
    if (pp_link_->send(net::kKvCheck, (uint64_t)pp_steps_shipped_, K > 1 ? 1 : 0, body.data(), (int64_t)(body.size() * 8)) < 0)
        RAD_WARN("two-node pipeline: the KV-copy check after step %lld did not go out", (long long)pp_steps_shipped_);
    pp_tier_journal(3, pp_kv_checks_, pp_steps_shipped_, tj.data(), (int64_t)tj.size());   /* seq = the leader's dump index */
    ++pp_kv_checks_;
}

/* The follower: its own CRC of each layer the leader named, over the same blocks, after its own last step (form 0: blocks
 * [0, blocks); form 1, tp8 loop D85: the range the entry names). */
int Engine::pp_kv_check_recv(const std::vector<uint8_t>& body, uint64_t step, uint64_t form) {
    if (body.size() < 8 || body.size() % 8) return RAD_OK;
    std::vector<int64_t> v(body.size() / 8);
    std::memcpy(v.data(), body.data(), body.size());
    std::vector<std::array<int32_t, 3>> regs;
    {
        PpGlobal& g = pp_g();
        std::lock_guard<std::mutex> lk(g.kv_mu);
        regs = g.kv_copies;
    }
    const int64_t n = v[0];
    const size_t w = form == 1 ? 7 : 5;   /* the entry's words */
    {   /* tp8 loop P97 round 90 (debug): seq = this follower's first dump index of the check */
        std::vector<int32_t> tj;
        for (int64_t k = 0; k < n && 1 + w * (size_t)k + (w - 1) < v.size(); ++k) {
            const int64_t* e = &v[1 + w * (size_t)k];
            int32_t sl = -1;
            {
                PpGlobal& g = pp_g();
                std::lock_guard<std::mutex> lk(g.kv_mu);
                for (const auto& c : g.kv_copies)
                    if (c[0] == (int32_t)e[0] && c[2] == (int32_t)e[1]) sl = c[1];
            }
            tj.insert(tj.end(), { (int32_t)e[0], sl, (int32_t)e[1], (int32_t)(form == 1 ? e[2] : 0), (int32_t)(form == 1 ? e[3] : e[2]) });
        }
        pp_tier_journal(3, pp_kv_checks_, (int64_t)step, tj.data(), (int64_t)tj.size());
    }
    for (int64_t k = 0; k < n && 1 + w * (size_t)k + (w - 1) < v.size(); ++k) {
        const int64_t* e = &v[1 + w * (size_t)k];
        const int32_t grp = (int32_t)e[0], layer = (int32_t)e[1];
        /* form 0: [group, layer, blocks, crc, bytes]; form 1: [group, layer, first, count, top, crc, bytes] */
        const int64_t first = form == 1 ? e[2] : 0, count = form == 1 ? e[3] : e[2], top = form == 1 ? e[4] : e[2];
        const int64_t lcrc = form == 1 ? e[5] : e[3], lbytes = form == 1 ? e[6] : e[4];
        int32_t slot = -1;
        for (const auto& c : regs)
            if (c[0] == grp && c[2] == layer) slot = c[1];
        uint32_t crc = 0;
        int64_t bytes = 0;
        const KVGroupPlan* p = ranks_[0]->kv.plan(grp);
        if (slot < 0 || pp_kv_crc(grp, slot, first, count, &crc, &bytes) < 0) {
            ++pp_kv_bad_;
            RAD_ERR("follower: KV-copy check after trunk step %llu: %s layer %d is not held here",
                    (unsigned long long)step, p ? p->name.c_str() : "?", (int)layer);
            continue;
        }
        ++pp_kv_checks_;
        const std::string what = form == 1 ? fmt("blocks [%lld, %lld) of %lld (RADIANCE_PP_KV_CHECK_ROLL)", (long long)first,
                                                  (long long)(first + count), (long long)top)
                                            : fmt("%lld blocks", (long long)count);
        if ((uint32_t)lcrc == crc && lbytes == bytes) {
            RAD_INFO("follower: KV-copy check after trunk step %llu: %s layer %d, %s (%s): CRC-32C %08x on "
                     "both nodes (%lld checks, %lld differ)", (unsigned long long)step, p->name.c_str(), (int)layer,
                     what.c_str(), humanb(bytes).c_str(), crc, (long long)pp_kv_checks_, (long long)pp_kv_bad_);
        } else {
            ++pp_kv_bad_;
            if (pp_kv_dump_keep_ > 0 && !pp_kv_dump_last_.empty()) {   /* tp8 loop P97: keep this check's file, drop the one held before */
                const auto key = std::make_pair(grp, slot);
                const auto h = pp_kv_dump_held_.find(key);
                if (h != pp_kv_dump_held_.end() && h->second != pp_kv_dump_last_) {
                    const std::vector<std::string>& ring = pp_kv_dump_ring_[key];
                    if (std::find(ring.begin(), ring.end(), h->second) == ring.end()) (void)std::remove(h->second.c_str());
                }
                pp_kv_dump_held_[key] = pp_kv_dump_last_;
            }
            RAD_ERR("follower: KV-copy check after trunk step %llu: %s layer %d, %s: the leader's CRC-32C %08x "
                    "(%lld bytes), this node's %08x (%lld bytes) -- the copy is NOT the owner's bytes (%lld checks, %lld "
                    "differ)", (unsigned long long)step, p->name.c_str(), (int)layer, what.c_str(), (unsigned)lcrc,
                    (long long)lbytes, crc, (long long)bytes, (long long)pp_kv_checks_, (long long)pp_kv_bad_);
        }
    }
    return RAD_OK;
}

/* ================================================================== the follower */
/* Its applied switch values, to the leader (GET /admin/fn4's "peer"). */
void Engine::pp_send_fn4_state() {
    if (!pp_link_ || !pp_link_->alive()) return;
    int32_t v[fn4::kSwitches];
    for (int i = 0; i < fn4::kSwitches; ++i) v[i] = fn4::value(i);
    (void)pp_link_->send(net::kFn4State, 0, 0, v, (int64_t)sizeof v);
}

/* tp8 dev D8 (RADIANCE_PP_NODE_IDLE=1, either node): rank 0's card time in parts, between them and in its receives' waits
 * (core/pp_nodeidle.h); 1 when on (`*own` holds it, pp_ni_ points at it), 0 when off. */
int Engine::pp_node_idle_open(std::unique_ptr<PpNodeIdle>* own) {
    pp_ni_ = nullptr;
    const char* v = std::getenv("RADIANCE_PP_NODE_IDLE");
    if (!v || (std::strcmp(v, "1") && std::strcmp(v, "2")) || ranks_.empty()) return 0;
    *own = std::make_unique<PpNodeIdle>();
    PpNodeIdle& ni = **own;
    ni.split = !std::strcmp(v, "2");   /* tp8 loop D45: + the line by stretch (BG step in flight or not) */
    if (const char* ps = std::getenv("RADIANCE_PP_NODE_IDLE_S"); ps && *ps) {   /* tp8 loop D45: the lines' period */
        const int n = std::atoi(ps);
        if (n >= 1 && n <= 600) ni.period_s = n;
        else RAD_WARN("RADIANCE_PP_NODE_IDLE_S=%s is not taken (1..600 s): the node-idle lines stay a minute apart", ps);
    }
    const bool lead = !pp_follower();
    ni.node = lead ? "leader" : "follower";
    ni.crossing = lead ? "X2" : "X1";
    ni.s = ranks_[0]->ctx.stream();
    for (int l = 0; l < n_lanes_; ++l)
        if (RadPpRing* r = pp_recv_[l * RAD_PP_N_RINGS + (lead ? RAD_PP_X2 : RAD_PP_X1)]) ni.rings.push_back(r);
    /* tp8 loop DECODE round 20: the node's cards for the VRAM line (rad_dev_props also opens the driver's counter) */
    for (const auto& r : ranks_) {
        RadDeviceProps pr{};
        ni.devs.push_back(r->device);
        ni.totals.push_back(rad_dev_props(r->device, &pr) >= 0 && pr.vram_bytes > 0 ? pr.vram_bytes : -1);
    }
    /* tp8 loop D68: + the parts' card time by kind and sequences (core/pp_nodeidle.h); unset: not kept, no line */
    if (const char* pv = std::getenv("RADIANCE_PP_NODE_IDLE_PARTS"); pv && *pv) {
        if (!std::strcmp(pv, "1")) ni.parts_on = true;
        else if (std::strcmp(pv, "0"))
            RAD_WARN("RADIANCE_PP_NODE_IDLE_PARTS=%s is not 1 or 0: the parts by kind are not kept", pv);
    }
    ni.arm();
    {   /* tp8 loop D99: beside each node-idle line, rank 0's passes over the same window by how they ran (Ctx::pass_counts): played
         * from a tape, recorded (a decode key's first sight or a pass the tape LRU pushed out: issued live and recorded again),
         * audited, issued live at a non-decode key's first sight, unkeyed / refused; and the tape cap (RADIANCE_TAPE_CAP x lanes) */
        const Ctx* c = &ranks_[0]->ctx;
        auto last = std::make_shared<Ctx::PassCounts>(c->pass_counts());
        auto first = std::make_shared<Ctx::PassCounts>(*last);
        const char* node = ni.node;
        ni.tapes = [c, last, first, node](const char* what, bool run) {
            const Ctx::PassCounts n = c->pass_counts(), &b = run ? *first : *last;
            const int64_t pl = n.played - b.played, rc = n.recorded - b.recorded, au = n.audited - b.audited;
            const int64_t fi = n.issued_first - b.issued_first, un = n.issued_unkeyed - b.issued_unkeyed, rf = n.issued_refused - b.issued_refused;
            const int64_t keyed = pl + rc + au;
            RAD_INFO("two-node pipeline, %s node tapes (tp8 loop D99): rank 0's passes over %s: %lld played, %lld recorded (a decode "
                     "key's first sight or a pass the tape LRU pushed out: issued live and recorded again; %.2f %% of the keyed), %lld "
                     "audited, %lld issued live at a non-decode key's first sight, %lld unkeyed, %lld refused; tape cap %zu (RADIANCE_TAPE_CAP "
                     "%s x the lanes); fn4 tape_cap %d (tp8 loop D101: N a lane once set, 0 = the start's)", node, what, (long long)pl,
                     (long long)rc, keyed > 0 ? rc * 100.0 / (double)keyed : 0.0,
                     (long long)au, (long long)fi, (long long)un, (long long)rf, c->tape_cap(),
                     std::getenv("RADIANCE_TAPE_CAP") ? std::getenv("RADIANCE_TAPE_CAP") : "unset = 24", fn4::tape_cap());
            if (!run) *last = n;
        };
    }
    /* tp8 loop D142 (DECODE round 117; FINDINGS DECODE NOTE 10:13 26.11.: the release's MXFP4 pair at c16 is follower-bound and both
     * nodes' heat engines promote 41-70 units a second, 86-93 % of them readmits, but only the leader's 'live' line shows it): beside
     * each node-idle line, this node's ranks' routed-expert traffic over the same window -- routed dispatches and the share served from
     * VRAM, the heat engines' promotions / readmits / demotions, the movers' h2d / d2h / staged bytes and the kernels' in-place pool reads
     * (HeatStats::stream_bytes). Log only (relaxed counters, read on this thread); unset = no line. */
    if (const char* ev = std::getenv("RADIANCE_PP_NODE_IDLE_EXPERTS"); ev && !std::strcmp(ev, "1")) {
        struct ExpSnap { uint64_t routed = 0, res = 0, promo = 0, demo = 0, readmit = 0, stream = 0, h2d = 0, d2h = 0, staged = 0; };
        auto snap = [this]() {
            ExpSnap s;
            for (const auto& r : ranks_) {
                const HeatStats hs = r->heat.stats();
                const MoverStats ms = r->mover.stats();
                s.routed += hs.routed; s.res += hs.routed_resident; s.promo += hs.promotions; s.demo += hs.demotions;
                s.readmit += hs.readmits; s.stream += hs.stream_bytes;
                s.h2d += ms.h2d_bytes; s.d2h += ms.d2h_bytes; s.staged += ms.staged_bytes;
            }
            return s;
        };
        auto last = std::make_shared<ExpSnap>(snap());
        auto first = std::make_shared<ExpSnap>(*last);
        auto t_last = std::make_shared<uint64_t>(rad_mono_ns());
        const uint64_t t_first = *t_last;
        const char* node = ni.node;
        const size_t nr = ranks_.size();
        ni.experts = [snap, last, first, t_last, t_first, node, nr](const char* what, bool run) {
            const ExpSnap n = snap(), &b = run ? *first : *last;
            const uint64_t now = rad_mono_ns();
            const double s = (double)(now - (run ? t_first : *t_last)) / 1e9;
            const double rt = (double)(n.routed - b.routed);
            const int64_t pr = (int64_t)(n.promo - b.promo), ra = (int64_t)(n.readmit - b.readmit), de = (int64_t)(n.demo - b.demo);
            const double gb = 1e9;
            RAD_INFO("two-node pipeline, %s node experts (RADIANCE_PP_NODE_IDLE_EXPERTS=1, tp8 loop D142): its %zu ranks over %s (%.1f s): "
                     "%.0f routed dispatches, %.1f %% from VRAM; heat engines %lld promotions (%lld readmits = %.0f %%), %lld demotions = "
                     "%.1f promotions a s; movers h2d %.2f GB, d2h %.2f GB (staged %.2f GB); in-place pool reads %.2f GB = %.2f GB/s",
                     node, nr, what, s, rt, rt > 0 ? 100.0 * (double)(n.res - b.res) / rt : 0.0, (long long)pr, (long long)ra,
                     pr > 0 ? 100.0 * (double)ra / (double)pr : 0.0, (long long)de, s > 0 ? (double)pr / s : 0.0,
                     (double)(n.h2d - b.h2d) / gb, (double)(n.d2h - b.d2h) / gb, (double)(n.staged - b.staged) / gb,
                     (double)(n.stream - b.stream) / gb, s > 0 ? (double)(n.stream - b.stream) / gb / s : 0.0);
            if (!run) { *last = n; *t_last = now; }
        };
    }
    pp_ni_ = own->get();
    RAD_INFO("two-node pipeline: RADIANCE_PP_NODE_IDLE=1 -- rank 0's card time in parts, between parts and waiting on the "
             "card for the %s's %s (%zu ring(s)), a line a minute and the run's at stop (tp8 dev D8)",
             lead ? "follower" : "leader", ni.crossing, ni.rings.size());
    if (ni.split || ni.period_s != 60)
        RAD_INFO("two-node pipeline: RADIANCE_PP_NODE_IDLE=%s -- %sthe lines every %d s (tp8 loop D45)", v,
                 ni.split ? (lead ? "+ the same time by stretch, with a BG step in flight (a BG lane busy or holding a newcomer at "
                                    "the round's top) or without; "
                                  : "+ the same time by stretch, with a BG lane's frame in pass on this node or without; ")
                          : "",
                 ni.period_s);
    if (ni.parts_on)
        RAD_INFO("two-node pipeline: RADIANCE_PP_NODE_IDLE_PARTS=1 -- + the parts' card time by kind (%s), phase and sequences, "
                 "by stretch, p50 / p25 / p75 a key, in a line beside each node-idle line (tp8 loop D68)",
                 lead ? "head, head segment, tail model part, tail segment, tail with its logits + sampler, sampler, drafter + step end "
                        "(the last two one D8 part)"
                      : "pass, segment");
    return 1;
}

/* tp8 loop R109 (lever FAL, engine.h): a follower pass takes the leader's arena rule (Engine::arena_step's level, its loan taken
 * back first); with `stage`, the level's ring arms the prefill stager as a leader's full-plan or span-level step would (no lever
 * SA / SP pick, no next-step early layers: the follower does not know the next frame). Every rank thread is parked. */
/* Lever BRP (tp8 loop D172): every level but the RADIANCE_PP_ARENA_RUNGS_HIGH rungs, which a split pass the stager does not arm
 * takes under fn4 arena_hold + 100000 -- so with the switch below 100000 (or no such rungs) a pass's level is today's exactly, and
 * a pass that arms or may arm the stager never sits at one (the full plan's ring is the stager's place above the span's level). */
int Engine::fol_level(int64_t need, bool brp_ok) const {
    if (arena_brp_rows_.empty()) return arena_level(need);
    static const std::vector<int64_t> none;
    const bool take = brp_ok && fn4::arena_hold_brp(fn4::arena_hold());
    return arena_level_for_except(arena_rows_, need, take ? none : arena_brp_rows_);
}

int Engine::fol_arena_step(const RadBatch* b, bool stage, int64_t fsa_id, bool fsa_more, int32_t fsa_seg_first, bool brp_ok) {
    if (arena_rows_.size() <= 1 || !b) return RAD_OK;
    int64_t need = b->enc ? INT64_MAX : std::max<int64_t>(b->n_tok, (int64_t)b->n_seq * (1 + std::max(cfg_.n_spec, 0)));
    if (!b->enc && arena_dec_max_ > 0) need = std::max<int64_t>(need, arena_dec_max_);   /* the leader's decode rung (arena_d0 0) */
    /* lever BRP (tp8 loop D172): only a split pass the stager does not arm may take a rung above the span's level */
    const bool brp_pass = brp_ok && !stage && fsa_id <= 0 && !b->enc;
    const int level = fol_level(need, brp_pass);
    const uint64_t now = rad_mono_ns();
    arena_last_ = arena_rows_[(size_t)level];
    /* lever FSA (tp8 loop D154): a segment of a split pass arms at lever SA's place -- at the span's shared level or below it (a
     * BG newcomer of 867 .. 1,024 rows runs at the level under the span's), with SA set up on every rank (else the segments read
     * their pooled experts in place, as today); the stager arms it below its size rule (set_cont) */
    /* its loan stops below lever SA's place whatever its level (a level below the span's lends that place too) */
    size_t span_k = 0;
    for (size_t k = 1; k < arena_rows_.size(); ++k)
        if (arena_rows_[k] == arena_span_rows_) span_k = k;
    bool fsa = fsa_id > 0 && sa_capable_ && level != 0 && arena_span_rows_ > 0 && span_k > 0 && arena_last_ <= arena_span_rows_ &&
               !ranks_.empty();
    for (auto& r : ranks_) fsa = fsa && span_k < r->arena_lent_sa.size() && (size_t)level < r->arena_lent.size();
    /* lever FSA: a pass whose level's buffers reach the held ring (any level above the span's shared one) waits on the held
     * copies and withdraws them first (a decode pass between the segments never does: its buffers end below the ring) */
    const bool above_span = arena_span_rows_ > 0 && arena_last_ > arena_span_rows_;
    /* tp8 loop D157: under the switch (whether or not this pass is a segment), a pass above the span's level that does not arm
     * at lever SA's place wrote it (its buffers reach it): the next armed segment there is ordered behind this pass */
    const bool fsa_sw = fn4::stage_noyield_fsa(fn4::stage_noyield()) != 0;
    const int fsk_pick = fn4::stage_noyield_fsk(fn4::stage_noyield());   /* lever FSK (tp8 loop D181): 0 = FSA's every-unit rule */
    if (fsa && fsk_pick > 0) ++fsk_segs_;
    /* lever ALH (tp8 loop D151): a follower's passes carry no prompt plan, so a FULL-PLAN pass (a long prompt's chunk: level 0) stands
     * for a continuing prompt and keeps today's hold; a smaller one (a BG newcomer's body, <= the span level) takes fn4 arena_hold */
    if (arena_last_ >= arena_floor_) {
        arena_floor_ = arena_last_;
        arena_floor_ns_ = now;
        arena_floor_more_ = level == 0;
        if (arena_floor_more_) arena_floor_more_ns_ = now;
    }
    ++fola_passes_;
    if (level != 0) ++fola_small_;
    if (!arena_brg_rows_.empty() && level != 0 &&
        std::find(arena_brg_rows_.begin(), arena_brg_rows_.end(), arena_last_) != arena_brg_rows_.end())
        ++brg_passes_;   /* lever BRG (tp8 loop D163), log only */
    if (!arena_brp_rows_.empty() && brp_pass && arena_span_rows_ > 0 && need > arena_span_rows_) {   /* lever BRP (D172), log only */
        if (level != 0) ++brp_passes_;
        else ++brp_full_;
    }
    bool armed = false;
    if (fsa) {
        fsa_last_ns_ = now;
        ++fsa_segs_;
        if (fsa_id != fsa_last_id_) { ++fsa_passes_; fsa_last_id_ = fsa_id; }
    }
    /* Lever RKL (tp8 loop P162, fn4 pp_prb_x + 1048576, prb_pie.h): a full-plan pass that is no FSA segment first keeps the ring region
     * lent (every rank has one) and runs unarmed; if it would arm today and a rank's routed layers before its layer end hold a pooled
     * unit after that reclaim, every rank takes the rest back and arms as today (below the loop). Off: today's rule exactly. */
    bool rkl = rkl_on(pp_follower(), fn4::pp_prb_x()) && level == 0 && !fsa && !ranks_.empty();
    for (auto& r : ranks_) rkl = rkl && rkl_tries(true, level, false, r->arena_lent_ring);
    bool rkl_would_arm = false;
    int64_t rkl_need = 0;
    std::vector<char*> rkl_ring(rkl ? ranks_.size() : 0, nullptr);
    /* Lever RKR (tp8 loop P164, fn4 pp_prb_x + 2097152 with RKL, prb_pie.h): such a pass whose rows fit a RUNGS_HIGH rung runs at the
     * smallest one and keeps that rung's whole lend (the ring region and the full plan's buffers above the rung's), the same level on
     * every rank (a rung that lends no more than the ring region on some rank: RKL's ring alone); RKL's fallback takes the full plan. */
    int rkr_lv = 0;
    if (rkl && rkr_on(pp_follower(), fn4::pp_prb_x()) && !arena_brp_rows_.empty()) {
        rkr_lv = rkr_level(arena_rows_, arena_brp_rows_, ranks_[0]->arena_lent, ranks_[0]->arena_lent_ring, need);
        for (auto& r : ranks_)
            if (rkr_lv > 0 && ((size_t)rkr_lv >= r->arena_lent.size() || r->arena_lent[(size_t)rkr_lv] <= r->arena_lent_ring)) rkr_lv = 0;
    }
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        auto& r = ranks_[ri];
        if (above_span && r->stager.has_held()) {
            RAD_TRY(rad_dev_set(r->device));
            r->stager.drop_held(r->ctx.stream(), false);
            if (r->index == 0) ++fsa_level_drops_;
        }
        const int64_t allow = fsa ? std::min(r->arena_lent[(size_t)level], r->arena_lent_sa[span_k])
                            : rkr_lv > 0 ? r->arena_lent[(size_t)rkr_lv]   /* lever RKR: the rung's lend (> the ring region's) */
                            : rkl ? r->arena_lent_ring
                                  : r->arena_lent[(size_t)level];
        if (r->mover.loan(Mover::kLendArena) > allow || r->mover.loan_held(Mover::kLendArena) > allow) {
            RAD_TRY(rad_dev_set(r->device));
            const int st = r->mover.reclaim(Mover::kLendArena, allow, &r->heat);
            if (st < 0) {
                RAD_ERR("follower rank %d: taking the arena back from the expert slab for a %lld-token pass (lever FAL): %s",
                        r->index, (long long)b->n_tok, rad_strerror(st));
                return st;
            }
            if (r->index == 0) ++fola_reclaims_;
        }
        RAD_TRY(r->ctx.set_level(rkr_lv > 0 ? rkr_lv : level));   /* lever RKR: the rung's buffers (the fallback below resets level 0) */
        char* const ring0 = fsa ? r->stager.ring_low()   /* lever FSA: lever SA's place (the span level's own, else SA's) */
                          : !stage ? nullptr
                          : level == 0 ? r->stager.ring_full()
                          : arena_last_ == arena_span_rows_ && r->arena_low_off >= 0 ? r->stager.ring_low() : nullptr;
        if (rkl) {   /* lever RKL: today's ring kept for the fallback; what it would stage, read after the reclaim above */
            rkl_ring[ri] = ring0;
            if (ring0 && r->stager.enabled() && b->n_tok >= r->stager.min_rows()) {
                rkl_would_arm = true;
                rkl_need = std::max(rkl_need, r->stager.need_before_end());
            }
        }
        char* const ring = rkl ? nullptr : ring0;
        r->stager.set_ring(ring);
        /* lever FSA: counted as lever SA's short passes, every pooled unit copied; lever FSK (tp8 loop D181, stage_noyield + 64 x K):
         * only those one of the last K recorded big steps routed (the rest read in place) */
        r->stager.set_short(fsa, fsa ? fsk_pick : 0);
        r->stager.set_full(level == 0 && ring != nullptr, 0, false);
        r->stager.set_next_prefill(false);
        r->stager.set_cont(fsa ? fsa_id : 0, fsa && fsa_more);   /* lever FSA (tp8 loop D154); 0 = today */
        r->stager.set_seg_first(fsa ? fsa_seg_first : INT32_MIN);   /* tp8 loop D157 */
        if (fsa_sw && above_span && ring != r->stager.ring_low()) r->stager.note_written(r->stager.ring_low());   /* D157 */
        if (r->index == 0 && ring && r->stager.enabled() && (b->n_tok >= r->stager.min_rows() || fsa)) armed = true;
    }
    if (rkl && !rkl_keeps(rkl_would_arm, rkl_need)) {
        /* lever RKL: a pooled unit to stage on some rank -- today's rule on every rank (the whole loan back, the full plan's ring) */
        for (size_t ri = 0; ri < ranks_.size(); ++ri) {
            auto& r = ranks_[ri];
            const int64_t allow = r->arena_lent[(size_t)level];
            if (r->mover.loan(Mover::kLendArena) > allow || r->mover.loan_held(Mover::kLendArena) > allow) {
                RAD_TRY(rad_dev_set(r->device));
                const int st = r->mover.reclaim(Mover::kLendArena, allow, &r->heat);
                if (st < 0) {
                    RAD_ERR("follower rank %d: taking the arena back from the expert slab for a %lld-token pass (lever RKL's "
                            "fallback): %s", r->index, (long long)b->n_tok, rad_strerror(st));
                    return st;
                }
            }
            if (rkr_lv > 0) RAD_TRY(r->ctx.set_level(level));   /* lever RKR: the fallback arms at the full plan's ring */
            r->stager.set_ring(rkl_ring[ri]);
            r->stager.set_full(rkl_ring[ri] != nullptr, 0, false);
            if (r->index == 0 && rkl_ring[ri] && r->stager.enabled() && b->n_tok >= r->stager.min_rows()) armed = true;
        }
        ++rkl_acc_.back;
        ++rkl_prompt_.back;
    } else if (rkl) {
        ++rkl_acc_.kept;
        ++rkl_prompt_.kept;
        if (!rkl_would_arm) { ++rkl_acc_.unarmed; ++rkl_prompt_.unarmed; }
        if (rkr_lv > 0) {
            /* Lever RKR: the loan grows to the rung's lend (a target: the newly covered slots fill behind this pass, tiering_dispatch ->
             * Mover::balance, the hottest pooled units first, their copies gated behind the compute stream's work so far); lever RKG
             * (tp8 loop P169, + 8388608): only while this prompt has had no RKL fallback (prb_pie.h rkr_grows) */
            bool grew = false;
            const bool grows = rkr_grows(rkg_on(pp_follower(), fn4::pp_prb_x()), rkl_prompt_.back);
            if (!grows) { ++rkl_acc_.gheld; ++rkl_prompt_.gheld; }
            for (auto& r : ranks_) {
                if (!grows) break;
                const int64_t loan = r->mover.loan(Mover::kLendArena);
                const int64_t to = rkr_grow_to(loan, r->arena_lent[(size_t)rkr_lv]);
                if (to <= loan) continue;
                RAD_TRY(rad_dev_set(r->device));
                RAD_TRY(r->mover.set_loan(Mover::kLendArena, to));
                if (r.get() == ranks_[0].get()) { rkl_acc_.grow0 += to - loan; rkl_prompt_.grow0 += to - loan; }
                grew = true;
            }
            ++rkl_acc_.rung;
            ++rkl_prompt_.rung;
            if (grew) { ++rkl_acc_.grows; ++rkl_prompt_.grows; }
            rkl_prompt_.loan0 = rkl_acc_.loan0 = ranks_[0]->mover.loan(Mover::kLendArena);
        }
    }
    if (armed) ++fola_armed_;
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    return RAD_OK;
}

/* Lever FEL (tp8 loop R113): whether fol_arena_step(b, stage = true) would arm rank 0's prefill stager for a lone prefill pass run
 * whole -- the same level, ring and size rules, read only (no reclaim, no level set). */
bool Engine::fol_would_arm(const RadBatch* b) const {
    if (!(fola_ & 1) || !(fola_ & 2) || arena_rows_.size() <= 1 || !b || b->enc || ranks_.empty()) return false;
    int64_t need = std::max<int64_t>(b->n_tok, (int64_t)b->n_seq * (1 + std::max(cfg_.n_spec, 0)));
    if (arena_dec_max_ > 0) need = std::max<int64_t>(need, arena_dec_max_);
    const int level = fol_level(need, false);   /* a lone prefill pass run whole: never a lever BRP rung (tp8 loop D172) */
    const Rank& r = *ranks_[0];
    const char* ring = level == 0 ? r.stager.ring_full()
                     : arena_rows_[(size_t)level] == arena_span_rows_ && r.arena_low_off >= 0 ? r.stager.ring_low() : nullptr;
    return ring && r.stager.enabled() && b->n_tok >= r.stager.min_rows();
}

/* Lever FSB (tp8 loop D171): rank 0's counters so far (log only). */
void Engine::fsb_line(const char* when, bool always) {
    const int sw = fn4::pp_xo_skip();
    if (fsb_gaps_ > 0 || always) RAD_INFO("follower arena (lever FSB, fn4 pp_xo_skip + 8 x K, tp8 loop D171) %s: %lld swaps behind BG body segments (one a gap; + 128: one a pass in the gap); rank "
             "0 copied in %lld units of the next segments' layers (%s) of %lld pooled candidates, %lld landed before the next "
             "segment went out, %lld still in flight then (read after their layer's copy), %lld left pooled for want of a "
             "victim; all ranks %lld units; %lld gaps ran no pass (+ 128: nothing swapped there); fn4 pp_xo_skip %d (%d units a rank a "
             "gap%s)", when, (long long)fsb_gaps_, (long long)fsb_in_, humanb(fsb_bytes_).c_str(), (long long)fsb_cand_,
             (long long)fsb_landed_, (long long)fsb_late_, (long long)fsb_short_, (long long)fsb_in_all_, (long long)fsb_nopass_, sw,
             fn4::pp_xo_skip_fsb_units(sw), fn4::pp_xo_skip_fsb_at_pass(sw) ? ", before each pass in the gap" : "");
    /* lever FSP (tp8 loop D176): its own line beside FSB's, once it swapped (or `always` once it is on) */
    if (fsp_swaps_ > 0 || fsp_skip_landed_ > 0 || (always && fn4::pp_xo_skip_fsp(sw) > 0))
        RAD_INFO("follower arena (lever FSP, fn4 pp_xo_skip + 256 x J, tp8 loop D176) %s: %lld swaps before an idle follower's BG body "
                 "whose X1 had not landed; rank 0 copied in %lld units of the body's first %d layers (%s) of %lld pooled candidates, "
                 "%lld landed before its first segment went out, %lld still in flight then (read after their layer's copy), %lld left "
                 "pooled for want of a victim; all ranks %lld units; frames not swapped: %lld with their X1 landed, %lld with PRB off "
                 "or holding a body, FSA on or a swap still unpublished; fn4 pp_xo_skip %d (%d units a rank a body)", when, (long long)fsp_swaps_,
                 (long long)fsp_in_, fn4::kFspLayers, humanb(fsp_bytes_).c_str(), (long long)fsp_cand_, (long long)fsp_landed_,
                 (long long)fsp_late_, (long long)fsp_short_, (long long)fsp_in_all_, (long long)fsp_skip_landed_,
                 (long long)fsp_skip_busy_, sw, fn4::pp_xo_skip_fsp_units(sw));
}

void Engine::fola_line(const char* when) {
    if (!fola_ || ranks_.empty()) return;
    const Rank& r0 = *ranks_[0];
    const LentStats ls = r0.mover.lent_stats();
    const int a = Mover::kLendArena;
    RAD_INFO("follower arena (lever FAL, RADIANCE_PP_FOL_ARENA=%d, tp8 loop R109) %s: %lld passes at the leader's level rule, %lld of "
             "them below the full plan, %lld took the lent arena back first, %lld lone prefill passes armed the prefill stager; "
             "%lld lend ticks; rank 0's arena loan now %s, %lld slots of it offered to the slab, %lld holding expert units "
             "(%llu fills, %llu dropped by recalls)", fola_, when, (long long)fola_passes_, (long long)fola_small_,
             (long long)fola_reclaims_, (long long)fola_armed_, (long long)fola_ticks_, humanb(r0.mover.loan(a)).c_str(),
             (long long)ls.covered[a], (long long)ls.held[a], (unsigned long long)ls.fills[a],
             (unsigned long long)ls.drop_recall[a]);
    /* lever BRG (tp8 loop D163): the passes at its rungs (log only; only with the rungs set) */
    if (!arena_brg_rows_.empty()) {
        std::string rows;
        for (size_t k = 0; k < arena_brg_rows_.size(); ++k)
            rows += fmt("%s%lld", k ? ", " : "", (long long)arena_brg_rows_[k]);
        RAD_INFO("follower arena (lever BRG, RADIANCE_PP_ARENA_RUNGS, tp8 loop D163) %s: %lld of the %lld passes ran at its rungs "
                 "(%s rows)", when, (long long)brg_passes_, (long long)fola_passes_, rows.c_str());
    }
    /* lever BRP (tp8 loop D172): the split passes above the span's level at its rungs / left at the full plan (only with the rungs set) */
    if (!arena_brp_rows_.empty()) {
        std::string rows;
        for (size_t k = 0; k < arena_brp_rows_.size(); ++k)
            rows += fmt("%s%lld", k ? ", " : "", (long long)arena_brp_rows_[k]);
        const int sw = fn4::arena_hold();
        RAD_INFO("follower arena (lever BRP, RADIANCE_PP_ARENA_RUNGS_HIGH, tp8 loop D172) %s: %lld split passes above the span's "
                 "level ran at its rungs (%s rows), %lld at the full plan (fn4 arena_hold %d: %s)", when, (long long)brp_passes_,
                 rows.c_str(), (long long)brp_full_, sw, fn4::arena_hold_brp(sw) ? "the rungs taken" : "below 100000, not taken");
    }
    /* lever FSA (tp8 loop D154): once it armed a segment (log only) */
    if (fsa_segs_ > 0 && r0.stager.enabled())
        RAD_INFO("follower arena (lever FSA, fn4 stage_noyield + 8, tp8 loop D154) %s: %lld split passes armed at lever SA's place "
                 "(%lld segments), %lld passes whose level reached the held ring; %s", when, (long long)fsa_passes_,
                 (long long)fsa_segs_, (long long)fsa_level_drops_, r0.stager.fsa_text(r0.index).c_str());
    /* lever FSK (tp8 loop D181): once an FSA segment armed with the pick (log only) */
    if (fsk_segs_ > 0 && r0.stager.enabled()) {
        const PrefillStager::SahbStats& sa = r0.stager.sahb();
        RAD_INFO("follower arena (lever FSK, fn4 stage_noyield + 64 x K, tp8 loop D181) %s: K %d now; %lld FSA segments copied by the "
                 "pick; rank 0: %llu late split-pass rows of big steps recorded for it, %lld recorded big steps, the pick kept %lld / "
                 "left in place %lld pooled units (lever SA's counters, every short pass); the bodies in flight routed %lld pooled units, "
                 "%lld of them in their pick (%.1f %%, landed rows only)", when,
                 fn4::stage_noyield_fsk(fn4::stage_noyield()), (long long)fsk_segs_, (unsigned long long)r0.fsk_noted,
                 (long long)sa.big_steps, (long long)sa.pick_kept, (long long)sa.pick_dropped, (long long)r0.stager.fsk_stats().routed,
                 (long long)r0.stager.fsk_stats().hit,
                 r0.stager.fsk_stats().routed > 0 ? 100.0 * (double)r0.stager.fsk_stats().hit / (double)r0.stager.fsk_stats().routed : 0.0);
    }
    /* lever FSW (tp8 loop D186): once it judged a body (log only) */
    if (fsw_armed_ + fsw_unarmed_ > 0)
        RAD_INFO("follower arena (lever FSW, fn4 stage_noyield + 256 with FSK, tp8 loop D186) %s: %lld bodies armed (their X1 not landed "
                 "at the first segment), %lld ran unarmed (their X1 in: pooled units read in place)", when, (long long)fsw_armed_,
                 (long long)fsw_unarmed_);
    fsb_line(when);   /* lever FSB (tp8 loop D171): once it swapped behind a segment (log only) */
    /* lever FS1 (tp8 loop D160): the split passes it left unarmed (log only; only once one was) */
    if (fsa_multi_unarmed_ > 0)
        RAD_INFO("follower arena (lever FS1, fn4 stage_noyield + 32, tp8 loop D160) %s: %lld split passes of 2+ prompts ran "
                 "unarmed (FSA arms one-prompt split passes only); %lld one-prompt split passes armed", when,
                 (long long)fsa_multi_unarmed_, (long long)fsa_passes_);
}

/* Lever FSB (tp8 loop D171, DECODE round 135): behind a BG body's segment that ends at `done` (every rank parked, the segment issued),
 * the next segment's [l0, l1) pooled units in, the passed layers' [h, done) coldest residents out (place/fsb_pick.h). */
int Engine::fsb_issue(int32_t h, int32_t done, int32_t l0, int32_t l1, int64_t budget, bool pre) {
    bool any = false;
    for (auto& rp : ranks_) {
        Rank& r = *rp;
        if (!r.heat.enabled() || !r.mover.prb_keep()) continue;
        if (rad_dev_set(r.device) < 0) return RAD_E_DEVICE;
        r.mover.fsb_settle(&r.heat);
        const FsbPick pk = fsb_pick(r.plan, r.mover, r.heat, h, done, l0, l1, budget);
        int64_t placed = 0, bytes = 0;
        if (!pk.in.empty()) RAD_TRY(r.mover.fsb_swap(pk.in, pk.out, &r.heat, &placed, &bytes));
        if (r.index == 0) {
            (pre ? fsp_in_ : fsb_in_) += placed;
            (pre ? fsp_bytes_ : fsb_bytes_) += bytes;
            (pre ? fsp_cand_ : fsb_cand_) += pk.cand;
            (pre ? fsp_short_ : fsb_short_) += pk.short_vic;
        }
        (pre ? fsp_in_all_ : fsb_in_all_) += placed;
        any = any || placed > 0;
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    if (any) ++(pre ? fsp_swaps_ : fsb_gaps_);
    if (any && pre) fsp_unpub_ = true;   /* lever FSP: published at the body's first segment */
    return RAD_OK;
}

/* Lever FSB: the copied units at their slots before the next segment goes out (every rank parked). */
int Engine::fsb_publish_all(bool pre) {
    if (pre) fsp_unpub_ = false;
    bool moved = false;
    for (auto& rp : ranks_) {
        Rank& r = *rp;
        if (!r.mover.fsb_unpublished()) continue;
        if (rad_dev_set(r.device) < 0) return RAD_E_DEVICE;
        int64_t landed = 0, late = 0;
        RAD_TRY(r.mover.fsb_publish(&r.heat, &landed, &late));
        if (r.index == 0) {
            (pre ? fsp_landed_ : fsb_landed_) += landed;
            (pre ? fsp_late_ : fsb_late_) += late;
        }
        moved = true;
    }
    if (moved && ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    return RAD_OK;
}

int Engine::follower_loop() {
    if (rad_dev_set(ranks_[0]->device) < 0) RAD_ERR("follower loop: could not bind rank 0's device");
    fsb_sw_seen_ = fn4::pp_xo_skip();   /* lever FSB (tp8 loop D171): the start's value, so the first change prints its line */
    rad::StallWatch watch("follower", 20000);
    int64_t steps = 0, builds = 0;
    std::unique_ptr<PpNodeIdle> ni_own;   /* tp8 dev D8 */
    struct NiReset { Engine* e; ~NiReset() { e->pp_ni_ = nullptr; } } ni_reset{ this };
    pp_node_idle_open(&ni_own);
    /* tp8 loop D51 (RADIANCE_PP_LOAD_REPORT_MS=N, 1 .. 1000, with RADIANCE_PP_NODE_IDLE): this follower's recent card working share
     * over RADIANCE_PP_TBAND_BOUND_MS (default 200) goes to the leader every N ms in a heartbeat's aux (fn4 pp_tband 5 reads it) */
    pp_load_ms_ = 0;
    if (const char* v = std::getenv("RADIANCE_PP_LOAD_REPORT_MS"); v && *v && pp_link_) {
        const int n = std::atoi(v);
        if (n >= 1 && n <= 1000 && pp_ni_) {
            pp_load_ms_ = n;
            pp_bound_ms_ = 200;
            if (const char* w = std::getenv("RADIANCE_PP_TBAND_BOUND_MS"); w && *w) pp_bound_ms_ = std::min(5000, std::max(20, std::atoi(w)));
            pp_ni_->recent_keep_ns = 4ull * (uint64_t)pp_bound_ms_ * 1000000ull;
            pp_link_->set_load_period(n);
            RAD_INFO("follower: RADIANCE_PP_LOAD_REPORT_MS=%d -- this node's card working share over the last %d ms goes to the leader "
                     "every %d ms (a heartbeat's aux; fn4 pp_tband 5 there, tp8 loop D51)", n, pp_bound_ms_, n);
        } else {
            RAD_WARN("follower: RADIANCE_PP_LOAD_REPORT_MS=%s is not taken: %s (tp8 loop D51)", v,
                     pp_ni_ ? "1 .. 1000 ms" : "it needs RADIANCE_PP_NODE_IDLE=1 / 2 on this node");
        }
    }
    /* tp8 loop P22 (RADIANCE_PP_PF_TIMELINE=1, the leader's switch, on this node too): the follower's side of a lone cold
     * prompt's timeline (core/pp_pftl_fol.h) */
    std::unique_ptr<PfFolTimeline> pff;
    if (const char* v = std::getenv("RADIANCE_PP_PF_TIMELINE"); v && !std::strcmp(v, "1") && !ranks_.empty()) {
        pff = std::make_unique<PfFolTimeline>();
        pff->s = ranks_[0]->ctx.stream();
        for (int l = 0; l < n_lanes_; ++l)
            if (RadPpRing* r = pp_recv_[l * RAD_PP_N_RINGS + RAD_PP_X1]) pff->rings.push_back(r);
        pff->arm();
        RAD_INFO("follower: RADIANCE_PP_PF_TIMELINE=1 -- a lone prefill's passes are timed on rank 0's card (with their X1 waits, "
                 "%zu ring(s)), a line a prompt once its first decode step or the next prompt arrives (tp8 loop P22)",
                 pff->rings.size());
    }
    std::vector<int32_t> ahead, rows, flags, clears, ckw;
    /* tp8 dev D10 (RADIANCE_PP_ISSUE_AHEAD=1): the leader ships an undrafted lane's next step before it has that step's token
     * ids (its card writes them behind the sampler), so this node must read none: refused where its pass computes n-gram ids
     * from them on the host (deepseek41's Engram layers) or embeds them (RADIANCE_PP_FOLLOWER_EMBED=1). The pass itself waits on
     * its card for X1 as always. */
    if (const char* ia = std::getenv("RADIANCE_PP_ISSUE_AHEAD"); ia && !std::strcmp(ia, "1")) {
        std::string why;
        for (const OpInfo& o : ranks_[0]->program.ops)
            if (o.op == "ngram_ids") {
                why = "its pass computes n-gram ids from the step's token ids on the host (an Engram layer on this node)";
                break;
            }
        const char* fe = std::getenv("RADIANCE_PP_FOLLOWER_EMBED");
        const bool fe_on = fe && !std::strcmp(fe, "1") && cfg_.pp_cut_h == 0;
        /* tp8 dev D10 round 2: the plugin's X1 carries the step's token ids (the leader's card's) and this node's pass takes
         * them first, into its own batch: then it may embed / hash them whatever the frame's host ids were */
        if (pp_x1_ids()) {
            RAD_INFO("follower: RADIANCE_PP_ISSUE_AHEAD=1 -- this node's pass takes the step's token ids from X1 (the leader's "
                     "card's) before it reads any%s%s; the leader may ship a lane's next step before its collect (tp8 dev D10 "
                     "round 2)", fe_on ? " (it embeds them: RADIANCE_PP_FOLLOWER_EMBED=1)" : "",
                     why.empty() ? "" : " (an Engram layer here hashes them)");
        } else if (fe && !std::strcmp(fe, "1")) {
            /* the leader does not take it beside the follower's embedding (engine_lanes.cpp): nothing is shipped early */
            RAD_INFO("follower: RADIANCE_PP_ISSUE_AHEAD=1 is not taken with RADIANCE_PP_FOLLOWER_EMBED=1 (this node embeds the "
                     "step's token ids; the leader issues nothing ahead) (tp8 dev D10)");
        } else if (!why.empty()) {
            RAD_ERR("follower: RADIANCE_PP_ISSUE_AHEAD=1 refused: %s, and a step the leader issues ahead of its collect ships "
                    "without them -- a cut whose follower holds no such layer (deepseek41: --pp-cut 15,35 keeps both Engram "
                    "layers on the leader), or unset it (tp8 dev D10)", why.c_str());
            pp_link_->fail("the follower refused RADIANCE_PP_ISSUE_AHEAD=1");
            return fail_loop(RAD_E_UNSUPPORTED);
        } else {
            RAD_INFO("follower: RADIANCE_PP_ISSUE_AHEAD=1 -- this node's pass reads no token id; the leader may ship a lane's "
                     "next step before its collect (tp8 dev D10)");
        }
    }
    pp_send_fn4_state();
    /* tp8 dev M4 (RADIANCE_PP_SEG_LAYERS=k, read by the plugin, which declares the boundaries; RADIANCE_PP_SEG_ROWS=n, default
     * 512): a pass of >= n rows is issued in layer segments at the declared boundaries, and between two segments every step
     * frame of another lane that has arrived and carries no lent piece runs its whole pass (the frames behind a held one wait
     * with it, in order). The segment boundary saves and restores the pass's live set on each rank (the stage ops' loop
     * mode), so a pass between segments may use the arena freely. RADIANCE_PP_SEG_AHEAD (default 1): segments queued on the
     * card ahead of the running one; RADIANCE_PP_SEG_TEST_WAIT_MS (host tests): wait that long for a frame at each gap. */
    /* tp8 loop R109 (lever FAL, engine.h): RADIANCE_PP_FOL_ARENA=1 / 3 at this follower's start */
    fola_ = 0;
    if (const char* v = std::getenv("RADIANCE_PP_FOL_ARENA"); v && *v) {
        const int x = std::atoi(v);
        if (x == 1 || x == 3) {
            fola_ = x;
            if (arena_rows_.size() <= 1)
                RAD_INFO("follower: RADIANCE_PP_FOL_ARENA=%d (lever FAL, tp8 loop R109) has nothing to do here: the arena has one "
                         "level and lends nothing", x);
            else
                RAD_INFO("follower: RADIANCE_PP_FOL_ARENA=%d (lever FAL, tp8 loop R109) -- every pass takes the leader's arena "
                         "level rule (its rows; the lent arena taken back first) and the arena is lent to the expert slab after "
                         "passes while they stay small (%s at %lld-token passes on rank 0)%s", x,
                         humanb(ranks_[0]->arena_lent.size() > 1 ? ranks_[0]->arena_lent[1] : 0).c_str(),
                         (long long)(arena_rows_.size() > 1 ? arena_rows_[1] : 0),
                         x == 3 ? "; a lone prefill pass run whole arms the prefill stager with its level's ring" : "");
        } else if (x != 0) {
            RAD_WARN("follower: RADIANCE_PP_FOL_ARENA=%s is not taken (0, 1 or 3; tp8 loop R109): today's arena rule", v);
        }
    }
    const std::vector<int32_t> segs = pp_segments();
    int64_t seg_rows = 512, seg_ahead = 1, seg_wait_ms = 0;
    int64_t cold_bg_n = 0;   /* tp8 loop P58 (lever CDP): BG lane steps of lone cold prompts' chunks run whole (frame bit 128) */
    /* only passes with decode rows beside their prompt rows (a newcomer's MIXED step: another lane decodes) unless
     * RADIANCE_PP_SEG_PREFILL=1 (a lone prefill chunk too: its segments cost a boundary each and nothing decodes beside it) */
    bool seg_prefill = false;
    if (const char* v = std::getenv("RADIANCE_PP_SEG_PREFILL"); v && !std::strcmp(v, "1")) seg_prefill = true;
    /* tp8 dev M8 (RADIANCE_PP_BG_LANE=k on this node too): the BG lanes' passes -- newcomers lent whole, no decode rows -- run in
     * segments with the decode lanes' passes between them; other lone prefill passes (a cold prompt's) stay whole */
    const int seg_bg = LaneSet::bg_env() > 0 && LaneSet::bg_env() < n_lanes_ ? n_lanes_ - LaneSet::bg_env() : -1;
    if (const char* v = std::getenv("RADIANCE_PP_SEG_ROWS"); v && *v) seg_rows = std::max<int64_t>(1, std::atoll(v));
    if (const char* v = std::getenv("RADIANCE_PP_SEG_AHEAD"); v && *v) seg_ahead = std::min<int64_t>(1, std::max<int64_t>(0, std::atoll(v)));
    if (const char* v = std::getenv("RADIANCE_PP_SEG_TEST_WAIT_MS"); v && *v) seg_wait_ms = std::max<int64_t>(0, std::atoll(v));
    RadEvent seg_ev[2] = {};
    if (seg_bg >= 0 && segs.empty())
        RAD_WARN("follower: RADIANCE_PP_BG_LANE is set but no layer segments are declared (RADIANCE_PP_SEG_LAYERS on this node): the "
                 "BG lanes' passes run whole and every decode pass queues behind them, as a MIXED step's did (tp8 dev M8)");
    if (!segs.empty()) {
        std::string b;
        for (int32_t x : segs) b += fmt("%s%d", b.empty() ? "" : ", ", (int)x);
        for (RadEvent& e : seg_ev)
            if (rad_event_create(&e) < 0) {
                RAD_ERR("follower: could not create the segment events");
                return fail_loop(RAD_E_DEVICE);
            }
        RAD_INFO("follower: passes of >= %lld rows%s run in layer segments at the boundaries %s of W(%d,%d), other lanes' "
                 "passes between them (tp8 dev M4; %lld segment(s) queued ahead)%s", (long long)seg_rows,
                 seg_prefill ? "" : " with decode rows (MIXED; RADIANCE_PP_SEG_PREFILL=1: lone prefill chunks too)", b.c_str(),
                 cfg_.pp_cut_h, cfg_.pp_cut_t, (long long)seg_ahead,
                 seg_bg >= 0 ? fmt("; and every pass of the BG lane(s) %d-%d (RADIANCE_PP_BG_LANE, tp8 dev M8)", seg_bg, n_lanes_ - 1).c_str() : "");
    }
    int64_t seg_passes = 0, seg_parts = 0, seg_between = 0, seg_held = 0;
    /* tp8 dev D10 round 2: a frame the leader issued ahead of its lane's collect (flags bit 1) arrives about a leader tail
     * before its X1; between a split pass's segments it waits here, in arrival order with the decode frames behind it, until
     * its X1 has landed -- so the card runs the split pass's next segments instead of spinning in its X1 receive. `x1_runs`:
     * the passes issued a lane (each takes one X1 payload), so a frame's payload is number x1_runs + 1 of its lane's ring. */
    std::deque<net::Msg> ia_pend;
    int64_t x1_runs[RAD_PP_MAX_LANES] = {};
    int64_t ia_deferred = 0;
    /* tp8 loop D15 (RADIANCE_PP_FOL_ORDER=bits, this node; unset / 0 = the order above, every frame behind a held one held):
     * the follower's card spins in a pass's X1 receive whenever the leader's stream has not sent that X1 yet (a BG / MIXED
     * head or tail ahead of it there), while a split pass's next segments wait behind the spin (loop FINDINGS F44 14:05 /
     * PROFILE 07:00: X1 wait 13-17 % of this card at c32, the follower's largest idle item). Between a split pass's segments:
     * bit 1 -- every decode frame of another lane waits here until its X1 payload has landed (not only one the leader issued
     * ahead), and the waiting frames go in the order their X1s land, each lane's own in its order (a frame with a switch
     * request is a barrier) -- the card runs the split pass's segments meanwhile; bit 2 -- a frame that keeps its place
     * (prompt rows, a lent piece, the split pass's lane: StepHdr bit 0) holds only the frames of ITS lane behind it, not every
     * frame: a decode frame of a lane with nothing held (and no switch request, clears or checkpoint words, none held before it
     * with a switch request) runs between the segments as if nothing were held. Only the order of different lanes' passes on
     * this node changes, never a pass: a decode step reads only committed KV (bit 0's rule), its own lane's frames keep their
     * order. Bit 1 is not taken where this node's pass takes no X1 (RADIANCE_PP_FOLLOWER_EMBED=1 at W(0, t) without the D10
     * ids). Bit 4 (with bit 1, which it sets): the next segment waits up to RADIANCE_PP_FOL_X1_GRACE_MS (default 10) after a
     * waiting frame arrived for its X1 -- one whose leader head runs now lands within ~a head's time and goes first, as today;
     * one whose head is queued behind the leader's BG / MIXED work lets the segments run. */
    int fol_order = 0;
    if (const char* v = std::getenv("RADIANCE_PP_FOL_ORDER"); v && *v) fol_order = std::atoi(v) & 7;
    if (fol_order & 4) fol_order |= 1;
    uint64_t fo_grace_ns = 10ull * 1000000ull;
    if (const char* v = std::getenv("RADIANCE_PP_FOL_X1_GRACE_MS"); v && *v)
        fo_grace_ns = (uint64_t)std::max(0LL, std::atoll(v)) * 1000000ull;
    {
        const char* fe = std::getenv("RADIANCE_PP_FOLLOWER_EMBED");
        const bool fe_on = fe && !std::strcmp(fe, "1") && cfg_.pp_cut_h == 0;
        if ((fol_order & 1) && fe_on && !pp_x1_ids()) {
            RAD_WARN("follower: RADIANCE_PP_FOL_ORDER bit 1 is not taken here: this node's pass takes no X1 "
                     "(RADIANCE_PP_FOLLOWER_EMBED=1 at W(0, t)); bit 2 stays (tp8 loop D15)");
            fol_order &= ~5;
        }
        if (fol_order)
            RAD_INFO("follower: RADIANCE_PP_FOL_ORDER=%d -- between a split pass's segments %s%s%s (tp8 loop D15)", fol_order,
                     (fol_order & 1) ? "another lane's decode frame goes once its X1 has landed, in the order the X1s land"
                                     : "",
                     (fol_order & 3) == 3 ? "; " : "",
                     (fol_order & 2) ? "a held frame holds only its own lane's frames behind it" : "");
        if (fol_order & 4)
            RAD_INFO("follower: RADIANCE_PP_FOL_ORDER bit 4 -- a segment waits up to %llu ms after a waiting frame arrived for its "
                     "X1 (RADIANCE_PP_FOL_X1_GRACE_MS, tp8 loop D15)", (unsigned long long)(fo_grace_ns / 1000000ull));
    }
    /* tp8 loop IDEAS #9 (RADIANCE_PP_FOL_RESERVE=L, this node; unset / 0 = off): RELAY by a body's reserve. A BG lane's split
     * pass (a newcomer's body: prompt rows only, RADIANCE_PP_BG_LANE) issues its segments up to layer L as before and then holds
     * the rest (its parts from L on) until a step frame of ANOTHER BG lane with prompt rows has arrived -- the leader has issued
     * the next newcomer's head, whose X1 is about a head's time away -- or RADIANCE_PP_FOL_RESERVE_MS (default 300) have passed
     * since the hold began; meanwhile every frame runs between as at any segment gap. So the held layers fill this card while
     * the leader runs the next head (at c32 the follower's whole waiting is that head's shadow: loop FINDINGS DECODE note
     * 13:51), and the held newcomer's leader tail then runs beside the next body. Only WHEN a pass's later segments are issued
     * changes, never a pass or its bytes (the M4 segment gaps' rule); its first token comes later by the hold. L must be a
     * declared segment boundary inside W(h, t); with RADIANCE_PP_FOL_ORDER bit 2 the decode frames behind the next newcomer's
     * held frame keep running too. */
    int fol_reserve = 0;
    uint64_t fol_reserve_ns = 300ull * 1000000ull;
    if (const char* v = std::getenv("RADIANCE_PP_FOL_RESERVE"); v && *v) fol_reserve = std::max(0, std::atoi(v));
    if (const char* v = std::getenv("RADIANCE_PP_FOL_RESERVE_MS"); v && *v)
        fol_reserve_ns = (uint64_t)std::max(1LL, std::atoll(v)) * 1000000ull;
    if (fol_reserve > 0) {
        const bool at_boundary = std::find(segs.begin(), segs.end(), (int32_t)fol_reserve) != segs.end() &&
                                 fol_reserve > cfg_.pp_cut_h && fol_reserve < cfg_.pp_cut_t;
        if (seg_bg < 0 || !at_boundary) {
            RAD_WARN("follower: RADIANCE_PP_FOL_RESERVE=%d is not taken here: %s (tp8 loop IDEAS #9)", fol_reserve,
                     seg_bg < 0 ? "no BG lane on this node (RADIANCE_PP_BG_LANE)"
                                : "it is not one of the declared segment boundaries inside W(h, t) (RADIANCE_PP_SEG_LAYERS)");
            fol_reserve = 0;
        } else {
            RAD_INFO("follower: RADIANCE_PP_FOL_RESERVE=%d -- a BG newcomer's body holds its layers %d..%d until another BG lane's "
                     "frame arrives or %llu ms pass (RADIANCE_PP_FOL_RESERVE_MS), every other frame running meanwhile (tp8 loop "
                     "IDEAS #9)", fol_reserve, fol_reserve, cfg_.pp_cut_t - 1, (unsigned long long)(fol_reserve_ns / 1000000ull));
        }
    }
    /* fn4 pp_fol_reserve (93, the follower's; its check takes these boundaries): the start value is the env's, the leader's
     * request moves it in process (0 = off) */
    uint64_t res_mask = 0;
    if (seg_bg >= 0)
        for (int32_t x : segs)
            if (x > cfg_.pp_cut_h && x < cfg_.pp_cut_t && x < 63) res_mask |= 1ull << x;
    fn4::reserve_register(res_mask);
    auto reserve_now = [&]() -> int {
        int v = fn4::get(fn4::kPpFolReserve);
        if (v < 0) v = fol_reserve;   /* never requested: the start's */
        return v > 0 && v < 63 && ((res_mask >> v) & 1) ? v : 0;
    };
    /* tp8 loop D33 (fn4 pp_seg_set, the follower's; RADIANCE_PP_SEG_SET=v its start value, unset 0 = every declared boundary):
     * which declared boundaries inside W(h, t) split a pass -- every s-th (s = v / 64; 0 = 1), then the first n = v % 64 of those
     * (0: all), and a body reserve's boundary whatever the set. With RADIANCE_PP_SEG_MAX=32 the plugin declares past the old 15
     * (at W(10,32) SEG_LAYERS=1: 11..31), so one start compares 15 (= 11..25, the end lump [25,32) of the program before D33), 0
     * (11..31) and 128 (12, 14 .. 30 = SEG_LAYERS=2's set). Only where a pass's segments end changes, never its ops (M4's rule). */
    std::vector<int32_t> seg_in;
    for (int32_t x : segs)
        if (x > cfg_.pp_cut_h && x < cfg_.pp_cut_t) seg_in.push_back(x);
    fn4::segset_register((int)seg_in.size());
    auto segset_ok = [](int v) { return v >= 0 && v <= 511 && (v & 63) <= 31; };
    int segset_start = 0;
    const char* segset_env = std::getenv("RADIANCE_PP_SEG_SET");
    if (segset_env && *segset_env) {
        const int v = std::atoi(segset_env);
        if (!segset_ok(v) || (v != 0 && seg_in.empty()))
            RAD_WARN("follower: RADIANCE_PP_SEG_SET=%s is not taken here: %s (tp8 loop D33)", segset_env,
                     segset_ok(v) ? "no segment boundary declared on this node (RADIANCE_PP_SEG_LAYERS)"
                                  : "it takes n + 64 x s, n 0 .. 31, s 0 .. 7");
        else
            segset_start = v;
    }
    auto segset_now = [&]() -> int {
        int v = fn4::get(fn4::kPpSegSet);
        if (v < 0) v = segset_start;   /* never requested: the start's */
        return segset_ok(v) ? v : 0;
    };
    /* the boundaries a pass of this set splits at (ascending), with the reserve's boundary res_l (0: none) */
    auto segset_pick = [&](int sv, int res_l) -> std::vector<int32_t> {
        if (sv == 0) return seg_in;
        const int every = std::max(1, sv >> 6), first = sv & 63;
        std::vector<int32_t> out;
        int taken = 0;
        for (size_t j = 0; j < seg_in.size(); ++j) {
            bool pick = (int)(j + 1) % every == 0 && (first == 0 || taken < first);
            if (pick) ++taken;
            if (pick || seg_in[j] == res_l) out.push_back(seg_in[j]);
        }
        return out;
    };
    /* the D33 line: split passes and their segments by set, and the other passes run at gaps past the old cap's last boundary
     * (seg_in[14]: the gaps inside the former end lump) -- its target quantity on the follower */
    const int32_t lump_at = seg_in.size() > 15 ? seg_in[14] : INT32_MAX;
    const bool d33_line = (std::getenv("RADIANCE_PP_SEG_MAX") && *std::getenv("RADIANCE_PP_SEG_MAX")) || (segset_env && *segset_env);
    int64_t d33_passes = 0, d33_parts = 0, d33_gaps_past = 0, d33_between_past = 0;
    int d33_last = -1;
    if (d33_line && !seg_in.empty()) {
        std::string b;
        for (int32_t x : seg_in) b += fmt("%s%d", b.empty() ? "" : ", ", (int)x);
        RAD_INFO("follower: segment set (tp8 loop D33): %zu declared boundaries inside W(%d,%d) (%s); fn4 pp_seg_set starts at %d "
                 "(RADIANCE_PP_SEG_SET; 0 = all, n + 64 x s = every s-th then the first n)%s", seg_in.size(), cfg_.pp_cut_h,
                 cfg_.pp_cut_t, b.c_str(), segset_start,
                 lump_at != INT32_MAX ? fmt("; gaps past layer %d (the old 15-boundary cap's last) counted apart", (int)lump_at).c_str()
                                      : "");
    }
    auto d33_print = [&](const char* when) {
        if (!d33_line || seg_in.empty()) return;
        RAD_INFO("follower: segment set %s (pp_seg_set now %d, tp8 loop D33): %lld split passes in %lld segments (%.2f a pass); "
                 "%lld gaps past layer %d with %lld other passes run in them", when, segset_now(), (long long)d33_passes,
                 (long long)d33_parts, d33_passes > 0 ? (double)d33_parts / (double)d33_passes : 0.0, (long long)d33_gaps_past,
                 lump_at != INT32_MAX ? (int)lump_at : -1, (long long)d33_between_past);
    };
    int64_t res_n = 0, res_frame = 0, res_time = 0;
    uint64_t res_ns = 0;
    auto reserve_line = [&](const char* when) {
        if (fol_reserve > 0 || res_n > 0)
            RAD_INFO("follower: body reserve %s (RADIANCE_PP_FOL_RESERVE=%d, now %d, tp8 loop IDEAS #9): %lld BG bodies held their "
                     "layers L..%d, %lld released by another BG lane's frame, %lld by the %llu-ms limit; held %.1f ms in all (%.1f "
                     "a body)", when, fol_reserve, reserve_now(), (long long)res_n, cfg_.pp_cut_t - 1, (long long)res_frame,
                     (long long)res_time, (unsigned long long)(fol_reserve_ns / 1000000ull), (double)res_ns / 1e6,
                     res_n > 0 ? (double)res_ns / 1e6 / (double)res_n : 0.0);
    };
    int64_t fo_waited = 0, fo_jumped = 0, fo_passed = 0;
    /* D15: every run frame carries the leader's whole switch-request table; a frame whose table differs from the one that
     * arrived before it changes a switch here (fn4::follow) and so keeps its place, and nothing passes it (its lane, step) */
    std::vector<uint8_t> fo_req;
    std::set<int64_t> fo_chg;
    std::map<int64_t, uint64_t> fo_arr;   /* bit 4: a run frame's arrival time (its lane, step) */
    int64_t fo_graced = 0;
    auto fo_key = [](const StepHdr& hh) -> int64_t { return ((int64_t)hh.lane << 32) | (uint32_t)hh.step; };
    auto note_arrival = [&](const net::Msg& mm) {
        if (!fol_order || mm.h.kind != net::kStep) return;
        StepHdr hh;
        if (mm.body.size() < sizeof hh) return;
        std::memcpy(&hh, mm.body.data(), sizeof hh);
        if (!hh.run) return;
        const size_t nb = sizeof hh.fn4_n + sizeof hh.fn4_v;
        std::vector<uint8_t> t(nb);
        std::memcpy(t.data(), hh.fn4_n, sizeof hh.fn4_n);
        std::memcpy(t.data() + sizeof hh.fn4_n, hh.fn4_v, sizeof hh.fn4_v);
        if (fo_req.empty() || fo_req != t) fo_chg.insert(fo_key(hh));
        fo_req.swap(t);
        if (fol_order & 4) fo_arr[fo_key(hh)] = rad_mono_ns();
    };
    auto is_chg = [&](const StepHdr& hh) -> bool { return hh.run && fo_chg.count(fo_key(hh)) != 0; };
    auto x1_landed = [&](const net::Msg& mm) -> bool {
        StepHdr hh;
        if (mm.body.size() < sizeof hh) return true;
        std::memcpy(&hh, mm.body.data(), sizeof hh);
        if (!((hh.flags & 2) || (fol_order & 1)) || !hh.run || hh.lane < 0 || hh.lane >= n_lanes_ || hh.lane >= RAD_PP_MAX_LANES)
            return true;
        const RadPpRing* x1 = pp_recv_[hh.lane * RAD_PP_N_RINGS + RAD_PP_X1];
        return !x1 || (int64_t)__atomic_load_n(&x1->landed, __ATOMIC_ACQUIRE) > x1_runs[hh.lane];
    };
    std::deque<net::Msg> held;   /* frames that wait for the split pass to end (and every frame behind them) */
    /* A frame other than a step's: the leader's switch ask, its KV-copy check. */
    auto other_frame = [&](net::Msg& m) -> int {
        if (m.h.kind == net::kFn4Ask) {
            /* The leader's ask (fn4::set_peer_check): this node's own verdict, with its reason. */
            const std::string body(m.body.begin(), m.body.end());
            const size_t tab = body.find('\t');
            std::string err;
            int verdict = -1;
            if (tab == std::string::npos) err = "a malformed ask";
            else verdict = fn4::check_node(body.substr(0, tab), std::atoi(body.c_str() + tab + 1), &err);
            if (pp_link_->send(net::kFn4Ans, m.h.seq, (uint64_t)(int64_t)verdict, err.data(), (int64_t)err.size()) < 0)
                return fail_loop(RAD_E_IO);
            return RAD_OK;
        }
        if (m.h.kind == net::kKvCheck) {   /* tp8 S6 (debug): the leader's CRCs after its last trunk step */
            if (pp_kv_check_recv(m.body, m.h.seq, m.h.aux) < 0) return fail_loop(RAD_E_STATE);
            return RAD_OK;
        }
        if (m.h.kind == net::kTier) {   /* tp8 loop P85 (lever HKT): the leader's host KV tier copy, run here at receipt */
            if (const int ts = pp_tier_apply(m.body, m.h.seq); ts < 0) {
                pp_link_->fail(fmt("the follower could not run host KV tier frame %llu", (unsigned long long)m.h.seq));
                return fail_loop(ts);
            }
            return RAD_OK;
        }
        pp_link_->fail(fmt("the follower got a %s frame while serving", net::frame_name(m.h.kind)));
        return fail_loop(RAD_E_IO);
    };
    /* A step frame: replay its build into its lane's builder and, with `run`, issue its pass -- whole, or (`may_split`, a
     * pass of >= seg_rows rows, boundaries declared) in segments with other lanes' passes between them. */
    std::function<int(net::Msg&, bool)> step_frame = [&](net::Msg& m, bool may_split) -> int {
        int st = RAD_OK;
        StepHdr h;
        BatchBuilder::Wire w;
        if (m.body.size() < sizeof h) { pp_link_->fail("a step frame shorter than its header"); return fail_loop(RAD_E_IO); }
        std::memcpy(&h, m.body.data(), sizeof h);
        const size_t psk_bytes = (size_t)std::max(0, h.psk_n) * 3 * sizeof(int32_t);
        const size_t clr_bytes = (size_t)std::max(0, h.n_clears) * 2 * sizeof(int32_t);
        const size_t ck_bytes = (size_t)std::max(0, h.n_ck) * sizeof(int32_t);
        if (h.magic != kStepMagic || h.psk_n < 0 || h.n_fn4 < 0 || h.n_fn4 > kMaxFn4 || h.n_clears < 0 ||
            h.n_clears > kMaxClears || h.n_ck < 0 ||
            m.body.size() < sizeof h + psk_bytes + clr_bytes + ck_bytes + sizeof w) {
            pp_link_->fail(fmt("step frame %llu: a damaged header", (unsigned long long)m.h.seq));
            return fail_loop(RAD_E_IO);
        }
        const uint8_t* q = m.body.data() + sizeof h;
        ahead.resize((size_t)h.psk_n);
        rows.resize((size_t)h.psk_n);
        flags.resize((size_t)h.psk_n);
        if (h.psk_n > 0) {
            std::memcpy(ahead.data(), q, (size_t)h.psk_n * 4); q += (size_t)h.psk_n * 4;
            std::memcpy(rows.data(), q, (size_t)h.psk_n * 4);  q += (size_t)h.psk_n * 4;
            std::memcpy(flags.data(), q, (size_t)h.psk_n * 4); q += (size_t)h.psk_n * 4;
        }
        clears.resize((size_t)h.n_clears * 2);
        if (h.n_clears > 0) { std::memcpy(clears.data(), q, clr_bytes); q += clr_bytes; }
        ckw.resize((size_t)h.n_ck);
        if (h.n_ck > 0) { std::memcpy(ckw.data(), q, ck_bytes); q += ck_bytes; }
        std::memcpy(&w, q, sizeof w);
        q += sizeof w;
        const int64_t span_bytes = (int64_t)(m.body.size() - (size_t)(q - m.body.data()));
        if (h.lane < 0 || h.lane >= n_lanes_) {
            pp_link_->fail(fmt("step frame %llu names lane %d of %d", (unsigned long long)m.h.seq, h.lane, n_lanes_));
            return fail_loop(RAD_E_IO);
        }
        /* tp8 S5: the lane's own builder and slab; its rings for the pass */
        Scheduler& ls = sched_of(h.lane);
        const RadBatch* b = ls.wire_replay(w, (const char*)q, span_bytes, h.run != 0);
        if (!b) {
            pp_link_->fail(fmt("the follower could not replay step %d", h.step));
            return fail_loop(RAD_E_STATE);
        }
        ++builds;
        if (!h.run) return RAD_OK;
        if (!fo_chg.empty()) fo_chg.erase(fo_key(h));   /* tp8 loop D15: a switch change is applied below */
        if (!fo_arr.empty()) fo_arr.erase(fo_key(h));
        if (h.lane < RAD_PP_MAX_LANES) ++x1_runs[h.lane];   /* tp8 dev D10 round 2: this pass takes its lane's next X1 */
        /* Review F4: the state slots the leader zeroed before this step (a fresh sequence's), zeroed
         * here on this node's own groups, as Engine::clear_fresh_states does on the leader. */
        for (int k = 0; k < h.n_clears; ++k) {
            const int32_t grp = clears[(size_t)k * 2], slot = clears[(size_t)k * 2 + 1];
            for (auto& rk : ranks_) {
                const KVGroupPlan* gp = rk->kv.plan(grp);
                if (!gp || !gp->stateful()) continue;
                const int64_t bytes = gp->layer_bytes_per_state();
                for (int64_t l = 0; l < gp->n_layers; ++l)
                    if (void* p = rk->kv.state_ptr(grp, (int32_t)l, slot))
                        rad_memset_async(p, 0, bytes, rk->ctx.stream());
            }
        }
        /* Review F2 / F3: the switch requests the leader applied since the last step -- only those
         * that act on this node's passes or placement; a value this node refuses (a lever it does not
         * declare: the drafter's, an Engram lever on a node without Engram layers) is skipped and named,
         * never a failure. */
        if (h.n_fn4 > 0) {
            std::vector<std::string> skipped;
            const int asked = fn4::follow(h.fn4_n, h.fn4_v, std::min(h.n_fn4, (int)fn4::kSwitches), pp_fn4_taken_,
                                          &skipped);
            for (const std::string& sk : skipped)
                RAD_WARN("follower: the leader's switch request %s -- not taken on this node, which keeps its "
                         "own value; the pipeline goes on", sk.c_str());
            if (asked > 0) {
                int sw[fn4::kSwitches];
                if (fn4::apply_pending(h.step, sw)) fn4_apply_changes(sw);
            }
            if (asked > 0 || !skipped.empty()) pp_send_fn4_state();
        }
        /* The leader's PSK plan for this pass, handed to the plugin as psk_release does. */
        int32_t end = INT32_MAX;
        if (h.psk_valid) {
            const int l = fn4::psk_plan(h.step, h.psk_dec, h.psk_n, ahead.data(), rows.data(), flags.data());
            if (l >= 0) end = l;
        }
        for (auto& r : ranks_) r->stager.set_layer_end(end);
        /* Lever PRB: enter the prompt-resident body before a long prompt's first body pass (every rank parked). */
        if (prb_mode_) {
            if (const int pr = prb_follow(b, end, (h.flags & 4096) != 0); pr < 0) {
                pp_link_->fail(fmt("the follower's lever PRB failed at step %d: %s", h.step, rad_strerror(pr)));
                return fail_loop(pr);
            }
        }
        /* tp8 S6: the prefix hits' restores into this node's state groups and window pages, before the
         * pass, as the leader's step loop does on its own */
        if (h.n_ck > 0 && (st = pp_ck_apply(ckw.data(), h.n_ck, false)) < 0) {
            pp_link_->fail(fmt("the follower could not restore step %d's checkpoints: %s", h.step, rad_strerror(st)));
            return fail_loop(st);
        }
        /* the saves behind the pass need the frame's words after a pass between segments reused the scratch */
        const std::vector<int32_t> ck_keep = h.n_ck > 0 ? ckw : std::vector<int32_t>{};
        /* tp8 loop P28: a band pass (frame flags bit 2) starts at h + k on this node */
        const int band = (h.flags & 4) ? pp_band_k() : 0;
        if ((h.flags & 4) && band <= 0) {
            pp_link_->fail(fmt("step %d: the leader ran a band pass, but this node's plugin declared no band "
                               "(RADIANCE_DS41_PP_BAND on both nodes)", h.step));
            return fail_loop(RAD_E_STATE);
        }
        const int pass_h = cfg_.pp_cut_h + band;
        /* tp8 loop D39: a tail band pass (frame flags bit 3) ends at t - j on this node (the plugin then stores the band
         * layers' own KV / window rows from what it holds) */
        const int tband = (h.flags & 8) ? pp_tail_band_k() : 0;
        if ((h.flags & 8) && (tband <= 0 || band > 0)) {
            pp_link_->fail(fmt("step %d: the leader ran a tail band pass, but %s", h.step,
                               band > 0 ? "the frame is a (head) band pass's too" : "this node's plugin declared no tail band"));
            return fail_loop(RAD_E_STATE);
        }
        const int pass_t = cfg_.pp_cut_t - tband;
        /* tp8 loop P41: a reverse pass (frame flags bit 5) starts at the band layer l = h - 1 on this node (never beside a band
         * / tail band word: the plugin declares the reverse band only without them) */
        const int rband = (h.flags & 32) ? pp_rband_l() : 0;
        if ((h.flags & 32) && (rband <= 0 || rband != cfg_.pp_cut_h - 1 || band > 0 || tband > 0)) {
            pp_link_->fail(fmt("step %d: the leader ran a reverse (head band) pass, but %s", h.step,
                               rband <= 0 ? "this node's plugin declared no reverse band (RADIANCE_DS41_PP_RBAND=1 on both nodes)"
                               : rband != cfg_.pp_cut_h - 1 ? "its declared layer is not h - 1"
                                                           : "the frame is a band / tail band pass's too"));
            return fail_loop(RAD_E_STATE);
        }
        const int pass_h0 = rband > 0 ? rband : pass_h;
        /* tp8 loop P41 step 5: X1 in the keys form (frame flags bit 6; only beside a declared reverse band, never on a reverse pass) */
        const int rkeys = (h.flags & 64) ? 1 : 0;
        if ((h.flags & 64) && (pp_rband_l() <= 0 || rband > 0)) {
            pp_link_->fail(fmt("step %d: the leader asked for X1's keys form, but %s", h.step,
                               rband > 0 ? "the frame is a reverse pass's too" : "this node's plugin declared no reverse band"));
            return fail_loop(RAD_E_STATE);
        }
        /* tp8 dev M4: the pass's parts -- [h, t) whole, or its segments at the declared boundaries */
        std::vector<std::pair<int, int>> parts;
        /* tp8 loop P58 (lever CDP): a BG lane's step of a lone cold prompt's chunks (frame bit 128, the leader's fn4 pp_cold_bg 1)
         * runs whole, as the decode lane's step it stands in for */
        const bool cold_bg = (h.flags & 128) != 0;
        const bool split = may_split && !segs.empty() && b->n_tok >= seg_rows && !cold_bg &&
                           (seg_prefill || b->phase == RAD_PHASE_MIXED || b->n_tok_decode > 0 || (seg_bg >= 0 && h.lane >= seg_bg) ||
                            (h.flags & 16));   /* tp8 MERGE bit 32: a relay lane's BG step, segmented as a BG lane's (header bit 16 here) */
        if (cold_bg && cold_bg_n++ == 0)
            RAD_INFO("follower: lever CDP (tp8 loop P58): step %d of BG lane %d carries a lone cold prompt's chunk (%d rows): it runs "
                     "whole, as a decode lane's step (the first such step of the run)", h.step, h.lane, (int)b->n_tok);
        /* Lever FEL (tp8 loop R113, prb_pie.h): the prompt's last pass (PRB holds the body; the leader's keep bit is clear on this
         * prompt-only pass) that would run whole and unarmed runs as [h, L) + [L, t), L = PRB's body end, with PRB's leave issued
         * between the two (below), so the cone segment reads its victims (and, with the fill, its other pooled units) from the
         * card as their copies land in layer order instead of in place */
        const int fel_m = prb_mode_ && prb_on_ && prb_exit_now_ ? fel_now() : 0;
        bool fel = false;
        bool fel_cone_arm = false;   /* lever FRL + 2048 (tp8 loop R114): the cone segment of an armed last pass keeps its stager */
        if (fel_m > 0) {
            const bool lone = b->phase == RAD_PHASE_PREFILL && b->n_tok_decode == 0;
            /* would fol_arena_step arm the stager for this lone pass run whole (lever FAL bit 2)? then it runs as before, unless
             * kFelArmed (it then runs unarmed: its stage flag below is off) */
            const bool armed = lone && fol_would_arm(b);
            fel_cone_arm = armed && (fel_m & kFelConeArm) != 0;
            const int L = (int)prb_layers_;
            const bool declared = std::find(segs.begin(), segs.end(), (int32_t)L) != segs.end();
            fel = fel_splits(fel_m, prb_on_, prb_exit_now_, lone, split, armed, declared, pass_h0, L, pass_t);
            if (!fel && fel_skip_n_++ < 8)
                RAD_INFO("lever FEL: step %d is the prompt's last pass here but runs as before (%s)", h.step,
                         !lone ? "not a lone prompt pass" : split ? "already in segments"
                         : armed && !(fel_m & kFelArmed) ? "the prefill stager is armed for it (pp_prb_x bit 256 / mode 3 takes it)"
                         : !declared ? fmt("layer %d is not a declared segment boundary (RADIANCE_PP_SEG_LAYERS)", L).c_str()
                                     : "the body end is not inside this pass");
        }
        /* lever FLH (tp8 loop R115, pp_prb_x + 4096): this FEL / FRL pass's unarmed segments hold the link around their
         * collectives (read once a pass, as FEL's mode) */
        const bool flh_pass = fel && flh_hold(fn4::pp_prb_x(), true, false);
        /* Lever BVD (tp8 loop P170 step 2, pp_prb_x + 16777216): a FEL / FRL last pass that is a tail band pass (it ends at
         * pass_t = t - j) leaves the band layers' victims to the leave behind the pass (read once a pass, as FEL's mode); not with
         * FEL's cone fill (that leave is the fill's) */
        bvd_t_ = fel && tband > 0 && pass_t < cfg_.pp_cut_t && !(fel_m & kFelFill) && bvd_on(true, fn4::pp_prb_x()) ? pass_t : INT32_MAX;
        if (fel) {
            /* lever FRL (tp8 loop R114, pp_prb_x + 1024): the body cut at its declared boundaries, a partial leave behind each */
            for (const auto& pp : fel_parts(fel_m, pass_h0, (int)prb_layers_, pass_t, segs)) parts.push_back(pp);
        } else if (split) {
            /* tp8 loop D33: the set's boundaries (0 = every declared one: the program before D33) */
            const int sv = segset_now();
            const std::vector<int32_t> pick =
                segset_pick(sv, seg_bg >= 0 && h.lane >= seg_bg && b->n_tok_decode == 0 ? reserve_now() : 0);
            int a = pass_h0;
            for (int32_t x : pick) {
                if (x <= a || x >= pass_t) continue;
                parts.emplace_back(a, x);
                a = x;
            }
            parts.emplace_back(a, pass_t);
            ++d33_passes;
            d33_parts += (int64_t)parts.size();
            if ((d33_line || sv != 0) && sv != d33_last) {
                std::string bs;
                for (size_t k = 1; k < parts.size(); ++k) bs += fmt("%s%d", bs.empty() ? "" : ", ", parts[k].first);
                RAD_INFO("follower: pp_seg_set %d (tp8 loop D33): a split pass of W(%d,%d) now ends its segments at %s (%zu segments)",
                         sv, pass_h, cfg_.pp_cut_t, bs.empty() ? "none" : bs.c_str(), parts.size());
                d33_last = sv;
            }
        } else {
            parts.emplace_back(pass_h0, pass_t);
        }
        const int lane = h.lane, sstep = h.step;
        /* between two segments: the frames that have arrived (no wait on a card past the segment's run; a host test's
         * RADIANCE_PP_SEG_TEST_WAIT_MS) */
        /* tp8 loop D171 (lever FSB + 128): the swaps owed to the gap after a segment, one right before EACH other pass issued in it
         * (every rank parked there; each up to the budget, of the next segment's units still pooled); `due` is cleared when the next
         * segment goes out, so a gap with no pass swaps nothing */
        struct FsbGap { int64_t budget = 0; int32_t h = 0, done = 0, l0 = 0, l1 = 0; bool due = false; int passes = 0; } fsb_gap;
        auto fsb_gap_swap = [&]() -> int {
            if (!fsb_gap.due) return RAD_OK;
            ++fsb_gap.passes;
            if (const int fi = fsb_issue(fsb_gap.h, fsb_gap.done, fsb_gap.l0, fsb_gap.l1, fsb_gap.budget); fi < 0) {
                pp_link_->fail(fmt("the follower's lever FSB failed at a gap pass: %s", rad_strerror(fi)));
                return fail_loop(fi);
            }
            return RAD_OK;
        };
        auto between = [&](RadEvent done_ev) -> int {
            const uint64_t t0 = rad_mono_ns();
            /* tp8 loop D15 bit 2: the lanes with a frame held (its lane's later frames stay behind it) and whether a held
             * frame carries a switch request (then every later frame stays behind it); a frame held before this pass's
             * segments that may pass now (a decode frame of a lane with nothing held before it) waits for its X1 below */
            uint32_t held_lanes = 0;
            bool held_fn4 = false;
            bool fo_in_grace = false;   /* bit 4: this gap is held back for a frame's X1 (counted once) */
            auto lane_bit = [](const StepHdr& hh) -> uint32_t {
                return hh.lane >= 0 && hh.lane < 32 ? 1u << hh.lane : ~0u;
            };
            auto note_held = [&](const net::Msg& mm) {
                StepHdr hh;
                if (mm.body.size() < sizeof hh) { held_fn4 = true; return; }
                std::memcpy(&hh, mm.body.data(), sizeof hh);
                held_lanes |= lane_bit(hh);
                if (is_chg(hh)) held_fn4 = true;
            };
            /* bit 2: may a frame that is not a keeper pass the held ones */
            auto may_pass = [&](const StepHdr& hh) -> bool {
                return !(held_lanes & lane_bit(hh)) && !held_fn4 && !is_chg(hh) && hh.n_clears == 0 && hh.n_ck == 0;
            };
            /* D15: with the switch on, a frame that changes a switch keeps its place too (the frames waiting for their
             * X1 that came before it run before it, every later one after it) */
            auto keeps_place = [&](const net::Msg& mm, const StepHdr& hh) -> bool {
                return mm.body.size() < sizeof hh || ((hh.flags & 1) && hh.run) || hh.lane == lane ||
                       (fol_order && is_chg(hh));
            };
            if (fol_order & 2) {
                for (size_t i = 0; i < held.size();) {
                    StepHdr hh;
                    const bool hdr = held[i].body.size() >= sizeof hh;
                    if (hdr) std::memcpy(&hh, held[i].body.data(), sizeof hh);
                    if (hdr && !keeps_place(held[i], hh) && may_pass(hh)) {
                        if (hh.run) ++fo_passed;
                        ia_pend.push_back(std::move(held[i]));
                        held.erase(held.begin() + (std::ptrdiff_t)i);
                        continue;
                    }
                    note_held(held[i]);
                    ++i;
                }
            }
            /* the frames waiting for their X1: D10's in their order; bit 1 -- each once its X1 has landed, a lane's own in
             * their order, none past a waiting switch request */
            auto issue_pend = [&]() -> int {
                uint32_t blocked = 0;
                for (size_t i = 0; i < ia_pend.size();) {
                    StepHdr hp;
                    if (ia_pend[i].body.size() < sizeof hp) break;
                    std::memcpy(&hp, ia_pend[i].body.data(), sizeof hp);
                    const uint32_t lb = lane_bit(hp);
                    if (i > 0 && (!(fol_order & 1) || is_chg(hp))) break;
                    if (!(blocked & lb) && x1_landed(ia_pend[i])) {
                        if (i > 0) ++fo_jumped;
                        net::Msg mp = std::move(ia_pend[i]);
                        ia_pend.erase(ia_pend.begin() + (std::ptrdiff_t)i);
                        if (hp.run) if (const int fz = fsb_gap_swap(); fz < 0) return fz;   /* lever FSB + 128 (D171) */
                        if (const int fs = step_frame(mp, false); fs < 0) return fs;
                        if (hp.run) { ++seg_between; ++steps; }
                        continue;
                    }
                    blocked |= lb;
                    if (is_chg(hp) || !(fol_order & 1)) break;
                    ++i;
                }
                return RAD_OK;
            };
            for (;;) {
                /* tp8 dev D10 round 2: the frames issued ahead whose X1 has landed (and the decode frames behind them);
                 * tp8 loop D15 bit 1: every waiting frame whose X1 has landed */
                if (const int ps = issue_pend(); ps < 0) return ps;
                const bool dev_done = !done_ev || rad_event_query(done_ev) != 0;
                const bool waited = (rad_mono_ns() - t0) / 1000000ull >= (uint64_t)seg_wait_ms;
                net::Msg m2;
                const int rs = pp_link_->recv(&m2, 0);
                if (rs == RAD_E_NOTFOUND) {
                    /* tp8 loop D15 bit 4: a waiting frame that arrived less than the grace ago keeps the next segment back */
                    bool grace = false;
                    if ((fol_order & 4) && dev_done && waited && !ia_pend.empty()) {
                        const uint64_t now = rad_mono_ns();
                        for (const net::Msg& mp : ia_pend) {
                            StepHdr hp;
                            if (mp.body.size() < sizeof hp) continue;
                            std::memcpy(&hp, mp.body.data(), sizeof hp);
                            const auto it = fo_arr.find(fo_key(hp));
                            if (hp.run && it != fo_arr.end() && now - it->second < fo_grace_ns) { grace = true; break; }
                        }
                        if (grace && !fo_in_grace) { fo_in_grace = true; ++fo_graced; }
                    }
                    if (dev_done && waited && !grace) { fo_in_grace = false; return RAD_OK; }
                    fn4::nap_us(50);   /* tp8 loop D61: a spin of 50 us under host_spin site 8 */
                    continue;
                }
                if (rs < 0) {
                    if (pp_link_->peer_stopped()) return 1;   /* the leader stopped: the main loop's clean stop */
                    RAD_ERR("follower: the link to the leader is down: %s", pp_link_->why().c_str());
                    return fail_loop(RAD_E_IO);
                }
                if (m2.h.kind != net::kStep) {
                    if (const int os = other_frame(m2); os < 0) return os;
                    continue;
                }
                note_arrival(m2);
                StepHdr h2;
                if (m2.body.size() >= sizeof h2) std::memcpy(&h2, m2.body.data(), sizeof h2);
                /* a step that keeps its place (prompt rows, a lent piece) and every frame behind it wait for the split pass;
                 * a decode step runs its whole pass now; a build without a pass is replayed here (tp8 loop D15 bit 2: a
                 * decode frame passes the held ones when nothing of its lane is held) */
                const bool keeps = keeps_place(m2, h2);
                bool hold = keeps || !held.empty();
                if (hold && !keeps && (fol_order & 2) && may_pass(h2)) {
                    hold = false;
                    if (h2.run) ++fo_passed;
                }
                if (hold) {
                    if (h2.run) ++seg_held;
                    if (fol_order & 2) note_held(m2);
                    held.push_back(std::move(m2));
                    continue;
                }
                bool wait = !x1_landed(m2);   /* tp8 dev D10 round 2: its X1 is not here yet */
                if (fol_order & 1) {
                    /* tp8 loop D15 bit 1: behind a waiting frame of its lane or a waiting switch request too */
                    for (const net::Msg& mp : ia_pend) {
                        StepHdr hp;
                        if (mp.body.size() < sizeof hp) { wait = true; break; }
                        std::memcpy(&hp, mp.body.data(), sizeof hp);
                        if (hp.lane == h2.lane || is_chg(hp)) { wait = true; break; }
                    }
                    if (is_chg(h2) && !ia_pend.empty()) wait = true;
                } else if (!ia_pend.empty()) {
                    wait = true;
                }
                if (wait) {
                    if (h2.flags & 2) { if (ia_pend.empty()) ++ia_deferred; }
                    else if ((fol_order & 1) && h2.run) ++fo_waited;
                    ia_pend.push_back(std::move(m2));
                    continue;
                }
                if (h2.run) if (const int fz = fsb_gap_swap(); fz < 0) return fz;   /* lever FSB + 128 (D171) */
                if (const int fs = step_frame(m2, false); fs < 0) return fs;
                if (h2.run) { ++seg_between; ++steps; }
            }
        };
        /* tp8 loop P22: a lone prefill pass is timed (its parts together); any other run pass ends the open prompt.
         * tp8 loop P22b: a split one (a BG newcomer's body in segments, other lanes' passes between them) by its segments,
         * on its own record -- the passes between neither end nor join the open prompt */
        const bool pfl = pff && b->phase == RAD_PHASE_PREFILL && b->n_seq == 1;
        /* (a split prefill pass of several prompts too: a batched BG step, RADIANCE_PP_BG_ROOM / pp_bg_room) */
        const bool pfs = pff && split && b->phase == RAD_PHASE_PREFILL && b->n_seq >= 1 && !pff->seg_open;
        const int64_t pfs_between0 = seg_between;
        if (pff && !pfl) pff->close();
        if (pfs)
            pff->seg_begin(b->n_tok, b->max_ctx_len == 0, lane, h.psk_valid && h.psk_n > 0 ? ahead[0] : INT32_MIN,
                           pp_recv_[lane * RAD_PP_N_RINGS + RAD_PP_X1], b->n_seq);
        else if (pfl)
            pff->begin(b->n_tok, b->max_ctx_len == 0, lane, h.psk_valid && h.psk_n > 0 ? ahead[0] : INT32_MIN);
        /* tp8 loop D45 (RADIANCE_PP_NODE_IDLE=2): a BG lane's frame in pass on this node -- its parts and every pass run between
         * them count to the stretch with a BG step in flight, until this frame's handling returns */
        struct NiBg {
            PpNodeIdle* n;
            NiBg(PpNodeIdle* p, bool on) : n(p && on && p->split ? p : nullptr) { if (n) ++n->bg_depth; }
            ~NiBg() { if (n) --n->bg_depth; }
        } ni_bg(pp_ni_, seg_bg >= 0 && lane >= seg_bg && !cold_bg);   /* tp8 loop P58: a lone cold prompt's chunk is no BG work */
        /* tp8 loop D154 (lever FSA, fn4 stage_noyield + 8, read once a split pass): a lone prefill pass run in segments under
         * RADIANCE_PP_FOL_ARENA=3 is one split pass for the stager (fol_arena_step arms each segment at lever SA's place where
         * its level allows); 0 = today: its segments read their pooled experts in place */
        /* tp8 loop D160 (lever FS1, stage_noyield + 32 with FSA): only a split pass of ONE prompt arms; one of 2+ prompts runs
         * unarmed as today (counted for FSA's line) */
        const int fsa_sw_v = fn4::stage_noyield();
        const bool fsa_case = (fola_ & 3) == 3 && split && parts.size() > 1 && b->phase == RAD_PHASE_PREFILL && b->n_tok_decode == 0 &&
                              fn4::stage_noyield_fsa(fsa_sw_v);
        if (fsa_case && !fn4::stage_noyield_fsa_takes(fsa_sw_v, b->n_seq)) ++fsa_multi_unarmed_;
        /* tp8 loop D186 (lever FSW, stage_noyield + 256 with FSK): only a body whose X1 has not landed now, right before its first
         * segment goes out (this pass's payload is its lane's x1_runs-th: the frame build counted it), arms; one whose X1 is in runs
         * unarmed, as without FSA */
        bool fsw_off = false;
        if (fsa_case && fn4::stage_noyield_fsa_takes(fsa_sw_v, b->n_seq) && fn4::stage_noyield_fsw(fsa_sw_v) && lane >= 0 &&
            lane < n_lanes_ && lane < RAD_PP_MAX_LANES) {
            const RadPpRing* x1r = pp_recv_[lane * RAD_PP_N_RINGS + RAD_PP_X1];
            fsw_off = !x1r || (int64_t)__atomic_load_n(&x1r->landed, __ATOMIC_ACQUIRE) >= x1_runs[lane];
            ++(fsw_off ? fsw_unarmed_ : fsw_armed_);
        }
        const int64_t fsa_id = fsa_case && fn4::stage_noyield_fsa_takes(fsa_sw_v, b->n_seq) && !fsw_off ? ++fsa_seq_ : 0;
        /* tp8 loop D181 (lever FSK): while this body's segments run, its landed rows stamp units without becoming the newest recorded
         * step (its later layers keep picking what the last bodies routed); recorded after its last segment, below */
        const bool fsk_live = fsa_id > 0 && fn4::stage_noyield_fsk(fsa_sw_v) > 0;
        if (fsk_live) fsk_live_step_.store(sstep, std::memory_order_relaxed);
        /* tp8 loop D171 (lever FSB, fn4 pp_xo_skip + 8 x K, read once a split pass): a BG body of prompt rows only, run in segments,
         * no FSA / FEL, PRB holding no body -- behind each segment but the last, the next segment's pooled units are copied in
         * (fsb_issue) and published right before it goes out (fsb_publish_all); 0 = today */
        const int64_t fsb_units = split && !fel && parts.size() > 1 && fsa_id <= 0 && b->phase == RAD_PHASE_PREFILL &&
                                  b->n_tok_decode == 0 && prb_mode_ && !prb_on_ ? fn4::pp_xo_skip_fsb_units(fn4::pp_xo_skip()) : 0;
        const bool fsb_at_pass = fsb_units > 0 && fn4::pp_xo_skip_fsb_at_pass(fn4::pp_xo_skip());
        for (size_t k = 0; k < parts.size(); ++k) {
            if (k > 0 && fel && parts[k].first < (int)prb_layers_) {
                /* Lever FRL (tp8 loop R114): behind body segment k - 1 (issued), its layers' body units leave and the victims
                 * take their slots, lowest cone layer first; the copies are gated behind the segments issued so far */
                if (const int pr = prb_leave_part(parts[k - 1].first, parts[k - 1].second,
                                                  fmt("lever FRL: behind step %d's body segment [%d, %d)", sstep, parts[k - 1].first,
                                                      parts[k - 1].second).c_str()); pr < 0) {
                    pp_link_->fail(fmt("the follower's lever FRL failed at step %d: %s", sstep, rad_strerror(pr)));
                    return fail_loop(pr);
                }
            } else if (k > 0 && fel && bvd_t_ != INT32_MAX) {
                /* Lever BVD (tp8 loop P170 step 2): the last body segment's units leave as FRL's parts do -- the victims below the
                 * band, lowest layer first -- and the band victims' slots stay held; PRB's leave runs behind the pass (below) */
                if (const int pr = prb_leave_part(parts[k - 1].first, parts[k - 1].second,
                                                  fmt("lever BVD: behind step %d's last body segment [%d, %d) of a tail band pass ending at %d",
                                                      sstep, parts[k - 1].first, parts[k - 1].second, (int)bvd_t_).c_str()); pr < 0) {
                    pp_link_->fail(fmt("the follower's lever BVD failed at step %d: %s", sstep, rad_strerror(pr)));
                    return fail_loop(pr);
                }
                ++fel_n_;
                if (frl_pass_parts_ > 0) {   /* lever FRL's line: this pass's partial leaves (the last one BVD's) */
                    ++frl_acc_.passes;
                    RAD_INFO("lever FRL (pp_prb_x + 1024, tp8 loop R114): step %d's last pass ran in %zu segments; %lld partial leaves "
                             "behind its body segments restored %lld victims (%s) over all ranks before the final leave; so far %lld "
                             "passes, %lld parts, %lld body units dropped early, %lld victims back early (%s), %.1f ms of host issue",
                             sstep, parts.size(), (long long)frl_pass_parts_, (long long)frl_pass_back_,
                             humanb(frl_pass_bytes_).c_str(), (long long)frl_acc_.passes, (long long)frl_acc_.parts,
                             (long long)frl_acc_.dropped, (long long)frl_acc_.back, humanb(frl_acc_.bytes).c_str(), frl_acc_.ms);
                    frl_pass_parts_ = frl_pass_back_ = frl_pass_bytes_ = 0;
                }
            } else if (k > 0 && fel) {
                /* Lever FEL: no other frame between the two segments; PRB's leave (+ the cone fill) now, every rank parked with
                 * the body segment issued, so its copies are gated behind that segment's kernels */
                const int fill_step = (fel_m & kFelFill) ? sstep : -1;
                if (const int pr = prb_leave(fmt("lever FEL: between step %d's body [%d, %d) and cone [%d, %d) segments; %lld so far",
                                                 sstep, parts[0].first, parts[0].second, parts[1].first, parts[1].second,
                                                 (long long)fel_n_ + 1).c_str(), fill_step); pr < 0) {
                    pp_link_->fail(fmt("the follower's lever FEL failed at step %d: %s", sstep, rad_strerror(pr)));
                    return fail_loop(pr);
                }
                ++fel_n_;
                if (fill_step >= 0) {
                    ++fel_fill_n_;
                    tfl_tail_ = true;   /* the fill's pass is this one: the next frame (or an idle tick) may swap it back */
                }
                prb_exit_now_ = false;   /* left: nothing to do behind the pass */
                if (frl_pass_parts_ > 0) {   /* lever FRL: this pass's partial leaves (rank 0's line, the run's sums) */
                    ++frl_acc_.passes;
                    RAD_INFO("lever FRL (pp_prb_x + 1024, tp8 loop R114): step %d's last pass ran in %zu segments; %lld partial leaves "
                             "behind its body segments restored %lld victims (%s) over all ranks before the final leave; so far %lld "
                             "passes, %lld parts, %lld body units dropped early, %lld victims back early (%s), %.1f ms of host issue",
                             sstep, parts.size(), (long long)frl_pass_parts_, (long long)frl_pass_back_,
                             humanb(frl_pass_bytes_).c_str(), (long long)frl_acc_.passes, (long long)frl_acc_.parts,
                             (long long)frl_acc_.dropped, (long long)frl_acc_.back, humanb(frl_acc_.bytes).c_str(), frl_acc_.ms);
                    frl_pass_parts_ = frl_pass_back_ = frl_pass_bytes_ = 0;
                }
            } else if (k > 0) {
                /* the segment k - 1 - ahead must have run before segment k goes out (ahead 1: one queued behind the
                 * running one), the other lanes' frames issued meanwhile */
                const int64_t back = (int64_t)k - 1 - seg_ahead;
                const int64_t between0 = seg_between;   /* tp8 loop D33: the passes run at this gap */
                if (const int bs = between(back >= 0 ? seg_ev[back & 1] : nullptr); bs != 0) return bs;   /* < 0 failed, 1 stop */
                /* tp8 loop IDEAS #9: a BG body's reserve -- its parts from RADIANCE_PP_FOL_RESERVE on wait for another BG lane's
                 * frame (held behind this pass: it keeps its place) or the limit; every other frame runs between meanwhile */
                if (const int res_l = split && seg_bg >= 0 && lane >= seg_bg && b->n_tok_decode == 0 ? reserve_now() : 0;
                    res_l > 0 && parts[k].first == res_l) {
                    auto other_bg = [&]() -> bool {
                        for (const net::Msg& mm : held) {
                            StepHdr hh;
                            if (mm.body.size() < sizeof hh) continue;
                            std::memcpy(&hh, mm.body.data(), sizeof hh);
                            if (hh.run && (hh.flags & 1) && hh.lane >= seg_bg && hh.lane < n_lanes_ && hh.lane != lane) return true;
                        }
                        return false;
                    };
                    const uint64_t r0 = rad_mono_ns();
                    int how = 0;
                    for (;;) {
                        if (other_bg()) { how = 1; break; }
                        if (rad_mono_ns() - r0 >= fol_reserve_ns) { how = 2; break; }
                        if (const int bs = between(nullptr); bs != 0) return bs;   /* < 0 failed, 1 stop */
                        if (other_bg()) { how = 1; break; }
                        fn4::nap_us(100);   /* tp8 loop D61: a spin of 100 us under host_spin site 8 */
                    }
                    ++res_n;
                    if (how == 1) ++res_frame;
                    else ++res_time;
                    res_ns += rad_mono_ns() - r0;
                }
                if (parts[k].first > lump_at) {   /* tp8 loop D33: a gap inside the former end lump (a reserve's hold too) */
                    ++d33_gaps_past;
                    d33_between_past += seg_between - between0;
                }
                /* the pass between may have changed what this pass's issue reads */
                for (auto& r : ranks_) r->stager.set_layer_end(end);
            }
            /* tp8 loop R109 (lever FAL): this part's arena level (a pass between segments may have taken another); the stager
             * only for a lone prefill pass run whole */
            if (fola_ & 1) {
                /* lever FEL's two segments run unarmed (!fel); lever FSA's fsa_id is 0 for them (a FEL pass is not `split`) */
                /* lever FRL + 2048: an armed last pass's cone segment [L, t) arms as the whole pass would (its stager walks from L);
                 * tp8 loop D157's segment first layer reaches the stager only for an FSA segment (fsa_id > 0: never a FEL pass) */
                const bool stage = (fola_ & 2) && !split && (!fel || (fel_cone_arm && parts[k].first >= (int)prb_layers_)) &&
                                   b->phase == RAD_PHASE_PREFILL && b->n_tok_decode == 0;
                /* lever BRP (tp8 loop D172): a split pass that is no FSA segment may take a rung above the span's level (a FEL pass
                 * is not `split`) */
                if (const int fa = fol_arena_step(b, stage, fsa_id, k + 1 < parts.size(), parts[k].first, split && fsa_id <= 0);
                    fa < 0) {
                    pp_link_->fail(fmt("the follower could not set step %d's arena level: %s", sstep, rad_strerror(fa)));
                    return fail_loop(fa);
                }
            }
            /* Lever PTU (PREFILL TEAM 1126 build round 2, fn4 pp_prb_x bit 2): the arena step just above may have taken the loan
             * back from lent slots that held body units; while PRB holds the body (not the prompt's last pass), swap them in again
             * before this lone prefill pass is issued, so its stager finds them resident (START 44: 1.045 GiB a rank re-staged in
             * every body pass). Every rank parked. */
            if (prb_mode_ && prb_on_ && !prb_exit_now_ && !split && b->phase == RAD_PHASE_PREFILL && b->n_tok_decode == 0 &&
                (fn4::pp_prb_x() & 4)) {   /* bit 4: the follower's PTU (bit 2 is the leader's) */
                if (const int pt = prb_topup(); pt < 0) {
                    pp_link_->fail(fmt("the follower's lever PTU failed at step %d: %s", sstep, rad_strerror(pt)));
                    return fail_loop(pt);
                }
            }
            /* lever FLH (tp8 loop R115): the segment about to go out holds the link around its collectives unless the stager arms
             * it (Ctx::run_step drops the word for an armed pass, which holds anyway); every rank parked */
            if (flh_pass) {
                for (auto& r : ranks_) r->ctx.set_link_hold_next(true);
                ++flh_pass_parts_;
            }
            /* lever FSB (tp8 loop D171): what the gap copied in is published now, before this segment's issue reads it; + 128: a gap
             * that ran no pass swapped nothing */
            if (fsb_gap.due) {
                if (fsb_gap.passes == 0) ++fsb_nopass_;
                fsb_gap.due = false;
                fsb_gap.passes = 0;
            }
            if (k == 0 && fsp_unpub_) {   /* lever FSP (tp8 loop D176): the swap made before this pass, at its first segment */
                if (const int fp = fsb_publish_all(true); fp < 0) {
                    pp_link_->fail(fmt("the follower's lever FSP could not publish at step %d: %s", sstep, rad_strerror(fp)));
                    return fail_loop(fp);
                }
            }
            if (fsb_units > 0 && k > 0) {
                if (const int fp = fsb_publish_all(); fp < 0) {
                    pp_link_->fail(fmt("the follower's lever FSB could not publish at step %d: %s", sstep, rad_strerror(fp)));
                    return fail_loop(fp);
                }
            }
            issue_sched_.store(&ls, std::memory_order_release);
            if (split || fel) pp_set_pass(lane, RAD_PP_PART_SEG, parts[k].first, parts[k].second, band, 0, tband, rband, rkeys);
            else pp_set_pass(lane, RAD_PP_PART_WHOLE, 0, 0, band, 0, tband, rband, rkeys);
            issue_what_.store(kIssueFollower, std::memory_order_release);
            step_batch_.store(b, std::memory_order_release);
            if (pp_ni_) {
                pp_ni_->tag(split ? PpNodeIdle::kPartSeg : PpNodeIdle::kPartPass, b->phase, b->n_seq, b->n_tok);   /* tp8 loop D68 */
                pp_ni_->begin();              /* tp8 dev D8: the ranks are parked, rank 0's stream is this thread's */
            }
            if (pfs) pff->seg_a();            /* tp8 loop P22b */
            barrier_->arrive_and_wait();      /* release the ranks */
            barrier_->arrive_and_wait();      /* and wait for them */
            if (pfs) pff->seg_b();
            if (pp_ni_) pp_ni_->end();
            if (split) {
                ++seg_parts;
                if (rad_event_record(seg_ev[k & 1], ranks_[0]->ctx.stream()) < 0) {
                    RAD_ERR("follower: could not record step %d's segment event", sstep);
                    return fail_loop(RAD_E_DEVICE);
                }
            }
            st = step_status_.load(std::memory_order_acquire);
            if (st < 0) break;
            /* lever FSB (tp8 loop D171): behind this segment (issued, every rank parked), the next one's pooled units in */
            if (fsb_units > 0 && k + 1 < parts.size() && fsb_at_pass) {   /* + 128: before each pass in the gap, if any runs */
                fsb_gap.budget = fsb_units;
                fsb_gap.h = pass_h0;
                fsb_gap.done = parts[k].second;
                fsb_gap.l0 = parts[k + 1].first;
                fsb_gap.l1 = parts[k + 1].second;
                fsb_gap.due = true;
                fsb_gap.passes = 0;
            } else if (fsb_units > 0 && k + 1 < parts.size()) {
                if (const int fi = fsb_issue(pass_h0, parts[k].second, parts[k + 1].first, parts[k + 1].second, fsb_units); fi < 0) {
                    pp_link_->fail(fmt("the follower's lever FSB failed at step %d: %s", sstep, rad_strerror(fi)));
                    return fail_loop(fi);
                }
            }
        }
        pp_set_pass(lane, RAD_PP_PART_WHOLE);
        fsb_gap.due = false;   /* lever FSB + 128: no swap owed past the split pass */
        if (fsb_units > 0) {   /* lever FSB: nothing left unpublished past the split pass (a pass that stopped early) */
            if (const int fp = fsb_publish_all(); fp < 0) {
                pp_link_->fail(fmt("the follower's lever FSB could not publish at step %d: %s", sstep, rad_strerror(fp)));
                return fail_loop(fp);
            }
        }
        /* lever FSA (tp8 loop D154): nothing stays held past its split pass (its last segment retires everything; a pass that
         * stopped early leaves the ring here) */
        if (fsa_id > 0)
            for (auto& r : ranks_)
                if (r->stager.has_held()) {
                    (void)rad_dev_set(r->device);
                    r->stager.drop_held(r->ctx.stream(), false);
                }
        if (fsk_live) {   /* lever FSK (tp8 loop D181): the body is a recorded big step now (its rows still landing stamp as before) */
            fsk_live_step_.store(-1, std::memory_order_relaxed);
            if (b->n_tok >= ranks_[0]->stager.min_rows())
                for (auto& r : ranks_) r->stager.note_step(sstep);
        }
        if (split) ++seg_passes;
        if (pfs) pff->seg_end(seg_between - pfs_between0);
        if (pfl && !pfs) pff->end();
        else if (pff) pff->flush(false);
        /* tp8 dev D10 round 2: frames still waiting for their X1 go first after the split pass (they came before any held) */
        if (split && !ia_pend.empty()) {
            held.insert(held.begin(), std::make_move_iterator(ia_pend.begin()), std::make_move_iterator(ia_pend.end()));
            ia_pend.clear();
        }
        /* tp8 S5: busy from X1's arrival (rank 0 took it) to X2's publish (the host backend notes both) */
        if (pp_stamps_) {
            const RadPpRing* x1 = pp_recv_[lane * RAD_PP_N_RINGS + RAD_PP_X1];
            const RadPpRing* x2 = pp_send_[lane * RAD_PP_N_RINGS + RAD_PP_X2];
            if (x1 && x2 && x1->taken_ns && x2->ready_ns) pp_stamp("mid", lane, sstep, x1->taken_ns, x2->ready_ns);
        }
        st = step_status_.load(std::memory_order_acquire);
        if (st < 0) {
            RAD_ERR("follower step %d failed: %s -- the pipeline cannot continue", sstep, rad_strerror(st));
            pp_link_->fail(fmt("the follower's step %d failed: %s", sstep, rad_strerror(st)));
            return fail_loop(st);
        }
        /* tp8 S6: the step's checkpoint saves, behind its pass on every rank's stream (save_checkpoints) */
        if (!ck_keep.empty() && (st = pp_ck_apply(ck_keep.data(), (int32_t)ck_keep.size(), true)) < 0) {
            pp_link_->fail(fmt("the follower could not save step %d's checkpoints: %s", sstep, rad_strerror(st)));
            return fail_loop(st);
        }
        /* tp8 dev D9 (loop FINDINGS F15 answer 02:24): --profile-ops prints here during the run too, at the leader's step numbers
         * (every RADIANCE_PROFILE_EVERY, default 32: the same steps as the leader's lane loop), so the follower's table can be cut
         * to decode-only intervals as the leader's; it printed only at exit. The ranks are parked: the counters are host-side. */
        static const int prof_every = [] {
            const char* v = std::getenv("RADIANCE_PROFILE_EVERY");
            const int k = (v && *v) ? (int)std::strtol(v, nullptr, 10) : 32;
            return k > 0 ? k : 32;
        }();
        if (cfg_.profile_ops && sstep > 0 && (sstep % prof_every) == 0) {
            RAD_INFO("follower: --profile-ops tables after step %d (lane %d; RADIANCE_PROFILE_EVERY=%d, tp8 dev D9)", sstep, lane, prof_every);
            for (auto& rk : ranks_) rk->ctx.dump_profile();
        }
        /* lever FLH (tp8 loop R115): one line a pass that held (rank 0's holds; the ranks are parked) */
        if (flh_pass && flh_pass_parts_ > 0) {
            const int64_t h0 = ranks_.empty() ? 0 : ranks_[0]->ctx.link_holds_unarmed();
            ++flh_acc_passes_;
            flh_acc_parts_ += flh_pass_parts_;
            RAD_INFO("lever FLH (pp_prb_x + 4096, tp8 loop R115): step %d's last pass: %lld of its %zu segments went out with the "
                     "link hold for their collectives (an armed one holds anyway); rank 0 %lld unarmed holds this pass; so far %lld "
                     "passes, %lld segments", sstep, (long long)flh_pass_parts_, parts.size(), (long long)(h0 - flh_holds0_),
                     (long long)flh_acc_passes_, (long long)flh_acc_parts_);
            flh_holds0_ = h0;
            flh_pass_parts_ = 0;
        }
        /* Lever PRB: behind the prompt's pass through the cone, the body leaves and the cone's units come back (the ranks
         * are parked; the copies wait on an event behind the pass just issued). */
        if (prb_mode_ && prb_exit_now_ && bvd_t_ != INT32_MAX) {
            /* Lever BVD (tp8 loop P170 step 2): what this leave restores of the band layers (rank sums; the run's line) */
            int64_t bu = 0, bb = 0;
            for (auto& rp : ranks_)
                for (int32_t u : rp->prb_out)
                    if (rp->mover.prb_pooled(u) && rp->plan.units[(size_t)u].layer >= bvd_t_) {
                        ++bu;
                        bb += rp->mover.unit_bytes_of(u);
                    }
            ++bvd_acc_.passes;
            bvd_acc_.held += bvd_pass_held_;
            bvd_acc_.bytes += bvd_pass_bytes_;
            bvd_acc_.back += bu;
            bvd_acc_.back_bytes += bb;
            RAD_INFO("lever BVD (pp_prb_x + 16777216, tp8 loop P170): step %d is a tail band last pass ending at layer %d: its leaves held "
                     "%lld body units (%s) over all ranks for %lld band-layer victims (%s), restored by the leave behind the pass; so far "
                     "%lld passes, %lld units held, %lld band victims (%s)", sstep, (int)bvd_t_, (long long)bvd_pass_held_,
                     humanb(bvd_pass_bytes_).c_str(), (long long)bu, humanb(bb).c_str(), (long long)bvd_acc_.passes,
                     (long long)bvd_acc_.held, (long long)bvd_acc_.back, humanb(bvd_acc_.back_bytes).c_str());
        }
        bvd_pass_held_ = bvd_pass_bytes_ = 0;
        if (prb_mode_ && prb_exit_now_) {
            if (const int pr = prb_leave("behind the follower's last pass"); pr < 0) {
                pp_link_->fail(fmt("the follower's lever PRB failed behind step %d: %s", sstep, rad_strerror(pr)));
                return fail_loop(pr);
            }
        }
        bvd_t_ = INT32_MAX;   /* lever BVD: one pass's (no other leave reads it) */
        return RAD_OK;
    };
    while (!stopping_.load(std::memory_order_acquire)) {
        watch.progress();
        stuck_beat();   /* tp8 loop item 7 */
        if (debug_hang_k_ > 0) debug_hang_at(steps, "follower");
        if (pp_stop_requested()) {
            RAD_INFO("follower: stopping on a signal after %lld steps: the leader is told (kBye) and goes down "
                     "with it", (long long)steps);
            if (pp_ni_) pp_ni_->stop();
            if (pff) pff->stop();   /* tp8 loop P22 / P22b */
            loop_status_.store(RAD_OK, std::memory_order_release);
            stopping_.store(true, std::memory_order_release);
            if (barrier_) barrier_->abort();
            pp_close("the follower was stopped (SIGTERM / SIGINT)");
            return RAD_OK;
        }
        net::Msg m;
        if (!held.empty()) {   /* tp8 dev M4: the frames that waited for a split pass, in their order */
            m = std::move(held.front());
            held.pop_front();
        } else {
            int st = pp_link_->recv(&m, 200);
            if (st == RAD_E_NOTFOUND) {
                /* Lever FPIE (tp8 loop R113): no frame for 200 ms (no split pass waits: held is empty, every rank parked) --
                 * the idle stretch toward the follower's own idle entry, and the PRB swaps' copy line */
                if (prb_mode_ && pie_idle_now() > 0)   /* off (today): no tick */
                    if (const int pe = prb_idle_tick(rad_mono_ns()); pe < 0) {
                        pp_link_->fail(fmt("the follower's lever FPIE failed at its idle entry: %s", rad_strerror(pe)));
                        return fail_loop(pe);
                    }
                continue;
            }
            if (st < 0) {
                if (pp_link_->peer_stopped()) {
                    RAD_INFO("follower: the leader stopped (%s) after %lld steps; this node stops too",
                             pp_link_->why().c_str(), (long long)steps);
                    if (pp_ni_) pp_ni_->stop();
                    if (pff) pff->stop();   /* tp8 loop P22 / P22b */
                    loop_status_.store(RAD_OK, std::memory_order_release);
                    stopping_.store(true, std::memory_order_release);
                    if (barrier_) barrier_->abort();
                    if (!segs.empty())
                        RAD_INFO("follower: %lld passes ran in %lld segments, %lld other passes between their segments, "
                                 "%lld held in their place (tp8 dev M4)", (long long)seg_passes, (long long)seg_parts,
                                 (long long)seg_between, (long long)seg_held);
                    if (ia_deferred > 0)
                        RAD_INFO("follower: %lld frames issued ahead waited between a split pass's segments for their X1 "
                                 "(tp8 dev D10 round 2)", (long long)ia_deferred);
                    reserve_line("over the run");
                    fola_line("over the run");   /* tp8 loop R109 */
                    d33_print("over the run");
                    if (pp_ck_done_[0] + pp_ck_done_[1] > 0)   /* tp8 loop H1 */
                        RAD_INFO("follower: %lld checkpoint restore(s) and %lld save(s) mirrored from the leader's steps, %lld "
                                 "window block(s) in them (tp8 S6)", (long long)pp_ck_done_[0], (long long)pp_ck_done_[1],
                                 (long long)pp_ck_rows_);
                    if (pp_kv_tier_) pp_tier_fence_line();   /* tp8 loop P85 */
                    if (pp_kv_tier_)   /* tp8 loop P85 */
                        RAD_INFO("follower: host KV tier (lever HKT, tp8 loop P85): %lld write-back batch(es) of %lld entries and "
                                 "%lld restore chain(s) of %lld entries run from the leader's frames", (long long)pp_tier_frames_[0],
                                 (long long)pp_tier_jobs_[0], (long long)pp_tier_frames_[1], (long long)pp_tier_jobs_[1]);
                    if (fol_order && !segs.empty())
                        RAD_INFO("follower: frame order over the run (RADIANCE_PP_FOL_ORDER=%d, tp8 loop D15): %lld decode "
                                 "frames waited between segments for their X1, %lld went before an older waiting frame, %lld "
                                 "passed a held frame, %lld segment gaps held back for an X1 within the grace", fol_order,
                                 (long long)fo_waited, (long long)fo_jumped, (long long)fo_passed, (long long)fo_graced);
                    return RAD_OK;
                }
                RAD_ERR("follower: the link to the leader is down: %s", pp_link_->why().c_str());
                return fail_loop(RAD_E_IO);
            }
            note_arrival(m);   /* tp8 loop D15: a frame from the link (not one that waited) */
        }
        if (m.h.kind != net::kStep) {
            if (const int os = other_frame(m); os < 0) return os;
            /* Lever FPIE (tp8 loop R113): a heartbeat or another non-step frame is no work -- the idle stretch goes on */
            if (prb_mode_ && held.empty() && pie_idle_now() > 0)   /* off (today): no tick */
                if (const int pe = prb_idle_tick(rad_mono_ns()); pe < 0) {
                    pp_link_->fail(fmt("the follower's lever FPIE failed at its idle entry: %s", rad_strerror(pe)));
                    return fail_loop(pe);
                }
            continue;
        }
        pie_since_ = 0;   /* lever FPIE (tp8 loop R113): a step frame ends the idle stretch */
        StepHdr h0;
        const bool run = m.body.size() >= sizeof h0 && (std::memcpy(&h0, m.body.data(), sizeof h0), h0.run != 0);
        /* lever FSP (tp8 loop D176, fn4 pp_xo_skip + 256 x J): a BG lane's run frame with prompt rows reaches this idle follower (no
         * split pass in flight, every rank parked) before its X1 -- its first segment would spin on X1 with the link idle, so the
         * body's first kFspLayers layers' pooled units go in now, the coldest residents of its other layers out (fsb_pick), and the
         * pass publishes them at its first segment; 0 = today */
        if (run && (h0.flags & 1) && seg_bg >= 0 && h0.lane >= seg_bg && h0.lane < n_lanes_ && h0.lane < RAD_PP_MAX_LANES) {
            const int64_t fsp_units = fn4::pp_xo_skip_fsp_units(fn4::pp_xo_skip());
            if (fsp_units > 0) {
                const RadPpRing* x1 = pp_recv_[h0.lane * RAD_PP_N_RINGS + RAD_PP_X1];
                const bool landed = !x1 || (int64_t)__atomic_load_n(&x1->landed, __ATOMIC_ACQUIRE) > x1_runs[h0.lane];
                if (!prb_mode_ || prb_on_ || fsp_unpub_ || fn4::stage_noyield_fsa(fn4::stage_noyield())) {
                    ++fsp_skip_busy_;
                } else if (landed) {
                    ++fsp_skip_landed_;
                } else {
                    const int32_t fh = cfg_.pp_cut_h, ft = cfg_.pp_cut_t, fl1 = std::min(ft, fh + fn4::kFspLayers);
                    if (const int fi = fsb_issue(fh, ft, fh, fl1, fsp_units, true); fi < 0) {
                        pp_link_->fail(fmt("the follower's lever FSP failed before step %d: %s", h0.step, rad_strerror(fi)));
                        return fail_loop(fi);
                    }
                }
            }
        }
        const int fs = step_frame(m, true);
        if (fs < 0) return fs;
        if (fs == 1) {   /* tp8 dev M4: the leader stopped while a split pass waited between its segments */
            if (pp_ni_) pp_ni_->stop();
            if (pff) pff->stop();   /* tp8 loop P22 / P22b */
            RAD_INFO("follower: the leader stopped (%s) after %lld steps, during a pass's segments; this node stops too",
                     pp_link_->why().c_str(), (long long)steps);
            if (pp_kv_tier_) pp_tier_fence_line();   /* tp8 loop P85 */
            if (pp_kv_tier_)   /* tp8 loop P85 */
                RAD_INFO("follower: host KV tier (lever HKT, tp8 loop P85): %lld write-back batch(es) of %lld entries and %lld "
                         "restore chain(s) of %lld entries run from the leader's frames", (long long)pp_tier_frames_[0],
                         (long long)pp_tier_jobs_[0], (long long)pp_tier_frames_[1], (long long)pp_tier_jobs_[1]);
            reserve_line("over the run");
            fola_line("over the run");   /* tp8 loop R109 */
            loop_status_.store(RAD_OK, std::memory_order_release);
            stopping_.store(true, std::memory_order_release);
            if (barrier_) barrier_->abort();
            return RAD_OK;
        }
        if (!run) continue;
        if (!(fola_ & 1)) cou_note(rad_mono_ns());   /* lever COU (tp8 loop D165; log only): else arena_tick below calls it */
        /* tp8 loop R109 (lever FAL): the leader's lend rule after a whole frame (never between a split pass's segments: the next
         * segment would take it back at once); the mover orders a lent slot's fill behind the compute stream's work so far */
        if (fola_ & 1) {
            arena_tick(rad_mono_ns());
            ++fola_ticks_;
            static uint64_t fola_line_ns = 0;
            const uint64_t now = rad_mono_ns();
            if (fola_line_ns == 0) fola_line_ns = now;
            if (now - fola_line_ns >= 60ull * 1000000000ull) {
                fola_line_ns = now;
                fola_line("so far");
            }
        }
        /* tp8 loop D171 (lever FSB, log only): its line at every change of fn4 pp_xo_skip that turns FSB on, off or to another
         * budget -- the end of an arm in an in-process A/B; the counters are cumulative, so consecutive lines difference by arm.
         * tp8 loop D176 (DECODE round 136): at a change of any bit from 8 up (K, + 128, FSP's J), not of K alone -- F4 {32} -> P4 {160}
         * kept K and printed nothing, so those two arms' counters ran together */
        if (const int xs = fn4::pp_xo_skip(); xs != fsb_sw_seen_) {
            if ((xs & ~7) != (fsb_sw_seen_ & ~7))
                fsb_line(fmt("at fn4 pp_xo_skip %d -> %d", fsb_sw_seen_, xs).c_str(), true);
            fsb_sw_seen_ = xs;
        }
        /* The host backend runs every launch on this thread's rank; a card's stream is drained by the
         * next step's waits. Nothing else is read back here: the follower samples nothing. */
        ++steps;
        if (steps == 1 || steps % 1024 == 0) {
            RAD_INFO("follower: %lld steps run, %lld builds replayed", (long long)steps, (long long)builds);
            if (const std::string sl = fn4::spin_line(); !sl.empty())   /* tp8 loop D61 */
                RAD_INFO("follower: %s, since its last change (tp8 loop D61)", sl.c_str());
            if (const std::string sl = fn4::slack_line(); !sl.empty())   /* tp8 loop D63 */
                RAD_INFO("follower: %s, since its last change (tp8 loop D63)", sl.c_str());
        }
        if (pp_ni_) pp_ni_->minute();
        if (pp_load_ms_ > 0 && pp_ni_) {   /* tp8 loop D51; D65: over fn4 pp_tband_bound's window once a request set it (the leader's) */
            int wms = pp_bound_ms_;
            fn4::pp_tband_bound(&wms, nullptr);
            if (const uint64_t keep = 4ull * (uint64_t)wms * 1000000ull; pp_ni_->recent_keep_ns != keep) {
                pp_ni_->recent_keep_ns = keep;
                RAD_INFO("follower: the load report now covers this node's last %d ms (fn4 pp_tband_bound%s, tp8 loop D65)", wms,
                         wms == pp_bound_ms_ ? ": the start's window" : "");
            }
            pp_link_->set_load(pp_ni_->recent_pm((uint64_t)wms * 1000000ull));
        }
        if (!segs.empty() && seg_passes > 0 && (seg_passes == 1 || seg_passes % 256 == 0) && steps % 64 == 0)
            RAD_INFO("follower: %lld passes ran in %lld segments, %lld other passes between their segments, %lld held "
                     "in their place (tp8 dev M4)", (long long)seg_passes, (long long)seg_parts, (long long)seg_between,
                     (long long)seg_held);
        /* tp8 loop D15: the frame-order counts a minute (a cell's window = two lines' difference) */
        if (fol_order && !segs.empty()) {
            static uint64_t fo_line_ns = 0;
            const uint64_t now = rad_mono_ns();
            if (fo_line_ns == 0) fo_line_ns = now;
            if (now - fo_line_ns >= 60ull * 1000000000ull) {
                fo_line_ns = now;
                RAD_INFO("follower: frame order so far (RADIANCE_PP_FOL_ORDER=%d, tp8 loop D15): %lld decode frames waited "
                         "between segments for their X1, %lld went before an older waiting frame, %lld passed a held frame, "
                         "%lld segment gaps held back for an X1 within the grace; %lld passes in %lld segments, %lld other "
                         "passes between them, %lld held", fol_order, (long long)fo_waited, (long long)fo_jumped,
                         (long long)fo_passed, (long long)fo_graced, (long long)seg_passes,
                         (long long)seg_parts, (long long)seg_between, (long long)seg_held);
            }
        }
        /* tp8 loop D33: the segment set's counts a minute (RADIANCE_PP_BGRATE_LINE_S, default 60 s; a cell = two lines' difference) */
        if (d33_line && !seg_in.empty()) {
            static uint64_t d33_line_ns = 0;
            static const uint64_t d33_period_ns = [] {
                const char* v = std::getenv("RADIANCE_PP_BGRATE_LINE_S");
                const long long s = v && *v ? std::atoll(v) : 60;
                return (uint64_t)std::max(1LL, s) * 1000000000ull;
            }();
            const uint64_t now = rad_mono_ns();
            if (d33_line_ns == 0) d33_line_ns = now;
            if (now - d33_line_ns >= d33_period_ns) {
                d33_line_ns = now;
                d33_print("so far");
            }
        }
        /* tp8 loop IDEAS #9: the reserve's counts a minute */
        if (fol_reserve > 0 || res_n > 0) {
            static uint64_t res_line_ns = 0;
            const uint64_t now = rad_mono_ns();
            if (res_line_ns == 0) res_line_ns = now;
            if (now - res_line_ns >= 60ull * 1000000000ull) {
                res_line_ns = now;
                reserve_line("so far");
            }
        }
    }
    for (RadEvent& e : seg_ev) if (e) rad_event_destroy(e);
    return RAD_OK;
}

/* ================================================================== P3: chains (--pp-stages, twelve cards 26.11.2026)
 *
 * N nodes (2 .. RAD_PP_MAX_NODES), each a --tp group; stage k = node rank k holds one or more layer ranges
 * (Config::pp_hops). A lane step runs its hops in layer order: the leader's head, then each follower stage's range in turn
 * (a "looped" stage is visited more than once a step), then the leader's tail. The leader runs exactly the two-node
 * leader's program on W(h, t) = (the end of its head, the start of its tail): its X1 goes to the first hop's stage, its X2
 * comes from the last one's. A follower stage runs chain_loop: every step frame of the leader is replayed into its lane's
 * builder and its ranges are issued as RAD_PP_PART_SEG passes [lo, hi) (or segments of them at the plugin's boundaries),
 * each only once the payload of the crossing into it has LANDED on this node -- the card never waits on a receive, so a
 * stage's two visits of a lane step and every other lane's visits interleave without the order of any two nodes' streams
 * being able to deadlock, and the card runs whatever input is there. Links: a mesh (every pair of nodes), so the leader's
 * frames reach every stage directly and each crossing rides the link between its two nodes; any link's fault takes every
 * link of the node down (NodeLink::add_group), a clean stop stops every node cleanly. Arithmetic: every hop runs the same
 * layers with the same kernels as on two nodes; crossings carry bytes (rule A). */
Engine::PpPeer* Engine::pp_peer_of(int node) {
    for (PpPeer& p : pp_peers_)
        if (p.peer == node) return &p;
    return nullptr;
}

int Engine::pp_chain_check() {
    const auto& H = cfg_.pp_hops;
    int nst = 0;
    for (const Config::PpHop& h : H) nst = std::max(nst, h.node + 1);
    if (cfg_.pp_nodes != nst) {
        RAD_ERR("--pp-stages %s names %d stages, --pp-nodes is %d: give --pp-nodes %d", cfg_.pp_stages.c_str(), nst,
                cfg_.pp_nodes, nst);
        return RAD_E_INVAL;
    }
    if (cfg_.pp_rank < 0 || cfg_.pp_rank >= nst) {
        RAD_ERR("--pp-rank %d: the stages of --pp-stages are 0..%d", cfg_.pp_rank, nst - 1);
        return RAD_E_INVAL;
    }
    if (!cfg_.debug_graph && ((int)cfg_.pp_peers.size() != nst || (int)cfg_.pp_peer_ports.size() != nst)) {
        RAD_ERR("--pp-stages with %d stages needs --pp-peers HOST:PORT,... naming every node by rank (%zu given)", nst,
                cfg_.pp_peers.size());
        return RAD_E_INVAL;
    }
    struct Refusal { const char* env; const char* why; };
    const Refusal no[] = {
        { "RADIANCE_PP_KV_CHECK", "the KV-copy check compares one follower's copies with the leader's" },
        { "RADIANCE_KV_TIER_PAIR", "the host KV tier's copies are carried to one follower" },
        { "RADIANCE_PP_ISSUE_AHEAD", "a step issued ahead of its collect is ordered by one follower's X1" },
        { "RADIANCE_PP_FOLLOWER_EMBED", "the follower's own lookup is W(0, t)'s" },
    };
    for (const Refusal& r : no)
        if (const char* v = std::getenv(r.env); v && *v && std::strcmp(v, "0")) {
            RAD_ERR("pipeline chain (P3): %s=%s is not built for a chain of stages (%s); unset it", r.env, v, r.why);
            return RAD_E_UNSUPPORTED;
        }
    /* P3K (29.11.): lever PRB on a follower STAGE -- chain_loop never enters or leaves the prompt-resident body (prb_follow is the
     * two-node follower's), yet RADIANCE_PP_PRB=1 makes every trunk class keep pinned host copies of every unit (~24 GiB a rank on
     * the pair, outside --host-pool-mib): refused by name. The leader's own PRB (its head / tail units) is its own setting. */
    if (pp_follower())
        if (const char* v = std::getenv("RADIANCE_PP_PRB"); v && !std::strcmp(v, "1")) {
            RAD_ERR("pipeline chain (P3K): RADIANCE_PP_PRB=1 on follower stage %d: a chain stage's loop does not run lever PRB, and its "
                    "host copies of every unit would stay pinned unused; give RADIANCE_PP_PRB=0 on the follower stages (the leader "
                    "keeps its own value)", cfg_.pp_rank);
            return RAD_E_UNSUPPORTED;
        }
    /* review F12: the two-node follower's own levers that a chain stage's loop does not run -- said, not refused (the start kit's
     * env keeps START 34's follower keys) */
    if (pp_follower())
        for (const char* e : { "RADIANCE_PP_FOL_ORDER", "RADIANCE_PP_FOL_RESERVE", "RADIANCE_PP_LOAD_REPORT_MS" })
            if (const char* v = std::getenv(e); v && *v && std::strcmp(v, "0"))
                RAD_WARN("pipeline chain (P3): %s=%s is a two-node follower's lever; a chain stage's loop does not run it (inert here)",
                         e, v);
    if (pp_follower())
        if (const char* v = std::getenv("RADIANCE_PP_PF_TIMELINE"); v && *v && std::strcmp(v, "0"))
            RAD_WARN("pipeline chain (P3): RADIANCE_PP_PF_TIMELINE=%s: a chain stage keeps no follower timeline (the leader's stays)", v);
    PpGlobal& g = pp_g();
    for (size_t j = 0; j < H.size() && j < (size_t)RAD_PP_MAX_HOPS; ++j) {
        g.hop_node[j] = H[j].node;
        g.hop_lo[j] = H[j].lo;
        g.hop_hi[j] = H[j].hi;
    }
    g.n_hops.store((int)H.size(), std::memory_order_release);
    return RAD_OK;
}

int Engine::pp_chain_connect(const void* fp) {
    const net::Facts& f0 = *static_cast<const net::Facts*>(fp);
    net::LinkOpts o = net::LinkOpts::from_env();
    o.stage_ms = 0;   /* the two-node stage watchdog's roles (X1 in -> X2 out) are not a chain stage's: the rings' deadline stays */
    const int me = cfg_.pp_rank, N = cfg_.pp_nodes;
    pp_peers_.clear();
    pp_peers_.resize((size_t)N - 1);
    std::vector<std::string> own = { "role", "rank" };
    for (const std::string& k : node_own_options()) own.push_back("option " + k);
    for (const std::string& k : allowed_differences()) own.push_back(k);
    std::string err;
    size_t k = 0;
    auto fail_all = [&](const char* why) {
        for (PpPeer& p : pp_peers_)
            if (p.own) p.own->fail(why);
    };
    /* phase A, every link: the lower ranks connect to the higher ones, node b listens on its port + a for node a < b (one port
     * a link); a node accepts the lower ranks in rank order, then connects to the higher ones */
    for (int q = 0; q < N; ++q) {
        if (q == me) continue;
        PpPeer& P = pp_peers_[k++];
        P.peer = q;
        if (q < me) {
            const int port = cfg_.pp_peer_ports[(size_t)me] + q;
            const char* bind = std::getenv("RADIANCE_PP_BIND");
            std::string at = bind && *bind ? bind : net::local_address_for(cfg_.pp_peers[(size_t)q], port);
            if (at.empty()) at = "0.0.0.0";
            const char* any = std::getenv("RADIANCE_PP_ANY_PEER");
            RAD_INFO("pipeline chain: stage %d waits for stage %d on port %d", me, q, port);
            P.own = net::NodeLink::listen(at, port, o, &err, any && !std::strcmp(any, "1") ? std::string() : cfg_.pp_peers[(size_t)q]);
        } else {
            P.own = net::NodeLink::connect(cfg_.pp_peers[(size_t)q], cfg_.pp_peer_ports[(size_t)q] + me, o, &err);
        }
        if (!P.own) {
            RAD_ERR("pipeline chain: the link between stages %d and %d: %s", me, q, err.c_str());
            fail_all("another link of this node could not be set up");
            return RAD_E_IO;
        }
        P.link = P.own.get();
    }
    /* phase B, rendezvous 1 on every link (each side sends first): any difference stops every node */
    /* review round 2 R2-C: the leader names the run (node-own, never compared): its nonce reaches every stage here */
    if (me == 0 && !pp_run_nonce_) {
        uint64_t n = 0;
        if (FILE* u = std::fopen("/dev/urandom", "rb")) { if (std::fread(&n, sizeof n, 1, u) != 1) n = 0; std::fclose(u); }
        pp_run_nonce_ = (n ^ (uint64_t)rad_mono_ns() ^ ((uint64_t)getpid() << 32)) | 1;
    }
    own.push_back("run nonce");
    for (PpPeer& P : pp_peers_) {
        const int q = P.peer;
        net::Facts f = f0, theirs;
        f.add("rank", std::to_string(me));
        if (me == 0) f.add("run nonce", fmt("%016llx", (unsigned long long)pp_run_nonce_));
        if (net::exchange(*P.link, net::kHello, f, &theirs, o.connect_ms, &err) < 0) {
            RAD_ERR("pipeline chain: the rendezvous with stage %d failed: %s", q, err.c_str());
            fail_all("another link of this node failed its rendezvous");
            return RAD_E_IO;
        }
        std::vector<std::string> bad = net::differences(f, theirs, own);
        if (q == 0)
            if (const std::string* rn = theirs.find("run nonce")) pp_run_nonce_ = std::strtoull(rn->c_str(), nullptr, 16);
        const std::string* pr = theirs.find("rank");
        if (!pr || std::atoi(pr->c_str()) != q)
            bad.push_back(fmt("rank: the node at stage %d's address says it is rank %s (--pp-rank / --pp-peers)", q,
                              pr ? pr->c_str() : "none"));
        if (!bad.empty()) {
            for (const std::string& d : bad) RAD_ERR("pipeline chain: stages %d and %d differ: %s", me, q, d.c_str());
            RAD_ERR("pipeline chain: %zu difference(s) before declare: the stages refuse to start (RADIANCE_PP_ALLOW_DIFF=key,... "
                    "accepts named ones)", bad.size());
            fail_all("the rendezvous found differences between the nodes");
            return RAD_E_STATE;
        }
        RAD_INFO("pipeline chain: rendezvous 1 with stage %d passed: %zu facts equal (binary %s, model %s)", q, f.kv.size(),
                 f.find("binary")->c_str(), f.find("model")->c_str());
    }
    /* the control link: the leader's to the stage of its first hop (its X1's), a follower's to the leader */
    const int ctl = me == 0 ? cfg_.pp_hops[1].node : 0;
    PpPeer* C = pp_peer_of(ctl);
    if (!C) return RAD_E_STATE;
    pp_link_ = std::move(C->own);
    C->link = pp_link_.get();
    for (PpPeer& a : pp_peers_)
        for (PpPeer& b : pp_peers_)
            if (&a != &b) a.link->add_group(b.link);
    RAD_INFO("pipeline chain: stage %d linked to %zu other stage(s); control link to stage %d%s", me, pp_peers_.size(), ctl,
             me == 0 ? ", every step frame and switch ask fanned out to every stage (once the stages are ready)" : "");
    return RAD_OK;
}

int Engine::pp_agree_min(uint16_t kind, const char* key, int64_t* value, const char* what) {
    const int64_t mine = *value;
    int64_t agreed = mine;
    std::string peers;
    for (PpPeer& P : pp_peers_) {
        net::Facts f, theirs;
        f.add(key, std::to_string(mine < 0 ? -1 : mine));
        std::string err;
        if (net::exchange(*P.link, kind, f, &theirs, P.link->opts().connect_ms, &err) < 0) {
            RAD_ERR("pipeline chain: %s not exchanged with stage %d: %s", what, P.peer, err.c_str());
            return RAD_E_IO;
        }
        const std::string* t = theirs.find(key);
        char* end = nullptr;
        const long long peer = t ? std::strtoll(t->c_str(), &end, 10) : -2;
        if (!t || !end || *end || peer < -1) {
            P.link->fail(fmt("stage %d's %s is not a token count", P.peer, what));
            return RAD_E_STATE;
        }
        if (peer >= 0 && (agreed < 0 || peer < agreed)) agreed = peer;
        peers += fmt(", stage %d %lld", P.peer, peer);
    }
    *value = agreed;
    RAD_INFO("pipeline chain: %s agreed at %lld tokens on every stage (this node %lld%s)", what, (long long)agreed,
             (long long)mine, peers.c_str());
    return RAD_OK;
}

/* The crossings, the rings this node holds of them and which link carries each (pp_serve_setup's first part on a chain). */
/* P3 round 2: the data path between this node and `peer`. The leader's links follow --node-link (cfg_.node_link); a link between
 * two follower stages RADIANCE_PP_CHAIN_LINK: tcp (the default), verbs, or shm -- the two stages share each crossing's ring through
 * a file in RADIANCE_PP_CHAIN_SHM_DIR (default /dev/shm; both containers must see the same directory), so nothing is copied. */
int Engine::pp_chain_link_mode(int peer) const {
    if (cfg_.pp_rank == 0 || peer == 0) return cfg_.node_link == 1 ? 1 : 0;
    const char* v = std::getenv("RADIANCE_PP_CHAIN_LINK");
    if (v && !std::strcmp(v, "verbs")) return 1;
    if (v && !std::strcmp(v, "shm")) return 2;
    return 0;
}

/* P3 round 2: co-located stages (the 8-card dry check: stages 1 and 2 on the same four cards) -- each budget reads the cards' free
 * memory, so the second must read it after the first has allocated its pools. Review round 2 R2-C: the marker is
 * `DIR/p3-coloc-<run>-stage<k>`, <run> the leader's nonce of this run (rendezvous 1), written after plan() and removed once the chain
 * is ready; the waiter watches its links meanwhile and stops at once when stage k or the leader hangs up. */
static std::string coloc_marker(const char* dir, uint64_t run, int k) {
    return fmt("%s/p3-coloc-%016llx-stage%d", dir, (unsigned long long)run, k);
}

int Engine::pp_coloc_wait() {
    const char* dir = std::getenv("RADIANCE_PP_COLOC_DIR");
    const char* after = std::getenv("RADIANCE_PP_COLOC_AFTER");
    if (!dir || !*dir || !after || !*after || !pp_on()) return RAD_OK;
    if (!pp_run_nonce_) {
        RAD_ERR("pipeline chain: RADIANCE_PP_COLOC_AFTER=%s: the leader named no run (an older leader binary?)", after);
        return RAD_E_STATE;
    }
    std::vector<int> ks;
    for (const char* q = after; *q;) {
        ks.push_back(std::atoi(q));
        while (*q && *q != ',') ++q;
        if (*q == ',') ++q;
    }
    const uint64_t t0 = rad_mono_ns();
    const uint64_t limit = (uint64_t)env_ms("RADIANCE_PP_COLOC_MS", 1800000) * 1000000ull;
    for (int k : ks) {
        const std::string m = coloc_marker(dir, pp_run_nonce_, k);
        RAD_INFO("pipeline chain: stage %d sizes its VRAM after stage %d (RADIANCE_PP_COLOC_AFTER, cards shared): waiting for %s", cfg_.pp_rank,
                 k, m.c_str());
        for (;;) {
            struct stat st{};
            if (::stat(m.c_str(), &st) == 0) break;
            /* R2-C: a peer that went away hangs up its socket (the link threads do not run yet: the socket is polled here) */
            for (const PpPeer& P : pp_peers_) {
                if (!P.link || P.link->fd() < 0) continue;
                pollfd pf{ P.link->fd(), (short)(POLLRDHUP | POLLHUP | POLLERR), 0 };
                if (poll(&pf, 1, 0) > 0 && (pf.revents & (POLLRDHUP | POLLHUP | POLLERR))) {
                    RAD_ERR("pipeline chain: stage %d hung up while stage %d waited for stage %d's pools (%s): the start stops", P.peer,
                            cfg_.pp_rank, k, m.c_str());
                    for (const PpPeer& Q : pp_peers_)
                        if (Q.link) Q.link->fail(fmt("stage %d stopped: stage %d hung up before the VRAM order's marker", cfg_.pp_rank, P.peer));
                    return RAD_E_IO;
                }
            }
            if (rad_mono_ns() - t0 > limit) {
                RAD_ERR("pipeline chain: stage %d waited %llu s for stage %d's pools (%s), past RADIANCE_PP_COLOC_MS", cfg_.pp_rank,
                        (unsigned long long)((rad_mono_ns() - t0) / 1000000000ull), k, m.c_str());
                return RAD_E_STATE;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    RAD_INFO("pipeline chain: stage %d sizes its VRAM now (%.1f s after the wait began)", cfg_.pp_rank, (double)(rad_mono_ns() - t0) / 1e9);
    return RAD_OK;
}

void Engine::pp_coloc_mark() {
    const char* dir = std::getenv("RADIANCE_PP_COLOC_DIR");
    if (!dir || !*dir || !pp_on() || !pp_run_nonce_) return;
    /* the dry check's finding 20:48: the budget's later terms held a card before the marker goes (the stage that sizes after it then
     * sees them taken), released right before they are allocated (pp_coloc_release, after configure_kv) */
    /* RADIANCE_PP_COLOC_TEST_HOLD=0: no hold (host tests only: the negative control of the check at ready) */
    const char* th = std::getenv("RADIANCE_PP_COLOC_TEST_HOLD");
    if (coloc_later_ > 0 && !(th && !std::strcmp(th, "0"))) {
        for (auto& r : ranks_) {
            (void)rad_dev_set(r->device);
            void* p = rad_dev_alloc(coloc_later_, RAD_MEM_DEVICE);
            if (!p) {
                RAD_WARN("pipeline chain: stage %d could not hold %s on card %d for its later allocations (%s): a stage sizing after "
                         "the marker may take that room", cfg_.pp_rank, humanb(coloc_later_).c_str(), r->device, rad_dev_last_error());
                continue;
            }
            coloc_hold_.push_back(p);
        }
        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    }
    rad_dev_alloc_totals(RAD_MEM_DEVICE, &coloc_dev_at_mark_, nullptr);
    coloc_dev_at_mark_ += rad_dev_vmem_committed();   /* the elastic pools' and the arena's committed granules too */
    const std::string m = coloc_marker(dir, pp_run_nonce_, cfg_.pp_rank);
    const std::string tmp = m + ".tmp";
    if (FILE* f = std::fopen(tmp.c_str(), "w")) {
        std::fprintf(f, "%d\n", (int)getpid());
        std::fclose(f);
        if (std::rename(tmp.c_str(), m.c_str()) == 0) {
            RAD_INFO("pipeline chain: stage %d's pools are allocated and %s a card held for its later allocations: %s written "
                     "(RADIANCE_PP_COLOC_DIR)", cfg_.pp_rank, humanb(coloc_hold_.empty() ? 0 : coloc_later_).c_str(), m.c_str());
            return;
        }
    }
    RAD_WARN("pipeline chain: stage %d could not write %s: a stage waiting on it stops at RADIANCE_PP_COLOC_MS", cfg_.pp_rank, m.c_str());
}

void Engine::pp_coloc_release() {
    if (coloc_hold_.empty()) return;
    for (void* p : coloc_hold_) rad_dev_free(p, RAD_MEM_DEVICE);
    RAD_INFO("pipeline chain: stage %d releases the %s a card it held since its marker: its later allocations go there now", cfg_.pp_rank,
             humanb(coloc_later_).c_str());
    coloc_hold_.clear();
}

/* the finding 20:48's check: this process's card bytes at ready against those at the marker (the hold included) -- more now = an
 * allocation after the marker that the hold did not cover, which a stage sizing after the marker could have taken */
int Engine::pp_coloc_check() {
    if (coloc_dev_at_mark_ < 0) return RAD_OK;
    int64_t now = 0;
    rad_dev_alloc_totals(RAD_MEM_DEVICE, &now, nullptr);
    now += rad_dev_vmem_committed();
    const int64_t over = now - coloc_dev_at_mark_;
    const char* st = std::getenv("RADIANCE_PP_COLOC_STRICT");
    const bool strict = st && !std::strcmp(st, "1");
    if (over > 0) {
        if (strict)
            RAD_ERR("pipeline chain: stage %d allocated %s on its cards after its VRAM-order marker beyond what it held there (%s at the "
                    "marker, %s at ready; RADIANCE_PP_COLOC_STRICT=1)", cfg_.pp_rank, humanb(over).c_str(),
                    humanb(coloc_dev_at_mark_).c_str(), humanb(now).c_str());
        else
            RAD_WARN("pipeline chain: stage %d allocated %s on its cards after its VRAM-order marker beyond what it held there (%s at "
                     "the marker, %s at ready)", cfg_.pp_rank, humanb(over).c_str(), humanb(coloc_dev_at_mark_).c_str(),
                     humanb(now).c_str());
        return strict ? RAD_E_NOMEM : RAD_OK;
    }
    RAD_INFO("pipeline chain: stage %d's card bytes after its VRAM-order marker stayed within what it held there (%s at the marker, %s "
             "at ready)", cfg_.pp_rank, humanb(coloc_dev_at_mark_).c_str(), humanb(now).c_str());
    return RAD_OK;
}

/* R2-C: the marker goes once every link is ready (its waiter sized long before) */
void Engine::pp_coloc_unmark() {
    const char* dir = std::getenv("RADIANCE_PP_COLOC_DIR");
    if (!dir || !*dir || !pp_run_nonce_) return;
    ::unlink(coloc_marker(dir, pp_run_nonce_, cfg_.pp_rank).c_str());
}

/* Review round 2 R2-B: the ring files of processes that are gone -- a start that failed or was killed between making its files and
 * the chain's ready leaves them -- are removed by the next start: a live maker holds LOCK_SH on each of its files, so a file this
 * node can lock exclusively has no maker left. */
void Engine::pp_shm_sweep(const std::string& dir) {
    DIR* d = opendir(dir.c_str());
    if (!d) return;
    int gone = 0;
    int64_t bytes = 0;
    while (dirent* e = readdir(d)) {
        if (std::strncmp(e->d_name, "rad-p3-", 7) != 0) continue;
        const std::string path = dir + "/" + e->d_name;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) continue;
        struct stat st{};
        /* a file younger than two minutes may be a live maker's between its open and its lock: left alone (p3-down clears) */
        const bool old = ::fstat(fd, &st) == 0 && (int64_t)st.st_mtim.tv_sec + 120 < (int64_t)std::time(nullptr);
        if (old && flock(fd, LOCK_EX | LOCK_NB) == 0) {
            bytes += (int64_t)st.st_size;
            if (::unlink(path.c_str()) == 0) ++gone;
        }
        ::close(fd);
    }
    closedir(d);
    if (gone) RAD_INFO("pipeline chain: %d ring file(s) of a start that is gone removed from %s (%s; review round 2 R2-B)", gone, dir.c_str(),
                       humanb(bytes).c_str());
}

namespace {
/* a shared ring file's bytes mapped (and, on a card backend, pinned for every card in place); null with the reason */
void* chain_shm_map(int fd, int64_t bytes, std::string* why) {
    if (!std::strcmp(device_backend_name(), "host")) {   /* no card: plain shared memory */
        void* p = ::mmap(nullptr, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { *why = fmt("mmap: %s", std::strerror(errno)); return nullptr; }
        return p;
    }
    void* p = rad_dev_map_file(fd, 0, bytes);
    if (!p) *why = rad_dev_last_error();
    return p;
}
std::string chain_shm_path(const std::string& dir, uint64_t nonce, int j, int lane) {
    return fmt("%s/rad-p3-%016llx-x%d-l%d", dir.c_str(), (unsigned long long)nonce, j, lane);
}
/* the file's length for a ring: its header and payload rounded up to 2 MiB (rad_dev_map_file maps whole 2 MiB-aligned ranges) */
int64_t chain_shm_bytes(int64_t cap) {
    const int64_t a = (int64_t)2 << 20;
    return (RAD_PP_RING_HDR + cap + a - 1) / a * a;
}
}  /* namespace */

int Engine::pp_chain_rings() {
    PpGlobal& g = pp_g();
    const auto& H = cfg_.pp_hops;
    const int me = cfg_.pp_rank, N = cfg_.pp_nodes;
    pp_xing_.clear();
    for (size_t j = 1; j < H.size(); ++j) {
        PpXing x;
        x.j = (int)j;
        x.at = H[j].lo;
        x.from = H[j - 1].node;
        x.to = H[j].node;
        x.peer = me == x.from ? x.to : me == x.to ? x.from : -1;
        pp_xing_.push_back(x);
    }
    /* a crossing's index among those between its two nodes (chain order); ring id = lane * K + that index, K the most crossings
     * any pair carries (every node computes the same from the same stages) */
    auto pair_of = [](const PpXing& x) { return std::make_pair(std::min(x.from, x.to), std::max(x.from, x.to)); };
    int K = RAD_PP_N_RINGS;
    for (int a = 0; a < N; ++a)
        for (int b = a + 1; b < N; ++b) {
            int n = 0;
            for (const PpXing& x : pp_xing_) n += pair_of(x) == std::make_pair(a, b);
            K = std::max(K, n);
        }
    pp_link_k_ = K;
    if ((int64_t)K * n_lanes_ > net::kLinkMaxIx) {
        RAD_ERR("pipeline chain: %d lanes x %d crossings between two stages is past a link's %d rings", n_lanes_, K, net::kLinkMaxIx);
        return RAD_E_UNSUPPORTED;
    }
    for (size_t i = 0; i < pp_xing_.size(); ++i) {
        PpXing& x = pp_xing_[i];
        int loc = 0;
        for (size_t q = 0; q < i; ++q) loc += pair_of(pp_xing_[q]) == pair_of(x);
        x.local = loc;
    }
    for (PpPeer& P : pp_peers_) {
        P.xing.clear();
        P.send.assign((size_t)K * (size_t)n_lanes_, nullptr);
        P.recv.assign((size_t)K * (size_t)n_lanes_, nullptr);
    }
    std::map<int, std::pair<int64_t, int>> xat;
    {
        std::lock_guard<std::mutex> lk(g.xat_mu);
        xat = g.xat;
    }
    for (size_t i = 0; i < pp_xing_.size(); ++i) {
        PpXing& x = pp_xing_[i];
        if (x.peer < 0) continue;
        PpPeer* P = pp_peer_of(x.peer);
        if (!P) return RAD_E_STATE;
        P->xing.push_back((int)i);
        int64_t rb = -1;
        int parts = 0;
        if (const auto it = xat.find(x.at); it != xat.end()) {
            rb = it->second.first;
            parts = it->second.second;
        } else if (me == 0 && i == 0) {   /* the leader's X1 / X2 as the plugin names them on two nodes */
            rb = g.row_bytes[RAD_PP_X1].load();
            parts = g.parts[RAD_PP_X1].load();
        } else if (me == 0 && i + 1 == pp_xing_.size()) {
            rb = g.row_bytes[RAD_PP_X2].load();
            parts = g.parts[RAD_PP_X2].load();
        }
        if (rb <= 0) {
            RAD_ERR("pipeline chain: the '%s' plugin names no crossing into layer %d (rad_pp_crossing_at%s): it cannot run as stage "
                    "%d of this chain", plugins_.arch_plugin.c_str(), x.at, me == 0 ? " / rad_pp_crossing" : "", me);
            return RAD_E_UNSUPPORTED;
        }
        x.row_bytes = rb;
        x.parts = std::max(1, parts);
        x.cap = rb * cfg_.max_tok + (int64_t)x.parts * RAD_PP_PART_ALIGN + RAD_PP_TRAILER;
        const bool sends = x.from == me;
        /* the ring's id is the plugin's ring slot for it here: the leader sends X1 and receives X2; a follower stage receives
         * every crossing into one of its ranges as X1 and sends every one out as X2 */
        const int id = me == 0 ? (sends ? RAD_PP_X1 : RAD_PP_X2) : (sends ? RAD_PP_X2 : RAD_PP_X1);
        const bool shm = pp_chain_link_mode(x.peer) == 2;
        if (shm && sends) continue;   /* P3 round 2: the receiver's file, mapped after rendezvous 2 (pp_chain_setup) */
        if (shm && !pp_shm_nonce_) {
            const char* d = std::getenv("RADIANCE_PP_CHAIN_SHM_DIR");
            pp_shm_dir_ = d && *d ? d : "/dev/shm";
            pp_shm_sweep(pp_shm_dir_);   /* R2-B: a gone start's files first */
            uint64_t n = 0;
            if (FILE* u = std::fopen("/dev/urandom", "rb")) { if (std::fread(&n, sizeof n, 1, u) != 1) n = 0; std::fclose(u); }
            pp_shm_nonce_ = (n ^ (uint64_t)rad_mono_ns() ^ ((uint64_t)getpid() << 32)) | 1;
        }
        for (int lane = 0; lane < n_lanes_; ++lane) {
            if (shm) {
                const std::string path = chain_shm_path(pp_shm_dir_, pp_shm_nonce_, x.j, lane);
                const int64_t fb = chain_shm_bytes(x.cap);
                const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
                std::string why = fd < 0 ? fmt("open: %s", std::strerror(errno)) : std::string();
                if (fd >= 0 && flock(fd, LOCK_SH) != 0) why = fmt("flock: %s", std::strerror(errno));   /* R2-B: held for life */
                if (fd >= 0 && ::ftruncate(fd, (off_t)fb) != 0) why = fmt("ftruncate to %s: %s", humanb(fb).c_str(), std::strerror(errno));
                void* mem = fd >= 0 && why.empty() ? chain_shm_map(fd, fb, &why) : nullptr;
                if (fd >= 0) {
                    if (mem) pp_shm_fds_.push_back(fd);   /* R2-B: the lock lives as long as this process */
                    else ::close(fd);
                }
                if (!mem) {
                    if (fd >= 0) ::unlink(path.c_str());
                    RAD_ERR("pipeline chain: the shared ring %s of the crossing into layer %d, lane %d (%s): %s (RADIANCE_PP_CHAIN_LINK=shm "
                            "needs RADIANCE_PP_CHAIN_SHM_DIR on a tmpfs both stages' containers mount)", path.c_str(), x.at, lane,
                            humanb(fb).c_str(), why.c_str());
                    for (const std::string& f : pp_shm_files_) ::unlink(f.c_str());
                    return RAD_E_NOMEM;
                }
                pp_shm_files_.push_back(path);
                RadPpRing* r = static_cast<RadPpRing*>(mem);
                net::ring_init(r, id, (uint64_t)x.cap, cfg_.tp, (uint64_t)env_ms("RADIANCE_PP_RECV_DEADLINE_MS", 600000));
                x.ring[lane] = r;
                P->recv[(size_t)lane * (size_t)K + (size_t)x.local] = r;
                continue;
            }
            void* mem = rad_dev_alloc(RAD_PP_RING_HDR + x.cap, RAD_MEM_HOST_PINNED);
            if (!mem) {
                RAD_ERR("pipeline chain: no pinned host memory for the ring of the crossing into layer %d, lane %d (%s)", x.at, lane,
                        humanb(RAD_PP_RING_HDR + x.cap).c_str());
                return RAD_E_NOMEM;
            }
            RadPpRing* r = static_cast<RadPpRing*>(mem);
            net::ring_init(r, id, (uint64_t)x.cap, sends ? 0 : cfg_.tp, (uint64_t)env_ms("RADIANCE_PP_RECV_DEADLINE_MS", 600000));
            if (sends && cfg_.tp >= 2) {
                r->send_split = (uint64_t)pp_send_split();
                r->send_ranks = (uint64_t)cfg_.tp;
            }
            x.ring[lane] = r;
            (sends ? P->send : P->recv)[(size_t)lane * (size_t)K + (size_t)x.local] = r;
            /* the leader keeps its two-node view: X1 = the first crossing, X2 = the last */
            if (me == 0 && (i == 0 || i + 1 == pp_xing_.size())) {
                const int ix = lane * RAD_PP_N_RINGS + id;
                (sends ? pp_send_ : pp_recv_)[ix] = r;
                pp_ring_cap_[ix] = x.cap;
            }
        }
    }
    return RAD_OK;
}

/* P3 round 2: every crossing this node sends to `P` (a shared link) lands in a ring the peer made: its file in this node's
 * RADIANCE_PP_CHAIN_SHM_DIR named by the peer's nonce (its 'shm rings' fact), mapped and pinned here as this node's send ring. The
 * header is the peer's (ring_init there); this node adds only its send-side words (the split). */
int Engine::pp_chain_map_peer(PpPeer& P, const std::string* fact) {
    const int me = cfg_.pp_rank;
    char pdir[512] = "";
    unsigned long long nonce = 0;
    if (!fact || std::sscanf(fact->c_str(), "%511s %llx", pdir, &nonce) != 2 || !nonce) {
        RAD_ERR("pipeline chain: stage %d named no shared rings (its 'shm rings' fact: '%s')", P.peer, fact ? fact->c_str() : "none");
        return RAD_E_STATE;
    }
    if (pp_shm_dir_.empty()) {
        const char* d = std::getenv("RADIANCE_PP_CHAIN_SHM_DIR");
        pp_shm_dir_ = d && *d ? d : "/dev/shm";
    }
    const int K = pp_link_k_;
    int n = 0;
    for (int i : P.xing) {
        PpXing& x = pp_xing_[(size_t)i];
        if (x.from != me) continue;
        for (int lane = 0; lane < n_lanes_; ++lane) {
            const std::string path = chain_shm_path(pp_shm_dir_, (uint64_t)nonce, x.j, lane);
            const int64_t fb = chain_shm_bytes(x.cap);
            const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
            std::string why;
            struct stat st{};
            if (fd < 0) why = fmt("open: %s (stage %d made it in %s: the two containers must mount one directory there)",
                                  std::strerror(errno), P.peer, pdir);
            else if (::fstat(fd, &st) != 0 || (int64_t)st.st_size != fb)
                why = fmt("its size is %lld bytes, a ring of this crossing needs %lld", (long long)st.st_size, (long long)fb);
            void* mem = fd >= 0 && why.empty() ? chain_shm_map(fd, fb, &why) : nullptr;
            if (fd >= 0) ::close(fd);
            RadPpRing* r = static_cast<RadPpRing*>(mem);
            if (r && (__atomic_load_n(&r->magic, __ATOMIC_ACQUIRE) != RAD_PP_RING_MAGIC || r->cap != (uint64_t)x.cap ||
                      r->n_ranks < 1 || r->ready != 0 || r->landed != 0)) {
                why = fmt("its header is not a fresh ring of this crossing (magic %llx, cap %llu want %lld, readers %llu, payloads %llu / %llu)",
                          (unsigned long long)r->magic, (unsigned long long)r->cap, (long long)x.cap, (unsigned long long)r->n_ranks,
                          (unsigned long long)r->ready, (unsigned long long)r->landed);
                r = nullptr;
            }
            if (!r) {
                RAD_ERR("pipeline chain: the shared ring %s of the crossing into layer %d (to stage %d), lane %d: %s", path.c_str(), x.at,
                        P.peer, lane, why.c_str());
                return RAD_E_STATE;
            }
            if (cfg_.tp >= 2) {
                r->send_split = (uint64_t)pp_send_split();
                r->send_ranks = (uint64_t)cfg_.tp;
            }
            x.ring[lane] = r;
            P.send[(size_t)lane * (size_t)K + (size_t)x.local] = r;
            ++n;
        }
    }
    RAD_INFO("pipeline chain: stage %d -> %d over %d shared ring(s) in %s (stage %d's, nonce %016llx): nothing copied on the host",
             me, P.peer, n, pp_shm_dir_.c_str(), P.peer, nonce);
    return RAD_OK;
}

/* pp_serve_setup's rest on a chain: rendezvous 2 on every link, the data paths, the threads, the ready exchange. */
int Engine::pp_chain_setup() {
    PpGlobal& g = pp_g();
    /* P3 round 2: a start that fails before every link is ready leaves no ring file behind */
    struct ShmUnlink { std::vector<std::string>& f; ~ShmUnlink() { for (const std::string& x : f) ::unlink(x.c_str()); f.clear(); } }
        shm_unlink_guard{ pp_shm_files_ };
    const int me = cfg_.pp_rank;
    /* ---- rendezvous 2, a link at a time */
    for (PpPeer& P : pp_peers_) {
        net::Facts f;
        const KVManager& kv = ranks_[0]->kv;
        int64_t tokens = 0;
        for (const KVGroupPlan& p : kv.plans()) {
            f.add(fmt("kv group %d", p.index),
                  fmt("%s kind %d block %lld window_blocks %lld states %lld", p.name.c_str(), p.kind, (long long)p.block_size,
                      (long long)p.window_blocks, (long long)p.n_states) +
                      /* P3K: the class named as the two-node rendezvous names it (KVIX: every stage or none) */
                      (p.host_backed ? fmt(" kvram_slots %lld%s", (long long)p.n_slots, p.hb_all ? " kvix" : "") : std::string()));
            f.add(fmt("kv blocks %d", p.index), fmt("%lld %d", (long long)(p.paged() ? p.n_blocks : p.n_states), p.zero ? 1 : 0));
            if (p.kind == RAD_KV_FULL && p.block_size > 0 && !p.zero) {
                const int64_t t = p.n_blocks * p.block_size;
                if (tokens == 0 || t < tokens) tokens = t;
            }
        }
        f.add("kv tokens", std::to_string(tokens));
        f.add("checkpoint slots", std::to_string((long long)kv.checkpoint_slots()));
        f.add("step batch layout", fmt("%016llx", (unsigned long long)sched_.wire_layout()));
        f.add("lanes", std::to_string(n_lanes_));
        f.add("chain rings a lane", std::to_string(pp_link_k_));
        const int mode = pp_chain_link_mode(P.peer);
        f.add("link", mode == 2 ? "shm" : mode == 1 ? "verbs" : "tcp");
        if (mode == 2) f.add("shm rings", fmt("%s %016llx", pp_shm_dir_.c_str(), (unsigned long long)pp_shm_nonce_));
        for (int i : P.xing) {
            const PpXing& x = pp_xing_[(size_t)i];
            f.add(fmt("crossing into %d", x.at), fmt("%d -> %d, %lld bytes a row in %d part(s), ring %d", x.from, x.to,
                                                     (long long)x.row_bytes, x.parts, x.local));
        }
        net::Facts theirs;
        std::string err;
        if (net::exchange(*P.link, net::kHello2, f, &theirs, P.link->opts().connect_ms, &err) < 0) {
            RAD_ERR("pipeline chain: the second rendezvous with stage %d failed: %s", P.peer, err.c_str());
            return RAD_E_IO;
        }
        std::vector<std::string> own2 = { "kv tokens", "checkpoint slots", "shm rings" };
        for (const KVGroupPlan& p : kv.plans()) own2.push_back(fmt("kv blocks %d", p.index));
        std::vector<std::string> diff = net::differences(f, theirs, own2);
        /* the carve rule (review F1) against the leader: wherever a follower stage holds a group, the leader's count of it may
         * not exceed the stage's (between two follower stages both are >= the leader's) */
        if (me == 0 || P.peer == 0)
            for (const KVGroupPlan& p : kv.plans()) {
                const std::string kk = fmt("kv blocks %d", p.index);
                const std::string* a = f.find(kk);
                const std::string* t = theirs.find(kk);
                long long n_me = -1, n_peer = -1;
                int z_me = 0, z_peer = 0;
                if (!a || !t || std::sscanf(a->c_str(), "%lld %d", &n_me, &z_me) != 2 ||
                    std::sscanf(t->c_str(), "%lld %d", &n_peer, &z_peer) != 2) {
                    diff.push_back(fmt("%s: this node '%s', stage %d '%s'", kk.c_str(), a ? a->c_str() : "none", P.peer,
                                       t ? t->c_str() : "none"));
                    continue;
                }
                const long long lead_n = me == 0 ? n_me : n_peer, fol_n = me == 0 ? n_peer : n_me;
                const bool fol_holds = !(me == 0 ? z_peer : z_me);
                if (fol_holds && lead_n > fol_n)
                    diff.push_back(fmt("KV group '%s': the leader can hand out %lld blocks, stage %d holds %lld", p.name.c_str(), lead_n,
                                       me == 0 ? P.peer : me, fol_n));
            }
        /* review F5: the two-node rule ported -- a stage's checkpoint store must hold every slot id the leader hands out */
        if (me == 0 || P.peer == 0) {
            const std::string* a = f.find("checkpoint slots");
            const std::string* t = theirs.find("checkpoint slots");
            const long long mine = a ? std::atoll(a->c_str()) : 0, them = t ? std::atoll(t->c_str()) : 0;
            const long long lead_ck = me == 0 ? mine : them, fol_ck = me == 0 ? them : mine;
            if (cfg_.prefix_cache && fol_ck < lead_ck)
                diff.push_back(fmt("checkpoint slots: the leader hands out %lld, stage %d holds %lld (give every stage the same "
                                   "--checkpoint-slots)", lead_ck, me == 0 ? P.peer : me, fol_ck));
        }
        if (!diff.empty()) {
            for (const std::string& d : diff) RAD_ERR("pipeline chain: stages %d and %d differ: %s", me, P.peer, d.c_str());
            RAD_ERR("pipeline chain: %zu difference(s) after the KV carve: the stages refuse to serve", diff.size());
            P.link->fail("the second rendezvous found differences between the nodes");
            return RAD_E_STATE;
        }
        /* P3 round 2: a shared link's send rings are the peer's receive rings -- its files, named by its nonce */
        if (mode == 2) RAD_TRY(pp_chain_map_peer(P, theirs.find("shm rings")));
    }
    /* a follower stage refuses a replayed block id or slot past its own carve (BatchBuilder::set_wire_limits) */
    if (pp_follower()) {
        std::vector<int64_t> ids, slots;
        for (const KVGroupPlan& p : ranks_[0]->kv.plans()) {
            if (p.index < 0) continue;
            if ((size_t)p.index >= ids.size()) { ids.resize((size_t)p.index + 1, -1); slots.resize((size_t)p.index + 1, -1); }
            if (p.zero) continue;
            if (p.paged() && p.n_blocks > 0 && p.block_size > 0) {
                ids[(size_t)p.index] = p.n_blocks;
                slots[(size_t)p.index] = p.n_blocks * p.block_size;
            } else if (p.stateful() && p.n_states > 0) {
                ids[(size_t)p.index] = slots[(size_t)p.index] = p.n_states;
            }
        }
        for (int lane = 1; lane < n_lanes_; ++lane) sched_of(lane).set_wire_limits(ids, slots);
        sched_.set_wire_limits(std::move(ids), std::move(slots));
    }
    /* P3 round 2: the shared rings this stage sends into are mapped now: their async send words */
    if (pp_follower()) pp_async_fill_sends();
    /* P3K (29.11., run p3all1): RADIANCE_PP_CHAIN_TEST_LATE_MS=N (a test hook; pp_chain_test) -- this stage reaches its links' data
     * paths N ms late, as stage 2 did there (still mapping stage 1's shared ring files while the leader waited in its verbs exchange) */
    if (const char* lt = std::getenv("RADIANCE_PP_CHAIN_TEST_LATE_MS"); lt && *lt) {
        const int ms = std::atoi(lt);
        if (ms > 0) {
            RAD_WARN("pipeline chain: RADIANCE_PP_CHAIN_TEST_LATE_MS=%d (a test hook): stage %d reaches its links' data paths %d ms late",
                     ms, me, ms);
            std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        }
    }
    /* P3K: every link's silence watch starts at its peer's first frame after start() (NodeLink::watch_from_first_frame): the
     * threads of a link start only after every data path of this stage, and the peer's only after every one of its own, so from
     * start() a live stage that came to its links later than dead_ms took the chain down. RADIANCE_PP_CHAIN_WATCH_FIRST=0: from
     * each link's start(), as before (pp_chain_test's control). */
    const char* wf = std::getenv("RADIANCE_PP_CHAIN_WATCH_FIRST");
    const bool watch_first = !(wf && !std::strcmp(wf, "0"));
    if (watch_first)
        for (PpPeer& P : pp_peers_) P.link->watch_from_first_frame();
    RAD_INFO("pipeline chain: a link's silence (dead after %d ms) is watched from %s (RADIANCE_PP_CHAIN_WATCH_FIRST=%s)",
             pp_peers_.empty() ? 0 : pp_peers_[0].link->opts().dead_ms,
             watch_first ? "its peer's first frame after the link started: a stage that reaches its links late is waited for "
                           "until the ready wait's bound (RADIANCE_PP_CONNECT_MS)"
                         : "the link's start", watch_first ? "1" : "0");
    /* ---- the data paths, the rings, the threads */
    const int nix = pp_link_k_ * n_lanes_;
    for (PpPeer& P : pp_peers_) {
        const int mode = pp_chain_link_mode(P.peer);
        const bool verbs = mode == 1;
        if (verbs && !P.xing.empty()) {
            sockaddr_storage a{};
            socklen_t al = sizeof a;
            char ip[INET6_ADDRSTRLEN] = "";
            if (getsockname(P.link->fd(), (sockaddr*)&a, &al) == 0 && a.ss_family == AF_INET)
                inet_ntop(AF_INET, &((sockaddr_in*)&a)->sin_addr, ip, sizeof ip);
            const char* dev = std::getenv("RADIANCE_PP_DEV");
            const char* gid = std::getenv("RADIANCE_PP_GID");
            std::string err;
            std::unique_ptr<net::DataPath> dp =
                net::verbs_open_n(*P.link, dev ? dev : "auto", ip, gid ? std::atoi(gid) : -1, P.send.data(), P.recv.data(), nix, &err);
            if (!dp) {
                RAD_ERR("pipeline chain: verbs to stage %d: %s", P.peer, err.c_str());
                return RAD_E_UNSUPPORTED;
            }
            RAD_INFO("pipeline chain: stage %d <-> %d: %s", me, P.peer, dp->describe().c_str());
            P.link->set_data_path(std::move(dp));
        }
        P.link->attach_n(P.send.data(), P.recv.data(), nix);
        if (mode == 2)   /* P3 round 2: every send ring of this link is the peer's receive ring */
            for (int ix = 0; ix < nix; ++ix)
                if (P.send[(size_t)ix]) P.link->set_shared(ix);
        if (pp_leader())
            P.link->on_control = [this](net::Msg& m) -> bool {
                if (m.h.kind == net::kFn4Ans) {
                    std::lock_guard<std::mutex> lk(pp_ans_mu_);
                    if (auto it = pp_ans_multi_.find(m.h.seq); it != pp_ans_multi_.end())   /* review F11: only a waited-for ask */
                        it->second.emplace_back((int)(int64_t)m.h.aux, std::string(m.body.begin(), m.body.end()));
                    pp_ans_cv_.notify_all();
                    return true;
                }
                if (m.h.kind == net::kFn4State) {
                    std::vector<int32_t> v(m.body.size() / sizeof(int32_t));
                    if (!v.empty()) std::memcpy(v.data(), m.body.data(), v.size() * sizeof(int32_t));
                    fn4::note_peer(v.data(), (int)v.size());
                    return true;
                }
                return false;
            };
    }
    for (PpPeer& P : pp_peers_) P.link->start();
    if (const char* sp = std::getenv("RADIANCE_PP_STAMPS"); sp && *sp) {
        const std::string path = me == 0 ? fmt("%s.leader", sp) : fmt("%s.stage%d", sp, me);
        pp_stamps_ = std::fopen(path.c_str(), "w");
        if (pp_stamps_) RAD_INFO("pipeline chain: stage busy stamps into %s", path.c_str());
    }
    if (me == 0)
        for (int ix = 0; ix < n_lanes_ * RAD_PP_N_RINGS; ++ix) g.ring[ix] = pp_send_[ix] ? pp_send_[ix] : pp_recv_[ix];
    /* the dry check's finding 20:48: nothing on the cards past the VRAM-order marker beyond its hold -- before this stage says ready */
    if (const int cs = pp_coloc_check(); cs < 0) {
        for (PpPeer& P : pp_peers_) P.link->fail(fmt("stage %d: its card allocations after its VRAM-order marker went past its hold", me));
        return cs;
    }
    /* ready on every link before the leader serves */
    const std::string who = me == 0 ? std::string("leader") : fmt("stage %d", me);
    for (PpPeer& P : pp_peers_)
        if (P.link->send(net::kReady, 0, 0, who.data(), (int64_t)who.size()) < 0) {
            RAD_ERR("pipeline chain: stage %d: %s", P.peer, P.link->why().c_str());
            return RAD_E_IO;
        }
    for (PpPeer& P : pp_peers_) {
        net::Msg m;
        const int rr = P.link->recv(&m, P.link->opts().connect_ms);
        if (rr == RAD_E_NOTFOUND && P.link->alive()) {   /* P3K: the ready wait is the bound of a peer that never starts its link */
            const int64_t ff = P.link->first_frame_ms();
            P.link->fail(fmt("stage %d did not report ready within %d ms (RADIANCE_PP_CONNECT_MS); %s", P.peer, P.link->opts().connect_ms,
                             ff >= 0 ? fmt("its first frame came %lld ms after this link started", (long long)ff).c_str()
                                     : "no frame from it since this link started"));
        }
        if (rr < 0 || m.h.kind != net::kReady) {
            RAD_ERR("pipeline chain: stage %d did not report ready: %s", P.peer, P.link->why().c_str());
            return RAD_E_IO;
        }
        if (const int64_t ff = P.link->first_frame_ms(); ff > P.link->opts().dead_ms)
            RAD_INFO("pipeline chain: stage %d's first frame came %lld ms after this stage's link to it started (past the %d ms "
                     "dead bound: it reached its links late; the silence watch started at that frame)", P.peer, (long long)ff,
                     P.link->opts().dead_ms);
    }
    pp_coloc_unmark();   /* review round 2 R2-C */
    /* P3 round 2: every peer has mapped this node's ring files (its ready came after its mapping): the names go, the memory stays */
    for (const std::string& f : pp_shm_files_) ::unlink(f.c_str());
    if (!pp_shm_files_.empty())
        RAD_INFO("pipeline chain: stage %d's %zu shared ring file(s) unlinked (mapped on both stages)", me, pp_shm_files_.size());
    pp_shm_files_.clear();
    if (pp_leader()) {
        /* the leader's control frames from here on reach every stage (not the rendezvous': those go a link at a time) */
        /* P3 round 2 (RADIANCE_PP_FAN_ASYNC, default 1): each other stage's copy through its link's own writer thread, so this
         * thread writes only the first stage's socket (0: one link after another here, as before; the bytes are the same) */
        const char* fa = std::getenv("RADIANCE_PP_FAN_ASYNC");
        const bool fan_async = !(fa && !std::strcmp(fa, "0"));
        for (PpPeer& a : pp_peers_)
            if (a.link != pp_link_.get()) {
                a.link->set_fan_async(fan_async);
                pp_link_->add_fanout(a.link);
            }
        RAD_INFO("pipeline chain: the leader's step frames and asks reach %zu more stage(s) %s (RADIANCE_PP_FAN_ASYNC=%s)",
                 pp_peers_.size() - 1, fan_async ? "through each link's writer thread" : "written in turn on this thread",
                 fan_async ? "1" : "0");
        for (int lane = 0; lane < n_lanes_; ++lane)
            sched_of(lane).set_build_hook([this, lane](const RadBatch* b) { pp_on_build(b, lane); });
        fn4::set_peer_check([this](const std::string& n, int v, std::string* why) { return pp_peer_check(n, v, why); });
    }
    std::string xs;
    for (const PpXing& x : pp_xing_)
        if (x.peer >= 0)
            xs += fmt("%sinto %d %s stage %d %lld B a row (%s)", xs.empty() ? "" : "; ", x.at, x.from == me ? "to" : "from", x.peer,
                      (long long)x.row_bytes, humanb(x.cap).c_str());
    RAD_INFO("pipeline chain: stage %d of %d is ready (--pp-stages %s, %d lane%s, %d ring(s) a lane a link): %s", me,
             cfg_.pp_nodes, cfg_.pp_stages.c_str(), n_lanes_, n_lanes_ == 1 ? "" : "s", pp_link_k_, xs.c_str());
    return RAD_OK;
}

/* A follower stage of a chain. Every step frame of the leader is replayed into its lane's builder at arrival (a lane's next
 * frame only after its last one's passes were all issued: one step in flight a lane); a run frame's PASSES -- this stage's
 * ranges, in layer order, each whole or (a long MIXED / BG / prompt pass, RADIANCE_PP_SEG_LAYERS on this node) in segments
 * at the plugin's boundaries -- wait in arrival order and each goes to the cards when:
 *   - it starts a range: the payload of the crossing into that range has landed here for its lane (no card waits on a
 *     receive; the stream runs whatever is there);
 *   - it continues a range after a segment boundary: the segment before it ran (RADIANCE_PP_SEG_AHEAD=0: done on the card)
 *     or is queued (1), so a pass from another lane can go between them; a pass that ends at a segment boundary saves into
 *     the plugin's one segment ring a rank, so it waits while another frame's range is open there (between its segments);
 *   - order: a frame that keeps its place (prompt rows or a lent piece, StepHdr bit 0, or state clears / checkpoint words)
 *     issues layers [a, b) only after every earlier such frame issued its layers below b (a later chunk of a prompt reads the
 *     KV an earlier chunk wrote at the same layer); a frame that changes a runtime switch waits for every earlier frame to
 *     finish and holds every later one (the change applies between them in their order); a decode frame passes anything else.
 * The leader's rules for the rest are the two-node follower's: the switch requests followed, the PSK plan, the clears and
 * checkpoint restores before the frame's first pass, the saves after its last. */
int Engine::chain_loop() {
    if (rad_dev_set(ranks_[0]->device) < 0) RAD_ERR("stage loop: could not bind rank 0's device");
    rad::StallWatch watch("stage", 20000);
    PpGlobal& g = pp_g();
    const int me = cfg_.pp_rank;
    const auto& H = cfg_.pp_hops;
    struct Vis { int j, lo, hi; PpXing* in; PpXing* out; };
    std::vector<Vis> vis;
    for (size_t j = 1; j + 1 < H.size(); ++j)
        if (H[j].node == me) vis.push_back({ (int)j, H[j].lo, H[j].hi, &pp_xing_[j - 1], &pp_xing_[j] });
    if (vis.empty()) {
        RAD_ERR("stage %d holds no range of --pp-stages %s", me, cfg_.pp_stages.c_str());
        return fail_loop(RAD_E_STATE);
    }
    static char ni_name[32];
    std::snprintf(ni_name, sizeof ni_name, "stage %d", me);
    std::unique_ptr<PpNodeIdle> ni_own;
    struct NiReset { Engine* e; ~NiReset() { e->pp_ni_ = nullptr; } } ni_reset{ this };
    if (pp_node_idle_open(&ni_own) > 0 && pp_ni_) {
        pp_ni_->node = ni_name;
        pp_ni_->crossing = "range inputs";
        pp_ni_->rings.clear();
        for (const Vis& v : vis)
            for (int l = 0; l < n_lanes_; ++l)
                if (v.in->ring[l]) {
                    pp_ni_->rings.push_back(v.in->ring[l]);
                    v.in->ring[l]->wait_on = 1;   /* review F7: a receive's wait on the card is counted (pre-issued passes) */
                }
    }
    pp_send_fn4_state();
    const std::vector<int32_t> segs = pp_segments();
    int64_t seg_rows = 512, seg_ahead = 0;
    bool seg_prefill = false;
    if (const char* v = std::getenv("RADIANCE_PP_SEG_PREFILL"); v && !std::strcmp(v, "1")) seg_prefill = true;
    if (const char* v = std::getenv("RADIANCE_PP_SEG_ROWS"); v && *v) seg_rows = std::max<int64_t>(1, std::atoll(v));
    if (const char* v = std::getenv("RADIANCE_PP_SEG_AHEAD"); v && *v) seg_ahead = std::min<int64_t>(1, std::max<int64_t>(0, std::atoll(v)));
    const int seg_bg = LaneSet::bg_env() > 0 && LaneSet::bg_env() < n_lanes_ ? n_lanes_ - LaneSet::bg_env() : -1;
    /* host tests only: RADIANCE_PP_SEG_TEST_WAIT_MS=N -- a range's next segment goes no sooner than N ms after the one before it
     * (the card time a host backend does not take, so other frames' passes come between); RADIANCE_PP_CHAIN_TEST_RING_RULE=0 --
     * the one-open-range rule off (the negative control of its test) */
    uint64_t seg_wait_ns = 0;
    if (const char* v = std::getenv("RADIANCE_PP_SEG_TEST_WAIT_MS"); v && *v) seg_wait_ns = (uint64_t)std::max(0LL, std::atoll(v)) * 1000000ull;
    bool ring_rule = true;
    if (const char* v = std::getenv("RADIANCE_PP_CHAIN_TEST_RING_RULE"); v && !std::strcmp(v, "0")) ring_rule = false;
    {
        std::string vs, bs;
        for (const Vis& v : vis) vs += fmt("%s[%d, %d) in from stage %d, out to stage %d", vs.empty() ? "" : "; ", v.lo, v.hi,
                                           v.in->from, v.out->to);
        for (int32_t x : segs) bs += fmt("%s%d", bs.empty() ? "" : ", ", (int)x);
        RAD_INFO("stage %d: %zu range(s) a lane step: %s; a range's pass goes to the cards once its input has landed (P3)%s%s", me,
                 vis.size(), vs.c_str(), segs.empty() ? "" : "; segment boundaries ", bs.c_str());
    }
    /* P3 round 2 (review F1): a stage of two or more ranges saves a frame's checkpoints a range at a time -- each range's layer rows
     * right behind its last pass, the rest (its last range's rows and any row of a layer it does not hold) behind the frame's last
     * pass -- so a keeps-place frame let past (lever SNH lends a follow-up turn's next chunk past a snapshot chunk) cannot rewrite
     * a range's per-sequence state (CONV / linear / window rows) before the snapshot copied it; the parts write the whole save's
     * bytes (KVManager's P70 row parts) */
    std::vector<KVManager::RowParts> range_rows;
    KVManager::RowParts rest_rows;
    int64_t range_saves = 0;
    int64_t psk_again = 0;   /* review F2: a frame's PSK plan handed over again before a later pass */
    bool psk_once = false;   /* round 2 R2-D: the negative control's form */
    if (const char* v = std::getenv("RADIANCE_PP_CHAIN_TEST_PSK_ONCE"); v && !std::strcmp(v, "1")) {
        psk_once = true;
        RAD_WARN("stage %d: RADIANCE_PP_CHAIN_TEST_PSK_ONCE=1 -- a frame's PSK plan at its first pass only (the review's negative control "
                 "for F2: a later pass may find another step in its slot)", me);
    }
    if (vis.size() > 1) {
        const KVManager& kv = ranks_[0]->kv;
        const size_t G = kv.plans().size();
        range_rows.assign(vis.size(), KVManager::RowParts(G));
        rest_rows.assign(G, {});
        for (size_t gi = 0; gi < G; ++gi) {
            const int64_t n = kv.plans()[gi].n_layers;
            if (n <= 0) continue;
            rest_rows[gi].assign((size_t)n, 1);
            for (size_t v = 0; v < vis.size(); ++v) {
                range_rows[v][gi].assign((size_t)n, 0);   /* a full-size entry: an EMPTY one would mean every row */
                for (int l = vis[v].lo; l < vis[v].hi; ++l) {
                    const int64_t r = ranks_[0]->ctx.kv_layer_index((rad_kvgroup)gi, l);
                    if (r < 0 || r >= n) continue;
                    range_rows[v][gi][(size_t)r] = 1;
                    if (v + 1 < vis.size()) rest_rows[gi][(size_t)r] = 0;
                }
            }
        }
    }
    /* payloads taken a crossing a lane (a pass that starts a range takes its crossing's next one) */
    std::vector<std::array<int64_t, RAD_PP_MAX_LANES>> taken(pp_xing_.size());
    for (auto& t : taken) t.fill(0);
    std::vector<RadEvent> ev_pool;
    auto ev_get = [&]() -> RadEvent {
        if (!ev_pool.empty()) { RadEvent e = ev_pool.back(); ev_pool.pop_back(); return e; }
        RadEvent e = nullptr;
        return rad_event_create(&e) < 0 ? nullptr : e;
    };
    struct Fr {
        net::Msg m;
        StepHdr h;
        const RadBatch* b = nullptr;
        std::vector<std::pair<int, int>> parts;
        std::vector<int> pv;              /* the range (vis index) of each part */
        size_t next = 0;
        int32_t end = INT32_MAX;
        std::vector<int32_t> clears, ck;
        std::vector<int32_t> psk_ahead, psk_rows, psk_flags;   /* the leader's PSK plan, planned at the frame's first pass */
        bool keeps = false, barrier = false, replayed = false;
        bool range_saved = false;         /* review F1: an earlier range's rows of its checkpoints were saved behind that range */
        uint64_t owed0 = 0;               /* review round 2 R2-F: since when its next range's input is owed (0: not owed) */
        RadEvent ev[2] = { nullptr, nullptr };
        uint64_t t0 = 0;
        uint64_t t_last = 0;              /* when its last pass was issued (RADIANCE_PP_SEG_TEST_WAIT_MS) */
    };
    std::deque<std::unique_ptr<Fr>> q;      /* run frames with passes to issue, and frames of a lane behind one, in arrival order */
    std::vector<uint8_t> last_req;          /* the last run frame's switch-request table */
    int64_t steps = 0, builds = 0, passes = 0, split_n = 0, jumped = 0, lane_held = 0, ring_held = 0;
    uint64_t wait_ns = 0, idle_ns = 0;
    std::vector<int32_t> ahead, rows, fl;
    /* replay a frame's build (its lane's builder) and, a run frame, prepare its passes */
    auto replay = [&](Fr& f) -> int {
        const StepHdr& h = f.h;
        BatchBuilder::Wire w;
        const size_t psk_bytes = (size_t)std::max(0, h.psk_n) * 3 * sizeof(int32_t);
        const size_t clr_bytes = (size_t)std::max(0, h.n_clears) * 2 * sizeof(int32_t);
        const size_t ck_bytes = (size_t)std::max(0, h.n_ck) * sizeof(int32_t);
        if (h.magic != kStepMagic || h.psk_n < 0 || h.n_fn4 < 0 || h.n_fn4 > kMaxFn4 || h.n_clears < 0 || h.n_clears > kMaxClears ||
            h.n_ck < 0 || f.m.body.size() < sizeof h + psk_bytes + clr_bytes + ck_bytes + sizeof w) {
            pp_link_->fail(fmt("step frame %llu: a damaged header", (unsigned long long)f.m.h.seq));
            return RAD_E_IO;
        }
        const uint8_t* p = f.m.body.data() + sizeof h;
        ahead.resize((size_t)h.psk_n);
        rows.resize((size_t)h.psk_n);
        fl.resize((size_t)h.psk_n);
        if (h.psk_n > 0) {
            std::memcpy(ahead.data(), p, (size_t)h.psk_n * 4); p += (size_t)h.psk_n * 4;
            std::memcpy(rows.data(), p, (size_t)h.psk_n * 4);  p += (size_t)h.psk_n * 4;
            std::memcpy(fl.data(), p, (size_t)h.psk_n * 4);    p += (size_t)h.psk_n * 4;
        }
        f.clears.assign((const int32_t*)p, (const int32_t*)p + (size_t)h.n_clears * 2);
        p += clr_bytes;
        f.ck.assign((const int32_t*)p, (const int32_t*)p + (size_t)h.n_ck);
        p += ck_bytes;
        std::memcpy(&w, p, sizeof w);
        p += sizeof w;
        const int64_t span_bytes = (int64_t)(f.m.body.size() - (size_t)(p - f.m.body.data()));
        if (h.lane < 0 || h.lane >= n_lanes_) {
            pp_link_->fail(fmt("step frame %llu names lane %d of %d", (unsigned long long)f.m.h.seq, h.lane, n_lanes_));
            return RAD_E_IO;
        }
        if (h.flags & (4 | 8 | 32 | 64)) {
            pp_link_->fail(fmt("step %d: a band / tail band / reverse pass, which a chain does not run", h.step));
            return RAD_E_STATE;
        }
        f.b = sched_of(h.lane).wire_replay(w, (const char*)p, span_bytes, h.run != 0);
        if (!f.b) {
            pp_link_->fail(fmt("stage %d could not replay step %d", me, h.step));
            return RAD_E_STATE;
        }
        f.replayed = true;
        ++builds;
        if (!h.run) return RAD_OK;
        if (h.psk_valid) {   /* planned at its first pass, after the frame's switch requests are followed (follower_loop's order) */
            f.psk_ahead = ahead;
            f.psk_rows = rows;
            f.psk_flags = fl;
        }
        f.keeps = (h.flags & 1) || h.n_clears > 0 || h.n_ck > 0;
        const RadBatch* b = f.b;
        const bool cold_bg = (h.flags & 128) != 0;
        const bool split = !segs.empty() && b->n_tok >= seg_rows && !cold_bg &&
                           (seg_prefill || b->phase == RAD_PHASE_MIXED || b->n_tok_decode > 0 || (seg_bg >= 0 && h.lane >= seg_bg) ||
                            (h.flags & 16));
        for (size_t v = 0; v < vis.size(); ++v) {
            int a = vis[v].lo;
            if (split)
                for (int32_t x : segs)
                    if (x > a && x < vis[v].hi) {
                        f.parts.emplace_back(a, (int)x);
                        f.pv.push_back((int)v);
                        a = x;
                    }
            f.parts.emplace_back(a, vis[v].hi);
            f.pv.push_back((int)v);
        }
        if (split) ++split_n;
        f.t0 = rad_mono_ns();
        return RAD_OK;
    };
    /* the frame's pre-pass work, before its first pass: clears, switches, checkpoint restores */
    auto pre_pass = [&](Fr& f) -> int {
        const StepHdr& h = f.h;
        for (size_t k = 0; k + 1 < f.clears.size(); k += 2) {
            const int32_t grp = f.clears[k], slot = f.clears[k + 1];
            for (auto& rk : ranks_) {
                const KVGroupPlan* gp = rk->kv.plan(grp);
                if (!gp || !gp->stateful()) continue;
                const int64_t bytes = gp->layer_bytes_per_state();
                for (int64_t l = 0; l < gp->n_layers; ++l)
                    if (void* pt = rk->kv.state_ptr(grp, (int32_t)l, slot)) rad_memset_async(pt, 0, bytes, rk->ctx.stream());
            }
        }
        if (h.n_fn4 > 0) {
            std::vector<std::string> skipped;
            const int asked = fn4::follow(h.fn4_n, h.fn4_v, std::min(h.n_fn4, (int)fn4::kSwitches), pp_fn4_taken_, &skipped);
            for (const std::string& sk : skipped)
                RAD_WARN("stage %d: the leader's switch request %s -- not taken on this node, which keeps its own value", me, sk.c_str());
            if (asked > 0) {
                int sw[fn4::kSwitches];
                if (fn4::apply_pending(h.step, sw)) fn4_apply_changes(sw);
            }
            if (asked > 0 || !skipped.empty()) pp_send_fn4_state();
        }
        /* the leader's PSK plan: handed to the plugin before EVERY pass of the frame (issue(), review F2) -- its slot is the step's
         * (step % the plugin's slots), and between this frame's two ranges another frame's first pass may register a step of the
         * same residue */
        if (!f.ck.empty()) {
            if (const int st = pp_ck_apply(f.ck.data(), (int32_t)f.ck.size(), false); st < 0) {
                pp_link_->fail(fmt("stage %d could not restore step %d's checkpoints: %s", me, h.step, rad_strerror(st)));
                return st;
            }
        }
        return RAD_OK;
    };
    auto other_frame = [&](net::Msg& m) -> int {
        if (m.h.kind == net::kFn4Ask) {
            const std::string body(m.body.begin(), m.body.end());
            const size_t tab = body.find('\t');
            std::string err;
            int verdict = -1;
            if (tab == std::string::npos) err = "a malformed ask";
            else verdict = fn4::check_node(body.substr(0, tab), std::atoi(body.c_str() + tab + 1), &err);
            if (pp_link_->send(net::kFn4Ans, m.h.seq, (uint64_t)(int64_t)verdict, err.data(), (int64_t)err.size()) < 0)
                return RAD_E_IO;
            return RAD_OK;
        }
        pp_link_->fail(fmt("stage %d got a %s frame while serving", me, net::frame_name(m.h.kind)));
        return RAD_E_IO;
    };
    /* the layer up to which frame `e` has issued its passes (all of them: past every layer) */
    auto progress = [&](const Fr& e) -> int {
        if (!e.replayed) return e.h.run ? 0 : INT32_MAX;   /* a frame behind its lane's: nothing issued yet */
        if (e.next >= e.parts.size()) return INT32_MAX;
        return e.next == 0 ? 0 : e.parts[e.next - 1].second;
    };
    auto done = [&](const Fr& e) { return e.replayed && (!e.h.run || e.next >= e.parts.size()); };
    /* a frame whose last pass ended at a segment boundary inside a range: its saved set is in the plugin's ONE segment ring of
     * each rank until its next segment restores it, so no other frame may save there meanwhile */
    auto open_range = [&](const Fr& e) {
        if (!e.replayed || !e.h.run || e.next == 0 || e.next >= e.parts.size()) return false;
        return e.parts[e.next - 1].second != vis[(size_t)e.pv[e.next - 1]].hi;
    };
    /* whether frame q[i]'s next pass may go now */
    auto ready = [&](size_t i) -> bool {
        Fr& f = *q[i];
        if (!f.replayed || !f.h.run || f.next >= f.parts.size()) return false;
        const size_t k = f.next;
        const Vis& v = vis[(size_t)f.pv[k]];
        /* a pass that ends at a segment boundary saves into the segment ring: only while no other frame holds it */
        if (f.parts[k].second != v.hi && ring_rule)
            for (size_t e = 0; e < q.size(); ++e)
                if (e != i && open_range(*q[e])) {
                    ++ring_held;
                    return false;
                }
        for (size_t e = 0; e < i; ++e) {
            const Fr& o = *q[e];
            if (done(o)) continue;
            if (f.barrier) return false;                    /* a switch change waits for every earlier frame */
            if (o.barrier) return false;                    /* ... and holds every later one */
            if (o.h.lane == f.h.lane) return false;         /* one lane's frames in their order */
            if (f.keeps && o.keeps && progress(o) < f.parts[k].second) return false;
        }
        if (f.parts[k].first == v.lo) {
            const RadPpRing* r = v.in->ring[f.h.lane];
            if (!r) return false;
            const int64_t xi = v.in->j - 1;
            return (int64_t)__atomic_load_n(&r->landed, __ATOMIC_ACQUIRE) > taken[(size_t)xi][(size_t)f.h.lane];
        }
        /* a segment after a boundary: the one before it (ahead 0) or the one before that (ahead 1) done on the card */
        if (seg_wait_ns > 0 && rad_mono_ns() - f.t_last < seg_wait_ns) return false;
        const int64_t back = (int64_t)k - 1 - seg_ahead;
        return back < 0 || !f.ev[back & 1] || rad_event_query(f.ev[back & 1]) != 0;
    };
    /* P3 round 2: why frame q[i]'s next pass does not go (ready() said no): its own input / segment (a data wait: kWaitData), or a
     * rule while its input is there -- the segment ring held by another frame's open range, a switch change's order, its lane's
     * earlier frame, a keeps-place frame below it. The loop's idle time is charged to the first frame's reason that is not data,
     * else to data: what the stop line's 'waits by cause' says. */
    enum { kWaitData = 0, kWaitRing, kWaitBarrier, kWaitLane, kWaitKeeps, kWaitSeg, kWaitN };
    static const char* const kWaitName[kWaitN] = { "its input not landed (data)", "the segment ring held by another range",
                                                   "a switch change's order", "its lane's earlier frame", "a keeps-place frame below it",
                                                   "the segment before it on the card" };
    auto why_not = [&](size_t i) -> int {
        const Fr& f = *q[i];
        const size_t k = f.next;
        const Vis& v = vis[(size_t)f.pv[k]];
        if (f.parts[k].second != v.hi && ring_rule)
            for (size_t e = 0; e < q.size(); ++e)
                if (e != i && open_range(*q[e])) return kWaitRing;
        for (size_t e = 0; e < i; ++e) {
            const Fr& o = *q[e];
            if (done(o)) continue;
            if (f.barrier || o.barrier) return kWaitBarrier;
            if (o.h.lane == f.h.lane) return kWaitLane;
            if (f.keeps && o.keeps && progress(o) < f.parts[k].second) return kWaitKeeps;
        }
        return f.parts[k].first == v.lo ? kWaitData : kWaitSeg;
    };
    /* ... and whether its input is there (a pass that starts a range: its crossing's payload landed; a later segment: always) */
    auto input_in = [&](size_t i) -> bool {
        const Fr& f = *q[i];
        const size_t k = f.next;
        const Vis& v = vis[(size_t)f.pv[k]];
        if (f.parts[k].first != v.lo) return true;
        const RadPpRing* r = v.in->ring[f.h.lane];
        return r && (int64_t)__atomic_load_n(&r->landed, __ATOMIC_ACQUIRE) > taken[(size_t)(v.in->j - 1)][(size_t)f.h.lane];
    };
    uint64_t wait_by[kWaitN] = {};
    /* review F7 (RADIANCE_PP_CHAIN_PRE_ISSUE=1; unset / 0 = off): when this stage's card has run everything it was given and the
     * OLDEST frame's next pass waits only for its input, that pass goes to the card now and its receive waits there -- the card
     * starts the moment the payload lands instead of after the host sees it and issues. One such pass at a time. No cycle: every
     * stage's pre-issued pass is its oldest frame's, whose input comes from an earlier pass of that same frame, and every other
     * pass on a card was issued with its input landed. */
    bool pre_issue = false;
    if (const char* v = std::getenv("RADIANCE_PP_CHAIN_PRE_ISSUE"); v && !std::strcmp(v, "1")) pre_issue = true;
    RadEvent card_ev = nullptr;   /* recorded behind every pass: the card has run what it was given once it completes */
    bool card_ev_set = false;
    int64_t pre_issued = 0;
    /* review F10: a stage that waits for one range input past RADIANCE_PP_STAGE_MS (default 180000) with its frame queued says which
     * and takes the chain down (heartbeats flow on through a stuck card or host upstream; the rings' device deadline is 600 s) */
    const uint64_t owed_ms = (uint64_t)env_ms("RADIANCE_PP_STAGE_MS", 180000);
    std::string owed_what;
    auto issue = [&](Fr& f) -> int {
        const size_t k = f.next;
        const Vis& v = vis[(size_t)f.pv[k]];
        const int lane = f.h.lane;
        if (k == 0) RAD_TRY(pre_pass(f));
        /* review F2: the frame's PSK plan again before each of its passes (after pre_pass's switch requests at the first);
         * RADIANCE_PP_CHAIN_TEST_PSK_ONCE=1 (round 2 R2-D, a negative control only): at its first pass alone, as cf0a40ad did */
        if (f.h.psk_valid && (k == 0 || !psk_once)) {
            const int l = fn4::psk_plan(f.h.step, f.h.psk_dec, f.h.psk_n, f.psk_ahead.data(), f.psk_rows.data(), f.psk_flags.data());
            if (l >= 0) f.end = l;
            if (k > 0) ++psk_again;
        }
        for (auto& r : ranks_) r->stager.set_layer_end(f.end);
        /* the plugin's X1 / X2 for this pass: the crossings into and out of its range */
        g.ring[lane * RAD_PP_N_RINGS + RAD_PP_X1].store(v.in->ring[lane], std::memory_order_relaxed);
        g.ring[lane * RAD_PP_N_RINGS + RAD_PP_X2].store(v.out->ring[lane], std::memory_order_relaxed);
        issue_sched_.store(&sched_of(lane), std::memory_order_release);
        pp_set_pass(lane, RAD_PP_PART_SEG, f.parts[k].first, f.parts[k].second);
        issue_what_.store(kIssueFollower, std::memory_order_release);
        step_batch_.store(f.b, std::memory_order_release);
        if (pp_ni_) {
            pp_ni_->tag(f.parts.size() > vis.size() ? PpNodeIdle::kPartSeg : PpNodeIdle::kPartPass, f.b->phase, f.b->n_seq, f.b->n_tok);
            pp_ni_->begin();
        }
        barrier_->arrive_and_wait();
        barrier_->arrive_and_wait();
        if (pp_ni_) pp_ni_->end();
        pp_set_pass(lane, RAD_PP_PART_WHOLE);
        if (f.parts[k].first == v.lo) ++taken[(size_t)(v.in->j - 1)][(size_t)lane];
        /* a range in segments: an event after each, the next one's gate */
        const bool more = k + 1 < f.parts.size() && f.pv[k + 1] == f.pv[k];
        if (more) {
            RadEvent& e = f.ev[k & 1];
            if (!e) e = ev_get();
            if (!e || rad_event_record(e, ranks_[0]->ctx.stream()) < 0) {
                RAD_ERR("stage %d: could not record step %d's segment event", me, f.h.step);
                return RAD_E_DEVICE;
            }
        }
        ++passes;
        f.next = k + 1;
        f.t_last = rad_mono_ns();
        if (pre_issue) {   /* review F7: behind every pass, so the loop can tell when the card has nothing left */
            if (!card_ev && rad_event_create(&card_ev) < 0) card_ev = nullptr;
            card_ev_set = card_ev && rad_event_record(card_ev, ranks_[0]->ctx.stream()) >= 0;
        }
        /* review F1: a range's last pass of a frame that saves, before the frame's last pass: that range's rows now */
        auto saves = [](const std::vector<int32_t>& ck) {   /* a kind-1 word among the frame's checkpoint words */
            for (size_t i = 0; i + 5 <= ck.size(); i += 5 + (size_t)std::max(0, ck[i + 2]) + (size_t)std::max(0, ck[i + 3]))
                if (ck[i] == 1) return true;
            return false;
        };
        if (!range_rows.empty() && f.parts[k].second == v.hi && f.next < f.parts.size() && saves(f.ck)) {
            if (const int st = pp_ck_apply(f.ck.data(), (int32_t)f.ck.size(), true, &range_rows[(size_t)f.pv[k]], false); st < 0) {
                pp_link_->fail(fmt("stage %d could not save step %d's checkpoint rows of [%d, %d): %s", me, f.h.step, v.lo, v.hi,
                                   rad_strerror(st)));
                return st;
            }
            f.range_saved = true;
            ++range_saves;
        }
        if (const int st = step_status_.load(std::memory_order_acquire); st < 0) {
            RAD_ERR("stage %d step %d failed: %s -- the pipeline cannot continue", me, f.h.step, rad_strerror(st));
            pp_link_->fail(fmt("stage %d's step %d failed: %s", me, f.h.step, rad_strerror(st)));
            return st;
        }
        /* busy from the range's input taken (rank 0) to its output published (the host backend notes both) */
        if (pp_stamps_ && f.parts[k].second == v.hi) {
            const RadPpRing* xi = v.in->ring[lane];
            const RadPpRing* xo = v.out->ring[lane];
            if (xi && xo && xi->taken_ns && xo->ready_ns) pp_stamp("mid", lane, f.h.step, xi->taken_ns, xo->ready_ns);
        }
        if (f.next == f.parts.size()) {
            if (!f.ck.empty())
                if (const int st = pp_ck_apply(f.ck.data(), (int32_t)f.ck.size(), true, f.range_saved ? &rest_rows : nullptr); st < 0) {
                    pp_link_->fail(fmt("stage %d could not save step %d's checkpoints: %s", me, f.h.step, rad_strerror(st)));
                    return st;
                }
            ++steps;
            if (steps == 1 || steps % 1024 == 0) {
                RAD_INFO("stage %d: %lld steps run, %lld builds replayed, %lld passes (%lld steps in segments), %lld passes went before an "
                         "older frame's", me, (long long)steps, (long long)builds, (long long)passes, (long long)split_n, (long long)jumped);
                if (const std::string sl = fn4::spin_line(); !sl.empty()) RAD_INFO("stage %d: %s (tp8 loop D61)", me, sl.c_str());
            }
            if (pp_ni_) pp_ni_->minute();
        }
        return RAD_OK;
    };
    auto stop_line = [&](const char* why) {
        RAD_INFO("stage %d: %s after %lld steps: %lld builds replayed, %lld passes (%lld steps in segments), %lld passes went before an "
                 "older frame's, %lld frames held behind their lane's, %lld polls held a segment's save behind another frame's open "
                 "range, %.1f s waiting for a range's input with passes queued, %.1f s with nothing to run (P3)", me, why, (long long)steps,
                 (long long)builds, (long long)passes, (long long)split_n, (long long)jumped, (long long)lane_held, (long long)ring_held,
                 (double)wait_ns / 1e9, (double)idle_ns / 1e9);
        std::string wb;
        for (int c = 0; c < kWaitN; ++c)
            wb += fmt("%s%s %.3f s", c ? "; " : "", kWaitName[c], (double)wait_by[c] / 1e9);
        RAD_INFO("stage %d: the waits with passes queued by cause (P3 round 2; a cause other than data = a pass whose input was there): %s",
                 me, wb.c_str());
    };
    auto clean_stop = [&](const char* why) -> int {
        if (pp_ni_) pp_ni_->stop();
        stop_line(why);
        if (pp_ck_done_[0] + pp_ck_done_[1] > 0)
            RAD_INFO("stage %d: %lld checkpoint restore(s) and %lld save(s) mirrored from the leader's steps (tp8 S6)", me,
                     (long long)pp_ck_done_[0], (long long)pp_ck_done_[1]);
        if (pre_issue)
            RAD_INFO("stage %d: %lld pass(es) pre-issued to an idle card with their receive waiting there (P3 round 2, review F7, "
                     "RADIANCE_PP_CHAIN_PRE_ISSUE=1)", me, (long long)pre_issued);
        if (psk_again > 0)
            RAD_INFO("stage %d: %lld PSK plan(s) handed to the plugin again before a frame's later pass (P3 round 2, review F2)", me,
                     (long long)psk_again);
        {   /* round 2 R2-D: the plugin's own count on this node -- passes that followed a plan, plans dropped as not matching the
             * pass, steps whose plan slot a newer step had taken (deepseek41's [15]; 0s from a plugin without lever PSK) */
            int64_t ps[fn4::kPskStats] = {};
            if (fn4::psk_stats(ps) > 0)
                RAD_INFO("stage %d: lever PSK on this node -- %lld pass(es) followed a plan, %lld plan(s) dropped as not matching the "
                         "pass, %lld step(s) found their plan slot taken by a newer step (round 2 R2-D: F2's proof wants the last two 0)",
                         me, (long long)ps[0], (long long)ps[5], (long long)ps[15]);
        }
        if (!range_rows.empty())
            RAD_INFO("stage %d: %lld range save(s) right behind a range's last pass (P3 round 2, review F1: a frame's checkpoint rows of "
                     "each earlier range saved before a later frame may run that range; the rest behind the frame's last pass)", me,
                     (long long)range_saves);
        loop_status_.store(RAD_OK, std::memory_order_release);
        stopping_.store(true, std::memory_order_release);
        if (barrier_) barrier_->abort();
        return RAD_OK;
    };
    /* a frame off the link: a step frame is replayed now unless a frame of its lane is still in the queue (one step in flight a
     * lane: that one's passes first), and a run frame queued with its passes */
    auto take = [&](net::Msg& m) -> int {
        if (m.h.kind != net::kStep) return other_frame(m) < 0 ? RAD_E_IO : RAD_OK;
        auto f = std::make_unique<Fr>();
        if (m.body.size() < sizeof f->h) { pp_link_->fail("a step frame shorter than its header"); return RAD_E_IO; }
        std::memcpy(&f->h, m.body.data(), sizeof f->h);
        f->m = std::move(m);
        if (f->h.run) {
            const size_t nb = sizeof f->h.fn4_n + sizeof f->h.fn4_v;
            std::vector<uint8_t> t(nb);
            std::memcpy(t.data(), f->h.fn4_n, sizeof f->h.fn4_n);
            std::memcpy(t.data() + sizeof f->h.fn4_n, f->h.fn4_v, sizeof f->h.fn4_v);
            f->barrier = last_req != t;
            last_req.swap(t);
            /* review F9: whether it keeps its place, from its header, before it may wait unreplayed behind its lane (replay sets the
             * same): a later keeps frame then sees this one at no progress (progress()), not as no keeps frame at all */
            f->keeps = (f->h.flags & 1) || f->h.n_clears > 0 || f->h.n_ck > 0;
        }
        bool behind = false;
        for (const auto& o : q) behind = behind || (o->h.lane == f->h.lane && !done(*o));
        if (!behind) RAD_TRY(replay(*f));
        else ++lane_held;
        if (f->h.run || !f->replayed) q.push_back(std::move(f));
        return RAD_OK;
    };
    int rc = RAD_OK;
    while (!stopping_.load(std::memory_order_acquire)) {
        watch.progress();
        stuck_beat();
        if (debug_hang_k_ > 0) debug_hang_at(steps, "stage");
        if (pp_stop_requested()) {
            RAD_INFO("stage %d: stopping on a signal after %lld steps: the other stages are told (kBye) and go down with it", me,
                     (long long)steps);
            rc = clean_stop("stopped on a signal");
            pp_close("a follower stage was stopped (SIGTERM / SIGINT)");
            break;
        }
        /* 1. the frames that came */
        bool arrived = false;
        for (;;) {
            net::Msg m;
            const int st = pp_link_->recv(&m, 0);
            if (st == RAD_E_NOTFOUND) break;
            if (st < 0) {
                if (pp_link_->peer_stopped()) {
                    RAD_INFO("stage %d: the leader stopped (%s); this node stops too", me, pp_link_->why().c_str());
                    rc = clean_stop("the leader stopped");
                } else {
                    RAD_ERR("stage %d: the link to the leader is down: %s", me, pp_link_->why().c_str());
                    stop_line("the link went down");
                    rc = fail_loop(RAD_E_IO);
                }
                break;
            }
            arrived = true;
            if (const int ts = take(m); ts < 0) { rc = fail_loop(ts); break; }
        }
        if (stopping_.load(std::memory_order_acquire) || rc < 0) break;
        /* 2. one pass, the oldest frame's that may go */
        bool issued = false, waiting = false;
        int wcause = -1;   /* P3 round 2: the first blocked frame's cause whose input is there, else data */
        for (size_t i = 0; i < q.size(); ++i) {
            Fr& f = *q[i];
            if (!f.replayed) {   /* a frame of a lane behind one: replay once the one before it is done */
                bool behind = false;
                for (size_t e = 0; e < i; ++e) behind = behind || (q[e]->h.lane == f.h.lane && !done(*q[e]));
                if (behind) continue;
                if (replay(f) < 0) { rc = fail_loop(RAD_E_STATE); break; }
                if (!f.h.run) continue;
            }
            if (done(f)) continue;
            if (!ready(i)) {
                waiting = true;
                if (wcause <= kWaitData) {
                    const int c = why_not(i);
                    if (c != kWaitData && c != kWaitSeg && input_in(i)) wcause = c;
                    else if (c == kWaitSeg && wcause < 0) wcause = kWaitSeg;
                    else if (wcause < 0) wcause = kWaitData;
                }
                continue;
            }
            for (size_t e = 0; e < i; ++e) jumped += !done(*q[e]) && q[e]->h.run && q[e]->next < q[e]->parts.size() ? 1 : 0;
            if (const int st = issue(f); st < 0) { rc = fail_loop(st); break; }
            issued = true;
            break;
        }
        if (rc < 0) break;
        while (!q.empty() && done(*q.front())) {
            for (RadEvent& e : q.front()->ev) if (e) ev_pool.push_back(e);
            q.pop_front();
        }
        if (issued || arrived) continue;
        /* 3. nothing could go: wait for a payload to land (a short nap) or for a frame (the link) */
        if (!pp_link_->alive()) continue;   /* the next recv reports it */
        const uint64_t t0 = rad_mono_ns();
        if (waiting && pre_issue && (!card_ev_set || rad_event_query(card_ev) == 1)) {
            /* review F7: the card is idle; the oldest frame's next pass, if only its input holds it, goes now and waits on the card */
            size_t oi = q.size();
            for (size_t i = 0; i < q.size(); ++i)
                if (!done(*q[i])) { oi = i; break; }
            if (oi < q.size()) {
                Fr& f = *q[oi];
                /* review round 2 R2-A: a decode frame only (no keeps bit, decode rows, at most a segment's rows): a prefill chunk's input
                 * can be a whole upstream pass away, and every decode pass landing meanwhile would queue behind it on the card */
                const bool small = !f.keeps && f.b && f.b->phase == RAD_PHASE_DECODE && f.b->n_tok < seg_rows;
                if (small && f.replayed && f.h.run && f.next < f.parts.size() && f.parts[f.next].first == vis[(size_t)f.pv[f.next]].lo &&
                    !input_in(oi) && why_not(oi) == kWaitData && (seg_wait_ns == 0 || rad_mono_ns() - f.t_last >= seg_wait_ns)) {
                    if (const int st = issue(f); st < 0) { rc = fail_loop(st); break; }
                    ++pre_issued;
                    continue;
                }
            }
        }
        if (waiting) {
            fn4::nap_us(20);
            const uint64_t dt = rad_mono_ns() - t0;
            wait_ns += dt;
            wait_by[wcause >= 0 ? wcause : kWaitData] += dt;
            if (owed_ms > 0) {   /* review F10 + round 2 R2-F: a clock a frame, from when its next range's input was first owed */
                bool late = false;
                const uint64_t now = rad_mono_ns();
                for (size_t i = 0; i < q.size() && !late; ++i) {
                    Fr& f = *q[i];
                    if (!f.replayed || !f.h.run || f.next >= f.parts.size()) continue;
                    const Vis& v = vis[(size_t)f.pv[f.next]];
                    if (f.parts[f.next].first != v.lo || input_in(i)) { f.owed0 = 0; continue; }
                    if (!f.owed0) { f.owed0 = now; continue; }
                    if (now - f.owed0 > owed_ms * 1000000ull) {
                        owed_what = fmt("the payload of the crossing into layer %d (lane %d, step %d) from stage %d", v.lo, f.h.lane,
                                        f.h.step, v.in->from);
                        RAD_ERR("stage %d has waited %llu ms for %s with its frame queued, past RADIANCE_PP_STAGE_MS=%llu: that stage or "
                                "the hop to it is stuck", me, (unsigned long long)((now - f.owed0) / 1000000ull), owed_what.c_str(),
                                (unsigned long long)owed_ms);
                        late = true;
                    }
                }
                if (late) {
                    pp_link_->fail(fmt("stage %d waited past RADIANCE_PP_STAGE_MS for %s", me, owed_what.c_str()));
                    rc = fail_loop(RAD_E_IO);
                    break;
                }
            }
        } else {
            net::Msg m;
            const int st = pp_link_->recv(&m, 50);
            idle_ns += rad_mono_ns() - t0;
            if (st == RAD_E_NOTFOUND) continue;
            if (st < 0) continue;   /* reported at the top */
            if (const int ts = take(m); ts < 0) { rc = fail_loop(ts); break; }
        }
    }
    for (auto& f : q)
        for (RadEvent& e : f->ev) if (e) ev_pool.push_back(e);
    for (RadEvent e : ev_pool) if (e) rad_event_destroy(e);
    if (card_ev) rad_event_destroy(card_ev);
    (void)idle_ns;
    return rc;
}

}  /* namespace rad */
