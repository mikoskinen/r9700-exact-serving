/* fn4_switch.cpp -- see fn4_switch.h. */
#include "fn4_switch.h"
#include "../rad_internal.h"

#include <dlfcn.h>
#include <link.h>
#if defined(__linux__)
#include <sys/prctl.h>   /* tp8 loop D63: PR_SET_TIMERSLACK */
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace rad {
namespace fn4 {

namespace {

const char* const kNames[kSwitches] = { "draft_adaptive", "gg_gemv", "aql_acq", "ds41_argather",
                                        "ds41_shexp_lane", "ds41_kvfold", "ds41_ofold", "ds41_onefill",
                                        "draft_depth0", "draft_probe", "draft_hybrid", "draft_hybrid_match",
                                        "draft_probe_backoff", "draft_lend", "draft_lend_borrow",
                                        "drafter_mx", "drafter_bf",
                                        "idx_split", "ds41_qnfold", "ds41_swfold", "draft_ctxskip",
                                        "dspark_conf", "dspark_alt", "dspark_conf_rows", "gg_pf", "f32_pf",
                                        "dspark_walk", "ds41_bi", "draft_sample", "draft_lend_hyst", "arena_d0",
                                        "draft_lend_w", "draft_occ", "draft_occ_k", "place_lf", "sched_bi_chunk",
                                        "sched_interleave", "sched_mixed_tok", "sched_short_bypass",
                                        "sched_bypass_total", "ds41_psk", "ds41_psk_k", "ds41_psk_l20",
                                        "dspark_pfctx", "ds41_psk_cr", "ds41_engdd", "sched_noa", "stage_short",
                                        "stage_pick", "place_hb", "stage_full_min", "stage_full_pick", "mhc_fuse",
                                        "ix_lds", "ix_ni", "ds41_arcoded", "sched_row_cap",
                                        "ds41_mix_wv", "ds41_gq", "ds41_e2", "sched_cb_hold_ms", "sched_cb_hold_k",
                                        "exl3_x3d", "ar_xpush", "gg_gemv_m16", "place_swap_lent", "heat_min_gain_x100",
                                        "heat_hyst_x100", "ds41_rfuse", "ds41_mix_fin", "route_copy_ov",
                                        "ds41_wmk", "ds41_moe1", "sched_tail_grid", "draft_dcap", "draft_dcap_n", "exl3_dng", "ds41_f32dec",
                                        "exl3_xr", "sched_tail_inner", "stage_lone", "draft_cost_age",
                                        "draft_short_blk", "ds41_prefetch", "ds41_attn_dec", "ds41_sphc", "ds41_sphc_attn",
                                        "ds41_sphc_seg", "pp_bg_room", "pp_bg_join_ms", "ds41_twin",
                                        "ds41_tsk", "draft_head_cut", "pp_fol_reserve", "pp_lead_seg", "pp_seg_set",
                                        "exl3_x3d_pf", "pp_tband", "pp_merge", "pp_merge_ms", "pp_rband",
                                        "sched_srf", "aql_hdp", "ds41_csplit", "sched_lane_room", "pp_send_ash",
                                        "aql_waitk", "aql_ika", "ds41_rr1", "dspark_mhr", "dspark_hs",
                                        "host_spin", "pp_bg_split", "aql_cik", "host_slack",
                                        "pp_tband_bound", "sample_narrow", "exl3_x6w", "pp_cold_bg", "sched_pub_inc", "pp_long_bg",
                                        "pp_wait_steal", "pp_bg_restore", "pp_snap_head", "pc_keep", "sched_bi_srpt", "tape_cap", "pc_unrest", "pc_entry", "pp_dha", "pp_kvf", "pp_lbp", "stage_noyield", "arena_hold", "pp_prb_x", "pp_xo_skip", "xpf_klist" };
/* Switches a plugin serves (the rest are the core's own). */
bool plugin_switch(int i) {
    return i == kGgGemv || i == kDs41Argather || i == kDs41ShexpLane || i == kDs41KvFold || i == kDs41OFold ||
           i == kDs41OneFill || i == kDrafterMx || i == kDrafterBf ||
           i == kIdxSplit || i == kDs41QnFold || i == kDs41SwFold || i == kGgPf || i == kF32Pf || i == kDsparkWalk ||
           i == kDs41Bi || i == kDs41Psk || i == kDs41PskL20 || i == kDsparkPfctx || i == kDs41PskCr || i == kDs41Engdd ||
           i == kMhcFuse || i == kIxLds || i == kIxNi || i == kDs41Arcoded || i == kDs41MixWv || i == kDs41Gq ||
           i == kDs41E2 ||
           i == kExl3X3d ||   /* exl3_x3d (62 here; 57 on ds41-x3d-eng10): the ds41-x3d exl3r4d (X3D-F) */
           i == kArXpush ||   /* ar_xpush (63, ds41-int13): libr4d's XPUSH (the FN fn4 name, ported from fn4-x3-sp3) */
           i == kGgGemvM16 ||   /* gg_gemv_m16 (64 here, 63 on ds41-a4): libr4d (lever A4) */
           i == kDs41Rfuse ||   /* ds41_rfuse (68, ds41-fuse): deepseek41 (lever FUSE-R) */
           i == kDs41MixFin ||  /* ds41_mix_fin (69, ds41-fuse): libr4d (lever FUSE-M) */
           i == kDs41Wmk ||     /* ds41_wmk (71, ds41-wmk2): libr4d (lever WMK) */
           i == kDs41Moe1 ||    /* ds41_moe1 (72 here, 71 on ds41-p1pass): deepseek41 (lever P) */
           i == kExl3Dng ||     /* exl3_dng (75 on ds41-etp-spb, 76 here after lever G): exl3r4d (SPB-G) */
           i == kDs41F32Dec ||  /* ds41_f32dec (73 on ds41-etp-spd, 77 here after the night stack): libr4d (lever SPD-F) */
           i == kExl3Xr ||      /* exl3_xr (73 on ds41-etp-xr, 78 here after night stack 2): exl3r4d (lever XR / SPC order 3) */
           i == kDs41Prefetch ||  /* ds41_prefetch (83, tp8 loop D24): deepseek41 */
           i == kDs41AttnDec ||   /* ds41_attn_dec (84, tp8 loop D26): libr4d */
           i == kDs41Sphc || i == kDs41SphcAttn || i == kDs41SphcSeg ||   /* tp8 loop P25s (85-87): deepseek41's SP route */
           i == kDs41Twin ||   /* tp8 loop P30t (90): deepseek41's twins */
           i == kDs41Tsk ||     /* ds41_tsk (91 here after PREFILL's 85-90; 83 on ds41-drafter round 15): libr4d (lever TSK) */
           i == kExl3X3dPf ||   /* exl3_x3d_pf (96, tp8 loop PX1): exl3r4d (A10) */
           i == kDs41Csplit ||  /* ds41_csplit (103, tp8 loop P47): deepseek41 */
           i == kDs41Rr1 ||     /* ds41_rr1 (108, DRAFTER round 54, lever RR1): deepseek41 */
           i == kDsparkMhr ||   /* dspark_mhr (109, tp8 loop R45): deepseek41 (levers DMR / DML / DOF) */
           i == kDsparkHs ||    /* dspark_hs (110, tp8 loop R45): deepseek41 (lever DHS, DRAFTER round 57) */
           i == kExl3X6w;       /* exl3_x6w (117, tp8 loop X6w-S): exl3r4d (X6w's per-row dots, rule B) */
}

/* One loaded object's hooks; accepts and value may be absent (a plugin built before them). */
struct Hooks {
    int (*sw)(const char*, int) = nullptr;
    int (*accepts)(const char*, int) = nullptr;
    int (*value)(const char*, int*) = nullptr;
    /* lever PSK design 2 (deepseek41's rad_psk_plan), absent elsewhere */
    int (*psk_plan)(int, long long, int, const int32_t*, const int32_t*) = nullptr;
    int (*psk_stats)(long long*, int) = nullptr;   /* its live counters (ds41-int7-pskglue) */
    int (*pfctx_stats)(long long*, int) = nullptr; /* lever PSK-DS's (ds41-pskl20) */
    /* lever PSK-CR (ds41-pskcr): the plan with each prefill sequence's replay flag (rad_psk_plan2), and the rows a replay
     * reaches back from its end (rad_psk_cr_reach) */
    int (*psk_plan2)(int, long long, int, const int32_t*, const int32_t*, const int32_t*) = nullptr;
    int (*psk_cr_reach)(void) = nullptr;
    int (*engdd_stats)(long long*, int) = nullptr; /* lever E1's live counters (deepseek41's rad_engdd_stats, ds41-e1) */
    int (*i9b_stats)(long long*, int) = nullptr;   /* levers M1 / IX-NI (deepseek41's rad_i9b_stats, ds41-int9b) */
    int (*ix_stats)(long long*, int) = nullptr;    /* levers IX-LDSR2 / IX-NI (libr4d's rad_ix_stats, ds41-int9b) */
    int (*arc_stats)(long long*, int) = nullptr;   /* lever ARC (libr4d's rad_arc_stats, ds41-int10) */
    int (*i11_stats)(long long*, int) = nullptr;   /* levers 1U-GQ / 1U-E2 (deepseek41's rad_i11_stats, ds41-int11) */
    int (*mx_stats)(long long*, int) = nullptr;    /* lever 1U-MX (libr4d's rad_mx_stats, ds41-int11) */
    int (*rfuse_stats)(long long*, int) = nullptr; /* lever FUSE-R (deepseek41's rad_rfuse_stats, ds41-fuse) */
    int (*fuse_stats)(long long*, int) = nullptr;  /* levers FUSE-M / FUSE-R (libr4d's rad_fuse_stats, ds41-fuse) */
    int (*wmk_stats)(long long*, int) = nullptr;   /* lever WMK (libr4d's rad_wmk_stats, ds41-wmk2) */
    /* lever XR (exl3r4d's rad_host_pool_ranges, ds41-etp-xr): a rank's pinned host pools */
    int (*host_pools)(int, int, const unsigned long long*, const unsigned long long*) = nullptr;
    int (*ckpt_conv)(int, const void**, int*) = nullptr;   /* lever TI (ds41-pf2): rad_ckpt_conv_src */
};

struct State {
    /* draft_adaptive: the scheduler's window (-1 until one registers); gg_gemv: the plugins' value as last read
     * (state_json reads it live); aql_acq: the switch once set, -1 = the environment's rule. */
    std::atomic<int> val[kSwitches];
    std::atomic<int> draft_capable{-1};      /* -1 no scheduler registered, 0 / 1 */
    std::atomic<int> draft_configured{0};    /* --draft-window adaptive at start */
    std::atomic<int> hybrid_capable{-1};     /* -1 no scheduler registered, 0 / 1 */
    std::atomic<int> conf_capable{-1}, alt_capable{-1};   /* dspark_conf / dspark_alt: -1 no engine registered */
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> applied_step{-1};
    std::atomic<int64_t> cnt[8];   /* note_draft_counts */
    std::atomic<int64_t> dcap[2];  /* note_draft_dcap (SPB) */
    std::atomic<int> lend_capable{-1};   /* -1 no scheduler registered, 0 / 1 */
    std::atomic<int64_t> lend[18];       /* note_lend_sched [0, 9), 16 and 17, note_lend_engine [9, 16) */
    std::atomic<int64_t> acc[4];         /* note_draft_accept */
    std::atomic<int> ctxskip_capable{-1};   /* -1 no engine registered, 0 / 1, 2 refused under lanes (tp8 S5) */
    std::atomic<int> arena_d0_capable{-1};  /* lever Z0-A: -1 no engine registered, 0 / 1 */
    std::atomic<int> draft_w_capable{-1};   /* lever Z0-W: -1 no engine registered, 0 / 1 */
    std::atomic<int> place_lf_capable{-1};  /* lever LF: -1 no engine registered, 0 / 1 */
    std::atomic<int> swl_capable{-1};       /* levers SWL / L2 (ds41-swl): -1 no engine registered, 0 / 1 */
    std::atomic<int64_t> lendw[5];          /* note_lend_w */
    std::atomic<int64_t> ctxs[8];        /* note_ctxskip */
    std::atomic<int> sample_capable{-1};   /* draft_sample: -1 no engine registered, 0 / 1 */
    std::atomic<int64_t> smp[6];         /* note_sample */
    /* lever DST (sched_register): --prefill-interleave as configured (-1 auto), the shared budget, whether a shared
     * step exists (-1 no scheduler registered), the chunk quantum */
    std::atomic<int> il_flag{0};
    std::atomic<int> mixed_start{-1}, mixed_capable{-1}, quantum{16};
    std::atomic<int> max_tok{0};                            /* sched_short_bypass's ceiling */
    std::atomic<int64_t> dst[2];                            /* note_sched_dst: bypassed, turned away */
    std::atomic<int64_t> noa[kNoaCounts];                   /* note_sched_noa (lever NOA) */
    std::atomic<int64_t> cap[kCapCounts];                   /* note_sched_cap (lever CAP48) */
    std::atomic<int64_t> cbh[kCbhCounts];                   /* note_sched_cbh (lever CBH) */
    std::atomic<int64_t> rco[3];                            /* note_rco (lever RCO): recordings, copies, freed */
    std::atomic<int64_t> tg[kTailGridCounts];               /* note_sched_tail_grid (lever G) */
    std::atomic<int64_t> cone1[4];                          /* note_cone1 (lever CONE1): merged, no_room, target_in_way, cut_back */
    std::atomic<int> stage_capable{-1}, hb_capable{-1};     /* lever SA / HB: -1 no engine registered, 0 / 1 */
    std::atomic<int64_t> sahb[kSahbRanks][kSahbN];          /* note_sahb */
    std::atomic<int> sahb_ranks{0};
    std::atomic<int> sp_capable{-1};                        /* lever SP: -1 no engine registered, 0 / 1 */
    std::atomic<int64_t> sp[kSahbRanks][kSpN];              /* note_sp */
    std::atomic<int> sp_ranks{0};
    /* tp8 loop D23 (draft_short_blk): the short block lengths the drafter declared (bit N = N rows), 0 = none served;
     * -1 until an engine registered; and the query passes the switch moved, their rows */
    std::atomic<int64_t> short_mask{-1};
    std::atomic<int64_t> reserve_mask{-1};   /* tp8 loop IDEAS #9 (pp_fol_reserve): the follower's boundaries, -1 unregistered */
    std::atomic<int> lseg_capable{-1};       /* tp8 loop D32 (pp_lead_seg): the leader's boundaries taken, -1 unregistered, 0 / 1 */
    std::atomic<int> tband_capable{-1};      /* tp8 loop D39 (pp_tband): the leader took RADIANCE_PP_TAIL_BAND=1, -1 unregistered, 0 / 1 */
    std::atomic<int> segset_n{-1};           /* tp8 loop D33 (pp_seg_set): the follower's boundaries inside W(h, t), -1 unregistered */
    std::atomic<int64_t> shb[2];
    std::atomic<int> frsp_nm{-1};             /* DRAFTER round 129, probe FRSP: -1 unregistered, else the thresholds' count */
    std::atomic<int32_t> frsp_m[4];
    std::atomic<int64_t> frsp[kFrspN];
    std::mutex mu;
    int  want[kSwitches];
    bool pend[kSwitches];
    /* tp8 S4: requests applied (apply_pending), each switch's count and last value -- what a
     * pipeline's leader ships; and the follower's applied values as it last reported them. */
    uint32_t req_n[kSwitches] = {};
    int32_t  req_v[kSwitches] = {};
    int      peer_n = 0;
    int32_t  peer_v[kSwitches] = {};
    bool any_pending = false;
    /* any_pending as seen without the lock: the scheduler thread tests it every step release and
     * takes the lock only when a request queued something. */
    std::atomic<bool> queued{false};
    bool bump = false;   /* "epoch_bump": a new epoch with no switch changed (re-records like a flip) */
    /* The plugins' hooks. Looked for again while none has been found: a request may come before the
     * engine loaded its plugins. */
    bool scanned = false;
    std::vector<Hooks> hooks;
    State() {
        for (int i = 0; i < kSwitches; ++i) {
            val[i].store(-1, std::memory_order_relaxed);
            want[i] = 0;
            pend[i] = false;
        }
        for (auto& c : cnt) c.store(0, std::memory_order_relaxed);
        for (auto& c : dcap) c.store(0, std::memory_order_relaxed);
        for (auto& c : shb) c.store(0, std::memory_order_relaxed);
        for (auto& c : lend) c.store(0, std::memory_order_relaxed);
        for (auto& c : acc) c.store(0, std::memory_order_relaxed);
        for (auto& c : ctxs) c.store(0, std::memory_order_relaxed);
        for (auto& c : smp) c.store(0, std::memory_order_relaxed);
        for (auto& c : dst) c.store(0, std::memory_order_relaxed);
        for (auto& c : noa) c.store(0, std::memory_order_relaxed);
        for (auto& c : cap) c.store(0, std::memory_order_relaxed);
        for (auto& c : cbh) c.store(0, std::memory_order_relaxed);
        for (auto& c : rco) c.store(0, std::memory_order_relaxed);
        for (auto& c : tg) c.store(0, std::memory_order_relaxed);
        for (auto& r : sahb)
            for (auto& c : r) c.store(0, std::memory_order_relaxed);
        for (auto& r : sp)
            for (auto& c : r) c.store(0, std::memory_order_relaxed);
    }
};

State& st() {
    static State* s = new State();
    return *s;
}

int collect(struct dl_phdr_info* info, size_t, void* data) {
    auto* paths = static_cast<std::vector<std::string>*>(data);
    if (info->dlpi_name && *info->dlpi_name) paths->emplace_back(info->dlpi_name);
    return 0;
}

template <typename F>
F sym(void* h, const char* name) {
    dlerror();
    void* f = dlsym(h, name);
    F fn = nullptr;
    if (f && !dlerror()) std::memcpy(&fn, &f, sizeof f);
    return fn;
}

/* Every loaded object that exports rad_fn4_switch: the kernel and architecture plugins are
 * dlopen'ed RTLD_LOCAL, so their symbols are reached through their own handles. Under s.mu. */
void find_hooks(State& s) {
    if (s.scanned && !s.hooks.empty()) return;
    s.scanned = true;
    std::vector<std::string> paths;
    dl_iterate_phdr(collect, &paths);
    for (const std::string& p : paths) {
        void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_NOLOAD);
        if (!h) continue;
        Hooks k;
        k.sw = sym<int (*)(const char*, int)>(h, "rad_fn4_switch");
        if (k.sw) {
            k.accepts = sym<int (*)(const char*, int)>(h, "rad_fn4_accepts");
            k.value = sym<int (*)(const char*, int*)>(h, "rad_fn4_value");
            k.psk_plan = sym<int (*)(int, long long, int, const int32_t*, const int32_t*)>(h, "rad_psk_plan");
            k.psk_stats = sym<int (*)(long long*, int)>(h, "rad_psk_stats");
            k.pfctx_stats = sym<int (*)(long long*, int)>(h, "rad_dspark_pfctx_stats");
            k.psk_plan2 = sym<int (*)(int, long long, int, const int32_t*, const int32_t*, const int32_t*)>(h, "rad_psk_plan2");
            k.psk_cr_reach = sym<int (*)(void)>(h, "rad_psk_cr_reach");
            k.engdd_stats = sym<int (*)(long long*, int)>(h, "rad_engdd_stats");
            k.i9b_stats = sym<int (*)(long long*, int)>(h, "rad_i9b_stats");
            k.ix_stats = sym<int (*)(long long*, int)>(h, "rad_ix_stats");
            k.arc_stats = sym<int (*)(long long*, int)>(h, "rad_arc_stats");
            k.i11_stats = sym<int (*)(long long*, int)>(h, "rad_i11_stats");
            k.mx_stats = sym<int (*)(long long*, int)>(h, "rad_mx_stats");
            k.rfuse_stats = sym<int (*)(long long*, int)>(h, "rad_rfuse_stats");
            k.fuse_stats = sym<int (*)(long long*, int)>(h, "rad_fuse_stats");
            k.wmk_stats = sym<int (*)(long long*, int)>(h, "rad_wmk_stats");
            k.host_pools = sym<int (*)(int, int, const unsigned long long*, const unsigned long long*)>(h, "rad_host_pool_ranges");
            k.ckpt_conv = sym<int (*)(int, const void**, int*)>(h, "rad_ckpt_conv_src");
            bool dup = false;
            for (const Hooks& g : s.hooks) dup = dup || g.sw == k.sw;
            if (!dup) s.hooks.push_back(k);
        }
        dlclose(h);   /* the NOLOAD reference only; the object stays loaded */
    }
}

/* The value the plugins apply for switch i: the first that reports one, or -1 when none serves it. Under s.mu. */
int plugin_value(State& s, int i) {
    find_hooks(s);
    for (const Hooks& k : s.hooks) {
        int v = 0;
        if (k.value && k.value(kNames[i], &v) > 0) return v;
    }
    return -1;
}

int env_sched_bi() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_SCHED_BI_CHUNK");
        return e && e[0] >= '0' && e[0] <= '4' && !e[1] ? e[0] - '0' : 0;
    }();
    return env;
}

/* Lever CAP48: RADIANCE_DECODE_ROW_CAP at start, 0 .. 4096 (0 / unset: off); anything else is said once and means off. */
int env_row_cap() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_DECODE_ROW_CAP");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (!std::isdigit((unsigned char)e[0]) || (end && *end) || v < 0 || v > 4096) {
            std::fprintf(stderr, "radiance: scheduler: RADIANCE_DECODE_ROW_CAP=%s is not 0 .. 4096: no decode row cap\n", e);
            return 0;
        }
        return (int)v;
    }();
    return env;
}

/* Lever CBH: RADIANCE_SCHED_CB_HOLD_MS at start, 0 .. 60000 (0 / unset: off), and RADIANCE_SCHED_CB_HOLD_K, 2 .. 64 (unset: 2);
 * anything else is said once and means off / 2. */
int env_int(const char* name, int lo, int hi, int dflt, const char* what) {
    const char* e = std::getenv(name);
    if (!e || !*e) return dflt;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (!std::isdigit((unsigned char)e[0]) || (end && *end) || v < lo || v > hi) {
        std::fprintf(stderr, "radiance: scheduler: %s=%s is not %d .. %d: %s\n", name, e, lo, hi, what);
        return dflt;
    }
    return (int)v;
}
int env_cb_hold_ms() {
    static const int env = env_int("RADIANCE_SCHED_CB_HOLD_MS", 0, 60000, 0, "no co-batch hold");
    return env;
}
int env_cb_hold_k() {
    static const int env = env_int("RADIANCE_SCHED_CB_HOLD_K", 2, 64, 2, "a hold ends at 2 waiting");
    return env;
}

int env_acq() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_AQL_ACQ");
        return !e ? 0 : !std::strcmp(e, "rule") ? 1 : !std::strcmp(e, "rule-w") ? 2 : 0;
    }();
    return env;
}

/* Lever RCO: RADIANCE_AQL_ROUTE_OV=1 at start (anything else, or unset, is 0). */
int env_rco() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_AQL_ROUTE_OV");
        return e && !std::strcmp(e, "1") ? 1 : 0;
    }();
    return env;
}

/* Lever G (ds41-tailgrid): RADIANCE_SCHED_TAIL_GRID=128 / 256 / 512 / 1024 / 2048 at start (anything else, or unset, is 0). */
int env_tail_grid() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_SCHED_TAIL_GRID");
        const long v = e && *e ? std::strtol(e, nullptr, 10) : 0;
        return tail_grid_ok((int)v) ? (int)v : 0;
    }();
    return env;
}

/* tp8 loop U1 (upstream 8f2e511f): RADIANCE_AQL_HDP_FLUSH=1 at start (anything else, or unset, is 0). */
int env_aql_hdp() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_AQL_HDP_FLUSH");
        return e && !std::strcmp(e, "1") ? 1 : 0;
    }();
    return env;
}

/* tp8 loop P44: RADIANCE_SCHED_SRF=1 / 2 at start (anything else, or unset, is 0). */
int env_sched_srf() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_SCHED_SRF");
        return e && !std::strcmp(e, "1") ? 1 : e && !std::strcmp(e, "2") ? 2 : 0;
    }();
    return env;
}

/* tp8 loop P46: RADIANCE_PP_SEND_ASH=N rows (N >= 1) at start = 1 (the staging buffers are allocated); unset / 0 / anything
 * else = 0, and 1 is refused (nothing to send through). */
int env_pp_send_ash() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PP_SEND_ASH");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long long n = std::strtoll(e, &end, 10);
        return end && !*end && n > 0 ? 1 : 0;
    }();
    return env;
}

/* tp8 loop W1s: RADIANCE_AQL_WAITK at start, the AQL backend's parse (rad::aql::waitk_mode_of): unset / empty / 0 / negative / not a
 * number = 0, 1 = event waits, 2 or more = event + ride waits. */
int env_aql_waitk() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_AQL_WAITK");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end == e || v <= 0) return 0;
        return v >= 2 ? 2 : 1;
    }();
    return env;
}

/* tp8 loop W3s: RADIANCE_AQL_IKA=1 at start (anything else, or unset, is 0) -- the AQL backend's own read (aql.cpp ika_on). */
int env_aql_ika() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_AQL_IKA");
        return e && e[0] == '1' ? 1 : 0;
    }();
    return env;
}

/* tp8 loop W9: RADIANCE_AQL_CIK=1 or 2 at start (anything else, or unset, is 0) -- lever CIK's env (aql.cpp cik_on also needs lever IKA). */
int env_aql_cik() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_AQL_CIK");
        return e && (e[0] == '1' || e[0] == '2') ? 1 : 0;
    }();
    return env;
}

/* DRAFTER round 79 (lever SNW): RADIANCE_SAMPLE_NARROW=1 (anything else, or unset, is 0). Read where it is asked (a sampler's
 * declare, a run while the switch was never set: once a step), not cached, so a host test can declare both ways in one process. */
int env_sample_narrow() {
    const char* e = std::getenv("RADIANCE_SAMPLE_NARROW");
    return e && e[0] == '1' && !e[1] ? 1 : 0;
}

/* tp8 loop D63: RADIANCE_HOST_SLACK=v at start, v = 0 .. 1000 (a thread's timer slack in us; 0 = its default); unset / empty = 0;
 * anything else is said once and means 0 (every thread keeps its default slack, as before). */
int env_host_slack() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_HOST_SLACK");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (!std::isdigit((unsigned char)e[0]) || (end && *end) || v < 0 || v > 1000) {
            std::fprintf(stderr, "radiance: RADIANCE_HOST_SLACK=%s is not 0 .. 1000 (us): every thread keeps its default timer slack (tp8 loop D63)\n", e);
            return 0;
        }
        return (int)v;
    }();
    return env;
}

/* tp8 loop D61: RADIANCE_HOST_SPIN=v at start, v = N + 256 x M (+ 4096: tp8 loop D91, lever SAI; + 8192 x L with it: tp8 loop D91b,
 * SAI's load bound) as the switch takes (0 .. 8191, and 8192 .. 524287 with bit 4096); unset / empty = 0; anything else is said once and
 * means 0 (every wait blocks at once, as before). */
int env_host_spin() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_HOST_SPIN");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (!std::isdigit((unsigned char)e[0]) || (end && *end) || v < 0 || v > 524287 || (v > 8191 && !(v & 4096))) {
            std::fprintf(stderr, "radiance: RADIANCE_HOST_SPIN=%s is not 0 .. 8191 (N + 256 x M + 4096 x S) or that with S 1 + 8192 x L, "
                                 "L 1 .. 63: every wait blocks at once and every frame goes before its head's issue, as before (tp8 loop "
                                 "D61 / D91 / D91b)\n", e);
            return 0;
        }
        return (int)v;
    }();
    return env;
}

/* tp8 loop P58 (lever CDP): RADIANCE_PP_COLD_BG=N at start, N 0 .. 8 BG lanes (anything else, or unset, is 0). */
int env_pp_cold_bg() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PP_COLD_BG");
        if (!e || !*e) return 0;
        if (e[1] == 0 && e[0] >= '0' && e[0] <= '8') return e[0] - '0';
        std::fprintf(stderr, "radiance: RADIANCE_PP_COLD_BG=%s is not 0 .. 8 (the BG lanes a lone cold prompt may use): 0 (tp8 loop P58)\n", e);
        return 0;
    }();
    return env;
}

/* tp8 loop P59b (lever LBG): RADIANCE_PP_LONG_BG=N at start, N 0 .. 8 BG lanes; tp8 loop R79: N + 16 (LBT) / + 32 (LBN) / + 48 with
 * N 1 .. 8; tp8 loop P79b: + 64 (LBW) on any of them (pp_long_bg_ok; anything else, or unset, is 0). */
int env_pp_long_bg() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PP_LONG_BG");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end && !*end && pp_long_bg_ok((int)v)) return (int)v;
        std::fprintf(stderr, "radiance: RADIANCE_PP_LONG_BG=%s is not 0 .. 8 (the BG lanes a long prompt under load may use) or N + 16 / "
                             "+ 32 / + 48 with N 1 .. 8 (tp8 loop R79: through the hold / no time hold), + 64 on any (tp8 loop P79b: span "
                             "pieces on idle BG lanes), + 128 x k with k 1 .. 16 on any (tp8 loop P86: LBA), + 4096 on any (tp8 loop P107: HXP), "
                             "+ 8192 (tp8 loop D129: CRL), + 16384 (tp8 loop D137: BGN), + 32768 / + 65536 (tp8 loop P107b: HRB), + 131072 (tp8 loop P107c: HRW): 0 "
                             "(tp8 loop P59b)\n", e);
        return 0;
    }();
    return env;
}

/* tp8 loop P65 (lever WST): RADIANCE_PP_WAIT_STEAL=D at start, D 0 .. 8, or D + 256 = 257 .. 264 (tp8 loop P76, lever WSH: also requests
 * their lane's --prefill-interleave hold keeps out), + 512 on either = 513 .. 520 / 769 .. 776 (tp8 loop P80, lever WSL: the bound
 * shrinks at low load); anything else, or unset, is 0. */
int env_pp_wait_steal() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PP_WAIT_STEAL");
        if (!e || !*e) return 0;
        if (e[1] == 0 && e[0] >= '0' && e[0] <= '8') return e[0] - '0';
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end && !*end && v > 8 && v <= 1023 && pp_wait_steal_ok((int)v)) return (int)v;
        std::fprintf(stderr, "radiance: RADIANCE_PP_WAIT_STEAL=%s is not 0 .. 8 (the decode lanes' live-count bound for taking a waiting "
                             "request), 257 .. 264 (the bound + 256: also out of a lane's prefill hold, tp8 loop P76) or either + 512 "
                             "(513 .. 520 / 769 .. 776: the bound shrinks at low load, tp8 loop P80): 0 (tp8 loop P65)\n", e);
        return 0;
    }();
    return env;
}

/* tp8 loop P67 (lever RBG): RADIANCE_PP_BG_RESTORE=1 at start; 2 = + tp8 loop P77 (lever RBH: a restore entry with no BG lane to take it
 * is held for one, its snapshot pinned); anything else, or unset, is 0. */
int env_pp_bg_restore() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PP_BG_RESTORE");
        if (!e || !*e) return 0;
        if (e[1] == 0 && e[0] >= '0' && e[0] <= '2') return e[0] - '0';
        std::fprintf(stderr, "radiance: RADIANCE_PP_BG_RESTORE=%s is not 0 / 1 / 2 (a follow-up turn's restore lent to a BG lane; 2: held for "
                             "one, tp8 loop P77): 0 (tp8 loop P67)\n", e);
        return 0;
    }();
    return env;
}

/* tp8 loop P70: RADIANCE_PP_SNAP_HEAD=1 at start (anything else, or unset, is 0). */
int env_pp_snap_head() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PP_SNAP_HEAD");
        if (!e || !*e) return 0;
        if (e[1] == 0 && (e[0] == '0' || e[0] == '1')) return e[0] - '0';
        std::fprintf(stderr, "radiance: RADIANCE_PP_SNAP_HEAD=%s is not 0 / 1 (a follow-up turn's snapshot saved by node part, no "
                             "commit hold): 0 (tp8 loop P70)\n", e);
        return 0;
    }();
    return env;
}

/* tp8 loop P82 (lever PCK): RADIANCE_PC_KEEP=0 .. 19 at start (anything else, or unset, is 0). */
int env_pc_keep() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PC_KEEP");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end && !*end && v >= 0 && v <= 19) return (int)v;
        std::fprintf(stderr, "radiance: RADIANCE_PC_KEEP=%s is not 0 .. 19 (P + 4 x R: the prefix cache's retention P and free "
                             "reserve R): 0 (tp8 loop P82)\n", e);
        return 0;
    }();
    return env;
}

/* tp8 loop D103 (lever UNR3 in process): RADIANCE_PREFIX_UNREST at start, parsed as the prefix cache parses it (core/mem/prefix.h:
 * unset / empty / leading 0 = 0, exactly 3 = 3, anything else = 1). */
int env_pc_unrest() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PREFIX_UNREST");
        return !(e && *e && *e != '0') ? 0 : (e[0] == '3' && e[1] == 0) ? 3 : 1;
    }();
    return env;
}

/* tp8 loop D116 (lever PCE in process): RADIANCE_PREFIX_ENTRY_TOKENS at start as a number 0 .. 4096 (anything else, or unset, is 0 =
 * the groups' lcm); the prefix cache itself takes it only as a multiple of the lcm above it (core/mem/prefix.cpp, D110). */
int env_pc_entry() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PREFIX_ENTRY_TOKENS");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        return end && !*end && v >= 0 && v <= 4096 ? (int)v : 0;
    }();
    return env;
}

/* tp8 loop D117 (lever DHA without the LSO ring): RADIANCE_PP_DHA at start, 1 = on (anything else, or unset, is 0 = today). */
int env_pp_dha() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PP_DHA");
        return e && e[0] == '1' && e[1] == 0 ? 1 : 0;
    }();
    return env;
}

/* tp8 build lane (lever KVF): RADIANCE_PP_KV_CHECK_THREADS at start, 2 .. 64 threads (anything else, or unset, is 0 = today). */
int env_pp_kvf() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PP_KV_CHECK_THREADS");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        return end && !*end && v >= 2 && v <= 64 ? (int)v : 0;
    }();
    return env;
}

/* tp8 build lane (lever LBP): RADIANCE_PP_LBP at start, 1 = on, 2 = on in SRB's order (tp8 loop PREFILL round 97, lever LBO); + 4 =
 * lever LBL (tp8 loop D127: 4 / 5 / 6 = LBL alone / with LBP / with LBO); anything else, or unset, is 0 = today. */
int env_pp_lbp() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PP_LBP");
        if (e && (e[0] == '1' || e[0] == '2' || e[0] == '4' || e[0] == '5' || e[0] == '6') && e[1] == 0) return e[0] - '0';
        /* tp8 loop D141 (lever LBK): 9 .. 30 = a pull form + 8 x K */
        char* end = nullptr;
        const long v = e && *e ? std::strtol(e, &end, 10) : 0;
        if (end && !*end && v >= 8 && v < 32 && ((v & 3) == 1 || (v & 3) == 2)) return (int)v;
        return 0;
    }();
    return env;
}

/* tp8 loop R107 (lever SNY): RADIANCE_STAGE_NOYIELD at start, 1 = on (anything else, or unset, is 0 = today); tp8 loop D154 (lever
 * FSA): 8 .. 13 and 24 .. 29 too (the switch's FSA values), D160 (lever FS1) 40 .. 45 and 56 .. 61; 2 .. 5 stay 0 here as before
 * (EKP's start form is RADIANCE_STAGE_KEEP_EARLY). */
int env_stage_noyield() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_STAGE_NOYIELD");
        if (e && e[0] == '1' && e[1] == 0) return 1;
        char* end = nullptr;
        const long v = e && *e ? std::strtol(e, &end, 10) : 0;
        return end && !*end && v >= 8 && v <= 1021 && stage_noyield_ok((int)v) ? (int)v : 0;   /* D160: + 32 -> 61; D181: + 64 x K -> 253; D186: + 256 -> 509; D179: + 512 -> 1021 (PHS) */
    }();
    return env;
}

/* tp8 loop D151 (lever ALH): RADIANCE_ARENA_ALH_MS=H at start, H 1 .. 60000 (anything else, or unset, is 0 = today). */
int env_arena_hold() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_ARENA_ALH_MS");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        return end && !*end && v >= 1 && v <= 60000 ? (int)v : 0;
    }();
    return env;
}

/* tp8 loop D156 (lever XSK, DECODE round 125): RADIANCE_PP_XO_SKIP=0 .. 127 at start (anything else, or unset, is 0 = today; bit 4:
 * tp8 loop D158, DECODE round 127; + 8 x K: tp8 loop D171, lever FSB, DECODE round 135). */
int env_pp_xo_skip() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PP_XO_SKIP");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        return end && !*end && v >= 0 && v <= 2047 && pp_xo_skip_ok((int)v) ? (int)v : 0;   /* + 8 x K (+ 128): tp8 loop D171 (lever FSB); + 256 x J: D176 (FSP) */
    }();
    return env;
}

/* dev1129 XPF (lever XKP, 29.11.): RADIANCE_XPF_KLIST=0 .. 127 at start (anything else, or unset, is 0 = today). */
int env_xpf_klist() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_XPF_KLIST");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        return end && !*end && xpf_klist_ok((int)v) ? (int)v : 0;
    }();
    return env;
}

/* PREFILL TEAM 1126 build round 2 (levers PWD / PTU) + PREFILL round 112 (bits 8 PEL / 16 TFL) + PREFILL round 113 (bit 32 FPIE):
 * + bits 64 / 128 / 256 FEL (+ the cone fill, + armed passes) + PREFILL round 114 bits 512 IFL / 1024 FRL / 2048 FRL's armed cone + PREFILL round 115 bit 4096 FLH
 * + PREFILL round 116 bit 8192 PSS + PREFILL round 117 bit 16384 PFR + PREFILL round 118 bit 32768 SSO + PREFILL round 119 bit
 * 65536 HLE + bit 131072 RGH + PREFILL round 120 bit 262144 LIR + PREFILL round 122 bit 524288 VHI + PREFILL round 123 bit 1048576 RKL
 * + PREFILL round 124 bit 2097152 RKR + bit 4194304 FLIR + PREFILL round 126 bit 8388608 RKG + PREFILL round 127 bit 16777216 BVD + PREFILL round 128 bit 33554432 LRL + DECODE round 147 bits 26 .. 30 PLG (tp8 loop D203: + 67108864 x K, K 1 .. 15, + 1073741824 with K): RADIANCE_PP_PRB_X at start, 0 .. 2147483647 (anything else, bit 30 without K, or unset, is 0). */
/* tp8 loop D203 (lever PLG, core/place/prb_pie.h plg_bits_ok): bit 30 (PLG-L) only with K = bits 26 .. 29 >= 1 */
static bool pp_prb_x_ok(int v) { return v >= 0 && (!(v & 1073741824) || ((v / 67108864) & 15) > 0); }
int env_pp_prb_x() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_PP_PRB_X");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        return end && !*end && v >= 0 && v <= 2147483647 && pp_prb_x_ok((int)v) ? (int)v : 0;   /* tp8 loop D203: + 67108864 x K (+ 1073741824) (PLG); tp8 loop P163 (e): + 33554432 (LRL); P170: + 16777216 (BVD); P169: + 8388608 (RKG); tp8 loop P148: + 32768 (SSO); P150: + 65536 (HLE); P152: + 131072 (RGH); P153: + 262144 (LIR); P161: + 524288 (VHI); P162: + 1048576 (RKL); P164: + 2097152 (RKR); P165: + 4194304 (FLIR) */
    }();
    return env;
}

/* tp8 loop P87 (lever SRB on the pair, the Qwen line's switch): RADIANCE_SCHED_BI_SRPT=0 .. 600000 at start (anything else, or unset, is 0). */
int env_sched_bi_srpt() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_SCHED_BI_SRPT");
        if (!e || !*e) return 0;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end && !*end && v >= 0 && v <= 600000) return (int)v;
        std::fprintf(stderr, "radiance: RADIANCE_SCHED_BI_SRPT=%s is not 0 .. 600000 (0 off, 1 the fewest rows left first, N >= 2 + an "
                             "N-ms age bound): 0 (tp8 loop P87)\n", e);
        return 0;
    }();
    return env;
}

/* tp8 loop P61 (lever PCI): RADIANCE_SCHED_PUB_INC=1 at start (anything else, or unset, is 0). */
int env_sched_pub_inc() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_SCHED_PUB_INC");   /* tp8 loop P63: 0 .. 3 (bit 1 PCI, bit 2 the snapshot-key memo) */
        return e && e[0] >= '0' && e[0] <= '7' && !e[1] ? e[0] - '0' : 0;   /* tp8 loop P98: + 4 = lever PHL */
    }();
    return env;
}

/* tp8 loop D56: RADIANCE_SCHED_LANE_ROOM=1 at start (anything else, or unset, is 0). */
int env_sched_lane_room() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_SCHED_LANE_ROOM");
        return e && !std::strcmp(e, "1") ? 1 : 0;
    }();
    return env;
}

/* Lever TI (ds41-pf2): RADIANCE_SCHED_TAIL_INNER=1 at start (anything else, or unset, is 0); tp8 loop P128 (lever CONE1): or
 * R, kCone1Min .. kCone1Max rows (TI + CONE1 at reach R). */
int env_tail_inner() {
    static const int env = [] {
        const char* e = std::getenv("RADIANCE_SCHED_TAIL_INNER");
        if (!e || !*e) return 0;
        if (!std::strcmp(e, "1")) return 1;
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        return end && !*end && v <= INT32_MAX && tail_inner_ok((int)v) ? (int)v : 0;
    }();
    return env;
}

/* The reported value of switch i. Under s.mu. */
int reported(State& s, int i) {
    if (plugin_switch(i)) return plugin_value(s, i);
    if (i == kAqlAcq) {
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_acq();
    }
    if (i == kRouteCopyOv) {
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_rco();
    }
    if (i == kSchedTailGrid) {     /* lever G: set, else RADIANCE_SCHED_TAIL_GRID (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_tail_grid();
    }
    if (i == kSchedTailInner) {    /* lever TI: set, else RADIANCE_SCHED_TAIL_INNER (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_tail_inner();
    }
    if (i == kSchedSrf) {          /* tp8 loop P44: set, else RADIANCE_SCHED_SRF (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_sched_srf();
    }
    if (i == kAqlHdp) {            /* tp8 loop U1: set, else RADIANCE_AQL_HDP_FLUSH (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_aql_hdp();
    }
    if (i == kPpSendAsh) {         /* tp8 loop P46: set, else 1 where RADIANCE_PP_SEND_ASH allocated the staging (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pp_send_ash();
    }
    if (i == kAqlWaitk) {          /* tp8 loop W1s: set, else RADIANCE_AQL_WAITK (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_aql_waitk();
    }
    if (i == kAqlIka) {            /* tp8 loop W3s: set, else RADIANCE_AQL_IKA (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_aql_ika();
    }
    if (i == kAqlCik) {            /* tp8 loop W9: set, else RADIANCE_AQL_CIK (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_aql_cik();
    }
    if (i == kHostSlack) {         /* tp8 loop D63: set, else RADIANCE_HOST_SLACK (0 = every thread's default slack) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_host_slack();
    }
    if (i == kSampleNarrow) {      /* DRAFTER round 79: set, else RADIANCE_SAMPLE_NARROW (0 = the served width) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_sample_narrow();
    }
    if (i == kSchedLaneRoom) {     /* tp8 loop D56: set, else RADIANCE_SCHED_LANE_ROOM (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_sched_lane_room();
    }
    if (i == kPpLongBg) {          /* tp8 loop P59b: set, else RADIANCE_PP_LONG_BG (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pp_long_bg();
    }
    if (i == kPpBgRestore) {       /* tp8 loop P67: set, else RADIANCE_PP_BG_RESTORE (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pp_bg_restore();
    }
    if (i == kPpSnapHead) {        /* tp8 loop P70: set, else RADIANCE_PP_SNAP_HEAD (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pp_snap_head();
    }
    if (i == kPcKeep) {            /* tp8 loop P82: set, else RADIANCE_PC_KEEP (0 = today) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pc_keep();
    }
    if (i == kSchedBiSrpt) {       /* tp8 loop P87: set, else RADIANCE_SCHED_BI_SRPT (0 = today) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_sched_bi_srpt();
    }
    if (i == kTapeCap) {           /* tp8 loop D101: set, else 0 (the start's cap: RADIANCE_TAPE_CAP or kTapes, Ctx::tape_base) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : 0;
    }
    if (i == kPcUnrest) {          /* tp8 loop D103: set, else RADIANCE_PREFIX_UNREST (0 = today) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pc_unrest();
    }
    if (i == kPcEntry) {           /* tp8 loop D116: set, else RADIANCE_PREFIX_ENTRY_TOKENS (0 = the groups' lcm, today) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pc_entry();
    }
    if (i == kPpDha) {             /* tp8 loop D117: set, else RADIANCE_PP_DHA (0 = today) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pp_dha();
    }
    if (i == kPpKvf) {             /* tp8 build lane KVF: set, else RADIANCE_PP_KV_CHECK_THREADS (0 = today) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pp_kvf();
    }
    if (i == kPpLbp) {             /* tp8 build lane LBP: set, else RADIANCE_PP_LBP (0 = today) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pp_lbp();
    }
    if (i == kStageNoyield) {      /* tp8 loop R107 SNY: set, else RADIANCE_STAGE_NOYIELD (0 = today) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_stage_noyield();
    }
    if (i == kArenaHold) {         /* tp8 loop D151 ALH: set, else RADIANCE_ARENA_ALH_MS (0 = today: RADIANCE_ARENA_HOLD_MS's hold) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_arena_hold();
    }
    if (i == kPpPrbX) {            /* PREFILL TEAM 1126 PWD / PTU: set, else RADIANCE_PP_PRB_X (0 = today) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pp_prb_x();
    }
    if (i == kPpXoSkip) {          /* tp8 loop D156 XSK: set, else RADIANCE_PP_XO_SKIP (0 = today) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pp_xo_skip();
    }
    if (i == kXpfKlist) {          /* dev1129 XPF XKP: set, else RADIANCE_XPF_KLIST (0 = today) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_xpf_klist();
    }
    if (i == kPpWaitSteal) {      /* tp8 loop P65: set, else RADIANCE_PP_WAIT_STEAL (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pp_wait_steal();
    }
    if (i == kSchedPubInc) {       /* tp8 loop P61: set, else RADIANCE_SCHED_PUB_INC (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_sched_pub_inc();
    }
    if (i == kPpColdBg) {          /* tp8 loop P58: set, else RADIANCE_PP_COLD_BG (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_pp_cold_bg();
    }
    if (i == kHostSpin) {          /* tp8 loop D61: set, else RADIANCE_HOST_SPIN (0 = every wait blocks at once) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_host_spin();
    }
    if (i == kSchedBiChunk) {
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_sched_bi();
    }
    if (i == kSchedInterleave) {   /* lever DST: set, else the flag (-1 = auto) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : s.il_flag.load(std::memory_order_acquire);
    }
    if (i == kSchedMixedTok) {     /* lever DST: set, else the shared budget (-1 before a scheduler registered) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v > 0 ? v : s.mixed_start.load(std::memory_order_acquire);
    }
    if (i == kStageShort || i == kStagePick || i == kPlaceHb || i == kStageFullMin || i == kStageFullPick || i == kStageLone ||
        i == kDraftShortBlk) {
        /* lever SA / HB / SP / SAL, D23: set, else 0 (off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v > 0 ? v : 0;
    }
    if (i == kSchedShortBypass || i == kSchedBypassTotal || i == kSchedNoa) {   /* lever DST / NOA: set, else 0 (off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v > 0 ? v : 0;
    }
    if (i == kSchedRowCap) {       /* lever CAP48: set, else RADIANCE_DECODE_ROW_CAP (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_row_cap();
    }
    if (i == kSchedCbHoldMs) {     /* lever CBH: set, else RADIANCE_SCHED_CB_HOLD_MS (0 = off) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v >= 0 ? v : env_cb_hold_ms();
    }
    if (i == kSchedCbHoldK) {      /* lever CBH: set, else RADIANCE_SCHED_CB_HOLD_K (2) */
        const int v = s.val[i].load(std::memory_order_acquire);
        return v > 0 ? v : env_cb_hold_k();
    }
    return s.val[i].load(std::memory_order_acquire);
}

}  // namespace

bool sched_switch(int i) {
    return i == kDraftAdaptive || i == kDraftDepth0 || i == kDraftProbe || i == kDraftHybrid ||
           i == kDraftHybridMatch || i == kDraftProbeBackoff || i == kDraftLend || i == kDraftLendBorrow ||
           i == kDraftCtxSkip || i == kDraftLendHyst || i == kArenaD0 || i == kDraftLendW ||
           i == kDraftOcc || i == kDraftOccK || i == kPlaceLf || i == kDs41PskK || i == kStageShort ||
           i == kStagePick || i == kPlaceHb || i == kStageFullMin || i == kStageFullPick ||
           i == kPlaceSwapLent || i == kHeatMinGainX100 || i == kHeatHystX100 ||   /* ds41-swl: the engine's, as place_lf */
           i == kDraftDcap || i == kDraftDcapN ||   /* SPB */
           i == kDraftCostAge ||                    /* DCA */
           i == kDraftShortBlk ||                   /* tp8 loop D23: the engine's (block_shape) */
           i == kStageLone ||                       /* SAL (ds41-pf2): the engine's, as stage_short */
           i == kPpBgRoom || i == kPpBgJoinMs ||    /* tp8 loop P23s: the leader's lanes, as stage_short */
           i == kPpMerge || i == kPpMergeMs ||      /* tp8 MERGE: the leader's lanes, as stage_short */
           i == kPpBgSplit;                         /* tp8 loop D62: the leader's lanes, as pp_bg_room */
}

const char* switch_name(int i) { return i >= 0 && i < kSwitches ? kNames[i] : "?"; }

int switch_index(const std::string& name) {
    for (int i = 0; i < kSwitches; ++i)
        if (name == kNames[i]) return i;
    return -1;
}

int value(int i) {
    if (i < 0 || i >= kSwitches) return 0;
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    return reported(s, i);
}
uint64_t epoch() { return st().epoch.load(std::memory_order_acquire); }

int aql_acq_rule() {
    const int v = st().val[kAqlAcq].load(std::memory_order_acquire);
    return v >= 0 ? v : env_acq();
}
int route_copy_ov() {
    const int v = st().val[kRouteCopyOv].load(std::memory_order_acquire);
    return v >= 0 ? v : env_rco();
}
void note_rco(int64_t copies, int64_t freed) {
    State& s = st();
    s.rco[0].fetch_add(1, std::memory_order_relaxed);
    s.rco[1].fetch_add(copies, std::memory_order_relaxed);
    s.rco[2].fetch_add(freed, std::memory_order_relaxed);
}
int sched_bi_chunk() {
    const int v = st().val[kSchedBiChunk].load(std::memory_order_acquire);
    return v >= 0 ? v : env_sched_bi();
}
void sched_register(int interleave_flag, int64_t shared_tok, bool shared_capable, int64_t quantum, int64_t max_tok) {
    State& s = st();
    s.max_tok.store((int)max_tok, std::memory_order_release);
    s.il_flag.store(interleave_flag < 0 ? -1 : interleave_flag, std::memory_order_release);
    s.mixed_start.store((int)shared_tok, std::memory_order_release);
    s.mixed_capable.store(shared_capable ? 1 : 0, std::memory_order_release);
    s.quantum.store(quantum > 0 ? (int)quantum : 1, std::memory_order_release);
}
int sched_interleave() {
    const int v = st().val[kSchedInterleave].load(std::memory_order_acquire);
    return v >= 0 ? v : -1;
}
int sched_mixed_tok() {
    const int v = st().val[kSchedMixedTok].load(std::memory_order_acquire);
    return v > 0 ? v : 0;
}
int sched_short_bypass() {
    const int v = st().val[kSchedShortBypass].load(std::memory_order_acquire);
    return v > 0 ? v : 0;
}
int sched_bypass_total() {
    const int v = st().val[kSchedBypassTotal].load(std::memory_order_acquire);
    return v > 0 ? v : 0;
}
void note_sched_dst(int64_t bypassed, int64_t bypass_refused) {
    State& s = st();
    s.dst[0].store(bypassed, std::memory_order_relaxed);
    s.dst[1].store(bypass_refused, std::memory_order_relaxed);
}
int sched_tail_grid() {
    const int v = st().val[kSchedTailGrid].load(std::memory_order_acquire);
    return v >= 0 ? v : env_tail_grid();
}
int sched_tail_inner() {
    const int v = st().val[kSchedTailInner].load(std::memory_order_acquire);
    return v >= 0 ? v : env_tail_inner();
}
int sched_srf() {
    const int v = st().val[kSchedSrf].load(std::memory_order_acquire);
    return v >= 0 ? v : env_sched_srf();
}
int aql_hdp() {
    const int v = st().val[kAqlHdp].load(std::memory_order_relaxed);
    return v >= 0 ? v : env_aql_hdp();
}
int sched_lane_room() {
    const int v = st().val[kSchedLaneRoom].load(std::memory_order_acquire);
    return v >= 0 ? v : env_sched_lane_room();
}
int pp_long_bg() {   /* tp8 loop P59b, lever LBG */
    const int v = st().val[kPpLongBg].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pp_long_bg();
}
int pp_bg_restore() {   /* tp8 loop P67, lever RBG */
    const int v = st().val[kPpBgRestore].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pp_bg_restore();
}
int pp_snap_head() {   /* tp8 loop P70 */
    const int v = st().val[kPpSnapHead].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pp_snap_head();
}
int pc_keep() {   /* tp8 loop P82, lever PCK */
    const int v = st().val[kPcKeep].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pc_keep();
}
int sched_bi_srpt() {   /* tp8 loop P87, lever SRB on the pair */
    const int v = st().val[kSchedBiSrpt].load(std::memory_order_acquire);
    return v >= 0 ? v : env_sched_bi_srpt();
}
int tape_cap() {   /* tp8 loop D101, lever TCAP in process (0 = the start's cap) */
    const int v = st().val[kTapeCap].load(std::memory_order_acquire);
    return v >= 0 ? v : 0;
}
int pc_unrest() {   /* tp8 loop D103, lever UNR3 in process (taken by the prefix cache at a reset) */
    const int v = st().val[kPcUnrest].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pc_unrest();
}
int pc_entry() {   /* tp8 loop D116, lever PCE in process (taken by the prefix cache at a reset) */
    const int v = st().val[kPcEntry].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pc_entry();
}
bool pc_entry_set() { return st().val[kPcEntry].load(std::memory_order_acquire) >= 0; }   /* tp8 loop D116 */
int pp_dha() {   /* tp8 loop D117, lever DHA without the LSO ring (the leader's lanes loop, read at every planning round) */
    const int v = st().val[kPpDha].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pp_dha();
}
int pp_kvf() {   /* tp8 build lane, lever KVF (each node's KV-copy check CRC, read at every check) */
    const int v = st().val[kPpKvf].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pp_kvf();
}
int pp_lbp() {   /* tp8 build lane, lever LBP (the leader's lanes loop, read at every planning round) */
    const int v = st().val[kPpLbp].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pp_lbp();
}
int stage_noyield() {   /* tp8 loop R107, lever SNY (each node's own, read at every armed stager pass) */
    const int v = st().val[kStageNoyield].load(std::memory_order_acquire);
    return v >= 0 ? v : env_stage_noyield();
}
int arena_hold() {   /* tp8 loop D151, lever ALH (each node's own arena, read at every step's / pass's end) */
    const int v = st().val[kArenaHold].load(std::memory_order_acquire);
    return v >= 0 ? v : env_arena_hold();
}

int pp_prb_x() {   /* PREFILL TEAM 1126 build round 2, levers PWD (bit 1) / PTU (bit 2 / 4); PREFILL r112 PEL (8) / TFL (16); r113 FPIE (32), FEL (64 / 128 / 256); r114 IFL (512), FRL (1024 / 2048); r115 FLH (4096); r116 PSS (8192); r117 PFR (16384, the leader's); r118 SSO (32768) / r119 HLE (65536) + RGH (131072) / r120 LIR (262144), the leader's: each node's own */
    const int v = st().val[kPpPrbX].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pp_prb_x();
}
int pp_xo_skip() {   /* tp8 loop D156, lever XSK: each node's own, read at every expert prefetch / in-layer staging call */
    const int v = st().val[kPpXoSkip].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pp_xo_skip();
}
int xpf_klist() {   /* dev1129 XPF, lever XKP: each node's own, read at every mover copy list */
    const int v = st().val[kXpfKlist].load(std::memory_order_acquire);
    return v >= 0 ? v : env_xpf_klist();
}
int pp_wait_steal() {   /* tp8 loop P65, lever WST */
    const int v = st().val[kPpWaitSteal].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pp_wait_steal();
}
int sched_pub_inc() {   /* tp8 loop P61, lever PCI */
    const int v = st().val[kSchedPubInc].load(std::memory_order_acquire);
    return v >= 0 ? v : env_sched_pub_inc();
}
int pp_cold_bg() {   /* tp8 loop P58, lever CDP */
    const int v = st().val[kPpColdBg].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pp_cold_bg();
}
int pp_send_ash() {
    const int v = st().val[kPpSendAsh].load(std::memory_order_acquire);
    return v >= 0 ? v : env_pp_send_ash();
}
int aql_waitk() {
    const int v = st().val[kAqlWaitk].load(std::memory_order_relaxed);
    return v >= 0 ? v : env_aql_waitk();
}
int aql_ika() {
    const int v = st().val[kAqlIka].load(std::memory_order_relaxed);
    return v >= 0 ? v : env_aql_ika();
}
int aql_cik() {
    const int v = st().val[kAqlCik].load(std::memory_order_relaxed);
    return v >= 0 ? v : env_aql_cik();
}
int host_spin() {
    const int v = st().val[kHostSpin].load(std::memory_order_relaxed);
    return v >= 0 ? v : env_host_spin();
}
bool ship_after_issue() { return (host_spin() & 4096) != 0; }   /* tp8 loop D91 (lever SAI) */
int ship_after_bound() {   /* tp8 loop D91b (lever SAI's load bound) */
    const int v = host_spin();
    return (v & 4096) ? (v >> 13) & 63 : 0;
}
int64_t host_spin_ns(int site) {
    const int v = host_spin();
    const int n = v & 255, m = (v >> 8) & 15;
    if (n == 0 || (m != 0 && !(m & site))) return 0;
    return (int64_t)n * 100000;
}
int host_slack() {
    const int v = st().val[kHostSlack].load(std::memory_order_relaxed);
    return v >= 0 ? v : env_host_slack();
}
int sample_narrow() {   /* DRAFTER round 79, lever SNW */
    const int v = st().val[kSampleNarrow].load(std::memory_order_relaxed);
    return v >= 0 ? v : env_sample_narrow();
}
int sample_narrow_env() { return env_sample_narrow(); }
bool pp_tband_bound(int* ms, int* h) {   /* tp8 loop D65 */
    const int v = st().val[kPpTbandBound].load(std::memory_order_relaxed);
    if (v <= 0) return false;
    if (ms) *ms = v % 10000;
    if (h) *h = v / 10000;
    return true;
}
namespace {
/* tp8 loop D63: whether host_slack was ever above 0 in this process (counting and prctl calls only from then on), the value this
 * thread applied last (0 = its default, which it has at creation), and per site the sleeps, the time asked and the time slept */
std::atomic<bool> g_slack_seen{ false };
thread_local int t_slack = 0;
struct SlackCounts {
    std::atomic<uint64_t> n[kSlackSites] = {}, asked_ns[kSlackSites] = {}, slept_ns[kSlackSites] = {};
};
SlackCounts& slack_counts() { static SlackCounts c; return c; }
}  // namespace
void slack_apply() {
    const int v = host_slack();
    if (v == t_slack) return;   /* also: never above 0 -> nothing to set */
    if (v > 0) g_slack_seen.store(true, std::memory_order_relaxed);
#if defined(__linux__)
    (void)prctl(PR_SET_TIMERSLACK, v > 0 ? (unsigned long)v * 1000ul : 0ul, 0ul, 0ul, 0ul);   /* 0: the thread's default slack */
#endif
    t_slack = v;
}
void slack_sleep_us(int us, int site) {
    slack_apply();
    if (!g_slack_seen.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::microseconds(us));   /* the switch never above 0: as before */
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::microseconds(us));
    const uint64_t ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    SlackCounts& c = slack_counts();
    const int k = site >= 0 && site < kSlackSites ? site : kSlackNap;
    c.n[k].fetch_add(1, std::memory_order_relaxed);
    c.asked_ns[k].fetch_add((uint64_t)us * 1000ull, std::memory_order_relaxed);
    c.slept_ns[k].fetch_add(ns, std::memory_order_relaxed);
}
static std::string slack_text(int label, bool reset) {
    SlackCounts& c = slack_counts();
    static const char* const nm[kSlackSites] = { "lane naps", "link send proxy", "link receive completions", "ring waits" };
    std::string out;
    for (int k = 0; k < kSlackSites; ++k) {
        const uint64_t n = c.n[k].load(std::memory_order_relaxed);
        if (n == 0) continue;
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s%s %llu (asked %.1f us, slept %.1f us mean)", out.empty() ? "" : ", ", nm[k],
                      (unsigned long long)n, (double)c.asked_ns[k].load(std::memory_order_relaxed) / 1e3 / (double)n,
                      (double)c.slept_ns[k].load(std::memory_order_relaxed) / 1e3 / (double)n);
        out += buf;
    }
    if (reset)
        for (int k = 0; k < kSlackSites; ++k) {
            c.n[k].store(0, std::memory_order_relaxed);
            c.asked_ns[k].store(0, std::memory_order_relaxed);
            c.slept_ns[k].store(0, std::memory_order_relaxed);
        }
    if (out.empty()) return out;
    return "host_slack " + std::to_string(label) + "'s sleeps: " + out;
}
std::string slack_line() { return slack_text(host_slack(), false); }
std::string slack_take(int label) { return slack_text(label, true); }
namespace {
/* tp8 loop D61: per site (barrier, drafter end, frame, nap) the waits the spin caught / that blocked after it, and the time spun */
struct SpinCounts {
    std::atomic<uint64_t> caught[5] = {}, blocked[5] = {}, ns[5] = {};
};
SpinCounts& spin_counts() { static SpinCounts c; return c; }
int spin_site_index(int site) {
    return site == kSpinBarrier ? 0 : site == kSpinDrafterEnd ? 1 : site == kSpinFrame ? 2 : site == kSpinSock ? 4 : 3;
}
}  // namespace
void note_spin(int site, bool caught, uint64_t ns) {
    SpinCounts& c = spin_counts();
    const int k = spin_site_index(site);
    (caught ? c.caught[k] : c.blocked[k]).fetch_add(1, std::memory_order_relaxed);
    c.ns[k].fetch_add(ns, std::memory_order_relaxed);
}
static std::string spin_text(int label, bool reset) {
    SpinCounts& c = spin_counts();
    static const char* const nm[5] = { "rank barrier", "drafter end", "frame receive", "poll naps", "socket read" };
    std::string out;
    for (int k = 0; k < 5; ++k) {
        const uint64_t a = c.caught[k].load(std::memory_order_relaxed), b = c.blocked[k].load(std::memory_order_relaxed);
        if (a + b == 0) continue;
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s%s %llu caught / %llu blocked (spun %.1f ms)", out.empty() ? "" : ", ", nm[k],
                      (unsigned long long)a, (unsigned long long)b, (double)c.ns[k].load(std::memory_order_relaxed) / 1e6);
        out += buf;
    }
    if (reset)
        for (int k = 0; k < 5; ++k) {
            c.caught[k].store(0, std::memory_order_relaxed);
            c.blocked[k].store(0, std::memory_order_relaxed);
            c.ns[k].store(0, std::memory_order_relaxed);
        }
    if (out.empty()) return out;
    return "host_spin " + std::to_string(label) + "'s waits: " + out;
}
std::string spin_line() { return spin_text(host_spin(), false); }
std::string spin_take(int label) { return spin_text(label, true); }
void nap_us(int us) {
    if (host_spin_ns(kSpinNap) <= 0) {
        slack_sleep_us(us, kSlackNap);   /* tp8 loop D63: under host_slack's timer slack (as before while it was never above 0) */
        return;
    }
    const auto t0 = std::chrono::steady_clock::now(), t1 = t0 + std::chrono::microseconds(us);
    while (std::chrono::steady_clock::now() < t1) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }
    note_spin(kSpinNap, true, (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
}
/* tp8 loop H1: the serving architecture's source, once declared (set_ckpt_conv_arch) */
static std::atomic<int> g_conv_arch_set{0};
static int (*g_conv_arch)(int, const void**, int*) = nullptr;
void set_ckpt_conv_arch(int (*fn)(int, const void**, int*)) {
    g_conv_arch = fn;
    g_conv_arch_set.store(1, std::memory_order_release);
}
int ckpt_conv_src(int rank, const void** ids, int* ctx) {
    if (g_conv_arch_set.load(std::memory_order_acquire)) {
        if (ids) *ids = nullptr;
        if (ctx) *ctx = 0;
        return g_conv_arch && g_conv_arch(rank, ids, ctx) > 0 ? 1 : 0;
    }
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    find_hooks(s);
    for (const Hooks& k : s.hooks)
        if (k.ckpt_conv) return k.ckpt_conv(rank, ids, ctx) > 0 ? 1 : 0;
    return 0;
}
void note_sched_tail_grid(const int64_t* v) {
    State& s = st();
    for (int k = 0; k < kTailGridCounts; ++k) s.tg[k].store(v[k], std::memory_order_relaxed);
}
void note_cone1(int kind) {   /* tp8 loop P128: every lane's scheduler adds here (one count a request's piece) */
    if (kind >= 0 && kind < 4) st().cone1[kind].fetch_add(1, std::memory_order_relaxed);
}
int sched_noa() {
    const int v = st().val[kSchedNoa].load(std::memory_order_acquire);
    return v > 0 ? v : 0;
}
void note_sched_noa(const int64_t* v) {
    State& s = st();
    for (int k = 0; k < kNoaCounts; ++k) s.noa[k].store(v[k], std::memory_order_relaxed);
}
int sched_row_cap() {
    const int v = st().val[kSchedRowCap].load(std::memory_order_acquire);
    return v >= 0 ? v : env_row_cap();
}
void note_sched_cap(const int64_t* v) {
    State& s = st();
    for (int k = 0; k < kCapCounts; ++k) s.cap[k].store(v[k], std::memory_order_relaxed);
}
int sched_cb_hold_ms() {
    const int v = st().val[kSchedCbHoldMs].load(std::memory_order_acquire);
    return v >= 0 ? v : env_cb_hold_ms();
}
int sched_cb_hold_k() {
    const int v = st().val[kSchedCbHoldK].load(std::memory_order_acquire);
    return v > 0 ? v : env_cb_hold_k();
}
void note_sched_cbh(const int64_t* v) {
    State& s = st();
    for (int k = 0; k < kCbhCounts; ++k) s.cbh[k].store(v[k], std::memory_order_relaxed);
}
bool aql_acq_none() {
    static const bool none = [] { const char* e = std::getenv("RADIANCE_AQL_ACQ"); return e && !std::strcmp(e, "none"); }();
    return none;
}

void draft_register(bool capable, bool adaptive) {
    State& s = st();
    s.draft_capable.store(capable ? 1 : 0, std::memory_order_release);
    s.draft_configured.store(adaptive ? 1 : 0, std::memory_order_release);
    s.val[kDraftAdaptive].store(adaptive ? 1 : 0, std::memory_order_release);
}

void note_draft_adaptive(bool adaptive) {
    st().val[kDraftAdaptive].store(adaptive ? 1 : 0, std::memory_order_release);
}

void hybrid_register(bool capable) {
    st().hybrid_capable.store(capable ? 1 : 0, std::memory_order_release);
}

void note_sched(int i, int value) {
    if (sched_switch(i)) st().val[i].store(value, std::memory_order_release);
}

void note_draft_counts(int64_t zero, int64_t probe, int64_t moves, int64_t hyb_lookup, int64_t hyb_head,
                       int64_t hyb_unahead, int64_t occ_cycles, int64_t occ_moves) {
    State& s = st();
    const int64_t v[8] = { zero, probe, moves, hyb_lookup, hyb_head, hyb_unahead, occ_cycles, occ_moves };
    for (int k = 0; k < 8; ++k) s.cnt[k].store(v[k], std::memory_order_relaxed);
}

void note_draft_dcap(int64_t cycles, int64_t moves) {   /* SPB */
    State& s = st();
    s.dcap[0].store(cycles, std::memory_order_relaxed);
    s.dcap[1].store(moves, std::memory_order_relaxed);
}

void lend_register(bool capable) { st().lend_capable.store(capable ? 1 : 0, std::memory_order_release); }

void lead_seg_register(bool capable) {   /* tp8 loop D32 */
    st().lseg_capable.store(capable ? 1 : 0, std::memory_order_release);
}
void tband_register(int level) {   /* tp8 loop D39; D46: 2 = with the plugin's tail copy */
    st().tband_capable.store(level <= 0 ? 0 : level >= 2 ? 2 : 1, std::memory_order_release);
}
void segset_register(int n) {   /* tp8 loop D33 */
    st().segset_n.store(n < 0 ? 0 : n, std::memory_order_release);
}
void reserve_register(uint64_t mask) {   /* tp8 loop IDEAS #9 */
    st().reserve_mask.store((int64_t)(mask & ~1ull & 0x7fffffffffffffffull), std::memory_order_release);
}
void short_register(uint64_t mask) {   /* tp8 loop D23 */
    st().short_mask.store((int64_t)(mask & ~1ull & 0x7fffffffffffffffull), std::memory_order_release);
}
void note_short_blk(int64_t rows) {
    State& s = st();
    s.shb[0].fetch_add(1, std::memory_order_relaxed);
    s.shb[1].fetch_add(rows, std::memory_order_relaxed);
}

void frsp_register(const int32_t* m, int n) {   /* DRAFTER round 129, probe FRSP */
    State& s = st();
    if (n < 0) n = 0;
    if (n > 4) n = 4;
    for (int k = 0; k < n; ++k) s.frsp_m[k].store(m[k], std::memory_order_relaxed);
    s.frsp_nm.store(n, std::memory_order_release);
}
void note_frsp_add(const int64_t v[kFrspN]) {
    State& s = st();
    for (int k = 0; k < kFrspN; ++k)
        if (v[k]) s.frsp[k].fetch_add(v[k], std::memory_order_relaxed);
}
int frsp_read(int32_t m[4], int64_t v[kFrspN]) {
    State& s = st();
    const int nm = s.frsp_nm.load(std::memory_order_acquire);
    for (int k = 0; k < 4; ++k) m[k] = k < nm ? s.frsp_m[k].load(std::memory_order_relaxed) : 0;
    for (int k = 0; k < kFrspN; ++k) v[k] = s.frsp[k].load(std::memory_order_relaxed);
    return nm;
}

void note_draft_accept(int64_t head_drafted, int64_t head_accepted, int64_t lookup_drafted, int64_t lookup_accepted) {
    State& s = st();
    const int64_t v[4] = { head_drafted, head_accepted, lookup_drafted, lookup_accepted };
    for (int k = 0; k < 4; ++k) s.acc[k].store(v[k], std::memory_order_relaxed);
}

void ctxskip_register(bool capable) { st().ctxskip_capable.store(capable ? 1 : 0, std::memory_order_release); }
void ctxskip_refuse_lanes() { st().ctxskip_capable.store(2, std::memory_order_release); }
void arena_d0_register(bool capable) { st().arena_d0_capable.store(capable ? 1 : 0, std::memory_order_release); }
void draft_w_register(bool capable) { st().draft_w_capable.store(capable ? 1 : 0, std::memory_order_release); }
void place_lf_register(bool capable) { st().place_lf_capable.store(capable ? 1 : 0, std::memory_order_release); }
void swl_register(bool capable) { st().swl_capable.store(capable ? 1 : 0, std::memory_order_release); }
void sahb_register(bool stage_capable, bool hb_capable) {
    State& s = st();
    s.stage_capable.store(stage_capable ? 1 : 0, std::memory_order_release);
    s.hb_capable.store(hb_capable ? 1 : 0, std::memory_order_release);
}
void note_sahb(int rank, const int64_t* v) {
    if (rank < 0 || rank >= kSahbRanks || !v) return;
    State& s = st();
    for (int k = 0; k < kSahbN; ++k) s.sahb[rank][k].store(v[k], std::memory_order_relaxed);
    int n = s.sahb_ranks.load(std::memory_order_relaxed);
    while (n < rank + 1 && !s.sahb_ranks.compare_exchange_weak(n, rank + 1, std::memory_order_relaxed)) {}
}
void sp_register(bool capable) { st().sp_capable.store(capable ? 1 : 0, std::memory_order_release); }
void note_sp(int rank, const int64_t* v) {
    if (rank < 0 || rank >= kSahbRanks || !v) return;
    State& s = st();
    for (int k = 0; k < kSpN; ++k) s.sp[rank][k].store(v[k], std::memory_order_relaxed);
    int n = s.sp_ranks.load(std::memory_order_relaxed);
    while (n < rank + 1 && !s.sp_ranks.compare_exchange_weak(n, rank + 1, std::memory_order_relaxed)) {}
}
void note_lend_w(int64_t lent, int64_t lends, int64_t reclaims, int64_t lent_units, int64_t mib) {
    State& s = st();
    const int64_t v[5] = { lent, lends, reclaims, lent_units, mib };
    for (int k = 0; k < 5; ++k) s.lendw[k].store(v[k], std::memory_order_relaxed);
}

void note_ctxskip(int64_t skipped, int64_t refill_passes, int64_t refill_rows, int64_t dropped_rows,
                  int64_t ring_full, int64_t pending_rows, int64_t ring_slots, int64_t ring_mib) {
    State& s = st();
    const int64_t v[8] = { skipped, refill_passes, refill_rows, dropped_rows, ring_full, pending_rows, ring_slots,
                           ring_mib };
    for (int k = 0; k < 8; ++k) s.ctxs[k].store(v[k], std::memory_order_relaxed);
}

void note_lend_sched(int64_t lent_cycles, int64_t plain_steps, int64_t plain_ms, int64_t probe_steps,
                     int64_t probe_ms, int64_t transit_steps, int64_t transit_ms, int64_t backoff_k,
                     int64_t probe_interval, int64_t borrow_cycles, int64_t hyst_holds) {
    State& s = st();
    const int64_t v[9] = { lent_cycles, plain_steps, plain_ms, probe_steps, probe_ms, transit_steps, transit_ms,
                           backoff_k, probe_interval };
    for (int k = 0; k < 9; ++k) s.lend[k].store(v[k], std::memory_order_relaxed);
    s.lend[16].store(borrow_cycles, std::memory_order_relaxed);
    s.lend[17].store(hyst_holds, std::memory_order_relaxed);
}

void note_lend_engine(int64_t state, int64_t lends, int64_t reclaims, int64_t lent_units, int64_t draft_resident,
                      int64_t draft_units, int64_t slab_mib) {
    State& s = st();
    const int64_t v[7] = { state, lends, reclaims, lent_units, draft_resident, draft_units, slab_mib };
    for (int k = 0; k < 7; ++k) s.lend[9 + k].store(v[k], std::memory_order_relaxed);
}

bool dspark_conf_value_ok(int v) {
    /* lever FAC (DRAFTER round 189, core/sched/draft_conf.h): any cutting value + 10^9 = that policy on the forced
     * table's logits under RADIANCE_DRAFT_FORCE_AL */
    if (v >= 1000000000) return v - 1000000000 != 0 && v - 1000000000 != 2 && dspark_conf_value_ok(v - 1000000000);
    return v == 0 || v == 1 || v == 2 || v == 101 || (v >= 5 && v <= 95) || (v >= 105 && v <= 195) ||
           (v >= 300 && v <= 399) ||   /* lever VLV form 2 (DRAFTER round 117) */
           (v >= 2000 && v <= 64399 && v % 1000 >= 300 && v % 1000 <= 399) ||   /* lever VLH: 1000 x N + V (dconf::split_ok) */
           (v >= 30000000 && v / 10000000 <= 64 && (v / 1000) % 100 >= 2 && (v / 1000) % 100 < v / 10000000 &&
            v % 1000 >= 300 && v % 1000 <= 399);   /* lever VLH2: 10^7 x N2 + 10^5 x (V2 - 300) + 1000 x N1 + V1 (dconf::split_ok) */
}

void dspark_register(bool conf_capable, bool alt_capable, int conf_start, int alt_start) {
    State& s = st();
    s.conf_capable.store(conf_capable ? 1 : 0, std::memory_order_release);
    s.alt_capable.store(alt_capable ? 1 : 0, std::memory_order_release);
    s.val[kDsparkConf].store(conf_capable && dspark_conf_value_ok(conf_start) ? conf_start : 0,
                             std::memory_order_release);
    s.val[kDsparkAlt].store(alt_capable && alt_start == 1 ? 1 : 0, std::memory_order_release);
    s.val[kDsparkConfRows].store(0, std::memory_order_release);   /* ds41-small: no load bound at start */
}

void sample_register(bool capable, int start) {
    State& s = st();
    s.sample_capable.store(capable ? 1 : 0, std::memory_order_release);
    s.val[kDraftSample].store(capable && start >= 1 && start <= 200 ? start : 0, std::memory_order_release);
}

void note_sample(int64_t rows_sampled, int64_t rows_greedy, int64_t rounds_bound, int64_t rounds_malformed,
                 int64_t bind_fallback, int64_t lookup_cleared) {
    State& s = st();
    const int64_t v[6] = { rows_sampled, rows_greedy, rounds_bound, rounds_malformed, bind_fallback, lookup_cleared };
    for (int k = 0; k < 6; ++k) s.smp[k].fetch_add(v[k], std::memory_order_relaxed);
}

int get(int i) {
    if (i < 0 || i >= kSwitches) return -1;
    return st().val[i].load(std::memory_order_acquire);
}

namespace {
std::atomic<int64_t> g_psk_eng[3];   /* note_psk_engine */
}
void note_psk_engine(int64_t planned, int64_t ended_early, int64_t stager_skipped) {
    g_psk_eng[0].store(planned, std::memory_order_relaxed);
    g_psk_eng[1].store(ended_early, std::memory_order_relaxed);
    g_psk_eng[2].store(stager_skipped, std::memory_order_relaxed);
}
void psk_engine(int64_t out[3]) {
    for (int i = 0; i < 3; ++i) out[i] = g_psk_eng[i].load(std::memory_order_relaxed);
}
int host_pools(int rank, int n, const uint64_t* lo, const uint64_t* hi) {
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    find_hooks(s);
    unsigned long long l[16] = {}, h[16] = {};
    const int m = n < 0 ? 0 : n > 16 ? 16 : n;
    for (int i = 0; i < m; ++i) l[i] = (unsigned long long)lo[i], h[i] = (unsigned long long)hi[i];
    int took = 0;
    for (const Hooks& k : s.hooks)
        if (k.host_pools && k.host_pools(rank, m, l, h) >= 0) ++took;
    return took;
}
int psk_stats(int64_t out[kPskStats]) {
    for (int i = 0; i < kPskStats; ++i) out[i] = 0;
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    find_hooks(s);
    for (const Hooks& k : s.hooks)
        if (k.psk_stats) {
            long long v[kPskStats] = {};
            const int n = k.psk_stats(v, kPskStats);
            for (int i = 0; i < n && i < kPskStats; ++i) out[i] = (int64_t)v[i];
            return n;
        }
    return 0;
}
int dspark_pfctx_stats(int64_t out[4]) {
    out[0] = -1;
    for (int i = 1; i < 4; ++i) out[i] = 0;
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    find_hooks(s);
    for (const Hooks& k : s.hooks)
        if (k.pfctx_stats) {
            long long v[4] = { -1, 0, 0, 0 };
            const int n = k.pfctx_stats(v, 4);
            for (int i = 0; i < n && i < 4; ++i) out[i] = (int64_t)v[i];
            return n;
        }
    return 0;
}

/* Under s.mu. */
static void i9b_collect(State& s, int64_t* out) {
    for (int i = 0; i < kI9bStats; ++i) out[i] = 0;
    find_hooks(s);
    bool got_a = false, got_b = false;
    for (const Hooks& k : s.hooks) {
        if (k.i9b_stats && !got_a) {
            long long v[6] = { 0, 0, 0, 0, 0, 0 };
            const int n = k.i9b_stats(v, 6);
            for (int i = 0; i < n && i < 6; ++i) out[i] = (int64_t)v[i];
            got_a = n > 0;
        }
        if (k.ix_stats && !got_b) {   /* a libr4d before tp8 loop P38 writes 4 (no BFR counter: out[10] stays 0) */
            long long v[5] = { 0, 0, 0, 0, 0 };
            const int n = k.ix_stats(v, 5);
            for (int i = 0; i < n && i < 5; ++i) out[6 + i] = (int64_t)v[i];
            got_b = n > 0;
        }
    }
}
void i9b_stats(int64_t out[kI9bStats]) {
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    i9b_collect(s, out);
}

/* Under s.mu. */
static void arc_collect(State& s, int64_t* out) {
    for (int i = 0; i < kArcStats; ++i) out[i] = 0;
    find_hooks(s);
    for (const Hooks& k : s.hooks) {
        if (!k.arc_stats) continue;
        long long v[kArcStats] = {};
        const int n = k.arc_stats(v, kArcStats);
        for (int i = 0; i < n && i < kArcStats; ++i) out[i] = (int64_t)v[i];
        if (n > 0) break;
    }
}
void arc_stats(int64_t out[kArcStats]) {
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    arc_collect(s, out);
}

/* Under s.mu. */
static void i11_collect(State& s, int64_t* out) {
    for (int i = 0; i < kI11Stats; ++i) out[i] = 0;
    find_hooks(s);
    bool got_a = false, got_b = false;
    for (const Hooks& k : s.hooks) {
        if (k.i11_stats && !got_a) {
            long long v[6] = { 0, 0, 0, 0, 0, 0 };
            const int n = k.i11_stats(v, 6);
            for (int i = 0; i < n && i < 6; ++i) out[i] = (int64_t)v[i];
            got_a = n > 0;
        }
        if (k.mx_stats && !got_b) {
            long long v[2] = { 0, 0 };
            const int n = k.mx_stats(v, 2);
            for (int i = 0; i < n && i < 2; ++i) out[6 + i] = (int64_t)v[i];
            got_b = n > 0;
        }
    }
}
void i11_stats(int64_t out[kI11Stats]) {
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    i11_collect(s, out);
}

/* Under s.mu. */
static void fuse_collect(State& s, int64_t* out) {
    for (int i = 0; i < kFuseStats; ++i) out[i] = 0;
    find_hooks(s);
    bool got_a = false, got_b = false;
    for (const Hooks& k : s.hooks) {
        if (k.rfuse_stats && !got_a) {
            long long v[4] = { 0, 0, 0, 0 };
            const int n = k.rfuse_stats(v, 4);
            for (int i = 0; i < n && i < 4; ++i) out[i] = (int64_t)v[i];
            got_a = n > 0;
        }
        if (k.fuse_stats && !got_b) {
            long long v[4] = { 0, 0, 0, 0 };
            const int n = k.fuse_stats(v, 4);
            for (int i = 0; i < n && i < 4; ++i) out[4 + i] = (int64_t)v[i];
            got_b = n > 0;
        }
    }
}
void fuse_stats(int64_t out[kFuseStats]) {
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    fuse_collect(s, out);
}

/* Under s.mu. */
static void wmk_collect(State& s, int64_t* out) {
    for (int i = 0; i < kWmkStats; ++i) out[i] = 0;
    find_hooks(s);
    for (const Hooks& k : s.hooks) {
        if (!k.wmk_stats) continue;
        long long v[kWmkStats] = { 0, 0, 0, 0 };
        const int n = k.wmk_stats(v, kWmkStats);
        for (int i = 0; i < n && i < kWmkStats; ++i) out[i] = (int64_t)v[i];
        if (n > 0) break;
    }
}
void wmk_stats(int64_t out[kWmkStats]) {
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    wmk_collect(s, out);
}

int engdd_stats(int64_t out[7]) {
    for (int i = 0; i < 7; ++i) out[i] = 0;
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    find_hooks(s);
    for (const Hooks& k : s.hooks)
        if (k.engdd_stats) {
            long long v[7] = { 0, 0, 0, 0, 0, 0, 0 };
            const int n = k.engdd_stats(v, 7);
            for (int i = 0; i < n && i < 7; ++i) out[i] = (int64_t)v[i];
            return n;
        }
    return 0;
}

int psk_plan(int step, int64_t dec_tok, int n, const int32_t* ahead, const int32_t* rows, const int32_t* flags) {
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    find_hooks(s);
    /* lever PSK-CR: a plan with a replay entry goes to rad_psk_plan2 where the plugin has it; one without (a plugin built
     * before it) takes the plain plan -- the replay's rows then run uncut, its global-KV stores still masked by the batch */
    bool any = false;
    for (int i = 0; flags && i < n; ++i) any = any || flags[i] != 0;
    for (const Hooks& k : s.hooks) {
        if (any && k.psk_plan2) return k.psk_plan2(step, (long long)dec_tok, n, ahead, rows, flags);
        if (k.psk_plan) return k.psk_plan(step, (long long)dec_tok, n, ahead, rows);
    }
    return -1;
}

int psk_cr_reach() {
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    find_hooks(s);
    for (const Hooks& k : s.hooks)
        if (k.psk_cr_reach) return k.psk_cr_reach();
    return -1;
}

/* This node's own verdict (check() adds a pipeline peer's for a plugin switch). */
static bool check_here(const std::string& name, int v, std::string* err) {
    if (name == "epoch_bump") return true;
    const int i = switch_index(name);
    if (i < 0) {
        if (err) *err = "unknown switch '" + name + "' (draft_adaptive, gg_gemv, aql_acq, ds41_argather, "
                        "ds41_shexp_lane, ds41_kvfold, ds41_ofold, ds41_onefill, draft_depth0, draft_probe, "
                        "draft_hybrid, draft_hybrid_match, draft_probe_backoff, draft_lend, draft_lend_borrow, "
                        "drafter_mx, drafter_bf, idx_split, ds41_qnfold, ds41_swfold, draft_ctxskip, dspark_conf, dspark_alt, "
                        "dspark_conf_rows, gg_pf, f32_pf, dspark_walk, ds41_bi, draft_sample, draft_lend_hyst, arena_d0, "
                        "draft_lend_w, draft_occ, draft_occ_k, place_lf, sched_bi_chunk, sched_interleave, sched_mixed_tok, "
                        "sched_short_bypass, sched_bypass_total, ds41_psk, ds41_psk_k, ds41_psk_l20, dspark_pfctx, "
                        "ds41_psk_cr, ds41_engdd, sched_noa, stage_short, stage_pick, place_hb, stage_full_min, "
                        "stage_full_pick, mhc_fuse, ix_lds, ix_ni, ds41_arcoded, sched_row_cap, ds41_mix_wv, ds41_gq, ds41_e2, "
                        "sched_cb_hold_ms, sched_cb_hold_k, exl3_x3d, ar_xpush, gg_gemv_m16, place_swap_lent, heat_min_gain_x100, "
                        "heat_hyst_x100, ds41_rfuse, ds41_mix_fin, route_copy_ov, ds41_wmk, ds41_moe1, sched_tail_grid, draft_dcap, draft_dcap_n, exl3_dng, ds41_f32dec, exl3_xr, sched_tail_inner, stage_lone, draft_cost_age, draft_short_blk, ds41_prefetch, ds41_attn_dec, ds41_sphc, ds41_sphc_attn, ds41_sphc_seg, pp_bg_room, pp_bg_join_ms, ds41_twin, ds41_tsk, draft_head_cut, pp_fol_reserve, pp_lead_seg, pp_seg_set, exl3_x3d_pf, pp_tband, pp_merge, pp_merge_ms, pp_rband, sched_srf, aql_hdp, ds41_csplit, sched_lane_room, pp_send_ash, aql_waitk, aql_ika, ds41_rr1, dspark_mhr, dspark_hs, host_spin, pp_bg_split, aql_cik, host_slack, pp_tband_bound, sample_narrow, exl3_x6w, pp_cold_bg, sched_pub_inc, pp_long_bg, pp_wait_steal, pp_bg_restore, pp_snap_head, pc_keep, sched_bi_srpt, tape_cap, pc_unrest, pc_entry, pp_dha, pp_kvf, pp_lbp, stage_noyield, arena_hold, pp_prb_x, pp_xo_skip, xpf_klist, epoch_bump)";
        return false;
    }
    State& s = st();
    if (i == kDraftSample) {
        if (v < 0 || v > 200) {
            if (err) *err = "draft_sample takes 0 (greedy drafts, the agreement rule), 1 (sampled drafts x ~ Q at the "
                            "request's temperature, the maximal coupling at the verify) or 2 .. 200 (Q at the "
                            "temperature x v / 100)";
            return false;
        }
        const int cap = s.sample_capable.load(std::memory_order_acquire);
        if (v != 0 && cap != 1) {
            if (err)
                *err = std::string("draft_sample=") + std::to_string(v) + " refused: " +
                       (cap < 0 ? "no engine has registered a drafter"
                                : "this server has no coupled drafter (--draft-coupling on, and a drafter whose walk "
                                  "declares the coupling planes: deepseek41's DSpark over 2 .. 4 ranks)");
            return false;
        }
        return true;
    }
    if (i == kDraftProbeBackoff) {
        if (v < 0 || v > 8) {
            if (err) *err = "draft_probe_backoff takes 0 (off) .. 8 (doublings of the probe interval)";
            return false;
        }
        const int cap = s.draft_capable.load(std::memory_order_acquire);
        if (v > 0 && cap != 1) {
            if (err)
                *err = std::string("draft_probe_backoff=") + std::to_string(v) + " refused: " +
                       (cap < 0 ? "no scheduler has registered a drafter"
                                : "this deployment's drafter cannot run the adaptive window");
            return false;
        }
        return true;
    }
    if (i == kPpMerge) {   /* tp8 MERGE; + 128 x N = tp8 loop P81's load bound (lever MLB) */
        if (v < 0 || v > 127 + 128 * 63) {
            if (err) *err = "pp_merge takes 0 (off) .. 127 (bits: 1 merge the decode lanes while a BG step is in flight, 2 merged always, "
                            "4 the BG steps' leader segments only with the merge on, 8 no BG leader segments at all, 16 hold a newcomer "
                            "the BG lanes have no room for while merged, 32 a parked decode lane takes whole newcomers while merged, "
                            "64 decode tails before a long pass whose X2 landed) + 128 x N, N 0 .. 63 (lever MLB, tp8 loop P81: bits 1 / 2 "
                            "merge only while the decode lanes' last steps decoded <= N sequences; 0 = no bound)";
            return false;
        }
        if (v >= 128 && !(v & 3)) {
            if (err) *err = "pp_merge + 128 x N (lever MLB, tp8 loop P81) bounds bit 1 or 2 by the decode load: it needs one of them";
            return false;
        }
        return true;
    }
    if (i == kPpMergeMs) {   /* tp8 MERGE */
        if (v < 0 || v > 60000) {
            if (err) *err = "pp_merge_ms takes 0 .. 60000 (ms the lanes stay merged after the last BG work)";
            return false;
        }
        return true;
    }
    if (i == kPpBgRoom) {   /* tp8 loop P23s; D146 (lever BGC): + 1048576 x K; D146b (lever BGH): + 16777216 x H; D178 (BGL): + 536870912 x L */
        const int rows = v > 0 ? v % 1048576 : v, k = v > 0 ? (v % 16777216) / 1048576 : 0, h = v > 0 ? (v % 536870912) / 16777216 : 0,
                  l = v > 0 ? v / 536870912 : 0;
        if (v < 0 || (rows != 0 && (rows < 256 || rows > 65536)) || k > 8 || h > 20 || (h > 0 && k == 0) || l > 3 || (l > 0 && h == 0)) {
            if (err) *err = "pp_bg_room takes 0 (the shared budget) or 256 .. 65536 (rows of lent newcomers a BG lane's inbox holds), "
                            "+ 1048576 x K (K 1 .. 8, lever BGC: newcomers join a busy BG lane first while K BG lanes are busy), "
                            "+ 16777216 x H (H 1 .. 20 with K >= 1, lever BGH: a lone whole newcomer waits up to H x 100 ms for company), "
                            "+ 536870912 x L (L 1 .. 3 with H >= 1, lever BGL: BGH holds only while the decode lanes run at most 8 x L "
                            "requests)";
            return false;
        }
        return true;
    }
    if (i == kPpBgSplit) {   /* tp8 loop D62 */
        if (v < 0 || v > 2) {
            if (err) *err = "pp_bg_split takes 0 (a BG newcomer whole to one BG lane), 1 (cut on the 512 grid near its middle, the two "
                            "pieces to two BG lanes: RADIANCE_PP_BG_SPLIT=1) or 2 (as 1 only where both BG lanes are idle)";
            return false;
        }
        return true;
    }
    if (i == kPpBgJoinMs) {   /* tp8 loop P23s */
        if (v < 0 || v > 60000) {
            if (err) *err = "pp_bg_join_ms takes 0 (off) or 1 .. 60000 (ms within which a busy BG lane's step must commit to take more)";
            return false;
        }
        return true;
    }
    if (i == kPpFolReserve) {   /* tp8 loop IDEAS #9: the follower's; the leader checks the range */
        /* tp8 loop R78 (TEST note 20:25 23.11.): -1 = back to the start's value (RADIANCE_PP_FOL_RESERVE on the follower) -- the
         * table's 'never requested', what GET /admin/fn4 shows before any request, so a kit's undo can POST what it read */
        if (v == -1) return true;
        if (v < 0 || v > 63) {
            if (err) *err = "pp_fol_reserve takes 0 (off) or 1 .. 63 (the layer a BG newcomer's body holds its parts from), or -1 "
                            "(back to the start's: RADIANCE_PP_FOL_RESERVE on the follower)";
            return false;
        }
        const int64_t m = s.reserve_mask.load(std::memory_order_acquire);
        if (v == 0 || m < 0) return true;
        if (!((m >> v) & 1)) {
            std::string have;
            for (int k = 1; m > 0 && k < 63; ++k)
                if ((m >> k) & 1) have += (have.empty() ? "" : ", ") + std::to_string(k);
            if (err)
                *err = std::string("pp_fol_reserve=") + std::to_string(v) + " refused: " +
                       (m == 0 ? "this node holds no BG lane's segments (RADIANCE_PP_BG_LANE + RADIANCE_PP_SEG_LAYERS)"
                               : "layer " + std::to_string(v) + " is not a declared segment boundary inside W(h, t) (declared: " + have + ")");
            return false;
        }
        return true;
    }
    if (i == kPpSegSet) {   /* tp8 loop D33: the follower's; the leader checks the range */
        /* tp8 loop R78 (TEST note 20:25 23.11.): -1 = back to the start's value (RADIANCE_PP_SEG_SET on the follower, unset 0 = every
         * declared boundary) -- the table's 'never requested', what GET /admin/fn4 shows before any request: a kit's undo POSTs it */
        if (v == -1) return true;
        if (v < 0 || v > 511 || (v & 63) > 31) {
            if (err) *err = "pp_seg_set takes n + 64 x s: n 0 .. 31 (the first n of the boundaries taken; 0 = all), s 0 .. 7 (every s-th "
                            "declared boundary inside W(h, t); 0 = 1), or -1 (back to the start's: RADIANCE_PP_SEG_SET on the follower, "
                            "unset 0)";
            return false;
        }
        const int n = s.segset_n.load(std::memory_order_acquire);
        if (v != 0 && n == 0) {
            if (err)
                *err = std::string("pp_seg_set=") + std::to_string(v) + " refused: this node declared no segment boundary (RADIANCE_PP_SEG_LAYERS "
                       "on the follower at start, with --pp-lanes > 1)";
            return false;
        }
        return true;
    }
    if (i == kPpLeadSeg) {   /* tp8 loop D32 (LSP): the leader's */
        /* tp8 loop F81: + 65536 = no position-order guard; D64: + 131072; D64b: + 262144; D95: + 524288 (lever LSO), + 1048576 (pieces only) */
        if (v < 0 || v > 4194303 || (v & 7) > 2) {   /* tp8 loop D113: + 2097152 = lever DHA */
            if (err) *err = "pp_lead_seg takes form + 16 x stride (+ 256): form 0 (a BG step's leader parts whole), 1 (M9 segments as built) or 2 "
                            "(decode first), stride 0 .. 15 (every s-th declared boundary; 0 = 1); + 256 = no band passes (RADIANCE_PP_BAND's "
                            "fresh BG steps run W(h, t)'s, tp8 loop D36); + 8 = the tail whole, + 512 = the SP word on the head's segments "
                            "(tp8 loop D40); + 1024 x N (N 1 .. 63) = segments only while the decode lanes' last steps decoded <= N "
                            "sequences (tp8 loop D49b); + 65536 = no position-order guard (tp8 loop F81); + 131072 = a tail band BG step's head "
                            "in these segments, its tail whole (tp8 loop D64); + 262144 = with + 131072 its tail in segments too, from t - j "
                            "(tp8 loop D64b); + 524288 = a long prompt's pieces in segments too, in position order (lever LSO, tp8 loop D95); "
                            "+ 1048576 = segments for those pieces only, a whole fresh prompt's BG step whole (tp8 loop D95); + 2097152 = a BG step "
                            "planned while a decode lane's tail is ready holds its head until no such tail is left (lever DHA, tp8 loop D113)";
            return false;
        }
        const int cap = s.lseg_capable.load(std::memory_order_acquire);
        if (v != 0 && cap == 0) {
            if (err)
                *err = std::string("pp_lead_seg=") + std::to_string(v) + " refused: this node declared no leader boundary (RADIANCE_PP_LEAD_SEG=k "
                       "on the leader at start, with RADIANCE_PP_BG_LANE; not with RADIANCE_PP_TAIL_AHEAD)";
            return false;
        }
        return true;
    }
    if (i == kPpRband) {   /* tp8 loop P41: the leader's; -1 = the start's RADIANCE_PP_RBAND_EVERY (the kit's undo) */
        if (v == -1) return true;
        if (v < 0 || v > 511 || ((v & 15) == 0 && v != 0)) {
            if (err) *err = "pp_rband takes -1 (back to the start's RADIANCE_PP_RBAND_EVERY), 0 (no reverse pass) or p + 16 x phase (+ 256) "
                            "with p = 1 .. 15 (a lone prompt chunk i with i % p == phase runs as a reverse pass: the follower from layer "
                            "h - 1; + 256 never the chunk before the last; tp8 loop P41)";
            return false;
        }
        return true;
    }
    if (i == kPpTband) {   /* tp8 loop D39: the leader's */
        /* -1 = the value before any request (the engine then reads the start's RADIANCE_PP_TAIL_BAND, engine_lanes.cpp
         * pp_tband_step): the read-back of a start that never named the switch, which the test kit's arm undo POSTs back
         * (loop lq215: the undo of {"pp_tband": 1} was refused and the start stopped, F67's case) -- taken everywhere */
        if (v == -1) return true;
        /* tp8 loop D50: 4 (3 in every stretch) and 4 + 1024 x N (N 1 .. 63: in a clean stretch only above N decoded sequences) */
        /* tp8 loop D51: 5 (the band follows the measured bound: the follower's load report against the leader's own) */
        /* tp8 loop P170 (lever CBD): 6 (only a long cold prompt's chunks band; needs no copy) */
        if (v < 0 || (v > 6 && !(v > 1024 && v <= 4 + 1024 * 63 && (v & 1023) == 4))) {
            if (err) *err = "pp_tband takes -1 (back to the start's RADIANCE_PP_TAIL_BAND), 0 (no tail band passes: RADIANCE_PP_TAIL_BAND's "
                            "fresh BG steps run W(h, t)'s, the band layer stays declared), 1 (they run as tail band passes; tp8 loop D39), 2 "
                            "(1 + the later chunks of a prompt whose every chunk so far ran as one; D39b), 3 (1 + a decode lane's step while a "
                            "BG step is in flight, with the plugin's tail copy; D46), 4 (3 in every stretch; D50), 4 + 1024 x N, N 1 .. 63 "
                            "(3, and in a clean stretch while the decode lanes' last steps decoded > N sequences; D50) or 5 (a decode step "
                            "bands while the follower's card works more than the leader's: its load report, RADIANCE_PP_LOAD_REPORT_MS; D51) "
                            "or 6 (only a long cold prompt's chunks: a prompt of more than one chunk and >= RADIANCE_PP_TBAND_COLD_MIN rows, "
                            "its later chunks while all banded; lever CBD, tp8 loop P170)";
            return false;
        }
        const int cap = s.tband_capable.load(std::memory_order_acquire);
        if ((v & 1023) >= 3 && v != 6 && cap >= 0 && cap < 2) {   /* tp8 loop D46 / D50: registered without the copy (one machine / the follower: range only); P170: 6 needs none */
            if (err)
                *err = "pp_tband=" + std::to_string(v) + " refused: the plugin declared no tail band copy (RADIANCE_DS41_PP_TBAND_COPY=1 / "
                       "RADIANCE_LLAMA_PP_TBAND_COPY=1 on both nodes with the tail band: the leader then holds the band layers' state of every "
                       "sequence)";
            return false;
        }
        if (v != 0 && cap == 0) {
            if (err)
                *err = "pp_tband=1 refused: this node took no tail band (RADIANCE_PP_TAIL_BAND=1 on the leader at start, with the plugin's "
                       "tail band -- RADIANCE_DS41_PP_TBAND=1 on both nodes -- and RADIANCE_PP_BG_LANE)";
            return false;
        }
        return true;
    }
    if (i == kDraftHeadCut) {   /* DHD (DRAFTER track round 11) */
        if (v < 0 || v > 1) {
            if (err) *err = "draft_head_cut takes 0 (off) or 1 (a query pass at the block drafter's own block runs its head on "
                            "the first D rows of each block; needs RADIANCE_DRAFT_HEAD_CUT=1 at start)";
            return false;
        }
        return true;
    }
    if (i == kDraftCostAge) {   /* DCA */
        if (v != 0 && (v < 16 || v > 65536)) {
            if (err) *err = "draft_cost_age takes 0 (off) or 16 .. 65536 (decode steps after which a drafting depth's cost key is stale)";
            return false;
        }
        const int cap = s.draft_capable.load(std::memory_order_acquire);
        if (v > 0 && cap != 1) {
            if (err)
                *err = std::string("draft_cost_age=") + std::to_string(v) + " refused: " +
                       (cap < 0 ? "no scheduler has registered a drafter"
                                : "this deployment's drafter cannot run the adaptive window");
            return false;
        }
        return true;
    }
    if (i == kDraftShortBlk) {   /* tp8 loop D23 */
        if (v < 0 || v > 63) {
            if (err) *err = "draft_short_blk takes 0 (the start's short block) or 1 .. 63 (the declared short block of that many rows a sequence)";
            return false;
        }
        if (v == 0) return true;
        const int64_t m = s.short_mask.load(std::memory_order_acquire);
        if (m <= 0 || !((m >> v) & 1)) {
            std::string have;
            for (int k = 1; m > 0 && k < 63; ++k)
                if ((m >> k) & 1) have += (have.empty() ? "" : ", ") + std::to_string(k);
            if (err)
                *err = std::string("draft_short_blk=") + std::to_string(v) + " refused: " +
                       (m < 0  ? "no engine has registered its drafter's short blocks"
                        : m == 0 ? "this deployment serves no short block (no block drafter, --draft-short-from 0 or none declared)"
                                 : "the drafter declared no short block of " + std::to_string(v) + " rows (declared: " + have + ")");
            return false;
        }
        return true;
    }
    if (i == kDraftDcap || i == kDraftDcapN) {   /* SPB */
        if (i == kDraftDcap && (v < 0 || v > 64)) {
            if (err) *err = "draft_dcap takes 0 (off) .. 64 (the most head depth from draft_dcap_n decode rows)";
            return false;
        }
        const int b = i == kDraftDcapN && v > 400 ? v - 400 : i == kDraftDcapN && v > 200 ? v - 200 : v;   /* tp8 loop D89: lever DLH */
        if (i == kDraftDcapN && !((b >= 1 && b <= 64) || (b >= 101 && b <= 164))) {
            if (err) *err = "draft_dcap_n takes 1 .. 64 (decode rows from which draft_dcap caps the head depth) or 101 .. 164 "
                            "(from n - 100 rows the depth is HELD at draft_dcap, tp8 loop D20), each + 200 (201 .. 264 / 301 .. 364: "
                            "also UNDER those rows the head depth is held at the deepest stop, lever DLH, tp8 loop D89), each + 400 "
                            "(401 .. 464 / 501 .. 564: held at the drafter's maximum, DLH's max form)";
            return false;
        }
        const int cap = s.draft_capable.load(std::memory_order_acquire);
        if (((i == kDraftDcap && v > 0) || (i == kDraftDcapN && v > 200)) && cap != 1) {
            if (err)
                *err = std::string(i == kDraftDcap ? "draft_dcap=" : "draft_dcap_n=") + std::to_string(v) + " refused: " +
                       (cap < 0 ? "no scheduler has registered a drafter"
                                : "this deployment's drafter cannot run the adaptive window");
            return false;
        }
        return true;
    }
    if (i == kDraftOcc || i == kDraftOccK) {   /* lever Z0-O */
        if (i == kDraftOcc && (v < 0 || v > 64)) {
            if (err) *err = "draft_occ takes 0 (off) .. 64 (decode rows that hold depth 0 once sustained draft_occ_k cycles)";
            return false;
        }
        if (i == kDraftOccK && (v < 1 || v > 4096)) {
            if (err) *err = "draft_occ_k takes 1 .. 4096 (consecutive cycles draft_occ counts each way)";
            return false;
        }
        const int cap = s.draft_capable.load(std::memory_order_acquire);
        if (i == kDraftOcc && v > 0 && cap != 1) {
            if (err)
                *err = std::string("draft_occ=") + std::to_string(v) + " refused: " +
                       (cap < 0 ? "no scheduler has registered a drafter"
                                : "this deployment's drafter cannot run the adaptive window");
            return false;
        }
        return true;
    }
    if (i == kPlaceLf) {   /* lever LF */
        if (v < 0 || v > 1) {
            if (err) *err = "place_lf takes 1 (lent slots filled by the long-memory decode heat) or 0 (off)";
            return false;
        }
        const int cap = s.place_lf_capable.load(std::memory_order_acquire);
        if (v == 1 && cap != 1) {
            if (err)
                *err = std::string("place_lf=1 refused: ") +
                       (cap < 0 ? "no engine has registered its placement"
                                : "placement is static here (no heat engine on every rank): nothing fills lent slots");
            return false;
        }
        return true;
    }
    if (i == kPlaceSwapLent || i == kHeatMinGainX100 || i == kHeatHystX100) {   /* levers SWL / L2 (ds41-swl) */
        const int lo = i == kHeatHystX100 ? 100 : 0, hi = i == kPlaceSwapLent ? 1 : i == kHeatMinGainX100 ? 10000 : 1000;
        /* tp8 loop D170 (lever PHG): heat_min_gain_x100 also takes M + 100000 x P (P 1 .. 100: the dual heat's prefill gain x 100) */
        if (i == kHeatMinGainX100 ? !heat_min_gain_ok(v) : (v < lo || v > hi)) {
            if (err)
                *err = i == kPlaceSwapLent ? "place_swap_lent takes 1 (a heat promotion may take a free lent slot) or 0 (off)"
                     : i == kHeatMinGainX100 ? "heat_min_gain_x100 takes M 0 .. 10000 (the heat guard's min_gain x 100; 150 shipped) "
                                               "+ 100000 x P, P 0 .. 100 (lever PHG, tp8 loop D170: the dual heat's prefill gain x 100; "
                                               "0 = the start's)"
                                             : "heat_hyst_x100 takes 100 .. 1000 (the heat guard's hysteresis x 100; 125 shipped)";
            return false;
        }
        const int cap = s.swl_capable.load(std::memory_order_acquire);
        if ((i != kPlaceSwapLent || v == 1) && cap != 1) {
            if (err)
                *err = std::string(kNames[i]) + "=" + std::to_string(v) + " refused: " +
                       (cap < 0 ? "no engine has registered its placement"
                                : "placement is static here (no heat engine on every rank): no heat promotion to steer");
            return false;
        }
        return true;
    }
    if (i == kStageLone) {         /* lever SAL (ds41-pf2) */
        if (v != 0 && v != 1) {
            if (err) *err = "stage_lone takes 0 (stage_short arms any step it admits) or 1 (only a step with no decode rows)";
            return false;
        }
        return true;
    }
    if (i == kStageShort || i == kStagePick || i == kPlaceHb) {   /* lever SA / HB (ds41-sahb) */
        const int hi = i == kStageShort ? 65536 : i == kStagePick ? 64 : 4096;
        if (v < 0 || v > hi) {
            if (err)
                *err = i == kStageShort ? "stage_short takes 0 (off) or 1 .. 65536 (the fewest tokens a step at the span's "
                                          "shared level arms the prefill stager at)"
                     : i == kStagePick  ? "stage_pick takes 0 (every pooled unit) or 1 .. 64 (the units one of the last K "
                                          "stager-size trunk steps routed)"
                                        : "place_hb takes 0 (off) or 1 .. 4096 (units a named rank keeps resident by the "
                                          "long-memory prefill heat)";
            return false;
        }
        const int cap = (i == kPlaceHb ? s.hb_capable : s.stage_capable).load(std::memory_order_acquire);
        if (v > 0 && i != kStagePick && cap != 1) {
            if (err)
                *err = std::string(kNames[i]) + "=" + std::to_string(v) + " refused: " +
                       (cap < 0 ? "no engine has registered it"
                        : i == kPlaceHb ? "no dual heat on every rank (RADIANCE_HEAT_PREFILL_DECAY at start, a dynamic plan)"
                                        : "no prefill stager with a span's shared level on every rank (--prefill-span > 1, "
                                          "a dynamic plan with a staging region)");
            return false;
        }
        return true;
    }
    if (i == kStageFullMin || i == kStageFullPick) {   /* lever SP (ds41-int9) */
        const int hi = i == kStageFullMin ? 1048576 : 64;
        if (v < 0 || v > hi) {
            if (err)
                *err = i == kStageFullMin ? "stage_full_min takes 0 (off) or 1 .. 1048576 (the fewest tokens a full-plan "
                                            "step arms the prefill stager at; a smaller one streams its pooled experts "
                                            "in place)"
                                          : "stage_full_pick takes 0 (every pooled unit) or 1 .. 64 (the units one of the "
                                            "last K stager-size trunk steps routed)";
            return false;
        }
        const int cap = s.sp_capable.load(std::memory_order_acquire);
        if (v > 0 && cap != 1) {
            if (err)
                *err = std::string(kNames[i]) + "=" + std::to_string(v) + " refused: " +
                       (cap < 0 ? "no engine has registered it"
                                : "no prefill stager on every rank (a dynamic plan with a staging region)");
            return false;
        }
        return true;
    }
    if (i == kDs41PskK) {   /* lever PSK design 2: the scheduler's anchor stride */
        if (v < 1 || v > 4096) {
            if (err) *err = "ds41_psk_k takes 1 .. 4096 (every K-th periodic checkpoint position is an anchor under ds41_psk 2 / 3)";
            return false;
        }
        return true;
    }
    if (i == kDraftLendW) {
        if (v < 0 || v > 1) {
            if (err) *err = "draft_lend_w takes 1 (on) or 0 (off)";
            return false;
        }
        const int cap = s.draft_w_capable.load(std::memory_order_acquire);
        if (v == 1 && cap != 1) {
            if (err)
                *err = std::string("draft_lend_w=1 refused: ") +
                       (cap < 0 ? "no engine has registered the drafter's weight lend"
                                : "the drafter's weight lend is not set up: RADIANCE_DRAFT_LEND_WEIGHTS (with "
                                  "RADIANCE_DRAFT_LEND) at start, and a drafter with query-pass weights on every rank");
            return false;
        }
        return true;
    }
    if (i == kArenaD0) {
        if (v < 0 || v > 1) {
            if (err) *err = "arena_d0 takes 1 (on) or 0 (off)";
            return false;
        }
        const int cap = s.arena_d0_capable.load(std::memory_order_acquire);
        if (v == 1 && cap != 1) {
            if (err)
                *err = std::string("arena_d0=1 refused: ") +
                       (cap < 0 ? "no engine has registered its activation arena"
                                : "no decode rung below the largest of RADIANCE_DS41_ARENA_DECODE_ROWS (e.g. 8,48)");
            return false;
        }
        return true;
    }
    if (i == kDraftLendHyst) {
        if (v < 0 || v > 100) {
            if (err) *err = "draft_lend_hyst takes 0 (off) .. 100 (percent a move off a lent depth 0 must gain)";
            return false;
        }
        const int cap = s.lend_capable.load(std::memory_order_acquire);
        if (v > 0 && cap != 1) {
            if (err)
                *err = std::string("draft_lend_hyst=") + std::to_string(v) + " refused: " +
                       (cap < 0 ? "the drafter's lend is not set up: RADIANCE_DRAFT_LEND was not set at start"
                                : "the drafter's lend is not set up here: no drafter expert slab to lend");
            return false;
        }
        return true;
    }
    if (i == kDraftLendBorrow) {
        if (v < 0 || v > 1) {
            if (err) *err = "draft_lend_borrow takes 1 (on) or 0 (off)";
            return false;
        }
        const int cap = s.lend_capable.load(std::memory_order_acquire);
        if (v == 1 && cap != 1) {
            if (err)
                *err = std::string("draft_lend_borrow=1 refused: ") +
                       (cap < 0 ? "the drafter's lend is not set up: RADIANCE_DRAFT_LEND was not set at start"
                                : "the drafter's lend is not set up here: no drafter expert slab to lend");
            return false;
        }
        return true;
    }
    if (i == kDraftLend) {
        if (v < -1 || v > 4096) {
            if (err) *err = "draft_lend takes 0 (off), 1 (on), 2 .. 4096 (on, after that many cycles at depth 0) or -1 "
                            "(lent at every step, an identity check)";
            return false;
        }
        const int cap = s.lend_capable.load(std::memory_order_acquire);
        if (v != 0 && cap != 1) {
            if (err)
                *err = std::string("draft_lend=") + std::to_string(v) + " refused: " +
                       (cap < 0 ? "the drafter's lend is not set up: RADIANCE_DRAFT_LEND was not set at start"
                                : "the drafter's lend is not set up here: no drafter expert slab to lend (a "
                                  "static plan, a drafter without routed experts of its own, or one that "
                                  "cannot run the adaptive window)");
            return false;
        }
        return true;
    }
    if (i == kDraftCtxSkip) {
        if (v < 0 || v > 1) {
            if (err) *err = "draft_ctxskip takes 1 (on) or 0 (off)";
            return false;
        }
        const int cap = s.ctxskip_capable.load(std::memory_order_acquire);
        if (v == 1 && cap != 1) {
            if (err)
                *err = std::string("draft_ctxskip=1 refused: ") +
                       (cap < 0    ? "the context skip is not set up: RADIANCE_DRAFT_CTXSKIP was not set at start"
                        : cap == 2 ? "a two-node pipeline with lanes interleaves the steps the skip's ring keeps "
                                     "(tp8 S5); start with --pp-lanes 1 for it"
                                   : "the context skip is not set up here: no windowed block drafter drafting, or no "
                                     "tapped rows the engine can keep");
            return false;
        }
        return true;
    }
    if (i == kDraftDepth0 || i == kDraftHybrid) {
        /* draft_depth0 2: depth 0 forced (a test hook), 3: depth 0 by occupancy only (ds41-int10); accepted wherever 1 is. */
        if (v < 0 || v > (i == kDraftDepth0 ? 3 : 1)) {
            if (err)
                *err = std::string(kNames[i]) +
                       (i == kDraftDepth0 ? " takes 1 (on), 2 (forced, a test hook), 3 (occupancy only) or 0 (off)"
                                          : " takes 1 (on) or 0 (off)");
            return false;
        }
        const int cap = (i == kDraftHybrid ? s.hybrid_capable : s.draft_capable).load(std::memory_order_acquire);
        if (v >= 1 && cap != 1) {
            if (err)
                *err = std::string(kNames[i]) + "=" + std::to_string(v) + " refused: " +
                       (cap < 0 ? std::string("no scheduler has registered a drafter")
                        : i == kDraftHybrid
                            ? std::string("this deployment has no draft head that drafts chains (a serial or block "
                                          "head, not a tree, with --num-speculative-tokens N)")
                            : std::string("this deployment's drafter cannot run the adaptive window"));
            return false;
        }
        return true;
    }
    if (i == kDraftProbe) {
        if (v < 2 || v > 4096) {
            if (err) *err = "draft_probe takes 2 .. 4096 (cycles at depth 0 between probes)";
            return false;
        }
        return true;
    }
    if (i == kDraftHybridMatch) {
        if (v < 1 || v > 256) {
            if (err) *err = "draft_hybrid_match takes 1 .. 256 (tokens the lookup's match runs back)";
            return false;
        }
        return true;
    }
    if (i == kDsparkConfRows) {
        if (v < 0 || v > 64) {
            if (err) *err = "dspark_conf_rows takes 0 (the confidence plane at every cycle) or 1 .. 64 (only where the "
                            "step decoded at most that many sequences)";
            return false;
        }
        if (v != 0 && s.conf_capable.load(std::memory_order_acquire) != 1) {
            if (err)
                *err = std::string("dspark_conf_rows=") + std::to_string(v) + " refused: " +
                       (s.conf_capable.load(std::memory_order_acquire) < 0
                            ? "no engine has registered a drafter"
                            : "this deployment's drafter declares no confidence plane (deepseek41: "
                              "RADIANCE_DS41_DSPARK_CONF at start)");
            return false;
        }
        return true;
    }
    if (i == kDsparkConf || i == kDsparkAlt) {
        const bool conf = i == kDsparkConf;
        if (conf ? !dspark_conf_value_ok(v) : (v < 0 || v > 1)) {
            if (err)
                *err = conf ? "dspark_conf takes 0 (off), 1 (the reference rule: verify the longest prefix with "
                              "sigmoid >= 0.5), 5..95 (that rule at v/100), 101 or 105..195 (the rule capped by the "
                              "adaptive window, at (v-100)/100, 101 = 0.5), 300..399 (a fixed budget of (v-300)/10 "
                              "verified drafts a drafting sequence, given to the cycle's positions with the highest "
                              "cumulative confidence), 1000 x N + V (N 2..64, V 300..399: the budget V at a cycle that "
                              "decoded at least N sequences, the reference rule 1 below N under dspark_conf_rows), "
                              "10^7 x N2 + 10^5 x (V2 - 300) + 1000 x N1 + V1 (2 <= N1 < N2 <= 64, V1 / V2 300..399: "
                              "the budget V2 from N2 decoded sequences, V1 from N1, the reference rule 1 below N1) or 2 "
                              "(observe: count, cut nothing); any of them but 0 / 2 + 1000000000 (lever FAC: under "
                              "RADIANCE_DRAFT_FORCE_AL that policy reads the forced table's confidences -- a budget "
                              "spread evenly, the gate keeping what the table's conditionals clear)"
                            : "dspark_alt takes 1 (the shadow tree's branches, measured) or 0 (off)";
            return false;
        }
        const int cap = (conf ? s.conf_capable : s.alt_capable).load(std::memory_order_acquire);
        if (v != 0 && cap != 1) {
            if (err)
                *err = std::string(kNames[i]) + "=" + std::to_string(v) + " refused: " +
                       (cap < 0 ? "no engine has registered a drafter"
                                : conf ? "this deployment's drafter declares no confidence plane (deepseek41: "
                                         "RADIANCE_DS41_DSPARK_CONF at start)"
                                       : "this deployment's drafter declares no alternative branches (deepseek41: "
                                         "RADIANCE_DS41_DSPARK_ALT at start)");
            return false;
        }
        return true;
    }
    if (i == kDraftAdaptive) {
        if (v < -1 || v > 1) {
            if (err) *err = "draft_adaptive takes 1 (adaptive), 0 (fixed) or -1 (the configured window)";
            return false;
        }
        const int cap = s.draft_capable.load(std::memory_order_acquire);
        if (v == 1 && cap != 1) {
            if (err)
                *err = cap < 0 ? "draft_adaptive=1 refused: no scheduler has registered a drafter"
                               : "draft_adaptive=1 refused: this deployment's drafter cannot run the adaptive window "
                                 "(it needs a serial or block head drafting, --num-speculative-tokens N)";
            return false;
        }
        return true;
    }
    if (i == kAqlAcq) {
        if (v < 0 || v > 2) {
            if (err) *err = "aql_acq takes 0 (off), 1 (rule) or 2 (rule-w)";
            return false;
        }
        return true;
    }
    if (i == kRouteCopyOv) {   /* lever RCO (ds41-launch): the core's, read at recording */
        if (v < 0 || v > 1) {
            if (err) *err = "route_copy_ov takes 1 (a routing copy is recorded with its ranges, so the dispatch after it may "
                            "play unordered) or 0 (off: the copy orders what follows)";
            return false;
        }
        return true;
    }
    if (i == kSchedBiChunk) {
        if (v < 0 || v > 4) {
            if (err) *err = "sched_bi_chunk takes 0 (today), 1 (alone's boundaries), 2 (the interval grid), 3 / 4 (alone's "
                            "pieces cut on the interval / RADIANCE_SCHED_BI_GRID grid)";
            return false;
        }
        return true;
    }
    if (i == kSchedInterleave) {   /* lever DST */
        if (v < -1 || v > 64) {
            if (err) *err = "sched_interleave takes 0 .. 64 (decode-only steps after a chunk beside decoding sequences; 0 "
                            "= none, a chunk may ride every step) or -1 (back to --prefill-interleave)";
            return false;
        }
        return true;
    }
    if (i == kSchedShortBypass) {  /* lever DST */
        const int q = s.quantum.load(std::memory_order_acquire), top = s.max_tok.load(std::memory_order_acquire);
        if (v != 0 && (v < 0 || (q > 0 && v % q != 0) || (top > 0 && v > top) || top <= 0)) {
            if (err)
                *err = "sched_short_bypass takes 0 (off) or a multiple of the quantum (" + std::to_string(q) + ") up to " +
                       (top > 0 ? std::to_string(top) : std::string("--max-num-batched-tokens (no scheduler registered)")) +
                       ": the longest uncached rest a waiting request may run as one whole piece on a held step";
            return false;
        }
        return true;
    }
    if (i == kAqlHdp) {            /* tp8 loop U1: the AQL backend's, read at every doorbell */
        if (v != 0 && v != 1) {
            if (err) *err = "aql_hdp takes 0 (a store fence in front of a doorbell, as before) or 1 (the fence, then a store to the "
                            "card's host data path flush register, so the kernel arguments written through the BAR are in VRAM before "
                            "the packets that read them are announced: upstream 8f2e511f; tp8 loop U1)";
            return false;
        }
        return true;
    }
    if (i == kAqlWaitk) {          /* tp8 loop W1s: the AQL backend's, read at every event / ride wait it enqueues */
        if (v < 0 || v > 3) {
            if (err) *err = "aql_waitk takes 0 (an event / ride wait is its barrier-AND alone, as before), 1 (an event wait still pending "
                            "at enqueue gets a one-wave wait kernel ahead of its unchanged barrier-AND: lever WAITK, RADIANCE_AQL_WAITK), "
                            "2 (1, and ride waits too; tp8 loop W1s) or 3 (lever ASK, tp8 loop P155: 1 only for an event wait on a stream "
                            "made after the engine's serve began -- libr4d's side streams, e.g. lever ASH's share copy)";
            return false;
        }
        return true;
    }
    if (i == kHostSpin) {          /* tp8 loop D61: read at every wait it names, on each node */
        if (v < 0 || v > 524287 || (v > 8191 && !(v & 4096))) {
            if (err) *err = "host_spin takes N + 256 x M + 4096 x S (+ 8192 x L with S 1), N 0 .. 255 (spin up to N x 100 us before a wait "
                            "blocks; 0 = every wait blocks at once, as before), M 0 .. 15 (the sites: 1 rank barrier, 2 the leader's "
                            "drafter-end wait, 4 the follower's frame receive, 8 the loops' poll naps; 0 = every site; tp8 loop D61), S 0 / "
                            "1 (1: the two-node leader issues a whole lane head before it sends that step's frame, lever SAI, tp8 loop D91) "
                            "and L 0 .. 63 (with S 1: SAI only while the decode lanes' last steps decoded <= L sequences, lever SAI's load "
                            "bound, tp8 loop D91b)";
            return false;
        }
        return true;
    }
    if (i == kAqlIka) {            /* tp8 loop W3s: the AQL backend's, read at every packet it plays from a tape */
        if (v != 0 && v != 1 && v != 2 && v != 3) {
            if (err) *err = "aql_ika takes 0 (every played packet keeps the fences it has without the lever), 1 (lever IKA: a "
                            "self-acquiring kernel's played packet drops the packet release, and the acquire where the recording's IKA "
                            "marks allow; tp8 loop W3s), 2 (1, and core's own device-local copies / fills launched in their "
                            "self-acquiring forms: lever IKB, DRAFTER round 53) or 3 (2, and those copies / fills in their chain-capable "
                            "forms where lever CIK is on: lever CBL, DRAFTER round 64)";
            return false;
        }
        if (v >= 1 && env_aql_ika() == 0) {
            if (err) *err = "aql_ika " + std::to_string(v) + " needs RADIANCE_AQL_IKA=1 at start (which kernels are self-acquiring is "
                            "read at their first launch; unset here: tp8 loop W3s)";
            return false;
        }
        return true;
    }
    if (i == kAqlCik) {            /* tp8 loop W9: the AQL backend's, read at every live issue / played packet of a chain-capable kernel */
        if (v < 0) {
            if (err) *err = "aql_cik takes 0 (a chain-capable kernel issues and plays as the IKA kernel it also is: its record off), 1 "
                            "(lever CIK: it waits in-kernel on its queue's counter and adds a lane at its exit; tp8 loop W9) or N >= 2 "
                            "(lever CKW, DRAFTER round 108: CIK for dispatches of at most N work-items, wider ones as IKA kernels)";
            return false;
        }
        if (v >= 1 && env_aql_cik() == 0) {
            if (err) *err = "aql_cik " + std::to_string(v) + " needs RADIANCE_AQL_CIK=1 or 2 at start (which kernels are chain-capable is "
                            "read at their first launch; unset here: tp8 loop W9)";
            return false;
        }
        return true;
    }
    if (i == kPpTbandBound) {      /* tp8 loop D65: fn4 pp_tband 5's window / hysteresis, read on each node */
        const int w = v % 10000, h = v / 10000;
        if (v != -1 && v != 0 && (v < 0 || w < 20 || w > 5000 || h > 500)) {
            if (err) *err = "pp_tband_bound takes -1 / 0 (the start's RADIANCE_PP_TBAND_BOUND_MS / _H, defaults 200 / 20: as before) or W + "
                            "10000 x H with W = 20 .. 5000 ms and H = 0 .. 500 permille (fn4 pp_tband 5 judges the follower's recent card "
                            "working share against the leader's over the last W ms with hysteresis H; the follower's load report covers its "
                            "last W ms; tp8 loop D65)";
            return false;
        }
        return true;
    }
    if (i == kSampleNarrow) {      /* DRAFTER round 79, lever SNW: read at every sampler run, on each node */
        if (v != 0 && v != 1) {
            if (err) *err = "sample_narrow takes 0 (the vocabulary-parallel chain at the served candidate width, as before) or 1 (lever "
                            "SNW: an all-top-1 step's chain at 2 candidates a rank, the same token; DRAFTER track round 79)";
            return false;
        }
        if (v == 1 && env_sample_narrow() == 0) {
            if (err) *err = "sample_narrow 1 needs RADIANCE_SAMPLE_NARROW=1 at start (the narrow chain is declared then; unset here: "
                            "DRAFTER track round 79)";
            return false;
        }
        return true;
    }
    if (i == kHostSlack) {         /* tp8 loop D63: read at every sleep it covers, on each node */
        if (v < 0 || v > 1000) {
            if (err) *err = "host_slack takes 0 (every covered thread back to its default timer slack, as before) or 1 .. 1000 (the "
                            "timer slack in us of the threads that poll the pipeline's critical path with short sleeps: the lane loops' "
                            "naps, the link's send proxy, its receive-completion thread, the ring waits; tp8 loop D63)";
            return false;
        }
        return true;
    }
    if (i == kPpSendAsh) {         /* tp8 loop P46: the engine's, written into this node's send rings between steps */
        if (v != 0 && v != 1) {
            if (err) *err = "pp_send_ash takes 0 (a row-sharded payload's share crosses PCIe on the pass's stream, as before) or 1 (each "
                            "rank packs its share into its own card staging buffer and a side stream of the card copies it into the "
                            "send ring: RADIANCE_PP_SEND_ASH=N's shares of >= N rows; tp8 loop P46)";
            return false;
        }
        if (v == 1 && env_pp_send_ash() == 0) {
            if (err) *err = "pp_send_ash 1 needs the staging buffers RADIANCE_PP_SEND_ASH=N allocates at start (unset here; tp8 loop P46)";
            return false;
        }
        return true;
    }
    if (i == kSchedPubInc) {       /* tp8 loop P61: the scheduler's, read at every chunk publish */
        if (v < 0 || v > 7) {
            if (err) *err = "sched_pub_inc takes 0 .. 7: bit 1 = a running prompt's chunk publish inserts only what changed since the "
                            "request's last publish (lever PCI, tp8 loop P61; 0 = the whole computed prefix, as before), bit 2 = a snapshot's "
                            "key extends the request's prompt chain from its memo (tp8 loop P63; 0 = hashed from block 0, as before), "
                            "bit 4 = past the D55b hold's bound a fresh prompt waits on while the sibling computing its head moves "
                            "(lever PHL, tp8 loop P98; 0 = it computes the head itself at the bound, as before)";
            return false;
        }
        return true;
    }
    if (i == kSchedBiSrpt) {       /* tp8 loop P87: the scheduler (one process or a pipeline's decode lanes), read at every plan */
        if (v < 0 || v > 600000) {
            if (err) *err = "sched_bi_srpt takes 0 (today: a running prompt's chunk first, the queue in order), 1 (lever SRB, tp8 loop P87: "
                            "the step's prefill to the prompt with the fewest rows left) or N 2 .. 600000 (1 + an N-ms age bound)";
            return false;
        }
        return true;
    }
    if (i == kTapeCap) {           /* tp8 loop D101: each node's ranks, read at every recording */
        if (v != 0 && (v < 8 || v > 1024)) {
            if (err) *err = "tape_cap takes 0 (the start's cap: RADIANCE_TAPE_CAP or 24 recorded passes a lane) or N 8 .. 1024 "
                            "(lever TCAP, tp8 loop D101: N recorded passes a lane, x the node's lanes)";
            return false;
        }
        return true;
    }
    if (i == kPcUnrest) {          /* tp8 loop D103: the leader's scheduler, handed to the prefix cache at a reset */
        if (v < 0 || v > 3) {
            if (err) *err = "pc_unrest takes 0 (off, today), 1 (F72's rule: a publisher's own snapshots deeper than an entry the cache "
                            "keeps another publisher's copy of are retired), 2 (= 1) or 3 (lever UNR3: its own copies stay as an overlay of "
                            "those snapshots) (tp8 loop D103; the prefix cache takes it at the next /reset_prefix_cache)";
            return false;
        }
        return true;
    }
    if (i == kPpDha) {             /* tp8 loop D117: the leader's lanes loop, read at every planning round */
        if (v < 0 || v > 1) {
            if (err) *err = "pp_dha takes 0 (today) or 1 (lever DHA without the LSO ring, tp8 loop D117: a BG step of >= RADIANCE_PP_SEG_ROWS "
                            "rows planned while decode lanes' tails are ready holds its head until those tails were taken, at most "
                            "RADIANCE_PP_DHA_BOUND_MS; with or without RADIANCE_PP_LEAD_SEG, = pp_lead_seg + 2097152's rule)";
            return false;
        }
        return true;
    }
    if (i == kPpLbp) {             /* tp8 build lane LBP: the leader's lanes loop, read at every planning round */
        /* tp8 loop D141 (lever LBK): + 8 x K (K 1..3) on a pull form (low bits 1 / 2, LBL's 4 or not) */
        const bool lbk = v >= 8 && v < 32 && ((v & 3) == 1 || (v & 3) == 2);
        if (!lbk && (v < 0 || v > 6 || v == 3)) {
            if (err) *err = "pp_lbp takes 0 (today) or 1 (lever LBP, tp8 build lane: an idle BG lane about to plan first takes the next LBG "
                            "piece of a running prompt from its home decode lane, not at the home's next plan; needs pp_long_bg > 0) or 2 "
                            "(LBP in SRB's order: the running LBG prompt with the fewest rows left over the decode lanes first; tp8 loop "
                            "PREFILL round 97, lever LBO), each + 4 for lever LBL (tp8 loop D127: the last chunk of a prompt whose LBG "
                            "pieces are in flight goes through LBG's walk -- lent to an idle BG lane or held -- never home beside decode "
                            "rows): 4, 5 or 6; with a pull (1 / 2 / 5 / 6) + 8 x K, K 1..3, for lever LBK (tp8 loop D141: the pull only "
                            "while fewer than K other BG lanes are busy): 9 .. 30";
            return false;
        }
        return true;
    }
    if (i == kPpPrbX) {            /* PREFILL TEAM 1126 PWD / PTU: each node's own, read at every weight wait / PRB release */
        if (!pp_prb_x_ok(v)) {   /* DECODE round 147: + 67108864 x K, K 1 .. 15, + 1073741824 with K (lever PLG, tp8 loop D203); PREFILL round 128: + 33554432 (lever LRL, tp8 loop P163 (e)); PREFILL round 127: + 16777216 (lever BVD, tp8 loop P170); PREFILL round 126: + 8388608 (lever RKG, tp8 loop P169); PREFILL round 122: + 524288 (lever VHI, tp8 loop P161); round 123: + 1048576 (lever RKL, P162); round 124: + 2097152 (lever RKR, P164), + 4194304 (lever FLIR, P165) */
            if (err) *err = "pp_prb_x takes 0 (today) .. 2147483647, bits: 1 (lever PWD: one stream wait a PRB layer event a lane), 2 (lever PTU on "
                            "the leader: body units that went back to the host while PRB holds the body are swapped in again), 4 (PTU on "
                            "the follower too), 8 (lever PEL on the leader: the body leaves behind the prompt's last head), 16 (lever TFL "
                            "with PEL: that leave also fills the tail layers' pooled units, swapped back after the tail), 32 (lever FPIE "
                            "on the follower: its body enters after 3,000 ms without a step frame, the next long prompt's body frame "
                            "adopts it), 64 (lever FEL on the follower: the prompt's last pass runs as its body and cone segments with "
                            "PRB's leave between them), 128 (with 64: that leave also fills the cone's other pooled units), 256 (with 64: "
                            "also a last pass the prefill stager would arm, which then runs unarmed), 512 (lever IFL on the follower, "
                            "with 32: at FPIE's idle entry its arena loan goes to a PRB body pass's level and the lent slots are filled "
                            "then, not behind the next cold prompt's passes), 1024 (with 64: lever FRL, FEL's leave rolled over the last pass's body segments: "
                            "behind each one its layers' body units leave and victims take their slots, lowest cone layer first), 2048 (with 1024 and 256: "
                            "the cone segment of an armed last pass keeps its prefill stager), 4096 (with 64: lever FLH, the follower's FEL / FRL "
                            "segments the stager does not arm take the card's link hold around their collectives, so PRB's swap copies "
                            "pause during them), 8192 (lever PSS: each node's PRB swaps copy on a transfer stream of their own, so they "
                            "never queue behind the prefill stager's lists and other transfer work; the shared stream waits for them), "
                            "16384 (lever PFR on the leader: a head release's swap -- ENTER, PIE's adopt top-up, PTU -- issues its copies "
                            "at the pass's first routed op, behind the token ops and layer 0's attention, not before them; a follower "
                            "ignores it), 32768 (lever SSO on the leader, tp8 loop P148: RADIANCE_PP_SPAN_SHORT acts as 0 -- a lone "
                            "prompt of any length plans the pieces of the span plan an idle engine plans, not one checkpoint interval a "
                            "piece; a follower ignores it), 65536 (lever HLE on the leader, tp8 loop P150: a head part's prefill stager walks only "
                            "the head's layers [0, h), not into the tail layers its pass never runs; a follower ignores it), 131072 (lever RGH on the "
                            "leader, tp8 loop P152: the activation arena's loan does not regrow while PRB holds the body for a cold "
                            "prompt, so no lent-slot fills run behind its body passes; a follower ignores it), 262144 (lever LIR on the leader, "
                            "tp8 loop P153: at PIE's idle entry the arena's loan is recalled to 0 before the entry picks its victims, so "
                            "the cold's first head recalls no body unit for PIE's adopt to top up; a follower ignores it), 524288 (lever VHI on the "
                            "follower, tp8 loop P161: PRB's entry and top-ups take their victims from the highest non-body layer first, coldest "
                            "first inside a layer, so the cone's first layers keep their residents and FRL restores the last ones' under the body; "
                            "a leader ignores it), 1048576 (lever RKL on the follower, tp8 loop P162: a full-plan pass the prefill stager would "
                            "stage nothing in keeps the ring region at the arena's top lent to the expert slab instead of taking the whole loan "
                            "back; a leader ignores it), 2097152 (lever RKR on the follower with RKL, tp8 loop P164: such a kept pass whose rows fit a RADIANCE_PP_ARENA_RUNGS_HIGH rung runs at the smallest one and keeps its whole lend, the loan grown to it; without RKL's bit it does nothing; a leader ignores it), 4194304 (lever FLIR on the follower, tp8 loop P165: at FPIE's idle entry the arena loan is recalled to 0 before IFL's step and the entry's victims, so no body unit stays in a lent slot for the cold's first full-plan pass to recall; a leader ignores it), 8388608 (lever RKG on the follower with RKR, tp8 loop P169: RKR's loan growth only while the prompt has had no RKL fallback; without RKR's bit it does nothing; a leader ignores it), 16777216 (lever BVD on the follower, tp8 loop P170: a cold's last pass that is a tail band pass under FEL / FRL restores the band layers' victims behind the pass, not inside it; a leader ignores it), 33554432 (lever LRL on the leader with PEL, tp8 loop P163 (e): the prompt's last head rolls PEL's leave + TFL's fill -- behind each RADIANCE_PP_LRL_CUTS cut's layers every rank swaps their body units out and the victims / fill units in, gated behind what it issued; a follower ignores it), + 67108864 x K, K 1 .. 15 (lever PLG on the leader, tp8 loop D203: PRB's body enters -- ENTER, PIE's adopt -- only while at most 2 x (K - 1) running requests decode over the lanes; a follower ignores it), + 1073741824 with K (PLG-L: a held body also leaves at a body release while more than 2 x (K - 1) + 2 requests decode); set on both nodes";
            return false;
        }
        return true;
    }
    if (i == kStageNoyield) {      /* tp8 loop R107 SNY: each node's own, read at every armed stager pass */
        /* + 2 x M: lever EKP's mode M (tp8 loop D148, DECODE round 120); + 8: lever FSA (tp8 loop D154, DECODE round 124) */
        if (!stage_noyield_ok(v)) {
            if (err) *err = "stage_noyield takes 0 (today) or 1 (lever SNY, tp8 loop R107: in a pass the prefill stager armed, a "
                            "collective takes no link hold, so the stager's copy lists never pause while it runs; set on both nodes), "
                            "+ 2 x M for lever EKP's mode M 1 / 2 (tp8 loop D148: the early layers kept across decode passes / and "
                            "across the leader's tail parts; RADIANCE_STAGE_KEEP_EARLY's modes, in process): 0 .. 5; each + 8 for "
                            "lever FSA (tp8 loop D154: a pipeline follower's BG newcomer body run in segments arms the prefill "
                            "stager at lever SA's place and keeps the layers it staged ahead across the passes between its "
                            "segments; the follower acts on it, the leader ignores it): 8 .. 13; + 16 more: FSA with the loan "
                            "regrowing between newcomers (no hold at lever SA's loan): 24 .. 29; + 32 more (lever FS1, tp8 loop "
                            "D160): FSA only on a split pass of ONE prompt, a BG pass of 2+ newcomers unarmed as today: 40 .. 45, "
                            "56 .. 61; + 64 x K, K 1 .. 3, with FSA (lever FSK, tp8 loop D181): an FSA segment copies only the "
                            "pooled units one of the last K recorded big steps routed (lever SA's stage_pick rule), the rest read "
                            "in place: 72 .. 253; + 256 more with K >= 1 (lever FSW, tp8 loop D186): the pick arms only a body whose "
                            "X1 has not landed at its first segment, one whose X1 is in runs unarmed: 328 .. 509; + 512 on any of these "
                            "(lever PHS, tp8 loop D179: a pipeline leader pre-staging a BGH-held newcomer's head's first routed layers "
                            "at lever SA's place while the hold lasts; a follower ignores it): 512 .. 1021";
            return false;
        }
        return true;
    }
    if (i == kArenaHold) {         /* tp8 loop D151 ALH: each node's own arena loan, read at every step's / pass's end */
        if (!arena_hold_ok(v)) {
            if (err) *err = "arena_hold takes 0 (today: the start's RADIANCE_ARENA_HOLD_MS, else 2000 ms) or H 1 .. 60000 (lever ALH, "
                            "tp8 loop D151: the activation arena's loan to the expert slab regrows H ms after the last larger step; a "
                            "step whose prompt continues (a follower: a full-plan pass) keeps today's hold; set on both nodes), each "
                            "+ 100000 for lever BRP (tp8 loop D172: a pipeline follower's split pass above the span's shared level takes "
                            "the smallest RADIANCE_PP_ARENA_RUNGS_HIGH rung that holds it): 100000 .. 160000; + 200000 for lever BRL (tp8 "
                            "loop D173: a pipeline leader's lone step of 2+ prompts does, the stager's ring at the rung's place): 200000 .. "
                            "260000; both: 300000 .. 360000";
            return false;
        }
        return true;
    }
    if (i == kPpXoSkip) {          /* tp8 loop D156 XSK: each node's own, read at every prefetch / staging call */
        if (!pp_xo_skip_ok(v)) {
            if (err) *err = "pp_xo_skip takes 0 (today) .. 7, bits: 1 (lever XSK, tp8 loop D156: the in-layer expert staging (lever XO) "
                            "stages nothing: a routed layer's pooled units are read in place, its xo kernels are not launched), 2 (the "
                            "expert prefetch (RADIANCE_XPREFETCH) predicts and copies nothing for the next layer), 4 (tp8 loop D158: XO's "
                            "gate_up copy job ends at the next 64 KiB above the down codes' start, so the bytes after the gate_up region "
                            "land with it), each + 8 x K, K 1 .. 15 (8 .. 127; lever FSB, tp8 loop D171: a pipeline follower copies up "
                            "to 16 x K pooled units a rank of a BG body's next segment into slab slots behind the segment it issued; + 128 "
                            "with K >= 1, 136 .. 255: a swap right before each other pass in the gap, none in a gap without one), each + 256 x J, "
                            "J 1 .. 7 (256 .. 2047; lever FSP, tp8 loop D176: an idle follower copies up to 64 x J pooled units a rank of "
                            "a BG body's first 8 layers in before its pass while that lane's X1 has not landed); placement only (rule A); "
                            "set on both nodes";
            return false;
        }
        return true;
    }
    if (i == kXpfKlist) {          /* dev1129 XPF XKP: each node's own, read at every mover copy list */
        if (!xpf_klist_ok(v)) {
            if (err) *err = "xpf_klist takes 0 (today) .. 127: bits 1 (lever XKP, dev1129 XPF: the prefill stager's copy lists), 2 (lever "
                            "PRB's and FSB's swap lists), 4 (the heat moves: promotions and the demotions that write back) run as the "
                            "core's gated link-copy kernels on the list's stream (lever SDK's form, in list order) instead of the card's "
                            "SDMA queue, each + 8 x (W - 1), W 1 .. 16 workgroups a copy (32 KiB in flight each); placement only (rule "
                            "A: the same bytes, the same order); each node's own";
            return false;
        }
        return true;
    }
    if (i == kPpKvf) {             /* tp8 build lane KVF: each node's KV-copy check CRC, read at every check */
        if (v != 0 && (v < 2 || v > 64)) {
            if (err) *err = "pp_kvf takes 0 (today: the KV-copy check's CRC serial) or N 2 .. 64 (lever KVF, tp8 build lane: the CRC over N "
                            "threads, a card group through pinned staging; the same values)";
            return false;
        }
        return true;
    }
    if (i == kPcEntry) {           /* tp8 loop D116: the leader's scheduler, handed to the prefix cache at a reset */
        if (v < 0 || v > 4096) {
            if (err) *err = "pc_entry takes 0 (the groups' lcm, today) or N = 1 .. 4096 tokens an entry (lever PCE, tp8 loop D110 / D116: the "
                            "prefix cache takes it at the next /reset_prefix_cache when N is a multiple of the lcm dividing the chunk "
                            "quantum and the drop left the cache empty; else it keeps its entry and says why)";
            return false;
        }
        return true;
    }
    if (i == kPcKeep) {            /* tp8 loop P82: the scheduler + prefix cache, read at every publish trim / snapshot reservation */
        if (v < 0 || v > 19) {
            if (err) *err = "pc_keep takes P + 4 x R, 0 .. 19 (lever PCK, tp8 loop P82): P the snapshot retention (0 the start's "
                            "--checkpoint-policy, 1 geometric-backoff, 2 tip-only, 3 keep-all), R the free reserve the publish trim "
                            "keeps (0 a quarter, as before, 1 an eighth, 2 a sixteenth, 3 a thirty-second, 4 none)";
            return false;
        }
        return true;
    }
    if (i == kPpSnapHead) {        /* tp8 loop P70: the leader's scheduler + engine, read at every plan of a lane */
        if (v < 0 || v > 1) {
            if (err) *err = "pp_snap_head takes 0 (a chunk whose snapshot sits at its end holds its sequence until its commit, as before) or 1 "
                            "(a follow-up turn's snapshot saved by node part -- head layers behind the head, the rest behind the tail -- "
                            "and no commit hold; tp8 loop P70)";
            return false;
        }
        return true;
    }
    if (i == kPpBgRestore) {       /* tp8 loop P67: the leader's scheduler, read at every plan of a decode lane */
        if (v < 0 || v > 2) {
            if (err) *err = "pp_bg_restore takes 0 (a follow-up turn's snapshot restore stays on its home lane's MIXED step, as before), 1 "
                            "(its rest goes to a BG lane with the restore, the snapshot pinned until the piece commits; lever RBG, tp8 loop P67) "
                            "or 2 (1 + a restore no BG lane can take now is held for one, its snapshot pinned, up to RADIANCE_PP_LONG_BG_HOLD_MS; "
                            "lever RBH, tp8 loop P77)";
            return false;
        }
        return true;
    }
    if (i == kPpWaitSteal) {       /* tp8 loop P65: the leader's scheduler, read at every plan of a decode lane */
        if (!pp_wait_steal_ok(v)) {
            if (err) *err = "pp_wait_steal takes 0 (a waiting request is admitted only by the lane it was routed to, as before), D = 1 .. 8 "
                            "(a decode lane's plan also takes fresh waiting requests from the other decode lanes while it has a free card "
                            "and the lanes' live counts stay within D; lever WST, tp8 loop P65), D + 256 = 257 .. 264 (and requests "
                            "their lane's --prefill-interleave hold keeps out, while the taking lane holds none; lever WSH, tp8 loop P76), "
                            "or either + 512 = 513 .. 520 / 769 .. 776 (the bound shrinks at low load: min(D, (a + b) / 4) with a + b the "
                            "two lanes' live total; lever WSL, tp8 loop P80)";
            return false;
        }
        return true;
    }
    if (i == kPpLongBg) {          /* tp8 loop P59b: the leader's scheduler, read at every plan of a decode lane */
        if (!pp_long_bg_ok(v)) {
            if (err) *err = "pp_long_bg takes 0 (a long prompt's chunks beside its lane's decode rows run there, as before) or N = 1 .. 8 "
                            "(they go as interval-grid pieces to the first N BG lanes that are idle, the home's step keeping its decode "
                            "rows alone; lever LBG, tp8 loop P59b), + 16 (LBT: also while its lane's --prefill-interleave hold runs, for "
                            "the idle BG lanes only) and / or + 32 (LBN: no time hold -- with no idle BG lane and nothing of it in flight "
                            "the chunk runs home at once; tp8 loop R79) and / or + 64 (LBW: an idle BG lane's piece is the span piece an "
                            "idle engine plans there; tp8 loop P79b) and / or + 128 x k, k = 1 .. 16 (LBA: a walk stopped at a head refused "
                            "for budget goes on for fresh whole rests of <= 256 x k rows on the rows LBG takes out of the plan; tp8 loop P86) and / or "
                            "+ 4096 (HXP: a time hold's expiry stands for the rest of its plan; tp8 loop P107) and / or + 8192 (CRL: a "
                            "cone replay's chunk goes through LBG's walk too; tp8 loop D129) and / or + 16384 (BGN: N caps every BG lend "
                            "path, the BG lanes from N on take no work; tp8 loop D137) and / or + 32768 / + 65536 (HRB: the rows LBA's "
                            "early walk held / lent out of the plan go back to the step's budget; tp8 loop P107b) and / or + 131072 (HRW: with HRB, the running "
                            "prompts the running walk did not reach take those rows first; tp8 loop P107c)";
            return false;
        }
        return true;
    }
    if (i == kPpColdBg) {          /* tp8 loop P58: the leader's scheduler, read at every lending walk */
        if (v < 0 || v > 8) {
            if (err) *err = "pp_cold_bg takes 0 (a lone cold prompt's chunks keep to the decode lanes, as before) or N = 1 .. 8 (they also "
                            "go to the first N BG lanes where one has an empty inbox: up to decode lanes + N chunks in flight; lever CDP, "
                            "tp8 loop P58)";
            return false;
        }
        return true;
    }
    if (i == kSchedLaneRoom) {     /* tp8 loop D56: the scheduler's, read at every room gate */
        if (v != 0 && v != 1) {
            if (err) *err = "sched_lane_room takes 0 (a lane's admission room gates count its own running requests, as before) or 1 "
                            "(they count every lane's running requests, as one process's gate counts its one running set; tp8 loop D56)";
            return false;
        }
        return true;
    }
    if (i == kSchedSrf) {          /* tp8 loop P44: the scheduler's, read at every step it plans */
        if (v < 0 || v > 2) {
            if (err) *err = "sched_srf takes 0 (today's plan), 1 (running prompts with no decode row and no admission possible take "
                            "the step one at a time, the fewest rows left first: upstream 67cf57b8, in each lane) or 2 (1, and across "
                            "the decode lanes of a pipeline, a lane holding back a waiting prompt longer than that one's rest; tp8 loop P44)";
            return false;
        }
        return true;
    }
    if (i == kSchedTailInner) {    /* lever TI (ds41-pf2): the scheduler's, read at every step it plans */
        if (!tail_inner_ok(v)) {
            if (err) *err = "sched_tail_inner takes 0 (off: lever G's fine tail snapshot cuts the prompt's last chunk there), 1 "
                            "(the snapshot is taken inside the last chunk, which runs whole; needs a plugin serving "
                            "rad_ckpt_conv_src where the model keeps a CONV window) or R = 128 .. 65536 rows (1 + lever CONE1, "
                            "tp8 loop P128: a lone prefill's piece whose next lever-PSK target lies less than R rows past its end "
                            "runs through the prompt's end where that fits, so the target's cone runs in one pass; 2592 = "
                            "deepseek41's reach under PSK-L20) or R + 131072 (also, where that does not fit, the piece cut back to "
                            "the deepest multiple of 128 at or below the target less R, tp8 loop P128b), + 262144 (the join may take the "
                            "full plan for a prompt under the span minimum, tp8 loop P128c)";
            return false;
        }
        return true;
    }
    if (i == kSchedTailGrid) {     /* lever G (ds41-tailgrid): the scheduler's, latched by a request at its admission */
        if (!tail_grid_ok(v)) {
            if (err) *err = "sched_tail_grid takes 0 (off: a prompt's tail snapshot on the resume grid, where its last chunk "
                            "starts) or 128 / 256 / 512 / 1024 / 2048 (the tail snapshot at the deepest multiple of it that leaves "
                            "the prompt's last piece at least 128 rows, under --prefix-resume exact)";
            return false;
        }
        return true;
    }
    if (i == kSchedNoa) {          /* lever NOA */
        const int cap = s.mixed_capable.load(std::memory_order_acquire);
        if (v != 0 && (v < 1 || v > 2 || cap != 1)) {
            if (err)
                *err = (v < 1 || v > 2) ? std::string("sched_noa takes 0 (off), 1 (one prefill a step D turns away beside another "
                                                      "prefill takes D's piece at the step's --max-num-batched-tokens room) "
                                                      "or 2 (as many as that room holds)")
                              : std::string("sched_noa=") + std::to_string(v) + " refused: " +
                                    (cap < 0 ? "no scheduler has registered"
                                             : "no shared step here (--prefill-span 1: every step is planned at "
                                               "--max-num-batched-tokens)");
            return false;
        }
        return true;
    }
    if (i == kSchedCbHoldMs) {     /* lever CBH */
        if (v < 0 || v > 60000) {
            if (err) *err = "sched_cb_hold_ms takes 0 (off) or 1 .. 60000: how long a waiting newcomer's admission may be held "
                            "(while >= 2 sequences decode) so that sched_cb_hold_k newcomers start in one step";
            return false;
        }
        return true;
    }
    if (i == kSchedCbHoldK) {      /* lever CBH */
        if (v < 2 || v > 64) {
            if (err) *err = "sched_cb_hold_k takes 2 .. 64: the waiting newcomers that end a co-batch hold";
            return false;
        }
        return true;
    }
    if (i == kSchedRowCap) {       /* lever CAP48 */
        if (v < 0 || v > 4096) {
            if (err) *err = "sched_row_cap takes 0 (off) or 1 .. 4096: the most decode rows a step carries (drafts trimmed, "
                            "the deepest first; a step whose decoding sequences alone exceed it is left as planned)";
            return false;
        }
        return true;
    }
    if (i == kSchedBypassTotal) {  /* lever DST */
        const int q = s.quantum.load(std::memory_order_acquire);
        if (v != 0 && (v < 0 || v > 65536 || (q > 0 && v % q != 0))) {
            if (err)
                *err = "sched_bypass_total takes 0 (one-piece requests only) or a multiple of the quantum (" + std::to_string(q) +
                       ") up to 65536: the longest uncached rest the bypass takes and runs piece by piece";
            return false;
        }
        return true;
    }
    if (i == kSchedMixedTok) {     /* lever DST */
        const int cap = s.mixed_capable.load(std::memory_order_acquire);
        const int top = s.mixed_start.load(std::memory_order_acquire);
        const int q = s.quantum.load(std::memory_order_acquire);
        if (v != 0 && cap != 1) {
            if (err)
                *err = std::string("sched_mixed_tok=") + std::to_string(v) + " refused: " +
                       (cap < 0 ? "no scheduler has registered" : "no shared step here (--prefill-span 1: every step is "
                                                                  "planned at --max-num-batched-tokens)");
            return false;
        }
        if (v != 0 && (v < 128 || v > top || (q > 0 && v % q != 0))) {
            if (err)
                *err = "sched_mixed_tok takes 0 (back to the shared budget, " + std::to_string(top) + ") or 128 .. " +
                       std::to_string(top) + ", a multiple of the quantum (" + std::to_string(q) +
                       "): the budget of a step that is not a lone prefill's span step, never above the one the "
                       "plugin's arenas were sized for";
            return false;
        }
        return true;
    }
    /* A plugin's switch: the plugin that serves it says which values it knows. */
    std::lock_guard<std::mutex> lk(s.mu);
    find_hooks(s);
    int owners = 0, refused = 0, unchecked = 0;
    for (const Hooks& k : s.hooks) {
        if (!k.accepts) { ++unchecked; continue; }
        const int r = k.accepts(kNames[i], v);
        if (r > 0) ++owners;
        if (r < 0) ++refused;
    }
    if (refused > 0) {
        if (err) *err = std::string(kNames[i]) + "=" + std::to_string(v) + " refused: the plugin that serves it does not "
                        "know that value";
        return false;
    }
    if (owners == 0 && unchecked == 0) {
        if (err) *err = std::string(kNames[i]) + " refused: no loaded plugin serves it";
        return false;
    }
    return true;
}

/* ---- tp8 S4: the two-node pipeline (review F2 / F3) ---------------------------------------------- */
namespace {
std::mutex& peer_mu() { static std::mutex m; return m; }
PeerCheck& peer_fn() { static PeerCheck f; return f; }
}  // namespace

bool follower_switch(int i) {
    if (i < 0 || i >= kSwitches) return false;
    return plugin_switch(i) || i == kAqlAcq || i == kAqlHdp || i == kRouteCopyOv || i == kPlaceLf || i == kPlaceSwapLent ||
           i == kHeatMinGainX100 || i == kHeatHystX100 || i == kPlaceHb ||
           i == kPpFolReserve ||   /* tp8 loop IDEAS #9: the follower's own loop reads it */
           i == kPpSendAsh ||      /* tp8 loop P46: each node's own send rings (the follower's X2) */
           i == kAqlWaitk ||       /* tp8 loop W1s: each node's own AQL waits */
           i == kAqlIka ||         /* tp8 loop W3s: each node's own played packets */
           i == kAqlCik ||         /* tp8 loop W9: each node's own issued / played packets */
           i == kHostSpin ||       /* tp8 loop D61: each node's own waits */
           i == kHostSlack ||      /* tp8 loop D63: each node's own threads' sleeps */
           i == kTapeCap ||        /* tp8 loop D101: each node's own ranks' tape LRUs */
           i == kPpKvf ||          /* tp8 build lane KVF: each node's own KV-copy check CRC */
           i == kStageNoyield ||   /* tp8 loop R107 SNY: each node's own armed stager passes */
           i == kArenaHold ||      /* tp8 loop D151 ALH: each node's own arena loan (the follower's under lever FAL) */
           i == kPpPrbX ||         /* PREFILL TEAM 1126 PWD / PTU: each node's own waits and PRB releases */
           i == kPpXoSkip ||       /* tp8 loop D156 XSK: each node's own prefetch / staging calls */
           i == kXpfKlist ||       /* dev1129 XPF XKP: each node's own copy lists */
           i == kSampleNarrow ||   /* DRAFTER round 79 (lever SNW): each node's own sampler */
           i == kPpTbandBound ||   /* tp8 loop D65: the leader's judge and the follower's load report, one window */
           i == kPpSegSet;         /* tp8 loop D33: likewise */
}

void set_peer_check(PeerCheck f) {
    std::lock_guard<std::mutex> lk(peer_mu());
    peer_fn() = std::move(f);
}

int check_node(const std::string& name, int v, std::string* err) { return check_here(name, v, err) ? 1 : -1; }

bool check(const std::string& name, int v, std::string* err) {
    std::string here_err;
    const bool here = check_here(name, v, &here_err);
    PeerCheck peer;
    {
        std::lock_guard<std::mutex> lk(peer_mu());
        peer = peer_fn();
    }
    const int i = switch_index(name);
    /* tp8 loop IDEAS #9: pp_fol_reserve acts on the follower alone -- its boundaries decide (the leader checks the range) */
    /* tp8 loop D33: pp_seg_set likewise (the follower's boundaries decide) */
    if (peer && (i == kPpFolReserve || i == kPpSegSet) && here && v > 0) {
        std::string why;
        const int r = peer(name, v, &why);
        if (r > 0) return true;
        if (err)
            *err = name + "=" + std::to_string(v) + (r < 0 ? " refused by the pipeline's follower: " + why
                                                          : " not answered by the pipeline's follower: " + why);
        return false;
    }
    /* One machine (no peer), the leader's own verdict on a switch only it acts on, or a plugin
     * switch it takes itself: as before. */
    if (!peer || i < 0 || !plugin_switch(i) || here) {
        if (!here && err) *err = here_err;
        return here;
    }
    /* A plugin switch this node refuses -- a lever whose layers the other node holds (ds41_e2 on a
     * leader with no Engram layer) -- is the pipeline's if the other node takes it; each node then
     * applies what its own plugins take (apply_pending refuses the rest, named in its log). */
    std::string why;
    const int r = peer(name, v, &why);
    if (r > 0) return true;
    if (err) *err = here_err + (r < 0 ? "; the pipeline's other node refuses it too: " + why
                                      : "; the pipeline's other node did not answer: " + why);
    return false;
}

void requests(uint32_t* count, int32_t* value) {
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    for (int i = 0; i < kSwitches; ++i) {
        count[i] = s.req_n[i];
        value[i] = s.req_v[i];
    }
}

int follow(const uint32_t* count, const int32_t* value, int n, uint32_t* taken, std::vector<std::string>* skipped) {
    int asked = 0;
    for (int i = 0; i < n && i < kSwitches; ++i) {
        if (count[i] == taken[i]) continue;
        taken[i] = count[i];
        if (!follower_switch(i)) continue;   /* the scheduler's or the drafter's: the leader's alone */
        std::string e;
        if (!request(kNames[i], value[i], &e)) {
            if (skipped) skipped->push_back(std::string(kNames[i]) + "=" + std::to_string(value[i]) + ": " + e);
            continue;
        }
        ++asked;
    }
    return asked;
}

void note_peer(const int32_t* v, int n) {
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    s.peer_n = std::min(n, (int)kSwitches);
    for (int i = 0; i < s.peer_n; ++i) s.peer_v[i] = v[i];
}

bool request(const std::string& name, int v, std::string* err) {
    if (!check(name, v, err)) return false;
    if (name == "epoch_bump") {
        State& s = st();
        std::lock_guard<std::mutex> lk(s.mu);
        if (v) { s.bump = true; s.any_pending = true; s.queued.store(true, std::memory_order_release); }
        return true;
    }
    const int i = switch_index(name);
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    s.want[i] = v;
    s.pend[i] = true;
    s.any_pending = true;
    s.queued.store(true, std::memory_order_release);
    return true;
}

bool apply_pending(int step, int* sched) {
    if (sched)
        for (int i = 0; i < kSwitches; ++i) sched[i] = kNoChange;
    State& s = st();
    if (!s.queued.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::mutex> lk(s.mu);
    s.queued.store(false, std::memory_order_relaxed);
    if (!s.any_pending) return false;
    s.any_pending = false;
    bool changed = false;
    std::string what, spin_before, slack_before;
    for (int i = 0; i < kSwitches; ++i) {
        if (!s.pend[i]) continue;
        s.pend[i] = false;
        int v = s.want[i];
        ++s.req_n[i];       /* tp8 S4: the request as asked, whatever this node makes of it */
        s.req_v[i] = v;
        if (i == kDraftAdaptive) {
            if (v < 0) v = s.draft_configured.load(std::memory_order_acquire);
            if (v == 1 && s.draft_capable.load(std::memory_order_acquire) != 1) {
                RAD_WARN("fn4: draft_adaptive -> 1 at step %d refused: the drafter cannot run the adaptive window", step);
                continue;
            }
        }
        /* lever DST: back to the flag / the shared budget is stored as unset (-1 / 0), compared as the value it means */
        if (i == kSchedInterleave && v < 0) {
            const int fl = s.il_flag.load(std::memory_order_acquire);
            const int was = s.val[i].load(std::memory_order_acquire);
            s.val[i].store(-1, std::memory_order_release);
            if (was < 0 || was == fl) continue;   /* the flag's count already ran */
            changed = true;
            what += std::string(what.empty() ? "" : ", ") + kNames[i] + "=flag(" + std::to_string(fl) + ")";
            continue;
        }
        if (i == kSchedMixedTok && v <= 0) {
            const int was = s.val[i].load(std::memory_order_acquire);
            s.val[i].store(0, std::memory_order_release);
            if (was <= 0 || was == s.mixed_start.load(std::memory_order_acquire)) continue;   /* the budget already ran */
            changed = true;
            what += std::string(what.empty() ? "" : ", ") + kNames[i] + "=" +
                    std::to_string(s.mixed_start.load(std::memory_order_acquire)) + " (start)";
            continue;
        }
        if (reported(s, i) == v) {
            if (i == kAqlAcq || i == kAqlHdp || i == kRouteCopyOv || i == kSchedTailGrid || i == kSchedTailInner || i == kSchedSrf || i == kSchedLaneRoom || i == kPpColdBg || i == kSchedPubInc || i == kPpLongBg || i == kPpWaitSteal || i == kPpBgRestore || i == kPpSnapHead || i == kPcKeep || i == kSchedBiSrpt || i == kTapeCap || i == kPcUnrest || i == kPcEntry || i == kPpDha || i == kPpKvf || i == kPpLbp || i == kStageNoyield || i == kArenaHold || i == kPpPrbX || i == kPpXoSkip || i == kXpfKlist || i == kPpSendAsh || i == kAqlWaitk || i == kAqlIka || i == kAqlCik || i == kHostSpin || i == kHostSlack || i == kSampleNarrow || i == kSchedBiChunk || i == kSchedInterleave || i == kSchedMixedTok || i == kSchedShortBypass ||
                i == kSchedBypassTotal || i == kSchedNoa || i == kStageShort || i == kStagePick || i == kPlaceHb ||
                i == kStageFullMin || i == kStageFullPick || i == kSchedRowCap || i == kSchedCbHoldMs || i == kSchedCbHoldK ||
                i == kStageLone || i == kDraftShortBlk)
                s.val[i].store(v, std::memory_order_release);   /* pinned, the same */
            continue;
        }
        int handled = 1;
        if (plugin_switch(i)) {
            /* Every loaded object exporting the hook is asked; none taking it, or one refusing, leaves the
             * value as it was. What is reported afterwards is what the plugins say they apply. */
            find_hooks(s);
            handled = 0;
            bool refused = false;
            for (const Hooks& k : s.hooks) {
                const int r = k.sw(kNames[i], v);
                if (r > 0) ++handled;
                if (r < 0) refused = true;
            }
            if (refused || handled == 0) {
                RAD_WARN("fn4: %s -> %d at step %d refused (%d plugin(s) took it); unchanged", kNames[i], v, step,
                         handled);
                continue;
            }
            if (const int got = plugin_value(s, i); got >= 0) v = got;
        }
        if (sched_switch(i) && sched) sched[i] = v;
        if (i == kHostSpin) spin_before = spin_take(reported(s, i));   /* tp8 loop D61: the waits under the old value */
        if (i == kHostSlack) slack_before = slack_take(reported(s, i));   /* tp8 loop D63: the sleeps under the old value */
        s.val[i].store(v, std::memory_order_release);
        changed = true;
        what += std::string(what.empty() ? "" : ", ") + kNames[i] + "=" + std::to_string(v);
        if (handled > 1) what += " (" + std::to_string(handled) + " plugins)";
    }
    if (s.bump) {
        s.bump = false;
        changed = true;
        what += std::string(what.empty() ? "" : ", ") + "epoch_bump";
    }
    if (changed) {
        s.epoch.fetch_add(1, std::memory_order_acq_rel);
        s.applied_step.store(step, std::memory_order_release);
        RAD_INFO("fn4: switches %s applied at step %d (epoch %llu)", what.c_str(), step,
                 (unsigned long long)s.epoch.load(std::memory_order_relaxed));
        if (!spin_before.empty()) RAD_INFO("fn4: before that change, %s (tp8 loop D61)", spin_before.c_str());
        if (!slack_before.empty()) RAD_INFO("fn4: before that change, %s (tp8 loop D63)", slack_before.c_str());
    }
    return changed;
}

std::string state_json() {
    State& s = st();
    std::lock_guard<std::mutex> lk(s.mu);
    std::string o = "{\"switches\": {";
    for (int i = 0; i < kSwitches; ++i)
        o += std::string(i ? ", " : "") + "\"" + kNames[i] + "\": " + std::to_string(reported(s, i));
    o += "}, \"pending\": {";
    bool first = true;
    for (int i = 0; i < kSwitches; ++i) {
        if (!s.pend[i]) continue;
        o += std::string(first ? "" : ", ") + "\"" + kNames[i] + "\": " + std::to_string(s.want[i]);
        first = false;
    }
    if (s.bump) o += std::string(first ? "" : ", ") + "\"epoch_bump\": 1";
    /* tp8 S4: a pipeline leader also reports what its follower applies (a lever whose layers the
     * follower holds shows its value there); absent on one machine. */
    if (s.peer_n > 0) {
        /* only the switches the follower takes from the leader (follower_switch): its scheduler and
         * drafter switches are idle there and say nothing about the pipeline */
        o += "}, \"peer\": {\"role\": \"follower\", \"switches\": {";
        bool pf = true;
        for (int i = 0; i < s.peer_n; ++i) {
            if (!follower_switch(i)) continue;
            o += std::string(pf ? "" : ", ") + "\"" + kNames[i] + "\": " + std::to_string(s.peer_v[i]);
            pf = false;
        }
        o += "}";
    }
    o += "}, \"epoch\": " + std::to_string(s.epoch.load(std::memory_order_acquire)) +
         ", \"applied_step\": " + std::to_string(s.applied_step.load(std::memory_order_acquire)) +
         ", \"plugins\": " + std::to_string((int)s.hooks.size()) +
         ", \"draft_capable\": " + std::to_string(s.draft_capable.load(std::memory_order_acquire));
    static const char* const kCnt[8] = { "zero_cycles", "probe_cycles", "zero_moves", "hybrid_lookup", "hybrid_head",
                                         "hybrid_unahead", "occ_cycles", "occ_moves" };
    o += ", \"draft\": {";
    for (int k = 0; k < 8; ++k)
        o += std::string(k ? ", " : "") + "\"" + kCnt[k] + "\": " +
             std::to_string((long long)s.cnt[k].load(std::memory_order_relaxed));
    o += "}";
    static const char* const kAcc[4] = { "head_drafted", "head_accepted", "lookup_drafted", "lookup_accepted" };
    o += ", \"accept\": {";
    for (int k = 0; k < 4; ++k)
        o += std::string(k ? ", " : "") + "\"" + kAcc[k] + "\": " +
             std::to_string((long long)s.acc[k].load(std::memory_order_relaxed));
    o += "}";
    /* Lever SA / HB (ds41-sahb), once an engine registered (capable or not): per rank, cumulative unless noted. */
    if (const int sc = s.stage_capable.load(std::memory_order_acquire); sc >= 0) {
        static const char* const kSa[kSahbN] = {
            "short_steps", "short_layers", "short_units", "short_bytes", "pick_kept", "pick_dropped", "big_steps",
            "expect_units", "expect_bytes", "expect_sum_units", "expect_n", "hb_reserve", "hb_reserved", "hb_resident",
            "hb_promotions", "sa_recall_bytes" };
        o += ", \"sahb\": {\"stage_capable\": " + std::to_string(sc) +
             ", \"hb_capable\": " + std::to_string(s.hb_capable.load(std::memory_order_acquire)) + ", \"ranks\": [";
        const int nr = s.sahb_ranks.load(std::memory_order_relaxed);
        for (int r = 0; r < nr && r < kSahbRanks; ++r) {
            o += std::string(r ? ", " : "") + "{\"rank\": " + std::to_string(r);
            for (int k = 0; k < kSahbN; ++k)
                o += std::string(", \"") + kSa[k] + "\": " +
                     std::to_string((long long)s.sahb[r][k].load(std::memory_order_relaxed));
            o += "}";
        }
        o += "]}";
    }
    /* Lever SP (ds41-int9), once an engine registered (capable or not): per rank, cumulative. */
    if (const int pc = s.sp_capable.load(std::memory_order_acquire); pc >= 0) {
        static const char* const kSp[kSpN] = { "full_steps", "full_rows", "full_layers", "full_units", "full_bytes",
                                               "full_pick_kept", "full_pick_dropped", "stream_steps", "stream_rows" };
        o += ", \"sp\": {\"capable\": " + std::to_string(pc) + ", \"ranks\": [";
        const int nr = s.sp_ranks.load(std::memory_order_relaxed);
        for (int r = 0; r < nr && r < kSahbRanks; ++r) {
            o += std::string(r ? ", " : "") + "{\"rank\": " + std::to_string(r);
            for (int k = 0; k < kSpN; ++k)
                o += std::string(", \"") + kSp[k] + "\": " +
                     std::to_string((long long)s.sp[r][k].load(std::memory_order_relaxed));
            o += "}";
        }
        o += "]}";
    }
    /* Levers M1 / IX-LDSR2 / IX-NI (ds41-int9b): always present, 0s where no plugin serves them (i9b_stats). */
    {
        int64_t v[kI9bStats];
        i9b_collect(s, v);
        o += ", \"i9b\": {\"mhc\": {\"declared\": " + std::to_string((long long)v[0]) +
             ", \"pairs\": " + std::to_string((long long)v[1]) + ", \"rows\": " + std::to_string((long long)v[2]) +
             ", \"small\": " + std::to_string((long long)v[3]) + "}, \"ix\": {\"lds_launches\": " +
             std::to_string((long long)v[6]) + ", \"lds_rows\": " + std::to_string((long long)v[7]) +
             ", \"ni_launches\": " + std::to_string((long long)v[8]) + ", \"ni_cand_launches\": " +
             std::to_string((long long)v[9]) + ", \"bfr_launches\": " + std::to_string((long long)v[10]) +
             "}, \"ni\": {\"runs\": " + std::to_string((long long)v[4]) +
             ", \"dead_bytes\": " + std::to_string((long long)v[5]) + "}}";
    }
    /* Lever ARC (ds41-int10): always present, 0s where no plugin serves it (arc_stats). */
    {
        int64_t v[kArcStats];
        arc_collect(s, v);
        o += ", \"arc\": {\"coded_launches\": " + std::to_string((long long)v[0]) +
             ", \"coded_rows\": " + std::to_string((long long)v[1]) + ", \"plain_launches\": " +
             std::to_string((long long)v[2]) + ", \"plain_rows\": " + std::to_string((long long)v[3]) +
             ", \"below\": " + std::to_string((long long)v[4]) + ", \"declined\": " + std::to_string((long long)v[5]) +
             ", \"coded_all_ranks\": " + std::to_string((long long)v[6]) + "}";
    }
    /* Levers 1U-MX / 1U-GQ / 1U-E2 (ds41-int11): always present, 0s where no plugin serves them (i11_stats). */
    {
        int64_t v[kI11Stats];
        i11_collect(s, v);
        o += ", \"i11\": {\"gq\": {\"declared\": " + std::to_string((long long)v[0]) +
             ", \"qkv_pairs\": " + std::to_string((long long)v[1]) + ", \"out_pairs\": " + std::to_string((long long)v[2]) +
             "}, \"e2\": {\"declared\": " + std::to_string((long long)v[3]) + ", \"splits\": " +
             std::to_string((long long)v[4]) + ", \"rows\": " + std::to_string((long long)v[5]) +
             "}, \"mx\": {\"wide_launches\": " + std::to_string((long long)v[6]) + ", \"wide_rows\": " +
             std::to_string((long long)v[7]) + "}}";
    }
    /* Levers FUSE-R / FUSE-M (ds41-fuse): always present, 0s where no plugin serves them (fuse_stats). */
    {
        int64_t v[kFuseStats];
        fuse_collect(s, v);
        o += ", \"fuse\": {\"rf_declared\": " + std::to_string((long long)v[0]) + ", \"rf_layers\": " +
             std::to_string((long long)v[1]) + ", \"rf_form1_passes\": " + std::to_string((long long)v[2]) +
             ", \"rf_form2_passes\": " + std::to_string((long long)v[3]) + ", \"mixfin_launches\": " +
             std::to_string((long long)v[4]) + ", \"mixfin_rows\": " + std::to_string((long long)v[5]) +
             ", \"rgs_launches\": " + std::to_string((long long)v[6]) + ", \"rgs_rows\": " +
             std::to_string((long long)v[7]) + "}";
    }
    /* Lever WMK (ds41-wmk2): always present, 0s where no plugin serves it (wmk_stats). */
    {
        int64_t v[kWmkStats];
        wmk_collect(s, v);
        o += ", \"wmk\": {\"in_force\": " + std::to_string((long long)v[0]) + ", \"launches\": " +
             std::to_string((long long)v[1]) + ", \"rows\": " + std::to_string((long long)v[2]) + ", \"declines\": " +
             std::to_string((long long)v[3]) + "}";
    }
    /* Lever RCO (ds41-launch): always present; counted at recording, so 0 until a pass is recorded under it. */
    o += ", \"rco\": {\"in_force\": " + std::to_string(reported(s, kRouteCopyOv)) +
         ", \"recordings\": " + std::to_string((long long)s.rco[0].load(std::memory_order_relaxed)) +
         ", \"copies\": " + std::to_string((long long)s.rco[1].load(std::memory_order_relaxed)) +
         ", \"freed\": " + std::to_string((long long)s.rco[2].load(std::memory_order_relaxed)) + "}";
    /* Lever G (ds41-tailgrid): always present; the scheduler's counts since start (0 until it reports a step). */
    {
        static const char* const kTg[kTailGridCounts] = { "latched", "tails", "tail_rows", "resumes", "resume_rows_saved",
                                                           "rejoins", "inert", "declined" };
        o += ", \"tailgrid\": {\"in_force\": " + std::to_string(reported(s, kSchedTailGrid));
        for (int k = 0; k < kTailGridCounts; ++k)
            o += std::string(", \"") + kTg[k] + "\": " + std::to_string((long long)s.tg[k].load(std::memory_order_relaxed));
        o += "}";
    }
    /* tp8 loop P128 (lever CONE1): always present; the reach in force (sched_tail_inner when >= 128, else 0) and the pieces
     * every lane's scheduler counted since start */
    {
        const int ti = reported(s, kSchedTailInner);
        o += ", \"cone1\": {\"reach\": " + std::to_string(cone1_reach(ti)) + ", \"cut\": " + std::to_string(cone1_cut(ti) ? 1 : 0) +
             ", \"wide\": " + std::to_string(cone1_wide(ti) ? 1 : 0) +
             ", \"merged\": " + std::to_string((long long)s.cone1[0].load(std::memory_order_relaxed)) +
             ", \"no_room\": " + std::to_string((long long)s.cone1[1].load(std::memory_order_relaxed)) +
             ", \"target_in_way\": " + std::to_string((long long)s.cone1[2].load(std::memory_order_relaxed)) +
             ", \"cut_back\": " + std::to_string((long long)s.cone1[3].load(std::memory_order_relaxed)) + "}";
    }
    /* Lever DL, once a scheduler registered its lend (set up or not). */
    if (const int cap = s.lend_capable.load(std::memory_order_acquire); cap >= 0) {
        static const char* const kLend[18] = { "lent_cycles", "lent_plain_steps", "lent_plain_ms", "lent_probe_steps",
                                               "lent_probe_ms", "transit_steps", "transit_ms", "backoff_k",
                                               "probe_interval", "state", "lends", "reclaims", "lent_units",
                                               "draft_resident", "draft_units", "slab_mib", "borrow_cycles",
                                               "hyst_holds" };
        o += ", \"lend\": {\"capable\": " + std::to_string(cap);
        for (int k = 0; k < 18; ++k)
            o += std::string(", \"") + kLend[k] + "\": " +
                 std::to_string((long long)s.lend[k].load(std::memory_order_relaxed));
        /* Lever Z0-W's, once an engine registered it set up. */
        if (s.draft_w_capable.load(std::memory_order_acquire) == 1) {
            static const char* const kW[5] = { "w_lent", "w_lends", "w_reclaims", "w_lent_units", "w_mib" };
            for (int k = 0; k < 5; ++k)
                o += std::string(", \"") + kW[k] + "\": " + std::to_string((long long)s.lendw[k].load(std::memory_order_relaxed));
        }
        o += "}";
    }
    /* Lever SD, once the engine registered it (capable or not). */
    if (const int cap = s.sample_capable.load(std::memory_order_acquire); cap >= 0) {
        static const char* const kSm[6] = { "rows_sampled", "rows_greedy", "rounds_bound", "rounds_malformed",
                                            "bind_fallback", "lookup_cleared" };
        o += ", \"sample\": {\"capable\": " + std::to_string(cap);
        for (int k = 0; k < 6; ++k)
            o += std::string(", \"") + kSm[k] + "\": " + std::to_string((long long)s.smp[k].load(std::memory_order_relaxed));
        o += "}";
    }
    /* Lever DST's bypass counts, once a scheduler registered (sched_register). */
    if (s.max_tok.load(std::memory_order_acquire) > 0)
        o += ", \"dst\": {\"bypassed\": " + std::to_string((long long)s.dst[0].load(std::memory_order_relaxed)) +
             ", \"bypass_refused\": " + std::to_string((long long)s.dst[1].load(std::memory_order_relaxed)) + "}";
    /* Lever NOA's counts, once a scheduler registered (sched_register). */
    if (s.max_tok.load(std::memory_order_acquire) > 0) {
        static const char* const kNoa[kNoaCounts] = { "admitted", "pieces", "rows", "displaced", "waited", "steps",
                                                      "pf_steps_1", "pf_steps_2", "pf_steps_3", "pf_steps_4plus" };
        o += ", \"noa\": {";
        for (int k = 0; k < kNoaCounts; ++k)
            o += std::string(k ? ", " : "") + "\"" + kNoa[k] + "\": " +
                 std::to_string((long long)s.noa[k].load(std::memory_order_relaxed));
        o += "}";
    }
    /* Lever CAP48's counts, once a scheduler registered (sched_register). */
    if (s.max_tok.load(std::memory_order_acquire) > 0) {
        static const char* const kCap[kCapCounts] = { "steps_capped", "drafts_trimmed", "ahead_capped", "steps_over",
                                                      "steps_gt48", "max_rows", "decode_steps" };
        o += ", \"cap\": {\"in_force\": " + std::to_string(reported(s, kSchedRowCap));
        for (int k = 0; k < kCapCounts; ++k)
            o += std::string(", \"") + kCap[k] + "\": " + std::to_string((long long)s.cap[k].load(std::memory_order_relaxed));
        o += "}";
    }
    /* Lever CBH's counts, once a scheduler registered (sched_register). */
    if (s.max_tok.load(std::memory_order_acquire) > 0) {
        static const char* const kCbh[kCbhCounts] = { "holds", "by_k", "by_timeout", "by_idle", "by_other", "hold_ms",
                                                      "held_steps", "cob_steps", "cob_newcomers", "single_steps" };
        o += ", \"cbh\": {\"in_force_ms\": " + std::to_string(reported(s, kSchedCbHoldMs)) +
             ", \"k\": " + std::to_string(reported(s, kSchedCbHoldK));
        for (int k = 0; k < kCbhCounts; ++k)
            o += std::string(", \"") + kCbh[k] + "\": " + std::to_string((long long)s.cbh[k].load(std::memory_order_relaxed));
        o += "}";
    }
    /* The depth-0 context skip, once the engine registered it (set up or not). */
    if (const int cap = s.ctxskip_capable.load(std::memory_order_acquire); cap >= 0) {
        static const char* const kCs[8] = { "skipped_steps", "refill_passes", "refill_rows", "dropped_rows",
                                            "ring_full_refills", "pending_rows", "ring_slots", "ring_mib" };
        o += ", \"ctxskip\": {\"capable\": " + std::to_string(cap);
        for (int k = 0; k < 8; ++k)
            o += std::string(", \"") + kCs[k] + "\": " +
                 std::to_string((long long)s.ctxs[k].load(std::memory_order_relaxed));
        o += "}";
    }
    /* SPB (draft_dcap): the cap in force, the cycles it bounded the depth choice, the moves down it forced; once a
     * scheduler registered. */
    if (s.max_tok.load(std::memory_order_acquire) > 0)
        o += ", \"dcap\": {\"in_force\": " + std::to_string(reported(s, kDraftDcap)) +
             ", \"from_rows\": " + std::to_string(reported(s, kDraftDcapN)) +
             ", \"cycles\": " + std::to_string((long long)s.dcap[0].load(std::memory_order_relaxed)) +
             ", \"moves\": " + std::to_string((long long)s.dcap[1].load(std::memory_order_relaxed)) + "}";
    /* tp8 loop D23 (draft_short_blk): the declared short block lengths, the value in force, the query passes it moved */
    if (const int64_t m = s.short_mask.load(std::memory_order_acquire); m >= 0)
        o += ", \"short_blk\": {\"declared_mask\": " + std::to_string((long long)m) +
             ", \"in_force\": " + std::to_string(reported(s, kDraftShortBlk)) +
             ", \"passes\": " + std::to_string((long long)s.shb[0].load(std::memory_order_relaxed)) +
             ", \"rows\": " + std::to_string((long long)s.shb[1].load(std::memory_order_relaxed)) + "}";
    /* DRAFTER round 129, probe FRSP: cumulative over the lanes; lost / out / alt one entry a threshold */
    if (const int nm = s.frsp_nm.load(std::memory_order_acquire); nm > 0) {
        const auto num = [&](int k) { return std::to_string((long long)s.frsp[k].load(std::memory_order_relaxed)); };
        o += ", \"frs_probe\": {\"m\": [";
        for (int k = 0; k < nm; ++k)
            o += std::string(k ? ", " : "") + std::to_string((int)s.frsp_m[k].load(std::memory_order_relaxed));
        o += "], \"rows\": " + num(0) + ", \"drafted\": " + num(1) + ", \"accepted\": " + num(2) + ", \"tokens\": " + num(3);
        static const char* const kF[3] = { "lost", "out", "alt" };
        for (int f = 0; f < 3; ++f) {
            o += std::string(", \"") + kF[f] + "\": [";
            for (int k = 0; k < nm; ++k) o += std::string(k ? ", " : "") + num(4 + 3 * k + f);
            o += "]";
        }
        o += "}";
    }
    o += "}";
    return o;
}

}  // namespace fn4
}  // namespace rad

/* rad_runtime.h: a plugin reads a switch's applied value at issue. */
extern "C" int rad_fn4_get(const char* name, int* value) {
    if (!name) return 0;
    const int i = rad::fn4::switch_index(name);
    if (i < 0) return 0;
    if (value) *value = rad::fn4::value(i);
    return 1;
}
