/* engine_draft.cpp -- the two drafter drivers (spec §10).
 *
 * A draft head runs as extra passes after the trunk step. SERIAL runs `depth` dependent passes;
 * BLOCK runs a context pass, then one pass that fills the whole block. The architecture plugin
 * declares which (rad_declare_drafter); nothing here depends on the model.
 */
#include "engine_priv.h"

#include "sample/mtp_couple_evidence.h"
#include "sched/mtp_couple_bind.h"
#include "sched/mtp_couple_plan.h"
#include "sched/scheduler.h"
#include "sched/draft_conf.h"
#include "runtime/fn4_switch.h"
#include "device/device.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace rad {

/* ------------------------------------------------------------------ the card's step state */
/* Every rank's zeroed StepSlots and sorted end-of-generation ids, and the pinned host copy of rank
 * 0's slots the step reads back. Allocated once at start, so the step path never allocates. */
int Engine::step_state_init() {
    std::vector<int32_t> eog;
    if (vocab_) eog = vocab_->eog();
    std::sort(eog.begin(), eog.end());
    eog.erase(std::unique(eog.begin(), eog.end()), eog.end());
    /* Scheduler::ends_every_request reads the same ids. */
    lsched().set_eog(eog);
    const int64_t n_slot = cfg_.max_seqs > 0 ? cfg_.max_seqs : 1;
    const int64_t slot_bytes = n_slot * (int64_t)sizeof(StepSlot);
    for (auto& rk : ranks_) {
        RAD_TRY(rad_dev_set(rk->device));
        rk->step_slots = static_cast<StepSlot*>(rad_dev_alloc(slot_bytes, RAD_MEM_DEVICE));
        rk->n_eog = (int32_t)eog.size();
        rk->eog = static_cast<int32_t*>(
            rad_dev_alloc(std::max<int64_t>(1, (int64_t)eog.size()) * 4, RAD_MEM_DEVICE));
        if (!rk->step_slots || !rk->eog) {
            RAD_ERR("step state: no device memory for %lld slot(s) on card %d",
                    (long long)n_slot, rk->device);
            return RAD_E_NOMEM;
        }
        RAD_TRY(rad_memset_async(rk->step_slots, 0, slot_bytes, rk->ctx.stream()));
        if (!eog.empty())
            RAD_TRY(rad_memcpy_async(rk->eog, eog.data(), (int64_t)eog.size() * 4,
                                     rk->ctx.stream()));
        RAD_TRY(rad_stream_sync(rk->ctx.stream()));
    }
    if (!ranks_.empty()) RAD_TRY(rad_dev_set(ranks_[0]->device));
    slots_host_ = static_cast<StepSlot*>(rad_dev_alloc(slot_bytes, RAD_MEM_HOST_PINNED));
    if (!slots_host_) return RAD_E_NOMEM;

    /* --draft-coupling: the head's two planes, found by name in the declared program, and the
     * pinned staging beside them. A program without them is refused rather than served
     * uncoupled. */
    mtp_couple_ = cfg_.draft_coupling;
    /* tp8 S4: a two-node pipeline's follower drafts nothing -- the drafter, its walk and the
     * coupled verify are the leader's, which serves with the same --draft-coupling (the rendezvous
     * compares it). Without this the follower, which declares no head, refused its start here (the
     * S3 hardware run's arm B hit the same line, 17.11.). */
    if (mtp_couple_ && pp_follower()) {
        RAD_INFO("--draft-coupling on: a pipeline follower declares no drafter; the coupling is the leader's");
        mtp_couple_ = false;
    }
    if (mtp_couple_) {
        /* Coupling is defined on a linear chain of drafts: a serial head's rounds, or a block
         * drafter whose walk samples each position in turn (DFlash2, dflash_couple_propose), its
         * position l standing for round l + 1. Either way one draw a drafting row and one state a
         * (round, row). */
        if ((drafter_.kind != RAD_DRAFT_SERIAL && drafter_.kind != RAD_DRAFT_BLOCK) ||
            drafter_.depth <= 0) {
            RAD_ERR("--draft-coupling on requires a linear draft chain (a serial head or a block "
                    "drafter with a coupled walk, depth > 0); this model declares drafter '%s' "
                    "kind %d depth %d, which has no per-round draw to couple",
                    drafter_.name ? drafter_.name : "(none)", drafter_.kind, drafter_.depth);
            return RAD_E_UNSUPPORTED;
        }
        const Program& prog = ranks_[0]->program;
        /* By name in each rank's own program: handles index the program that declared them
         * (advance_all), and the draws are staged on every rank. */
        couple_draws_rank_.assign(ranks_.size(), 0);
        for (size_t r = 0; r < ranks_.size(); ++r) {
            const Program& pr = ranks_[r]->program;
            for (size_t i = 0; i < pr.buffers.size(); ++i) {
                const std::string& name = pr.buffers[i].name;
                auto ends = [&](const char* suffix) {
                    const size_t n = std::strlen(suffix);
                    return name.size() >= n && name.compare(name.size() - n, n, suffix) == 0;
                };
                if (ends("mtp_couple_draws")) couple_draws_rank_[r] = (rad_buf)i;
                if (r == 0 && ends("mtp_couple_state")) couple_state_buf_ = (rad_buf)i;
            }
        }
        couple_draws_buf_ = couple_draws_rank_[0];
        bool all_draws = true;
        for (rad_buf h : couple_draws_rank_) all_draws = all_draws && h;
        if (!all_draws || !couple_state_buf_) {
            RAD_ERR("--draft-coupling on, but the architecture declared no coupled MTP planes; "
                    "this model's drafter cannot couple");
            return RAD_E_STATE;
        }
        const RadBufDecl& sd = prog.buffers[couple_state_buf_].decl;
        if (sd.rank != 3 || sd.shape[2] != (int64_t)RAD_MTP_COUPLE_STATE_WORDS ||
            sd.shape[0] < (int64_t)drafter_.depth) {
            RAD_ERR("--draft-coupling: 'mtp_couple_state' is not the [rounds, rows, %d]-word "
                    "plane the coupling reads", (int)RAD_MTP_COUPLE_STATE_WORDS);
            return RAD_E_STATE;
        }
        couple_rows_ = sd.shape[1];
        /* One entry per card slot, indexed by StepEntry::card as slots_host_ is. */
        couple_by_card_.assign((size_t)n_slot, RadMtpCoupleDraw{});
        couple_draw_stage_ = static_cast<RadMtpCoupleDraw*>(
            rad_dev_alloc(n_slot * (int64_t)sizeof(RadMtpCoupleDraw), RAD_MEM_HOST_PINNED));
        couple_readback_ = static_cast<RadMtpCoupleState*>(rad_dev_alloc(
            (int64_t)drafter_.depth * couple_rows_ * (int64_t)sizeof(RadMtpCoupleState),
            RAD_MEM_HOST_PINNED));
        if (!couple_draw_stage_ || !couple_readback_) return RAD_E_NOMEM;
        /* Lever SD: the q_temp column, where the drafter declares one (every rank or none). */
        couple_qt_rank_.assign(ranks_.size(), 0);
        bool any_qt = false, all_qt = true;
        for (size_t r = 0; r < ranks_.size(); ++r) {
            const Program& pr = ranks_[r]->program;
            for (size_t i = 0; i < pr.buffers.size(); ++i) {
                const std::string& name = pr.buffers[i].name;
                static const char kQt[] = "mtp_couple_qtemp";
                const size_t nq = sizeof kQt - 1;
                if (name.size() >= nq && name.compare(name.size() - nq, nq, kQt) == 0) couple_qt_rank_[r] = (rad_buf)i;
            }
            any_qt = any_qt || couple_qt_rank_[r];
            all_qt = all_qt && couple_qt_rank_[r];
        }
        if (any_qt && !all_qt) {
            RAD_ERR("--draft-coupling: 'mtp_couple_qtemp' is declared on some ranks only");
            return RAD_E_STATE;
        }
        if (!any_qt) couple_qt_rank_.clear();
        couple_qt_stage_ = static_cast<float*>(rad_dev_alloc(n_slot * (int64_t)sizeof(float), RAD_MEM_HOST_PINNED));
        if (!couple_qt_stage_) return RAD_E_NOMEM;
        if (drafter_.kind == RAD_DRAFT_BLOCK)
            RAD_INFO("DFlash coupled LIVE: %d position(s), x~Q along the candidate walk, maximal "
                     "coupling at the verify; fixed-seed tokens are NOT preserved", drafter_.depth);
        else
            RAD_INFO("MTP coupled LIVE: %d linear round(s), x~Q from the final reranked top8, "
                     "maximal coupling at the verify; fixed-seed tokens are NOT preserved",
                     drafter_.depth);
    }

    /* Lever SD: fn4 draft_sample, whose 1 .. 200 need the coupling above; RADIANCE_DRAFT_SAMPLE at start (unset: 0,
     * today's rule -- nothing is staged, read back or bound, and no verify carries a coupled row). */
    {
        const char* e = std::getenv("RADIANCE_DRAFT_SAMPLE");
        const int v0 = e && *e ? std::atoi(e) : 0;
        fn4::sample_register(mtp_couple_, v0);
        if (mtp_couple_)
            RAD_INFO("lever SD: fn4 draft_sample %d at start (0 greedy drafts + the agreement rule, 1 sampled drafts + "
                     "the maximal coupling at the request's temperature, 2..200 at temperature x v/100; POST /admin/fn4)%s",
                     fn4::get(fn4::kDraftSample), couple_qt_rank_.empty() ? "; this drafter declares no q_temp column"
                                                                          : "");
        else if (v0 != 0)
            RAD_WARN("RADIANCE_DRAFT_SAMPLE=%s ignored: --draft-coupling is off (draft_sample stays 0)", e);
    }

    /* ds41-acc: the confidence plane and the alternative branches, pinned beside the slots. Both
     * switches start off unless RADIANCE_FN4_DSPARK_CONF / RADIANCE_FN4_DSPARK_ALT say otherwise. */
    if (conf_buf_ || alt_buf_ || conf_dbg_) {
        if (conf_buf_ || conf_dbg_)
            conf_host_ = static_cast<float*>(rad_dev_alloc(n_slot * conf_pitch_ * 4, RAD_MEM_HOST_PINNED));
        if (alt_buf_)
            alt_host_ = static_cast<int32_t*>(rad_dev_alloc(n_slot * n_alt_ * alt_pitch_ * 4, RAD_MEM_HOST_PINNED));
        if (((conf_buf_ || conf_dbg_) && !conf_host_) || (alt_buf_ && !alt_host_)) return RAD_E_NOMEM;
        RAD_TRY(rad_event_create_as(&conf_ev_, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT));
        auto env = [](const char* k) { const char* v = std::getenv(k); return v && *v ? std::atoi(v) : 0; };
        const int c0 = env("RADIANCE_FN4_DSPARK_CONF"), a0 = env("RADIANCE_FN4_DSPARK_ALT");
        fn4::dspark_register(conf_buf_ != 0 || conf_dbg_, alt_buf_ != 0, c0, a0);
        RAD_INFO("drafter '%s': %s%s%s; switches dspark_conf %d, dspark_alt %d (POST /admin/fn4)", drafter_.name,
                 conf_buf_ || conf_dbg_ ? "a confidence plane (the dspark_conf gate verifies the longest confident prefix)" : "",
                 (conf_buf_ || conf_dbg_) && alt_buf_ ? ", " : "",
                 alt_buf_ ? fmt("%lld alternative branch(es) of %lld (the dspark_alt shadow tree, measured only)",
                                (long long)n_alt_, (long long)alt_pitch_).c_str() : "",
                 fn4::get(fn4::kDsparkConf), fn4::get(fn4::kDsparkAlt));
    } else {
        fn4::dspark_register(false, false, 0, 0);
    }

    RAD_TRY(rad_event_create_as(&step_end_, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT));
    RAD_TRY(rad_event_create_as(&tok_end_, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT));
    return RAD_OK;
}

void Engine::step_state_fini() {
    for (auto& rk : ranks_) {
        (void)rad_dev_set(rk->device);
        if (rk->step_slots) rad_dev_free(rk->step_slots, RAD_MEM_DEVICE);
        if (rk->eog) rad_dev_free(rk->eog, RAD_MEM_DEVICE);
        rk->step_slots = nullptr;
        rk->eog = nullptr;
    }
    if (slots_host_) rad_dev_free(slots_host_, RAD_MEM_HOST_PINNED);
    slots_host_ = nullptr;
    if (couple_draw_stage_) rad_dev_free(couple_draw_stage_, RAD_MEM_HOST_PINNED);
    if (couple_readback_) rad_dev_free(couple_readback_, RAD_MEM_HOST_PINNED);
    couple_draw_stage_ = nullptr;
    couple_readback_ = nullptr;
    if (step_end_) rad_event_destroy(step_end_);
    step_end_ = nullptr;
    if (tok_end_) rad_event_destroy(tok_end_);
    tok_end_ = nullptr;
    if (conf_host_) rad_dev_free(conf_host_, RAD_MEM_HOST_PINNED);
    if (alt_host_) rad_dev_free(alt_host_, RAD_MEM_HOST_PINNED);
    conf_host_ = nullptr;
    alt_host_ = nullptr;
    if (conf_ev_) rad_event_destroy(conf_ev_);
    conf_ev_ = nullptr;
    ctxskip_fini();
}

/* ------------------------------------------------------------------ the depth-0 context skip
 *
 * Under depth 0 (sched/draft.h) a block drafter's head runs only at probes, yet its context pass ran
 * on every step: it stores each trunk row's key in the drafter's window cache, which a hole would
 * leave unusable for the next window. With fn4 draft_ctxskip (RADIANCE_DRAFT_CTXSKIP=0 | 1 at start
 * sets it up) a plain decode step -- every row one decode token -- whose head does not run keeps the
 * trunk's tapped rows instead: one copy of the step's rows a rank into a ring of kCtxSlots step
 * slots on the card (Scheduler::ctx_keep records which slot and row each sequence's position is in).
 * The keys are then computed by refill passes: context passes (draft_pass -1, the same ops) over
 * the kept rows of each sequence's last `window` positions, staged back into the tapped rows buffer
 * from the ring, one entry a sequence at its first kept position, as a prompt's context pass runs
 * (Scheduler::ctx_refill). A refill runs before the head next runs, on any step that cannot skip
 * (rows of more than one token, a prefill, a verify), when the ring is full, before a checkpoint
 * carrying the drafter's window (drafter_snap_), and once the switch is back at 0. Kept rows of a
 * sequence that ends or is preempted are dropped with its drafter state.
 *
 * Where the head runs, the step's own rows still get today's context pass, last: they are stashed
 * (slot kCtxSlots), the refill stages over them, they come back, and the context pass runs over them
 * in the trunk's row order, which a drafter reading its context pass's rows at the anchors
 * (RadBatch::anchor_rows, LiLiCorr) needs. On a step that cannot skip, the context pass runs first
 * and the refill after it.
 *
 * Exact for the target: the drafter only proposes, and every emitted token is the target's (the
 * verify, core/sample/accept.h). The drafter's keys are the same function of the same rows; their
 * bytes equal a per-step pass's where the context pass's kernels give each row the same bytes at
 * any row count (a GEMM's decode band, r4d_ds41_ggml.hip; above it a tiled form may round
 * differently, which moves proposals only). The context pass and the refill read no routed expert,
 * so the drafter's lend (lever DL), which lends only its expert slab, leaves them as they are.
 *
 * The tapped rows buffer is the plugin's "dspark_src" (deepseek41's DSpark) or "dflash_src" (the DFlash
 * drafters): [max_tok, taps x n_embd], row i the trunk step's row i, written by taps inside the trunk
 * step and read only by the context pass. A program without one, or a drafter without a window, sets
 * nothing up. */
namespace {
constexpr int kCtxSlots = 32;   /* step slots between refills; slot kCtxSlots is the stash */
/* Lever Z0-A: RADIANCE_DRAFT_CTXSKIP_SLOTS (2 .. 1024; unset kCtxSlots) sizes the ring (at most the drafter's window);
 * the rows kept before a refill stay kCtxSlots unless fn4 arena_d0 is 1 (Engine::ctx_limit). */
int ctx_slots_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_DRAFT_CTXSKIP_SLOTS");
        if (!e || !*e) return kCtxSlots;
        const int n = std::atoi(e);
        if (n < 2 || n > 1024) {
            RAD_WARN("RADIANCE_DRAFT_CTXSKIP_SLOTS=%s is not 2 .. 1024; %d", e, kCtxSlots);
            return kCtxSlots;
        }
        return n;
    }();
    return v;
}
/* RADIANCE_DRAFT_CTXSKIP: -1 unset (or not 0 / 1, warned), else the start value. */
int ctxskip_env() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_DRAFT_CTXSKIP");
        if (!e || !*e) return -1;
        if (!std::strcmp(e, "0")) return 0;
        if (!std::strcmp(e, "1")) return 1;
        RAD_WARN("RADIANCE_DRAFT_CTXSKIP=%s is not 0 or 1; ignored (the context skip is not set up)", e);
        return -1;
    }();
    return v;
}
/* tp8 dev D4: RADIANCE_PP_CTXSKIP_LANES=1 -- the skip under lanes, the ring one region a lane (a leader with lanes only) */
bool ctxskip_lanes_env() {
    static const bool v = [] {
        const char* e = std::getenv("RADIANCE_PP_CTXSKIP_LANES");
        return e && !std::strcmp(e, "1");
    }();
    return v;
}
int ctxskip_lanes(const Config& c) {
    return ctxskip_lanes_env() && c.pp_nodes == 2 && c.pp_rank == 0 && c.pp_lanes_now() > 1 ? c.pp_lanes_now() : 1;
}
int64_t ctxskip_lane_rows(const Config& c) {
    const int64_t seqs = c.max_seqs > 0 ? c.max_seqs : 1;
    const int n = ctxskip_lanes(c);
    /* tp8 dev M8: with BG lanes (RADIANCE_PP_BG_LANE=k) the other lanes hold the cards, so a region is their share */
    const int nd = n > 1 && LaneSet::bg_env() > 0 && LaneSet::bg_env() < n ? n - LaneSet::bg_env() : n;
    return n > 1 ? (seqs + nd - 1) / nd : seqs;
}
int64_t ctxskip_ring_rows(const Config& c) { return ctxskip_lanes(c) * ctxskip_lane_rows(c); }
int64_t dtype_bytes(int32_t dt) {
    switch (dt) {
        case RAD_BF16: case RAD_F16: return 2;
        case RAD_F32: case RAD_I32: return 4;
        default: return 0;
    }
}
}  /* namespace */

int64_t Engine::ctxskip_bytes(const Program& p, rad_buf* src, int64_t* pitch, int* slots) const {
    if (src) *src = 0;
    if (ctxskip_env() < 0 || cfg_.n_spec <= 0 || p.drafter.kind != RAD_DRAFT_BLOCK || p.drafter.depth <= 0 ||
        p.drafter.window <= 0)
        return 0;
    const auto ends = [](const std::string& name, const char* suffix) {
        const size_t n = std::strlen(suffix);
        return name.size() >= n && name.compare(name.size() - n, n, suffix) == 0;
    };
    for (size_t i = 1; i < p.buffers.size(); ++i) {
        const BufferInfo& b = p.buffers[i];
        if (!ends(b.name, "dspark_src") && !ends(b.name, "dflash_src")) continue;
        const int64_t eb = dtype_bytes(b.decl.dtype);
        if (b.decl.rank != 2 || eb <= 0 || b.decl.shape[1] <= 0) return 0;
        const int64_t pb = b.decl.shape[1] * eb;
        const int sl = std::min<int>(ctx_slots_env(), (int)p.drafter.window);
        if (src) *src = (rad_buf)i;
        if (pitch) *pitch = pb;
        if (slots) *slots = sl;
        return (int64_t)(sl + 1) * ctxskip_ring_rows(cfg_) * pb;
    }
    return 0;
}

int Engine::ctxskip_setup() {
    ctxskip_fini();
    const int ev = ctxskip_env();
    if (ev < 0) return RAD_OK;
    ctxs_.declared = true;
    ctxs_.start = ev;
    ctxs_.src.assign(ranks_.size(), 0);
    ctxs_.ring.assign(ranks_.size(), nullptr);
    int taps = 0;
    bool same = true;
    if (block_drafting() && drafter_.window > 0)
        for (size_t r = 0; r < ranks_.size(); ++r) {
            rad_buf b = 0;
            int64_t pb = 0;
            int sl = 0;
            if (ctxskip_bytes(ranks_[r]->program, &b, &pb, &sl) <= 0 || !b) continue;
            if (taps && (pb != ctxs_.pitch || sl != ctxs_.slots)) same = false;
            ctxs_.src[r] = b;
            ctxs_.pitch = pb;
            ctxs_.slots = sl;
            ++taps;
        }
    if (!taps || !same) {
        RAD_INFO("RADIANCE_DRAFT_CTXSKIP=%d: %s; the context skip is not set up", ev,
                 !block_drafting() || drafter_.window <= 0
                     ? "no windowed block drafter drafting here (--num-speculative-tokens N with a DSpark-style head)"
                     : !taps ? "no rank taps rows for the drafter in a buffer the engine knows ('dspark_src', "
                                       "'dflash_src')"
                             : "the ranks' tapped rows differ in shape");
        ctxs_ = CtxSkip{};
        fn4::ctxskip_register(false);
        return RAD_OK;
    }
    const int64_t seqs = cfg_.max_seqs > 0 ? cfg_.max_seqs : 1;
    ctxs_.lanes = ctxskip_lanes(cfg_);
    ctxs_.lane_rows = ctxskip_lane_rows(cfg_);
    ctxs_.ring_rows = ctxskip_ring_rows(cfg_);
    ctxs_.used_l.assign((size_t)ctxs_.lanes, 0);
    ctxs_.ring_bytes = (int64_t)(ctxs_.slots + 1) * ctxs_.ring_rows * ctxs_.pitch;
    for (size_t r = 0; r < ranks_.size(); ++r) {
        if (!ctxs_.src[r]) continue;
        RAD_TRY(rad_dev_set(ranks_[r]->device));
        ctxs_.ring[r] = static_cast<char*>(rad_dev_alloc(ctxs_.ring_bytes, RAD_MEM_DEVICE));
        if (!ctxs_.ring[r]) {
            RAD_ERR("draft context skip: no device memory for the %s ring on card %d",
                    humanb(ctxs_.ring_bytes).c_str(), ranks_[r]->device);
            (void)rad_dev_set(ranks_[0]->device);
            return RAD_E_NOMEM;
        }
    }
    (void)rad_dev_set(ranks_[0]->device);
    ctxs_.ready = true;
    ctxs_.on = ev;
    fn4::ctxskip_register(true);
    fn4::note_sched(fn4::kDraftCtxSkip, ctxs_.on);
    RAD_INFO("draft context skip (RADIANCE_DRAFT_CTXSKIP=%d, fn4 draft_ctxskip): while the head does not run, a "
             "plain decode step keeps its tapped rows instead of the drafter's context pass, in a ring of %d steps "
             "(+1 stash) x %lld rows x %s = %s a rank on %d of %zu ranks; the drafter's window (%d positions) is "
             "refilled from them before the head runs", ev, ctxs_.slots, (long long)seqs,
             humanb(ctxs_.pitch).c_str(), humanb(ctxs_.ring_bytes).c_str(), taps, ranks_.size(),
             (int)drafter_.window);
    if (ctxs_.lanes > 1)
        RAD_INFO("draft context skip under %d lanes (RADIANCE_PP_CTXSKIP_LANES=1, tp8 dev D4): the ring is one region of %lld "
                 "rows a lane in every step slot, each lane keeping and refilling its own steps", ctxs_.lanes,
                 (long long)ctxs_.lane_rows);
    ctx_note();
    return RAD_OK;
}

/* tp8 dev D4: the current lane's slot count and region (lane 0's = the whole ring without the lanes' regions) */
int& Engine::ctx_used() {
    if (ctxs_.lanes <= 1) return ctxs_.used;
    const int l = lsched().lane();
    return ctxs_.used_l[(size_t)(l >= 0 && l < ctxs_.lanes ? l : 0)];
}
int64_t Engine::ctx_row0() const {
    if (ctxs_.lanes <= 1) return 0;
    const int l = lsched().lane();
    return (int64_t)(l >= 0 && l < ctxs_.lanes ? l : 0) * ctxs_.lane_rows;
}

void Engine::ctxskip_fini() {
    for (size_t r = 0; r < ctxs_.ring.size(); ++r)
        if (ctxs_.ring[r]) {
            if (r < ranks_.size()) (void)rad_dev_set(ranks_[r]->device);
            rad_dev_free(ctxs_.ring[r], RAD_MEM_DEVICE);
        }
    if (!ranks_.empty() && !ctxs_.ring.empty()) (void)rad_dev_set(ranks_[0]->device);
    ctxs_ = CtxSkip{};
}

void Engine::ctx_note() const {
    if (!ctxs_.ready) return;
    fn4::note_ctxskip(ctxs_.skipped, ctxs_.refills, ctxs_.refill_rows, ctxs_.dropped, ctxs_.ring_full,
                      lsched().ctx_pending(), ctxs_.slots, ctxs_.ring_bytes >> 20);
}

/* Lever Z0-A: the step slots kept before a refill -- today's kCtxSlots (or fewer: the ring), the whole ring under fn4
 * arena_d0 1, so a depth-0 step refills only at a probe, a prefill or the ring's end and keeps the small arena rung. */
int Engine::ctx_limit() const {
    return arena_d0_.load(std::memory_order_relaxed) == 1 ? ctxs_.slots : std::min(ctxs_.slots, kCtxSlots);
}

/* Lever Z0-A: whether block_context_pass will refill in the step about to be released (the ring at its limit, or a
 * checkpoint carrying the drafter's window); such a step needs the rung the refill passes are cut to. */
bool Engine::ctx_refill_due() {
    if (!ctxs_.ready || !ctxs_.on || lsched().ctx_pending() == 0) return false;
    if (ctx_used() >= ctx_limit()) return true;
    if (drafter_snap_)
        for (const StepEntry& e : lsched().plan().e)
            if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0) return true;
    return false;
}

/* The step's first `rows` tapped rows into ring slot `slot` (to_ring), or back. Every rank that taps,
 * on its stream: behind the trunk step that wrote them, ahead of the next pass that reads them. */
int Engine::ctx_copy_rows(int slot, int64_t rows, bool to_ring) {
    if (rows <= 0) return RAD_OK;
    /* tp8 dev D4: a lane's rows go to its region (ring_rows = max_seqs and row 0 without the lanes' regions) */
    const int64_t seqs = ctxs_.ring_rows, row0 = ctx_row0(), cap = ctxs_.lanes > 1 ? ctxs_.lane_rows : seqs;
    if (slot < 0 || slot > ctxs_.slots || rows > cap) return RAD_E_STATE;
    const int64_t bytes = rows * ctxs_.pitch;
    for (size_t r = 0; r < ranks_.size(); ++r) {
        if (!ctxs_.src[r]) continue;
        Rank& rk = *ranks_[r];
        char* sp = static_cast<char*>(rk.ctx.buf_ptr(ctxs_.src[r]));
        char* rp = ctxs_.ring[r] + ((int64_t)slot * seqs + row0) * ctxs_.pitch;
        if (!sp || !rp) return RAD_E_STATE;
        RAD_TRY(to_ring ? rad_memcpy_async(rp, sp, bytes, rk.ctx.stream())
                        : rad_memcpy_async(sp, rp, bytes, rk.ctx.stream()));
    }
    return RAD_OK;
}

/* Refill passes until no kept row is left, each at most the active arena level's rows. */
int Engine::ctx_refill_all(int step) {
    /* tp8 dev D4: a lane refills from its region */
    const int64_t seqs = ctxs_.ring_rows, row0 = ctx_row0(), rcap = ctxs_.lanes > 1 ? ctxs_.lane_rows : seqs;
    int64_t cap = cfg_.max_tok;
    if (!ranks_.empty()) {
        const int lvl = ranks_[0]->ctx.level();
        if (lvl >= 0 && (size_t)lvl < arena_rows_.size() && arena_rows_[(size_t)lvl] > 0)
            cap = std::min<int64_t>(cap, arena_rows_[(size_t)lvl]);
    }
    if (cap <= 0) return RAD_E_STATE;
    for (;;) {
        int64_t nr = 0, nd = 0;
        const RadBatch* rb = lsched().ctx_refill(step, cap, (int64_t)drafter_.window, &ctxs_.runs, &nr, &nd);
        ctxs_.dropped += nd;
        if (!rb) break;
        for (size_t r = 0; r < ranks_.size(); ++r) {
            if (!ctxs_.src[r]) continue;
            Rank& rk = *ranks_[r];
            char* sp = static_cast<char*>(rk.ctx.buf_ptr(ctxs_.src[r]));
            if (!sp) return RAD_E_STATE;
            for (const Scheduler::CtxRun& u : ctxs_.runs) {
                if (u.slot < 0 || u.slot + u.n > ctxs_.slots || u.row < 0 || u.row >= rcap || u.dst < 0 ||
                    u.dst + u.n > nr)
                    return RAD_E_STATE;
                const char* from = ctxs_.ring[r] + ((int64_t)u.slot * seqs + row0 + u.row) * ctxs_.pitch;
                RAD_TRY(rad_memcpy_2d_async(sp + (int64_t)u.dst * ctxs_.pitch, ctxs_.pitch, from,
                                            seqs * ctxs_.pitch, ctxs_.pitch, u.n, rk.ctx.stream()));
            }
        }
        RAD_TRY(block_pass(rb, "refill", step));
        ++ctxs_.refills;
        ctxs_.refill_rows += nr;
    }
    ctx_used() = 0;
    return RAD_OK;
}

/* issue_block_drafter's context pass: today's where the skip is not set up; under it a kept step, or
 * a refill around the context pass (the top of this section). */
int Engine::block_context_pass(int step) {
    const auto ctx_pass = [&]() -> int {
        if (const RadBatch* cb = lsched().block_context(step)) {
            if (tree_) RAD_TRY(advance_all(ADV_CTXTREE, 0, false));
            RAD_TRY(block_pass(cb, "context", step));
        }
        return RAD_OK;
    };
    if (!ctxs_.ready) return ctx_pass();
    const bool head = lsched().block_head_runs();
    bool snap = false;
    if (drafter_snap_)
        for (const StepEntry& e : lsched().plan().e)
            if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0) { snap = true; break; }
    int64_t rows = 0, live = 0;
    /* tp8 dev D4: a lane's step keeps at most its region's rows */
    const int64_t kcap = ctxs_.lanes > 1 ? ctxs_.lane_rows : (cfg_.max_seqs > 0 ? cfg_.max_seqs : 1);
    const bool keepable = lsched().ctx_keepable(&rows, &live) && rows <= kcap;
    int& used = ctx_used();
    if (ctxs_.on && !head && !snap && keepable) {
        if (live == 0) {   /* every row a finished sequence's placeholder: the pass would store nothing */
            ++ctxs_.skipped;
            ctx_note();
            return RAD_OK;
        }
        if (used < ctx_limit()) {
            RAD_TRY(ctx_copy_rows(used, rows, true));
            (void)lsched().ctx_keep(used);
            ++used;
            ++ctxs_.skipped;
            ctx_note();
            return RAD_OK;
        }
        ++ctxs_.ring_full;   /* refilled below; this step's rows get their context pass */
    }
    if (lsched().ctx_pending() == 0) {
        used = 0;
        return ctx_pass();
    }
    if (head && keepable) {
        RAD_TRY(ctx_copy_rows(ctxs_.slots, rows, true));    /* the stash */
        RAD_TRY(ctx_refill_all(step));
        RAD_TRY(ctx_copy_rows(ctxs_.slots, rows, false));
        RAD_TRY(ctx_pass());
    } else {
        RAD_TRY(ctx_pass());
        RAD_TRY(ctx_refill_all(step));
    }
    ctx_note();
    return RAD_OK;
}

/* ------------------------------------------------------------------ the serial driver
 *
 * RAD_DRAFT_SERIAL: one head pass per drafted token after the trunk step (MTP, EAGLE, Medusa).
 * Round 1 consumes the sampled token and the hidden state of the position it came from, which
 * depends on how many drafts were accepted; it runs in the history pass, whose rows include that
 * position (RadBatch::draft_out_ids).
 *
 * The card, not the host, resolves those positions (sched/advance.h): behind the trunk's sampler
 * every rank runs the acceptance into its StepSlots, and an advance before each draft pass fills
 * in its positions and tokens. So the host issues the whole step (trunk, history, every round)
 * without waiting and reads back once after the last round, instead of idling the card for a
 * readback, commit and batch build per step.
 *
 * Each pass is an ordinary RadBatch through the same barrier and sampler chain; `draft_pass`
 * tells the plugin to run the head. Tokens go out through set_draft(), like prompt lookup's; a
 * sequence the head declined keeps n_draft 0, leaving it to the n-gram drafter.
 */
bool Engine::serial_drafting() const {
    return drafter_.kind == RAD_DRAFT_SERIAL && drafter_.depth > 0;
}

/* RADIANCE_DRAFT_FORCE_AL (sched/force_al.h): the realized acceptance length by the verify's draft count, beside the
 * target the table gives at that depth (E[min(floor(m) + B(frac), d)] + 1); every 16,384 verifies and at the stop. The
 * end-of-generation cut over the emitted tokens is the only thing that takes a row below its draw. */
void Engine::fal_note(bool final_line) {
    std::string t;
    int64_t n = 0, a = 0;
    for (int d = 1; d < (int)kFalDepths; ++d) {
        if (!fal_n_[d]) continue;
        const double m = (double)fal_.m[d] / 16777216.0, base = std::floor(m);
        const double want = 1.0 + (base >= d ? (double)d : m);
        t += fmt("%sdepth %d: %lld verifies, AL %.4f (target %.4f)", t.empty() ? "" : "; ", d, (long long)fal_n_[d],
                 1.0 + (double)fal_a_[d] / (double)fal_n_[d], want);
        n += fal_n_[d];
        a += fal_a_[d];
    }
    RAD_INFO("RADIANCE_DRAFT_FORCE_AL (measurement only)%s: %lld verifies, AL %.4f, %lld cut below their draw by a stop "
             "token -- %s", final_line ? " at the stop" : "", (long long)n, n ? 1.0 + (double)a / (double)n : 0.0,
             (long long)fal_cut_, t.empty() ? "none drafted" : t.c_str());
    if (conf_fac_n_ || conf_fac_np_)
        RAD_INFO("lever FAC (dspark_conf + %d, DRAFTER round 189)%s: %lld confidence cycles read the forced table's "
                 "logits, %lld of them a budget, %lld budgets with rows' counts more than one apart (on the drafter's "
                 "own confidences %lld would have been); %lld cycles without a plane re-spread their windows evenly, "
                 "%lld rows moved, %lld drafts", (int)dconf::kFac, final_line ? " at the stop" : "",
                 (long long)conf_fac_n_, (long long)conf_fac_budget_, (long long)conf_fac_uneven_,
                 (long long)conf_fac_plane_uneven_, (long long)conf_fac_np_, (long long)conf_fac_np_moved_,
                 (long long)conf_fac_np_drafts_);
}

/* One advance on every rank against the scheduler's latest build, over its first `rows` rows
 * when given, else all. */
int Engine::advance_all(int mode, int round, bool from_proposal, int rows) {
    for (size_t i = 0; i < ranks_.size(); ++i) {
        Rank& rk = *ranks_[i];
        AdvanceArgs a = lsched().advance_args((int)i);
        if (rows >= 0 && rows < a.n_seq) a.n_seq = rows;
        a.mode  = mode;
        a.round = round;
        a.st    = rk.step_slots;
        a.eog   = rk.eog;
        a.n_eog = rk.n_eog;
        /* RADIANCE_DRAFT_FORCE_AL: the acceptance only, with the key collect_step draws with (fal_arm). */
        if (mode == ADV_ACCEPT && fal_.on) { a.fal = fal_; a.fal.key = fal_key_; }
        if (from_proposal) {
            /* This rank's own handle: a buffer handle indexes the program that declared it, and a
             * plugin may declare a different buffer list on each rank (DeepSeek-V4.1's drafter
             * source rows exist on its attention ranks only), so rank 0's handle can name another
             * buffer here -- an attention-zero rank then verified garbage proposals at positions
             * of its own while the other ranks verified the head's. */
            const RadDrafterDecl& dd = rk.program.drafter;
            a.src = static_cast<const int32_t*>(dd.proposal ? rk.ctx.buf_ptr(dd.proposal)
                                                            : rk.ctx.buf_ptr(rk.tok_buf));
            a.src_pitch = (dd.proposal && dd.proposal_pitch > 0) ? dd.proposal_pitch : 1;
            /* A tree drafter's parents, at the proposal's pitch (rad_drafter_tree). */
            if (tree_ && mode == ADV_BTAKE) {
                a.par = static_cast<const int32_t*>(rk.ctx.buf_ptr(tree_parents_));
                if (!a.par) {
                    RAD_ERR("drafter '%s': rank %zu has no parents buffer", drafter_.name, i);
                    return RAD_E_STATE;
                }
            }
        } else {
            a.src = static_cast<const int32_t*>(rk.ctx.buf_ptr(rk.tok_buf));
        }
        if (!a.src || !a.st) {
            RAD_ERR("drafter '%s': rank %zu has no %s to advance from", drafter_.name, i,
                    a.st ? "proposal buffer" : "step state");
            return RAD_E_STATE;
        }
        RAD_TRY(step_advance(a, rk.ctx.stream()));
    }
    return RAD_OK;
}

/* ADV_COMPACT on every rank, against the scheduler's latest build (the tree step just accepted):
 * the accepted paths' K and V into place in every paged group. Each rank's pools are its own. */
int Engine::tree_compact(int rows) {
    for (size_t i = 0; i < ranks_.size(); ++i) {
        Rank& rk = *ranks_[i];
        AdvanceArgs a = lsched().advance_args((int)i);
        if (rows >= 0 && rows < a.n_seq) a.n_seq = rows;
        a.mode = 0;
        a.st   = rk.step_slots;
        const Program& p = rk.program;
        for (size_t g = 1; g < p.kv_groups.size() && (int)g < a.n_groups; ++g) {
            const int kind = p.kv_groups[g].decl.kind;
            if (kind != RAD_KV_FULL && kind != RAD_KV_WINDOW) continue;
            const KVPoolBinding* b = rk.ctx.kv_binding((uint32_t)g);
            if (!b || !b->base || b->rank != 4) continue;   /* a zero group on this rank */
            const int bits = rad_dtype_bits(b->dtype);
            const int64_t row = bits > 0 ? b->shape[3] * bits / 8 : 0;
            int32_t layers = 0;
            for (int32_t s : b->layer_slot) layers += s >= 0;
            if (row <= 0 || row % 16 || (bits != 8 && bits != 16 && bits != 32) ||
                (b->bytes && (int64_t)layers * b->layer_stride > b->bytes)) {
                RAD_ERR("speculation: KV group %zu's cache (%s, %lld-byte rows) is not one a tree's "
                        "acceptance can move", g, rad_dtype_name(b->dtype), (long long)row);
                return RAD_E_UNSUPPORTED;
            }
            if (a.n_pool >= kAdvMaxPools) {
                RAD_ERR("speculation: more than %d paged KV groups for a tree's acceptance",
                        (int)kAdvMaxPools);
                return RAD_E_UNSUPPORTED;
            }
            AdvPool& q = a.pool[a.n_pool++];
            q.base         = static_cast<char*>(b->base);
            q.layer_stride = b->layer_stride;
            q.n_layers     = layers;
            q.n_head       = (int32_t)b->shape[1];
            q.row_bytes    = (int32_t)row;
            q.grp          = (int32_t)g;
        }
        RAD_TRY(step_compact(a, rk.ctx.stream()));
    }
    return RAD_OK;
}

/* Issue the step's draft passes behind it, without waiting. After the trunk's ranks join: the
 * acceptance on every rank, the sampled-id readback (before a round can overwrite them), the
 * history pass and every round, then the final proposal into the slots and their readback.
 * Nothing synchronises here: collect_step waits for the ids alone, and the step loop for the
 * passes after the commit, before finish_serial_drafter reads the slots. */
int Engine::issue_serial_drafter(int step, StepOut& so) {
    serial_rounds_ = 0;
    serial_rows_   = 0;
    serial_done_   = 0;
    fal_arm((uint32_t)step, so);   /* RADIANCE_DRAFT_FORCE_AL's draw key for this step's ADV_ACCEPT and collect */
    /* A step issued ahead continues from the card's acceptance, so run it even without drafts. */
    if (!serial_drafting()) {
        if (pipelining_) RAD_TRY(advance_all(ADV_ACCEPT, 0, false));
        return RAD_OK;
    }

    RAD_TRY(advance_all(ADV_ACCEPT, 0, false));
    RAD_TRY(collect_issue(so, /*fence=*/true));

    int rounds = drafter_.depth;
    serial_row_.resize((size_t)cfg_.max_seqs);
    /* `n` counts rows that can draft. It can be zero while the history pass still has work (a
     * mid-prompt sequence has hidden states the head needs but no token to propose from). */
    const int n = lsched().serial_begin(&rounds, serial_row_.data(), (int)serial_row_.size());
    if (rounds <= 0) return RAD_OK;
    serial_rounds_ = rounds;
    serial_rows_   = n;
    /* Before any serial pass reads a draw; round 1 is the history pass below. */
    if (mtp_couple_ && n > 0) RAD_TRY(stage_couple_draws(serial_row_.data(), n));

    /* RADIANCE_DEBUG_STAGE: running means of a draft pass's host time: batch + advance, greedy
     * sampler chain, barrier release and issue. They cost the step nothing until their sum exceeds
     * the previous pass's device time. */
    static const bool stg = std::getenv("RADIANCE_DEBUG_STAGE") != nullptr;
    static double a_batch = 0, a_samp = 0, a_rel = 0, a_iss = 0;
    static long   n_pass = 0;

    /* Pass 0, then rounds 2..rounds: round 1 has no pass of its own. */
    for (int rd = 0; rd <= rounds; rd += rd == 0 ? 2 : 1) {
        if (rd > 0 && n <= 0) break;
        const auto tA = std::chrono::steady_clock::now();
        const RadBatch* db = lsched().serial_batch(rd, step);
        if (!db) { if (rd == 0) continue; break; }
        /* Pass 0 is the history pass, writing the head's own K and V (nothing else does). It is
         * also draft round 1 for drafting rows, whose inputs are the last row of their history run
         * (RadBatch::draft_out_ids), so it ends in the lm_head over those rows. Round r >= 2 embeds
         * round r-1's proposal, which the advance takes from the proposal buffer on the card. */
        const int drafted = rd == 0 ? (int)db->n_draft_out : n;
        RAD_TRY(advance_all(rd == 0 ? ADV_HIST : ADV_ROUND, rd, rd > 0));
        const auto tB = std::chrono::steady_clock::now();

        /* Greedy, not the request's sampler: the target verifies against its own draw
         * (core/sample/accept.h), so sampling a draft would spend the request's RNG stream and
         * lower acceptance. A head with its own proposal buffer samples nothing (a zero-row
         * chain). */
        for (auto& rk : ranks_) {
            int s = rk->sampler.build_greedy(drafter_.proposal ? 0 : drafted);
            if (s < 0) {
                RAD_ERR("drafter '%s': build_greedy: %s", drafter_.name, rad_strerror(s));
                return s;
            }
        }

        const auto tC = std::chrono::steady_clock::now();
        issue_what_.store(kIssueAll, std::memory_order_release);
        step_batch_.store(db, std::memory_order_release);
        /* Timed separately: the first crossing releases the parked ranks (the wake), the second
         * waits for them to finish issuing (the issue). */
        barrier_->arrive_and_wait();
        const auto tC2 = std::chrono::steady_clock::now();
        barrier_->arrive_and_wait();
        const auto tD = std::chrono::steady_clock::now();

        int st = step_status_.load(std::memory_order_acquire);
        if (st < 0) {
            RAD_ERR("drafter '%s': pass %d of step %d failed: %s -- the engine cannot continue",
                    drafter_.name, rd, step, rad_strerror(st));
            return st;
        }
        if (stg) {
            using us = std::chrono::duration<double, std::micro>;
            a_batch += us(tB - tA).count();
            a_samp  += us(tC - tB).count();
            a_rel   += us(tC2 - tC).count();
            a_iss   += us(tD - tC2).count();
            if (++n_pass % 400 == 0)
                RAD_INFO("draft: %ld passes; batch %.1f, sampler %.1f, release %.1f, issue %.1f us "
                         "a pass", n_pass, a_batch / (double)n_pass, a_samp / (double)n_pass,
                         a_rel / (double)n_pass, a_iss / (double)n_pass);
        }
        if (rd > 0) serial_done_ = rd;
        else if (drafted > 0) serial_done_ = 1;
    }
    if (serial_done_ <= 0 || n <= 0) return RAD_OK;

    /* The last round's proposal into the slots, then rank 0's slots back to the host. Only the
     * drafting rows: at depth 1 the last pass is the history pass, whose later rows only carried
     * history (Scheduler::serial_batch). */
    RAD_TRY(advance_all(ADV_TAKE, serial_done_, true, n));
    Rank& r0 = *ranks_[0];
    if (mtp_couple_) {
        /* Rounds 1..done of the drafting rows, on the same stream as the slots below. */
        const void* state = r0.ctx.buf_ptr(couple_state_buf_);
        if (!state || serial_done_ > (int)drafter_.depth) return RAD_E_STATE;
        const int64_t pitch = couple_rows_ * (int64_t)sizeof(RadMtpCoupleState);
        RAD_TRY(rad_memcpy_2d_async(couple_readback_, pitch, state, pitch,
                                    (int64_t)n * (int64_t)sizeof(RadMtpCoupleState), serial_done_,
                                    r0.ctx.stream()));
    }
    RAD_TRY(rad_memcpy_async(slots_host_, r0.step_slots,
                             (int64_t)cfg_.max_seqs * (int64_t)sizeof(StepSlot), r0.ctx.stream()));
    return RAD_OK;
}

/* After commit: check the host's acceptance against the card's, publish the proposals through
 * set_draft, and move the history watermark. The card's acceptance positioned every draft pass,
 * so a disagreement is a defect and the step is refused. */
int Engine::finish_serial_drafter(const StepOut& so) {
    if (!serial_drafting() || serial_rounds_ <= 0) return RAD_OK;
    const StepPlan& plan = lsched().plan();
    if (serial_done_ > 0 && serial_rows_ > 0) {
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& e = plan.e[i];
            if (so.first_row[i] < 0) continue;
            const StepSlot& S = slots_host_[e.card];   /* in range: the builder refuses others */
            if (S.acc != so.accepted[i] || S.tok[0] != so.token[i]) {
                RAD_ERR("drafter '%s': the card accepted %d draft(s) ending in token %d for "
                        "sequence %llu and the host %d ending in %d; the draft passes ran from "
                        "the card's", drafter_.name, S.acc, S.tok[0],
                        (unsigned long long)e.seq, so.accepted[i], so.token[i]);
                return RAD_E_STATE;
            }
        }
    }
    lsched().serial_end(serial_done_);
    if (serial_done_ <= 0 || serial_rows_ <= 0) return RAD_OK;

    Rank& r0 = *ranks_[0];
    const int rounds = serial_rounds_, done = serial_done_;
    draft_out_.assign((size_t)serial_rows_ * (size_t)rounds, 0);
    for (int i = 0; i < serial_rows_; ++i) {
        const StepSlot& S = slots_host_[serial_row_[(size_t)i].card];
        for (int rd = 1; rd <= done; ++rd)
            draft_out_[(size_t)i * (size_t)rounds + (size_t)(rd - 1)] = S.tok[rd];
    }
    for (int i = 0; i < serial_rows_; ++i) {
        /* No draft for a request the sampler will not speculate on (a constraining grammar that
         * cannot snapshot its state); the sampler would refuse the next step otherwise. */
        if (!r0.sampler.allows_speculation(serial_row_[(size_t)i].seq)) continue;
        const uint64_t seq = serial_row_[(size_t)i].seq;
        const int rc = lsched().set_draft(seq, &draft_out_[(size_t)i * (size_t)rounds], done);
        if (mtp_couple_)
            RAD_TRY(bind_couple(seq, i, done, rc == RAD_OK, serial_row_[(size_t)i].card));
    }
    couple_note();
    return RAD_OK;
}

/* --draft-coupling, after the commit: bind drafting row `i`'s `done` states (its readback column)
 * to the positions the next build samples, and hand them to every rank's sampler.
 *
 * Bound only for a request still running: one this commit finished, or whose draft the scheduler
 * refused (`drafted` false), binds nothing, and set_mtp_couple(..., 0) clears an earlier step's
 * states (RAD_E_NOTFOUND for a request the sampler already dropped).
 *
 * The position is the committed output length after this commit, the n_out the next build_step
 * reads. It comes from the scheduler's commit snapshot, not the plan's Request pointer, which
 * reap() may already have freed (sched/mtp_couple_bind.h). */
int Engine::bind_couple(uint64_t seq, int i, int done, bool drafted, int32_t card) {
    MtpCoupleBindPoint bp;
    bp.found = lsched().committed_seq(seq, &bp.n_out, &bp.live);
    if (!bp.found)
        RAD_WARN("coupled draft: row for sequence %llu is not in the committed step; clearing its "
                 "coupling", (unsigned long long)seq);
    int n_bound = 0, n_malformed = 0;
    std::string why;
    const int bs = mtp_couple_bind_rounds(bp, couple_draw_stage_[(size_t)i],
                                          &couple_readback_[(size_t)i], (int)couple_rows_, done,
                                          slots_host_[card], meta_.n_vocab, couple_bound_,
                                          &n_bound, &why, &n_malformed);
    if (bs < 0) {
        /* Lever SD: a readback that is not this draw's binds nothing -- the verify applies the agreement rule to the
         * row's drafts, which is exact for any proposal -- instead of stopping the engine. Counted and logged once. */
        ++couple_n_fallback_;
        if (!couple_bind_note_) {
            couple_bind_note_ = true;
            RAD_WARN("coupled draft: %s -- not bound; the ordinary verify applies to this proposal (logged once, "
                     "counted under fn4 sample.bind_fallback)", why.c_str());
        }
        for (auto& rk : ranks_) {
            const int st = rk->sampler.set_mtp_couple(seq, nullptr, 0);
            if (st < 0 && st != RAD_E_NOTFOUND) return st;
        }
        return RAD_OK;
    }
    if (drafted) {
        couple_n_bound_ += n_bound;
        couple_n_malf_ += n_malformed;
    }
    if (n_malformed > 0 && !couple_malformed_note_) {
        couple_malformed_note_ = true;
        RAD_WARN("coupled draft: sequence %llu: %d draft position(s) had a shortlist with no valid "
                 "Q (non-finite score, duplicate id or no live entry); those keep the greedy "
                 "proposal and the ordinary verify (logged once)",
                 (unsigned long long)seq, n_malformed);
    }
    for (auto& rk : ranks_) {
        const int st = rk->sampler.set_mtp_couple(seq, couple_bound_, drafted ? n_bound : 0);
        if (st < 0 && st != RAD_E_NOTFOUND) return st;
    }
    return RAD_OK;
}

/* One line, once, at the first coupled verify that completed. It reads the snapshot build_step
 * froze for the step whose wait just returned (sample/mtp_couple_evidence.h), which the
 * drafter's build_greedy does not clear, and checks that run() issued the verify for that build.
 * Sequences are re-checked as Running after the wait. Request numbers, the row count and the
 * kernel name only; a host-domain row is labelled as such. */
void Engine::couple_verify_evidence(int step) {
    if (!mtp_couple_ || couple_evidence_) return;
    Sampler& smp = ranks_[0]->sampler;
    const rad_op op = smp.staged_couple_op();
    const MtpCoupleEvidence ev = mtp_couple_evidence(
        smp.couple_build(), step, ranks_[0]->ctx.op_domain(op),
        [this](uint64_t seq) { return lsched().running(seq); });
    if (ev.rows <= 0 || smp.staged_couple_issued_step() != step) return;
    const char* kernel = ranks_[0]->ctx.ip_kernel_name(op);
    if (ev.device) {
        couple_evidence_ = true;
        RAD_INFO("MTP coupled verify completed: step %d, %lld bound row(s) over request(s) [%s], "
                 "kernel %s, domain device", step, (long long)ev.rows, ev.seqs.c_str(), kernel);
    } else if (!couple_host_note_) {
        couple_host_note_ = true;
        RAD_INFO("MTP coupled verify completed on the host domain: step %d, %lld bound row(s) over "
                 "request(s) [%s], kernel %s -- not device evidence", step, (long long)ev.rows,
                 ev.seqs.c_str(), kernel);
    }
}

/* --draft-coupling: the draw for every drafting row, before any draft pass reads it.
 *
 * The coordinate is the pre-commit output size, which strictly grows between two steps that draft
 * one request, so (base, round) never repeats a draft stream. The card is the slot the advance
 * writes; the propose op keeps the greedy proposal for a row whose draw names another card. The
 * rule is sched/mtp_couple_plan.h. */
template <class Row>
int Engine::stage_couple_draws(const Row* rows, int n) {
    std::string why;
    const int stg = mtp_couple_plan_stage(lsched().plan(),
                                          (int)(cfg_.max_seqs > 0 ? cfg_.max_seqs : 1),
                                          rows, n, &couple_by_card_, couple_draw_stage_, &why);
    if (stg < 0) {
        RAD_ERR("MTP coupled: %s", why.c_str());
        return stg;
    }
    /* Lever SD: draft_sample 0 drafts greedily (mode 0: the proposer keeps its greedy token, status 0, and the
     * sampler couples nothing) -- the serial drafter stages draws every cycle; the block drafter stages none at 0. */
    if (fn4::get(fn4::kDraftSample) < 1)
        for (int i = 0; i < n; ++i) couple_draw_stage_[i].mode = 0;
    for (int i = 0; i < n; ++i) ++(couple_draw_stage_[i].mode == 1 ? couple_n_samp_ : couple_n_greedy_);
    for (auto& rk : ranks_) {
        void* dst = rk->ctx.buf_ptr(couple_draws_rank_[(size_t)rk->index]);
        if (!dst) return RAD_E_STATE;
        RAD_TRY(rad_memcpy_async(dst, couple_draw_stage_,
                                 n * (int64_t)sizeof(RadMtpCoupleDraw), rk->ctx.stream()));
    }
    /* Lever SD: the q_temp column, row i the temperature of drafting row i's request x the switch's scale (1: 1.0,
     * 2 .. 200: v / 100). A greedy row's value is never read (its draw is mode 0). */
    if (!couple_qt_rank_.empty()) {
        const int v = fn4::get(fn4::kDraftSample);
        const double scale = v >= 2 && v <= 200 ? v / 100.0 : 1.0;
        const StepPlan& plan = lsched().plan();
        for (int i = 0; i < n; ++i) {
            float t = 1.0f;
            for (const StepEntry& e : plan.e)
                if (e.req && e.card == rows[i].card && e.seq == rows[i].seq) { t = (float)(e.req->sp.temp * scale); break; }
            couple_qt_stage_[i] = t;
        }
        for (auto& rk : ranks_) {
            void* dst = rk->ctx.buf_ptr(couple_qt_rank_[(size_t)rk->index]);
            if (!dst) return RAD_E_STATE;
            RAD_TRY(rad_memcpy_async(dst, couple_qt_stage_, n * (int64_t)sizeof(float), rk->ctx.stream()));
        }
    }
    return RAD_OK;
}

void Engine::couple_note() {
    if (!mtp_couple_) return;
    if (couple_n_samp_ | couple_n_greedy_ | couple_n_bound_ | couple_n_malf_ | couple_n_fallback_ | couple_n_lookup_)
        fn4::note_sample(couple_n_samp_, couple_n_greedy_, couple_n_bound_, couple_n_malf_, couple_n_fallback_,
                         couple_n_lookup_);
    couple_n_samp_ = couple_n_greedy_ = couple_n_bound_ = couple_n_malf_ = couple_n_fallback_ = couple_n_lookup_ = 0;
}

/* ------------------------------------------------------------------ the block driver
 *
 * RAD_DRAFT_BLOCK (block diffusion, e.g. DFlash2): one backbone pass over `block` positions (an
 * anchor and `block - 1` masked slots) proposes `depth` tokens at once, with no rounds. `block` is
 * the drafter's own: depth + 1 when the anchor row predicts nothing, depth when it does
 * (rad_builder.h). Two passes:
 *
 *   Context pass: mirrors the trunk step just run. The drafter projects the trunk's tapped hidden
 *   states and stores K and V for those positions in its own cache, over exactly the trunk's rows
 *   in order.
 *
 *   Query pass: the drafter's layers over the block fill every masked position. Its own selector
 *   writes the tokens to the plugin's `proposal` buffer, which is why RAD_DRAFT_BLOCK requires
 *   one.
 *
 * Proposals go out through set_draft() like every other.
 *
 * Both passes are queued behind the step before its readback, from the card's acceptance, as the
 * serial driver's are (sched/advance.h), so the next step can be issued ahead of the commit.
 */

/* One drafter pass through the barrier. Neither pass samples (no logits in the context pass; the
 * query pass has its own selector), so the sampler chain is zero rows. */
int Engine::block_pass(const RadBatch* db, const char* what, int step) {
    for (auto& rk : ranks_) {
        int s = rk->sampler.build_greedy(0);
        if (s < 0) {
            RAD_ERR("drafter '%s': build_greedy: %s", drafter_.name, rad_strerror(s));
            return s;
        }
    }
    issue_what_.store(kIssueAll, std::memory_order_release);
    step_batch_.store(db, std::memory_order_release);
    barrier_->arrive_and_wait();
    barrier_->arrive_and_wait();
    const int s = step_status_.load(std::memory_order_acquire);
    if (s < 0)
        RAD_ERR("drafter '%s': %s pass of step %d failed: %s -- the engine cannot continue",
                drafter_.name, what, step, rad_strerror(s));
    /* Probe after each pass; by the step loop's dump these buffers hold stale values. */
    if (s >= 0) dump_buffers(ranks_[0]->ctx, step, what);
    return s;
}

bool Engine::block_drafting() const {
    return drafter_.kind == RAD_DRAFT_BLOCK && drafter_.depth > 0;
}

/* Both passes behind the step, without waiting. After the trunk's ranks join, the acceptance runs
 * on every rank (ADV_ACCEPT), leaving each sequence's anchor and committed end in its StepSlot. The context pass mirrors the trunk step, whose positions the host knows.
 * The query pass's rows are device rows that the card positions at the committed end (ADV_BLOCK),
 * and its proposals go into the slots behind the anchor (ADV_BTAKE): exactly the token row the
 * next verify reads (ADV_TRUNK), so the step issued ahead verifies them with no host round trip.
 * collect_step waits for the sampled ids alone, so the commit streams the tokens while the card
 * runs both passes; the step loop waits for them (step_end_) before finish_block_drafter reads the
 * slots. */
void Engine::block_shape(int* block, int* steps) {
    *steps = drafter_.depth;
    /* The row count is the drafter's (defaulted and checked by declare_drafter). */
    *block = drafter_.block > 0 ? (int)drafter_.block : drafter_.depth + 1;
    /* Its short block under load (rad_drafter_short_block): the same anchor convention, so as many
     * fewer proposals as rows. The load is the step just run's, which the next step, the one these
     * proposals are for, mostly repeats (Scheduler::short_block_on). */
    if (drafter_short_ <= 0) return;
    int64_t sb = 0;
    bool top = false;   /* tp8 loop D23: the choice for the highest load (--draft-short-from's one tier, or tier 0) */
    if (!short_tiers_.empty()) {
        /* tp8 loop D19: the tier of the highest load this step reaches */
        bool on[4] = {};
        int64_t from[4] = {};
        const int n = (int)std::min<size_t>(short_tiers_.size(), 4);
        for (int i = 0; i < n; ++i) { on[i] = short_tiers_[(size_t)i].on; from[i] = short_tiers_[(size_t)i].from; }
        const int k = Scheduler::short_tier_pick(on, from, n, lsched().decoded_seqs());
        for (int i = 0; i < n; ++i) short_tiers_[(size_t)i].on = on[i];
        if (k >= 0) { sb = short_tiers_[(size_t)k].block; top = k == 0; }
    } else {
        short_on_ = Scheduler::short_block_on(short_on_, lsched().decoded_seqs(), short_from_);
        if (short_on_) { sb = drafter_short_; top = true; }
    }
    /* tp8 loop D23 (fn4 draft_short_blk): in process, the top choice runs the switch's declared block instead */
    sb = Scheduler::short_block_forced(sb, top, short_blk_.load(std::memory_order_relaxed));
    /* Lever MXD (DRAFTER round 225; draft_conf.h): before a step that will carry a prefill, the drafter's whole block -- its
     * verify rows cost ~0.2 ms there (conf_gate verifies the confident prefix of all of it) */
    if (sb > 0 && dconf::vl_mode(fn4::dspark_vl()).mxd > 0 && lsched().mixed_next()) {
        ++mxd_full_;
        dconf::tracker().mxd_add(dconf::Tracker::kMxdFull, 1);
        sb = 0;
    }
    if (sb > 0) {
        /* A tree (rad_drafter_tree) grows a tree of its own over the shorter pass, at most its
         * draft positions of nodes (DFlash2 attends across its block, so the short pass is not the
         * full pass's prefix); the verify takes that many. */
        if (tree_) *steps = std::min(*steps, (int)sb - 1);
        else       *steps -= *block - (int)sb;
        *block  = (int)sb;
    }
}

/* tp8 loop D18: the short block's share of the query passes so far (only while one is served). */
void Engine::short_block_line(const char* when) const {
    {   /* DRAFTER track round 129, probe FRSP (sched/scheduler.h frsp_rank_): the lanes' sums */
        int32_t m[4];
        int64_t v[fn4::kFrspN];
        if (const int nm = fn4::frsp_read(m, v); nm > 0) {
            std::string t;
            for (int k = 0; k < nm; ++k)
                t += fmt("%sM %d: %lld lost (%.3f %% of tokens), %lld proposals outside, %lld alt", k ? "; " : "", (int)m[k],
                         (long long)v[4 + 3 * k], v[3] ? 100.0 * (double)v[4 + 3 * k] / (double)v[3] : 0.0,
                         (long long)v[5 + 3 * k], (long long)v[6 + 3 * k]);
            RAD_INFO("speculation%s: probe FRSP: %lld drafted rows, %lld drafts, %lld accepted, %lld tokens; %s -- "
                     "RADIANCE_DRAFT_FRS_PROBE", when, (long long)v[0], (long long)v[1], (long long)v[2], (long long)v[3],
                     t.c_str());
        }
    }
    if (head_cut_)   /* DRAFTER track round 11, lever DHD */
        RAD_INFO("speculation%s: lever DHD: %lld query passes at '%s''s own block ran its head on the first D rows of each "
                 "block (%lld head rows left out in all), %lld budget cycles ran the whole block (lever VLH3) -- "
                 "RADIANCE_DRAFT_HEAD_CUT", when, (long long)head_cut_n_, drafter_name_.c_str(), (long long)head_cut_rows_,
                 (long long)head_cut_budget_);
    if (drafter_short_ <= 0) return;
    if (forced_q_n_ > 0 || short_blk_.load(std::memory_order_relaxed) > 0)   /* tp8 loop D23 */
        RAD_INFO("speculation%s: %lld query passes ran fn4 draft_short_blk's block (now %d; %lld rows, %.2f a pass) -- the "
                 "line below counts them under their block too (tp8 loop D23)", when, (long long)forced_q_n_,
                 short_blk_.load(std::memory_order_relaxed), (long long)forced_q_rows_,
                 forced_q_n_ ? (double)forced_q_rows_ / (double)forced_q_n_ : 0.0);
    if (!short_tiers_.empty()) {   /* tp8 loop D19: one part a tier */
        std::string t;
        for (const ShortTier& z : short_tiers_)
            t += fmt("%lld at its short block of %lld row(s) a sequence from %lld decoding sequences (%lld rows, %.2f a pass), ",
                     (long long)z.q_n, (long long)z.block, (long long)z.from, (long long)z.q_rows,
                     z.q_n ? (double)z.q_rows / (double)z.q_n : 0.0);
        RAD_INFO("speculation%s: '%s''s query passes by tier: %s%lld at its own block of %lld (%lld rows) -- "
                 "RADIANCE_DRAFT_SHORT_TIERS (tp8 loop D19)", when, drafter_name_.c_str(), t.c_str(), (long long)long_q_n_,
                 (long long)(drafter_.block > 0 ? drafter_.block : drafter_.depth + 1), (long long)long_q_rows_);
        return;
    }
    RAD_INFO("speculation%s: %lld query passes ran '%s''s short block of %lld row(s) a sequence (%lld rows, %.2f a pass), "
             "%lld its own block of %lld (%lld rows) -- --draft-short-from %lld (tp8 loop D18)", when, (long long)short_q_n_,
             drafter_name_.c_str(), (long long)drafter_short_, (long long)short_q_rows_,
             short_q_n_ ? (double)short_q_rows_ / (double)short_q_n_ : 0.0, (long long)long_q_n_,
             (long long)(drafter_.block > 0 ? drafter_.block : drafter_.depth + 1), (long long)long_q_rows_,
             (long long)short_from_);
}

int Engine::issue_block_drafter(int step, StepOut& so) {
    block_rows_ = 0;
    conf_val_ = 0;
    alt_on_ = false;
    conf_cut_done_ = false;
    dconf_step_ = step;
    if (!block_drafting()) return RAD_OK;
    /* The gate's counts belong to the proposal they cut: a new drafter cycle forgets them. */
    if (conf_buf_ || conf_dbg_) lsched().draft_conf_begin();

    fal_arm((uint32_t)step, so);   /* RADIANCE_DRAFT_FORCE_AL's draw key for this step's ADV_ACCEPT and collect */
    RAD_TRY(advance_all(ADV_ACCEPT, 0, false));
    /* A tree's accepted path into place in the trunk's cache, against the same build (the step
     * just accepted), before any later pass reads it. */
    if (tree_) RAD_TRY(tree_compact(-1));
    /* The sampled ids before either pass, as the serial driver reads them. */
    RAD_TRY(collect_issue(so, /*fence=*/true));

    /* The short block too (block_shape): its query pass is a shorter batch the card positions
     * the same way, its proposals the front of each row at the drafter's pitch (ADV_BTAKE), and
     * the step issued ahead verifies that many (issue_ahead). */
    int block = 0, steps = 0;
    block_shape(&block, &steps);
    /* DRAFTER track round 11, lever DHD (RADIANCE_DRAFT_HEAD_CUT=1 at start + fn4 draft_head_cut 1): at the drafter's own block, a drafter whose every
     * row proposes runs its head on the first D rows of each block, D = the head depth in force (draft_cycle's choice,
     * which every sequence's window is capped by: Scheduler::draft_cap). Rows past D propose tokens no verify of the
     * step issued ahead reads, so the first D proposals are the same tokens (each a row's own head row and the walk's
     * first D steps) and the verify is unchanged. Not at a short block (its own op set), not while the sampled walk
     * may run (draft_sample: that walk is declared at the whole block only), not before a depth is chosen. */
    /* Lever VLH3 (DRAFTER round 128): not on a cycle that runs VLV form 2's budget (a 3xx value, or a load split's budget
     * side): the budget picks among ALL the block's proposals by confidence (dconf::budget_counts over block_steps_
     * positions) and its counts are capped by the configured depth (Scheduler::draft_cap: next_depth), not by the cycle's
     * head depth -- cut to D, the budget would see only D positions a row (lq277 c16 v33c, budget 3.0 at 8 sequences,
     * -3.8 % request cycle, ran the whole 5-row block: draft_adaptive 0 leaves no cut). The cycle's value is resolved as
     * the confidence read below resolves it (the switches move only at a step release, after both reads). */
    bool budget_cycle = false;
    if (conf_buf_ || conf_dbg_) {
        bool hi = false;
        const int dec = (int)lsched().decoded_seqs();
        /* lever VLR (round 217): + kReq strips first (a VLR value is a budget value; never with FAC) */
        const int rows = fn4::get(fn4::kDsparkConfRows);
        const int cv = dconf::effective(
            dconf::fac_strip(dconf::req_strip(std::max(0, fn4::get(fn4::kDsparkConf)), nullptr), nullptr), dec, &hi,
            dconf::rows_lo(rows));   /* lever VF1L (round 237): a split's low side */
        const int cap = dconf::rows_cap(rows);
        budget_cycle = cv > 0 && dconf::policy_of(cv).mode == 3 && (hi || !(cap > 0 && dec > cap));
    }
    if (head_cut_ && fn4::get(fn4::kDraftHeadCut) == 1 && !tree_ && block == (int)drafter_.block &&
        fn4::get(fn4::kDraftSample) < 1) {
        const int d = lsched().block_head_cap();
        if (d > 0 && d < steps) {
            if (budget_cycle) {
                ++head_cut_budget_;
            } else {
                ++head_cut_n_;
                head_cut_rows_ += steps - d;
                steps = d;
            }
        }
    }
    block_steps_ = steps;
    block_row_.resize((size_t)cfg_.max_seqs);
    /* The head reads the block's draft rows. A tree (rad_drafter_tree; DFlash2's convention, the
     * anchor predicts nothing) reads all block - 1 of them whatever its node count. */
    const int head = tree_ ? block - 1 : steps;
    const int n = lsched().block_begin(block, head, (int)drafter_.window, drafter_.mask_token,
                                     block_row_.data(), (int)block_row_.size(), /*on_card=*/true,
                                     /*front=*/head_cut_ && head < block);

    /* --draft-coupling: the draws before the query pass reads them (stage_couple_draws). Lever SD: only while
     * draft_sample is >= 1 -- the switch moves only at a step release, so the plugin issuing this cycle's query pass
     * reads the same value and runs the sampled walk exactly when the draws are staged. */
    couple_cycle_ = mtp_couple_ && fn4::get(fn4::kDraftSample) >= 1;
    if (couple_cycle_ && n > 0) RAD_TRY(stage_couple_draws(block_row_.data(), n));

    /* The context pass runs even when nothing drafts: a mid-prompt sequence has hidden states the
     * drafter will need, and skipping would leave a permanent hole in its cache. A tree verify's
     * context rows store only the accepted path, at its committed positions (ADV_CTXTREE). Under
     * the depth-0 context skip a plain step's rows may be kept for a later refill instead
     * (block_context_pass), which fills the hole before any query pass reads the window. */
    RAD_TRY(block_context_pass(step));
    /* A snapshot carrying the drafter's window is saved now, with the step's context rows stored
     * and before the query pass and the step issued ahead (save_checkpoints). */
    if (drafter_snap_) RAD_TRY(save_checkpoints(2));   /* tp8 loop P70: 2 = 0 without snap_head entries (a lane step's tail part) */
    if (n <= 0) return RAD_OK;
    const RadBatch* qb = lsched().block_query(step);
    if (!qb) return RAD_OK;
    RAD_TRY(advance_all(ADV_BLOCK, 0, false));
    RAD_TRY(block_pass(qb, "query", step));
    if (drafter_short_ > 0) {   /* tp8 loop D18: which block this query pass ran (D19: which tier's) */
        /* tp8 loop D23: a pass at draft_short_blk's block is counted there too (GET "short_blk", the minute line) */
        if (const int fb = short_blk_.load(std::memory_order_relaxed); fb > 0 && block == fb) {
            ++forced_q_n_;
            forced_q_rows_ += qb->n_tok;
            fn4::note_short_blk(qb->n_tok);
        }
        bool tier = false;
        for (ShortTier& t : short_tiers_)
            if (block == (int)t.block) { ++t.q_n; t.q_rows += qb->n_tok; tier = true; break; }
        if (tier) {
        } else if (short_tiers_.empty() && block == (int)drafter_short_) { ++short_q_n_; short_q_rows_ += qb->n_tok; }
        else                                                             { ++long_q_n_;  long_q_rows_  += qb->n_tok; }
    }
    RAD_TRY(advance_all(ADV_BTAKE, steps, true, n));
    Rank& r0 = *ranks_[0];
    if (couple_cycle_) {
        /* Positions 1..steps of the drafting rows, on the stream of the slots below. */
        const void* state = r0.ctx.buf_ptr(couple_state_buf_);
        if (!state || steps > (int)drafter_.depth) return RAD_E_STATE;
        const int64_t pitch = couple_rows_ * (int64_t)sizeof(RadMtpCoupleState);
        RAD_TRY(rad_memcpy_2d_async(couple_readback_, pitch, state, pitch,
                                    (int64_t)n * (int64_t)sizeof(RadMtpCoupleState), steps,
                                    r0.ctx.stream()));
    }
    RAD_TRY(rad_memcpy_async(slots_host_, r0.step_slots,
                             (int64_t)cfg_.max_seqs * (int64_t)sizeof(StepSlot), r0.ctx.stream()));
    /* ds41-acc: the pass's confidence logits and branches, rows in block_row_'s order, read as the
     * plugin issued them (the switches move only at a step release, after this). A gate records
     * the event the next verify's build waits on (conf_gate). */
    conf_val_ = conf_buf_ || conf_dbg_ ? std::max(0, fn4::get(fn4::kDsparkConf)) : 0;
    conf_vl_ = conf_buf_ || conf_dbg_ ? fn4::dspark_vl() : 0;   /* levers VLP / VLX (DRAFTER round 218): read with the plane */
    /* Lever FAC (DRAFTER round 189): + dconf::kFac = the same policy on the forced table's logits (conf_gate), only
     * under RADIANCE_DRAFT_FORCE_AL; without it the base value runs (counted for the stop line). */
    {
        /* Lever VLR (DRAFTER round 217): + dconf::kReq = a budget ranked by each sequence's running ratio x P_j */
        bool req = false;
        conf_val_ = dconf::req_strip(conf_val_, &req);
        conf_req_ = req;
        bool fac = false;
        conf_val_ = dconf::fac_strip(conf_val_, &fac);
        conf_fac_ = fac && fal_.on;
        if (fac && !fal_.on && ++conf_fac_noal_ == 1)
            RAD_WARN("dspark_conf %d + %d (lever FAC) without RADIANCE_DRAFT_FORCE_AL: there is no forced table to "
                     "read, the base value %d runs", conf_val_, (int)dconf::kFac, conf_val_);
    }
    /* Lever VLH (DRAFTER round 126): a load-split value 1000 x N + V runs the budget V at a cycle whose step decoded
     * at least N sequences (no dspark_conf_rows bound there), the reference gate (1) below N under the bound. */
    bool conf_hi = false;
    const int conf_rows = fn4::get(fn4::kDsparkConfRows);
    if (conf_val_) {
        const bool split = dconf::split_ok(conf_val_);
        /* lever VF1L (DRAFTER round 237): dspark_conf_rows' T (+ 1000 x T) runs VF1's cut at T / 100 on a split's low side */
        conf_val_ = dconf::effective(conf_val_, (int)lsched().decoded_seqs(), &conf_hi, dconf::rows_lo(conf_rows));
        dconf::tracker().load_split(split, conf_hi, conf_val_ != 1);
    }
    /* ds41-small: dspark_conf_rows, the gate's load bound -- above it this cycle reads no plane and
     * waits for nothing, as dspark_conf 0 (the head the plugin issued is left unread). */
    if (conf_val_ && !conf_hi) {
        const int cap = dconf::rows_cap(conf_rows);
        const bool gated = cap > 0 && lsched().decoded_seqs() > cap;
        dconf::tracker().load_gate(cap > 0, gated);
        if (gated) conf_val_ = 0;
    }
    alt_on_   = alt_buf_ && fn4::get(fn4::kDsparkAlt) == 1;
    if (conf_val_ && conf_buf_) {
        const void* src = r0.ctx.buf_ptr(conf_buf_);
        if (!src) return RAD_E_STATE;
        RAD_TRY(rad_memcpy_async(conf_host_, src, (int64_t)n * conf_pitch_ * 4, r0.ctx.stream()));
    }
    if (alt_on_) {
        const void* src = r0.ctx.buf_ptr(alt_buf_);
        if (!src) return RAD_E_STATE;
        RAD_TRY(rad_memcpy_async(alt_host_, src, (int64_t)n * n_alt_ * alt_pitch_ * 4, r0.ctx.stream()));
    }
    if (conf_val_ && dconf::policy_of(conf_val_).cuts()) RAD_TRY(rad_event_record(conf_ev_, r0.ctx.stream()));
    block_rows_ = n;
    return RAD_OK;
}

/* ds41-acc: the confidence gate, once a step, before the next verify is built (issue_ahead, or
 * finish_block_drafter when no step is issued ahead): each drafting row verifies the longest prefix
 * of its proposal whose logits clear the threshold (core/sched/draft_conf.h), handed to the scheduler
 * so every site that caps a proposal applies it (Scheduler::draft_cap). */
int Engine::conf_gate() {
    if (conf_cut_done_) return RAD_OK;
    conf_cut_done_ = true;
    conf_cut_.assign((size_t)std::max(0, block_rows_), -1);
    if (!conf_val_ && conf_fac_ && block_rows_ > 1) {
        /* Lever FAC where no plane is read (dspark_conf_rows above its bound; draft_conf.h fac_spread): under the forced
         * table the rows' adaptive windows -- per-request estimates of one and the same acceptance -- are re-spread
         * evenly with the same sum, so the step verifies the same rows and the concave table pays more for them. */
        if (conf_fac_ids_.size() < (size_t)block_rows_) conf_fac_ids_.resize((size_t)block_rows_);
        if (conf_fac_k_.size() < (size_t)block_rows_) conf_fac_k_.resize((size_t)block_rows_);
        if (conf_k_.size() < (size_t)block_rows_) conf_k_.resize((size_t)block_rows_);
        for (int i = 0; i < block_rows_; ++i) conf_fac_ids_[(size_t)i] = block_row_[(size_t)i].seq;
        lsched().draft_windows(conf_fac_ids_.data(), block_rows_, conf_fac_k_.data());
        conf_fac_np_moved_ += dconf::fac_spread(conf_fac_k_.data(), block_rows_, conf_k_.data());
        ++conf_fac_np_;
        for (int i = 0; i < block_rows_; ++i) {
            if (conf_k_[(size_t)i] < 0) continue;
            conf_fac_np_drafts_ += conf_k_[(size_t)i];
            conf_cut_[(size_t)i] = conf_k_[(size_t)i];
            lsched().set_draft_conf(block_row_[(size_t)i].seq, conf_k_[(size_t)i], true);
        }
        return RAD_OK;
    }
    if (!conf_val_ || block_rows_ <= 0) return RAD_OK;
    const dconf::Policy p = dconf::policy_of(conf_val_);
    if (p.cuts()) {
        /* DRAFTER round 235 (fn4 host_spin site 2 = a wait for the drafter's passes, as Engine::lane_tail_finish's step_end_;
         * rule A, only when the host sees the event moves): spin on the query pass's event first, then block as before (a
         * no-op wait once it fired). Unset / 0 / another site: the blocking wait alone, as before. */
        if (const int64_t spin = fn4::host_spin_ns(fn4::kSpinDrafterEnd); spin > 0) {
            const uint64_t s0 = rad_mono_ns();
            uint64_t s1 = s0;
            int q = 0;
            for (uint32_t k = 1;; ++k) {
                if ((q = rad_event_query(conf_ev_)) != 0) break;
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
                if ((k & 15) == 0 && (int64_t)((s1 = rad_mono_ns()) - s0) >= spin) break;
            }
            if (q < 0) return q;
            fn4::note_spin(fn4::kSpinDrafterEnd, q == 1, (q == 1 ? rad_mono_ns() : s1) - s0);
        }
        RAD_TRY(rad_event_sync(conf_ev_));
        if (ahead_s_ > 0) ahead_sync_ns_ = rad_mono_ns();   /* RADIANCE_LOG_AHEAD: the gate's wait returned */
    }
    if (conf_dbg_)   /* the test source: a logit in [-3, 3] from (sequence, step, position) */
        for (int i = 0; i < block_rows_; ++i)
            for (int64_t j = 0; j < conf_pitch_; ++j) {
                uint64_t h = block_row_[(size_t)i].seq * 0x9E3779B97F4A7C15ull + (uint64_t)dconf_step_ * 0xBF58476D1CE4E5B9ull +
                             (uint64_t)j * 0x94D049BB133111EBull;
                h ^= h >> 31; h *= 0xD6E8FEB86659FD93ull; h ^= h >> 32;
                conf_host_[(int64_t)i * conf_pitch_ + j] = (float)((int)(h % 601) - 300) / 100.0f;
            }
    if (!p.cuts()) return RAD_OK;
    /* Lever FAC (DRAFTER round 189; draft_conf.h): under RADIANCE_DRAFT_FORCE_AL the policy reads the forced table's
     * logits -- the same on every row, NaN where the plane has no candidate -- so a budget spreads evenly and the
     * gate keeps what the table's conditionals clear. The tracker and every count path below are the base's. */
    const float* conf_l = conf_host_;
    if (conf_fac_ && block_steps_ > 0) {
        const int steps = (int)std::min<int64_t>(block_steps_, std::min<int64_t>(conf_pitch_, (int64_t)kFalDepths - 1));
        double m[kFalDepths] = {};
        for (int d = 1; d < kFalDepths; ++d) m[d] = (double)fal_.m[d] / 16777216.0;
        float tab[kFalDepths] = {};
        dconf::fac_logits(m, steps, tab);
        const size_t need = (size_t)block_rows_ * (size_t)conf_pitch_;
        if (conf_facl_.size() < need) conf_facl_.resize(need);
        for (int i = 0; i < block_rows_; ++i)
            for (int64_t j = 0; j < conf_pitch_; ++j) {
                const float x = conf_host_[(int64_t)i * conf_pitch_ + j];
                conf_facl_[(size_t)((int64_t)i * conf_pitch_ + j)] = std::isnan(x) || j >= steps ? x : tab[j];
            }
        conf_l = conf_facl_.data();
        ++conf_fac_n_;
    }
    if (p.mode == 3) {
        /* Lever VLV form 2 (DRAFTER round 117): floor(rows x budget10 / 10) verified drafts over the cycle's
         * rows, to the positions with the highest cumulative confidence (dconf::budget_counts); each row's
         * count replaces its window's stop (capped by the cycle's depth, Scheduler::draft_cap). */
        if (conf_k_.size() < (size_t)block_rows_) conf_k_.resize((size_t)block_rows_);
        if (conf_pn_.size() < (size_t)block_rows_) conf_pn_.resize((size_t)block_rows_);
        const int budget = (int)((int64_t)block_rows_ * p.budget10 / 10);
        /* Lever VLR (DRAFTER round 217): each row's keys x its sequence's running ratio (draft_conf.h); what the plain
         * order would have given is counted (drafts on other rows) for /stats draft_conf.conf.jreq */
        const double* scale = nullptr;
        if (conf_req_ && conf_l == conf_host_ && block_rows_ > 1) {
            if (conf_req_ids_.size() < (size_t)block_rows_) conf_req_ids_.resize((size_t)block_rows_);
            if (conf_req_scale_.size() < (size_t)block_rows_) conf_req_scale_.resize((size_t)block_rows_);
            if (conf_req_k0_.size() < (size_t)block_rows_) conf_req_k0_.resize((size_t)block_rows_);
            for (int i = 0; i < block_rows_; ++i) conf_req_ids_[(size_t)i] = block_row_[(size_t)i].seq;
            dconf::tracker().req_ratios(conf_req_ids_.data(), block_rows_, conf_req_scale_.data());
            scale = conf_req_scale_.data();
            dconf::budget_counts(conf_l, block_rows_, conf_pitch_, block_steps_, budget, conf_req_k0_.data(),
                                 conf_pn_.data());
        }
        /* Levers VLP / VLX (DRAFTER round 218; draft_conf.h): the keys (VLP's calibrated c_j(P_j), x VLR's scale) and the
         * budget (VLX's pooled threshold, capped at R - rows); the plain order's counts are counted (/stats ...conf.vl) */
        const dconf::VlMode vm = dconf::vl_mode(conf_vl_);
        if ((vm.vlp || vm.vlx) && conf_l == conf_host_ && block_steps_ > 0) {
            const size_t nk = (size_t)block_rows_ * (size_t)block_steps_;
            if (conf_keys_.size() < nk) conf_keys_.resize(nk);
            if (conf_req_k0_.size() < (size_t)block_rows_) conf_req_k0_.resize((size_t)block_rows_);
            if (!scale)
                dconf::budget_counts(conf_l, block_rows_, conf_pitch_, block_steps_, budget, conf_req_k0_.data(),
                                     conf_pn_.data());
            const double* cal = nullptr;
            if (vm.vlp) {
                const size_t nc = (size_t)block_steps_ * (size_t)dconf::Tracker::kJointBins;
                if (conf_cal_.size() < nc) conf_cal_.resize(nc);
                dconf::tracker().vlp_table(block_steps_, conf_cal_.data());
                cal = conf_cal_.data();
            }
            dconf::budget_keys(conf_l, block_rows_, conf_pitch_, block_steps_, scale, cal, conf_keys_.data());
            int b = budget;
            if (vm.vlx) {
                const int cap = vm.rows_cap > 0 ? std::max(0, vm.rows_cap - block_rows_) : block_rows_ * block_steps_;
                b = dconf::tracker().vlx_budget(conf_keys_.data(), block_rows_, block_steps_, p.budget10 / 10.0, cap, budget);
            }
            const int drafts = dconf::budget_counts_keys(conf_keys_.data(), block_rows_, block_steps_, b, conf_k_.data(),
                                                         conf_pn_.data());
            int64_t moved = 0, plain = 0;
            for (int i = 0; i < block_rows_; ++i) {
                plain += conf_req_k0_[(size_t)i];
                if (conf_k_[(size_t)i] > conf_req_k0_[(size_t)i]) moved += conf_k_[(size_t)i] - conf_req_k0_[(size_t)i];
            }
            dconf::tracker().vl_cycle(vm.vlp, vm.vlx, moved, drafts, plain);
            if (scale) dconf::tracker().req_cycle(moved);
        } else {
            dconf::budget_counts(conf_l, block_rows_, conf_pitch_, block_steps_, budget, conf_k_.data(), conf_pn_.data(),
                                 scale);
            if (scale) {
                int64_t moved = 0;
                for (int i = 0; i < block_rows_; ++i)
                    if (conf_k_[(size_t)i] > conf_req_k0_[(size_t)i]) moved += conf_k_[(size_t)i] - conf_req_k0_[(size_t)i];
                dconf::tracker().req_cycle(moved);
            }
        }
        if (conf_l != conf_host_) {
            /* the self-check, and what the drafter's own confidences would have spread (counted only) */
            ++conf_fac_budget_;
            if (!dconf::fac_even(conf_k_.data(), block_rows_)) ++conf_fac_uneven_;
            if (conf_fac_k_.size() < (size_t)block_rows_) conf_fac_k_.resize((size_t)block_rows_);
            dconf::budget_counts(conf_host_, block_rows_, conf_pitch_, block_steps_, budget, conf_fac_k_.data(),
                                 conf_pn_.data());
            if (!dconf::fac_even(conf_fac_k_.data(), block_rows_)) ++conf_fac_plane_uneven_;
        }
        for (int i = 0; i < block_rows_; ++i) {
            conf_cut_[(size_t)i] = conf_k_[(size_t)i];
            lsched().set_draft_conf(block_row_[(size_t)i].seq, conf_k_[(size_t)i], p.replace);
        }
        /* Lever MXD (DRAFTER round 225; draft_conf.h): a budget cycle whose next plan will carry a prefill verifies each row's
         * prefix with cumulative confidence >= T / 100 (up to the block) where that is longer than the budget's count; the
         * budget's count stays the row's fallback, to which the plan trims it back if it carries no prefill after all
         * (Scheduler::cap_rows) */
        if (const dconf::VlMode mv = dconf::vl_mode(conf_vl_); mv.mxd > 0 && lsched().mixed_next()) {
            dconf::Policy q;
            q.mode = 4;
            q.thr = mv.mxd / 100.0;
            int64_t n = 0, nb = 0;
            for (int i = 0; i < block_rows_; ++i) {
                const int kb = conf_k_[(size_t)i];
                const int k = std::max(kb, dconf::cum_prefix_len(conf_l + (int64_t)i * conf_pitch_, block_steps_, q));
                n += k;
                nb += kb;
                if (k == kb) continue;
                conf_cut_[(size_t)i] = k;
                lsched().set_draft_conf(block_row_[(size_t)i].seq, k, p.replace);
                lsched().set_draft_mxd(block_row_[(size_t)i].seq, kb);
            }
            ++mxd_cycles_;
            mxd_drafts_ += n;
            mxd_rows_ += block_rows_;
            mxd_budget_ += nb;
            dconf::Tracker& tr = dconf::tracker();
            tr.mxd_add(dconf::Tracker::kMxdCycles, 1);
            tr.mxd_add(dconf::Tracker::kMxdRows, block_rows_);
            tr.mxd_add(dconf::Tracker::kMxdDrafts, n);
            tr.mxd_add(dconf::Tracker::kMxdBudget, nb);
            if (mxd_cycles_ == 1 || mxd_cycles_ % 256 == 0)
                RAD_INFO("speculation: lever MXD (fn4 dspark_vl + 10^6 x %d): %lld budget cycles before a step carrying a prefill "
                         "verify each row's prefix at cumulative confidence >= %.2f -- %lld drafts over %lld rows (%.2f a row; the "
                         "budget's %lld), %lld query passes ran the whole block; this cycle %d rows x %d steps", mv.mxd,
                         (long long)mxd_cycles_, q.thr, (long long)mxd_drafts_, (long long)mxd_rows_,
                         mxd_rows_ ? (double)mxd_drafts_ / (double)mxd_rows_ : 0.0, (long long)mxd_budget_, (long long)mxd_full_,
                         block_rows_, block_steps_);
        }
        return RAD_OK;
    }
    for (int i = 0; i < block_rows_; ++i) {
        /* lever VF1 (DRAFTER round 223): mode 4 cuts at the cumulative confidence, the gate (1) at each position's */
        const int k = p.mode == 4 ? dconf::cum_prefix_len(conf_l + (int64_t)i * conf_pitch_, block_steps_, p)
                                  : dconf::prefix_len(conf_l + (int64_t)i * conf_pitch_, block_steps_, p);
        conf_cut_[(size_t)i] = k;
        lsched().set_draft_conf(block_row_[(size_t)i].seq, k, p.replace);
    }
    return RAD_OK;
}

/* ds41-acc: the step's verifies against the proposals the tracker holds (calibration, the shadow
 * tree). A verify emits its accepted drafts, then the target's own token. */
void Engine::dconf_commit(const StepPlan& plan, const StepOut& so, int step) {
    if (!conf_buf_ && !alt_buf_ && !conf_dbg_) return;
    dconf::Tracker& t = dconf::tracker();
    int32_t em[RAD_SCHED_MAX_SPEC + 1];
    for (size_t i = 0; i < plan.e.size() && i < so.accepted.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (e.is_prefill || !e.produces_token || so.first_row[i] < 0) continue;
        const int drafted = e.draft ? std::max(0, std::min<int>(e.n_spec, e.n_draft)) : 0;
        const int acc = std::max(0, std::min(so.accepted[i], drafted));
        for (int k = 0; k < acc; ++k) em[k] = e.draft[k];
        em[acc] = so.token[i];
        t.verified(e.seq, step, drafted, acc, em, acc + 1);
    }
    if ((step & 63) == 0) t.purge(step);
}

/* After commit: check the host's acceptance against the card's, which positioned the query pass
 * (a disagreement is a defect and the step is refused, as in finish_serial_drafter), move the
 * drafter's filled range, and publish each row's proposal from the slots. */
int Engine::finish_block_drafter(const StepOut& so) {
    if (!block_drafting()) return RAD_OK;
    if (block_rows_ > 0) {
        const StepPlan& plan = lsched().plan();
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& e = plan.e[i];
            if (so.first_row[i] < 0) continue;
            const StepSlot& S = slots_host_[e.card];   /* in range: the builder refuses others */
            if (S.acc != so.accepted[i] || S.tok[0] != so.token[i]) {
                RAD_ERR("drafter '%s': the card accepted %d draft(s) ending in token %d for "
                        "sequence %llu and the host %d ending in %d; the query pass ran from the "
                        "card's", drafter_.name, S.acc, S.tok[0], (unsigned long long)e.seq,
                        so.accepted[i], so.token[i]);
                lsched().block_end();
                return RAD_E_STATE;
            }
        }
    }
    lsched().block_end();
    if (block_rows_ <= 0) return RAD_OK;
    /* The gate, where no step was issued ahead to apply it (the planes landed with the slots). */
    RAD_TRY(conf_gate());

    Rank& r0 = *ranks_[0];
    const int steps = block_steps_;
    draft_out_.assign((size_t)block_rows_ * (size_t)steps, 0);
    for (int i = 0; i < block_rows_; ++i) {
        const StepSlot& S = slots_host_[block_row_[(size_t)i].card];
        for (int j = 0; j < steps; ++j)
            draft_out_[(size_t)i * (size_t)steps + (size_t)j] = S.tok[1 + j];
    }
    /* -v: what each block pass proposed, a line a sequence, so two runs can be compared draft by
     * draft where acceptance alone cannot tell them apart (a drafter whose context is wrong still
     * drafts, and its rejected drafts change no token). */
    const bool show = (int)log_level() >= (int)Log::Debug;
    for (int i = 0; i < block_rows_; ++i) {
        const int32_t* d = &draft_out_[(size_t)i * (size_t)steps];
        if (show) {
            std::string t;
            for (int j = 0; j < steps; ++j) t += fmt(" %d", (int)d[j]);
            RAD_DEBUG("drafter '%s': sequence %llu proposes%s", drafter_.name,
                      (unsigned long long)block_row_[(size_t)i].seq, t.c_str());
        }
        /* As in finish_serial_drafter: the step issued ahead only carries a request whose answer
         * is fixed (Scheduler::step_next_locked), so this agrees with the count it verifies. A
         * tree's parents come from the same slot, as ADV_BTAKE took them. */
        if (!r0.sampler.allows_speculation(block_row_[(size_t)i].seq)) continue;
        const uint64_t seq = block_row_[(size_t)i].seq;
        const StepSlot& S = slots_host_[block_row_[(size_t)i].card];
        /* ds41-acc: the confidence gate's count, as the step issued ahead was built with it. */
        const int cut = i < (int)conf_cut_.size() ? conf_cut_[(size_t)i] : -1;
        const int n_pub = cut >= 0 ? std::min(steps, cut) : steps;
        const int rc = lsched().set_draft(seq, d, n_pub, tree_ ? S.par : nullptr);
        if (conf_val_ || alt_on_)
            dconf::tracker().proposed(seq, dconf_step_,
                                      conf_val_ ? conf_host_ + (int64_t)i * conf_pitch_ : nullptr, steps,
                                      alt_on_ ? alt_host_ + (int64_t)i * n_alt_ * alt_pitch_ : nullptr,
                                      (int)n_alt_, (int)alt_pitch_, cut);
        if (couple_cycle_) {
            RAD_TRY(bind_couple(seq, i, steps, rc == RAD_OK, block_row_[(size_t)i].card));
        } else if (mtp_couple_) {
            /* Lever SD at draft_sample 0: no state of an earlier cycle stays bound to this proposal. */
            for (auto& rk : ranks_) {
                const int st = rk->sampler.set_mtp_couple(seq, nullptr, 0);
                if (st < 0 && st != RAD_E_NOTFOUND) return st;
            }
        }
    }
    couple_note();
    return RAD_OK;
}

}  /* namespace rad */
