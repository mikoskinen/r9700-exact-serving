/* lanes.cpp -- tp8 S5: a two-node pipeline's lanes (lanes.h): the set, the routing of requests, and
 * the scheduler's cross-lane halves (a newcomer's chunk split into one piece a lane). */
#include "lanes.h"
#include "runtime/fn4_switch.h"   /* tp8 loop P58: fn4 pp_cold_bg */

#include "server/sink.h"

#include <algorithm>
#include <tuple>   /* tp8 loop PREFILL round 97: lbp_pull's LBO order */
#include <iterator>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace rad {

namespace {
int64_t mono_us() {
    return (int64_t)std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  /* namespace */

int64_t LaneSet::mono_now_us() { return mono_us(); }   /* tp8 loop D146b */

/* ================================================================== the set */
void LaneSet::init(std::vector<Scheduler*> lanes) {
    lanes_ = std::move(lanes);
    mu_ = lanes_.empty() ? nullptr : &lanes_[0]->mu_;
    inbox_.assign(lanes_.size(), {});
    lent_to_.assign(lanes_.size(), 0);   /* tp8 loop D137 */
    bgt0_.assign(lanes_.size(), 0);   /* tp8 loop P23b */
    inbox_t0_.assign(lanes_.size(), 0);   /* tp8 loop D146b */
    bgh_held_.assign(lanes_.size(), 0);
    bgrows_.assign(lanes_.size(), 0);
    order_.clear();
    const char* rr = std::getenv("RADIANCE_PP_PICK");
    pick_rr_ = rr && !std::strcmp(rr, "rr");
    const char* on = std::getenv("RADIANCE_PP_SPLIT");
    split_on_ = !(on && !std::strcmp(on, "0"));
    const char* sp = std::getenv("RADIANCE_PP_SPAN");
    span_on_ = !(sp && !std::strcmp(sp, "0"));
    if (const char* st = std::getenv("RADIANCE_PP_SPAN_TAIL"); st && *st) {
        char* end = nullptr;
        const long long v = std::strtoll(st, &end, 10);
        span_tail_ = end && !*end && v > 0 ? (int64_t)v : 0;
    }
    if (const char* ss = std::getenv("RADIANCE_PP_SPAN_SHORT"); ss && *ss) {
        char* end = nullptr;
        const long long v = std::strtoll(ss, &end, 10);
        span_short_ = end && !*end && v > 0 ? (int64_t)v : 0;
    }
    if (const char* sf = std::getenv("RADIANCE_PP_SPAN_FIRST"); sf && *sf) {   /* tp8 loop P34 */
        char* end = nullptr;
        const long long v = std::strtoll(sf, &end, 10);
        span_first_ = end && !*end && v > 0 ? (int64_t)v : 0;
    }
    const char* si = std::getenv("RADIANCE_PP_SPAN_INNER");
    span_inner_ = si && !std::strcmp(si, "1");
    const char* lb = std::getenv("RADIANCE_PP_LEND_BUSY");
    lend_busy_ = !(lb && !std::strcmp(lb, "0"));
    const char* lm = std::getenv("RADIANCE_PP_LEND_MIXED");
    lend_mixed_ = lm && !std::strcmp(lm, "1") ? 1 : lm && !std::strcmp(lm, "2") ? 2 : 0;
    bg_ = bg_env();
    bg_rows_n_ = bg_rows_env();   /* tp8 loop D47 */
    lane_rows_m_ = lane_rows_env();   /* tp8 loop D47b */
    /* PRB track 29.11. lever LLP-H (RADIANCE_PP_LONG_LANE=L[,M]): a decode lane, with lanes; named once with every lane's row bound */
    long_lane_ = -1;
    long_m_ = 16384;
    if (int ll = -1; long_lane_env(&ll, &long_m_)) {
        if (lanes_.size() > 1 && ll >= 0 && ll < decode_n()) {
            long_lane_ = ll;
            std::string b;
            for (size_t l = 0; l < lanes_.size(); ++l) b += fmt("%s%zu: %lld", l ? ", " : "", l, (long long)row_tokens((int)l));
            RAD_INFO("lanes: RADIANCE_PP_LONG_LANE=%d,%lld (PRB track 29.11., lever LLP-H) -- a request whose prompt + min(max_tokens, %lld) "
                     "passes the row bound of the lane the load picks goes to lane %d when that lane's is larger; WST moves no request to "
                     "a lane its rows pass, and a decode lane's lend walk lends no piece past a capped borrower's bound (it stays home); "
                     "row bounds (tokens, lever SBT / LLP-T): %s", long_lane_, (long long)long_m_, (long long)long_m_, long_lane_, b.c_str());
        } else {
            RAD_WARN("lanes: RADIANCE_PP_LONG_LANE=%d (lever LLP-H) names no decode lane of %zu lane(s) (%d BG): off", ll, lanes_.size(), bg_n());
        }
    } else if (const char* v = std::getenv("RADIANCE_PP_LONG_LANE"); v && *v) {
        RAD_WARN("lanes: RADIANCE_PP_LONG_LANE='%s' (lever LLP-H) is not L or L,M (M > 0 tokens): off", v);
    }
    const char* bs = std::getenv("RADIANCE_PP_BG_SPLIT");
    bg_split_ = bs && !std::strcmp(bs, "1") ? 1 : bs && !std::strcmp(bs, "2") ? 2 : 0;   /* 2: tp8 loop D62 */
    if (const char* bh = std::getenv("RADIANCE_PP_BG_HOLD_MS"); bh && *bh) {
        char* end = nullptr;
        const long long v = std::strtoll(bh, &end, 10);
        bg_hold_ms_ = end && !*end && v > 0 && v <= 60000 ? (int64_t)v : 0;
    }
    if (const char* br = std::getenv("RADIANCE_PP_BG_ROOM"); br && *br) {   /* tp8 loop P23 */
        char* end = nullptr;
        const long long v = std::strtoll(br, &end, 10);
        /* tp8 loop D146 (lever BGC): + 1048576 x K (K 1 .. 8) on the rows (0 or 256 .. 65536) */
        /* D146b (lever BGH): + 16777216 x H (H 1 .. 20, with K >= 1); D178 (lever BGL): + 536870912 x L (L 1 .. 3, with H >= 1) */
        const long long rows = v % kBgCoalUnit, k = (v % kBgHoldUnit) / kBgCoalUnit, h = (v % kBgLoadUnit) / kBgHoldUnit,
                        l = v / kBgLoadUnit;
        const bool ok = end && !*end && v > 0 && (rows == 0 || (rows >= 256 && rows <= 65536)) && k >= 0 && k <= 8 && (rows || k) &&
                        h >= 0 && h <= 20 && (h == 0 || k >= 1) && l >= 0 && l <= 3 && (l == 0 || h >= 1);
        bg_room_ = ok ? (int64_t)rows : 0;
        bg_coal_ = ok ? (int)k : 0;
        bg_hold_c_ = ok ? (int)h : 0;
        bg_hold_load_ = ok ? (int)l : 0;
    }
    if (const char* bj = std::getenv("RADIANCE_PP_BG_JOIN_MS"); bj && *bj) {   /* tp8 loop P23b */
        char* end = nullptr;
        const long long v = std::strtoll(bj, &end, 10);
        bg_join_ms_ = end && !*end && v > 0 && v <= 60000 ? (int64_t)v : 0;
    }
    if (const char* m = std::getenv("RADIANCE_PP_SPLIT_MIN"); m && *m) {
        const long long v = std::strtoll(m, nullptr, 10);
        if (v > 0) split_min_ = (int64_t)v;
    }
    if (const char* lh = std::getenv("RADIANCE_PP_LONG_BG_HOLD_MS"); lh && *lh) {   /* tp8 loop P59b */
        char* end = nullptr;
        const long long v = std::strtoll(lh, &end, 10);
        set_long_hold_ms(end && !*end ? (int64_t)v : -1);
    }
    /* tp8 loop P59b (lever LBG): the start value of fn4 pp_long_bg, named once (the leader's lanes; a lone lane plans nothing here) */
    if (lanes_.size() > 1 && std::getenv("RADIANCE_PP_LONG_BG") && fn4::pp_long_bg() > 0) {
        if (bg_lane() >= 0)
            RAD_INFO("lanes: RADIANCE_PP_LONG_BG=%d (tp8 loop P59b, lever LBG; fn4 pp_long_bg) -- a decode lane's chunk of a prompt that "
                     "continues past it, beside the lane's decode rows, goes as interval-grid pieces to the first %d BG lane(s) that are "
                     "idle (held while none is idle: while pieces of it are in flight, else up to %lld ms, RADIANCE_PP_LONG_BG_HOLD_MS); "
                     "the home's step keeps its decode rows alone%s%s%s%s", fn4::pp_long_bg(), std::min(fn4::long_bg_lanes(fn4::pp_long_bg()), bg_),
                     (long long)long_hold_ms_,
                     fn4::long_bg_lbt(fn4::pp_long_bg()) ? "; + 16 (tp8 loop R79, LBT): also while a lane's --prefill-interleave hold runs, a "
                                                           "running prompt's next chunk is planned for the idle BG lanes only (lent, or left "
                                                           "out: never home)" : "",
                     fn4::long_bg_lbn(fn4::pp_long_bg()) ? "; + 32 (tp8 loop R79, LBN): no time hold -- with no idle BG lane and nothing "
                                                           "of it in flight the chunk runs home at once" : "",
                     !fn4::long_bg_lbw(fn4::pp_long_bg()) ? ""
                     : bg_room() == 0 ? "; + 64 (tp8 loop P79b, LBW): an idle BG lane's piece is the span piece an idle engine plans there "
                                        "(wider than the shared budget: that BG step's one sequence)"
                                      : "; + 64 (tp8 loop P79b, LBW) acts as 0: RADIANCE_PP_BG_ROOM is raised (newcomers join a busy BG "
                                        "inbox), so the pieces stay no-span",
                     fn4::long_bg_lba_rows(fn4::pp_long_bg()) > 0
                         ? fmt("; + 128 x %d (tp8 loop P86, LBA): LBG's walk runs before the admission walk, and a walk stopped at a head "
                               "refused for budget goes on for fresh whole rests of <= %d rows on the rows it took out%s",
                               fn4::long_bg_lba_k(fn4::pp_long_bg()), fn4::long_bg_lba_rows(fn4::pp_long_bg()),
                               fn4::long_bg_hxp(fn4::pp_long_bg())
                                   ? "; + 4096 (tp8 loop P107, HXP): a time hold's expiry stands for the rest of its plan (LBA's second "
                                     "walk runs the chunk home instead of opening a fresh window)"
                                   : "").c_str()
                     : fn4::long_bg_hxp(fn4::pp_long_bg())
                         ? "; + 4096 (tp8 loop P107, HXP): a time hold's expiry stands for the rest of its plan (one walk a plan "
                           "without LBA: nothing changes)"
                         : "");
        if (bg_lane() >= 0 && fn4::long_bg_bgn(fn4::pp_long_bg()))   /* tp8 loop D137 (lever BGN) */
            RAD_INFO("lanes: RADIANCE_PP_LONG_BG=%d: + 16384 (tp8 loop D137, BGN) -- the first %d of the %d BG lane(s) are the only ones any "
                     "lend path uses (a newcomer's whole / M8 lend, a lone cold prompt's chunks, M5b, LBG / LBT / LBP); the BG lanes from "
                     "lane %d on take no work", fn4::pp_long_bg(), std::min(fn4::long_bg_lanes(fn4::pp_long_bg()), bg_), bg_,
                     bg_lane() + std::min(fn4::long_bg_lanes(fn4::pp_long_bg()), bg_));
        if (bg_lane() >= 0 && fn4::long_bg_crl(fn4::pp_long_bg()))   /* tp8 loop D129 (lever CRL) */
            RAD_INFO("lanes: RADIANCE_PP_LONG_BG=%d: + 8192 (tp8 loop D129, CRL) -- a PSK-CR cone replay's chunk beside decode rows goes "
                     "through LBG's walk too: its pieces the cold run's grid chunks up to the replay's end, each a replay chunk while it "
                     "starts below that end, the one snapshot at the end", fn4::pp_long_bg());
        if (bg_lane() >= 0 && fn4::long_bg_hrb(fn4::pp_long_bg()))   /* tp8 loop P107b (lever HRB) */
            RAD_INFO("lanes: RADIANCE_PP_LONG_BG=%d: %s (tp8 loop P107b, HRB) -- the rows of the chunks LBA's early walk %s go back to the "
                     "step's budget before the admission walk and stop counting as the plan's prefill", fn4::pp_long_bg(),
                     fn4::long_bg_hrb(fn4::pp_long_bg()) == 3 ? "+ 32768 + 65536" : fn4::long_bg_hrb(fn4::pp_long_bg()) == 1 ? "+ 32768" : "+ 65536",
                     fn4::long_bg_hrb(fn4::pp_long_bg()) == 3 ? "held for a BG lane or lent to one"
                     : fn4::long_bg_hrb(fn4::pp_long_bg()) == 1 ? "held for a BG lane" : "lent to a BG lane");
        else if (bg_lane() >= 0 && (fn4::pp_long_bg() & (32768 | 65536)))
            RAD_WARN("lanes: RADIANCE_PP_LONG_BG=%d: + 32768 / + 65536 (tp8 loop P107b, HRB) act with LBA only (+ 128 x k): nothing changes",
                     fn4::pp_long_bg());
        if (bg_lane() < 0)
            RAD_WARN("lanes: RADIANCE_PP_LONG_BG=%d (tp8 loop P59b) without BG lanes (RADIANCE_PP_BG_LANE): nothing to lend to, a long "
                     "prompt's chunks run as before", fn4::pp_long_bg());
    }
    /* tp8 loop P67 (lever RBG): the start value of fn4 pp_bg_restore, named once */
    if (lanes_.size() > 1 && std::getenv("RADIANCE_PP_BG_RESTORE") && fn4::pp_bg_restore() > 0) {
        if (bg_lane() >= 0)
            RAD_INFO("lanes: RADIANCE_PP_BG_RESTORE=%d (tp8 loop P67, lever RBG; fn4 pp_bg_restore) -- a follow-up turn beside a decode lane's "
                     "rows (a prefix hit restoring a snapshot) goes to a BG lane with its restore: its whole rest as M8 lends a newcomer, the "
                     "first piece of a longer rest under fn4 pp_long_bg; the snapshot stays pinned in the prefix cache until that piece commits%s",
                     fn4::pp_bg_restore(),
                     fn4::pp_bg_restore() >= 2 ? "; 2 (tp8 loop P77, lever RBH): a restore no BG lane takes now is HELD for one (its snapshot "
                                                 "pinned across the hold, up to RADIANCE_PP_LONG_BG_HOLD_MS) instead of a home MIXED chunk" : "");
        else
            RAD_WARN("lanes: RADIANCE_PP_BG_RESTORE=1 (tp8 loop P67) without BG lanes (RADIANCE_PP_BG_LANE): nothing to lend to, a follow-up "
                     "turn's restore runs home as before");
    }
}

int LaneSet::bg_env() {
    const char* v = std::getenv("RADIANCE_PP_BG_LANE");
    if (!v || !*v) return 0;
    char* end = nullptr;
    const long k = std::strtol(v, &end, 10);
    return end && !*end && k > 0 && k <= 7 ? (int)k : 0;   /* tp8 loop D125: 1 .. 7 (RAD_PP_MAX_LANES 8 - 1; was 1 .. 3); < --pp-lanes */
}

int64_t LaneSet::bg_rows_env() {   /* tp8 loop D47 */
    const char* v = std::getenv("RADIANCE_PP_BG_ROWS");
    if (!v || !*v) return 0;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    return end && !*end && n >= 1 && n <= 256 ? (int64_t)n : 0;
}

bool LaneSet::lane0_rows_env() {   /* VRAM audit 26.11. */
    const char* v = std::getenv("RADIANCE_PP_LANE0_ROWS");
    return v && v[0] == '1' && v[1] == 0 && lane_rows_env() > 0;
}

int64_t LaneSet::lane_rows_env() {   /* tp8 loop D47b */
    const char* v = std::getenv("RADIANCE_PP_LANE_ROWS");
    if (!v || !*v) return 0;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    return end && !*end && n >= 1 && n <= 256 ? (int64_t)n : 0;
}

/* tp8 loop P65 (lanes.h wait_scan_locked): the wait at the scheduler's stamps, then lever WST. */
int LaneSet::wait_scan_locked(int lane, int d) {
    const int nd = decode_n();
    if (lanes_.size() <= 1 || lane < 0 || lane >= nd || merged_to() >= 0) return 0;
    Scheduler& me = *lanes_[(size_t)lane];
    const int64_t now = std::max<int64_t>(mono_us(), 1);
    auto at = [](Scheduler& s, int32_t slot) -> SchedReq* {
        return slot >= 0 && (size_t)slot < s.reqs_.size() ? s.reqs_[(size_t)slot].get() : nullptr;
    };
    for (int l = 0; l < nd; ++l) {
        Scheduler& L = *lanes_[(size_t)l];
        for (int32_t slot : L.waiting_) {
            SchedReq* q = at(L, slot);
            if (!q || !q->req || q->admitted_us) continue;
            if (!q->lst.adm_any_us) {
                q->lst.adm_any_us = now;
                q->lst.adm_any_lane = (int16_t)lane;
            }
            if (l == lane) {
                if (!q->lst.adm_home_us) q->lst.adm_home_us = now;
                ++q->lst.adm_plans;
            }
        }
    }
    if (d <= 0) return 0;
    /* tp8 loop P76 (lever WSH): d = D + 256 also takes requests their lane's --prefill-interleave hold keeps out; the bound is D */
    const bool wsh = (d & 256) != 0;
    /* tp8 loop P80 (lever WSL): d + 512 -- the bound also shrinks with the two lanes' live total: D_eff = min(D, (a + b) / 4) */
    const bool wsl = (d & 512) != 0;
    d &= 255;
    if (d <= 0) return 0;
    /* a lane in a --prefill-interleave hold: its next plan admits nothing (Scheduler::step: interleave_left_ > 0 while decoding) */
    auto holding = [](const Scheduler& s) { return s.il_now_ != 0 && s.interleave_left_ > 0; };
    const bool me_holds = holding(me);
    /* the cards this lane can still give: its free cards less its own waiting requests that hold none */
    int64_t free = (int64_t)me.free_cards_.size();
    for (int32_t slot : me.waiting_)
        if (const SchedReq* q = at(me, slot); q && q->req && q->card < 0) --free;
    auto live = [](const Scheduler& s) { return (int64_t)(s.running_.size() + s.waiting_.size()); };
    int moved = 0;
    std::vector<int32_t> cand;
    std::vector<char> cand_held;
    for (int l = 0; l < nd; ++l) {
        if (l == lane) continue;
        Scheduler& A = *lanes_[(size_t)l];
        cand.clear();
        cand_held.clear();
        const bool a_holds = wsh && holding(A);
        for (int32_t slot : A.waiting_) {
            const SchedReq* q = at(A, slot);
            if (!q || !q->req) continue;
            const Request& r = *q->req;
            /* tp8 loop P76 (lever WSH): HELD-ONLY -- every plan of its lane since its arrival held under --prefill-interleave (no walk:
             * nothing looked up, reserved or asked for it -- adm_asked false), that lane still holding, never taken by WST before */
            const bool held_only = a_holds && q->lst.adm_plans > 0 && !q->lst.adm_asked && q->lst.wst_from < 0 &&
                                   (int32_t)q->lst.adm_why[Scheduler::kAwHold] >= q->lst.adm_plans;
            /* FRESH: no plan of its lane since its arrival (nothing looked up, reserved, held or asked for it), never admitted, a
             * plain prompt (no embedding, media or scored rows), no card, nothing of it anywhere else */
            if (q->admitted_us || (q->lst.adm_plans > 0 && !held_only) || r.state != ReqState::Waiting || r.n_computed != 0 || r.embed ||
                r.media || r.token_scores || q->card >= 0 || q->ckpt_src >= 0 || unmovable_locked(A, *q) >= 0)
                continue;
            if (held_only && me_holds) { ++wst_held_hold_; continue; }   /* this lane would hold it too */
            cand.push_back(slot);
            cand_held.push_back(held_only ? 1 : 0);
        }
        for (size_t ci = 0; ci < cand.size(); ++ci) {
            const int32_t slot = cand[ci];
            if (free <= 0) { ++wst_card_; continue; }
            /* PRB track 29.11. lever LLP-H: never to a lane whose row bound its reach passes (it stays where pick() homed it) */
            if (long_lane_ >= 0) {
                const SchedReq* lq = at(A, slot);
                if (lq && lq->req && llp_reach(*lq->req) > row_tokens(lane) && row_tokens(lane) < row_tokens(l)) { ++llp_wst_; continue; }
            }
            if (live(me) + 1 - (live(A) - 1) > (int64_t)d) { ++wst_bound_; continue; }
            if (wsl && live(me) + 1 - (live(A) - 1) > (live(me) + live(A)) / 4) { ++wsl_bound_; continue; }   /* tp8 loop P80 */
            SchedReq* q = at(A, slot);
            const uint64_t id = q->req->id;
            q->lst.wst_from = (int16_t)l;
            if (cand_held[ci]) {   /* tp8 loop P76: the hold plans it waited through on lane l */
                q->lst.wst_held = (int16_t)std::min<int32_t>(q->lst.adm_plans, INT16_MAX);
                ++wst_held_;
            }
            move_locked(A, slot, me);
            /* in this lane's queue order from here (its arrival counter), and this plan is the first of its lane it waits through */
            if (auto it = me.by_id_.find(id); it != me.by_id_.end()) {
                SchedReq& m = *me.reqs_[(size_t)it->second];
                Scheduler::queue_erase(me.waiting_, it->second);
                m.arrival = ++me.arrival_;
                me.queue_insert(me.waiting_, it->second);
                m.lst.adm_home_us = now;
                m.lst.adm_plans = 1;
                /* tp8 loop P68: its whys count this lane's plans from here (another lane's walk tag means nothing here) */
                for (int16_t& k : m.lst.adm_why) k = 0;
                m.lst.adm_tag = 0;
            }
            ++moved;
            ++wst_n_;
            --free;
        }
    }
    return moved;
}

bool LaneSet::long_lane_env(int* lane, int64_t* m) {   /* PRB track 29.11. lever LLP-H */
    const char* v = std::getenv("RADIANCE_PP_LONG_LANE");
    if (!v || !*v) return false;
    char* end = nullptr;
    const long l = std::strtol(v, &end, 10);
    if (end == v || l < 0 || l > 7) return false;
    int64_t mm = 16384;
    if (*end == ',') {
        const char* p = end + 1;
        const long long x = std::strtoll(p, &end, 10);
        if (end == p || x <= 0) return false;
        mm = (int64_t)x;
    }
    if (*end) return false;
    *lane = (int)l;
    *m = mm;
    return true;
}

int64_t LaneSet::row_tokens(int l) const {
    return l >= 0 && l < (int)lanes_.size() && lanes_[(size_t)l] ? lanes_[(size_t)l]->builder_.bt_row_tokens() : 0;
}

int LaneSet::pick(int64_t reach) const {
    if (lanes_.size() <= 1) return 0;
    std::lock_guard<std::mutex> lk(*mu_);
    struct Load { int64_t live = 0, drafted = 0, free_cards = 0; };
    /* tp8 dev M8: the BG lane takes no request of its own */
    const size_t nl = lanes_.size() - (size_t)bg_n();
    if (nl <= 1) return 0;
    /* tp8 MERGE: while merged every new request goes to the merged lane (one that lands in a parked lane between this pick and
     * its add is moved at the merged lane's next plan) */
    if (const int m = merged_to(); m >= 0 && (size_t)m < nl) return m;
    std::vector<Load> ld(nl);
    for (size_t l = 0; l < nl; ++l) {
        const Scheduler& s = *lanes_[l];
        ld[l].live = (int64_t)s.running_.size() + (int64_t)s.waiting_.size();
        for (int32_t slot : s.running_) ld[l].drafted += s.reqs_[(size_t)slot]->n_draft;
        ld[l].free_cards = (int64_t)s.free_cards_.size();
    }
    auto better = [&](size_t a, size_t b) {   /* a strictly better than b */
        if (ld[a].live != ld[b].live) return ld[a].live < ld[b].live;
        if (ld[a].drafted != ld[b].drafted) return ld[a].drafted < ld[b].drafted;
        return ld[a].free_cards > ld[b].free_cards;
    };
    size_t best = 0;
    for (size_t l = 1; l < nl; ++l)
        if (better(l, best)) best = l;
    /* RADIANCE_PP_PICK=rr: equally loaded lanes take new requests in turn (a request alone on an idle
     * engine goes to lane 0, 1, 2, ... in turn), so an identity run of requests one at a time covers
     * every lane. Default: the lowest index. */
    if (pick_rr_) {
        std::vector<size_t> tie;
        for (size_t l = 0; l < nl; ++l)
            if (!better(best, l) && !better(l, best)) tie.push_back(l);
        best = tie[(size_t)(rr_.fetch_add(1, std::memory_order_relaxed) % (uint64_t)tie.size())];
    }
    /* PRB track 29.11. lever LLP-H: a request past the picked lane's row bound to the long lane, when that holds more */
    if (long_lane_ >= 0 && reach > 0 && (size_t)long_lane_ < nl && (size_t)long_lane_ != best &&
        reach > row_tokens((int)best) && row_tokens(long_lane_) > row_tokens((int)best)) {
        ++llp_picked_;
        return long_lane_;
    }
    return (int)best;
}

Scheduler* LaneSet::owner(uint64_t id) const {
    if (lanes_.empty()) return nullptr;
    std::lock_guard<std::mutex> lk(*mu_);
    for (Scheduler* s : lanes_)
        if (s->by_id_.count(id)) return s;
    return nullptr;
}

/* ================================================================== tp8 MERGE (lanes.h) */
int LaneSet::unmovable_locked(const Scheduler& s, const SchedReq& q) const {
    if (!q.req || q.pending_free || q.reap_pending) return 2;
    if (q.lent > 0 || q.lent_pending > 0 || q.lent_hold || q.lent_next >= 0) return 0;   /* a piece of it runs or waits elsewhere */
    if (q.entry >= 0 || q.entry_next >= 0) return 2;                                   /* in a step of its lane */
    if (!q.ctx_kept.empty()) return 1;                                                 /* kept rows in its lane's ring region */
    (void)s;
    return -1;
}

void LaneSet::move_locked(Scheduler& src, int32_t slot, Scheduler& dst) {
    std::unique_ptr<SchedReq> up = std::move(src.reqs_[(size_t)slot]);
    src.reqs_[(size_t)slot] = std::make_unique<SchedReq>();   /* the source slot as a released one (add_locked reuses it) */
    const uint64_t id = up->req->id;
    const bool run = std::find(src.running_.begin(), src.running_.end(), slot) != src.running_.end();
    Scheduler::queue_erase(src.running_, slot);
    Scheduler::queue_erase(src.waiting_, slot);
    src.by_id_.erase(id);
    src.free_slots_.push_back(slot);
    int32_t ns;
    if (!dst.free_slots_.empty()) { ns = dst.free_slots_.back(); dst.free_slots_.pop_back(); }
    else { ns = (int32_t)dst.reqs_.size(); dst.reqs_.emplace_back(); }
    up->slot = ns;
    dst.reqs_[(size_t)ns] = std::move(up);
    dst.by_id_[id] = ns;
    dst.queue_insert(run ? dst.running_ : dst.waiting_, ns);
}

LaneSet::MoveCounts LaneSet::merge_into(int to) {
    MoveCounts mc;
    if (lanes_.size() <= 1 || to < 0 || to >= decode_n()) return mc;
    std::lock_guard<std::mutex> lk(*mu_);
    Scheduler& d = *lanes_[(size_t)to];
    merged_to_.store(to, std::memory_order_release);
    d.draft_.set_merged(true);
    if (d.step_open_ || d.next_open_) { ++mc.busy; return mc; }
    std::vector<int32_t> slots;
    for (int l = 0; l < decode_n(); ++l) {
        if (l == to) continue;
        Scheduler& s = *lanes_[(size_t)l];
        s.draft_.set_merged(false);
        if (s.running_.empty() && s.waiting_.empty() && s.free_cards_.empty()) continue;
        if (s.step_open_ || s.next_open_) { ++mc.busy; continue; }
        slots.assign(s.running_.begin(), s.running_.end());
        slots.insert(slots.end(), s.waiting_.begin(), s.waiting_.end());
        for (int32_t slot : slots) {
            const SchedReq* q = slot >= 0 && (size_t)slot < s.reqs_.size() ? s.reqs_[(size_t)slot].get() : nullptr;
            const int w = q ? unmovable_locked(s, *q) : 2;
            if (w == 0) { ++mc.lent; continue; }
            if (w == 1) { ++mc.ctx; continue; }
            if (w >= 2) { ++mc.other; continue; }
            move_locked(s, slot, d);
            ++mc.moved;
        }
        for (int32_t c : s.free_cards_) d.free_cards_.push_back(c);
        mc.cards += (int64_t)s.free_cards_.size();
        s.free_cards_.clear();
    }
    return mc;
}

LaneSet::MoveCounts LaneSet::split_from(int from) {
    MoveCounts mc;
    if (lanes_.size() <= 1 || from < 0 || from >= decode_n()) return mc;
    std::lock_guard<std::mutex> lk(*mu_);
    merged_to_.store(-1, std::memory_order_release);
    const int nd = decode_n();
    for (int l = 0; l < nd; ++l) lanes_[(size_t)l]->draft_.set_merged(false);
    Scheduler& f = *lanes_[(size_t)from];
    if (nd <= 1) return mc;
    if (f.step_open_ || f.next_open_) { ++mc.busy; return mc; }
    for (int l = 0; l < nd; ++l)
        if (l != from && (lanes_[(size_t)l]->step_open_ || lanes_[(size_t)l]->next_open_)) { ++mc.busy; return mc; }
    /* live requests a lane, the target counts (the remainder to the lowest lanes) */
    std::vector<int64_t> live((size_t)nd), want((size_t)nd);
    int64_t total = 0;
    for (int l = 0; l < nd; ++l) {
        live[(size_t)l] = (int64_t)(lanes_[(size_t)l]->running_.size() + lanes_[(size_t)l]->waiting_.size());
        total += live[(size_t)l];
    }
    for (int l = 0; l < nd; ++l) want[(size_t)l] = total / nd + (l < total % nd ? 1 : 0);
    auto neediest = [&]() {
        int best = -1;
        int64_t gap = 0;
        for (int l = 0; l < nd; ++l)
            if (l != from && want[(size_t)l] - live[(size_t)l] > gap) { gap = want[(size_t)l] - live[(size_t)l]; best = l; }
        return best;
    };
    std::vector<int32_t> slots(f.running_.begin(), f.running_.end());
    slots.insert(slots.end(), f.waiting_.begin(), f.waiting_.end());
    /* pass 0: every other request in the running order (old and new sequences in both lanes); pass 1: what still lacks */
    for (int pass = 0; pass < 2; ++pass)
        for (size_t k = 0; k < slots.size(); ++k) {
            if (pass == 0 && (k % (size_t)nd) == 0) continue;
            const int32_t slot = slots[k];
            if (slot < 0 || (size_t)slot >= f.reqs_.size() || !f.reqs_[(size_t)slot] || !f.reqs_[(size_t)slot]->req) continue;
            if (f.by_id_.count(f.reqs_[(size_t)slot]->req->id) == 0) continue;   /* moved in pass 0 (its struct was replaced) */
            const int to = neediest();
            if (to < 0) break;
            const int w = unmovable_locked(f, *f.reqs_[(size_t)slot]);
            if (w >= 0) {
                if (pass == 1) ++(w == 0 ? mc.lent : w == 1 ? mc.ctx : mc.other);
                continue;
            }
            move_locked(f, slot, *lanes_[(size_t)to]);
            --live[(size_t)from];
            ++live[(size_t)to];
            ++mc.moved;
        }
    /* cards: every decode lane's capacity (held + free) back to an even share of all the decode lanes hold */
    std::vector<int64_t> cap((size_t)nd);
    int64_t cards = 0;
    for (int l = 0; l < nd; ++l) {
        const Scheduler& s = *lanes_[(size_t)l];
        int64_t held = 0;
        for (const auto& up : s.reqs_)
            if (up && up->req && up->card >= 0) ++held;
        cap[(size_t)l] = held + (int64_t)s.free_cards_.size();
        cards += cap[(size_t)l];
    }
    for (int l = 0; l < nd; ++l) {
        if (l == from) continue;
        const int64_t share = cards / nd + (l < cards % nd ? 1 : 0);
        Scheduler& s = *lanes_[(size_t)l];
        while (cap[(size_t)l] < share && !f.free_cards_.empty()) {
            s.free_cards_.push_back(f.free_cards_.back());
            f.free_cards_.pop_back();
            ++cap[(size_t)l];
            --cap[(size_t)from];
            ++mc.cards;
        }
    }
    return mc;
}

int64_t LaneSet::parked_live() const {
    if (merged_to() < 0) return 0;
    std::lock_guard<std::mutex> lk(*mu_);
    int64_t n = 0;
    for (int l = 0; l < decode_n(); ++l)
        if (parked(l)) n += (int64_t)(lanes_[(size_t)l]->running_.size() + lanes_[(size_t)l]->waiting_.size());
    return n;
}

int64_t LaneSet::live(int l) const {
    if (l < 0 || l >= (int)lanes_.size()) return 0;
    std::lock_guard<std::mutex> lk(*mu_);
    return (int64_t)(lanes_[(size_t)l]->running_.size() + lanes_[(size_t)l]->waiting_.size());
}

int64_t LaneSet::held_now() const {
    if (lanes_.size() <= 1 || bg_lane() < 0) return 0;
    std::lock_guard<std::mutex> lk(*mu_);
    int64_t n = 0;
    for (int l = 0; l < decode_n(); ++l) {
        const Scheduler& s = *lanes_[(size_t)l];
        for (int32_t slot : s.running_) {
            const SchedReq* q = slot >= 0 && (size_t)slot < s.reqs_.size() ? s.reqs_[(size_t)slot].get() : nullptr;
            if (q && q->req && q->bg_hold_us > 0) ++n;
        }
    }
    return n;
}

bool LaneSet::prefill_pending(int l) const {
    if (l < 0 || l >= (int)lanes_.size()) return false;
    std::lock_guard<std::mutex> lk(*mu_);
    const Scheduler& s = *lanes_[(size_t)l];
    if (!s.waiting_.empty()) return true;
    for (int32_t slot : s.running_) {
        const SchedReq* q = slot >= 0 && (size_t)slot < s.reqs_.size() ? s.reqs_[(size_t)slot].get() : nullptr;
        if (q && q->req && q->req->n_computed + q->lent < (int64_t)q->req->prompt.size()) return true;
    }
    return false;
}

int64_t LaneSet::decoding() const {
    if (!mu_) return 0;
    std::lock_guard<std::mutex> lk(*mu_);
    int64_t n = 0;
    for (const Scheduler* sp : lanes_) {
        if (!sp) continue;
        const Scheduler& s = *sp;
        for (int32_t slot : s.running_) {
            const SchedReq* q = slot >= 0 && (size_t)slot < s.reqs_.size() ? s.reqs_[(size_t)slot].get() : nullptr;
            if (q && q->req && q->req->n_computed >= (int64_t)q->req->prompt.size()) ++n;
        }
    }
    return n;
}

SchedMetrics LaneSet::observed_metrics() const {
    SchedMetrics m = lanes_.empty() ? SchedMetrics{} : lanes_[0]->observed_metrics();
    for (size_t l = 1; l < lanes_.size(); ++l) {
        const SchedMetrics o = lanes_[l]->observed_metrics();
        m.queue_depth += o.queue_depth;
        m.running += o.running;
        m.preempted_waiting += o.preempted_waiting;
        m.admitted += o.admitted;
        m.finished += o.finished;
        m.failed += o.failed;
        m.cancelled += o.cancelled;
        m.preemptions += o.preemptions;
        m.preempt_forced += o.preempt_forced;
        m.steps += o.steps;
        m.steps_prefill += o.steps_prefill;
        m.steps_mixed += o.steps_mixed;
        m.steps_decode += o.steps_decode;
        m.steps_held += o.steps_held;
        m.decode_rows_unspeculated += o.decode_rows_unspeculated;
        m.steps_ahead += o.steps_ahead;
        m.prefill_chunks_capped += o.prefill_chunks_capped;
        m.step_ns += o.step_ns;
        m.step_ns_decode += o.step_ns_decode;
        m.prompt_tokens += o.prompt_tokens;
        m.checkpoints_written += o.checkpoints_written;
        /* tp8 M56: the prefix cache's hits are counted by the lane that admitted the request (the cache's own
         * counts -- evictions, expiries -- are the one cache's, lane 0's copy) */
        m.attn_cached_tokens += o.attn_cached_tokens;
        m.linear_cached_tokens += o.linear_cached_tokens;
        m.prefill_tokens += o.prefill_tokens;
        m.decode_tokens += o.decode_tokens;
        m.prefill_tps += o.prefill_tps;
        m.decode_tps += o.decode_tps;
        m.draft_tokens += o.draft_tokens;
        m.draft_accepted += o.draft_accepted;
        m.draft_refills += o.draft_refills;
        m.draft_refill_tokens += o.draft_refill_tokens;
        for (size_t d = 0; d < std::size(m.draft_pos_reached); ++d) {
            m.draft_pos_reached[d] += o.draft_pos_reached[d];
            m.draft_pos_accepted[d] += o.draft_pos_accepted[d];
        }
        for (size_t d = 0; d < std::size(m.draft_verify_depth); ++d) m.draft_verify_depth[d] += o.draft_verify_depth[d];
        m.lookup_proposals += o.lookup_proposals;
        m.lookup_held += o.lookup_held;
        m.lookup_held_drafts += o.lookup_held_drafts;
        m.lookup_held_hits += o.lookup_held_hits;
        /* tp8 loop P57 (lever PRD): every lane's preemptions */
        m.prd_kept += o.prd_kept;
        m.prd_tokens += o.prd_tokens;
        m.prd_steps += o.prd_steps;
        m.prd_diff += o.prd_diff;
        m.prd_done += o.prd_done;
        m.prd_refused += o.prd_refused;
        if (o.step > m.step) m.step = o.step;
    }
    if (m.draft_tokens > 0) m.draft_acceptance = (float)((double)m.draft_accepted / (double)m.draft_tokens);
    /* tp8 loop P82 (COORD 05:06: lq308-agx l0's live prefix_hit 0.347 against the harness's 80.0 % cache read): the rates from the
     * lanes' summed counts -- before, the lane-0 copy above kept lane 0's own ratio (the live line, /stats, the vLLM gauge) */
    m.attn_hit_rate = m.prompt_tokens ? (float)((double)m.attn_cached_tokens / (double)m.prompt_tokens) : 0.0f;
    m.linear_hit_rate = m.prompt_tokens ? (float)((double)m.linear_cached_tokens / (double)m.prompt_tokens) : 0.0f;
    return m;
}

int LaneSet::observed_requests(Scheduler::ReqStat* out, int max) const {
    int n = 0;
    for (Scheduler* s : lanes_) {
        if (n >= max) break;
        n += s->observed_requests(out + n, max - n);
    }
    return n;
}

bool LaneSet::bg_usable(int l) const {   /* tp8 loop D137 (lever BGN) */
    const int v = fn4::pp_long_bg();
    if (!fn4::long_bg_bgn(v)) return true;
    bgn_seen_.store(true, std::memory_order_relaxed);
    const int b0 = bg_lane();
    return b0 < 0 || l < b0 || l - b0 < fn4::long_bg_lanes(v);
}

int64_t LaneSet::inbox_rows_locked(int lane) const {
    int64_t n = 0;
    for (const Piece& p : inbox_[(size_t)lane]) n += p.e.n_tokens;
    return n;
}

void LaneSet::take_locked(int lane, std::vector<Piece>* out) {
    out->clear();
    out->swap(inbox_[(size_t)lane]);
    if ((size_t)lane < inbox_t0_.size()) inbox_t0_[(size_t)lane] = 0;   /* tp8 loop D146b: empty again */
    if ((size_t)lane < bgh_held_.size() && bgh_held_[(size_t)lane]) {   /* a held inbox taken: with company or alone */
        bgh_held_[(size_t)lane] = 0;
        note_bgc_locked(out->size() >= 2 ? kBghCompany : kBghAlone);
    }
}

/* tp8 loop D146b (lever BGH): a BG lane's plan holds its ONE whole newcomer (no step in flight here, BGC on with H) while a decode
 * lane runs requests and the newcomer has waited < H x 100 ms -- BGC lends the next newcomer to this lane (its inbox makes it busy),
 * so both ride one pass; then, or at H, the lane plans as before. Nothing is planned or reserved while held (step() returns at once). */
bool Scheduler::bgh_hold() {
    if (!lanes_ || n_lanes_ <= 1 || !lanes_->is_bg(lane_) || lanes_->bg_hold_c() <= 0) return false;
    if (!lanes_->inbox_one_whole_locked(lane_) || lanes_->bg_step_in_flight_locked(lane_)) return false;
    /* tp8 loop D178 (lever BGL): the decode lanes' running requests, counted only when the hold has a load bound */
    const int max_seqs = lanes_->bg_hold_max_seqs();
    bool decoding = false;
    size_t running = 0;
    for (int l = 0; l < n_lanes_ && (!decoding || max_seqs > 0); ++l)
        if (!lanes_->is_bg(l))
            if (const Scheduler* d = lanes_->lane(l)) {
                decoding = decoding || !d->running_.empty();
                running += d->running_.size();
            }
    if (!decoding) return false;
    if (lanes_->inbox_age_us_locked(lane_, mono_us()) >= lanes_->bg_hold_us()) return false;
    if (max_seqs > 0 && running > (size_t)max_seqs) {   /* lever BGL: above its load the newcomer goes at once (BGC alone) */
        lanes_->note_bgc_locked(LaneSet::kBghLoad);
        return false;
    }
    lanes_->note_bgh_held_locked(lane_);
    return true;
}

bool LaneSet::unlend_locked(int to, int home, uint64_t seq, int32_t ctx_len) {
    if (to < 0 || to >= (int)inbox_.size()) return false;
    std::vector<Piece>& in = inbox_[(size_t)to];
    for (size_t k = 0; k < in.size(); ++k)
        if (in[k].home == home && in[k].e.seq == seq && in[k].e.ctx_len == ctx_len) {
            in.erase(in.begin() + (ptrdiff_t)k);
            --lent_;
            return true;
        }
    return false;
}

/* ================================================================== the scheduler's halves */
/* At step()'s start: a sequence with a piece still waiting in another lane's inbox, or whose first
 * token is to come from one, is left out of this step's plan (out of running_ while step() plans; put
 * back by lane_plan_end); one whose pieces are in flight plans its next chunk behind them (its
 * n_computed seen past its lent rows while step() plans, so the chunk starts where they end). */
void Scheduler::lane_plan_begin() {
    lane_bump_.clear();
    lane_out_.clear();
    lane_lent_now_.clear();
    /* tp8 loop P77 (lever RBH): the held restores that ran home in this lane's last step restored there (it committed before this plan) */
    for (int32_t slot : rbh_unpin_) {
        if (pc_) pc_->unpin_snapshot(slot);
        if (lanes_) lanes_->note_rbh_pin_locked(false);
    }
    rbh_unpin_.clear();
    if (!lanes_ || n_lanes_ <= 1) return;
    for (size_t i = 0; i < running_.size();) {
        const int32_t slot = running_[i];
        SchedReq& s = *reqs_[(size_t)slot];
        if (s.req && (s.lent_pending > 0 || s.lent_tok || s.lent_hold)) {
            /* tp8 loop P70 (PREFILL round 76): a plan the snapshot's hold ALONE keeps it out of -- a sequence whose first-token piece
             * is in flight (lent_tok: M8 / RBG's whole rest, its inner snapshot with it) is out for that, nothing after it to hold */
            if (s.lent_hold && !s.lent_tok) lane_why(s, LaneSet::kHold);
            lane_out_.push_back(slot);
            running_.erase(running_.begin() + (ptrdiff_t)i);
            continue;
        }
        if (s.req && s.lent > 0) {
            s.req->n_computed += s.lent;
            lane_bump_.push_back({ slot, s.lent });
        }
        ++i;
    }
}

void Scheduler::lane_plan_end() {
    for (const auto& [slot, rows] : lane_bump_) {
        SchedReq& s = *reqs_[(size_t)slot];
        if (s.req) s.req->n_computed -= rows;
    }
    lane_bump_.clear();
    for (int32_t slot : lane_out_)
        if (reqs_[(size_t)slot] && reqs_[(size_t)slot]->req && reqs_[(size_t)slot]->running)
            queue_insert(running_, slot);
    lane_out_.clear();
}

/* Whether KV blocks this lane cannot preempt are held by running requests: another lane's, or this
 * lane's own left out of this step's plan (lane_plan_begin: pieces of them run elsewhere). Never on
 * one lane. The lock is held. */
bool Scheduler::lane_others_hold() const {
    if (!lanes_ || n_lanes_ <= 1) return false;
    if (!lane_out_.empty()) return true;
    for (int l = 0; l < lanes_->n(); ++l) {
        const Scheduler* o = lanes_->lane(l);
        if (o && o != this && !o->running_.empty()) return true;
    }
    return false;
}

/* tp8 loop D53: the pool is idle only when no lane holds it -- this lane's running set empty is not enough under lanes:
 * another lane's running requests hold blocks (and DeepSeek's per-sequence state slots: the compressor tails, the Engram
 * token window) that their commits will give back. One lane: running_ empty, as before. The lock is held. */
bool Scheduler::pool_idle() const { return running_.empty() && !lane_others_hold(); }

/* tp8 loop D56: the running requests a room gate counts -- this lane's running_, and with `all_lanes` under lanes also the ones
 * this lane's plan left out of it (lane_out_) and every other lane's running_ / lane_out_: the shared pool's runners, as one
 * process's running set. The lock is held. */
void Scheduler::room_runners(std::vector<const SchedReq*>* out, bool all_lanes) const {
    out->clear();
    auto add = [out](const Scheduler& L, bool with_out) {
        for (int32_t slot : L.running_)
            if (slot >= 0 && (size_t)slot < L.reqs_.size() && L.reqs_[(size_t)slot]) out->push_back(L.reqs_[(size_t)slot].get());
        if (with_out)
            for (int32_t slot : L.lane_out_)
                if (slot >= 0 && (size_t)slot < L.reqs_.size() && L.reqs_[(size_t)slot] && L.reqs_[(size_t)slot]->running)
                    out->push_back(L.reqs_[(size_t)slot].get());
    };
    const bool lanes = all_lanes && lanes_ && n_lanes_ > 1;
    add(*this, lanes);
    if (!lanes) return;
    for (int l = 0; l < lanes_->n(); ++l)
        if (const Scheduler* o = lanes_->lane(l); o && o != this) add(*o, true);
}

/* The budget this lane's own plan may take: the pieces lent to it run in this step whatever it
 * plans, so they come first; a step carrying another lane's piece is a shared step (no span). */
int64_t Scheduler::lane_reserve(int64_t budget) {
    if (!lanes_ || n_lanes_ <= 1) return budget;
    const int64_t rows = lanes_->inbox_rows_locked(lane_);
    lane_reserved_ = rows;
    if (rows <= 0) return budget;
    /* a chunk wider than the shared budget is lent only to a lane with nothing else: its step is that one sequence */
    if (geo_.shared_tok > 0 && rows > geo_.shared_tok) return 0;
    if (cfg_.prefill_span > 1) {
        span_now_ = false;
        if (budget > mixed_now_ && mixed_now_ > 0) budget = mixed_now_;
    }
    /* tp8 dev M5: a lent newcomer piece beside this lane's decoders keeps them a decode room (one process plans the piece
     * after the decode rows, over the budget where it must: bi_chunk_plan's last rule), within the shared budget */
    if (lanes_->lend_mixed() && budget <= rows && geo_.shared_tok > 0 && rows + lane_decode_room() <= geo_.shared_tok)
        return lane_decode_room();
    return budget > rows ? budget - rows : 0;
}

/* The pieces other lanes lent this one, appended to its plan as prefill entries of their home lane. */
void Scheduler::lane_take_inbox() {
    cold_bg_step_ = false;   /* tp8 loop P58: set below for a BG lane's step of lone-cold chunks only */
    if (!lanes_ || n_lanes_ <= 1) return;
    std::vector<LaneSet::Piece> got;
    lanes_->take_locked(lane_, &got);
    {
        /* Never: a lender lends only into a lane's room (lane_split_own), and the lane set it aside at the
         * step's start (lane_reserve). Named loudly should either rule break. */
        int64_t rows = 0;
        for (const LaneSet::Piece& p : got) rows += p.e.n_tokens;
        if (rows != lane_reserved_ || plan_.n_tok + rows > cfg_.max_tok)
            RAD_ERR("lane %d: %lld rows of other lanes' pieces (%zu) beside %lld of its own, %lld reserved at the step's "
                    "start, step budget %lld", lane_, (long long)rows, got.size(), (long long)plan_.n_tok,
                    (long long)lane_reserved_, (long long)cfg_.max_tok);
    }
    /* tp8 loop D47: a lane whose block tables hold fewer rows than --max-num-seqs (a BG lane under RADIANCE_PP_BG_ROWS) takes
     * no more pieces than they hold. Never in a plain run (lane_split_bg lends into it only below that many); a failed build's
     * pieces back in the inbox beside newer lends could pass it: the later ones wait there for the next step, in order. */
    if (const int64_t room = builder_.bt_rows() - (int64_t)plan_.e.size();
        builder_.bt_rows() < cfg_.max_seqs && (int64_t)got.size() > std::max<int64_t>(room, 0)) {
        const size_t keep = (size_t)std::max<int64_t>(room, 0);
        RAD_WARN("lane %d: %zu lent pieces in its inbox beside %zu of its own entries, %lld block-table rows "
                 "(RADIANCE_PP_BG_ROWS, tp8 loop D47): %zu wait for its next step", lane_, got.size(), plan_.e.size(),
                 (long long)builder_.bt_rows(), got.size() - keep);
        for (size_t k = keep; k < got.size(); ++k) lanes_->lend_locked(lane_, got[k], /*count=*/false);
        got.resize(keep);
    }
    /* tp8 loop D53: a piece whose sequence has an EARLIER piece not taken yet (in another lane's inbox, or in this one's behind
     * it) waits in this lane's inbox for its next step, in order, with every piece of that sequence after it. A lender lends to
     * the lanes in the order they plan next (set_planners), but several lanes can commit before a round plans again -- a
     * KV-copy check's drain (RADIANCE_PP_KV_CHECK), a merge drain -- and the next round plans them from `next`, not in their
     * commit order: the order guard below then stopped the engine (pp_e2e's preemption case, 3 lanes at W(1,3), ~1 run in 4).
     * Waiting keeps every sequence's pieces in position order on both nodes; the predecessor's lane is idle with it in its
     * inbox and plans in a later round. A wait past 30 s is the guard's case again (a predecessor that is nowhere). */
    {
        std::vector<LaneSet::Piece> keep, wait;
        std::vector<uint64_t> taken;   /* one piece of a sequence a step, as a lend walk gives (one lane each) */
        for (LaneSet::Piece& p : got) {
            int64_t nx = -1;
            if (Scheduler* home = lanes_->lane(p.home)) {
                const auto it = home->by_id_.find(p.e.seq);
                if (it != home->by_id_.end() && home->reqs_[(size_t)it->second]) nx = home->reqs_[(size_t)it->second]->lent_next;
            }
            if ((nx >= 0 && p.e.ctx_len != nx) || std::find(taken.begin(), taken.end(), p.e.seq) != taken.end()) {
                wait.push_back(p);
                continue;
            }
            taken.push_back(p.e.seq);
            keep.push_back(std::move(p));
        }
        if (!wait.empty()) {
            const int64_t now = mono_us();
            if (!lane_order_wait_us_) lane_order_wait_us_ = now;
            if (lane_order_waits_++ == 0)
                RAD_INFO("two-node pipeline: lane %d left %zu lent piece(s) in its inbox whose sequence has an earlier piece not taken "
                         "yet (request %llu's at %d): they run in position order, at its next step (tp8 loop D53; the first such "
                         "wait of the run)", lane_, wait.size(), (unsigned long long)wait[0].e.seq, (int)wait[0].e.ctx_len);
            if (now - lane_order_wait_us_ > 30000000LL)
                lanes_->note_broken_locked(fmt("lane %d: the piece [%d, %d) of request %llu waited %lld s for an earlier piece of its "
                                               "sequence that no lane took", lane_, (int)wait[0].e.ctx_len,
                                               (int)(wait[0].e.ctx_len + wait[0].e.n_tokens), (unsigned long long)wait[0].e.seq,
                                               (long long)((now - lane_order_wait_us_) / 1000000)));
            for (const LaneSet::Piece& p : wait) lanes_->lend_locked(lane_, p, /*count=*/false);
        } else {
            lane_order_wait_us_ = 0;
        }
        got.swap(keep);
    }
    /* tp8 loop F83: never a plan past max_tok -- the build refuses one, the lane re-plans the same plan, and with no other lane to
     * take its newcomers (a burst of long prompts) it never steps again (lq247b-d53: 9 min, 95,000 E lines a minute). The pieces
     * that do not fit beside this lane's own plan wait in its inbox for its next step, in their order (as the waits above; one
     * piece of a sequence a step, so no sequence's later piece runs before a deferred one: lent_next waits for it). Acts only where
     * the plan would otherwise be refused: F71's rule (on by default) leaves the room, so this is the guard for any other rule
     * that takes the step's room without counting the lent rows. RADIANCE_PP_INBOX_DEFER=0 = as before. */
    if (inbox_defer_ && !got.empty()) {
        const int64_t room = cfg_.max_tok - plan_.n_tok;
        int64_t used = 0, total = 0;
        for (const LaneSet::Piece& p : got) total += p.e.n_tokens;
        size_t fit = 0;
        while (fit < got.size() && used + got[fit].e.n_tokens <= room) used += got[fit++].e.n_tokens;
        if (fit < got.size()) {
            if (inbox_defer_n_++ == 0)
                RAD_WARN("two-node pipeline: lane %d's own plan (%lld rows) left %lld of max_tok %lld for %zu lent piece(s) of %lld rows: "
                         "%zu wait in its inbox for its next step (tp8 loop F83; the first such step of the run)", lane_,
                         (long long)plan_.n_tok, (long long)std::max<int64_t>(room, 0), (long long)cfg_.max_tok, got.size(),
                         (long long)total,
                         got.size() - fit);
            for (size_t k = fit; k < got.size(); ++k) lanes_->lend_locked(lane_, got[k], /*count=*/false);
            got.resize(fit);
        }
    }
    /* tp8 loop P23: a BG lane's step -- how many newcomers (pieces with their first token) it carries, and its rows */
    if (!got.empty() && (lanes_->is_bg(lane_) || lanes_->relay_bg(lane_))) {
        int64_t newc = 0, rows = 0;
        for (const LaneSet::Piece& p : got) {
            newc += p.e.produces_token ? 1 : 0;
            rows += p.e.n_tokens;
        }
        lanes_->note_bg_step_locked(newc, rows);
        lanes_->note_bg_take_locked(lane_, rows, mono_us());   /* tp8 loop P23b: the step's plan time, for the BG lane's us a row */
    }
    /* tp8 loop P58 (lever CDP): a BG lane's step of chunks lent by lone cold prompts under fn4 pp_cold_bg 1 only -- its frame says
     * so (bit 128) and the follower runs it whole, as the decode lane's step it stands in for */
    if (!got.empty() && lanes_->is_bg(lane_) && !lanes_->relay_bg(lane_)) {
        bool all = true;
        for (const LaneSet::Piece& p : got) all = all && p.cold;
        cold_bg_step_ = all;
    }
    for (LaneSet::Piece& p : got) {
        if (Scheduler* home = lanes_->lane(p.home)) {
            auto it = home->by_id_.find(p.e.seq);
            if (it != home->by_id_.end() && home->reqs_[(size_t)it->second]) {
                SchedReq& s = *home->reqs_[(size_t)it->second];
                if (s.lent_pending > 0) --s.lent_pending;
                if (s.lent_next >= 0 && p.e.ctx_len != s.lent_next)
                    lanes_->note_broken_locked(fmt("lane %d took the piece [%d, %d) of request %llu (lane %d's) while the "
                                                   "piece at %lld was not yet taken: the pieces would run out of order",
                                                   lane_, (int)p.e.ctx_len, (int)(p.e.ctx_len + p.e.n_tokens),
                                                   (unsigned long long)p.e.seq, p.home, (long long)s.lent_next));
                s.lent_next = s.lent_pending > 0 ? (int64_t)p.e.ctx_len + p.e.n_tokens : -1;
            }
        }
        p.e.home = (int8_t)p.home;
        p.e.slot = -1;
        plan_.e.push_back(p.e);
        plan_.n_tok += p.e.n_tokens;
    }
}

/* A build that failed: the pieces other lanes lent this step wait in its inbox for its next one. */
void Scheduler::lane_return_pieces() {
    for (const StepEntry& e : plan_.e) {
        if (e.home < 0) continue;
        LaneSet::Piece p;
        p.home = e.home;
        p.e = e;
        p.e.home = -1;
        p.cold = cold_bg_step_;   /* tp8 loop P58: a lone cold prompt's chunk stays one (its next try is run whole too) */
        lanes_->lend_locked(lane_, p, /*count=*/false);
        if (Scheduler* home = lanes_->lane(e.home)) {
            auto it = home->by_id_.find(e.seq);
            if (it != home->by_id_.end() && home->reqs_[(size_t)it->second]) {
                SchedReq& s = *home->reqs_[(size_t)it->second];
                ++s.lent_pending;
                if (s.lent_next < 0 || e.ctx_len < s.lent_next) s.lent_next = e.ctx_len;
            }
        }
    }
}

/* lever SBT (VRAM audit 26.11.): lane_return_pieces' body for one piece -- the same inbox entry and home bookkeeping */
void Scheduler::lane_return_piece(const StepEntry& e) {
    if (!lanes_ || e.home < 0) return;
    LaneSet::Piece p;
    p.home = e.home;
    p.e = e;
    p.e.home = -1;
    p.cold = cold_bg_step_;   /* tp8 loop P58: a lone cold prompt's chunk stays one */
    lanes_->lend_locked(lane_, p, /*count=*/false);
    if (Scheduler* home = lanes_->lane(e.home)) {
        auto it = home->by_id_.find(e.seq);
        if (it != home->by_id_.end() && home->reqs_[(size_t)it->second]) {
            SchedReq& s = *home->reqs_[(size_t)it->second];
            ++s.lent_pending;
            if (s.lent_next < 0 || e.ctx_len < s.lent_next) s.lent_next = e.ctx_len;
        }
    }
}

/* The chunk an idle engine plans from position n (bi_chunk_plan's alone piece: the span where the request would span
 * alone, the interval grid, the tail, the prompt's end; lever TI's tail inside the chunk where the whole chunk fits a
 * step), with r's n_computed seen at n while it plans. */
int64_t Scheduler::lane_alone_chunk(const SchedReq& s, Request& r, int64_t target, int64_t n, int64_t* ckpt, bool no_span) {
    const int64_t had = r.n_computed;
    r.n_computed = n;
    const bool keep = span_now_;
    /* tp8 loop P59b: no_span -- the chunk an idle engine plans from n without a span (the interval grid: the pieces one process
     * plans beside other work, at the shared budget) */
    span_now_ = no_span ? false : alone_spans(r, target);
    const int64_t keep_ti = ti_limit_;
    ti_limit_ = cfg_.max_tok;
    int64_t ck = -1;
    const int64_t want = plan_chunk(n, chunk_end(r, target), cfg_.max_tok, &ck, r.checkpoint_at, &r);
    ti_limit_ = keep_ti;
    span_now_ = keep;
    psk_ckpt(s, target, &ck);   /* lever PSK design 2: a snapshot at a target only */
    r.n_computed = had;
    if (ckpt) *ckpt = ck;
    return want;
}

/* The newcomer's chunks over the lanes (tp8 S5; the one-process grid, tp8 M56): a prefill entry of this lane that is
 * exactly the chunk an idle engine plans from its start keeps its rows here, and the chunks an idle engine plans after
 * it -- whole, at the boundaries one process cuts the prompt at -- go one a lane to the lanes that plan next
 * (LaneSet::set_planners), in queue order, the one reaching the prompt's end taking its first token. So a cold prompt's
 * chunks alternate over the lanes and every boundary is one process's: no piece invents a cut (S4 hardware: cold
 * 16k / 64k / 130k texts differed with pieces cut inside one process's chunks). Not lent: a chunk past the prompt's end,
 * a cone replay, an embedding, a media or a scored request, a drafted entry; a chunk wider than the shared budget only
 * to a lane with nothing else to run (a step wider than it is one sequence); a chunk whose KV does not fit without
 * preempting. Where the leader's head writes state (LaneSet::head_state: a cut W(h > 0, t)), a chunk that takes a
 * snapshot is never followed by its sequence's next chunk before its commit (its home's own: nothing lent behind it;
 * a lent one: the last lent, its home holds the sequence until it commits). */
/* tp8 loop P58 (lever CDP): this lane's plan holds prompt rows only and every other lane runs no sequence of its own (its running
 * and waiting sets empty; lent pieces are no sequence of a borrower's): a lone cold prompt, the only work of the pipeline. */
bool Scheduler::lane_cold_alone() const {
    for (const StepEntry& e : plan_.e)
        if (!e.is_prefill) return false;
    for (int q = 0; q < n_lanes_; ++q) {
        if (q == lane_) continue;
        const Scheduler* o = lanes_->lane(q);
        if (o && (!o->running_.empty() || !o->waiting_.empty())) return false;
    }
    return true;
}

bool Scheduler::snap_head_ok(const StepEntry& e, const Request& r) const {
    return lanes_ && lanes_->head_state() && fn4::pp_snap_head() > 0 && e.ckpt_slot >= 0 && e.ckpt_tok >= 0 &&
           e.ckpt_tok == e.n_tokens - 1 && !e.produces_token && !e.cr_replay && r.n_cached > 0;
}

/* tp8 loop R79 (lever LBT, fn4 pp_long_bg + 16): under this decode lane's --prefill-interleave hold (the plan carries no prompt row
 * of its own), running prompts' next interval-grid chunks planned for the idle BG lanes ONLY -- one entry for each idle BG lane among
 * the first N in the planning order, each the piece an idle engine plans from n_computed with no span (lane_alone_chunk: LBG's first
 * piece), never a last chunk (M8's after the hold), a restore, a cone replay, a bypass or an SRF sit-out; planned after the plan's
 * own rows, admissions and inbox pieces (nothing loses budget or a card to them); no KV ensured and no snapshot reserved here (LBG's
 * walk ensures each piece, never preempting, and reserves its own). lane_split_own then lends them (lane_long_bg, lbt) or drops
 * them: never run home, so the hold's decode-only steps stay as they are and the tokens are LBG's (rule A). The lock is held. */
void Scheduler::lane_lbt_plan(bool hold_prefill) {
    lbt_slots_.clear();
    if (!hold_prefill || !lanes_ || n_lanes_ <= 1 || !lanes_->split_on() || lanes_->planners_locked().empty()) return;
    const int v = fn4::pp_long_bg();
    const int n_bg = fn4::long_bg_lanes(v);
    const int b0 = lanes_->bg_lane();
    if (!fn4::long_bg_lbt(v) || n_bg <= 0 || b0 < 0 || lanes_->is_bg(lane_) || lanes_->relay_bg(lane_)) return;
    int idle = 0;
    for (int l : lanes_->planners_locked())
        if (lanes_->is_bg(l) && l - b0 < n_bg && lanes_->bg_idle_locked(l)) ++idle;
    if (idle <= 0) return;
    bool any_dec = false;   /* LBG's walk runs from a MIXED plan (decode rows beside): a plan with none takes nothing here */
    for (const StepEntry& pe : plan_.e) any_dec = any_dec || !pe.is_prefill;
    if (!any_dec) return;
    for (size_t k = 0; k < running_.size() && idle > 0 && (int64_t)plan_.e.size() < cfg_.max_seqs; ++k) {
        const int32_t slot = running_[k];
        if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) continue;
        SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req || !s.running) continue;
        Request& r = *s.req;
        const int64_t target = s.seq_len();
        if (!(r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < target)) continue;   /* decoding */
        if (r.embed || r.media || r.token_scores || r.n_draft != 0) continue;
        if (s.lent_hold || s.lent_pending > 0 || s.lent_tok || s.ckpt_src >= 0 || s.bypass_run) continue;
        if (r.cr_end > r.n_computed || srf_sits_out(slot) || srb_sits_out(slot)) continue;
        bool in = false;
        for (const StepEntry& pe : plan_.e) in = in || (pe.home < 0 && pe.slot == slot);
        if (in) continue;
        int64_t ck = -1;
        const int64_t want = lane_alone_chunk(s, r, target, r.n_computed, &ck, /*no_span=*/true);
        if (want <= 0 || r.n_computed + want >= target) continue;
        StepEntry e;
        e.req = &r;
        e.seq = r.id;
        e.slot = slot;
        e.card = s.card;
        e.n_tokens = (int32_t)want;
        e.ctx_len = (int32_t)r.n_computed;
        e.n_spec = 0;
        e.n_accepted = 1;
        e.conv_cursor = s.conv_cursor;
        e.draft = s.draft;
        e.n_draft = s.n_draft;
        e.is_prefill = true;
        e.cr_replay = false;
        e.produces_token = false;
        e.ckpt_restore = -1;
        s.entry = (int32_t)plan_.e.size();
        s.sched_tokens = (int32_t)want;
        plan_.e.push_back(e);
        plan_.n_tok += want;
        lbt_slots_.push_back(slot);
        --idle;
    }
}

/* tp8 loop P86 (lever LBA, fn4 pp_long_bg + 128 x k; scheduler.h). LBG's own walk (lane_long_bg, lane_split_own's LBG branch and its
 * conditions) over this plan's continuing prompt chunks, run before the admission walk instead of after it. Nothing between here and
 * lane_split_own lends to a BG lane (the admission walk admits, lane_take_inbox reads this lane's own inbox, lane_lbt_plan runs under a
 * hold only), so the chunks meet the BG lanes as lane_split_own's LBG branch would -- except that a running entry M8 lends whole (a held
 * RBH restore re-planned) now comes after them, not in plan order: which BG lane runs what may differ, the pieces and their rows are
 * lane_long_bg's either way (rule A). A chunk lent or held leaves the plan here, and its rows are the room LBA's asks may take. The lock
 * is held. */
int64_t Scheduler::lane_lba_early(bool hold_prefill, int32_t* capped_at, const std::vector<int32_t>* only) {
    if (!only) {
        lba_rows_ = 0;
        lba_kept_ = lba_back_ = 0;
        lba_out_ = false;
    }
    if (hold_prefill || !lanes_ || n_lanes_ <= 1 || !lanes_->split_on() || lanes_->planners_locked().empty()) return 0;
    if (lanes_->bg_lane() < 0 || lanes_->is_bg(lane_) || lanes_->relay_bg(lane_)) return 0;
    const int v = fn4::pp_long_bg();
    if (fn4::long_bg_lba_rows(v) <= 0) return 0;
    /* tp8 loop P107c (lever HRW, + 131072): with nothing waiting the walk runs too when a running prompt's chunk is not in the plan (the
     * running walk stopped before it), so HRW can give it the rows a held chunk ahead of it leaves (only: HRW's own walk, always) */
    if (waiting_.empty() && !only && !(fn4::long_bg_hrw(v) && hrw_starved())) return 0;
    const int long_bg = fn4::long_bg_lanes(v);
    const bool lbn = fn4::long_bg_lbn(v);
    const bool rbg = fn4::pp_bg_restore() > 0;
    /* tp8 loop D127 (lever LBL, fn4 pp_lbp + 4): under LBA the last chunk of a prompt whose LBG pieces are in flight takes this early walk
     * too (lane_split_own's LBL branch, before the admission walk), so a held one leaves the plan's budget to the admissions as LBA's
     * held chunks do */
    const bool lbl = fn4::lbp_lbl(fn4::pp_lbp()) && long_bg > 0;
    const bool crl = fn4::long_bg_crl(v) && long_bg > 0;   /* tp8 loop D129 (lever CRL): a cone replay's chunk takes this walk too */
    bool any_dec = false;   /* lane_split_own's LBG walk runs in a MIXED plan only (decode rows beside) */
    for (const StepEntry& e : plan_.e) any_dec = any_dec || !e.is_prefill;
    if (!any_dec) return 0;
    std::vector<size_t> out;
    int64_t rows = 0, lent = 0, held = 0, rows_held = 0;
    for (size_t ei = 0; ei < plan_.e.size(); ++ei) {
        StepEntry& e = plan_.e[ei];
        if (only && std::find(only->begin(), only->end(), e.slot) == only->end()) continue;   /* tp8 loop P107c: HRW's chunks alone */
        const bool base = e.home < 0 && e.is_prefill && e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot] &&
                          reqs_[(size_t)e.slot]->req && (!e.cr_replay || (crl && !e.produces_token)) && e.n_spec == 0;
        const bool lbl_e = lbl && base && !e.cr_replay && e.produces_token && e.ckpt_restore < 0 && reqs_[(size_t)e.slot]->lst.long_bg > 0 &&
                           reqs_[(size_t)e.slot]->lent > 0;
        if (!lbl_e && !(base && !e.produces_token && (e.ckpt_restore < 0 || rbg)))
            continue;
        int got = lane_long_bg(e, long_bg, lbn);
        if (e.cr_replay && got > 0) lanes_->note_crl_locked(got == 2 ? LaneSet::kCrlHeld : -1);   /* tp8 loop D129 */
        if (lbl_e) {   /* as lane_split_own's LBL branch: lent, else held (pieces run) */
            if (got == 1) {
                lanes_->note_lbl_locked(LaneSet::kLblLent);
                if (reqs_[(size_t)e.slot]->lent_tok) lanes_->note_lbl_locked(LaneSet::kLblTok);
            } else {
                lanes_->note_lbl_locked(LaneSet::kLblHeld);
                got = 2;
            }
        }
        if (got <= 0) continue;
        out.push_back(ei);
        rows += e.n_tokens;
        if (got != 1) rows_held += e.n_tokens;
        ++(got == 1 ? lent : held);
    }
    if (out.empty()) return 0;
    /* the chunk --busy-prefill-chunk held back (step()'s capped_at, an index into plan_.e): gone with it, or one place on per entry
     * taken out ahead of it */
    if (capped_at && *capped_at >= 0) {
        int32_t ahead = 0;
        bool gone = false;
        for (size_t x : out) {
            if ((int32_t)x == *capped_at) gone = true;
            else if ((int32_t)x < *capped_at) ++ahead;
        }
        *capped_at = gone ? -1 : *capped_at - ahead;
    }
    lane_bg_drop(out);   /* plan_.phase is still reset()'s DECODE here: no step counter moves */
    lba_out_ = true;
    /* tp8 loop P107b (lever HRB, fn4 pp_long_bg + 32768 / + 65536): the held / lent chunks' rows given back to the step's budget (the
     * caller adds lba_back_ to it before the admission walk); the rest still counts as planned (lba_kept_). None of them runs in this
     * step: a held chunk is planned again at the next (the same rows, rule A), a lent one runs as BG pieces. tp8 loop P107c: HRW's walk
     * (only) adds to the plan's first walk */
    const int hrb = fn4::long_bg_hrb(v);
    const int64_t back = ((hrb & 1) ? rows_held : 0) + ((hrb & 2) ? rows - rows_held : 0);
    lba_rows_ = (only ? lba_rows_ : 0) + rows;
    lba_back_ = (only ? lba_back_ : 0) + back;
    lba_kept_ = lba_rows_ - lba_back_;
    lanes_->note_lba_early_locked(lent, held, rows, !only);
    if (back > 0) lanes_->note_hrb_back_locked((hrb & 1) ? rows_held : 0, (hrb & 2) ? rows - rows_held : 0, !only);
    return rows;
}

void Scheduler::lane_split_own() {
    /* tp8 loop R79: entries planned through the hold for the BG lanes only never stay in a plan the lending walk does not see */
    struct LbtClear { std::vector<int32_t>& v; ~LbtClear() { v.clear(); } } lbt_clear{lbt_slots_};
    if (!lanes_ || n_lanes_ <= 1 || !lanes_->split_on() || lanes_->planners_locked().empty()) {
        if (!lbt_slots_.empty()) {
            std::vector<size_t> out;
            for (size_t i = 0; i < plan_.e.size(); ++i)
                if (plan_.e[i].home < 0 && plan_.e[i].is_prefill &&
                    std::find(lbt_slots_.begin(), lbt_slots_.end(), plan_.e[i].slot) != lbt_slots_.end())
                    out.push_back(i);
            if (!out.empty()) lane_bg_drop(out);
        }
        return;
    }
    const std::vector<int>& order = lanes_->planners_locked();
    const bool hold = lanes_->head_state();
    /* tp8 S5 review: a borrower's rows within the shared budget under a span -- a step carrying another lane's chunk
     * is a shared step and a step wider than the shared budget must be one sequence (RadBuildCtx::max_mixed_tok); two
     * lenders lending non-wide chunks into one borrower (three lanes or more) would pass max_tok alone */
    const int64_t rows_cap = cfg_.prefill_span > 1 && geo_.shared_tok > 0 ? std::min<int64_t>(cfg_.max_tok, geo_.shared_tok)
                                                                         : cfg_.max_tok;
    /* tp8 dev M8: the BG lanes (RADIANCE_PP_BG_LANE=k) -- whole newcomers beside decode rows go to them; they lend nothing */
    const bool bg = lanes_->bg_lane() >= 0;
    /* tp8 loop P58 (lever CDP, fn4 pp_cold_bg N): a LONE cold prompt -- this lane plans no decode row and no other lane runs a
     * sequence of its own -- lends its chunks to the first N BG lanes too, each with an empty inbox (its step in flight, if any, is
     * then one of these chunks: nothing else is running), so up to decode lanes + N chunks are in flight, not the decode lanes', and
     * the lane round trip (head, X1, the follower's pass, X2, tail, plan) stops gating the next head. The chunks are the walk's
     * own (lane_alone_chunk: the one-process grid), so the tokens are one process's (rule A); a KV refusal stops the walk as
     * before. 0 = M8's rule (a cold prompt's chunks keep to the decode lanes). */
    const bool cold_bg = bg && fn4::pp_cold_bg() > 0 && lane_cold_alone();
    std::vector<size_t> bg_out;   /* this plan's entries lent whole to the BG lane, taken out after the walk */
    /* tp8 loop P59 (a): the decode sequences / rows of this plan, beside which its own prompt chunks run (a MIXED step) */
    int32_t dec_seqs = 0;
    int64_t dec_rows = 0;
    if (plan_.phase == RAD_PHASE_MIXED)
        for (const StepEntry& e : plan_.e)
            if (!e.is_prefill) {
                ++dec_seqs;
                dec_rows += e.n_tokens;
            }
    /* tp8 loop P59b (lever LBG, fn4 pp_long_bg N): this decode lane's MIXED step -- its chunks of prompts that continue past them go
     * to idle BG lanes as interval-grid pieces (lane_long_bg) */
    const int lbg_v = bg && !lanes_->is_bg(lane_) && !lanes_->relay_bg(lane_) && dec_seqs > 0 ? fn4::pp_long_bg() : 0;
    const int long_bg = fn4::long_bg_lanes(lbg_v);
    const bool lbn = fn4::long_bg_lbn(lbg_v);   /* tp8 loop R79 (+ 32): no time hold */
    /* tp8 loop P67 (lever RBG, fn4 pp_bg_restore 1): a follow-up turn's entry WITH its snapshot restore may go to a BG lane too (M8 whole,
     * LBG's first piece), the snapshot pinned until the piece commits */
    const bool rbg = bg && !lanes_->is_bg(lane_) && !lanes_->relay_bg(lane_) && fn4::pp_bg_restore() > 0;
    /* tp8 loop D127 (lever LBL, fn4 pp_lbp + 4; QUEUE P102 (b)): this decode lane's LAST chunk of a prompt whose LBG pieces are in flight goes
     * through LBG's walk too (below), never home beside the decode rows */
    const bool lbl = long_bg > 0 && fn4::lbp_lbl(fn4::pp_lbp());
    /* tp8 loop D129 (lever CRL, fn4 pp_long_bg + 8192): a cone replay's chunk goes through LBG's walk too (below) */
    const bool crl = long_bg > 0 && fn4::long_bg_crl(lbg_v);
    bool long_out = false;
    for (size_t ei = 0; ei < plan_.e.size(); ++ei) {
        StepEntry& e = plan_.e[ei];
        /* tp8 loop R79 (lever LBT): a chunk planned through this lane's --prefill-interleave hold for the idle BG lanes only -- lent by LBG's
         * walk, else dropped (never run home: the hold goes on, and a lend arms nor cuts it) */
        if (e.home < 0 && e.is_prefill && e.slot >= 0 && !lbt_slots_.empty() &&
            std::find(lbt_slots_.begin(), lbt_slots_.end(), e.slot) != lbt_slots_.end()) {
            const int64_t lent0 = reqs_[(size_t)e.slot] ? reqs_[(size_t)e.slot]->lst.long_bg : 0;
            int got = 3;
            if (long_bg > 0 && !e.produces_token && reqs_[(size_t)e.slot] && reqs_[(size_t)e.slot]->req && !e.cr_replay &&
                e.n_spec == 0 && e.ckpt_restore < 0)
                got = lane_long_bg(e, long_bg, lbn, /*lbt=*/true);
            if (SchedReq* q = reqs_[(size_t)e.slot].get()) {
                const int64_t pieces = got == 1 ? q->lst.long_bg - lent0 : 0;
                int64_t rows = 0;
                if (pieces > 0 && !lane_lent_now_.empty() && lane_lent_now_.back().slot == e.slot) rows = lane_lent_now_.back().rows;
                if (pieces > 0) q->lst.lbt = (int16_t)(q->lst.lbt + pieces);
                else ++q->lst.lbt_none;
                lanes_->note_lbt_locked(pieces, rows);
            }
            bg_out.push_back(ei);
            continue;
        }
        if (long_bg > 0 && e.home < 0 && e.is_prefill && !e.produces_token && e.slot >= 0 && (size_t)e.slot < reqs_.size() &&
            reqs_[(size_t)e.slot] && reqs_[(size_t)e.slot]->req && (!e.cr_replay || crl) && e.n_spec == 0 && (e.ckpt_restore < 0 || rbg)) {
            const int got = lane_long_bg(e, long_bg, lbn);
            if (e.cr_replay) lanes_->note_crl_locked(got == 2 ? LaneSet::kCrlHeld : got <= 0 ? LaneSet::kCrlHome : -1);
            if (got > 0) {
                bg_out.push_back(ei);
                long_out = true;
                continue;
            }
        }
        /* tp8 loop D129: a cone replay's chunk kept home beside decode rows (CRL off: today's only path), counted for CRL's line */
        if (!crl && e.cr_replay && plan_.phase == RAD_PHASE_MIXED && e.home < 0 && e.is_prefill && dec_seqs > 0)
            lanes_->note_crl_locked(LaneSet::kCrlHome);
        /* tp8 loop D127 (lever LBL, fn4 pp_lbp + 4; QUEUE P102 (b), FINDINGS PREFILL NOTE 18:40 25.11.): the LAST chunk (a token-producing
         * entry) of a prompt LBG has lent pieces of that are still in flight (s.lent > 0: lane_plan_begin bumped n_computed past them, so
         * this plan cut the rest from there; a piece still in an inbox / the snapshot hold / a lent first-token piece keep the request out
         * of the plan altogether). Today M8 refuses it while pieces run (lane_split_bg: s.lent > 0) and it runs HOME as a MIXED step beside
         * this lane's decode rows (M lq333: 116-169 an arm, mean cycle ~730 ms vs ~77 ms decode). Under LBL it goes through LBG's walk
         * (lane_long_bg: the one-process grid's pieces from its start, the first-token piece last, each with its own snapshot, to the idle
         * BG lanes after the in-flight ones in position order); with none idle, or a refusal (KV / a BG slab's rows / a piece past the shared
         * budget), it is HELD out of this step (LBG's 'wait = s.lent > 0') and planned again at the next plan -- bounded by its pieces in
         * flight: once they commit (s.lent == 0) this branch no longer applies and M8's whole lend / home runs as today. A restore entry or
         * a cone replay never reaches here (they are first chunks). Order and placement of the prompt's own grid pieces only (rule A). */
        if (long_bg > 0 && e.home < 0 && e.is_prefill && e.produces_token && e.slot >= 0 && (size_t)e.slot < reqs_.size() &&
            reqs_[(size_t)e.slot] && reqs_[(size_t)e.slot]->req && !e.cr_replay && e.n_spec == 0 && e.ckpt_restore < 0 &&
            reqs_[(size_t)e.slot]->lst.long_bg > 0 && reqs_[(size_t)e.slot]->lent > 0) {
            if (!lbl) {
                lanes_->note_lbl_locked(LaneSet::kLblHome);   /* today's MIXED last chunk (the paths below run as before) */
            } else {
                SchedReq& q = *reqs_[(size_t)e.slot];
                const int got = lane_long_bg(e, long_bg, lbn);
                if (got == 1) {
                    lanes_->note_lbl_locked(LaneSet::kLblLent);
                    if (q.lent_tok) lanes_->note_lbl_locked(LaneSet::kLblTok);
                    long_out = true;
                } else {
                    lanes_->note_lbl_locked(LaneSet::kLblHeld);   /* 2: LBG's hold; 0 (its early refusals) held the same: pieces run */
                }
                bg_out.push_back(ei);
                continue;
            }
        }
        /* tp8 prefill P0: every chunk a lane plans of its own prompts, counted for the prompt's line */
        if (e.home < 0 && e.is_prefill && e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot] &&
            reqs_[(size_t)e.slot]->req) {
            SchedReq& c = *reqs_[(size_t)e.slot];
            ++c.lst.home;
            if (!c.lst.t0_us) c.lst.t0_us = mono_us();
            /* tp8 loop P59 (a): its rows (whether decode rows rode beside it: after the walk, M8's whole lends left out) */
            if (c.lst.home == 1 || e.n_tokens < c.lst.rows_min) c.lst.rows_min = e.n_tokens;
            if (e.n_tokens > c.lst.rows_max) c.lst.rows_max = e.n_tokens;
            c.lst.rows_sum += e.n_tokens;
        }
        /* tp8 loop P67: a newcomer's rest beside decode rows that M8 / LBG keep home for its prefix hit -- a snapshot restore or a
         * PSK-CR cone replay rides only its home's step (the Claude Code follow-up turn): counted for its lanes line (a restore M8 lends
         * under lever RBG is not kept: counted below only when it stays) */
        SchedReq* p67 = nullptr;
        int p67k = 0;
        if (bg && !lanes_->is_bg(lane_) && !lanes_->relay_bg(lane_) && plan_.phase == RAD_PHASE_MIXED && e.home < 0 && e.is_prefill &&
            e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot] && reqs_[(size_t)e.slot]->req) {
            p67 = reqs_[(size_t)e.slot].get();
            p67k = e.cr_replay ? 2 : e.ckpt_restore >= 0 ? 1 : 0;
        }
        auto p67_kept = [&]() {
            if (p67 && p67k == 2) ++p67->lst.kept_cr;
            else if (p67 && p67k == 1) ++p67->lst.kept_restore;
        };
        /* tp8 dev M8 (RADIANCE_PP_BG_LANE=1): a newcomer's whole rest beside decode rows, lent whole to the BG lane (an inner
         * tail snapshot -- lever TI -- goes with it and commits there, as a lent cold chunk's does) */
        if (bg && !lanes_->is_bg(lane_) && !lanes_->relay_bg(lane_) && plan_.phase == RAD_PHASE_MIXED && e.home < 0 && e.is_prefill && e.produces_token &&
            e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot] && reqs_[(size_t)e.slot]->req &&
            !e.cr_replay && e.n_spec == 0 && (e.ckpt_slot < 0 || e.ckpt_tok >= 0)) {
            int bwhy = -1;
            /* tp8 loop D127 (lever LBL's line, counted either way): the last chunk of an LBG prompt with nothing of it in flight (LBL's
             * branch above takes the in-flight case) -- lent whole here, or kept home (no BG lane: LBL does not act there) */
            const bool lbg_last = reqs_[(size_t)e.slot]->lst.long_bg > 0 && reqs_[(size_t)e.slot]->lent == 0;
            /* tp8 loop P77 (lever RBH): a restore no BG lane has room for now is held for one (fn4 pp_bg_restore 2) */
            if (lane_split_bg(e, &bwhy) || lane_bg_hold(e, bwhy) || (bwhy == LaneSet::kBgRoom && lane_rbh_hold(e))) {
                bg_out.push_back(ei);
                if (lbg_last) lanes_->note_lbl_locked(LaneSet::kLblM8);
            } else {
                p67_kept();
                if (lbg_last) lanes_->note_lbl_locked(LaneSet::kLblIdleHome);
            }
            continue;
        }
        p67_kept();
        /* tp8 dev M5b (RADIANCE_PP_LEND_MIXED=2): a newcomer's whole rest beside decode rows, cut on the 512 grid */
        if (lanes_->lend_split() && plan_.phase == RAD_PHASE_MIXED && e.home < 0 && e.is_prefill && e.produces_token &&
            e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot] && reqs_[(size_t)e.slot]->req &&
            !e.cr_replay && e.n_spec == 0 && e.ckpt_slot < 0 && e.ckpt_restore < 0) {
            lane_split_mixed(e);
            continue;
        }
        if (e.home >= 0 || !e.is_prefill || e.produces_token || e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
        if (e.cr_replay || e.n_spec != 0) continue;
        /* tp8 loop P70: a follow-up turn's snapshot at its chunk's end saved by node part -- the walk lends the chunks after it. The
         * entry carries snap_head (and its lanes line counts it) only when the walk below lent a piece after it (DECODE pre-review
         * note (a), 23.11.): with nothing lent its next chunk is the home's own next step, planned after this commit as today, so the
         * whole save behind the tail stays */
        bool own_snap = false;
        if (hold && e.ckpt_slot >= 0 && e.ckpt_tok >= 0) {
            if (reqs_[(size_t)e.slot] && reqs_[(size_t)e.slot]->req && snap_head_ok(e, *reqs_[(size_t)e.slot]->req)) {
                own_snap = true;
            } else {
                if (reqs_[(size_t)e.slot]) lane_why(*reqs_[(size_t)e.slot], LaneSet::kSnap);
                continue;
            }
        }
        SchedReq& s = *reqs_[(size_t)e.slot];
        if (!s.req) continue;
        Request& r = *s.req;
        if (r.embed || r.media || r.token_scores || r.n_draft != 0 || s.lent_hold) continue;
        const int64_t target = s.seq_len();
        /* only an entry on the one-process grid: its own chunk is the one an idle engine plans from its start (tp8 dev M5:
         * or, under RADIANCE_PP_LEND_MIXED=1, a piece option D cut inside its alone piece [bi_beg, bi_end) beside decode
         * rows: the pieces lent after it are the ones one process cuts next, up to that alone piece's end) */
        bool dpiece = false;
        if (lane_alone_chunk(s, r, target, e.ctx_len, nullptr) != e.n_tokens) {
            dpiece = lanes_->lend_mixed() && bi_chunk_ == 3 && s.bi_beg <= e.ctx_len &&
                     (int64_t)e.ctx_len + e.n_tokens < s.bi_end && s.bi_end <= target;
            if (!dpiece) {
                lane_why(s, LaneSet::kOffGrid);
                continue;
            }
        }
        /* The committed end, below which no piece in flight reads: this step's bump undone. */
        int64_t real = r.n_computed;
        for (const auto& [slot, rows] : lane_bump_)
            if (slot == e.slot) real -= rows;
        int64_t p = (int64_t)e.ctx_len + e.n_tokens, rows = 0;
        bool tok = false, any = false;
        /* tp8 S5 review: the keep floor before the lend-time ensure below, not after it. ensure_from(r, p + n, p)
         * recycles a window group's blocks below p - window; with no floor yet (a sequence's first lend) that dropped
         * the blocks of this step's own chunk [e.ctx_len, p), which has not run: its keys and its queries' window
         * would be gone. The floor is the committed end, below which nothing in flight reads. */
        const bool fresh_floor = s.lent == 0;
        if (fresh_floor) kv_->set_keep_floor(r.id, real);
        /* tp8 S5 review: what this lend changes, for lane_unsplit_own should the step's build fail */
        LaneLent undo;
        undo.slot = e.slot;
        undo.seq = e.seq;
        undo.lent = s.lent;
        undo.lent_pending = s.lent_pending;
        undo.lent_tok = s.lent_tok;
        undo.lent_next = s.lent_next;
        undo.lent_hold = s.lent_hold;
        int why = -1;   /* tp8 prefill P0: why the walk stopped short of the prompt's end */
        size_t j = 0;
        for (; j < order.size() && p < (dpiece ? s.bi_end : target); ++j) {
            const int to = order[j];
            const bool to_bg = lanes_->is_bg(to) || lanes_->relay_bg(to);
            /* tp8 dev M8: a cold prompt's chunks keep to the decode lanes (tp8 MERGE: and off a relay lane); tp8 loop P58: a lone
             * one's also go to the first N BG lanes with an empty inbox under fn4 pp_cold_bg N (never a relay lane, never a D piece) */
            if (to_bg && !(cold_bg && !dpiece && !lanes_->relay_bg(to) && to - lanes_->bg_lane() < fn4::pp_cold_bg() &&
                           lanes_->bg_usable(to) && lanes_->inbox_n_locked(to) == 0))
                continue;
            int64_t ck = -1;
            const int64_t n = dpiece ? lane_d_piece(s, p, &ck) : lane_alone_chunk(s, r, target, p, &ck);
            if (n <= 0) break;
            const Scheduler* b = lanes_->lane(to);
            if (!lanes_->lend_busy() && (!b || !b->running_.empty() || !b->waiting_.empty())) {
                why = LaneSet::kBusy;
                break;
            }
            const bool wide = geo_.shared_tok > 0 && n > geo_.shared_tok;
            /* tp8 loop P44 (fn4 sched_srf 2): the borrower's own prompts sit out for this one (no lane decodes) and a wide piece
             * leaves its step no budget (lane_reserve): the step is this one sequence, as an idle lane's */
            const bool srf_idle = srf_on_ && srf_hold_ && (e.slot == srf_slot_ || e.slot == srf_wslot_);
            if (wide && (!b || (!srf_idle && (!b->running_.empty() || !b->waiting_.empty())) || lanes_->inbox_n_locked(to) > 0)) {
                why = LaneSet::kWideBusy;
                break;
            }
            /* the borrower's entries: its own cards' beside the inbox (the S5 review's rule) */
            if (lanes_->inbox_rows_locked(to) + n > (wide ? cfg_.max_tok : rows_cap) ||
                (int64_t)lanes_->inbox_n_locked(to) + 1 + (cfg_.max_seqs + n_lanes_ - 1) / n_lanes_ > cfg_.max_seqs) {
                why = LaneSet::kRoom;
                break;
            }
            /* tp8 loop D47b (RADIANCE_PP_LANE_ROWS=M): a decode lane's block tables hold its own cards + M rows */
            if (lanes_->lane_rows_m() > 0 && (int64_t)lanes_->inbox_n_locked(to) + 1 > lanes_->lane_rows_m()) {
                lanes_->note_lane_rows_kept_locked();
                why = LaneSet::kRoom;
                break;
            }
            /* PRB track 29.11. lever LLP-H: a piece whose end passes a capped borrower's row bound stays home (as when its rows do
             * not fit): the borrower's own rows are then never trimmed beside it (lever SBT's rule) */
            if (lanes_->long_lane() >= 0 && !to_bg && b && b->builder_.bt_capped() && p + n > b->builder_.bt_row_tokens()) {
                lanes_->note_llp_lend_locked();
                why = LaneSet::kRoom;
                break;
            }
            if (kv_->ensure_from(r.id, p + n, p) < 0) {   /* never preempt for a lent chunk */
                why = LaneSet::kKv;
                break;
            }
            LaneSet::Piece pc;
            pc.home = lane_;
            pc.e = e;
            pc.e.ctx_len = (int32_t)p;
            pc.e.n_tokens = (int32_t)n;
            pc.e.produces_token = p + n >= target;
            pc.e.dev = false;
            pc.e.ckpt_restore = -1;
            pc.e.ckpt_slot = -1;
            pc.e.ckpt_tok = -1;
            pc.e.snap_head = false;   /* tp8 loop P70: a piece carries its own (set below), never its home entry's */
            pc.e.n_accepted = 1;
            /* its snapshot, reserved as the home's plan reserves one; commit_checkpoint at its commit (lane_piece_done) */
            if (ck > 0) reserve_ckpt(pc.e, r, ck, (int32_t)(ck - p - 1));
            /* tp8 loop P70: a piece whose snapshot sits at its end, of a follow-up turn: saved by node part, its next piece lent too */
            if (hold && pc.e.ckpt_slot >= 0 && snap_head_ok(pc.e, r)) {
                pc.e.snap_head = true;
                ++s.lst.snap_head;
            }
            pc.cold = to_bg;   /* tp8 loop P58: the BG lane's step is run whole on the follower (frame bit 128) */
            lanes_->lend_locked(to, pc);
            if (to_bg) {
                ++s.lst.lent_bg;
                if (lanes_->note_cold_bg_locked(n))
                    RAD_INFO("lanes: lever CDP (fn4 pp_cold_bg, tp8 loop P58): request %llu's chunk [%lld, %lld) lent to BG "
                             "lane %d -- a lone cold prompt's chunks go to the first %d BG lane(s) too (up to %d in flight), run whole "
                             "on the follower (the first such chunk of the run)", (unsigned long long)r.id, (long long)p,
                             (long long)(p + n), to, std::min(fn4::pp_cold_bg(), lanes_->bg_n()),
                             n_lanes_ - lanes_->bg_n() + std::min(fn4::pp_cold_bg(), lanes_->bg_n()));
            }
            undo.to.emplace_back(to, pc.e.ctx_len);
            s.lent += (int32_t)n;
            ++s.lent_pending;
            rows += n;
            any = true;
            p += n;
            if (pc.e.produces_token) { tok = true; break; }
            if (hold && pc.e.ckpt_slot >= 0 && !pc.e.snap_head) {
                s.lent_hold = true;
                if (!s.lst.hold_t0_us) { s.lst.hold_t0_us = mono_us(); ++s.lst.hold_n; }   /* tp8 loop P70: the hold's time, for its lanes line */
                why = LaneSet::kSnap;
                break;
            }
        }
        if (why < 0 && !tok && p < (dpiece ? s.bi_end : target) && j >= order.size()) why = LaneSet::kNoLane;
        if (dpiece && rows > 0) lanes_->note_dpiece_locked();
        if (why >= 0) lane_why(s, why);
        s.lst.lent += (int32_t)undo.to.size();
        if (!any) {
            if (fresh_floor) kv_->set_keep_floor(r.id, -1);
            continue;
        }
        if (own_snap) {   /* tp8 loop P70: a piece after this entry's chunk is lent: its snapshot is saved by node part */
            e.snap_head = true;
            ++s.lst.snap_head;
        }
        undo.rows = rows;
        undo.tok = tok;
        lane_lent_now_.push_back(std::move(undo));
        lanes_->note_lent_locked(rows, tok);
        s.lent_tok = s.lent_tok || tok;
        s.lent_next = (int64_t)e.ctx_len + e.n_tokens;
        kv_->set_keep_floor(r.id, real);
    }
    /* tp8 loop P59 (a): this lane's own prompt chunks that run in this MIXED step beside its decode sequences (not the ones M8 lends
     * whole to a BG lane: they leave the plan below) */
    if (dec_seqs > 0)
        for (size_t ei = 0; ei < plan_.e.size(); ++ei) {
            const StepEntry& e = plan_.e[ei];
            if (e.home >= 0 || !e.is_prefill || e.slot < 0 || (size_t)e.slot >= reqs_.size() || !reqs_[(size_t)e.slot] ||
                !reqs_[(size_t)e.slot]->req || std::find(bg_out.begin(), bg_out.end(), ei) != bg_out.end())
                continue;
            SchedReq& c = *reqs_[(size_t)e.slot];
            ++c.lst.mixed;
            c.lst.mixed_seqs += dec_seqs;
            c.lst.mixed_rows += dec_rows;
        }
    if (!bg_out.empty()) lane_bg_drop(bg_out);
    /* tp8 loop P59b: a step whose own chunk of a continuing prompt left for a BG lane (or was held for one) arms no --prefill-interleave
     * hold -- the arm (step(), before this walk) read the chunk; with no such chunk left in the plan the step carries none, so the
     * home plans the prompt again at its next step (lent pieces: once they are taken) */
    if ((long_out || lba_out_) && il_now_ != 0) {   /* tp8 loop P86: a chunk LBA's early walk took out (lane_lba_early) counts too */
        bool continues = false;
        for (const StepEntry& x : plan_.e)
            if (x.is_prefill && !x.produces_token && x.home < 0) continues = true;
        if (!continues) interleave_left_ = 0;
    }
}

/* tp8 loop P59b (lever LBG, fn4 pp_long_bg N): entry e -- a chunk this decode lane planned beside its decode rows (a MIXED step) of a
 * prompt that continues past it -- leaves the step: the prompt's rows from e.ctx_len are planned again as the chunks an idle engine
 * plans there WITHOUT a span (lane_alone_chunk: the checkpoint-interval grid, the tail, the prompt's end -- the pieces one process
 * plans beside other work, at most the shared budget) and lent one a lane, in the planning order, to the first N BG lanes that are
 * IDLE (an empty inbox and no step in flight: a newcomer waiting there keeps its place, M8 / D11); a KV refusal (never preempt), a BG
 * lane's slab rows (D47) or a snapshot at h > 0 (lent_hold) stops the walk as lane_split_own's. Nothing lent for want of an idle BG
 * lane: e is HELD (2) -- out of this step, planned again at the next, so the prompt waits for a BG lane instead of riding a ~2k-row
 * MIXED step and arming --prefill-interleave's decode-only steps (which would stop every LBG walk on the lane) -- while pieces of it are
 * in flight, else up to RADIANCE_PP_LONG_BG_HOLD_MS (default 5000) from its first such hold. After that, or on a KV / slab refusal with
 * nothing in flight: 0, e stays (today's MIXED step). 1 / 2: the caller drops e (lane_bg_drop: the step goes out with its decode rows alone). Its rows, KV and snapshot
 * reservation are untouched by the drop (a plan bumps no n_computed; D11's argument), the pieces are the walk's own (Piece, the
 * home's commit by lane_piece_done), so the tokens are one process's (rule A). The lock is held. */
int Scheduler::lane_long_bg(StepEntry& e, int n_bg, bool lbn, bool lbt) {
    SchedReq& s = *reqs_[(size_t)e.slot];
    Request& r = *s.req;
    {   /* tp8 loop P107 (PREFILL round 105, reading aid): its chunk went through an LBG walk in this plan; the gap since the last one */
        const int64_t now = std::max<int64_t>(mono_us(), 1);
        if (s.long_ep_us > 0 && s.long_walk_us > 0) s.long_gap_us = std::max(s.long_gap_us, now - s.long_walk_us);
        s.long_walk_tag = plan_tag_;
        s.long_walk_us = now;
    }
    const int b0 = lanes_->bg_lane();
    if (b0 < 0 || n_bg <= 0) return 0;
    if (r.embed || r.media || r.token_scores || r.n_draft != 0 || s.lent_hold || s.lent_pending > 0 || s.lent_tok) return 0;
    /* tp8 loop P67 (lever RBG): a follow-up turn's first chunk -- its admission's snapshot restore goes with the first piece (pinned until
     * that piece commits); such an entry is never HELD (the restore was consumed by this plan: a later plan would run without it) */
    const int32_t rst = e.ckpt_restore;
    if (rst >= 0 && (fn4::pp_bg_restore() <= 0 || !pc_)) return 0;
    if (!s.lst.t0_us) s.lst.t0_us = mono_us();
    const std::vector<int>& order = lanes_->planners_locked();
    const bool hold = lanes_->head_state();
    const int64_t target = s.seq_len();
    const int64_t base = geo_.shared_tok > 0 ? std::min<int64_t>(cfg_.max_tok, geo_.shared_tok) : cfg_.max_tok;
    /* tp8 loop P79b (lever LBW, fn4 pp_long_bg + 64): an idle BG lane's piece is the span piece an idle engine plans from there (one
     * process's grid for this prompt alone, as CDP's lent chunks); a piece wider than the shared budget is that BG step's one sequence
     * (lane_reserve), which a raised BG room (RADIANCE_PP_BG_ROOM: newcomers join a busy BG inbox) would break -- then no-span pieces */
    const bool lbw = fn4::long_bg_lbw(fn4::pp_long_bg()) && lanes_->bg_room() == 0;
    /* The committed end, below which no piece in flight reads (this step's bump undone): the keep floor, as a lend's */
    int64_t real = r.n_computed;
    for (const auto& [slot, rows] : lane_bump_)
        if (slot == e.slot) real -= rows;
    const bool fresh_floor = s.lent == 0;
    if (fresh_floor) kv_->set_keep_floor(r.id, real);
    LaneLent undo;
    undo.slot = e.slot;
    undo.seq = e.seq;
    undo.lent = s.lent;
    undo.lent_pending = s.lent_pending;
    undo.lent_tok = s.lent_tok;
    undo.lent_next = s.lent_next;
    undo.lent_hold = s.lent_hold;
    int64_t p = e.ctx_len, rows = 0;
    bool tok = false;
    int why = -1;
    for (size_t j = 0; j < order.size() && p < target; ++j) {
        const bool first_rst = rst >= 0 && p == e.ctx_len;   /* tp8 loop P67: this piece carries the restore */
        const int to = order[j];
        if (!lanes_->is_bg(to) || to - b0 >= n_bg || !lanes_->bg_idle_locked(to)) continue;
        int64_t ck = -1;
        int64_t n = lane_alone_chunk(s, r, target, p, &ck, /*no_span=*/true);
        bool span_piece = false;
        if (lbw && n > 0 && n <= base) {   /* tp8 loop P79b (LBW): the span piece, if longer (the BG lane is idle: checked above) */
            int64_t ck2 = -1;
            const int64_t n2 = lane_alone_chunk(s, r, target, p, &ck2, /*no_span=*/false);
            if (n2 > n && n2 <= cfg_.max_tok) {
                n = n2;
                ck = ck2;
                span_piece = true;
            }
        }
        if (n <= 0 || (n > base && !span_piece)) {   /* a piece past the shared budget (an interval wider than it): never lent, and no hold for it */
            if (n > base) why = LaneSet::kWideBusy;
            break;
        }
        if ((int64_t)lanes_->inbox_n_locked(to) + 1 > lanes_->bg_rows(cfg_.max_seqs)) {   /* tp8 loop D47: the BG lane's slab rows */
            lanes_->note_bg_rows_kept_locked();
            why = LaneSet::kRoom;
            break;
        }
        if (kv_->ensure_from(r.id, p + n, p) < 0) {   /* never preempt for a lent piece */
            why = LaneSet::kKv;
            break;
        }
        if (first_rst && !pc_->pin_snapshot(rst)) {   /* tp8 loop P67: no snapshot in the slot (never: handed out by this plan) */
            why = LaneSet::kKv;
            break;
        }
        LaneSet::Piece pc;
        pc.home = lane_;
        pc.e = e;
        pc.e.ctx_len = (int32_t)p;
        pc.e.n_tokens = (int32_t)n;
        pc.e.produces_token = p + n >= target;
        pc.e.dev = false;
        pc.e.ckpt_restore = first_rst ? rst : -1;
        pc.e.ckpt_slot = -1;
        pc.e.ckpt_tok = -1;
        pc.e.snap_head = false;   /* tp8 loop P70: a piece carries its own (set below), never its home entry's */
        pc.e.n_accepted = 1;
        /* tp8 loop D129 (lever CRL): a cone replay's walk -- a piece is a replay chunk while it starts below the replay's end (its rows then
         * end at cr_end at the latest: lane_alone_chunk's chunk_end), the prompt's ordinary piece from there (the batch maps no slot -1 for
         * it); the home entry's own flag (e.cr_replay = r.cr_end > n_computed) is the first piece's */
        if (e.cr_replay) {
            pc.e.cr_replay = r.cr_end > p;
            lanes_->note_crl_locked(pc.e.cr_replay ? LaneSet::kCrlPieces : LaneSet::kCrlAfter);
            if (pc.e.cr_replay) lanes_->note_crl_locked(LaneSet::kCrlRows, n);
        }
        /* its snapshot, reserved as the home's plan reserves one; commit_checkpoint at its commit (lane_piece_done) */
        if (ck > 0) reserve_ckpt(pc.e, r, ck, (int32_t)(ck - p - 1));
        /* tp8 loop P70: as lane_split_own's walk */
        if (hold && pc.e.ckpt_slot >= 0 && snap_head_ok(pc.e, r)) {
            pc.e.snap_head = true;
            ++s.lst.snap_head;
        }
        lanes_->lend_locked(to, pc);
        if (first_rst) {   /* tp8 loop P67 (lever RBG) */
            undo.restore = rst;
            ++s.lst.lent_restore;
            rbh_lent(s, rst);   /* tp8 loop P77: the piece's own pin holds the slot now */
            if (lanes_->note_rbg_locked(false))
                RAD_INFO("lanes: lever RBG (fn4 pp_bg_restore, tp8 loop P67): request %llu's first piece [%lld, %lld) beside lane %d's decode "
                         "rows lent to idle BG lane %d WITH its snapshot restore (slot %d, pinned until the piece commits) -- the first "
                         "such restore of the run", (unsigned long long)r.id, (long long)p, (long long)(p + n), lane_, to, (int)rst);
        }
        if (lanes_->note_long_bg_locked(n))
            RAD_INFO("lanes: lever LBG (fn4 pp_long_bg, tp8 loop P59b): request %llu's chunk [%lld, %lld) beside lane %d's decode rows lent "
                     "to idle BG lane %d -- a long prompt's chunks under load go as interval-grid pieces to the first %d BG lane(s) that "
                     "are idle (the first such piece of the run)", (unsigned long long)r.id, (long long)p, (long long)(p + n), lane_, to,
                     std::min(n_bg, lanes_->bg_n()));
        if (span_piece) {   /* tp8 loop P79b (lever LBW) */
            ++s.lst.lbw;
            if (lanes_->note_lbw_locked(n, n > base))
                RAD_INFO("lanes: lever LBW (fn4 pp_long_bg + 64, tp8 loop P79b): request %llu's piece [%lld, %lld) to idle BG lane %d is the "
                         "span piece an idle engine plans there (%lld rows; the shared budget %lld) -- the first such piece of the run",
                         (unsigned long long)r.id, (long long)p, (long long)(p + n), to, (long long)n, (long long)base);
        }
        undo.to.emplace_back(to, pc.e.ctx_len);
        s.lent += (int32_t)n;
        ++s.lent_pending;
        ++s.lst.long_bg;
        rows += n;
        p += n;
        if (pc.e.produces_token) { tok = true; break; }
        if (hold && pc.e.ckpt_slot >= 0 && !pc.e.snap_head) {
            s.lent_hold = true;
            if (!s.lst.hold_t0_us) { s.lst.hold_t0_us = mono_us(); ++s.lst.hold_n; }   /* tp8 loop P70: the hold's time, for its lanes line */
            why = LaneSet::kSnap;
            break;
        }
    }
    if (why >= 0) lane_why(s, why);
    if (rows == 0) {
        if (fresh_floor) kv_->set_keep_floor(r.id, -1);
        /* tp8 loop R79 (lever LBT): planned through the hold for the idle BG lanes only -- nothing lent: dropped, no hold or home counted */
        if (lbt) return 3;
        /* tp8 loop P67: a restore entry is never held -- it runs home now, as without the lever; tp8 loop P77 (lever RBH, fn4
         * pp_bg_restore 2): held for an idle BG lane instead when nothing refused it (why < 0: none idle), its snapshot pinned */
        /* tp8 loop P107 (HXP, pp_long_bg + 4096): a time hold whose bound ran out earlier in THIS plan (lever LBA's early walk, then
         * lane_split_own's: two walks a plan) stays out -- the chunk runs home in this plan, counted once (at the expiry) */
        const bool expired_here = s.long_exp_tag == plan_tag_;
        const bool hxp = expired_here && fn4::long_bg_hxp(fn4::pp_long_bg());
        if (rst >= 0) {
            if (why < 0 && !hxp && lane_rbh_hold(e)) return 2;
            if (hxp && why < 0) {
                ++s.lst.hxp_stood;
                lanes_->note_hxp_locked(true);
                return 0;
            }
            s.long_hold_us = 0;
            ++s.lst.long_home;
            lanes_->note_long_home_locked();
            return 0;
        }
        /* no idle BG lane (not a refusal): wait for one -- while pieces of it are in flight, else up to RADIANCE_PP_LONG_BG_HOLD_MS from its
         * first such hold (a BG step ends within ~0.3-0.6 s on the cards) */
        bool wait = s.lent > 0;
        /* tp8 loop R79 (lever LBN, pp_long_bg + 32): no time hold -- with nothing of it in flight it runs home at once */
        if (!wait && why < 0 && lanes_->long_hold_ms() > 0 && !lbn) {
            if (hxp) {   /* tp8 loop P107: the expiry stands */
                ++s.lst.hxp_stood;
                lanes_->note_hxp_locked(true);
                return 0;
            }
            const int64_t now = std::max<int64_t>(mono_us(), 1);
            if (s.long_hold_us <= 0) {
                s.long_hold_us = now;
                if (expired_here) {   /* tp8 loop P107: today's form re-arms the window its bound closed in this same plan */
                    ++s.lst.hxp_rearm;
                    lanes_->note_hxp_locked(false);
                } else {
                    s.long_ep_us = 0;   /* tp8 loop P107: a fresh window outside an expiry's plan opens a new episode (a stale stamp dropped) */
                }
            }
            wait = now - s.long_hold_us < lanes_->long_hold_ms() * 1000;
            if (wait && s.long_ep_us <= 0) {   /* tp8 loop P107: an episode opens at its first hold */
                s.long_ep_us = now;
                s.long_gap_us = 0;
                s.ep_unwalked[0] = s.ep_unwalked[1] = s.ep_unwalked[2] = 0;
            }
            if (!wait) s.long_exp_tag = plan_tag_;                /* tp8 loop P107: the bound ran out in this plan */
        }
        if (wait) {
            ++s.lst.long_held;
            lanes_->note_long_held_locked();
            return 2;
        }
        s.long_hold_us = 0;
        ++s.lst.long_home;
        lanes_->note_long_home_locked();
        return 0;
    }
    s.long_hold_us = 0;
    long_ep_end(s, /*lent=*/true);   /* tp8 loop P107 */
    s.lst.lent += (int32_t)undo.to.size();
    undo.rows = rows;
    undo.tok = tok;
    lane_lent_now_.push_back(std::move(undo));
    lanes_->note_lent_locked(rows, tok);
    s.lent_tok = s.lent_tok || tok;
    s.lent_next = e.ctx_len;
    kv_->set_keep_floor(r.id, real);
    return 1;
}

/* tp8 build lane (lever LBP, fn4 pp_lbp 1; item 2 = FINDINGS PREFILL NOTE 09:05: the follower's X1 wait in BG stretches is 88 % the pieces'
 * own receive spin). LBG lends a prompt's next pieces only at its home decode lane's plan (lane_split_own -> lane_long_bg), so a BG lane
 * that committed a piece waits for the home's next plan -- up to a decode cycle beside BG (~200 ms) -- before the next piece's head goes to
 * the leader's stream: the follower runs out of BG bodies and spins at the next piece's segment 0. Here the engine, about to plan an idle
 * BG lane with an empty inbox, has each decode lane lend its running LBG prompt's next pieces at once: the same walk (lane_long_bg with
 * lbt: nothing lent = nothing counted), from n_computed + the rows already lent (in flight), so the pieces are the one-process grid's
 * and follow every piece of the prompt in position order (each earlier piece was taken by its BG lane: lent_pending 0, its head on the
 * stream before this one's; the tails go oldest first). Not for a prompt whose own chunk rides this lane's step in flight (its rows are
 * not in n_computed + lent until that commit), nor one LBG has not begun (admissions stay the home's), nor a held / restoring / cone-
 * replay / sat-out one. The home's undo records (lane_lent_now_) are its own plan's and stay. Order of issue only (rule A). The lock is
 * taken here (the engine thread, outside any plan). RADIANCE_PP_LBP_TEST_MUT=1 (host tests' negative control): from n_computed only,
 * the rows in flight forgotten (the pieces then overlap: caught by the lanes' order check / the tokens). */
/* tp8 build lane (lever LBP): is running slot `slot` a prompt a pull may lend from now? -1 = yes (*p_out its first row to lend, *left_out
 * its rows left = target - p), -2 = decoding (not asked), else the lbp_why_ index it was passed over for. Under mu_. tp8 loop PREFILL
 * round 97 (lever LBO): one check for the pull and for lbp_least_left. */
int Scheduler::lbp_check(int32_t slot, bool mut, int64_t* p_out, int64_t* left_out) const {
    if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) return -2;
    const SchedReq& s = *reqs_[(size_t)slot];
    if (!s.req || !s.running) return -2;
    const Request& r = *s.req;
    const int64_t target = s.seq_len();
    const int64_t p = r.n_computed + (mut ? 0 : (int64_t)s.lent);
    if (!(r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < target)) return -2;   /* decoding (not asked) */
    if (p >= target || !(p < (int64_t)r.prompt.size() || p + 1 < target)) return 1;   /* every row lent */
    if (s.lst.long_bg <= 0) return 0;
    if (r.embed || r.media || r.token_scores || r.n_draft != 0) return 3;
    if (s.lent_hold || s.lent_pending > 0 || s.lent_tok) return 2;
    if (s.ckpt_src >= 0 || s.bypass_run || r.cr_end > p || srf_sits_out(slot) || srb_sits_out(slot)) return 3;
    for (const StepEntry& pe : plan_.e)   /* its own chunk in this lane's step in flight (or the last plan's): its rows are not lent */
        if (pe.home < 0 && pe.slot == slot) return 4;
    if (p_out) *p_out = p;
    if (left_out) *left_out = target - p;
    return -1;
}

/* tp8 loop PREFILL round 97 (lever LBO, fn4 pp_lbp 2): the fewest rows left of this decode lane's prompts a pull may lend from now (-1:
 * none) -- the engine asks every decode lane and pulls from the one with the fewest first (SRB's order over the lanes). Takes the lock;
 * counts nothing. */
int64_t Scheduler::lbp_least_left() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!lanes_ || n_lanes_ <= 1 || !lanes_->split_on()) return -1;
    if (lanes_->is_bg(lane_) || lanes_->relay_bg(lane_) || lanes_->parked(lane_)) return -1;
    int64_t best = -1;
    for (int32_t slot : running_) {
        int64_t left = -1;
        if (lbp_check(slot, false, nullptr, &left) == -1 && (best < 0 || left < best)) best = left;
    }
    return best;
}

int Scheduler::lbp_pull(int64_t* rows_out, bool srb_order) {
    if (rows_out) *rows_out = 0;
    std::lock_guard<std::mutex> lk(mu_);
    if (!lanes_ || n_lanes_ <= 1 || !lanes_->split_on() || lanes_->planners_locked().empty()) return 0;
    if (lanes_->is_bg(lane_) || lanes_->relay_bg(lane_) || lanes_->parked(lane_)) return 0;
    const int v = fn4::pp_long_bg();
    const int n_bg = fn4::long_bg_lanes(v);
    const bool lbn = fn4::long_bg_lbn(v);
    const int b0 = lanes_->bg_lane();
    if (n_bg <= 0 || b0 < 0) return 0;
    bool idle = false;
    for (int l : lanes_->planners_locked())
        if (lanes_->is_bg(l) && l - b0 < n_bg && lanes_->bg_idle_locked(l)) idle = true;
    if (!idle) return 0;
    static const bool mut = [] {
        const char* e = std::getenv("RADIANCE_PP_LBP_TEST_MUT");
        return e && e[0] == '1' && !e[1];
    }();
    std::vector<LaneLent> keep;   /* the home's own plan's undo records stay as they were */
    keep.swap(lane_lent_now_);
    int got_pieces = 0;
    int64_t got_rows = 0;
    /* one prompt's pull (the walk this lane's next plan would make); true when it lent */
    auto try_slot = [&](int32_t slot, int64_t p) {
        SchedReq& s = *reqs_[(size_t)slot];
        Request& r = *s.req;
        const int64_t target = s.seq_len();
        int64_t ck = -1;
        const int64_t had = r.n_computed;
        r.n_computed = p;   /* lane_long_bg reads the request at the planned position, as inside a plan (lane_plan_begin's bump) */
        const int64_t want = lane_alone_chunk(s, r, target, p, &ck, /*no_span=*/true);
        r.n_computed = had;
        if (want <= 0) { ++lbp_why_[5]; return false; }
        StepEntry e;
        e.req = &r;
        e.seq = r.id;
        e.slot = slot;
        e.card = s.card;
        e.n_tokens = (int32_t)want;
        e.ctx_len = (int32_t)p;
        e.n_spec = 0;
        e.n_accepted = 1;
        e.conv_cursor = s.conv_cursor;
        e.draft = s.draft;
        e.n_draft = s.n_draft;
        e.is_prefill = true;
        e.cr_replay = false;
        e.produces_token = p + want >= target;
        e.ckpt_restore = -1;
        const int64_t lent0 = s.lent;
        /* lane_long_bg's keep floor ('the committed end, below which no piece in flight reads'): lane_bump_ is empty outside a plan */
        if (lane_long_bg(e, n_bg, lbn, /*lbt=*/true) == 1) {
            got_rows = (int64_t)s.lent - lent0;
            got_pieces = std::max<int>(1, (int)(lane_lent_now_.empty() ? 1 : lane_lent_now_.back().to.size()));
            return true;
        }
        ++lbp_why_[6];
        return false;
    };
    if (!srb_order) {   /* pp_lbp 1: running_'s order, the first prompt that lends (each one asked before it counted) */
        for (size_t k = 0; k < running_.size() && got_pieces == 0; ++k) {
            int64_t p = 0;
            const int w = lbp_check(running_[k], mut, &p, nullptr);
            if (w >= 0) ++lbp_why_[w];
            if (w == -1) {
                const bool ov = mut && reqs_[(size_t)running_[k]]->lent > 0;   /* host tests: the mutant pulls over rows in flight */
                if (try_slot(running_[k], p) && ov) ++lbp_mut_ov_;
            }
        }
    } else {   /* lever LBO (pp_lbp 2): the fewest rows left first (ties: running_'s order); every prompt asked counts */
        std::vector<std::tuple<int64_t, size_t, int32_t, int64_t>> cand;   /* (rows left, running_ index, slot, first row) */
        for (size_t k = 0; k < running_.size(); ++k) {
            int64_t p = 0, left = -1;
            const int w = lbp_check(running_[k], mut, &p, &left);
            if (w >= 0) ++lbp_why_[w];
            if (w == -1) cand.emplace_back(left, k, running_[k], p);
        }
        std::sort(cand.begin(), cand.end());
        for (size_t k = 0; k < cand.size() && got_pieces == 0; ++k) {
            const bool ov = mut && reqs_[(size_t)std::get<2>(cand[k])]->lent > 0;   /* host tests: as above */
            if (try_slot(std::get<2>(cand[k]), std::get<3>(cand[k])) && ov) ++lbp_mut_ov_;
        }
    }
    lane_lent_now_.swap(keep);
    if (got_pieces > 0) {
        ++lbp_n_;
        lbp_pieces_ += got_pieces;
        lbp_rows_ += got_rows;
    } else {
        ++lbp_none_;
    }
    if (rows_out) *rows_out = got_rows;
    return got_pieces;
}

/* tp8 dev M8: entry e (a newcomer's whole rest beside this lane's decoders) lent whole to a BG lane -- the first one in this
 * plan's planning order (idle ones first) with room; else e stays (today's MIXED step). True when lent: the caller takes e out of the
 * plan (lane_bg_drop). The piece is e itself -- the rows, the snapshot (lever TI's inner tail: committed by lane_piece_done) --
 * so every boundary is the one this lane's own plan cut. */
bool Scheduler::lane_split_bg(StepEntry& e, int* why) {
    SchedReq& s = *reqs_[(size_t)e.slot];
    Request& r = *s.req;
    if (why) *why = -1;
    if (r.embed || r.media || r.token_scores || r.n_draft != 0 || s.lent_hold || s.lent_pending > 0 || s.lent > 0) return false;
    /* tp8 loop P67 (lever RBG, fn4 pp_bg_restore 1): a follow-up turn's whole rest goes WITH its snapshot restore (pinned below until the
     * piece commits); 0: it stays home, as before */
    const int32_t rst = e.ckpt_restore;
    if (rst >= 0 && (fn4::pp_bg_restore() <= 0 || !pc_)) {
        lanes_->note_bg_skip_locked(LaneSet::kBgRestore);
        if (why) *why = LaneSet::kBgRestore;
        return false;
    }
    const std::vector<int>& order = lanes_->planners_locked();
    const int64_t n = e.n_tokens;
    /* tp8 loop P23 (RADIANCE_PP_BG_ROOM=N): up to N rows (<= MNBT) in a BG lane's inbox, so newcomers batch into its next step;
     * P23b (RADIANCE_PP_BG_JOIN_MS=N): past today's room (`base`) only while the BG lane's step in flight ends within N ms */
    const int64_t base = geo_.shared_tok > 0 ? std::min<int64_t>(cfg_.max_tok, geo_.shared_tok) : cfg_.max_tok;
    const int64_t cap = lanes_->bg_room_cap(base, cfg_.max_tok);
    const int64_t join_us = lanes_->bg_join_ms() * 1000, now_j = join_us > 0 ? mono_us() : 0;
    auto room = [&](int l, int64_t rows) {
        const int64_t in = lanes_->inbox_rows_locked(l);
        if (in + rows > cap || (int64_t)lanes_->inbox_n_locked(l) + 1 > cfg_.max_seqs) return false;
        if ((int64_t)lanes_->inbox_n_locked(l) + 1 > lanes_->bg_rows(cfg_.max_seqs)) {   /* tp8 loop D47: the BG lane's slab rows */
            lanes_->note_bg_rows_kept_locked();
            return false;
        }
        if (join_us <= 0 || in + rows <= base) return true;
        const int64_t rem = lanes_->bg_remaining_us_locked(l, now_j);
        const bool ok = rem <= join_us;   /* -1: no measurement yet -> joins */
        lanes_->note_bg_join_locked(ok);
        return ok;
    };
    /* the BG lanes in this plan's planning order (the order they take their inboxes in) */
    std::vector<int> bgo;
    for (int l : order)   /* tp8 loop D137 (BGN, fn4 pp_long_bg + 16384): only the first N BG lanes */
        if ((lanes_->is_bg(l) && lanes_->bg_usable(l)) || lanes_->relay_bg(l)) bgo.push_back(l);   /* tp8 MERGE bit 32: a relay lane after the idle BG lanes */
    /* tp8 loop D146 (lever BGC, pp_bg_room + 1048576 x K): while K or more BG lanes are busy, the busy ones first (their planning
     * order kept: the oldest step first), so this newcomer rides a BG pass that other newcomers ride too; with P23b's join window
     * a busy lane whose step in flight is not predicted to commit within it stays behind the idle ones (as today) */
    bool bgc = false;
    if (const int K = lanes_->bg_coal(); K > 0 && bgo.size() >= 2 && !lanes_->bg_split()) {
        int busy = 0;
        for (int l : bgo)
            if (lanes_->is_bg(l) && !lanes_->bg_idle_locked(l)) ++busy;
        if (busy >= K) {
            const int64_t jus = lanes_->bg_join_ms() * 1000, now_c = jus > 0 ? mono_us() : 0;
            auto first = [&](int l) {
                if (!lanes_->is_bg(l) || lanes_->bg_idle_locked(l)) return false;
                if (jus <= 0) return true;
                const int64_t rem = lanes_->bg_remaining_us_locked(l, now_c);
                return rem <= jus;   /* -1: no measurement yet; 0: only an inbox, no step in flight */
            };
            std::stable_partition(bgo.begin(), bgo.end(), first);
            bgc = true;
            lanes_->note_bgc_locked(LaneSet::kBgcPlans);
        }
    }
    /* tp8 dev M8 (RADIANCE_PP_BG_SPLIT=1, two BG lanes or more): the entry cut at the 512-grid point nearest its middle (>= 128
     * rows a side: M5b's cut, answer-neutral by the cards' lq21 lid576), the first piece to the first BG lane in the order with
     * room, the rest (its first token, the snapshot when it lies there) to a later one: piece 1's leader tail runs beside piece
     * 2's follower segments, and each segment is half a whole one's. Else: whole, to one BG lane. */
    int64_t x = 0;
    int to = -1, to2 = -1;
    if (lanes_->bg_split() && bgo.size() >= 2) {
        constexpr int64_t G = 512, kMin = 128;
        const int64_t c0 = e.ctx_len, end = c0 + n;
        for (int64_t g = (c0 + kMin + G - 1) / G * G; g <= end - kMin; g += G)
            if (!x || std::llabs(g - (c0 + end) / 2) < std::llabs(x - (c0 + end) / 2)) x = g;
        /* a snapshot inside the first piece keeps the entry whole (its next piece would wait for its commit at h > 0) */
        if (x && e.ckpt_slot >= 0 && c0 + e.ckpt_tok + 1 <= x) x = 0;
        if (x) {
            /* tp8 loop D62 (pp_bg_split 2): both pieces' lanes idle -- an empty inbox and no BG step in flight -- else whole */
            const bool idle_only = lanes_->bg_split() == 2;
            bool busy = false;
            size_t k = 0;
            for (; k < bgo.size() && to < 0; ++k) {
                if (idle_only && !lanes_->bg_idle_locked(bgo[k])) { busy = true; continue; }
                if (room(bgo[k], x - c0)) to = bgo[k];
            }
            for (; k < bgo.size() && to2 < 0; ++k) {
                if (idle_only && !lanes_->bg_idle_locked(bgo[k])) { busy = true; continue; }
                if (room(bgo[k], end - x)) to2 = bgo[k];
            }
            if (to < 0 || to2 < 0) {
                x = 0;
                to = to2 = -1;
                lanes_->note_bg_skip_locked(busy ? LaneSet::kBgSplitBusy : LaneSet::kBgSplitRoom);
            }
        }
    }
    if (!x)
        for (int l : bgo)
            if (room(l, n)) { to = l; break; }
    if (bgc && to >= 0)   /* tp8 loop D146: where the newcomer went under BGC */
        lanes_->note_bgc_locked(lanes_->is_bg(to) && !lanes_->bg_idle_locked(to) ? LaneSet::kBgcBusy : LaneSet::kBgcIdle);
    if (to < 0) {
        lanes_->note_bg_skip_locked(!bgo.empty() ? LaneSet::kBgRoom : LaneSet::kBgOrder);
        if (why) *why = !bgo.empty() ? LaneSet::kBgRoom : LaneSet::kBgOrder;
        return false;
    }
    /* tp8 loop P67: the snapshot this plan's lookup handed out stays in its slot past the next lane's plan (begin_step) */
    if (rst >= 0 && !pc_->pin_snapshot(rst)) {
        lanes_->note_bg_skip_locked(LaneSet::kBgRestore);
        if (why) *why = LaneSet::kBgRestore;
        return false;
    }
    /* tp8 dev D11: a held newcomer's hold ends here, lent */
    if (s.bg_hold_us > 0) {
        lanes_->note_hold_end_locked(true, std::max<int64_t>(0, mono_us() - s.bg_hold_us));
        s.bg_hold_us = 0;
    }
    /* The committed end, below which nothing in flight reads (this step's bump undone): the keep floor, as a lend's */
    int64_t real = r.n_computed;
    for (const auto& [slot, rows] : lane_bump_)
        if (slot == e.slot) real -= rows;
    kv_->set_keep_floor(r.id, real);
    LaneLent undo;
    undo.slot = e.slot;
    undo.seq = e.seq;
    undo.lent = s.lent;
    undo.lent_pending = s.lent_pending;
    undo.lent_tok = s.lent_tok;
    undo.lent_next = s.lent_next;
    undo.lent_hold = s.lent_hold;
    LaneSet::Piece pc;
    pc.home = lane_;
    pc.e = e;
    pc.e.dev = false;
    pc.e.ckpt_restore = rst;   /* tp8 loop P67: -1 without lever RBG (a restore entry stayed home above) */
    pc.e.n_accepted = 1;
    undo.restore = rst;
    if (x) {   /* RADIANCE_PP_BG_SPLIT: [c, x) without a token or a snapshot, then [x, end) with both */
        LaneSet::Piece p1 = pc;   /* (and the restore, under lever RBG: the first piece's head restores) */
        p1.e.n_tokens = (int32_t)(x - e.ctx_len);
        p1.e.produces_token = false;
        p1.e.ckpt_slot = -1;
        p1.e.ckpt_tok = -1;
        lanes_->lend_locked(to, p1);
        undo.to.emplace_back(to, p1.e.ctx_len);
        ++s.lent_pending;
        pc.e.ckpt_restore = -1;
        pc.e.ctx_len = (int32_t)x;
        pc.e.n_tokens = (int32_t)(e.ctx_len + n - x);
        if (pc.e.ckpt_slot >= 0) pc.e.ckpt_tok = (int32_t)(e.ckpt_tok - (x - e.ctx_len));
        to = to2;
        lanes_->note_bg_split_locked();
    }
    pc.whole = !x;   /* tp8 loop D146b: a whole newcomer (BGH may hold it for company) */
    lanes_->lend_locked(to, pc);
    undo.to.emplace_back(to, pc.e.ctx_len);
    s.lent += (int32_t)n;
    ++s.lent_pending;
    undo.rows = n;
    undo.tok = true;
    lane_lent_now_.push_back(std::move(undo));
    lanes_->note_lent_locked(n, true);
    lanes_->note_bg_locked(n);
    ++s.lst.lent;
    if (rst >= 0) {   /* tp8 loop P67 (lever RBG) */
        ++s.lst.lent_restore;
        rbh_lent(s, rst);   /* tp8 loop P77: the piece's own pin holds the slot now */
        if (lanes_->note_rbg_locked(true))
            RAD_INFO("lanes: lever RBG (fn4 pp_bg_restore, tp8 loop P67): request %llu's rest [%d, %lld) beside lane %d's decode rows lent "
                     "whole to BG lane %d WITH its snapshot restore (slot %d, pinned until the piece commits) -- the first such restore of "
                     "the run", (unsigned long long)r.id, (int)e.ctx_len, (long long)(e.ctx_len + n), lane_, to, (int)rst);
    }
    s.lent_tok = true;
    s.lent_next = e.ctx_len;
    long_ep_end(s, /*lent=*/true);   /* tp8 loop P107: an LBG-held prompt's last rest lent whole (M8) ends its episode */
    /* at W(h > 0, t) a lent snapshot holds its sequence until its commit (lane_split_own's rule) -- it is held anyway (lent_tok) */
    if (lanes_->head_state() && pc.e.ckpt_slot >= 0) s.lent_hold = true;   /* no hold time: the whole rest, nothing after it (P70's line) */
    return true;
}

/* tp8 dev D11 (RADIANCE_PP_BG_HOLD_MS=N): entry e -- a newcomer's whole rest beside this lane's decoders that lane_split_bg found
 * no BG lane with room for (`why` kBgRoom) -- is HELD: left out of this step (true: the caller takes it out of the plan with
 * lane_bg_drop, so the step goes out with its decode rows alone) and planned again at this lane's next step, when a BG lane may
 * take it whole. Its prompt is untouched (a plan bumps no n_computed; the KV it ensured stays its own; a snapshot it reserved is
 * released by the next step's begin as any unsaved reservation), so the entry the next plan makes is the one this plan made:
 * the BG lane, or this lane once the hold has run N ms, runs the same rows at the same cut as today -- exact by construction.
 * False (today's MIXED step): the switch off, another reason (a prefix restore stays home), or the hold ran out. */
bool Scheduler::lane_bg_hold(StepEntry& e, int why) {
    SchedReq& s = *reqs_[(size_t)e.slot];
    const int64_t ms = lanes_->bg_hold_ms();
    const int64_t now = mono_us();
    const bool can = ms > 0 && why == LaneSet::kBgRoom && e.ckpt_restore < 0;
    if (!can || (s.bg_hold_us > 0 && now - s.bg_hold_us >= ms * 1000)) {
        if (s.bg_hold_us > 0) lanes_->note_hold_end_locked(false, std::max<int64_t>(0, now - s.bg_hold_us));
        s.bg_hold_us = 0;
        return false;
    }
    const bool first = s.bg_hold_us <= 0;
    if (first) s.bg_hold_us = now > 0 ? now : 1;
    lanes_->note_hold_locked(first);
    return true;
}

/* tp8 loop P77 (lever RBH, fn4 pp_bg_restore 2; scheduler.h lane_rbh_hold). The restore this plan consumed (e.ckpt_restore, taken off
 * SchedReq::ckpt_src when the entry was made) is set back on the request, so its next plan's entry restores again from the same slot;
 * the slot is pinned once (IPrefixCache::pin_snapshot: past every begin_step until unpinned -- a lookup's hand-out protection ends at the
 * next lane's plan) for the whole hold. Its rows, KV and snapshot reservation are untouched by the drop (D11's argument), so the entry
 * the next plan makes is this one: the restore, rows and cut of the home plan, a later step (rule A). The lock is held. */
bool Scheduler::lane_rbh_hold(StepEntry& e) {
    const int32_t rst = e.ckpt_restore;
    if (rst < 0 || !pc_ || !lanes_ || fn4::pp_bg_restore() < 2 || e.slot < 0 || (size_t)e.slot >= reqs_.size() || !reqs_[(size_t)e.slot])
        return false;
    SchedReq& s = *reqs_[(size_t)e.slot];
    if (!s.req) return false;
    const int64_t ms = lanes_->long_hold_ms();
    const int64_t now = std::max<int64_t>(mono_us(), 1);
    if (s.rbh_pin >= 0 && s.rbh_pin != rst) {   /* never: one restore a request -- release the stale pin, no hold */
        rbh_release(s);
        return false;
    }
    /* tp8 loop P107 (HXP, pp_long_bg + 4096): its bound ran out earlier in this plan -- it stays out (home now, as at the expiry) */
    const bool expired_here = s.long_exp_tag == plan_tag_;
    if (expired_here && fn4::long_bg_hxp(fn4::pp_long_bg())) return false;
    if (s.long_hold_us <= 0) {
        s.long_hold_us = now;
        if (expired_here && ms > 0) {   /* tp8 loop P107: today's form re-arms the window its bound closed in this same plan */
            ++s.lst.hxp_rearm;
            lanes_->note_hxp_locked(false);
        } else {
            s.long_ep_us = 0;   /* tp8 loop P107: a fresh window outside an expiry's plan opens a new episode (a stale stamp dropped) */
        }
    }
    if (ms <= 0 || now - s.long_hold_us >= ms * 1000) {   /* the bound ran out: home now, as at 1 (its pin: Scheduler::step's P77 loop) */
        s.long_hold_us = 0;
        if (ms > 0) s.long_exp_tag = plan_tag_;   /* tp8 loop P107 */
        return false;
    }
    if (s.rbh_pin < 0) {
        if (!pc_->pin_snapshot(rst)) {   /* no snapshot in the slot (never: this plan's lookup or our own pin holds it) */
            s.long_hold_us = 0;
            return false;
        }
        s.rbh_pin = rst;
        lanes_->note_rbh_pin_locked(true);
    }
    s.ckpt_src = rst;   /* the next plan's entry restores (scheduler.cpp: e.ckpt_restore = s.ckpt_src) */
    if (s.long_ep_us <= 0) {   /* tp8 loop P107: an episode opens at its first hold */
        s.long_ep_us = now;
        s.long_gap_us = 0;
        s.ep_unwalked[0] = s.ep_unwalked[1] = s.ep_unwalked[2] = 0;
    }
    ++s.lst.rbh_held;
    if (lanes_->note_rbh_held_locked())
        RAD_INFO("lanes: lever RBH (fn4 pp_bg_restore 2, tp8 loop P77): request %llu's restore entry [%d, %d) beside lane %d's decode rows "
                 "held for a BG lane (no BG lane takes it now; snapshot slot %d pinned across the hold, up to %lld ms) -- the first such hold "
                 "of the run", (unsigned long long)s.req->id, (int)e.ctx_len, (int)(e.ctx_len + e.n_tokens), lane_, (int)rst, (long long)ms);
    return true;
}

void Scheduler::rbh_release(SchedReq& s) {
    if (s.rbh_pin < 0) return;
    if (pc_) pc_->unpin_snapshot(s.rbh_pin);
    if (lanes_) lanes_->note_rbh_pin_locked(false);
    s.rbh_pin = -1;
}

void Scheduler::rbh_lent(SchedReq& s, int32_t rst) {
    if (s.rbh_pin < 0 || s.rbh_pin != rst) return;
    rbh_release(s);
    s.long_hold_us = 0;
    long_ep_end(s, /*lent=*/true);   /* tp8 loop P107 */
    if (lanes_) lanes_->note_rbh_lent_locked();
}

/* tp8 loop P107 (scheduler.h). The lock is held. */
void Scheduler::long_ep_end(SchedReq& s, bool lent) {
    if (s.long_ep_us <= 0) return;
    const int64_t us = std::max<int64_t>(0, mono_us() - s.long_ep_us);
    s.long_ep_us = 0;
    ++(lent ? s.lst.hold_ep_lent : s.lst.hold_ep_home);
    s.lst.hold_ep_max_us = std::max(s.lst.hold_ep_max_us, us);
    /* tp8 loop P107 (round 105 reading aid): the plans its chunk went through no LBG walk and was not planned, the longest gap */
    for (int k = 0; k < 3; ++k) s.lst.ep_unwalked[k] += s.ep_unwalked[k];
    s.lst.ep_gap_max_us = std::max(s.lst.ep_gap_max_us, s.long_gap_us);
    if (lanes_) lanes_->note_hold_ep_locked(lent, us, us > 2 * lanes_->long_hold_ms() * 1000, s.long_gap_us, s.ep_unwalked);
    s.long_gap_us = 0;
    s.ep_unwalked[0] = s.ep_unwalked[1] = s.ep_unwalked[2] = 0;
}

/* tp8 dev M8: the entries lane_split_bg lent whole leave this lane's plan (prompt entries sit after the decode entries, so
 * the decode rows' indices do not move); the entries behind them get their index again, and a step left with decode rows
 * alone goes out as a DECODE step (the counter step() bumped for it moved over). */
void Scheduler::lane_bg_drop(const std::vector<size_t>& at) {
    for (auto it = at.rbegin(); it != at.rend(); ++it) {
        const StepEntry& e = plan_.e[*it];
        if (e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot]) {
            reqs_[(size_t)e.slot]->entry = -1;
            reqs_[(size_t)e.slot]->sched_tokens = 0;
        }
        plan_.n_tok -= e.n_tokens;
        plan_.e.erase(plan_.e.begin() + (ptrdiff_t)*it);
    }
    bool any_pf = false;
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        const StepEntry& e = plan_.e[i];
        if (e.is_prefill) any_pf = true;
        if (e.home < 0 && e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot]) reqs_[(size_t)e.slot]->entry = (int32_t)i;
    }
    if (!any_pf && plan_.phase == RAD_PHASE_MIXED) {
        plan_.phase = RAD_PHASE_DECODE;
        --m_.steps_mixed;
        ++m_.steps_decode;
    }
}

/* tp8 dev M5b: the home's whole-prompt MIXED entry e cut at the 512-grid point nearest its middle with >= 128 rows a side, the
 * rest lent to the first planner whose inbox is empty and that has no request waiting (a borrower carries one piece and
 * plans its own work beside it at the published budget); none such, or no grid point: e stays whole (today's plan). The
 * entry shrinks before the step's rows and the build are counted (Scheduler::step after lane_split_own). */
void Scheduler::lane_split_mixed(StepEntry& e) {
    SchedReq& s = *reqs_[(size_t)e.slot];
    Request& r = *s.req;
    if (r.embed || r.media || r.token_scores || r.n_draft != 0 || s.lent_hold || s.lent_pending > 0) return;
    constexpr int64_t G = 512, kMin = 128;
    const int64_t c = e.ctx_len, end = c + e.n_tokens;
    int64_t x = 0;
    for (int64_t g = (c + kMin + G - 1) / G * G; g <= end - kMin; g += G)
        if (!x || std::llabs(g - (c + end) / 2) < std::llabs(x - (c + end) / 2)) x = g;
    if (!x) return;
    const std::vector<int>& order = lanes_->planners_locked();
    int to = -1;
    for (int l : order) {
        const Scheduler* b = lanes_->lane(l);
        if (lanes_->is_bg(l) && !lanes_->bg_usable(l)) continue;   /* tp8 loop D137 (BGN): only the first N BG lanes */
        if (b && b->waiting_.empty() && lanes_->inbox_n_locked(l) == 0) { to = l; break; }
    }
    if (to < 0) {
        lane_why(s, LaneSet::kNoLane);
        return;
    }
    const int64_t n = end - x;
    if (lanes_->inbox_rows_locked(to) + n > (geo_.shared_tok > 0 ? std::min<int64_t>(cfg_.max_tok, geo_.shared_tok) : cfg_.max_tok)) {
        lane_why(s, LaneSet::kRoom);
        return;
    }
    int64_t real = r.n_computed;
    for (const auto& [slot, rows] : lane_bump_)
        if (slot == e.slot) real -= rows;
    const bool fresh_floor = s.lent == 0;
    if (fresh_floor) kv_->set_keep_floor(r.id, real);
    if (kv_->ensure_from(r.id, end, x) < 0) {
        if (fresh_floor) kv_->set_keep_floor(r.id, -1);
        lane_why(s, LaneSet::kKv);
        return;
    }
    LaneLent undo;
    undo.slot = e.slot;
    undo.seq = e.seq;
    undo.lent = s.lent;
    undo.lent_pending = s.lent_pending;
    undo.lent_tok = s.lent_tok;
    undo.lent_next = s.lent_next;
    undo.lent_hold = s.lent_hold;
    LaneSet::Piece pc;
    pc.home = lane_;
    pc.e = e;
    pc.e.ctx_len = (int32_t)x;
    pc.e.n_tokens = (int32_t)n;
    pc.e.produces_token = true;
    pc.e.dev = false;
    pc.e.ckpt_restore = -1;
    pc.e.ckpt_slot = -1;
    pc.e.ckpt_tok = -1;
    pc.e.snap_head = false;   /* tp8 loop P70: a piece carries its own (set below), never its home entry's */
    pc.e.n_accepted = 1;
    lanes_->lend_locked(to, pc);
    undo.to.emplace_back(to, pc.e.ctx_len);
    s.lent += (int32_t)n;
    ++s.lent_pending;
    undo.rows = n;
    undo.tok = true;
    lane_lent_now_.push_back(std::move(undo));
    lanes_->note_lent_locked(n, true);
    lanes_->note_dpiece_locked();
    ++s.lst.lent;
    s.lent_tok = true;
    s.lent_next = x;
    kv_->set_keep_floor(r.id, real);
    /* the home keeps [c, x): no token this step */
    e.n_tokens = (int32_t)(x - c);
    e.produces_token = false;
    plan_.n_tok -= n;
}

/* A build that failed after lane_split_own lent this lane's newcomers' next chunks: nothing of the step ran, so the
 * chunks it lent come back out of the borrowers' inboxes and each request's lane fields are what they were before the
 * lend; the next step plans and lends anew from the committed end (as on one lane, "the next step re-schedules the
 * same chunks"; the lent chunks' KV stays ensured). Left lent, a borrower would run [p, ...) over the home chunk's
 * rows [c, p) never computed and count them committed. The lock is held. */
void Scheduler::lane_unsplit_own() {
    if (!lanes_) return;
    for (const LaneLent& u : lane_lent_now_) {
        for (const auto& [to, at] : u.to)
            if (!lanes_->unlend_locked(to, lane_, u.seq, at))
                lanes_->note_broken_locked(fmt("lane %d: a failed build could not take back its piece at %d from lane %d's "
                                               "inbox", lane_, (int)at, to));
        lanes_->unnote_lent_locked(u.rows, u.tok);
        if (u.slot < 0 || (size_t)u.slot >= reqs_.size() || !reqs_[(size_t)u.slot]) continue;
        SchedReq& s = *reqs_[(size_t)u.slot];
        s.lent = u.lent;
        s.lent_pending = u.lent_pending;
        s.lent_tok = u.lent_tok;
        s.lent_next = u.lent_next;
        s.lent_hold = u.lent_hold;
        if (!s.lent_hold && s.lst.hold_t0_us) {   /* tp8 loop P70: a hold this failed lend began is no hold */
            s.lst.hold_t0_us = 0;
            if (s.lst.hold_n > 0) --s.lst.hold_n;
        }
        if (s.req && s.lent == 0) kv_->set_keep_floor(s.req->id, -1);
        /* tp8 loop P67 (lever RBG): the restore the piece carried was this plan's -- unpinned, and the hit given back as the failure path
         * gives back a home entry's (Scheduler::step): the request returns to the queue for a fresh lookup */
        if (u.restore >= 0) {
            if (pc_) pc_->unpin_snapshot(u.restore);
            lanes_->note_rbg_back_locked();
            if (s.req) {
                undo_hit(s);
                s.entry = -1;
                s.running = false;
                s.req->state = ReqState::Waiting;
                queue_erase(running_, s.slot);
                queue_insert(waiting_, s.slot);
            }
        }
    }
    lane_lent_now_.clear();
}

/* One of this lane's sequences' pieces, committed in the lane that ran it (its StepResult row
 * `i`): its rows join the prompt, and a piece that produced the first token hands it over as this
 * lane's own commit would. The lock is held. */
void Scheduler::lane_piece_done(const StepEntry& e, int i, const StepResult& res) {
    if (lanes_) lanes_->note_done_locked();
    /* tp8 loop P67 (lever RBG): the piece that restored from a pinned snapshot committed -- both nodes ran the restore */
    if (e.ckpt_restore >= 0) {
        if (pc_) pc_->unpin_snapshot(e.ckpt_restore);
        if (lanes_) lanes_->note_rbg_done_locked();
    }
    auto it = by_id_.find(e.seq);
    if (it == by_id_.end() || !reqs_[(size_t)it->second]) return;
    SchedReq& s = *reqs_[(size_t)it->second];
    if (!s.req) return;
    Request& r = *s.req;
    s.lent = std::max<int32_t>(0, s.lent - e.n_tokens);
    if (e.produces_token) s.lent_tok = false;
    /* tp8 M56: a lent chunk's snapshot (lane_split_own), readable from its commit on, as commit() marks the home's */
    if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0) {
        if (pc_ && r.state == ReqState::Running) pc_->commit_checkpoint(r, (int64_t)e.ctx_len + e.ckpt_tok + 1);
        s.lent_hold = false;
        if (s.lst.hold_t0_us) {   /* tp8 loop P70: the hold ends at the snapshot piece's commit */
            s.lst.hold_us += mono_us() - s.lst.hold_t0_us;
            s.lst.hold_t0_us = 0;
        }
    }
    if (r.state != ReqState::Running) {
        /* Cancelled or failed while the piece ran: its blocks waited for it (in_step). */
        if (s.lent == 0) kv_->set_keep_floor(r.id, -1);
        sweep_deferred();
        return;
    }
    r.n_computed += e.n_tokens;
    publish_chunk_done(s);   /* tp8 loop D55b (RADIANCE_SCHED_PUB_PROMPT=2; else nothing) */
    /* tp8 loop F22 (LaneSet::bg_draft_floor): the drafter's range as this lane's block_end records it for a chunk it ran --
     * the borrower's context pass wrote the piece's drafter rows (the same rows one lane writes: lever PSK-DS's last
     * window + 1 of the entry). Without it a newcomer lent whole has no range at its first block_begin here. */
    if (lanes_ && lanes_->bg_draft_floor()) {
        if (s.draft_hi == 0 && s.draft_lo == 0) {
            s.draft_lo = draft_floor(s, e.ctx_len);
            lanes_->note_bg_floor_locked();
        }
        const int64_t hi = (int64_t)e.ctx_len + e.n_tokens;
        if (hi > s.draft_hi) s.draft_hi = hi;
    }
    kv_->set_keep_floor(r.id, s.lent > 0 ? r.n_computed : -1);
    kv_->trim_window(r.id, r.n_computed);
    server::sink_prompt_progress(r.sink, r.n_computed, (int32_t)r.prompt.size(), r.n_cached);
    if (r.n_computed >= (int64_t)r.prompt.size()) {
        server::sink_prompt_stats(r.sink, (int32_t)r.prompt.size(), r.n_cached);
        publish_prompt_done(s);   /* tp8 loop D55 (off: nothing); its last piece committed in another lane */
    }
    if (!e.produces_token || !res.token) return;
    /* As commit()'s prefill entry that produces a token, then its finish. */
    const int32_t W = conv_window();
    bool overflowed = false, lp_failed = false;
    /* tp8 loop P57 (lever PRD): a replayed prompt's last piece -- its known first output token, nothing sent again */
    const bool rp = s.rp_left() > 0;
    const bool eos = !rp && res.eos && res.eos[i] && !r.ignore_eos;
    if (!s.first_tok_us) s.first_tok_us = mono_us();
    lane_prompt_note(s);
    if (rp) {
        const int64_t d0 = s.rp_diff;
        r.output.push_back(prd_next(s, res.token[i]));
        if (s.rp_diff != d0) ++m_.prd_diff;
    } else {
    r.output.push_back(res.token[i]);
    const TokenLogprobs* lp = res.lp && res.first_row && res.first_row[i] >= 0 && r.sp.n_probs >= 0
                                  ? &res.lp[res.first_row[i]] : nullptr;
    if (lp && lp->token < 0) lp_failed = true;
    else overflowed = !server::sink_push(r.sink, res.token[i], lp);
    }
    s.conv_cursor = (int32_t)((s.conv_cursor + 1) % (W ? W : 1));
    s.n_draft = 0;
    r.n_draft = 0;
    if (rp && s.rp_left() == 0) prd_close(s);
    if (overflowed) close_request(s, ReqState::Failed, "sink_overflow", false);
    else if (lp_failed)
        close_request(s, ReqState::Failed, "logprobs", false, true, RAD_E_STATE,
                      "the logprobs of a token it generated could not be computed");
    else if (server::sink_cancelled(r.sink)) close_request(s, ReqState::Cancelled, "cancelled", false);
    else if (r.max_tokens > 0 && (int64_t)r.output.size() >= r.max_tokens) {
        r.output.resize((size_t)r.max_tokens);
        close_request(s, ReqState::Finished, "length", false);
    } else if (ctx_limit_ > 0 && s.seq_len() >= ctx_limit_) close_request(s, ReqState::Finished, "length", false);
    else if (eos) close_request(s, ReqState::Finished, "stop", false);
    sweep_deferred();
}

/* tp8 prefill P0: LaneSet::kWhyN reasons, in the set (the lanes line) and in the request's own line. */
static_assert(LaneSet::kWhyN == (int)(sizeof(SchedReq::LaneStats::why) / sizeof(int32_t)),
              "SchedReq::LaneStats::why holds one count a LaneSet reason");

void Scheduler::lane_why(SchedReq& s, int k) {
    if (!lanes_ || n_lanes_ <= 1 || k < 0 || k >= LaneSet::kWhyN) return;
    lanes_->note_why_locked(k);
    ++s.lst.why[k];
}

/* One leader line a prompt whose chunks went over the lanes (or were refused), at its first token: what the test side
 * reads from one cold-prompt run. The lock is held. */
void Scheduler::lane_prompt_note(SchedReq& s) {
    if (!lanes_ || n_lanes_ <= 1 || !s.req || !s.lst.t0_us) return;
    int32_t refused = 0;
    for (int k = 0; k < LaneSet::kWhyN; ++k) refused += s.lst.why[k];
    /* tp8 loop P59 (a): also a prompt of two or more home chunks beside decode rows (a long prompt under load). tp8 loop P98b:
     * also a prompt lever PHL held past the D55b bound -- its rest after the hit is often one home chunk, which printed nothing,
     * so its wait was on no line (PHL off: never set, the same lines as before) */
    /* tp8 loop D128 (DECODE round 112, log only): RADIANCE_LOG_STEPS=2 also prints a prompt with ONE MIXED home chunk and nothing else (78 of
     * lq337 K's 376 decode-lane MIXED steps matched no prompt line) */
    static const bool one_mixed = [] {
        const char* e = std::getenv("RADIANCE_LOG_STEPS");
        return e && e[0] == '2' && !e[1];
    }();
    if (s.lst.lent == 0 && refused == 0 && s.lst.mixed < (one_mixed ? 1 : 2) && s.lst.long_held == 0 && s.lst.long_home == 0 && s.lst.lbt_none == 0 && s.lst.kept_restore == 0 &&
        s.lst.hold_ep_lent == 0 && s.lst.hold_ep_home == 0 && s.lst.hxp_rearm == 0 && s.lst.hxp_stood == 0 &&
        s.lst.kept_cr == 0 && s.lst.lent_restore == 0 && s.lst.snap_head == 0 && s.phl_past_us <= 0) { s.lst.t0_us = 0; return; }
    std::string why;
    for (int k = 0; k < LaneSet::kWhyN; ++k)
        if (s.lst.why[k]) why += fmt("%s%s %d", why.empty() ? "" : ", ", LaneSet::why_name(k), (int)s.lst.why[k]);
    /* tp8 loop F68 (PREFILL round 23): the request's wait at the scheduler before its first chunk's plan (from its submit,
     * when the server handed it over after tokenising; its admission inside that), so a cold cell's TTFT splits into the
     * HTTP / tokeniser part (the client's TTFT less both figures), this wait and the prompt's own time on the line */
    const double wait_ms = s.arrived_us > 0 && s.lst.t0_us >= s.arrived_us ? (double)(s.lst.t0_us - s.arrived_us) / 1000.0 : -1.0;
    const double adm_ms = s.arrived_us > 0 && s.admitted_us >= s.arrived_us ? (double)(s.admitted_us - s.arrived_us) / 1000.0 : -1.0;
    /* tp8 loop P59 (a): a prompt whose home chunks ran beside its lane's decode rows -- how many, what rode beside, their rows
     * (one card cell then reads a long prompt under load from this line; nothing when every home chunk ran alone) */
    const std::string p59 =
        s.lst.mixed > 0
            ? fmt("; tp8 loop P59: %d of its %d home chunk(s) in MIXED steps beside %.1f decode sequence(s) / %.1f row(s) a step; "
                  "its home chunks %d / %.0f / %d rows (min / mean / max)",
                  (int)s.lst.mixed, (int)s.lst.home, (double)s.lst.mixed_seqs / s.lst.mixed,
                  (double)s.lst.mixed_rows / s.lst.mixed, (int)s.lst.rows_min,
                  s.lst.home > 0 ? (double)s.lst.rows_sum / s.lst.home : 0.0, (int)s.lst.rows_max)
            : std::string();
    /* tp8 loop P59b (lever LBG, fn4 pp_long_bg): what the lever did with its chunks beside decode rows */
    const std::string lbg =
        s.lst.long_bg || s.lst.long_held || s.lst.long_home
            ? fmt("; lever LBG (fn4 pp_long_bg, tp8 loop P59b): %d piece(s) to idle BG lanes, held %d plan(s) for a BG lane, %d MIXED "
                  "chunk(s) left at home (no idle BG lane, nothing in flight)%s%s", (int)s.lst.long_bg, (int)s.lst.long_held,
                  (int)s.lst.long_home,
                  s.lst.lbt || s.lst.lbt_none
                      ? fmt("; LBT (+ 16, tp8 loop R79): %d of the pieces lent through its lane's prefill hold, %d such plan(s) lent "
                            "nothing", (int)s.lst.lbt, (int)s.lst.lbt_none).c_str()
                      : "",
                  s.lst.lbw ? fmt("; LBW (+ 64, tp8 loop P79b): %d of the pieces span pieces", (int)s.lst.lbw).c_str() : "")
            : std::string();
    /* tp8 loop P65: the wait at the scheduler split -- the first plan of the lane it waited in after its arrival, the plans of that
     * lane it waited through (the admitting one counted), the first plan of any decode lane after its arrival (the lane), the BG lanes
     * idle at its arrival, the lane lever WST took it from */
    /* tp8 loop P68: why the plans of its lane before the admitting one did not admit it (counts; 'unattributed' = plans no walk named) */
    std::string p68;
    if (s.arrived_us > 0 && s.lst.adm_home_us > 0) {
        int named = 0;
        for (int k = 0; k < Scheduler::kAwN; ++k)
            if (s.lst.adm_why[k]) {
                p68 += fmt("%s%s %d", p68.empty() ? "" : ", ", adm_why_name(k), (int)s.lst.adm_why[k]);
                named += s.lst.adm_why[k];
            }
        if (const int un = (int)s.lst.adm_plans - 1 - named; un > 0) p68 += fmt("%sunattributed %d", p68.empty() ? "" : ", ", un);
        p68 = fmt("; tp8 loop P68: its lane's plans that did not admit it: %s", p68.empty() ? "none" : p68.c_str());
        p68 += p84_part(s);   /* tp8 loop P84: the room those plans had for its rest (log only) */
    }
    const std::string p65 =
        s.arrived_us > 0 && s.lst.adm_home_us > 0
            ? fmt("; tp8 loop P65: its lane's first plan %.1f ms after its arrival, admitted at that lane's plan %d; any decode lane's "
                  "first plan %.1f ms (lane %d); BG lanes idle at its arrival %d%s%s",
                  (double)(s.lst.adm_home_us - s.arrived_us) / 1000.0, (int)s.lst.adm_plans,
                  s.lst.adm_any_us > 0 ? (double)(s.lst.adm_any_us - s.arrived_us) / 1000.0 : -1.0, (int)s.lst.adm_any_lane,
                  (int)s.lst.bg_idle_arr,
                  s.lst.wst_from >= 0 ? fmt("; taken from lane %d's queue (lever WST, fn4 pp_wait_steal)%s", (int)s.lst.wst_from,
                                            s.lst.wst_held > 0 ? fmt(" out of that lane's prefill hold after %d plan(s) (lever WSH, + 256, tp8 "
                                                                     "loop P76)", (int)s.lst.wst_held).c_str() : "").c_str() : "",
                  p68.c_str())
            : std::string();
    /* tp8 loop P67: its MIXED chunks beside decode rows that stayed home for a prefix restore / a cone replay (no BG lane takes one) */
    const std::string p67 =
        s.lst.kept_restore || s.lst.kept_cr || s.lst.lent_restore
            ? fmt("; tp8 loop P67: %d chunk(s) kept home beside decode rows for a snapshot restore, %d for a cone replay (%s)",
                  (int)s.lst.kept_restore, (int)s.lst.kept_cr,
                  s.lst.lent_restore ? fmt("lever RBG, fn4 pp_bg_restore: %d lent to a BG lane with the restore%s", (int)s.lst.lent_restore,
                                           s.lst.rbh_held ? fmt(" after its restore entry was held %d plan(s) for a BG lane (lever RBH, tp8 loop P77)",
                                                                (int)s.lst.rbh_held).c_str() : "").c_str()
                                     : s.lst.rbh_held ? fmt("M8 / LBG lend neither; held %d plan(s) for a BG lane first (lever RBH, tp8 loop P77)",
                                                            (int)s.lst.rbh_held).c_str()
                                                      : "M8 / LBG lend neither")
            : std::string();
    /* tp8 loop P70: its chunks whose snapshot (at their end) was saved by node part, its next chunk not held for the commit */
    std::string p70 = s.lst.snap_head ? fmt("; tp8 loop P70: %d snapshot(s) saved by node part, no commit hold (fn4 pp_snap_head)",
                                            (int)s.lst.snap_head)
                                      : std::string();
    /* tp8 loop P70 (PREFILL round 76): the ms its sequence was held for lent snapshots' commits (lent_hold), what lever SNH removes */
    if (s.lst.hold_n > 0)
        p70 += fmt("; tp8 loop P70: its sequence held %.1f ms for %d lent snapshot commit(s)", (double)s.lst.hold_us / 1000.0,
                   (int)s.lst.hold_n);
    /* tp8 loop P107: its LBG / RBH time-hold episodes (first hold to lend / home), the longest, re-armed / stood expiries */
    if (s.lst.hold_ep_lent || s.lst.hold_ep_home || s.lst.hxp_rearm || s.lst.hxp_stood)
        p70 += fmt("; tp8 loop P107: %d time-hold episode(s) ended lent / %d home, the longest %.1f ms (bound %lld ms); %d hold(s) re-armed "
                   "in the plan their bound ran out in, %d expiry(ies) stood for their plan (HXP, fn4 pp_long_bg + 4096); while they were open "
                   "its chunk went through no LBG walk and was not planned in %d / %d / %d plan(s) (an SRB sit-out / the lane's "
                   "--prefill-interleave hold / not planned otherwise), the longest gap between two LBG walks %.1f ms",
                   (int)s.lst.hold_ep_lent, (int)s.lst.hold_ep_home, (double)s.lst.hold_ep_max_us / 1000.0,
                   lanes_ ? (long long)lanes_->long_hold_ms() : -1LL, (int)s.lst.hxp_rearm, (int)s.lst.hxp_stood,
                   (int)s.lst.ep_unwalked[0], (int)s.lst.ep_unwalked[1], (int)s.lst.ep_unwalked[2], (double)s.lst.ep_gap_max_us / 1000.0);
    /* tp8 loop P86 (lever LBA): an LBA ask past a head refused for budget admitted it */
    if (s.lst.lba > 0) p70 += "; tp8 loop P86: admitted past a head refused for budget (lever LBA, fn4 pp_long_bg + 128 x k)";
    /* tp8 loop P87 (lever SRB, fn4 sched_bi_srpt): admitted as the rule's choice ahead of the queue's order / a running prefill, and the
     * plans it sat out for a prompt with fewer rows left */
    /* tp8 loop P98 (lever PHL): how long it waited past the D55b bound for a sibling computing its head */
    if (s.phl_past_us > 0)
        p70 += fmt("; tp8 loop P98 (lever PHL): waited %.1f ms past the D55b bound while a sibling computing its head moved (to %lld rows)",
                   (double)(s.phl_last_us - s.phl_past_us) / 1000.0, (long long)s.phl_done);
    /* tp8 loop P98b: ended by PHL's total cap (after a wait past the bound; a cap at the bound itself is the bound's own end) */
    if (s.phl_past_us > 0 && s.phl_why == 1)
        p70 += fmt(", ended by the total cap at %.1f ms from its arrival (a %lld-row head at %lld rows a second; tp8 loop P98b)",
                   (double)s.phl_cap_us / 1000.0, (long long)s.phl_head, (long long)phl_rows_s_);
    if (s.lst.srb > 0 || s.lst.srb_out > 0)
        p70 += fmt("; tp8 loop P87 (lever SRB): %ssat out %d plan(s) for a prompt with fewer rows left",
                   s.lst.srb > 0 ? fmt("admitted ahead with %lld rows left%s, ", (long long)s.lst.srb_rest,
                                       (s.lst.srb & 2) ? " by the age bound" : "").c_str() : "",
                   (int)s.lst.srb_out);
    RAD_INFO("lanes: request %llu's prompt of %lld tokens: %d chunk(s) planned by its lane %d, %d lent to other lanes%s; "
             "%s; first chunk's plan to its first token %.1f ms; at the scheduler %.1f ms before that plan (admitted after %.1f "
             "ms; -1 = not stamped)%s%s%s%s%s%s", (unsigned long long)s.req->id,
             (long long)s.req->prompt.size(), (int)s.lst.home, lane_, (int)s.lst.lent,
             s.lst.lent_bg ? fmt(" (%d of them to BG lanes: lever CDP, fn4 pp_cold_bg)", (int)s.lst.lent_bg).c_str() : "",
             why.empty() ? "every chunk after a home chunk lent" : why.c_str(),
             (double)(mono_us() - s.lst.t0_us) / 1000.0, wait_ms, adm_ms,
             s.lst.srf_out || s.lst.srf_held
                 ? fmt("; fn4 sched_srf (tp8 loop P44): sat out %d plan(s) of its lane, admission held %d", (int)s.lst.srf_out,
                       (int)s.lst.srf_held).c_str()
                 : "",
             p59.c_str(), lbg.c_str(), p65.c_str(), p67.c_str(), p70.c_str());
    s.lst.t0_us = 0;
}

}  /* namespace rad */
