/* scheduler.cpp -- one decision per step. See scheduler.h for the shape and spec §7.1 for why.
 */
#include "scheduler.h"
#include "lanes.h"
#include "mm/processor.h"

#include "server/sink.h"
#include "runtime/fn4_switch.h"
#include "kvram/kvram.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>

namespace rad {

static int bi_chunk_env();   /* lever BI chunking (RADIANCE_SCHED_BI_CHUNK), below */

/* Microseconds on the monotonic clock, for the live request table only; the step path keeps its
 * own steady_clock points. */
static int64_t mono_us() {
    return (int64_t)std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
/* qfn-on-ds Q92: the step-host note's clock (RADIANCE_LOG_STEP_HOST only) */
static uint64_t hn_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
uint64_t Scheduler::hn_now_ns() { return hn_ns(); }   /* tp8 loop D110 */

/* Reclaiming KV from the prefix cache for a request: at most kEvictRounds rounds of
 * kEvictBlocks blocks each. Bounded, because an unbounded loop on the scheduler thread stalls the
 * server silently; batched, so a large shortfall does not walk the LRU list block by block. */
static constexpr int kEvictRounds = 256;
static constexpr int kEvictBlocks = 256;

/* ------------------------------------------------------------------ ordering */
/* Priority first, then arrival. A preempted request keeps its original arrival number, so it
 * re-enters at the front of its priority class instead of the back. */
bool Scheduler::ahead_of(int32_t a, int32_t b) const {
    const SchedReq& x = *reqs_[(size_t)a];
    const SchedReq& y = *reqs_[(size_t)b];
    if (x.req->priority != y.req->priority) return x.req->priority > y.req->priority;
    return x.arrival < y.arrival;
}

void Scheduler::queue_insert(std::vector<int32_t>& q, int32_t slot) {
    auto it = std::lower_bound(q.begin(), q.end(), slot,
                               [&](int32_t a, int32_t b) { return ahead_of(a, b); });
    q.insert(it, slot);   /* capacity is reserved, so this moves and does not allocate */
}

void Scheduler::queue_erase(std::vector<int32_t>& q, int32_t slot) {
    auto it = std::find(q.begin(), q.end(), slot);
    if (it != q.end()) q.erase(it);
}

/* ------------------------------------------------------------------ init */
/* fn4 (runtime/fn4_switch.h). */
bool Scheduler::set_draft_adaptive(int v) {
    const bool on = v < 0 ? draft_.params().adapt : v == 1;
    if (!draft_.set_adaptive(on))
        RAD_WARN("fn4: draft_adaptive=%d refused: this deployment's drafter cannot run the adaptive "
                 "window", v);
    return draft_.adaptive();
}

int Scheduler::set_draft_depth0(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v >= 1 && !draft_.can_adapt())
        RAD_WARN("fn4: draft_depth0=%d refused: this deployment's drafter cannot run the adaptive "
                 "window", v);
    else if (v == 2)
        draft_.set_depth0_forced(true);   /* a test hook: depth 0 at every cycle but the probes */
    else if (v == 3)
        draft_.set_depth0_occ(true);      /* ds41-int10: depth 0 by occupancy only, drafting below it */
    else {
        draft_.set_depth0_forced(false);  /* 1 from 2: depth 0 measured again */
        draft_.set_depth0_occ(false);     /* 1 from 3: likewise */
        draft_.set_depth0(v == 1);
    }
    return draft_.depth0_mode();
}

int Scheduler::set_draft_probe(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v >= 2) draft_.set_probe_every(v);
    return draft_.probe_every();
}

int Scheduler::set_draft_hybrid(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v == 1 && !draft_head_)
        RAD_WARN("fn4: draft_hybrid=1 refused: this deployment has no draft head that drafts "
                 "chains");
    else
        hybrid_ = v == 1;
    return hybrid_ ? 1 : 0;
}

int Scheduler::set_draft_hybrid_match(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v >= 1) hybrid_match_ = v;
    return hybrid_match_;
}

int Scheduler::set_draft_probe_backoff(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v > 0 && !draft_.can_adapt())
        RAD_WARN("fn4: draft_probe_backoff=%d refused: this deployment's drafter cannot run the adaptive "
                 "window", v);
    else if (v >= 0)
        draft_.set_backoff(v);
    return draft_.backoff();
}

int Scheduler::set_draft_lend(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v != 0 && (!lend_capable_ || !draft_.can_adapt()))
        RAD_WARN("fn4: draft_lend=%d refused: %s", v,
                 !lend_capable_ ? "the drafter's lend is not set up (RADIANCE_DRAFT_LEND unset at start, or "
                                  "no drafter slab to lend)"
                                : "this deployment's drafter cannot run the adaptive window");
    else if (v >= -1)
        draft_.set_lend(v);
    return draft_.lend();
}

int Scheduler::set_draft_lend_borrow(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v == 1 && !lend_capable_)
        RAD_WARN("fn4: draft_lend_borrow=1 refused: the drafter's lend is not set up (RADIANCE_DRAFT_LEND unset "
                 "at start, or no drafter slab to lend)");
    else if (v == 0 || v == 1)
        draft_.set_borrow(v == 1);
    return draft_.borrow() ? 1 : 0;
}

int Scheduler::set_draft_lend_hyst(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v > 0 && !lend_capable_)
        RAD_WARN("fn4: draft_lend_hyst=%d refused: the drafter's lend is not set up (RADIANCE_DRAFT_LEND unset at "
                 "start, or no drafter slab to lend)", v);
    else if (v >= 0 && v <= 100)
        draft_.set_lend_hyst(v);
    return draft_.lend_hyst();
}

int Scheduler::set_draft_occ(int v) {   /* lever Z0-O */
    std::lock_guard<std::mutex> lk(mu_);
    if (v >= 0 && v <= 64) draft_.set_occ(v);
    return draft_.occ();
}

int Scheduler::set_draft_occ_k(int v) {   /* lever Z0-O */
    std::lock_guard<std::mutex> lk(mu_);
    if (v >= 1 && v <= 4096) draft_.set_occ_k(v);
    return draft_.occ_k();
}

int Scheduler::set_draft_dcap(int v) {   /* SPB */
    std::lock_guard<std::mutex> lk(mu_);
    if (v >= 0 && v <= 64) draft_.set_dcap(v);
    return draft_.dcap();
}

int Scheduler::set_draft_dcap_n(int v) {   /* SPB (tp8 loop D20: 101 .. 164 holds the depth at the cap from v - 100 rows; D89:
                                              * + 200 also holds it at the deepest stop under those rows, + 400 at the maximum,
                                              * lever DLH) */
    std::lock_guard<std::mutex> lk(mu_);
    const int b = v > 400 ? v - 400 : v > 200 ? v - 200 : v;
    if ((b >= 1 && b <= 64) || (b >= 101 && b <= 164)) draft_.set_dcap_n(v);
    return draft_.dcap_n();
}

int Scheduler::set_draft_cost_age(int v) {   /* DCA */
    std::lock_guard<std::mutex> lk(mu_);
    if (v == 0 || (v >= 16 && v <= 65536)) draft_.set_cost_age(v);
    return draft_.cost_age();
}

int Scheduler::set_psk_mode(int mode) {   /* lever PSK design 2 */
    std::lock_guard<std::mutex> lk(mu_);
    psk_mode_ = mode;
    return psk_mode_;
}

int Scheduler::set_psk_k(int k) {   /* lever PSK design 2 */
    std::lock_guard<std::mutex> lk(mu_);
    if (k >= 1 && k <= 4096) psk_k_ = k;
    return psk_k_;
}

bool Scheduler::psk_plan(int step, std::vector<int32_t>* ahead, std::vector<int32_t>* rows, int64_t* dec_tok) const {
    return psk_plan(step, ahead, rows, dec_tok, nullptr);
}

bool Scheduler::psk_plan(int step, std::vector<int32_t>* ahead, std::vector<int32_t>* rows, int64_t* dec_tok,
                         std::vector<int32_t>* flags) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (psk_step_ < 0 || step != psk_step_) return false;
    *ahead = psk_ahead_;
    *rows = psk_rows_;
    *dec_tok = psk_dec_;
    if (flags) *flags = psk_flags_;
    return true;
}

int Scheduler::set_psk_cr(int on, int64_t reach) {   /* lever PSK-CR */
    std::lock_guard<std::mutex> lk(mu_);
    psk_cr_reach_ = reach > 0 ? reach : 0;
    psk_cr_ = on == 1 && psk_cr_reach_ > 0 ? 1 : 0;
    return psk_cr_;
}

void Scheduler::set_lend_view(std::function<int(uint64_t*)> view, bool capable) {
    std::lock_guard<std::mutex> lk(mu_);
    lend_view_ = std::move(view);
    lend_capable_ = capable && (bool)lend_view_ && draft_.can_adapt();
    if (!lend_capable_ && draft_.lend() != 0) {
        RAD_WARN("RADIANCE_DRAFT_LEND=%d: the drafter's slab cannot be lent here (no drafter class to lend, "
                 "a static plan, or a drafter that cannot run the adaptive window); off", draft_.lend());
        draft_.set_lend(0);
    }
    if (!lend_capable_ && draft_.borrow()) {
        RAD_WARN("RADIANCE_DRAFT_LEND_BORROW=1: the drafter's lend is not set up; off");
        draft_.set_borrow(false);
    }
    if (!lend_capable_ && draft_.lend_hyst() != 0) draft_.set_lend_hyst(0);
    if (lend_view_) {
        uint64_t ch = 0;
        dl_state_ = lend_view_(&ch);
        dl_changes_ = ch;
    }
    fn4::lend_register(lend_capable_);
    fn4::note_sched(fn4::kDraftLend, draft_.lend());
    fn4::note_sched(fn4::kDraftLendBorrow, draft_.borrow() ? 1 : 0);
    fn4::note_sched(fn4::kDraftLendHyst, draft_.lend_hyst());
    if (lend_capable_ && draft_.borrow())
        RAD_INFO("draft lend borrow: a cost class with no lent plain step of its own prices it with the nearest "
                 "class's lent ratio (%lld samples at least; a lower class's as it is, a higher one's gain x %.2f "
                 "a class step)", (long long)DraftController::kBorrowMin, DraftController::kBorrowDamp);
    if (lend_capable_)
        RAD_INFO("draft lend: %s; once depth 0 has held %d cycles with probes at least %d cycles apart, the "
                 "drafter's expert slab is lent to the trunk's experts, and taken back when drafting resumes",
                 draft_.lend() > 0 ? "on" : draft_.lend() < 0 ? "forced: lent at every step (identity check)"
                                                               : "set up, off (fn4 draft_lend turns it on)",
                 draft_.lend() > 0 ? draft_.lend_hold() : DraftController::kLendHold,
                 DraftController::kLendInterval);
}

bool Scheduler::draft_lend_wanted() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lend_capable_ && draft_.lend_wanted();
}

int Scheduler::init(Program& prog, const Config& cfg, IKVManager* kv, IPrefixCache* pc,
                    const std::vector<BatchBuilder::RankIO>& ranks, const ChunkGeometry* geo) {
    if (!kv || !pc) return RAD_E_INVAL;
    prog_ = &prog;
    cfg_ = cfg;
    kv_ = kv;
    pc_ = pc;
    {   /* tp8 loop D55: a prompt published at its last chunk's commit (publish_prompt_done); unset / 0 = at its close only */
        const char* e = std::getenv("RADIANCE_SCHED_PUB_PROMPT");
        pub_mode_ = e && (!std::strcmp(e, "1") || !std::strcmp(e, "2")) ? std::atoi(e) : 0;
        pub_prompt_ = pub_mode_ >= 1;
        if (pub_prompt_ && lane_ <= 0 && cfg.prefix_cache)
            RAD_INFO("scheduler: RADIANCE_SCHED_PUB_PROMPT=%d (tp8 loop D55) -- a prompt's computed blocks go into the prefix cache "
                     "when its last chunk commits%s, not only at its close: a prompt admitted after that (another lane's too) hits them",
                     pub_mode_, pub_mode_ >= 2 ? " and at every prefill chunk's commit before it (D55b)" : "");
        /* tp8 loop D55b: the hold for a running sibling's head (a start env, ms; 0 / unset: none) */
        const char* h = std::getenv("RADIANCE_SCHED_PUB_HOLD_MS");
        const long long hm = h && *h ? std::atoll(h) : 0;
        /* without a publish rule the head reaches the cache only at the sibling's close: a hold would only delay */
        pub_hold_us_ = hm > 0 && cfg.prefix_cache && pub_prompt_ ? (int64_t)hm * 1000 : 0;
        if (hm > 0 && lane_ <= 0)
            RAD_INFO("scheduler: RADIANCE_SCHED_PUB_HOLD_MS=%lld (tp8 loop D55b) -- %s", hm,
                     pub_hold_us_ > 0
                         ? fmt("a fresh prompt that shares >= %lld tokens with a running prompt (any lane) that has not computed and "
                               "published that head waits for it, at most %lld ms from its arrival", (long long)kPubHoldMin, hm).c_str()
                         : "OFF: it needs RADIANCE_SCHED_PUB_PROMPT=1 or 2 (and the prefix cache)");
        /* tp8 loop P98 (lever PHL, fn4 sched_pub_inc + 4): the progress window of a hold past the bound */
        if (const char* w = std::getenv("RADIANCE_SCHED_PHL_MS"); w && *w && std::atoll(w) > 0) phl_window_us_ = std::atoll(w) * 1000;
        /* tp8 loop P98b: the total cap's rate (rows a second; 0 = no cap, P98's form) */
        if (const char* r = std::getenv("RADIANCE_SCHED_PHL_ROWS_S"); r && *r && std::atoll(r) >= 0) phl_rows_s_ = std::atoll(r);
        if (pub_hold_us_ > 0 && lane_ <= 0)
            RAD_INFO("scheduler: lever PHL (fn4 sched_pub_inc + 4, tp8 loop P98; now %s): past the D55b bound a held prompt keeps "
                     "waiting while the sibling computing its head moved its committed end within the last %lld ms "
                     "(RADIANCE_SCHED_PHL_MS; default the bound)%s", (fn4::sched_pub_inc() & 4) ? "ON" : "off",
                     (long long)((phl_window_us_ > 0 ? phl_window_us_ : pub_hold_us_) / 1000),
                     phl_rows_s_ > 0
                         ? fmt(", at most max(the bound, its shared head's rows / %lld rows a second) from its arrival (tp8 loop "
                               "P98b, RADIANCE_SCHED_PHL_ROWS_S)", (long long)phl_rows_s_).c_str()
                         : ", with no total cap (RADIANCE_SCHED_PHL_ROWS_S=0: P98's form)");
        /* tp8 loop D57: the hold beside sched_srf 2 and the lanes' lent pieces (bits 1 / 2, default both; 0 = before D57) */
        const char* k = std::getenv("RADIANCE_SCHED_D57");
        d57_ = k && *k ? (std::atoi(k) & 3) : 3;
        if (d57_ != 3 && pub_hold_us_ > 0 && lane_ <= 0)
            RAD_INFO("scheduler: RADIANCE_SCHED_D57=%d (tp8 loop D57) -- %s; %s", d57_,
                     d57_ & 1 ? "sched_srf 2 passes over a prompt the hold keeps out"
                              : "sched_srf 2 may choose a prompt the hold keeps out (before D57: every running prompt then sits out until "
                                "the hold's bound)",
                     d57_ & 2 ? "the hold reads committed ends, lent pieces included"
                              : "the hold misses a prompt whose piece runs in another lane and reads its planned end (before D57)");
    }
    {   /* tp8 loop P55b (lever PPO, RADIANCE_PREFIX_PROMPT_ONLY=1): a closing request publishes the rows of its PROMPT only -- the
         * rows its decode steps wrote (its reply) never enter the prefix cache. Why: a later prompt through the reply would adopt them
         * where it resumes without a snapshot (lever PSK-CR's replay at the grid point under its hit adopts every row's global KV up
         * to there), and a decode pass's rows round otherwise than a prefill of the same tokens (the decode bands' sum orders: LEVERS
         * BI FLIP 49 / BI-x3; STALESNAP's measured answer change on decode-written rows) -- the follow-up would not answer as its cold
         * run. With it, such a prompt resumes at the deepest snapshot of the prompt before and prefills the reply (or hits what lever
         * RPF's warm request prefilled). Unset = today (every computed row published). */
        const char* e = std::getenv("RADIANCE_PREFIX_PROMPT_ONLY");
        pub_prompt_only_ = e && !std::strcmp(e, "1");
        if (pub_prompt_only_ && lane_ <= 0 && cfg.prefix_cache)
            RAD_INFO("scheduler: RADIANCE_PREFIX_PROMPT_ONLY=1 (tp8 loop P55b, lever PPO) -- a closing request publishes its prompt's rows "
                     "only: the rows its decode steps wrote never enter the prefix cache (a later hit through a reply resumes at the snapshot "
                     "before it and prefills the reply, as its cold run does)");
    }
    if ((fn4::sched_pub_inc() & 1) && lane_ <= 0 && cfg.prefix_cache)   /* tp8 loop P61 (lever PCI) */
        RAD_INFO("scheduler: RADIANCE_SCHED_PUB_INC=1 (tp8 loop P61, lever PCI) -- a running prompt's chunk publish inserts only what "
                 "changed since its last one (its new entries, entries that held another copy, the snapshot pin's new range), not the "
                 "whole computed prefix again, the last chunk's (before its first token) too; the close publishes whole%s",
                 pub_mode_ >= 2 ? "" : " (INERT here: chunk publishes need RADIANCE_SCHED_PUB_PROMPT=2)");
    if ((fn4::sched_pub_inc() & 2) && lane_ <= 0 && cfg.prefix_cache)   /* tp8 loop P63 */
        RAD_INFO("scheduler: RADIANCE_SCHED_PUB_INC bit 2 (tp8 loop P63) -- a snapshot's key (at every reserve and commit) extends the "
                 "request's prompt chain from its memo instead of hashing the whole prefix from block 0; the same keys");
    {   /* tp8 loop P60 (RADIANCE_PREFIX_RESET_TRIM=1): a prefix-cache reset hands the allocator's free lists back before it
         * returns (reset_prefix_cache), so the next prompt's first plan does not consolidate them. Unset / 0 = today. */
        const char* e = std::getenv("RADIANCE_PREFIX_RESET_TRIM");
        reset_trim_ = e && !std::strcmp(e, "1");
        if (reset_trim_ && lane_ <= 0 && cfg.prefix_cache)
            RAD_INFO("scheduler: RADIANCE_PREFIX_RESET_TRIM=1 (tp8 loop P60) -- a prefix-cache reset drops its entries under the step "
                     "lock as before, then hands the allocator's free lists back (malloc_trim) outside it and returns after that: the "
                     "next prompt's first plan does not consolidate ~3 small chunks a dropped entry");
    }
    {   /* tp8 loop P57 (lever PRD, RADIANCE_SCHED_PREEMPT_REPLAY=1): a request preempted by recompute replays its output in DECODE
         * form. Why (F84, lq250: 1 of 32 greedy requests differs after a preemption, deterministically): a recompute's lookup keys
         * on the prompt (PCBinding::lookup), so it re-prefills every row of its reply in prefill form, where the unpreempted run
         * wrote them as decode verify rows -- other sum orders (LEVERS BI FLIP 49 / BI-x3), and a later decode reads them. With it,
         * the prompt is prefilled again as its cold run's (target = the prompt), and the reply rides decode verify steps with the
         * known tokens as the proposal: the rows a decode step writes whatever its verify shape (what load identity shows). The
         * leader's scheduler only. ON BY DEFAULT since tp8 loop R67 (23.11.: lq259-prd = the D53 cell 32 / 32 twice, 0 card
         * disagreements in 4,933 replay steps; lq260-prds = no cost unpreempted, every text = lq252's; BEST's start names it):
         * unset or 1 = on, RADIANCE_SCHED_PREEMPT_REPLAY=0 = the recompute before (UPDATE 37's program). */
        const char* e = std::getenv("RADIANCE_SCHED_PREEMPT_REPLAY");
        prd_on_ = !(e && !std::strcmp(e, "0"));
        if (prd_on_ && lane_ <= 0)
            RAD_INFO("scheduler: RADIANCE_SCHED_PREEMPT_REPLAY=1 (tp8 loop P57, lever PRD%s) -- a request preempted by recompute prefills its "
                     "prompt again as its cold run and replays its output as decode verify rows (the known tokens as the proposal, "
                     "nothing sent again); a request with a grammar, penalties, a thinking budget, scores or an embedding recomputes "
                     "as before", e ? "" : "; on by default since tp8 loop R67, =0 = the recompute before");
    }
    {   /* tp8 loop D56 (fn4 sched_lane_room, RADIANCE_SCHED_LANE_ROOM its start value): the room gates count every lane's runners
         * (room_runners); 0 = this lane's (today). The switch is read at every gate; the start line once. */
        if (fn4::sched_lane_room() > 0 && lane_ <= 0)
            RAD_INFO("scheduler: RADIANCE_SCHED_LANE_ROOM=1 (tp8 loop D56) -- under lanes a prompt (fresh or preempted) is admitted only "
                     "where its whole rest fits beside the rest of EVERY lane's running requests, as one process's gate counts its one "
                     "running set; one lane: unchanged (fn4 sched_lane_room 1)");
    }
    {   /* qfn-on-ds Q92 (FINDINGS F78): lever AGR and the step-host note (scheduler.h agr_ / hn_on_) */
        const char* e = std::getenv("RADIANCE_SCHED_ADMIT_GATE");
        agr_ = e && *e ? (std::atoi(e) & 63) : 0;   /* tp8 loop D108: bit 16 (lever GUC); D119: bit 32 (GUC at the grow / NOA sites) */
        if (agr_ && lane_ <= 0)
            RAD_INFO("scheduler: RADIANCE_SCHED_ADMIT_GATE=%d (qfn-on-ds Q92, F78)%s%s%s%s%s%s", agr_,
                     (agr_ & 1) ? " -- a fresh prompt's room gate is asked BEFORE its restore (the cache's own blocks counted as "
                                  "room): one no eviction could seat now restores and evicts nothing" : "",
                     (agr_ & 2) ? "; a fresh prompt the room gate refuses ends the step's admission walk (first come, first "
                                  "seated)" : "",
                     (agr_ & 4) ? "; the room gate asks the prefix cache for the entries the prompt is short in one call "
                                  "(qfn-on-ds Q103 lever GEV, F80; tp8 loop D92 on the pair), not 256 a round" : "",
                     (agr_ & 8) ? "; a prompt the room gate refuses is asked no eviction where the free blocks plus those only the "
                                  "prefix cache holds cannot seat it, its re-asks with a hit too (tp8 loop D94 lever GPB)" : "",
                     (agr_ & 16) ? "; no eviction is asked for a prompt (the room gate) or a preempted recompute (its wait, an overdue "
                                   "one) whose own growth or a runner's next token is refused by a group no eviction frees -- a window's "
                                   "blocks, a state slot (tp8 loop D108 lever GUC)" : "",
                     (agr_ & 32) ? "; a running request's growth (its next chunk or token) and lever NOA's piece over the shared budget "
                                   "ask no eviction where a group no eviction frees refuses that growth -- the same wait / yield / "
                                   "preemption follows, the cached entries stay (tp8 loop D119, GUC at the grow and NOA sites)" : "");
        hn_on_ = std::getenv("RADIANCE_LOG_STEP_HOST") != nullptr;
    }
    {   /* tp8 loop D109: the room gates' refusals counted by cause (reads only); =0 = not counted */
        const char* e = std::getenv("RADIANCE_SCHED_ROOM_WHY");
        why_on_ = !(e && !std::strcmp(e, "0"));
        if (why_on_ && lane_ <= 0 && cfg_.prefill_room_gate)
            RAD_INFO("scheduler: the room gates' refusals are counted by cause (tp8 loop D109; reads only, no decision changes; "
                     "RADIANCE_SCHED_ROOM_WHY=0 = not counted): a full group short beside the runners' whole rests / short alone, the "
                     "request's own or a runner's growth refused by a window's blocks / a state slot, with a census of that group's "
                     "holders -- the two-node pipeline's 'room refusals by cause' line");
    }
    {   /* tp8 loop F71: the inbox rows count where a plan takes the step's max_tok room (lanes only; see scheduler.h). ON BY DEFAULT
         * since tp8 loop F83 (22.11., lq247b-d53, BEST S1P14F-STK12's start without the env): 21 prompts of 17.6k at once filled every
         * lane, so no BG lane took the newcomers as in lq187 / lq191 / lq192 -- lane 1 planned 4,096 rows of its own (option D's
         * over-budget first prefill + lever NOA's room, both read as max_tok less its own plan) beside a lent 2,048, the build refused
         * 6,144 > 4,160, and the lane re-planned the same plan every ~1 ms for 9 min. RADIANCE_PP_PLAN_RESERVED=0 = the rule before.
         * One process (no lanes): lane_reserved_ is 0, nothing changes. */
        const char* e = std::getenv("RADIANCE_PP_PLAN_RESERVED");
        plan_reserved_ = !(e && !std::strcmp(e, "0"));
        if (!plan_reserved_ && lane_ <= 0)
            RAD_WARN("scheduler: RADIANCE_PP_PLAN_RESERVED=0 -- the rule before tp8 loop F71 / F83: under lanes a plan may take the step's "
                     "max_tok room beside the rows lent to its lane, and such a step is refused and re-planned (a burst livelocks a lane)");
    }
    {   /* tp8 loop F83: lent pieces that do not fit beside the lane's own plan wait a step (lanes.cpp lane_take_inbox) */
        const char* e = std::getenv("RADIANCE_PP_INBOX_DEFER");
        inbox_defer_ = !(e && !std::strcmp(e, "0"));
    }
    {   /* lever BI's chunking: RADIANCE_SCHED_BI_CHUNK's start line once a process; the value is the fn4 switch
         * sched_bi_chunk's, read at every step planned (step()) */
        static const int bi = bi_chunk_env();
        (void)bi;
        bi_chunk_ = fn4::sched_bi_chunk();
    }
    {   /* lever CAP48: the decode row cap (fn4 sched_row_cap; RADIANCE_DECODE_ROW_CAP its value at start), read again at
         * every step planned; a start line only when it is on */
        cap_now_ = fn4::sched_row_cap();
        for (int64_t& c : cap_n_) c = 0;
        cap_seq_noted_ = cap_over_noted_ = false;
        if (cap_now_ > 0)
            RAD_INFO("lever CAP48: decode row cap %d (RADIANCE_DECODE_ROW_CAP, fn4 sched_row_cap): a step's decode rows (each "
                     "decoding sequence's own row + its drafts) are held to it by trimming drafts, the deepest first; prefill "
                     "rows are not counted and planned as without it", cap_now_);
        cap_seq_note(cfg.max_seqs);
    }
    {   /* lever CBH: the co-batch hold (fn4 sched_cb_hold_ms / sched_cb_hold_k; RADIANCE_SCHED_CB_HOLD_MS / _K their values at
         * start), read again at every step planned; a start line only when it is on */
        cbh_ms_ = fn4::sched_cb_hold_ms();
        cbh_k_ = fn4::sched_cb_hold_k();
        cbh_on_ = false;
        cbh_t0_us_ = cbh_us_ = 0;
        for (int64_t& c : cbh_n_) c = 0;
        if (cbh_ms_ > 0)
            RAD_INFO("lever CBH: co-batch hold %d ms, K %d (RADIANCE_SCHED_CB_HOLD_MS / _K, fn4 sched_cb_hold_ms / "
                     "sched_cb_hold_k): while >= 2 sequences decode, waiting newcomers are admitted when %d wait or %d ms "
                     "after the first arrived, so they start in one step; admission order and pieces unchanged",
                     cbh_ms_, cbh_k_, cbh_k_, cbh_ms_);
    }

    /* The engine resolves the geometry once, because the prefix cache needs its checkpoint
     * interval first; a caller without one (tests) resolves its own from prog and cfg. Both
     * must use the resolved interval, never the raw flag, so chunks split in one place. */
    if (geo) geo_ = *geo;
    else RAD_TRY(chunk_geometry_resolve(prog, cfg, &geo_));
    /* tp8 loop D110 (lever PCE): an entry past the groups' lcm must divide the chunk quantum, where every snapshot lands, or a
     * snapshot would sit off the entry grid and never hit (PrefixCache::reserve_checkpoint refuses it) */
    if (pc_ && cfg.prefix_cache && pc_->entry_tokens() > 0 && pc_->entry_tokens() > pc_->entry_lcm() && geo_.quantum > 0 &&
        geo_.quantum % pc_->entry_tokens() != 0) {
        RAD_ERR("scheduler: RADIANCE_PREFIX_ENTRY_TOKENS=%lld does not divide the chunk quantum %lld, where every snapshot lands: "
                "start without it, or with a divisor of %lld that is a multiple of %lld (tp8 loop D110, lever PCE)",
                (long long)pc_->entry_tokens(), (long long)geo_.quantum, (long long)geo_.quantum, (long long)pc_->entry_lcm());
        return RAD_E_INVAL;
    }
    /* lever DST: the flag and the shared budget the switches start from (fn4 sched_interleave / sched_mixed_tok) */
    fn4::sched_register((int)cfg.prefill_interleave, geo_.shared_tok, cfg.prefill_span > 1, geo_.quantum, cfg.max_tok);
    il_now_ = cfg.prefill_interleave;
    mixed_now_ = geo_.shared_tok;
    bypass_now_ = 0;
    bypass_total_ = 0;
    n_bypassed_ = n_bypass_refused_ = 0;
    noa_mode_ = 0;
    noa_step_ = noa_disp_ = false;
    noa_pieces_now_ = 0;
    for (int64_t& c : noa_n_) c = 0;

    kvgeom_ = KVGeom::of(prog.kv_groups);
    for (size_t i = 0; i < kvgeom_.g.size(); ++i) {
        const int64_t w = kv->state_index_width((int32_t)i);
        if (w > 0) kvgeom_.g[i].sidx_width = w;
    }
    has_linear_state_ = false;
    for (const auto& g : kvgeom_.g) if (!g.paged) has_linear_state_ = true;

    /* R-SWA: which groups carry runtime per-sequence windows, and the W they arm a sequence
     * with. Empty unless the engine declared one (KVManager::declare_runtime_window), so a model
     * with a fixed window (gemma4) takes none of the runtime-window paths. */
    rswa_windows_.clear();
    for (size_t i = 1; i < kvgeom_.g.size(); ++i) {
        const int64_t w = kv->runtime_window_tokens((int32_t)i);
        if (w > 0) rswa_windows_.push_back({(int32_t)i, w});
    }
    if (!rswa_windows_.empty())
        RAD_INFO("R-SWA: %zu KV group(s) with a runtime window; a sequence keeps its prompt as the "
                 "reference and decodes into a ring of %lld token(s) after it, and is excluded from "
                 "the prefix cache, checkpoints and speculation",
                 rswa_windows_.size(), (long long)rswa_windows_[0].tokens);

    /* A hit can leave a drafter's own cache short only where a paged group is neither
     * prefix-cached nor carried by the window snapshot a hit resumes from (scheduler.h,
     * hit_holes_draft_). With the cache off cached_groups() is empty and this is true, which
     * costs nothing: no hits are taken, and every first block pass is at ctx_len 0. */
    {
        /* Paged as the cache counts it (KVGroupPlan::paged(), via block_tokens()), not kvgeom_'s
         * `paged` flag, which is also true for an empty placeholder group and would pin this
         * predicate true. */
        size_t n_paged = 0, n_snap = 0;
        for (size_t i = 0; i < kvgeom_.g.size(); ++i) {
            if (kv->block_tokens((int32_t)i) <= 0) continue;
            ++n_paged;
            const auto& cg = pc->cached_groups();
            /* Snapshots are taken only on a checkpoint grid (ChunkGeometry::checkpoints()), the
             * window's alone or beside linear state; without one no window rides in a slot. */
            if (cfg.prefix_cache && geo_.checkpoints() && kv->window_snapshot((int32_t)i) &&
                std::find(cg.begin(), cg.end(), (int32_t)i) == cg.end())
                ++n_snap;
        }
        hit_holes_draft_ = pc->cached_groups().size() + n_snap < n_paged;
        RAD_INFO("draft floor: %zu paged group(s), %zu prefix-cached, %zu in the window snapshot "
                 "-> a hit %s", n_paged, pc->cached_groups().size(), n_snap,
                 hit_holes_draft_ ? "leaves a hole in a drafter's own KV" : "leaves no hole");
    }
    /* The trunk's share: a paged group a trunk layer reads (a bound layer below the trunk's layer
     * count; a drafter borrows from base_layer up) that the cache does not index. Recomputing the
     * tail cannot repair that hole; see scheduler.h. A windowed group is restored by a hit that
     * resumes at a window snapshot (a checkpoint slot carries the trunk's window, with or without
     * linear state beside it); any other such group refuses every hit. */
    hit_holes_trunk_ = false;
    hit_needs_window_ = false;
    for (size_t i = 0; i < prog.kv_groups.size(); ++i) {
        if (kv->block_tokens((int32_t)i) <= 0) continue;
        bool trunk = false;
        for (int l : prog.kv_groups[i].layers) if (l < prog.meta.n_layers) { trunk = true; break; }
        if (!trunk) continue;
        const std::vector<int32_t>& cg = pc->cached_groups();
        if (std::find(cg.begin(), cg.end(), (int32_t)i) != cg.end()) continue;
        if (prog.kv_groups[i].decl.kind == RAD_KV_WINDOW) hit_needs_window_ = true;
        else hit_holes_trunk_ = true;
    }
    /* The drafter's own paged group: every layer it binds at the trunk's layer count or above. */
    draft_group_ = -1;
    for (size_t i = 0; i < prog.kv_groups.size() && draft_group_ < 0; ++i) {
        const std::vector<int>& ls = prog.kv_groups[i].layers;
        if (kv->block_tokens((int32_t)i) <= 0 || ls.empty()) continue;
        bool drafter = true;
        for (int l : ls) drafter = drafter && l >= prog.meta.n_layers;
        if (drafter) draft_group_ = (int32_t)i;
    }
    if (hit_holes_trunk_ && cfg.prefix_cache)
        RAD_INFO("prefix cache: a trunk layer's paged group is neither prefix-cached nor carried "
                 "by a checkpoint slot -- a hit re-prefills");
    else if (hit_needs_window_ && cfg.prefix_cache)
        RAD_INFO("prefix cache: a trunk layer's windowed group is not prefix-cached -- a hit "
                 "resumes from a window snapshot (a checkpoint slot)");
    if (cfg.prefill_interleave > 0)
        RAD_INFO("scheduler: --prefill-interleave %lld: after a prefill chunk that leaves its "
                 "prompt unfinished while other sequences decode, the next %lld steps carry "
                 "decode rows only and admit nothing", (long long)cfg.prefill_interleave,
                 (long long)cfg.prefill_interleave);
    else if (cfg.prefill_interleave < 0)
        RAD_INFO("scheduler: --prefill-interleave auto: after a prefill chunk that leaves its "
                 "prompt unfinished while other sequences decode, decode-only steps follow for up "
                 "to %.2f of the chunk step's measured time (at most %lld steps)",
                 cfg.prefill_interleave_share, (long long)kInterleaveAutoMax);
    interleave_left_ = 0;
    ema_chunk_s_ = 0.0;
    ema_decode_s_ = 0.0;
    held_prefill_ = 0;
    draft_refill_ = 0;
    if (cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_BLOCK && prog.drafter.window > 0 &&
        hit_holes_draft_) {
        draft_refill_ = prog.drafter.window;
        RAD_INFO("draft refill: a prefix hit ends %lld tokens before the prompt's end, so the "
                 "drafter's window is recomputed", (long long)draft_refill_);
    }
    if (pc) pc->set_drafter_floor(draft_refill_);

    /* Lever G (fn4 sched_tail_grid; RADIANCE_SCHED_TAIL_GRID at start): said once where it starts on. */
    if (const int tg = fn4::sched_tail_grid(); tg > 0) {
        tail_grid_sw_ = tg;
        const int64_t F = tail_grid_now();
        tg_n_[6] = 0;   /* the probe above is no admission */
        if (F > 0)
            RAD_INFO("scheduler: lever G (fn4 sched_tail_grid %lld, RADIANCE_SCHED_TAIL_GRID): a plain prompt's tail snapshot "
                     "at the deepest multiple of %lld that leaves its last piece at least %lld rows, where that lies past "
                     "the resume grid's point (every %lld tokens%s) -- a follow-up turn re-prefills %lld .. %lld cached rows "
                     "instead of up to %lld; each piece inside the cold run's own, cut as option D cuts",
                     (long long)F, (long long)F, (long long)kTailMinPiece, (long long)geo_.grid,
                     geo_.grid_origin > 0 ? fmt(" from %lld", (long long)geo_.grid_origin).c_str() : "",
                     (long long)kTailMinPiece, (long long)(kTailMinPiece + F - 1), (long long)geo_.grid);
        else
            RAD_WARN("scheduler: lever G (fn4 sched_tail_grid %d) is inert here: it needs --prefix-resume exact with "
                     "checkpoints and a grid the value divides (interval %lld, grid %lld from %lld, quantum %lld)", tg,
                     (long long)geo_.checkpoint_interval, (long long)geo_.grid, (long long)geo_.grid_origin,
                     (long long)geo_.quantum);
    }

    /* A tree drafter (rad_drafter_tree): every trunk step verifies its proposals as trees. */
    tree_ = cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_BLOCK && prog.drafter_tree;
    serial_shared_    = cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_SERIAL &&
                        prog.drafter_shared_kv;
    serial_rot_shift_ = serial_shared_ ? prog.drafter_pos_offset : 0;
    if (serial_shared_)
        RAD_INFO("serial drafter: reads the trunk's cache and keeps none -- no history pass, one "
                 "row a drafting sequence, every round at the committed position%s",
                 serial_rot_shift_ ? " (rotated one past it)" : "");

    DraftController::Params dp;
    dp.max_depth = cfg.n_spec;
    /* fn4: a serial or block head can run the adaptive window, asked for at start or not (the
     * runtime switch, Scheduler::set_draft_adaptive). */
    dp.adapt_capable = cfg.n_spec > 0 && (prog.drafter.kind == RAD_DRAFT_SERIAL ||
                                          prog.drafter.kind == RAD_DRAFT_BLOCK) && prog.drafter.depth > 0;
    /* The adaptive window (draft.h) prices a draft by the measured cost of the step it adds to.
     * A block drafter proposes its block in one pass, but each verified draft is still a verify
     * row, which is not free on a MoE that reads each row's routed experts. So it takes the same
     * policy with fixed rounds: each sequence verifies the first min(D, its stop) of the block.
     * Prompt lookup as the only drafter runs no pass either, and takes the policy the same way:
     * its drafts feed each sequence's estimate and its proposal is cut to the sequence's window.
     * As a fallback beside a head it keeps the step's window and stays out of the head's
     * estimate. The outcome is logged either way. */
    lookup_adapt_ = false;
    /* The verify-path harness (scheduler.h): --debug-draft-oracle names a file of token ids,
     * whitespace or comma separated, a plain greedy run's continuation of the one prompt the test
     * sends; kDebugMiss of the drafts are corrupted. The text must stay the plain run's whatever is
     * accepted. */
    debug_oracle_.clear();
    if (const char* f = cfg.debug_draft_oracle.c_str(); *f && cfg.n_spec > 0) {
        if (FILE* fp = std::fopen(f, "r")) {
            std::string text;
            char buf[4096];
            for (size_t k; (k = std::fread(buf, 1, sizeof buf, fp)) > 0;) text.append(buf, k);
            std::fclose(fp);
            for (char& ch : text)
                if ((ch < '0' || ch > '9') && ch != '-') ch = ' ';
            const char* q = text.c_str();
            for (char* e = nullptr;; q = e) {
                const long long v = std::strtoll(q, &e, 10);
                if (e == q) break;
                if (v >= 0 && v < prog.meta.n_vocab) debug_oracle_.push_back((int32_t)v);
            }
        }
        const bool head = (prog.drafter.kind == RAD_DRAFT_SERIAL ||
                           prog.drafter.kind == RAD_DRAFT_BLOCK) && prog.drafter.depth > 0;
        RAD_WARN("--debug-draft-oracle: %s from %zu fixed ids in %s, %.0f%% of drafts corrupted -- "
                 "a verify-path test, not a drafter",
                 head ? "every proposal of the draft head (and of prompt lookup where the head "
                        "declines) is replaced by the harness's"
                      : "prompt lookup proposes",
                 debug_oracle_.size(), f, 100.0 * kDebugMiss);
    }
    if (cfg.draft_window == DraftWindow::Adaptive) {
        const RadDrafterDecl& dd = prog.drafter;
        if (cfg.n_spec <= 0)
            RAD_WARN("--draft-window adaptive: this deployment does not speculate "
                     "(--num-speculative-tokens %d), so there is no window to adapt", cfg.n_spec);
        else if ((dd.kind != RAD_DRAFT_SERIAL && dd.kind != RAD_DRAFT_BLOCK) || dd.depth <= 0) {
            dp.adapt = true;
            lookup_adapt_ = true;
            RAD_INFO("--draft-window adaptive with prompt lookup only: each sequence verifies its "
                     "lookup's first min(D, its stop) drafts, %d at most, priced like a head's",
                     cfg.n_spec);
        } else {
            dp.adapt = true;
            if (dd.kind == RAD_DRAFT_BLOCK)
                RAD_INFO("--draft-window adaptive with a block drafter: the block of %d is "
                         "proposed whole, and each sequence verifies the first min(D, its stop) "
                         "of it", dd.depth);
        }
    }
    /* Depth 0 and the hybrid (draft.h; hybrid_ in scheduler.h): start-time environment, then the
     * fn4 switches. Test-build switches, not flags. */
    draft_head_ = cfg.n_spec > 0 && (prog.drafter.kind == RAD_DRAFT_SERIAL ||
                                     prog.drafter.kind == RAD_DRAFT_BLOCK) &&
                  prog.drafter.depth > 0 && !tree_;
    {
        const auto env_int = [](const char* name, int lo, int hi, int dflt) {
            const char* e = std::getenv(name);
            if (!e || !*e) return dflt;
            char* end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (end == e || *end || v < lo || v > hi) {
                RAD_WARN("%s=%s is not %d .. %d; ignored", name, e, lo, hi);
                return dflt;
            }
            return (int)v;
        };
        {
            const int d0 = env_int("RADIANCE_DRAFT_DEPTH0", 0, 3, 0);   /* 2: forced (a test hook); 3: occupancy only */
            dp.depth0 = d0 >= 1;
            dp.depth0_forced = d0 == 2;
            dp.depth0_occ = d0 == 3;
        }
        dp.probe_every = env_int("RADIANCE_DRAFT_PROBE", 2, 4096, DraftController::kProbeEvery);
        dp.backoff = env_int("RADIANCE_DRAFT_PROBE_BACKOFF", 0, DraftController::kBackoffMax, 0);
        /* The lend's start value; it acts only once the engine set it up (set_lend_view). */
        dp.lend = env_int("RADIANCE_DRAFT_LEND", -1, 4096, 0);
        dp.borrow = env_int("RADIANCE_DRAFT_LEND_BORROW", 0, 1, 0) == 1;
        hybrid_ = env_int("RADIANCE_DRAFT_HYBRID", 0, 1, 0) == 1;
        hybrid_match_ = env_int("RADIANCE_DRAFT_HYBRID_MATCH", 1, 256, LookupGate::kLongMatch);
        if (dp.depth0 && !dp.adapt)
            RAD_INFO("RADIANCE_DRAFT_DEPTH0=1: depth 0 acts only under the adaptive window, which "
                     "is off (--draft-window)");
        if (hybrid_ && !draft_head_) {
            RAD_WARN("RADIANCE_DRAFT_HYBRID=1: this deployment has no draft head that drafts "
                     "chains; off");
            hybrid_ = false;
        }
        if (hybrid_)
            RAD_INFO("draft hybrid: a sequence whose prompt lookup matches %d or more tokens back "
                     "verifies the lookup's proposal instead of the head's, and its next step is "
                     "planned after the commit", hybrid_match_);
        hybrid_lookup_ = hybrid_head_ = hybrid_unahead_ = 0;
        acc_head_d_ = acc_head_a_ = acc_look_d_ = acc_look_a_ = 0;
        /* DRAFTER track round 129, probe FRSP (scheduler.h frsp_rank_): the ranking file once, the thresholds */
        frsp_rank_.clear();
        frsp_nm_ = 0;
        if (const char* e = std::getenv("RADIANCE_DRAFT_FRS_PROBE"); e && *e && draft_head_) {
            std::string spec(e), path = spec;
            const size_t colon = spec.rfind(':');
            if (colon != std::string::npos) {
                path = spec.substr(0, colon);
                const char* q = spec.c_str() + colon + 1;
                for (char* end = nullptr; frsp_nm_ < 4 && *q; q = end) {
                    const long v = std::strtol(q, &end, 10);
                    if (end == q || v < 1 || v > INT32_MAX) { frsp_nm_ = 0; break; }
                    frsp_m_[frsp_nm_++] = (int32_t)v;
                    if (*end == ',') ++end;
                }
            } else {
                const int32_t dm[3] = { 8080, 12288, 16160 };
                for (int32_t m : dm) frsp_m_[frsp_nm_++] = m;
            }
            const int64_t nv = prog.meta.n_vocab;
            if (FILE* fp = frsp_nm_ > 0 && nv > 0 ? std::fopen(path.c_str(), "rb") : nullptr) {
                frsp_rank_.resize((size_t)nv);
                const size_t got = std::fread(frsp_rank_.data(), sizeof(int32_t), (size_t)nv, fp);
                char extra;
                const bool tail = std::fread(&extra, 1, 1, fp) == 1;
                std::fclose(fp);
                if (got != (size_t)nv || tail) frsp_rank_.clear();
            }
            if (frsp_rank_.empty()) {
                RAD_WARN("RADIANCE_DRAFT_FRS_PROBE=%s: not FILE[:M1,M2,M3,M4] with FILE = %lld i32 values; off", e,
                         (long long)nv);
                frsp_nm_ = 0;
            } else {
                int64_t kept[4] = {};
                for (int32_t v : frsp_rank_)
                    for (int k = 0; k < frsp_nm_; ++k) kept[k] += v < frsp_m_[k];
                static std::atomic<int> said{0};
                if (said.fetch_add(1, std::memory_order_relaxed) == 0)
                    RAD_INFO("probe FRSP (RADIANCE_DRAFT_FRS_PROBE): accepted head drafts outside each shard's top M of %s, M "
                             "%d / %d / %d / %d (tokens kept %lld / %lld / %lld / %lld of %lld; 0 = no such M) -- log only, "
                             "fn4 \"frs_probe\"", path.c_str(), frsp_m_[0], frsp_m_[1], frsp_m_[2], frsp_m_[3],
                             (long long)kept[0], (long long)kept[1], (long long)kept[2], (long long)kept[3], (long long)nv);
                fn4::frsp_register(frsp_m_, frsp_nm_);
            }
        }
    }
    RAD_TRY(draft_.configure(dp));
    /* fn4 (runtime/fn4_switch.h): /admin/fn4 reports this scheduler's window and refuses an
     * adaptive one its drafter cannot run. */
    fn4::draft_register(draft_.can_adapt(), draft_.adaptive());
    fn4::hybrid_register(draft_head_);
    fn4::note_sched(fn4::kDraftDepth0, draft_.depth0_mode());
    fn4::note_sched(fn4::kDraftProbe, draft_.probe_every());
    fn4::note_sched(fn4::kDraftHybrid, hybrid_ ? 1 : 0);
    fn4::note_sched(fn4::kDraftHybridMatch, hybrid_match_);
    fn4::note_sched(fn4::kDraftProbeBackoff, draft_.backoff());
    /* Lever DL: reported as set; acting only once the engine sets it up (set_lend_view). */
    lend_view_ = nullptr;
    lend_capable_ = false;
    dl_state_ = 0;
    dl_changes_ = 0;
    dl_cycles_ = 0;
    lent_cycles_ = lent_plain_steps_ = lent_probe_steps_ = transit_steps_ = 0;
    lent_plain_ms_ = lent_probe_ms_ = transit_ms_ = 0.0;
    fn4::note_sched(fn4::kDraftLend, draft_.lend());
    fn4::note_sched(fn4::kDraftLendBorrow, draft_.borrow() ? 1 : 0);
    fn4::note_sched(fn4::kDraftLendHyst, draft_.lend_hyst());
    fn4::note_sched(fn4::kDraftOcc, draft_.occ());       /* lever Z0-O */
    fn4::note_sched(fn4::kDraftOccK, draft_.occ_k());
    fn4::note_sched(fn4::kDraftDcap, draft_.dcap());     /* SPB */
    fn4::note_sched(fn4::kDraftDcapN, draft_.dcap_n());
    fn4::note_sched(fn4::kDraftCostAge, draft_.cost_age());   /* DCA */
    fn4::note_sched(fn4::kDs41PskK, psk_k_);            /* lever PSK design 2 */
    /* Prompt lookup as the deployment's only drafter verifies a proposal only when it pays
     * (lookup.h). Not configurable: the one deployment property it needs, the cost of a verify
     * row, is measured. */
    {
        const RadDrafterDecl& dd = prog.drafter;
        const bool head =
            (dd.kind == RAD_DRAFT_SERIAL || dd.kind == RAD_DRAFT_BLOCK) && dd.depth > 0;
        lookup_gate_on_ = cfg.n_spec > 0 && !head;
        lookup_.configure(lookup_gate_on_ ? cfg.n_spec : 0);
        if (lookup_gate_on_)
            RAD_INFO("prompt lookup: a proposal is verified when its sequence's record says it "
                     "pays for its verify rows at the measured step cost; one held back is still "
                     "scored against the text that follows");
    }
    draft_est_.clear();
    draft_est_.reserve((size_t)cfg.max_seqs);

    /* tp8 loop D47 (RADIANCE_PP_BG_ROWS=N with RADIANCE_PP_BG_LANE=k): a BG lane (the last k; it holds no sequence, its steps
     * carry only lent newcomers, lane_split_bg lends into it only below N pieces) carves its block tables for N rows */
    if (lanes_ && n_lanes_ > 1) {
        const int kbg = LaneSet::bg_env() < n_lanes_ ? LaneSet::bg_env() : 0;
        const bool bgl = kbg > 0 && lane_ >= n_lanes_ - kbg;
        /* tp8 loop D47b (RADIANCE_PP_LANE_ROWS=M): a decode lane's own cards (the split below) + M lent pieces */
        const int64_t nd = n_lanes_ - kbg, cards = bgl ? 0 : ((int64_t)lane_ + 1) * cfg.max_seqs / nd - (int64_t)lane_ * cfg.max_seqs / nd;
        /* lane 0 keeps --max-num-seqs rows: the MERGE target (fn4 pp_merge 1 / 2: LaneSet::merge_into moves every decode
         * lane's requests and free cards into lane 0, so it may hold every card) */
        const int64_t m = (lane_ == 0 && !LaneSet::lane0_rows_env()) ? 0 : LaneSet::lane_rows_env();   /* VRAM audit 26.11.: lane 0 too */
        builder_.set_bt_rows(bgl ? LaneSet::bg_rows_env() : m > 0 ? LaneSet::lane_rows(cards, m, cfg.max_seqs) : 0);
        /* PRB track 29.11. lever LLP-T (RADIANCE_STEP_BT_LANE_TOKENS=T0,T1,..): this lane's block tables at its own T (0 = not
         * capped), an empty / missing entry RADIANCE_STEP_BT_TOKENS's; unset: every lane at RADIANCE_STEP_BT_TOKENS, today */
        const int64_t lt = BatchBuilder::bt_lane_tokens_env(lane_);
        if (lt == -2) {
            RAD_ERR("RADIANCE_STEP_BT_LANE_TOKENS='%s' (lever LLP-T): not a list of decimal token counts (>= 0, an entry may be empty, "
                    "at most 64): refused", std::getenv("RADIANCE_STEP_BT_LANE_TOKENS"));
            return RAD_E_INVAL;
        }
        builder_.set_bt_tokens(lt);
    }
    RAD_TRY(builder_.init(prog, cfg, geo_, kvgeom_, ranks));
    /* tp8 prefill P0: a lane's window rows from their own window (BatchBuilder::win_row) */
    builder_.set_lanes_rebase(n_lanes_ > 1);
    /* The builder's bound, not a second derivation: the block tables were sized for it. */
    ctx_limit_ = builder_.max_ctx();
    /* The pool's own bound on one sequence, searched once (can_ever_fit is monotonic in the
     * length): add_locked refuses a prompt past it. */
    pool_tokens_ = -1;
    pool_refusal_.clear();
    if (const int64_t top = ctx_limit_ > 0 ? ctx_limit_ : ((int64_t)1 << 40);
        !kv->can_ever_fit(top)) {
        int64_t lo = 0, hi = top;
        if (!kv->can_ever_fit(0)) hi = 0;
        while (hi - lo > 1) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (kv->can_ever_fit(mid)) lo = mid; else hi = mid;
        }
        pool_tokens_ = hi == 0 ? 0 : lo;
        /* Worded for clients that compact a conversation on a context overflow by its message. */
        pool_refusal_ = fmt("This model's maximum context length is %lld tokens, all the KV cache "
                            "holds for one sequence: the prompt exceeds the available context "
                            "size; shorten it or give the cache more room",
                            (long long)pool_tokens_);
    }
    n_deferred_ = 0;
    closed_ = false;
    closed_status_ = RAD_E_STATE;

    /* Everything the step path touches is reserved here, so a step never calls the allocator. */
    plan_.e.reserve((size_t)cfg.max_seqs);
    part_.reserve((size_t)cfg.max_seqs);
    noa_held_.reserve((size_t)cfg.max_seqs);
    running_.reserve((size_t)cfg.max_seqs);
    waiting_.reserve((size_t)cfg.max_seqs * 4 + 64);
    free_slots_.reserve((size_t)cfg.max_seqs);
    free_cards_.resize((size_t)cfg.max_seqs);
    for (int64_t c = 0; c < cfg.max_seqs; ++c)
        free_cards_[(size_t)c] = (int32_t)(cfg.max_seqs - 1 - c);   /* 0 is taken first */
    /* tp8 S5: a pipeline lane takes its own run of the cards (lanes.h): every lane's sequences have
     * StepSlots of their own, and the lane holds at most that many sequences. */
    if (n_lanes_ > 1) {
        /* tp8 S5 review: an even split (lane l takes [l * S / N, (l + 1) * S / N)), so every lane has a card
         * whenever --max-num-seqs >= --pp-lanes, as pp_check promises; ceil(S / N) a lane left the last
         * lanes none at e.g. 6 sequences over 4 lanes, refused at start with a misleading reason. */
        /* tp8 dev M8 (RADIANCE_PP_BG_LANE=k): the last k lanes hold no sequence; the others split the cards */
        const int k = LaneSet::bg_env() < n_lanes_ ? LaneSet::bg_env() : 0;
        const int64_t nd = n_lanes_ - k;
        const bool bgl = k > 0 && lane_ >= nd;
        const int64_t lo = bgl ? 0 : (int64_t)lane_ * cfg.max_seqs / nd, hi = bgl ? 0 : ((int64_t)lane_ + 1) * cfg.max_seqs / nd;
        if (lo >= hi && !bgl) {
            RAD_ERR("scheduler: lane %d of %d has no card: --max-num-seqs %lld is below --pp-lanes", lane_, n_lanes_,
                    (long long)cfg.max_seqs);
            return RAD_E_INVAL;
        }
        size_t w = 0;
        for (size_t k = 0; k < free_cards_.size(); ++k)
            if (free_cards_[k] >= lo && free_cards_[k] < hi) free_cards_[w++] = free_cards_[k];
        free_cards_.resize(w);
    }
    reqs_.reserve((size_t)cfg.max_seqs);
    completed_.reserve((size_t)cfg.max_seqs);
    committed_.reserve((size_t)cfg.max_seqs);
    by_id_.reserve((size_t)cfg.max_seqs * 2);
    hit_blocks_.resize(prog.kv_groups.size());
    /* lever PSK design 2 / PSK-CR: the per-step plan's vectors, at most one entry a sequence (no step allocates) */
    psk_ahead_.reserve((size_t)cfg.max_seqs);
    psk_rows_.reserve((size_t)cfg.max_seqs);
    psk_flags_.reserve((size_t)cfg.max_seqs);
    for (auto& v : hit_blocks_) v.reserve(64);
    return RAD_OK;
}

void Scheduler::fini() {
    /* PRB track 29.11. (lever SBF): lever SBT's counts over the run at the stop, once a lane trimmed (log only) */
    if (builder_.bt_capped() && bt_n_[0] > 0)
        RAD_INFO("lever SBT at the stop (RADIANCE_STEP_BT_TOKENS=%lld): lane %d -- %lld steps trimmed, %lld rows held, %lld prompt rows / "
                 "%lld admissions refused, %lld steps not issued ahead, %lld refill rows deferred, kept %lld .. %lld rows a trimmed step; "
                 "lever SBF: %lld fixed lent pieces held (their fixed rows alone past the rule)", (long long)builder_.bt_tokens(),
                 lane_, (long long)bt_n_[0], (long long)bt_n_[1], (long long)bt_n_[2], (long long)bt_n_[3], (long long)bt_n_[4],
                 (long long)bt_n_[5], (long long)bt_n_[7], (long long)bt_n_[6], (long long)bt_fl_);
    for (auto& s : reqs_)
        if (s && s->req && (s->running || s->pending_free)) kv_->free_sequence(s->req->id);
    builder_.fini();
    reqs_.clear();
    free_slots_.clear();
    free_cards_.clear();
    by_id_.clear();
    running_.clear();
    waiting_.clear();
}

/* ------------------------------------------------------------------ arrival */
int Scheduler::add(std::unique_ptr<Request> r) {
    std::lock_guard<std::mutex> lk(mu_);
    return add_locked(std::move(r));
}

/* One lock for all of them, so the step that admits the first finds them all waiting. Otherwise a
 * step could start between two adds and admit a timing-dependent subset, and the batch (and its
 * tie-level rounding) would vary between identical runs. */
void Scheduler::add_all(std::unique_ptr<Request>* rs, size_t n, int* rc) {
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < n; ++i) rc[i] = add_locked(std::move(rs[i]));
}

int Scheduler::add_locked(std::unique_ptr<Request> r) {
    if (!r) return RAD_E_INVAL;
    if (r->prompt.empty()) return RAD_E_INVAL;
    if (by_id_.count(r->id)) return RAD_E_DUPLICATE;
    /* An embedding input runs in one step or not at all (Request::embed); one longer than a step
     * could never be admitted. */
    if (r->embed && (int64_t)r->prompt.size() > cfg_.max_tok) return RAD_E_INVAL;
    /* Every prompt id, tokenised or client-supplied, names a real vocabulary row: an id past the
     * embedding table is refused at admission, never staged into a pass. Raw id arrays reach here
     * straight from the request body, and an op failing mid-step is a device fault (spec §17) --
     * the whole engine would die for one bad number. Same bound as the scored-prompt check below.
     */
    for (int32_t t : r->prompt)
        if (t < 0 || t >= prog_->meta.n_vocab) {
            RAD_WARN("request %llu refused: prompt token id %d is outside the vocabulary [0, %lld)",
                     (unsigned long long)r->id, t, (long long)prog_->meta.n_vocab);
            return RAD_E_INVAL;
        }
    /* Nor could a prompt the KV pool cannot hold even alone: admission takes only what the pool
     * holds, so it would wait at the head of the queue, and everything behind it, forever. The
     * prompt is the least a request needs: its first token comes from the prefill's last row.
     * RAD_E_FULL with the sink failed here, so the caller answers it as a context overflow. */
    if (!kv_->can_ever_fit((int64_t)r->prompt.size())) {
        RAD_WARN("request %llu refused: its %zu-token prompt is longer than the KV cache can hold "
                 "for one sequence (%lld tokens)", (unsigned long long)r->id, r->prompt.size(),
                 (long long)pool_tokens_);
        server::sink_fail(r->sink, RAD_E_FULL,
                          pool_refusal_.empty() ? "the prompt is longer than the KV cache can "
                                                  "hold for one sequence"
                                                : pool_refusal_.c_str());
        return RAD_E_FULL;
    }
    /* A scored prompt names real vocabulary rows and needs one step's decision; drafts would be
     * proposed for a continuation nobody reads.
     *
     * The candidate COUNT is capped as well as their values: a scored step stages the union of
     * every staged request's candidate list as hidden and table rows in one pinned host buffer,
     * so the lists are that buffer's size and must not be a client's choice. d1's questions name
     * their prompt's written answers -- a few dozen at most -- so the cap leaves every real
     * decision request far under it and refuses only the pathological. A step whose union still
     * outgrows the pinned pool survives: Engine::stage_scored_rows cancels the scored requests
     * rather than the engine. */
    static const size_t kMaxScoredCandidates = 4096;
    if (r->token_scores) {
        if (r->embed || r->token_scores->tokens.empty()) return RAD_E_INVAL;
        if (r->token_scores->tokens.size() > kMaxScoredCandidates) {
            RAD_WARN("request %llu refused: %zu scored candidate ids, over the cap of %zu",
                     (unsigned long long)r->id, r->token_scores->tokens.size(),
                     kMaxScoredCandidates);
            return RAD_E_INVAL;
        }
        for (int32_t t : r->token_scores->tokens)
            if (t < 0 || t >= prog_->meta.n_vocab) return RAD_E_INVAL;
        r->may_speculate = false;
    }
    /* The engine has stopped. Fail the sink, which is what the caller listens to, so it is not
     * left waiting on a step that never comes. */
    if (closed_) {
        RAD_WARN("request %llu refused: %s", (unsigned long long)r->id, closed_reason_);
        server::sink_fail(r->sink, closed_status_, closed_reason_);
        return RAD_E_STATE;
    }

    int32_t slot;
    if (!free_slots_.empty()) { slot = free_slots_.back(); free_slots_.pop_back(); }
    else { slot = (int32_t)reqs_.size(); reqs_.emplace_back(); }
    if (!reqs_[(size_t)slot]) reqs_[(size_t)slot] = std::make_unique<SchedReq>();

    SchedReq& s = *reqs_[(size_t)slot];
    s.req = std::move(r);
    s.arrival = ++arrival_;
    s.arrived_us = mono_us();
    s.cbh_arr_us = cbh_now();   /* lever CBH: the hold's clock (the same monotonic clock unless a test set its own) */
    s.cbh_free = false;
    s.first_tok_us = 0;
    s.lst = SchedReq::LaneStats{};   /* tp8 prefill P0 */
    if (lanes_ && n_lanes_ > 1 && lanes_->bg_lane() >= 0) {   /* tp8 loop P65: the BG lanes idle at its arrival (the lock is held) */
        int16_t idle = 0;
        for (int l = lanes_->bg_lane(); l < lanes_->n(); ++l) idle += lanes_->bg_idle_locked(l) ? 1 : 0;
        s.lst.bg_idle_arr = idle;
    }
    s.preempted_us = 0;
    /* A recycled slot keeps its struct, and the prefill figure is computed from admitted_us
     * whenever it is non-zero: left standing, it would date this request's first token to the
     * admission of whichever request held the slot before. The re-admission guard below needs
     * it zero for the same reason -- a stale stamp would read as an earlier admission. */
    s.admitted_us = 0;
    s.slot = slot;
    s.card = -1;
    s.running = false;
    s.lent_hold = false;   /* tp8 M56 (lanes): a recycled slot holds nothing back */
    s.srf_kv = false;      /* tp8 loop P44 */
    s.srb_est = -1;        /* tp8 loop P87 (the Qwen line's c6199839: a recycled slot starts with no estimate) */
    s.srb_since_us = 0;
    s.srb_refused_us = 0;
    s.srb_seat_epoch = 0;   /* tp8 loop P94 */
    s.pub_prompt = false;  /* tp8 loop D55: a recycled slot's request has not published its prompt */
    s.rp_toks.clear();     /* tp8 loop P57 (lever PRD): a recycled slot replays nothing */
    s.rp_at = 0;
    s.pub_held = false;    /* tp8 loop D55b */
    s.phl_done = -1;       /* tp8 loop P98 */
    s.phl_moved_us = s.phl_past_us = s.phl_last_us = 0;
    s.phl_why = 0;         /* tp8 loop P98b */
    s.phl_cap_us = s.phl_head = 0;
    s.pci_n = s.pci_inc = 0;   /* tp8 loop P61 */
    s.pci_ms = s.pci_max = 0;
    s.drafter_reset();
    /* A new request's text, so a new estimate. */
    s.adapt.depth = 0;
    s.adapt.held  = 0;
    s.look.started = false;
    s.sched_tokens = 0;
    s.entry = -1;
    s.entry_next = -1;
    s.pending_free = false;
    s.reap_pending = false;
    s.ckpt_src = -1;
    s.rbh_pin = -1;   /* tp8 loop P77 */
    s.long_exp_tag = 0;   /* tp8 loop P107: a recycled slot keeps its struct -- no expiry mark, no open hold episode */
    s.long_ep_us = 0;
    s.long_walk_tag = s.srb_tag = 0;   /* tp8 loop P107 (round 105 reading aid) */
    s.long_walk_us = s.long_gap_us = 0;
    s.ep_unwalked[0] = s.ep_unwalked[1] = s.ep_unwalked[2] = 0;
    s.hit_attn = 0;
    s.hit_owed = false;
    /* Slots are reused: a request that inherited `restore_waited` would never wait for a deferred
     * release and its restore would be cut. */
    s.restore_waited = false;
    s.restore_cut = false;
    /* Lever BI / DST / NOA's per-request state (ds41-noa): a recycled slot kept the previous request's. A stale bypass_no
     * kept every later request of the slot off the bypass's held steps, uncounted (neither bypassed nor turned away). */
    s.bi_beg = s.bi_end = 0;
    s.bi_ckpt = -1;
    s.bypass_no = false;
    s.lba_no = false;   /* tp8 loop P86 */
    s.bypass_run = false;
    s.noa_starved = false;
    s.noa_displaced = false;
    s.req->state = ReqState::Waiting;

    /* The step path appends to `output`, so its capacity is settled here, on the arrival thread.
     * Bounded by the context's remaining room: reserving a caller's max_tokens as given could ask
     * for gigabytes. */
    int64_t out_cap = s.req->max_tokens > 0 ? (int64_t)s.req->max_tokens : 1;
    const int64_t ctx_room = ctx_limit_ - (int64_t)s.req->prompt.size();
    if (ctx_limit_ > 0 && out_cap > ctx_room) out_cap = ctx_room > 1 ? ctx_room : 1;
    s.req->output.reserve((size_t)out_cap + (size_t)RAD_SCHED_MAX_SPEC);

    by_id_[s.req->id] = slot;
    /* Enough headroom that a step preempting every running request does not grow the queue under
     * the lock. */
    if (waiting_.capacity() < waiting_.size() + (size_t)cfg_.max_seqs + 1)
        waiting_.reserve(waiting_.size() + (size_t)cfg_.max_seqs + 1);
    queue_insert(waiting_, slot);
    return RAD_OK;
}

Request* Scheduler::find(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    return it == by_id_.end() ? nullptr : reqs_[(size_t)it->second]->req.get();
}

bool Scheduler::running(uint64_t id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return false;
    const SchedReq& s = *reqs_[(size_t)it->second];
    return s.req && s.req->state == ReqState::Running;
}

bool Scheduler::committed_seq(uint64_t seq, uint64_t* n_out, bool* live) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const CommittedSeq& c : committed_)
        if (c.seq == seq) {
            if (n_out) *n_out = c.n_out;
            if (live) *live = c.live;
            return true;
        }
    return false;
}

int Scheduler::set_draft(uint64_t id, const int32_t* tokens, int n, const int32_t* parents) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return RAD_E_NOTFOUND;
    SchedReq& s = *reqs_[(size_t)it->second];
    if (n < 0) return RAD_E_INVAL;
    /* A tree's parents travel with its tokens; a prefix of a tree is a tree (every parent
     * precedes its child), so the caps below keep them valid. */
    s.draft_tree = parents != nullptr;
    if (parents)
        for (int i = 0; i < n && i < RAD_SCHED_MAX_SPEC; ++i) s.draft_par[i] = parents[i];
    s.req->draft_parent = parents ? s.draft_par : nullptr;

    /* The step issued ahead already verifies these: it was planned with the drafter's count and
     * the card has the tokens. The host copy is what its commit emits accepted tokens from, so it
     * must match that count, unclamped. Under the adaptive window the rounds ran for the deepest
     * sequence and expect_draft() cut this one's count to its window, so a longer proposal is cut
     * to the planned count (the window may have moved at the commit since). */
    if (next_open_ && s.entry_next >= 0) {
        /* Lever CAP48: a step issued ahead the cap cut verifies draft_next of the drafter's proposal, its first ones. */
        if ((draft_.adaptive() || s.cap_cut_next) && n > s.draft_next) n = s.draft_next;
        if (n != s.draft_next) {
            RAD_ERR("request %llu: %d draft(s) published for a step planned to verify %d",
                    (unsigned long long)id, n, s.draft_next);
            return RAD_E_STATE;
        }
        for (int i = 0; i < n; ++i) s.draft[i] = tokens[i];
        s.n_draft = n;
        s.req->n_draft = n;
        s.req->draft = n ? s.draft : nullptr;
        return RAD_OK;
    }

    /* An ineligible request gets no proposal rather than a refusal, so it decodes one token a step
     * as without a drafter. See Request::may_speculate, and step() for the gate that also catches
     * the n-gram fallback. */
    if (!s.req->may_speculate) {
        s.n_draft = 0; s.req->n_draft = 0; s.req->draft = nullptr;
        return RAD_OK;
    }

    int cap = draft_cap(s);
    if (n > cap) n = cap;
    if (n > RAD_SCHED_MAX_SPEC) n = RAD_SCHED_MAX_SPEC;
    for (int i = 0; i < n; ++i) s.draft[i] = tokens[i];
    /* --debug-draft-oracle beside a head: the harness's ids replace the head's proposal, as many as
     * the head proposed (its window and the caps above already applied), so the verify runs at the
     * head's own shape and accepts and rejects where the harness says. Past the file's end the
     * head's own tokens stay. A chain only: a tree's parents would not describe the ids, and under
     * the harness the engine asks no plugin for trees (Engine::declare). The engine issues no step
     * ahead under the harness, so this path, not the one above, publishes every proposal. */
    if (!debug_oracle_.empty() && !parents && n > 0)
        (void)debug_oracle_ids((int64_t)s.req->output.size(), n, s.draft);
    s.n_draft = n;
    s.req->n_draft = n;
    s.req->draft = s.draft;
    return RAD_OK;
}

/* ------------------------------------------------------------------ cancellation */
/* ------------------------------------------------------------------ the sink
 *
 * `Request::sink` is the server's per-request channel (core/server/sink.h), a `void*` so core/sched
 * does not depend on server types; null means nobody is listening. Tokens reach the client only
 * through a push, and every sink_* call is made from this file. A push returns false only on
 * overflow, after the sink has already failed the request, so false means stop generating. */
static server::Finish finish_of(ReqState st, const std::string& reason) {
    if (st == ReqState::Cancelled) return server::Finish::Cancelled;
    if (st == ReqState::Failed)    return server::Finish::Error;
    if (reason == "length")        return server::Finish::Length;
    return server::Finish::Stop;
}

/* The cache may not own the whole pool: it holds a reference on every block it indexes, and an
 * unbounded cache keeps the pool full, so admission pays eviction on every chunk and a run of
 * distinct large prompts wedges. A fraction of the pool is kept free (what it protects is the
 * ability to admit any sequence), trimmed after a publish rather than during admission.
 *
 * Live sequences count against the reserve too and can put it out of reach; evicting in LRU
 * order until it is met would drop shared entries (freeing nothing) and the conversation just
 * published. So the trim asks only for the blocks it is short, and the cache gives only what
 * frees a block without losing a conversation (PrefixCache::trim). */

/* tp8 loop D103 (fn4 pc_unrest, lever UNR3 in process): the prefix cache's F72 mode from here, taken right after a reset
 * emptied it; called under mu_. Unset switch = RADIANCE_PREFIX_UNREST = the mode the cache was made with: no change, no line. */
void Scheduler::apply_pc_unrest() {
    const int want = fn4::pc_unrest();
    const int mode = want == 3 ? 3 : want > 0 ? 1 : 0;
    const int now = pc_->unrest_mode();
    if (mode == now) return;
    RAD_INFO("prefix cache: F72 mode %d -> %d from this reset on (fn4 pc_unrest %d, tp8 loop D103: %s)", now, mode, want,
             mode == 3 ? "UNR3 overlays" : mode == 1 ? "F72's rule" : "off");
    pc_->set_unrest(mode);
}

/* tp8 loop D116 (fn4 pc_entry, lever PCE in process): the prefix cache's entry from here, taken right after a reset emptied it; called
 * under mu_. Only once a request set the switch (fn4::pc_entry_set): never POSTed = RADIANCE_PREFIX_ENTRY_TOKENS = the entry the cache
 * was made with, no call, no line. Init's rule (D110) first -- an entry past the lcm divides the chunk quantum, where every snapshot
 * lands -- then the cache's own (empty, no host tier, a multiple of the lcm). Taken or not, one line says so; refused, the entry stays. */
void Scheduler::apply_pc_entry() {
    if (!fn4::pc_entry_set()) return;
    const int want = fn4::pc_entry();
    const int64_t lcm = pc_->entry_lcm(), now = pc_->entry_tokens();
    if (lcm <= 0 || now <= 0) return;
    const int64_t target = want > 0 ? (int64_t)want : lcm;
    if (target == now) return;
    std::string why;
    int r = -1;
    if (target > lcm && geo_.quantum > 0 && geo_.quantum % target != 0)
        why = fmt("%lld tokens does not divide the chunk quantum %lld, where every snapshot lands", (long long)target,
                  (long long)geo_.quantum);
    else
        r = pc_->set_entry_tokens(target, &why);
    if (r > 0)
        RAD_INFO("prefix cache: %lld-token entries -> %lld from this reset on (fn4 pc_entry %d, tp8 loop D116 = lever PCE in process; the "
                 "groups' lcm %lld)", (long long)now, (long long)target, want, (long long)lcm);
    else if (r < 0)
        RAD_WARN("prefix cache: fn4 pc_entry %d not taken at this reset (%s): %lld-token entries as before (tp8 loop D116)", want,
                 why.c_str(), (long long)now);
}

/* Drop every entry, in VRAM or not (IPrefixCache::reset): an eviction does not forget an entry
 * the idle tiers hold a copy of. */
int64_t Scheduler::reset_prefix_cache() {
    int64_t dropped = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!pc_ || !cfg_.prefix_cache) return RAD_E_UNSUPPORTED;
        dropped = pc_->reset();
        apply_pc_unrest();   /* tp8 loop D103 */
        apply_pc_entry();    /* tp8 loop D116 */
        if (!reset_trim_) {
            RAD_INFO("prefix cache: reset, %lld entries dropped", (long long)dropped);
            return dropped;
        }
    }
    /* tp8 loop P60 (RADIANCE_PREFIX_RESET_TRIM=1): the entries' small chunks wait in the fastbins of the arena that made them
     * (the step path's), and the next allocation above the small-bin range there consolidates them all -- the next prompt's
     * first plan (lq264: 170-271 ms after ~800k entries). Done here, outside the step lock, the admin call returns after it. */
    const int64_t fb = rad_alloc_fastbin_chunks();
    const double ms = rad_alloc_trim();
    RAD_INFO("prefix cache: reset, %lld entries dropped; the allocator's free lists handed back in %.1f ms (%lld small free "
             "chunks before, %lld after; RADIANCE_PREFIX_RESET_TRIM=1, tp8 loop P60)", (long long)dropped, ms, (long long)fb,
             (long long)rad_alloc_fastbin_chunks());
    return dropped;
}

int Scheduler::release_session(const std::string& label, uint64_t id, int64_t keep_tokens,
                               SessionRelease* out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pc_ || !cfg_.prefix_cache) return RAD_E_UNSUPPORTED;
    if (label.empty() && id == 0) return RAD_E_INVAL;
    for (const auto& p : reqs_) {
        if (!p || !p->req) continue;
        const Request& r = *p->req;
        if (r.state == ReqState::Finished || r.state == ReqState::Failed ||
            r.state == ReqState::Cancelled)
            continue;
        if ((id != 0 && r.id == id) || (!label.empty() && r.session_label == label))
            return RAD_E_STATE;
    }
    const int rc = pc_->release_session(label, id, keep_tokens, out);
    if (rc == RAD_OK && out) {
        if (label.empty())
            RAD_INFO("prefix cache: session %llu released: %lld entries (%lld tokens), %lld "
                     "snapshots; kept %lld tokens as asked, %lld blocks shared, %lld live",
                     (unsigned long long)id, (long long)out->entries, (long long)out->tokens,
                     (long long)out->snapshots, (long long)out->kept_tokens,
                     (long long)out->kept_shared, (long long)out->kept_live);
        else
            RAD_INFO("prefix cache: session '%s' released (%lld rows): %lld entries (%lld "
                     "tokens), %lld snapshots; kept %lld tokens as asked, %lld blocks shared, "
                     "%lld live",
                     label.c_str(), (long long)out->sessions, (long long)out->entries,
                     (long long)out->tokens, (long long)out->snapshots,
                     (long long)out->kept_tokens, (long long)out->kept_shared,
                     (long long)out->kept_live);
    }
    return rc;
}

void Scheduler::trim_prefix_cache() {
    if (!pc_ || !cfg_.prefix_cache) return;
    const std::vector<int32_t>& cg = pc_->cached_groups();
    if (cg.empty()) return;
    /* An entry covers the lcm of the cached groups' block sizes and holds lcm / B blocks of a
     * group with B-token blocks (PrefixCache::blocks_per_entry). The trim asks for entries, as
     * many as the group furthest short needs. */
    int64_t entry = 0;
    for (int32_t g : cg) {
        const int64_t bs = kvgeom_.g[(size_t)g].block_size;
        if (bs > 0) entry = entry > 0 ? std::lcm(entry, bs) : bs;
    }
    if (pc_->entry_tokens() > 0) entry = pc_->entry_tokens();   /* tp8 loop D110 (lever PCE): the cache's own entry (= the lcm unset) */
    /* tp8 loop P82 (lever PCK, fn4 pc_keep / 4): the reserve as a share of the pool -- a quarter (0, today), an eighth, a
     * sixteenth, a thirty-second, or none (4: entries go only when an admission or a growth needs the room, pc_evict) */
    static const int kResDiv[5] = { 4, 8, 16, 32, 0 };
    const int rsel = std::min(fn4::pc_keep() / 4, 4);
    if (kResDiv[rsel] == 0) return;
    int64_t short_by = 0;
    for (int32_t g : cg) {
        const int64_t total = kv_->total_blocks(g), bs = kvgeom_.g[(size_t)g].block_size;
        if (total <= 0 || bs <= 0) continue;
        const int64_t reserve = total / kResDiv[rsel];   /* a quarter of the pool stays free (pc_keep R 0) */
        /* Free against the carve, not free_blocks(): on an elastic pool free_blocks() is bounded
         * by the live mark, so a pool that returned its unused top would read as nearly full and
         * the trim would drain the cache for room the pool can grow back into. */
        const int64_t blocks = reserve - (total - kv_->held_blocks(g));
        const int64_t per = std::max<int64_t>(entry / bs, 1);
        if (blocks > 0) short_by = std::max(short_by, (blocks + per - 1) / per);
    }
    if (short_by > 0) {
        pc_->note_evict_site(7);   /* tp8 loop P82: the free reserve's trim */
        const uint64_t t0 = hn_ns();
        const int64_t got = pc_->trim(short_by);
        adm_.trim_ms += (double)(hn_ns() - t0) / 1e6;
        ++adm_.trim_n;
        if (got > 0) adm_.trim_got += got;
        pc_->note_evict_site(0);
    }
}

/* What a request computed, into the prefix cache, while it still owns the blocks: at its close,
 * and at a preemption, whose recompute then adopts its prompt instead of computing it again.
 * True when published. */
void Scheduler::publish_prompt_done(SchedReq& s) {
    if (!pub_prompt_ || s.pub_prompt || !s.req || s.lent > 0 || s.req->embed) return;
    if ((int64_t)s.req->n_computed < (int64_t)s.req->prompt.size()) return;
    s.pub_prompt = true;
    /* tp8 loop P61 (lever PCI): this publish runs in the last chunk's commit, before its first token is emitted, so at 1 it is
     * incremental too (the close publishes whole and drops the state) */
    const bool pci = (fn4::sched_pub_inc() & 1) != 0;
    const int inc_before = s.pci_inc;
    const auto t0 = std::chrono::steady_clock::now();
    const bool published = publish_prefix(s, /*chunk=*/pci, kPchPubPrompt);
    const double last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (s.pci_n >= 1)   /* the chunk publishes before this one (a prompt of 2+ chunks), whichever lane is its home */
        RAD_INFO("prefix cache: request %llu's prompt of %zu tokens: %d chunk publishes (tp8 loop D55b) took %.1f ms on the host, the "
                 "longest %.2f ms; %d of them incremental; its last chunk's publish %.2f ms (%s) before its first token (fn4 "
                 "sched_pub_inc, lever PCI, tp8 loop P61)", (unsigned long long)s.req->id, s.req->prompt.size(), (int)s.pci_n, s.pci_ms,
                 s.pci_max, inc_before, last_ms, s.pci_inc > inc_before ? "incremental" : "whole");
    s.pci_n = s.pci_inc = 0;
    s.pci_ms = s.pci_max = 0;
    if (published) {
        ++pub_prompt_n_;
        pub_prompt_tok_ += s.req->n_computed;
        RAD_DEBUG("prefix cache: request %llu's prompt of %lld tokens published at its last chunk's commit (tp8 loop D55; %lld so "
                  "far)", (unsigned long long)s.req->id, (long long)s.req->n_computed, (long long)pub_prompt_n_);
    }
}

/* tp8 loop D55b: RADIANCE_SCHED_PUB_PROMPT=2 -- the committed part of a running prompt, chunk by chunk */
void Scheduler::publish_chunk_done(SchedReq& s) {
    if (pub_mode_ < 2 || s.pub_prompt || !s.req || s.req->embed) return;
    if (!cfg_.prefix_cache || !pc_) return;   /* tp8 loop P61: nothing to publish (publish_prefix would refuse), nothing counted */
    if ((int64_t)s.req->n_computed >= (int64_t)s.req->prompt.size()) return;   /* the last chunk: publish_prompt_done */
    const auto t0 = std::chrono::steady_clock::now();   /* tp8 loop P61: the publish's host time, lever PCI's own quantity */
    (void)publish_prefix(s, /*chunk=*/true, kPchPubChunk);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++s.pci_n;
    s.pci_ms += ms;
    s.pci_max = std::max(s.pci_max, ms);
    /* tp8 loop P98b (host tests only; read once): RADIANCE_SCHED_TEST_CHUNK_MS=N -- each committed prefill chunk but a prompt's last
     * sleeps N ms after its publish, so a running prompt's committed end moves one chunk every >= N ms: the slowly moving sibling of
     * DECODE NOTE 15:18 (25.11.) without the cards' load. Timing only. */
    static const int64_t test_chunk_ms = [] {
        const char* e = std::getenv("RADIANCE_SCHED_TEST_CHUNK_MS");
        return e && *e ? std::max<int64_t>(0, std::atoll(e)) : (int64_t)0;
    }();
    if (test_chunk_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(test_chunk_ms));
}

/* tp8 loop D55b: does a RUNNING prompt (this lane's or another's: the lane schedulers share lane 0's mutex) share at least
 * kPubHoldMin tokens with `s`'s prompt and not yet have that head in the cache? Only fresh requests wait, only on admitted ones
 * (never on another waiting one: no cycle), and never past pub_hold_us_ from the arrival. */
bool Scheduler::pub_holds(const SchedReq& s, bool walk) const {
    if (pub_hold_us_ <= 0 || !s.req || s.req->embed || s.req->media || s.req->n_computed != 0 ||
        s.req->state == ReqState::Preempted)
        return false;
    const int64_t now = mono_us();
    /* tp8 loop P98 (lever PHL, fn4 sched_pub_inc + 4): past the bound the hold goes on while the sibling's committed end moves */
    const bool phl = (fn4::sched_pub_inc() & 4) != 0;
    if (s.arrived_us <= 0) return false;
    const bool past = now - s.arrived_us > pub_hold_us_;
    if (past && !phl) return false;
    /* tp8 loop P98b: a hold PHL's total cap ended stays ended (the cap is a time from the arrival: it does not come back) */
    if (past && s.phl_why) return false;
    const std::vector<int32_t>& p = s.req->prompt;
    int64_t best = -1;   /* tp8 loop P98: the holding sibling's committed end */
    int64_t head = 0;    /* tp8 loop P98b: the head the holding sibling would give it (the rows its wait saves) */
    auto holds_on = [&](const SchedReq* o, int64_t bumped) {
        if (!o || o == &s || !o->req || o->req->embed || o->req->state != ReqState::Running) return false;
        const std::vector<int32_t>& q = o->req->prompt;
        /* available: the whole prompt published (D55), or with per-chunk publishing its computed end past the head. tp8 loop D57
         * (bit 2): the committed end -- the planning lane's lane_plan_begin bumps n_computed past the rows lent to other lanes.
         * Asked before the shared head is measured (tp8 loop D57: the same answer, but a decoder -- its prompt published or
         * computed -- costs no token compare; a walk asked 10 held siblings x 31 decoders x a 20,000-token head before) */
        const int64_t done = (int64_t)o->req->n_computed - bumped;
        if (o->pub_prompt || done >= (int64_t)q.size()) return false;
        const size_t n = std::min(p.size(), q.size());
        const int64_t common = (int64_t)(std::mismatch(p.begin(), p.begin() + (long)n, q.begin()).first - p.begin());
        if (common < kPubHoldMin) return false;
        const int64_t shared = std::min<int64_t>(common, (int64_t)p.size() - 1);
        if (pub_mode_ >= 2 && done >= shared) return false;
        best = std::max(best, done);
        head = std::max(head, shared);
        return true;
    };
    auto scan = [&](const Scheduler& L) {
        auto at = [&](int32_t slot) { return slot >= 0 && (size_t)slot < L.reqs_.size() ? L.reqs_[(size_t)slot].get() : nullptr; };
        auto bump = [&](int32_t slot) -> int64_t {
            if (!(d57_ & 2)) return 0;
            for (const auto& [b, rows] : L.lane_bump_)
                if (b == slot) return rows;
            return 0;
        };
        for (int32_t slot : L.running_)
            if (holds_on(at(slot), bump(slot))) return true;
        /* tp8 loop D57 (bit 2): the planning lane's prompts with a piece in another lane are out of running_ for its plan */
        if (d57_ & 2)
            for (int32_t slot : L.lane_out_)
                if (holds_on(at(slot), 0)) return true;
        return false;
    };
    bool held = false;
    /* this walk's own admissions join running_ only after the walk (took_): a sibling admitted just before is running too */
    if (walk)
        for (size_t i : took_)
            if (i < waiting_.size() && holds_on(reqs_[(size_t)waiting_[i]].get(), 0)) { held = true; break; }
    if (!held) {
        if (lanes_ && n_lanes_ > 1) {
            for (int l = 0; l < n_lanes_ && !held; ++l)
                if (const Scheduler* L = lanes_->lane(l); L && scan(*L)) held = true;
        } else {
            held = scan(*this);
        }
    }
    if (!held || !past) return held;
    /* tp8 loop P98 (lever PHL): past the bound -- on while the sibling's committed end moved within the window (a sibling that
     * stalls a whole window lets the prompt compute its head itself, as at the bound before) */
    if (best > s.phl_done || s.phl_moved_us <= 0) {
        s.phl_done = std::max(s.phl_done, best);
        s.phl_moved_us = now;
    }
    if (now - s.phl_moved_us > (phl_window_us_ > 0 ? phl_window_us_ : pub_hold_us_)) return false;
    /* tp8 loop P98b (PHL's total cap; DECODE NOTE 15:18 25.11., lq333-stk arm tq: request 2886 held 84,248.5 ms past the bound while
     * its sibling moved one chunk every < 3 s): a hold past the bound ends -- for good -- at max(bound, the shared head's rows at
     * phl_rows_s_ rows a second) from the arrival: no longer than computing that head itself would take at that rate. The prompt then
     * goes to admission as at the bound and hits what the sibling has published so far (D55b's chunk publishes): rule A. A head
     * under bound x rate rows ends at the bound's first walk (as without PHL: no wait past the bound, no lanes-line note) */
    if (phl_rows_s_ > 0) {
        const int64_t cap = std::max<int64_t>(pub_hold_us_, (int64_t)((double)head * 1e6 / (double)phl_rows_s_));
        if (now - s.arrived_us > cap) {
            s.phl_why = 1;
            s.phl_cap_us = cap;
            s.phl_head = head;
            if (s.phl_past_us > 0) s.phl_last_us = now;
            return false;
        }
    }
    if (s.phl_past_us <= 0) s.phl_past_us = now;
    s.phl_last_us = now;
    return true;
}

bool Scheduler::publish_prefix(SchedReq& s, bool chunk, int site) {
    const uint64_t pch0 = hn_ns();   /* tp8 loop D110: the call's host time by site (reads only) */
    struct PchEnd {
        Scheduler* me; int site; uint64_t t0;
        ~PchEnd() { if (site >= 0 && site < kPchN) me->pch_add(site, t0); }
    } pch_end{ this, cfg_.prefix_cache && pc_ ? site : -1, pch0 };
    if (cfg_.prefix_cache && pc_ && kv_->has_sequence(s.req->id) &&
        s.req->n_computed > 0 && !kv_->has_runtime_window(s.req->id)) {
        /* R-SWA: a sequence with a runtime window is not published (KVManager::set_window). Its
         * table is a reference plus a ring rather than a prefix from position 0, and the window
         * length is runtime data that no cache key carries; a hit would adopt blocks for a window
         * this sequence does not have. prefix.cpp already skips a windowed group -- this makes the
         * policy explicit, rather than a consequence of the kind declared at build time. */
        const std::vector<int32_t>& cg = pc_->cached_groups();
        pub_blocks_.assign(cg.size(), {});
        bool ok = !cg.empty();
        for (size_t i = 0; i < cg.size(); ++i) {
            /* A rebased table does not describe the prefix from position 0, so it cannot be
             * published. cached_groups() already excludes windowed groups; this is a backstop. */
            if (kv_->first_block_pos(s.req->id, cg[i]) != 0) { ok = false; break; }
            pub_blocks_[i] = kv_->block_table(s.req->id, cg[i]);
        }
        if (ok) {
            /* lever PPO (pub_prompt_only_): the prompt's rows only; a request still in its prompt publishes what it computed */
            int64_t n_pub = s.req->n_computed;
            if (pub_prompt_only_ && n_pub > (int64_t)s.req->prompt.size()) {
                ++m_.ppo_withheld;
                m_.ppo_rows += n_pub - (int64_t)s.req->prompt.size();
                n_pub = (int64_t)s.req->prompt.size();
            }
            /* tp8 loop P61 (lever PCI, fn4 sched_pub_inc 1): a running prompt's chunk publish only over what changed */
            const bool inc = chunk && (fn4::sched_pub_inc() & 1);
            if (inc) ++s.pci_inc;
            const int rc = inc ? pc_->insert_chunk(*s.req, pub_blocks_, n_pub) : pc_->insert(*s.req, pub_blocks_, n_pub);
            if (rc < 0)
                RAD_DEBUG("prefix cache: request %llu not published: %s",
                          (unsigned long long)s.req->id, rad_strerror(rc));
            trim_prefix_cache();
            return rc >= 0;
        }
    }
    return false;
}

void Scheduler::close_request(SchedReq& s, ReqState st, const char* reason, bool defer_free,
                              bool publish, int status, const char* why) {
    ++step_finished_;
    /* Publish before freeing: this is the only moment the whole prefix is both computed and still
     * owned. insert() takes its own KV references, so the blocks survive the free below. Cancelled
     * and failed requests are published too; their prompts were computed, and a client that hangs
     * up mid-answer is likely to ask for that prefix again. */
    if (publish) (void)publish_prefix(s);
    rbh_release(s);   /* tp8 loop P77 (lever RBH): a held restore's pin, if any */

    if (cfg_.prefix_cache && pc_) pc_->release(*s.req);
    if (pc_) pc_->chunk_forget(s.req->id);   /* tp8 loop P61 */
    /* Prompt lookup's index is this text's alone. */
    s.ngram_ix.reset();
    if (lookup_gate_on_ && s.look.started && s.look.proposed > 0)
        RAD_DEBUG("prompt lookup: request %llu made %lld proposals, held back %lld (%lld drafts, "
                  "%lld of those scored came true); a %d-draft verify costs %.2f plain steps",
                  (unsigned long long)s.req->id, (long long)s.look.proposed,
                  (long long)s.look.held, (long long)s.look.held_drafts,
                  (long long)s.look.held_hits, lookup_.max_depth(),
                  lookup_.step_cost(1 + lookup_.max_depth()) / lookup_.step_cost(1));
    s.look.started = false;
    /* Fold what the draft head did on this text into the next text's starting estimate, once:
     * marking it unstarted makes a second close add nothing. */
    if (draft_.adaptive()) {
        draft_.adapt_retire(s.adapt);
        s.adapt.depth = 0;
    }

    if (defer_free) {
        if (!s.pending_free) ++n_deferred_;
        s.pending_free = true;
    } else if (kv_->has_sequence(s.req->id)) {
        /* A preempted request has had its blocks taken, but the manager may still know the
         * sequence and a state slot; asking first avoids relying on free_sequence() being
         * idempotent. */
        kv_->free_sequence(s.req->id);
    }
    if (!defer_free) drop_card(s);
    s.running = false;
    s.req->state = st;
    if (s.req->finish_reason.empty() && reason) s.req->finish_reason = reason;
    queue_erase(running_, s.slot);
    queue_erase(waiting_, s.slot);
    /* tp8 loop P44 (upstream 67cf57b8): a request finished beside others -- the next step is planned as today (sched_srf) */
    if (st == ReqState::Finished && !s.req->embed && !running_.empty()) finished_beside_ = true;
    s.n_draft = 0;

    /* Terminal. The sink keeps the first finish, so a cancel racing a natural stop yields one
     * reason. This is the producer's last touch of the sink, which the HTTP thread waits on. */
    if (st == ReqState::Failed && status < 0) server::sink_fail(s.req->sink, status, why);
    else server::sink_finish(s.req->sink, finish_of(st, s.req->finish_reason));

    if (st == ReqState::Failed)         ++m_.failed;
    else if (st == ReqState::Cancelled) ++m_.cancelled;
    else                                ++m_.finished;
    completed_.push_back(s.req->id);
}

/* Reserve a checkpoint slot for the state at `pos`, written after the entry's row `tok`. A
 * refusal leaves the entry without one. */
void Scheduler::reserve_ckpt(StepEntry& e, const Request& r, int64_t pos, int32_t tok) {
    int32_t cs = -1;
    /* R-SWA: a sequence with a runtime window is never checkpointed. The window is runtime data
     * (the prompt's own length), so a slot would describe a window the sequence does not have, and
     * the ring is not the [lo, pos) block list a restore seeds. The prefix cache can never reuse
     * it either, so the copy would be dead weight. */
    if (kv_->has_runtime_window(r.id)) return;
    pc_->set_ckpt_policy(fn4::pc_keep() % 4);   /* tp8 loop P82 (lever PCK): the retention a full store runs; 0 = the start's */
    if (pc_->reserve_checkpoint(r, pos, &cs) < 0 || cs < 0) return;
    e.ckpt_tok = tok;
    e.ckpt_slot = cs;
    ++m_.checkpoints_written;
    /* lever PSK design 2: a planned request's snapshot (psk_ckpt kept only its targets) */
    if (e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot] && reqs_[(size_t)e.slot]->psk_k > 0)
        ++m_.psk_ckpt_anchor;
    if (e.cr_replay && pos == r.cr_end) ++m_.psk_cr_end_ckpts;   /* ds41-pskcr2: the snapshot at a replay's end */
    /* lever G: a fine tail snapshot (off the resume grid), and the rows between it and the prompt's end */
    if (r.tail_grid > 0 && !e.cr_replay && !geo_.on_grid(pos) && e.slot >= 0 && (size_t)e.slot < reqs_.size() &&
        reqs_[(size_t)e.slot] && pos == tail_checkpoint(reqs_[(size_t)e.slot]->seq_len(), r.tail_grid)) {
        ++tg_n_[1];
        tg_n_[2] += reqs_[(size_t)e.slot]->seq_len() - pos;
    }
}

int Scheduler::fail_prefilling(const char* why) {
    std::lock_guard<std::mutex> lk(mu_);
    /* The sink keeps this pointer past the call (Sink::why_). */
    stream_why_ = why ? why : "kv streaming overflow";
    why = stream_why_.c_str();
    int n = 0;
    /* The prompts the step just committed completed; when it produced no row (a middle prefill
     * chunk), every request still prefilling, whose next chunk would read the failed table. */
    const bool by_step = !last_prefill_ids_.empty();
    auto fail = [&](SchedReq& s) {
        if (s.req->state != ReqState::Running && s.req->state != ReqState::Preempted &&
            s.req->state != ReqState::Waiting)
            return;
        /* The next step may already be issued, so blocks it names stay until its commit, as for
         * cancel(). */
        const bool in_flight = in_step(s) || block_holds(s.req->id);
        /* RAD_E_FULL: the ring ran out (RAD_E_STATE would read "called in the wrong phase"). */
        close_request(s, ReqState::Failed, "kv_stream_overflow", in_flight,
                      /*publish=*/false, RAD_E_FULL, why);
        ++n;
    };
    if (by_step) {
        for (uint64_t id : last_prefill_ids_) {
            auto it = by_id_.find(id);
            if (it != by_id_.end()) fail(*reqs_[(size_t)it->second]);
        }
    } else {
        std::vector<int32_t> live(running_);
        live.insert(live.end(), waiting_.begin(), waiting_.end());
        for (int32_t slot : live) {
            if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) continue;
            SchedReq& s = *reqs_[(size_t)slot];
            if ((int64_t)s.req->n_computed < (int64_t)s.req->prompt.size()) fail(s);
        }
    }
    return n;
}

int Scheduler::cancel(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return RAD_E_NOTFOUND;
    SchedReq& s = *reqs_[(size_t)it->second];
    if (s.req->state == ReqState::Finished || s.req->state == ReqState::Cancelled)
        return RAD_OK;

    /* Blocks go back now (spec §14), unless a step in flight or a drafter snapshot still names
     * the request; then commit or sweep_deferred releases them (SchedReq::pending_free). */
    const bool in_flight = in_step(s) || block_holds(id);
    close_request(s, ReqState::Cancelled, "cancelled", in_flight);
    return RAD_OK;
}

void Scheduler::take_completed(std::vector<uint64_t>* out) {
    if (!out) return;
    out->clear();
    std::lock_guard<std::mutex> lk(mu_);
    if (!next_open_) { out->swap(completed_); return; }
    /* A request the next step still carries is held back: that step's sampler is staged for it
     * after this one commits, so its sampler state must outlive the finish by one step. */
    size_t keep = 0;
    for (uint64_t id : completed_) {
        auto it = by_id_.find(id);
        const bool held = it != by_id_.end() && reqs_[(size_t)it->second]->entry_next >= 0;
        if (held) completed_[keep++] = id;
        else out->push_back(id);
    }
    completed_.resize(keep);
}

void Scheduler::release_locked(SchedReq& s) {
    if (s.pending_free) { free_kv(s); s.pending_free = false; --n_deferred_; }
    if (s.reap_pending) { s.reap_pending = false; --n_deferred_; }
    by_id_.erase(s.req->id);
    s.req.reset();
    free_slots_.push_back(s.slot);
}

void Scheduler::free_kv(SchedReq& s) {
    kv_->free_sequence(s.req->id);
    ++kv_free_epoch_;   /* tp8 loop P94: room may have come back for a waiting prompt lever SRB's seat valve set aside */
    drop_card(s);
}

void Scheduler::drop_card(SchedReq& s) {
    if (s.card < 0) return;
    free_cards_.push_back(s.card);
    s.card = -1;
}

bool Scheduler::block_holds(uint64_t id) const {
    for (const BlockSeq& d : block_) if (d.seq == id) return true;
    for (const SerialSeq& m : serial_) if (m.seq == id) return true;
    return false;
}

const Request* Scheduler::live_req(int32_t slot, uint64_t id) const {
    if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) return nullptr;
    const SchedReq& s = *reqs_[(size_t)slot];
    return (s.req && s.req->id == id) ? s.req.get() : nullptr;
}

void Scheduler::sweep_deferred() {
    if (n_deferred_ <= 0) return;
    for (auto& up : reqs_) {
        if (!up) continue;
        SchedReq& s = *up;
        if (!s.req || (!s.reap_pending && !s.pending_free)) continue;
        if (in_step(s)) continue;
        if (block_holds(s.req->id)) continue;
        if (s.reap_pending) { release_locked(s); continue; }
        /* A free deferred on a drafter snapshot, for a request not yet reaped: only the blocks
         * go back. */
        free_kv(s);
        s.pending_free = false;
        --n_deferred_;
    }
}

bool Scheduler::has_deferred() const {
    std::lock_guard<std::mutex> lk(mu_);
    return n_deferred_ > 0;
}

void Scheduler::release_deferred() {
    std::lock_guard<std::mutex> lk(mu_);
    sweep_deferred();
}

void Scheduler::shutdown(const char* reason, int status) {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
    closed_reason_ = reason ? reason : "the engine has stopped";
    closed_status_ = status < 0 ? status : RAD_E_STATE;
    /* Copied first: close_request erases from both queues. */
    std::vector<int32_t> live(running_);
    live.insert(live.end(), waiting_.begin(), waiting_.end());
    for (int32_t slot : live) {
        SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req) continue;
        close_request(s, ReqState::Failed, closed_reason_, /*defer_free=*/false,
                      /*publish=*/false, closed_status_, closed_reason_);
    }
    /* Nothing will commit again, so no entry of the last step still owns its slot. */
    step_open_ = false;
    next_open_ = false;
    for (auto& up : reqs_) if (up) { up->entry = -1; up->entry_next = -1; }
    block_.clear();
    serial_.clear();
    sweep_deferred();
}

int Scheduler::reap(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return RAD_E_NOTFOUND;
    int32_t slot = it->second;
    SchedReq& s = *reqs_[(size_t)slot];
    if (s.req->state == ReqState::Running || s.req->state == ReqState::Waiting ||
        s.req->state == ReqState::Preempted)
        return RAD_E_STATE;
    /* Not while a step in flight or a drafter snapshot still points at the slot
     * (SchedReq::reap_pending). For a drafter snapshot, keeping the Request alive rather than
     * dropping the row also preserves the row mapping the engine sized its readback from. */
    if (in_step(s) || block_holds(id)) {
        if (!s.reap_pending) ++n_deferred_;
        s.reap_pending = true;
        return RAD_OK;
    }
    release_locked(s);
    return RAD_OK;
}

int Scheduler::queue_snapshot(uint64_t* out, int max) const {
    std::lock_guard<std::mutex> lk(mu_);
    int n = 0;
    for (int32_t slot : waiting_) {
        if (n >= max) break;
        out[n++] = reqs_[(size_t)slot]->req->id;
    }
    return n;
}

/* Copied out under the step lock rather than handed out as pointers; see ReqStat. */
int Scheduler::requests(ReqStat* out, int max) const {
    std::lock_guard<std::mutex> lk(mu_);
    return requests_locked(out, max);
}

int Scheduler::requests_locked(ReqStat* out, int max) const {
    const int64_t now = mono_us();
    const int32_t n_groups = prog_ ? (int32_t)prog_->kv_groups.size() : 0;

    int n = 0;
    for (const auto& p : reqs_) {
        if (n >= max) break;
        if (!p || !p->req) continue;
        const SchedReq& s = *p;
        const Request&  r = *s.req;
        ReqStat& o = out[n++];
        o.id              = r.id;
        o.state           = (int)r.state;
        o.running         = s.running;
        o.prompt_tokens   = (int64_t)r.prompt.size();
        o.computed_tokens = r.n_computed;
        o.cached_tokens   = r.n_cached;
        o.output_tokens   = (int64_t)r.output.size();
        o.max_tokens      = r.max_tokens;
        o.ctx_tokens      = s.seq_len();
        /* Blocks add up across paged groups, tokens do not: the groups share one token axis, so
         * summing tokens would count the context once per group against a pool capacity that is
         * one group's. The token figure is the largest group's, comparable with
         * SchedMetrics::kv_tokens_used. */
        o.kv_blocks = o.kv_tokens = 0;
        for (int32_t g = 0; g < n_groups; ++g) {
            const int64_t bt = kv_->block_tokens(g);
            if (bt <= 0) continue;                    /* stateful groups are not paged */
            const int64_t held = (int64_t)kv_->block_table(r.id, g).size();
            o.kv_blocks += held;
            if (held * bt > o.kv_tokens) o.kv_tokens = held * bt;
        }
        o.n_draft         = s.n_draft;
        o.slot            = s.slot;
        o.age_s           = (double)(now - s.arrived_us) / 1e6;
        o.ttft_s          = s.first_tok_us ? (double)(s.first_tok_us - s.arrived_us) / 1e6 : -1.0;
        o.prefill_s       = (s.first_tok_us && s.admitted_us)
                            ? (double)(s.first_tok_us - s.admitted_us) / 1e6 : -1.0;
        /* Since the first token, not admission, so time spent queued does not read as slow
         * decode. */
        const double dec = s.first_tok_us ? (double)(now - s.first_tok_us) / 1e6 : 0.0;
        o.decode_tps      = dec > 1e-3 ? (double)r.output.size() / dec : 0.0;
    }
    std::sort(out, out + n, [](const ReqStat& a, const ReqStat& b) { return a.id < b.id; });
    return n;
}

/* ------------------------------------------------------------------ drafting */
/* Prompt-lookup drafting: find where the last few committed tokens last occurred in the same
 * sequence and propose what followed. On code, diffs and JSON it is right often enough to pay,
 * and a wrong guess costs only bandwidth, since the verify still emits the target's token. Built
 * in rather than a plugin because there is no model to load and no extra forward pass.
 *
 * Longest pattern and most recent occurrence first: a longer match predicts better, and falling
 * back to shorter ones only on a miss keeps common bigrams from dragging acceptance down. A
 * declared draft head calls set_draft() before step(), so this only fills an empty proposal.
 *
 * The occurrence comes from the sequence's own index (ngram.h): O(pattern) a lookup, plus the
 * n-grams the last commit added, rather than a scan of the context. */
int Scheduler::draft_ngram(SchedReq& s, int depth, int* match) const {
    if (match) *match = -1;
    if (depth <= 0 || !s.req) return 0;
    const Request& r = *s.req;
    TokenSeq seq;
    seq.a = r.prompt.data();
    seq.na = (int64_t)r.prompt.size();
    seq.b = r.output.data();
    seq.nb = (int64_t)r.output.size();
    if (seq.size() < 2) return 0;
    if (depth > RAD_SCHED_MAX_SPEC) depth = RAD_SCHED_MAX_SPEC;
    /* The harness: ids n.. of the plain run's continuation (debug_oracle_ids). */
    if (!debug_oracle_.empty()) return debug_oracle_ids(seq.nb, depth, s.draft);
    if (s.ngram_ix.owner() != r.id) s.ngram_ix.reset(r.id);
    return s.ngram_ix.propose(seq, cfg_.spec_ngram_min, cfg_.spec_ngram_max, depth, s.draft, match,
                              LookupGate::kLongMatch);
}

int Scheduler::lookup_into(SchedReq& s, int depth, int32_t* out, int* match, int match_cap) const {
    *match = 0;
    if (depth <= 0 || !s.req) return 0;
    const Request& r = *s.req;
    TokenSeq seq;
    seq.a = r.prompt.data();
    seq.na = (int64_t)r.prompt.size();
    seq.b = r.output.data();
    seq.nb = (int64_t)r.output.size();
    if (seq.size() < 2) return 0;
    if (depth > RAD_SCHED_MAX_SPEC) depth = RAD_SCHED_MAX_SPEC;
    if (s.ngram_ix.owner() != r.id) s.ngram_ix.reset(r.id);
    int m = -1;
    const int n = s.ngram_ix.propose(seq, cfg_.spec_ngram_min, cfg_.spec_ngram_max, depth, out, &m,
                                     match_cap);
    *match = n > 0 && m > 0 ? m : 0;
    return n;
}

int Scheduler::debug_oracle_ids(int64_t n, int depth, int32_t* out) const {
    int d = 0;
    for (; d < depth && n + d < (int64_t)debug_oracle_.size(); ++d) {
        uint64_t h = (uint64_t)(n * RAD_SCHED_MAX_SPEC + d + 1) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 31;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 29;
        const bool miss = (double)(h >> 11) * 0x1.0p-53 < kDebugMiss;
        const int32_t t = debug_oracle_[(size_t)(n + d)];
        out[d] = miss ? (int32_t)((t + 1) % (int32_t)prog_->meta.n_vocab) : t;
    }
    return d;
}

/* ------------------------------------------------------------------ chunking */
int64_t Scheduler::chunk_end(const Request& r, int64_t n_target) const {
    /* lever PSK-CR: a replay's chunks end at its end at the latest (the cold run's grid chunks below it) */
    if (r.cr_end > r.n_computed && n_target > r.cr_end) n_target = r.cr_end;
    if (rswa_windows_.empty() || !kv_->has_runtime_window(r.id)) return n_target;
    const int64_t prompt = (int64_t)r.prompt.size();
    return std::min(n_target, r.n_computed < prompt ? prompt : r.n_computed + 1);
}

/* Lever BI, class (ii) (the fn4 switch sched_bi_chunk, read at every step planned; RADIANCE_SCHED_BI_CHUNK its start
 * value; unset / 0 = today): a long prompt's chunk
 * boundaries must not depend on what else the engine runs, or its rows' arithmetic does (a 32- or 112-row piece takes
 * other kernel forms than a 2048-row one; deepseek41 ds41_bi keeps a step's sequences apart, not a sequence's pieces).
 *   1 (option A, alone's boundaries): every prefill chunk is the one an idle engine plans from the same position -- the
 *     span where the request would span alone (2048 first, then 2 x the interval), the interval grid, the tail and the
 *     prompt's end -- and the step budget stays --max-num-batched-tokens beside decode rows (not the span's shared
 *     budget); a chunk that does not fit what is left of the step waits for a step that holds it whole.
 *   2 (option B, the interval grid): no span (alone too), every prefill chunk runs to the next checkpoint-interval
 *     boundary or the prompt's end, whole, or waits.
 *   3 / 4 (option D, alone's boundaries on a grid): a lone prefill takes alone's piece; beside other work (the shared
 *     budget, as today) a chunk ends at alone's piece end or on a grid G inside it -- 3: the checkpoint interval, 4:
 *     RADIANCE_SCHED_BI_GRID (default 1024) -- leaving at least kBiMinPiece rows on both sides: the row count from which
 *     no kernel form of the line depends on a piece's rows (the fused norms' widest thread band ends at 120, the decode /
 *     WMMA bands at 48, the EXL3 band at 16). So every row runs in a piece of the same form band as alone (alone's small
 *     final piece whole, from the same boundary), and the loaded boundaries land on G. When no such cut fits what is
 *     left of the step, the step's only prefill takes its smallest admissible piece over the shared budget (up to
 *     --max-num-batched-tokens), so it never waits on the decode rows beside it.
 * Either way no budget cut, busy-chunk share or long-prefill fair share shortens a chunk. Request::checkpoint_at (a
 * prefix another request starts from) still splits where it falls, as alone. */
static int bi_chunk_env() {
    const char* v = std::getenv("RADIANCE_SCHED_BI_CHUNK");
    const int m = (v && v[0] >= '1' && v[0] <= '4' && !v[1]) ? v[0] - '0' : 0;
    if (v && *v && !(m || (v[0] == '0' && !v[1])))
        std::fprintf(stderr, "radiance: scheduler: RADIANCE_SCHED_BI_CHUNK=%s is not 0 / 1 / 2 / 3 / 4: today's chunking\n", v);
    if (m)
        std::fprintf(stderr, "radiance: scheduler: lever BI chunking %d (RADIANCE_SCHED_BI_CHUNK): %s; a chunk that does "
                             "not fit the step waits\n", m,
                     m == 1 ? "every prefill chunk on alone's boundaries (span, interval grid, tail, end)"
                     : m == 2 ? "every prefill chunk on the checkpoint-interval grid or the prompt's end, no span"
                     : m == 3 ? "beside other work a chunk ends on the checkpoint-interval grid inside alone's piece (each "
                                "part >= 128 rows) or at the piece's end"
                              : "beside other work a chunk ends on the RADIANCE_SCHED_BI_GRID grid (default 1024) inside alone's "
                                "piece (each part >= 128 rows) or at the piece's end");
    return m;
}

static constexpr int64_t kBiMinPiece = 128;

/* RADIANCE_SCHED_BI_GRID: lever BI chunking 4's grid G (default 1024); a divisor of the interval, a multiple of 32. */
static int64_t bi_grid_env() {
    const char* v = std::getenv("RADIANCE_SCHED_BI_GRID");
    const long g = v && *v ? std::strtol(v, nullptr, 10) : 1024;
    return g >= 128 && g % 32 == 0 ? g : 1024;
}

/* Lever DST, sched_mixed_tok under sched_bi_chunk 3 / 4: the largest divisor of the checkpoint interval reached by halving,
 * a multiple of the quantum and at least kBiMinPiece rows, that leaves kDstDecodeRoom rows of the shared budget in force to
 * decode rows (2112 / 1088 / 576 -> 2048 / 1024 / 512 at an interval of 2048); 0 while the budget is the geometry's own
 * (option D's grid unchanged) or without an interval. The grid is a function of the switch alone, never of the step's
 * load, so the cut points of a prompt do not move with what else runs; only which of them a step reaches does. */
static constexpr int64_t kDstDecodeRoom = 64;

int64_t Scheduler::dst_grid() const {
    const int64_t I = geo_.checkpoint_interval, Q = std::max<int64_t>(geo_.quantum, 1);
    if (I <= 0 || mixed_now_ >= geo_.shared_tok) return 0;
    int64_t d = I;
    while (d > mixed_now_ - kDstDecodeRoom && d % 2 == 0 && (d / 2) % Q == 0 && d / 2 >= kBiMinPiece) d /= 2;
    return d;
}

/* Lever DST, sched_bypass_total: the next piece of a request the bypass took. The alone piece holding n_computed -- the
 * rest of one cut before (bi_beg / bi_end), or the piece an idle engine plans from n (alone's span rule as bi_chunk_plan
 * applies it) -- whole when it is at most sched_short_bypass's N and fits the room; under sched_bi_chunk 3 / 4 otherwise
 * cut on the checkpoint-interval grid inside it, >= kBiMinPiece rows a side (option D's rule), the largest end that fits;
 * else 0 (the request waits for a step with room), or -1 under 0 / 1 / 2 for an alone piece over N (never runnable). */
int64_t Scheduler::bypass_piece(SchedReq& s, const Request& r, int64_t target, int64_t room, int64_t* ckpt) {
    const int64_t n = r.n_computed;
    if (ckpt) *ckpt = -1;
    int64_t pb = n, pe = 0, ck = -1;
    if (s.bi_beg < n && n < s.bi_end) {
        pb = s.bi_beg;
        pe = s.bi_end;
        ck = s.bi_ckpt;
    } else {
        const bool keep = span_now_;
        span_now_ = alone_spans(r, target);
        /* lever TI: only a piece the bypass takes whole (below) */
        ti_limit_ = std::min<int64_t>(bypass_now_ > 0 ? bypass_now_ : cfg_.max_tok, room);
        const int64_t full = plan_chunk(n, chunk_end(r, target), cfg_.max_tok, &ck, r.checkpoint_at, &r);
        ti_limit_ = INT64_MAX;
        span_now_ = keep;
        if (full <= 0) return 0;
        pe = n + full;
        s.bi_beg = s.bi_end = 0;
        s.bi_ckpt = -1;
    }
    const int64_t N = bypass_now_ > 0 ? bypass_now_ : cfg_.max_tok;
    if (pe - n <= N) {                           /* alone's piece whole: now, or on a step with room */
        if (pe - n > room) return 0;
        s.bi_beg = s.bi_end = 0;
        s.bi_ckpt = -1;
        if (ckpt) *ckpt = ck;
        return pe - n;
    }
    /* over N: only option D cuts it (the interval grid inside it, >= kBiMinPiece rows a side); -1 where no such cut is
     * within N either (the bypass can never run it: an ordinary prefill from here) */
    const int64_t I = geo_.checkpoint_interval;
    if ((bi_chunk_ != 3 && bi_chunk_ != 4) || I <= 0) return -1;
    auto cut = [&](int64_t lim) -> int64_t {
        for (int64_t e = (n + lim) / I * I; e > n; e -= I)
            if (e < pe && e - n >= kBiMinPiece && pe - e >= kBiMinPiece) return e;
        return 0;
    };
    if (!cut(N)) return -1;
    const int64_t e = room > 0 ? cut(std::min(N, room)) : 0;
    if (!e) return 0;
    s.bi_beg = pb;
    s.bi_end = pe;
    s.bi_ckpt = ck;
    return e - n;
}

int64_t Scheduler::bi_chunk_plan(SchedReq& s, const Request& r, int64_t target, int64_t room, int64_t* checkpoint_pos,
                                 bool share) {
    const int64_t n = r.n_computed;
    if (checkpoint_pos) *checkpoint_pos = -1;
    /* the alone piece holding n: [pb, pe) and the checkpoint its end carries -- the rest of one cut short before, or the
     * piece an idle engine plans from n (n is then one of alone's boundaries) */
    int64_t pb = n, pe = 0, ck = -1;
    if (bi_chunk_ >= 3 && s.bi_beg < n && n < s.bi_end) {
        pb = s.bi_beg;
        pe = s.bi_end;
        ck = s.bi_ckpt;
    } else {
        const bool keep = span_now_;
        span_now_ = alone_spans(r, target);
        /* lever TI: a tail taken inside the piece only where the whole piece fits this step's room (whole() below), so a
         * piece cut further keeps its snapshot at an end (bi_ckpt is a piece end); option 4's give is never taken from it */
        ti_limit_ = (bi_chunk_ == 4 && share) ? 0 : room;
        const int64_t full = plan_chunk(n, chunk_end(r, target), cfg_.max_tok, &ck, r.checkpoint_at, &r);
        ti_limit_ = INT64_MAX;
        span_now_ = keep;
        if (full <= 0) return 0;
        pe = n + full;
        s.bi_beg = s.bi_end = 0;
        s.bi_ckpt = -1;
    }
    auto whole = [&]() -> int64_t {
        s.bi_beg = s.bi_end = 0;
        s.bi_ckpt = -1;
        if (checkpoint_pos) *checkpoint_pos = ck;
        return pe - n;
    };
    if (bi_chunk_ <= 2 || span_now_) return pe - n <= room ? whole() : 0;   /* 1 / 2, or a lone prefill: the piece */
    /* 3 / 4 beside other work (option D): an end on the grid G (3: the interval, 4: RADIANCE_SCHED_BI_GRID) inside the
     * piece leaving at least kBiMinPiece rows on both sides, or the piece's end; the largest that fits the room. A piece
     * that cannot be cut and does not fit the shared budget runs whole over it when it is the step's first prefill
     * (else it would wait as long as anything decodes beside it). */
    static const int64_t G4 = bi_grid_env();
    const int64_t I = geo_.checkpoint_interval;
    int64_t G = bi_chunk_ == 3 ? I : G4;
    /* lever DST: a smaller shared budget (sched_mixed_tok) cuts on the grid it holds, so a mixed chunk is that grid step */
    if (const int64_t gm = dst_grid(); gm > 0 && gm < G) G = gm;
    /* 4 with another prefill behind it or a request waiting (today's busy-chunk share): one grid step left for it */
    const int64_t give = bi_chunk_ == 4 && share ? G : 0;
    for (int64_t pass = give > 0 ? 0 : 1; pass < 2; ++pass) {
        const int64_t rm = pass == 0 ? room - give : room;
        if (pe - n <= rm) return whole();
        if (G <= 0 || rm <= 0) continue;
        for (int64_t e = (n + rm) / G * G; e > n; e -= G) {
            if (e >= pe) continue;
            if (e - n >= kBiMinPiece && pe - e >= kBiMinPiece) {
                s.bi_beg = pb;
                s.bi_end = pe;
                s.bi_ckpt = ck;
                return e - n;
            }
        }
    }
    /* Nothing fits what is left of the step (the decode rows planned ahead took the shared budget's slack, or the piece
     * cannot be cut): the step's only prefill takes its smallest admissible piece -- the first grid end inside alone's
     * piece with >= kBiMinPiece rows on both sides, else the piece whole -- over the shared budget, up to
     * --max-num-batched-tokens less what is planned; the rows behind it that no longer fit wait a step. Without this a
     * long prefill waits as long as more decode rows than the slack (2112 - 2048 = 64 at the DS line's budget) run beside
     * it. The piece is one D would cut at any budget, so exactness is D's. */
    /* tp8 loop P86 (lever LBA): a chunk LBG's early walk took out of the plan was its first prefill; tp8 loop P107b (HRB): unless its
     * rows went back to the budget (lba_kept_ = the rows that still count) */
    bool pf = lba_kept_ > 0;
    for (const StepEntry& e : plan_.e) pf = pf || e.is_prefill;
    if (pf) return 0;
    int64_t emin = pe;
    if (G > 0)
        for (int64_t e = (n / G + 1) * G; e < pe; e += G)
            if (e - n >= kBiMinPiece && pe - e >= kBiMinPiece) { emin = e; break; }
    if (emin - n > cfg_.max_tok - room_taken()) return 0;   /* tp8 loop F71: the inbox rows set aside count when set */
    if (emin == pe) return whole();
    s.bi_beg = pb;
    s.bi_end = pe;
    s.bi_ckpt = ck;
    return emin - n;
}

int64_t Scheduler::lane_decode_room() const { return kDstDecodeRoom; }

/* tp8 loop P107c (lever HRW; scheduler.h) */
bool Scheduler::hrw_candidate(int32_t slot) const {
    if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) return false;
    const SchedReq& s = *reqs_[(size_t)slot];
    if (!s.req || !s.running) return false;
    const Request& r = *s.req;
    if (!(r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < s.seq_len())) return false;
    if (s.lent_hold || s.lent_pending > 0 || s.lent_tok || s.bypass_run) return false;   /* its lent pieces / the bypass own its rows */
    if (srf_sits_out(slot) || srb_sits_out(slot) || (noa_disp_ && !s.noa_starved)) return false;
    for (const StepEntry& pe : plan_.e)
        if (pe.slot == slot) return false;
    return true;
}

bool Scheduler::hrw_starved() const {
    for (int32_t slot : running_)
        if (hrw_candidate(slot)) return true;
    return false;
}

int64_t Scheduler::lane_d_piece(const SchedReq& s, int64_t p, int64_t* ckpt) const {
    if (ckpt) *ckpt = -1;
    const int64_t pe = s.bi_end;
    if (p >= pe || bi_chunk_ != 3) return 0;
    int64_t G = geo_.checkpoint_interval;
    if (const int64_t gm = dst_grid(); gm > 0 && (G <= 0 || gm < G)) G = gm;
    const int64_t budget = mixed_now_ > 0 ? mixed_now_ : (geo_.shared_tok > 0 ? geo_.shared_tok : cfg_.max_tok);
    const int64_t room = std::max<int64_t>(budget - kDstDecodeRoom, 0);
    int64_t e = 0;
    if (pe - p <= room) {
        e = pe;
    } else if (G > 0) {
        for (int64_t x = (p + room) / G * G; x > p && !e; x -= G)
            if (x < pe && x - p >= kBiMinPiece && pe - x >= kBiMinPiece) e = x;
        for (int64_t x = (p / G + 1) * G; x < pe && !e; x += G)
            if (x - p >= kBiMinPiece && pe - x >= kBiMinPiece) e = x;
    }
    if (!e) e = pe;
    if (e == pe && ckpt) *ckpt = s.bi_ckpt;
    return e - p;
}

/* Lever NOA (fn4 sched_noa): the room a prefill D turned away may take over the shared budget -- the step's max_tok less
 * every row planned (decode and draft rows, other prefills) -- once another prefill holds the step; 0 when NOA does not act
 * on this step, no prefill is planned yet (the first prefill is D's own: the shared budget, D's over-budget rule), or under
 * sched_noa 1 the step already carries a NOA piece. */
int64_t Scheduler::noa_room() const {
    if (!noa_step_ || (noa_mode_ == 1 && noa_pieces_now_ > 0)) return 0;
    if (lba_kept_ > 0) return std::max<int64_t>(0, cfg_.max_tok - room_taken());   /* tp8 loop P86: the chunk LBA's early walk took out (P107b: still counted) */
    for (const StepEntry& e : plan_.e)
        if (e.is_prefill) return std::max<int64_t>(0, cfg_.max_tok - room_taken());   /* tp8 loop F71: + the inbox rows when set */
    return 0;
}

/* ------------------------------------------------------------------------------------------------------ lever CBH */
/* Lever CBH (fn4 sched_cb_hold_ms / sched_cb_hold_k): a co-batch hold. Holding a newcomer changes only WHEN a step admits it:
 * the admission walk itself (queue order, admit_one, NOA's pieces) runs unchanged on the step the hold ends at. */
int64_t Scheduler::cbh_now() const { return cbh_clock_ ? cbh_clock_() : mono_us(); }

/* What the waiting queue asks of the step being planned at `now`. kCbhHold only when the switch is on, a request could
 * start now (a free card, --max-num-seqs not reached), every waiting request is a fresh newcomer no admission walk has asked
 * (not preempted, no media, not an embedding), at least two sequences decode, fewer than K wait and the first arrived less
 * than the hold ago. Otherwise kCbhNone (nothing to hold: nobody waits, or nothing could start) or the reason a hold ends:
 * kCbhByOther (switched off, or a waiting request that may not be held), kCbhByIdle (< 2 decoding), kCbhByK, kCbhByTimeout. */
int Scheduler::cbh_decide(int64_t now) const {
    if (cbh_ms_ <= 0) return kCbhByOther;
    if (free_cards_.empty() || (int64_t)running_.size() >= cfg_.max_seqs) return kCbhNone;
    int64_t fresh = 0, oldest = 0;
    for (int32_t slot : waiting_) {
        const SchedReq& w = *reqs_[(size_t)slot];
        if (!w.req) continue;
        if (w.cbh_free || w.req->state != ReqState::Waiting || w.req->embed || w.req->media) return kCbhByOther;
        if (fresh == 0 || w.cbh_arr_us < oldest) oldest = w.cbh_arr_us;
        ++fresh;
    }
    if (fresh == 0) return kCbhNone;
    int64_t dec = 0;
    for (int32_t slot : running_) {
        const SchedReq& x = *reqs_[(size_t)slot];
        if (!x.req || !x.running) continue;
        if (x.req->n_computed >= (int64_t)x.req->prompt.size() && x.req->n_computed + 1 >= x.seq_len()) ++dec;
    }
    if (dec < 2) return kCbhByIdle;
    if (fresh >= cbh_k_) return kCbhByK;
    if (now - oldest >= (int64_t)cbh_ms_ * 1000) return kCbhByTimeout;
    return kCbhHold;
}

/* A step planned while the hold stands (the step after a commit, or one issued ahead): the hold starts at the first. */
void Scheduler::cbh_hold(int64_t now) {
    if (!cbh_on_) {
        cbh_on_ = true;
        cbh_t0_us_ = now;
        ++cbh_n_[0];
    }
    ++cbh_n_[6];
}

/* A step that admits as without the switch: a standing hold ends for `reason` (kCbhNone: by_other), and every request the walk
 * now asks is marked asked, so it is never held again (not for kCbhNone: nothing could start, nobody was asked). */
void Scheduler::cbh_release(int reason, int64_t now) {
    if (cbh_on_) {
        ++cbh_n_[reason > 0 ? reason : (int)kCbhByOther];
        cbh_us_ += std::max<int64_t>(0, now - cbh_t0_us_);
        cbh_on_ = false;
    }
    if (reason == kCbhNone) return;
    for (int32_t slot : waiting_)
        if (reqs_[(size_t)slot] && reqs_[(size_t)slot]->req) reqs_[(size_t)slot]->cbh_free = true;
}

/* ---------------------------------------------------------------------------------------------------- lever CAP48 */
/* Lever CAP48 (fn4 sched_row_cap): a step's decode rows held to cap_now_. Every decoding sequence keeps its own row; its
 * drafts are cut to the largest common depth L the room (the cap less the sequences) holds, the rows left over going one
 * each to the sequences deeper than L in plan order -- the plan's priority order (the decode entries keep running_'s order
 * through the decode-first sort; the step issued ahead keeps the step's). So the deepest proposals lose first, and among
 * equal depths the later sequence; a function of the plan alone, so the same plan is trimmed the same way.
 * It runs after the whole step is planned, admission included: every prefill piece and every decision the budget makes
 * (busy_cap's shares, NOA's room, the held chunk's regrowth) is the one the step makes without the cap, and the trimmed
 * rows' budget goes unused. Their KV, reserved for 1 + the untrimmed window, is the sequence's next rows, or rolls back at
 * the commit as a rejected draft's does. A trimmed proposal is a prefix of the drafter's -- of a tree, a tree (set_draft) --
 * as the window caps already cut it. A step whose decoding sequences alone exceed the cap is left as planned. */
static constexpr int64_t kCapBand = 48;   /* the decode band (gemm_nt_ggml's GEMV, attention's decode form): steps_gt48 */

void Scheduler::cap_seq_note(int64_t max_seqs) {
    if (cap_now_ <= 0 || max_seqs <= cap_now_ || cap_seq_noted_) return;
    cap_seq_noted_ = true;
    RAD_WARN("lever CAP48: the decode row cap %d covers up to %d decoding sequences; at --max-num-seqs %lld a step with more "
             "than %d of them exceeds it even at depth 0 and is left as planned (counted as steps_over)",
             cap_now_, cap_now_, (long long)max_seqs, cap_now_);
}

int64_t Scheduler::cap_rows(StepPlan& p, bool ahead) {
    int64_t seqs = 0, drafts = 0;
    int32_t top = 0;
    for (const StepEntry& e : p.e) {
        if (e.is_prefill) continue;
        ++seqs;
        drafts += e.n_spec;
        top = std::max(top, e.n_spec);
    }
    if (seqs == 0) return 0;
    ++cap_n_[6];
    int64_t rows = seqs + drafts, cut = 0;
    const int64_t cap = cap_now_;
    if (cap > 0 && rows > cap) {
        if (seqs > cap) {   /* even depth 0 exceeds it: left as planned */
            ++cap_n_[3];
            if (!cap_over_noted_) {
                cap_over_noted_ = true;
                RAD_WARN("lever CAP48: step %d carries %lld decoding sequences, more than the decode row cap %lld even at "
                         "depth 0: left as planned (%lld decode rows); every such step is counted (steps_over), this note "
                         "is once", step_, (long long)seqs, (long long)cap, (long long)rows);
            }
        } else {
            const int64_t room = cap - seqs;   /* the drafts the step keeps */
            auto kept = [&](int32_t l) {
                int64_t k = 0;
                for (const StepEntry& e : p.e)
                    if (!e.is_prefill) k += std::min(e.n_spec, l);
                return k;
            };
            int32_t L = top;
            while (L > 0 && kept(L) > room) --L;
            int64_t left = room - kept(L);   /* fewer than the entries deeper than L, as kept(L + 1) > room */
            for (StepEntry& e : p.e) {
                if (e.is_prefill) continue;
                int32_t k = std::min(e.n_spec, L);
                if (e.n_spec > L && left > 0) { ++k; --left; }
                if (k == e.n_spec) continue;
                cut += e.n_spec - k;
                e.n_spec = k;
                e.n_draft = k;
                e.n_tokens = 1 + k;
                if (k == 0) e.ngram = false;
                if (e.slot < 0 || (size_t)e.slot >= reqs_.size() || !reqs_[(size_t)e.slot]) continue;
                SchedReq& s = *reqs_[(size_t)e.slot];
                if (ahead) {
                    s.draft_next = k;        /* what set_draft cuts the proposal published for it to */
                    s.cap_cut_next = true;
                } else {
                    /* as the running loop keeps them: the request's window equal to the entry's (Sampler::build_step) */
                    s.n_draft = k;
                    s.sched_tokens = 1 + k;
                    if (s.req) {
                        s.req->n_draft = k;
                        s.req->draft = k ? s.draft : nullptr;
                        s.req->draft_parent = k ? e.draft_parent : nullptr;
                    }
                }
            }
            p.n_tok -= cut;
            rows -= cut;
            p.n_spec = 0;
            for (const StepEntry& e : p.e)
                if (!e.is_prefill) p.n_spec = std::max(p.n_spec, e.n_spec);
            ++cap_n_[0];
            cap_n_[1] += cut;
            if (ahead) ++cap_n_[2];
        }
    }
    if (rows > kCapBand) ++cap_n_[4];
    if (rows > cap_n_[5]) cap_n_[5] = rows;
    return cut;
}

/* ---------------------------------------------------------------------------------------------------- lever SBT */
/* VRAM audit 26.11. track B (RADIANCE_STEP_BT_TOKENS; scheduler.h, BatchBuilder::bt_fits). Exact by composition: rows are
 * batch-invariant (every kernel reads a row's own table at the step's pitch), so which rows share a step moves no row's
 * bytes (rule A); a held decode row is a row the budget left (KV kept, verified next step from the same position, its RNG
 * by position), a held lent piece is a failed build's (back in the inbox in order). */
StepEntry Scheduler::bt_probe(const Request& r, int64_t ctx, int64_t n) const {
    StepEntry e;
    e.req = &r;
    e.seq = r.id;
    e.ctx_len = (int32_t)ctx;
    e.n_tokens = (int32_t)n;
    e.is_prefill = true;
    return e;
}

/* lever PSG (dev1129 KVS round 2): see scheduler.h. Exact by composition, as lever SBT: which prompt rows share a step moves no
 * row's bytes (rows are batch-invariant); a held own prompt row is planned unchanged at the next step, a returned lent piece is a
 * failed build's (lane_return_piece). */
bool Scheduler::bt_gate() const { return builder_.bt_capped() || kvram_psg_tokens() > 0; }

bool Scheduler::psg_fits(const StepPlan& p, const StepEntry* x) const {
    const int64_t cap = kvram_psg_tokens();
    if (cap <= 0) return true;
    const int64_t B = std::max<int64_t>(kvram_psg_block(), 1);
    /* the prompt sequences (one entry each at most a plan; a sequence twice counts its larger history once) */
    uint64_t seqs[64];
    int64_t  toks[64];
    int n = 0;
    auto add = [&](const StepEntry& e) {
        const int64_t t = (int64_t)e.ctx_len + (int64_t)e.n_tokens;
        for (int i = 0; i < n; ++i)
            if (seqs[i] == e.seq) { toks[i] = std::max(toks[i], t); return true; }
        if (n == 64) return false;
        seqs[n] = e.seq;
        toks[n++] = t;
        return true;
    };
    bool room = true;
    for (const StepEntry& e : p.e)
        if (e.is_prefill) room = add(e) && room;
    if (x && x->is_prefill) room = add(*x) && room;
    if (n <= 1) return true;
    if (!room) return false;   /* more than 64 prompt sequences: past any cache this guard serves */
    int64_t need = 0;
    for (int i = 0; i < n; ++i) need += (toks[i] + B - 1) / B * B + B;
    return need <= cap;
}

void Scheduler::psg_trim() {
    if (kvram_psg_tokens() <= 0 || plan_.e.empty() || psg_fits(plan_, nullptr)) {
        if (!psg_wait_.empty())
            for (const StepEntry& e : plan_.e) psg_wait_.erase(e.seq);
        return;
    }
    /* own prompt rows stay (each asked as planned); lent prompt pieces kept longest returned first, then plan order, while the
     * guard holds -- the first one always when no own prompt row is in the plan (one prompt sequence always runs) */
    const size_t n = plan_.e.size();
    std::vector<char> keep(n, 1);
    std::vector<size_t> lent;
    bt_tmp_.reset();
    bt_tmp_.n_spec = plan_.n_spec;
    for (size_t i = 0; i < n; ++i) {
        const StepEntry& e = plan_.e[i];
        if (!e.is_prefill) continue;
        if (e.home < 0) { bt_tmp_.e.push_back(e); continue; }
        keep[i] = 0;
        lent.push_back(i);
    }
    auto waited = [&](const StepEntry& e) {
        const auto it = psg_wait_.find(e.seq);
        return it == psg_wait_.end() ? 0 : it->second;
    };
    std::stable_sort(lent.begin(), lent.end(), [&](size_t a, size_t b) { return waited(plan_.e[a]) > waited(plan_.e[b]); });
    for (size_t i : lent) {
        bt_tmp_.e.push_back(plan_.e[i]);
        if (bt_tmp_.e.size() == 1 || psg_fits(bt_tmp_, nullptr)) keep[i] = 1;
        else bt_tmp_.e.pop_back();
    }
    std::vector<StepEntry> kept;
    kept.reserve(n);
    int64_t held = 0;
    for (size_t i = 0; i < n; ++i) {
        StepEntry& e = plan_.e[i];
        if (keep[i]) { kept.push_back(e); continue; }
        ++held;
        psg_wait_[e.seq] += 1;
        lane_return_piece(e);
    }
    for (const StepEntry& e : kept) psg_wait_.erase(e.seq);
    if (psg_wait_.size() > (size_t)(4 * cfg_.max_seqs + 64)) psg_wait_.clear();   /* pieces that left without coming back */
    if (held == 0) return;
    plan_.e.swap(kept);
    plan_.n_tok = 0;
    plan_.n_spec = 0;
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        const StepEntry& e = plan_.e[i];
        plan_.n_tok += e.n_tokens;
        if (!e.is_prefill) plan_.n_spec = std::max(plan_.n_spec, e.n_spec);
        if (e.home < 0 && e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot]) reqs_[(size_t)e.slot]->entry = (int32_t)i;
    }
    ++psg_n_[3];
    psg_n_[2] += held;
}

bool Scheduler::bt_prefill_fits(const StepEntry* x) const {
    if (!bt_gate()) return true;
    if (kvram_psg_tokens() > 0 && !psg_fits(plan_, x)) { ++psg_n_[0]; return false; }
    if (!builder_.bt_capped()) return true;
    bt_tmp_.reset();
    for (const StepEntry& e : plan_.e)
        if (e.home < 0 && e.is_prefill) bt_tmp_.e.push_back(e);
    if (x) bt_tmp_.e.push_back(*x);
    return builder_.bt_fits(bt_tmp_, *kv_, true);
}

void Scheduler::bt_trim() {
    if (!builder_.bt_capped() || plan_.e.empty()) { bt_held_ = 0; return; }
    if (builder_.bt_fits(plan_, *kv_, true)) {
        if (!bt_wait_.empty())
            for (const StepEntry& e : plan_.e) bt_wait_.erase(e.seq);
        bt_held_ = 0;
        return;
    }
    /* Fixed: own prompt rows (bt_prefill_fits held them inside the rule as they were planned) and any row carrying a
     * snapshot to restore or write. The rest in order of the steps the rule held each one (longest first), then plan order. */
    const size_t n = plan_.e.size();
    std::vector<size_t> order;
    order.reserve(n);
    auto fixed = [](const StepEntry& e) { return (e.home < 0 && e.is_prefill) || e.ckpt_restore >= 0 || e.ckpt_slot >= 0; };
    auto waited = [&](const StepEntry& e) {
        const auto it = bt_wait_.find(e.seq);
        return it == bt_wait_.end() ? 0 : it->second.first;
    };
    for (size_t i = 0; i < n; ++i)
        if (!fixed(plan_.e[i])) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return waited(plan_.e[a]) > waited(plan_.e[b]); });
    std::vector<char> keep(n, 0);
    bt_tmp_.reset();
    bt_tmp_.n_spec = plan_.n_spec;
    for (size_t i = 0; i < n; ++i)
        if (fixed(plan_.e[i])) { bt_tmp_.e.push_back(plan_.e[i]); keep[i] = 1; }
    /* PRB track 29.11. (lever SBF, the SBT livelock fix): when the fixed rows ALONE are past the rule -- a BG lane's two lent
     * pieces that carry a snapshot (an interval-grid piece's write, RBG's restore) beside a ~690k row (s4 / s5b / s8 / cl2:
     * 2 x 354304 > 593920 entries) -- build() refuses that same plan at every step for the rest of the run. Then only the own
     * fixed rows stay fixed; the fixed LENT pieces are kept longest held first, then plan order, while the rule holds (the
     * first one always: one row of --max-model-len always fits) and the rest go back to their inbox as a failed build's
     * pieces do (lane_return_piece: the same entry, its snapshot fields and pins included, its home's lent_pending). Never
     * reached while the fixed rows fit, so every plan the rule did not refuse is planned as before. */
    if (!bt_tmp_.e.empty() && !builder_.bt_fits(bt_tmp_, *kv_, true)) {
        std::vector<size_t> lent;
        bt_tmp_.reset();
        bt_tmp_.n_spec = plan_.n_spec;
        for (size_t i = 0; i < n; ++i) {
            if (!fixed(plan_.e[i])) continue;
            if (plan_.e[i].home < 0) { bt_tmp_.e.push_back(plan_.e[i]); continue; }
            keep[i] = 0;
            lent.push_back(i);
        }
        std::stable_sort(lent.begin(), lent.end(), [&](size_t a, size_t b) { return waited(plan_.e[a]) > waited(plan_.e[b]); });
        for (size_t i : lent) {
            bt_tmp_.e.push_back(plan_.e[i]);
            if (bt_tmp_.e.size() == 1 || builder_.bt_fits(bt_tmp_, *kv_, true)) keep[i] = 1;
            else { bt_tmp_.e.pop_back(); ++bt_fl_; }
        }
        if (!bt_fl_noted_ && bt_fl_ > 0) {
            bt_fl_noted_ = true;
            RAD_INFO("lever SBF (RADIANCE_STEP_BT_TOKENS=%lld, PRB track 29.11.): lane %d's step %d -- its fixed rows alone were past "
                     "the block tables' rule (%zu lent piece(s) with a snapshot beside a long row): the lent pieces past it went back "
                     "to the inbox as a failed build's, longest held first next time (lever SBT refused this plan at every step "
                     "before) -- the first such step of the run", (long long)builder_.bt_tokens(), lane_, step_, lent.size());
        }
    }
    for (size_t i : order) {
        bt_tmp_.e.push_back(plan_.e[i]);
        if (builder_.bt_fits(bt_tmp_, *kv_, true)) keep[i] = 1;
        else bt_tmp_.e.pop_back();
    }
    /* Apply: the kept rows in their order (decode first stays), the held ones wait. */
    std::vector<StepEntry> kept;
    kept.reserve(n);
    int64_t held = 0;
    for (size_t i = 0; i < n; ++i) {
        StepEntry& e = plan_.e[i];
        if (keep[i]) { kept.push_back(e); continue; }
        ++held;
        auto& w = bt_wait_[e.seq];
        w.first += 1;
        w.second = plan_tag_;
        if (e.home >= 0) { lane_return_piece(e); continue; }
        if (e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot]) reqs_[(size_t)e.slot]->entry = -1;
    }
    for (const StepEntry& e : kept) bt_wait_.erase(e.seq);
    if (bt_wait_.size() > (size_t)(4 * cfg_.max_seqs + 64))   /* rows that left without running again */
        for (auto it = bt_wait_.begin(); it != bt_wait_.end();)
            it = plan_tag_ - it->second.second > 64 ? bt_wait_.erase(it) : std::next(it);
    plan_.e.swap(kept);
    plan_.n_tok = 0;
    plan_.n_spec = 0;
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        const StepEntry& e = plan_.e[i];
        plan_.n_tok += e.n_tokens;
        if (!e.is_prefill) plan_.n_spec = std::max(plan_.n_spec, e.n_spec);
        if (e.home < 0 && e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot]) reqs_[(size_t)e.slot]->entry = (int32_t)i;
    }
    bt_held_ = held;
    ++bt_n_[0];
    bt_n_[1] += held;
    const int64_t k = (int64_t)plan_.e.size();
    bt_n_[6] = std::max(bt_n_[6], k);
    bt_n_[7] = bt_n_[7] == 0 ? k : std::min(bt_n_[7], k);
    if (!bt_noted_) {
        bt_noted_ = true;
        int64_t top = 0;
        for (const StepEntry& e : plan_.e) top = std::max<int64_t>(top, e.ctx_len);
        RAD_INFO("lever SBT (RADIANCE_STEP_BT_TOKENS=%lld): lane %d's step %d kept %lld of its %lld rows beside a row at %lld tokens "
                 "(the block tables' rule, VRAM audit 26.11.); the %lld held wait a step, the longest held first next time -- the "
                 "first such step of the run", (long long)builder_.bt_tokens(), lane_, step_, (long long)k,
                 (long long)(k + held), (long long)top, (long long)held);
    } else if (bt_n_[0] % 4096 == 0) {   /* the counts now and then (a card run reads the cost from them) */
        RAD_INFO("lever SBT: lane %d -- %lld steps trimmed, %lld rows held, %lld prompt rows / %lld admissions refused, %lld steps not "
                 "issued ahead, %lld refill rows deferred, kept %lld .. %lld rows a trimmed step", lane_, (long long)bt_n_[0],
                 (long long)bt_n_[1], (long long)bt_n_[2], (long long)bt_n_[3], (long long)bt_n_[4], (long long)bt_n_[5],
                 (long long)bt_n_[7], (long long)bt_n_[6]);
    }
}

/* A prefill chunk splits at the linear-state checkpoint interval so a checkpoint is always
 * written (spec §7.3; see scheduler.h).
 *
 * The checkpoint clamp comes before the quantum clamp. The interval is a multiple of the quantum,
 * so a chunk clamped to it is already aligned; in the other order a chunk past the checkpoint
 * would be rounded down and miss the boundary. */
static void psk_grid(const ChunkGeometry& g, int64_t* o, int64_t* s);   /* lever PSK design 2's grid (below) */

int64_t Scheduler::plan_chunk(int64_t n_computed, int64_t n_target, int64_t budget,
                              int64_t* checkpoint_pos, int64_t keep_at, const Request* r) const {
    if (checkpoint_pos) *checkpoint_pos = -1;
    int64_t remaining = n_target - n_computed;
    if (remaining <= 0 || budget <= 0) return 0;

    int64_t want = remaining < budget ? remaining : budget;

    if (geo_.checkpoints() && geo_.exact) {
        /* --prefix-resume exact: checkpoints only where an idle cold prefill of this prompt starts
         * a chunk (ChunkGeometry::grid), so a hit that resumes at one recomputes the cold run's
         * own chunks. Splits at the interval and a span's end as nearest does (below). The tail
         * snapshot is at the start of the prompt's last chunk (tail_checkpoint), a boundary an
         * idle chunk already ends on, so it costs a copy and no step. A step that shares the
         * budget (another request, decode rows) may straddle it, and is split there. */
        const int64_t I = geo_.checkpoint_interval;
        const bool periodic = !geo_.window_ckpt || geo_.window_periodic;
        const int64_t next = periodic ? ((n_computed / I) + 1) * I : INT64_MAX;
        /* Lever G (Request::tail_grid; never on a cone replay, whose chunks are the cold run's own up to its end): a
         * request resumed at a fine tail snapshot starts off the resume grid, inside one of the cold run's pieces. */
        const bool replay = r && r->cr_end > r->n_computed;
        const int64_t fine = r && !replay ? r->tail_grid : 0;
        /* Keyed on the lever having latched once in this process (fine snapshots may exist), not on this request's
         * latch: a request that declined its own fine tail may still have resumed at another prompt's. Never before
         * the lever is used, so the switch at 0 from start plans exactly as before. */
        const bool off_grid = tg_seen_ && !replay && periodic && n_computed > 0 && !geo_.on_grid(n_computed);
        int64_t far = next;
        if (off_grid) {
            /* It runs to the end of the cold piece that holds it -- where the request would span alone the cold
             * run's span piece [grid point, + grid), else the interval's end -- so its rows stay inside the cold
             * run's own pieces (cut where option D cuts beside other work) and the next chunk starts on the cold
             * grid again. In particular an interval boundary off the grid starts no span of its own, which would
             * straddle the cold run's next chunk start. */
            if (geo_.span > 1 && span_now_ && n_computed >= I) {
                far = geo_.grid_floor(n_computed) + geo_.grid;
                if (n_computed % I == 0) ++tg_n_[5];
            }
        } else if (geo_.span > 1 && span_now_ && n_computed >= I && n_computed % I == 0) {
            far = n_computed + geo_.span * I;
        }
        if (n_computed + want > far)
            want = far - n_computed;
        else if (!off_grid && n_computed + want > next && n_computed + want < n_target)
            want = (n_computed + want) / I * I - n_computed;
        else if (off_grid && n_computed + want < far && n_computed + want > next && n_computed + want < n_target)
            want = (n_computed + want) / I * I - n_computed;   /* a budget cut inside the piece: the last boundary */
        const int64_t tail = tail_checkpoint(n_target, fine);
        /* Lever TI (fn4 sched_tail_inner): lever G's fine tail inside the prompt's last chunk, when that chunk reaches the
         * prompt's end in this plan and fits the step's room (ti_limit_), is taken inside it -- the state after its row
         * tail - 1 (StepEntry::ckpt_tok), as nearest's window tail is (below) -- and the chunk runs whole instead of in
         * two steps. Its rows are those of the two pieces (option D's premise: no kernel form depends on a piece's rows
         * from kBiMinPiece on); the snapshot is the same state (Engine::save_checkpoints: the window rows are held
         * through the chunk, a CONV window is patched from the plugin's mapped ids at that row, a LINEAR state is the
         * chunk end's, which a resume at a multiple of every compress ratio never reads -- deepseek41's tails). */
        /* (beside a spanned lone prefill at any size its plan takes; else at most the span's shared level, so the joined
         * chunk never takes the full plan -- an arena recall -- that its two pieces would not) */
        const bool ti = fine > 0 && tail_inner_sw_ > 0 && tail > n_computed && tail < n_target &&
                        n_computed + want == n_target && n_target - n_computed <= ti_limit_ && !geo_.on_grid(tail) &&
                        (span_now_ || geo_.shared_tok <= 0 || n_target - n_computed <= geo_.shared_tok);
        if (ti) {
            if (checkpoint_pos) *checkpoint_pos = tail;
        } else if (tail > n_computed && n_computed + want >= tail) {
            want = tail - n_computed;
            if (checkpoint_pos) *checkpoint_pos = tail;
        } else if (periodic && (n_computed + want) % I == 0 && geo_.on_grid(n_computed + want)) {
            if (checkpoint_pos) *checkpoint_pos = n_computed + want;
        }
        /* A request's own checkpoint (Request::checkpoint_at), wherever it falls, as nearest
         * takes it: the head the request shares with others resumes there by design. */
        const int64_t keep = keep_at / geo_.quantum * geo_.quantum;
        if (keep > n_computed && keep <= n_computed + want && keep <= n_target) {
            want = keep - n_computed;
            if (checkpoint_pos) *checkpoint_pos = keep;
        }
    } else if (geo_.checkpoints()) {
        /* --prefix-resume nearest, or no prefix cache: interval checkpoints, and a tail snapshot
         * as deep in the prompt as the rules below allow. */
        const int64_t I = geo_.checkpoint_interval;
        int64_t next = ((n_computed / I) + 1) * I;      /* strictly after n_computed */
        if (geo_.window_ckpt && !geo_.window_periodic) {
            /* An explicit tail-only policy should not pay for intermediate
             * window copies or chunk splits just to retire those snapshots. */
            next = INT64_MAX;
        }
        /* Otherwise a window keeps interval snapshots too (a tail-only one is unreachable after a
         * prompt edit; the ordinary retention policy bounds their storage), each splitting the
         * prefill at its boundary. The tail's is taken inside the chunk that carries it
         * (wtail below), so it splits nothing. */
        /* A span (ChunkGeometry::span) starts only on an interval boundary past the first
         * interval, and its chunk is the span's intervals in a row, each the piece a span of 1
         * makes a chunk of its own. Not from a prompt's start: the first interval may be served on
         * another path (QSA's dense attention below its exactness bound). Not from a tail
         * checkpoint: the pieces after it would no longer start on the interval. A chunk the
         * budget cuts short of the span's end steps back to the last boundary it crosses. */
        int64_t far = next;
        if (geo_.span > 1 && span_now_ && n_computed >= I && n_computed % I == 0)
            far = n_computed + geo_.span * I;
        if (n_computed + want > far)
            want = far - n_computed;
        else if (n_computed + want > next && n_computed + want < n_target)
            want = (n_computed + want) / I * I - n_computed;
        /* A window snapshot at the prompt's tail, a block short of its end (the next turn's
         * rendering may differ there), even where the prompt ends on an interval boundary. The
         * window's rows behind it are still held when the chunk ends (a window slides from a
         * step's first query, KVManager::recycle_window), so it is taken inside whichever chunk
         * carries that position, and the prompt is not split there: no extra step. It wins over
         * an interval snapshot at the same chunk's end, which lies past it. */
        const int64_t wtail = geo_.window_ckpt ? tail_checkpoint(n_target) : -1;
        if (wtail > n_computed && wtail <= n_computed + want) {
            if (checkpoint_pos) *checkpoint_pos = wtail;
        } else if ((geo_.window_ckpt && n_computed + want == next) ||
                   (!geo_.window_ckpt && (n_computed + want) % I == 0)) {
            if (checkpoint_pos) *checkpoint_pos = n_computed + want;
        } else if (n_computed + want == n_target) {
            /* Also one at the prompt's tail. The next turn resumes from the deepest snapshot
             * under its hit, which on the interval alone can be nearly an interval short of this
             * prompt's end, re-prefilled every turn. Linear state is what the chunk's last token
             * leaves, so the final chunk splits at the last quantum boundary and the remainder
             * (under a quantum) runs as the next step's chunk (tail_checkpoint decides when that
             * is worth it). A window's tail snapshot is taken above, inside its chunk. */
            const int64_t tail = geo_.window_ckpt ? -1 : tail_checkpoint(n_target);
            if (tail > n_computed) {
                want = tail - n_computed;
                if (checkpoint_pos) *checkpoint_pos = tail;
            } else if (n_computed + want > next) {
                /* A spanned last chunk with no tail checkpoint still ends on the last boundary it
                 * crosses, where a span of 1 writes the prompt's deepest checkpoint, and the rest
                 * (under a quarter interval) is the next chunk; otherwise the next turn would
                 * resume up to an interval earlier. */
                want = (n_computed + want) / I * I - n_computed;
                if (checkpoint_pos) *checkpoint_pos = n_computed + want;
            }
        }
        /* And one where the request asked (Request::checkpoint_at), on its quantum: the end of a
         * prefix other requests are about to start from. */
        const int64_t keep = keep_at / geo_.quantum * geo_.quantum;
        if (keep > n_computed && keep <= n_computed + want && keep <= n_target) {
            want = keep - n_computed;
            if (checkpoint_pos) *checkpoint_pos = keep;
        }
    }

    /* tp8 prefill P1 (RADIANCE_PP_SPAN=0 under lanes; FINDINGS F3 21:38): a lone prefill's span piece is cut at its first
     * interior checkpoint-interval boundary leaving >= kBiMinPiece rows on both sides. Every boundary of the span plan
     * stays (its tail pieces to the row: 64k's 1536 + 626, never the interval walk's 512 + 114, whose 114-row last piece
     * moved S4's near tie), and the pieces between are whole intervals (exact: S4 hw's tracer, 2048- vs 4096-row chunks
     * row-identical), so two lanes carry two of its intervals at once. A chunk with a snapshot inside it (lever TI) is not
     * cut; the cut chunk's own snapshot is the one a chunk ending there takes (a periodic one on the resume grid). */
    /* tp8 loop P14 (RADIANCE_PP_SPAN_INNER=1, LaneSet::span_inner): a chunk with a snapshot inside is cut too, before it */
    const int64_t inner = checkpoint_pos && *checkpoint_pos > n_computed && *checkpoint_pos < n_computed + want
                              ? *checkpoint_pos : -1;
    if (span_now_ && lane_span_cut(n_computed, n_target) && geo_.checkpoints() && geo_.checkpoint_interval > 0 &&
        (inner < 0 || (lanes_ && lanes_->span_inner()))) {
        const int64_t I = geo_.checkpoint_interval, end = n_computed + want;
        for (int64_t e = (n_computed / I + 1) * I; e < end && (inner < 0 || e < inner); e += I)
            if (e - n_computed >= kBiMinPiece && end - e >= kBiMinPiece) {
                want = e - n_computed;
                if (checkpoint_pos) {
                    const bool periodic = !geo_.window_ckpt || geo_.window_periodic;
                    *checkpoint_pos = periodic && (!geo_.exact || geo_.on_grid(e)) ? e : -1;
                }
                break;
            }
    }

    /* tp8 loop P34 (RADIANCE_PP_SPAN_FIRST=F, LaneSet::span_first): a lone cold prompt the span cut plans in intervals and
     * that holds more than two intervals runs its first interval as [0, F) and [F, I) -- the pipeline's fill is an F-row
     * head. Both pieces >= kBiMinPiece rows, F on the quantum; [0, F) takes no checkpoint (F is off the resume grid; the
     * interval's end takes the periodic one as the cut plan's does). The second piece plans as any piece from F does (the
     * interval's end bounds it). Newcomers of a decode cell (~1.1k rows) never hold two intervals: untouched. */
    if (span_now_ && lanes_ && n_lanes_ > 1 && n_computed == 0 && lanes_->span_first() > 0 &&
        lane_span_cut(n_computed, n_target) && geo_.checkpoints() && geo_.checkpoint_interval > 0 &&
        n_target > 2 * geo_.checkpoint_interval && want <= geo_.checkpoint_interval) {
        const int64_t F = lanes_->span_first(), Q = std::max<int64_t>(geo_.quantum, 1);
        if (F % Q == 0 && F >= kBiMinPiece && want - F >= kBiMinPiece) {
            want = F;
            if (checkpoint_pos) *checkpoint_pos = -1;
        }
    }

    /* tp8 loop P128 (lever CONE1, fn4 sched_tail_inner = R >= kCone1Min rows; 1 = lever TI alone, as before): under lever PSK
     * design 2 a piece whose next target T1 (lever G's fine tail inside the last piece, else the prompt's end) lies less than
     * R rows past its end runs that target's cone at layers past the last kv source too -- deepseek41 runs layer l over
     * [T1 - C_l, end) (C_l = kPskBase + (39 - l) x window: 2,592 at layer 20 under PSK-L20) -- so the cone's routed layers
     * run in two passes and, where their experts sit in a host pool (the release's MXFP4 pair), every pooled unit of them
     * crosses the link twice (START 31 cold 16k: the follower's piece before the last 530.9 ms against ~237 for a 2,048-row
     * piece). This piece then runs through the prompt's end when the whole rest fits the room (the budget and TI's), the
     * fine tail taken inside it as lever TI takes it, so the cone runs in ONE pass. Its rows are those of the two pieces
     * (option D's premise, as TI's join: no kernel form depends on a piece's rows from kBiMinPiece on), and per layer the
     * rows run are [T1 - C_l, end) as before but for the kPskBase floor's spare rows of the piece before, which no needed row
     * reads. Not where a target lies in this piece or between it and the end other than that tail (its snapshot would be
     * lost), nor on a cone replay. The engine hands the reach (R) with the switch; deepseek41's own reach under PSK-L20 is
     * kPskBase + 19 x window. */
    /* (RADIANCE_SCHED_CONE1_TEST=1, host tests only: the rule acts without a plugin running PSK design 2, its targets the tail
     * snapshot and the prompt's end -- the plan's mechanics on a stand-in model) */
    static const bool cone1_test = [] { const char* e = std::getenv("RADIANCE_SCHED_CONE1_TEST"); return e && !std::strcmp(e, "1"); }();
    if (fn4::cone1_reach(tail_inner_sw_) > 0 && geo_.exact && geo_.checkpoints() && r && want > 0 && want < remaining &&
        (psk_mode_ == 2 || psk_mode_ == 3 || psk_mode_ == 4 || cone1_test) && !(r->cr_end > r->n_computed)) {
        const int64_t e = n_computed + want, R = fn4::cone1_reach(tail_inner_sw_), rest = n_target - n_computed;
        const int64_t fine = r->tail_grid;
        const int64_t ts = tail_checkpoint(n_target, fine);
        const bool ts_inner = fine > 0 && ts > e && ts < n_target && !geo_.on_grid(ts);
        const int64_t t1 = ts_inner ? ts : n_target;
        if (t1 - e < R) {
            /* a target in this piece, or between its end and the prompt's end other than lever G's inner tail */
            bool in_way = ts > n_computed && ts < n_target && !ts_inner;
            const int64_t keep = keep_at > 0 ? keep_at / geo_.quantum * geo_.quantum : 0;
            if (keep > n_computed && keep < n_target) in_way = true;
            if (!in_way && psk_k_ > 0 && (psk_mode_ == 2 || psk_mode_ == 3 || (psk_mode_ == 4 && psk_cr_ != 1))) {
                /* every K-th grid point (and under ds41_psk 3 the first at or past 32,768) the request may hold as a target,
                 * as psk_latch / psk_next_target take them (the switches now: ds41_psk 4 with ds41_psk_cr 1 = tail-only
                 * anchors, no grid point; a request latched at admission under other switches is rare) */
                int64_t o = 0, g = 0;
                psk_grid(geo_, &o, &g);
                const int64_t q32 = psk_mode_ == 3 ? psk_q(psk_i_at(32768)) : -1;
                if (g > 0)
                    for (int64_t i = psk_i_at(n_computed + 1), q = psk_q(i); q < n_target; q = psk_q(++i))
                        if (q > n_computed && (i % psk_k_ == 0 || q == q32)) { in_way = true; break; }
            }
            /* tp8 loop P128c (R + kCone1Wide): past the span's shared level for a lone prompt under the span minimum too */
            const bool wide = fn4::cone1_wide(tail_inner_sw_);
            const auto fits = [&](int64_t rows) {
                return rows <= budget && rows <= ti_limit_ &&
                       (span_now_ || wide || geo_.shared_tok <= 0 || rows <= geo_.shared_tok);
            };
            const bool room = fits(rest);
            /* tp8 loop P128b (R + kCone1Cut): where the join does not fit, this piece ends at the deepest multiple of
             * kTailMinPiece (128: of the quantum and of every compressor ratio) at or below T1 - R instead, >= kBiMinPiece rows
             * from its start, so the rest -- the next piece, which the join above then runs through the end -- holds the whole
             * cone and fits. A cut on that grid is option D's premise as every piece of the cut plan; it takes no snapshot
             * (off the resume grid, as lever P34's first piece). (64k at MNBT 4160: [61440, 62592) + [62592, 65650).) */
            const int64_t Q = std::max<int64_t>(geo_.quantum, 1), G = kTailMinPiece % Q == 0 ? kTailMinPiece : Q;
            const int64_t back = (t1 - R) / G * G;
            const bool cut = !in_way && !room && fn4::cone1_cut(tail_inner_sw_) && back < e && back - n_computed >= kBiMinPiece &&
                             back % Q == 0 && fits(n_target - back);
            if (in_way) {
                cone1_note(r->id, n_computed, 2);
            } else if (cut) {
                want = back - n_computed;
                if (checkpoint_pos) *checkpoint_pos = -1;
                cone1_note(r->id, n_computed, 3);
            } else if (!room) {
                cone1_note(r->id, n_computed, 1);
            } else {
                want = rest;
                if (checkpoint_pos) *checkpoint_pos = ts_inner ? ts : -1;
                cone1_note(r->id, n_computed, 0);
            }
        }
    }

    if (want < remaining) {
        /* A non-final chunk must end on a quantum boundary measured from the sequence origin,
         * or the next chunk hands the linear kernel a partial tile and attention a partial
         * block. The final chunk may be short. */
        const int64_t Q = geo_.quantum;
        int64_t end = n_computed + want;
        int64_t aligned = end / Q * Q;
        if (aligned <= n_computed) {
            if (checkpoint_pos) *checkpoint_pos = -1;
            return 0;                     /* the budget left cannot hold one quantum */
        }
        if (aligned < end) {
            want = aligned - n_computed;
            /* A checkpoint at the old end goes with it (the chunk that reaches it takes it); a
             * window's tail snapshot the trimmed chunk still carries stays, or the next chunk
             * would start past it and the prompt take none. */
            if (checkpoint_pos && *checkpoint_pos > aligned) *checkpoint_pos = -1;
        }
    }
    if (r) {
        const int64_t fit = bidi_fit(*r, n_computed, n_target, want, budget);
        /* A trimmed chunk keeps a window snapshot it still carries (as above); a grown one drops it. */
        if (fit != want && checkpoint_pos && (fit > want || *checkpoint_pos > n_computed + fit))
            *checkpoint_pos = -1;
        want = fit;
    }
    return want;
}

/* tp8 loop P128 (lever CONE1): one count a (request, piece start) and outcome; the first merge of the process is said once. */
void Scheduler::cone1_note(uint64_t id, int64_t at, int kind) const {
    if (id == cone1_last_id_ && at == cone1_last_at_ && kind == cone1_last_kind_) return;
    cone1_last_id_ = id;
    cone1_last_at_ = at;
    cone1_last_kind_ = kind;
    fn4::note_cone1(kind);
    static std::atomic<int> said{0};
    if (kind == 0 && said.exchange(1) == 0)
        RAD_INFO("scheduler: lever CONE1 (fn4 sched_tail_inner %d, tp8 loop P128): request %llu's piece from %lld runs through "
                 "the prompt's end -- its next lever-PSK target lay less than %d rows past the piece's end, so that target's "
                 "cone runs in one pass (said once; GET /admin/fn4 \"cone1\" counts every piece)", tail_inner_sw_,
                 (unsigned long long)id, (long long)at, fn4::cone1_reach(tail_inner_sw_));
    static std::atomic<int> said_cut{0};
    if (kind == 3 && said_cut.exchange(1) == 0)
        RAD_INFO("scheduler: lever CONE1's cut back (fn4 sched_tail_inner %d, tp8 loop P128b): request %llu's piece from %lld ends "
                 "short, so the next piece holds the whole cone of its target and fits the room (said once)", tail_inner_sw_,
                 (unsigned long long)id, (long long)at);
}

/* A chunk that ended inside a run read both ways would give the run's rows of this chunk keys the
 * next chunk writes. So it ends before the run, on a quantum (and before every run that lands in,
 * as a video's frames do); a chunk that starts at or inside the run (nothing fits before it) runs
 * to the run's end, rounded up to a quantum unless the sequence ends first, past every run that
 * lands in, or waits for a step that holds that. A run no step holds is cut where the chunk falls,
 * and its rows see the run up to the cut (RadBatch::bidi_used). */
int64_t Scheduler::bidi_fit(const Request& r, int64_t n_computed, int64_t n_target, int64_t want,
                            int64_t budget) const {
    if (!prog_ || !prog_->encoder.bidirectional || !r.media || want <= 0) return want;
    const mm::PromptMedia& pm = *r.media;
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    /* The run read both ways that a chunk ending at `end` would cut, or null. */
    auto cut = [&](int64_t end) -> const mm::RopeLayout::Run* {
        if (end >= n_target) return nullptr;
        const mm::RopeLayout::Run* run = pm.rope.run_at(end);
        if (!run || run->tok == end || pm.items[(size_t)run->item].item->kind == mm::Kind::Audio)
            return nullptr;
        return run;
    };
    int64_t end = n_computed + want;
    for (const mm::RopeLayout::Run* run = cut(end); run; run = cut(end)) {
        const int64_t before = (int64_t)run->tok / Q * Q;
        if (before <= n_computed) break;
        end = before;
    }
    if (!cut(end)) return end - n_computed;
    for (const mm::RopeLayout::Run* run = cut(end); run; run = cut(end))
        end = std::min<int64_t>(n_target, ((int64_t)run->tok + run->n + Q - 1) / Q * Q);
    if (end - n_computed <= budget) return end - n_computed;
    return end - n_computed > cfg_.max_tok ? want : 0;
}

/* The tail checkpoint of a `target`-token prompt, or -1. Under --prefix-resume exact, where its
 * last chunk starts (below). Under nearest, its last quantum boundary, only past the first
 * interval (a shorter prompt is cheap to redo) and only where it gains at least a quarter
 * interval over the interval checkpoint below it, which pays for the extra step; a window
 * snapshot follows its own rule (below). */
int64_t Scheduler::tail_grid_now() const {
    const int64_t F = tail_grid_sw_, I = geo_.checkpoint_interval, Q = geo_.quantum;
    if (F <= 0) return 0;
    if (!geo_.exact || I <= 0 || Q <= 0 || geo_.grid <= 0 || F < kTailMinPiece || F % Q != 0 || I % F != 0 ||
        geo_.grid % F != 0 || geo_.grid_origin % F != 0) {
        ++tg_n_[6];
        return 0;
    }
    return F;
}

int64_t Scheduler::tail_checkpoint(int64_t target, int64_t fine) const {
    const int64_t I = geo_.checkpoint_interval, Q = geo_.quantum;
    if (I <= 0 || Q <= 0) return -1;
    if (geo_.exact && fine > 0) {
        /* Lever G (fn4 sched_tail_grid, Request::tail_grid): the deepest multiple of F that leaves the prompt's last
         * piece at least kTailMinPiece rows, where it lies past the resume grid's own tail point g (below; then at
         * least F >= kTailMinPiece rows past it: g is a multiple of F, tail_grid_now). The prompt's last cold chunk
         * [g, target) is cut there into two pieces of the form band of the whole (option D's premise, bi_chunk_plan:
         * no kernel form depends on a piece's rows from kBiMinPiece = 128 on), the snapshot is the first piece's end
         * -- every state as its last row leaves it, and one of lever PSK's targets -- and the next turn re-prefills
         * 128 .. 127 + F old rows instead of 1 .. grid. From the first interval on, as the rule below. Else that rule. */
        const int64_t margin = geo_.window_ckpt ? std::max<int64_t>(Q, 16) : 1;
        const int64_t g = geo_.grid_floor(target - margin);
        const int64_t f = target > kTailMinPiece ? (target - kTailMinPiece) / fine * fine : 0;
        if (f > std::max<int64_t>(g, 0) && (geo_.window_ckpt ? f >= I : f > I)) return f;
    }
    if (geo_.exact) {
        /* --prefix-resume exact: where the prompt's last chunk starts on the resume grid, so an
         * exact repeat re-prefills that chunk as the cold run did, and an appended turn that chunk
         * and what it added. A window snapshot keeps nearest's margin (next comment): the grid
         * point under the end less a block. From the first interval on, as nearest's linear-state
         * rule (a window's lower floor, kWindowSnapshotMin, is nearest's only). */
        const int64_t margin = geo_.window_ckpt ? std::max<int64_t>(Q, 16) : 1;
        const int64_t t = geo_.grid_floor(target - margin);
        if (geo_.window_ckpt) return t >= I ? t : -1;
        return t > I ? t : -1;
    }
    const int64_t tail = target / Q * Q;
    /* A window snapshot is taken at the tail of a prompt, a block short of its end: the next turn
     * re-renders the last few tokens (the generation prompt is replaced by the reply), and a
     * snapshot past where the two renderings diverge is unreachable. Prompts that left fewer than
     * ~8 tokens in their last block always missed. It is taken where that position is at least
     * kWindowSnapshotMin, or an interval where that is lower: from a 528-token prompt at a quantum
     * of 16. The snapshot is the only way a hit resumes on a model whose windowed layers the cache
     * does not index, so the floor is low: copying the window out and back costs a few
     * milliseconds, recomputing the prompt a prefill. */
    if (geo_.window_ckpt) {
        const int64_t t = (target - std::max<int64_t>(Q, 16)) / Q * Q;
        return t >= std::min<int64_t>(I, kWindowSnapshotMin) ? t : -1;
    }
    return tail > I && tail - tail / I * I >= std::max<int64_t>(Q, I / 4) ? tail : -1;
}

/* ------------------------------------------------------------------ lever PSK design 2: targets */
/* Lever PSK design 2 (fn4 ds41_psk 2 / 3 + ds41_psk_k, ds41-psk2 11.11.2026). The deepseek41 plugin runs the layers past
 * the last kv source only over the cones of a request's TARGETS: the positions where their window state must be whole
 * -- the prefill's end n (the first decode, the logits row, the drafter's context), its tail snapshot
 * (tail_checkpoint), every K-th periodic checkpoint position q_K, q_2K, ... (K = ds41_psk_k, latched at admission), a
 * request's own checkpoint_at, and under ds41_psk 3 the first q_i at or past 32768. Window snapshots are reserved at
 * targets only (psk_ckpt): a chunk end elsewhere takes none, so a prefix hit there resumes from the deepest snapshot
 * below it -- the cache's lookup already steps back to it -- and never reads a window the cut left stale. Chunking is
 * unchanged (plan_chunk splits where it did), so layers 0..20 run the same rows in the same chunks. */
/* The grid as (origin, step): exact's own; under nearest with a span, alone's span ends (the first interval, then span
 * intervals each: the chunk ends an idle prefill reaches, which a shared step also ends on); else the interval's
 * multiples (ds41-int7-pskglue: nearest + span took the interval's multiples, off alone's chunk ends). */
static void psk_grid(const ChunkGeometry& g, int64_t* o, int64_t* s) {
    if (g.exact && g.grid > 0) { *o = g.grid_origin; *s = g.grid; return; }
    const int64_t I = g.checkpoint_interval;
    if (g.span > 1) { *o = I; *s = g.span * I; return; }
    *o = 0;
    *s = I;
}

int64_t Scheduler::psk_q(int64_t i) const {
    int64_t o = 0, g = 0;
    psk_grid(geo_, &o, &g);
    return o > 0 ? o + (i - 1) * g : i * g;
}

int64_t Scheduler::psk_i_at(int64_t pos) const {
    if (pos < 1) pos = 1;
    int64_t o = 0, g = 0;
    psk_grid(geo_, &o, &g);
    if (o > 0) return pos <= o ? 1 : (pos - o + g - 1) / g + 1;
    return (pos + g - 1) / g;
}

int64_t Scheduler::psk_next_target(const SchedReq& s, int64_t from, int64_t n) const {
    int64_t t = n;
    const auto take = [&](int64_t p) { if (p > from && p < t) t = p; };
    if (geo_.checkpoints() && s.psk_k > 0) {
        take(tail_checkpoint(n, s.req ? s.req->tail_grid : 0));
        const int64_t K = s.psk_k;
        const int64_t i = (psk_i_at(from + 1) + K - 1) / K * K;
        if (!s.psk_tail_only) take(psk_q(i));   /* lever PSK-CR: tail-only takes no grid point */
        if (s.psk_32k) take(psk_q(psk_i_at(32768)));
        if (s.req && s.req->checkpoint_at > 0) take(s.req->checkpoint_at / geo_.quantum * geo_.quantum);
    }
    return t;
}

bool Scheduler::psk_is_target(const SchedReq& s, int64_t pos, int64_t n) const {
    if (pos <= 0) return false;
    if (pos == n) return true;
    if (!geo_.checkpoints() || s.psk_k <= 0) return false;
    if (pos == tail_checkpoint(n, s.req ? s.req->tail_grid : 0)) return true;
    const int64_t i = psk_i_at(pos);
    if (!s.psk_tail_only && psk_q(i) == pos && i % s.psk_k == 0) return true;
    if (s.psk_32k && pos == psk_q(psk_i_at(32768))) return true;
    return s.req && s.req->checkpoint_at > 0 && pos == s.req->checkpoint_at / geo_.quantum * geo_.quantum;
}

/* At admission: planned when the plugin runs anchors (psk_mode_ 2 / 3) and the request is a plain trunk prompt -- no
 * row of it the sampler or a scorer wants but its last (no embedding, scored rows, words for the plugin), no media, no
 * runtime window. */
void Scheduler::psk_latch(SchedReq& s) {
    s.psk_k = 0;
    s.psk_32k = false;
    s.psk_tail_only = false;
    if ((psk_mode_ != 2 && psk_mode_ != 3 && psk_mode_ != 4) || !s.req) return;
    const Request& r = *s.req;
    if (r.embed || r.score || r.token_scores || !r.plugin_words.empty() || r.media) return;
    if (kv_ && kv_->has_runtime_window(r.id)) return;
    s.psk_k = psk_k_;
    s.psk_32k = psk_mode_ == 3;
    /* lever PSK-CR: ds41_psk 4 = tail-only anchors, only where a mid-prompt hit can be served by a cone replay
     * (ds41_psk_cr 1); otherwise the request plans as 2 (every K-th grid point) */
    if (psk_mode_ == 4) s.psk_tail_only = psk_cr_ == 1;   /* counted once an admission happens */
}

/* ------------------------------------------------------------------ lever PSK-CR: the replay's grid */
int64_t Scheduler::psk_floor(int64_t pos) const {
    if (pos <= 0) return 0;
    int64_t o = 0, g = 0;
    psk_grid(geo_, &o, &g);
    if (g <= 0) return 0;
    if (o > 0) return pos < o ? 0 : o + (pos - o) / g * g;
    return pos / g * g;
}

Scheduler::CrResume Scheduler::psk_cr_resume(int64_t attn, int64_t prompt, int64_t snap) const {
    CrResume c;
    if (!geo_.checkpoints() || psk_cr_reach_ <= 0) return c;
    const int64_t at = psk_floor(std::min(attn, prompt - 1));
    if (at <= 0 || at <= snap) return c;
    /* ds41-pskcr2: the cheaper exact path -- a snapshot (or the prompt's start) at most one grid step below `at` costs at
     * most one of the cold run's chunks to resume from, less than the replay (scheduler.h) */
    int64_t o = 0, g = 0;
    psk_grid(geo_, &o, &g);
    if (g > 0 && at - std::max<int64_t>(snap, 0) <= g) {
        c.cheaper = true;
        return c;
    }
    c.at = at;
    c.from = psk_floor(std::max<int64_t>(0, at - psk_cr_reach_));
    return c;
}

void Scheduler::psk_ckpt(const SchedReq& s, int64_t n, int64_t* ckpt) {
    /* lever PSK-CR: a replay chunk takes no snapshot below the replay's end -- there the window state is whole only in
     * the end's cone, and its linear-state slot is not written (the batch masks it). ds41-pskcr2: it takes one AT the
     * end H, whatever the request's targets: H is the replay's one target, so every layer's window keys of
     * [H - window + 1, H) are a cold prefill's (the cone induction, deepseek41.cpp lever PSK-CR), the Engram token
     * window is the replay's last chunk's, and the compressor tail holds no row a chunk from H reads (H is a multiple of
     * every ratio) -- the very state the request itself goes on from. Without it the next turn of the conversation (a hit
     * at the same grid point; the tail snapshot of a prompt that ends within a grid step of H is H) replays again. */
    if (ckpt && *ckpt > 0 && s.req && s.req->cr_end > s.req->n_computed) {
        if (*ckpt != s.req->cr_end) *ckpt = -1;
        return;
    }
    if (!ckpt || *ckpt <= 0 || s.psk_k <= 0 || psk_is_target(s, *ckpt, n)) return;
    *ckpt = -1;
    ++psk_dropped_;
    ++m_.psk_ckpt_dropped;
}

/* ------------------------------------------------------------------ a prefill sharing a step */
/* Whether the chunk an idle engine plans for r (the alone piece) spans: --prefill-span's rule for a lone prefill (the
 * same rule step() takes for its lone prefill). Under lanes RADIANCE_PP_SPAN=0 a span piece is still planned as the span
 * and then cut at its interior interval boundaries (plan_chunk, lane_span_cut). */
bool Scheduler::lane_span_cut(int64_t n_computed, int64_t n_target) const {
    if (!lanes_ || n_lanes_ <= 1) return false;
    if (!lanes_->span_on()) return true;
    /* tp8 loop P7 (RADIANCE_PP_SPAN_SHORT=N): every piece of a prompt of at most N rows. tp8 loop P148 (lever SSO, fn4 pp_prb_x
     * + 32768, the leader's): N acts as 0 -- the span plan's pieces, as for a longer prompt (SPAN_TAIL below as without it) */
    if (const int64_t sh = lanes_->span_short(); sh > 0 && n_target <= sh) {
        if (!(fn4::pp_prb_x() & 32768)) return true;
        static std::atomic<bool> said{ false };
        if (!said.exchange(true))
            RAD_INFO("lanes: lever SSO (fn4 pp_prb_x + 32768, tp8 loop P148): a lone prompt of %lld rows, at most RADIANCE_PP_SPAN_SHORT=%lld, "
                     "plans the span plan's pieces an idle engine plans instead of one checkpoint interval a piece (said once)",
                     (long long)n_target, (long long)sh);
    }
    /* tp8 loop P7 (RADIANCE_PP_SPAN_TAIL=X): only a piece that starts within the prompt's last X rows */
    const int64_t x = lanes_->span_tail();
    return x > 0 && n_target - n_computed <= x;
}

bool Scheduler::alone_spans(const Request& r, int64_t target) const {
    return bi_chunk_ != 2 && cfg_.prefill_span > 1 &&
           (span_min_ == 0 || std::max<int64_t>((int64_t)r.prompt.size(), target) >= span_min_);
}

void Scheduler::set_span_min(int64_t tokens) {
    span_min_ = tokens > 0 ? tokens : 0;
    if (span_min_ > 0 && geo_.span > 1)
        RAD_INFO("scheduler: --prefill-span: a prefill spans when it is %lld tokens or longer -- "
                 "routed experts are read from host memory, and the arena a spanned step takes is "
                 "room they lose for it", (long long)span_min_);
}

void Scheduler::set_tail_inner_capable(bool ok) {
    tail_inner_ok_ = ok;
    RAD_INFO("scheduler: lever TI (fn4 sched_tail_inner, RADIANCE_SCHED_TAIL_INNER) %s", ok
             ? "available: lever G's fine tail snapshot can be taken inside the prompt's last chunk, which then runs whole"
             : "not available here (a CONV window and no plugin serving it at a row inside a step): the switch acts as 0");
}

void Scheduler::set_stage_rows(int64_t rows) {
    stage_rows_ = rows > 0 ? rows : 0;
    const int64_t n = cfg_.busy_prefill_chunk;
    if (n == 0) {
        RAD_INFO("scheduler: --busy-prefill-chunk off: a prefill chunk takes every token the step "
                 "has left, so decode rows behind it and requests waiting to start get none until "
                 "it ends");
        return;
    }
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    if (n > 0) {
        RAD_INFO("scheduler: --busy-prefill-chunk %lld: a prefill chunk sharing a step with other "
                 "work takes at most %lld tokens of it", (long long)n, (long long)(n / Q * Q));
        if (stage_rows_ > 0 && n < stage_rows_)
            RAD_WARN("scheduler: --busy-prefill-chunk %lld is under the %lld-token step the prefill "
                     "stager overlaps at: a held-back chunk alone reads every routed layer's "
                     "pooled experts synchronously, which slows a long prefill far more than the "
                     "smaller step saves", (long long)n, (long long)stage_rows_);
        return;
    }
    RAD_INFO("scheduler: --busy-prefill-chunk auto: a prefill chunk sharing a step leaves decode "
             "rows and waiting requests their room and keeps at least %lld tokens%s",
             (long long)std::max(Q, stage_rows_ / Q * Q),
             stage_rows_ > 0 ? " (the prefill stager's smallest pass)" : "");
}

/* How much of the step a prefill chunk may take when other work wants in.
 *
 * Uncapped, a prefill row takes every token the step has left, and on a prompt of a few hundred
 * thousand tokens that lasts a minute or more, during which decode rows behind it get nothing and
 * admission never runs. The cap leaves `reserve` (computed by step()) and never goes under the
 * floor: the smallest step the prefill stager overlaps, rounded down to the quantum, or one
 * quantum with no stager. A smaller step reads every routed layer's pooled experts
 * synchronously, which costs a long prefill far more than sharing saves.
 *
 * Chunks end on the checkpoint interval (plan_chunk), so a chunk held short leaves a remainder,
 * about the size of the reserve, as the next step's whole chunk. When that would be under the
 * floor, the interval is split into two chunks at or above the floor instead. */
int64_t Scheduler::busy_cap(int64_t n_computed, int64_t n_target, int64_t budget,
                            int64_t reserve, bool shared, bool rows_only) const {
    if (budget <= 0) return 0;
    const int64_t mode = cfg_.busy_prefill_chunk;
    int64_t cap = budget;
    /* Auto holds a chunk back only for work that would otherwise get nothing this step: rows
     * behind it, or a request waiting to start. Rows planned ahead of it are in the step anyway.
     * An explicit N trades prefill speed for every other row's latency, so it applies whenever
     * the chunk shares the step. */
    if (mode != 0 && !(reserve <= 0 && !(mode > 0 && shared))) {
        reserve = std::max<int64_t>(reserve, 0);
        const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
        cap = budget - reserve;
        if (mode > 0) {
            /* The operator's number, with no floor; set_stage_rows warns when it is under the
             * stager's step. */
            cap = std::min(cap, mode);
        } else {
            /* lever DST: under a smaller shared budget (sched_mixed_tok) the floor is at most half of it, so the reserve
             * of the decode rows behind the chunk and of a waiting request is still kept (unset: today's floor) */
            int64_t floor = std::max(Q, stage_rows_ / Q * Q);
            if (mixed_now_ < geo_.shared_tok) floor = std::max(Q, std::min(floor, mixed_now_ / 2 / Q * Q));
            cap = std::max(cap, floor);
            const int64_t remaining = n_target - n_computed;
            int64_t span = remaining;                       /* where this run of chunks must end */
            if (geo_.checkpoints() && !geo_.window_ckpt) {
                const int64_t I = geo_.checkpoint_interval;
                span = std::min(span, ((n_computed / I) + 1) * I - n_computed);
            }
            /* ...but not for decode rows alone: their reserve is a few tokens, so the chunk ends a
             * quantum short and the next step finishes the interval, a step pair a prefill already
             * runs when decode rows are ahead of it. Halving would hold a long prompt to
             * half-interval chunks while anything decodes behind it, which costs more. The split is
             * for a share (a waiting request, another prefill), which lasts a step or two. */
            if (!rows_only && cap < span && span - cap < floor && span - floor >= floor)
                cap = span - floor;
        }
    }

    /* Long-prefill fair share (vLLM's long_prefill_token_threshold): when another request is
     * eligible and this one would take a big chunk, hold it to N, floored by the fair share of
     * the token budget. A lone prefill still gets the whole budget, so TTFT does not suffer when
     * there is nobody to starve. */
    const int64_t long_thr = cfg_.long_prefill_token_threshold;
    const int64_t eligible = (int64_t)running_.size() + (int64_t)waiting_.size();
    if (long_thr > 0 && eligible > 1 && n_target - n_computed > long_thr) {
        const int64_t fair = budget / eligible;
        const int64_t limit = std::max(long_thr, fair);
        if (cap > limit) cap = limit;
    }

    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    return std::min(std::max(cap, Q), budget);
}

/* ------------------------------------------------------------------ decode-only steps */
/* How many decode-only steps follow a chunk that ran beside decoding sequences
 * (--prefill-interleave). N as given; under auto, as many as fit in Config::prefill_interleave_share of a chunk
 * step's measured time at a decode step's, so the prefill gives up at most a fifth of its rate
 * (a quarter of a chunk step) however many sequences decode, and the decoders get the steps that
 * share buys: several where decode steps are cheap beside the chunk, none where one costs more
 * than a quarter of it (they still ride every chunk). One until both costs are measured, which
 * takes the first decode-only step. Both are wall times read off step_finished, so under auto
 * which steps carry a chunk follows the device's timing and differs from run to run; a number
 * schedules the same steps every time. */
void Scheduler::step_cost_locked(bool chunk, double seconds) {
    double& ema = chunk ? ema_chunk_s_ : ema_decode_s_;
    ema = ema > 0.0 ? ema + kInterleaveEma * (seconds - ema) : seconds;
}

void Scheduler::note_step_cost(bool chunk, double seconds) {
    std::lock_guard<std::mutex> lk(mu_);
    if (seconds > 0) step_cost_locked(chunk, seconds);
}

int64_t Scheduler::interleave_steps() const {
    if (il_now_ >= 0) return il_now_;   /* lever DST: sched_interleave once set, else the flag */
    if (ema_chunk_s_ <= 0.0 || ema_decode_s_ <= 0.0) return 1;
    const double n = cfg_.prefill_interleave_share * ema_chunk_s_ / ema_decode_s_;
    return n >= (double)kInterleaveAutoMax ? kInterleaveAutoMax : (int64_t)n;
}

/* ------------------------------------------------------------------ preemption */
/* tp8 loop F84 (RADIANCE_SCHED_PREEMPT_LOG=1; a log line only): every preemption by recompute and its re-admission's resume, with
 * the request's first 16 prompt token ids (a client's prompt is named by its head: kit/f84ids.py matches them with /tokenize) */
static bool preempt_log_on() {
    static const bool on = [] {
        const char* v = std::getenv("RADIANCE_SCHED_PREEMPT_LOG");
        return v && !std::strcmp(v, "1");
    }();
    return on;
}
static std::string prompt_head_ids(const Request& r) {
    std::string o;
    for (size_t i = 0; i < r.prompt.size() && i < 16; ++i) o += (i ? " " : "") + std::to_string(r.prompt[i]);
    return o;
}

bool Scheduler::preempt_back() {
    int32_t slot = running_.back();
    SchedReq& s = *reqs_[(size_t)slot];
    Request& r = *s.req;
    /* tp8 S5: a piece of its prompt runs in another lane's step: its blocks stay (the callers then
     * wait a step); never on one lane */
    if (s.lent > 0) { lane_preempt_refused_ = true; return false; }
    const int64_t f84_computed = r.n_computed;   /* tp8 loop F84 */

    /* Preemption by recompute: the blocks go back and the request restarts from zero. Its output
     * is the tail of its token sequence, so it simply re-prefills prompt ++ output. What it computed
     * is published first: the recompute adopts it from the cache, and under pressure the cache gives
     * the blocks back (the newest entries last). */
    const bool published = publish_prefix(s, false, kPchPubPreempt);
    if (pc_) pc_->chunk_forget(r.id);   /* tp8 loop P61: its recompute's chunk publishes start over */
    prd_stash(s);   /* tp8 loop P57 (lever PRD): the output to replay in decode form (off / not eligible: nothing) */
    kv_->preempt(r.id);
    drop_card(s);
    r.n_computed = 0;
    r.n_cached = 0;
    /* tp8 loop P77 (lever RBH): a held restore entry's restore (ckpt_src set back) and pin go with the hit: the recompute looks up again */
    s.ckpt_src = -1;
    rbh_release(s);
    r.cr_end = 0;   /* lever PSK-CR: a recompute looks its hit up again */
    s.cr_from = 0;
    r.n_accepted = 0;
    r.state = ReqState::Preempted;
    s.preempted_us = mono_us();
    s.drafter_reset();
    /* Also clear the request's own window. The sampler stages 1 + Request::n_draft rows
     * (Sampler::build_step), and a drafter may have set it for the step this preemption removed;
     * left standing, the recompute's first sampled step stages rows its batch lacks and every
     * later request in the step samples another's logits row. */
    r.n_draft = 0;
    r.draft = nullptr;
    s.running = false;
    s.noa_starved = false;    /* lever NOA: the recompute starts over (its pieces from its new position) */
    s.noa_displaced = false;

    running_.pop_back();
    queue_insert(waiting_, slot);   /* original arrival -> the front of its priority class */
    ++m_.preemptions;
    if (preempt_log_on())   /* tp8 loop F84 */
        RAD_INFO("scheduler: request %llu preempted by recompute (tp8 loop F84): prompt %zu tokens [%s], %zu output tokens, %lld rows "
                 "computed (%s), its recompute = prompt ++ output %lld rows%s", (unsigned long long)r.id, r.prompt.size(),
                 prompt_head_ids(r).c_str(), r.output.size() + (size_t)s.rp_left(), (long long)f84_computed,
                 published ? "published" : "not published", (long long)(s.seq_len() + s.rp_left()),
                 s.rp_left() > 0 ? " (lever PRD: the prompt prefilled, the output replayed in decode form)" : "");
    return published;
}

/* ------------------------------------------------------------------ tp8 loop P57: lever PRD */
/* Why a preempted request recomputes as before (nullptr: it replays its output in decode form). Each of these reads its
 * output or advances host state at every sampled token (a grammar's matcher, the penalties' window, the reasoning budget's
 * count, scored rows, a pooled answer), which a replay's discarded samples would disturb. */
const char* Scheduler::prd_refused(const SchedReq& s) const {
    const Request& r = *s.req;
    const SamplingParams& sp = r.sp;
    if (r.embed) return "an embedding request";
    if (r.token_scores) return "scored rows";
    if (!sp.grammar.empty() || sp.grammar_program) return "a grammar";
    if (sp.rep_penalty != 1.0f || sp.freq_penalty != 0.0f || sp.pres_penalty != 0.0f || sp.dry_multiplier != 0.0f ||
        sp.ngram_ban_n > 0)
        return "a penalty";
    if (sp.thinking_budget >= 0) return "a thinking budget";
    return nullptr;
}

/* At preempt_back, after the publish: the output goes to SchedReq::rp_toks and Request::output starts empty again, so the
 * recompute is planned as the cold prompt (seq_len = the prompt: its chunk plan, tail grid, PSK targets and snapshots as
 * its first run's) and every output token then comes back through decode verify rows (prd_fill / prd_next). A request
 * preempted again while it replays keeps the whole stash (its output is a prefix of it). */
void Scheduler::prd_stash(SchedReq& s) {
    if (!prd_on_ || !s.req) return;
    Request& r = *s.req;
    const bool replaying = s.rp_left() > 0;
    if (r.output.empty() && !replaying) return;   /* preempted inside its prompt: nothing generated yet */
    if (!replaying) {
        if (const char* no = prd_refused(s)) {
            ++m_.prd_refused;
            if (prd_lines_ < 1000) {
                ++prd_lines_;
                RAD_INFO("lever PRD: request %llu preempted at %zu output tokens recomputes in prefill form (%s)",
                         (unsigned long long)r.id, r.output.size(), no);
            }
            return;
        }
        s.rp_toks = r.output;
    }
    s.rp_at = 0;
    r.output.clear();
    s.rp_steps = 0;
    s.rp_diff = 0;
    s.rp_from_us = mono_us();
    ++m_.prd_kept;
    m_.prd_tokens += (int64_t)s.rp_toks.size();
    if (prd_lines_ < 1000) {
        ++prd_lines_;
        RAD_INFO("lever PRD: request %llu preempted at %zu output tokens (%lld of %lld positions computed%s): its prompt of %zu "
                 "prefills again, its output replays in decode form", (unsigned long long)r.id, s.rp_toks.size(),
                 (long long)r.n_computed, (long long)((int64_t)r.prompt.size() + (int64_t)s.rp_toks.size()),
                 replaying ? ", again while replaying" : "", r.prompt.size());
    }
}

/* step()'s decode branch, after every gate and cap: the proposal is the known continuation, as many tokens as the drafter
 * proposed (its own verify shape) and no further than one short of the stash's end (the last known token is the bonus of
 * the step that reaches it). A chain. */
void Scheduler::prd_fill(SchedReq& s) {
    const int64_t left = s.rp_left();
    if (left <= 0) return;
    int64_t k = std::min<int64_t>((int64_t)s.n_draft, left - 1);
    if (k < 0) k = 0;
    for (int64_t j = 0; j < k; ++j) s.draft[j] = s.rp_toks[(size_t)(s.rp_at + j)];
    s.n_draft = (int32_t)k;
    s.draft_tree = false;
}

/* The next known token for Request::output, in place of the card's sample `card_tok` (counted when they differ). */
int32_t Scheduler::prd_next(SchedReq& s, int32_t card_tok) {
    const int32_t t = s.rp_toks[(size_t)s.rp_at++];
    if (card_tok != t) ++s.rp_diff;
    return t;
}

/* The stash is spent: Request::output is the whole output again, and the request decodes on from its last token. */
void Scheduler::prd_close(SchedReq& s) {
    ++m_.prd_done;
    if (prd_lines_ < 1000) {
        ++prd_lines_;
        RAD_INFO("lever PRD: request %llu replayed %zu output tokens in decode form: %lld steps, %lld of them with the card's own "
                 "verify not the known tokens, %.2f s since its preemption", (unsigned long long)s.req->id, s.rp_toks.size(),
                 (long long)s.rp_steps, (long long)s.rp_diff, (double)(mono_us() - s.rp_from_us) / 1e6);
    }
    s.rp_toks.clear();
    s.rp_at = 0;
}

/* ------------------------------------------------------------------ admission */
/* Admission checks the KV budget before a request enters running; a request admitted without the
 * blocks to run would be preempted on its first step, a full recompute for nothing. */
/* tp8 loop P68: why a plan of a waiting request's lane did not admit it (the lanes line names the counts) */
const char* Scheduler::adm_why_name(int k) {
    static_assert(kAwN == (int)(sizeof(SchedReq::LaneStats::adm_why) / sizeof(int16_t)), "SchedReq::lst.adm_why holds one count a why");
    static const char* const n[kAwN] = { "a prefill hold (--prefill-interleave)", "a co-batch hold (CBH)", "the step preempted",
                                         "the plan full of sequences", "no budget left (or a restore's wait)", "no free card on its lane",
                                         "the pool cannot hold its whole prompt", "behind a refused request", "a prefix-publish hold (D55b)",
                                         "other (a span step, sched_srf, NOA, media)" };
    return k >= 0 && k < kAwN ? n[k] : "?";
}
void Scheduler::adm_note(SchedReq& s, int why) {
    if (!lanes_ || n_lanes_ <= 1 || lanes_->is_bg(lane_) || s.admitted_us || s.lst.adm_tag == adm_walk_ || why < 0 || why >= kAwN)
        return;
    s.lst.adm_tag = adm_walk_;
    if (s.lst.adm_why[why] < INT16_MAX) ++s.lst.adm_why[why];
    /* tp8 loop P84: the room this plan had for a short whole rest (counted once a plan, as the why) */
    if (why == kAwBehind) {
        p84_file(s, kP84Behind, p84_beh_room_);
        if (s.lst.p84_head[p84_head_] < INT16_MAX) ++s.lst.p84_head[p84_head_];
        p84_beh_.push_back(s.slot);
    } else if (why == kAwHold) {
        p84_file(s, kP84Hold, p84_room_);
    }
}

/* tp8 loop P84 (log only) */
int Scheduler::p84_bucket(int64_t room) {
    int b = 0;
    while (b < kP84Buckets - 1 && room >= p84_lower(b + 1)) ++b;
    return b;
}
void Scheduler::p84_file(SchedReq& s, int kind, int64_t room) {
    const int b = p84_bucket(room);
    if (s.lst.p84_n[kind][b] < INT16_MAX) ++s.lst.p84_n[kind][b];
    if (s.arrived_us > 0) {
        const int32_t ms = (int32_t)std::min<int64_t>(INT32_MAX - 1, std::max<int64_t>(0, (mono_us() - s.arrived_us) / 1000)) + 1;
        for (int k = 0; k <= b; ++k)
            if (!s.lst.p84_first_ms[kind][k]) s.lst.p84_first_ms[kind][k] = ms;
    }
}
/* For a rest of R rows: the plans whose room surely held it (their bucket's lower bound >= R), the plans whose room may have (the
 * bucket holding R and above), and the first plan that surely did (ms after its arrival; -1: none) */
std::string Scheduler::p84_part(const SchedReq& s) {
    int64_t any = 0;
    for (int k = 0; k < 3; ++k)
        for (int b = 0; b < kP84Buckets; ++b) any += s.lst.p84_n[k][b];
    if (any == 0 || s.lst.p84_rest < 0) return std::string();
    const int64_t R = s.lst.p84_rest;
    int kc = 0;   /* the first bucket whose lower bound >= R (kP84Buckets: none) */
    while (kc < kP84Buckets && p84_lower(kc) < R) ++kc;
    const int kl = p84_bucket(R);   /* the bucket holding R */
    auto fit = [&](int kind, int from) {
        int64_t n = 0;
        for (int b = from; b < kP84Buckets; ++b) n += s.lst.p84_n[kind][b];
        return n;
    };
    auto plans = [&](int kind) { return fit(kind, 0); };
    auto first = [&](int kind) { return kc < kP84Buckets && s.lst.p84_first_ms[kind][kc] ? (long long)s.lst.p84_first_ms[kind][kc] - 1 : -1LL; };
    const int16_t* h = s.lst.p84_head;
    return fmt("; tp8 loop P84: its rest %lld rows; behind a refused request %lld plan(s) (the head refused for no free card %d, no budget "
               "with nothing admitted %d, no budget after an admission %d, a restore's wait %d, the pool %d, other %d), room for its rest "
               "where the walk stopped in %lld (up to %lld), the first after %lld ms, with the rows the plan then lent from home in %lld "
               "(up to %lld), the first after %lld ms; a prefill hold %lld plan(s), room for its rest in %lld (up to %lld), the first "
               "after %lld ms",
               (long long)R, (long long)plans(kP84Behind), (int)h[kP84HeadCard], (int)h[kP84HeadBudget], (int)h[kP84HeadBudgetAdm],
               (int)h[kP84HeadRestore], (int)h[kP84HeadPool], (int)h[kP84HeadOther], (long long)fit(kP84Behind, kc),
               (long long)fit(kP84Behind, kl), first(kP84Behind), (long long)fit(kP84BehindLent, kc), (long long)fit(kP84BehindLent, kl),
               first(kP84BehindLent), (long long)plans(kP84Hold), (long long)fit(kP84Hold, kc), (long long)fit(kP84Hold, kl),
               first(kP84Hold));
}

int Scheduler::admit_one(SchedReq& s, int64_t budget, int64_t reserve, int64_t whole_max) {
    Request& r = *s.req;
    s.lst.adm_asked = true;   /* tp8 loop P76: asked once -> lever WSH never takes it as held-only */

    /* A REQUEST THAT WAS PREEMPTED WAITS FOR ROOM FOR THE WHOLE RECOMPUTE, plus one block of
     * headroom for every sequence already running. Admitting it on a shortfall is what turns
     * preemption into a loop: it prefills a chunk, the pool refuses the next step, it is taken
     * back to zero, and the same chunk is attempted again. The predicate counts blocks the cache
     * can lend back, not cache-held entries, so an overdue request reclaims first; a fresh one
     * reclaims inside ensure() below. */
    if (r.state == ReqState::Preempted) {
        if (preempt_wait_overdue(s)) {
            int rounds = 0;
            /* tp8 loop D108 lever GUC (bit 16): no rounds where a group no eviction frees refuses the recompute (the test below
             * stays false whatever they free) */
            if ((agr_ & 16) && cfg_.prefix_cache && pc_ && !preempted_can_prefill(s) &&
                evict_cannot_seat(s, s.seq_len() + s.rp_left(), fn4::sched_lane_room() > 0)) {
                rounds = kEvictRounds;
                ++guc_n_[1];
            }
            while (!preempted_can_prefill(s) && rounds < kEvictRounds &&
                   cfg_.prefix_cache && pc_ && pc_evict(kEvPreWait, kEvictBlocks) > 0)
                ++rounds;
            /* Nothing else is running, so a missing state slot will not come back by waiting.
             * Put leaked slots back, then admit. A recompute the empty pool cannot hold is
             * failed below (spec §17) rather than left in kAdmitWait, which parks the engine.
             * tp8 loop D53: under lanes "nothing else" is every lane's (pool_idle): release_idle_states()
             * drops EVERY sequence's state slots, another lane's running ones too. */
            if (!preempted_can_prefill(s) && pool_idle())
                (void)kv_->release_idle_states();
        }
        if (!preempted_can_prefill(s)) {
            if (!(pool_idle() && preempt_wait_overdue(s) && kv_->can_ever_fit(s.seq_len() + s.rp_left()))) {
                room_why_note(s, s.seq_len() + s.rp_left(), false);   /* tp8 loop D109: why (reads only) */
                return kAdmitWait;
            }
        }
    }

    if (!kv_->has_sequence(r.id)) RAD_TRY(kv_->add_sequence(r.id));

    /* R-SWA: the visible set becomes [0, prompt) plus a ring of W once the prompt is placed. The
     * floor is this sequence's own prompt length (image tokens included, they are prompt rows),
     * and it is armed here rather than at the prefill's end so no checkpoint is reserved for the
     * sequence: a snapshot would describe a window the sequence no longer has (set_window). */
    for (const RswaWindow& w : rswa_windows_) {
        const int rc = kv_->set_window(r.id, (int64_t)r.prompt.size(), w.tokens);
        if (rc < 0) {
            RAD_WARN("request %llu: runtime window of %lld tokens over a %zu-token prompt: %s",
                     (unsigned long long)r.id, (long long)w.tokens, r.prompt.size(),
                     rad_strerror(rc));
            return rc;
        }
    }

    /* A fresh attempt: nothing looked up or counted yet. A request that kept an earlier
     * attempt's hit (n_computed > 0) keeps what it found. */
    if (r.n_computed == 0) {
        s.ckpt_src = -1;
        s.hit_attn = 0;
        s.hit_owed = true;
        s.hit_cut = SchedReq::HitCut::None;
        r.cr_end = 0;   /* lever PSK-CR: no replay yet */
        s.cr_from = 0;
        /* Lever G (fn4 sched_tail_grid): latched at a fresh attempt for a plain trunk prompt (as lever PSK plans one:
         * no embedding, scored rows, words for the plugin, media or runtime window) and fixed while it is prefilled,
         * so every chunk of the prompt plans the same tail and the same targets. */
        r.tail_grid = 0;
        if (tail_grid_sw_ > 0 && !r.embed && !r.score && !r.token_scores && r.plugin_words.empty() && !r.media &&
            !(kv_ && kv_->has_runtime_window(r.id))) {
            r.tail_grid = (int32_t)tail_grid_now();
            if (r.tail_grid > 0) { ++tg_n_[0]; tg_seen_ = true; }
        }
    }
    /* lever PSK design 2: the request's targets (latched again below on every admission path; the same values) --
     * here first, as lever PSK-CR's decision at the hit needs them */
    psk_latch(s);

    /* Check what no hit can change first (a free card index, a budget that fits a chunk): a
     * restore copies the whole context back, and an admission refused after it would repeat the
     * copy on the next attempt. */
    if (s.card < 0 && free_cards_.empty()) return RAD_E_FULL;
    /* lever NOA: a D chunk this admission may take over the shared budget (noa_room) counts as budget here */
    const int64_t nroom = (r.embed || whole_max > 0 || !bi_chunk_) ? 0 : noa_room();
    if (budget < std::max<int64_t>(geo_.quantum, 1) && budget < s.seq_len() - r.n_computed &&
        nroom < std::max<int64_t>(geo_.quantum, 1))
        return RAD_E_FULL;

    if (r.n_computed == 0 && cfg_.prefix_cache) {
        /* qfn-on-ds Q92 lever AGR (RADIANCE_SCHED_ADMIT_GATE bit 1; FINDINGS F78): the room gate below, asked first. At
         * the pool's ceiling a long fresh prompt is refused there AFTER its whole context was copied back from the host
         * tier, and the gate's evict rounds (up to kEvictRounds x kEvictBlocks entries) then drop what the walk restored
         * for the request before it -- every waiting request, every step, with nothing admitted (agx3: ~1.1M blocks
         * promoted and ~1.2M dropped in 5 min). Counted first, a prompt no eviction could seat now costs a lookup: no
         * copy, no eviction, its host copy stays. One the early count lets on goes the usual way (the gate below
         * still decides). A prompt the empty pool could never hold is not refused here (the gate's own rule). */
        if (agr_ & 1) {
            if (cfg_.prefill_room_gate && r.state != ReqState::Preempted && kv_->can_ever_fit(s.seq_len() + 1) &&
                !fresh_prefill_room_early(s)) {
                ++agr_n_[0];
                return kAdmitWait;
            }
            ++agr_n_[2];
        }
        /* Restore before the lookup, which stops at the first block the tiers hold. This is
         * where a cold session gets its context back for the cost of a copy instead of a
         * prefill.
         *
         * A sequence closed while a step issued ahead still read its blocks keeps them until the
         * next commit, and the room a restore makes cannot include them yet: a request right
         * behind another conversation's last turn would come back cut and prefill the rest. Such
         * a restore waits one step, once, instead of being cut. */
        const bool whole_only = n_deferred_ > 0 && !s.restore_waited;
        const uint64_t hn_t0 = hn_ns();   /* tp8 loop D88: counted always (admit_counts), the step-host note when on */
        const RestoreResult rr = pc_->restore(r, whole_only);
        {
            const double ms = (double)(hn_ns() - hn_t0) / 1e6;
            ++adm_.restores;
            adm_.restore_ms += ms;
            if (hn_on_) { ++hn_.restores; hn_.restore_ms += ms; }
        }
        if (rr == RestoreResult::Declined) {
            s.restore_waited = true;
            admit_next_step_ = true;
            RAD_DEBUG("admit %llu: the restore waits a step for %d deferred release(s)",
                      (unsigned long long)r.id, n_deferred_);
            return RAD_E_FULL;
        }
        s.restore_cut = rr == RestoreResult::Cut;
        HitCap cap;
        if (draft_refill_ > 0) {
            cap.tokens = std::max<int64_t>(0, (int64_t)r.prompt.size() - draft_refill_);
            cap.max_give_back = 2 * draft_refill_;
        }
        const uint64_t pch0 = hn_ns();   /* tp8 loop D110 */
        CacheHit h = pc_->lookup(r, &hit_blocks_, draft_refill_ > 0 ? &cap : nullptr);
        pch_add(kPchLkAdopt, pch0);
        /* Lever G: a snapshot off the resume grid (another prompt's fine tail) is a resume point of THIS prompt only
         * where it leaves the prompt's last piece at least kTailMinPiece rows -- a cut option D could make in this
         * prompt's cold plan. Nearer its end the rows behind it would run in a piece of another form band than the
         * cold run's, so the snapshot is not taken: the hit goes on as one with no snapshot (the grid point under it
         * by a cone replay where lever PSK-CR serves it, else from its start). A conversation's own next turn never
         * comes here (its tail lies at least kTailMinPiece below the prompt it extends); a prompt cut short of a
         * cached one can. Only once the lever has latched in this process. */
        if (tg_seen_ && geo_.exact && h.checkpoint_slot >= 0 && h.n_linear_tokens > 0 &&
            !geo_.on_grid(h.n_linear_tokens) &&
            (int64_t)r.prompt.size() - h.n_linear_tokens < kTailMinPiece) {
            h.n_linear_tokens = 0;
            h.checkpoint_slot = -1;
            ++tg_n_[7];
        }
        if (h.given_back > 0) {
            m_.draft_refill_tokens += h.given_back;
            ++m_.draft_refills;
        }
        int32_t reuse = h.n_attn_tokens;
        if (geo_.checkpoints() && h.n_linear_tokens < reuse) {
            /* A hit between checkpoints reuses the attention blocks but must replay the linear
             * layers from the last checkpoint (§7.3). RadBatch carries one query length for all
             * groups (per-group q_lens on RadKVGroupBatch would be needed), so recompute from
             * the checkpoint instead. */
            reuse = h.n_linear_tokens;
        }
        int32_t last = (int32_t)r.prompt.size() - 1;   /* one token must remain to produce logits */
        if (reuse > last) reuse = last;
        if (reuse < 0) reuse = 0;

        /* --prefix-resume exact: resume only on the grid an idle cold prefill chunks this prompt
         * on (ChunkGeometry::grid), so the tokens recomputed below are cut into the cold run's own
         * chunks. A snapshot is already on it (plan_chunk writes none off it, but for a request's
         * own Request::checkpoint_at); a hit at a block (no snapshot needed) steps back to it. */
        if (geo_.exact && reuse > 0 &&
            !(geo_.checkpoints() && h.checkpoint_slot >= 0 && reuse == h.n_linear_tokens)) {
            const int32_t g = (int32_t)geo_.grid_floor(reuse);
            if (g < reuse)
                RAD_DEBUG("admit %llu: prefix hit of %lld tokens resumes at %lld, on the "
                          "%lld-token chunk grid (--prefix-resume exact)", (unsigned long long)r.id,
                          (long long)reuse, (long long)g, (long long)geo_.grid);
            reuse = g;
        }

        /* A hit on a hybrid model needs a checkpoint. The adopted blocks cover the paged
         * attention groups, but nothing covers a recurrent group, whose state lives in a
         * per-sequence slot; skipping tokens also requires restoring that state (`ckpt_src`,
         * then KVManager::checkpoint_restore). `reuse` is already clamped to h.n_linear_tokens;
         * this guarantees reuse > 0 never happens without a snapshot, which would continue every
         * recurrent layer from stale state and produce fluent but wrong text. */
        if (reuse > 0 && has_linear_state_ && h.checkpoint_slot < 0) reuse = 0;
        if (h.n_attn_tokens > 0 && reuse == 0 && geo_.checkpoints()) {
            s.hit_cut = SchedReq::HitCut::NoSnapshot;
            RAD_DEBUG("admit %llu: prefix hit of %lld tokens reuses nothing -- no snapshot at or "
                      "below it", (unsigned long long)r.id, (long long)h.n_attn_tokens);
        } else if (reuse < h.n_attn_tokens) {
            /* Within an interval of the hit is the ordinary case: a turn's tail past its last
             * checkpoint. Further down, the previous reply was longer than an interval (decode
             * writes no snapshot), the retention policy kept nothing nearer, or the attention
             * blocks reach past the snapshot a cut restore stopped at. */
            if (geo_.checkpoints() && h.n_attn_tokens - reuse > geo_.checkpoint_interval)
                s.hit_cut = SchedReq::HitCut::ResumedBelow;
            RAD_DEBUG("admit %llu: prefix hit of %lld tokens resumes at the snapshot at %lld",
                      (unsigned long long)r.id, (long long)h.n_attn_tokens, (long long)reuse);
        }
        /* A window snapshot covers the trunk's windowed groups at the checkpoint only. The lookup
         * clamped the hit to it (a window counts as state there, and linear state beside it
         * resumes there too), so a hit with a slot is exactly at a snapshot; one without is no
         * hit. */
        const bool win_hit = geo_.checkpoints() && kv_->has_window_snapshot() && reuse > 0 &&
                             h.checkpoint_slot >= 0 && reuse == h.n_linear_tokens;

        /* Windowed-group clamp: the trunk's own KV includes a paged group the cache does not
         * index. prefix.cpp skips RAD_KV_WINDOW groups (their blocks below the window are
         * recycled), so the adopted blocks cover the cached groups only, while `used = ctx_len +
         * n_tokens` (batch.cpp) makes each windowed trunk layer read positions below ctx_len this
         * sequence never wrote. grab_block's min-heap (kv.cpp) hands out the blocks the latest
         * tenant wrote, so the model would attend to the previous request's KV. Zero the reuse
         * and re-prefill unless a window snapshot covers it.
         *
         * A drafter's own group (bound at base_layer and above) is not this clamp's business: it
         * rides in the window snapshot where the engine puts it there
         * (IKVManager::window_snapshot), and otherwise draft refill caps the hit so the recompute
         * covers the drafter's window. */
        if (reuse > 0 && (hit_holes_trunk_ || (hit_needs_window_ && !win_hit))) {
            reuse = 0;
            s.hit_cut = SchedReq::HitCut::Window;
            RAD_DEBUG("admit %llu: prefix hit %lld zeroed -- a trunk paged group is not "
                      "prefix-cached (windowed) and no window snapshot covers it; re-prefilling",
                      (unsigned long long)r.id,
                      (long long)h.n_attn_tokens);
        }

        /* Lever PSK-CR (ds41-pskcr, fn4 ds41_psk_cr 1): a planned request whose hit has no snapshot at the deepest grid
         * point `at` under its match (the cold run's chunk end there) resumes at `at` by an exact cone replay. The cached
         * global KV -- every row's, the only state the trunk keeps for rows a window cannot reach -- is adopted up to
         * `at`; the sequence starts at the grid point `from` at or below at - reach with NO state restored (its window
         * groups start fresh, ensure() grows them chunk by chunk below the adopted length); its chunks up to `at` are the
         * cold run's grid chunks (chunk_end stops them at `at`), flagged replay (StepEntry::cr_replay: the batch maps
         * their full-group and linear-state slots to -1, so no global KV or compressor tail is written; the plugin cuts
         * every layer to `at`'s cone) and take no snapshot but the one at `at` (psk_ckpt; ds41-pskcr2). Every window key
         * and the Engram token window at `at` are then a cold prefill's (deepseek41.cpp step_bi, lever PSK-CR), and the
         * prompt goes on from `at`. ds41-pskcr2: no replay where the snapshot the hit resumes at (or the prompt's start)
         * lies at most one grid step below `at` -- that recomputes at most one chunk, the cheaper exact path
         * (psk_cr_resume, counted psk_cr_cheaper). */
        int64_t cr_at = 0, cr_from = 0;
        if (psk_cr_ == 1 && h.n_attn_tokens > 0 && geo_.checkpoints()) {
            const int64_t at_raw = psk_floor(std::min<int64_t>(h.n_attn_tokens, (int64_t)r.prompt.size() - 1));
            const CrResume cr = psk_cr_resume(h.n_attn_tokens, (int64_t)r.prompt.size(), reuse);
            if (at_raw > 0 && at_raw <= reuse) {
                ++m_.psk_cr_not_needed;
            } else if (cr.at > 0 || cr.cheaper) {
                if (s.psk_k <= 0) ++m_.psk_cr_fb_unplanned;
                else if (hit_holes_trunk_ || !hit_needs_window_ || kv_->has_runtime_window(r.id) ||
                         (cr.at > 0 && cr.from >= cr.at))
                    ++m_.psk_cr_fb_geometry;
                else if (cr.cheaper) ++m_.psk_cr_cheaper;   /* ds41-pskcr2: the snapshot below (or cold) is cheaper */
                else { cr_at = cr.at; cr_from = cr.from; }
            }
        }

        /* Claim the cached blocks; otherwise the sequence would skip those tokens and attend to
         * blocks it does not own. adopt() takes a whole block multiple, which `reuse` is: a whole
         * number of blocks, or a checkpoint position (on the interval, or on a quantum boundary at
         * a prompt's tail per plan_chunk), both block multiples by geometry.h. A replay's `at` is a
         * checkpoint position. */
        if (cr_at > 0) {
            const std::vector<int32_t>& cg = pc_->cached_groups();
            bool ok = true;
            for (size_t i = 0; i < cg.size() && i < hit_blocks_.size(); ++i) {
                const int64_t nb = cr_at / kvgeom_.g[(size_t)cg[i]].block_size;
                if ((int64_t)hit_blocks_[i].size() > nb) hit_blocks_[i].resize((size_t)nb);
                if (kv_->adopt(r.id, cg[i], hit_blocks_[i], cr_at) < 0) { ok = false; break; }
            }
            if (!ok) {
                /* the attention-only hit is not taken either: a fresh prefill (the adoption that failed here would
                 * fail below too) */
                kv_->preempt(r.id);
                ++m_.psk_cr_fb_adopt;
                cr_at = cr_from = 0;
                reuse = 0;
                s.hit_cut = SchedReq::HitCut::Adopt;
            } else {
                reuse = 0;   /* no snapshot is restored: the replay rebuilds the state */
                s.hit_cut = SchedReq::HitCut::None;
            }
        } else if (reuse > 0) {
            const std::vector<int32_t>& cg = pc_->cached_groups();
            for (size_t i = 0; i < cg.size() && i < hit_blocks_.size(); ++i) {
                int64_t nb = reuse / kvgeom_.g[(size_t)cg[i]].block_size;
                if ((int64_t)hit_blocks_[i].size() > nb) hit_blocks_[i].resize((size_t)nb);
                if (kv_->adopt(r.id, cg[i], hit_blocks_[i], reuse) < 0) {
                    /* Return what earlier groups adopted, or the recompute would write its KV
                     * into the cache's own blocks. */
                    kv_->preempt(r.id);
                    reuse = 0;
                    s.hit_cut = SchedReq::HitCut::Adopt;
                    break;
                }
            }
            /* The windowed groups start at the floor of the window behind the hit, in fresh
             * blocks the entry's restore fills from the snapshot. */
            if (reuse > 0 && win_hit && kv_->seed_window(r.id, reuse) < 0) {
                kv_->preempt(r.id);
                reuse = 0;
                s.hit_cut = SchedReq::HitCut::Adopt;
            }
        }

        /* A head other prompts share (CacheHit::branch_at) that no snapshot lets this request
         * skip: it takes one there on its way past (Request::checkpoint_at), and every later
         * request with the same head skips it -- the same system prompt or instructions in front
         * of a different text, as TranslateGemma's chunks are. The interval and tail snapshots
         * miss it: the head is shorter than an interval, and each prompt's tail is its own. */
        if (geo_.checkpoints() && r.checkpoint_at == 0 &&
            h.branch_at - std::max<int64_t>(reuse, cr_at) >= kSharedHeadMin) {
            r.checkpoint_at = h.branch_at;
            RAD_DEBUG("admit %llu: a head other prompts share ends at %lld; a snapshot there",
                      (unsigned long long)r.id, (long long)h.branch_at);
        }

        /* Lever G: the request's own fine tail must leave every piece around it at least kTailMinPiece rows. The
         * resume grid, other fine tails and option D's cuts are multiples of the tail grid's base (256), so only a
         * position on the quantum alone can come nearer: a shared head's snapshot this request resumed at or takes on
         * its way (Request::checkpoint_at). Then the request keeps the resume grid's own tail (counted declined). */
        if (r.tail_grid > 0) {
            const int64_t N = s.seq_len();
            const int64_t f = tail_checkpoint(N, r.tail_grid);
            if (f != tail_checkpoint(N, 0)) {
                const int64_t start = cr_at > 0 ? cr_at : reuse;
                const int64_t keep = r.checkpoint_at > 0 ? r.checkpoint_at / geo_.quantum * geo_.quantum : 0;
                const bool near_start = start < f && f - start < kTailMinPiece;
                const bool near_keep = keep > 0 && keep != f && keep < N &&
                                       (keep > f ? keep - f : f - keep) < kTailMinPiece;
                if (near_start || near_keep) {
                    r.tail_grid = 0;
                    ++tg_n_[7];
                }
            }
        }
        /* lever G: a hit resumed at a snapshot off the resume grid, and the rows the grid point under it would re-prefill */
        if (tg_seen_ && cr_at == 0 && reuse > 0 && !geo_.on_grid(reuse)) {
            ++tg_n_[3];
            tg_n_[4] += reuse - geo_.grid_floor(reuse);
        }
        r.n_computed = reuse;
        r.n_cached = reuse;
        s.ckpt_src = (reuse > 0 && reuse == h.n_linear_tokens &&
                      (has_linear_state_ || win_hit)) ? h.checkpoint_slot : -1;
        s.hit_attn = h.n_attn_tokens;
        if (preempt_log_on() && r.state == ReqState::Preempted)   /* tp8 loop F84: where a recompute resumes */
            RAD_INFO("scheduler: request %llu re-admitted after preemption (tp8 loop F84): prompt ++ output %lld rows (%zu output), "
                     "its hit %lld attention rows (snapshot %lld), resumes at %lld%s; the rows from there on are %s",
                     (unsigned long long)r.id, (long long)(s.seq_len() + s.rp_left()), r.output.size() + (size_t)s.rp_left(),
                     (long long)h.n_attn_tokens, (long long)h.n_linear_tokens, (long long)(cr_at > 0 ? cr_from : reuse),
                     cr_at > 0 ? fmt(" (PSK-CR: the global KV adopted up to %lld, a cone replay from %lld)", (long long)cr_at,
                                     (long long)cr_from).c_str() : "",
                     s.rp_left() > 0 ? "re-prefilled to the prompt's end, the output after it replayed in decode form (lever PRD)"
                                     : "re-prefilled");
        if (cr_at > 0) {   /* lever PSK-CR: from `cr_from`, nothing restored; the cache supplied up to `cr_at` */
            r.n_computed = (int32_t)cr_from;
            r.n_cached = (int32_t)cr_at;
            r.cr_end = (int32_t)cr_at;
            s.cr_from = (int32_t)cr_from;
            s.ckpt_src = -1;
            RAD_DEBUG("admit %llu: prefix hit of %lld tokens resumes at %lld by a cone replay from %lld (lever PSK-CR)",
                      (unsigned long long)r.id, (long long)h.n_attn_tokens, (long long)cr_at, (long long)cr_from);
        }
    }

    /* A fresh prefill is admitted only when its WHOLE prompt plus one decode position fits
     * beside the whole prompt of every runner and their next-token headroom. The generic
     * admission below only reserves this chunk; without this gate a long prompt can reach 100%
     * and then be preempted at the first decode step, wasting the entire prefill. */
    if (cfg_.prefill_room_gate && r.state != ReqState::Preempted && (int64_t)r.n_computed < (int64_t)r.prompt.size()) {
        int rounds = 0;
        /* tp8 loop D94 lever GPB (bit 8): an eviction gives back only blocks the prefix cache alone holds; where even all of them
         * beside the free ones cannot seat the prompt, the gate refuses below without an evict call -- the same refusal, none of
         * the entries a futile or partial ask would walk or drop (F87: 2,404 such calls of 144 ms in lq308 l2; F78's class).
         * A prompt the empty pool could never hold keeps today's path (ensure_from reports it). */
        const bool gpb = (agr_ & 8) && kv_->can_ever_fit(s.seq_len() + 1) && !fresh_prefill_can_fit(s) && !fresh_prefill_could_fit(s);
        /* tp8 loop D108 lever GUC (bit 16): a group no eviction frees refuses it -> the same refusal below, no entry dropped */
        const bool guc = !gpb && (agr_ & 16) && cfg_.prefix_cache && pc_ && !fresh_prefill_can_fit(s) &&
                         evict_cannot_seat(s, s.seq_len() + 1, fn4::sched_lane_room() > 0);
        if (gpb) ++gpb_n_;
        else if (guc) ++guc_n_[0];
        else if (agr_ & 4) {
            /* qfn-on-ds Q103 lever GEV (bit 4; FINDINGS F80; tp8 loop D92 = COORD 05:06 on the pair's F87): ask for what the
             * prompt is SHORT, not 256 entries a round -- every call walks the LRU from its front past what cannot leave (and may
             * land the whole copy backlog), so 221 rounds of 256 cost 2.2 s where one ask walks once. A call that frees less
             * (entries a live sequence also holds) is asked again for the rest; the same bound in entries as the rounds below,
             * the LRU order unchanged. */
            int64_t asked = 0;
            const int64_t cap = (int64_t)kEvictRounds * kEvictBlocks;
            while (!fresh_prefill_can_fit(s) && asked < cap && rounds < kEvictRounds && cfg_.prefix_cache && pc_) {
                const int64_t want = std::min<int64_t>(std::max<int64_t>(fresh_prefill_short_entries(s), 1), cap - asked);
                asked += want;
                ++rounds;
                if (pc_evict(kEvGate, want) <= 0) break;
            }
        } else {
            while (!fresh_prefill_can_fit(s) && rounds < kEvictRounds &&
                   cfg_.prefix_cache && pc_ && pc_evict(kEvGate, kEvictBlocks) > 0)
                ++rounds;
        }
        if (!fresh_prefill_can_fit(s)) {
            /* A prompt the empty pool cannot hold must not starve the queue: it fails below
             * (spec §17) like the preempted path, rather than waiting forever. */
            if (!kv_->can_ever_fit(s.seq_len() + 1))
                ;   /* fall through: ensure_from() reports the shortfall */
            else {
                room_why_note(s, s.seq_len() + 1, true);   /* tp8 loop D109: why, as the test above saw it (reads only) */
                /* lever PSK-CR: a replay's adopted blocks go back (its start may be 0, where a later attempt would
                 * look the hit up again over them) */
                if (r.cr_end > 0) undo_hit(s);
                return kAdmitWait;
            }
        }
    }

    int64_t target = s.seq_len();
    int64_t ckpt = -1;
    int64_t want;
    bool bp_take = false;   /* lever DST: sched_bypass_total took it (bypass_piece) */
    bool noa_take = false;  /* lever NOA: D's piece over the shared budget (noa_room) */
    /* lever PSK design 2: this admission's targets, on every admission path (default chunking, sched_bi_chunk's
     * bi_chunk_plan, the bypass's alone pieces); the chunking itself is the path's own */
    psk_latch(s);
    if (r.embed) {
        /* The whole input or nothing this step (Request::embed): the next step starts with a
         * whole budget, and add_locked refused an input no budget holds. Not through plan_chunk,
         * whose checkpoint splits would cut every input longer than the interval short, and an
         * input that can only run whole would then never be admitted, nor anything queued behind
         * it. An embedding input is never resumed, so it takes no checkpoint. */
        const int64_t rest = target - (int64_t)r.n_computed;
        want = rest <= budget ? rest : 0;
    } else if (whole_max > 0) {
        /* lever DST, sched_short_bypass on a held step: the uncached rest runs as ONE piece, and only where that is the piece
         * an idle engine plans from here (alone's span rule as bi_chunk_plan applies it, the interval, the tail
         * checkpoint), so the request's rows are cut exactly as alone; otherwise it waits for an ordinary admission. */
        const int64_t rest = target - (int64_t)r.n_computed;
        want = 0;
        if (bypass_total_ > 0) {
            /* sched_bypass_total: any rest up to the total, run piece by piece from here (bypass_piece); turned away when
             * longer, or when its first alone piece is over N and only option D may cut it */
            if (rest > bypass_total_) {
                s.bypass_no = true;
            } else {
                want = bypass_piece(s, r, target, budget, &ckpt);
                bp_take = want > 0;                        /* bypass_run once the admission succeeds */
                if (want < 0) s.bypass_no = true;          /* its first alone piece never fits a held step */
                if (want < 0) want = 0;
            }
        } else if (rest > whole_max) {
            s.bypass_no = true;
        } else {
            const bool keep = span_now_;
            span_now_ = alone_spans(r, target);
            int64_t ck = -1;
            const int64_t alone = plan_chunk(r.n_computed, chunk_end(r, target), cfg_.max_tok, &ck, r.checkpoint_at, &r);
            span_now_ = keep;
            if (alone != rest) s.bypass_no = true;
            else if (rest <= budget) { want = rest; ckpt = ck; }
        }
        if (s.bypass_no) ++n_bypass_refused_;
    } else if (bi_chunk_) {
        want = bi_chunk_plan(s, r, target, budget, &ckpt, reserve > 0);   /* lever BI: the whole chunk or none */
        /* lever NOA: D turned it away beside another prefill -> D's own piece (alone's whole, else its largest grid cut
         * >= 128 rows a side) at the step's max_tok room; nothing fits beside the step's first prefill and decode rows
         * alone (no other NOA piece took room) -> it waits, marked for a displacement step; else the step is just full */
        if (want <= 0 && nroom > 0) {
            want = bi_chunk_plan(s, r, target, nroom, &ckpt, false);
            if (want > 0) noa_take = true;
            else if (noa_pieces_now_ == 0) { ++noa_n_[4]; s.noa_starved = true; }
        }
    } else {
        /* An admission shares the step the same way: otherwise a cold prompt with requests
         * queued behind it takes every token left. The hit is known by now, so the cap applies
         * to what really has to run. */
        const int64_t cap = busy_cap(r.n_computed, target, budget, reserve, !plan_.e.empty());
        const int64_t end = chunk_end(r, target);
        want = plan_chunk(r.n_computed, end, cap, &ckpt, r.checkpoint_at, &r);
        /* A run read both ways (bidi_fit) the share cannot hold takes the step instead. */
        if (want <= 0 && cap < budget && prog_->encoder.bidirectional)
            want = plan_chunk(r.n_computed, end, budget, &ckpt, r.checkpoint_at, &r);
        else if (cap < budget && want > 0)
            admit_full_ = plan_chunk(r.n_computed, end, budget, nullptr, r.checkpoint_at, &r);
    }
    /* lever PSK-CR: no chunk crosses a replay's end (chunk_end already stops them there; a guard) */
    if (r.cr_end > r.n_computed && r.n_computed + want > r.cr_end) want = r.cr_end - r.n_computed;
    int rc = RAD_OK;
    StepEntry bt_x;   /* VRAM audit 26.11. lever SBT: the admission's prompt row, asked of the block tables' rule */
    if (want > 0 && bt_gate()) bt_x = bt_probe(r, r.n_computed, want);   /* lever PSG asks it too (dev1129 KVS) */
    if (want <= 0)                                          rc = RAD_E_FULL;
    else if (s.card < 0 && free_cards_.empty())             rc = RAD_E_FULL;
    else if (bt_gate() && !bt_prefill_fits(&bt_x)) {   /* a full step's refusal (lever SBT's rule, or lever PSG's guard) */
        rc = RAD_E_FULL;
        if (kvram_psg_tokens() > 0 && !psg_fits(plan_, &bt_x)) ++psg_n_[1];
        else ++bt_n_[3];
    }
    else {
        /* The cache gives way to a new request as it does to a running one; with nothing
         * running, no other path would reclaim from it and the request would wait forever. */
        int rounds = 0;
        while (kv_->ensure_from(r.id, r.n_computed + want, r.n_computed) < 0) {
            if (++rounds > kEvictRounds || !cfg_.prefix_cache || pc_evict(kEvEnsure, kEvictBlocks) <= 0) {
                rc = RAD_E_NOMEM;
                break;
            }
        }
    }
    if (rc < 0) {
        /* A hit that resumes from a snapshot is not kept across a failed attempt. The slot is
         * named by id only, and until the first step restores from it the cache may retire it
         * and reuse it for another sequence, so a later attempt would restore someone else's
         * recurrent state. Giving the hit back costs a lookup. An attention-only hit holds only
         * refcounted blocks and is kept. */
        if (s.ckpt_src >= 0 || r.cr_end > 0) undo_hit(s);   /* lever PSK-CR: a replay is not kept across a failed attempt */
        if (bp_take) { s.bi_beg = s.bi_end = 0; s.bi_ckpt = -1; }   /* lever DST: the piece bypass_piece cut is not run */
        /* What the restore brought back stays for the next attempt (IPrefixCache::hold). */
        if (cfg_.prefix_cache) pc_->hold(r);
        return rc;
    }

    /* Counted once per admission, here, where it is known to have happened. */
    if (s.hit_owed) {
        m_.prompt_tokens += (int64_t)r.prompt.size();
        if (cfg_.prefix_cache) {
            m_.attn_cached_tokens += s.hit_attn;
            m_.linear_cached_tokens += r.n_cached;
            if (s.hit_attn > r.n_cached) m_.hit_cut_tokens += s.hit_attn - r.n_cached;
            if (s.restore_cut) ++m_.prefix_restore_cuts;
            switch (s.hit_cut) {
                case SchedReq::HitCut::NoSnapshot: ++m_.hit_cut_no_snapshot; break;
                case SchedReq::HitCut::Window:     ++m_.hit_cut_window;      break;
                case SchedReq::HitCut::Adopt:      ++m_.hit_cut_adopt;       break;
                case SchedReq::HitCut::ResumedBelow: ++m_.hit_cut_resumed_below; break;
                case SchedReq::HitCut::None:       break;
            }
            /* lever PSK design 2: a planned request's hit that resumed below its attention match (at the deepest
             * snapshot under it, the anchor below; 0 when none); lever PSK-CR: a replayed hit is counted as such */
            if (r.cr_end > 0) {
                ++m_.psk_cr_hits;
                m_.psk_cr_rows += r.cr_end - s.cr_from;
                m_.psk_cr_resume_tokens += r.cr_end;
            } else if (s.psk_k > 0 && s.hit_attn > r.n_cached) {
                ++m_.psk_fallback_resumes;
                m_.psk_fallback_tokens += s.hit_attn - r.n_cached;
            }
        }
        if (s.psk_k > 0) ++m_.psk_latched;
        if (s.psk_k > 0 && psk_mode_ == 4) ++(s.psk_tail_only ? m_.psk_tail_only : m_.psk_tail_only_refused);
        s.hit_owed = false;
    }

    if (s.card < 0) { s.card = free_cards_.back(); free_cards_.pop_back(); }
    r.state = ReqState::Running;
    /* tp8 loop P84 (log only): its uncached rest at its first admission, the rows a bypass would have had to seat */
    if (!s.admitted_us && s.lst.p84_rest < 0)
        s.lst.p84_rest = (int32_t)std::min<int64_t>(INT32_MAX, std::max<int64_t>(0, target - (int64_t)r.n_computed));
    if (!s.admitted_us) s.admitted_us = mono_us();   /* first admission; a re-admit after
                                                     * preemption keeps the original stamp */
    s.preempted_us = 0;
    s.running = true;
    server::sink_admitted(r.sink);
    server::sink_prompt_progress(r.sink, r.n_computed, (int32_t)r.prompt.size(), r.n_cached);
    s.sched_tokens = (int32_t)want;
    /* lever PSK design 2: whichever path planned the chunk (default, bi_chunk_plan, the bypass), its snapshot is kept at
     * a target only (a no-op unlatched); here, once the admission happened */
    psk_ckpt(s, target, &ckpt);
    s.pending_ckpt = ckpt;
    s.bypass_run = bp_take;
    /* lever NOA: counted where the admission happened; a request that runs a piece is no longer starved */
    if (noa_take) { ++noa_n_[0]; ++noa_n_[1]; noa_n_[2] += want; ++noa_pieces_now_; }
    s.noa_starved = false;
    s.noa_displaced = false;
    ++m_.admitted;
    return RAD_OK;
}

void Scheduler::undo_hit(SchedReq& s) {
    Request& r = *s.req;
    /* preempt(), not free_sequence(): the sequence stays known to the manager at zero tokens,
     * where a fresh attempt starts. */
    if (kv_->has_sequence(r.id)) kv_->preempt(r.id);
    r.n_computed = 0;
    r.n_cached = 0;
    r.cr_end = 0;
    s.cr_from = 0;
    s.ckpt_src = -1;
    rbh_release(s);   /* tp8 loop P77 */
    s.hit_attn = 0;
}

/* Whether a preempted request can be admitted without becoming the next victim. The first
 * requirement is the whole recompute's blocks. The second is the blocks every running sequence
 * still needs: a prefill must be able to finish its prompt, and every runner keeps one block
 * past that. Counting only the next token admits this recompute against the loan those remaining
 * chunks still need; the next ensure then fails and preempt_back() resets that prefill to zero,
 * which is the loop. */
bool Scheduler::preempted_can_prefill(const SchedReq& s) const { return preempted_can_prefill(s, fn4::sched_lane_room() > 0); }

bool Scheduler::preempted_can_prefill(const SchedReq& s, bool all_lanes) const {
    const Request& r = *s.req;
    std::vector<const SchedReq*> run;
    room_runners(&run, all_lanes);
    /* tp8 loop P57 (lever PRD): a request that replays its output waits for room for all of it, as the recompute of prompt ++
     * output does (rp_left 0 otherwise) */
    const int64_t target = s.seq_len() + s.rp_left();
    /* What the recompute adopts from the cache (its own prefix, published at the preemption) needs
     * no new block. */
    const uint64_t pch0 = hn_ns();   /* tp8 loop D110 */
    const int64_t hit = (cfg_.prefix_cache && pc_) ? pc_->lookup(r, nullptr, nullptr).n_attn_tokens : 0;
    if (cfg_.prefix_cache && pc_) pch_add(kPchLkWait, pch0);
    /* tp8 loop D109: the hit this test counted, for room_why_note (a second lookup would touch the LRU and count stats again) */
    why_hit_id_ = r.id;
    why_hit_ = hit;

    for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
        const KVGeom::G& gg = kvgeom_.g[g];
        /* FULL groups grow with the prompt. WINDOW/RING recycle past their window, so counting
         * ceil(prompt / block) against them keeps every long QSA (DS41) prompt out for good.
         * A group the manager gives no blocks (the sentinel at index 0) asks nothing. */
        if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0) continue;
        int64_t need = (target + gg.block_size - 1) / gg.block_size -
                       (int64_t)kv_->block_table(r.id, (int32_t)g).size() - hit / gg.block_size;
        if (need < 0) need = 0;
        for (const SchedReq* rp : run) {
            const SchedReq& rs = *rp;
            if (!rs.req) continue;
            const Request& rr = *rs.req;
            int64_t goal = rr.n_computed + 1;
            if (rr.n_computed < (int64_t)rr.prompt.size())
                goal = std::max(goal, (int64_t)rr.prompt.size());
            const int64_t rows = (goal + gg.block_size - 1) / gg.block_size;
            const int64_t held = (int64_t)kv_->block_table(rr.id, (int32_t)g).size();
            if (rows > held) need += rows - held;
            need += 1;                       /* one block past that, so the next step is not the victim */
        }
        if (need > kv_->available_blocks((int32_t)g)) return false;
    }

    /* Stateful groups: the recompute needs its state slots back, and every running sequence must
     * keep the slot it already holds. A sequence the manager does not know is not a refusal:
     * admit_one adds it, and can_grow on a missing id is false forever. */
    if (kv_->has_sequence(r.id) && !kv_->can_grow(r.id, target)) return false;
    for (const SchedReq* rp : run)
        if (rp->req && !kv_->can_grow(rp->req->id, rp->req->n_computed + 1)) return false;
    return true;
}

/* Whether a FRESH prefill may start: the whole prompt plus one decode position has to fit in
 * every FULL paged group, with one block past that for every running sequence. WINDOW/RING
 * recycle; counting the whole prompt against them livelocks long DS41 chats in Waiting.
 * The old admission only checked the first chunk; the pool could then refuse at 100% and
 * preempt_back() would hand back the entire prefill's KV, forcing the request to start again
 * at zero. */
/* qfn-on-ds Q103 lever GEV (RADIANCE_SCHED_ADMIT_GATE bit 4; FINDINGS F80; tp8 loop D92): the prefix-cache ENTRIES the room gate
 * is short for `s` -- fresh_prefill_can_fit's full-group count past the available blocks (the same runners: every lane's under fn4
 * sched_lane_room 1, tp8 loop D56 / D88), in entries (an entry holds lcm / B blocks of a cached group with B-token blocks, as
 * trim_prefix_cache counts), the most any full group is short; 0 when the full groups fit (the stateful groups' slots are no
 * eviction's business). */
int64_t Scheduler::fresh_prefill_short_entries(const SchedReq& s) const {
    if (!pc_) return 0;
    const Request& r = *s.req;
    std::vector<const SchedReq*> run;
    room_runners(&run, fn4::sched_lane_room() > 0);
    const int64_t target = s.seq_len() + 1;
    int64_t entry = 0;
    for (int32_t g : pc_->cached_groups()) {
        const int64_t bs = kvgeom_.g[(size_t)g].block_size;
        if (bs > 0) entry = entry > 0 ? std::lcm(entry, bs) : bs;
    }
    if (pc_->entry_tokens() > 0) entry = pc_->entry_tokens();   /* tp8 loop D110 (lever PCE): the cache's own entry (= the lcm unset) */
    int64_t short_by = 0;
    for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
        const KVGeom::G& gg = kvgeom_.g[g];
        if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0 || gg.block_size <= 0) continue;
        int64_t need = (target + gg.block_size - 1) / gg.block_size -
                       (int64_t)kv_->block_table(r.id, (int32_t)g).size();
        if (need < 0) need = 0;
        for (const SchedReq* rp : run) {
            const SchedReq& rs = *rp;
            if (!rs.req) continue;
            const Request& rr = *rs.req;
            int64_t goal = rr.n_computed + 1;
            if (rr.n_computed < (int64_t)rr.prompt.size())
                goal = std::max(goal, (int64_t)rr.prompt.size());
            const int64_t rows = (goal + gg.block_size - 1) / gg.block_size;
            const int64_t held = (int64_t)kv_->block_table(rr.id, (int32_t)g).size();
            if (rows > held) need += rows - held;
            need += 1;
        }
        const int64_t blocks = need - kv_->available_blocks((int32_t)g);
        const int64_t per = std::max<int64_t>(entry > 0 ? entry / gg.block_size : 1, 1);
        if (blocks > 0) short_by = std::max(short_by, (blocks + per - 1) / per);
    }
    return short_by;
}

bool Scheduler::fresh_prefill_can_fit(const SchedReq& s) const {
    const Request& r = *s.req;
    std::vector<const SchedReq*> run;
    room_runners(&run, fn4::sched_lane_room() > 0);
    const int64_t target = s.seq_len() + 1;             /* prompt + one decode token */

    for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
        const KVGeom::G& gg = kvgeom_.g[g];
        if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0) continue;
        int64_t need = (target + gg.block_size - 1) / gg.block_size -
                       (int64_t)kv_->block_table(r.id, (int32_t)g).size();
        if (need < 0) need = 0;
        for (const SchedReq* rp : run) {
            const SchedReq& rs = *rp;
            if (!rs.req) continue;
            const Request& rr = *rs.req;
            int64_t goal = rr.n_computed + 1;
            if (rr.n_computed < (int64_t)rr.prompt.size())
                goal = std::max(goal, (int64_t)rr.prompt.size());
            const int64_t rows = (goal + gg.block_size - 1) / gg.block_size;
            const int64_t held = (int64_t)kv_->block_table(rr.id, (int32_t)g).size();
            if (rows > held) need += rows - held;
            need += 1;                       /* one block past that for the running sequence */
        }
        if (need > kv_->available_blocks((int32_t)g)) return false;
    }

    /* Stateful groups: the fresh prefill needs slots for its whole prompt plus the decode
     * position, and every running sequence must keep the slot it already holds. */
    if (kv_->has_sequence(r.id) && !kv_->can_grow(r.id, target)) return false;
    for (const SchedReq* rp : run)
        if (rp->req && !kv_->can_grow(rp->req->id, rp->req->n_computed + 1)) return false;
    return true;
}

/* tp8 loop D94 lever GPB: fresh_prefill_can_fit's count with the blocks only the prefix cache holds as room, group by group. An
 * eviction releases the cache's reference on entries no live sequence shares, so it frees at most those blocks: false here means
 * the gate's evictions could not seat the prompt now and it would be refused after them. Unknown counts (-1): no bound. */
bool Scheduler::fresh_prefill_could_fit(const SchedReq& s) const {
    const Request& r = *s.req;
    std::vector<const SchedReq*> run;
    room_runners(&run, fn4::sched_lane_room() > 0);
    const int64_t target = s.seq_len() + 1;
    for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
        const KVGeom::G& gg = kvgeom_.g[g];
        if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0) continue;
        const int64_t co = kv_->cache_only_blocks((int32_t)g);
        if (co < 0) return true;
        int64_t need = (target + gg.block_size - 1) / gg.block_size - (int64_t)kv_->block_table(r.id, (int32_t)g).size();
        if (need < 0) need = 0;
        for (const SchedReq* rp : run) {
            const SchedReq& rs = *rp;
            if (!rs.req) continue;
            const Request& rr = *rs.req;
            int64_t goal = rr.n_computed + 1;
            if (rr.n_computed < (int64_t)rr.prompt.size())
                goal = std::max(goal, (int64_t)rr.prompt.size());
            const int64_t rows = (goal + gg.block_size - 1) / gg.block_size;
            const int64_t held = (int64_t)kv_->block_table(rr.id, (int32_t)g).size();
            if (rows > held) need += rows - held;
            need += 1;
        }
        if (need > kv_->available_blocks((int32_t)g) + co) return false;
    }
    /* fresh_prefill_can_fit's can_grow checks are left to the gate: they count paged blocks an eviction may free */
    return true;
}

/* tp8 loop D108 lever GUC (RADIANCE_SCHED_ADMIT_GATE bit 16): whether a group no eviction frees refuses `s`'s growth to `target`
 * or a runner's next token -- the can_grow tests of fresh_prefill_can_fit / preempted_can_prefill over every group but the prefix
 * cache's cached ones (a window's blocks, a state slot). True: those tests stay false whatever the cache gives back, so an evict
 * call there frees entries for nothing (lq319: the room gate's 256 rounds of ONE entry a prompt, 'gate 512/512/313.59 ms'). */
bool Scheduler::evict_cannot_seat(const SchedReq& s, int64_t target, bool all_lanes) const {
    if (!pc_ || !s.req) return false;
    const std::vector<int32_t>& cached = pc_->cached_groups();
    const Request& r = *s.req;
    if (kv_->has_sequence(r.id) && !kv_->can_grow_except(r.id, target, cached)) return true;
    std::vector<const SchedReq*> run;
    room_runners(&run, all_lanes);
    for (const SchedReq* rp : run)
        if (rp->req && !kv_->can_grow_except(rp->req->id, rp->req->n_computed + 1, cached)) return true;
    return false;
}

/* tp8 loop D109: the KV group's name for the lines (the program's declare; "?" past it) */
const char* Scheduler::kv_group_name(int g) const {
    if (!prog_ || g < 0 || (size_t)g >= prog_->kv_groups.size()) return "?";
    const std::string& n = prog_->kv_groups[(size_t)g].name;
    return n.empty() ? "(none)" : n.c_str();
}

/* tp8 loop D109: the first group whose can_grow test alone refuses `id`'s growth to n (every other group skipped through
 * can_grow_except); -1 when none does by itself */
int Scheduler::room_why_group(uint64_t id, int64_t n) const {
    const int G = (int)kvgeom_.g.size();
    std::vector<int32_t> skip;
    skip.reserve((size_t)G);
    for (int g = 0; g < G; ++g) {
        skip.clear();
        for (int o = 0; o < G; ++o) if (o != g) skip.push_back(o);
        if (!kv_->can_grow_except(id, n, skip)) return g;
    }
    return -1;
}

/* tp8 loop D109: who holds group g's slots (stateful) or blocks (a paged window): the runners every lane holds the pool for,
 * the other requests the lanes know -- waiting (waiting, preempted, held) or closed with their free deferred (pending_free /
 * reap_pending: a step issued ahead or the drafter's snapshot still names them) --, the rest no lane's request holds. Reads only. */
void Scheduler::room_why_census(int g, const std::vector<const SchedReq*>& run_all) {
    if (g < 0 || g >= kWhyGroups || (size_t)g >= kvgeom_.g.size()) return;
    RoomWhyCensus& c = why_.census[g];
    const int64_t now = mono_us();
    if (c.total >= 0 && now - c.at_us < 2000000) return;
    const KVGeom::G& gg = kvgeom_.g[(size_t)g];
    RoomWhyCensus n;
    n.at_us = now;
    if (gg.paged) {
        n.total = kv_->total_blocks(g);
        n.held = kv_->held_blocks(g);
    } else {
        int64_t fr = -1;
        n.total = kv_->state_slots(g, &fr);
        n.held = n.total >= 0 && fr >= 0 ? n.total - fr : 0;
    }
    auto holds = [&](uint64_t id) -> int64_t {
        if (gg.paged) return (int64_t)kv_->block_table(id, g).size();
        return kv_->state_slot(id, g) >= 0 ? 1 : 0;
    };
    std::vector<uint64_t> ids;
    ids.reserve(run_all.size());
    for (const SchedReq* rp : run_all)
        if (rp && rp->req) { ids.push_back(rp->req->id); n.by_run += holds(rp->req->id); ++n.n_run; }
    auto queued = [&](const Scheduler& L) {
        for (const auto& up : L.reqs_) {
            if (!up || !up->req) continue;
            const uint64_t id = up->req->id;
            if (std::find(ids.begin(), ids.end(), id) != ids.end()) continue;
            ids.push_back(id);
            if (!kv_->has_sequence(id)) continue;
            const ReqState st = up->req->state;
            if (up->pending_free || up->reap_pending || st == ReqState::Finished || st == ReqState::Failed ||
                st == ReqState::Cancelled) {
                n.by_closed += holds(id);
                ++n.n_closed;
            } else {
                n.by_queued += holds(id);
                ++n.n_queued;
            }
        }
    };
    queued(*this);
    if (lanes_ && n_lanes_ > 1)
        for (int l = 0; l < lanes_->n(); ++l)
            if (const Scheduler* o = lanes_->lane(l); o && o != this) queued(*o);
    n.kv_seqs = kv_->sequences();
    c = n;
}

/* tp8 loop D109: counts WHY `s` was sent back -- fresh_prefill_can_fit's (fresh) / preempted_can_prefill's tests again, in their
 * order, stopping at the first that fails; `target` is the test's own (prompt + 1 / prompt + replay). Reads only. */
void Scheduler::room_why_note(const SchedReq& s, int64_t target, bool fresh) {
    if (!why_on_ || !s.req || !kv_) return;
    const Request& r = *s.req;
    const int k = fresh ? 0 : 1;
    std::vector<const SchedReq*> run;
    room_runners(&run, fn4::sched_lane_room() > 0);
    auto count = [&](int why, int g) {
        ++why_.n[k][why];
        ++why_.g[k][why][g < 0 ? kWhyGroups - 1 : std::min(g, kWhyGroups - 1)];   /* -1 (none by itself): the last */
    };
    /* the FULL groups, as the tests count them (the preempted one minus the hit its own test's lookup found: no second lookup --
     * PrefixCache::lookup touches the LRU and counts hit / EGN stats) */
    const int64_t hit = !fresh && why_hit_id_ == r.id ? why_hit_ : 0;
    for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
        const KVGeom::G& gg = kvgeom_.g[g];
        if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0 || gg.block_size <= 0) continue;
        int64_t own = (target + gg.block_size - 1) / gg.block_size - (int64_t)kv_->block_table(r.id, (int32_t)g).size() -
                      hit / gg.block_size;
        if (own < 0) own = 0;
        int64_t rests = 0, ones = 0;
        for (const SchedReq* rp : run) {
            if (!rp->req) continue;
            const Request& rr = *rp->req;
            int64_t goal = rr.n_computed + 1;
            if (rr.n_computed < (int64_t)rr.prompt.size()) goal = std::max(goal, (int64_t)rr.prompt.size());
            const int64_t rows = (goal + gg.block_size - 1) / gg.block_size;
            const int64_t held = (int64_t)kv_->block_table(rr.id, (int32_t)g).size();
            if (rows > held) rests += rows - held;
            ++ones;
        }
        const int64_t room = kv_->available_blocks((int32_t)g);
        if (own + rests + ones > room) {
            count(own + ones <= room ? kWhyRests : kWhyFull, (int)g);
            why_.own_tok[k] += (double)own * gg.block_size;
            why_.rest_tok[k] += (double)(rests + ones) * gg.block_size;
            why_.room_tok[k] += (double)room * gg.block_size;
            return;
        }
    }
    auto kind_of = [&](int g, int win, int slot, int full) {
        if (g < 0) return full;
        const KVGeom::G& gg = kvgeom_.g[(size_t)g];
        if (!gg.paged) return slot;
        return gg.kind == RAD_KV_FULL ? full : win;
    };
    std::vector<const SchedReq*> all;
    auto census_for = [&](int why, int g) {
        if (why == kWhyOwnWin || why == kWhyOwnSlot || why == kWhyRunWin || why == kWhyRunSlot) {
            if (all.empty()) room_runners(&all, true);
            room_why_census(g, all);
        }
    };
    if (kv_->has_sequence(r.id) && !kv_->can_grow(r.id, target)) {
        const int g = room_why_group(r.id, target);
        const int why = kind_of(g, kWhyOwnWin, kWhyOwnSlot, kWhyOwnFull);
        count(why, g);
        census_for(why, g);
        return;
    }
    for (const SchedReq* rp : run)
        if (rp->req && !kv_->can_grow(rp->req->id, rp->req->n_computed + 1)) {
            const int g = room_why_group(rp->req->id, rp->req->n_computed + 1);
            const int why = kind_of(g, kWhyRunWin, kWhyRunSlot, kWhyRunFull);
            count(why, g);
            census_for(why, g);
            return;
        }
    count(kWhyNone, kWhyGroups - 1);
}

/* qfn-on-ds Q92 lever AGR (RADIANCE_SCHED_ADMIT_GATE bit 1): fresh_prefill_can_fit's count before anything is restored or
 * evicted. The prompt's blocks the pool already holds (the lookup stops at the first block off the card) are its own; a
 * restore only moves free blocks under the rest of its prefix, so it changes nothing in this count. The blocks only the
 * prefix cache holds (refcount one: IPrefixCache::held_tokens) count as room, as the gate's evict rounds could give them
 * back -- an over-count where they are this prompt's own resident blocks, which only lets a prompt on to today's gate. */
bool Scheduler::fresh_prefill_room_early(const SchedReq& s) const {
    const uint64_t pch0 = hn_ns();   /* tp8 loop D110 */
    const int64_t resident = cfg_.prefix_cache && pc_ ? pc_->lookup(*s.req, nullptr, nullptr).n_attn_tokens : 0;
    if (cfg_.prefix_cache && pc_) pch_add(kPchLkRoom, pch0);
    return fresh_prefill_room_count(s, resident);
}

/* the count itself, with the prompt's resident tokens given (tp8 loop P94: lever SRB's seat valve passes its probe's, which walks
 * the cache without a lookup's effects) */
bool Scheduler::fresh_prefill_room_count(const SchedReq& s, int64_t resident) const {
    const Request& r = *s.req;
    const int64_t target = s.seq_len() + 1;             /* prompt + one decode token */
    const int64_t lendable = cfg_.prefix_cache && pc_ ? std::max<int64_t>(0, pc_->held_tokens()) : 0;
    /* tp8 loop D88 (the pair): the same runners as fresh_prefill_can_fit's count -- every lane's under fn4 sched_lane_room 1
     * (D56: the lanes share one pool), this lane's at 0 -- so the early count refuses only where the gate after its evict
     * rounds would refuse too */
    std::vector<const SchedReq*> run;
    room_runners(&run, fn4::sched_lane_room() > 0);
    for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
        const KVGeom::G& gg = kvgeom_.g[g];
        if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0) continue;
        int64_t need = (target + gg.block_size - 1) / gg.block_size -
                       (int64_t)kv_->block_table(r.id, (int32_t)g).size() - resident / gg.block_size;
        if (need < 0) need = 0;
        for (const SchedReq* rp : run) {
            const SchedReq& rs = *rp;
            if (!rs.req) continue;
            const Request& rr = *rs.req;
            int64_t goal = rr.n_computed + 1;
            if (rr.n_computed < (int64_t)rr.prompt.size())
                goal = std::max(goal, (int64_t)rr.prompt.size());
            const int64_t rows = (goal + gg.block_size - 1) / gg.block_size;
            const int64_t held = (int64_t)kv_->block_table(rr.id, (int32_t)g).size();
            if (rows > held) need += rows - held;
            need += 1;
        }
        if (need > kv_->available_blocks((int32_t)g) + lendable / gg.block_size) return false;
    }
    return true;
}

/* qfn-on-ds Q92: every pc_->evict the scheduler makes, counted by call site into the step-host note when it is on */
int64_t Scheduler::pc_evict(int site, int64_t n) {
    pc_->note_evict_site(site + 1);   /* tp8 loop P82: the accounting's ghosts name the site (off: nothing recorded) */
    struct SiteOff { IPrefixCache* p; ~SiteOff() { p->note_evict_site(0); } } site_off{ pc_ };
    if (!hn_on_) {   /* tp8 loop D88: the run's counts (admit_counts) whatever the note */
        const uint64_t t0 = hn_ns();   /* tp8 loop P82: + the ms (admit_counts) */
        const int64_t got = pc_->evict(n);
        ++adm_.ev_n[site];
        if (got > 0) adm_.ev_got[site] += got;
        adm_.ev_ms[site] += (double)(hn_ns() - t0) / 1e6;
        return got;
    }
    const uint64_t t0 = hn_ns();
    const int64_t got = pc_->evict(n);
    ++adm_.ev_n[site];
    if (got > 0) adm_.ev_got[site] += got;
    adm_.ev_ms[site] += (double)(hn_ns() - t0) / 1e6;   /* tp8 loop P82 */
    ++hn_.ev_n[site];
    hn_.ev_ms[site] += (double)(hn_ns() - t0) / 1e6;
    if (got > 0) hn_.ev_got[site] += got;
    return got;
}

bool Scheduler::preempt_wait_overdue(const SchedReq& s) const {
    if (!s.req || s.req->state != ReqState::Preempted) return false;
    /* 0 means fall back on the next step; a timed request must have been preempted before. */
    if (s.preempted_us <= 0) return false;
    if (cfg_.preempt_wait_ms == 0) return true;
    const int64_t waited_ms = (mono_us() - s.preempted_us) / 1000;
    return waited_ms >= cfg_.preempt_wait_ms;
}

/* ------------------------------------------------------------------ tp8 loop P44: shortest remaining prompt first */
/* fn4 sched_srf (upstream 67cf57b8, 'concurrent prefills with nothing decoding take the span one at a time'). A running request
 * counts by the rows of its prompt left to PLAN: its committed rows, the rows lent to other lanes and not committed (SchedReq::lent),
 * and -- another lane's, read under the lanes' lock -- a chunk of its own in that lane's step in flight; one whose rows are all
 * planned (its first token in flight) is no candidate. A decode row (committed past its prompt) turns the rule off. */
void Scheduler::srf_scan(bool planning, bool waiting, SrfPick& pk) const {
    auto pick = [&](int32_t slot, int64_t left, uint64_t id, bool w) {
        if (pk.slot < 0 || left < pk.left || (left == pk.left && id < pk.id)) {
            pk.lane = lane_;
            pk.slot = slot;
            pk.left = left;
            pk.id = id;
            pk.waiting = w;
        }
    };
    auto one = [&](int32_t slot, bool in_running) {
        if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) return;
        const SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req || !s.running) return;
        const Request& r = *s.req;
        const int64_t tg = s.seq_len();
        /* the planning lane's running_ is bumped past its lent rows (lane_plan_begin) */
        const int64_t done = planning && in_running && lanes_ && s.lent > 0 ? r.n_computed - s.lent : r.n_computed;
        if (done >= (int64_t)r.prompt.size() && done + 1 >= tg) {
            pk.dec = true;
            return;
        }
        int64_t planned = done + s.lent;
        if (!planning) {
            if (step_open_ && s.entry >= 0 && (size_t)s.entry < plan_.e.size() && plan_.e[(size_t)s.entry].seq == r.id)
                planned += plan_.e[(size_t)s.entry].n_tokens;
            if (next_open_ && s.entry_next >= 0 && (size_t)s.entry_next < plan_next_.e.size() &&
                plan_next_.e[(size_t)s.entry_next].seq == r.id && plan_next_.e[(size_t)s.entry_next].is_prefill)
                planned += plan_next_.e[(size_t)s.entry_next].n_tokens;
        }
        const int64_t left = tg - planned;
        if (left <= 0) return;
        if (s.srf_kv) {
            ++pk.kv;
            return;
        }
        pick(slot, left, r.id, false);
    };
    for (int32_t slot : running_) one(slot, true);
    if (planning)
        for (int32_t slot : lane_out_) one(slot, false);
    /* sched_srf 2: a waiting prompt (fresh: no preempted recompute, no media / embedding) by its whole prompt, where this
     * scheduler has a card and a row for it */
    if (waiting && !free_cards_.empty() && (int64_t)running_.size() < cfg_.max_seqs)
        for (int32_t slot : waiting_) {
            if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) continue;
            const SchedReq& s = *reqs_[(size_t)slot];
            if (!s.req || s.req->state == ReqState::Preempted || s.req->media || s.req->embed) continue;
            if (s.srf_kv) {
                ++pk.kv;
                continue;
            }
            /* tp8 loop D57: a prompt the D55b hold keeps out cannot be admitted -- choosing it would make every running prompt
             * (the sibling it waits for among them) sit out until the hold's bound; the running one computes the head instead */
            if ((d57_ & 1) && pub_hold_us_ > 0 && pub_holds(s, false)) continue;
            pick(slot, (int64_t)s.req->prompt.size(), s.req->id, true);
        }
}

void Scheduler::srf_choose(bool after_finish) {
    srf_on_ = false;
    srf_slot_ = -1;
    srf_away_ = false;
    srf_hold_ = false;
    srf_wslot_ = -1;
    if (srf_now_ <= 0 || cfg_.prefill_span <= 1) return;
    if (lanes_ && (lanes_->is_bg(lane_) || lanes_->relay_bg(lane_))) return;   /* a BG lane holds no prompt of its own */
    SrfPick pk;
    srf_scan(true, false, pk);
    if (pk.dec) return;   /* a decode row here: today's plan (upstream: steps are shared as soon as anyone decodes) */
    bool cross = false;
    if (srf_now_ >= 2 && lanes_ && n_lanes_ > 1 && lanes_->merged_to() < 0) {
        /* every decode lane's running prompts and waiting prompts: the fewest rows left first */
        SrfPick all;
        srf_scan(true, true, all);
        for (int l = 0; l < lanes_->n(); ++l) {
            const Scheduler* o = lanes_->lane(l);
            if (!o || o == this || lanes_->is_bg(l)) continue;
            o->srf_scan(false, true, all);
        }
        if (!all.dec) {
            pk = all;
            cross = true;
        }
    }
    /* sched_srf 1 (upstream): the step after a request finished beside others is planned as today. sched_srf 2 across the lanes
     * keeps the order (a lane's follow-up turn is held unless it is the shortest, as any waiting prompt) */
    if (!cross && after_finish) return;
    srf_n_[kSrfKv] += pk.kv;
    if (pk.slot < 0) return;
    srf_left_ = pk.left;
    srf_id_ = pk.id;
    srf_hold_ = cross;
    /* sched_srf 1 (upstream): a request this step may admit makes it a shared step, as today */
    if (!cross && !waiting_.empty() && !free_cards_.empty() && (int64_t)running_.size() < cfg_.max_seqs) return;
    srf_on_ = true;
    srf_away_ = pk.lane != lane_;
    if (pk.lane != lane_) return;
    if (!pk.waiting) srf_slot_ = pk.slot;
    /* a waiting prompt chosen: admitted into a step of its own -- not beside a piece another lane lent this one (that piece runs
     * alone first; nothing more is lent here while it is the chosen) */
    else if (lanes_->inbox_rows_locked(lane_) == 0) srf_wslot_ = pk.slot;
}

/* ------------------------------------------------------------------ tp8 loop P87: lever SRB on the pair, the fewest rows left first */
/* fn4 sched_bi_srpt (the Qwen line's lever SRB, qfn-on-ds a5eef820 / 6afa33c3 / c6199839, there under BI 5 in one process only; here
 * under BI 3 / 4 on one process or a pipeline's decode lane). Today a plan serves its running prompts first -- the first running
 * prefill's BI chunk takes the step's prefill -- and admits by a FIFO walk that stops at a refused head, so a follow-up turn with a
 * few thousand rows past its cached prefix waits behind every earlier prompt's whole prefill (lq308-agx, QUEUE R87: the <= 8-chunk
 * prompts' TTFT 93 % at the scheduler). Here the step's prefill goes to the prompt with the fewest rows left: a running prefill by
 * the rows to its prompt's end (n_computed is bumped past lent rows on a lane), a fresh waiting prompt (a card free, room in
 * max_seqs, no preempted request waiting) by the rows past the prefix cache's probe (once a request, at most kSrbProbes a plan;
 * unprobed = its whole prompt); ties: a running one, then the lower id. v >= 2: the longest-waiting prompt whose wait for its next
 * chunk reached v ms goes first. A running choice plans first: the running prefills ahead of it sit the plan out (the ones behind may
 * fill what its chunk leaves, as today). A waiting choice is admitted with every running prefill sitting out and the waiting prompts
 * ahead of it keeping their places (srb_holds; the ones behind it may fill what it leaves, as today). Only WHEN a chunk runs changes:
 * each is bi_chunk_plan's / admit_one's from its own request's state (rule A). The rule leaves the plan as today on a BG lane, under
 * the --prefill-interleave hold, under lever DST / CBH / a NOA displacement / sched_srf, in a lone span step, and while a running
 * prefill carries a restore, a cone replay, a decode-form replay or a bypass run. */
void Scheduler::srb_choose(bool hold_prefill) {
    srb_on_ = false;
    srb_wslot_ = -1;
    srb_sit_.clear();
    srb_now_ = fn4::sched_bi_srpt();
    const int v = srb_now_;
    if (v <= 0 || (bi_chunk_ != 3 && bi_chunk_ != 4)) return;
    if (lanes_ && (lanes_->is_bg(lane_) || lanes_->relay_bg(lane_))) return;   /* a BG lane holds no prompt of its own */
    if (hold_prefill || srf_on_ || noa_disp_ || bypass_now_ > 0 || cbh_ms_ > 0 || cbh_on_) return;
    if (cfg_.prefill_span > 1 && span_now_) return;   /* a lone prefill's span step: one prompt by design */
    const int64_t now = srb_clock_ ? srb_clock_() : mono_us();
    const int64_t age_us = v >= 2 ? (int64_t)v * 1000 : 0;
    struct Pick { int32_t slot = -1; bool waiting = false; int64_t left = 0, since = 0; uint64_t id = 0; };
    int probes = 0;
    /* tp8 loop P94 (RADIANCE_SCHED_SRB_SEAT=1): a waiting choice the room gate's early count cannot seat now is set aside and the plan
     * chooses again without it (at most kSeatRounds choices a plan; after that, today's plan). Unset: one round, today's rule. */
    constexpr int kSeatRounds = 3;
    for (int round = 0;; ++round) {
    Pick best, aged;
    auto consider = [&](int32_t slot, bool w, int64_t left, int64_t since, uint64_t id) {
        if (age_us > 0 && now - since >= age_us &&
            (aged.slot < 0 || since < aged.since || (since == aged.since && id < aged.id)))
            aged = Pick{slot, w, left, since, id};
        if (best.slot < 0 || left < best.left ||
            (left == best.left && ((!w && best.waiting) || (w == best.waiting && id < best.id))))
            best = Pick{slot, w, left, since, id};
    };
    int32_t first_pf = -1;   /* today's choice among the running: the first running prefill in running_'s order */
    int n_pf = 0;
    for (int32_t sl : running_) {
        SchedReq& q = *reqs_[(size_t)sl];
        if (!q.req || !q.running) continue;
        const Request& rr = *q.req;
        const int64_t tg = q.seq_len();
        if (!(rr.n_computed < (int64_t)rr.prompt.size() || rr.n_computed + 1 < tg)) continue;   /* decoding */
        if (q.bypass_run || q.ckpt_src >= 0 || q.rbh_pin >= 0 || rr.cr_end > rr.n_computed || q.rp_left() > 0 || rr.embed ||
            rr.media || rr.token_scores)
            return;   /* today's plan */
        if (first_pf < 0) first_pf = sl;
        ++n_pf;
        const int64_t goal = std::max<int64_t>((int64_t)rr.prompt.size(), tg - 1);
        if (q.srb_since_us == 0) q.srb_since_us = now;
        consider(sl, false, std::max<int64_t>(1, goal - rr.n_computed), q.srb_since_us, rr.id);
    }
    bool w_ok = !waiting_.empty() && !free_cards_.empty() && (int64_t)running_.size() < cfg_.max_seqs;
    if (w_ok)
        for (int32_t w : waiting_) {
            const SchedReq& x = *reqs_[(size_t)w];
            if (x.req && x.req->state == ReqState::Preempted) { w_ok = false; break; }
        }
    if (w_ok) {
        for (int32_t w : waiting_) {
            SchedReq& ws = *reqs_[(size_t)w];
            if (!ws.req || ws.req->media || ws.req->embed || ws.req->token_scores) continue;
            if (ctx_limit_ > 0 && ws.seq_len() >= ctx_limit_) continue;
            if (pub_hold_us_ > 0 && pub_holds(ws, false)) continue;   /* the D55b hold keeps it out: it cannot be admitted now */
            if (ws.srb_refused_us != 0 && now - ws.srb_refused_us < kSrbRefuseUs) continue;
            /* tp8 loop P94: set aside as unseatable until a sequence here frees its KV (or kSrbSeatMaxUs) */
            if (srb_seat_ && ws.srb_seat_epoch == kv_free_epoch_ + 1 && now - ws.srb_refused_us < kSrbSeatMaxUs) continue;
            if (ws.srb_est < 0 && pc_ && cfg_.prefix_cache && probes < kSrbProbes) {
                ++probes;
                ++srb_n_[kSrbProbe];
                const uint64_t pch0 = hn_ns();   /* tp8 loop D110 */
                const int64_t hit = pc_->probe(*ws.req);
                pch_add(kPchLkProbe, pch0);
                ws.srb_est = hit >= 0 ? std::max<int64_t>(1, ws.seq_len() - hit) : ws.seq_len();
            }
            const int64_t est = ws.srb_est >= 0 ? ws.srb_est : ws.seq_len();
            if (ws.srb_since_us == 0) ws.srb_since_us = srb_clock_ || ws.arrived_us <= 0 ? now : ws.arrived_us;
            consider(w, true, est, ws.srb_since_us, ws.req->id);
        }
    }
    const Pick p = aged.slot >= 0 ? aged : best;
    if (p.slot < 0) return;
    if (srb_seat_ && p.waiting && !srb_seatable(*reqs_[(size_t)p.slot])) {   /* tp8 loop P94: the pool cannot seat it now */
        SchedReq& ws = *reqs_[(size_t)p.slot];
        ws.srb_refused_us = now;
        ws.srb_seat_epoch = kv_free_epoch_ + 1;
        ++srb_n_[kSrbSeat];
        if (round + 1 < kSeatRounds) continue;
        return;   /* today's plan */
    }
    ++srb_n_[kSrbSteps];
    if (aged.slot >= 0) ++srb_n_[kSrbAged];
    reqs_[(size_t)p.slot]->srb_since_us = 0;   /* it runs now: its wait starts again after */
    if (p.waiting) {
        /* today: the running prefills first, then the queue in its order -- the same choice only with no running prefill and the
         * chosen at the queue's head */
        if (n_pf == 0 && p.slot == waiting_[0]) return;
        srb_on_ = true;
        srb_wslot_ = p.slot;
        for (int32_t sl : running_) {
            const SchedReq& q = *reqs_[(size_t)sl];
            if (!q.req || !q.running) continue;
            const Request& rr = *q.req;
            if (rr.n_computed < (int64_t)rr.prompt.size() || rr.n_computed + 1 < q.seq_len()) srb_sit_.push_back(sl);
        }
        ++srb_n_[kSrbAhead];
        if (n_pf > 0) ++srb_n_[kSrbAdmitAhead];
        srb_wrest_ = p.left;
        srb_waged_ = aged.slot >= 0;
    } else {
        if (p.slot == first_pf) return;   /* today's choice */
        srb_on_ = true;
        for (int32_t sl : running_) {   /* the running prefills ahead of the chosen one sit the plan out */
            if (sl == p.slot) break;
            const SchedReq& q = *reqs_[(size_t)sl];
            if (!q.req || !q.running) continue;
            const Request& rr = *q.req;
            if (rr.n_computed < (int64_t)rr.prompt.size() || rr.n_computed + 1 < q.seq_len()) srb_sit_.push_back(sl);
        }
        ++srb_n_[kSrbAhead];
    }
    if (srb_n_[kSrbSteps] - srb_logged_ >= 2000) {
        srb_logged_ = srb_n_[kSrbSteps];
        RAD_INFO("scheduler%s: fn4 sched_bi_srpt %d (lever SRB, tp8 loop P87): %lld plans chose, %lld not today's choice (%lld waiting "
                 "prompts admitted ahead of a running prefill), %lld by the age bound, %lld prefix probes, %lld choices refused at "
                 "admission, %lld admitted; running prefills sat out %lld plans", lanes_ ? fmt(" (lane %d)", lane_).c_str() : "", v,
                 (long long)srb_n_[kSrbSteps], (long long)srb_n_[kSrbAhead], (long long)srb_n_[kSrbAdmitAhead],
                 (long long)srb_n_[kSrbAged], (long long)srb_n_[kSrbProbe], (long long)srb_n_[kSrbRefused],
                 (long long)srb_n_[kSrbAdmitted], (long long)srb_n_[kSrbOut]);
        if (srb_seat_)
            RAD_INFO("scheduler%s: lever SRB's seat valve (RADIANCE_SCHED_SRB_SEAT=1, tp8 loop P94): %lld waiting choices set aside for "
                     "want of room (the room gate's early count), KV free epoch %llu", lanes_ ? fmt(" (lane %d)", lane_).c_str() : "",
                     (long long)srb_n_[kSrbSeat], (unsigned long long)kv_free_epoch_);
    }
    return;
    }   /* tp8 loop P94: the seat rounds */
}

/* tp8 loop P94: admit_one's first test for a fresh prompt (qfn-on-ds Q92 lever AGR, RADIANCE_SCHED_ADMIT_GATE bit 1): false where it
 * would refuse it now (kAdmitWait); true where that test is off or does not apply (the later gate still decides at admission) */
bool Scheduler::srb_seatable(const SchedReq& w) const {
    if (!w.req) return true;
    const Request& r = *w.req;
    if (!(agr_ & 1) || !cfg_.prefill_room_gate || !cfg_.prefix_cache || r.n_computed != 0 || r.state == ReqState::Preempted) return true;
    if (!kv_->can_ever_fit(w.seq_len() + 1)) return true;
    /* the probe's resume point (srb_est = rows past it); unprobed: nothing resident (counts more room than the lookup would: the
     * valve sets aside more, never less, so the rule falls back toward today's plan) */
    const int64_t resident = w.srb_est >= 0 ? std::max<int64_t>(0, w.seq_len() - w.srb_est) : 0;
    return fresh_prefill_room_count(w, resident);
}

/* ------------------------------------------------------------------ the step */
const RadBatch* Scheduler::step() {
    const uint64_t hn_t0 = hn_on_ ? hn_ns() : 0;   /* qfn-on-ds Q92: the step-host note (RADIANCE_LOG_STEP_HOST) */
    std::lock_guard<std::mutex> lk(mu_);
    /* tp8 loop D146b (lever BGH): a BG lane holding its one whole newcomer for company plans nothing yet (lanes.cpp bgh_hold) */
    if (lanes_ && bgh_hold()) return nullptr;
    ++plan_tag_;   /* tp8 loop P107: this plan's tag (SchedReq::long_exp_tag) */
    if (hn_on_) {
        hn_ = HostNote{};
        hn_.lock_ms = (double)(hn_ns() - hn_t0) / 1e6;
    }
    struct HnEnd {
        Scheduler* s; uint64_t t0;
        ~HnEnd() {
            if (!s) return;
            s->hn_.step_ms = (double)(hn_ns() - t0) / 1e6;
            s->hn_.waiting = (int64_t)s->waiting_.size();
            s->hn_.running = (int64_t)s->running_.size();
            for (int k = 0; k < 3; ++k) s->hn_.agr[k] = s->agr_n_[k];
        }
    } hn_end{ hn_on_ ? this : nullptr, hn_t0 };
    /* A cycle opens here, so its head depth is chosen here (scheduler.h, draft_cycle). */
    draft_cycle();

    /* The drafter's snapshots describe the previous step and nothing reads them now. block_end()
     * and serial_end() normally clear them; this covers a drafter that stopped part way, so a
     * stale snapshot cannot keep deferring a release. */
    block_.clear();
    serial_.clear();
    /* The last step's admissions have read their snapshots: its forward committed before this. */
    if (pc_) pc_->begin_step();
    /* tp8 S5: a pipeline lane's sequences with pieces in other lanes (lanes.cpp); nothing on one lane */
    struct LaneEnd { Scheduler* s; ~LaneEnd() { if (s) s->lane_plan_end(); } } lane_end{ lanes_ ? this : nullptr };
    if (lanes_) lane_plan_begin();
    /* tp8 loop P65: the wait at the scheduler's stamps and lever WST (fn4 pp_wait_steal) -- a decode lane's plan only */
    if (lanes_ && n_lanes_ > 1 && !lanes_->is_bg(lane_)) {
        const int wst = fn4::pp_wait_steal();
        if (lanes_->wait_scan_locked(lane_, wst) > 0 && !wst_said_) {
            wst_said_ = true;
            RAD_INFO("lanes: lane %d's plan took a waiting request from another decode lane's queue (lever WST, fn4 pp_wait_steal %d, "
                     "tp8 loop P65): the first time this run", lane_, wst);
        }
    }

    /* tp8 loop D56: a POSTed fn4 sched_lane_room names itself once a change, with the preemptions so far (every lane's), so an
     * in-process A/B reads each arm's count from the log (lane 0 / one process only; nothing while the start value stands) */
    if (lane_ <= 0) {
        const int lr = fn4::sched_lane_room();
        if (lane_room_seen_ < 0) lane_room_seen_ = lr;
        else if (lr != lane_room_seen_) {
            long long pre = (long long)m_.preemptions;
            if (lanes_ && n_lanes_ > 1)
                for (int l = 0; l < lanes_->n(); ++l)
                    if (const Scheduler* o = lanes_->lane(l); o && o != this) pre += (long long)o->m_.preemptions;
            RAD_INFO("scheduler: fn4 sched_lane_room %d from here (was %d; tp8 loop D56): %lld preemption(s) by recompute so far, every lane",
                     lr, lane_room_seen_, pre);
            lane_room_seen_ = lr;
        }
    }

    plan_.reset();
    plan_.spec_is_tree = tree_;
    lba_rows_ = 0;       /* tp8 loop P86: set again by this plan's lane_lba_early, before its admission walk */
    lba_kept_ = lba_back_ = 0;   /* tp8 loop P107b */
    lba_out_ = false;
    step_prefill_tok_ = 0;
    step_decode_tok_ = 0;

    /* A preempted prefill waits for the whole-recompute gate so it cannot loop. That wait is
     * bounded here, for every overdue preempted request, not only the queue head: a head that
     * still cannot fit after one victim must not leave the rest of the queue waiting forever.
     * Reclaim cache blocks first (not just once: even with nothing running, cached conversations
     * can hold the pool and the admission predicate below counts only blocks the cache can lend
     * back), then preempt a running request until one overdue request can prefill or nothing is
     * left running. The admission pass below sees the reclaimed blocks; nothing is planned for a
     * victim this step.
     *
     * A request still prefilling its prompt is never a victim while another running request is
     * decoding: killing it throws away a mostly built recompute, and three long prefills over a
     * pool that fits two is exactly when that reset repeats. Past this gate a decoder can still
     * be preempted after its prompt is built. */
    bool overdue = false;
    for (int32_t slot : waiting_) {
        const SchedReq& s = *reqs_[(size_t)slot];
        if (s.req && s.req->state == ReqState::Preempted && preempt_wait_overdue(s)) {
            overdue = true;
            break;
        }
    }
    if (overdue) {
        int evict_rounds = 0;
        bool released_states = false;
        for (;;) {
            bool fit = false;
            for (int32_t slot : waiting_) {
                SchedReq& s = *reqs_[(size_t)slot];
                if (!s.req || s.req->state != ReqState::Preempted || !preempt_wait_overdue(s))
                    continue;
                /* tp8 loop D56: this lane's runners (the only ones this loop can preempt), whatever RADIANCE_SCHED_LANE_ROOM says */
                if (preempted_can_prefill(s, false)) { fit = true; break; }
            }
            if (fit) break;
            /* tp8 loop D108 lever GUC (bit 16): no round while every overdue waiter is refused by a group no eviction frees --
             * this pass goes on to what the loop does when its rounds free nothing (the idle reclaim / a victim); the next pass
             * asks again (a victim's slot may leave only the cache's groups short) */
            bool guc_skip = false;
            if ((agr_ & 16) && evict_rounds < kEvictRounds && pc_ && cfg_.prefix_cache) {
                bool any = false, all_stuck = true;
                for (int32_t slot : waiting_) {
                    SchedReq& w = *reqs_[(size_t)slot];
                    if (!w.req || w.req->state != ReqState::Preempted || !preempt_wait_overdue(w)) continue;
                    any = true;
                    if (!evict_cannot_seat(w, w.seq_len() + w.rp_left(), false)) { all_stuck = false; break; }
                }
                guc_skip = any && all_stuck;
                if (guc_skip) ++guc_n_[2];
            }
            if (!guc_skip && evict_rounds < kEvictRounds && pc_ && cfg_.prefix_cache &&
                pc_evict(kEvOverdue, kEvictBlocks) > 0) {
                ++evict_rounds;
                continue;
            }
            if (pool_idle()) {   /* tp8 loop D53: every lane's runners, not only this lane's (pool_idle) */
                /* One reclaim of state slots no runner holds. Waiting again changes nothing. */
                if (!released_states && kv_->release_idle_states() > 0) {
                    released_states = true;
                    continue;
                }
                break;
            }
            /* The victim is a decoding request the overdue waiter is ahead of (higher priority, or
             * the same priority and an earlier arrival). Killing a request the waiter is not ahead
             * of just swaps who is at zero: that request is re-admitted at once and the prefill
             * resets forever. A runner still building its prompt is never a victim. */
            int32_t waiter = -1;
            for (int32_t slot : waiting_) {
                const SchedReq& s = *reqs_[(size_t)slot];
                if (s.req && s.req->state == ReqState::Preempted && preempt_wait_overdue(s)) {
                    waiter = slot;           /* waiting_ is sorted: the first is the one ahead */
                    break;
                }
            }
            int32_t victim = -1;
            for (int32_t slot : running_) {
                const Request& r = *reqs_[(size_t)slot]->req;
                if (r.n_computed < (int64_t)r.prompt.size()) continue;
                if (waiter >= 0 && ahead_of(waiter, slot)) victim = slot;
            }
            if (victim < 0) break;
            const SchedReq& v = *reqs_[(size_t)victim];
            RAD_DEBUG("step: preempted prefill overdue; preempting the lowest-priority running "
                      "request %llu",
                      v.req ? (unsigned long long)v.req->id : 0ull);
            ++m_.preempt_forced;
            /* preempt_back() always takes running_.back(); move the chosen victim there. Popping
             * it leaves the rest of running_ in its sorted order. */
            int32_t back = running_.back();
            if (victim != back) {
                running_.erase(std::find(running_.begin(), running_.end(), victim));
                running_.push_back(victim);
            }
            if (preempt_back()) evict_rounds = 0;   /* its blocks stay in the cache: evict them first */
            if (lane_preempt_refused_) { lane_preempt_refused_ = false; break; }   /* tp8 S5 */
        }
    }

    int64_t budget = cfg_.max_tok;
    bool preempted_here = false;
    /* lever BI's chunking for this step's plan: the fn4 switch sched_bi_chunk as applied now (a change lands at a step
     * release, so it takes effect from the step planned after it) */
    bi_chunk_ = fn4::sched_bi_chunk();
    /* lever CAP48: the decode row cap for this step's plan and for the step issued ahead behind it (step_next) */
    cap_now_ = fn4::sched_row_cap();
    cap_seq_note(cfg_.max_seqs);
    /* lever CBH: the co-batch hold for this step's admission and for the step issued ahead behind it (step_next) */
    cbh_ms_ = fn4::sched_cb_hold_ms();
    cbh_k_ = fn4::sched_cb_hold_k();
    /* lever DST: the interleave and the shared budget for this step's plan, as the fn4 switches are applied now (a change
     * lands at a step release, so it acts from the step planned after it). A hold under way is cut to a smaller count. */
    {
        const int il = fn4::sched_interleave();
        const int64_t now = il >= 0 ? (int64_t)il : cfg_.prefill_interleave;
        if (now != il_now_) {
            if (now >= 0 && interleave_left_ > now) interleave_left_ = now;
            il_now_ = now;
        }
        const int64_t mt = fn4::sched_mixed_tok();
        mixed_now_ = mt > 0 && mt < geo_.shared_tok ? mt : geo_.shared_tok;
        bypass_now_ = fn4::sched_short_bypass();
        bypass_total_ = bypass_now_ > 0 ? fn4::sched_bypass_total() : 0;
        noa_mode_ = fn4::sched_noa();   /* lever NOA */
        tail_grid_sw_ = fn4::sched_tail_grid();   /* lever G: latched by the requests this step admits */
        tail_inner_sw_ = tail_inner_ok_ ? fn4::sched_tail_inner() : 0;   /* lever TI */
    }
    /* --prefill-interleave: after a step that carried a chunk beside decoding sequences, with the
     * prompt continuing, the next N steps carry decode rows only and admit nothing. With nothing
     * decoding there is nothing to give steps to, and the hold is dropped. */
    bool any_decoding = false;
    bool hold_prefill = false;
    held_prefill_ = 0;
    if (il_now_ != 0) {
        for (int32_t slot : running_) {
            const SchedReq& s = *reqs_[(size_t)slot];
            if (!s.req || !s.running) continue;
            const Request& r = *s.req;
            if (r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < s.seq_len()) continue;
            any_decoding = true;
            break;
        }
        if (!any_decoding) interleave_left_ = 0;
        hold_prefill = interleave_left_ > 0;
    }

    /* A span is for a prefill alone in its step (ChunkGeometry::span). A spanned step takes as
     * long as the intervals it carries, so a decode row riding along would wait that long for its
     * token. The span is taken only when the step can hold nothing but the one prefill (a single
     * running request with prompt left and no admission possible, or a single request in an empty
     * engine); every other step is planned at ChunkGeometry::shared_tok as a deployment without a
     * span plans it, --busy-prefill-chunk included. Both kinds of chunk end on the same interval
     * grid, so a prompt may switch between them at any step. */
    span_now_ = true;
    struct SpanReset { bool& f; ~SpanReset() { f = true; } } span_reset{span_now_};
    /* tp8 loop P44 (fn4 sched_srf, upstream 67cf57b8): running prompts with no decode row take the step one at a time, the fewest
     * rows left to plan first (srf_choose); 0 = today's plan below, untouched. */
    const bool srf_after_finish = finished_beside_;
    finished_beside_ = false;
    srf_now_ = fn4::sched_srf();
    int64_t srf_nw = 0;   /* waiting requests the rule lets this step admit */
    srf_choose(srf_after_finish);
    if (srf_on_)
        for (int32_t w : waiting_) {
            if (!reqs_[(size_t)w]) continue;
            SchedReq& ws = *reqs_[(size_t)w];
            if (!srf_holds(ws)) { ++srf_nw; continue; }
            ++ws.lst.srf_held;   /* a plan it waited through (counted here, whether or not the admission walk reaches it) */
            ++srf_n_[kSrfHeld];
        }
    /* Keyed on the flag, not on whether this model has intervals to span: the engine told the
     * plugin that a step wider than shared_tok is one sequence (RadBuildCtx::max_mixed_tok),
     * whatever the geometry turned out to be. */
    if (cfg_.prefill_span > 1) {
        bool lone = false;
        const bool admit_possible = !waiting_.empty() && !free_cards_.empty() &&
                                    (int64_t)running_.size() < cfg_.max_seqs;
        const bool srf_admit = srf_on_ && srf_nw > 0 && !free_cards_.empty() && (int64_t)running_.size() < cfg_.max_seqs;
        if (srf_on_) {
            /* the chosen prompt alone (no admission this step), or -- every running prompt here sitting out -- the one request
             * this step may admit, as a single request in an empty engine spans */
            ++srf_n_[kSrfSteps];
            if (srf_slot_ >= 0 && !srf_admit &&
                std::find(running_.begin(), running_.end(), srf_slot_) != running_.end()) {
                const SchedReq& s0 = *reqs_[(size_t)srf_slot_];
                lone = span_min_ == 0 || std::max<int64_t>((int64_t)s0.req->prompt.size(), s0.seq_len()) >= span_min_;
            } else if (srf_slot_ < 0 && srf_nw == 1) {
                bool all_out = true;
                for (int32_t slot : running_) all_out = all_out && srf_sits_out(slot);
                if (all_out)
                    for (int32_t w : waiting_)
                        if (reqs_[(size_t)w] && reqs_[(size_t)w]->req && !srf_holds(*reqs_[(size_t)w])) {
                            lone = span_min_ == 0 || (int64_t)reqs_[(size_t)w]->req->prompt.size() >= span_min_;
                            break;
                        }
            }
            if (lone) ++srf_n_[kSrfAlone];
        } else if (srf_now_ > 0 && srf_after_finish && !running_.empty()) {
            /* sched_srf (upstream 67cf57b8): the one step after a request finished beside others is shared, a lone prefill's too --
             * the finished conversation's next turn, which its client sends at once, waits for this step, not a span */
        } else if (running_.size() == 1 && !admit_possible) {
            const SchedReq& s0 = *reqs_[(size_t)running_[0]];
            lone = s0.req->n_computed < (int64_t)s0.req->prompt.size() ||
                   s0.req->n_computed + 1 < s0.seq_len();
            /* By the whole prefill, not what is left of it, so a prompt keeps spanning through
             * its last intervals (set_span_min). */
            if (lone && span_min_ > 0)
                lone = std::max<int64_t>((int64_t)s0.req->prompt.size(), s0.seq_len()) >= span_min_;
        } else if (running_.empty() && waiting_.size() == 1) {
            const SchedReq& w = *reqs_[(size_t)waiting_[0]];
            lone = span_min_ == 0 || (w.req && (int64_t)w.req->prompt.size() >= span_min_);
        }
        span_now_ = bi_chunk_ == 2 ? false : lone;
        /* lever DST: the shared budget in force (sched_mixed_tok); B (2) keeps whole intervals on the geometry's own */
        if (!lone && bi_chunk_ != 1) budget = bi_chunk_ == 2 ? geo_.shared_tok : mixed_now_;
    }
    /* tp8 S5: the pieces other lanes lent this one run first (lanes.cpp) */
    if (lanes_) budget = lane_reserve(budget);

    /* Lever NOA (fn4 sched_noa): acts on a shared step under option D -- not a lone prefill's span step (one prefill by
     * design), not a step the interleave holds (decode rows only, and the bypass's admissions). */
    noa_pieces_now_ = 0;
    noa_held_.clear();
    noa_step_ = noa_mode_ > 0 && (bi_chunk_ == 3 || bi_chunk_ == 4) && cfg_.prefill_span > 1 && !span_now_ &&
                !hold_prefill;
    noa_disp_ = false;
    if (noa_step_) {
        /* A request whose D piece did not fit beside another prefill even at max_tok (SchedReq::noa_starved): this step runs
         * it as the step's only prefill (D's own rule for a prefill alone beside decode rows: its piece over the shared
         * budget up to max_tok), displacing every other running prefill's chunk by one step -- unless one of them was
         * displaced before and has not run a chunk since, so a long prompt runs at least every other step that could
         * displace it. A starved waiting request counts only where an admission is possible (a free card, max_seqs). */
        bool starved = false, blocked = false;
        int64_t others = 0;
        for (int32_t slot : running_) {
            const SchedReq& x = *reqs_[(size_t)slot];
            if (!x.req || !x.running) continue;
            if (!(x.req->n_computed < (int64_t)x.req->prompt.size() || x.req->n_computed + 1 < x.seq_len())) continue;
            if (x.noa_starved) starved = true;
            else { ++others; blocked = blocked || x.noa_displaced; }
        }
        if (!starved && !free_cards_.empty() && (int64_t)running_.size() < cfg_.max_seqs)
            for (int32_t slot : waiting_) {
                const SchedReq& x = *reqs_[(size_t)slot];
                if (x.req && x.noa_starved) { starved = true; break; }
            }
        noa_disp_ = starved && others > 0 && !blocked;
    }
    /* tp8 loop P87 (lever SRB on the pair, fn4 sched_bi_srpt): the step's prefill to the prompt with the fewest rows left (srb_choose);
     * 0 = today's plan below, untouched */
    srb_choose(hold_prefill);

    /* A mixed step takes drafts like any other: the linear blocks run the recurrent path over its
     * decode rows and the chunked path over its prefill rows, so a verifying row rolls back as in
     * a pure decode step. Run through the chunked path (which has no num_accepted operand), its
     * rejected tokens would stay folded into the recurrent state and conv window. */
    const int depth = draft_.next_depth();

    /* What else wants into this step, for --busy-prefill-chunk (busy_cap): each decode row still
     * to be walked needs 1 + the deepest window it can take, each prefill row a share, plus one
     * share when a request waits and a slot is free. Counted down as the loop walks, so a row's
     * reserve is what is behind it. */
    const bool share_step = cfg_.busy_prefill_chunk != 0;
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    /* An eighth of this step's budget, which under a span is shared_tok for a shared step. */
    const int64_t share_tok = std::max<int64_t>(Q, budget / 8 / Q * Q);
    const int64_t dec_row_tok = 1 + std::max<int64_t>(depth, draft_.step_window());
    int64_t behind_dec = 0, behind_pf = 0;
    if (share_step) {
        for (int32_t slot : running_) {
            const Request& rr = *reqs_[(size_t)slot]->req;
            const int64_t tg = reqs_[(size_t)slot]->seq_len();
            const bool pf = (rr.n_computed < (int64_t)rr.prompt.size()) || (rr.n_computed + 1 < tg);
            if (pf && (srf_sits_out(slot) || srb_sits_out(slot))) continue;   /* tp8 loop P44 / P87: those a rule leaves out take no share */
            if (pf) ++behind_pf; else behind_dec += dec_row_tok;
        }
    }
    const bool admit_waits = share_step && (srf_on_ ? srf_nw > 0 : !waiting_.empty()) && !free_cards_.empty() &&   /* P87: SRB's choice waits */
                             (int64_t)running_.size() < cfg_.max_seqs;
    /* The first prefill chunk held back this step (its index in plan_.e before the sort) and what
     * it would have taken: whatever the work it made room for did not use goes back to it. */
    int32_t capped_at = -1;
    int64_t capped_full = 0;

    /* The verify gate's view of the step: every decoding sequence's own row, before any drafts. */
    if (lookup_gate_on_) {
        gate_rows_ = 0;
        for (int32_t slot : running_) {
            const SchedReq& g = *reqs_[(size_t)slot];
            if (!g.req) continue;
            const Request& gr = *g.req;
            if (gr.n_computed >= (int64_t)gr.prompt.size() && gr.n_computed + 1 >= g.seq_len())
                ++gate_rows_;
        }
        gate_tokens_ = (double)gate_rows_;
    }

    /* ---------------------------------------------------------- running requests first */
    /* Continuous batching: requests already holding blocks are served before new ones are
     * admitted, so new work never preempts work half done. */
    for (size_t i = 0; i < running_.size(); ) {
        if ((int64_t)plan_.e.size() >= cfg_.max_seqs || budget <= 0) break;

        int32_t slot = running_[i];
        SchedReq& s = *reqs_[(size_t)slot];
        Request& r = *s.req;

        const int64_t target = s.seq_len();
        const bool prefill = (r.n_computed < (int64_t)r.prompt.size()) ||
                             (r.n_computed + 1 < target);
        /* tp8 loop P44 (fn4 sched_srf): a running prompt the rule did not choose sits this step out (planned unchanged at the next) */
        if (prefill && srf_sits_out(slot)) {
            ++s.lst.srf_out;
            ++srf_n_[kSrfOut];
            ++i;
            continue;
        }
        /* tp8 loop P87 (lever SRB): a running prompt with more rows left than the rule's choice sits this plan out (planned unchanged at
         * the next) */
        if (prefill && srb_sits_out(slot)) {
            ++s.lst.srb_out;
            ++srb_n_[kSrbOut];
            s.srb_tag = plan_tag_;   /* tp8 loop P107 (round 105 reading aid) */
            ++i;
            continue;
        }
        if (share_step) {
            if (prefill) behind_pf = std::max<int64_t>(0, behind_pf - 1);
            else         behind_dec = std::max<int64_t>(0, behind_dec - dec_row_tok);
        }

        int64_t ckpt = -1;
        int64_t want;
        /* lever DST (sched_bypass_total): a request the bypass took runs its alone pieces, held steps included; with the
         * switch off, or at an alone piece the bypass cannot run (over N, not cut under 0 / 1 / 2), an ordinary prefill */
        bool bp = false;
        /* lever NOA: a displacement step runs a starved request as its only prefill; every other prefill's chunk waits a step
         * (planned unchanged at the next) */
        if (prefill && noa_disp_ && !s.noa_starved) {
            s.noa_displaced = true;
            ++noa_n_[3];
            ++held_prefill_;
            ++i;
            continue;
        }
        if (prefill && s.bypass_run) {
            want = bypass_total_ > 0 ? bypass_piece(s, r, target, budget, &ckpt) : -1;
            if (want < 0) s.bypass_run = false;
            else if (want == 0) {   /* waits for room; decode rows behind go on (lever NOA may still take it, below) */
                ++held_prefill_;
                if (noa_step_) noa_held_.push_back(slot);
                ++i;
                continue;
            }
            else { bp = true; psk_ckpt(s, target, &ckpt); }   /* lever PSK design 2: a snapshot at a target only */
        }
        if (bp) {
        } else if (prefill && hold_prefill) { ++held_prefill_; ++i; continue; }
        else if (prefill && bi_chunk_) {
            want = bi_chunk_plan(s, r, target, budget, &ckpt, share_step && (behind_pf > 0 || admit_waits));
            if (want <= 0) { ++i; continue; }   /* lever BI: the whole chunk or none; decode rows behind it go on */
            psk_ckpt(s, target, &ckpt);         /* lever PSK design 2: a snapshot at a target only */
        } else if (prefill) {
            const int64_t shares = share_step ? behind_pf + (admit_waits ? 1 : 0) : 0;
            const int64_t reserve = share_step ? behind_dec + share_tok * shares : 0;
            const int64_t cap = busy_cap(r.n_computed, target, budget, reserve, !plan_.e.empty(),
                                         /*rows_only=*/shares == 0);
            const int64_t end = chunk_end(r, target);
            want = plan_chunk(r.n_computed, end, cap, &ckpt, r.checkpoint_at, &r);
            /* A run read both ways (bidi_fit) the share cannot hold takes the step instead. */
            if (want <= 0 && cap < budget && prog_->encoder.bidirectional)
                want = plan_chunk(r.n_computed, end, budget, &ckpt, r.checkpoint_at, &r);
            else if (cap < budget && want > 0 && capped_at < 0) {
                const int64_t full = plan_chunk(r.n_computed, end, budget, nullptr,
                                                r.checkpoint_at, &r);
                if (want < full) { capped_at = (int32_t)plan_.e.size(); capped_full = full; }
            }
            psk_ckpt(s, target, &ckpt);   /* lever PSK design 2: a snapshot at a target only */
            /* A prefill with no room left does not end the walk: it takes nothing this step, but
             * a decode row behind it needs only 1 + its window. With --busy-prefill-chunk off the
             * walk stops here. */
            if (want <= 0 && share_step) { ++i; continue; }
        } else {
            /* A verify step is 1 + n_draft query rows, which is why attention kernels take a
             * query length (spec §10). */
            /* The final speculation gate. It must be here, not only in set_draft, because the
             * n-gram fallback below fills any empty proposal; refusing upstream alone would just
             * swap in a different draft. See Request::may_speculate.
             *
             * The cap is the sequence's own window: `depth`, or under the adaptive policy what
             * its acceptance of the head's drafts pays for. That estimate says nothing about the
             * n-gram fallback, so the fallback is held to the step's window, as deep as the head
             * drafts this step and no deeper. */
            const int cap = draft_.adaptive() ? draft_cap(s) : depth;
            bool ngram = false;
            if (!r.may_speculate) s.n_draft = 0;
            /* A proposal the confidence gate cut to nothing stays empty: the gate said this step
             * verifies no draft, and a lookup proposal in its place would be another policy. */
            else if (s.n_draft == 0 && !(conf_gen_ && s.conf_gen == conf_gen_ && s.conf_n == 0)) {
                /* As the only drafter under the adaptive window, the lookup is the head: its
                 * proposal is cut to the sequence's own window. */
                int match = -1;
                s.n_draft = (int32_t)draft_ngram(s, lookup_adapt_ ? cap : draft_.step_window(),
                                                 &match);
                ngram = s.n_draft > 0;
                /* The verify gate (lookup.h). Every proposal is offered, so a held one is still
                 * scored against the text; the --debug-draft-oracle harness (match < 0) is a
                 * verify-path test and always verified. */
                if (ngram && lookup_gate_on_ && match >= 0) {
                    const int64_t pos = (int64_t)r.prompt.size() + (int64_t)r.output.size();
                    lookup_.offer(s.look, pos, s.draft, s.n_draft, match);
                    const double gain =
                        lookup_.expect(s.look, LookupGate::class_of(match), s.n_draft);
                    if (lookup_.pays(gain, s.n_draft, gate_rows_, gate_tokens_)) {
                        gate_rows_ += s.n_draft;
                        gate_tokens_ += gain;
                    } else {
                        lookup_.held(s.look, s.n_draft);
                        s.n_draft = 0;
                        ngram = false;
                    }
                }
            } else if (hybrid_on() && draft_.head_runs()) {
                /* The hybrid (scheduler.h): the head proposed; a long lookup match takes the
                 * window instead, the whole of it. */
                int32_t look[RAD_SCHED_MAX_SPEC];
                int match = 0;
                const int k = lookup_into(s, draft_.next_depth(), look, &match, hybrid_match_);
                if (k > 0 && match >= hybrid_match_) {
                    for (int j = 0; j < k; ++j) s.draft[j] = look[j];
                    s.n_draft = k;
                    ngram = true;
                    ++hybrid_lookup_;
                } else {
                    ++hybrid_head_;
                }
            }
            if (!ngram && s.n_draft > cap) s.n_draft = cap;
            s.draft_ngram = ngram;
            /* No verified position at or past the context end: nothing past ctx_limit_ - 1 has a
             * rotary row or block-table column. commit() finishes a sequence before it reaches
             * the limit, so the one token itself always fits. */
            const int64_t spare = ctx_limit_ - 1 - (int64_t)r.n_computed;
            if (ctx_limit_ > 0 && s.n_draft > spare) s.n_draft = spare > 0 ? (int32_t)spare : 0;
            /* tp8 loop P57 (lever PRD): a replaying request verifies its known continuation at the drafter's count */
            if (s.rp_left() > 0) prd_fill(s);
            want = 1 + s.n_draft;
            if (want > budget) want = 0;
        }
        if (want <= 0) break;   /* the budget is spent; the rest of running_ waits a step */
        /* lever PSK-CR: no chunk crosses a replay's end (chunk_end already stops them there; a guard) */
        if (prefill && r.cr_end > r.n_computed && r.n_computed + want > r.cr_end) want = r.cr_end - r.n_computed;
        /* VRAM audit 26.11. lever SBT: a prompt row the block tables' rule cannot hold beside this plan's prompt rows waits a
         * step, before its KV (planned unchanged at the next); decode rows are bt_trim's, after the whole plan */
        if (prefill && bt_gate()) {   /* lever PSG (dev1129 KVS): its guard asks the same row here */
            const StepEntry x = bt_probe(r, r.n_computed, want);
            if (!bt_prefill_fits(&x)) {
                ++bt_n_[2];
                if (capped_at == (int32_t)plan_.e.size()) { capped_at = -1; capped_full = 0; }
                ++i;
                continue;
            }
        }

        /* KV first; on refusal preempt from the back (lowest priority, latest arrival), the one
         * that would be re-admitted last anyway. Reclaiming from the cache is tried first, but
         * only kEvictRounds times; past that the shortfall is preemption's to fix. */
        int evict_rounds = 0;
        bool failed = false, yielded = false;
        /* tp8 S5 review: a request that waits this step still in running_ (a preemption refused because
         * a piece of the victim runs in another lane): the loop steps past it, or it would retry the
         * same refused ensure forever with the step lock held. Never set on one lane. */
        bool stays = false;
        while (kv_->ensure_from(r.id, r.n_computed + want, r.n_computed) < 0) {
            /* tp8 loop D119 (RADIANCE_SCHED_ADMIT_GATE bit 32, GUC at the grow site): at the first refusal, a group no eviction
             * frees (not one of the prefix cache's cached groups: a window's blocks, a state slot) refusing this growth by itself
             * -> no rounds: they would drop up to kEvictRounds x kEvictBlocks cached entries for nothing (lq328-rel: 2 x 256 calls,
             * 131,072 entries) and the same wait / yield / preemption below follows */
            if (evict_rounds == 0 && (agr_ & 32) && pc_ && cfg_.prefix_cache && kv_->has_sequence(r.id) &&
                !kv_->can_grow_except(r.id, r.n_computed + want, pc_->cached_groups())) {
                evict_rounds = kEvictRounds;
                ++guc_n_[3];
            }
            /* The cache gives blocks back before a running request does: a cached prefix saves
             * work done once, a running request is work in flight. Nothing else releases the
             * cache's references, so this also keeps publishing from leaking. */
            if (++evict_rounds <= kEvictRounds && pc_ && cfg_.prefix_cache &&
                pc_evict(kEvGrow, kEvictBlocks) > 0)
                continue;
            /* tp8 prefill P0: chunks of this prompt run in other lanes (SchedReq::lent) and hold its window from its
             * committed end (the keep floor) to their end: its next chunk waits for their commit, which frees them,
             * rather than fail the request or preempt another for blocks only its own pieces in flight hold (F1:
             * "the KV pool cannot hold 10240 tokens and nothing else is left to preempt"). Never on one lane. */
            if (s.lent > 0) {
                lane_why(s, LaneSet::kWinWait);
                yielded = true;
                stays = true;
                break;
            }
            const bool last = running_.size() - 1 <= i;
            /* tp8 S5 review: under lanes the pool is shared but a lane preempts only its own requests;
             * the request alone in its lane's running set is crowded out by another lane's (or by its
             * own lane's sequences whose pieces run elsewhere), which one lane would preempt behind it.
             * It is preempted by recompute and waits for them, as the back of one lane's set does. */
            if (last && i == 0 && kv_->can_ever_fit(r.n_computed + want) && lane_others_hold()) {
                (void)preempt_back();
                if (lane_preempt_refused_) {   /* a piece of it runs elsewhere: it waits a step with its blocks */
                    lane_preempt_refused_ = false;
                    stays = true;
                } else {
                    preempted_here = true;
                }
                yielded = true;
                break;
            }
            if (!kv_->can_ever_fit(r.n_computed + want) || (last && i == 0)) {
                /* §17: either no pool could serve this length, or the request runs alone and
                 * still cannot grow. Fail the request rather than deadlock. */
                RAD_WARN("request %llu failed: the KV pool cannot hold %lld tokens%s",
                         (unsigned long long)r.id, (long long)(r.n_computed + want),
                         kv_->can_ever_fit(r.n_computed + want)
                             ? " and nothing else is left to preempt"
                             : " at any occupancy");
                close_request(s, ReqState::Failed, "kv_exhausted", false, true, RAD_E_FULL,
                              "the KV pool cannot hold it");
                failed = true;
                break;
            }
            /* The back of the running set gives its blocks up. When that is this request, the
             * requests ahead of it hold the pool: it is preempted by recompute and waits for
             * them, rather than failed. */
            /* A victim that published keeps its blocks in the cache: eviction gets its rounds
             * back, so they are reclaimed before anyone else is preempted. */
            if (preempt_back()) evict_rounds = 0;
            /* tp8 S5: the back has a piece in flight in another lane: this request waits a step instead */
            if (lane_preempt_refused_) { lane_preempt_refused_ = false; yielded = true; stays = true; break; }
            preempted_here = true;
            if (last) { yielded = true; break; }
        }
        /* close_request or preempt_back removed it from running_; i now indexes the next. */
        if (failed || yielded) {
            /* tp8 loop D53: this request's chunk was the step's capped one (capped_at = its index to be), but it was never
             * pushed: the index belongs to the next entry pushed or to none, and the hand-back below read plan_.e past its
             * end (SIGSEGV in pp_e2e's preemption case: SchedReq::seq_len() of a closed slot) or grew another entry. */
            if (capped_at == (int32_t)plan_.e.size()) { capped_at = -1; capped_full = 0; }
            /* tp8 loop P44: the chosen prompt's chunk did not fit the pool -- it chooses nobody until it plans again (srf_kv) */
            if (prefill && slot == srf_slot_ && srf_on_ && stays) s.srf_kv = true;
            if (stays) ++i;
            continue;
        }

        StepEntry e;
        e.req = &r;
        e.seq = r.id;
        e.slot = slot;
        e.card = s.card;
        e.n_tokens = (int32_t)want;
        e.ctx_len = (int32_t)r.n_computed;
        e.n_spec = prefill ? 0 : s.n_draft;
        /* Keep the request's window equal to the entry's. Sampler::build_step sizes its staging
         * from Request::n_draft (1 + n_draft rows) while the batch sizes its logits rows from
         * `n_spec`; setting only one makes the sampler stage the wrong number of rows. Set here,
         * once, where the window is decided. */
        r.n_draft = e.n_spec;
        r.draft   = e.n_spec ? s.draft : nullptr;
        /* One-based: the number of tokens the previous step committed, with the rolling windows
         * read at `n_accepted - 1`, so 0 is never valid. A prefill rolls nothing back, which is
         * 1, as the kernels assume when the operand is absent (ple_conv's contract). Every chunk
         * after the first is warm (`has_init` is the context length), and a warm read at -1 would
         * take the slot before: the previous channel's sample in ple_conv, a foreign token in
         * ngram_ids. */
        e.n_accepted = prefill ? 1 : r.n_accepted + 1;
        e.conv_cursor = s.conv_cursor;
        e.draft = s.draft;
        e.n_draft = s.n_draft;
        e.is_prefill = prefill;
        e.cr_replay = prefill && r.cr_end > r.n_computed;   /* lever PSK-CR */
        e.ngram = !prefill && s.draft_ngram && s.n_draft > 0;
        /* A tree drafter's parents, unless prompt lookup replaced its proposal with a chain. */
        e.draft_parent = (!prefill && s.draft_tree && !e.ngram) ? s.draft_par : nullptr;
        r.draft_parent = e.n_spec ? e.draft_parent : nullptr;
        e.produces_token = (r.n_computed + want >= target);
        /* The snapshot a hit resumes from, consumed once: the state is in the slot for the whole
         * sequence after this, and restoring it again on a later chunk would rewind it. */
        e.ckpt_restore = s.ckpt_src;
        s.ckpt_src = -1;
        /* The checkpoint is the state after the chunk's token at `ckpt`: its last, where the split
         * put the interval boundary there, or inside it for a window snapshot (plan_chunk). */
        if (ckpt > 0) reserve_ckpt(e, r, ckpt, (int32_t)(ckpt - r.n_computed - 1));
        s.entry = (int32_t)plan_.e.size();
        s.sched_tokens = (int32_t)want;
        plan_.e.push_back(e);
        plan_.n_tok += want;
        if (!prefill && s.n_draft > plan_.n_spec) plan_.n_spec = s.n_draft;
        budget -= want;
        if (prefill) { s.noa_starved = false; s.noa_displaced = false; s.srf_kv = false; }   /* lever NOA: it ran a chunk (+ P44's valve) */
        ++i;
    }

    /* ---------------------------------------------------------- lever NOA: running prefills over the shared budget */
    /* After every decode row of the running set was planned: a running prefill that D (or the bypass) turned away while
     * another prefill holds the step takes D's piece at the step's max_tok room (noa_room; bi_chunk_plan / bypass_piece at
     * that room: alone's piece whole, else its largest grid cut >= 128 rows a side), in running order; none fits -> it waits,
     * marked for a displacement step. Never preempts: a piece the pool cannot hold waits, as one D turned away does. */
    if (noa_step_ && !preempted_here) {
        for (size_t k = 0; k < running_.size() && (int64_t)plan_.e.size() < cfg_.max_seqs; ++k) {
            const int64_t room = noa_room();
            if (room <= 0) break;
            const int32_t slot = running_[k];
            SchedReq& s = *reqs_[(size_t)slot];
            if (!s.req || !s.running) continue;
            Request& r = *s.req;
            const int64_t target = s.seq_len();
            if (!(r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < target)) continue;
            if (noa_disp_ && !s.noa_starved) continue;   /* displaced this step */
            if (srf_sits_out(slot) || srb_sits_out(slot)) continue;   /* tp8 loop P44 / P87 */
            bool in = false;
            for (const StepEntry& pe : plan_.e) in = in || pe.slot == slot;
            if (in) continue;
            int64_t ckpt = -1, want = -1;
            if (s.bypass_run && bypass_total_ > 0) {
                want = bypass_piece(s, r, target, room, &ckpt);
                if (want < 0) s.bypass_run = false;     /* as the running loop: an ordinary prefill from here */
            }
            if (want < 0) want = bi_chunk_plan(s, r, target, room, &ckpt, false);
            if (want <= 0) {   /* nothing fits: beside the first prefill and decode rows alone -> marked (see admit_one) */
                if (noa_pieces_now_ == 0) { ++noa_n_[4]; s.noa_starved = true; }
                continue;
            }
            /* lever PSK-CR: no piece crosses a replay's end, as the running loop's (chunk_end stops them there; a guard) */
            if (r.cr_end > r.n_computed && r.n_computed + want > r.cr_end) want = r.cr_end - r.n_computed;
            if (bt_gate()) {   /* VRAM audit 26.11. lever SBT (and lever PSG): as the running loop's prompt rows */
                const StepEntry x = bt_probe(r, r.n_computed, want);
                if (!bt_prefill_fits(&x)) { ++bt_n_[2]; continue; }
            }
            int rounds = 0;
            bool got = true;
            while (kv_->ensure_from(r.id, r.n_computed + want, r.n_computed) < 0) {
                /* tp8 loop D119 (bit 32, GUC at NOA's site): an optional piece a group no eviction frees refuses waits without a
                 * round (lq328-rel: 13 pieces x 256 rounds = 851,968 cached entries dropped for nothing, the sessions in a pause
                 * then missed whole: 1007f04d t75 / 00ca01c4 t27 / 117ebe75 t23) */
                if (rounds == 0 && (agr_ & 32) && pc_ && cfg_.prefix_cache && kv_->has_sequence(r.id) &&
                    !kv_->can_grow_except(r.id, r.n_computed + want, pc_->cached_groups())) {
                    ++guc_n_[4];
                    got = false;
                    break;
                }
                if (++rounds > kEvictRounds || !cfg_.prefix_cache || !pc_ || pc_evict(kEvNoa, kEvictBlocks) <= 0) {
                    got = false;
                    break;
                }
            }
            if (!got) continue;
            psk_ckpt(s, target, &ckpt);                  /* lever PSK design 2: a snapshot at a target only */
            if (std::find(noa_held_.begin(), noa_held_.end(), slot) != noa_held_.end()) --held_prefill_;
            StepEntry e;
            e.req = &r;
            e.seq = r.id;
            e.slot = slot;
            e.card = s.card;
            e.n_tokens = (int32_t)want;
            e.ctx_len = (int32_t)r.n_computed;
            e.n_spec = 0;                                /* as the running loop's prefill entry */
            r.n_draft = 0;
            r.draft = nullptr;
            e.n_accepted = 1;
            e.conv_cursor = s.conv_cursor;
            e.draft = s.draft;
            e.n_draft = s.n_draft;
            e.is_prefill = true;
            /* lever PSK-CR: a NOA piece of a cone replay is a replay chunk, as the running loop's and the admission's are --
             * the batch maps its full-group and linear-state slots to -1 and the plugin cuts it to the replay end's cone. Unset,
             * the piece ran as an ordinary chunk: it wrote its recomputed global KV and compressor tail over the cached rows
             * of the sequence and ran uncut, so a replay that took a NOA piece beside another prefill answered differently
             * from the same request alone (etp/PREFILL-LOADFIX.md: the first differing tensor its layer-2 index selection). */
            e.cr_replay = r.cr_end > r.n_computed;
            e.ngram = false;
            e.draft_parent = nullptr;
            r.draft_parent = nullptr;
            e.produces_token = (r.n_computed + want >= target);
            e.ckpt_restore = s.ckpt_src;
            s.ckpt_src = -1;
            if (ckpt > 0) reserve_ckpt(e, r, ckpt, (int32_t)(ckpt - r.n_computed - 1));
            s.entry = (int32_t)plan_.e.size();
            s.sched_tokens = (int32_t)want;
            plan_.e.push_back(e);
            plan_.n_tok += want;
            budget -= want;
            ++noa_n_[1];
            noa_n_[2] += want;
            ++noa_pieces_now_;
            s.noa_starved = false;
            s.noa_displaced = false;
        }
    }

    /* ---------------------------------------------------------- admission */
    /* Skipped in a step that preempted: the pool just refused a request that already had blocks,
     * so it would refuse a new one, and the queue's front is now the preempted request. */
    /* lever DST (sched_short_bypass): a held step admits too, but only a waiting request whose uncached rest is one whole
     * piece of its alone plan of at most bypass_now_ rows (admit_one's whole_max); the rest of the queue keeps its place. */
    const bool bypass = hold_prefill && bypass_now_ > 0;
    /* tp8 loop P68: this plan's admission walk, for the lanes line's why (a decode lane under lanes only; adm_note) */
    const bool aw_on = lanes_ && n_lanes_ > 1 && !lanes_->is_bg(lane_);
    if (aw_on) ++adm_walk_;
    int aw_end = -1;   /* why the walk stopped short of the queue's end (AdmWhy), -1: it reached the end or did not run */
    /* tp8 loop P84 (log only): the room a held plan / a walk's refused head leaves for a short whole rest -- none where the lane has
     * no free card (a fresh request needs one: no bypass could seat it) */
    p84_room_ = free_cards_.empty() ? 0 : budget;
    p84_beh_room_ = p84_room_;
    p84_beh_card_ = !free_cards_.empty();
    p84_head_ = kP84HeadOther;
    p84_beh_.clear();
    /* lever CBH (fn4 sched_cb_hold_ms): on a step that would ask the queue, a co-batch hold may keep it from asking (cbh_decide);
     * once it ends the walk below runs as without the switch. Off with no hold standing: not entered. */
    bool cb_held = false;
    if (!preempted_here && (!hold_prefill || bypass) && (cbh_ms_ > 0 || cbh_on_)) {
        const int64_t now = cbh_now();
        const int d = waiting_.empty() ? (int)kCbhNone : cbh_decide(now);
        if (d == kCbhHold) { cbh_hold(now); cb_held = true; }
        else cbh_release(d, now);
    }
    /* tp8 loop P86 (lever LBA, fn4 pp_long_bg + 128 x k): LBG's walk over this plan's continuing prompt chunks before the admission walk;
     * the rows that leave the plan are the room LBA's asks may take past a head refused for budget (lane_lba_early). Off: nothing. */
    lba_rows_ = 0;
    lba_kept_ = lba_back_ = 0;
    lba_out_ = false;
    if (lanes_ && !preempted_here && !cb_held && !hold_prefill) lane_lba_early(hold_prefill, &capped_at);
    /* tp8 loop P107b (lever HRB, fn4 pp_long_bg + 32768 / + 65536): the held / lent chunks' rows the early walk gave back are this step's
     * budget again (none of them runs in it); 0 without the bits */
    budget += lba_back_;
    /* tp8 loop P107c (lever HRW, fn4 pp_long_bg + 131072 with HRB): the running prompts the running walk did not reach (it stops at the first
     * chunk the budget cannot hold) take their option D chunk from those rows first, in running order, before any newcomer -- NOA's second
     * pass form (bi_chunk_plan at the budget, KV without preemption); a chunk the early walk took out this plan never comes back (its walk
     * tag). Off: nothing. */
    if (lba_back_ > 0 && bi_chunk_ >= 3 && !preempted_here && fn4::long_bg_hrw(fn4::pp_long_bg())) {
        int64_t n = 0, rows = 0;
        /* rounds: the chunks a round plans go through LBA's early walk at once (held / lent ones leave again, HRB's rows back), so a
         * later round may reach the prompt behind them; each slot is walked once a plan (its walk tag), so this ends */
        for (int round = 0; round < 8; ++round) {
        std::vector<int32_t> took;
        for (size_t k = 0; k < running_.size() && (int64_t)plan_.e.size() < cfg_.max_seqs && budget > 0; ++k) {
            const int32_t slot = running_[k];
            if (!hrw_candidate(slot)) continue;
            SchedReq& s = *reqs_[(size_t)slot];
            Request& r = *s.req;
            const int64_t target = s.seq_len();
            if (s.long_walk_tag == plan_tag_) continue;                               /* the early walk took its chunk out: it stays out */
            int64_t ckpt = -1;
            int64_t want = bi_chunk_plan(s, r, target, budget, &ckpt, false);
            if (r.cr_end > r.n_computed && r.n_computed + want > r.cr_end) want = r.cr_end - r.n_computed;   /* lever PSK-CR's guard */
            if (want <= 0 || want > budget) continue;
            if (bt_gate()) {   /* VRAM audit 26.11. lever SBT (and lever PSG): as the running loop's prompt rows */
                const StepEntry x = bt_probe(r, r.n_computed, want);
                if (!bt_prefill_fits(&x)) { ++bt_n_[2]; continue; }
            }
            int rounds = 0;
            bool got = true;
            while (kv_->ensure_from(r.id, r.n_computed + want, r.n_computed) < 0) {
                if (++rounds > kEvictRounds || !cfg_.prefix_cache || !pc_ || pc_evict(kEvNoa, kEvictBlocks) <= 0) {
                    got = false;
                    break;
                }
            }
            if (!got) continue;
            psk_ckpt(s, target, &ckpt);
            StepEntry e;
            e.req = &r;
            e.seq = r.id;
            e.slot = slot;
            e.card = s.card;
            e.n_tokens = (int32_t)want;
            e.ctx_len = (int32_t)r.n_computed;
            e.n_spec = 0;
            r.n_draft = 0;
            r.draft = nullptr;
            e.n_accepted = 1;
            e.conv_cursor = s.conv_cursor;
            e.draft = s.draft;
            e.n_draft = s.n_draft;
            e.is_prefill = true;
            e.cr_replay = r.cr_end > r.n_computed;
            e.ngram = false;
            e.draft_parent = nullptr;
            r.draft_parent = nullptr;
            e.produces_token = (r.n_computed + want >= target);
            e.ckpt_restore = s.ckpt_src;
            s.ckpt_src = -1;
            if (ckpt > 0) reserve_ckpt(e, r, ckpt, (int32_t)(ckpt - r.n_computed - 1));
            s.entry = (int32_t)plan_.e.size();
            s.sched_tokens = (int32_t)want;
            plan_.e.push_back(e);
            plan_.n_tok += want;
            budget -= want;
            ++n;
            rows += want;
            took.push_back(slot);
        }
        if (took.empty()) break;
        const int64_t back0 = lba_back_;
        lane_lba_early(hold_prefill, &capped_at, &took);
        for (int32_t t : took)   /* a chunk its walk kept: walked this plan all the same (no later round plans it again) */
            if ((size_t)t < reqs_.size() && reqs_[(size_t)t]) reqs_[(size_t)t]->long_walk_tag = plan_tag_;
        budget += lba_back_ - back0;
        if (lba_back_ == back0) break;   /* nothing given back: no more room for a later round */
        }
        if (lanes_) lanes_->note_hrw_locked(n, rows);
    }
    if (!preempted_here && !cb_held && (!hold_prefill || bypass)) {
        /* `at` walks the queue and `took_` is what it admitted: a request whose media is not
         * encoded yet stays where it is and the one behind it is asked, so the queue is compacted
         * after the walk rather than cut at its front. */
        took_.clear();
        size_t at = 0;
        bool lba_budget_head = false;   /* tp8 loop P86: the walk stopped at a head refused for budget */
        struct HnWalk {
            Scheduler* s; uint64_t t0;
            ~HnWalk() { if (s) s->hn_.walk_ms = (double)(hn_ns() - t0) / 1e6; }
        } hn_walk{ hn_on_ ? this : nullptr, hn_on_ ? hn_ns() : 0 };
        while (at < waiting_.size() &&
               (int64_t)plan_.e.size() < cfg_.max_seqs && (budget > 0 || noa_room() > 0)) {
            /* A step planned for one prefill holds that one (span_now_ above). */
            if (cfg_.prefill_span > 1 && span_now_ && !plan_.e.empty()) { aw_end = kAwOther; break; }
            int32_t slot = waiting_[at];
            SchedReq& s = *reqs_[(size_t)slot];
            p84_room_ = free_cards_.empty() ? 0 : budget;   /* tp8 loop P84: the room the bypass's refusals below are filed under */
            /* lever DST: on a held step only a fresh request not turned away before is asked */
            if (bypass && (s.bypass_no || !s.req || s.req->embed || s.req->media ||
                           s.req->state == ReqState::Preempted)) { adm_note(s, kAwHold); ++at; continue; }
            /* lever NOA: a displacement step admits only a starved request (the one it displaced the others for) */
            if (noa_disp_ && !s.noa_starved) { adm_note(s, kAwOther); ++at; continue; }
            /* tp8 loop P44 (fn4 sched_srf 2): a waiting prompt not ahead of the chosen one keeps its place */
            if (srf_holds(s)) { adm_note(s, kAwOther); ++at; continue; }
            /* tp8 loop P87 (lever SRB): a waiting prompt ahead of the rule's choice keeps its place this plan */
            if (srb_holds(s)) { adm_note(s, kAwOther); ++at; continue; }
            /* tp8 loop D55b (RADIANCE_SCHED_PUB_HOLD_MS): a running sibling is computing this prompt's head -- wait for it */
            if (pub_hold_us_ > 0 && pub_holds(s)) {
                if (!s.pub_held) { s.pub_held = true; ++pub_hold_n_; }
                adm_note(s, kAwPub);
                ++at;
                continue;
            }
            /* Generation reserves one position after the prompt. An embedding consumes just
             * the prompt, so its exact context boundary fits without a generation slot.
             * close_request removes a refused input from waiting_, so `at` names the next one. */
            if (ctx_limit_ > 0 &&
                (s.seq_len() > ctx_limit_ || (!s.req->embed && s.seq_len() == ctx_limit_))) {
                RAD_WARN("request %llu failed: %lld tokens leave no room in a %lld-token context",
                         (unsigned long long)s.req->id, (long long)s.seq_len(),
                         (long long)ctx_limit_);
                close_request(s, ReqState::Failed, "context_length_exceeded", false, true,
                              RAD_E_FULL, "it leaves no room in the context");
                continue;
            }
            /* Media first: a request whose items are not encoded keeps its place and the next is
             * asked; the engine encodes before the next step (encodes_pending). */
            if (s.req->media && !media_ready(s)) { adm_note(s, kAwOther); ++at; continue; }
            /* Leave one share for the next queued request when there is one and a slot for it
             * (busy_cap). Embed inputs are whole-or-nothing, so a share could only turn their
             * admission into a refusal. */
            const int64_t areserve =
                share_step && !s.req->embed && at + 1 < waiting_.size() &&
                (int64_t)plan_.e.size() + 1 < cfg_.max_seqs && free_cards_.size() > 1
                    ? share_tok : 0;
            admit_full_ = 0;
            admit_next_step_ = false;
            const bool aw_nocard = s.card < 0 && free_cards_.empty();   /* tp8 loop P68: admit_one's first refusal */
            const int as = admit_one(s, budget, bypass ? 0 : areserve, bypass ? bypass_now_ : 0);
            if (hn_on_) ++hn_.asked;
            ++adm_.asked;   /* tp8 loop D88 */
            /* tp8 loop P44: the KV valve for a chosen waiting prompt the pool cannot take now (it chooses nobody until admitted) */
            if (as == RAD_OK) s.srf_kv = false;
            else if (as == kAdmitWait && srf_on_ && slot == srf_wslot_) s.srf_kv = true;
            /* tp8 loop P87 (lever SRB): the rule's choice admitted, or refused (not chosen again for kSrbRefuseUs) */
            if (srb_on_ && slot == srb_wslot_) {
                if (as == RAD_OK) {
                    ++srb_n_[kSrbAdmitted];
                    s.lst.srb = (int16_t)(1 + (srb_waged_ ? 2 : 0));
                    s.lst.srb_rest = srb_wrest_;
                } else {
                    s.srb_refused_us = srb_clock_ ? srb_clock_() : mono_us();
                    ++srb_n_[kSrbRefused];
                    if (srb_seat_ && as == kAdmitWait) s.srb_seat_epoch = kv_free_epoch_ + 1;   /* tp8 loop P94: until room comes back */
                }
            }
            /* lever DST: a request the bypass does not take keeps its place for the next ordinary admission, and the
             * walk asks the one behind it */
            if (bypass && as != RAD_OK) { adm_note(s, kAwHold); ++at; continue; }
            if (bypass) ++n_bypassed_;
            /* A preempted request waiting for its whole-recompute gate lets the next one be asked;
             * an overdue one does not. The room the overdue path made this step is for it, and a
             * request queued behind it would take that room back: a victim just forced off for it,
             * its prompt published, needs almost nothing to come back, and under KV pressure the
             * same victim was forced off and re-admitted 26 times in 16 s while the overdue request
             * waited. */
            if (as == kAdmitWait) {
                adm_note(s, kAwKv);   /* tp8 loop P68 */
                if (s.req->state == ReqState::Preempted && preempt_wait_overdue(s)) {
                    aw_end = kAwBehind;
                    p84_beh_card_ = !free_cards_.empty(); p84_beh_room_ = p84_beh_card_ ? budget : 0;   /* tp8 loop P84 */
                    p84_head_ = kP84HeadPool;
                    break;
                }
                /* qfn-on-ds Q92 lever AGR bit 2: a FRESH prompt's kAdmitWait is the room gate's (admit_one); the room the
                 * pool lacks for it is not asked again for every request behind it, and none of them takes the room it
                 * waits for (first come, first seated, as vLLM's waiting queue) */
                if ((agr_ & 2) && s.req->state != ReqState::Preempted) {
                    ++agr_n_[1];
                    aw_end = kAwBehind;   /* tp8 loop P68: the ones behind it wait behind a refused request */
                    p84_beh_card_ = !free_cards_.empty(); p84_beh_room_ = p84_beh_card_ ? budget : 0;   /* tp8 loop P84 */
                    p84_head_ = kP84HeadPool;
                    break;
                }
                ++at;
                continue;
            }
            /* An overdue preempted prefill on an idle engine that still cannot be admitted will
             * not become admissible by waiting: nothing is running to finish and free the pool.
             * Fail it (spec §17) and ask the next request, instead of parking the step loop. Not
             * when this step admitted someone ahead of it (the budget or a card went to them) or
             * the refusal is a restore waiting a step for deferred releases: both clear by the
             * next step, and failing them lost two of ten preempted requests under KV pressure
             * once their prompts were published at the preemption (1. 11. 2026). */
            /* tp8 loop D53: and no OTHER lane runs either (pool_idle): under lanes another lane's running requests hold the
             * shared pool and free it as they finish -- failing here lost 2 of 10 requests in pp_e2e's preemption case. */
            if (as < 0 && pool_idle() && plan_.e.empty() && !admit_next_step_ && s.req &&
                s.req->state == ReqState::Preempted && preempt_wait_overdue(s)) {
                RAD_WARN("request %llu failed: overdue preempted prefill could not be admitted "
                         "with nothing running (%s)",
                         (unsigned long long)s.req->id, rad_strerror(as));
                close_request(s, ReqState::Failed, "preempt_admission", false, true, as,
                              "overdue preempted prefill could not be admitted on an idle engine");
                continue;
            }
            if (as < 0) {                          /* head of line: do not admit behind it */
                adm_note(s, as == RAD_E_FULL ? (aw_nocard ? kAwCard : kAwBudget) : kAwOther);   /* tp8 loop P68 */
                aw_end = kAwBehind;
                /* tp8 loop P86 (lever LBA): refused for the budget -- a free card left and not a restore's wait */
                lba_budget_head = as == RAD_E_FULL && !aw_nocard && !free_cards_.empty() && !admit_next_step_;
                /* tp8 loop P84: the budget it left the ones behind it (none without a free card), and why it was refused */
                p84_beh_card_ = !free_cards_.empty(); p84_beh_room_ = p84_beh_card_ ? budget : 0;
                p84_head_ = as != RAD_E_FULL ? kP84HeadOther
                          : aw_nocard || (s.card < 0 && free_cards_.empty()) ? kP84HeadCard
                          : admit_next_step_ ? kP84HeadRestore
                          : took_.empty() ? kP84HeadBudget : kP84HeadBudgetAdm;
                break;
            }
            if (admit_full_ > s.sched_tokens && capped_at < 0) {
                capped_at = (int32_t)plan_.e.size();
                capped_full = admit_full_;
            }

            Request& r = *s.req;
            StepEntry e;
            e.req = &r;
            e.seq = r.id;
            e.slot = slot;
            e.card = s.card;
            e.n_tokens = s.sched_tokens;
            e.ctx_len = (int32_t)r.n_computed;
            e.n_spec = 0;
            /* The sampler sizes its staging off the Request's own window, and a request back from
             * preemption may still carry a drafter's proposal. */
            r.n_draft = 0;
            r.draft = nullptr;
            r.draft_parent = nullptr;
            e.n_accepted = 1;               /* one-based; a prefill rolls nothing back */
            e.conv_cursor = s.conv_cursor;
            e.draft = s.draft;
            e.n_draft = 0;
            e.is_prefill = true;
            e.cr_replay = r.cr_end > r.n_computed;   /* lever PSK-CR */
            e.produces_token = (r.n_computed + s.sched_tokens >= s.seq_len());
            /* admit_one just set ckpt_src, and this is the entry it applies to. Consumed once:
             * restoring again on a later chunk would rewind the recurrence to the hit. */
            e.ckpt_restore = s.ckpt_src;
            s.ckpt_src = -1;
            if (s.pending_ckpt > 0)
                reserve_ckpt(e, r, s.pending_ckpt, (int32_t)(s.pending_ckpt - r.n_computed - 1));
            s.entry = (int32_t)plan_.e.size();
            plan_.e.push_back(e);
            plan_.n_tok += s.sched_tokens;
            budget -= s.sched_tokens;
            took_.push_back(at);
            ++at;
        }
        /* tp8 loop P68: the walk ended on its own condition with requests left: the plan's sequences or its budget */
        if (aw_end < 0 && at < waiting_.size())
            aw_end = (int64_t)plan_.e.size() >= cfg_.max_seqs ? kAwSeqs : kAwBudget;
        /* tp8 loop P86 (lever LBA, fn4 pp_long_bg + 128 x k): the walk stopped at a head refused for budget (or ran out of budget)
         * while LBG took rows out of this plan before it (lane_lba_early) -- it goes on from that head over the queue for FRESH requests
         * whose uncached rest is ONE whole alone piece of <= 256 x k rows (admit_one's whole_max path, lever DST's: the piece one process
         * plans there, rule A) on the budget plus those rows, keeping one free card for a request it leaves waiting ahead (the head
         * keeps its place: no long prompt is admitted here). A request found not to be such a rest is not asked by LBA again (lba_no);
         * at most kLbaAsks asks a plan (each may look its prefix up). Each admitted rest then goes the M8 / RBG / RBH way of any
         * newcomer beside decode rows (lane_split_own). */
        if (lba_rows_ > 0 && at < waiting_.size() && (lba_budget_head || aw_end == kAwBudget)) {
            constexpr int kLbaAsks = 8;
            const int64_t N = fn4::long_bg_lba_rows(fn4::pp_long_bg());
            bool kept = false;   /* a request this walk left waiting ahead of the next one: one free card stays for it */
            int asks = 0;
            for (size_t i = at; i < waiting_.size() && N > 0 && asks < kLbaAsks && (int64_t)plan_.e.size() < cfg_.max_seqs; ++i) {
                const int64_t room = budget + lba_kept_;   /* tp8 loop P107b: the rows given back are in budget already */
                if (room < std::max<int64_t>(geo_.quantum, 1)) break;
                const int32_t slot = waiting_[i];
                SchedReq& s = *reqs_[(size_t)slot];
                if (!s.req || s.req->embed || s.req->media || s.req->state == ReqState::Preempted || s.lba_no || srf_holds(s) || srb_holds(s) ||
                    (pub_hold_us_ > 0 && pub_holds(s)) || (noa_disp_ && !s.noa_starved) ||
                    (ctx_limit_ > 0 && s.seq_len() >= ctx_limit_)) {
                    kept = true;
                    continue;
                }
                if (s.card < 0 && free_cards_.size() < (kept ? (size_t)2 : (size_t)1)) break;
                ++asks;
                if (hn_on_) ++hn_.asked;
                ++adm_.asked;   /* tp8 loop D88 */
                /* DST's own state stays DST's: its whole path with no bypass_total (admit_one sets bypass_no where the rest is not such a
                 * piece; that is LBA's lba_no here) */
                const bool bn = s.bypass_no;
                const int64_t bt = bypass_total_, nbr = n_bypass_refused_;
                bypass_total_ = 0;
                s.bypass_no = false;
                admit_full_ = 0;
                admit_next_step_ = false;
                const int as = admit_one(s, room, 0, N);
                const bool no = s.bypass_no;
                s.bypass_no = bn;
                bypass_total_ = bt;
                n_bypass_refused_ = nbr;
                if (as != RAD_OK) {
                    if (no) s.lba_no = true;
                    if (lanes_) lanes_->note_lba_ask_locked(as, no, 0);
                    kept = true;
                    continue;
                }
                Request& r = *s.req;
                StepEntry e;
                e.req = &r;
                e.seq = r.id;
                e.slot = slot;
                e.card = s.card;
                e.n_tokens = s.sched_tokens;
                e.ctx_len = (int32_t)r.n_computed;
                e.n_spec = 0;
                r.n_draft = 0;
                r.draft = nullptr;
                r.draft_parent = nullptr;
                e.n_accepted = 1;
                e.conv_cursor = s.conv_cursor;
                e.draft = s.draft;
                e.n_draft = 0;
                e.is_prefill = true;
                e.cr_replay = r.cr_end > r.n_computed;   /* lever PSK-CR (never here: a replay's rest is not one whole piece) */
                e.produces_token = (r.n_computed + s.sched_tokens >= s.seq_len());
                e.ckpt_restore = s.ckpt_src;
                s.ckpt_src = -1;
                if (s.pending_ckpt > 0)
                    reserve_ckpt(e, r, s.pending_ckpt, (int32_t)(s.pending_ckpt - r.n_computed - 1));
                s.entry = (int32_t)plan_.e.size();
                plan_.e.push_back(e);
                plan_.n_tok += s.sched_tokens;
                budget -= s.sched_tokens;
                took_.push_back(i);
                s.lst.lba = 1;
                if (lanes_ && lanes_->note_lba_ask_locked(RAD_OK, false, s.sched_tokens))
                    RAD_INFO("lanes: lever LBA (fn4 pp_long_bg + 128 x k, tp8 loop P86): request %llu's whole rest [%d, %d) admitted on lane %d past "
                             "a head refused for budget, on the %lld rows LBG took out of the plan before the walk -- the first such "
                             "admission of the run", (unsigned long long)r.id, (int)e.ctx_len, (int)(e.ctx_len + e.n_tokens), lane_,
                             (long long)lba_rows_);
            }
        }
        /* tp8 loop P107b (lever HRB): a plan that gave rows back -- the requests its walk admitted (the LBA asks' included) */
        if (lba_back_ > 0 && lanes_) lanes_->note_hrb_adm_locked((int64_t)took_.size());
        /* lever CBH's mix counts (any setting): steps that admitted two or more waiting requests, and steps that admitted one */
        if (took_.size() >= 2) { ++cbh_n_[7]; cbh_n_[8] += (int64_t)took_.size(); }
        else if (took_.size() == 1) ++cbh_n_[9];
        if (!took_.empty()) {
            for (size_t i : took_) queue_insert(running_, waiting_[i]);
            size_t w = 0, k = 0;
            for (size_t i = 0; i < waiting_.size(); ++i) {
                if (k < took_.size() && took_[k] == i) { ++k; continue; }
                waiting_[w++] = waiting_[i];
            }
            waiting_.resize(w);
        }
    }
    /* tp8 loop P68: every fresh waiting request of this lane that this plan did not admit and the walk did not name: the plan's why */
    if (aw_on) {
        const int why = preempted_here ? kAwPre : cb_held ? kAwCbh : hold_prefill && !bypass ? kAwHold : aw_end >= 0 ? aw_end : kAwOther;
        for (int32_t slot : waiting_)
            if (SchedReq* q = reqs_[(size_t)slot].get(); q && q->req && !q->admitted_us && q->lst.adm_tag != adm_walk_) adm_note(*q, why);
    }

    /* Budget the held-back chunk reserved for others but they did not use goes back to it. The
     * reserve is a forecast: a decode row drafts less than its window, an admission is refused,
     * a step preempts and skips admission. A chunk held to the stager's floor in a step with
     * nothing else is the slow pass the floor exists to avoid, so the unused budget is returned,
     * as far as plan_chunk allows and only if the pool grants the blocks without preempting. */
    if (capped_at >= 0) {
        StepEntry& e = plan_.e[(size_t)capped_at];
        const Request& r = *e.req;
        SchedReq& s = *reqs_[(size_t)e.slot];
        const int64_t had = e.n_tokens;
        /* An explicit --busy-prefill-chunk N is a ceiling, not a forecast: the chunk grows back
         * to it at most. */
        int64_t limit = std::min(capped_full, had + budget);
        if (cfg_.busy_prefill_chunk > 0) limit = std::min(limit, std::max(had, cfg_.busy_prefill_chunk));
        int64_t ckpt = -1;
        const int64_t grown = e.ckpt_slot < 0 && limit > had
            ? plan_chunk(r.n_computed, chunk_end(r, s.seq_len()), limit, &ckpt, r.checkpoint_at, &r)
            : had;
        psk_ckpt(s, s.seq_len(), &ckpt);   /* lever PSK design 2: a snapshot at a target only */
        bool bt_ok = true;   /* VRAM audit 26.11. lever SBT: the grown chunk inside the block tables' rule, else it stays */
        if (grown > had && bt_gate()) {   /* lever PSG too */
            e.n_tokens = (int32_t)grown;
            bt_ok = bt_prefill_fits(nullptr);
            e.n_tokens = (int32_t)had;
            if (!bt_ok) ++bt_n_[2];
        }
        if (grown > had && bt_ok && kv_->ensure_from(r.id, r.n_computed + grown, r.n_computed) >= 0) {
            e.n_tokens = (int32_t)grown;
            e.produces_token = (r.n_computed + grown >= s.seq_len());
            if (ckpt > 0) reserve_ckpt(e, r, ckpt, (int32_t)(ckpt - r.n_computed - 1));
            s.sched_tokens = (int32_t)grown;
            plan_.n_tok += grown - had;
            budget -= grown - had;
        }
        if (e.n_tokens < capped_full) ++m_.prefill_chunks_capped;
    }

    /* tp8 S5: the pieces other lanes lent this one (lanes.cpp) */
    if (lanes_) lane_take_inbox();
    if (plan_.e.empty()) { interleave_left_ = 0; held_prefill_ = 0; return nullptr; }
    /* tp8 loop R79 (lever LBT, fn4 pp_long_bg + 16): under this lane's prefill hold, prompts' next chunks for the idle BG lanes only
     * (lane_split_own lends or drops them; never run here) */
    if (lanes_ && !preempted_here) lane_lbt_plan(hold_prefill);

    /* Decode rows first, so each half is contiguous. The running loop walks `running_` in
     * priority order, interleaving the two kinds; sorted, a block can issue the recurrent path
     * over one run of sequences and the chunked path over the other. cu_seqlens holds absolute
     * row offsets, so a sub-array needs no rebasing (RadBatch::n_seq_decode).
     *
     * Stable, so each half keeps the scheduler's order. `s.entry` indexes this vector and was
     * assigned before the sort, so every one is rewritten here; a stale index makes a request
     * read another's result. */
    {
        part_.clear();
        size_t w = 0;
        for (size_t i = 0; i < plan_.e.size(); ++i) {
            if (plan_.e[i].is_prefill) part_.push_back(plan_.e[i]);
            else plan_.e[w++] = plan_.e[i];
        }
        for (const StepEntry& e : part_) plan_.e[w++] = e;
    }
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        StepEntry& e = plan_.e[i];
        if (e.slot >= 0 && (size_t)e.slot < reqs_.size()) reqs_[(size_t)e.slot]->entry = (int32_t)i;
    }
    /* Lever CAP48: the decode rows held to the cap, after the whole step was planned (cap_rows) and before anything below
     * reads a decode entry's rows (the phase counts, the card's acceptance rows, PSK's decode rows, the build). */
    (void)cap_rows(plan_, /*ahead=*/false);

    /* Phase from what was scheduled; the run phase indexes bucket tables by it. A step with one
     * prefill chunk is MIXED, not DECODE, or it would pick the skinny-GEMM band for a large
     * GEMM. */
    bool any_pf = false; int64_t n_dec = 0;
    for (const StepEntry& e : plan_.e) { if (e.is_prefill) any_pf = true; else ++n_dec; }
    plan_.phase = any_pf && n_dec ? RAD_PHASE_MIXED
                : any_pf         ? RAD_PHASE_PREFILL
                                 : RAD_PHASE_DECODE;

    /* Step-shape counters. `steps_mixed` / `steps` shows how often a step carries both kinds of
     * row. `decode_rows_unspeculated` counts every decode row that took no draft, whatever the
     * reason (depth 0, an ineligible request, nothing to propose). */
    switch (plan_.phase) {
        case RAD_PHASE_PREFILL: ++m_.steps_prefill; break;
        case RAD_PHASE_MIXED:   ++m_.steps_mixed;   break;
        default:                ++m_.steps_decode;  break;
    }
    if (il_now_ != 0) {
        /* Armed only while a prompt continues past this step: after a last chunk nothing is left
         * to interleave, and holding would only keep the next request out. */
        bool continues = false;
        for (const StepEntry& e : plan_.e)
            if (e.is_prefill && !e.produces_token && e.home < 0) continues = true;
        /* lever DST: a held step that admitted a short request (sched_short_bypass) is still one of the hold's steps */
        if (any_pf && !hold_prefill) interleave_left_ = any_decoding && continues ? interleave_steps() : 0;
        else if (interleave_left_ > 0) --interleave_left_;
        if (held_prefill_ > 0) ++m_.steps_held;
    }
    /* tp8 S5: this lane's chunks cut into one piece a lane (lanes.cpp), after the interleave read them whole */
    if (lanes_) {
        /* tp8 loop P84 (log only): the rows lane_split_own takes out of this lane's own step (lent whole / in pieces), added to the
         * room the walk's refused head left the requests filed behind it */
        int64_t own0 = 0;
        if (!p84_beh_.empty())
            for (const StepEntry& e : plan_.e) own0 += e.home < 0 ? e.n_tokens : 0;
        lane_split_own();
        if (!p84_beh_.empty()) {
            int64_t own1 = 0;
            for (const StepEntry& e : plan_.e) own1 += e.home < 0 ? e.n_tokens : 0;
            const int64_t room = p84_beh_card_ ? p84_beh_room_ + std::max<int64_t>(0, own0 - own1) : 0;
            for (int32_t slot : p84_beh_)
                if (slot >= 0 && (size_t)slot < reqs_.size() && reqs_[(size_t)slot]) p84_file(*reqs_[(size_t)slot], kP84BehindLent, room);
            p84_beh_.clear();
        }
    }
    /* VRAM audit 26.11. track B, lever SBT: the composition rule over the whole plan as it will run (after the lanes' cut);
     * held rows wait a step (bt_trim). Inert unless RADIANCE_STEP_BT_TOKENS capped a region. Lever PSG (dev1129 KVS) first: lent
     * prompt pieces past its guard go back to their inbox (psg_trim; inert unless RADIANCE_KVRAM_PSR_GUARD=1 under PSR). */
    if (kvram_psg_tokens() > 0) {
        const size_t before = plan_.e.size();
        psg_trim();
        if (plan_.e.size() != before) {
            any_pf = false;
            n_dec = 0;
            for (const StepEntry& e : plan_.e) { if (e.is_prefill) any_pf = true; else ++n_dec; }
            plan_.phase = any_pf && n_dec ? RAD_PHASE_MIXED : any_pf ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
        }
    }
    if (builder_.bt_capped()) {
        bt_trim();
        if (bt_held_ > 0) {
            any_pf = false;
            n_dec = 0;
            for (const StepEntry& e : plan_.e) { if (e.is_prefill) any_pf = true; else ++n_dec; }
            plan_.phase = any_pf && n_dec ? RAD_PHASE_MIXED : any_pf ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
        }
    }
    /* tp8 loop P107: a prompt whose time-hold episode is open and whose chunk runs home in this step -- the episode ends (home) */
    if (lanes_)
        for (const StepEntry& e : plan_.e)
            if (e.home < 0 && e.is_prefill && e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot] &&
                reqs_[(size_t)e.slot]->long_ep_us > 0)
                long_ep_end(*reqs_[(size_t)e.slot], /*lent=*/false);
    /* tp8 loop P107 (PREFILL round 105, reading aid): a running prompt with an open time-hold episode whose chunk this plan neither took
     * through an LBG walk nor planned -- by why (SchedReq::ep_unwalked) */
    if (lanes_)
        for (int32_t slot : running_) {
            if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) continue;
            SchedReq& s = *reqs_[(size_t)slot];
            if (!s.req || s.long_ep_us <= 0 || s.long_walk_tag == plan_tag_) continue;
            bool in = false;
            for (const StepEntry& e : plan_.e) in = in || (e.slot == slot && e.is_prefill);
            if (!in) ++s.ep_unwalked[s.srb_tag == plan_tag_ ? 0 : hold_prefill ? 1 : 2];
        }
    /* tp8 loop P77 (lever RBH): a held restore that runs home in this step (the hold's bound ran out, or no lending walk took it) restores
     * from its pinned slot here; the pin goes at this lane's next plan (lane_plan_begin: this step has committed by then) */
    if (lanes_)
        for (const StepEntry& e : plan_.e)
            if (e.home < 0 && e.ckpt_restore >= 0 && e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot] &&
                reqs_[(size_t)e.slot]->rbh_pin == e.ckpt_restore) {
                SchedReq& h = *reqs_[(size_t)e.slot];
                rbh_unpin_.push_back(h.rbh_pin);
                h.rbh_pin = -1;
                h.long_hold_us = 0;
                lanes_->note_rbh_home_locked();
            }
    for (const StepEntry& e : plan_.e)
        if (!e.is_prefill && e.n_spec == 0) ++m_.decode_rows_unspeculated;
    plan_.n_seq_decode = n_dec;
    plan_.n_tok_decode = 0;
    for (int64_t i = 0; i < n_dec; ++i) plan_.n_tok_decode += plan_.e[(size_t)i].n_tokens;
    /* The rows the card's acceptance reads (advance.h), in final order: each entry's token row of
     * its first verified position, its first sampled row, and its draft count. Entries that
     * produce a token get 1 + n_spec sampled rows each, in the order the builder writes out_ids
     * and the engine reads them back. */
    {
        int64_t k = 0;
        int32_t row = 0;
        for (StepEntry& e : plan_.e) {
            e.dev_tok = (int32_t)(k + e.n_tokens - 1 - e.n_spec);
            e.dev_out = e.produces_token ? row : -1;
            e.dev_aux = e.n_spec | (fal_eos_bit && e.req && e.req->ignore_eos ? (int32_t)kAdvAuxKeepEos : 0);
            if (e.produces_token) row += 1 + e.n_spec;
            k += e.n_tokens;
        }
    }
    /* Every snapshot this step restores from must still be in the store. The prefix cache keeps a
     * handed-out snapshot's slot until the next step begins (PrefixCache::begin_step), so this
     * should always hold; it is checked because restoring from a released slot reads another
     * session's state. A step that fails it is abandoned like a failed staging (below): the
     * request gives its hit back and is prefilled again. */
    bool lost_restore = false;
    for (const StepEntry& e : plan_.e) {
        if (e.ckpt_restore < 0 || kv_->checkpoint_held(e.ckpt_restore)) continue;
        /* tp8 loop P67 (lever RBG): another lane's piece restores from a snapshot pinned at its lend -- a lost one is a pin defect,
         * and its home's request cannot be given back from here: the pipeline stops, named, instead of retrying it forever */
        if (e.home >= 0 && lanes_) {
            lanes_->note_broken_locked(fmt("lane %d: request %llu's piece at %d (lane %d's) was to restore from checkpoint slot %d, which the "
                                           "store no longer holds although it was pinned at its lend (lever RBG, tp8 loop P67)", lane_,
                                           (unsigned long long)e.seq, (int)e.ctx_len, (int)e.home, (int)e.ckpt_restore));
            lost_restore = true;
            continue;
        }
        RAD_ERR("sequence %llu was to resume from checkpoint slot %d, which the store no longer "
                "holds; its hit is given back and its prompt prefilled again",
                (unsigned long long)e.seq, (int)e.ckpt_restore);
        lost_restore = true;
    }

    /* Lever PSK design 2: the plan the plugin cuts this pass by (psk_plan; Engine::psk_release hands it over), per
     * prefill entry in the batch's order: its next target less its chunk's end, or kPskNoPlan. */
    psk_step_ = -1;
    psk_dec_ = 0;
    psk_ahead_.clear();
    psk_rows_.clear();
    psk_flags_.clear();
    {
        bool planned = false;
        for (const StepEntry& e : plan_.e) {
            if (!e.is_prefill) { psk_dec_ += e.n_tokens; continue; }
            const SchedReq* sr = e.slot >= 0 && (size_t)e.slot < reqs_.size() ? reqs_[(size_t)e.slot].get() : nullptr;
            /* tp8 loop P6: a chunk another lane lent this one (StepEntry::home, slot -1) is planned by its home's request
             * -- its latched PSK targets. Without it the lent chunk had no plan and the plugin ran design 1's cone there
             * (layers 21..39 over its own end's 2,464 .. 160 rows, which design 2 skips in a body chunk): every lent chunk
             * of a cold prompt cost a cone on top of its body (cards lq12: 2048-row chunks every ~282 ms, the stages
             * overlapping ~15 %). Design 1 computes a superset of design 2's rows, so the answers were the same. */
            if (!sr && e.home >= 0 && lanes_)
                if (const Scheduler* h = lanes_->lane(e.home)) {
                    auto it = h->by_id_.find(e.seq);
                    if (it != h->by_id_.end() && (size_t)it->second < h->reqs_.size()) sr = h->reqs_[(size_t)it->second].get();
                }
            int32_t a = kPskNoPlan, fl = 0;
            if (sr && sr->req && sr->psk_k > 0) {
                const int64_t from = e.ctx_len, end = from + e.n_tokens;
                a = (int32_t)(psk_next_target(*sr, from, sr->seq_len()) - end);
                /* lever PSK-CR: a replay chunk's one target is the replay's end */
                if (e.cr_replay && sr->req->cr_end >= end) {
                    a = (int32_t)(sr->req->cr_end - end);
                    fl = kPskFlagReplay;
                }
                planned = true;
            }
            psk_ahead_.push_back(a);
            psk_rows_.push_back(e.n_tokens);
            psk_flags_.push_back(fl);
        }
        if (planned) { psk_step_ = step_; ++m_.psk_planned_steps; }
    }
    step_start_ = std::chrono::steady_clock::now();
    const RadBatch* b = lost_restore ? nullptr : builder_.build(plan_, *kv_, step_);
    if (!b) {
        /* Staging failed. Nothing was computed, so nothing is committed and n_computed did not
         * advance: the next step re-schedules the same chunks on the KV already allocated. The
         * step is not left open, or the engine would deadlock waiting for its commit.
         *
         * A restore cannot be re-scheduled: the entry consumed its checkpoint slot, and the next
         * step would run on as if the recurrent state were in place. Such a request gives its
         * hit back and returns to the queue for a fresh lookup. */
        /* tp8 S5: another lane's pieces go back to this lane's inbox, their home lane holding their
         * sequences (lent_pending) until this lane plans them again: never run out of position order. */
        if (lanes_) {
            lane_return_pieces();
            lane_unsplit_own();   /* tp8 S5 review: and this lane's own cut */
        }
        for (StepEntry& e : plan_.e) {
            if (e.home >= 0) continue;
            SchedReq& s = *reqs_[(size_t)e.slot];
            s.entry = -1;
            if (e.ckpt_restore < 0 || !s.req) continue;
            undo_hit(s);
            s.running = false;
            s.req->state = ReqState::Waiting;
            queue_erase(running_, s.slot);
            queue_insert(waiting_, s.slot);
        }
        plan_.reset();
        step_open_ = false;
        return nullptr;
    }
    /* lever NOA's step counts: a step carrying a NOA piece; every step with prefill rows by its prefill entries */
    {
        int64_t npf = 0;
        for (const StepEntry& e : plan_.e) npf += e.is_prefill ? 1 : 0;
        if (npf > 0) ++noa_n_[5 + std::min<int64_t>(npf, 4)];
        if (noa_pieces_now_ > 0) ++noa_n_[5];
    }
    ++step_;
    step_open_ = true;
    return b;
}

/* ------------------------------------------------------------------ media */
bool Scheduler::prefill_continues() const {
    std::lock_guard<std::mutex> lk(mu_);
    /* Only the step being released has a plan to read. Between a commit and the next step (an
     * encoder pass is prepared there) `plan_` is the committed step's, whose requests in_step() no
     * longer holds: a cancel and reap may have released one. */
    if (stage_rows_ <= 0 || !step_open_) return false;
    /* The next step is held to decode rows (--prefill-interleave): experts staged for a chunk now
     * would be dropped by that step. */
    if (interleave_left_ > 0) return false;
    for (const StepEntry& e : plan_.e) {
        if (!e.is_prefill || e.slot < 0 || (size_t)e.slot >= reqs_.size() || !reqs_[(size_t)e.slot])
            continue;
        const int64_t left = reqs_[(size_t)e.slot]->seq_len() - ((int64_t)e.ctx_len + e.n_tokens);
        if (left >= stage_rows_) return true;
    }
    return false;
}

bool Scheduler::prefill_has_more() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (stage_rows_ <= 0 || !step_open_) return false;
    /* As prefill_continues, without the interleave test: the chunk leaves at least the stager's
     * smallest pass of its prompt for a later step (a tail of a few rows is not a continuation). */
    for (const StepEntry& e : plan_.e) {
        if (!e.is_prefill || e.slot < 0 || (size_t)e.slot >= reqs_.size() || !reqs_[(size_t)e.slot])
            continue;
        const int64_t left = reqs_[(size_t)e.slot]->seq_len() - ((int64_t)e.ctx_len + e.n_tokens);
        if (left >= stage_rows_) return true;
    }
    return false;
}

bool Scheduler::media_ready(SchedReq& s) {
    bool ready = true;
    for (mm::Placed& p : s.req->media->items) {
        mm::Item& it = *p.item;
        if (it.encoded) continue;
        ready = false;
        if (!it.queued) {
            it.queued = true;
            enc_want_.push_back(p.item);
        }
    }
    return ready;
}

bool Scheduler::encodes_pending() const {
    std::lock_guard<std::mutex> lk(mu_);
    return !enc_want_.empty();
}

void Scheduler::take_encodes(std::vector<std::shared_ptr<mm::Item>>* out) {
    std::lock_guard<std::mutex> lk(mu_);
    out->clear();
    out->swap(enc_want_);
}

/* ------------------------------------------------------------------ the step's head depth */
void Scheduler::draft_cycle() {
    if (!draft_.adaptive()) return;
    /* The rows the opening step will decode: every running sequence past its prompt. Those that
     * may speculate choose D through their estimates; the rest emit one token each, which still
     * counts in the step's yield and cost. A sequence still prefilling is neither. */
    draft_est_.clear();
    int n_rows = 0;
    for (int32_t slot : running_) {
        SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req || !s.running) continue;
        const Request& r = *s.req;
        if (r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < s.seq_len()) continue;
        ++n_rows;
        if (r.may_speculate) draft_est_.push_back(&s.adapt);
    }
    (void)draft_.plan_step(draft_est_.data(), (int)draft_est_.size(), n_rows);
    /* Lever DL: the lend's state this cycle opens under (the movers last moved it in the previous
     * step's balance), for step_finished's sample. */
    if (lend_view_) {
        uint64_t ch = 0;
        dl_state_ = lend_view_(&ch);
        dl_cycles_ = ch != dl_changes_ ? 0 : dl_cycles_ + 1;
        dl_changes_ = ch;
        if (dl_state_ == DraftController::kLendLent) ++lent_cycles_;
    }
}

/* ------------------------------------------------------------------ the next step */
void Scheduler::expect_draft(uint64_t id, int n) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return;
    SchedReq& s = *reqs_[(size_t)it->second];
    /* Under the adaptive window the rounds ran for the deepest sequence; this one verifies the
     * first of them up to its own window. That is the cap serial_begin used: nothing commits
     * between the two, and D is the cycle's (draft_cycle). */
    if (draft_.adaptive() && n > 0) {
        const int cap = draft_cap(s);
        if (n > cap) n = cap;
    }
    s.draft_next = n > 0 ? n : 0;
}

void Scheduler::draft_conf_begin() {
    std::lock_guard<std::mutex> lk(mu_);
    if (++conf_gen_ == 0) conf_gen_ = 1;
}

void Scheduler::draft_windows(const uint64_t* ids, int n, int* w) {
    std::lock_guard<std::mutex> lk(mu_);
    for (int i = 0; i < n; ++i) {
        auto it = by_id_.find(ids[i]);
        w[i] = it == by_id_.end() || !reqs_[(size_t)it->second] ? -1 : draft_cap(*reqs_[(size_t)it->second]);
    }
}

void Scheduler::set_draft_conf(uint64_t id, int n, bool replace) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end() || conf_gen_ == 0) return;
    SchedReq& s = *reqs_[(size_t)it->second];
    s.conf_n   = n < 0 ? 0 : n;
    s.conf_gen = conf_gen_;
    s.conf_rep = replace;
}

const RadBatch* Scheduler::step_next() {
    std::lock_guard<std::mutex> lk(mu_);
    const RadBatch* b = step_next_locked();
    if (!b)
        for (const StepEntry& e : plan_.e)
            if (e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot]) {
                reqs_[(size_t)e.slot]->draft_next = 0;
                reqs_[(size_t)e.slot]->cap_cut_next = false;   /* lever CAP48 */
            }
    return b;
}

void Scheduler::set_eog(std::vector<int32_t> ids) {
    std::lock_guard<std::mutex> lk(mu_);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    eog_ = std::move(ids);
}

bool Scheduler::is_eog(int32_t id) const {
    return std::binary_search(eog_.begin(), eog_.end(), id);
}

/* Whether the step just issued likely ends every request it carries: its token and accepted drafts
 * can reach each request's max_tokens, or its drafts hold an end-of-generation id (unless
 * ignore_eos). A step issued ahead behind it would verify nothing, yet the card would run its
 * forward pass and drafter passes, and a request arriving as the reply ends (a client's next turn)
 * would wait behind them, about a decode step of TTFT. A wrong guess costs one step built after
 * the commit instead of before it. */
bool Scheduler::ends_every_request() const {
    for (const StepEntry& e : plan_.e) {
        if (!e.produces_token || e.slot < 0 || (size_t)e.slot >= reqs_.size()) return false;
        const SchedReq& s = *reqs_[(size_t)e.slot];
        if (!s.req || s.req->state != ReqState::Running) return false;
        const Request& r = *s.req;
        const int32_t n_drafts = e.draft ? std::min(e.n_spec, e.n_draft) : 0;
        if (r.max_tokens > 0 && (int64_t)r.output.size() + 1 + n_drafts >= r.max_tokens) continue;
        if (r.ignore_eos || n_drafts == 0) return false;
        bool end = false;
        for (int32_t k = 0; k < n_drafts && !end; ++k) end = is_eog(e.draft[k]);
        if (!end) return false;
    }
    return !plan_.e.empty();
}

const RadBatch* Scheduler::step_next_locked() {
    if (!step_open_ || next_open_ || plan_.e.empty()) return nullptr;
    /* VRAM audit 26.11. lever SBT: rows the block tables' rule held this step take their turn in the next step() */
    if (bt_held_ > 0) { ++bt_n_[4]; return nullptr; }
    /* An admission is a decision about the pool and the queue that the full step makes -- unless lever CBH holds every
     * waiting request at this step (cbh_decide): the step issued ahead then runs as with nothing waiting, and the full step
     * planned once the hold ends asks the queue. */
    bool cbh_ahead = false;
    int64_t cbh_t = 0;
    if (!waiting_.empty()) {
        if (cbh_ms_ <= 0) return nullptr;
        cbh_t = cbh_now();
        if (cbh_decide(cbh_t) != kCbhHold) return nullptr;
        cbh_ahead = true;
    }
    /* Once the hold is spent, the held chunk goes into the next full step rather than waiting
     * behind decode steps issued ahead. */
    if (held_prefill_ > 0 && interleave_left_ == 0) return nullptr;
    /* Before the loop below, which reserves the next step's KV. */
    if (ends_every_request()) return nullptr;
    /* The hybrid (scheduler.h): a sequence whose lookup matches long on the text committed so far
     * verifies the lookup's proposal next, which only step() can plan, after the commit. */
    if (hybrid_on() && draft_.head_runs()) {
        for (const StepEntry& e : plan_.e) {
            if (e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
            SchedReq& s = *reqs_[(size_t)e.slot];
            if (!s.req || !s.req->may_speculate) continue;
            int32_t look[RAD_SCHED_MAX_SPEC];
            int match = 0;
            if (lookup_into(s, draft_.next_depth(), look, &match, hybrid_match_) > 0 &&
                match >= hybrid_match_) {
                ++hybrid_unahead_;
                return nullptr;
            }
        }
    }

    plan_next_.reset();
    plan_next_.spec_is_tree = tree_;
    for (const StepEntry& e : plan_.e) {
        if (e.slot < 0 || (size_t)e.slot >= reqs_.size()) return nullptr;
        SchedReq& s = *reqs_[(size_t)e.slot];
        if (!s.req || s.req->state != ReqState::Running || !s.running) return nullptr;
        /* tp8 loop P57 (lever PRD): a replay step's tokens are the host's stash, not the card's samples */
        if (s.rp_left() > 0) return nullptr;
        Request& r = *s.req;
        /* A mid-prompt chunk continues as a prefill from where the host knows it is. A grammar
         * that cannot rewind decides at commit whether the next step may speculate; one that can,
         * or no grammar, keeps its answer. */
        if (!e.produces_token || !r.speculation_fixed) return nullptr;
        /* A SCORED row (Request::token_scores, a /v1/systemone question) that the step in flight
         * brings to max_tokens gets no step issued ahead: it would run a whole forward pass for a
         * request that finishes at the commit, and max_tokens=1 pays a decode step after its
         * prefill. Scored rows only -- every other decode keeps the step of overlap it had. */
        if (r.token_scores && r.max_tokens > 0 &&
            (int64_t)r.output.size() + 1 >= r.max_tokens) return nullptr;

        /* The furthest context the row can reach: every position this step verifies committed,
         * counted from the last commit rather than this step's own bound (which would add a
         * window of slack per step issued ahead). The card knows the real position; this sizes
         * the pool, the block tables and every host-side ceiling. */
        const int64_t ctx_up = r.n_computed + e.n_tokens;
        const int32_t d      = s.draft_next;
        const int64_t want   = 1 + d;
        if (ctx_limit_ > 0 && ctx_up + want > ctx_limit_) return nullptr;
        if (kv_->ensure_from(r.id, ctx_up + want, r.n_computed) < 0) return nullptr;

        StepEntry n;
        n.req            = &r;
        n.seq            = r.id;
        n.slot           = e.slot;
        n.card           = e.card;
        n.n_tokens       = (int32_t)want;
        n.ctx_len        = (int32_t)ctx_up;
        n.n_spec         = d;
        n.n_accepted     = 1;          /* the card's: StepSlot::n_acc */
        n.conv_cursor    = s.conv_cursor;
        n.draft          = s.draft;    /* published before this step commits (set_draft) */
        /* And the tree drafter's parents, which the card verifies by (ADV_BTAKE took them). */
        n.draft_parent   = tree_ ? s.draft_par : nullptr;
        n.n_draft        = d;
        n.is_prefill     = false;
        n.produces_token = true;
        n.dev            = true;
        plan_next_.e.push_back(n);
        plan_next_.n_tok += want;
        if (d > plan_next_.n_spec) plan_next_.n_spec = d;
    }
    /* Lever CAP48: the step issued ahead held to the cap in force for the step before it (cap_rows; its KV was reserved
     * above for the drafter's count, as a rejected draft's is) */
    (void)cap_rows(plan_next_, /*ahead=*/true);
    plan_next_.phase        = RAD_PHASE_DECODE;
    plan_next_.n_seq_decode = (int64_t)plan_next_.e.size();
    plan_next_.n_tok_decode = plan_next_.n_tok;
    {
        int64_t k = 0;
        int32_t row = 0;
        for (StepEntry& e : plan_next_.e) {
            e.dev_tok = (int32_t)(k + e.n_tokens - 1 - e.n_spec);
            e.dev_out = row;
            e.dev_aux = e.n_spec | (fal_eos_bit && e.req && e.req->ignore_eos ? (int32_t)kAdvAuxKeepEos : 0);
            row += 1 + e.n_spec;
            k += e.n_tokens;
        }
    }
    /* VRAM audit 26.11. lever SBT: the step issued ahead inside the block tables' rule (with its own derived passes), or none */
    if (builder_.bt_capped() && !builder_.bt_fits(plan_next_, *kv_, true)) { ++bt_n_[4]; plan_next_.reset(); return nullptr; }
    /* lever PSG (dev1129 KVS): nor past the latent guard */
    if (kvram_psg_tokens() > 0 && !psg_fits(plan_next_, nullptr)) { ++psg_n_[4]; plan_next_.reset(); return nullptr; }
    const RadBatch* b = builder_.build(plan_next_, *kv_, step_);
    if (!b) { plan_next_.reset(); return nullptr; }
    for (size_t i = 0; i < plan_next_.e.size(); ++i)
        reqs_[(size_t)plan_next_.e[i].slot]->entry_next = (int32_t)i;
    next_open_ = true;
    /* tp8 dev D10: under lanes the counter is every lane's (lane 0's), and other lanes plan before this one promotes: the
     * number is taken now, so it names one build on both nodes; promote_next does not take another */
    next_numbered_ = n_lanes_ > 1;
    if (next_numbered_) ++step_;
    if (cbh_ahead) cbh_hold(cbh_t);   /* lever CBH: a step issued while the hold stands */
    return b;
}

/* tp8 loop D80: see scheduler.h. The rows step_next_locked would build, with the committed end in place of the furthest
 * reach: ctx = n_computed (the commit added the accepted drafts and moved the cursor), so the frame a pipeline leader ships
 * carries the positions, contexts and slots the card's ADV_TRUNK writes from its own StepSlot (S.ctx = the same end). The
 * lane must hold exactly the committed step's sequences, every one decoding: otherwise step() (admission, a prompt chunk,
 * a sequence the step did not carry) decides, as without the switch. */
const RadBatch* Scheduler::step_next_post() {
    std::lock_guard<std::mutex> lk(mu_);
    auto refuse = [&](int why) -> const RadBatch* {   /* tp8 loop D80c: counted by why (kPostNo*) */
        ++post_no_[why];
        for (const StepEntry& e : plan_.e)
            if (e.home < 0 && e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot]) {
                reqs_[(size_t)e.slot]->draft_next = 0;
                reqs_[(size_t)e.slot]->cap_cut_next = false;   /* lever CAP48 */
            }
        return nullptr;
    };
    /* just committed (commit() closed the step), nothing planned since, nothing issued ahead */
    if (step_open_ || next_open_ || plan_.e.empty() || plan_.phase != RAD_PHASE_DECODE) return refuse(kPostNoState);
    /* VRAM audit 26.11. lever SBT: rows the block tables' rule held take their turn in step() (counted as the running set's) */
    if (bt_held_ > 0) { ++bt_n_[4]; return refuse(kPostNoOther); }
    if (!waiting_.empty() || held_prefill_ > 0) return refuse(kPostNoQueue);
    /* Every running request is in the step -- or (tp8 loop D80c, RADIANCE_PP_POST_AHEAD=2) AWAY: lent whole to another lane with
     * its whole prompt computed or lent and its first token's piece among them, so nothing in it is this lane's to plan */
    int away = 0;
    if (running_.size() != plan_.e.size()) {
        int other = running_.size() < plan_.e.size() ? 1 : 0;   /* a step's sequence no longer running: step() frees it */
        for (const int32_t slot : running_) {
            bool in = false;
            for (const StepEntry& e : plan_.e) in = in || e.slot == slot;
            if (in) continue;
            const SchedReq* q = slot >= 0 && (size_t)slot < reqs_.size() ? reqs_[(size_t)slot].get() : nullptr;
            if (q && q->req && q->lent > 0 && q->lent_tok && q->req->n_computed + q->lent >= (int64_t)q->req->prompt.size())
                ++away;
            else
                ++other;
        }
        /* counted apart: a lane whose only extra requests are away (what RADIANCE_PP_POST_AHEAD=2 plans; 1 declines it) */
        if (other > 0 || away == 0) return refuse(kPostNoOther);
        if (!post_away_) return refuse(kPostNoAway);
    }
    if (hybrid_on() && draft_.head_runs()) {
        for (const StepEntry& e : plan_.e) {
            if (e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
            SchedReq& s = *reqs_[(size_t)e.slot];
            if (!s.req || !s.req->may_speculate) continue;
            int32_t look[RAD_SCHED_MAX_SPEC];
            int match = 0;
            if (lookup_into(s, draft_.next_depth(), look, &match, hybrid_match_) > 0 && match >= hybrid_match_) {
                ++hybrid_unahead_;
                return refuse(kPostNoHybrid);
            }
        }
    }
    plan_next_.reset();
    plan_next_.spec_is_tree = tree_;
    for (const StepEntry& e : plan_.e) {
        if (e.home >= 0 || e.is_prefill || !e.produces_token) return refuse(kPostNoEntry);
        if (e.slot < 0 || (size_t)e.slot >= reqs_.size() || !reqs_[(size_t)e.slot]) return refuse(kPostNoEntry);
        SchedReq& s = *reqs_[(size_t)e.slot];
        if (!s.req || s.req->state != ReqState::Running || !s.running || s.lent > 0 || s.lent_pending > 0) return refuse(kPostNoEntry);
        if (s.rp_left() > 0) return refuse(kPostNoReplay);   /* lever PRD: a replay step's tokens are the host's stash */
        Request& r = *s.req;
        if (!r.speculation_fixed || r.token_scores || r.embed) return refuse(kPostNoEntry);
        if (r.n_computed < (int64_t)r.prompt.size()) return refuse(kPostNoEntry);
        const int64_t ctx0 = r.n_computed;
        const int32_t d    = s.draft_next;
        const int64_t want = 1 + d;
        if (ctx_limit_ > 0 && ctx0 + want > ctx_limit_) return refuse(kPostNoKv);
        if (kv_->ensure_from(r.id, ctx0 + want, r.n_computed) < 0) return refuse(kPostNoKv);
        StepEntry n;
        n.req            = &r;
        n.seq            = r.id;
        n.slot           = e.slot;
        n.card           = e.card;
        n.n_tokens       = (int32_t)want;
        n.ctx_len        = (int32_t)ctx0;
        n.n_spec         = d;
        n.n_accepted     = 1;          /* the card's: StepSlot::n_acc */
        n.conv_cursor    = s.conv_cursor;
        n.draft          = s.draft;    /* published before this step commits (set_draft) */
        n.draft_parent   = tree_ ? s.draft_par : nullptr;
        n.n_draft        = d;
        n.is_prefill     = false;
        n.produces_token = true;
        n.dev            = true;
        plan_next_.e.push_back(n);
        plan_next_.n_tok += want;
        if (d > plan_next_.n_spec) plan_next_.n_spec = d;
    }
    (void)cap_rows(plan_next_, /*ahead=*/true);
    plan_next_.phase        = RAD_PHASE_DECODE;
    plan_next_.n_seq_decode = (int64_t)plan_next_.e.size();
    plan_next_.n_tok_decode = plan_next_.n_tok;
    {
        int64_t k = 0;
        int32_t row = 0;
        for (StepEntry& e : plan_next_.e) {
            e.dev_tok = (int32_t)(k + e.n_tokens - 1 - e.n_spec);
            e.dev_out = row;
            /* RADIANCE_DRAFT_FORCE_AL (F77): the post-commit step issued ahead (D80) carries the bit as step_next_locked's */
            e.dev_aux = e.n_spec | (fal_eos_bit && e.req && e.req->ignore_eos ? (int32_t)kAdvAuxKeepEos : 0);
            row += 1 + e.n_spec;
            k += e.n_tokens;
        }
    }
    if (builder_.bt_capped() && !builder_.bt_fits(plan_next_, *kv_, true)) {   /* VRAM audit 26.11. lever SBT, as step_next's */
        ++bt_n_[4];
        plan_next_.reset();
        return refuse(kPostNoKv);
    }
    const RadBatch* b = builder_.build(plan_next_, *kv_, step_);
    if (!b) { plan_next_.reset(); return refuse(kPostNoKv); }
    for (size_t i = 0; i < plan_next_.e.size(); ++i)
        reqs_[(size_t)plan_next_.e[i].slot]->entry_next = (int32_t)i;
    next_open_ = true;
    next_numbered_ = n_lanes_ > 1;
    if (next_numbered_) ++step_;
    if (away > 0) ++post_away_n_;   /* tp8 loop D80c */
    return b;
}

void Scheduler::promote_next() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!next_open_) return;
    /* The other place a cycle opens: the step issued ahead becomes current without step(). Its
     * proposals were counted under the last cycle's D; the next ones are drafted under this one. */
    draft_cycle();
    std::swap(plan_, plan_next_);
    plan_next_.reset();
    step_prefill_tok_ = 0;
    step_decode_tok_  = 0;
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        SchedReq& s = *reqs_[(size_t)plan_.e[i].slot];
        s.entry      = (int32_t)i;
        s.entry_next = -1;
        s.draft_next = 0;
        s.cap_cut_next = false;   /* lever CAP48 */
        s.sched_tokens = plan_.e[i].n_tokens;
        if (s.req) {
            s.req->n_draft = plan_.e[i].n_spec;
            s.req->draft = s.draft;
            s.req->draft_parent = tree_ && plan_.e[i].n_spec ? s.draft_par : nullptr;
        }
    }
    ++m_.steps_decode;
    /* A step issued ahead during a hold is one of its decode-only steps. */
    if (interleave_left_ > 0) {
        --interleave_left_;
        if (held_prefill_ > 0) ++m_.steps_held;
    }
    ++m_.steps_ahead;
    for (const StepEntry& e : plan_.e)
        if (e.n_spec == 0) ++m_.decode_rows_unspeculated;
    step_start_ = std::chrono::steady_clock::now();
    if (!next_numbered_) ++step_;
    next_numbered_ = false;
    step_open_ = true;
    next_open_ = false;
}

/* ------------------------------------------------------------------ commit */
/* This may run while the card still runs the drafter's passes behind the step (Engine::StepOut::
 * early). It therefore issues no device work and allocates nothing: what it releases (KV blocks,
 * StepSlot cards, prefix-cache publications) may still be read by those passes, and is reused only
 * by work the engine issues after waiting for step_end_. */
int Scheduler::commit(StepResult& res) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!step_open_) return RAD_E_STATE;
    /* tp8 loop P23b: a BG lane's step commits -- its plan-to-commit time a row (LaneSet::bg_remaining_us_locked) */
    if (lanes_ && (lanes_->is_bg(lane_) || lanes_->relay_bg(lane_))) lanes_->note_bg_commit_locked(lane_, mono_us());
    /* StepResult's counts describe this step only. */
    step_finished_ = 0;
    last_prefill_ids_.clear();
    if (res.n_seq != (int)plan_.e.size()) {
        RAD_ERR("commit of %d sequences against a step of %d", res.n_seq, (int)plan_.e.size());
        return RAD_E_INVAL;
    }
    step_open_ = false;

    /* What the serial bind reads after commit, copied here while the Requests are still held:
     * reap() may release a finished one before finish_serial_drafter runs. */
    committed_.clear();

    const int32_t W = conv_window();

    /* A mixed step leaves decode rows the same replay factors as a decode step (recurrent path
     * over [0, n_seq_decode), chunked over the rest), so their scratch is not invalidated; the
     * next verify needs it for rollback. This relies on step() sorting decode rows first: one
     * sorted into the prefill half would take the chunked path and leave stale factors. */
    for (int i = 0; i < res.n_seq; ++i) {
        const StepEntry& e = plan_.e[(size_t)i];
        /* tp8 S5: another lane's piece in this step: its home lane commits it (lanes.cpp) */
        if (e.home >= 0) {
            if (Scheduler* home = lanes_ ? lanes_->lane(e.home) : nullptr) home->lane_piece_done(e, i, res);
            step_prefill_tok_ += e.n_tokens;
            continue;
        }
        SchedReq& s = *reqs_[(size_t)e.slot];
        Request& r = *s.req;
        if (r.state != ReqState::Running) {
            /* Cancelled between step and commit; its blocks were held until the device finished
             * with them. If the server also reaped it, the sweep at the end of this function
             * returns the slot once every entry is retired. */
            s.entry = -1;
            /* Unless the drafter's snapshot still names it, or the next step carries it: the
             * sweep below, or that step's commit, releases it once nothing does. */
            if (s.pending_free && !block_holds(r.id) && !(next_open_ && s.entry_next >= 0)) {
                free_kv(s);
                s.pending_free = false;
                --n_deferred_;
            }
            committed_.push_back({e.seq, (uint64_t)r.output.size(), false});
            continue;
        }

        /* `ignore_eos` drops the token's termination and nothing else: max_tokens and the stop
         * strings below still end the request. See Request::ignore_eos. */
        bool eos = res.eos && res.eos[i] && !r.ignore_eos;
        /* tp8 loop P57 (lever PRD): this entry replays known output -- its tokens are the stash's, sent to the client before the
         * preemption, and none of them ended the request */
        const bool rp = s.rp_left() > 0;
        if (rp) eos = false;

        bool overflowed = false;
        /* A token whose requested logprobs could not be computed (TokenLogprobs::token -1) fails
         * the request with the reason; that token and everything after it is not sent. */
        bool lp_failed = false;

        /* The snapshot the engine just took is now readable. Marked here, not at reservation
         * (which happens at planning), so a lookup in between cannot adopt a slot still holding
         * the previous tenant's state. A later restore is enqueued on the same stream behind this
         * save, so issuing the copy is enough. */
        if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0 && pc_)
            pc_->commit_checkpoint(r, (int64_t)e.ctx_len + e.ckpt_tok + 1);

        if (e.is_prefill) {
            r.n_computed += e.n_tokens;
            publish_chunk_done(s);   /* tp8 loop D55b (RADIANCE_SCHED_PUB_PROMPT=2; else nothing) */
            /* tp8 prefill P0: chunks of this prompt still in flight in other lanes (SchedReq::lent) start at the
             * committed end (pieces commit in position order), so the keep floor follows it: left at the lend's
             * committed end it kept this chunk's window too, and the home lane's next chunk behind the lent one then
             * needed the window group's blocks over three chunks (F1: 10,240 tokens of a 9,792-token pool). */
            if (s.lent > 0) kv_->set_keep_floor(r.id, r.n_computed);
            /* The chunk is committed: a window group returns its blocks below the window now,
             * not at this sequence's next ensure(), which may be steps away. */
            kv_->trim_window(r.id, r.n_computed);
            step_prefill_tok_ += e.n_tokens;
            server::sink_prompt_progress(r.sink, r.n_computed, (int32_t)r.prompt.size(),
                                         r.n_cached);
            /* Once, when the prompt is fully placed: the usage block's admission accounting.
             * `n_cached` is what the prefix cache supplied. */
            if (r.n_computed >= (int64_t)r.prompt.size()) {
                server::sink_prompt_stats(r.sink, (int32_t)r.prompt.size(), r.n_cached);
                /* From here a decode step reads the ring, and the engine checks the resolve's
                 * overflow. */
                last_prefill_ids_.push_back(r.id);
                publish_prompt_done(s);   /* tp8 loop D55 (off: nothing) */
            }
            if (e.produces_token && res.token && r.embed) {
                /* The answer is the pooled vector the engine already put in the sink; there is
                 * no token to emit, and `eos` ends the request below. */
                if (!s.first_tok_us) s.first_tok_us = mono_us();
            } else if (e.produces_token && res.token && rp) {
                /* lever PRD: the replayed prompt's last row -- its known first output token, nothing sent again */
                lane_prompt_note(s);
                const int64_t d0 = s.rp_diff;
                r.output.push_back(prd_next(s, res.token[i]));
                if (s.rp_diff != d0) ++m_.prd_diff;
                s.conv_cursor = (int32_t)((s.conv_cursor + 1) % (W ? W : 1));
            } else if (e.produces_token && res.token) {
                if (!s.first_tok_us) s.first_tok_us = mono_us();
                lane_prompt_note(s);   /* tp8 prefill P0: the prompt's lanes line (one lane: nothing) */
                r.output.push_back(res.token[i]);
                const TokenLogprobs* lp =
                    res.lp && res.first_row[i] >= 0 && r.sp.n_probs >= 0
                        ? &res.lp[res.first_row[i]] : nullptr;
                if (lp && lp->token < 0) lp_failed = true;
                else overflowed = !server::sink_push(r.sink, res.token[i], lp);
                /* The conv window absorbed this chunk; the cursor advances one committed
                 * position, as in decode. */
                s.conv_cursor = (int32_t)((s.conv_cursor + 1) % (W ? W : 1));
            }
        } else {
            int32_t a = res.n_accepted ? res.n_accepted[i] : 0;
            if (a < 0) a = 0;
            if (a > e.n_spec) a = e.n_spec;
            /* A row issued ahead was staged at the furthest reachable context; it really
             * continued from the committed end. */
            const int64_t ctx0 = e.dev ? r.n_computed : (int64_t)e.ctx_len;

            /* Paged KV rolls back: blocks past the accepted position are freed, since KV written
             * for rejected tokens would be attended to later.
             *
             * Linear state does not. The recurrent state and conv window already absorbed the
             * rejected tokens; libr4d's conv update treats the state cache as a rolling window of
             * width-1 + num_spec entries and reads at the slot the last accepted token left, so a
             * rejection changes the read offset instead of recomputing (spec §10). */
            int64_t valid = ctx0 + 1 + a;
            /* Not while a step issued ahead writes past `valid`; that step's commit rolls back to
             * the end it reaches. */
            if (a < e.n_spec && !(next_open_ && s.entry_next >= 0)) {
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
                if (kv_rollback_test_hook_) kv_rollback_test_hook_(r.id, e.n_spec, a, valid, true);
#endif
                int st = kv_->rollback(r.id, valid);
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
                if (st >= 0 && kv_rollback_test_hook_)
                    kv_rollback_test_hook_(r.id, e.n_spec, a, valid, false);
#endif
                if (st < 0) RAD_WARN("kv rollback for request %llu: %s",
                                     (unsigned long long)r.id, rad_strerror(st));
            }
            s.conv_cursor = (int32_t)((s.conv_cursor + 1 + a) % (W ? W : 1));
            r.n_accepted = a;

            /* Accepted drafts first, then the verified token: the sink is a stream, so order here
             * is order in the client's text.
             *
             * The budget is checked per token, because a verify step emits 1 + a at once.
             * Trimming `output` afterwards would leave the overshoot already streamed, so the
             * same prompt at the same max_tokens would come back longer with speculation. */
            int64_t room = r.max_tokens > 0
                         ? r.max_tokens - (int64_t)r.output.size() : (int64_t)1 << 62;
            /* The context bounds it whatever max_tokens says, including no limit. */
            if (ctx_limit_ > 0 && ctx_limit_ - s.seq_len() < room) room = ctx_limit_ - s.seq_len();
            /* `j` is the token's place in the step's emission: its logprobs row is the entry's
             * j-th, when the request asked for them. */
            auto emit = [&](int32_t t, int32_t j) {
                if (room <= 0) return;
                --room;
                if (!s.first_tok_us) s.first_tok_us = mono_us();
                r.output.push_back(t);
                const TokenLogprobs* lp =
                    res.lp && res.first_row[i] >= 0 && r.sp.n_probs >= 0
                        ? &res.lp[res.first_row[i] + j] : nullptr;
                if (lp_failed || (lp && lp->token < 0)) { lp_failed = true; return; }
                if (!server::sink_push(r.sink, t, lp)) overflowed = true;
            };
            if (rp) {
                /* lever PRD: a replay step -- the accepted proposal is the stash's next tokens (prd_fill), then the known token in
                 * place of the card's sample; nothing sent again. A shortfall in the card's own verify (an acceptance under the
                 * proposal, or another token) is counted: the rows past it are rolled back above and computed again next step. */
                const int64_t d0 = s.rp_diff;
                for (int32_t j = 0; j < a; ++j) r.output.push_back(s.rp_toks[(size_t)s.rp_at++]);
                /* tp8 loop W41: the accept rule stops at an end-of-generation token (advance_impl.h ADV_ACCEPT, accept_greedy
                 * + collect_step's cut), ignore_eos or not -- so where the known token at the cut is one and the card sampled
                 * it, the card agreed with every row (y[0, a] = the known tokens); only another sample, or a cut on any other
                 * known token, is the card's disagreement. (pp_e2e w41: every one of 59 / 115 such steps in the drafted arms
                 * was this cut, the card's token = the known EOG; a d53 reply under ignore_eos holds them too.) */
                const bool eog_cut = a < e.n_spec && is_eog(s.rp_toks[(size_t)s.rp_at]);
                r.output.push_back(prd_next(s, res.token ? res.token[i] : -1));
                if (a < e.n_spec && !eog_cut && s.rp_diff == d0) ++s.rp_diff;
                if (s.rp_diff != d0) ++m_.prd_diff;
                ++s.rp_steps;
                ++m_.prd_steps;
            } else {
            /* On a tree step the accepted drafts are the path's nodes, in path order. */
            const int32_t* path = res.path ? res.path + (size_t)i * RAD_SCHED_MAX_SPEC : nullptr;
            for (int32_t j = 0; j < a; ++j) {
                const int32_t d = path ? path[j] - 1 : j;
                emit(d >= 0 && d < e.n_spec ? s.draft[d] : s.draft[j], j);
            }
            if (res.token) emit(res.token[i], a);
            }
            r.n_computed = valid;
            /* The gate's pending proposal against what this step emitted (lookup.h). */
            if (lookup_gate_on_ && s.look.started) {
                TokenSeq ts;
                ts.a = r.prompt.data();
                ts.na = (int64_t)r.prompt.size();
                ts.b = r.output.data();
                ts.nb = (int64_t)r.output.size();
                lookup_.advance(s.look, ts);
            }
            if (!rp) step_decode_tok_ += 1 + a;   /* lever PRD: a replay's rows are no new tokens */

            if (e.n_spec > 0 && !rp) {   /* lever PRD: its forced proposal says nothing about the drafter */
                draft_.observe(e.n_spec, a);
                if (e.ngram) { acc_look_d_ += e.n_spec; acc_look_a_ += a; }
                else         { acc_head_d_ += e.n_spec; acc_head_a_ += a; }
                if (!e.ngram && frsp_nm_ > 0) {   /* DRAFTER track round 129, probe FRSP (scheduler.h frsp_rank_) */
                    const int32_t* pth = res.path ? res.path + (size_t)i * RAD_SCHED_MAX_SPEC : nullptr;
                    const auto place = [&](int32_t t) {
                        return t >= 0 && (size_t)t < frsp_rank_.size() ? frsp_rank_[(size_t)t] : INT32_MAX;
                    };
                    const auto drafted = [&](int32_t j) {   /* the j-th checked proposal, as emit reads it */
                        const int32_t d = pth ? pth[j] - 1 : j;
                        return place(d >= 0 && d < e.n_spec ? s.draft[d] : s.draft[j]);
                    };
                    int64_t v[fn4::kFrspN] = {};
                    v[0] = 1; v[1] = e.n_spec; v[2] = a; v[3] = 1 + a;
                    const int32_t chk = std::min<int32_t>(a + 1, e.n_spec);
                    for (int k = 0; k < frsp_nm_; ++k) {
                        const int32_t m = frsp_m_[k];
                        int32_t jstar = -1;
                        for (int32_t j = 0; j < chk; ++j) {
                            if (drafted(j) < m) continue;
                            ++v[5 + 3 * k];
                            if (j < a && jstar < 0) jstar = j;
                        }
                        if (jstar >= 0) v[4 + 3 * k] = a - jstar;
                        else if (!pth && a < e.n_spec && res.token && drafted(a) >= m && place(res.token[i]) < m)
                            v[6 + 3 * k] = 1;
                    }
                    fn4::note_frsp_add(v);
                }
                /* And this sequence's own estimate under the adaptive window, only when the head
                 * drafted: a prompt-lookup proposal is accepted on different text by a different
                 * rule. A move takes effect at the next draft; this step's drafter already ran. */
                if (draft_.adaptive() && (!e.ngram || lookup_adapt_)) {
                    const int was = s.adapt.depth;
                    const int now = draft_.adapt_observe(s.adapt, e.n_spec, a);
                    if (now != was && was > 0 && (int)log_level() >= (int)Log::Debug) {
                        char est[8 * RAD_SCHED_MAX_SPEC];
                        int o = 0;
                        for (int j = 0; j < draft_.next_depth() && o < (int)sizeof est - 8; ++j)
                            o += std::snprintf(est + o, sizeof est - (size_t)o, "%s%.2f",
                                               j ? " " : "", (double)s.adapt.a[j]);
                        est[o] = 0;
                        RAD_DEBUG("draft window: request %llu stops at %d, was %d (expected "
                                  "tokens a verify %.3f -> %.3f; acceptance by position %s)",
                                  (unsigned long long)r.id, now, was, draft_.yield(s.adapt, was),
                                  draft_.yield(s.adapt, now), est);
                    }
                }
                m_.draft_tokens += e.n_spec;
                m_.draft_accepted += a;
                server::sink_drafts(r.sink, e.n_spec, a);
            }
        }
        s.n_draft = 0;
        r.n_draft = 0;
        s.entry = -1;
        if (rp && s.rp_left() == 0) prd_close(s);   /* tp8 loop P57: the whole output is back; it decodes on */

        /* A request the next step carries finishes now but keeps its blocks, which that step
         * writes; its commit finds the request not running and returns them. */
        const bool carried = next_open_ && s.entry_next >= 0;

        /* Finish. emit() already stops at max_tokens, so the resize below is a backstop: a >=
         * test that can only be == is easy to break quietly later. */
        if (overflowed) {
            /* The sink has already failed the request; stop generating and return its blocks. */
            close_request(s, ReqState::Failed, "sink_overflow", carried);
        } else if (lp_failed) {
            close_request(s, ReqState::Failed, "logprobs", carried, true, RAD_E_STATE,
                          "the logprobs of a token it generated could not be computed");
        } else if (server::sink_cancelled(r.sink)) {
            /* The client hung up: the blocks go back now (spec §14). */
            close_request(s, ReqState::Cancelled, "cancelled", carried);
        } else if (r.max_tokens > 0 && (int64_t)r.output.size() >= r.max_tokens) {
            r.output.resize((size_t)r.max_tokens);
            close_request(s, ReqState::Finished, "length", carried);
        } else if (ctx_limit_ > 0 && s.seq_len() >= ctx_limit_) {
            /* The context is full: the same finish as max_tokens, since the generation ran out
             * of room. */
            close_request(s, ReqState::Finished, "length", carried);
        } else if (eos) {
            close_request(s, ReqState::Finished, "stop", carried);
        }
        /* -v: a request ended with a step issued ahead behind it, which ends_every_request did not
         * predict. */
        if (carried && r.state != ReqState::Running && (int)log_level() >= (int)Log::Debug) {
            const int32_t acc = res.n_accepted ? res.n_accepted[i] : 0;
            bool drafted_end = false;
            for (int32_t k = 0; e.draft && k < std::min(e.n_spec, e.n_draft); ++k)
                drafted_end = drafted_end || is_eog(e.draft[k]);
            RAD_DEBUG("request %llu ended (%s) with a step issued ahead behind it: %d token(s) "
                      "this step, %d of %d draft(s) accepted, %zu of max_tokens %d, %s",
                      (unsigned long long)r.id, r.finish_reason.c_str(), (int)acc + 1, (int)acc,
                      (int)e.n_spec, r.output.size(), (int)r.max_tokens,
                      drafted_end ? "an end-of-generation id among the drafts"
                                  : "no end-of-generation id among the drafts");
        }
        committed_.push_back({e.seq, (uint64_t)r.output.size(), r.state == ReqState::Running});
    }

    m_.prefill_tokens += step_prefill_tok_;
    m_.decode_tokens += step_decode_tok_;
    ++m_.steps;

    /* Every entry is retired, so anything deferred on this step, or on a drafter snapshot that
     * block_end() / serial_end() has since cleared, can be released: every pass naming them was
     * issued before this step's readback, and the engine waits for the drafter's passes behind it
     * before issuing anything that could reuse what is released here. */
    sweep_deferred();
    res.n_prefill_done = (int)last_prefill_ids_.size();
    res.n_finished     = step_finished_;
    return RAD_OK;
}

/* ------------------------------------------------------------------ the end of a step */
/* Closes the step's timing after the drafter has run. The next step's drafter runs after commit,
 * the first moment its inputs exist, and its rounds are real forward passes; timed at commit they
 * would be charged to nothing, so step time would read short and `decode_tps` high. A caller that
 * drives only commit() (the scheduler tests) gets counters and no timing.
 *
 * The rate is tokens over wall time across a decayed window, not an average of step rates: the
 * host does not wait on the card every step (a prefill chunk that samples nothing commits while
 * the card still runs it), so per-step rates are skewed by short intervals. Wall time runs from
 * the last step's end (so a step issued ahead is counted once), or from this step's start after
 * an idle gap. A step with no tokens of a kind still adds its time, or that rate would freeze.
 *
 * Host timing, always available. Per-op device timing adds synchronisations that change the
 * mover's slot supply, so profiled runs are not comparable (spec §16). */
void Scheduler::step_finished() {
    std::lock_guard<std::mutex> lk(mu_);
    if (step_start_.time_since_epoch().count() == 0) return;   /* no step has run */

    const auto step_end = std::chrono::steady_clock::now();
    const int64_t ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(step_end - step_start_).count();
    m_.step_ns += ns;
    if (plan_.phase == RAD_PHASE_DECODE) {
        m_.step_ns_decode += ns;
        /* The single-sequence floor over the step just timed (rad::DecodeFloor). A mixed step
         * never counts: its decode row shares the step with a prefill chunk. */
        if (plan_.n_seq_decode == 1) {
            decode_floor_.update(ns);
            m_.step_ns_decode_best  = decode_floor_.best();
            m_.step_ns_decode_recent = decode_floor_.recent();
        }
    }

    const auto   from = step_start_ - last_step_at_ < std::chrono::milliseconds(500)
                            ? last_step_at_ : step_start_;
    const double wall = std::chrono::duration<double>(step_end - from).count();
    /* The window ages by all elapsed time, idle included; only the busy part is added as time the
     * tokens took. */
    const double aged = std::chrono::duration<double>(step_end - last_step_at_).count();
    /* --prefill-interleave auto's two step costs (interleave_steps). */
    if (wall > 0 && il_now_ < 0)
        step_cost_locked(plan_.phase != RAD_PHASE_DECODE, wall);
    if (wall > 0) {
        constexpr double kWindowS = 1.0;
        const double f = std::exp(-aged / kWindowS);
        tps_win_prefill_ = tps_win_prefill_ * f + (double)step_prefill_tok_;
        tps_win_decode_  = tps_win_decode_  * f + (double)step_decode_tok_;
        tps_win_time_    = tps_win_time_    * f + wall;
        /* At least half a second of time under the rate. After an idle spell the window starts
         * over and a burst's first chunk commits as soon as it is issued, which would spike the
         * rate; with the floor the first reads are low instead, and the steady (~1 s) window is
         * unaffected. */
        const double t = std::max(tps_win_time_, 0.5);
        m_.prefill_tps = (float)(tps_win_prefill_ / t);
        m_.decode_tps  = (float)(tps_win_decode_  / t);
        /* The decay never reaches zero; below 0.05 tok/s it reads as zero. */
        if (m_.prefill_tps < 0.05f) m_.prefill_tps = 0.0f;
        if (m_.decode_tps  < 0.05f) m_.decode_tps  = 0.0f;
    }
    /* The step's cost by query rows, for the prompt-lookup gate (lookup.h): every pure decode
     * step, drafting or not, since the plain step is what a verify is weighed against. */
    if (lookup_gate_on_ && plan_.phase == RAD_PHASE_DECODE && wall > 0) {
        int64_t rows = 0;
        for (const StepEntry& e : plan_.e) rows += e.is_prefill ? 0 : e.n_tokens;
        if (rows > 0) lookup_.step_time(rows, wall * 1e3);
    }
    /* The step's cost at its depth, for the adaptive window (draft.h): the same wall time,
     * including the draft rounds after it, with a step issued ahead counted once. Decode steps
     * only. Keyed by the deepest window the step verified, which is the head depth it ran at
     * whenever D held from the step before. */
    /* Under depth 0 the key is the cycle's as well: a step verifying drafts while the head no
     * longer runs (the step after a move to 0) lacks the head's pass and is not a drafting step's
     * time, and a step verifying none while the head runs (the step after a move from 0) carries a
     * pass it does not verify. A plain step at D = 0 is key 0. */
    if (draft_.adaptive() && plan_.phase == RAD_PHASE_DECODE && wall > 0) {
        const bool head = draft_.head_runs();
        const bool zero = draft_.depth0();
        int key = -1;
        if (plan_.n_spec > 0 && (head || !zero)) key = (int)plan_.n_spec;
        else if (plan_.n_spec == 0 && !head && zero) key = 0;
        if (key >= 0) {
            int rows = 0;
            for (const StepEntry& e : plan_.e) rows += (e.produces_token && !e.is_prefill) ? 1 : 0;
            /* Lever DL: the step's lend state -- a transition if the movers moved since the cycle
             * opened, or it opened on one; lent only past kLendWarm cycles of it. */
            int lend = DraftController::kLendResident;
            if (lend_view_) {
                uint64_t ch = 0;
                const int now = lend_view_(&ch);
                if (ch != dl_changes_ || now != dl_state_ || now == DraftController::kLendTransit)
                    lend = DraftController::kLendTransit;
                else if (now == DraftController::kLendLent)
                    lend = dl_cycles_ >= DraftController::kLendWarm ? DraftController::kLendLent
                                                                    : DraftController::kLendTransit;
                if (lend == DraftController::kLendTransit) {
                    ++transit_steps_;
                    transit_ms_ += wall * 1e3;
                } else if (lend == DraftController::kLendLent) {
                    if (key > 0) { ++lent_probe_steps_; lent_probe_ms_ += wall * 1e3; }
                    else         { ++lent_plain_steps_; lent_plain_ms_ += wall * 1e3; }
                }
            }
            draft_.step_time(key, rows, wall * 1e3, key > 0 ? (double)step_decode_tok_ : -1.0, lend);
        }
    }
    fn4::note_sched_dst(n_bypassed_, n_bypass_refused_);   /* lever DST: sched_short_bypass's counts */
    static_assert(sizeof(noa_n_) / sizeof(noa_n_[0]) == fn4::kNoaCounts, "lever NOA's counts");
    fn4::note_sched_noa(noa_n_);                           /* lever NOA's counts */
    static_assert(sizeof(tg_n_) / sizeof(tg_n_[0]) == fn4::kTailGridCounts, "lever G's counts");
    fn4::note_sched_tail_grid(tg_n_);                      /* lever G's counts */
    static_assert(sizeof(cap_n_) / sizeof(cap_n_[0]) == fn4::kCapCounts, "lever CAP48's counts");
    fn4::note_sched_cap(cap_n_);                           /* lever CAP48's counts */
    static_assert(sizeof(cbh_n_) / sizeof(cbh_n_[0]) == fn4::kCbhCounts, "lever CBH's counts");
    cbh_n_[5] = cbh_us_ / 1000;                            /* hold_ms: the ended holds' wall */
    fn4::note_sched_cbh(cbh_n_);                           /* lever CBH's counts */
    fn4::note_draft_counts(draft_.zero_cycles(), draft_.probe_cycles(), draft_.zero_moves(),
                           hybrid_lookup_, hybrid_head_, hybrid_unahead_, draft_.occ_cycles(), draft_.occ_moves());
    fn4::note_draft_accept(acc_head_d_, acc_head_a_, acc_look_d_, acc_look_a_);
    fn4::note_draft_dcap(draft_.dcap_cycles(), draft_.dcap_moves());   /* SPB */
    if (lend_view_)
        fn4::note_lend_sched(lent_cycles_, lent_plain_steps_, (int64_t)(lent_plain_ms_ + 0.5), lent_probe_steps_,
                             (int64_t)(lent_probe_ms_ + 0.5), transit_steps_, (int64_t)(transit_ms_ + 0.5),
                             draft_.backoff_k(), draft_.probe_interval(), draft_.borrow_cycles(),
                             draft_.lend_hyst_holds());
    last_step_at_ = step_end;
    /* So a second call, or one on a loop iteration that ran no step, charges nothing. */
    step_start_ = {};
}

/* ------------------------------------------------------------------ the serial drafter */
/* Which sequences may take a serial draft after the step just run, and what each needs. Called
 * while plan() still describes that step, since everything here indexes into it: the head reads
 * the trunk's hidden states from the buffer the step filled.
 *
 * Head indexing (StepPlan::tok_shift): head index i reads hidden(i) and the token at i + 1,
 * writes K and V at position i, and predicts i + 2. After a step that committed `n_computed`
 * positions the newest index the head can serve is n_computed - 1; that is draft round 1, and
 * each later round is one position further. */
int Scheduler::serial_begin(int* rounds, SerialRow* out, int max) {
    std::lock_guard<std::mutex> lk(mu_);
    serial_.clear();
    if (!rounds || *rounds <= 0 || !out || max <= 0) return 0;

    /* May anything draft? The controller sets depth from measured acceptance; 0 means drafting is
     * off. A step carrying a prefill chunk is no reason to refuse, since its decode rows still
     * take the recurrent path. Neither answer skips the history pass: the head's K and V must be
     * filled either way, e.g. for a sequence still in the middle of a long prompt. */
    const int depth = draft_.next_depth();
    /* Depth 0 holds D at 0 (draft.h): the history pass only. */
    bool may_draft = depth > 0 && draft_.head_runs();
    if (depth > 0 && *rounds > depth) *rounds = depth;
    if (*rounds > RAD_SCHED_MAX_SPEC) *rounds = RAD_SCHED_MAX_SPEC;

    /* Under the adaptive window, no more rounds than the deepest sequence wants. A round is one
     * head pass over every drafting row, and a sequence that wants fewer verifies the first of
     * them (expect_draft, set_draft); a round past the deepest window drafts for nobody. Only a
     * row that will draft counts. With none, the rounds stay as they are, because round 0 is the
     * history pass. The lookahead reservation below then matches the rounds that will run. */
    if (may_draft && draft_.adaptive()) {
        int want = 0;
        for (const StepEntry& e : plan_.e) {
            if (!e.produces_token || e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
            SchedReq& s = *reqs_[(size_t)e.slot];
            if (!s.req || s.req->state != ReqState::Running || !s.running ||
                !s.req->may_speculate)
                continue;
            const int c = draft_cap(s);
            if (c > want) want = c;
        }
        if (want > 0 && *rounds > want) *rounds = want;
    }

    int n_draft_rows = 0;
    int64_t cu = 0;                     /* this entry's first token in the step just run */
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        const StepEntry& e = plan_.e[i];
        const int64_t base = cu;
        cu += e.n_tokens;

        if ((int)serial_.size() >= max) continue;
        if (e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
        SchedReq& s = *reqs_[(size_t)e.slot];
        if (!s.req || s.req->state != ReqState::Running || !s.running) continue;
        Request& r = *s.req;

        /* The verified positions are the entry's last 1 + n_spec. Round 1 continues from the last
         * committed one, which depends on acceptance the card knows and the host does not yet,
         * so the host bounds it by all of them. A mid-prompt chunk verified nothing. */
        const int64_t vstart = (int64_t)e.ctx_len + e.n_tokens - 1 - e.n_spec;
        const int64_t head_max = vstart + e.n_spec;
        /* A runtime-window (R-SWA) sequence is never drafted for: its rollback refuses (the ring
         * rewrites slots KVManager::rollback cannot unwind), so a rejected draft would only warn
         * and waste the draft compute. This is the gate kv.cpp's rollback comment states. */
        bool can_draft = may_draft && e.produces_token && !kv_->has_runtime_window(r.id);

        /* Lookahead KV: round k writes the head's K and V at head + k - 1, past the committed end,
         * so blocks must exist up to the furthest head acceptance could leave. The next verify
         * writes the trunk's K and V there, so it would reserve them anyway. A row refused
         * lookahead (or too near the context end) still owes its history, which writes positions
         * it already has blocks for; skipping it would leave them unwritten in the head's layer. */
        if (can_draft && ctx_limit_ > 0 && head_max + *rounds > ctx_limit_) can_draft = false;
        if (can_draft && kv_->ensure_from(r.id, head_max + *rounds, r.n_computed) < 0)
            can_draft = false;

        /* The history this step owes: first the positions whose next token the host holds (a
         * prefill chunk's prompt), from the watermark on, clamped to rows this step produced (a
         * prefix hit's adopted blocks have no hidden states here to redo them from); then all
         * 1 + n_spec verified positions, whose next tokens exist only on the card.
         *
         * The last row is draft round 1: the card fills rows past the last committed position
         * with that position again (advance.h, ADV_HIST), so the final row holds round 1's inputs
         * and a drafting row takes its proposal from it (RadBatch::draft_out_ids). The repeats
         * rewrite identical K and V and nothing past it is written, so no query can see a
         * rejected draft's state. */
        const int64_t owed_end = e.produces_token ? vstart : (int64_t)e.ctx_len + e.n_tokens;
        int64_t hs = s.draft_filled > e.ctx_len ? s.draft_filled : (int64_t)e.ctx_len;
        if (hs > owed_end) hs = owed_end;
        int64_t lead = owed_end - hs;
        const int64_t verified = e.produces_token ? e.n_spec + 1 : 0;
        int64_t hist_n = lead + verified;

        /* A head with no cache of its own owes no history (rad_drafter_shared_kv). Its one row is
         * round 1's at the committed position, and a non-drafting sequence runs nothing. */
        if (serial_shared_) {
            if (!can_draft) continue;
            hs = vstart;
            lead = 0;
            hist_n = 1;
        }

        if (!can_draft && hist_n <= 0) continue;   /* nothing owed and nothing to draft */

        SerialSeq m{};
        m.seq        = r.id;
        m.slot       = e.slot;
        m.card       = e.card;
        m.hist_row   = (int32_t)(base + (hs - e.ctx_len));
        m.hist_n     = (int32_t)hist_n;
        /* The shared head's one row sits where the card's acceptance puts it; the host stages
         * the furthest it can be, as for every round. */
        m.hist_pos   = serial_shared_ ? head_max : hs;
        m.dev        = e.produces_token;
        m.dev_tok    = (int32_t)(base + (vstart - e.ctx_len));
        m.dev_out    = e.dev_out;
        m.lead       = (int32_t)lead;
        m.base_pos   = head_max;
        m.draft_idx  = can_draft ? n_draft_rows : -1;
        serial_.push_back(m);

        if (can_draft) {
            out[n_draft_rows].seq  = m.seq;
            out[n_draft_rows].slot = m.slot;
            out[n_draft_rows].card = m.card;
            ++n_draft_rows;
        }
    }
    return n_draft_rows;
}

const RadBatch* Scheduler::serial_batch(int round, int step) {
    /* RADIANCE_DEBUG_STAGE, below. Read before the lock so the timer covers the wait for it. */
    static const bool stg = std::getenv("RADIANCE_DEBUG_STAGE") != nullptr;
    const auto t_stage0 = stg ? std::chrono::steady_clock::now()
                              : std::chrono::steady_clock::time_point{};
    std::lock_guard<std::mutex> lk(mu_);
    if (round < 0 || serial_.empty()) return nullptr;
    /* Round 1 has no pass of its own: the history pass carries it (RadBatch::draft_out_ids). */
    if (round == 1) return nullptr;

    serial_plan_.reset();
    serial_plan_.phase      = RAD_PHASE_DECODE;
    /* The deployment's window, though no draft-pass entry verifies: the pass's KV view is chosen
     * from its row shape against 1 + n_spec (kv_pass_view). */
    serial_plan_.n_spec     = cfg_.n_spec > 0 ? cfg_.n_spec : 0;
    /* Negative is the history pass; positive is draft round r. The sign is what the plugin reads
     * to decide whether the pass ends in the lm_head (rad_runtime.h). */
    serial_plan_.draft_pass = round == 0 ? -1 : round;
    serial_plan_.tok_shift  = 1;           /* the head's own indexing; see StepPlan::tok_shift */
    serial_plan_.e.reserve(serial_.size());

    /* Drafting sequences first, in draft order, then history-only ones. Every round's rows are
     * the drafting sequences in that order, and at depth 1 the history pass is the group's last
     * pass, so its first rows are where the advance that takes the last proposal (ADV_TAKE)
     * reads them. */
    for (int part = 0; part < 2; ++part)
    for (size_t i = 0; i < serial_.size(); ++i) {
        const SerialSeq& m = serial_[i];
        if ((m.draft_idx >= 0) != (part == 0)) continue;
        if (round == 0 && m.hist_n <= 0) continue;      /* nothing owed for this sequence */
        if (round > 0 && m.draft_idx < 0) continue;     /* history only: no token to propose */
        const Request* rq = serial_req(m);
        /* Unreachable while reap() defers on block_holds(); if it happens the round is skipped,
         * costing one step's draft. */
        if (!rq) return nullptr;

        StepEntry e;
        e.req      = rq;
        e.seq      = m.seq;
        e.slot     = m.slot;
        e.card     = m.card;
        e.n_tokens = round == 0 ? m.hist_n : 1;
        /* A round's position is the card's; the host stages the furthest it can be, which every
         * host-side ceiling reads. History positions are exact. A head with no cache of its own
         * does not step forward, so neither does its ceiling. */
        e.ctx_len  = (int32_t)(round == 0 ? m.hist_pos
                                          : m.base_pos + (serial_shared_ ? 0 : round - 1));
        e.n_spec   = 0;
        /* One-based and constant: a head pass commits exactly the tokens it was given. The head
         * has no linear-state op to read it; it is set to a value the kernels accept. */
        e.n_accepted  = 1;
        e.conv_cursor = 0;
        /* No draft array: a history row's tokens past its lead, and every round's token, come
         * from the card (advance.h); token_at() stages 0 for them, and the positions before the
         * lead are the prompt, staged exactly. */
        e.draft   = nullptr;
        e.n_draft = 0;
        e.is_prefill     = false;
        e.produces_token = round > 0;
        /* The history pass gathers the trunk's hidden states, a whole run of them. Later rounds
         * read the head's own output, which it left in the same buffer. */
        e.hidden_row = round == 0 ? m.hist_row : -1;
        e.draft_out  = round == 0 && m.draft_idx >= 0;
        e.dev      = m.dev;
        e.dev_tok  = m.dev_tok;
        e.dev_out  = m.dev_out;
        e.dev_aux  = round == 0 ? m.lead : 0;
        serial_plan_.e.push_back(e);
        serial_plan_.n_tok += e.n_tokens;
    }
    if (serial_plan_.e.empty()) return nullptr;

    /* RADIANCE_DEBUG_STAGE: splits a draft pass's host staging into the plan loop above and
     * `builder_.build`, reporting the average of each. Both are small next to issuing the pass
     * (engine_draft.cpp has that split). Off by default; two clock reads when on. */
    if (!stg) return builder_.build(serial_plan_, *kv_, step);

    static double acc_plan = 0.0, acc_build = 0.0;
    static long   n_calls = 0;
    const auto t1 = std::chrono::steady_clock::now();
    const RadBatch* b = builder_.build(serial_plan_, *kv_, step);
    const auto t2 = std::chrono::steady_clock::now();
    acc_plan  += std::chrono::duration<double, std::micro>(t1 - t_stage0).count();
    acc_build += std::chrono::duration<double, std::micro>(t2 - t1).count();
    if (++n_calls % 400 == 0)
        RAD_INFO("stage: %ld draft batches; plan %.1f us, build %.1f us a call",
                 n_calls, acc_plan / (double)n_calls, acc_build / (double)n_calls);
    return b;
}

/* The watermark moves to what actually ran, read off the committed sequence: the history pass
 * wrote the head's K and V at n_computed - 1 from the trunk's hidden state and the committed
 * token, so the history is exact up to n_computed. Rounds past it write speculatively and are not
 * counted; redoing them next step costs one head pass over a few tokens. A history-only row is
 * exact up to where its history reached: n_computed if it covered the verified positions, its
 * host-known end otherwise. */
void Scheduler::serial_end(int rounds_done) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const SerialSeq& m : serial_) {
        if (m.slot < 0 || (size_t)m.slot >= reqs_.size()) continue;
        SchedReq& s = *reqs_[(size_t)m.slot];
        if (!s.req || s.req->id != m.seq) continue;
        const int64_t filled = m.dev ? s.req->n_computed
                                     : m.hist_pos + m.hist_n;
        const bool counts = m.dev ? (rounds_done >= 1 || m.draft_idx < 0) : true;
        if (counts && filled > s.draft_filled) s.draft_filled = filled;
    }
    /* The snapshot ends here: every pass naming these rows is built, and keeping them would keep
     * deferring the release of a request cancelled or reaped while the rounds ran. */
    serial_.clear();
}

/* ------------------------------------------------------------------- the block drafter */
/* Which sequences the drafter runs over after the step just committed, and which of them may
 * also propose. Called while plan() still describes that step, because the context pass mirrors
 * it exactly, rejected suffix included: the drafter reads hidden states positionally from its
 * own buffer, so batch row i must be buffer row i. The rejected positions lie in [n_computed,
 * n_computed + the trunk step's block), which a query pass overwrites before anything reads them.
 * The ensure() below covers n_computed + `block`; with the block the trunk step verified that
 * reaches its end. A short block (rad_drafter_short_block) after a long one does not: rejected
 * rows past it fall on pages the commit's rollback freed, whose slot is -1, and every kv_store
 * drops a negative slot. That rule is what keeps such a step from writing into another
 * sequence's pages.
 *
 * On the card the step has not committed yet. The step began at n_computed (a row issued ahead
 * was staged at its furthest reach; it really continued from the committed end, as commit()
 * reads it), and the anchor lands somewhere in [that + n_tokens - n_spec, that + n_tokens]
 * depending on acceptance: the gates take the end that binds them, the query rows the furthest. */
int Scheduler::block_begin(int block, int depth, int window, int32_t mask, BlockRow* out, int max,
                           bool on_card, bool front) {
    std::lock_guard<std::mutex> lk(mu_);
    block_.clear();
    block_len_ = 0;
    block_depth_ = 0;
    block_front_ = front;
    block_may_draft_ = false;
    /* tp8 loop D18: a block of one row is a drafter whose every row proposes (block = depth, DSpark's convention):
     * its anchor alone proposes the next token. A drafter whose anchor predicts nothing has block = depth + 1 >= 2. */
    if (block < 1 || depth <= 0 || depth > block || !out || max <= 0) return 0;
    block_len_   = (int32_t)block;
    block_depth_ = (int32_t)depth;
    block_mask_.assign((size_t)(block - 1), mask);

    /* Not the drafter's declared `depth`: whether the draft policy wants any tokens this step
     * (0 when it has backed off, or depth 0 holds D at 0: then the context pass runs alone). */
    const bool may_draft = draft_.head_runs();
    block_may_draft_ = may_draft;
    /* The query pass is `block` tokens per drafting sequence, and the builder's staging arrays
     * are sized at max_tok. Unlike a decode step it can put more rows than sequences in a batch,
     * which on a small token budget would overrun h_tok. Under --prefill-span a step of several
     * sequences is bounded by the shared budget instead (RadBuildCtx::max_mixed_tok), which is
     * max_tok without a span. */
    const int64_t mixed = geo_.shared_tok > 0 ? geo_.shared_tok : cfg_.max_tok;
    if ((int64_t)max * block > mixed) max = (int)(mixed / block);
    if (max <= 0) return 0;

    int n_draft_rows = 0;
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        const StepEntry& e = plan_.e[i];

        BlockSeq d{};
        d.seq      = e.seq;
        d.slot     = e.slot;
        d.card     = e.card;
        d.ctx_len  = e.ctx_len;
        d.n_tokens = e.n_tokens;
        d.n_spec   = e.produces_token && !e.is_prefill ? e.n_spec : 0;

        /* Every entry of the trunk step gets a row, in order, running or not: the context pass's
         * row i must be the trunk's row i, so leaving out a sequence the commit just finished
         * would shift every later one onto its neighbour's hidden states. It stays as a
         * placeholder (BlockSeq::mirror). */
        SchedReq* sp = (e.slot >= 0 && (size_t)e.slot < reqs_.size()) ? reqs_[(size_t)e.slot].get()
                                                                        : nullptr;
        if (!sp || !sp->req || sp->req->id != e.seq || sp->req->state != ReqState::Running ||
            !sp->running) {
            d.mirror = true;
            block_.push_back(d);
            continue;
        }
        SchedReq& s = *sp;
        Request& r = *s.req;
        if (on_card && e.dev) d.ctx_len = (int32_t)r.n_computed;
        /* The anchor's position, the sequence's committed end: lowest and highest it can be. */
        const int64_t next_lo = on_card ? (int64_t)d.ctx_len + e.n_tokens - e.n_spec : r.n_computed;
        const int64_t next_hi = on_card ? (int64_t)d.ctx_len + e.n_tokens : r.n_computed;
        d.base_pos = next_hi;
        d.dev      = on_card;

        /* May it propose? It needs an anchor token (the one the sampler just chose, so the entry
         * produced one) and a draft cache covering what the block's attention reads. The high end
         * is this step's context pass, about to cover everything up to the trunk's end. The low
         * end is draft_lo, non-zero only after a prefix-cache hit that left a hole. On the card
         * the anchor is the card's, and a request that may not speculate is left out here rather
         * than at set_draft, since the step issued ahead verifies what this pass proposes. */
        const bool have_tok = on_card ? e.produces_token && r.may_speculate
                                      : e.produces_token && !r.output.empty() && r.n_computed >= 1;
        /* Where this sequence's draft cache starts once the context pass has run: its own floor,
         * or for a sequence that never had one, this step's first row (0 for an ordinary prefill,
         * the hit length after a prefix-cache hit). The binding query row is the lowest, at
         * n_computed, and it reads back to n_computed - window + 1. */
        const int64_t lo = draft_floor(s, (int64_t)d.ctx_len);
        const bool reach = lo <= 0 ? true
                                   : (window > 0 && next_lo - window + 1 >= lo);

        /* RADIANCE_DEBUG_DRAFT counts which gate declined. A drafter that silently stops
         * proposing looks like collapsed acceptance downstream (accept% is conditional on
         * drafting), and no other counter tells the five gates apart. */
        const bool ok_room = n_draft_rows < max;
        /* The query block writes positions n_computed .. n_computed + block - 1, and none of them
         * may be at or past the end of the context. */
        const bool ok_ctx  = ctx_limit_ <= 0 || next_hi + block <= ctx_limit_;
        const bool ok_kv   = ok_room && ok_ctx &&
                             kv_->ensure_from(r.id, next_hi + block, r.n_computed) >= 0;
        static const bool dbg = [] { const char* v = std::getenv("RADIANCE_DEBUG_DRAFT");
                                     return v && *v && *v != '0'; }();
        if (dbg) {
            static int64_t n_call = 0, n_depth = 0, n_tok = 0, n_reach = 0, n_room = 0, n_kv = 0, n_ok = 0;
            ++n_call;
            if (!may_draft)      ++n_depth;
            else if (!have_tok)  ++n_tok;
            else if (!reach)     ++n_reach;
            else if (!ok_room)   ++n_room;
            else if (!ok_kv)     ++n_kv;
            else                 ++n_ok;
            if ((n_call % 256) == 0)
                RAD_INFO("draft gates over %lld asks: ok %lld | declined depth %lld tok %lld "
                         "reach %lld room %lld kv %lld  (window %d, floor %lld, ctx_len %lld)",
                         (long long)n_call, (long long)n_ok, (long long)n_depth, (long long)n_tok,
                         (long long)n_reach, (long long)n_room, (long long)n_kv,
                         window, (long long)lo, (long long)e.ctx_len);
        }
        if (may_draft && have_tok && reach && ok_kv) {
            d.can_draft = true;
            out[n_draft_rows].seq  = d.seq;
            out[n_draft_rows].slot = d.slot;
            out[n_draft_rows].card = d.card;
            ++n_draft_rows;
        }
        block_.push_back(d);
    }
    return n_draft_rows;
}

int Scheduler::decoded_seqs() const {
    std::lock_guard<std::mutex> lk(mu_);
    int n = 0;
    for (const StepEntry& e : plan_.e) {
        if (!e.produces_token || e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
        const SchedReq& s = *reqs_[(size_t)e.slot];
        if (s.req && s.req->state == ReqState::Running && s.running) ++n;
    }
    return n;
}

/* tp8 loop D19 (scheduler.h) */
int Scheduler::parse_short_tiers(const char* s, std::vector<std::pair<int64_t, int64_t>>* out, std::string* why) {
    out->clear();
    if (!s || !*s) { if (why) *why = "empty"; return RAD_E_INVAL; }
    const char* p = s;
    while (*p) {
        char* e = nullptr;
        const long long n = std::strtoll(p, &e, 10);
        if (e == p || *e != ':') { if (why) *why = "each tier is N:S (decoding sequences : short block rows)"; return RAD_E_INVAL; }
        p = e + 1;
        const long long b = std::strtoll(p, &e, 10);
        if (e == p || (*e && *e != ',')) { if (why) *why = "each tier is N:S (decoding sequences : short block rows)"; return RAD_E_INVAL; }
        if (n < 2 || b < 1) { if (why) *why = "a tier needs N >= 2 decoding sequences and S >= 1 rows"; return RAD_E_INVAL; }
        for (const auto& t : *out)
            if (t.first == n) { if (why) *why = "two tiers at the same N"; return RAD_E_INVAL; }
        out->emplace_back((int64_t)n, (int64_t)b);
        if (out->size() > 4) { if (why) *why = "at most 4 tiers"; return RAD_E_INVAL; }
        p = *e ? e + 1 : e;
        if (*e && !*p) { if (why) *why = "a trailing comma"; return RAD_E_INVAL; }
    }
    std::sort(out->begin(), out->end(), [](const std::pair<int64_t, int64_t>& x, const std::pair<int64_t, int64_t>& y) {
        return x.first > y.first;
    });
    return RAD_OK;
}

const Request* Scheduler::block_req(const BlockSeq& d) const { return live_req(d.slot, d.seq); }
const Request* Scheduler::serial_req(const SerialSeq& m) const { return live_req(m.slot, m.seq); }

const RadBatch* Scheduler::block_context(int step) {
    std::lock_guard<std::mutex> lk(mu_);
    if (block_.empty()) return nullptr;

    block_plan_.reset();
    block_plan_.phase      = RAD_PHASE_DECODE;
    block_plan_.draft_pass = -1;           /* the sign is what the plugin reads (rad_runtime.h) */
    block_plan_.e.reserve(block_.size());

    for (const BlockSeq& d : block_) {
        const Request* rq = block_req(d);
        /* Unreachable for a live row while reap() defers on block_holds(); if it happens the pass
         * is skipped, costing one step's draft. A placeholder row may have lost its Request
         * before block_begin (the server reaps a finished request as soon as its sink is done)
         * and needs none: this pass reads no token ids and the builder stages it as padding. */
        if (!rq && !d.mirror) return nullptr;
        StepEntry e;
        e.req        = rq;
        e.seq        = d.seq;
        e.slot       = d.slot;
        e.card       = d.card;
        e.n_tokens   = d.n_tokens;
        e.ctx_len    = d.ctx_len;
        e.n_spec     = 0;
        e.n_accepted = 1;               /* one-based; nothing in this pass reads it */
        /* The context pass reads tapped hidden states, not token ids: nothing to shift and no
         * draft. */
        e.produces_token = false;
        /* A tree verify's rows are restaged on the card from its accepted path (ADV_CTXTREE):
         * only that path is context, each node at its committed position. Not a placeholder,
         * whose blocks may already be free. */
        if (tree_ && d.dev && !d.mirror && d.n_spec > 0 && d.n_tokens == 1 + d.n_spec) {
            e.dev     = true;
            e.dev_tok = (int32_t)block_plan_.n_tok;
            e.dev_out = -1;
            e.dev_aux = 0;
        }
        block_plan_.e.push_back(e);
        block_plan_.n_tok += e.n_tokens;
    }
    if (block_plan_.e.empty()) return nullptr;
    return builder_.build(block_plan_, *kv_, step);
}

/* One entry per drafting sequence, `block` tokens: the anchor at the sequence's next position,
 * then `block - 1` masks. `out_ids` names the last `depth` rows.
 *
 * At block = depth + 1 those are the mask rows: the anchor predicts nothing and each mask row
 * predicts the token at its own position (vLLM's _prepare_dflash_inputs_kernel: is_sample =
 * query_off >= 1, sample_pos = query_pos). At block = depth it is every row, anchor included,
 * each predicting the token after it: the ordinary next-token relation that a drafter whose
 * reference reads `hidden[:, -block_size:, :]` was trained in. rad_builder.h explains why the
 * plugin states which. */
const RadBatch* Scheduler::block_query(int step) {
    std::lock_guard<std::mutex> lk(mu_);
    if (block_.empty() || block_len_ < 1 || block_depth_ <= 0) return nullptr;   /* tp8 loop D18: one row (block_begin) */
    const int32_t block = block_len_, steps = block - 1, depth = block_depth_;

    block_plan_.reset();
    block_plan_.phase      = RAD_PHASE_DECODE;
    block_plan_.draft_pass = 1;
    block_plan_.tok_shift  = 0;            /* the anchor sits at its own row; see StepPlan */
    block_plan_.e.reserve(block_.size());

    int32_t row = 0;
    for (const BlockSeq& d : block_) {
        if (!d.can_draft) continue;
        const Request* rq = block_req(d);
        if (!rq) return nullptr;   /* see block_context */
        StepEntry e;
        e.req        = rq;
        e.seq        = d.seq;
        e.slot       = d.slot;
        e.card       = d.card;
        e.n_tokens   = block;
        e.ctx_len    = (int32_t)d.base_pos;
        e.n_spec     = 0;
        e.n_accepted = 1;
        /* token_at() walks prompt ++ output ++ draft: index base_pos is the token the sampler just
         * chose (the anchor) and everything past it falls into the mask array. */
        e.draft      = block_mask_.data();
        e.n_draft    = steps;
        e.produces_token = false;
        /* The last `depth` rows of the block: at block = depth + 1 this skips the anchor; at
         * block = depth it starts on it. Lever DHD (block_front_): the first `depth` rows, the anchor first. */
        e.hidden_row = block_front_ ? row : row + block - depth;
        e.hidden_n   = depth;
        /* On the card the anchor, its position and every mask come from the card (ADV_BLOCK),
         * which reads the mask id here; the host staged them at the furthest position. */
        if (d.dev) {
            e.dev     = true;
            e.dev_out = -1;
            e.dev_aux = block_mask_.empty() ? 0 : block_mask_[0];
        }
        block_plan_.e.push_back(e);
        block_plan_.n_tok += block;
        row += block;
    }
    if (block_plan_.e.empty()) return nullptr;
    return builder_.build(block_plan_, *kv_, step);
}

/* The filled range moves over what the context pass wrote. The query pass's K and V are
 * speculative and not counted; the next step's context pass rewrites them from the trunk's real
 * hidden states. */
void Scheduler::block_end() {
    std::lock_guard<std::mutex> lk(mu_);
    for (const BlockSeq& d : block_) {
        if (d.mirror) continue;                /* finished; it has no draft cache to track */
        if (d.slot < 0 || (size_t)d.slot >= reqs_.size() || !reqs_[(size_t)d.slot]) continue;
        SchedReq& s = *reqs_[(size_t)d.slot];
        if (!s.req || s.req->id != d.seq) continue;
        if (s.draft_hi == 0 && s.draft_lo == 0) s.draft_lo = draft_floor(s, d.ctx_len);
        const int64_t hi = (int64_t)d.ctx_len + d.n_tokens;
        if (hi > s.draft_hi) s.draft_hi = hi;
    }
    /* The snapshot ends here: both passes are built, and keeping the rows would keep deferring
     * the release of a request cancelled or reaped while the passes ran. */
    block_.clear();
}

bool Scheduler::block_head_runs() const {
    std::lock_guard<std::mutex> lk(mu_);
    return block_may_draft_;
}

/* DRAFTER track round 11, lever DHD (scheduler.h). */
int Scheduler::block_head_cap() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!draft_.adaptive() || !draft_.head_runs()) return 0;
    const int d = draft_.step_depth();
    return d > 0 ? d : 0;
}

/* ------------------------------------------------------------------ the depth-0 context skip
 * (fn4 draft_ctxskip; scheduler.h). The kept rows live with the drafter's state (SchedReq::ctx_kept),
 * so admission and preemption drop them (drafter_reset). */
bool Scheduler::ctx_keepable(int64_t* rows, int64_t* live) const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0, l = 0;
    for (const BlockSeq& d : block_) {
        if (d.n_tokens != 1 || d.n_spec != 0) return false;
        ++n;
        if (d.mirror) continue;
        const SchedReq* s = (d.slot >= 0 && (size_t)d.slot < reqs_.size()) ? reqs_[(size_t)d.slot].get() : nullptr;
        if (!s || !s->req || s->req->id != d.seq) return false;
        /* Contiguous with what the sequence kept so far: one row a step, at its next position. */
        if (!s->ctx_kept.empty() && s->ctx_lo + (int64_t)s->ctx_kept.size() != (int64_t)d.ctx_len) return false;
        ++l;
    }
    if (rows) *rows = n;
    if (live) *live = l;
    return n > 0;
}

int64_t Scheduler::ctx_keep(int slot) {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t kept = 0;
    for (size_t i = 0; i < block_.size(); ++i) {
        const BlockSeq& d = block_[i];
        if (d.mirror || d.slot < 0 || (size_t)d.slot >= reqs_.size()) continue;
        SchedReq* s = reqs_[(size_t)d.slot].get();
        if (!s || !s->req || s->req->id != d.seq) continue;
        if (s->ctx_kept.empty()) s->ctx_lo = d.ctx_len;
        s->ctx_kept.push_back(((uint32_t)slot << 16) | (uint32_t)i);
        ++kept;
    }
    return kept;
}

int64_t Scheduler::ctx_pending() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    /* Every slot's, live or not: a refill round drops the rest, so the ring holds nothing once it ends. */
    for (const auto& sp : reqs_)
        if (sp) n += (int64_t)sp->ctx_kept.size();
    return n;
}

const RadBatch* Scheduler::ctx_refill(int step, int64_t cap, int64_t window, std::vector<CtxRun>* runs,
                                      int64_t* rows, int64_t* dropped) {
    std::lock_guard<std::mutex> lk(mu_);
    if (runs) runs->clear();
    int64_t nr = 0, nd = 0;
    block_plan_.reset();
    block_plan_.phase      = RAD_PHASE_DECODE;
    block_plan_.draft_pass = -1;           /* a context pass, as block_context's */
    for (size_t slot = 0; slot < reqs_.size() && nr < cap; ++slot) {
        SchedReq* s = reqs_[slot].get();
        if (!s || s->ctx_kept.empty()) continue;
        /* Ended, cancelled or preempted: nothing of its drafter's cache is read again. */
        if (!s->req || s->req->state != ReqState::Running || !s->running || s->card < 0) {
            nd += (int64_t)s->ctx_kept.size();
            s->ctx_kept.clear();
            continue;
        }
        /* Only the last `window` positions are read by a query; and none below the drafter group's
         * first held position (its window recycles the rest). */
        int64_t drop = 0;
        const int64_t n = (int64_t)s->ctx_kept.size();
        if (window > 0 && n > window) drop = n - window;
        if (draft_group_ >= 0) {
            const int64_t first = kv_->first_block_pos(s->req->id, draft_group_);
            if (s->ctx_lo + drop < first) drop = std::min<int64_t>(n, first - s->ctx_lo);
        }
        if (drop > 0) {
            s->ctx_kept.erase(s->ctx_kept.begin(), s->ctx_kept.begin() + drop);
            s->ctx_lo += drop;
            nd += drop;
        }
        if (s->ctx_kept.empty()) continue;
        const int64_t take = std::min<int64_t>((int64_t)s->ctx_kept.size(), cap - nr);
        /* VRAM audit 26.11. lever SBT: a refill pass's rows inside the block tables' rule (exact: built at once); a sequence
         * that does not fit beside the rows taken waits for the next refill pass (ctx_refill_all asks until none is left; the
         * first row of a pass always fits) */
        if (builder_.bt_capped() && !block_plan_.e.empty()) {
            StepEntry x;
            x.seq = s->req->id;
            x.ctx_len = (int32_t)s->ctx_lo;
            x.n_tokens = (int32_t)take;
            block_plan_.e.push_back(x);
            const bool ok = builder_.bt_fits(block_plan_, *kv_, false);
            block_plan_.e.pop_back();
            if (!ok) { bt_n_[5] += take; continue; }
        }
        StepEntry e;
        e.req        = s->req.get();
        e.seq        = s->req->id;
        e.slot       = (int32_t)slot;
        e.card       = s->card;
        e.n_tokens   = (int32_t)take;
        e.ctx_len    = (int32_t)s->ctx_lo;
        e.n_spec     = 0;
        e.n_accepted = 1;
        e.produces_token = false;   /* a context pass reads tapped rows, not token ids */
        block_plan_.e.push_back(e);
        if (runs) {
            /* Consecutive slots of one row are one run (a 2-D copy). */
            for (int64_t j = 0; j < take; ++j) {
                const int32_t k = (int32_t)(s->ctx_kept[(size_t)j] >> 16);
                const int32_t r = (int32_t)(s->ctx_kept[(size_t)j] & 0xffffu);
                if (!runs->empty()) {
                    CtxRun& b = runs->back();
                    if (b.row == r && b.slot + b.n == k && b.dst + b.n == (int32_t)(nr + j)) { ++b.n; continue; }
                }
                runs->push_back(CtxRun{ (int32_t)(nr + j), k, r, 1 });
            }
        }
        s->ctx_kept.erase(s->ctx_kept.begin(), s->ctx_kept.begin() + take);
        s->ctx_lo += take;
        nr += take;
        block_plan_.n_tok += take;
    }
    if (rows) *rows = nr;
    if (dropped) *dropped = nd;
    if (block_plan_.e.empty()) return nullptr;
    return builder_.build(block_plan_, *kv_, step);
}

int32_t Scheduler::conv_window() const {
    int32_t W = 1;
    for (const KVGroupInfo& g : prog_->kv_groups)
        if (g.decl.kind == RAD_KV_CONV && g.decl.conv_width > 0)
            W = (int32_t)conv_window_entries(g.decl, cfg_.n_spec);
    return W;
}

/* ------------------------------------------------------------------ metrics */
SchedMetrics Scheduler::metrics() const {
    std::lock_guard<std::mutex> lk(mu_);
    return metrics_locked();
}

void Scheduler::publish(bool idle) {
    const int64_t now = mono_us();
    if (idle && now - pub_at_us_ < 20000) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        scratch_m_ = metrics_locked();
        scratch_reqs_.resize(reqs_.size());
        scratch_reqs_.resize((size_t)requests_locked(scratch_reqs_.data(), (int)scratch_reqs_.size()));
    }
    if (!pub_mu_.try_lock()) return;
    pub_m_ = scratch_m_;
    pub_reqs_.swap(scratch_reqs_);
    pub_mu_.unlock();
    pub_at_us_ = now;
}

SchedMetrics Scheduler::observed_metrics() const {
    std::lock_guard<std::mutex> lk(pub_mu_);
    return pub_m_;
}

int Scheduler::observed_requests(ReqStat* out, int max) const {
    std::lock_guard<std::mutex> lk(pub_mu_);
    const int n = std::min(max, (int)pub_reqs_.size());
    std::copy(pub_reqs_.begin(), pub_reqs_.begin() + n, out);
    return n;
}

SchedMetrics Scheduler::metrics_locked() const {
    SchedMetrics m = m_;
    m.step = step_;
    m.psk_mode = psk_mode_;   /* lever PSK design 2 */
    m.psk_k = psk_k_;
    m.psk_cr = psk_mode_ < 0 ? -1 : psk_cr_;   /* lever PSK-CR */
    m.running = (int64_t)running_.size();
    m.queue_depth = (int64_t)waiting_.size();
    m.preempted_waiting = 0;
    for (int32_t slot : waiting_)
        if (reqs_[(size_t)slot]->req->state == ReqState::Preempted) ++m.preempted_waiting;

    /* An idle engine runs no steps, so the window would hold the last rate forever. Decay it on
     * the way out (to 37% after half a second idle) without touching the stored window. Not while
     * a step is open: a long prefill chunk is not idleness. */
    const bool   open = step_start_.time_since_epoch().count() != 0;
    const double idle = open ? 0.0
        : std::chrono::duration<double>(std::chrono::steady_clock::now() - last_step_at_).count();
    if (idle > 0.05) {
        const float f = (float)std::exp(-idle / 0.5);
        m.prefill_tps *= f;
        m.decode_tps  *= f;
        if (m.prefill_tps < 0.05f) m.prefill_tps = 0.0f;
        if (m.decode_tps  < 0.05f) m.decode_tps  = 0.0f;
    }

    const std::vector<KVGroupInfo>& gs = prog_->kv_groups;
    m.n_kv_groups = (int)gs.size();
    if (m.n_kv_groups > RAD_SCHED_MAX_KV_GROUPS) m.n_kv_groups = RAD_SCHED_MAX_KV_GROUPS;
    for (int i = 0; i < m.n_kv_groups; ++i) {
        /* Against the carve and what is held of it, not the live mark. An elastic pool grows
         * back on demand, so a released block is neither occupied nor unavailable; counting it
         * would make an idle server read nearly full and turn the pool's own arbitration into
         * apparent workload pressure for anything watching kv_util. */
        const int64_t tot = kv_->total_blocks(i);
        const int64_t fr  = tot - kv_->held_blocks(i);
        m.kv[i].name = gs[(size_t)i].name.c_str();
        m.kv[i].blocks_total = tot;
        m.kv[i].blocks_free = fr;
        m.kv[i].utilisation = tot > 0 ? (float)(1.0 - (double)fr / (double)tot) : 0.0f;
        m.kv[i].block_tokens = kv_->block_tokens(i);
        m.kv[i].window       = gs[(size_t)i].decl.kind == RAD_KV_WINDOW;
        m.kv[i].bytes_total  = kv_->pool_bytes(i);
        m.kv[i].bytes_used   = kv_->pool_bytes_used(i);
        m.kv[i].bytes_carved = kv_->pool_bytes_carved(i);
    }
    /* Zero on a server whose groups are all resident. */
    m.kv_resident_blocks = kv_->stream_resident_blocks();
    m.kv_stream_misses   = kv_->stream_misses();
    m.kv_stream_bytes_in = kv_->stream_bytes_in();

    if (pc_) { m.prefix_evictions = pc_->evictions();
               m.prefix_ckpt_evictions = pc_->ckpt_evictions();
               const IPrefixCache::CkptCounts cc = pc_->ckpt_counts();
               m.prefix_ckpt_retired = cc.retired;
               m.prefix_ckpt_lru = cc.lru;
               m.prefix_ckpt_refused = cc.refused;
               m.prefix_expired = pc_->expired();
               m.prefix_ckpt_expired = pc_->ckpt_expired();
               m.prefix_released = pc_->released();
               m.prefix_ckpt_released = pc_->ckpt_released();
               m.prefix_held_tokens = pc_->held_tokens(); }
    m.attn_hit_rate = m.prompt_tokens
        ? (float)((double)m.attn_cached_tokens / (double)m.prompt_tokens) : 0.0f;
    m.linear_hit_rate = m.prompt_tokens
        ? (float)((double)m.linear_cached_tokens / (double)m.prompt_tokens) : 0.0f;
    m.draft_acceptance = draft_.acceptance();
    m.draft_depth = draft_.next_depth();
    /* The loop bound is the array's extent, not RAD_SCHED_MAX_SPEC: the values are equal, but gcc
     * cannot prove the boundary index safe through the inlined accessors (which guard with
     * `j < RAD_SCHED_MAX_SPEC ? reach_[j] : 0`) and warns. */
    const int kPos = (int)(sizeof m.draft_pos_reached / sizeof m.draft_pos_reached[0]);
    m.draft_depth_seen = draft_.depth_seen();
    if (m.draft_depth_seen > kPos) m.draft_depth_seen = kPos;
    for (int j = 0; j < m.draft_depth_seen && j < kPos; ++j) {
        m.draft_pos_reached [j] = draft_.reached(j);
        m.draft_pos_accepted[j] = draft_.hits(j);
    }
    m.lookup_proposals   = lookup_.proposed();
    m.lookup_held        = lookup_.held_count();
    m.lookup_held_drafts = lookup_.held_drafts();
    m.lookup_held_hits   = lookup_.held_hits();
    if (draft_.adaptive()) {
        m.draft_adaptive = true;
        /* Over the running sequences whose estimate has started; one that has not drafted yet
         * has no window to report. */
        int64_t sum = 0, n = 0;
        for (int32_t slot : running_) {
            const SchedReq& s = *reqs_[(size_t)slot];
            if (s.adapt.depth <= 0) continue;
            /* The window it drafts into: its stop under the step's head depth. */
            sum += draft_.window_of(s.adapt);
            ++n;
        }
        m.draft_depth_adaptive = n ? (float)((double)sum / (double)n) : 0.0f;
        const int kDepth = (int)(sizeof m.draft_verify_depth / sizeof m.draft_verify_depth[0]);
        for (int d = 0; d < kDepth; ++d) m.draft_verify_depth[d] = draft_.verified_at(d);
    }
    return m;
}

}  /* namespace rad */
