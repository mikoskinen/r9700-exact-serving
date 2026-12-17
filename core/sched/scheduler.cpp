/* scheduler.cpp -- one decision per step. See scheduler.h for the shape and spec §7.1 for why.
 */
#include "scheduler.h"
#include "lanes.h"
#include "kvstream/nvmetier.h"   /* PREFIX-NM: the NOMIRROR adoption guard */
#include "mm/processor.h"

#include "server/sink.h"
#include "runtime/fn4_switch.h"
#include "qrdb.h"   /* qwen-amd lane L3 lever QRD-B */

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>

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

/* Reclaiming KV from the prefix cache for a request: at most kEvictRounds rounds of
 * kEvictBlocks blocks each. Bounded, because an unbounded loop on the scheduler thread stalls the
 * server silently; batched, so a large shortfall does not walk the LRU list block by block. */
/* lever DF2 (qwen4-df2, 05.12.2026; RADIANCE_FN4_DF2=1 at start -- the Qwen 4 plugin's word that declares RadixArk's DFlash2 block
 * drafter in place of the MTP head): a hybrid trunk (linear state) carries no drafter window in its snapshots (Engine::
 * drafter_window_snap), so a prefix hit recomputes the prompt's last `window` tokens (draft refill) from the deepest checkpoint at or
 * below prompt - window. Today's give-back limit, 2 x window, keeps the WHOLE hit -- and with it the drafter's hole, no drafting for a
 * whole window of tokens -- wherever that checkpoint lies further down, as one cold chunk (up to the step's max_tok rows) can:
 * q4df2b-1205-a's D3 long set (prompts of 15,337 tokens hitting 15,104, checkpoints at 10,240 / 15,104) would give back 4,864 > 4,096,
 * so 766 of 857 decode steps went undrafted (1.166 tokens a step). Under the word the limit is 2 x window + max_tok (the widest step a
 * checkpoint grid has between two points), so the deepest checkpoint below the window serves. Unset: 2 x window, today's. */
static bool df2_word() {
    const char* e = std::getenv("RADIANCE_FN4_DF2");
    return e && *e && *e != '0';
}
static int64_t df2_give_back(int64_t window, int64_t max_tok) {
    const char* e = std::getenv("RADIANCE_FN4_DF2");   /* read where called (init, an admission's lookup): a test sets it per case */
    return e && *e && *e != '0' ? 2 * window + std::max<int64_t>(0, max_tok) : 2 * window;
}

/* lever DDC: exactly `n` whole numbers separated by commas, spaces tolerated (the flags' own
 * parser allows them, so this must read the same text the same way). */
static bool parse_int_list_text(const std::string& s, int n, int* out) {
    const char* p = s.c_str();
    for (int k = 0; k < n; ++k) {
        char* e = nullptr;
        const long v = std::strtol(p, &e, 10);
        if (e == p) return false;
        out[k] = (int)v;
        p = e;
        while (*p == ' ') ++p;
        if (k + 1 < n) {
            if (*p != ',') return false;
            ++p;
            while (*p == ' ') ++p;
        }
    }
    return true;
}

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

int Scheduler::set_draft_dcap_n(int v) {   /* SPB (tp8 loop D20: 101 .. 164 holds the depth at the cap from v - 100 rows) */
    std::lock_guard<std::mutex> lk(mu_);
    if ((v >= 1 && v <= 64) || (v >= 101 && v <= 164)) draft_.set_dcap_n(v);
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
        /* Qwen loop round 64: 3 = lever PUBL (mode 2's cache contents for every lookup, published on demand; pub_on_demand) */
        pub_mode_ = e && (!std::strcmp(e, "1") || !std::strcmp(e, "2") || !std::strcmp(e, "3")) ? std::atoi(e) : 0;
        pub_prompt_ = pub_mode_ >= 1;
        if (pub_prompt_ && lane_ <= 0 && cfg.prefix_cache)
            RAD_INFO("scheduler: RADIANCE_SCHED_PUB_PROMPT=%d (tp8 loop D55) -- a prompt's computed blocks go into the prefix cache "
                     "when its last chunk commits%s, not only at its close: a prompt admitted after that (another lane's too) hits them",
                     pub_mode_, pub_mode_ == 2 ? " and at every prefill chunk's commit before it (D55b)"
                              : pub_mode_ == 3 ? " and, before an admission's lookup, a running prompt's committed part that the newcomer "
                                                 "shares past what it last published (lever PUBL: mode 2's contents for every lookup, no "
                                                 "per-chunk publish; under lanes as mode 2)"
                                               : "");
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
    }
    {   /* qfn-on-ds Q18 (FINDINGS F11): one prefill sequence a step under BI chunking 6 (scheduler.h bi_one_pf_) */
        const char* e = std::getenv("RADIANCE_SCHED_BI_ONE_PF");
        bi_one_pf_ = e && !std::strcmp(e, "1");
        if (bi_one_pf_ && lane_ <= 0)
            RAD_INFO("scheduler: RADIANCE_SCHED_BI_ONE_PF=1 (qfn-on-ds Q18) -- under lever BI chunking 6 a step carries at most one "
                     "prefill sequence: a second prompt's piece waits for the next step (every piece alone or beside decode rows)");
    }
    {   /* qfn-on-ds Q92 (FINDINGS F78): lever AGR and the step-host note (scheduler.h agr_ / hn_on_) */
        const char* e = std::getenv("RADIANCE_SCHED_ADMIT_GATE");
        agr_ = e && *e ? (std::atoi(e) & 7) : 0;
        if (agr_ && lane_ <= 0)
            RAD_INFO("scheduler: RADIANCE_SCHED_ADMIT_GATE=%d (qfn-on-ds Q92, F78)%s%s%s", agr_,
                     (agr_ & 1) ? " -- a fresh prompt's room gate is asked BEFORE its restore (the cache's own blocks counted as "
                                  "room): one no eviction could seat now restores and evicts nothing" : "",
                     (agr_ & 2) ? "; a fresh prompt the room gate refuses ends the step's admission walk (first come, first "
                                  "seated)" : "",
                     (agr_ & 4) ? "; the room gate asks the prefix cache for the entries the prompt is short in one call "
                                  "(qfn-on-ds Q103 lever GEV, F80), not 256 a round" : "");
        hn_on_ = std::getenv("RADIANCE_LOG_STEP_HOST") != nullptr;
        /* Qwen loop round 61 (FINDINGS TEST note 10:48: the cache gap is now hit-cut tokens): one line an admission whose
         * attention hit passes its linear resume -- where the cut tokens sit against the snapshot grid. Log only. */
        hc_log_ = std::getenv("RADIANCE_LOG_HIT_CUT") != nullptr;
        if (hc_log_) RAD_INFO("scheduler: RADIANCE_LOG_HIT_CUT -- one 'hit cut' line an admission whose prefix hit "
                              "resumes below its attention match (log only)");
    }
    {   /* qfn-on-ds lever PCR (Qwen loop round 58): the publish trim's free reserve, the DS line's RADIANCE_PC_KEEP reserve part
         * (tp8 loop P82 lever PCK, value / 4: 0 a quarter = today, 1 an eighth, 2 a sixteenth, 3 a thirty-second, 4 none).
         * qwen4-pck lever PCK: the same value is fn4 pc_keep's start (fn4_switch.cpp env_pc_keep: this atoi parse); the trim reads
         * this pcr_sel_ while pc_keep stays at it and pc_keep / 4 once a POST moved it, and the retention part (value % 4) is read
         * now too, by the prefix cache at every retention run (0 = the start's --checkpoint-policy, 1 geometric-backoff, 2 tip-only,
         * 3 keep-all) */
        const char* e = std::getenv("RADIANCE_PC_KEEP");
        const int v = e && *e ? std::atoi(e) : 0;
        pcr_sel_ = v > 0 ? std::min(v / 4, 4) : 0;
        if (v > 0 && lane_ <= 0) {
            static const char* const kName[5] = { "a quarter (today)", "an eighth", "a sixteenth", "a thirty-second",
                                                  "none (entries leave only where an admission or a growth evicts)" };
            static const char* const kRet[4] = { "", "; the retention part (value % 4 = 1, qwen4-pck lever PCK): a full snapshot store "
                                                     "runs geometric-backoff", "; the retention part (value % 4 = 2, qwen4-pck lever "
                                                     "PCK): a full snapshot store runs tip-only", "; the retention part (value % 4 = 3, "
                                                     "qwen4-pck lever PCK): a full snapshot store runs keep-all" };
            RAD_INFO("scheduler: RADIANCE_PC_KEEP=%d (qfn-on-ds lever PCR, the DS line's P82 reserve part): the prefix cache's publish "
                     "trim keeps %s of the KV pool free%s", v, kName[pcr_sel_], v <= 19 ? kRet[v % 4] : "");
        }
    }
    {   /* Qwen loop round 59 (Q118, FINDINGS TEST note 08:20): the admission walk's reclaim for an overdue kept request
         * (scheduler.h kr_on_); on unless RADIANCE_SCHED_KEEP_RECLAIM=0 */
        const char* e = std::getenv("RADIANCE_SCHED_KEEP_RECLAIM");
        kr_on_ = !(e && !std::strcmp(e, "0"));
        if (!kr_on_ && lane_ <= 0)
            RAD_INFO("scheduler: RADIANCE_SCHED_KEEP_RECLAIM=0 -- an overdue fn4 preempt_keep request the pool cannot take holds "
                     "the admission walk with no reclaim (the walk before Qwen loop round 59; an idle engine can stall there)");
    }
    {   /* tp8 loop F71: the inbox rows count where a plan takes the step's max_tok room (lanes only; see scheduler.h) */
        const char* e = std::getenv("RADIANCE_PP_PLAN_RESERVED");
        plan_reserved_ = e && !std::strcmp(e, "1");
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
        {
            const char* u = std::getenv("RADIANCE_DECODE_ROW_CAP_UNIFORM");
            cap_uniform_ = u && !std::strcmp(u, "1");
            if (cap_uniform_ && lane_ <= 0)
                RAD_INFO("lever CAP48: RADIANCE_DECODE_ROW_CAP_UNIFORM=1 -- a capped step keeps one draft depth for every decode "
                         "sequence (the rows left below the cap are not handed on; qfn-on-ds round 2)");
        }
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
    /* qwen-amd lever PCE (port of tp8 loop D110): an entry past the groups' lcm must divide the chunk quantum, where every snapshot
     * lands, or a snapshot would sit off the entry grid and never hit */
    if (pc_ && cfg.prefix_cache && pc_->entry_tokens() > 0 && pc_->entry_tokens() > pc_->entry_lcm() && geo_.quantum > 0 &&
        geo_.quantum % pc_->entry_tokens() != 0) {
        RAD_ERR("scheduler: RADIANCE_PREFIX_ENTRY_TOKENS=%lld does not divide the chunk quantum %lld, where every snapshot lands: "
                "start without it, or with a divisor of %lld that is a multiple of %lld (lever PCE)",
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
        if (df2_give_back(draft_refill_, cfg.max_tok) != 2 * draft_refill_)
            RAD_INFO("lever DF2 (RADIANCE_FN4_DF2=1): draft refill gives back up to %lld tokens (2 x the drafter's window + one "
                     "%lld-row step), so a hit resumes at the deepest checkpoint below the window instead of keeping a hole",
                     (long long)df2_give_back(draft_refill_, cfg.max_tok), (long long)cfg.max_tok);
    }
    if (pc) pc->set_drafter_floor(draft_refill_);
    /* lever DF2S (qwen4-df2s, 05.12.2026): the drafter's window rides in the snapshot beside the linear state (the engine's
     * KVManager::set_drafter_window_snapshot(on, true) under RADIANCE_FN4_DF2=1), so no hit leaves a hole and nothing above
     * refills; a hit whose slot lacks a real window (ckpt_drafter_window: its saver's own drafter cache had a hole there)
     * takes draft refill for that hit only (admit_one). */
    df2s_window_ = 0;
    df2s_n_[0] = df2s_n_[1] = 0;
    bool dsnap = draft_group_ >= 0 && kv->window_snapshot(draft_group_);
    for (size_t i = 0; i < prog.kv_groups.size() && !dsnap; ++i)   /* a drafter's group by its flag (KVGroupInfo::drafter) */
        dsnap = prog.kv_groups[i].drafter && kv->window_snapshot((int32_t)i);
    if (cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_BLOCK && prog.drafter.window > 0 && !hit_holes_draft_ && dsnap &&
        df2_word()) {
        df2s_window_ = prog.drafter.window;
        RAD_INFO("lever DF2S (RADIANCE_FN4_DF2=1): the drafter's window rides in the snapshot beside the linear state -- a "
                 "prefix hit resumes the drafter at the snapshot, no draft refill; a slot without a real window takes draft "
                 "refill for that hit (window %lld, give-back up to %lld tokens)", (long long)df2s_window_,
                 (long long)df2_give_back(df2s_window_, cfg.max_tok));
    }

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
    /* lever DDC (digest 17.12. item 8): the depth's context buckets, as --draft-ctx-borders /
     * --draft-ctx-depths gave them (both parsed and validated in config). The borders are tokens;
     * the depths are the fixed window's calibrated held depth per bucket (0 = the row rule). */
    if (!cfg.draft_ctx_borders.empty()) {
        int b[2] = {};
        if (parse_int_list_text(cfg.draft_ctx_borders, 2, b)) {
            dp.ctx_b1 = b[0];
            dp.ctx_b2 = b[1];
        }
    }
    if (!cfg.draft_ctx_depths.empty()) {
        int d[3] = {};
        if (parse_int_list_text(cfg.draft_ctx_depths, 3, d)) {
            dp.ctx_depth[0] = d[0];
            dp.ctx_depth[1] = d[1];
            dp.ctx_depth[2] = d[2];
        }
    }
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
        /* IDEAS lever XCH: the cross-request history's ring (tokens; 0 = none), consulted only by the hybrid */
        xh_.configure(env_int("RADIANCE_DRAFT_XHIST", 0, 1 << 24, 0));
        if (xh_.on())
            RAD_INFO("draft hybrid (IDEAS lever XCH): a ring of %d validated output tokens across requests, 8- / 4-gram index, "
                     "consulted where a request's own lookup has no long match", env_int("RADIANCE_DRAFT_XHIST", 0, 1 << 24, 0));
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
        const int64_t m = lane_ == 0 ? 0 : LaneSet::lane_rows_env();
        builder_.set_bt_rows(bgl ? LaneSet::bg_rows_env() : m > 0 ? LaneSet::lane_rows(cards, m, cfg.max_seqs) : 0);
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
    s.pub_prompt = false;  /* tp8 loop D55: a recycled slot's request has not published its prompt */
    s.pub_held = false;    /* tp8 loop D55b */
    s.pub_end = 0;         /* Qwen loop round 64 lever PUBL */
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
    s.bypass_run = false;
    s.noa_starved = false;
    s.noa_displaced = false;
    /* qfn-on-ds lever SRB: a recycled slot kept the previous request's estimate, refusal stamp and wait stamp -- a stale
     * estimate would order this request by another's rows */
    s.srb_est = -1;
    s.srb_refused_us = 0;
    s.srb_since_us = 0;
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
    /* Qwen loop round 87 lever VCF form 3: this proposal's scores, if the drafter's step that made it handed them over */
    s.vba_cpn = vconf_epoch_ > 0 && s.vba_ce == vconf_epoch_ ? s.vba_cn : 0;
    for (int32_t j = 0; j < s.vba_cpn; ++j) s.vba_cp[j] = s.vba_c[j];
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

/* Drop every entry, in VRAM or not (IPrefixCache::reset): an eviction does not forget an entry
 * the idle tiers hold a copy of. */
int64_t Scheduler::reset_prefix_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pc_ || !cfg_.prefix_cache) return RAD_E_UNSUPPORTED;
    const int64_t dropped = pc_->reset();
    RAD_INFO("prefix cache: reset, %lld entries dropped", (long long)dropped);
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
    if (pc_ && pc_->entry_tokens() > 0) entry = pc_->entry_tokens();   /* qwen-amd lever PCE (tp8 loop D110's 9747ad69): the cache's own entry */
    /* qfn-on-ds lever PCR (RADIANCE_PC_KEEP / 4, the DS line's P82 R): the reserve as a share of the pool -- a quarter (0, today),
     * an eighth, a sixteenth, a thirty-second, or none (4: entries go only when an admission or a growth needs the room).
     * qwen4-pck lever PCK: fn4 pc_keep / 4 once a POST moved pc_keep off its start value, read at every trim; at the start value the
     * scheduler's own start parse above (pcr_sel_), so a start without a POST trims exactly as before the switch existed */
    static const int kPcrDiv[5] = { 4, 8, 16, 32, 0 };
    const int pck = fn4::pc_keep();
    const int pcr_sel = pck != fn4::pc_keep_start() ? std::min(pck / 4, 4) : pcr_sel_;
    if (kPcrDiv[pcr_sel] == 0) return;
    int64_t short_by = 0;
    for (int32_t g : cg) {
        const int64_t total = kv_->total_blocks(g), bs = kvgeom_.g[(size_t)g].block_size;
        if (total <= 0 || bs <= 0) continue;
        const int64_t reserve = total / kPcrDiv[pcr_sel];   /* a quarter of the pool stays free (lever PCR 0 = today) */
        /* Free against the carve, not free_blocks(): on an elastic pool free_blocks() is bounded
         * by the live mark, so a pool that returned its unused top would read as nearly full and
         * the trim would drain the cache for room the pool can grow back into. */
        const int64_t blocks = reserve - (total - kv_->held_blocks(g));
        const int64_t per = std::max<int64_t>(entry / bs, 1);
        if (blocks > 0) short_by = std::max(short_by, (blocks + per - 1) / per);
    }
    if (short_by > 0) (void)pc_->trim(short_by);
}

/* What a request computed, into the prefix cache, while it still owns the blocks: at its close,
 * and at a preemption, whose recompute then adopts its prompt instead of computing it again.
 * True when published. */
void Scheduler::publish_prompt_done(SchedReq& s) {
    if (!pub_prompt_ || s.pub_prompt || !s.req || s.lent > 0 || s.req->embed) return;
    if ((int64_t)s.req->n_computed < (int64_t)s.req->prompt.size()) return;
    s.pub_prompt = true;
    if (publish_prefix(s)) {
        ++pub_prompt_n_;
        pub_prompt_tok_ += s.req->n_computed;
        RAD_DEBUG("prefix cache: request %llu's prompt of %lld tokens published at its last chunk's commit (tp8 loop D55; %lld so "
                  "far)", (unsigned long long)s.req->id, (long long)s.req->n_computed, (long long)pub_prompt_n_);
    }
}

/* tp8 loop D55b: RADIANCE_SCHED_PUB_PROMPT=2 -- the committed part of a running prompt, chunk by chunk */
void Scheduler::publish_chunk_done(SchedReq& s) {
    if (pub_mode_ < 2 || s.pub_prompt || !s.req || s.req->embed) return;
    if ((int64_t)s.req->n_computed >= (int64_t)s.req->prompt.size()) return;   /* the last chunk: publish_prompt_done */
    if (publ_on()) { ++publ_skipped_; return; }   /* lever PUBL: published on demand (pub_on_demand) */
    (void)publish_prefix(s);
}

/* Qwen loop round 64 lever PUBL (RADIANCE_SCHED_PUB_PROMPT=3; QUEUE Q135): before `s`'s restore / lookup, each running prompt of
 * this lane whose committed part shares >= kPubHoldMin tokens with `s`'s prompt past what it last published goes into the cache
 * now -- what mode 2 published at that prompt's last commit (the same committed end, publish_prefix), at the one moment a lookup
 * can use it. A prompt whose last chunk committed published already (pub_prompt); nothing else changes. */
void Scheduler::pub_on_demand(const SchedReq& s) {
    if (!s.req || s.req->embed) return;
    const std::vector<int32_t>& p = s.req->prompt;
    for (int32_t slot : running_) {
        if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) continue;
        SchedReq& o = *reqs_[(size_t)slot];
        if (&o == &s || !o.req || o.req->embed || o.req->state != ReqState::Running || o.pub_prompt) continue;
        const std::vector<int32_t>& q = o.req->prompt;
        const int64_t done = std::min<int64_t>(o.req->n_computed, (int64_t)q.size());
        if (done <= o.pub_end) continue;                                          /* nothing committed since its last publish */
        const size_t n = std::min(p.size(), (size_t)done);
        const int64_t common = (int64_t)(std::mismatch(p.begin(), p.begin() + (long)n, q.begin()).first - p.begin());
        if (common < kPubHoldMin || common <= o.pub_end) continue;                /* nothing shared it has not published */
        if (publish_prefix(o)) {
            o.pub_end = o.req->n_computed;
            ++publ_n_;
            publ_tok_ += o.req->n_computed;
            if (publ_n_ == 1 || publ_n_ % 500 == 0)
                RAD_INFO("lever PUBL (RADIANCE_SCHED_PUB_PROMPT=3): %lld on-demand publish(es) of a running prompt's committed part "
                         "(%lld tokens in all; this one request %llu at %lld, for request %llu sharing %lld); %lld chunk publish(es) "
                         "not made", (long long)publ_n_, (long long)publ_tok_, (unsigned long long)o.req->id,
                         (long long)o.req->n_computed, (unsigned long long)s.req->id, (long long)common, (long long)publ_skipped_);
        }
    }
}

/* tp8 loop D55b: does a RUNNING prompt (this lane's or another's: the lane schedulers share lane 0's mutex) share at least
 * kPubHoldMin tokens with `s`'s prompt and not yet have that head in the cache? Only fresh requests wait, only on admitted ones
 * (never on another waiting one: no cycle), and never past pub_hold_us_ from the arrival. */
bool Scheduler::pub_holds(const SchedReq& s) const {
    if (pub_hold_us_ <= 0 || !s.req || s.req->embed || s.req->media || s.req->n_computed != 0 ||
        s.req->state == ReqState::Preempted)
        return false;
    if (s.arrived_us <= 0 || mono_us() - s.arrived_us > pub_hold_us_) return false;
    const std::vector<int32_t>& p = s.req->prompt;
    auto holds_on = [&](const SchedReq* o) {
        if (!o || o == &s || !o->req || o->req->embed || o->req->state != ReqState::Running) return false;
        const std::vector<int32_t>& q = o->req->prompt;
        const size_t n = std::min(p.size(), q.size());
        const int64_t common = (int64_t)(std::mismatch(p.begin(), p.begin() + (long)n, q.begin()).first - p.begin());
        if (common < kPubHoldMin) return false;
        /* available: the whole prompt published (D55), or with per-chunk publishing its computed end past the head */
        if (o->pub_prompt || (int64_t)o->req->n_computed >= (int64_t)q.size()) return false;
        if (pub_mode_ >= 2 && (int64_t)o->req->n_computed >= std::min<int64_t>(common, (int64_t)p.size() - 1)) return false;
        return true;
    };
    auto scan = [&](const Scheduler& L) {
        for (int32_t slot : L.running_)
            if (holds_on(slot >= 0 && (size_t)slot < L.reqs_.size() ? L.reqs_[(size_t)slot].get() : nullptr)) return true;
        return false;
    };
    /* this walk's own admissions join running_ only after the walk (took_): a sibling admitted just before is running too */
    for (size_t i : took_)
        if (i < waiting_.size() && holds_on(reqs_[(size_t)waiting_[i]].get())) return true;
    if (lanes_ && n_lanes_ > 1) {
        for (int l = 0; l < n_lanes_; ++l)
            if (const Scheduler* L = lanes_->lane(l); L && scan(*L)) return true;
        return false;
    }
    return scan(*this);
}

bool Scheduler::publish_prefix(SchedReq& s) {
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
            const int rc = pc_->insert(*s.req, pub_blocks_, s.req->n_computed);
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
    if (xh_.on()) xh_flush(s, true);   /* IDEAS lever XCH: the rest of its output into the cross-request history */
    /* Publish before freeing: this is the only moment the whole prefix is both computed and still
     * owned. insert() takes its own KV references, so the blocks survive the free below. Cancelled
     * and failed requests are published too; their prompts were computed, and a client that hangs
     * up mid-answer is likely to ask for that prefix again. */
    if (publish) (void)publish_prefix(s);

    if (cfg_.prefix_cache && pc_) pc_->release(*s.req);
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

/* qwen-amd lane L3 lever QRD-B (core/sched/qrdb.h; start word RADIANCE_SCHED_QRDB=<ranks>, or in process the core word core_form bit 128 =
 * four ranks): a PURE decode plan's entries in the order
 * that gives lever QRD's contiguous row slices equal indexer work (no row's bytes move: QRD's construction + the step's batch
 * invariance). Called after the decode-first partition and the row cap, before anything reads the rows' order (the card's row
 * descriptors, the build). Returns whether the order changed; the caller rewrites the entry indices. */
static bool qrdb_apply(StepPlan& p, int64_t* n_steps, int64_t* n_moved) {
    /* in process (03.12.2026): the core word core_form bit 128 = QRD-B at four ranks (A / B blocks on one start; core-only, read a step) */
    int R = qrdb_ranks();
    if (R <= 0 && (fn4::core_form() & 128)) R = 4;
    if (R <= 0) return false;
    for (const StepEntry& e : p.e) if (e.is_prefill || e.home >= 0) return false;
    const int n = (int)p.e.size();
    std::vector<int32_t> rows((size_t)n), perm;
    std::vector<int64_t> ctx((size_t)n);
    for (int i = 0; i < n; ++i) { rows[(size_t)i] = p.e[(size_t)i].n_tokens; ctx[(size_t)i] = p.e[(size_t)i].ctx_len; }
    if (!qrdb_order(n, rows.data(), ctx.data(), R, &perm)) return false;
    std::vector<StepEntry> old(p.e);
    int64_t moved = 0;
    for (int i = 0; i < n; ++i) { p.e[(size_t)i] = old[(size_t)perm[(size_t)i]]; moved += perm[(size_t)i] != i; }
    ++*n_steps; *n_moved += moved;
    if (*n_steps == 1 || (*n_steps & 8191) == 0)   /* the engagement line: the first reordered step, then every 8,192 */
        std::fprintf(stderr, "radiance: scheduler: lever QRD-B (RADIANCE_SCHED_QRDB=%d): %lld decode steps reordered for QRD's row slices, "
                             "%lld entries moved (this one: %d entries, %lld moved)\n", R, (long long)*n_steps, (long long)*n_moved, n,
                     (long long)moved);
    return true;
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
    nca_next_ = false;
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
    /* IDEAS lever XCH: no long match in the request's own text -- the latest one in other requests' validated outputs, the
     * whole window or nothing (a longer verified match than the own one wins) */
    if (xh_.on() && *match < match_cap) {
        std::vector<int32_t> tail;
        const int64_t L = std::min<int64_t>(seq.size(), 256);
        tail.reserve((size_t)L);
        for (int64_t i = seq.size() - L; i < seq.size(); ++i) tail.push_back(seq[i]);
        int32_t xo[RAD_SCHED_MAX_SPEC];
        int xm = 0;
        const int xn = xh_.propose(tail.data(), L, depth, xo, &xm, match_cap);
        if (xn == depth && xm > *match) {
            for (int d = 0; d < depth; ++d) out[d] = xo[d];
            *match = xm;
            ++const_cast<Scheduler*>(this)->xh_used_;
            return depth;
        }
    }
    return n;
}

/* IDEAS lever XCH: a request's new output into the cross-request history as one run (with up to 7 of its earlier tokens as
 * context), every 32 tokens and at its end */
void Scheduler::xh_flush(SchedReq& s, bool final) {
    if (!s.req) return;
    const Request& r = *s.req;
    const int64_t n = (int64_t)r.output.size();
    if (n - s.xh_done < (final ? 1 : 32)) return;
    const int64_t ctx = std::min<int64_t>(7, s.xh_done);
    const int64_t from = s.xh_done - ctx;
    xh_.append(r.output.data() + from, n - from, ctx);
    s.xh_done = n;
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
    /* qfn-on-ds: 5 / 6 are the Qwen line's (fn4 BI chunking 5 the proof form, 6 alone's piece whole or a step of its own) */
    const int m = (v && v[0] >= '1' && v[0] <= '6' && !v[1]) ? v[0] - '0' : 0;
    if (v && *v && !(m || (v[0] == '0' && !v[1])))
        std::fprintf(stderr, "radiance: scheduler: RADIANCE_SCHED_BI_CHUNK=%s is not 0 .. 6: today's chunking\n", v);
    if (m)
        std::fprintf(stderr, "radiance: scheduler: lever BI chunking %d (RADIANCE_SCHED_BI_CHUNK): %s; a chunk that does "
                             "not fit the step waits\n", m,
                     m == 1 ? "every prefill chunk on alone's boundaries (span, interval grid, tail, end)"
                     : m == 2 ? "every prefill chunk on the checkpoint-interval grid or the prompt's end, no span"
                     : m == 3 ? "beside other work a chunk ends on the checkpoint-interval grid inside alone's piece (each "
                                "part >= 128 rows) or at the piece's end"
                     : m == 5 ? "a prefill takes a step of its own (its alone step), the decode rows the next"
                     : m == 6 ? "alone's piece whole beside other work where it fits, else in a step of its own (no cut)"
                              : "beside other work a chunk ends on the RADIANCE_SCHED_BI_GRID grid (default 1024) inside alone's "
                                "piece (each part >= 128 rows) or at the piece's end");
    return m;
}

static constexpr int64_t kBiMinPiece = 128;

/* qfn-on-ds Q18 (FINDINGS F11, 21.11.2026): F11's deep 12-row tail answered otherwise only in a step that also carried another
 * prompt's piece (T 1,236 = 29 x 4 + 12 + 1,108); beside decode rows alone it kept its bytes. With RADIANCE_SCHED_BI_ONE_PF=1 the
 * step being planned takes no second prefill sequence under chunking 6, whatever op made the difference. */
bool Scheduler::bi_pf_full() const {
    if (!bi_one_pf_ || bi_chunk_ != 6) return false;
    for (const StepEntry& e : plan_.e)
        if (e.is_prefill) return true;
    return false;
}

/* RADIANCE_SCHED_BI_GRID: lever BI chunking 4's grid G (default 1024); a divisor of the interval, a multiple of 32. */
static int64_t bi_grid_env() {
    const char* v = std::getenv("RADIANCE_SCHED_BI_GRID");
    const long g = v && *v ? std::strtol(v, nullptr, 10) : 1024;
    return g >= 128 && g % 32 == 0 ? g : 1024;
}

/* qfn-on-ds Q165 (Qwen loop round 85, FINDINGS TEST note 17:55 / DEV answer 17:46): RADIANCE_SCHED_BI_D_STRICT=1 at start -- under
 * sched_bi_chunk 3 / 4 a step that carries other sequences is never planned wider than the shared budget (the engine's contract
 * with the plugin, RadBuildCtx::max_mixed_tok; Flash-Next's QSA refuses such a step, arch/common/rad_qsa.h:672-676, and the
 * engine stops). Where option D's 'nothing fits' fallback would take its piece over the budget beside planned rows, the request
 * takes the next step alone instead (option 6's lone step, bi6_wait_; the decode rows' turn after it as 6 gives it). Unset =
 * today (the DS line's plugin serves the wide mixed step: tp8 F71's form). */
static bool bi_d_strict_env() {   /* read where it acts (a test sets it per case) */
    const char* v = std::getenv("RADIANCE_SCHED_BI_D_STRICT");
    return v && *v && *v != '0';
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
    /* 6 (15.11.2026, Qwen, qwen/build2/LONGPROMPT.md): never cut. A cut piece's rows take other forms than alone's piece
     * gives them -- Flash-Next's dense prefill attention splits the KV by the launch's rows (abi/rad_prefill_split.h: 1024
     * rows of one KV head split in 2, 1345 rows and up not), kBiMinPiece's premise -- and a step wider than the shared
     * budget beside other sequences is refused (QSA's score plane) or pipelined. The piece runs whole where it fits;
     * else the request takes the next step alone (bi6_wait_; option 5's lone step for this one request). */
    if (bi_chunk_ == 6) {
        if (pe - n <= room) return whole();
        if (!bi6_wait_) bi6_wait_ = r.id;
        return 0;
    }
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
    bool pf = false;
    for (const StepEntry& e : plan_.e) pf = pf || e.is_prefill;
    if (pf) return 0;
    int64_t emin = pe;
    if (G > 0)
        for (int64_t e = (n / G + 1) * G; e < pe; e += G)
            if (e - n >= kBiMinPiece && pe - e >= kBiMinPiece) { emin = e; break; }
    if (emin - n > cfg_.max_tok - room_taken()) return 0;   /* tp8 loop F71: the inbox rows set aside count when set */
    /* Q165 (RADIANCE_SCHED_BI_D_STRICT): over the shared budget only alone in the step; beside planned rows the lone step */
    if (bi_d_strict_env() && !plan_.e.empty() && room_taken() + (emin - n) > geo_.shared_tok) {
        if (!bi6_wait_) bi6_wait_ = r.id;
        return 0;
    }
    if (emin == pe) return whole();
    s.bi_beg = pb;
    s.bi_end = pe;
    s.bi_ckpt = ck;
    return emin - n;
}

int64_t Scheduler::lane_decode_room() const { return kDstDecodeRoom; }

/* Q165: option D (3 / 4) under RADIANCE_SCHED_BI_D_STRICT uses option 6's lone-step machinery (bi6_wait_ / bi6_lone_last_) */
bool Scheduler::bi6_open() const { return (bi_chunk_ == 3 || bi_chunk_ == 4) && bi_d_strict_env(); }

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

/* IDEAS lever VBA: a verify of n_spec head drafts that accepted `accepted` -- each evaluated position's conditional
 * acceptance moves toward the outcome with a half-life of kVbaHalf verifies (prior 0.5 before its first) */
void Scheduler::vba_observe(SchedReq& s, int32_t n_spec, int32_t accepted) {
    constexpr double kVbaHalf = 32.0;
    static const double alpha = 1.0 - std::pow(0.5, 1.0 / kVbaHalf);
    const int32_t k = std::min<int32_t>(n_spec, RAD_SCHED_MAX_SPEC);
    for (int32_t j = 0; j < k && j <= accepted; ++j) {   /* position j is evaluated only if every earlier one held */
        const double x = j < accepted ? 1.0 : 0.0;
        const double a = s.vba_a[j] > 0.0f ? (double)s.vba_a[j] : 0.5;
        s.vba_a[j] = (float)std::max(1e-4, a + (x - a) * alpha);
    }
    /* Qwen loop round 87 lever VCF form 3: the verified proposal's own scores against its outcome, position by evaluated position */
    const int32_t kc = std::min<int32_t>(k, s.vba_cpn);
    for (int32_t j = 0; j < kc && j <= accepted; ++j) {
        s.vcf_x += ((j < accepted ? 1.0 : 0.0) - s.vcf_x) * alpha;
        s.vcf_p += ((double)s.vba_cp[j] - s.vcf_p) * alpha;
    }
    s.vba_cpn = 0;
}

/* lever VCF form 3: rho_s = the sequence's evaluated outcomes over its scores' predictions (running means; a pseudo-count of
 * 0.05 on both keeps it at ~1 before any scored verify) */
static inline double vcf_rho_of(const SchedReq& s) { return (s.vcf_x + 0.05) / (s.vcf_p + 0.05); }

double Scheduler::vcf_rho(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    return it == by_id_.end() ? 0.0 : vcf_rho_of(*reqs_[(size_t)it->second]);
}

void Scheduler::vba_conf_begin() {
    std::lock_guard<std::mutex> lk(mu_);
    ++vconf_epoch_;
}

int Scheduler::set_vba_conf(uint64_t id, const float* p, int n) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return RAD_E_NOTFOUND;
    if (n < 0 || (n > 0 && !p)) return RAD_E_INVAL;
    SchedReq& s = *reqs_[(size_t)it->second];
    const int k = std::min<int>(n, RAD_SCHED_MAX_SPEC);
    for (int j = 0; j < k; ++j) s.vba_c[j] = std::isfinite(p[j]) ? std::min(1.0f, std::max(1e-4f, p[j])) : 0.5f;
    s.vba_cn = k;
    s.vba_ce = vconf_epoch_;
    return RAD_OK;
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
    /* One decode entry's drafts cut to its first k (a prefix of the drafter's proposal, as the window caps cut it); the
     * request's window kept equal to the entry's on the running path, set_draft's count on the step issued ahead. */
    auto trim = [&](StepEntry& e, int32_t k) {
        cut += e.n_spec - k;
        e.n_spec = k;
        e.n_draft = k;
        e.n_tokens = 1 + k;
        if (k == 0) e.ngram = false;
        if (e.slot < 0 || (size_t)e.slot >= reqs_.size() || !reqs_[(size_t)e.slot]) return;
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
    };
    /* Lever DLM (Qwen loop FINDINGS F24): one draft depth a step under a mask of counts. A mask with a hole is not
     * non-increasing in the count, so a proposal drafted under one cycle's D can be planned under a deeper one: a newcomer's
     * first proposal is drafted in its lone prefill step's cycle (k decoding sequences, itself not yet one of them) while the
     * others drafted in the cycle before (k + 1: the sequence that ended there still counted), and the next cycle opens at
     * k + 1 (mask 55: k = 4 -> D 3, k + 1 = 5 -> D 4: dlm1 / dlm2 step `n_seq=5 n_tok=24`, one q 4 beside four q 5). A step
     * whose decode sequences verify at two depths leaves att_bi's per-sequence launches (rad_block_attn_gated_fp8.h:946 takes
     * only DT == D x qd; also bi_logits, hc_bi's bi_qd) and the newcomer's rows split their keys otherwise than alone. So under
     * the mask every decode entry is cut to the step's shallowest proposal; the threshold (mask 0: D non-increasing in the
     * count, lb31: 0 mixed-depth steps in 11,933) and every other start plan as before.
     * Qwen loop round 14 (QUEUE Q33, FINDINGS F42): the threshold still meets two depths in a step when a request reaches
     * --max-model-len (scheduler's spare = ctx_limit - 1 - n_computed caps its drafts: q 4 beside q 5 at <= 6 sequences,
     * lim2 2 of 8 passes differ) -- switch draft_uni 1 takes the same cut at every start. */
    /* IDEAS lever VBA (fn4 draft_vba = P): the step's decode entries verify P rows in all -- each keeps one, the P - seqs
     * draft rows go to the (sequence, position) pairs of the highest JOINT survival (the product of the sequence's
     * conditional acceptances up to that position; prior 0.5 a position), ties to the shallower position, then plan order
     * -- the greedy causal frontier of Hyperflare's packed verification (HYPERFLARE-IDEAS row 6). Each entry is cut to its
     * pairs (a prefix of its proposal, as every cap here cuts it); never deepened. Depths then differ inside a step, which
     * the plugins serve in each sequence's alone forms under the same switch (rad_arch.h vba_uneven); draft_uni's
     * one-depth cut is not taken under it. Drafting only: the verify emits the target's tokens (rule B). */
    const int vba = fn4::draft_vba();
    if (vba > 0 && seqs > 1 && top > 0 && !draft_.adaptive()) {
        struct Pair { double v; int32_t d; int32_t e; };
        std::vector<Pair> pr;
        std::vector<StepEntry*> ents;
        /* Qwen loop round 87 lever VCF (fn4 draft_vconf > 0): a head proposal whose drafter scores are of the current epoch
         * is valued by them -- each position's probability under the drafter, fresh for this proposal -- in place of the
         * sequence's half-life acceptance; a proposal without them (n-gram, no scores, an older epoch) as before */
        const int vcm = fn4::draft_vconf();
        const bool vcf = vcm > 0 && vconf_epoch_ > 0;
        for (StepEntry& e : p.e) {
            if (e.is_prefill) continue;
            const int32_t ei = (int32_t)ents.size();
            ents.push_back(&e);
            const SchedReq* sq = e.slot >= 0 && (size_t)e.slot < reqs_.size() ? reqs_[(size_t)e.slot].get() : nullptr;
            const bool fresh = vcf && sq && !e.ngram && sq->vba_ce == vconf_epoch_ && sq->vba_cn >= e.n_spec;
            if (vcf && e.n_spec > 0) ++vba_n_[fresh ? 3 : 4];
            double v = 1.0;
            /* form 3: the scores recalibrated by the sequence's own outcomes against them (rho_s x p, at most 1) */
            const double rho = fresh && vcm == 3 ? vcf_rho_of(*sq) : 1.0;
            for (int32_t d = 0; d < e.n_spec; ++d) {
                const float a = fresh ? (float)std::min(1.0, rho * (double)sq->vba_c[d]) : sq && !e.ngram ? sq->vba_a[d] : 0.0f;
                v *= a > 0.0f ? (double)a : 0.5;
                pr.push_back(Pair{ v, d, ei });
            }
        }
        const int64_t want = std::max<int64_t>(0, (int64_t)vba - seqs);
        if ((int64_t)pr.size() > want) {
            std::stable_sort(pr.begin(), pr.end(), [](const Pair& x, const Pair& y) {
                return x.v != y.v ? x.v > y.v : x.d != y.d ? x.d < y.d : x.e < y.e;
            });
            std::vector<int32_t> keep(ents.size(), 0);
            for (int64_t i = 0; i < want; ++i) keep[(size_t)pr[(size_t)i].e] = std::max(keep[(size_t)pr[(size_t)i].e],
                                                                                         pr[(size_t)i].d + 1);
            const int64_t before = cut;
            int32_t lo = INT32_MAX, hi = 0;
            for (size_t i = 0; i < ents.size(); ++i) {
                if (keep[i] < ents[i]->n_spec) trim(*ents[i], keep[i]);
                lo = std::min(lo, ents[i]->n_spec);
                hi = std::max(hi, ents[i]->n_spec);
            }
            p.n_tok -= cut - before;
            rows -= cut - before;
            drafts -= cut - before;
            top = hi;
            p.n_spec = hi;
            ++vba_n_[0];
            vba_n_[1] += cut - before;
            if (lo != hi) ++vba_n_[2];
            if (vba_n_[0] % 4096 == 1)
                RAD_INFO("fn4 draft_vba %d (IDEAS lever VBA): %lld steps allocated, %lld drafts cut, %lld steps at two depths "
                         "or more; draft_vconf %d (lever VCF): %lld decode entries valued by the drafter's scores, %lld by the "
                         "half-life", vba, (long long)vba_n_[0], (long long)vba_n_[1], (long long)vba_n_[2], fn4::draft_vconf(),
                         (long long)vba_n_[3], (long long)vba_n_[4]);
        }
    }
    if (seqs > 1 && top > 0 && (fn4::draft_dmask() != 0 || fn4::draft_uni() != 0) && !draft_.adaptive() && vba <= 0) {
        int32_t lo = top;
        for (const StepEntry& e : p.e)
            if (!e.is_prefill) lo = std::min(lo, e.n_spec);
        if (lo < top) {
            const int64_t before = cut;
            for (StepEntry& e : p.e)
                if (!e.is_prefill && e.n_spec > lo) trim(e, lo);
            p.n_tok -= cut - before;
            rows -= cut - before;
            drafts -= cut - before;
            top = lo;
            p.n_spec = lo;
            ++dlm_uni_[0];
            dlm_uni_[1] += cut - before;
            if (!dlm_uni_noted_) {
                dlm_uni_noted_ = true;
                RAD_INFO("%s: step %d planned its %lld decode sequences at two draft depths (the shallowest %d): every "
                         "one cut to %d (one depth a step); every later such step is cut the same (RADIANCE_LOG_STEPS "
                         "shows one q a step), this note is once",
                         fn4::draft_dmask() != 0 ? "lever DLM" : "draft_uni (Q33)", step_, (long long)seqs, lo, lo);
            }
        }
    }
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
            /* fewer than the entries deeper than L, as kept(L + 1) > room; none under the uniform form (one depth a step) */
            int64_t left = cap_uniform_ ? 0 : room - kept(L);
            const int64_t before = cut;
            for (StepEntry& e : p.e) {
                if (e.is_prefill) continue;
                int32_t k = std::min(e.n_spec, L);
                if (e.n_spec > L && left > 0) { ++k; --left; }
                if (k == e.n_spec) continue;
                trim(e, k);
            }
            p.n_tok -= cut - before;
            rows -= cut - before;
            p.n_spec = 0;
            for (const StepEntry& e : p.e)
                if (!e.is_prefill) p.n_spec = std::max(p.n_spec, e.n_spec);
            ++cap_n_[0];
            cap_n_[1] += cut - before;
            if (ahead) ++cap_n_[2];
        }
    }
    if (rows > kCapBand) ++cap_n_[4];
    if (rows > cap_n_[5]) cap_n_[5] = rows;
    return cut;
}

/* fn4 resume_cold (15.11.2026, the Qwen line, qwen/EXACT-PRESSURE.md; hero2/QWEN-LP-IDENTITY.md condition 1): the positions
 * where this prompt's idle cold prefill starts a chunk -- the pieces bi_chunk_plan gives it alone (plan_chunk from 0 at
 * --max-num-batched-tokens with the alone span, no Request::checkpoint_at). A hit that resumes at one of them computes the
 * rest in the cold run's own pieces (plan_chunk depends on the position and the target only), so it answers as the cold
 * run; one that resumes anywhere else (another prompt's tail, a shared head's cut) runs every later piece off the cold
 * grid -- a 896-row piece and 8192-row spans from 16384 instead of from 10240 -- and the rows take other arithmetic. */
void Scheduler::cold_starts(const Request& r, int64_t target, std::vector<int64_t>* out) {
    out->clear();
    out->push_back(0);
    if (!geo_.checkpoints() || target <= 0) return;
    const bool keep = span_now_;
    span_now_ = bi_chunk_ != 2 && cfg_.prefill_span > 1 &&
                (span_min_ == 0 || std::max<int64_t>((int64_t)r.prompt.size(), target) >= span_min_);
    const int64_t end = chunk_end(r, target);
    int64_t n = 0;
    for (int guard = 0; n < end && guard < 1 << 20; ++guard) {
        int64_t ck = -1;
        const int64_t w = plan_chunk(n, end, cfg_.max_tok, &ck, 0, &r);
        if (w <= 0) break;
        /* qfn-on-ds lever TIP (Qwen loop round 21): lever TI's snapshot inside the chunk (taken there, not cut) at the start
         * of one of the chunk's pieces -- a resume there computes the rest in the cold run's own pieces, as at a chunk start
         * (a piece computes the bytes its own chunk would: step_pipelined); an inside snapshot off the piece grid is not */
        /* resume_cold 2 (lever TIP's second half): every piece start inside a spanned chunk too -- a later, longer prompt
         * whose last span chunk crossed into a new one resumes at the earlier prompt's last piece start (its TIP snapshot), and
         * runs to that cold piece's end (plan_chunk's off-grid rule) as its own cold run cuts it */
        const int64_t I = geo_.checkpoint_interval;
        /* (only a chunk's LAST piece start: a hit there runs one piece alone, the form tip0 / tip5 read exact; a resume with two
         * or more of the cold chunk's pieces after it ran them in a narrower pipelined step and differed: tip5's siblings) */
        const int64_t lastp = I > 0 && w > I ? n + (w - 1) / I * I : -1;
        /* resume_cold 3 (Qwen loop round 22, with lever GPF = sp_route bit 4096 on the plugin): every piece start of a spanned
         * chunk again (R48c's form) and an inside snapshot at any piece start -- a hit then runs two or more of the cold chunk's
         * pieces in a narrower step, which GPF makes take the cold step's arithmetic for a <= 64-row last piece */
        const bool every = fn4::resume_cold() >= 3;
        if (every && I > 0 && w > I) {
            for (int64_t p = n + I; p < n + w; p += I) out->push_back(p);
        } else if (lastp > n && fn4::resume_cold() >= 2) {
            /* lever LGF (kLgfBit): a last piece's start that leaves the prompt no more than tail_min_of rows is no resume
             * point (admit_one's F71 rule would drop such a hit to no snapshot); the chunk's own start serves it */
            if ((r.tail_grid & kLgfBit) && n + w >= end && end - lastp < tail_min_of(r.tail_grid)) ++tfl_n_[3];
            else out->push_back(lastp);
        } else if (ck > n && ck < n + w && I > 0 && (ck - n) % I == 0 && (every || n + w - ck <= I)) {
            out->push_back(ck);
        }
        /* lever TIF (Request::tail_grid & kTifBit; with lever HCP): every fine-grid row inside a spanned chunk's LAST piece
         * that leaves >= kTailMinPiece rows to the chunk's end -- a hit there runs [row, chunk end) as one lone step inside
         * that one cold piece (plan_chunk's off-grid rule: to the span's end or the prompt's), each row read at a full
         * piece's K split as the cold read it: the prompt's own TIF tail (taken inside), another prompt's TIF tail on a
         * sibling's or a longer turn's last piece (warm turn 2 at its predecessor's tail), a crossing turn's earlier span */
        if ((r.tail_grid & kTifBit) && I > 0 && w > I && lastp > n) {
            const int64_t F = tail_grid_f(r.tail_grid);
            const int64_t tm = tail_min_of(r.tail_grid);   /* F71: + 1 under sched_tail_inner 4 */
            if (F > 0)
                for (int64_t p = (lastp / F + 1) * F; p + tm <= n + w; p += F) out->push_back(p);
        }
        /* lever UPS (kUpsBit, qamd L1): every fine-grid row of a spanned chunk's FIRST piece leaving that piece more than tm rows,
         * where the resumed plan from it has no piece of tm rows or fewer (ups_listable) -- a hit there runs today's off-grid step
         * [row, span end) across the cold piece boundary (the straddle form) */
        if ((r.tail_grid & kUpsBit) && (r.tail_grid & kTifBit) && I > 0 && w > I && lastp > n) {
            const int64_t F = tail_grid_f(r.tail_grid);
            const int64_t tm = tail_min_of(r.tail_grid);
            if (F > 0)
                for (int64_t p = (n / F + 1) * F; p + tm <= lastp; p += F) {
                    if (ups_listable(r, p, end)) out->push_back(p);
                    else ++tfl_n_[6];
                }
        }
        /* lever TIF-lone (kLoneBit, qamd L1): every fine-grid row of the prompt's one-interval last chunk [g, end) that leaves
         * more than tm rows -- a hit there runs [row, end) as one lone step inside the cold run's own one-pass step (plan_chunk:
         * an off-grid start runs to the cold piece's end, here the prompt's), the prompt's own TIF-lone tail inside it */
        if ((r.tail_grid & kLoneBit) && (r.tail_grid & kTifBit) && I > 0 && w <= I && n > 0 && n + w == end &&
            geo_.on_grid(n) && geo_.grid_floor(end - 1) == n) {
            const int64_t F = tail_grid_f(r.tail_grid);
            const int64_t tm = tail_min_of(r.tail_grid);
            if (F > 0)
                for (int64_t p = (n / F + 1) * F; p + tm <= end; p += F) out->push_back(p);
        }
        n += w;
        if (n < end) out->push_back(n);
    }
    span_now_ = keep;
}
/* A prefill chunk splits at the linear-state checkpoint interval so a checkpoint is always
 * written (spec §7.3; see scheduler.h).
 *
 * The checkpoint clamp comes before the quantum clamp. The interval is a multiple of the quantum,
 * so a chunk clamped to it is already aligned; in the other order a chunk past the checkpoint
 * would be rounded down and miss the boundary. */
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
            /* qamd lever L84: the lone prompt's span from a grid point (its chunk ends on the grid: S a multiple of the span) */
            far = n_computed + (span_lone_ > 0 && geo_.on_grid(n_computed) ? span_lone_ : geo_.span) * I;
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
                        (span_now_ || geo_.shared_tok <= 0 || n_target - n_computed <= geo_.shared_tok) &&
                        /* lever TIP: only at the start of the chunk's LAST piece, where the plugin stages its rows -- a hit there
                         * runs that one piece alone (test tip5: a tail one piece earlier, the last piece under kTailMinPiece rows, gave
                         * sibling hits running two pieces that differ from their cold, 3 / 4); elsewhere cut as lever G cuts */
                        (!tail_inner_pieces_ ||
                         (I > 0 && (tail - n_computed) % I == 0 && (n_target - tail <= I || tail_inner_sw_ >= 2)) ||
                         /* lever TIF (sched_tail_inner 3, latched in the request: kTifBit): any row of the fine grid inside the
                          * chunk's LAST piece of a pipelined chunk (the plugin stages there: TIP's split launches at a 64-aligned
                          * row; lever HCP keeps a row's bytes off its piece shape) */
                         ((fine & kTifBit) != 0 && I > 0 && n_target - n_computed > I &&
                          tail >= n_computed + (n_target - n_computed - 1) / I * I) ||
                         /* lever TMG (sched_tail_inner 5; qwen-port/prefill-1130 qnewc): a follow-up resumed inside its cold
                          * run's last chunk's LAST piece [g + I, n_target) -- at the previous turn's TIP / TIF snapshot -- runs
                          * the rest of that piece as ONE lone step (no more than I rows: one pass) with its own TIF tail inside,
                          * staged at the 64-aligned row (the plugin's one-pass TIP), instead of cut there into a lone piece and a
                          * rider: the rows of the cold run's own last piece, as resume_cold 2 / TIF read a hit there exact. BI
                          * chunking 5's lone step only (its admission and running-prompt steps; a decode turn never takes it). */
                         tmg_inside(n_computed, n_target, tail, fine) ||
                         /* lever TIF-lone (sched_tail_inner 7, qamd L1): the fine tail inside a one-interval last chunk's lone
                          * step, staged by the plugin's one-pass TIP (lone_inside; the TLR ride drops it where the piece rides) */
                         lone_inside(n_computed, n_target, tail, fine) ||
                         /* lever UPS (sched_tail_inner 8, qamd L1): a one-pass resumed step from a first-piece row across the
                          * cold piece boundary, its tail at a 64-aligned row (one-pass TIP; ups_inside) */
                         ups_inside(n_computed, n_target, tail, fine));
        /* (sched_tail_inner 2, Qwen loop round 22: any piece start again, R48e's rule -- for lever GPF's read: a tail one piece
         * before a last piece under kTailMinPiece rows is taken inside, and its hit runs two pieces) */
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
            far = n_computed + (span_lone_ > 0 ? span_lone_ : geo_.span) * I;   /* qamd lever L84 */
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

/* lever TMG (fn4 sched_tail_inner 5): plan_chunk's one-pass inside tail (see there) */
bool Scheduler::tmg_inside(int64_t n_computed, int64_t n_target, int64_t tail, int64_t fine) const {
    const int64_t I = geo_.checkpoint_interval;
    if (tail_inner_sw_ < 5 || (fine & kTifBit) == 0 || bi_chunk_ != 5 || lanes_ || bypass_now_ > 0 || I <= 0 || !geo_.exact)
        return false;
    if (n_target - n_computed > I || tail <= n_computed || tail >= n_target || (tail - n_computed) % 64 != 0) return false;
    const int64_t g = geo_.grid_floor(n_target - 1);
    return g > 0 && n_target - g > I && n_computed >= g + I && !geo_.on_grid(n_computed);
}

/* lever TIF-lone (fn4 sched_tail_inner 7, latched kLoneBit; qamd L1 lane 02.12.): plan_chunk's inside tail of a one-interval
 * last chunk [g, n_target) -- the cold run's lone step from g, or the rest of that chunk resumed at one of its fine rows --
 * one pass (no more than I rows) under BI chunking 5's lone steps, the row on the 64 grid of the step (the plugin's one-pass
 * TIP stages there, tip_one_pass_row). The step's rows are the cold run's own one-pass step's (a resume inside runs the
 * rest of that same step: TIF's and TMG's premise), the snapshot the state as that step leaves its row. */
bool Scheduler::lone_inside(int64_t n_computed, int64_t n_target, int64_t tail, int64_t fine) const {
    const int64_t I = geo_.checkpoint_interval;
    if (tail_inner_sw_ < 7 || (fine & kLoneBit) == 0 || (fine & kTifBit) == 0 || bi_chunk_ != 5 || lanes_ ||
        bypass_now_ > 0 || I <= 0 || !geo_.exact)
        return false;
    if (n_target - n_computed > I || tail <= n_computed || tail >= n_target || (tail - n_computed) % 64 != 0) return false;
    const int64_t g = geo_.grid_floor(n_target - 1);
    return g > 0 && n_target - g <= I && n_computed >= g;
}

/* lever UPS (fn4 sched_tail_inner 8, latched kUpsBit; qamd L1 lane 02.12.): plan_chunk's inside tail of a ONE-PASS resumed step
 * from a row inside a spanned chunk's first piece [g, g + I) that reaches the prompt's end past g + I (the step crosses the cold
 * run's piece boundary: lever UPS's straddle form), at a 64-aligned row of the step (the plugin's one-pass TIP). A pipelined such
 * step takes its tail by lever TIF's clause (the step's own last piece) or TIP's (a piece start). */
bool Scheduler::ups_inside(int64_t n_computed, int64_t n_target, int64_t tail, int64_t fine) const {
    const int64_t I = geo_.checkpoint_interval;
    if (tail_inner_sw_ < 8 || (fine & kUpsBit) == 0 || (fine & kTifBit) == 0 || bi_chunk_ != 5 || lanes_ || bypass_now_ > 0 ||
        I <= 0 || !geo_.exact)
        return false;
    if (n_target - n_computed > I || tail <= n_computed || tail >= n_target || (tail - n_computed) % 64 != 0) return false;
    if (n_computed < I || geo_.on_grid(n_computed)) return false;
    const int64_t g = geo_.grid_floor(n_computed);
    return n_computed < g + I && n_target > g + I;
}

/* lever UPS: a first-piece row p of a spanned chunk is a resume point of `r` only where the plan from p to the span's end (or the
 * prompt's) has every step more than tail_min_of rows and, where a step is two pieces, a second piece of more than tail_min_of
 * rows: the Qwen line's BI-wide forms run to 128 rows (F71), which the cold run's full pieces never take */
bool Scheduler::ups_listable(const Request& r, int64_t p, int64_t end) const {
    const int64_t I = geo_.checkpoint_interval, tm = tail_min_of(r.tail_grid);
    const int64_t stop = std::min<int64_t>(end, geo_.grid_floor(p) + geo_.grid);
    int64_t n = p;
    for (int guard = 0; n < stop && guard < 16; ++guard) {
        int64_t ck = -1;
        const int64_t w = plan_chunk(n, end, cfg_.max_tok, &ck, 0, &r);
        if (w < tm || (w > I && w - I < tm)) return false;
        n += w;
    }
    return n >= stop;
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
        /* lever TIF (Request::tail_grid & kTifBit): F is the grid without the bit */
        const bool tif = (fine & kTifBit) != 0;
        const int64_t F = tail_grid_f(fine);
        const int64_t tm = tail_min_of(fine);   /* F71: + 1 under sched_tail_inner 4 */
        const int64_t f = target > tm && F > 0 ? (target - tm) / F * F : 0;
        /* Lever TIF (qfn-on-ds, Qwen loop round 23; QUEUE Q44): the fine tail where the prompt's last chunk [g, target) is
         * pipelined (more than one interval: lever TIP stages a row inside it) -- inside its last piece when it lies there
         * (plan_chunk takes it inside, no cut), else (a last piece under kTailMinPiece rows) lever G's cut; a last chunk
         * of one interval is a lone step TIP cannot stage in, so it keeps the resume grid's own tail (its start: no cut,
         * as lever TIP at grid I has it). Exact with lever HCP (sp_route bit 8192): a row's piece shape no longer moves it. */
        if (tif && g > 0 && I > 0 && target - g <= I) {
            /* the exact rule below -- but lever TIF-lone (sched_tail_inner 7, latched kLoneBit; qamd L1): the fine tail inside
             * the one-interval last chunk, taken inside its lone step (plan_chunk's lone_inside; the plugin's one-pass TIP) */
            if ((fine & kLoneBit) && !geo_.window_ckpt && f > g && f > I) return f;
        } else if (f > std::max<int64_t>(g, 0) && (geo_.window_ckpt ? f >= I : f > I)) {
            /* lever LGF (sched_tail_inner 6, latched kLgfBit; qamd L1): a fine tail in the FIRST piece of a pipelined last
             * chunk (its last piece under tm rows) is the last piece's start instead -- lever TIP's snapshot inside the chunk
             * at a piece start (no cut), a resume point of every longer prompt (resume_cold 2's last-piece start) */
            if ((fine & kLgfBit) && tif && !geo_.window_ckpt && g > 0 && I > 0 && target - g > I && f < g + I &&
                (g + I) % F == 0)
                return g + I;
            return f;
        }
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
    /* tp8 loop P7 (RADIANCE_PP_SPAN_SHORT=N): every piece of a prompt of at most N rows */
    if (const int64_t sh = lanes_->span_short(); sh > 0 && n_target <= sh) return true;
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

/* qamd lever RWC (fn4 sched_bi_rwc): the run's own ride model. L(rows): an exponentially weighted least-squares line over
 * the BI5 lone steps of a last piece (their wall times; the slope kept >= 0, and a level only while the rows spread less than
 * 64); x / d: by the turn's decoders in buckets of 8, the EMAs of a ride step's wall time less L(its rider's rows) and of a
 * decode-only step's. The margin: the first decode step after a BI5 lone step costs ~3.3 ms over the others (GO-BISC dA1
 * 48.53 vs 45.18 ms), the turn a ride saves pays it; RADIANCE_SCHED_RWC_MARGIN_US at start (default 3300). */
static constexpr double kRwcDecay = 0.97, kRwcEma = 0.2;
static constexpr int64_t kRwcProbe = 16;

static double rwc_margin_ms() {
    static const double m = [] {
        const char* v = std::getenv("RADIANCE_SCHED_RWC_MARGIN_US");
        const long u = v && *v ? std::strtol(v, nullptr, 10) : 3300;
        return (u >= 0 && u <= 1000000 ? (double)u : 3300.0) / 1000.0;
    }();
    return m;
}

double Scheduler::rwc_lone(double rows) const {
    const RwcModel& m = rwc_;
    if (m.nl < 2 || m.w <= 0) return -1.0;
    const double mx = m.sx / m.w, my = m.sy / m.w;
    const double var = m.sxx / m.w - mx * mx;
    double b = var > 64.0 * 64.0 ? (m.sxy / m.w - mx * my) / var : 0.0;
    if (b < 0) b = 0;
    return my + b * (rows - mx);
}

void Scheduler::rwc_note_locked(int kind, int64_t rows, int64_t n_dec, double ms) {
    RwcModel& m = rwc_;
    if (!(ms > 0)) return;
    if (kind == 0) {
        const double r = (double)rows;
        m.w = m.w * kRwcDecay + 1.0;
        m.sx = m.sx * kRwcDecay + r;
        m.sy = m.sy * kRwcDecay + ms;
        m.sxx = m.sxx * kRwcDecay + r * r;
        m.sxy = m.sxy * kRwcDecay + r * ms;
        ++m.nl;
        ++rwc_n_[6];
        return;
    }
    if (n_dec <= 0) return;
    const int b = rwc_bucket(n_dec);
    if (kind == 1) {
        const double L = rwc_lone((double)rows);
        if (L < 0) return;
        const double x = ms - L;
        m.x[b] = m.nx[b] > 0 ? m.x[b] + kRwcEma * (x - m.x[b]) : x;
        ++m.nx[b];
        ++rwc_n_[7];
    } else if (kind == 2) {
        m.d[b] = m.nd[b] > 0 ? m.d[b] + kRwcEma * (ms - m.d[b]) : ms;
        ++m.nd[b];
        ++rwc_n_[8];
    }
}

void Scheduler::rwc_note(int kind, int64_t rows, int64_t n_dec, double ms) {
    std::lock_guard<std::mutex> lk(mu_);
    rwc_note_locked(kind, rows, n_dec, ms);
}

/* The step plan_ holds, classified: one prefill entry of a last piece alone (a lone step), the same beside decode rows (a ride
 * step: under BI chunking 5 only TLR / RWC put a prefill beside decode rows), decode rows only. */
void Scheduler::rwc_sample_locked(double ms) {
    int64_t n_pf = 0, n_dec = 0, rows = 0;
    bool last = false;
    for (const StepEntry& e : plan_.e) {
        if (e.is_prefill) { ++n_pf; rows += e.n_tokens; last = e.produces_token; }
        else ++n_dec;
    }
    if (n_pf == 1 && n_dec == 0 && last) rwc_note_locked(0, rows, 0, ms);
    else if (n_pf == 1 && n_dec > 0 && last) rwc_note_locked(1, rows, n_dec, ms);
    else if (n_pf == 0 && n_dec > 0) rwc_note_locked(2, 0, n_dec, ms);
}

void Scheduler::rwc_sample_now(double ms) {
    std::lock_guard<std::mutex> lk(mu_);
    rwc_sample_locked(ms);
}

/* qamd lever RWC: the queue's first request may ride a turn of n_dec decoders -- fresh (no output, not preempted / kept, no
 * media / embed), its whole prompt at most N rows, within the shared budget beside the decoders' rows (1 + the deepest window
 * each, the depth the step will take bounded by --num-speculative-tokens), and under lever CST the turn's MTP history pass able
 * to stage every running decoder with it (TLR's test). Its own history (a prefix hit) is known only at the admission. */
bool Scheduler::rwc_head_ok(int64_t n, int64_t n_dec) {
    return ride_fits(*reqs_[(size_t)waiting_[0]], n, n_dec);
}

/* rwc_head_ok's test for one waiting request (qamd lever RWF asks it for SRB's pick too) */
bool Scheduler::ride_fits(const SchedReq& w, int64_t n, int64_t n_dec) {
    const Request* wr = w.req.get();
    if (!wr) return false;
    const int64_t rows = (int64_t)wr->prompt.size();
    const int64_t dec_tok = 1 + std::max<int64_t>((int64_t)std::max(cfg_.n_spec, 0), (int64_t)draft_.step_window());
    if (w.rwc_no || wr->embed || wr->media || wr->state == ReqState::Preempted || w.keep_whole >= 0 || !wr->output.empty() ||
        wr->n_computed != 0 || w.seq_len() != rows || rows <= 0 || rows > n || rows + n_dec * dec_tok > mixed_now_)
        return false;
    if (!kvcst_on()) return true;
    const int32_t cg = kvcst().group;
    const int64_t cbs = kvcst().bs > 0 ? kvcst().bs : 1;
    const int64_t cslack = (2 * (1 + (int64_t)std::max(cfg_.n_spec, 0)) + 2 + cbs - 1) / cbs + 1;
    int64_t cst_blocks = (rows + cbs - 1) / cbs + cslack;
    for (int32_t sl : running_) {
        const SchedReq& q = *reqs_[(size_t)sl];
        if (!q.req || !q.running) continue;
        cst_blocks += (int64_t)kv_->block_table(q.req->id, cg).size() + cslack;
    }
    return kvcst_fits(cst_blocks);
}

/* 1 ride (the model: x < d + margin), 2 a ride while the bucket's x is unknown (fewer than 2 rides measured), 3 a probe ride
 * (every kRwcProbe-th eligible turn takes the branch the model did not); 0 declined, 4 a lone step while L (4 lone steps) or the
 * bucket's d (2) is unknown, 5 a probe lone step. */
int Scheduler::rwc_decide(int64_t n_dec) {
    const int b = rwc_bucket(n_dec);
    const int64_t e = ++rwc_.elig[b];
    if (rwc_.nx[b] < 2) return 2;
    if (rwc_.nl < 4 || rwc_.nd[b] < 2) return 4;
    const bool cheap = rwc_.x[b] < rwc_.d[b] + rwc_margin_ms();
    if (e % kRwcProbe == 0) return cheap ? 5 : 3;
    return cheap ? 1 : 0;
}

/* n < 0: the first ride; else every 2,000 eligible turns */
void Scheduler::rwc_log(int64_t n) {
    if (n >= 0 && n - rwc_logged_ < 2000) return;
    if (n >= 0) rwc_logged_ = n;
    const RwcModel& m = rwc_;
    char xd[256];
    int k = 0;
    for (int b = 0; b < 4 && k < (int)sizeof(xd); ++b)
        k += std::snprintf(xd + k, sizeof(xd) - (size_t)k, "%s%d-%d %.1f / %.1f (%lld / %lld)", b ? ", " : "", 8 * b + 1, 8 * b + 8,
                           m.nx[b] ? m.x[b] : -1.0, m.nd[b] ? m.d[b] : -1.0, (long long)m.nx[b], (long long)m.nd[b]);
    const double l1 = rwc_lone(1024.0), l2 = rwc_lone(2048.0);
    RAD_INFO("fn4 sched_bi_rwc %d (qamd lever RWC): %lld fresh prompts rode BI5's decode turn (%lld exploring, %lld probes either way), "
             "%lld turns the model declined, %lld exploring lone steps, %lld turns whose first waiting request was not eligible or not admitted; "
             "model: L(1024) %.1f ms, L(2048) %.1f ms (%lld lone steps), X / D ms by the turn's decoders %s, margin %.1f ms",
             fn4::sched_bi_rwc(), (long long)rwc_n_[0], (long long)rwc_n_[3], (long long)rwc_n_[2], (long long)rwc_n_[1],
             (long long)rwc_n_[4], (long long)rwc_n_[5], l1, l2, (long long)m.nl, xd, rwc_margin_ms());
}

/* qamd lever RWF (fn4 sched_bi_rwf = M, 04.12.2026). WHY (RWC2-g2, gpu02, mb c32, the step log): RWC rode 23 of 127 newcomers
 * in its two B blocks, every ride on BI5's decode turn right after another newcomer's lone step; 98 of the 104 lone steps came
 * on a step that was NOT a turn, where lever SRB (sched_bi_srpt 20000 in the served form) had already picked the waiting
 * newcomer (srb_wslot_) and RWC's gate term 'srb_wslot_ < 0' skipped the gate -- no counter, no log line. RWF rides that
 * request instead: on the step that would run a waiting request's lone step (SRB's pick, else the queue's head) and on BI5's
 * decode turn, with no running prompt holding a piece (before SRB's choice) and at least M decoders, it rides the decode rows'
 * step when ride_fits (RWC's head test: fresh, never refused a ride, whole prompt <= the rows cap, budget beside the decoders,
 * CST) and the prefix cache's probe finds no cached rows (own history 0 known BEFORE the step is chosen, so a follow-up turn
 * keeps its lone step in place; the admission checks it again). No model: the mb step logs price a ride below the decode step
 * it saves at every load (ride - lone fit vs a decode step: -5.8 / -6.0 / -11.1 / -13.7 ms at 1-8 / 9-16 / 17-24 / 25-32
 * decoders in GO-BISC, -3.8 / -7.3 / -10.5 / -11.8 in RWC2-g2); M is the switch. */
static int64_t rwf_rows_env() {
    static const int64_t r = [] {
        const char* v = std::getenv("RADIANCE_SCHED_RWF_ROWS");
        const long n = v && *v ? std::strtol(v, nullptr, 10) : 2048;
        return (int64_t)(n >= 1 && n <= 65536 ? n : 2048);
    }();
    return r;
}

int64_t Scheduler::rwf_rows() const { return rwf_rows_ > 0 ? rwf_rows_ : rwf_rows_env(); }

/* 0 = slot's request may ride a step of n_dec decoders; 1 not eligible (ride_fits); 2 the probe finds cached rows */
int Scheduler::rwf_check(int32_t slot, int64_t n_dec) {
    SchedReq& w = *reqs_[(size_t)slot];
    if (!w.req || !ride_fits(w, rwf_rows(), n_dec)) return 1;
    if (pc_) {
        if (w.srb_est < 0) {   /* SRB's estimate (rows past the cache's hit), once a request: SRB reads the same */
            const int64_t hit = pc_->probe(*w.req);
            w.srb_est = hit >= 0 ? std::max<int64_t>(1, w.seq_len() - hit) : w.seq_len();
        }
        if (w.srb_est < w.seq_len()) return 2;
    }
    return 0;
}

/* n < 0: the first ride; else every 64 decisions (a screen reads the causes block by block) */
void Scheduler::rwf_log(int64_t n) {
    if (n >= 0 && n - rwf_logged_ < 64) return;
    if (n >= 0) rwf_logged_ = n;
    RAD_INFO("fn4 sched_bi_rwf %d (qamd lever RWF): %lld fresh prompts rode the decode rows' step of %lld decisions; declined: "
             "%lld fewer decoders, %lld a cached prefix (probe), %lld not eligible; %lld decided but not asked, %lld refused at "
             "the admission; rows cap %lld",
             fn4::sched_bi_rwf(), (long long)rwf_n_[0], (long long)rwf_n_[4], (long long)rwf_n_[3], (long long)rwf_n_[2],
             (long long)rwf_n_[1], (long long)rwf_n_[5], (long long)rwf_n_[6], (long long)rwf_rows());
}

int64_t Scheduler::interleave_steps() const {
    if (il_now_ >= 0) return il_now_;   /* lever DST: sched_interleave once set, else the flag */
    if (ema_chunk_s_ <= 0.0 || ema_decode_s_ <= 0.0) return 1;
    const double n = cfg_.prefill_interleave_share * ema_chunk_s_ / ema_decode_s_;
    return n >= (double)kInterleaveAutoMax ? kInterleaveAutoMax : (int64_t)n;
}

/* ------------------------------------------------------------------ preemption */
bool Scheduler::preempt_back() {
    int32_t slot = running_.back();
    SchedReq& s = *reqs_[(size_t)slot];
    Request& r = *s.req;
    /* tp8 S5: a piece of its prompt runs in another lane's step: its blocks stay (the callers then
     * wait a step); never on one lane */
    if (s.lent > 0) { lane_preempt_refused_ = true; return false; }

    /* Preemption by recompute: the blocks go back and the request restarts from zero. Its output
     * is the tail of its token sequence, so it simply re-prefills prompt ++ output. What it computed
     * is published first: the recompute adopts it from the cache, and under pressure the cache gives
     * the blocks back (the newest entries last). */
    const bool published = publish_prefix(s);
    /* fn4 preempt_keep (15.11.2026, qwen/EXACT-PRESSURE.md; condition 2 of hero2/QWEN-LP-IDENTITY.md): a recompute replays
     * the generated tokens as prefill rows -- other arithmetic than the verify steps that computed them (D2: u10
     * preempted after 581 tokens, 576 + 14 rows replayed, the answer differs from char 11,421). A decoding request
     * instead gives up its whole blocks (the cache holds them: published above) and keeps its state slots, partial
     * blocks, card and drafter state; it rejoins at this position (rejoin_kept) with nothing replayed. */
    if (fn4::preempt_keep() > 0) {
        const char* no = !published ? "its prefix was not published"
                       : r.embed ? "an embedding input"
                       : r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < s.seq_len() ? "it is prefilling"
                       : kv_->has_runtime_window(r.id) ? "a runtime window"
                       : !keep_possible() ? "inert here" : nullptr;
        if (no && pk_n_[2] < 1000) {
            ++pk_n_[2];
            RAD_INFO("fn4 preempt_keep: request %llu preempted by recompute (%s; %lld of %lld tokens computed)",
                     (unsigned long long)r.id, no, (long long)r.n_computed, (long long)s.seq_len());
        }
    }
    /* round 56 KOW (RADIANCE_PREFIX_EXACT bit 2): the request keeps its own blocks of every entry the cache keeps another
     * publisher's copy of (pub_blocks_ = its tables, as publish_prefix gave them), so its rejoin attends what its states
     * were computed over; refused -> recomputed */
    const bool kow = fn4::preempt_keep() > 0 && published && pc_ && (pc_->exact() & 2) != 0;
    if (fn4::preempt_keep() > 0 && published && !r.embed && r.n_computed >= (int64_t)r.prompt.size() &&
        r.n_computed + 1 >= s.seq_len() && !kv_->has_runtime_window(r.id) && keep_possible() &&
        (!kow || pc_->keep_own(r, pub_blocks_, r.n_computed) >= 0)) {
        const int64_t whole = kv_->preempt_keep(r.id, r.n_computed);
        if (whole < 0 && kow) pc_->drop_kept(r);
        if (whole >= 0) {
            s.keep_whole = whole;
            r.state = ReqState::Preempted;
            s.preempted_us = mono_us();
            /* the step's window only (Sampler::build_step); the proposal in s.draft is the next verify's */
            r.n_draft = 0;
            r.draft = nullptr;
            r.draft_parent = nullptr;
            s.running = false;
            running_.pop_back();
            queue_insert(waiting_, slot);
            ++m_.preemptions;
            ++pk_n_[0];
            RAD_INFO("fn4 preempt_keep: request %llu kept at %lld tokens (%lld in whole blocks to the cache, the rest "
                     "and its states kept; card %d)", (unsigned long long)r.id, (long long)r.n_computed,
                     (long long)whole, (int)s.card);
            return published;
        }
    }
    kv_->preempt(r.id);
    drop_card(s);
    r.n_computed = 0;
    r.n_cached = 0;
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
    return published;
}

/* fn4 preempt_keep: a rejoin puts every paged group back from the cache, so every paged group must be one the cache
 * indexes (a drafter's own uncached group would come back empty). */
bool Scheduler::keep_possible() {
    if (pk_ok_ < 0) {
        pk_ok_ = cfg_.prefix_cache && pc_ ? 1 : 0;
        if (pk_ok_) {
            const std::vector<int32_t>& cg = pc_->cached_groups();
            for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
                if (!kvgeom_.g[g].paged || kv_->total_blocks((int32_t)g) <= 0) continue;
                if (std::find(cg.begin(), cg.end(), (int32_t)g) == cg.end()) pk_ok_ = 0;
            }
        }
        if (!pk_ok_) RAD_WARN("fn4 preempt_keep: inert here (no prefix cache, or a paged group it does not index)");
    }
    return pk_ok_ > 0;
}

/* fn4 preempt_keep: a kept request back into the running set at its own position. 1 rejoined (it decodes from the next
 * step), -1 the cache no longer holds its whole blocks (it is now an ordinary preempted request at zero: recomputed). */
int Scheduler::rejoin_kept(SchedReq& s) {
    Request& r = *s.req;
    /* the publish indexed prompt ++ output: the rejoin restores and looks that up (the prompt alone would stop at the
     * first generated token) */
    std::vector<int32_t> toks;
    toks.reserve(r.prompt.size() + r.output.size());
    toks.insert(toks.end(), r.prompt.begin(), r.prompt.end());
    toks.insert(toks.end(), r.output.begin(), r.output.end());
    pc_->whole_sequence(&toks);
    const RestoreResult rr = pc_->restore(r, /*whole_only=*/true);
    /* no snapshot: the sequence's own states are its position */
    static const std::vector<int64_t> kNoSnapshot;
    HitCap cap;
    cap.tokens = -1;
    cap.resume_at = &kNoSnapshot;
    const CacheHit h = pc_->lookup(r, &hit_blocks_, &cap);
    pc_->whole_sequence(nullptr);
    const std::vector<int32_t>& cg = pc_->cached_groups();
    /* A chain the pool cannot take back whole yet (Declined), or one whose host copies are still landing (Cut): wait,
     * as a preempted request waits for room -- up to kKeepTries attempts, then today's recompute. */
    if (h.n_attn_tokens < s.keep_whole && rr != RestoreResult::Whole && ++s.keep_tries < kKeepTries) {
        if (s.keep_tries == 1 || s.keep_tries % 16 == 0)
            RAD_INFO("fn4 preempt_keep: request %llu waits to rejoin (restore %s, %lld of %lld tokens in VRAM, try %d)",
                     (unsigned long long)r.id, rr == RestoreResult::Cut ? "cut" : "declined",
                     (long long)h.n_attn_tokens, (long long)s.keep_whole, s.keep_tries);
        return 0;
    }
    bool ok = h.n_attn_tokens >= s.keep_whole && hit_blocks_.size() >= cg.size();
    for (size_t i = 0; ok && i < cg.size(); ++i) {
        std::vector<int32_t> w = hit_blocks_[i];
        const int64_t nb = s.keep_whole / kvgeom_.g[(size_t)cg[i]].block_size;
        if ((int64_t)w.size() < nb) { ok = false; break; }
        w.resize((size_t)nb);
        if (kv_->rejoin(r.id, cg[i], w) < 0) ok = false;
    }
    if (!ok) {
        RAD_WARN("fn4 preempt_keep: request %llu cannot rejoin (the cache gives back %lld of %lld tokens, restore %s, "
                 "try %d): recomputed", (unsigned long long)r.id, (long long)h.n_attn_tokens, (long long)s.keep_whole,
                 rr == RestoreResult::Whole ? "whole" : rr == RestoreResult::Cut ? "cut" : "declined", s.keep_tries);
        ++pk_n_[2];
        unkeep(s);
        return -1;
    }
    s.keep_whole = -1;
    s.keep_tries = 0;
    pc_->drop_kept(r);   /* round 56 KOW: the rejoin holds its own references now */
    r.state = ReqState::Running;
    s.preempted_us = 0;
    s.running = true;
    ++pk_n_[1];
    RAD_INFO("fn4 preempt_keep: request %llu rejoined at %lld tokens (card %d), nothing replayed",
             (unsigned long long)r.id, (long long)r.n_computed, (int)s.card);
    return 1;
}

void Scheduler::unkeep(SchedReq& s) {
    Request& r = *s.req;
    if (pc_) pc_->drop_kept(r);   /* round 56 KOW */
    if (kv_->has_sequence(r.id)) kv_->preempt(r.id);
    drop_card(s);
    r.n_computed = 0;
    r.n_cached = 0;
    r.n_accepted = 0;
    s.drafter_reset();
    r.n_draft = 0;
    r.draft = nullptr;
    r.draft_parent = nullptr;
    s.keep_whole = -1;
    s.keep_tries = 0;
}

/* ------------------------------------------------------------------ admission */
/* Admission checks the KV budget before a request enters running; a request admitted without the
 * blocks to run would be preempted on its first step, a full recompute for nothing. */
int Scheduler::admit_one(SchedReq& s, int64_t budget, int64_t reserve, int64_t whole_max) {
    Request& r = *s.req;

    /* A REQUEST THAT WAS PREEMPTED WAITS FOR ROOM FOR THE WHOLE RECOMPUTE, plus one block of
     * headroom for every sequence already running. Admitting it on a shortfall is what turns
     * preemption into a loop: it prefills a chunk, the pool refuses the next step, it is taken
     * back to zero, and the same chunk is attempted again. The predicate counts blocks the cache
     * can lend back, not cache-held entries, so an overdue request reclaims first; a fresh one
     * reclaims inside ensure() below. */
    if (r.state == ReqState::Preempted) {
        if (preempt_wait_overdue(s)) {
            int rounds = 0;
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
            if (!(pool_idle() && preempt_wait_overdue(s) && kv_->can_ever_fit(s.seq_len())))
                return kAdmitWait;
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
            /* lever TIF (sched_tail_inner 3 under lever TIP): latched with the grid (kTifBit), see tail_checkpoint */
            if (r.tail_grid > 0 && tail_inner_sw_ >= 3 && tail_inner_pieces_) r.tail_grid |= kTifBit;
            /* F71 (sched_tail_inner 4): TIF with every point leaving more than kTailMinPiece rows, latched alike */
            if ((r.tail_grid & kTifBit) && tail_inner_sw_ >= 4) r.tail_grid |= kTifStrictBit;
            /* qamd L1 levers LGF (sched_tail_inner 6) and TIF-lone (7): latched alike, so every chunk of the prompt plans
             * the same tail whatever the switch reads later (TIF-lone: BI chunking 5's lone steps, one machine) */
            if ((r.tail_grid & kTifBit) && tail_inner_sw_ >= 6) r.tail_grid |= kLgfBit;
            if ((r.tail_grid & kTifBit) && tail_inner_sw_ >= 7 && bi_chunk_ == 5 && !lanes_) r.tail_grid |= kLoneBit;
            if ((r.tail_grid & kTifBit) && tail_inner_sw_ >= 8 && bi_chunk_ == 5 && !lanes_) r.tail_grid |= kUpsBit;   /* lever UPS */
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
        /* lever PUBL (Qwen loop round 64): a running prompt's committed head this one shares goes into the cache first */
        if (publ_on()) pub_on_demand(s);
        const uint64_t hn_t0 = hn_on_ ? hn_ns() : 0;
        const RestoreResult rr = pc_->restore(r, whole_only);
        if (hn_on_) { ++hn_.restores; hn_.restore_ms += (double)(hn_ns() - hn_t0) / 1e6; }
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
            cap.max_give_back = df2_give_back(draft_refill_, cfg_.max_tok);   /* lever DF2: 2 x window + max_tok under the word */
        }
        /* fn4 resume_cold (the Qwen line): a snapshot only where this prompt's cold prefill starts a chunk (cold_starts) */
        const bool rcold = fn4::resume_cold() > 0 && geo_.checkpoints() && has_linear_state_;
        if (rcold) {
            cold_starts(r, s.seq_len(), &cold_starts_);
            cap.resume_at = &cold_starts_;
            if (draft_refill_ <= 0) cap.tokens = -1;   /* no token cap: the resume rule only */
        }
        CacheHit h = pc_->lookup(r, &hit_blocks_, draft_refill_ > 0 || rcold ? &cap : nullptr);
        /* lever DF2S: a hit resuming at a slot whose drafter window is not real (its saver's drafter cache had a hole under
         * it): draft refill for this hit -- the lookup again under lever DF2's cap (the window before the prompt's end, the
         * give-back 2 x window + max_tok) -- and the request's drafter cache floored at its resume point (draft_floor) */
        s.dwin_hole = false;
        if (df2s_window_ > 0 && h.checkpoint_slot >= 0 && h.n_linear_tokens > 0) {
            if (!kv_->ckpt_drafter_window(h.checkpoint_slot)) {
                HitCap c2 = cap;
                c2.tokens = std::max<int64_t>(0, (int64_t)r.prompt.size() - df2s_window_);
                c2.max_give_back = df2_give_back(df2s_window_, cfg_.max_tok);
                h = pc_->lookup(r, &hit_blocks_, &c2);
                s.dwin_hole = true;
                ++df2s_n_[0];
                RAD_DEBUG("admit %llu: lever DF2S: the hit's slot carries no real drafter window -- draft refill: resumes at "
                          "%lld (%lld given back)", (unsigned long long)r.id, (long long)h.n_linear_tokens,
                          (long long)h.given_back);
            } else {
                ++df2s_n_[1];
            }
        }
        if (rcold && h.n_attn_tokens > 0) {
            ++rc_n_[0];
            /* what the unfiltered rule would have resumed at is not known here; the rows between the hit and the
             * resume are what the rule costs (a hit at a grid point costs none) */
            const int64_t at = h.checkpoint_slot >= 0 ? h.n_linear_tokens : 0;
            if (at < h.n_attn_tokens) { ++rc_n_[1]; rc_n_[2] += h.n_attn_tokens - at; }
        }
        /* Lever G: a snapshot off the resume grid (another prompt's fine tail) is a resume point of THIS prompt only
         * where it leaves the prompt's last piece at least kTailMinPiece rows -- a cut option D could make in this
         * prompt's cold plan. Nearer its end the rows behind it would run in a piece of another form band than the
         * cold run's, so the snapshot is not taken: the hit goes on as one with no snapshot (the grid point under it
         * by a cone replay where lever PSK-CR serves it, else from its start). A conversation's own next turn never
         * comes here (its tail lies at least kTailMinPiece below the prompt it extends); a prompt cut short of a
         * cached one can. Only once the lever has latched in this process. */
        if (tg_seen_ && geo_.exact && h.checkpoint_slot >= 0 && h.n_linear_tokens > 0 &&
            !geo_.on_grid(h.n_linear_tokens) &&
            (int64_t)r.prompt.size() - h.n_linear_tokens <
                ((r.tail_grid & kTifStrictBit) || tail_inner_sw_ >= 4 ? kTailMinPiece + 1 : kTailMinPiece)) {   /* F71 */
            h.n_linear_tokens = 0;
            h.checkpoint_slot = -1;
            ++tg_n_[7];
        }
        if (h.given_back > 0) {
            m_.draft_refill_tokens += h.given_back;
            ++m_.draft_refills;
        }
        /* S4-PFX (14.12.2026): THE STORE-BACKED PREFIX TIER. Under NOMIRROR an adopted block is
         * readable only while the store holds its extent for the id's current incarnation (the
         * tier's prefix_backed_run: every rank's own store). PREFIX-NM refused every hit here --
         * the 14.12. cell's cache read 0 %, its 1M re-prefills and 28 requests. Now the hit is taken
         * up to the first block the store does not back and the rest of its tokens are recomputed:
         * the same bytes rule A demands (a cut recompute is the cold prefill's own chunk path), the
         * same blocks the resolve would have read (the store's, CRC- and incarnation-checked), and
         * never a block the strict resolve would have to refuse. The cut is made by the lookup
         * itself under a token cap (lever DF2S's pattern), so the checkpoint / recurrent-state
         * alignment a resume needs is the cache's answer, not a hand-cut position. RADIANCE_KV_NVME_
         * PREFIX_TIER=0 restores PREFIX-NM byte for byte. */
        if (h.n_attn_tokens > 0 && nvmetier_nomirror()) {
            if (!nvmetier_prefix_tier()) {
                ++m_.hit_cut_nomirror;
                static bool nm_named = false;
                if (!nm_named) {
                    nm_named = true;
                    RAD_INFO("prefix cache: PREFIX-NM -- NOMIRROR refuses adoption under this start; every prefix "
                             "hit re-prefills (RADIANCE_KV_NVME_PREFIX_TIER=0). First refusal: request %llu, %lld "
                             "hit tokens", (unsigned long long)r.id, (long long)h.n_attn_tokens);
                }
                h.n_attn_tokens = 0;
                h.n_linear_tokens = 0;
                h.checkpoint_slot = -1;
            } else {
                const std::vector<int32_t>& cg = pc_->cached_groups();
                int64_t cut = h.n_attn_tokens;
                for (size_t i = 0; i < cg.size() && i < hit_blocks_.size(); ++i) {
                    const int64_t bs = kvgeom_.g[(size_t)cg[i]].block_size;
                    if (bs <= 0) continue;
                    const int64_t nb = h.n_attn_tokens / bs;
                    if (nb <= 0) continue;
                    const int64_t want = std::min<int64_t>(nb, (int64_t)hit_blocks_[i].size());
                    const int64_t ok = nvmetier_prefix_unbacked(hit_blocks_[i].data(), want);
                    if (ok < nb) cut = std::min<int64_t>(cut, ok * bs);
                }
                if (cut < h.n_attn_tokens) {
                    /* A whole-entry multiple at or below the first unbacked block; the lookup puts it
                     * on the checkpoint it can resume at (the same answer the first lookup gave, one
                     * shorter prefix). */
                    const int64_t was = h.n_attn_tokens;
                    HitCap c3 = cap;
                    if (c3.tokens <= 0 || c3.tokens > cut) c3.tokens = cut;
                    /* The cap must not be talked out of by the give-back rule: the lookup keeps the
                     * WHOLE hit when the checkpoint at the cap would give back more than
                     * max_give_back (prefix.cpp's rule), and here every token above the backed
                     * prefix is one the tier cannot serve -- so the give-back is acceptable up to
                     * `cut` itself (a shorter resume is still the same cold prefill's chunks). */
                    if (c3.max_give_back < cut) c3.max_give_back = cut;
                    h = pc_->lookup(r, &hit_blocks_, &c3);
                    s.hit_cut = SchedReq::HitCut::Tier;
                    static bool tier_named = false;
                    if (!tier_named) {
                        tier_named = true;
                        RAD_INFO("prefix cache: S4-PFX -- request %llu's hit of %lld tokens is taken only up to the "
                                 "last block the store backs (%lld tokens); the rest is recomputed (the store-backed "
                                 "prefix tier)", (unsigned long long)r.id, (long long)was, (long long)h.n_attn_tokens);
                    }
                }
            }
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

        /* PREFIX-NM is replaced by S4-PFX above (the hit is cut to the store-backed prefix, before
         * `reuse` / `cr_at` are derived, so nothing adopted here can be a block the tier cannot
         * serve). With RADIANCE_KV_NVME_PREFIX_TIER=0 the same place zeroes the hit; the old
         * late guard would be a second refusal of an already-zeroed hit, so it is gone. */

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
            /* lever DF2S: the drafter cache's floor of a hit resumed without a real drafter window (none for a cold start) */
            if (s.dwin_hole && reuse <= 0) s.dwin_hole = false;
            if (s.dwin_hole) kv_->set_drafter_floor(r.id, reuse);
        }

        /* A head other prompts share (CacheHit::branch_at) that no snapshot lets this request
         * skip: it takes one there on its way past (Request::checkpoint_at), and every later
         * request with the same head skips it -- the same system prompt or instructions in front
         * of a different text, as TranslateGemma's chunks are. The interval and tail snapshots
         * miss it: the head is shorter than an interval, and each prompt's tail is its own. */
        /* fn4 resume_cold (the Qwen line): no cut there -- a snapshot off this prompt's cold chunk starts would run its later
         * pieces off its cold grid (and the requests that resume there off theirs); the cold run's own chunk ends carry the
         * snapshots a later request with the same head resumes at */
        if (rcold && geo_.checkpoints() && r.checkpoint_at == 0 &&
            h.branch_at - std::max<int64_t>(reuse, cr_at) >= kSharedHeadMin) {
            ++rc_n_[3];
            RAD_DEBUG("admit %llu: a head other prompts share ends at %lld; no snapshot cut there (fn4 resume_cold)",
                      (unsigned long long)r.id, (long long)h.branch_at);
        } else if (geo_.checkpoints() && r.checkpoint_at == 0 &&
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
                const int64_t tm = tail_min_of(r.tail_grid);   /* F71: + 1 under sched_tail_inner 4 */
                const bool near_start = start < f && f - start < tm;
                const bool near_keep = keep > 0 && keep != f && keep < N &&
                                       (keep > f ? keep - f : f - keep) < tm;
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
        if (agr_ & 4) {
            /* qfn-on-ds Q103 lever GEV (bit 4; FINDINGS F80): ask for what the prompt is SHORT, not 256 entries a round --
             * every call walks the LRU from its front past what cannot leave (and may land the whole copy backlog), so
             * 221 rounds of 256 cost 2.2 s where one ask walks once. A call that frees less (entries a live sequence also
             * holds) is asked again for the rest; the same bound in entries as the rounds below, the LRU order unchanged. */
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
    } else if (whole_max > 0 && rwc_admit_) {
        /* qamd lever RWC (fn4 sched_bi_rwc): the rest runs as ONE piece from position 0 (own history 0: no prefix hit, no
         * snapshot to restore, no replay), and only where that is the piece an idle engine plans from 0 (alone's span rule,
         * the interval, the tail snapshot row: the DST bypass's whole-piece test), within N and the room; lever TMG
         * (sched_tail_inner >= 5): a piece with its tail inside stays a lone step (TLR's rule). Else it waits for its lone
         * step, unmarked. */
        const int64_t rest = target - (int64_t)r.n_computed;
        want = 0;
        if (r.n_computed == 0 && s.ckpt_src < 0 && r.cr_end <= 0 && rest <= whole_max && rest <= budget) {
            const bool keep = span_now_;
            span_now_ = alone_spans(r, target);
            int64_t ck = -1;
            const int64_t alone = plan_chunk(0, chunk_end(r, target), cfg_.max_tok, &ck, r.checkpoint_at, &r);
            span_now_ = keep;
            if (alone == rest && !(tail_inner_sw_ >= 5 && ck > 0 && ck < rest)) { want = rest; ckpt = ck; }
        }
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
    } else if (bi_chunk_ && bi_chunk_ != 5) {   /* the Qwen line's 5: the default path, its lone step */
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
        span_lone_ = l84_admit_span_;   /* qamd lever L84: an idle engine's one prompt (a resume at a grid point spans from there) */
        want = plan_chunk(r.n_computed, end, cap, &ckpt, r.checkpoint_at, &r);
        span_lone_ = 0;
        if (l84_admit_span_ > 0 && want > geo_.span * geo_.checkpoint_interval) { ++l84_n_[0]; l84_n_[1] += want; }
        /* A run read both ways (bidi_fit) the share cannot hold takes the step instead. */
        if (want <= 0 && cap < budget && prog_->encoder.bidirectional)
            want = plan_chunk(r.n_computed, end, budget, &ckpt, r.checkpoint_at, &r);
        else if (cap < budget && want > 0)
            admit_full_ = plan_chunk(r.n_computed, end, budget, nullptr, r.checkpoint_at, &r);
    }
    /* lever PSK-CR: no chunk crosses a replay's end (chunk_end already stops them there; a guard) */
    if (r.cr_end > r.n_computed && r.n_computed + want > r.cr_end) want = r.cr_end - r.n_computed;
    int rc = RAD_OK;
    if (want <= 0)                                          rc = RAD_E_FULL;
    else if (s.card < 0 && free_cards_.empty())             rc = RAD_E_FULL;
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
            if (hc_log_ && s.hit_attn > r.n_cached) {
                const int64_t iv = geo_.checkpoint_interval, tg = tail_grid_now();
                const char* why = s.hit_cut == SchedReq::HitCut::NoSnapshot   ? "no_snapshot"
                                : s.hit_cut == SchedReq::HitCut::ResumedBelow ? "resumed_below"
                                : s.hit_cut == SchedReq::HitCut::Window       ? "window"
                                : s.hit_cut == SchedReq::HitCut::Adopt        ? "adopt"
                                : s.hit_cut == SchedReq::HitCut::Nomirror     ? "nomirror"
                                : s.hit_cut == SchedReq::HitCut::Tier         ? "prefix_tier"
                                                                              : "tail";
                RAD_INFO("hit cut: req %llu prompt %lld hit %lld resumed %lld cut %lld (%s) | resume %% interval %lld = %lld, "
                         "hit %% interval = %lld, tail grid %lld, hit %% grid = %lld, restore_cut %d",
                         (unsigned long long)r.id, (long long)r.prompt.size(), (long long)s.hit_attn, (long long)r.n_cached,
                         (long long)(s.hit_attn - r.n_cached), why, (long long)iv,
                         (long long)(iv > 0 ? r.n_cached % iv : -1), (long long)(iv > 0 ? s.hit_attn % iv : -1),
                         (long long)tg, (long long)(tg > 0 ? s.hit_attn % tg : -1), s.restore_cut ? 1 : 0);
            }
            if (s.restore_cut) ++m_.prefix_restore_cuts;
            switch (s.hit_cut) {
                case SchedReq::HitCut::NoSnapshot: ++m_.hit_cut_no_snapshot; break;
                case SchedReq::HitCut::Window:     ++m_.hit_cut_window;      break;
                case SchedReq::HitCut::Adopt:      ++m_.hit_cut_adopt;       break;
                case SchedReq::HitCut::ResumedBelow: ++m_.hit_cut_resumed_below; break;
                case SchedReq::HitCut::Nomirror:   ++m_.hit_cut_nomirror;    break;
                case SchedReq::HitCut::Tier:       ++m_.hit_cut_tier;        break;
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
    s.hit_attn = 0;
}

/* Whether a preempted request can be admitted without becoming the next victim. The first
 * requirement is the whole recompute's blocks. The second is the blocks every running sequence
 * still needs: a prefill must be able to finish its prompt, and every runner keeps one block
 * past that. Counting only the next token admits this recompute against the loan those remaining
 * chunks still need; the next ensure then fails and preempt_back() resets that prefill to zero,
 * which is the loop. */
bool Scheduler::preempted_can_prefill(const SchedReq& s) const {
    const Request& r = *s.req;
    /* fn4 preempt_keep: a kept request needs its next verify's rows, not a recompute (its states are kept) */
    const bool kept = s.keep_whole >= 0;
    const int64_t target = kept ? r.n_computed + 1 + std::max<int64_t>(s.n_draft, 0) + 4 : s.seq_len();
    /* What the recompute adopts from the cache (its own prefix, published at the preemption) needs
     * no new block. */
    int64_t hit = 0;
    if (cfg_.prefix_cache && pc_) {
        /* a kept request's publish indexed prompt ++ output (rejoin_kept) */
        std::vector<int32_t> toks;
        if (kept) {
            toks.reserve(r.prompt.size() + r.output.size());
            toks.insert(toks.end(), r.prompt.begin(), r.prompt.end());
            toks.insert(toks.end(), r.output.begin(), r.output.end());
            pc_->whole_sequence(&toks);
        }
        hit = pc_->lookup(r, nullptr, nullptr).n_attn_tokens;
        if (kept) pc_->whole_sequence(nullptr);
    }

    for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
        const KVGeom::G& gg = kvgeom_.g[g];
        /* FULL groups grow with the prompt. WINDOW/RING recycle past their window, so counting
         * ceil(prompt / block) against them keeps every long QSA (DS41) prompt out for good.
         * A group the manager gives no blocks (the sentinel at index 0) asks nothing. */
        if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0) continue;
        int64_t need = (target + gg.block_size - 1) / gg.block_size -
                       (int64_t)kv_->block_table(r.id, (int32_t)g).size() - hit / gg.block_size;
        if (need < 0) need = 0;
        for (int32_t slot : running_) {
            const SchedReq& rs = *reqs_[(size_t)slot];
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
    if (!kept && kv_->has_sequence(r.id) && !kv_->can_grow(r.id, target)) return false;
    for (int32_t slot : running_) {
        const SchedReq& rs = *reqs_[(size_t)slot];
        if (rs.req && !kv_->can_grow(rs.req->id, rs.req->n_computed + 1)) return false;
    }
    return true;
}

/* Whether a FRESH prefill may start: the whole prompt plus one decode position has to fit in
 * every FULL paged group, with one block past that for every running sequence. WINDOW/RING
 * recycle; counting the whole prompt against them livelocks long DS41 chats in Waiting.
 * The old admission only checked the first chunk; the pool could then refuse at 100% and
 * preempt_back() would hand back the entire prefill's KV, forcing the request to start again
 * at zero. */
/* qfn-on-ds Q103 lever GEV (RADIANCE_SCHED_ADMIT_GATE bit 4; FINDINGS F80): the prefix-cache ENTRIES the room gate is short
 * for `s` -- fresh_prefill_can_fit's full-group count past the available blocks, in entries (an entry holds lcm / B blocks of
 * a cached group with B-token blocks, as trim_prefix_cache counts), the most any full group is short; 0 when the full groups
 * fit (the stateful groups' slots are no eviction's business). */
int64_t Scheduler::fresh_prefill_short_entries(const SchedReq& s) const {
    if (!pc_) return 0;
    const Request& r = *s.req;
    const int64_t target = s.seq_len() + 1;
    int64_t entry = 0;
    for (int32_t g : pc_->cached_groups()) {
        const int64_t bs = kvgeom_.g[(size_t)g].block_size;
        if (bs > 0) entry = entry > 0 ? std::lcm(entry, bs) : bs;
    }
    if (pc_ && pc_->entry_tokens() > 0) entry = pc_->entry_tokens();   /* qwen-amd lever PCE (tp8 loop D110's 9747ad69): the cache's own entry */
    int64_t short_by = 0;
    for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
        const KVGeom::G& gg = kvgeom_.g[g];
        if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0 || gg.block_size <= 0) continue;
        int64_t need = (target + gg.block_size - 1) / gg.block_size -
                       (int64_t)kv_->block_table(r.id, (int32_t)g).size();
        if (need < 0) need = 0;
        for (int32_t slot : running_) {
            const SchedReq& rs = *reqs_[(size_t)slot];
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
    const int64_t target = s.seq_len() + 1;             /* prompt + one decode token */

    for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
        const KVGeom::G& gg = kvgeom_.g[g];
        if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0) continue;
        int64_t need = (target + gg.block_size - 1) / gg.block_size -
                       (int64_t)kv_->block_table(r.id, (int32_t)g).size();
        if (need < 0) need = 0;
        for (int32_t slot : running_) {
            const SchedReq& rs = *reqs_[(size_t)slot];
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
    for (int32_t slot : running_) {
        const SchedReq& rs = *reqs_[(size_t)slot];
        if (rs.req && !kv_->can_grow(rs.req->id, rs.req->n_computed + 1)) return false;
    }
    return true;
}

/* qfn-on-ds Q92 lever AGR (RADIANCE_SCHED_ADMIT_GATE bit 1): fresh_prefill_can_fit's count before anything is restored or
 * evicted. The prompt's blocks the pool already holds (the lookup stops at the first block off the card) are its own; a
 * restore only moves free blocks under the rest of its prefix, so it changes nothing in this count. The blocks only the
 * prefix cache holds (refcount one: IPrefixCache::held_tokens) count as room, as the gate's evict rounds could give them
 * back -- an over-count where they are this prompt's own resident blocks, which only lets a prompt on to today's gate. */
bool Scheduler::fresh_prefill_room_early(const SchedReq& s) const {
    const Request& r = *s.req;
    const int64_t target = s.seq_len() + 1;             /* prompt + one decode token */
    int64_t resident = 0, lendable = 0;
    if (cfg_.prefix_cache && pc_) {
        resident = pc_->lookup(r, nullptr, nullptr).n_attn_tokens;
        lendable = std::max<int64_t>(0, pc_->held_tokens());
    }
    for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
        const KVGeom::G& gg = kvgeom_.g[g];
        if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0) continue;
        int64_t need = (target + gg.block_size - 1) / gg.block_size -
                       (int64_t)kv_->block_table(r.id, (int32_t)g).size() - resident / gg.block_size;
        if (need < 0) need = 0;
        for (int32_t slot : running_) {
            const SchedReq& rs = *reqs_[(size_t)slot];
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
    if (nca_noevict_) { ++nca_evict_blocked_; return 0; }   /* lever NCA: an admission ahead evicts nothing (bit 4 unset) */
    if (!hn_on_) return pc_->evict(n);
    const uint64_t t0 = hn_ns();
    const int64_t got = pc_->evict(n);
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

/* ------------------------------------------------------------------ qfn-on-ds lever SRB: BI5's lone step by fewest rows left */
/* fn4 sched_bi_srpt (Qwen loop round 58, QUEUE Q113; the AgentX c32 budget, STATE 24.11. 07:01): under BI chunking 5 the lone
 * step takes the first running prefill, and admits the queue's head only when no prefill runs -- so a follow-up turn with a
 * few thousand rows past its cached prefix waits behind every earlier prompt's whole prefill (agx17: a p50 request waited
 * 3.16 s before its first piece, a p90 one 15.4 s, of 1.0 / 1.7 s of its own). Here the lone step goes to the prompt with the
 * fewest rows left: a running prefill by the rows to its prompt's end, a waiting prompt (where an admission is possible) by
 * the rows past the prefix cache's hit (IPrefixCache::probe, once a request, at most kSrbProbes a step; unprobed = its whole
 * prompt); ties: a running one, then the lower id. v >= 2: a prompt whose wait for its next piece (a waiting one: since its
 * arrival, or since the rule first saw it under a test clock) reaches v ms goes first, the longest-waiting first. A preempted / kept / media / embedding request at the queue's
 * head keeps today's plan (FIFO), as does a lane scheduler. Only WHEN pieces run changes: each piece is planned from its own
 * request's n_computed as today (its position, rows and snapshot row), and the step stays alone (BI5). */
void Scheduler::srb_choose(bool admit_possible, int v, int32_t& lone_slot, bool ahead) {
    static constexpr int kSrbProbes = 2;
    static constexpr int64_t kSrbRefuseUs = 200000;
    const int64_t now = srb_clock_ ? srb_clock_() : mono_us();
    const int64_t age_us = v >= 2 ? (int64_t)v * 1000 : 0;
    if (admit_possible) {
        const SchedReq& h = *reqs_[(size_t)waiting_[0]];
        if (!h.req || h.req->media || h.req->embed || h.keep_whole >= 0 || h.req->state == ReqState::Preempted) return;
    }
    struct Pick { int32_t slot = -1; bool waiting = false; int64_t left = 0, since = 0; uint64_t id = 0; };
    Pick best, aged;
    auto consider = [&](int32_t slot, bool w, int64_t left, int64_t since, uint64_t id) {
        if (age_us > 0 && now - since >= age_us &&
            (aged.slot < 0 || since < aged.since || (since == aged.since && id < aged.id)))
            aged = Pick{slot, w, left, since, id};
        if (best.slot < 0 || left < best.left ||
            (left == best.left && ((!w && best.waiting) || (w == best.waiting && id < best.id))))
            best = Pick{slot, w, left, since, id};
    };
    for (int32_t sl : running_) {
        SchedReq& q = *reqs_[(size_t)sl];
        if (!q.req || !q.running) continue;
        const Request& rr = *q.req;
        if (!(rr.n_computed < (int64_t)rr.prompt.size() || rr.n_computed + 1 < q.seq_len())) continue;
        /* lever NCA: a prompt whose last piece the step in flight carries decodes once it commits */
        if (ahead && q.entry >= 0 && (size_t)q.entry < plan_.e.size() && plan_.e[(size_t)q.entry].slot == sl &&
            plan_.e[(size_t)q.entry].produces_token)
            continue;
        const int64_t goal = std::max<int64_t>((int64_t)rr.prompt.size(), q.seq_len() - 1);
        if (q.srb_since_us == 0) q.srb_since_us = now;
        consider(sl, false, std::max<int64_t>(1, goal - rr.n_computed), q.srb_since_us, rr.id);
    }
    if (admit_possible) {
        int probes = 0;
        for (int32_t w : waiting_) {
            SchedReq& ws = *reqs_[(size_t)w];
            if (!ws.req || ws.req->media || ws.req->embed || ws.keep_whole >= 0 || ws.req->state == ReqState::Preempted) continue;
            if (ws.srb_refused_us != 0 && now - ws.srb_refused_us < kSrbRefuseUs) continue;
            if (ws.srb_est < 0 && pc_ && probes < kSrbProbes) {
                ++probes;
                ++srb_n_[kSrbProbe];
                const int64_t hit = pc_->probe(*ws.req);
                ws.srb_est = hit >= 0 ? std::max<int64_t>(1, ws.seq_len() - hit) : ws.seq_len();
            }
            const int64_t est = ws.srb_est >= 0 ? ws.srb_est : ws.seq_len();
            if (ws.srb_since_us == 0) ws.srb_since_us = srb_clock_ || ws.arrived_us <= 0 ? now : ws.arrived_us;
            consider(w, true, est, ws.srb_since_us, ws.req->id);
        }
    }
    const Pick& p = aged.slot >= 0 ? aged : best;
    if (p.slot < 0) return;
    ++srb_n_[kSrbSteps];
    if (aged.slot >= 0) ++srb_n_[kSrbAged];
    if (p.waiting) {
        /* today: a running prefill first, else the queue's head */
        if (lone_slot >= 0 || p.slot != waiting_[0]) ++srb_n_[kSrbAhead];
        if (lone_slot >= 0) ++srb_n_[kSrbAdmitAhead];
        lone_slot = -1;
        srb_wslot_ = p.slot;
        reqs_[(size_t)p.slot]->srb_since_us = 0;
    } else {
        if (p.slot != lone_slot) ++srb_n_[kSrbAhead];
        lone_slot = p.slot;
        reqs_[(size_t)p.slot]->srb_since_us = 0;   /* it runs a piece now: its wait starts again after */
    }
    if (srb_n_[kSrbSteps] - srb_logged_ >= 2000) {
        srb_logged_ = srb_n_[kSrbSteps];
        RAD_INFO("fn4 sched_bi_srpt %d (Qwen loop lever SRB): %lld lone steps chosen, %lld not FIFO's (%lld waiting prompts "
                 "admitted ahead of a running prefill), %lld by the age bound, %lld cache probes, %lld admissions refused",
                 v, (long long)srb_n_[kSrbSteps], (long long)srb_n_[kSrbAhead], (long long)srb_n_[kSrbAdmitAhead],
                 (long long)srb_n_[kSrbAged], (long long)srb_n_[kSrbProbe], (long long)srb_n_[kSrbRefused]);
    }
}

/* ------------------------------------------------------------------ the step */
const RadBatch* Scheduler::step() {
    const uint64_t hn_t0 = hn_on_ ? hn_ns() : 0;   /* qfn-on-ds Q92: the step-host note (RADIANCE_LOG_STEP_HOST) */
    std::lock_guard<std::mutex> lk(mu_);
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

    plan_.reset();
    plan_.spec_is_tree = tree_;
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
                if (preempted_can_prefill(s)) { fit = true; break; }
            }
            if (fit) break;
            if (evict_rounds < kEvictRounds && pc_ && cfg_.prefix_cache &&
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
    /* fn4 lever BI chunking 5 (12.11.2026, the proof form; coordinator: before the per-sequence K pin): a prefill takes a
     * step of its own -- its ALONE step: the span where it would span alone, the whole budget, no decode rows, no other
     * prefill and no admission beside it -- and the next step serves the decode rows (prefills held), alternating while
     * anything decodes. Every prefill row then runs in exactly the step an idle engine gives it; the decode rows wait one
     * step a chunk (the stall a per-sequence K pin would save). */
    int32_t bi_lone_slot = -1;
    bool bi_lone_admit = false;
    int32_t l84_slot = -1;   /* qamd lever L84: the prompt running alone this step (its chunk at l84_span intervals) */
    int64_t l84_span = 0;
    bool bi5_turn = false;   /* lever TLR: this step is BI5's decode rows' turn */
    srb_wslot_ = -1;   /* lever SRB: this step's choice only (a step under another chunking, or after a POST, carries none) */
    int rwc_kind = -1;       /* qamd lever RWC: this step's decision (rwc_decide), -1 none */
    bool rwc_ride = false;   /* qamd lever RWC: this step is the decode rows' turn with the queue's first request riding it */
    bool rwf_ride = false;   /* qamd lever RWF: this step is the decode rows' step with rwf_slot's request riding it */
    int32_t rwf_slot = -1;
    if (bi_chunk_ == 5) {
        bool any_dec = false;
        int64_t n_dec = 0;   /* qamd lever RWC: the decoders a turn would carry */
        for (int32_t sl : running_) {
            const SchedReq& q = *reqs_[(size_t)sl];
            if (!q.req || !q.running) continue;
            const Request& rr = *q.req;
            const bool pf = rr.n_computed < (int64_t)rr.prompt.size() || rr.n_computed + 1 < q.seq_len();
            if (!pf) { any_dec = true; ++n_dec; }
            else if (bi_lone_slot < 0) bi_lone_slot = sl;
        }
        const bool pf_running = bi_lone_slot >= 0;   /* qamd lever RWF: a running prompt holds a piece (before SRB's choice) */
        const bool admit_possible = !waiting_.empty() && !free_cards_.empty() &&
                                    (int64_t)running_.size() < cfg_.max_seqs;
        /* qamd lever L84 (fn4 sched_lone_span): the one prompt running ALONE -- the only running request, prefilling, no decode row,
         * nobody waiting, no lanes -- plans its chunk at the lone span (the running loop below, l84_slot) */
        /* (an idle engine's ONE waiting prompt too: its admission's first chunk, admit_one's plan -- a resume at a grid point) */
        l84_admit_span_ = 0;
        const bool l84_run = bi_lone_slot >= 0 && running_.size() == 1 && waiting_.empty();
        const bool l84_adm = bi_lone_slot < 0 && running_.empty() && waiting_.size() == 1 && admit_possible;
        if (const int ls = !lanes_ ? fn4::sched_lone_span() : 0; ls > 0 && !any_dec && (l84_run || l84_adm)) {
            const int64_t I = geo_.checkpoint_interval;
            if (geo_.span > 1 && cfg_.prefill_span > 1 && ls > geo_.span && ls % geo_.span == 0 && I > 0 && (int64_t)ls * I <= cfg_.max_tok) {
                if (l84_run) l84_slot = bi_lone_slot;
                else l84_admit_span_ = ls;
                l84_span = ls;
            } else {
                ++l84_n_[2];
                if (l84_warned_ != ls) {
                    l84_warned_ = ls;
                    RAD_WARN("fn4 sched_lone_span %d (qamd lever L84): inert -- needs a multiple of the start's span %lld above it and "
                             "--max-num-batched-tokens %lld >= %d x the interval %lld", ls, (long long)geo_.span, (long long)cfg_.max_tok,
                             ls, (long long)I);
                }
            }
        }
        /* qfn-on-ds lever SRB (fn4 sched_bi_srpt, Qwen loop round 58): the lone step's prompt by the fewest rows left, a
         * waiting one admitted ahead where its rows past the cache's hit are fewer (srb_choose); 0 = the FIFO choice above */
        /* IDEAS lever KPC (fn4 sched_bi_kpiece = k, ~/gpu/ds41/tp8/ideas/STATE.md item 6; HYPERFLARE-IDEAS row 5): up to k
         * lone pieces in a row beside decoding sequences before their turn (0 / 1 = today: a turn after every lone piece).
         * Every piece stays its alone step and the turn its decode rows: only the order of the steps moves (rule A). */
        const int kpc = !lanes_ ? fn4::sched_bi_kpiece() : 0;
        const bool more = bi_lone_slot >= 0 || admit_possible;
        const bool turn = any_dec && bi_lone_last_ && (kpc <= 1 || bi_lone_run_ >= kpc || !more);
        if (any_dec && bi_lone_last_ && !turn && ++kpc_n_[0] % 2000 == 1)
            RAD_INFO("fn4 sched_bi_kpiece %d (IDEAS lever KPC): %lld decode turns deferred for a lone piece, %lld taken so far",
                     kpc, (long long)kpc_n_[0], (long long)kpc_n_[1]);
        if (const int srb = fn4::sched_bi_srpt(); srb > 0 && !lanes_ && !turn &&
                                                  (bi_lone_slot >= 0 || admit_possible))
            srb_choose(admit_possible, srb, bi_lone_slot);
        /* qamd lever RWC (fn4 sched_bi_rwc, 03.12.2026; GO-BISC: a fresh newcomer's piece beside the c32 decode rows cost 31.6
         * ms over its lone step, the turn it saved ~45 ms + 3.3 ms): where the queue's first request would take the next step
         * -- its lone step now, or the one after this turn -- and no running prompt has a piece left, a FRESH request (no
         * output, not preempted / kept, no media / embed) whose whole prompt is at most N rows, fits the shared budget beside
         * the decoders and, under lever CST, the turn's MTP history pass with them, rides the decode rows' turn instead when
         * the run's ride model says it is cheaper (rwc_decide: X < D + margin, with exploration and probes). The admission
         * below takes it only from position 0 (own history 0) and only as the one piece its alone plan gives it
         * (admit_one, rwc_admit_); otherwise the turn runs its decode rows alone and the request its lone step next. */
        const int64_t rwc_n = !lanes_ ? (int64_t)fn4::sched_bi_rwc() : 0;
        /* qamd lever RWF (fn4 sched_bi_rwf = M, 04.12.2026; rwf_check above): the request this step would run alone -- SRB's pick,
         * else the queue's head -- or, on BI5's turn, the queue's head rides the decode rows' step instead, model-free, when the
         * step carries at least M decoders, no running prompt holds a piece, and it is fresh, one alone piece within the rows
         * cap and the budget, CST-stageable and uncached by the probe; the admission below takes it from position 0 only
         * (admit_one, rwc_admit_). Ahead of RWC: RWC decides as before where RWF does not ride. */
        const int64_t rwf_m = !lanes_ ? (int64_t)fn4::sched_bi_rwf() : 0;
        if (rwf_m > 0 && any_dec && !pf_running && bi_lone_slot < 0 && admit_possible && (turn || kpc <= 1)) {
            const int32_t cand = srb_wslot_ >= 0 ? srb_wslot_ : waiting_[0];
            const int why = n_dec < rwf_m ? 3 : rwf_check(cand, n_dec);
            ++rwf_n_[4];
            if (why == 0) {
                rwf_ride = true;
                rwf_slot = cand;
            } else {
                ++rwf_n_[why];
            }
            rwf_log(rwf_n_[4]);
        }
        if (!rwf_ride && rwc_n > 0 && any_dec && bi_lone_slot < 0 && admit_possible && srb_wslot_ < 0 && (turn || kpc <= 1)) {
            if (rwc_head_ok(rwc_n, n_dec)) {
                rwc_kind = rwc_decide(n_dec);
                rwc_ride = rwc_kind == 1 || rwc_kind == 2 || rwc_kind == 3;
                if (!rwc_ride) ++rwc_n_[rwc_kind == 0 ? 1 : rwc_kind == 4 ? 4 : 2];
            } else {
                ++rwc_n_[5];
            }
            rwc_log(rwc_n_[0] + rwc_n_[1] + rwc_n_[4] + rwc_n_[5] + rwc_n_[2]);
        }
        if (turn || rwc_ride || rwf_ride) {
            hold_prefill = true;            /* the decode rows' turn: no prefill, no admission (RWC / RWF: its rider only) */
            bi_lone_slot = -1;
            bi_lone_last_ = false;
            bi5_turn = true;
            bi_lone_run_ = 0;
            if (kpc > 1 && turn) ++kpc_n_[1];
        } else if (bi_lone_slot >= 0 || admit_possible) {
            bi_lone_admit = bi_lone_slot < 0;
            bi_lone_run_ = any_dec && bi_lone_last_ ? bi_lone_run_ + 1 : 1;
            bi_lone_last_ = any_dec;
            const Request* pr = bi_lone_slot >= 0 ? reqs_[(size_t)bi_lone_slot]->req.get()
                                                  : reqs_[(size_t)(srb_wslot_ >= 0 ? srb_wslot_ : waiting_[0])]->req.get();
            const int64_t plen = pr ? (int64_t)pr->prompt.size() : 0;
            span_now_ = cfg_.prefill_span > 1 && (span_min_ == 0 || plen >= span_min_);
            budget = span_now_ ? cfg_.max_tok : geo_.shared_tok;
        } else {
            bi_lone_last_ = false;
            bi_lone_run_ = 0;
        }
    }
    /* fn4 lever BI chunking 6: the request whose alone piece did not fit beside the last step's other work takes this
     * step alone (its alone step: the span where it would span alone, nothing beside it), unless the last step was such
     * a lone step beside decoding sequences -- then their rows go first and it waits one more step. */
    bool bi6_lone = false;
    if (bi_chunk_ == 6 || bi6_open()) {   /* Q165: option D's strict form takes the same lone step */
        bool any_dec = false;
        for (int32_t sl : running_) {
            const SchedReq& q = *reqs_[(size_t)sl];
            if (!q.req || !q.running) continue;
            const Request& rr = *q.req;
            if (!(rr.n_computed < (int64_t)rr.prompt.size() || rr.n_computed + 1 < q.seq_len())) any_dec = true;
        }
        const uint64_t want = bi6_wait_;
        bi6_wait_ = 0;
        if (want && any_dec && bi6_lone_last_) {
            bi6_wait_ = want;                  /* the decode rows' turn */
        } else if (want) {
            for (int32_t sl : running_) {
                const SchedReq& q = *reqs_[(size_t)sl];
                if (q.req && q.running && q.req->id == want &&
                    q.req->n_computed < (int64_t)q.req->prompt.size()) { bi_lone_slot = sl; break; }
            }
            if (bi_lone_slot < 0 && !waiting_.empty() && !free_cards_.empty() &&
                (int64_t)running_.size() < cfg_.max_seqs) {
                const SchedReq& w = *reqs_[(size_t)waiting_[0]];
                if (w.req && w.req->id == want) bi_lone_admit = true;
            }
            if (bi_lone_slot >= 0 || bi_lone_admit) {
                bi6_lone = true;
                const Request* pr = bi_lone_slot >= 0 ? reqs_[(size_t)bi_lone_slot]->req.get()
                                                      : reqs_[(size_t)waiting_[0]]->req.get();
                const int64_t plen = pr ? (int64_t)pr->prompt.size() : 0;
                span_now_ = cfg_.prefill_span > 1 && (span_min_ == 0 || plen >= span_min_);
                budget = span_now_ ? cfg_.max_tok : geo_.shared_tok;
            }
        }
        bi6_lone_last_ = bi6_lone && any_dec;
    }
    bi6_plan_lone_ = bi6_lone;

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
            if (pf && srf_sits_out(slot)) continue;   /* tp8 loop P44: those the rule leaves out take no share of the step */
            if (pf) ++behind_pf; else behind_dec += dec_row_tok;
        }
    }
    const bool admit_waits = share_step && (srf_on_ ? srf_nw > 0 : !waiting_.empty()) && !free_cards_.empty() &&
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

    /* qfn-on-ds lever TLR (fn4 sched_bi_ride, Qwen loop round 60, QUEUE Q120): in BI5's decode rows' turn, one running prompt
     * whose alone piece is its LAST piece of at most N rows rides the turn (below, at the held-prefill branch) */
    const int64_t tlr_rows = bi5_turn && !lanes_ ? (int64_t)fn4::sched_bi_ride() : 0;
    bool tlr_used = false;
    /* qamd lever RWC (fn4 sched_bi_rwc): in BI5's decode rows' turn where no running prompt rode (TLR), the queue's first request
     * may ride as its one alone piece (the admission below, rwc_try) */
    const int64_t rwc_rows = bi5_turn && !lanes_ ? (int64_t)fn4::sched_bi_rwc() : 0;
    /* qamd lever RWF (fn4 sched_bi_rwf): the decided request rides as its one alone piece (the admission below, rwf_try) */
    const int64_t rwf_rows_now = bi5_turn && rwf_ride && !lanes_ ? rwf_rows() : 0;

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
        if (share_step) {
            if (prefill) behind_pf = std::max<int64_t>(0, behind_pf - 1);
            else         behind_dec = std::max<int64_t>(0, behind_dec - dec_row_tok);
        }

        int64_t ckpt = -1;
        int64_t want;
        /* lever DST (sched_bypass_total): a request the bypass took runs its alone pieces, held steps included; with the
         * switch off, or at an alone piece the bypass cannot run (over N, not cut under 0 / 1 / 2), an ordinary prefill */
        bool bp = false;
        /* qfn-on-ds Q18: the step already holds a prefill sequence -> this one's piece waits (a held chunk: no step is issued
         * ahead of the next full step, step_next's held_prefill_ rule) */
        if (prefill && bi_pf_full()) { ++held_prefill_; ++i; continue; }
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
        /* lever TLR (fn4 sched_bi_ride): BI5's decode turn takes one prompt's LAST piece -- its alone piece exactly as its BI5
         * lone step plans it (the span that step sets, the lone budget, plan_chunk's snapshot row; no lever PSK there either) --
         * where it is at most N rows, fits the step's budget beside every decoder still to plan, and its blocks come without
         * another sequence's. A fresh prompt only (no output to replay, no kept request, no replay end inside). Non-last
         * pieces never ride: the step then carries the piece's rows as its lone step would and the decode rows as their own. */
        bool tlr = false;
        if (tlr_rows > 0 && prefill && hold_prefill && !bp && !tlr_used && s.keep_whole < 0 && r.output.empty() &&
            target == (int64_t)r.prompt.size() && r.n_computed < (int64_t)r.prompt.size() && r.cr_end <= r.n_computed) {
            const bool keep = span_now_;
            span_now_ = cfg_.prefill_span > 1 && (span_min_ == 0 || (int64_t)r.prompt.size() >= span_min_);
            int64_t ck = -1;
            const int64_t full = plan_chunk(r.n_computed, chunk_end(r, target), span_now_ ? cfg_.max_tok : geo_.shared_tok,
                                            &ck, r.checkpoint_at, &r);
            span_now_ = keep;
            if (full > 0 && r.n_computed + full >= (int64_t)r.prompt.size()) {
                int64_t dec_rows = 0;   /* the decoders behind it in the walk, each 1 + its deepest window */
                /* lever CST (kvstream/cst.h): the turn's MTP history pass stages every sequence of the turn (and a MIXED pass
                 * that cannot ride every one): their tables' blocks, a lookahead's slack each, must fit the stage */
                const bool cst = kvcst_on();
                const int32_t cg = cst ? kvcst().group : -1;
                const int64_t cbs = cst && kvcst().bs > 0 ? kvcst().bs : 1;
                const int64_t cslack = (2 * (1 + (int64_t)std::max(cfg_.n_spec, 0)) + 2 + cbs - 1) / cbs + 1;
                int64_t cst_blocks = 0;
                for (size_t j = i + 1; j < running_.size(); ++j) {
                    const SchedReq& q = *reqs_[(size_t)running_[j]];
                    if (!q.req || !q.running) continue;
                    const Request& qr = *q.req;
                    if (qr.n_computed < (int64_t)qr.prompt.size() || qr.n_computed + 1 < q.seq_len()) continue;
                    dec_rows += dec_row_tok;
                    if (cst) cst_blocks += (int64_t)kv_->block_table(qr.id, cg).size() + cslack;
                }
                bool cst_fit = true;
                if (cst) {
                    for (const StepEntry& pe : plan_.e) cst_blocks += (int64_t)kv_->block_table(pe.seq, cg).size() + cslack;
                    cst_blocks += std::max<int64_t>((int64_t)kv_->block_table(r.id, cg).size(),
                                                    (r.n_computed + full + cbs - 1) / cbs) + cslack;
                    cst_fit = kvcst_fits(cst_blocks);
                }
                /* lever TMG (sched_tail_inner 5): a last piece with its tail inside is a lone step (TIP stages its rows only
                 * in a pure prefill step of one sequence) */
                bool tmg_in = tail_inner_sw_ >= 5 && ck > r.n_computed && ck < r.n_computed + full;
                /* lever TIF-lone (sched_tail_inner 7): a one-interval last chunk's inside tail never keeps a piece from riding
                 * -- the ride takes the piece without it (the chunk start's grid snapshot stays the prompt's tail) */
                bool tfl_drop = false;
                if (tmg_in && (r.tail_grid & kLoneBit) && lone_inside(r.n_computed, (int64_t)r.prompt.size(), ck, r.tail_grid) &&
                    !tmg_inside(r.n_computed, (int64_t)r.prompt.size(), ck, r.tail_grid)) {
                    tmg_in = false;
                    tfl_drop = true;
                }
                if (!cst_fit && !tmg_in && full <= tlr_rows) ++kvcst().cut;
                if (!tmg_in && full <= tlr_rows && full + dec_rows <= budget && kv_->can_grow(r.id, r.n_computed + full + dec_rows) &&
                    cst_fit) {
                    want = full;
                    ckpt = tfl_drop ? -1 : ck;
                    if (tfl_drop) ++tfl_n_[2];
                    tlr = true;
                    tlr_used = true;
                    ++tlr_n_[0];
                } else {
                    ++tlr_n_[1];
                }
                if (tlr_n_[0] + tlr_n_[1] - tlr_logged_ >= 2000 || (tlr && tlr_n_[0] == 1)) {   /* the first ride, then every 2,000 */
                    tlr_logged_ = tlr_n_[0] + tlr_n_[1];
                    RAD_INFO("fn4 sched_bi_ride %lld (Qwen loop lever TLR): %lld prompts' last pieces rode BI5's decode turn, %lld "
                             "left to their lone step (over N rows, no room beside the decoders, or blocks)", (long long)tlr_rows,
                             (long long)tlr_n_[0], (long long)tlr_n_[1]);
                }
            }
        }
        if (bp) {
        } else if (tlr) {
        } else if (prefill && hold_prefill) { ++held_prefill_; ++i; continue; }
        /* fn4 BI chunking 5 / 6 (the Qwen line): a lone step holds its one prefill, nothing else */
        else if ((bi_chunk_ == 5 || bi6_lone) && (bi_lone_admit || (bi_lone_slot >= 0 && slot != bi_lone_slot))) { ++i; continue; }
        else if (prefill && bi_chunk_ == 5) {
            span_lone_ = slot == l84_slot ? l84_span : 0;   /* qamd lever L84: only this plan, only the prompt running alone */
            want = plan_chunk(r.n_computed, chunk_end(r, target), budget, &ckpt, r.checkpoint_at, &r);
            span_lone_ = 0;
            if (slot == l84_slot && want > 0) {
                const int64_t I = geo_.checkpoint_interval;
                if (want > geo_.span * I) {
                    ++l84_n_[0];
                    l84_n_[1] += want;
                    if (l84_n_[0] == 1 || l84_n_[0] - l84_logged_ >= 500) {
                        l84_logged_ = l84_n_[0];
                        RAD_INFO("fn4 sched_lone_span %lld (qamd lever L84): %lld steps of a prompt running alone took the lone span (%lld rows; "
                                 "this one sequence %llu rows %lld..%lld, snapshot %lld); every other step at the start's span %lld",
                                 (long long)l84_span, (long long)l84_n_[0], (long long)l84_n_[1], (unsigned long long)r.id,
                                 (long long)r.n_computed, (long long)(r.n_computed + want), (long long)ckpt, (long long)geo_.span);
                    }
                }
            }
            if (want <= 0) { ++i; continue; }
            /* qamd L1 levers LGF / TIF-lone (sched_tail_inner 6 / 7): the lone step's tail counted by form, logged at the first
             * of each and every 500 */
            /* lever UPS: a resumed straddle step (from a first-piece row across the cold piece boundary), counted */
            if ((r.tail_grid & kUpsBit) && geo_.checkpoint_interval > 0 && r.n_computed >= geo_.checkpoint_interval &&
                !geo_.on_grid(r.n_computed) &&
                r.n_computed < geo_.grid_floor(r.n_computed) + geo_.checkpoint_interval &&
                r.n_computed + want > geo_.grid_floor(r.n_computed) + geo_.checkpoint_interval) {
                ++tfl_n_[4];
                if (ckpt > r.n_computed && ckpt < r.n_computed + want) ++tfl_n_[5];
                if (tfl_n_[4] == 1 || tfl_n_[4] % 500 == 0)
                    RAD_INFO("fn4 sched_tail_inner %d (qamd L1 lever UPS): %lld resumed steps from a first-piece row across the cold piece "
                             "boundary (this one sequence %llu rows %lld..%lld, tail %lld), %lld with the tail inside, %lld first-piece rows "
                             "not listed", tail_inner_sw_, (long long)tfl_n_[4], (unsigned long long)r.id, (long long)r.n_computed,
                             (long long)(r.n_computed + want), (long long)ckpt, (long long)tfl_n_[5], (long long)tfl_n_[6]);
            }
            if ((r.tail_grid & (kLgfBit | kLoneBit)) && ckpt > r.n_computed && ckpt < r.n_computed + want) {
                const int64_t I = geo_.checkpoint_interval, end = (int64_t)r.prompt.size();
                const int64_t g = geo_.grid_floor(end - 1);
                const bool lgf = (r.tail_grid & kLgfBit) && I > 0 && g > 0 && ckpt == g + I && end - g > I &&
                                 end - (g + I) < tail_min_of(r.tail_grid);
                const bool lone = lone_inside(r.n_computed, end, ckpt, r.tail_grid);
                if (lgf) ++tfl_n_[0];
                if (lone) ++tfl_n_[1];
                if ((lgf && tfl_n_[0] == 1) || (lone && tfl_n_[1] == 1) || tfl_n_[0] + tfl_n_[1] - tfl_logged_ >= 500) {
                    tfl_logged_ = tfl_n_[0] + tfl_n_[1];
                    RAD_INFO("fn4 sched_tail_inner %d (qamd L1 levers LGF / TIF-lone): %lld tails at a last piece's start (LGF), %lld "
                             "fine tails inside a one-interval lone step (TIF-lone; this one sequence %llu at %lld, rows %lld..%lld), "
                             "%lld dropped for a ride, %lld last-piece starts not listed", tail_inner_sw_, (long long)tfl_n_[0],
                             (long long)tfl_n_[1], (unsigned long long)r.id, (long long)ckpt, (long long)r.n_computed,
                             (long long)(r.n_computed + want), (long long)tfl_n_[2], (long long)tfl_n_[3]);
                }
            }
        } else if (prefill && bi_chunk_) {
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
            want = 1 + s.n_draft;
            if (want > budget) want = 0;
        }
        if (want <= 0) break;   /* the budget is spent; the rest of running_ waits a step */
        /* lever PSK-CR: no chunk crosses a replay's end (chunk_end already stops them there; a guard) */
        if (prefill && r.cr_end > r.n_computed && r.n_computed + want > r.cr_end) want = r.cr_end - r.n_computed;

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
            if (srf_sits_out(slot)) continue;            /* tp8 loop P44 */
            if (bi_pf_full()) break;                     /* qfn-on-ds Q18: one prefill sequence a step */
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
            int rounds = 0;
            bool got = true;
            while (kv_->ensure_from(r.id, r.n_computed + want, r.n_computed) < 0) {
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
    /* qamd lever RWC (fn4 sched_bi_rwc, 03.12.2026; GO-BISC: a fresh newcomer's piece beside the c32 decode rows cost 31.6 ms
     * over its lone step, the turn it saved ~45 ms + 3.3 ms): BI5's decode turn, every decoder planned and no running prompt's
     * last piece riding it (TLR), admits the queue's FIRST request as a rider when it is fresh (no output, not preempted /
     * kept, no media / embed), its whole prompt is at most N rows and fits beside the decoders, the turn's MTP history pass
     * can stage every sequence with it (lever CST, TLR's test) and the run's ride model says the ride is cheaper than the turn
     * it saves (rwc_decide); admit_one then takes it only from position 0 (own history 0) and only as the one piece its alone
     * plan gives it (rwc_admit_), so its rows are its alone piece and the decode rows their decode rows (TLR / BI6's MIXED step) */
    const bool rwc_try = rwc_ride && rwc_rows > 0 && hold_prefill && !bypass && !tlr_used && !preempted_here && !plan_.e.empty() &&
                         !waiting_.empty() && !free_cards_.empty() && (int64_t)running_.size() < cfg_.max_seqs &&
                         (int64_t)plan_.e.size() < cfg_.max_seqs;
    if (rwc_ride && !rwc_try) ++rwc_n_[5];   /* decided, but the turn took a TLR rider / the step changed under it */
    /* qamd lever RWF (fn4 sched_bi_rwf): the decode rows' step admits the decided request (rwf_slot: SRB's pick or the queue's
     * head) as its rider, under RWC's conditions for the step -- every decoder planned, no TLR rider, nothing preempted -- and
     * the same admission (admit_one with rwc_admit_: from position 0, its one alone piece within the rows cap); one attempt */
    const bool rwf_try = rwf_ride && rwf_rows_now > 0 && hold_prefill && !bypass && !tlr_used && !preempted_here &&
                         !plan_.e.empty() && !waiting_.empty() && !free_cards_.empty() &&
                         (int64_t)running_.size() < cfg_.max_seqs && (int64_t)plan_.e.size() < cfg_.max_seqs;
    bool rwf_asked = false;
    if (rwf_ride && !rwf_try) ++rwf_n_[5];   /* decided, but the step changed under it (a TLR rider, a preemption, no room) */
    /* lever CBH (fn4 sched_cb_hold_ms): on a step that would ask the queue, a co-batch hold may keep it from asking (cbh_decide);
     * once it ends the walk below runs as without the switch. Off with no hold standing: not entered. */
    bool cb_held = false;
    if (!preempted_here && (!hold_prefill || bypass) && (cbh_ms_ > 0 || cbh_on_)) {
        const int64_t now = cbh_now();
        const int d = waiting_.empty() ? (int)kCbhNone : cbh_decide(now);
        if (d == kCbhHold) { cbh_hold(now); cb_held = true; }
        else cbh_release(d, now);
    }
    if (!preempted_here && !cb_held && (!hold_prefill || bypass || rwc_try || rwf_try) &&
        !((bi_chunk_ == 5 || bi6_lone) && !bi_lone_admit && !rwc_try && !rwf_try)) {
        /* `at` walks the queue and `took_` is what it admitted: a request whose media is not
         * encoded yet stays where it is and the one behind it is asked, so the queue is compacted
         * after the walk rather than cut at its front. */
        took_.clear();
        size_t at = 0;
        struct HnWalk {
            Scheduler* s; uint64_t t0;
            ~HnWalk() { if (s) s->hn_.walk_ms = (double)(hn_ns() - t0) / 1e6; }
        } hn_walk{ hn_on_ ? this : nullptr, hn_on_ ? hn_ns() : 0 };
        while (at < waiting_.size() &&
               (int64_t)plan_.e.size() < cfg_.max_seqs && (budget > 0 || noa_room() > 0)) {
            /* A step planned for one prefill holds that one (span_now_ above). */
            if (cfg_.prefill_span > 1 && span_now_ && !plan_.e.empty()) break;
            if (rwc_try && at > 0) break;   /* qamd lever RWC: the queue's first request, one attempt */
            if (rwf_try && rwf_asked) break;   /* qamd lever RWF: one attempt */
            if ((bi_chunk_ == 5 || bi6_lone) && !plan_.e.empty() && !rwc_try && !rwf_try) break;   /* fn4 BI 5 / 6: one admission, alone in its step */
            int32_t slot = waiting_[at];
            SchedReq& s = *reqs_[(size_t)slot];
            if (rwf_try && slot != rwf_slot) { ++at; continue; }   /* qamd lever RWF: only the request it decided for */
            /* lever DST: on a held step only a fresh request not turned away before is asked */
            if (bypass && (s.bypass_no || !s.req || s.req->embed || s.req->media ||
                           s.req->state == ReqState::Preempted)) { ++at; continue; }
            /* lever NOA: a displacement step admits only a starved request (the one it displaced the others for) */
            if (noa_disp_ && !s.noa_starved) { ++at; continue; }
            /* tp8 loop P44 (fn4 sched_srf 2): a waiting prompt not ahead of the chosen one keeps its place */
            if (srf_holds(s)) { ++at; continue; }
            /* qfn-on-ds lever SRB: a lone step that admits ahead asks the chosen prompt only (the rest keep their places) */
            if (srb_wslot_ >= 0 && slot != srb_wslot_) { ++at; continue; }
            /* tp8 loop D55b (RADIANCE_SCHED_PUB_HOLD_MS): a running sibling is computing this prompt's head -- wait for it */
            if (pub_hold_us_ > 0 && pub_holds(s)) {
                if (!s.pub_held) { s.pub_held = true; ++pub_hold_n_; }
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
            if (s.req->media && !media_ready(s)) { ++at; continue; }
            /* Leave one share for the next queued request when there is one and a slot for it
             * (busy_cap). Embed inputs are whole-or-nothing, so a share could only turn their
             * admission into a refusal. */
            const int64_t areserve =
                share_step && !s.req->embed && at + 1 < waiting_.size() &&
                (int64_t)plan_.e.size() + 1 < cfg_.max_seqs && free_cards_.size() > 1
                    ? share_tok : 0;
            /* fn4 preempt_keep: a kept request rejoins at its own position once the pool holds its next verify; it waits
             * as a preempted request does (an overdue one holds the queue behind it) */
            bool kfit = s.keep_whole >= 0 && preempted_can_prefill(s);
            /* Qwen loop round 59 (FINDINGS TEST note 08:20, QUEUE Q118): an OVERDUE kept request the pool cannot take reclaims
             * as admit_one does for an overdue preempted one -- the cache's entries, LRU first (its own chain is the newest:
             * preempted_can_prefill's lookup just touched it). Before, the walk stopped at it with no reclaim, the step's overdue
             * reclaim above stopped as soon as ANY overdue waiter fitted (a kept request behind it), and an engine with nothing
             * running never stepped again (gpu02 kow30: S3 kept at 173,741 tokens, its chain trimmed away, 0 running / 2
             * waiting for 7 min 54 s). Where the pool is idle and it still does not fit, waiting changes nothing: the keep goes
             * (a recompute, as rejoin_kept's own fallback) and admit_one below decides as for any preempted request (its own
             * reclaim; failed where the empty pool cannot hold it). RADIANCE_SCHED_KEEP_RECLAIM=0: the walk as before. */
            if (s.keep_whole >= 0 && !kfit && kr_on_ && preempt_wait_overdue(s)) {
                int rounds = 0;
                while (!kfit && rounds < kEvictRounds && cfg_.prefix_cache && pc_ && pc_evict(kEvPreWait, kEvictBlocks) > 0) {
                    ++rounds;
                    kfit = preempted_can_prefill(s);
                }
                if (rounds > 0) ++kr_n_[0];
                if (!kfit && pool_idle() && plan_.e.empty()) {
                    RAD_WARN("fn4 preempt_keep: request %llu cannot rejoin on an idle pool (kept at %lld tokens, %lld of them "
                             "whole; the pool cannot take its next verify after %d evict rounds): recomputed",
                             (unsigned long long)s.req->id, (long long)s.req->n_computed, (long long)s.keep_whole, rounds);
                    ++pk_n_[2];
                    ++kr_n_[1];
                    unkeep(s);
                }
            }
            if (s.keep_whole >= 0) {
                if (!kfit) {
                    if (preempt_wait_overdue(s)) break;
                    ++at;
                    continue;
                }
                const int kr = rejoin_kept(s);
                if (kr > 0) {
                    took_.push_back(at);   /* into running_ below; it decodes from the next step */
                    ++at;
                    continue;
                }
                if (kr == 0) {             /* its blocks are coming back: wait as a preempted request does */
                    if (preempt_wait_overdue(s)) break;
                    ++at;
                    continue;
                }
                /* the cache lost its blocks: an ordinary preempted request now (n_computed 0), admitted below */
            }
            /* qfn-on-ds Q18: a step that already carries a prefill sequence admits nobody (the queue keeps its order) */
            if (bi_pf_full()) break;
            admit_full_ = 0;
            admit_next_step_ = false;
            rwc_admit_ = rwc_try || rwf_try;
            const int as = rwc_try ? admit_one(s, budget, 0, rwc_rows)
                         : rwf_try ? admit_one(s, budget, 0, rwf_rows_now)
                                   : admit_one(s, budget, bypass ? 0 : areserve, bypass ? bypass_now_ : 0);
            rwc_admit_ = false;
            if (rwf_try) {   /* qamd lever RWF: a ride, or the request takes its lone step next (history found here, not one piece, blocks) */
                rwf_asked = true;
                if (as == RAD_OK) {
                    ++rwf_n_[0];
                    if (rwf_n_[0] == 1) rwf_log(-1);
                    static const bool log_steps = std::getenv("RADIANCE_LOG_STEPS") != nullptr;
                    if (log_steps)
                        RAD_INFO("fn4 sched_bi_rwf %d (qamd lever RWF): ride %lld -- request %llu, %lld rows from 0, beside %lld decode "
                                 "rows of %zu sequences", fn4::sched_bi_rwf(), (long long)rwf_n_[0], (unsigned long long)s.req->id,
                                 (long long)s.sched_tokens, (long long)plan_.n_tok, plan_.e.size());
                } else {
                    ++rwf_n_[6];
                    s.rwc_no = true;   /* its lone step next, never another try */
                    static const bool log_refused = std::getenv("RADIANCE_LOG_STEPS") != nullptr;
                    if (log_refused)
                        RAD_INFO("fn4 sched_bi_rwf %d (qamd lever RWF): refused %lld -- request %llu at the admission (%d: history found "
                                 "there, not one piece, no room or blocks); its lone step next", fn4::sched_bi_rwf(),
                                 (long long)rwf_n_[6], (unsigned long long)s.req->id, as);
                }
            }
            if (rwc_try) {   /* qamd lever RWC: a ride, or the request waits for its lone step (history > 0, not one piece, blocks) */
                if (as == RAD_OK) {
                    ++rwc_n_[0];
                    if (rwc_kind == 2) ++rwc_n_[3];
                    else if (rwc_kind == 3) ++rwc_n_[2];
                    if (rwc_n_[0] == 1) rwc_log(-1);
                } else {
                    ++rwc_n_[5];
                    s.rwc_no = true;   /* its lone step next, never another try (no turn after turn waiting for it) */
                }
            }
            if (hn_on_) ++hn_.asked;
            /* tp8 loop P44: the KV valve for a chosen waiting prompt the pool cannot take now (it chooses nobody until admitted) */
            if (as == RAD_OK) s.srf_kv = false;
            else if (as == kAdmitWait && srf_on_ && slot == srf_wslot_) s.srf_kv = true;
            /* qfn-on-ds lever SRB: the pool refused the chosen prompt -- the next choices pass it over for a while */
            if (as != RAD_OK && srb_wslot_ >= 0 && slot == srb_wslot_ && !rwf_try) {   /* RWF: rwc_no, its lone step next */
                s.srb_refused_us = srb_clock_ ? srb_clock_() : mono_us();
                ++srb_n_[kSrbRefused];
            }
            /* lever DST: a request the bypass does not take keeps its place for the next ordinary admission, and the
             * walk asks the one behind it */
            if (bypass && as != RAD_OK) { ++at; continue; }
            if (bypass) ++n_bypassed_;
            /* A preempted request waiting for its whole-recompute gate lets the next one be asked;
             * an overdue one does not. The room the overdue path made this step is for it, and a
             * request queued behind it would take that room back: a victim just forced off for it,
             * its prompt published, needs almost nothing to come back, and under KV pressure the
             * same victim was forced off and re-admitted 26 times in 16 s while the overdue request
             * waited. */
            if (as == kAdmitWait) {
                if (s.req->state == ReqState::Preempted && preempt_wait_overdue(s)) break;
                /* qfn-on-ds Q92 lever AGR bit 2: a FRESH prompt's kAdmitWait is the room gate's (admit_one); the room the
                 * pool lacks for it is not asked again for every request behind it, and none of them takes the room it
                 * waits for (first come, first seated, as vLLM's waiting queue) */
                if ((agr_ & 2) && s.req->state != ReqState::Preempted) {
                    ++agr_n_[1];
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
            if (as < 0) break;                     /* head of line: do not admit behind it */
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
        if (rwf_try && !rwf_asked) ++rwf_n_[5];   /* qamd lever RWF: the walk never asked it (a hold, a closed request) */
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
        if (grown > had && kv_->ensure_from(r.id, r.n_computed + grown, r.n_computed) >= 0) {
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
    /* qwen-amd lane L3 lever QRD-B: a pure decode step in the indexer-balanced order (qrdb_apply), the entry indices rewritten */
    if (!lanes_ && qrdb_apply(plan_, &qrdb_steps_, &qrdb_moved_))
        for (size_t i = 0; i < plan_.e.size(); ++i) {
            StepEntry& e = plan_.e[i];
            if (e.slot >= 0 && (size_t)e.slot < reqs_.size()) reqs_[(size_t)e.slot]->entry = (int32_t)i;
        }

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
    if (lanes_) lane_split_own();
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
    sc_open_plan(sc_cur_, plan_, step_start_);   /* AGX-CLEAN-1203 (fn4 step_cls; nothing at 0) */
    const RadBatch* b = lost_restore ? nullptr : builder_.build(plan_, *kv_, step_);
    if (!b) {
        sc_cancel(*sc_trk_, sc_cur_);   /* AGX-CLEAN-1203: nothing ran */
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
int64_t Scheduler::step_ctx_tokens() {
    /* Lever DDC (draft.h's context buckets): the deepest context of the step, over the same rows
     * draft_cycle counts (a sequence past its prompt, ready to decode). 0 with the buckets off. */
    if (!draft_.ctx_on()) return 0;
    int64_t top = 0;
    for (int32_t slot : running_) {
        SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req || !s.running) continue;
        const Request& r = *s.req;
        if (r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < s.seq_len()) continue;
        const int64_t len = s.seq_len();
        if (len > top) top = len;
    }
    return top;
}

void Scheduler::draft_cycle() {
    if (!draft_.adaptive()) {
        /* QFN-TP4 DLH (draft.h fixed_cycle): the held cap under the fixed window, by the opening step's decode rows
         * (counted as below) */
        int n_rows = 0;
        if (draft_.fixed_hold_wanted())
            for (int32_t slot : running_) {
                SchedReq& s = *reqs_[(size_t)slot];
                if (!s.req || !s.running) continue;
                const Request& r = *s.req;
                if (r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < s.seq_len()) continue;
                ++n_rows;
            }
        /* lever DLM: the mask of counts when set (0: DLH's threshold); lever DLT (Qwen loop round 74): a third depth from more rows */
        const int64_t d2_before = draft_.dcap2_cycles();
        draft_.fixed_cycle(n_rows, fn4::draft_dmask(), fn4::draft_dcap2(), step_ctx_tokens());
        if (draft_.dcap2_cycles() > d2_before && (draft_.dcap2_cycles() == 1 || draft_.dcap2_cycles() % 4096 == 0))
            RAD_INFO("fn4 draft_dcap2 %d (lever DLT): %lld cycles drafted depth %d from %d decode rows (this one: %d rows; DLH's hold "
                     "depth %d from %d rows below it)", fn4::draft_dcap2(), (long long)draft_.dcap2_cycles(),
                     fn4::draft_dcap2() / 100, fn4::draft_dcap2() % 100, n_rows, draft_.dcap(), draft_.dcap_n() - 100);
        return;
    }
    draft_.fixed_cycle(0);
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
    (void)draft_.plan_step(draft_est_.data(), (int)draft_est_.size(), n_rows, step_ctx_tokens());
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

/* lever AHA: a running sequence past its prompt (it decodes) that the in-flight step does not carry */
bool Scheduler::ahead_leaves_out() const {
    aha_mark_.assign(reqs_.size(), 0);
    for (const StepEntry& e : plan_.e)
        if (e.slot >= 0 && (size_t)e.slot < aha_mark_.size()) aha_mark_[(size_t)e.slot] = 1;
    for (int32_t slot : running_) {
        if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) continue;
        const SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req || !s.running || s.req->state != ReqState::Running || s.lent > 0) continue;
        const Request& r = *s.req;
        if (r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < s.seq_len()) continue;   /* a prefill */
        if (!aha_mark_[(size_t)slot]) return true;
    }
    return false;
}

/* ------------------------------------------------------------------ lever NCA: a newcomer's first piece ahead */
/* Why a newcomer's first piece was not issued ahead (nca_n_[1 + why]; scheduler.h nca_ahead_locked). */
static constexpr int kNcaNoForm = 0;     /* not BI chunking 5 alone: lanes, srf, KPC, the interleave, PSK, the co-batch hold */
static constexpr int kNcaNoTurn = 1;     /* the next step is the decode rows' turn (a lone step ran last) */
static constexpr int kNcaNoStep = 2;     /* the step in flight carries a piece that produces no token */
static constexpr int kNcaNoPrefill = 3;  /* a running prompt is mid-prefill after the step in flight (its piece goes first) */
static constexpr int kNcaNoRoom = 4;     /* no free card or max_seqs running: only the commit can make room */
static constexpr int kNcaNoQueue = 5;    /* a preempted / kept / media / embedding / held / over-long request in front */
static constexpr int kNcaNoAdmit = 6;    /* admit_one refused it before the commit (the walk after it asks again) */
static constexpr int kNcaNoEvict = 7;    /* ... where it would have evicted from the prefix cache (bit 4 unset) */
static constexpr int kNcaNoBuild = 8;    /* a restore slot lost, or the batch could not be staged: given back */

const RadBatch* Scheduler::nca_no(int why) {
    ++nca_n_[1 + why];
    return nullptr;
}

const RadBatch* Scheduler::nca_ahead_locked() {
    const int sw = fn4::sched_ahead_all();
    /* The step step() plans after the commit is BI chunking 5's lone admission only on one lane, with today's queue rules. */
    if (lanes_ || bi_chunk_ != 5 || fn4::sched_bi_chunk() != 5 || srf_on_ || fn4::sched_srf() > 0 ||
        fn4::sched_bi_kpiece() > 1 || il_now_ != 0 || interleave_left_ > 0 || psk_mode_ > 0 || cbh_on_)
        return nca_no(kNcaNoForm);   /* (a held chunk is a running prompt mid-prefill: kNcaNoPrefill below) */
    if (bi_lone_last_) return nca_no(kNcaNoTurn);
    for (const StepEntry& e : plan_.e)
        if (!e.produces_token || e.home >= 0) return nca_no(kNcaNoStep);
    /* After the commit: a running prompt mid-prefill takes BI5's lone step first (or SRB weighs it); one whose LAST piece the
     * step in flight carries decodes by then. any_dec: what step() reads as decoding there. */
    bool any_dec = false;
    for (int32_t sl : running_) {
        const SchedReq& q = *reqs_[(size_t)sl];
        if (!q.req || !q.running) continue;
        const Request& rr = *q.req;
        const bool pf = rr.n_computed < (int64_t)rr.prompt.size() || rr.n_computed + 1 < q.seq_len();
        const bool last_in_flight = pf && q.entry >= 0 && (size_t)q.entry < plan_.e.size() &&
                                    plan_.e[(size_t)q.entry].slot == sl && plan_.e[(size_t)q.entry].produces_token;
        if (pf && !last_in_flight) return nca_no(kNcaNoPrefill);
        any_dec = true;
    }
    /* The commit only ever adds room (a request that finishes); with none now, step() decides after it. */
    if (free_cards_.empty() || (int64_t)running_.size() >= cfg_.max_seqs) return nca_no(kNcaNoRoom);
    /* step()'s walk treats these otherwise (the overdue reclaim, media first, a keep's rejoin): its own plan after the commit */
    for (int32_t w : waiting_) {
        const SchedReq& ws = *reqs_[(size_t)w];
        if (!ws.req || ws.req->media || (ws.req->state == ReqState::Preempted && preempt_wait_overdue(ws)))
            return nca_no(kNcaNoQueue);
    }
    {
        const SchedReq& h = *reqs_[(size_t)waiting_[0]];
        if (h.req->embed || h.keep_whole >= 0 || h.req->state == ReqState::Preempted || h.req->token_scores || h.req->score)
            return nca_no(kNcaNoQueue);
    }

    /* The switches step() reads at its top, as it reads them (a POST lands at a step release). */
    tail_grid_sw_ = fn4::sched_tail_grid();
    tail_inner_sw_ = tail_inner_ok_ ? fn4::sched_tail_inner() : 0;
    noa_mode_ = fn4::sched_noa();
    /* BI5's choice (step() with no running prefill left, an admission possible, not the turn): SRB's, else the queue's head */
    srb_wslot_ = -1;
    int32_t lone_slot = -1;
    if (const int srb = fn4::sched_bi_srpt(); srb > 0) srb_choose(true, srb, lone_slot, /*ahead=*/true);
    if (lone_slot >= 0) return nca_no(kNcaNoPrefill);
    const int32_t slot = srb_wslot_ >= 0 ? srb_wslot_ : waiting_[0];
    size_t at = 0;
    while (at < waiting_.size() && waiting_[at] != slot) ++at;
    if (at >= waiting_.size()) return nca_no(kNcaNoQueue);
    SchedReq& s = *reqs_[(size_t)slot];
    if (!s.req || s.req->embed || s.keep_whole >= 0 || s.req->state == ReqState::Preempted || s.req->token_scores ||
        s.req->score || (pub_hold_us_ > 0 && pub_holds(s)) ||
        (ctx_limit_ > 0 && (s.seq_len() > ctx_limit_ || s.seq_len() == ctx_limit_)))
        return nca_no(kNcaNoQueue);
    Request& r = *s.req;
    const int64_t plen = (int64_t)r.prompt.size();
    const bool keep_span = span_now_;
    span_now_ = cfg_.prefill_span > 1 && (span_min_ == 0 || plen >= span_min_);
    int64_t budget = span_now_ ? cfg_.max_tok : geo_.shared_tok;
    /* the walk's share for the next queued request (busy_cap), as step() computes it on an empty plan */
    const bool share_step = cfg_.busy_prefill_chunk != 0;
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    const int64_t share_tok = std::max<int64_t>(Q, budget / 8 / Q * Q);
    const int64_t areserve = share_step && at + 1 < waiting_.size() && 1 < cfg_.max_seqs && free_cards_.size() > 1
                                 ? share_tok : 0;
    admit_full_ = 0;
    admit_next_step_ = false;
    const bool restore_waited = s.restore_waited;
    const int64_t blocked0 = nca_evict_blocked_;
    nca_noevict_ = (sw & 4) == 0;
    const int as = admit_one(s, budget, areserve, 0);
    nca_noevict_ = false;
    if (as == RAD_OK) s.srf_kv = false;   /* as the walk's (tp8 loop P44's valve) */
    if (as != RAD_OK) {
        /* step() asks it again after the commit, as if this attempt had not been made (a restore declined for the releases
         * the commit makes waits there as it would have) */
        s.restore_waited = restore_waited;
        admit_next_step_ = false;
        span_now_ = keep_span;
        return nca_no(nca_evict_blocked_ > blocked0 ? kNcaNoEvict : kNcaNoAdmit);
    }

    /* The entry step()'s walk pushes for it. */
    plan_next_.reset();
    plan_next_.spec_is_tree = tree_;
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
    e.cr_replay = r.cr_end > r.n_computed;
    e.produces_token = (r.n_computed + s.sched_tokens >= s.seq_len());
    e.ckpt_restore = s.ckpt_src;
    s.ckpt_src = -1;
    if (s.pending_ckpt > 0) reserve_ckpt(e, r, s.pending_ckpt, (int32_t)(s.pending_ckpt - r.n_computed - 1));
    budget -= s.sched_tokens;
    /* the capped chunk grows back into the budget nothing else took, as step()'s hand-back does */
    if (admit_full_ > s.sched_tokens) {
        const int64_t had = e.n_tokens;
        int64_t limit = std::min(admit_full_, had + budget);
        if (cfg_.busy_prefill_chunk > 0) limit = std::min(limit, std::max(had, cfg_.busy_prefill_chunk));
        int64_t ckpt = -1;
        const int64_t grown = e.ckpt_slot < 0 && limit > had
            ? plan_chunk(r.n_computed, chunk_end(r, s.seq_len()), limit, &ckpt, r.checkpoint_at, &r)
            : had;
        psk_ckpt(s, s.seq_len(), &ckpt);
        if (grown > had && kv_->ensure_from(r.id, r.n_computed + grown, r.n_computed) >= 0) {
            e.n_tokens = (int32_t)grown;
            e.produces_token = (r.n_computed + grown >= s.seq_len());
            if (ckpt > 0) reserve_ckpt(e, r, ckpt, (int32_t)(ckpt - r.n_computed - 1));
            s.sched_tokens = (int32_t)grown;
        }
        if (e.n_tokens < admit_full_) ++m_.prefill_chunks_capped;
    }
    span_now_ = keep_span;
    plan_next_.e.push_back(e);
    plan_next_.n_tok = e.n_tokens;
    plan_next_.phase = RAD_PHASE_PREFILL;
    plan_next_.n_seq_decode = 0;
    plan_next_.n_tok_decode = 0;
    {
        StepEntry& pe = plan_next_.e[0];
        pe.dev_tok = (int32_t)(pe.n_tokens - 1);
        pe.dev_out = pe.produces_token ? 0 : -1;
        pe.dev_aux = fal_eos_bit && pe.req && pe.req->ignore_eos ? (int32_t)kAdvAuxKeepEos : 0;
    }
    /* Into running_ (BI5's lone admission: it is the step's only entry), out of the queue in its order. */
    queue_insert(running_, slot);
    waiting_.erase(waiting_.begin() + (ptrdiff_t)at);
    /* What step() would leave after planning this lone step: BI5's alternation, its step counts. */
    bi_lone_run_ = 1;
    bi_lone_last_ = any_dec;
    ++cbh_n_[9];
    ++m_.steps_prefill;
    ++noa_n_[6];
    /* step()'s restore check (a slot the store gave back) and its build, given back the same way on a failure */
    const StepEntry& pe = plan_next_.e[0];
    const bool lost = pe.ckpt_restore >= 0 && !kv_->checkpoint_held(pe.ckpt_restore);
    if (lost)
        RAD_ERR("sequence %llu was to resume from checkpoint slot %d, which the store no longer holds; its hit is given back "
                "and its prompt prefilled again (lever NCA)", (unsigned long long)pe.seq, (int)pe.ckpt_restore);
    /* AGX-CLEAN-1203: the piece's class record opens at its issue, inside the step in flight (its time runs from here) */
    sc_open_plan(sc_next_, plan_next_, std::chrono::steady_clock::now());
    const RadBatch* b = lost ? nullptr : builder_.build(plan_next_, *kv_, step_);
    if (!b) {
        sc_cancel(*sc_trk_, sc_next_);   /* AGX-CLEAN-1203: given back, nothing ran */
        /* as step()'s failed staging: nothing ran; a restore's hit is given back and the request queued again, any other
         * stays running and the next step() plans the same chunk on the KV it holds */
        s.entry_next = -1;
        if (pe.ckpt_restore >= 0) {
            undo_hit(s);
            s.running = false;
            r.state = ReqState::Waiting;
            queue_erase(running_, slot);
            queue_insert(waiting_, slot);
        }
        plan_next_.reset();
        return nca_no(kNcaNoBuild);
    }
    s.entry_next = 0;
    /* the decode rows are not carried ahead: their reservations go as on a step_next that declines */
    for (const StepEntry& de : plan_.e)
        if (de.slot >= 0 && (size_t)de.slot < reqs_.size() && reqs_[(size_t)de.slot]) {
            reqs_[(size_t)de.slot]->draft_next = 0;
            reqs_[(size_t)de.slot]->cap_cut_next = false;
        }
    next_open_ = true;
    nca_next_ = true;
    next_numbered_ = n_lanes_ > 1;
    if (next_numbered_) ++step_;
    ++nca_n_[0];
    if (nca_n_[0] == 1 || nca_n_[0] - nca_logged_ >= 1000) {
        nca_logged_ = nca_n_[0];
        RAD_INFO("fn4 sched_ahead_all %d (lever NCA): %lld newcomers' first pieces issued ahead behind the step in flight; "
                 "declined: form %lld, turn %lld, no-token step %lld, prefill %lld, room %lld, queue %lld, admit %lld, evict "
                 "%lld, build %lld", sw, (long long)nca_n_[0], (long long)nca_n_[1], (long long)nca_n_[2],
                 (long long)nca_n_[3], (long long)nca_n_[4], (long long)nca_n_[5], (long long)nca_n_[6], (long long)nca_n_[7],
                 (long long)nca_n_[8], (long long)nca_n_[9]);
    }
    return b;
}

const RadBatch* Scheduler::step_next_locked() {
    if (!step_open_ || next_open_ || plan_.e.empty()) return nullptr;
    /* An admission is a decision about the pool and the queue that the full step makes -- unless lever CBH holds every
     * waiting request at this step (cbh_decide): the step issued ahead then runs as with nothing waiting, and the full step
     * planned once the hold ends asks the queue. */
    bool cbh_ahead = false;
    int64_t cbh_t = 0;
    if (!waiting_.empty()) {
        /* lever NCA (fn4 sched_ahead_all bit 2): the step step() would plan after the commit -- a newcomer's first lone
         * piece -- planned now and issued behind this one; unset (or declined) = today's rule */
        if (cbh_ms_ <= 0 && nca_capable_ && (fn4::sched_ahead_all() & 2)) return nca_ahead_locked();
        if (cbh_ms_ <= 0) return nullptr;
        cbh_t = cbh_now();
        if (cbh_decide(cbh_t) != kCbhHold) return nullptr;
        cbh_ahead = true;
    }
    /* Once the hold is spent, the held chunk goes into the next full step rather than waiting
     * behind decode steps issued ahead. */
    if (held_prefill_ > 0 && interleave_left_ == 0) return nullptr;
    /* fn4 BI chunking 6: a lone step holds one request and leaves every other running sequence out; a step issued
     * ahead of it would carry on with that one alone (F2 15.11.: 150-170 single-sequence steps after each lone step at
     * 32 requests). A request waiting for its lone step needs the full step too. */
    if ((bi_chunk_ == 6 || bi6_open()) && (bi6_plan_lone_ || bi6_wait_)) return nullptr;
    /* Before the loop below, which reserves the next step's KV. */
    if (ends_every_request()) return nullptr;
    /* qfn-on-ds lever AHA (fn4 sched_ahead_all, Qwen loop round 59, QUEUE Q119): the step issued ahead carries the in-flight
     * step's sequences only, so a DECODING sequence that step left out stays out for as long as steps are issued ahead --
     * BI chunking 5's lone step for a request's last piece (it produces a token) is followed by that request's decode ALONE,
     * step after step, while every other decoder waits (agx21: 105 runs after the same slot's lone piece, 6,804 one-sequence
     * steps, 82 s of 1,730; agx20 166 runs, 150 s; the longest 1,487 steps). With the switch such a step is planned in full
     * (the decode rows' turn takes every decoder). */
    if ((fn4::sched_ahead_all() & 1) && ahead_leaves_out()) {   /* bit 1 (lever NCA took bits 2 / 4) */
        if (aha_n_++ % 4096 == 0)
            RAD_INFO("fn4 sched_ahead_all: the step in flight leaves a decoding sequence out -- the next one planned in full "
                     "instead of issued ahead (%lld so far)", (long long)aha_n_);
        return nullptr;
    }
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
    /* Lever CAP48: the step issued ahead held to the cap in force now (cap_rows; its KV was reserved above for the drafter's
     * count, as a rejected draft's is). qfn-on-ds round 2 (xeon s1-cap, 20.11.): the switch is read here too -- read only in
     * step(), a POSTed value waited for the next full step, and a steady decode stretch is issued ahead step after step
     * (xeon TP2 c24: sched_row_cap 64 POSTed, 69 of 71 steps of the next 25 s still at 96 rows; 0 POSTed, 90 of 90 still
     * at 64). Trimming only lowers a reserved window, so a value that changed since the step before is safe either way. */
    cap_now_ = fn4::sched_row_cap();
    cap_seq_note(cfg_.max_seqs);
    (void)cap_rows(plan_next_, /*ahead=*/true);
    /* qwen-amd lane L3 lever QRD-B: the step issued ahead in the indexer-balanced order too (entry_next is assigned below) */
    if (!lanes_) (void)qrdb_apply(plan_next_, &qrdb_steps_, &qrdb_moved_);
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

void Scheduler::promote_next() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!next_open_) return;
    /* The other place a cycle opens: the step issued ahead becomes current without step(). Its
     * proposals were counted under the last cycle's D; the next ones are drafted under this one. */
    draft_cycle();
    std::swap(plan_, plan_next_);
    plan_next_.reset();
    /* lever NCA: a newcomer's lone piece, planned as step() plans it (its entry, counts and request state were set then):
     * open it as step() leaves its step -- no decode-step counts, no draft window */
    if (nca_next_) {
        nca_next_ = false;
        bi6_plan_lone_ = false;
        step_prefill_tok_ = 0;
        step_decode_tok_  = 0;
        for (size_t i = 0; i < plan_.e.size(); ++i) {
            SchedReq& s = *reqs_[(size_t)plan_.e[i].slot];
            s.entry      = (int32_t)i;
            s.entry_next = -1;
            s.sched_tokens = plan_.e[i].n_tokens;
        }
        step_start_ = std::chrono::steady_clock::now();
        /* AGX-CLEAN-1203: the piece's record (opened at its issue) is the step in flight's now */
        sc_cancel(*sc_trk_, sc_cur_);
        sc_cur_ = sc_next_;
        sc_next_.on = false;
        if (!next_numbered_) ++step_;
        next_numbered_ = false;
        step_open_ = true;
        next_open_ = false;
        return;
    }
    bi6_plan_lone_ = false;   /* a step issued ahead is never a lone step */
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
    sc_open_plan(sc_cur_, plan_, step_start_);   /* AGX-CLEAN-1203 (fn4 step_cls; nothing at 0) */
    if (!next_numbered_) ++step_;
    next_numbered_ = false;
    step_open_ = true;
    next_open_ = false;
}

/* ------------------------------------------------------------------ AGX-CLEAN-1203: step classes (stepcls.h) */
/* Opens `s` for the step `p` describes, at `at` (the clock step_start_ uses), when fn4 step_cls is on; a record still open (a step
 * that was never finished: the scheduler tests drive commit() alone) leaves the in-flight counts first. Under mu_. */
void Scheduler::sc_open_plan(ScStep& s, const StepPlan& p, std::chrono::steady_clock::time_point at) {
    sc_cancel(*sc_trk_, s);
    if (fn4::step_cls() <= 0) return;
    int64_t rows_dec = 0, rows_pf = 0, seqs_dec = 0;
    for (const StepEntry& e : p.e) {
        if (e.is_prefill) rows_pf += e.n_tokens;
        else { rows_dec += e.n_tokens; ++seqs_dec; }
    }
    const int kind = rows_pf > 0 && seqs_dec > 0 ? 1 : rows_pf > 0 ? 2 : 0;
    sc_open(*sc_trk_, s, kind, rows_dec, rows_pf, seqs_dec,
            (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(at.time_since_epoch()).count());
}

void Scheduler::note_step_cross(int64_t xwait_ns, int64_t held_ns) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!sc_cur_.on) return;
    sc_cur_.xwait_ns += std::max<int64_t>(0, xwait_ns);
    sc_cur_.held_ns += std::max<int64_t>(0, held_ns);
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
            /* On a tree step the accepted drafts are the path's nodes, in path order. */
            const int32_t* path = res.path ? res.path + (size_t)i * RAD_SCHED_MAX_SPEC : nullptr;
            for (int32_t j = 0; j < a; ++j) {
                const int32_t d = path ? path[j] - 1 : j;
                emit(d >= 0 && d < e.n_spec ? s.draft[d] : s.draft[j], j);
            }
            if (res.token) emit(res.token[i], a);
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
            step_decode_tok_ += 1 + a;

            if (e.n_spec > 0) {
                draft_.observe(e.n_spec, a);
                if (!e.ngram) vba_observe(s, e.n_spec, a);   /* IDEAS lever VBA's estimate (harmless off) */
                else s.vba_cpn = 0;                            /* lever VCF form 3: no head scores for a lookup proposal */
                if (e.ngram) { acc_look_d_ += e.n_spec; acc_look_a_ += a; }
                else         { acc_head_d_ += e.n_spec; acc_head_a_ += a; }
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
        if (xh_.on()) xh_flush(s, false);   /* IDEAS lever XCH */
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
    if (sc_cur_.on) {   /* AGX-CLEAN-1203: the step's class, its host time from its open (a piece issued ahead: its issue) */
        /* the engine waited for the card iff the step sampled a row (collect_step: no rows, no sync) */
        bool waited = false;
        for (const StepEntry& e : plan_.e)
            if (e.produces_token) { waited = true; break; }
        const int c = sc_close(*sc_trk_, sc_cur_, waited);
        const int64_t end_ns = (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(step_end.time_since_epoch()).count();
        if (!waited && sc_cur_.kind == 2) {
            ++m_.sc_pf_unwaited;
            m_.sc_pf_unwaited_ns += std::max<int64_t>(0, end_ns - sc_cur_.t0_ns);
            m_.sc_pf_unwaited_rows += sc_cur_.rows_pf;
        }
        ++m_.sc_steps[c];
        m_.sc_ns[c] += std::max<int64_t>(0, end_ns - sc_cur_.t0_ns);
        m_.sc_rows_dec[c] += sc_cur_.rows_dec;
        m_.sc_rows_pf[c] += sc_cur_.rows_pf;
        m_.sc_seqs_dec[c] += sc_cur_.seqs_dec;
        m_.sc_tok[c] += step_decode_tok_;
        m_.sc_xwait_ns[c] += sc_cur_.xwait_ns;
        m_.sc_held_ns[c] += sc_cur_.held_ns;
    }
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
    /* qamd lever RWC: the ride model's samples (BI5 lone steps of a last piece, ride steps, decode-only steps) */
    if (wall > 0 && bi_chunk_ == 5 && !lanes_ && fn4::sched_bi_rwc() > 0) rwc_sample_locked(wall * 1e3);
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
        /* qfn-on-ds lever BGL: a piece another lane lent this one (a newcomer the BG lane runs whole) owes its history here --
         * this step holds its rows' hidden states -- and drafts from its first token; its SchedReq is its home's */
        SchedReq* sh = e.home >= 0 ? home_req(e.home, e.seq) : nullptr;
        if (e.home >= 0 && !sh) continue;
        if (!sh && (e.slot < 0 || (size_t)e.slot >= reqs_.size())) continue;
        SchedReq& s = sh ? *sh : *reqs_[(size_t)e.slot];
        if (!s.req || s.req->state != ReqState::Running || (!s.running && !sh)) continue;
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
        m.home       = e.home;   /* qfn-on-ds lever BGL */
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
        e.home     = m.home;   /* qfn-on-ds lever BGL: a lent entry's history / rounds, its request in the home's table */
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
        /* qfn-on-ds lever BGL: a lent entry's watermark is its home's */
        SchedReq* sh = m.home >= 0 ? home_req(m.home, m.seq) : nullptr;
        if (m.home >= 0 && !sh) continue;
        if (!sh && (m.slot < 0 || (size_t)m.slot >= reqs_.size())) continue;
        SchedReq& s = sh ? *sh : *reqs_[(size_t)m.slot];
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
const Request* Scheduler::serial_req(const SerialSeq& m) const {
    if (m.home >= 0) {   /* qfn-on-ds lever BGL: a lent entry's request lives in its home lane */
        const SchedReq* s = home_req(m.home, m.seq);
        return s && s->req && s->req->id == m.seq ? s->req.get() : nullptr;
    }
    return live_req(m.slot, m.seq);
}
SchedReq* Scheduler::home_req(int home, uint64_t seq) const {
    if (!lanes_ || home < 0 || home == lane_) return nullptr;
    const Scheduler* h = lanes_->lane(home);
    if (!h) return nullptr;
    const auto it = h->by_id_.find(seq);
    if (it == h->by_id_.end() || (size_t)it->second >= h->reqs_.size()) return nullptr;
    return h->reqs_[(size_t)it->second].get();
}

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
    m.sc_on = fn4::step_cls();   /* AGX-CLEAN-1203 */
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
