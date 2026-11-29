/* scheduler.h -- continuous batching, chunked prefill, a priority queue and preemption by
 * recompute. One scheduler decision per step, producing one RadBatch (spec §7.1).
 *
 * Host time spent here is GPU idle time. The step path allocates nothing: its storage is sized at
 * max_tok / max_seqs, and allocation happens only on arrival and completion (HTTP threads).
 *
 * Unlike vLLM's scheduler it also owns:
 *   - Chunk boundaries. A prefill chunk splits at a linear-state checkpoint interval, so a
 *     checkpoint is always written instead of only when a step happens to end on a boundary.
 *     The cost is an occasional short chunk; the hit rate then depends on the workload, not on
 *     scheduling luck (§7.3).
 *   - Draft depth, controlled against measured acceptance (draft.h, §10).
 */
#pragma once
#include "batch.h"
#include "draft.h"
#include "lookup.h"
#include "metrics.h"
#include "ngram.h"

#include <chrono>
#include <climits>
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
#include <functional>
#endif
#include <algorithm>    /* tp8 loop P87: srb_sits_out */
#include <functional>   /* tp8 loop P87: srb_clock_ */
#include <memory>
#include <mutex>
#include <unordered_map>

namespace rad {

/* The scheduler's own per-request state. Request (rad_core.h) is shared across components and
 * frozen; state only the scheduler needs lives here. */
struct SchedReq {
    std::unique_ptr<Request> req;
    uint64_t arrival = 0;        /* monotonic; the tiebreak below priority. A preempted request
                                  * keeps it, so it re-enters ahead of later arrivals */
    int32_t  slot = -1;
    /* The card's index for this sequence: the StepSlot the advance reads and writes (advance.h),
     * and the sequence identity a batch carries. Not `slot`, which is taken on arrival and can
     * exceed the card's max_seqs StepSlots. Taken on admission from a pool of max_seqs and
     * returned with the sequence's KV (free_kv, preempt_back). */
    int32_t  card = -1;
    bool     running = false;
    /* Lever BI chunking 3 (Scheduler::bi_chunk_plan): the alone piece [bi_beg, bi_end) this request runs in two halves, and
     * the checkpoint its end carries; valid while bi_beg < n_computed < bi_end. */
    int64_t  bi_beg = 0, bi_end = 0, bi_ckpt = -1;
    /* Lever DST (sched_short_bypass): an admission on a held step turned this request away because its uncached rest is
     * longer than the bypass or not one alone piece; held steps do not ask it again (its next admission is an ordinary one). */
    bool     bypass_no = false;
    /* tp8 loop P86 (lever LBA, fn4 pp_long_bg + 128 x k): an LBA ask past a refused head found its uncached rest longer than 256 x k
     * rows or not one alone piece; LBA does not ask it again (its own flag: DST's bypass_no keeps DST's meaning) */
    bool     lba_no = false;
    /* sched_bypass_total: the bypass took this request; it runs its alone plan piece by piece (Scheduler::bypass_piece),
     * held steps included, until its prompt is done. */
    bool     bypass_run = false;
    /* Lever NOA (sched_noa): D's piece over the shared budget did not fit the step's max_tok room either (Scheduler::step);
     * the next step that may displaces every other running prefill for it. Cleared when it runs a piece. */
    bool     noa_starved = false;
    /* A displacement step skipped this running prefill's chunk: it is not displaced again before it ran its next one. */
    bool     noa_displaced = false;
    /* tp8 loop P44 (fn4 sched_srf): the KV valve -- the last plan that chose this prompt to run alone could not hold its chunk in
     * the pool (it yielded / waited): until it plans a chunk again it chooses nobody, so the prompts sitting out for it may run
     * (they hold KV this one cannot take from another lane; a pipeline lane preempts only its own). */
    bool     srf_kv = false;
    /* tp8 loop P87 (lever SRB on the pair, fn4 sched_bi_srpt): the rows this waiting prompt would prefill past the prefix cache's
     * probe (-1: not probed yet; once a request), when the rule first saw it wait for its next chunk (0: not waiting by the rule's
     * clock; a waiting one counts from its arrival) and when its admission as the rule's choice was last refused (0: never; not chosen
     * again for kSrbRefuseUs) */
    int64_t  srb_est = -1;
    int64_t  srb_since_us = 0;
    int64_t  srb_refused_us = 0;
    /* tp8 loop P94 (RADIANCE_SCHED_SRB_SEAT=1): the scheduler's KV free epoch + 1 when this waiting prompt was last found unseatable
     * (the room gate's count, or admit_one's kAdmitWait); 0 = none. The rule skips it until a sequence frees its KV (the epoch moves) or
     * kSrbSeatMaxUs pass. */
    uint64_t srb_seat_epoch = 0;

    /* Wall clock, for the live request table; `arrival` is a counter and cannot measure time. */
    int64_t  arrived_us = 0;
    int64_t  first_tok_us = 0;   /* 0 until the first output token: this request's TTFT */
    int64_t  admitted_us = 0;    /* 0 until the first admission: where the queue ends, so a
                                  * prefill rate can divide by the prefill alone. ttft covers
                                  * the wait for admission (GUIDE); this excludes it. */
    int64_t  preempted_us = 0;   /* when this state became Preempted; 0 otherwise. Bounds the
                                  * whole-recompute admission wait (--preempt-wait-ms). */

    /* The drafter's proposal for the next step, and the conv-window read cursor a rejection
     * moves rather than rolls back (§10). */
    int32_t  draft[RAD_SCHED_MAX_SPEC] = {};
    int32_t  n_draft = 0;
    int32_t  conv_cursor = 0;
    /* A tree drafter's parents for `draft` (StepEntry::draft_parent), valid while `draft_tree`;
     * a chain proposal (prompt lookup, or a chain drafter) clears it. */
    int32_t  draft_par[RAD_SCHED_MAX_SPEC] = {};
    bool     draft_tree = false;

    /* A serial drafter's valid history: positions [0, draft_filled) of the head's own layer hold
     * K and V for the sequence's real tokens. Only the head writes that layer, so before drafting
     * it runs a history pass over what the last step added. */
    int64_t  draft_filled = 0;

    /* The range [draft_lo, draft_hi) of a block drafter's own KV cache that holds real K and V.
     * The low end is non-zero when a prefix hit left the drafter's group uncached
     * (hit_holes_draft_); drafting then waits until the window has slid past it. */
    int64_t  draft_lo = 0;
    int64_t  draft_hi = 0;

    /* The depth-0 context skip (fn4 draft_ctxskip; Scheduler::ctx_keep): positions
     * [ctx_lo, ctx_lo + ctx_kept.size()) whose context rows were kept instead of passed, each as the
     * engine's ring step slot (high 16 bits) and its row in that step (low 16 bits). Refilled before
     * the head next runs (Scheduler::ctx_refill); dropped with the drafter's state. */
    std::vector<uint32_t> ctx_kept;
    int64_t  ctx_lo = 0;

    /* tp8 loop P57 (lever PRD, RADIANCE_SCHED_PREEMPT_REPLAY=1): the output a request had when it was preempted by recompute,
     * which it replays in DECODE form (Scheduler::prd_*): its prompt is prefilled again as a cold prompt, then each of these
     * tokens is computed as a decode verify row (the drafter's count filled with the known next tokens), nothing sent to the
     * client again. Request::output holds the replayed part rp_toks[0, rp_at) meanwhile; empty when not replaying. */
    std::vector<int32_t> rp_toks;
    int64_t  rp_at = 0;
    int64_t  rp_steps = 0, rp_diff = 0, rp_from_us = 0;   /* its replay's steps, the steps the card's verify disagreed, start */
    int64_t  rp_left() const { return (int64_t)rp_toks.size() - rp_at; }

    /* Clears all drafter state for the sequence in this slot, on admission and on preemption.
     * Slots are recycled, so anything not reset here leaks into an unrelated sequence: a stale
     * `draft_filled`, for one, empties the next prefill's history pass (hs = max(draft_filled,
     * ctx_len)), and the MTP head drafts against stale pool contents, making greedy output vary
     * per request with speculation on. */
    void drafter_reset() {
        n_draft      = 0;
        draft_next   = 0;
        cap_cut_next = false;
        conv_cursor  = 0;
        draft_filled = 0;
        draft_lo     = 0;
        draft_hi     = 0;
        conf_gen     = 0;
        ctx_kept.clear();
        ctx_lo       = 0;
    }
    /* The confidence gate's verify count for the proposal in flight (Scheduler::set_draft_conf),
     * valid while `conf_gen` is the scheduler's current one; `conf_rep`: it replaces the window's
     * stop (else the window caps it). */
    int32_t  conf_n = -1;
    uint32_t conf_gen = 0;
    bool     conf_rep = true;

    /* The adaptive draft window's estimate (--draft-window adaptive, draft.h). Not reset by
     * drafter_reset(): it describes the text, which preemption does not change. */
    DraftAdapt adapt;
    /* The proposal the step being planned carries came from prompt lookup (StepEntry::ngram). */
    bool       draft_ngram = false;
    /* Prompt lookup's index over prompt ++ output (ngram.h), built at the sequence's first lookup
     * and extended by each later one. It depends on the tokens alone, so preemption keeps it; it
     * is keyed by request id, so a recycled slot starts over, and a closed request frees it. */
    NgramIndex ngram_ix;
    /* Prompt lookup's record on this text for the verify gate (lookup.h): it describes the text,
     * so preemption keeps it; a new request starts it over. */
    LookupSeq  look;

    int32_t  sched_tokens = 0;   /* tokens given to this request in the current step */
    int32_t  entry = -1;         /* its index in the current StepPlan, or -1 */
    /* Its index in the next step, already issued while this one runs (step_next), or -1; and the
     * drafts the drafter issued for it, which that step verifies. */
    int32_t  entry_next = -1;
    int32_t  draft_next = 0;
    /* Lever CAP48 (fn4 sched_row_cap): the step issued ahead verifies fewer of this sequence's drafts than the drafter
     * issued (draft_next was cut by the cap), so the proposal published for it is cut to draft_next (set_draft). */
    bool     cap_cut_next = false;
    /* Lever CBH (fn4 sched_cb_hold_ms): when the request arrived on the hold's clock (Scheduler::cbh_now), and whether an
     * admission walk already asked it (a release found it waiting, or a step admitted without a hold): it is never held. */
    int64_t  cbh_arr_us = 0;
    bool     cbh_free = false;

    /* Cancelled while a step in flight or a drafter snapshot still names it; its blocks are
     * released once nothing does. Freed earlier, a kernel still writing a block would put one
     * sequence's KV in another's attention, and a drafter pass built after the free would carry
     * an all -1 block-table row with a non-zero length, reading block -1 below the pool. */
    bool     pending_free = false;
    /* Reaped in the same window. A disconnect finishes the sink and the server reaps at once;
     * destroying the Request then would leave commit() reading a null `req`, or committing one
     * client's tokens into a re-admitted slot. */
    bool     reap_pending = false;
    int64_t  pending_ckpt = -1;  /* absolute position this step's chunk checkpoints at */
    /* tp8 S5 (lanes, core/sched/lanes.h): rows of this sequence's prompt planned into other lanes'
     * steps and not yet committed there (a newcomer's chunk split over the lanes), how many of those
     * pieces still wait in a lane's inbox, unplanned, and whether one of them produces its first
     * token. While any is in flight the request is in a step (in_step), its window keys stay held
     * (IKVManager::set_keep_floor), and its home lane plans its next piece behind them. Always 0 on
     * one lane. */
    int32_t  lent = 0;
    int32_t  lent_pending = 0;
    bool     lent_tok = false;
    /* tp8 S5 + S6: a lent chunk takes a snapshot while the leader's head writes state (LaneSet::head_state): the
     * sequence's next chunk waits for its commit */
    bool     lent_hold = false;
    /* tp8 loop D55 (RADIANCE_SCHED_PUB_PROMPT=1): its prompt went into the prefix cache when its last chunk committed */
    bool     pub_prompt = false;
    /* tp8 loop D55b (RADIANCE_SCHED_PUB_HOLD_MS): an admission walk held it for a running sibling's head (counted once) */
    bool     pub_held = false;
    /* tp8 loop P98 (lever PHL, fn4 sched_pub_inc + 4): past its D55b bound a fresh prompt keeps waiting for the running sibling
     * computing its head while that sibling's committed end keeps moving (within RADIANCE_SCHED_PHL_MS, default the bound): the
     * most the sibling had done when a walk last asked, when that moved (mono us), when the hold first went past the bound and when
     * it last held past it (0: never) */
    mutable int64_t phl_done = -1, phl_moved_us = 0, phl_past_us = 0, phl_last_us = 0;
    /* tp8 loop P98b (PHL's total cap, DECODE NOTE 15:18 25.11.: one prompt held 84.2 s past the bound behind a slowly moving
     * sibling): the hold ended by the cap (1; sticky), the cap it met (us from the arrival) and the shared head it was sized on */
    mutable int32_t phl_why = 0;
    mutable int64_t phl_cap_us = 0, phl_head = 0;
    /* tp8 loop P61: its chunk publishes (D55b) -- how many, of them incremental (fn4 sched_pub_inc 1), their host ms and the longest */
    int32_t  pci_n = 0, pci_inc = 0;
    double   pci_ms = 0, pci_max = 0;
    /* The first position of the next piece another lane must take from its inbox: pieces are taken
     * (and so issued) in position order, which LaneSet checks loudly (-1: none waiting). */
    int64_t  lent_next = -1;
    /* tp8 prefill P0: what the lanes did with this prompt (Scheduler::lane_prompt_note, one leader line at its first
     * token): chunks planned at home, chunks lent, and LaneSet::kWhyN reasons a chunk was not lent / the sequence
     * waited; t0_us its first chunk's plan (0: no line due). Reset at admission. */
    struct LaneStats {
        int32_t home = 0, lent = 0;
        int32_t why[9] = {};
        int32_t srf_out = 0, srf_held = 0;   /* tp8 loop P44: plans it sat out / its admission was held (fn4 sched_srf) */
        int32_t lent_bg = 0;   /* tp8 loop P58 (lever CDP, fn4 pp_cold_bg 1): of `lent`, the chunks lent to idle BG lanes */
        /* tp8 loop P59b (lever LBG, fn4 pp_long_bg N): of `lent`, the pieces lent to idle BG lanes beside its lane's decode rows; the
         * plans it was held out of for a BG lane (pieces in flight, none idle); its MIXED chunks the lever left at home (none idle,
         * nothing in flight) */
        int32_t long_bg = 0, long_held = 0, long_home = 0;
        /* tp8 loop R79 (lever LBT, fn4 pp_long_bg + 16): of long_bg, the pieces lent from a plan under its lane's --prefill-interleave
         * hold; the plans that planned its chunk so and lent nothing (it waited for the hold's end, or a BG lane, as before) */
        int16_t lbt = 0, lbt_none = 0;
        int16_t lbw = 0;   /* tp8 loop P79b (lever LBW, + 64): of long_bg, the span pieces */
        int16_t lba = 0;   /* tp8 loop P86 (lever LBA, + 128 x k): 1 when an LBA ask past a head refused for budget admitted it */
        /* tp8 loop P87 (lever SRB, fn4 sched_bi_srpt): plans it sat out for a prompt with fewer rows left; srb = 1 admitted as the
         * rule's choice ahead of the queue's order or a running prefill, + 2 by the age bound; srb_rest = its rows past the probe then */
        int32_t srb_out = 0;
        int16_t srb = 0;
        int64_t srb_rest = 0;
        /* tp8 loop P59 (a): of `home`, the chunks planned in a MIXED step beside its lane's decode sequences (their count and
         * rows summed over those steps), and the home chunks' rows (min / max / sum): a long prompt that arrives under load */
        int32_t mixed = 0, mixed_seqs = 0;
        int64_t mixed_rows = 0;
        int32_t rows_min = 0, rows_max = 0;
        int64_t rows_sum = 0;
        int64_t t0_us = 0;
        /* tp8 loop P65: the wait at the scheduler split -- the first plan of the lane it waits in after its arrival (mono us; 0: none
         * yet), the plans of that lane it waited through (the admitting one counted), the first plan of ANY decode lane after its
         * arrival and that lane (LaneSet::wait_scan_locked), the BG lanes idle at its arrival (-1: no BG lanes), and the decode lane
         * lever WST took it from (-1: none) */
        int64_t adm_home_us = 0, adm_any_us = 0;
        int32_t adm_plans = 0;
        int16_t adm_any_lane = -1, bg_idle_arr = -1, wst_from = -1;
        /* tp8 loop P76 (lever WSH, fn4 pp_wait_steal D + 256): the plans of its lane's --prefill-interleave hold it waited through
         * before lever WST took it from that lane (0: taken fresh, or never taken); adm_asked = an admission walk asked for it once
         * (admit_one: a lookup, a reservation or a refusal) -- such a request is never fresh again */
        int16_t wst_held = 0;
        bool    adm_asked = false;
        /* tp8 loop P77 (lever RBH, fn4 pp_bg_restore 2): the plans its restore entry was held out of for a BG lane */
        int16_t rbh_held = 0;
        /* tp8 loop P107: its time-hold episodes (LBG / RBH, first hold to lend / home) ended lent / home and the longest (us); the
         * holds re-armed in the plan their bound ran out in (lever LBA's second walk: today's form) and the expiries that stood for
         * their plan (HXP, pp_long_bg + 4096) */
        int16_t hold_ep_lent = 0, hold_ep_home = 0, hxp_rearm = 0, hxp_stood = 0;
        int64_t hold_ep_max_us = 0;
        /* tp8 loop P107 (round 105 reading aid): over its ended episodes, the plans its chunk went through no LBG walk and was not planned
         * (SRB sit-out / --prefill-interleave hold / not planned otherwise) and the longest gap between two LBG walks (us) */
        int32_t ep_unwalked[3] = {};
        int64_t ep_gap_max_us = 0;
        /* tp8 loop P67: its chunks beside decode rows kept home (never lent to a BG lane) for a snapshot restore / a cone replay */
        int16_t kept_restore = 0, kept_cr = 0;
        /* tp8 loop P67 (lever RBG, fn4 pp_bg_restore 1): its chunks lent to a BG lane WITH the snapshot restore (M8 whole / LBG first piece) */
        int16_t lent_restore = 0;
        /* tp8 loop P70 (fn4 pp_snap_head 1): its chunks with a snapshot at their end whose next chunk did not wait for the commit */
        int16_t snap_head = 0;
        /* tp8 loop P70 (PREFILL round 76): the time its sequence was held for a LENT snapshot's commit (lent_hold, at W(h > 0, t)) --
         * from the lend of the piece taking the snapshot to that piece's commit (mono us), summed; hold_t0_us != 0 while one runs */
        int64_t hold_us = 0, hold_t0_us = 0;
        int16_t hold_n = 0;   /* the holds begun (one a lent snapshot piece) */
        /* tp8 loop P68: the plans of its lane that did not admit it (the P65 split's plans less the admitting one), by why --
         * Scheduler::AdmWhy (adm_why_name); adm_tag = the admission walk of that lane that counted it last (one count a plan) */
        int16_t adm_why[10] = {};
        uint32_t adm_tag = 0;
        /* tp8 loop P84 (log only): the room its lane's plans had for a short whole rest while it waited, so ONE run sizes a bypass
         * (lever DST on a held plan, a walk past a refused head) -- by kind (Scheduler::kP84Behind: the budget left where the walk
         * stopped at a refused head; kP84BehindLent: that + the rows the plan then lent from home (M8 / LBG / M5b); kP84Hold: a prefill
         * hold's plan, its budget at the admission point), the plans by room (Scheduler::p84_bucket: < 16 rows, then powers of two up to
         * >= 4096) and the first plan whose room reached each bucket (ms after its arrival + 1; 0: none); the 'behind' plans by why the
         * head was refused (Scheduler::kP84Head*); its uncached rest at its first admission (-1: not admitted yet) */
        int16_t p84_n[3][10] = {};
        int32_t p84_first_ms[3][10] = {};
        int16_t p84_head[6] = {};
        int32_t p84_rest = -1;
    } lst;
    /* tp8 dev D11 (RADIANCE_PP_BG_HOLD_MS): when this newcomer was first held out of its home's MIXED step for the BG lanes'
     * room (mono us; 0: not held). Cleared when it is lent to a BG lane or runs at home. */
    int64_t  bg_hold_us = 0;
    /* tp8 loop P59b (lever LBG, RADIANCE_PP_LONG_BG_HOLD_MS): when this prompt's chunk was first held out of its home's MIXED step for
     * an idle BG lane with nothing of it in flight (mono us; 0: not held). Cleared when a piece of it is lent or the chunk runs at home. */
    int64_t  long_hold_us = 0;
    /* tp8 loop P107: the plan (Scheduler::plan_tag_ of its lane) in which its time hold's bound last ran out (0: never) -- with
     * pp_long_bg + 4096 (HXP) the expiry stands for that plan's later LBG walk; and when its open time-hold episode began (mono us;
     * 0: none) -- the first hold, NOT restarted by a re-armed window, ended by a lend or by its chunk running home (long_ep_end) */
    uint64_t long_exp_tag = 0;
    int64_t  long_ep_us = 0;
    /* tp8 loop P107 (PREFILL round 105, a reading aid for TEST note 05:15 26.11.: episodes of 19-32 s against the 5-s bound): the plan its
     * chunk last went through an LBG walk (lane_long_bg) and when (mono us), the plan an SRB rule last sat it out in; while its episode is
     * open, the longest time between two LBG walks of its chunk (us) and the plans of its lane in which its chunk went through no LBG walk
     * and was not planned, by why (0 an SRB sit-out, 1 its lane's --prefill-interleave hold, 2 not planned otherwise: the budget spent ahead
     * of it in the running walk, an SRF / NOA rule, a KV wait). A time hold's bound is read at its chunk's next walk, so these are where an
     * episode can outlast the bound. Log only. */
    uint64_t long_walk_tag = 0, srb_tag = 0;
    int64_t  long_walk_us = 0, long_gap_us = 0;
    int32_t  ep_unwalked[3] = {};
    /* tp8 loop P77 (lever RBH, fn4 pp_bg_restore 2): the snapshot slot its HELD restore entry pinned (-1: none) -- taken once at its first
     * hold, released when the re-planned entry is lent (the lend pins its own), runs home (rbh_unpin_: at this lane's next plan) or the
     * request leaves (Scheduler::rbh_release) */
    int32_t  rbh_pin = -1;
    /* Lever PSK design 2 (fn4 ds41_psk 2 / 3, ds41-psk2): latched when the request is admitted (Scheduler::psk_latch) and
     * fixed while it is prefilled, so every chunk of its prompt computes the same targets -- the anchor stride K over the
     * periodic checkpoint positions (0: not planned, every chunk runs as before) and the first one at or past 32768. */
    int32_t  psk_k = 0;
    bool     psk_32k = false;
    /* Lever PSK-CR (ds41-pskcr): ds41_psk 4 latched with ds41_psk_cr 1 -- the targets are the prompt's end, its tail
     * snapshot and checkpoint_at only (no K-th grid point); a mid-prompt hit is served by a cone replay. */
    bool     psk_tail_only = false;
    /* Lever PSK-CR: this admission's cone replay -- it starts at cr_from with no state restored and rebuilds the
     * window state at Request::cr_end (both 0: none). */
    int32_t  cr_from = 0;

    /* The checkpoint the linear state is seeded from on admission, handed to the sequence's first
     * entry as StepEntry::ckpt_restore. Never held across a step: nothing pins a checkpoint slot,
     * so a failed admission gives the hit back (admit_one) and the next attempt looks it up
     * again. */
    int32_t  ckpt_src = -1;

    /* The prefix hit this admission attempt found, in tokens, and whether its accounting is still
     * owed. Counted once, when admission succeeds; counting each retry of a request that does not
     * fit would inflate the prompt and hit totals. */
    int32_t  hit_attn = 0;
    bool     hit_owed = false;
    /* Why that hit was cut, for the counters (SchedMetrics::hit_cut_*): to nothing, or to a
     * snapshot more than an interval below it. */
    enum class HitCut : uint8_t { None, NoSnapshot, Window, Adopt, ResumedBelow };
    HitCut   hit_cut = HitCut::None;
    /* Admission waited a step for a sequence's deferred release before cutting its restore
     * (Scheduler::admit_one); it waits once. */
    bool     restore_waited = false;
    /* That attempt's restore came back cut (SchedMetrics::prefix_restore_cuts, counted once the
     * admission happens). */
    bool     restore_cut = false;

    /* The whole sequence is prompt ++ output; n_computed indexes into it. */
    int64_t  seq_len() const {
        return (int64_t)req->prompt.size() + (int64_t)req->output.size();
    }
};

class LaneSet;   /* lanes.h */

class Scheduler {
public:
    Scheduler() : mu_(own_mu_), step_(own_step_) {}
    /* tp8 S5: a lane of a two-node pipeline (lanes.h): the scheduler of lane `lane` of `n_lanes`, its
     * lock and step counter lane 0's, so one lock covers the KV pool every lane allocates from and
     * the steps of all lanes are numbered in one sequence. */
    Scheduler(Scheduler& lane0, int lane, int n_lanes, LaneSet* set)
        : mu_(lane0.mu_), step_(lane0.step_), lane_(lane), n_lanes_(n_lanes), lanes_(set) {}
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;
    /* RADIANCE_DRAFT_FORCE_AL (sched/force_al.h; Qwen loop round 46, FINDINGS F77): set once at declare while the env is set
     * (every lane) -- a verify row's ADV_ACCEPT number then carries kAdvAuxKeepEos when its request runs under ignore_eos,
     * so the card's forced count cuts at a drafted stop token only where that stop would end the request. false = today. */
    static inline bool fal_eos_bit = false;
    /* Lane 0 of a pipeline with lanes: before init. */
    void set_lanes(int n_lanes, LaneSet* set) { n_lanes_ = n_lanes; lanes_ = set; lane_ = 0; }
    int  lane() const { return lane_; }
    int  n_lanes() const { return n_lanes_; }
    /* What the sampler hands back after a step: per sequence, how many drafts survived, the token
     * sampled at the accepted position, and whether the sequence ended. No logits. commit() fills
     * in the two counts. */
    struct StepResult {
        int             n_seq = 0;
        const int32_t*  n_accepted = nullptr;  /* [n_seq] drafted tokens accepted, 0..n_spec */
        const int32_t*  token = nullptr;       /* [n_seq] token sampled at the accepted position */
        const uint8_t*  eos = nullptr;         /* [n_seq] 1 when the sequence ended */
        int             n_prefill_done = 0;   /* prompts this step fully placed */
        int             n_finished = 0;       /* requests that ended during this step */
        /* Logprobs, null on a step where no request asked: entry i's j-th emitted token (its
         * accepted drafts first, then the sampled token) is lp[first_row[i] + j]. */
        const TokenLogprobs* lp = nullptr;
        const int32_t*       first_row = nullptr;  /* [n_seq] */
        /* A tree step's accepted nodes, [n_seq][RAD_SCHED_MAX_SPEC]: entry i's t-th accepted
         * draft is draft[path[i][t] - 1]. Null on a chain step, where it is draft[t]. */
        const int32_t*       path = nullptr;
    };

    /* What commit left a sequence at: its committed length and whether it is still Running.
     * Copied under the lock in commit because reap() may free the Request before the serial bind
     * reads it. */
    struct CommittedSeq {
        uint64_t seq = 0;
        uint64_t n_out = 0;
        bool     live = false;
    };

    /* `geo` is the already-resolved chunk geometry. The engine resolves it once because
     * PrefixCache::configure runs first and needs its checkpoint interval; pass nullptr to
     * resolve one here. */
    int  init(Program& prog, const Config& cfg, IKVManager* kv, IPrefixCache* pc,
              const std::vector<BatchBuilder::RankIO>& ranks,
              const ChunkGeometry* geo = nullptr);

    /* The batch the last build produced for one rank; see BatchBuilder::batch_for. */
    const RadBatch* batch_for(int rank) const { return builder_.batch_for(rank); }
    /* tp8 S4, the two-node pipeline: the step batch's wire (BatchBuilder::Wire). The leader reads
     * every build as it is made (set_build_hook) and ships it; the follower replays it. */
    void set_build_hook(std::function<void(const RadBatch*)> f) { builder_.on_build = std::move(f); }
    bool wire_last(BatchBuilder::Wire* w, const char** span) const { return builder_.wire_last(w, span); }
    const RadBatch* wire_replay(const BatchBuilder::Wire& w, const char* span, int64_t n, bool run) {
        return builder_.wire_replay(w, span, n, run);
    }
    uint64_t wire_layout() const { return builder_.layout_hash(); }
    void set_wire_limits(std::vector<int64_t> ids, std::vector<int64_t> slots) {
        builder_.set_wire_limits(std::move(ids), std::move(slots));
    }
    /* See BatchBuilder::step_seqs. */
    const std::vector<uint64_t>* step_seqs(const RadBatch* b) const { return builder_.step_seqs(b); }
    /* The advance's view of that build on one rank; see BatchBuilder::advance_args. Also carries
     * the serial head's shape, which only the draft passes' modes read. */
    AdvanceArgs advance_args(int rank) const {
        AdvanceArgs a = builder_.advance_args(rank);
        a.shared_kv = serial_shared_ ? 1 : 0;
        a.rot_shift = serial_rot_shift_;
        return a;
    }
    void fini();

    /* ---------------------------------------------------------- off the step path */
    int      add(std::unique_ptr<Request> r);
    /* `n` requests under one hold of the queue lock, each accepted or refused as add() would, with
     * its result in rc[i]. For the sequences of one API request, which must reach the same step. */
    void     add_all(std::unique_ptr<Request>* rs, size_t n, int* rc);
    /* Frees blocks immediately rather than at completion (spec §14); otherwise the pool shrinks
     * under exactly the load that cancels. */
    int      cancel(uint64_t id);
    Request* find(uint64_t id);
    /* Fail every request prefilling in the step just committed, with `why` for the client: a streamed
     * group's resolve latched overflow, so their selection tables no longer address the pool
     * (docs/KV-STREAMING.md §3.4). */
    int      fail_prefilling(const char* why);
    /* Whether the request is still admitted and Running, read under the lock. */
    bool     running(uint64_t id) const;
    /* What the step just committed left for `seq`, copied by commit under the lock. False when
     * that step carried no such sequence. */
    bool     committed_seq(uint64_t seq, uint64_t* n_out, bool* live) const;

    /* Requests that reached a terminal state since the last call, oldest first, swapped into
     * `out` under the lock (old contents discarded). Only the engine consumes it, to drop
     * per-request sampler state; the server learns through the sink and calls reap(). A swap
     * because cancel() appends from HTTP threads; swapping the same vectors keeps both
     * capacities, so steady state allocates nothing. */
    void     take_completed(std::vector<uint64_t>* out);
    int      reap(uint64_t id);

    /* ---------------------------------------------------------- the lock, for the engine
     *
     * Every mutation of the KV manager and the prefix cache happens under this lock; neither has
     * its own, and both are reached from the step path, from HTTP threads (cancel(), reap(),
     * reset_prefix_cache()) and from the engine's passes between steps (idle tiers, elastic
     * rebalance, checkpoint copies). Taken once per pass that has work, never per sequence.
     *
     * Nothing run under it may call back into the scheduler: the mutex is not recursive and every
     * public method takes it. */
    template <class Fn> auto locked(Fn&& fn) {
        std::lock_guard<std::mutex> lk(mu_);
        return fn();
    }
    /* The same lock, held for the rest of the caller's scope. */
    [[nodiscard]] std::unique_lock<std::mutex> hold() { return std::unique_lock<std::mutex>(mu_); }

    /* ---------------------------------------------------------- work the device still owes
     *
     * A request cancelled while a drafter pass was being built keeps its blocks until the passes
     * that name them are done (SchedReq::pending_free). commit() releases them; an idle engine
     * runs no commit, so it drains its streams and calls release_deferred() instead.
     * has_deferred() is the cheap test for whether that is needed. */
    bool     has_deferred() const;
    void     release_deferred();

    /* The engine has stopped and will run no more steps. Every queued or running request is
     * failed with `reason` so its connection gets an answer, and later submissions are refused the
     * same way. `status` is the cause, and what each of those requests reports. */
    void     shutdown(const char* reason, int status = RAD_E_STATE);

    /* The waiting queue's request ids in service order, for the live view and for tests (a
     * preempted request re-enters at the front). Returns how many were written. */
    int      queue_snapshot(uint64_t* out, int max) const;

    /* ---------------------------------------------------------- who is in flight
     *
     * Per-request state for the dashboard and for debugging a stall. Copied out under the step
     * lock, since a pointer into scheduler storage could outlive a reaped request. */
    struct ReqStat {
        uint64_t id = 0;
        int      state = 0;            /* ReqState, as an int -- the caller has the enum */
        bool     running = false;
        int64_t  prompt_tokens = 0;
        int64_t  computed_tokens = 0;  /* of the prompt, how much is in the KV: prefill progress */
        int64_t  cached_tokens = 0;    /* of those, how many came from the prefix cache */
        int64_t  output_tokens = 0;
        int64_t  max_tokens = 0;
        int64_t  ctx_tokens = 0;       /* prompt ++ output */
        /* This request's share of the paged pools: the blocks it holds and the tokens they cover.
         * It differs from `ctx_tokens` (what it uses) by a partial block and by whatever a
         * rejected draft left. */
        int64_t  kv_blocks = 0;
        int64_t  kv_tokens = 0;
        int32_t  n_draft = 0;          /* the proposal standing for the next step */
        int32_t  slot = -1;
        double   age_s = 0;
        double   ttft_s = -1;          /* negative until the first token */
        double   prefill_s = -1;       /* first token minus admission; negative until both */
        double   decode_tps = 0;       /* this request's own, since its first token */
    };
    /* Oldest first, since the oldest is the one most likely stuck. Returns how many were
     * written. */
    int requests(ReqStat* out, int max) const;

    /* The drafter's proposal for a request's next step. n is clamped to the sequence's window
     * (draft_cap): the controller's depth, or what the adaptive policy gives the sequence. */
    /* `parents`: a tree drafter's (rad_drafter_tree), node j + 1's parent node, null for a chain. */
    int      set_draft(uint64_t id, const int32_t* tokens, int n, const int32_t* parents = nullptr);

    /* ---------------------------------------------------------- media the encoder owes
     * A request carrying media is admitted only once every item is encoded; until then it keeps
     * its queue position and later requests are admitted around it. The engine takes the items
     * (take_encodes) and encodes them between steps, which keeps the encoder off the step path. */
    bool     encodes_pending() const;
    /* fn4 (runtime/fn4_switch.h): the draft window between steps, from the scheduler thread: 1
     * adaptive, 0 fixed, -1 the configured one (--draft-window). Returns the window the scheduler
     * now runs (true adaptive), which is what /admin/fn4 reports. */
    bool     set_draft_adaptive(int v);
    /* fn4 draft_depth0 / draft_probe / draft_hybrid / draft_hybrid_match, the same way: each returns
     * the value the scheduler now runs. Depth 0 and its probe interval are DraftController's
     * (draft.h); the hybrid is hybrid_ below. */
    int      set_draft_depth0(int v);
    int      set_draft_probe(int v);
    int      set_draft_hybrid(int v);
    int      set_draft_hybrid_match(int v);
    /* fn4 draft_probe_backoff (0 off, 1..kBackoffMax doublings of the probe interval while depth 0
     * keeps winning probes) and draft_lend (lever DL: 0 off, 1 on, 2..4096 on after that many cycles
     * at 0; refused -- left 0 -- unless the engine set the lend up, set_lend_view). Each returns the
     * value the scheduler now runs. */
    int      set_draft_probe_backoff(int v);
    int      set_draft_lend(int v);
    /* fn4 draft_lend_borrow (lever DL): 1 a class with no lent ratio prices its plain step with a
     * neighbour's (DraftController::kBorrowMin, kBorrowDamp), 0 not. Refused (left 0) unless the lend
     * is set up. Returns the value the scheduler now runs. */
    int      set_draft_lend_borrow(int v);
    /* fn4 draft_lend_hyst (lever Z0-H, DraftController::lend_hyst): 0 off, 1 .. 100 the percent a move off a lent
     * depth 0 must gain. Refused (left as it is) above 0 unless the lend is set up. Returns the value it now runs. */
    int      set_draft_lend_hyst(int v);
    /* fn4 draft_occ / draft_occ_k (lever Z0-O, DraftController::occ / occ_k): depth 0 by sustained occupancy, 0 off or
     * the rows N (1 .. 64); the cycles K (1 .. 4096, default 32). Return the values the scheduler now runs. */
    int      set_draft_occ(int v);
    int      set_draft_occ_k(int v);
    /* fn4 draft_dcap / draft_dcap_n (SPB, DraftController::dcap / dcap_n): the head depth held to at most D (1 .. 64, 0 off)
     * once a cycle plans at least N decode rows (1 .. 64, default 8). Return the values the scheduler now runs. */
    int      set_draft_dcap(int v);
    int      set_draft_dcap_n(int v);
    /* fn4 draft_cost_age (DCA, DraftController::cost_age): 0 off, else a drafting depth's cost key older than that many
     * decode steps (16 .. 65536) does not price its depth while a fresh one of its row class exists. Returns the value run. */
    int      set_draft_cost_age(int v);
    /* Lever PSK design 2 (ds41-psk2): `mode` the deepseek41 plugin's applied fn4 ds41_psk (2 / 3 = anchors; anything
     * else plans nothing), read by the engine at its first release and after every fn4 change; fn4 ds41_psk_k (the
     * scheduler's: 1 .. 4096, default kPskK) the anchor stride over the periodic checkpoint positions. A request takes
     * both when admitted (psk_latch). Return the value now run. */
    int      set_psk_mode(int mode);
    int      set_psk_k(int k);
    int      psk_k() const { return psk_k_; }
    static constexpr int kPskK = 8;
    /* The plan for trunk pass `step` (RadBatch::step) when the step that built it carries a planned prefill: per prefill
     * entry in the batch's order `ahead` = its next target less its chunk's end (kPskNoPlan for an entry not planned)
     * and its chunk rows, and the step's decode rows. False (nothing written) for any other pass. */
    static constexpr int32_t kPskNoPlan = INT32_MIN;
    bool     psk_plan(int step, std::vector<int32_t>* ahead, std::vector<int32_t>* rows, int64_t* dec_tok) const;
    /* The targets of a planned request (tests and the plan): the first past `from` (always <= the prefill end `n`), and
     * whether `pos` is one (a window snapshot is reserved only there). */
    int64_t  psk_next_target(const SchedReq& s, int64_t from, int64_t n) const;
    bool     psk_is_target(const SchedReq& s, int64_t pos, int64_t n) const;
    /* Snapshots a planned request's chunk ends did not take (not a target) since start. */
    int64_t  psk_ckpt_dropped() const { return psk_dropped_; }
    /* Lever PSK-CR (ds41-pskcr): `on` the plugin's applied fn4 ds41_psk_cr (1 = a planned request's prefix hit with no
     * snapshot at the grid point under its match resumes there by a cone replay), `reach` the rows before that point the
     * replay starts from (the plugin's deepest cone, fn4::psk_cr_reach; < 1: no replay). Read by the engine with the
     * mode. Returns the value now run (0 when the reach is unknown). */
    int      set_psk_cr(int on, int64_t reach);
    int      psk_cr() const { return psk_cr_; }
    /* The plan as above, with each prefill entry's flags (kPskFlagReplay: a cone-replay chunk -- every layer cut to the
     * replay end's cone, no global-KV store). */
    static constexpr int32_t kPskFlagReplay = 1;
    bool     psk_plan(int step, std::vector<int32_t>* ahead, std::vector<int32_t>* rows, int64_t* dec_tok,
                      std::vector<int32_t>* flags) const;
    /* Lever PSK-CR's resume for a hit (pure, for tests and admission): the deepest periodic checkpoint position
     * (Scheduler::psk_q) `at` <= min(attn, prompt - 1), and the replay's start `from`: the deepest of them (or 0) at or
     * below at - reach. at = -1 when no grid point lies above `snap` (the snapshot the hit resumes at anyway).
     * ds41-pskcr2, the cheaper exact path: at = -1 with `cheaper` set where `at` lies at most one grid step above `snap`
     * (0: none) -- resuming at the snapshot (or cold) recomputes at most one of the cold run's chunks, which costs less
     * than a replay's passes (two over every layer's cone, or the first chunk's over all 40 layers; measured on gpu02
     * r00zzz-cz-tz-scr2: a replay ~1.36-1.41 s, one chunk ~1.0-1.26 s, two ~2.0-2.9 s). Both paths are exact. */
    struct CrResume { int64_t at = -1, from = -1; bool cheaper = false; };
    CrResume psk_cr_resume(int64_t attn, int64_t prompt, int64_t snap) const;
    /* Lever DL: the engine's view of the drafter's lend (Engine::serve, once the movers set it up):
     * `view` returns DraftController::LendSample's state over every rank (resident, transit, lent)
     * and writes the transitions so far; `capable` whether any slab can be lent. Without it the
     * lend never acts and every step is sampled as today. */
    void     set_lend_view(std::function<int(uint64_t*)> view, bool capable);
    bool     lend_capable() const { return lend_capable_; }
    /* Whether the drafter's slab should be lent for the step just planned (DraftController::
     * lend_wanted); the engine hands it to every rank's mover at the step release. */
    bool     draft_lend_wanted() const;
    /* --debug-draft-oracle is loaded: the harness replaces a draft head's proposals (set_draft),
     * so the engine issues no step ahead of its commit (Engine::step_loop). */
    bool     debug_oracle_on() const { return !debug_oracle_.empty(); }
    void     take_encodes(std::vector<std::shared_ptr<mm::Item>>* out);
    /* An encoder pass over whole segments; see BatchBuilder::build_encoder. */
    const RadBatch* build_encoder(const std::vector<BatchBuilder::EncoderPart>& parts, int step,
                                  const RadEncoderDecl& enc) {
        std::lock_guard<std::mutex> lk(mu_);
        return builder_.build_encoder(parts, step, enc);
    }

    /* Drop every prefix-cache entry; returns how many, or RAD_E_UNSUPPORTED without a prefix
     * cache. Takes the step lock because the step path inserts into the map (live sequences hold
     * their own block references). See IScheduler::reset_prefix_cache. */
    int64_t  reset_prefix_cache();
    /* tp8 loop D103 (fn4 pc_unrest): hands the switch's F72 mode to the prefix cache (reset_prefix_cache, after the drop; under
     * mu_); unset = the start's, no change */
    void     apply_pc_unrest();
    /* tp8 loop D116 (fn4 pc_entry, lever PCE in process): hands the switch's entry to the prefix cache (reset_prefix_cache, after the
     * drop; under mu_) when a request set the switch; never POSTed = the start's entry, no call */
    void     apply_pc_entry();
    /* The end-of-generation ids the card's acceptance reads, for ends_every_request. Set once at
     * start; without them only max_tokens ends are predicted. */
    void     set_eog(std::vector<int32_t> ids);
    /* tp8 S5: the ids set_eog took, for a pipeline lane built after it */
    std::vector<int32_t> eog_ids() const { return eog_; }
    /* Forget one stored conversation, by label or engine id, keeping its first `keep_tokens`
     * (IPrefixCache::release_session). Refused with RAD_E_STATE while a request of that
     * conversation is queued or running: its blocks would be skipped as live and its close
     * would publish the chain again, so the release would be half done and undone at once.
     * Takes the step lock like reset_prefix_cache. */
    int      release_session(const std::string& label, uint64_t id, int64_t keep_tokens,
                             SessionRelease* out);

    /* ---------------------------------------------------------- the step path */
    /* One decision, one batch. Null when there is nothing to run, which is not an error. */
    const RadBatch* step();

    /* ---------------------------------------------------- the next step, before this one commits
     *
     * A decode step's successor needs nothing the host learns from it: every row continues where
     * the card's acceptance leaves it (sched/advance.h), with drafts proposed on the card, and the
     * host can bound how far that is. So the next forward pass is issued while this one runs.
     *
     *   expect_draft   after the drafter is issued: how many drafts the next step verifies for a
     *               sequence, capped at its window (under the adaptive policy possibly fewer
     *               than the rounds that ran).
     *   step_next      plans and builds that step: every row of this one, as a device row, at
     *               the furthest context it can reach. Null (step() runs after the commit
     *               instead) when only committed state can decide: a request awaiting admission,
     *               a prefill chunk to continue, a grammar, the context's end, or a pool that
     *               cannot grow.
     *   promote_next   once this step has committed: the next step becomes the open one.
     *
     * While the next step is open, commit() leaves continuing requests' blocks in place, and a
     * finished request keeps them until that step has run. */
    void            expect_draft(uint64_t id, int n);
    /* The confidence gate (core/sched/draft_conf.h, the dspark_conf switch): `id` verifies at most
     * `n` drafts of the proposal in flight -- in place of its window's stop (`replace`), or under
     * it. draft_conf_begin() forgets every earlier one; the engine calls it as each step's drafter
     * runs, so a count never outlives its proposal. */
    void            draft_conf_begin();
    void            set_draft_conf(uint64_t id, int n, bool replace);
    /* Lever FAC (DRAFTER round 189): w[i] = the window ids[i]'s proposal is capped by now (draft_cap: the adaptive
     * window, or this cycle's count once set), -1 for an id this scheduler does not hold. */
    void            draft_windows(const uint64_t* ids, int n, int* w);
    const RadBatch* step_next();
    const RadBatch* step_next_locked();
    /* tp8 loop D80 (RADIANCE_PP_POST_AHEAD=1, a pipeline leader's lane): step_next for the step that has JUST COMMITTED, while
     * its drafter's passes still run on the card and before their proposals are published (set_draft): every row of it, still
     * running and decoding, continues at its committed end -- exact on the host, which read the step's acceptance -- and
     * verifies the drafts expect_draft() named, whose ids the card writes (ADV_TRUNK; device rows, as step_next's). Null when
     * the lane holds anything else (a request waiting or prefilling, a running one the step did not carry, a lent piece), and
     * on step_next's own refusals; then step() plans after the drafter as before. promote_next() opens it, as step_next's. */
    const RadBatch* step_next_post();
    /* tp8 loop D80c (RADIANCE_PP_POST_AHEAD=2, the leader's lanes): step_next_post also plans a lane whose running requests outside
     * the step are all AWAY -- a newcomer lent whole to another lane (M8's BG lanes), its whole prompt computed or lent
     * (n_computed + lent >= prompt) with its first token's piece among them (lent_tok): nothing in it is this lane's to plan
     * until that piece commits, and the step carries the same rows step() would plan for the lane's decoding sequences. Its
     * first decode step then follows the lane's next step() (as with D10's issue-ahead, which never asked). Off = as D80.
     * Counted by why step_next_post declined (kPostNo*; post_why_n), and the steps planned beside an away newcomer. */
    enum { kPostNoState, kPostNoQueue, kPostNoAway, kPostNoOther, kPostNoHybrid, kPostNoEntry, kPostNoReplay, kPostNoKv,
           kPostNoN };
    void    set_post_away(bool on) { post_away_ = on; }
    int64_t post_why_n(int k) const { return k >= 0 && k < kPostNoN ? post_no_[k] : 0; }
    int64_t post_away_n() const { return post_away_n_; }
    /* Whether the step just issued likely ends every request it carries; step_next_locked then
     * issues nothing behind it. */
    bool            ends_every_request() const;
    void            promote_next();
    /* Fold the step's outcome back in: append tokens, roll back rejected speculation, retire
     * finished requests, feed the draft controller, and fill `r`'s report counts
     * (n_prefill_done, n_finished). */
    int             commit(StepResult& r);
    /* Ends the step for timing; call once per loop iteration that ran a step, after the drafter,
     * so the draft rounds are charged to the step (see the definition). Without it the counters
     * stay correct but there is no timing. */
    void            step_finished();

    /* ---------------------------------------------------- the serial drafter (spec §10)
     *
     * A serial draft head (RAD_DRAFT_SERIAL) runs as extra steps after the trunk step that fed it,
     * because round 1 needs the sampled token and its position, which depends on how many drafts
     * the verify accepted. The engine drives it through:
     *
     *   serial_begin   before commit(), right after the step is issued, while plan() describes it.
     *               Says which sequences may draft, reserves lookahead KV up to the furthest
     *               position acceptance could reach, and clamps `rounds` to the current depth.
     *   serial_batch   one batch per pass: 0 is the history, which also carries round 1 for the
     *               drafting rows (RadBatch::draft_out_ids), then rounds from 2. Rows continuing
     *               a sampled verify are device rows (advance.h): the card fills their positions
     *               and tokens, so no pass waits on the host.
     *   serial_end     after commit(), with the rounds that ran: moves the history watermark.
     *   set_draft   publishes each row's tokens like any other draft. A row the head declined
     *               keeps n_draft 0 and the n-gram drafter fills in.
     */
    struct SerialRow {
        uint64_t seq = 0;
        int32_t  slot = -1;
        int32_t  card = -1;
    };
    int serial_begin(int* rounds, SerialRow* out, int max);
    const RadBatch* serial_batch(int round, int step);
    /* Round 0 is the history pass (null when no row needs one); round 1 is always null, because
     * round 0 carries it. Call serial_end() once the step has committed. */
    void serial_end(int rounds_done);

    /* ----------------------------------------------------- the block drafter (spec §10)
     *
     * A block-diffusion drafter (RAD_DRAFT_BLOCK) proposes a whole block of `block` positions in
     * one pass, so there are no rounds; instead it runs two passes of different shapes.
     *
     *   block_begin       right after the step is issued, before commit(), while plan() still
     *                  describes it. Reserves the draft KV block the query pass writes, and
     *                  returns which sequences may draft.
     *   block_context     the context pass, draft_pass -1. Its entries mirror the trunk step's
     *                  row for row (BlockSeq).
     *   block_query       the query pass, draft_pass +1. One entry per drafting sequence: the
     *                  anchor at its next position, then `block - 1` masks; `out_ids` names the
     *                  last `depth` rows.
     *   block_end         after commit(): moves the filled range over what actually ran.
     *
     * The drafter writes its proposal to its declared proposal buffer, not through the sampler,
     * and the engine publishes it through set_draft().
     *
     * Both passes queue behind the step with no readback in between. The context pass mirrors the
     * trunk step, whose positions the host knows. The query pass's anchor depends on acceptance,
     * so its rows are device rows (advance.h, ADV_BLOCK) staged at the furthest position
     * acceptance could leave, and the reservation covers that far.
     *
     * With `on_card` false, block_begin runs after commit() instead and stages the query pass
     * from the committed sequence. The engine does not use it; it is the reference the
     * scheduler's tests hold the card's staging to.
     */
    struct BlockRow {
        uint64_t seq = 0;
        int32_t  slot = -1;
        int32_t  card = -1;
    };
    /* `block` is the drafter's trained block in rows, `depth` how many tokens it proposes (the
     * last `depth` rows), `window` its attention window (0 for none) and `mask` the token id its
     * masked query slots embed. Returns how many sequences may draft and fills `out` with them,
     * in the order block_query() emits them. */
    int block_begin(int block, int depth, int window, int32_t mask, BlockRow* out, int max,
                    bool on_card = false, bool front = false);
    /* DRAFTER track round 11, lever DHD: `front` -- the head takes the FIRST `depth` rows of each block (a drafter whose
     * every row proposes the token after it, its head cut to depth < block: Engine::issue_block_drafter). Without it
     * the last `depth` rows, as before (the two agree at depth = block). block_head_cap(): the head depth in force
     * under the adaptive window (DraftController::step_depth, which every sequence's window is capped by), 0 with the
     * policy off, at depth 0 or before the first choice. */
    int block_head_cap() const;
    /* How many running sequences the step just run decoded (produced a token for), the load a
     * block drafter's block length is chosen by. Read before block_begin(). */
    int decoded_seqs() const;
    /* Whether a block drafter runs its short block (--draft-short-from `from`), given whether it
     * ran it last step and this step's decoded_seqs(): on from `from`, and off again two below or
     * at one sequence below `from`, where the long block pays. Two below keeps a load wavering at
     * a threshold of 3 or more from switching the pass shape every step. From 2 there is no such
     * margin: a load between one and two sequences switches every step (block_shape reads it per
     * step), and the one sequence left after an overlap runs the long block again. */
    static bool short_block_on(bool was_on, int64_t decoded, int64_t from) {
        if (decoded >= from) return true;
        if (decoded <= 1 || decoded + 2 <= from) return false;
        return was_on;
    }
    /* tp8 loop D19, short block tiers (RADIANCE_DRAFT_SHORT_TIERS=N:S,...): `from` sorted from the highest load down, each
     * tier's `on` kept by short_block_on; returns the first tier that is on (the one for the highest load this step
     * reaches), -1 for the drafter's own block. Every tier's state moves each step, as one tier's does. */
    static int short_tier_pick(bool* on, const int64_t* from, int n, int64_t decoded) {
        int pick = -1;
        for (int i = 0; i < n; ++i) {
            on[i] = short_block_on(on[i], decoded, from[i]);
            if (on[i] && pick < 0) pick = i;
        }
        return pick;
    }
    /* tp8 loop D23 (fn4 draft_short_blk): the short block a drafter cycle runs -- `sb` as the start's choice picked it
     * (0 = the drafter's own block), `top` whether that is the choice for the highest load (--draft-short-from's tier or
     * tier 0), `forced` the switch's declared length (0 = off): the top choice runs `forced` instead; every other choice,
     * and the drafter's own block, stays. fn4 refuses an undeclared length, so `forced` is always one the drafter has. */
    static int64_t short_block_forced(int64_t sb, bool top, int64_t forced) {
        return sb > 0 && top && forced > 0 ? forced : sb;
    }
    /* tp8 loop D19: "N:S[,N:S...]" -> (from N >= 2, block S >= 1) pairs sorted by N from the highest down, at most 4,
     * distinct N; RAD_E_INVAL with `why` on anything else. */
    static int parse_short_tiers(const char* s, std::vector<std::pair<int64_t, int64_t>>* out, std::string* why);
    const RadBatch* block_context(int step);
    const RadBatch* block_query(int step);
    void block_end();
    /* Whether the step block_begin() opened lets the head run (the draft policy wants tokens: not
     * depth 0, or a probe). False before any block_begin. */
    bool block_head_runs() const;

    /* ----------------------------------------------------- the depth-0 context skip (fn4 draft_ctxskip)
     *
     * The engine may skip a block drafter's context pass on a step whose every row is one decode
     * token (a plain step) while the head does not run, keeping the trunk's tapped rows of that step
     * in a ring on the card; before the head next runs (and wherever it cannot skip) it refills the
     * drafter's window from the kept rows with context passes of their own. Between block_begin()
     * and block_end():
     *
     *   ctx_keepable  whether the step's rows can be kept: every live entry one row, no drafts, at
     *                 the position after its sequence's kept rows; `rows` the step's rows (mirrors
     *                 included: the ring keeps the step's rows as the trunk tapped them), `live` its
     *                 live entries.
     *   ctx_keep      the step's live rows kept in ring step slot `k` (row i of the step is entry i).
     *   ctx_refill    a context pass (draft_pass -1) over kept rows: each live sequence's last
     *                 `window` kept positions, at most `cap` rows a pass, one entry a sequence at its
     *                 first kept position. `runs` says where each entry's rows are in the ring
     *                 (consecutive slots of one row each). Consumes what it covers; nullptr when no
     *                 kept row is left. Rows of a sequence that ended or was preempted, older than
     *                 the window, or below its drafter group's first held position are dropped
     *                 (`dropped`).
     *   ctx_pending   kept rows not yet refilled or dropped (any slot's). */
    struct CtxRun {
        int32_t dst = 0;      /* the pass's first row of the run */
        int32_t slot = 0;     /* the ring step slot of its first row; each next row is the next slot */
        int32_t row = 0;      /* its row within those steps */
        int32_t n = 0;
    };
    bool ctx_keepable(int64_t* rows, int64_t* live) const;
    int64_t ctx_keep(int slot);
    const RadBatch* ctx_refill(int step, int64_t cap, int64_t window, std::vector<CtxRun>* runs,
                               int64_t* rows, int64_t* dropped);
    int64_t ctx_pending() const;

    const StepPlan&      plan() const { return plan_; }
    /* VRAM audit 26.11. lever SBT's counts (bt_n_: steps trimmed, rows held, prompt rows refused, admissions refused, steps
     * not issued ahead, refill rows deferred, most / fewest rows a trimmed step kept) and the rows the last trim held */
    const int64_t*       bt_counts() const { return bt_n_; }
    /* lever PSG (dev1129 KVS round 2): its counts (tests, the stop line) -- own prompt rows / admissions held, of them admissions, lent
     * pieces returned, steps trimmed, steps not issued ahead */
    const int64_t*       psg_counts() const { return psg_n_; }
    int64_t              bt_fixed_lent_held() const { return bt_fl_; }   /* PRB track 29.11. lever SBF */
    int64_t              bt_held() const { return bt_held_; }
    const BatchBuilder&  batch_builder() const { return builder_; }
    /* tp8 loop P58 (lever CDP): the planned step is a BG lane's carrying only a lone cold prompt's chunks (the frame's bit 128) */
    bool                 cold_bg_step() const { return cold_bg_step_; }
    const ChunkGeometry& geometry() const { return geo_; }
    DraftController&     draft() { return draft_; }
    LookupGate&          lookup_gate() { return lookup_; }
    SchedMetrics         metrics() const;

    /* The observers' copy. Dashboards, scrapers and admin calls read what the engine thread last
     * published, never the scheduler's state behind the step lock, so an observer cannot slow
     * the step. publish() runs on the engine thread once a step (at most every 20 ms while idle),
     * builds the copy under mu_ and swaps it in only if no reader holds the copy's lock; a
     * skipped swap happens at the next call. */
    void                 publish(bool idle);
    SchedMetrics         observed_metrics() const;
    int                  observed_requests(ReqStat* out, int max) const;

    /* plan_chunk's tail-checkpoint rule for each --prefix-resume mode (see the definition). */
    /* `fine`: lever G's tail grid for the request (Request::tail_grid), 0 = the resume grid's own tail. */
    int64_t tail_checkpoint(int64_t target, int64_t fine = 0) const;
    /* Lever G (fn4 sched_tail_grid): the tail grid a request admitted now latches -- the switch's F where the resume is
     * exact with checkpoints and F is a multiple of the quantum, at least kTailMinPiece, and divides the interval, the
     * grid and its origin (so a fine tail lies at least F past the grid point under it); else 0 (counted inert). */
    int64_t tail_grid_now() const;
    /* The fewest rows lever G leaves in a prompt's last piece and in the piece before it: option D's floor (kBiMinPiece
     * in scheduler.cpp), the row count above which no kernel form of the line depends on a piece's rows. */
    static constexpr int64_t kTailMinPiece = 128;
    /* The least recompute a snapshot at a shared head (CacheHit::branch_at) must save each later
     * request for the chunk split that takes it. */
    static constexpr int64_t kSharedHeadMin = 256;
    /* The lowest position tail_checkpoint takes a window snapshot at (ChunkGeometry::window_ckpt),
     * or the interval where that is lower. A prompt reaches it at kWindowSnapshotMin +
     * max(quantum, 16) tokens: 528 at a quantum of 16. */
    static constexpr int64_t kWindowSnapshotMin = 512;
    /* PRB track 29.11. lever SBF, visible for tests: lever SBT's trim (bt_trim) over a plan given whole (it replaces plan_) */
    void bt_trim_for_test(const StepPlan& p) { plan_ = p; bt_trim(); }
    /* Visible for tests: the chunk the scheduler would give a request at `n_computed` under a
     * token budget, and the checkpoint position it will land on (-1 for none). `keep_at` is the
     * request's own checkpoint (Request::checkpoint_at), 0 for none. */
    int64_t plan_chunk(int64_t n_computed, int64_t n_target, int64_t budget,
                       int64_t* checkpoint_pos, int64_t keep_at = 0,
                       const Request* r = nullptr) const;
    /* Visible for tests: `want` tokens of `r` from `n_computed` cut so the chunk ends inside no run
     * the language model reads both ways (RadEncoderDecl::bidirectional): before the run on a
     * quantum, or at its end when the chunk starts in it and `budget` holds that, else 0. A run
     * longer than any step keeps the cut where it falls. `want` unchanged for a program with no
     * such runs. */
    int64_t bidi_fit(const Request& r, int64_t n_computed, int64_t n_target, int64_t want,
                     int64_t budget) const;

    /* The smallest step the prefill stager overlaps, in tokens (0 = no stager), set once by the
     * engine after init. --busy-prefill-chunk keeps a held-back chunk at or above it (busy_cap).
     * Also logs the resolved policy at startup. */
    void    set_stage_rows(int64_t rows);
    /* The shortest prefill that spans, in tokens (0: every one alone in its step), set once by
     * the engine after init. Where routed experts are read from host memory, the arena a spanned
     * step takes is room the experts lose for it, which on a short prompt costs more than the span
     * saves (Engine::serve). */
    void    set_span_min(int64_t tokens);
    /* Lever TI (ds41-pf2, fn4 sched_tail_inner): set once by the engine after init when the snapshot of a row inside a
     * step can be saved whole (Engine::save_checkpoints: no CONV group, or a plugin serving its window,
     * fn4::ckpt_conv_src); without it the switch acts as 0. */
    void    set_tail_inner_capable(bool ok);
    /* Whether the step just planned leaves a prompt with at least the stager's smallest pass still
     * to prefill, so the next step most likely carries a chunk the stager arms for. */
    bool    prefill_continues() const;
    /* Whether a prefill chunk of the step just planned leaves at least the stager's smallest pass of
     * its prompt for a later step, whatever the next step is held to (unlike prefill_continues,
     * which --prefill-interleave turns off while decode rows wait): RADIANCE_STAGE_MIXED=2's test
     * for a mixed pass. */
    bool    prefill_has_more() const;
    /* Visible for tests: the most a prefill chunk at `n_computed` of a `n_target`-token sequence
     * may take of `budget` when `reserve` tokens of other work are still to be planned in the step
     * and `shared` says rows are already planned ahead of it. Returns `budget` when
     * --busy-prefill-chunk is off, or when auto has nothing to reserve. */
    int64_t busy_cap(int64_t n_computed, int64_t n_target, int64_t budget, int64_t reserve,
                     bool shared = false, bool rows_only = false) const;
    /* Where a prefill chunk of a `n_target`-token sequence may end. For a sequence with a runtime
     * window (IKVManager::set_window) a chunk ends at the prompt, and past it the output a
     * recompute replays runs one token a step: the ring rewrites its slots in place, so a
     * multi-token chunk past the floor would overwrite keys its own earlier rows still read, while
     * one token a step attends as its decode step did. Otherwise `n_target`. */
    int64_t chunk_end(const Request& r, int64_t n_target) const;
    /* --prefill-interleave: the decode-only steps that follow a chunk run beside decoding
     * sequences. N as configured; under auto, from the measured step costs (see the definition).
     * Visible for tests, as is note_step_cost, which feeds auto a step's wall time as
     * step_finished does: `chunk` for a step that carried a prefill chunk, else a decode step. */
    int64_t interleave_steps() const;
    void    note_step_cost(bool chunk, double seconds);
    /* Lever CBH, visible for tests: the clock a co-batch hold reads, in microseconds (default: the monotonic clock the live
     * request table reads). Set before the requests it is to time are added. */
    void    set_cbh_clock(std::function<int64_t()> now_us) { cbh_clock_ = std::move(now_us); }
    /* tp8 loop P44 (fn4 sched_srf): steps the rule acted in, of them a prompt alone in a spanned step, plans that left a running
     * prompt out (sat out), admissions held (sched_srf 2), choices skipped by the KV valve (SchedReq::srf_kv). Takes the lock. */
    enum { kSrfSteps, kSrfAlone, kSrfOut, kSrfHeld, kSrfKv, kSrfN };
    void    srf_counts(int64_t out[kSrfN]) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (int k = 0; k < kSrfN; ++k) out[k] = srf_n_[k];
    }
    /* tp8 loop P87 (lever SRB on the pair, fn4 sched_bi_srpt): plans the rule chose in, of them a prompt other than today's plan's
     * (acted), of those a waiting prompt admitted ahead of a running prefill, choices by the age bound, prefix probes, choices whose
     * admission was refused, running prefills' sat-out plans, choices admitted. Takes the lock. */
    enum { kSrbSteps, kSrbAhead, kSrbAdmitAhead, kSrbAged, kSrbProbe, kSrbRefused, kSrbOut, kSrbAdmitted, kSrbSeat, kSrbN };
    void    srb_counts(int64_t out[kSrbN]) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (int k = 0; k < kSrbN; ++k) out[k] = srb_n_[k];
    }
    /* tests: the clock lever SRB's age bound and refusal pause read, in microseconds */
    void    set_srb_clock(std::function<int64_t()> now_us) { srb_clock_ = std::move(now_us); }

    /* qfn-on-ds Q92 (FINDINGS F78; RADIANCE_LOG_STEP_HOST): the step thread's host time inside the LAST step() by phase,
     * filled only while the env is set (host_note_on); the engine prints it beside its own phases. `ev_*` by call site
     * (kEvSite*): every pc_->evict a site made, the ms they took and the entries they freed. `agr` = lever AGR's counters
     * (RADIANCE_SCHED_ADMIT_GATE), cumulative: [0] fresh prompts refused before any restore or eviction (the room gate
     * counted first), [1] walks ended at a refused fresh prompt, [2] fresh prompts the early gate let on. Read on the
     * step thread only (no lock: step() writes it on that thread). */
    enum { kEvPreWait, kEvGate, kEvEnsure, kEvOverdue, kEvGrow, kEvNoa, kEvSites };
    struct HostNote {
        double  step_ms = 0, lock_ms = 0, walk_ms = 0, restore_ms = 0;
        int64_t asked = 0, restores = 0, waiting = 0, running = 0;
        int64_t ev_n[kEvSites] = {}, ev_got[kEvSites] = {};
        double  ev_ms[kEvSites] = {};
        int64_t agr[3] = {};
    };
    bool            host_note_on() const { return hn_on_; }
    const HostNote& host_note() const { return hn_; }
    /* tp8 loop D88 (lever AGR on the pair): the run's admission counters, counted whatever the switches (lanes_note sums
     * them over the lanes' schedulers): requests the walks asked, pc_->restore calls (and their ms; a pipeline node has no
     * host tier, so they copy nothing there), the prefix-cache
     * evictions by call site (kEvSites: calls, entries freed), AGR's refused / walks ended / let on (agr_n_). Read at the
     * note's time on the step thread, as srf_counts. */
    struct AdmitCounts {
        int64_t asked = 0, restores = 0, agr[3] = {};
        int64_t gpb = 0;   /* tp8 loop D94: room-gate refusals asked no eviction (lever GPB) */
        int64_t guc[5] = {};   /* tp8 loop D108: the gate / preempted waits / overdue loops asked no eviction (lever GUC); D119: [3] grow, [4] NOA */
        int64_t ev_n[kEvSites] = {}, ev_got[kEvSites] = {};
        double  restore_ms = 0;
        /* tp8 loop P82: the ms every evict call took by site, and the publish trims (calls, entries, ms) */
        double  ev_ms[kEvSites] = {};
        int64_t trim_n = 0, trim_got = 0;
        double  trim_ms = 0;
    };
    AdmitCounts admit_counts() const {
        AdmitCounts c = adm_;
        for (int k = 0; k < 3; ++k) c.agr[k] = agr_n_[k];
        c.gpb = gpb_n_;
        for (int k = 0; k < 5; ++k) c.guc[k] = guc_n_[k];   /* tp8 loop D108 / D119 */
        return c;
    }
    int admit_gate() const { return agr_; }
    /* tp8 build lane (lever LBP, fn4 pp_lbp 1; item 2): the engine loop, about to plan an idle BG lane with an empty inbox, asks this
     * decode lane to lend NOW the next interval-grid pieces of a running prompt LBG is already lending in pieces (lst.long_bg > 0) -- the
     * lend lane_split_own's LBG walk makes at this lane's next plan (lane_long_bg from n_computed + its rows in flight, to the idle BG
     * lanes the planners name), made at the BG lane's commit instead of up to a decode cycle later. Not for a prompt whose chunk rides
     * this lane's own step in flight, nor while a piece of it waits in an inbox, nor a held / restore / cone-replay / sat-out one. Takes
     * the lock. Returns the pieces lent (0 none); *rows their rows. `srb_order` (tp8 loop PREFILL round 97, lever LBO, fn4 pp_lbp 2): the
     * prompts asked fewest rows left first (ties: running order), not running order. */
    int lbp_pull(int64_t* rows, bool srb_order = false);
    /* tp8 loop PREFILL round 97 (lever LBO): the fewest rows left of the prompts a pull may lend from in this decode lane (-1: none); the
     * lock; counts nothing. lbp_check: one running slot's answer under mu_ (-1 lendable: *p its first row, *left its rows left; -2
     * decoding; else the lbp_why index). */
    int64_t lbp_least_left();
    int lbp_check(int32_t slot, bool mut, int64_t* p, int64_t* left) const;
    /* tp8 build lane (lever LBP): the pulls that lent (calls / pieces / rows) and the calls that found nothing to lend */
    int64_t lbp_n() const { return lbp_n_; }
    int64_t lbp_pieces() const { return lbp_pieces_; }
    int64_t lbp_rows() const { return lbp_rows_; }
    int64_t lbp_none() const { return lbp_none_; }
    /* host tests only (RADIANCE_PP_LBP_TEST_MUT=1): the mutant's pulls that lent while rows of the prompt were in flight -- the pulls that
     * forgot something (the negative control is decided on these, not on any pull: DECODE NOTE 00:10 26.11.) */
    int64_t lbp_mut_ov() const { return lbp_mut_ov_; }
    /* why a running request was passed over by a pull (per request asked): 0 not an LBG prompt (no piece yet), 1 all rows lent or
     * computed, 2 held / a piece waiting in an inbox / its first-token piece out, 3 a restore / bypass / replay / SRF-SRB sit-out /
     * media, 4 its own chunk in this lane's step, 5 no piece (geometry), 6 lane_long_bg lent nothing (KV / room) */
    static constexpr int kLbpWhyN = 7;
    int64_t lbp_why(int k) const { return k >= 0 && k < kLbpWhyN ? lbp_why_[k] : 0; }
    /* tp8 loop D93 (lever FWS): the prefix cache's LRU walks' line (IPrefixCache::walk_summary), read under the step lock -- the
     * lanes' note runs on the engine thread while the lanes plan. Empty: nothing to say. */
    std::string pc_walk_note() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pc_ ? pc_->walk_summary() : std::string();
    }
    /* tp8 loop D98 (RADIANCE_PREFIX_EXACT): the prefix cache's exactness line (IPrefixCache::egn_summary), as pc_walk_note */
    std::string pc_egn_note() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pc_ ? pc_->egn_summary() : std::string();
    }
    /* tp8 loop D110 (reads only): the prefix cache's host time on this lane's scheduler by call site -- a publish (a running
     * prompt's chunk (D55b), its prompt done (D55), a close, a preemption) and a lookup (the admission's adopting one, the
     * preempted wait's, the room gate's estimate, SRB's probe); each runs on the engine's step thread, which issues every lane's
     * passes on a pipeline leader -- and insert_inc's whole publishes by cause (IPrefixCache::inc_summary) */
    enum { kPchPubChunk = 0, kPchPubPrompt, kPchPubClose, kPchPubPreempt, kPchLkAdopt, kPchLkWait, kPchLkRoom, kPchLkProbe, kPchN };
    struct PcHostCounts {
        int64_t n[kPchN] = {};
        double  ms[kPchN] = {}, max_ms[kPchN] = {};
    };
    PcHostCounts pc_host_counts() const { return pch_; }
    std::string pc_inc_note() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pc_ ? pc_->inc_summary() : std::string();
    }
    /* tp8 loop D116 (fn4 pc_entry): the prefix cache's entry in tokens now (a reset may change it), under the step lock; 0: no cache */
    int64_t pc_entry_tokens() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pc_ ? pc_->entry_tokens() : 0;
    }
    /* tp8 loop D102 (RADIANCE_PREFIX_UNREST): the prefix cache's F72 / UNR3 line, as pc_egn_note */
    std::string pc_unrest_note() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pc_ ? pc_->unrest_summary() : std::string();
    }
    /* tp8 loop D89 (lever DLH, fn4 draft_dcap_n + 200): the lane's draft controller, for lanes_note's line of its counts under
     * draft_dcap_n's rows (DraftController::lo_cycles .. lo_at, counted whatever the value). Read at the note's time on the
     * step thread, as admit_counts. */
    const DraftController& draft_ctl() const { return draft_; }
    /* tp8 loop P82: the prefix cache's accounting line body (IPrefixCache::pmr_summary), read under the step lock -- the lanes'
     * note runs on the engine thread while the lanes plan, and the summary walks the cache's snapshot index. Empty: off. */
    std::string pc_note() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pc_ ? pc_->pmr_summary() : std::string();
    }

private:
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
    friend class Engine;
    /* Test-build-only observer at the concrete rollback operation. */
    void set_kv_rollback_test_hook(std::function<void(uint64_t, int, int, int64_t, bool)> hook) {
        kv_rollback_test_hook_ = std::move(hook);
    }
#endif
    Program*      prog_ = nullptr;
    Config        cfg_{};
    ChunkGeometry geo_{};
    KVGeom        kvgeom_{};
    /* Does this model carry recurrent state a prefix hit would have to restore? See admit_one. */
    bool          has_linear_state_ = false;
    /* set_stage_rows: the prefill stager's smallest pass, 0 when it is not armed. */
    int64_t       stage_rows_ = 0;
    /* set_span_min: the shortest prefill a span is taken for, 0 for any. */
    int64_t       span_min_ = 0;
    /* Set by admit_one when it held the admitted chunk back: what it would have taken. */
    int64_t       admit_full_ = 0;
    bool          admit_next_step_ = false;   /* admit_one's refusal is a wait for the next step */
    /* Whether this step's prefill may span (ChunkGeometry::span): set by step() for the step it
     * plans, true only for a prefill alone in its step, and read by plan_chunk. True outside a
     * step, so plan_chunk called directly answers for a span. */
    bool          span_now_ = true;
    /* tp8 loop P44 (fn4 sched_srf, upstream 67cf57b8; read at every step planned): the switch in force; whether the rule acts in
     * this step's plan; this scheduler's running request planned alone (-1: none here); whether the chosen prompt is another
     * lane's (sched_srf 2: every prompt of this lane sits out); the chosen's rows left to plan and its id (a lane under sched_srf 2
     * holds a waiting prompt that is not ahead of it); a request finished beside others since the last step (the next step is
     * planned as today: upstream's follow-up rule); the counts (kSrfN). */
    int           srf_now_ = 0;
    bool          srf_on_ = false;
    int32_t       srf_slot_ = -1;
    bool          srf_away_ = false;
    bool          srf_hold_ = false;
    int64_t       srf_left_ = 0;
    uint64_t      srf_id_ = 0;
    bool          finished_beside_ = false;
    int64_t       srf_n_[kSrfN] = {};
    int64_t       srb_n_[kSrbN] = {};   /* tp8 loop P87 */
    /* The prompt the rule chooses: the fewest rows left to plan, then the lowest id; `dec` = a decode row was seen (the rule
     * does not act). srf_scan adds this scheduler's running requests (`planning`: the one in step(), its running_ bumped past
     * lent rows and lane_out_ beside it; else another lane's, read under the lanes' lock). */
    struct SrfPick {
        int      lane = -1;
        int32_t  slot = -1;
        int64_t  left = 0;
        uint64_t id = 0;
        bool     waiting = false;   /* the chosen is a waiting request (sched_srf 2: its whole prompt) */
        bool     dec = false;
        int64_t  kv = 0;   /* candidates the KV valve skipped */
    };
    /* `waiting`: waiting requests count too (sched_srf 2), by their whole prompt, where this scheduler could admit one */
    void    srf_scan(bool planning, bool waiting, SrfPick& pk) const;
    /* sched_srf 2: the waiting request chosen to run next, admitted this step (its lane's inbox empty: a step of its own) */
    int32_t srf_wslot_ = -1;
    /* sched_srf 2: whether waiting request `w` is held out of this step's admission (every one but the chosen; a preempted
     * request's recompute is admitted as today) */
    bool    srf_holds(const SchedReq& w) const {
        if (!srf_on_ || !srf_hold_ || !w.req || w.req->state == ReqState::Preempted) return false;
        return w.slot != srf_wslot_;
    }
    /* whether running request `slot` (a prefill) sits this step out under the rule */
    bool    srf_sits_out(int32_t slot) const { return srf_on_ && slot != srf_slot_; }
    /* tp8 loop P87 (lever SRB on the pair, fn4 sched_bi_srpt; the Qwen line's SRB under BI 5, qfn-on-ds a5eef820): the switch read at
     * this plan; whether the rule acts in it (it chose a prompt other than today's plan would); the waiting request it admits ahead
     * (-1: a running one was chosen, or none); the running prefills that sit this plan out (planned unchanged at the next) */
    int                  srb_now_ = 0;
    bool                 srb_on_ = false;
    int32_t              srb_wslot_ = -1;
    int64_t              srb_wrest_ = 0;      /* the waiting choice's rows left (its probe's rest) */
    bool                 srb_waged_ = false;  /* the waiting choice came from the age bound */
    std::vector<int32_t> srb_sit_;
    int64_t              srb_logged_ = 0;
    std::function<int64_t()> srb_clock_;   /* tests: the rule's clock in us (default: the monotonic clock arrivals are stamped by) */
    static constexpr int     kSrbProbes = 2;          /* prefix probes a plan */
    static constexpr int64_t kSrbRefuseUs = 200000;   /* a refused choice is not chosen again for 200 ms */
    /* tp8 loop P94 (lever SRB's seat valve, RADIANCE_SCHED_SRB_SEAT=1 at start; unset = today): START 1 lq312-agx65's a1 warm-up -- 1,013
     * waiting choices (1,234 of 1,707 by the 20 s age bound), 1,005 refused at admission, running prefills sat out 15,680 plans, one
     * decode lane at 10-15 prefill steps a minute beside the other's ~100 for three minutes: a waiting choice the pool cannot seat now
     * makes every running prefill of the lane sit the plan out, and 200 ms later the next aged one is chosen. With the valve a waiting
     * candidate the room gate's early count refuses (when that gate is on: admit_one's first test, RADIANCE_SCHED_ADMIT_GATE bit 1) is
     * not chosen -- the plan chooses again without it -- and it, or a choice admit_one refused with kAdmitWait, is skipped until a
     * sequence of this scheduler frees its KV or kSrbSeatMaxUs pass. Only WHEN a chunk runs changes (rule A). */
    bool                     srb_seat_ = [] { const char* e = std::getenv("RADIANCE_SCHED_SRB_SEAT"); return e && e[0] == '1' && !e[1]; }();
    uint64_t                 kv_free_epoch_ = 0;     /* tp8 loop P94: sequences that freed their KV here (free_kv) */
    static constexpr int64_t kSrbSeatMaxUs = 5000000;
    bool    srb_seatable(const SchedReq& w) const;
public:
    /* tp8 loop P94: tests turn the valve on / off (the env is read when the scheduler is made) */
    void    set_srb_seat(bool on) { srb_seat_ = on; }
    bool    srb_seat() const { return srb_seat_; }
private:
    bool    srb_sits_out(int32_t slot) const {
        return srb_on_ && std::find(srb_sit_.begin(), srb_sit_.end(), slot) != srb_sit_.end();
    }
    /* a waiting request ahead of the rule's waiting choice keeps its place this plan (a preempted one is never held: the rule does not
     * choose a waiting prompt while one waits) */
    bool    srb_holds(const SchedReq& w) const {
        if (!srb_on_ || srb_wslot_ < 0 || !w.req || w.slot == srb_wslot_) return false;
        return ahead_of(w.slot, srb_wslot_);
    }
    /* the rule's choice for this plan (step(), under the lock, after the hold / NOA / span decisions); sets srb_on_ / srb_wslot_ /
     * srb_sit_ and the counts */
    void    srb_choose(bool hold_prefill);
    /* sched_srf: the rule's choice for this step (step(), under the lock); sets srf_on_ / srf_slot_ / srf_away_ / srf_hold_ */
    void    srf_choose(bool after_finish);
    /* Lever BI's chunking (RADIANCE_SCHED_BI_CHUNK at start; 0 = today): a prefill chunk whose rows do not depend on what
     * else is in the step, or none this step (bi_chunk_plan). */
    int           bi_chunk_ = 0;
    /* Lever DST (fn4 sched_interleave / sched_mixed_tok, read at every step planned): the decode-only steps after a
     * chunk beside decoding sequences in force (--prefill-interleave's value until the switch is set; -1 auto), and
     * the budget of a step that is not a lone prefill's span step (ChunkGeometry::shared_tok until the switch is set,
     * never above it). dst_grid(): under sched_bi_chunk 3 / 4 with a smaller budget, the cut grid that budget holds
     * (0: none smaller than the policy's own). */
    int64_t       il_now_ = 0;
    int64_t       mixed_now_ = 0;
    int64_t       dst_grid() const;
    /* sched_short_bypass in force (0 off), and its counts (fn4 GET "dst") */
    int64_t       bypass_now_ = 0;
    int64_t       bypass_total_ = 0;   /* sched_bypass_total in force (0: one-piece requests only) */
    int64_t       bypass_piece(SchedReq& s, const Request& r, int64_t target, int64_t room, int64_t* ckpt);
    int64_t       n_bypassed_ = 0, n_bypass_refused_ = 0;
    /* Lever NOA (fn4 sched_noa, read at every step planned): the switch in force; whether it acts on the step being planned
     * (sched_bi_chunk 3 / 4, a shared step: not a span step, not a held one); whether that step displaces the other
     * running prefills for a starved request (SchedReq::noa_starved); the slots the bypass's running loop counted as held
     * this step; its counts (fn4 GET "noa"). noa_room(): the step's max_tok room for a prefill D turned away beside
     * another prefill already planned, 0 when NOA does not act, no prefill is planned yet, or (sched_noa 1) the step
     * already carries a NOA piece. */
    int           noa_mode_ = 0;           /* sched_noa in force: 0 off, 1 one piece a step, 2 as many as fit */
    /* Lever G (fn4 sched_tail_grid, read at every step planned; a request latches it at admission): the switch in force
     * and GET "tailgrid"'s counts -- latched, tails, tail_rows, resumes, resume_rows_saved, rejoins, inert,
     * declined. */
    int           tail_grid_sw_ = 0;
    mutable int64_t tg_n_[8] = {};
    /* Lever TI (fn4 sched_tail_inner, read at every step planned): the switch in force (0 unless capable), whether the
     * engine can save a snapshot inside a step, and the rows a chunk may run whole to take lever G's tail inside it (the
     * room of the step being planned, set around bi_chunk_plan / bypass_piece's plan_chunk; unbounded elsewhere, where
     * plan_chunk's own budget is the room). */
    int           tail_inner_sw_ = 0;
    bool          tail_inner_ok_ = false;
    int64_t       ti_limit_ = INT64_MAX;
    /* tp8 loop P128 (lever CONE1, sched_tail_inner = R rows): a planned piece's outcome, counted once a (request, piece start)
     * -- plan_chunk runs for the same piece several times a step (probes, the lanes' walk) -- into fn4's GET "cone1":
     * 0 = run through the prompt's end (the cone in one pass), 1 = the rest did not fit the room, 2 = a target in the way. */
    mutable uint64_t cone1_last_id_ = 0;
    mutable int64_t  cone1_last_at_ = -1;
    mutable int      cone1_last_kind_ = -1;
    void cone1_note(uint64_t id, int64_t at, int kind) const;
    /* A request has latched the lever in this process: snapshots off the resume grid may exist (admit_one's short-resume
     * rule and plan_chunk's off-grid start act only then, so the switch at 0 from start is today's scheduler). */
    bool          tg_seen_ = false;
    bool          noa_step_ = false, noa_disp_ = false;
    int64_t       noa_pieces_now_ = 0;     /* NOA pieces planned in the step being planned */
    std::vector<int32_t> noa_held_;
    /* admitted, pieces, rows, displaced, waited, steps, steps by prefill entries 1 / 2 / 3 / 4+ (fn4::kNoaCounts) */
    int64_t       noa_n_[10] = {};
    int64_t       noa_room() const;
    /* Lever CAP48 (fn4 sched_row_cap, read at every step planned; RADIANCE_DECODE_ROW_CAP is its value at start): the cap
     * in force (0 off), its counts (fn4 GET "cap": steps_capped, drafts_trimmed, ahead_capped, steps_over, steps_gt48,
     * max_rows, decode_steps), and its two notes, each said once (the cap below --max-num-seqs; a step it had to leave).
     * cap_rows(): hold plan `p`'s decode rows (its entries that are not prefill, each 1 + n_spec rows) to cap_now_ by
     * trimming drafts, the deepest first, the later entry first among equal depths; `ahead`: p is the step issued ahead
     * (step_next). Returns the drafts it trimmed. */
    int           cap_now_ = 0;
    int64_t       cap_n_[7] = {};
    bool          cap_seq_noted_ = false, cap_over_noted_ = false;
    int64_t       cap_rows(StepPlan& p, bool ahead);
    void          cap_seq_note(int64_t max_seqs);   /* the cap below --max-num-seqs, said once */
    /* VRAM audit 26.11. track B, lever SBT (RADIANCE_STEP_BT_TOKENS, BatchBuilder::bt_fits): the composition rule -- a step's
     * rows x its block-table pitch inside every capped group's region, inflated for the step's derived passes. Inert (every
     * call returns at its first test) while nothing is capped. bt_trim(): after the whole plan (lanes' cut included), a plan
     * past the rule keeps its own prompt rows and takes its decode rows and lent pieces back in order of how many steps the
     * rule held each one (longest first), then plan order, while the rule holds; the rest wait a step (a decode row: as one
     * the budget left; a lent piece: back in the inbox, as a failed build's). So a long row and the rows it crowds out take
     * turns. bt_prefill_fits(x): this plan's own prompt rows (+ x unless null) inside the rule (the plan's points that add a prompt row
     * ask it before its KV: such a row waits a step, an admission is refused as a full step). bt_wait_: seq -> (steps held
     * in a row, plan tag of the last). bt_held_: rows the last trim held -- no step is issued ahead while it is not 0 (the
     * held rows' turn is the next step()'s). Counts (bt_n_): steps trimmed, rows held, prompt rows refused, admissions
     * refused, steps not issued ahead, refill rows deferred, the most rows a trimmed step kept, the fewest. */
    void          bt_trim();
    bool          bt_prefill_fits(const StepEntry* x) const;
    StepEntry     bt_probe(const Request& r, int64_t ctx, int64_t n) const;
    std::unordered_map<uint64_t, std::pair<int32_t, int64_t>> bt_wait_;
    int64_t       bt_held_ = 0;
    int64_t       bt_n_[8] = {};
    bool          bt_noted_ = false;
    /* PRB track 29.11. lever SBF (bt_trim): fixed lent pieces held because the fixed rows alone were past the rule, its line once */
    int64_t       bt_fl_ = 0;
    bool          bt_fl_noted_ = false;
    mutable StepPlan bt_tmp_;
    /* Lever PSG (dev1129 KVS round 2, RADIANCE_KVRAM_PSR_GUARD=1 beside lever PSR; kvram.h kvram_psg_tokens): the step-composition
     * guard -- a step's prompt sequences' histories (ctx + rows, each rounded up to the latent's largest block, + one block) inside
     * the latent slot cache, unless the step has one prompt sequence. Its own prompt rows are asked where lever SBT asks them
     * (bt_prefill_fits: such a row waits a step, before its KV; an admission is refused as a full step), lent prompt pieces after
     * the whole plan (psg_trim: back to their inbox, longest held kept first), the step issued ahead not issued past it.
     * bt_gate(): SBT capped or PSG on (the SBT sites' gate). psg_n_: own prompt rows held, admissions refused, lent pieces
     * returned, steps trimmed, steps not issued ahead; psg_wait_: seq -> steps its lent piece was returned in a row. */
    bool          bt_gate() const;
    bool          psg_fits(const StepPlan& p, const StepEntry* x) const;
    void          psg_trim();
    mutable int64_t psg_n_[5] = {};
    std::unordered_map<uint64_t, int32_t> psg_wait_;
    /* Lever CBH (fn4 sched_cb_hold_ms / sched_cb_hold_k, read at every step planned; RADIANCE_SCHED_CB_HOLD_MS / _K their values
     * at start): the hold in force (ms, 0 off) and K; whether a hold stands and since when (cbh_now); its counts (fn4 GET "cbh",
     * kCbhCounts: holds, by_k, by_timeout, by_idle, by_other, hold_ms, held_steps, cob_steps, cob_newcomers, single_steps; the
     * holds' wall summed in cbh_us_). cbh_decide(): what the waiting queue asks of the step being planned at `now` (kCbhHold:
     * hold its admission; kCbhNone: nothing to hold; else the reason a hold ends, the count's index), side-effect free.
     * cbh_release(): a step that admits as today -- the standing hold ended for `reason`, every fresh waiting request
     * marked asked. */
    enum : int { kCbhNone = -1, kCbhHold = -2, kCbhByK = 1, kCbhByTimeout = 2, kCbhByIdle = 3, kCbhByOther = 4 };
    int           cbh_ms_ = 0, cbh_k_ = 2;
    bool          cbh_on_ = false;
    int64_t       cbh_t0_us_ = 0, cbh_us_ = 0;
    int64_t       cbh_n_[10] = {};
    std::function<int64_t()> cbh_clock_;
    int64_t       cbh_now() const;
    int           cbh_decide(int64_t now) const;
    void          cbh_hold(int64_t now);
    void          cbh_release(int reason, int64_t now);
    int64_t       bi_chunk_plan(SchedReq& s, const Request& r, int64_t target, int64_t room, int64_t* checkpoint_pos,
                                bool share = false);
    IKVManager*   kv_ = nullptr;
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
    std::function<void(uint64_t, int, int, int64_t, bool)> kv_rollback_test_hook_;
#endif
    IPrefixCache* pc_ = nullptr;

    /* Does a prefix-cache hit leave a hole in a block drafter's own KV? Only if some paged group
     * is neither prefix-cached nor restored from the window snapshot. prefix.cpp skips windowed
     * groups, so a windowed drafter the snapshot does not carry has K and V only from the hit
     * position and must wait for its window to slide past it. A full-attention drafter's group is
     * cached like the trunk's and its floor is 0; treating it as windowed would stop drafting for
     * good, since it has no window to slide. Read off IPrefixCache::cached_groups() and
     * IKVManager::window_snapshot() so prefix.cpp's and the KV manager's rules live in one
     * place. */
    bool          hit_holes_draft_ = true;
    /* Does a hit leave a hole in the trunk: a paged group with a trunk layer (bound below
     * meta.n_layers; drafter layers bind from `base_layer` up) that the cache does not index and
     * no checkpoint slot carries? Unlike a drafter hole, recomputing the tail cannot repair it;
     * every hit is refused (admit_one). */
    bool          hit_holes_trunk_ = false;
    /* The end-of-generation ids, sorted and unique (set_eog), and a lookup in them. */
    std::vector<int32_t> eog_;
    bool          is_eog(int32_t id) const;
    /* A windowed trunk group, which the cache does not index: a hit stands only where it resumes
     * at a window snapshot (IKVManager::has_window_snapshot), which restores the window. */
    bool          hit_needs_window_ = false;
    /* R-SWA: the groups whose KV manager carries per-sequence runtime windows, with the W a
     * sequence is armed with (IKVManager::runtime_window_tokens). Empty for every model that does
     * not declare one, in which case admission and commit are exactly as before. A sequence with
     * one keeps its prompt as a reference and decodes into a ring after it; it is excluded from
     * prefix publish, checkpoints and speculation (the window is runtime data). */
    struct RswaWindow { int32_t group = -1; int64_t tokens = 0; };
    std::vector<RswaWindow> rswa_windows_;
    /* Draft refill: the drafter's window where a hit can leave a hole in a windowed block
     * drafter's cache, else 0. The drafter would be declined until its window slid past the hole,
     * which on a chat's follow-up turn is most of the reply, so the hit ends one window before the
     * prompt's end (HitCap) and the recompute fills the drafter's window too. Output is unchanged.
     * A hit whose nearest checkpoint below that point gives back more than two windows is kept
     * whole. */
    int64_t       draft_refill_ = 0;
    /* A serial head with no cache of its own (rad_drafter_shared_kv). It owes no history, so
     * serial_begin gives it one row per drafting sequence and none otherwise, and its rounds stay
     * at the committed position (advance.h). False and 0 for every other drafter. */
    bool          serial_shared_ = false;
    int32_t       serial_rot_shift_ = 0;
    /* A tree drafter (rad_drafter_tree): every trunk plan is StepPlan::spec_is_tree. */
    bool          tree_ = false;
    BatchBuilder  builder_;
    DraftController draft_;

    /* Where this sequence's block-drafter cache begins; block_begin's guard reads it and
     * block_end records it. */
    int64_t draft_floor(const SchedReq& s, int64_t ctx_len) const {
        if (s.draft_hi != 0 || s.draft_lo != 0) return s.draft_lo;
        return hit_holes_draft_ ? ctx_len : 0;
    }

    /* The window a sequence may draft into: the configured depth, or under the adaptive window
     * min(D, its stop) (DraftController::window_for, which starts the estimate on first use).
     * Every site that caps a proposal applies it: step(), set_draft(), expect_draft() and the
     * rounds in serial_begin(). With the policy off it is next_depth(). */
    int draft_cap(SchedReq& s) const {
        const int w = draft_.adaptive() ? draft_.window_for(s.adapt) : draft_.next_depth();
        if (conf_gen_ == 0 || s.conf_gen != conf_gen_ || s.conf_n < 0) return w;
        if (s.conf_rep) return s.conf_n < draft_.next_depth() ? s.conf_n : draft_.next_depth();
        return s.conf_n < w ? s.conf_n : w;
    }
    /* The confidence gate's generation (set_draft_conf); 0 before the first. */
    uint32_t conf_gen_ = 0;

    /* The step's head depth D is chosen once per cycle by draft_cycle(), the first thing step()
     * and promote_next() do. A proposal passes four sites that must agree on it: the verifying
     * plan, the drafting rounds, expect_draft() and set_draft(). A commit or a disconnect changes
     * the running set mid-cycle, so a D read live could move between them; held, a proposal
     * drafted under one D and planned under the next is only ever cut shorter.
     *
     * `draft_est_` is the list plan_step reads, reserved at init so the step path does not
     * allocate. */
    std::vector<DraftAdapt*> draft_est_;
    void    draft_cycle();

    /* The built-in prompt-lookup drafter (scheduler.cpp, ngram.h). Fills s.draft and returns how
     * many tokens it proposed; 0 when the sequence has no repeated pattern to extend. It tries
     * --spec-ngram-max down to --spec-ngram-min tokens, longest first. `match`, if given, gets how
     * far the match behind the proposal runs back (NgramIndex::propose), -1 when the proposal did
     * not come from the index (--debug-draft-oracle). */
    int draft_ngram(SchedReq& s, int depth, int* match = nullptr) const;
    /* The same lookup into `out` rather than s.draft, the match counted up to `match_cap`; never the
     * oracle's ids. For the hybrid, which must not touch a head's published proposal until it
     * takes the lookup's. */
    int lookup_into(SchedReq& s, int depth, int32_t* out, int* match, int match_cap) const;

    /* The hybrid (RADIANCE_DRAFT_HYBRID=1 at start, fn4 draft_hybrid): beside a draft head, a
     * sequence whose prompt lookup matches at least hybrid_match_ tokens back verifies the lookup's
     * proposal instead of the head's. A long match is a copy (an edit re-emitting a region, a quoted
     * block, a repeated structure), where the lookup's drafts come true far more often than a
     * head's, and cost no head pass. The head still drafts every sequence; its proposal is the one
     * replaced. The lookup needs the sequence's text up to the anchor, which the host has only after
     * the commit, so a step issued ahead (which verifies the card's proposals before the commit) is
     * not issued while a running sequence's last match was long: that step is planned by step()
     * instead, after the commit, where the lookup and the head's proposal are both known.
     * hybrid_match_ is RADIANCE_DRAFT_HYBRID_MATCH (or fn4 draft_hybrid_match), LookupGate's
     * kLongMatch by default. A lookup proposal is the whole window (next_depth()), not the head's
     * estimate of the sequence, and stays out of that estimate (commit). The counts are for the fn4
     * report. */
    bool    hybrid_ = false;
    int     hybrid_match_ = LookupGate::kLongMatch;
    int64_t hybrid_lookup_ = 0, hybrid_head_ = 0, hybrid_unahead_ = 0;
    /* tp8 loop D80c (set_post_away / post_why_n): the engine thread's own counters (step_next_post runs under mu_) */
    bool    post_away_ = false;
    int64_t post_no_[kPostNoN] = {};
    int64_t post_away_n_ = 0;
    /* Drafts verified and accepted, the head's and prompt lookup's (fn4 "accept"). */
    int64_t acc_head_d_ = 0, acc_head_a_ = 0, acc_look_d_ = 0, acc_look_a_ = 0;
    /* DRAFTER track round 129, probe FRSP (start env RADIANCE_DRAFT_FRS_PROBE=FILE[:M1,M2,M3,M4]; log only, the served
     * stream unchanged): what lever FRS-L -- the drafter head + walk over each TP rank's top-M rows of ITS OWN vocabulary
     * shard -- would cost in accepted drafts. FILE = i32 [n_vocab], a token's place in its shard's ranking (INT32_MAX:
     * unranked; M <= place = outside the kept set). frsp_row (fn4 "frs_probe", each lane adds its own): per committed
     * decode row with head drafts the rows, drafts, accepted drafts, tokens (1 + accepted); per M: lost = a - j* (j* the
     * first ACCEPTED draft outside the set: the restricted walk proposes another token there and the accepted run ends;
     * positions before j* are the same argmax over a subset holding it), out = proposals outside the set among the checked
     * positions (<= a), alt = rows with no accepted draft outside whose first rejected draft is outside and the verified
     * token inside (where the restricted walk MIGHT do better: an upper count, not a gain). Chains only (a tree's path:
     * lost / out, no alt). */
    std::vector<int32_t> frsp_rank_;
    int     frsp_nm_ = 0;
    int32_t frsp_m_[4] = {};
    /* Lever DL (set_lend_view). The lend's state and transition count as the cycle opened
     * (draft_cycle), the cycles since its last transition, and the counters for the fn4 report:
     * cycles planned while lent; decode steps while lent, plain and drafting (a probe reading the
     * drafter's experts over the link), and steps while the slab moved, each with their wall ms. */
    std::function<int(uint64_t*)> lend_view_;
    bool     lend_capable_ = false;
    int      dl_state_ = 0;
    uint64_t dl_changes_ = 0;
    int64_t  dl_cycles_ = 0;
    int64_t  lent_cycles_ = 0, lent_plain_steps_ = 0, lent_probe_steps_ = 0, transit_steps_ = 0;
    double   lent_plain_ms_ = 0.0, lent_probe_ms_ = 0.0, transit_ms_ = 0.0;
    bool    hybrid_on() const { return hybrid_ && draft_head_ && debug_oracle_.empty(); }
    /* The deployment declares a draft head (serial or block) that drafts chains. Not a tree head:
     * a tree is verified only on a step issued ahead (Engine::step_loop), and the hybrid plans the
     * steps behind a long match after the commit, where a neighbour's tree could not be verified. */
    bool    draft_head_ = false;
    /* Prompt lookup is the deployment's only drafter and --draft-window adaptive is on: its
     * proposals feed each sequence's estimate and are capped by its window, as a head's are. */
    bool lookup_adapt_ = false;
    /* Prompt lookup is the deployment's only drafter: each proposal is verified only when its
     * sequence's record says it pays for its verify rows at the measured step cost (lookup.h).
     * Beside a draft head the lookup only fills in for a sequence the head declines, and is
     * left to the head's window. */
    bool       lookup_gate_on_ = false;
    LookupGate lookup_;
    /* Decode rows and expected tokens of the step being planned, for the gate: a decode row
     * counts once up front, and each verified proposal adds its drafts and expected yield. */
    int64_t    gate_rows_ = 0;
    double     gate_tokens_ = 0.0;
    /* --debug-draft-oracle (draft_ngram): a fixed continuation the lookup proposes from instead,
     * with kDebugMiss of the drafts corrupted, so a verify accepts and rejects at every depth on
     * any model. Beside a draft head it also replaces each proposal the head publishes
     * (set_draft), at the head's own count, so the verify runs at the head's shape. A test
     * harness; empty when not given. */
    std::vector<int32_t>    debug_oracle_;
    static constexpr double kDebugMiss = 0.3;
    /* The harness's ids n.. (n the sequence's committed output length), at most `depth`, fewer
     * past the file's end; each replaced by its neighbour id where a hash of (n, position) falls
     * under kDebugMiss. Returns how many it wrote to `out`. */
    int debug_oracle_ids(int64_t n, int depth, int32_t* out) const;

    /* The step lock: this scheduler's own, or lane 0's for a pipeline lane (the constructors). */
    std::mutex  own_mu_;
    std::mutex& mu_;

    SchedMetrics metrics_locked() const;
    int          requests_locked(ReqStat* out, int max) const;
    /* The published copy and its lock (publish()). The scratch pair is the engine thread's, filled
     * under mu_ and then swapped with the published pair, so a publication allocates nothing once
     * the vectors have grown to the request count. */
    mutable std::mutex   pub_mu_;
    SchedMetrics         pub_m_;
    std::vector<ReqStat> pub_reqs_;
    SchedMetrics         scratch_m_;
    std::vector<ReqStat> scratch_reqs_;
    int64_t              pub_at_us_ = 0;

    std::vector<std::unique_ptr<SchedReq>> reqs_;   /* by slot */
    std::vector<int32_t> free_slots_;
    std::vector<int32_t> free_cards_;   /* card indices not held by any sequence; see SchedReq::card */
    std::unordered_map<uint64_t, int32_t> by_id_;

    /* Both kept sorted by (priority desc, arrival asc). running_ is sorted so the preemption
     * victim is the back; waiting_ so admission takes the front. */
    std::vector<int32_t> running_;
    std::vector<int32_t> waiting_;
    std::vector<uint64_t> completed_;
    /* StepResult's counts for the step being committed: the ids whose prompt it completed, and the
     * requests it ended. Reset at every commit. */
    std::vector<uint64_t> last_prefill_ids_;
    int                   step_finished_ = 0;

    /* Requests whose release waits on something that still refers to them (a deferred reap or a
     * deferred free). A count, so the sweeps cost nothing on the steps where there are none. */
    int      n_deferred_ = 0;
    /* Items a waiting request needs encoded, in the order its requests reached the queue's head;
     * each at most once (Item::queued). mu_ held. */
    std::vector<std::shared_ptr<mm::Item>> enc_want_;
    /* Are all of this request's items encoded? The ones that are not are queued for the encoder. */
    bool media_ready(SchedReq& s);

    /* Set by shutdown(); add() refuses from then on. */
    bool     closed_ = false;
    const char* closed_reason_ = "";
    int      closed_status_ = RAD_E_STATE;

    /* The longest sequence (prompt plus output) this deployment can address. The batch builder's
     * block tables and the rotary tables are sized for it, so no position at or past it may be
     * scheduled, whatever max_tokens a request carries. */
    int64_t  ctx_limit_ = 0;
    /* The longest sequence the KV pool can ever hold alone, when that is less than ctx_limit_,
     * else -1; and the refusal a longer prompt gets, naming it (a sink keeps the pointer, so it
     * lives here). See add_locked. */
    int64_t     pool_tokens_ = -1;
    std::string pool_refusal_;
    /* fail_prefilling()'s message; a sink keeps the pointer until the HTTP thread writes it. */
    std::string stream_why_;

    /* Scratch for a prefix-cache hit's block ids, one row per cached group. Reserved at init so
     * an admission does not reach the allocator. */
    std::vector<std::vector<int32_t>> hit_blocks_;
    /* Scratch for publishing a finished sequence into the prefix cache. Reused so close_request
     * does not allocate per completion. */
    std::vector<std::vector<int32_t>> pub_blocks_;

    StepPlan plan_;
    StepPlan plan_next_;
    bool     next_open_ = false;
    bool     next_numbered_ = false;   /* tp8 dev D10: step_next took its number (lanes) */
    /* Is a step the card may still be running holding this request? */
    bool in_step(const SchedReq& s) const {
        /* tp8 S5: or a piece of its prompt rides in another lane's step (SchedReq::lent; 0 on one lane) */
        return (step_open_ && s.entry >= 0) || (next_open_ && s.entry_next >= 0) || s.lent > 0;
    }

    /* The serial drafter's rows, valid between serial_begin() and serial_end(). */
    struct SerialSeq {
        uint64_t       seq = 0;
        int32_t        slot = -1;
        int32_t        card = -1;
        int32_t        hist_row = -1;   /* the trunk row the history pass starts at */
        int32_t        hist_n = 0;      /* how many positions it has to fill, 0 for none */
        int64_t        hist_pos = 0;    /* the head index that first row is */
        /* The verify step this row continues from, as the card's advance reads it (advance.h):
         * whether it sampled, the token row of its first verified position, its first sampled
         * row, and how many history positions come before the verified ones. */
        bool           dev = false;
        int32_t        dev_tok = 0;
        int32_t        dev_out = -1;
        int32_t        lead = 0;
        /* Its index among the drafting rows, or -1 for a row that only owes history (e.g. a
         * sequence mid-prompt, with hidden states but no token to draft from). */
        int32_t        draft_idx = -1;
        /* No Request* here, as for BlockSeq: serial_batch reads serial_ after the lock was
         * released and retaken. */
        /* The furthest position round 1 can write at: the verify step's last position, reached
         * when every draft is accepted. The card knows the real one; this bounds it. */
        int64_t        base_pos = 0;
    };
    std::vector<SerialSeq> serial_;
    StepPlan            serial_plan_;

    /* The block drafter's rows, valid between block_begin() and block_end(): one per entry of the
     * trunk step just run, in order, with `ctx_len`/`n_tokens` mirroring it. The drafter reads
     * the trunk's tapped hidden states positionally from its own buffer, so row i must be the
     * trunk's row i. `can_draft` says whether the row also gets a query pass. */
    struct BlockSeq {
        uint64_t       seq = 0;
        int32_t        slot = -1;
        int32_t        card = -1;
        int32_t        ctx_len = 0;
        int32_t        n_tokens = 0;
        int32_t        n_spec = 0;        /* the trunk entry's drafts: a tree verify when > 0 */
        int64_t        base_pos = 0;      /* the anchor's position: the sequence's next one */
        bool           can_draft = false;
        /* On the card: the anchor's position is the card's, and `base_pos` the furthest it can
         * be (Scheduler::block_begin). */
        bool           dev = false;
        /* A placeholder: the trunk step finished this sequence, so it has no KV and drafts
         * nothing, but keeps its row so later rows stay aligned with the trunk's. The pass stores
         * nothing for it (a negative slot is padding). */
        bool           mirror = false;
        /* No Request* here: block_ is read by later passes with the lock released in between,
         * and a disconnect could free the Request. Rows hold `slot` plus `seq`, resolved through
         * block_req(). */
    };
    std::vector<BlockSeq> block_;
    bool               block_may_draft_ = false;   /* block_begin's may_draft (block_head_runs) */
    /* The drafter's own paged group (bound at the trunk's layer count and above; -1 none): the floor
     * a refill's positions keep to (ctx_refill). */
    int32_t            draft_group_ = -1;
    StepPlan           block_plan_;
    int32_t            block_len_ = 0;
    int32_t            block_depth_ = 0;   /* tokens proposed; the head takes the last this many */
    bool               block_front_ = false;   /* lever DHD: ... the first this many (block_begin's `front`) */
    /* `block` - 1 copies of the drafter's mask token, which a query entry's `draft` points at:
     * token_at() walks prompt ++ output ++ draft, so the mask positions come from the accessor
     * every other pass uses. */
    std::vector<int32_t> block_mask_;
    /* The step counter: this scheduler's own, or lane 0's for a pipeline lane. */
    int      own_step_ = 0;
    int&     step_;
    /* tp8 S5: this scheduler's lane and the set it belongs to (null: one lane, the published path). */
    int      lane_ = 0;
    int      n_lanes_ = 1;
    LaneSet* lanes_ = nullptr;
    /* Lanes: the sequences whose plans this step() bumped past their lent rows (restored on its way
     * out), and the cross-lane halves of step() (lanes.cpp). */
    std::vector<std::pair<int32_t, int32_t>> lane_bump_;
    std::vector<int32_t> lane_out_;
    /* preempt_back() left the back alone: a piece of its prompt is in flight in another lane */
    bool     lane_preempt_refused_ = false;
    /* tp8 prefill P0: one counted reason (LaneSet::kWhyN) for request `s`, in the set and in its own line */
    void lane_why(SchedReq& s, int k);
    /* tp8 prefill P0: the leader's line for a prompt whose chunks went over the lanes, at its first token */
    void lane_prompt_note(SchedReq& s);
    int64_t  lane_reserved_ = 0;   /* the inbox rows lane_reserve set aside this step */
    /* tp8 loop D53 (lane_take_inbox): pieces left in this lane's inbox because an earlier piece of their sequence was not taken
     * yet (the run's count), and since when (mono us) the current wait lasts (0: none) */
    int64_t  lane_order_waits_ = 0, lane_order_wait_us_ = 0;
    /* tp8 loop F71 (on by default since tp8 loop F83, 22.11.; RADIANCE_PP_PLAN_RESERVED=0 at init = the rule before): lane_reserved_
     * counts as planned where a plan may take the step's max_tok room (lever NOA's room, option D's over-budget first prefill), so the
     * inbox pieces lane_take_inbox appends never take the step past max_tok. room_taken() = the rows those rules see as planned. */
    bool     plan_reserved_ = true;
    /* tp8 loop F83 (RADIANCE_PP_INBOX_DEFER=0 at init = as before): lane_take_inbox keeps only the lent pieces that fit beside this
     * lane's own plan within max_tok; the rest wait in its inbox for its next step (as D47's / D53's waits). Only where the plan
     * would otherwise be refused by the build and re-planned unchanged (the F83 livelock); inbox_defer_n_ = such steps. */
    bool     inbox_defer_ = true;
    int64_t  inbox_defer_n_ = 0;
    /* tp8 loop P86 (lever LBA): + the rows LBG's early walk took out of the plan (lba_rows_), so BI's over-budget rule and NOA's room
     * see the step as without the lever; LBA's own asks take those rows (scheduler.cpp, the admission walk). tp8 loop P107b (HRB): only
     * the rows of them that still count (lba_kept_; = lba_rows_ unless pp_long_bg + 32768 / + 65536 gave some back to the budget) */
    int64_t  room_taken() const { return plan_.n_tok + lba_kept_ + (plan_reserved_ ? lane_reserved_ : 0); }
    void    lane_plan_begin();
    void    lane_plan_end();
    int64_t lane_reserve(int64_t budget);
    void    lane_take_inbox();
    void    lane_split_own();
    /* tp8 loop P58 (lever CDP): this lane's plan holds no decode row and no other lane runs a sequence of its own (the lanes' lock held) */
    bool    lane_cold_alone() const;
    /* tp8 loop P70: entry e (its snapshot reserved) may skip the snapshot-commit hold -- fn4 pp_snap_head 1, a cut W(h > 0, t), the
     * snapshot at the entry's end, not its prompt's last chunk, not a cone replay, and its sequence started from a prefix hit */
    bool    snap_head_ok(const StepEntry& e, const Request& r) const;
    /* tp8 loop P58: this step (a BG lane's) carries only chunks a lone cold prompt lent it under fn4 pp_cold_bg 1 -- its frame's bit
     * 128, so the follower runs it whole as a decode lane's step (set by lane_take_inbox at every plan) */
    bool    cold_bg_step_ = false;
    void    lane_split_mixed(StepEntry& e);   /* tp8 dev M5b */
    bool    lane_split_bg(StepEntry& e, int* why = nullptr);   /* tp8 dev M8 (RADIANCE_PP_BG_LANE=1): e lent whole to the BG lane */
    bool    bgh_hold();   /* tp8 loop D146b (lever BGH): this BG lane holds its one whole newcomer for company (the lock is held) */
    bool    lane_bg_hold(StepEntry& e, int why);   /* tp8 dev D11 (RADIANCE_PP_BG_HOLD_MS): e left out of this step for the BG lanes */
    /* tp8 loop P77 (lever RBH, fn4 pp_bg_restore 2): restore entry e, which no BG lane takes now, is held for one (true: the caller drops
     * it) -- its restore set back on its request and the snapshot pinned once -- while LaneSet::long_hold_ms() from its first hold runs;
     * false: the switch below 2, not a restore, the pin refused or the bound run out (then the entry runs home and the hold's pin, if
     * any, is released after this step: rbh_unpin_) */
    bool    lane_rbh_hold(StepEntry& e);
    /* tp8 loop P77: the request's held-restore pin released now (it leaves, is preempted or its hit is given back) */
    void    rbh_release(SchedReq& s);
    /* tp8 loop P77: an entry restoring from slot `rst` was lent (its piece pinned the slot itself): the hold's pin, if this request held
     * one, is released and counted lent */
    void    rbh_lent(SchedReq& s, int32_t rst);
    /* tp8 loop P107: a time-hold episode of `s` (LBG's time hold or RBH's, from its first hold, not restarted by a re-arm) ended now --
     * its chunk lent (true) or run home in this plan (false); counted on its lanes line and LaneSet's P107 counts. Nothing open: nothing. */
    void    long_ep_end(SchedReq& s, bool lent);
    /* tp8 loop P107: this lane's plans (Scheduler::step bumps it first), the tag a time hold's expiry leaves on its request
     * (SchedReq::long_exp_tag) so a second LBG walk of the same plan (lever LBA's early walk, then lane_split_own's) sees it */
    uint64_t plan_tag_ = 0;
    void    lane_bg_drop(const std::vector<size_t>& at);
    /* The chunk an idle engine (one process, this prompt alone) plans from position `n` of `r`, and the snapshot its
     * end takes (as bi_chunk_plan's alone piece; lever PSK design 2's targets applied): the one-process grid */
    int64_t lane_alone_chunk(const SchedReq& s, Request& r, int64_t target, int64_t n, int64_t* ckpt, bool no_span = false);
    /* tp8 loop P59b (lever LBG, fn4 pp_long_bg N): entry e -- this decode lane's chunk of a prompt that continues past it, beside its
     * decode rows -- planned again from e.ctx_len as interval-grid pieces lent to the first N idle BG lanes (1), or held out of this
     * step while pieces of it are in flight and no BG lane is idle (2); 0: e stays (today's MIXED step). 1 / 2: the caller drops e.
     * tp8 loop R79: `lbn` (pp_long_bg + 32) -- no time hold (RADIANCE_PP_LONG_BG_HOLD_MS acts as 0); `lbt` -- e was planned through
     * this lane's --prefill-interleave hold for the idle BG lanes only (lane_lbt_plan): nothing lent is 3 (dropped, never home, no
     * hold or home counted). */
    int     lane_long_bg(StepEntry& e, int n_bg, bool lbn = false, bool lbt = false);
    /* tp8 loop R79 (lever LBT, fn4 pp_long_bg + 16): in a plan under this decode lane's --prefill-interleave hold, after its own rows
     * and admissions -- running prompts' next interval-grid chunks for the idle BG lanes only (lent by lane_split_own's LBG walk, else
     * dropped: never run home); their slots in lbt_slots_. The lock is held. */
    void    lane_lbt_plan(bool hold_prefill);
    std::vector<int32_t> lbt_slots_;
    int64_t lbp_n_ = 0, lbp_pieces_ = 0, lbp_rows_ = 0, lbp_none_ = 0;   /* tp8 build lane (lever LBP): lbp_pull's counts */
    int64_t lbp_mut_ov_ = 0;   /* host tests: the LBP mutant's pulls over rows in flight (lbp_mut_ov) */
    int64_t lbp_why_[7] = {};
    /* tp8 loop P86 (lever LBA, fn4 pp_long_bg + 128 x k): on a decode lane's plan (not under its --prefill-interleave hold, decode rows
     * planned, a request waiting), LBG's walk over the running prompts' continuing chunks BEFORE the admission walk -- lane_long_bg as
     * lane_split_own runs it after the walk; a chunk lent (1) or held (2) leaves the plan here (lane_bg_drop) -- and the rows that left,
     * the room the admission walk's LBA asks may take past a head refused for budget (lba_rows_; 0 off / none). lba_out_: a chunk left
     * here (lane_split_own's --prefill-interleave reset reads it as its own long_out). The lock is held. */
    /* tp8 loop P107c (lever HRW): `only` = the walk over the chunks HRW's re-walk just planned (those slots alone; lba_rows_ / lba_kept_ /
     * lba_back_ add up, the plan counted once) */
    int64_t lane_lba_early(bool hold_prefill, int32_t* capped_at, const std::vector<int32_t>* only = nullptr);
    int64_t lba_rows_ = 0;
    bool    lba_out_ = false;
    /* tp8 loop P107b (lever HRB, fn4 pp_long_bg + 32768 held / + 65536 lent): of lba_rows_, the rows that still count as planned
     * (lba_kept_: option D's first prefill, NOA's room, room_taken, LBA's asks' room beside the budget) and the rows given back to the
     * step's budget before the admission walk (lba_back_ = lba_rows_ - lba_kept_; 0 without the bits). Set by lane_lba_early. */
    int64_t lba_kept_ = 0, lba_back_ = 0;
    /* tp8 loop P107c (lever HRW): a running prompt with rows to compute whose chunk is not in this plan and that no rule sat out (SRF / SRB /
     * NOA's displacement), no lent piece of it in flight, no bypass -- the running walk stopped before it. Its re-walk's candidate test. */
    bool hrw_candidate(int32_t slot) const;
    bool hrw_starved() const;
    /* tp8 dev M5: the piece one process (option D, sched_bi_chunk 3) cuts next from `p` inside s's alone piece [bi_beg,
     * bi_end) beside decode rows -- the largest grid end within the room one process plans a mixed piece at (the budget in
     * force less its decode room), else the first end with >= kBiMinPiece rows a side, else the piece's rest -- and the
     * snapshot it carries (the alone piece's, at its end) */
    int64_t lane_d_piece(const SchedReq& s, int64_t p, int64_t* ckpt) const;
    /* tp8 dev M5: the decode room a borrower keeps beside a lent newcomer piece (lever DST's kDstDecodeRoom) */
    int64_t lane_decode_room() const;
    /* tp8 prefill P1: whether r's alone piece spans (--prefill-span's rule) */
    bool alone_spans(const Request& r, int64_t target) const;
    /* tp8 prefill P1: RADIANCE_PP_SPAN=0 under lanes -- plan_chunk cuts a span piece at an interior interval boundary */
    bool lane_span_cut(int64_t n_computed, int64_t n_target) const;
    void    lane_return_pieces();
    /* lever SBT (VRAM audit 26.11.): one lent piece this lane's composition rule held back -- into the inbox for its next
     * step, its home holding the sequence (lent_pending / lent_next), as lane_return_pieces does for a failed build's */
    void    lane_return_piece(const StepEntry& e);
    /* What lane_split_own lent this step, so a step whose build fails takes it back (lane_unsplit_own):
     * nothing of that step ran, so a piece left in another lane would run past rows never computed. */
    struct LaneLent {
        int32_t slot = -1;
        uint64_t seq = 0;
        int32_t lent = 0, lent_pending = 0;   /* the request's lane fields before the cut */
        bool    lent_tok = false, lent_hold = false;
        int64_t lent_next = -1;
        int64_t rows = 0;                     /* rows lent */
        bool    tok = false;
        std::vector<std::pair<int, int32_t>> to;   /* (borrower, piece's first position) */
        int32_t restore = -1;   /* tp8 loop P67 (lever RBG): the snapshot slot a lent piece restores from (pinned), -1 none */
    };
    std::vector<LaneLent> lane_lent_now_;
    /* tp8 loop P77 (lever RBH): held-restore pins of entries that ran home in this lane's last step, released at its next plan */
    std::vector<int32_t> rbh_unpin_;
    void    lane_unsplit_own();
    bool    lane_others_hold() const;
    /* tp8 loop D53: no request of ANY lane holds the shared pool (running_ empty and !lane_others_hold()) -- one lane:
     * running_ empty. What "nothing else is running" means for an overdue preempted request: its fail-instead-of-wait,
     * the forced admission and release_idle_states() (which drops EVERY sequence's state slots). */
    bool    pool_idle() const;
    /* tp8 loop D56 (fn4 sched_lane_room 1 = RADIANCE_SCHED_LANE_ROOM=1 at start): the admission room gates (fresh_prefill_can_fit,
     * preempted_can_prefill) count the running requests of EVERY lane -- the shared pool's runners, each lane's running_ and
     * the ones a plan left out of it (lane_out_: pieces of them run elsewhere) -- as one process's gate counts its one running
     * set. Unset / 0: this lane's running_ only (a long prompt in one lane is admitted beside another lane's prefilling
     * prompt whose rest it then takes: both run out and preempt). One lane: running_ either way. The lock is held. */
    void    room_runners(std::vector<const SchedReq*>* out, bool all_lanes) const;
    int     lane_room_seen_ = -1;   /* tp8 loop D56: the sched_lane_room value the last step planned under (lane 0; -1 before the first) */
    friend class LaneSet;
    /* A piece of one of this lane's sequences, run in lane `by`'s step, committed there: called by
     * the LaneSet with the lock held. `i` is the entry in that step's StepResult. */
    void lane_piece_done(const StepEntry& e, int i, const StepResult& res);
    uint64_t arrival_ = 0;
    /* Lever PSK design 2 (set_psk_mode / set_psk_k, psk_plan). */
    int      psk_mode_ = -1;
    int      psk_k_ = kPskK;
    int64_t  psk_dropped_ = 0;
    int      psk_step_ = -1;
    int64_t  psk_dec_ = 0;
    std::vector<int32_t> psk_ahead_, psk_rows_, psk_flags_;
    /* Lever PSK-CR (set_psk_cr): the switch as the scheduler runs it and the replay's reach. */
    int      psk_cr_ = 0;
    int64_t  psk_cr_reach_ = 0;
    /* The deepest periodic checkpoint position at or below `pos` (0 when none). */
    int64_t  psk_floor(int64_t pos) const;
    /* The request's latch at its admission (SchedReq::psk_k / psk_32k), and the checkpoint `ckpt` a chunk of a planned
     * request takes: dropped (-1) where it is not a target. */
    void     psk_latch(SchedReq& s);
    void     psk_ckpt(const SchedReq& s, int64_t n, int64_t* ckpt);
    /* The periodic checkpoint positions q_1 < q_2 < ... (the exact grid's points from its origin, else the interval's
     * multiples): q_i, and the smallest i with q_i >= pos. */
    int64_t  psk_q(int64_t i) const;
    int64_t  psk_i_at(int64_t pos) const;

    SchedMetrics m_{};
    std::chrono::steady_clock::time_point step_start_{};
    /* When the last step ended. An idle engine runs no steps, so nothing adds time to the
     * throughput window; metrics() decays what it reports by this. */
    std::chrono::steady_clock::time_point last_step_at_ = std::chrono::steady_clock::now();
    int64_t step_prefill_tok_ = 0, step_decode_tok_ = 0;
    /* --prefill-interleave: decode-only steps still owed before the next chunk, and how many
     * prefilling requests the last step() held back. step_next_locked stops issuing ahead once
     * the hold is spent, or the chunk would wait as long as the decoders keep stepping ahead. */
    int64_t interleave_left_ = 0;
    int64_t held_prefill_ = 0;
    /* --prefill-interleave auto: the decode-only steps after a chunk (interleave_steps), sized by
     * the running means of a step that carried a chunk and of a decode step, in seconds, fed by
     * step_finished. */
    static constexpr double  kInterleaveEma = 0.25;
    static constexpr int64_t kInterleaveAutoMax = 64;
    double  ema_chunk_s_ = 0.0, ema_decode_s_ = 0.0;
    void    step_cost_locked(bool chunk, double seconds);
    /* The throughput window (step_finished): each kind's tokens and the wall time the steps
     * covered, both decayed with the same time constant, so their ratio is tokens over time. */
    double  tps_win_prefill_ = 0.0, tps_win_decode_ = 0.0, tps_win_time_ = 0.0;
    bool    step_open_ = false;
    /* The step just committed: its sequences' committed length and liveness, in plan order. */
    std::vector<CommittedSeq> committed_;
    /* The single-sequence decode floor (rad::DecodeFloor), fed by step_finished. */
    DecodeFloor decode_floor_;

    /* arrival; mu_ held */
    int  add_locked(std::unique_ptr<Request> r);

    /* ordering */
    bool ahead_of(int32_t a, int32_t b) const;
    void queue_insert(std::vector<int32_t>& q, int32_t slot);
    static void queue_erase(std::vector<int32_t>& q, int32_t slot);

    /* lifecycle */
    /* Ends a request: counts it by `st` and queues its id for take_completed. `publish` is
     * false only at shutdown, where a possibly half-computed sequence is not worth indexing. A
     * failed request's sink is failed with `status` and `why`, which reach the client's error;
     * RAD_OK leaves an already-failed sink (an overflow) as it is. */
    void close_request(SchedReq& s, ReqState st, const char* reason, bool defer_free = false,
                       bool publish = true, int status = RAD_OK, const char* why = nullptr);
    void reserve_ckpt(StepEntry& e, const Request& r, int64_t pos, int32_t tok);
    /* What reap() does once nothing points at the slot: give the blocks back, forget the id,
     * destroy the Request and return the slot. Called by reap() directly, or by the sweep in
     * commit() for a request whose reap arrived while something still pointed at it. */
    void release_locked(SchedReq& s);
    /* The sequence's KV back to the manager and its card index back to the pool, together: a step
     * in flight still addresses both, so both wait for the same moment. */
    void free_kv(SchedReq& s);
    void drop_card(SchedReq& s);
    /* Is this request still named by a drafter snapshot? block_ and serial_ outlive the lock. */
    bool block_holds(uint64_t id) const;
    /* Release every deferred reap and free whose request nothing refers to any more. At most one
     * step late: what blocked it is either the step just committed or a drafter snapshot that
     * block_end() / serial_end() has since cleared. */
    void sweep_deferred();
    /* Give back a prefix hit an admission attempt took and then could not use: the adopted
     * blocks, the checkpoint it would have restored, and the position it would have resumed at.
     * The next attempt looks the prompt up again. */
    void undo_hit(SchedReq& s);
    /* The live Request behind a snapshot row, or null if it went away. */
    const Request* block_req(const BlockSeq& d) const;
    const Request* serial_req(const SerialSeq& m) const;
    /* Both snapshots resolve the same way; the two wrappers exist because the row types differ. */
    const Request* live_req(int32_t slot, uint64_t id) const;
    bool preempt_back();                                      /* true: the victim published its prefix */
    bool publish_prefix(SchedReq& s, bool chunk = false, int site = kPchPubClose);   /* chunk: D55b's publish of a running prompt (tp8 loop P61); site: D110's */
    mutable PcHostCounts pch_;   /* tp8 loop D110 (the room estimate's lookup runs in a const test) */
    void pch_add(int site, uint64_t t0_ns) const {
        const double ms = (double)(hn_now_ns() - t0_ns) / 1e6;
        ++pch_.n[site];
        pch_.ms[site] += ms;
        if (ms > pch_.max_ms[site]) pch_.max_ms[site] = ms;
    }
    static uint64_t hn_now_ns();
    /* tp8 loop D55 (RADIANCE_SCHED_PUB_PROMPT=1, pub_prompt_): a request whose last prompt chunk just committed publishes its
     * computed prompt then, not only at its close; once a request (SchedReq::pub_prompt). */
    void publish_prompt_done(SchedReq& s);
    bool pub_prompt_ = false;
    /* tp8 loop P55b (lever PPO, RADIANCE_PREFIX_PROMPT_ONLY=1 at init): publish_prefix gives the cache a request's prompt rows only */
    bool pub_prompt_only_ = false;
    /* tp8 loop P60 (RADIANCE_PREFIX_RESET_TRIM=1 at init): reset_prefix_cache hands the allocator's free lists back after the drop */
    bool reset_trim_ = false;
    /* tp8 loop P57 (lever PRD, RADIANCE_SCHED_PREEMPT_REPLAY=1 at init): a request preempted by recompute replays its output in
     * decode form (SchedReq::rp_toks). prd_stash at preempt_back; prd_fill in step()'s decode branch (the known tokens as the
     * proposal); prd_take at a commit (the known tokens emitted, nothing pushed to the sink). */
    bool prd_on_ = false;
    int64_t prd_lines_ = 0;
    const char* prd_refused(const SchedReq& s) const;
    void prd_stash(SchedReq& s);
    void prd_fill(SchedReq& s);
    void prd_close(SchedReq& s);
    int32_t prd_next(SchedReq& s, int32_t card_tok);
    int64_t pub_prompt_n_ = 0, pub_prompt_tok_ = 0;
    /* tp8 loop D55b: RADIANCE_SCHED_PUB_PROMPT=2 also publishes at every committed prefill chunk (publish_chunk_done), so a
     * running prompt's computed head is in the cache chunk by chunk; RADIANCE_SCHED_PUB_HOLD_MS=N holds a fresh waiting request
     * whose prompt shares >= kPubHoldMin tokens with a RUNNING prompt (any lane) that has not made that head available yet,
     * at most N ms from its arrival (pub_holds). 0 / unset: no hold. */
    int  pub_mode_ = 0;
    int64_t pub_hold_us_ = 0;
    int64_t pub_hold_n_ = 0;
    bool    wst_said_ = false;   /* tp8 loop P65: lever WST's first take named once a lane */   /* admission walks that held a request (a request counts once a walk) */
    static constexpr int64_t kPubHoldMin = 256;
    /* tp8 loop P98 (lever PHL): the window a sibling's committed end must have moved in for a hold past the D55b bound
     * (RADIANCE_SCHED_PHL_MS; 0 / unset = pub_hold_us_) */
    int64_t phl_window_us_ = 0;
    /* tp8 loop P98b (PHL's total cap): a hold past the bound ends at max(bound, the shared head's rows / phl_rows_s_ seconds) from
     * the arrival -- the time the held prompt would need to compute that head itself at this rate (RADIANCE_SCHED_PHL_ROWS_S,
     * default kPhlRowsS; 0 = P98's uncapped form) */
    static constexpr int64_t kPhlRowsS = 2000;
    int64_t phl_rows_s_ = kPhlRowsS;
    void publish_chunk_done(SchedReq& s);
    /* `walk`: also this admission walk's own admissions (took_: only valid inside the walk) */
    bool pub_holds(const SchedReq& s, bool walk = true) const;
    /* tp8 loop D57 (RADIANCE_SCHED_D57=N, a bit mask, default 3; acts only with the D55b hold on): bit 1 -- sched_srf 2 passes over
     * a waiting prompt the hold keeps out (srf_scan), so the running sibling it waits for is chosen and computes the head (else every
     * running prompt sits out until the hold's bound); bit 2 -- the hold sees the planning lane's prompts whose piece runs in another
     * lane (lane_out_) and reads a running prompt's COMMITTED end (n_computed less the rows lane_plan_begin bumped it by), so a sibling
     * waits until the head is in the cache. 0 = the forms before D57 (the negative controls). */
    int  d57_ = 3;
    /* A preempted request waits until the pool can hold its WHOLE remaining recompute, the rest
     * of every running prefill, and one block of headroom per runner. Admitting it against only
     * the next token steals the blocks a running prefill still needs and preempt_back() resets
     * that prefill to zero — the loop. `preempt_wait_overdue` bounds the wait for every overdue
     * preempted request: after --preempt-wait-ms the scheduler reclaims cache blocks and preempts
     * a decoding runner until one of them can prefill. A runner still prefilling is not a victim. */
    bool preempted_can_prefill(const SchedReq& s) const;   /* all_lanes = fn4 sched_lane_room (tp8 loop D56) */
    /* tp8 loop D56: `all_lanes` = the runners every lane holds the shared pool for (room_runners); false = this lane's
     * running_ (today's rule; the overdue reclaim loop keeps it: it can preempt only this lane's runners) */
    bool preempted_can_prefill(const SchedReq& s, bool all_lanes) const;
    /* A fresh prefill's counterpart: the WHOLE prompt plus one decode position in every FULL
     * paged group, plus one block of headroom for every sequence already running. WINDOW/RING
     * recycle and are not counted (a 62k DS41 prompt vs a ~window pool would wait forever).
     * Admitting only the first chunk leaves the pool short when the prompt reaches 100%, and
     * preempt_back() then throws away the whole prefill. */
    bool fresh_prefill_can_fit(const SchedReq& s) const;
    /* qfn-on-ds Q92 lever AGR (RADIANCE_SCHED_ADMIT_GATE bit 1): fresh_prefill_can_fit asked BEFORE the restore, with the
     * blocks only the prefix cache holds counted as room (what the gate's evict rounds could give back) and the prompt's
     * blocks the pool already holds as its own: false only where no eviction could make room now. */
    bool fresh_prefill_room_early(const SchedReq& s) const;
    bool fresh_prefill_room_count(const SchedReq& s, int64_t resident) const;   /* tp8 loop P94: its count, resident given */
    /* tp8 loop D94 lever GPB (RADIANCE_SCHED_ADMIT_GATE bit 8): fresh_prefill_can_fit with every block only the prefix cache holds
     * counted as room, per group (IKVManager::cache_only_blocks) -- false = no eviction could seat the prompt now, so the room
     * gate is asked no eviction for it (a waiting prompt with a hit re-asks there every walk; AGR's early count sees fresh
     * prompts only, n_computed 0); gpb_n_ counts those refusals */
    bool fresh_prefill_could_fit(const SchedReq& s) const;
    int64_t gpb_n_ = 0;
    /* tp8 loop D108 lever GUC (RADIANCE_SCHED_ADMIT_GATE bit 16): whether a group no eviction frees (not one of the prefix cache's
     * cached groups: a window's blocks, a state slot) refuses `s`'s growth to `target` or a runner's next token; guc_n_ counts the
     * room-gate refusals [0], the preempted waits [1] and the overdue loops [2] that asked no eviction for it; tp8 loop D119
     * (bit 32): a running request's growth refusals at the grow site [3] and lever NOA's pieces [4] that asked none */
    bool evict_cannot_seat(const SchedReq& s, int64_t target, bool all_lanes) const;
    int64_t guc_n_[5] = {};
public:
    /* tp8 loop D109: WHY the room gates refuse -- counted at every fresh prompt the room gate sends back (kAdmitWait after its evict
     * rounds) [0] and every preempted recompute its wait sends back [1], by the FIRST test that fails in fresh_prefill_can_fit's /
     * preempted_can_prefill's own order: a FULL group short with the runners' whole rests counted while the request and the runners'
     * next blocks alone would fit (kWhyRests = D56's reservation), a FULL group short without them (kWhyFull), the request's own
     * growth refused by a window group's blocks / a state slot / a full group (can_grow), a runner's next token so refused, or none
     * (the tests passed when read again). Reads only (no block, slot, cache entry or decision changes); on unless
     * RADIANCE_SCHED_ROOM_WHY=0. At a window / slot refusal a census of that group's holders is kept (at most every 2 s). */
    enum RoomWhy { kWhyRests = 0, kWhyFull, kWhyOwnWin, kWhyOwnSlot, kWhyOwnFull, kWhyRunWin, kWhyRunSlot, kWhyRunFull, kWhyNone, kWhyN };
    static constexpr int kWhyGroups = 16;   /* group index past it: counted at the last */
    struct RoomWhyCensus {
        int64_t total = -1;        /* the group's slots (stateful) or blocks (paged window); -1 = no census yet */
        int64_t held = 0;          /* of them held */
        int64_t by_run = 0;        /* held by the runners every lane holds the pool for (room_runners, all lanes) */
        int64_t by_queued = 0;     /* held by requests a lane knows that wait (waiting, preempted, held) */
        int64_t by_closed = 0;     /* held by requests a lane closed whose free is deferred (pending_free / reap_pending, terminal) */
        int64_t n_run = 0, n_queued = 0, n_closed = 0;
        int64_t kv_seqs = -1;      /* sequences the KV manager holds (-1: not known) */
        int64_t at_us = 0;
    };
    struct RoomWhyCounts {
        int64_t n[2][kWhyN] = {};                /* [fresh / preempted][cause] */
        int64_t g[2][kWhyN][kWhyGroups] = {};    /* the group that refused */
        /* the FULL-group refusals (kWhyRests + kWhyFull), tokens summed: the request's own need, the runners' rests + next blocks,
         * the room (available blocks) of the group that refused */
        double own_tok[2] = {}, rest_tok[2] = {}, room_tok[2] = {};
        RoomWhyCensus census[kWhyGroups];
    };
    RoomWhyCounts room_why_counts() const { return why_; }   /* read at the lanes' note on the step thread, as admit_counts */
    bool room_why_on() const { return why_on_; }
    const char* kv_group_name(int g) const;
private:
    void room_why_note(const SchedReq& s, int64_t target, bool fresh);
    int  room_why_group(uint64_t id, int64_t n) const;   /* the first group whose own can_grow test refuses id's growth to n; -1 none */
    void room_why_census(int g, const std::vector<const SchedReq*>& run);
    bool why_on_ = true;
    RoomWhyCounts why_;
    mutable uint64_t why_hit_id_ = 0;   /* the request preempted_can_prefill last looked up, and its hit (tokens) */
    mutable int64_t  why_hit_ = 0;
    /* qfn-on-ds Q103 lever GEV (RADIANCE_SCHED_ADMIT_GATE bit 4; FINDINGS F80; tp8 loop D92): the prefix-cache entries the room
     * gate is short for a fresh prompt (fresh_prefill_can_fit's full-group count past the available blocks), 0 when they fit */
    int64_t fresh_prefill_short_entries(const SchedReq& s) const;
    bool preempt_wait_overdue(const SchedReq& s) const;
    /* qfn-on-ds Q92: lever AGR's mode (bit 1 the early gate, bit 2 a fresh prompt the room gate refuses ends the walk; bit 4
     * Q103 lever GEV, tp8 loop D92: the gate asks for its shortfall in one evict call); the step-host note (hn_on_ = RADIANCE_LOG_STEP_HOST set) and pc_->evict counted by call site into it */
    int      agr_ = 0;
    bool     hn_on_ = false;
    HostNote hn_;
    int64_t  agr_n_[3] = {};
    AdmitCounts adm_;                 /* tp8 loop D88: admit_counts()'s (always counted) */
    int64_t  pc_evict(int site, int64_t n);
    /* Give blocks back from the prefix cache until the pool has headroom again. */
    void trim_prefix_cache();
    /* RAD_OK, or a negative status when the request cannot be admitted now, nor anything behind
     * it. `reserve`: tokens of the step to leave for the requests queued behind this one
     * (--busy-prefill-chunk; busy_cap); 0 plans the chunk on the whole budget. */
    int  admit_one(SchedReq& s, int64_t budget, int64_t reserve = 0, int64_t whole_max = 0);
    /* Positive sentinel from admit_one: the request waits (its context is still being read off
     * disk, or a preempted prefill has no room yet) and the walk may ask the one behind it. */
    static constexpr int kAdmitWait = 1;
    /* tp8 loop P68 (log only): why a plan of a waiting request's lane did not admit it, counted a request a plan for the lanes line
     * (a decode lane under --pp-lanes only): the step held prefill (--prefill-interleave's decode-only steps; lever DST's bypass not
     * taking it), lever CBH's co-batch hold, the step preempted, the plan full of sequences, no budget left for its chunk (or a
     * restore waiting a step), no free card on its lane, the pool cannot hold its whole prompt (admit_one's kAdmitWait), behind a
     * refused request at the queue's head, D55b's prefix-publish hold, anything else (a span step, sched_srf, NOA, media). */
    enum AdmWhy { kAwHold = 0, kAwCbh, kAwPre, kAwSeqs, kAwBudget, kAwCard, kAwKv, kAwBehind, kAwPub, kAwOther, kAwN };
    static const char* adm_why_name(int k);
    uint32_t adm_walk_ = 0;   /* this lane's admission walks (tp8 loop P68), the tag a request carries once a walk counted it */
    void adm_note(SchedReq& s, int why);
    /* tp8 loop P84 (log only): the room a plan had for a waiting request's short whole rest, filed by adm_note on its 'behind a
     * refused request' / 'a prefill hold' plans (SchedReq::LaneStats::p84_*); the lanes line compares it with the rest at admission */
public:
    enum { kP84Behind = 0, kP84BehindLent = 1, kP84Hold = 2 };
    enum { kP84HeadCard = 0, kP84HeadBudget, kP84HeadBudgetAdm, kP84HeadRestore, kP84HeadPool, kP84HeadOther, kP84HeadN };
    static constexpr int kP84Buckets = 10;
    static int p84_bucket(int64_t room);                 /* 0: < 16 rows; b in 1..9: >= 16 << (b - 1) (9: >= 4096) */
    static int64_t p84_lower(int b) { return b <= 0 ? 0 : (int64_t)16 << (b - 1); }
    /* the lanes line's P84 part for s (empty when it waited through no such plan and has no rest yet) */
    static std::string p84_part(const SchedReq& s);
private:
    void p84_file(SchedReq& s, int kind, int64_t room);
    int64_t p84_room_ = 0;            /* the room adm_note files a 'behind' / 'hold' plan under (the walk's budget) */
    int64_t p84_beh_room_ = 0;        /* the budget left where this plan's walk stopped at a refused head (0: no free card) */
    bool    p84_beh_card_ = true;     /* a free card at that stop (the +lent room needs one too) */
    int     p84_head_ = kP84HeadOther;   /* why that head was refused */
    std::vector<int32_t> p84_beh_;    /* the slots this plan filed behind it: kP84BehindLent once lane_split_own has run */
    /* The queue positions one step's admission took, kept to reuse the allocation. */
    std::vector<size_t> took_;
    /* A step's prefill entries while step() moves its decode entries first; reserved at init,
     * since std::stable_partition would take a temporary buffer from the allocator every step. */
    std::vector<StepEntry> part_;

    /* The conv rolling window, width-1 + num_spec + 1 entries (spec §10). */
    int32_t conv_window() const;
};

}  /* namespace rad */
