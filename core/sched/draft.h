/* draft.h -- the speculative draft-depth controller.
 *
 * Static by default: the depth is `--num-speculative-tokens`. A dynamic policy that gates on the
 * drafter's own top-1 confidences cannot work here, because the scheduler picks the depth before
 * the drafter runs; measured acceptance arrives a step late and pooled across sequences. With a
 * draft head whose cost is nearly flat in depth (one extra verify row on a weight-bound step), the
 * best depth is a property of the model pair and is known up front, so it is a flag. The
 * controller still keeps acceptance accounting, a reported metric (spec §14).
 *
 * `--draft-window adaptive` is for when that premise fails: with streamed weights (a MoE reading
 * experts per verify row, a serial head running one pass per round) each draft costs a head round
 * and a verify row, and the best depth depends on the text (deep on code and JSON, shallow on
 * prose). The adaptive policy has two halves:
 *
 *   Per sequence (DraftAdapt): a smoothed estimate of each draft position's conditional
 *   acceptance, fed by the verify outcomes, and the sequence's stop -- the deepest draft whose
 *   chance of being emitted still pays for its verify row (kDraftMinChance).
 *
 *   Per step (plan_step): the head depth D. A serial head runs as many rounds as the deepest
 *   window in the step, so D maximises sum_i E_i(min(D, stop_i)) / T(D, n), with
 *   E(d) = 1 + sum_k prod_{j<=k} a_j and T measured online (step_time). Each sequence then
 *   drafts min(D, stop_i).
 *
 * Both move only past a hold, and D also past a hysteresis, because a new window is a new pass
 * shape that must be recorded before it plays (runtime/ctx.h). `max_depth` stays the ceiling and
 * everything is sized for it.
 *
 * D pays for serial head rounds; a block drafter proposes its block in one pass and prompt lookup
 * runs none, so for those the policy prices only the verify rows (Scheduler::init): each sequence
 * verifies the first min(D, its stop) of its proposal, which on a MoE that reads each row's routed
 * experts is still the cost that matters.
 *
 * Depth 0 (Params::depth0: RADIANCE_DRAFT_DEPTH0=1 at start, or the fn4 switch draft_depth0) lets
 * the step choose D = 0 as well: no head pass and no verify row, each sequence emits one token, so
 * the step is a plain decode step (a block drafter's context pass still runs: it fills the
 * drafter's window cache, which a hole would leave unusable for a window). Under load a verify row
 * costs about what it buys -- each row reads its own routed experts -- and a plain step can emit
 * more tokens a millisecond than the best window. Its price is measured like any depth's, from
 * plain steps (step_time keyed 0), so D = 0 is taken only where the measured plain step beats the
 * window's measured yield by kHyst. While D is 0 nothing is verified, so nothing updates the
 * acceptance estimates or the window's step times; a probe (kProbeSteps cycles at the drafting
 * depth every probe_every cycles at 0) keeps both alive, and a plain probe (cycles at 0, the first
 * kPlainWarm plain steps not sampled) measures the plain step of a class that has none, or whose
 * last is older than kPlainStale probe intervals. The drafting side of the comparison is the lower
 * of the model's yield and the yield drafting steps measured (step_time's tokens).
 *
 * Probe back-off (Params::backoff: RADIANCE_DRAFT_PROBE_BACKOFF at start, or the fn4 switch
 * draft_probe_backoff = N): each probe at the drafting depth that ends with depth 0 still winning
 * doubles the interval to the next, up to probe_every << N; a move between 0 and drafting starts it
 * over at probe_every. A long run at 0 then pays few probes, at the price of finding a turn into
 * drafting text up to that many cycles late.
 *
 * The drafter's lend (Params::lend: RADIANCE_DRAFT_LEND at start declares it, the fn4 switch
 * draft_lend turns it on; lever DL, place/mover.h): once depth 0 has held lend_hold() cycles and
 * the probe interval is at least kLendInterval, lend_wanted() asks the engine to lend the drafter's
 * expert slab to the trunk; any move off 0 asks for it back. While lent a probe's drafter reads its
 * experts from host memory, so its drafting steps are no samples of a drafting step's cost (the
 * scheduler passes their lend state to step_time); plain steps while lent are kept apart
 * (lent_ratio_: their time over the plain step measured unlent), and the plain side of the
 * comparison is the lent one wherever it was measured, since staying at 0 means staying lent.
 *
 * It changes only how many drafts a step verifies. Acceptance follows core/sample/accept.h, so
 * every emitted token is the target's own; at temperature 0 the text matches a plain run as far
 * as the logits do, and a verify row's logits are computed at an M that moves with the window
 * (see accept.h).
 */
#pragma once
#include "rad_core.h"

namespace rad {

/* libr4d's decode kernel serves up to 64 query rows, the verify-step band (spec §10), so 64 is
 * the largest window any batch can carry. */
enum { RAD_SCHED_MAX_SPEC = 64 };

/* One sequence's half of the adaptive policy: the drafter's record on this sequence's text and the
 * resulting stop. Stored in the scheduler's per-request state; the controller does the arithmetic.
 *
 * `depth` 0 means not started: the first ask fills the estimate from the prior and sets the stop.
 * It belongs to the request, not its cache: preemption keeps it, a recycled slot resets it. */
struct DraftAdapt {
    int32_t  depth = 0;                       /* the sequence's stop; 0 = not started */
    int32_t  held  = 0;                       /* verifies since `depth` last moved */
    float    a[RAD_SCHED_MAX_SPEC] = {};      /* conditional acceptance at each draft position */
    uint16_t n[RAD_SCHED_MAX_SPEC] = {};      /* verifies that evaluated each one, saturating */
};

class DraftController {
public:
    /* Context classes (lever DDC, digest 17.12. item 8: the depth's price by context length). A step
     * carries one more key, the bucket of its deepest context -- the most tokens among the rows it
     * decodes. The draft depth's cost is not flat in context: the same window pays less as the
     * attention and the KV reads grow, and the drafter's acceptance falls (a 1M-session run at 64k
     * accepts fewer drafts than at 2k), so a price measured at 2k can mislead the choice at 64k. The
     * borders are in tokens and are our own curve's (Params::ctx_b1 / ctx_b2), not another engine's;
     * with both 0 the controller has ONE class and behaves exactly as before this lever. The plain
     * step's key separates too (the depth-0 decision weighs a long-context plain step against the
     * window). The lend's ratio and the drafting steps' own yield stay per row class: they price a
     * fraction, not the depth's window. */
    static constexpr int kCtxClasses = 3;
    struct Params {
        int  max_depth = 0;       /* the deployment's window; 0 disables speculation entirely */
        /* The adaptive policy: `--draft-window adaptive` with a serial drafter, decided by
         * Scheduler::init. Off, the depth is max_depth. */
        bool adapt = false;
        /* fn4: the drafter could run the adaptive policy (a serial or block head), whether or not
         * it was asked for at start -- set_adaptive() may turn it on later. */
        bool adapt_capable = false;
        /* Depth 0 (see the top of this file): the adaptive policy may also choose D = 0. Inert
         * while the policy is off. */
        bool depth0 = false;
        /* Depth 0 forced (fn4 draft_depth0 2, a test hook): with depth0, every cycle at D = 0 but the probes,
         * nothing weighed. */
        bool depth0_forced = false;
        /* Depth 0 by occupancy only (fn4 draft_depth0 3, ds41-int10): with depth0, D = 0 only where the occupancy rule
         * (occ()) holds; below it the drafting depth, with nothing measured or weighed (no plain-vs-window choice, no
         * probes, no back-off, no lend from a measured 0). */
        bool depth0_occ = false;
        /* Cycles at D = 0 between probes; 0 is kProbeEvery. */
        int  probe_every = 0;
        /* Probe back-off: at most this many doublings of the interval (0 off, 1..kBackoffMax). */
        int  backoff = 0;
        /* The drafter's lend (lever DL): 0 off, 1 on after kLendHold cycles at 0, 2..4096 on after
         * that many. Acts only where the engine set the lend up (Scheduler::set_lend_view). */
        int  lend = 0;
        /* The lent ratio borrowed by a class with none of its own (kBorrowMin, kBorrowDamp). */
        bool borrow = false;
        /* Context classes (kCtxClasses; lever DDC): the borders of the three buckets of the step's
         * deepest context, in tokens. 0 / 0 (the default) = off: one bucket, today's controller.
         * Both set: a step whose deepest context is under ctx_b1 is bucket 0, under ctx_b2 bucket 1,
         * else bucket 2. */
        int  ctx_b1 = 0, ctx_b2 = 0;
        /* The fixed window's held depth per bucket (0 = the configured depth, as before). A bucket
         * with D > 0 drafts D wherever the fixed window would draft the configured depth (no row
         * hold applies that cycle): the calibrated selector replaces the configured depth per
         * bucket, set from the measured depth-vs-context curve, and DLH's row rule still rules at
         * high load. Ignored by the adaptive window, which chooses from its measured prices (now
         * keyed by bucket). Needs ctx_b1 / ctx_b2. */
        int  ctx_depth[kCtxClasses] = { 0, 0, 0 };
    };

    /* ---------------------------------------------------------- the policy's constants
     * Not configurable: each is a property of the policy, not of a deployment. The one
     * deployment property, step cost, is measured (step_time). */

    /* A window moves only for 2% more yield. One draft more or less moves E/T by several percent,
     * while a smoothed estimate wobbles about 1% per verify; a lower threshold would flip D
     * between near-equal neighbours and pay a recording each time. */
    static constexpr double kHyst = 0.02;
    /* And not within 8 verifies (steps, for D) of the last move. A pass shape is recorded on its
     * second sighting and played from the third (runtime/ctx.h), so a shape held 8 steps mostly
     * plays from the recording; 8 verifies at kHalfLife move an estimate about a third of the way
     * to a new rate, a trend rather than one rejection. */
    static constexpr int kHold = 8;
    /* Each position's estimate has a half-life of 16 verifies that evaluate it (about 50 tokens of
     * text): short enough to follow a reply from prose into code and back, long enough that one
     * rejection moves an estimate by about 4%. */
    static constexpr double kHalfLife = 16.0;
    /* An unmeasured position starts at 0.8, optimistic on purpose: a window that starts deep
     * learns every position, one that starts shallow never learns the deep ones. 0.8 lies between
     * typical first-position acceptance on prose and on code, so a wrong start corrects within a
     * hold. */
    static constexpr double kPrior = 0.8;
    /* Once 4 sequences have finished, new ones start from the mean of their final estimates
     * (adapt_retire): a running mean, then a moving average with a half-life of 32 sequences, so
     * the prior follows a change of traffic within a few dozen requests. A sequence counts only
     * after kHalfLife verifies; before that its estimate is mostly the prior itself. */
    static constexpr int    kPriorMinSeqs = 4;
    static constexpr double kPriorHalfLifeSeqs = 32.0;
    /* Never fewer than one draft: at zero no position is evaluated, so the estimate could never
     * recover. */
    static constexpr int kMinDepth = 1;
    /* A sequence stops at the first draft whose chance of being emitted, prod_{j<=d} a_j, is
     * under 1 in 10. Once the head runs D rounds for the deepest neighbour, a sequence's only
     * added cost is its verify row. At one sequence the step-cost prior (1 + 0.06 d) breaks even
     * near this chance (a draft pays while p_d / E exceeds the ~6% it adds, with E around 2), and
     * a row alone costs less than a round plus a row, so this is never stricter than D's own
     * trade. A constant because a row's share cannot be separated from the head's rounds in step
     * times keyed by depth. */
    static constexpr double kDraftMinChance = 0.1;
    /* Step times are kept per running-row class: 1, 2-3, 4-7, 8-15, 16+. Cost moves with how many
     * rows share the weight reads; power-of-two classes keep every key fed. */
    static constexpr int kCostClasses = 5;
    /* Depth 0's probes. Every 16 cycles at D = 0 the step drafts at the drafting depth for 2
     * cycles: the first proposes (its step verifies nothing), the second verifies and proposes, so
     * its step time is a full drafting step's, and the step after it verifies once more. At the
     * c4 cost ratio measured on DeepSeek-V4.1 (a d5 adaptive step 72.9 ms for 8.8 tokens, a plain
     * one 28.1 ms for 4) a probe costs about 15 % of two steps, about 1.7 % over 18 cycles. Each
     * probe moves a sequence's estimate by two verifies, so a turn from prose into a copied block
     * shows within a few probes. */
    static constexpr int kProbeEvery = 16;
    static constexpr int kProbeSteps = 2;
    /* A class's plain step is measured again when its last sample is older than 16 probe
     * intervals (256 cycles; at one sequence 2 slower steps in 256, under 1 %): a context that grows changes the plain step and the window's alike, but only the
     * window's is refreshed by the probes from D = 0. */
    static constexpr int kPlainStale = 16;
    /* The first plain steps after the head stops are not samples of a plain step: the first two
     * sightings of a pass shape run eagerly and record (runtime/ctx.h), several times slower than
     * a played one, and the step right after a move still carries the transition. Two such steps
     * in three samples put the first plain estimate near twice the plain step (gpu02 hc-depth0,
     * 10.11.2026: depth 0 never fired at c1 essay and c4, where a plain step pays 9-14 % more),
     * and with one sample a refresh the mean then took hundreds of cycles to come down -- while
     * drafting nothing else measures it. So the first kPlainWarm plain steps of every run at 0
     * are left out, and a plain probe is 1 + kPlainWarm cycles longer than the samples it takes:
     * 3 the first time in a class, 1 at a refresh. */
    static constexpr int kPlainWarm = 2;
    /* Probe back-off's ceiling: 8 doublings of 16 cycles is 4096, the most draft_probe takes. */
    static constexpr int kBackoffMax = 8;
    /* The drafter's lend. It starts once depth 0 has held 32 cycles (two probe intervals at the
     * default) and only while the probe interval is at least 64 cycles. A probe while lent reads the
     * drafter's experts over the link: on DeepSeek-V4.1 TP4 (f0-dplace d5ah vs bz d5a, 10.11.2026) a
     * drafting step took +11.9 ms at one essay sequence, +32.6 ms at c4 and +47.3 ms at c8, two of
     * them a probe; the lent slab is worth about 230 trunk units, ~1.0 / 3.0 / 4.6 ms a plain step by
     * the VRAM sweep's slope (0.42 / 1.3 / 2.0 ms per 100 units). Break-even is 21-25 cycles between
     * probes at every load; 64 keeps about 60 % of the gain, 128 about 80 %. */
    static constexpr int kLendHold = 32;
    static constexpr int kLendInterval = 64;
    /* A lent plain step's first 8 cycles after the slab moved are no samples: the fill's copies
     * (about 2 GiB a rank) are still crossing the link. */
    static constexpr int kLendWarm = 8;
    /* A lent plain step's ratio to the unlent one is held to [0.5, 1.25]: one stalled step must not
     * price the lend. */
    static constexpr double kLentRatioMin = 0.5;
    static constexpr double kLentRatioMax = 1.25;
    /* The borrow (fn4 draft_lend_borrow): a class with no lent ratio of its own prices its plain step
     * with a neighbour's, so D7 can choose 0 where the lend would pay before the lend ever ran there
     * (c4: the plain step it weighs is the VRAM-reduced NST 5 one). From the nearest class with at
     * least kBorrowMin ratio samples (half the cost half-life: past the running mean's first noise);
     * at equal distance the lower class (fewer rows). The lent gain, 1 - ratio, is taken as it is from
     * a lower class and damped by kBorrowDamp per class step from a higher one: by the VRAM sweep's
     * slope over the ~237 units the lend returns, the gain is 6.1 % of the plain step at one row (1.0
     * of 16.4 ms), 10.5 % at four (3.1 of 29.3) and 10.7 % at eight (4.7 of 44.05, d0attr) -- it never
     * shrinks toward more rows, so a lower class's ratio is never optimistic upward, while downward it
     * shrinks by 0.98 for the c8 -> c4 step and 0.58 over the two c4 -> c1 steps (0.76 a step). 0.75 a
     * step stays at or under both: c8's 10.7 % prices c4 at 8.0 %, under its 10.5 %. */
    static constexpr int64_t kBorrowMin = 16;
    static constexpr double  kBorrowDamp = 0.75;
    /* The lend's state as the scheduler hands it to step_time: a stable resident drafter (every
     * sample as before), a stable lent slab past its warm-up (plain samples into the lent table,
     * drafting ones none), or a transition (no sample). */
    enum LendSample { kLendResident = 0, kLendTransit = 1, kLendLent = 2 };
    int  configure(const Params& p);
    const Params& params() const { return p_; }

    /* The draft depth for the next step; 0 means do not speculate. Under the adaptive policy it is
     * the ceiling, and window_for() is the window. With the policy off it is the configured depth,
     * or the held cap of fixed_cycle() (DLH below). */
    int  next_depth() const { return fix_d_ > 0 ? fix_d_ : p_.max_depth; }
    /* QFN-TP4 DLH (qwen loop round 3, 20.11.2026; RESULTS dep4 / dep5: depth 4 / 5 pay at 1-8 sequences, lose at 32): SPB's
     * hold (draft_dcap D + draft_dcap_n 100 + N) under the FIXED window. A cycle that opens with at least N decode rows
     * drafts D for every sequence (next_depth() = D, the head's rounds and every window with it), a cycle under N the
     * configured depth: one depth a step, chosen by the count of decode rows alone (no measurement, no hold, no
     * hysteresis). Off while the adaptive policy runs, draft_dcap is 0, the hold is unset (1 .. 64) or D is not under the
     * configured depth. Exact as far as a row's bytes do not move with its depth (Qwen: att_bi 6). */
    bool fixed_hold_wanted() const { return !adapt_ && dcap_hold_ && dcap_d_ > 0 && dcap_d_ < p_.max_depth; }
    /* lever DLM (Qwen loop round 7, COORD 05:36; fn4 draft_dmask): with `mask` non-zero the hold's threshold N gives way to the
     * mask -- k = 1 .. 30 decoding sequences draft the configured depth when bit k - 1 is set, else D (no row: the configured
     * depth; above 30: D). One depth a step by the count alone, as DLH; mask 0 = the threshold, word for word. */
    /* Qwen loop round 74 lever DLT (fn4 draft_dcap2 = D2 x 100 + N2, 0 off): under the hold, a cycle of at least N2 decode rows
     * drafts D2 where D2 is under the depth the hold (or the mask) gives it -- a third depth by load, one depth a step as DLH;
     * D2 1 .. 9 and N2 1 .. 64 (another value: off, as fn4 refuses it). */
    /* lever DDC (digest 17.12. item 8; draft_ctx_borders / draft_ctx_depths): `ctx_tokens` is the step's deepest context
     * (the most tokens among the decode rows). With the context classes on, a cycle that applies no row hold (the
     * configured depth would draft) takes its bucket's calibrated depth (Params::ctx_depth) where that is set -- the
     * configured depth per bucket, and DLH's row rule still rules where it holds. One depth a step, counted in
     * n_ctx_cycles_. Exact: it moves only which depth a step verifies. */
    void fixed_cycle(int n_rows, int mask = 0, int dcap2 = 0, int64_t ctx_tokens = 0) {
        step_ctx_ = ctx_class_of(ctx_tokens);
        const bool deep = mask ? (n_rows < 1 || (n_rows <= 30 && ((mask >> (n_rows - 1)) & 1)))
                               : n_rows < dcap_n_;
        fix_d_ = fixed_hold_wanted() && !deep ? dcap_d_ : 0;
        const int d2 = dcap2 / 100, n2 = dcap2 % 100;
        if (fixed_hold_wanted() && d2 >= 1 && d2 <= 9 && n2 >= 1 && n2 <= 64 && n_rows >= n2 &&
            d2 < (fix_d_ > 0 ? fix_d_ : p_.max_depth)) {
            fix_d_ = d2;
            ++n_dhold2_;
        }
        /* The calibrated selector is the fixed window's, and only where no row hold applies: the
         * adaptive window prices per bucket, and DLH's row rule still rules over the calibration. */
        if (!adapt_ && ctx_on() && fix_d_ == 0) {
            const int cd = p_.ctx_depth[step_ctx_];
            if (cd > 0) {
                fix_d_ = cd > p_.max_depth ? p_.max_depth : cd;
                ++n_ctx_cycles_;
            }
        }
        if (fix_d_ > 0) ++n_dhold_;
    }
    int64_t dcap2_cycles() const { return n_dhold2_; }   /* DLT: cycles its third depth set */

    /* ---------------------------------------------------------- context classes (lever DDC) */
    bool ctx_on() const { return p_.ctx_b1 > 0; }
    /* The bucket of a step whose deepest context is `tokens`: 0 / 1 / 2 (kCtxClasses). 0 with the
     * classes off, so every key of the pre-lever controller is the same key. */
    int  ctx_class_of(int64_t tokens) const {
        if (p_.ctx_b1 <= 0) return 0;
        if (p_.ctx_b2 > p_.ctx_b1 && tokens >= (int64_t)p_.ctx_b2) return kCtxClasses - 1;
        return tokens >= (int64_t)p_.ctx_b1 ? 1 : 0;
    }
    /* The bucket of the step being planned (the one step_time and step_cost default to). */
    int  step_ctx() const { return step_ctx_; }
    int64_t ctx_cycles() const { return n_ctx_cycles_; }   /* DDC: cycles the calibrated depth set */

    /* ---------------------------------------------------------- the adaptive policy */
    bool adaptive() const { return adapt_; }
    /* fn4 (runtime/fn4_switch.h): the policy on or off between steps. On needs a drafter that can
     * run it (Params::adapt_capable); off leaves the estimates, which a later on resumes from. */
    bool can_adapt() const { return (p_.adapt || p_.adapt_capable) && p_.max_depth > 0; }
    bool set_adaptive(bool on) {
        adapt_ = on && can_adapt();
        return adapt_ == on;
    }
    /* Depth 0 (fn4 draft_depth0): on or off between steps. Off returns to the drafting depth at
     * once and ends a probe; the measurements stay. */
    bool depth0() const { return depth0_; }
    void set_depth0(bool on) {
        if (on && !depth0_) zero_held_ = kHold;
        depth0_ = on;
        if (!on) { zero_ = false; probe_left_ = 0; since_probe_ = 0; backoff_k_ = 0; forced_ = false; occ_only_ = false; }
    }
    /* Depth 0 forced (fn4 draft_depth0 2, a test hook): D = 0 at every cycle but the probes, which run at the
     * drafting depth every probe_interval() cycles as at depth 0; no plain step is weighed against the window and
     * no plain probe runs. Exact as depth 0 is: it moves only what a step verifies. It lets one sequence exercise
     * depth 0's paths (the drafter's lend, the context skip) where the measured choice would keep drafting.
     * set_depth0(false) ends it; 0 / 1 / 2 / 3 is depth0_mode(). */
    bool depth0_forced() const { return depth0_ && forced_; }
    void set_depth0_forced(bool on) {
        if (on) { set_depth0(true); occ_only_ = false; }
        forced_ = on && depth0_;
    }
    /* Depth 0 by occupancy only (fn4 draft_depth0 3, ds41-int10): plan_zero's occupancy rule (lever Z0-O, occ()) decides
     * first exactly as under 1; where it does not hold, the cycle drafts (a 0 left over is left at once, a move counted)
     * and nothing is measured or weighed -- no plain-vs-window choice, no probe, no back-off, no lend from a measured 0
     * (the lend under occupancy as under 1). Below occ() rows it always drafts; at occ() rows for occ_k() cycles it holds
     * 0. Exact: it moves only the depth a cycle verifies. set_depth0(false) ends it. */
    bool depth0_occ_only() const { return depth0_ && occ_only_; }
    void set_depth0_occ(bool on) {
        if (on) { set_depth0(true); forced_ = false; }
        occ_only_ = on && depth0_;
    }
    int  depth0_mode() const { return depth0_ ? (forced_ ? 2 : occ_only_ ? 3 : 1) : 0; }
    int  probe_every() const { return probe_every_; }
    void set_probe_every(int n) { probe_every_ = n > 0 ? n : kProbeEvery; }
    /* Probe back-off (fn4 draft_probe_backoff): the most doublings, 0 off; a change starts over. */
    int  backoff() const { return backoff_max_; }
    void set_backoff(int n) {
        backoff_max_ = n < 0 ? 0 : n > kBackoffMax ? kBackoffMax : n;
        backoff_k_ = 0;
    }
    int  backoff_k() const { return backoff_k_; }
    /* Cycles at 0 between probes now: probe_every << backoff_k, at most 4096. */
    int  probe_interval() const {
        if (backoff_k_ <= 0) return probe_every_;
        const int64_t p = (int64_t)probe_every_ << backoff_k_;
        return p > 4096 ? 4096 : (int)p;
    }
    /* The drafter's lend (fn4 draft_lend): 0 off, 1 on after kLendHold cycles, 2..4096 after that
     * many, -1 lent at every step whatever the depth (an identity check of the lent placement: every
     * drafting step then reads the drafter's experts over the link). lend() is the switch as set,
     * lend_hold() the cycles (0 off or forced). */
    int  lend() const { return lend_sw_; }
    int  lend_hold() const { return lend_sw_ <= 0 ? 0 : lend_sw_ == 1 ? kLendHold : lend_sw_; }
    void set_lend(int v) { lend_sw_ = v < -1 ? 0 : v > 4096 ? 4096 : v; }
    /* Whether the engine should lend the drafter's slab for the cycle just planned: depth 0 holds
     * (not a probe's choice) since lend_hold() cycles, and probes are at least kLendInterval apart;
     * or always, under -1. */
    bool lend_wanted() const {
        if (lend_sw_ < 0) return true;
        return adapt_ && depth0_ && lend_hold() > 0 && zero_ && zero_held_ >= lend_hold() && !merged_zero_ &&   /* tp8 MERGE */
               (probe_interval() >= kLendInterval || occ_on_);   /* lever Z0-O: occupancy's 0 runs no probe */
    }
    /* Plain steps measured while lent, for tests and the report. */
    int64_t lent_samples(int n_rows) const { return n_rows >= 1 ? lent_n_[cost_class(n_rows)] : 0; }
    /* The plain step's expected ms for `n_rows` under the lend where measured (else the unlent one);
     * under the borrow, a class with no lent ratio of its own takes a neighbour's (kBorrowMin).
     * `borrowed`, if set, says whether it did. `ctx` is the step's context bucket (-1 = the step
     * being planned). */
    double plain_ms(int n_rows, bool* borrowed = nullptr, int ctx = -1) const;
    /* The borrow (fn4 draft_lend_borrow): on or off between steps. */
    bool borrow() const { return borrow_; }
    void set_borrow(bool on) { borrow_ = on; }
    /* Depth-0 decisions whose plain step was priced with a borrowed ratio. For the report. */
    int64_t borrow_cycles() const { return n_borrow_; }
    /* Lever Z0-H, the lend's hysteresis (fn4 draft_lend_hyst, percent; 0 = off = kHyst throughout): while the
     * drafter's slab is lent or the lend is wanted, a move from depth 0 to drafting needs the window's yield to beat
     * the (lent) plain step's by max(kHyst, draft_lend_hyst %) instead of kHyst. Each move off a lent 0 costs what
     * kHyst does not price: the reclaim's transit steps (hy-z0prof c4nat2, 11.11.2026: 91 steps at 43 ms against
     * 24.7 ms plain), the plain steps unlent until the lend holds again (lend_hold() cycles plus two probe
     * intervals) and the fill; at c4, where the measured yields sit within a few percent (stack2: drafting 0.153
     * tokens a ms, lent plain 0.157-0.163), D7 then flipped 10-28 times a 75 s phase after a 1-user phase. A move
     * back to 0, and every move while not lent, keep kHyst. Exact: it moves only D7's choice of depth. */
    int  lend_hyst() const { return lend_hyst_; }
    void set_lend_hyst(int v) { lend_hyst_ = v < 0 ? 0 : v > 100 ? 100 : v; }
    /* Cycles at which the lend's hysteresis held 0 where kHyst alone would have moved. For the report. */
    int64_t lend_hyst_holds() const { return n_lend_hyst_; }
    /* Lever Z0-O, depth 0 by sustained occupancy (fn4 draft_occ / draft_occ_k; ds41-z0): 0 off (D7 as it was). N > 0:
     * once at least N decode rows have run occ_k() consecutive cycles, depth 0 holds with no probe -- the measured
     * single-step choice (plain step vs the window's yield, probes, the lend's back-off) no longer decides there; once
     * fewer than N rows have run occ_k() consecutive cycles, D7 decides again from its cost model and probes (the
     * 1 .. N-1 row region). At c4 the two yields sit within a few percent (z0ad-fix, 11.11.2026: a block at depth 0
     * 139.0 tok/s, blocks drafting 126-139) and D7's choice swung from 2870 depth-0 cycles in one block to 300-543 in
     * the next. Depth 0 forced (draft_depth0 2) is left as it is. Exact: it moves only D7's choice of depth. */
    static constexpr int kOccK = 32;
    int  occ() const { return occ_n_; }
    void set_occ(int n) {
        occ_n_ = n < 0 ? 0 : n > 64 ? 64 : n;
        if (occ_n_ == 0) { occ_on_ = false; occ_hi_ = occ_lo_ = 0; }
    }
    int  occ_k() const { return occ_k_; }
    void set_occ_k(int k) { occ_k_ = k < 1 ? 1 : k > 4096 ? 4096 : k; }
    /* SPB, the depth cap by occupancy (fn4 draft_dcap / draft_dcap_n; ds41-etp-spb): 0 off (D7 as it was). D > 0: a
     * cycle that plans at least dcap_n() decode rows chooses its head depth over kMinDepth .. D only, and a depth above
     * D in force moves down to that choice at once (no hold, no hysteresis); a cycle under dcap_n() rows chooses as
     * before, so a move back above D waits kHold cycles and kHyst. On the ETP build at 8 sequences D7 settled at depth 4
     * in some starts (40 rows at 2.66 ms a token) where depth 3 ran 32 rows at 2.48 ms (etp/FOLLOWUP.md STEP 1): the
     * other depth's step time is measured only while it runs, so a start can stay on the slower one. Exact: it moves
     * only which depth a step verifies. */
    static constexpr int kDcapN = 8;
    int  dcap() const { return dcap_d_; }
    void set_dcap(int d) { dcap_d_ = d < 0 ? 0 : d > 64 ? 64 : d; }
    /* tp8 loop D20 (loop FINDINGS F56 item 7): draft_dcap_n 100 + N (N 1 .. 64) HOLDS the head depth at the cap from N decode
     * rows: such a cycle verifies min(D, the deepest stop) and makes no yield choice below it -- the two-node pipeline's lane
     * step wall, which the choice weighs, is not the pair's cost (a cheaper drafter pass made D 2 win half of c16's steps on
     * lq141, -7.2 % tokens a step for -7.4 % lane step, c16 -2.7 %). (Not a negative value: fn4's kNoChange is -2.) dcap_n()
     * reads the value as set (100 + N while held). */
    static constexpr int kDcapHold = 100;
    int  dcap_n() const { return dcap_hold_ ? kDcapHold + dcap_n_ : dcap_n_; }
    void set_dcap_n(int n) {
        dcap_hold_ = n > kDcapHold;
        const int a = dcap_hold_ ? n - kDcapHold : n;
        dcap_n_ = a < 1 ? 1 : a > 64 ? 64 : a;
    }
    bool dcap_hold() const { return dcap_hold_; }
    /* DCA, a drafting depth's cost key by age (fn4 draft_cost_age; DRAFTER track 18.11.2026, lq141 c16w): 0 off (D7 as
     * it was). A > 0: a key of depth >= 1 last sampled more than A decode steps of this scheduler ago does not price its
     * depth while a FRESH drafting key of the same row class exists -- that key scaled by the prior's ratio stands in, as
     * for an unmeasured depth, until the depth runs again (no fresh key in the class: the stale mean, as before). A key is
     * sampled only while its depth runs, so without this a depth measured under other conditions (another drafter
     * kernel, a shorter context) keeps its old price for good: on lq141 lane 1 of c16 ran depth 2 for all 720 full
     * steps at 0.283 tokens a ms while lane 0 ran depth 3 at 0.335 with the same period (58.5 / 57.6 ms p50); lane 1's
     * depth-3 key was c16-b1's, measured with the slower drafter. Depth 0 (the plain step) is not aged. Exact: it moves
     * only which depth a step verifies. */
    int  cost_age() const { return cost_age_; }
    void set_cost_age(int a) { cost_age_ = a <= 0 ? 0 : a < 16 ? 16 : a > 65536 ? 65536 : a; }
    bool cost_stale(int depth, int c, int x) const {
        return cost_age_ > 0 && depth > 0 && steps_seen_ - cost_at_[depth][c][x] > (int64_t)cost_age_;
    }
    /* Cycles whose choice the cap bounded (the deepest stop above D), and moves down it forced. For tests and the report. */
    int64_t dcap_cycles() const { return n_dcap_; }
    int64_t dcap_moves() const { return n_dcap_moves_; }
    int64_t dcap_held_cycles() const { return n_dhold_; }   /* D20: cycles the hold set the depth */
    /* tp8 MERGE (fn4 pp_merge; core/sched/lanes.h): while this controller's lane is the MERGED decode lane, the occupancy rule
     * acts at once -- a cycle of >= occ() decode rows runs depth 0 without waiting occ_k() cycles (the merged lane's width is
     * known: 32 rows at c32 are one undrafted pass) -- and a cycle under occ() rows chooses as today (c16's 16 rows draft).
     * Such a forced cycle counts toward neither occupancy's runs nor the drafter slab's lend (lend_wanted false), so the
     * split lanes draft at once and nothing is lent for a merge. Exact: it moves only what a step verifies. */
    void    set_merged(bool on) { merged_ = on; }
    bool    merged() const { return merged_; }
    bool    merged_zero() const { return merged_zero_; }
    int64_t merged_zero_cycles() const { return n_mzero_; }
    /* Whether occupancy holds depth 0 now; the cycles it held, and its moves (on and off). For tests and the report. */
    bool    occ_held() const { return occ_on_; }
    int64_t occ_cycles() const { return n_occ_; }
    int64_t occ_moves() const { return n_occ_moves_; }
    /* Whether the head drafts this cycle: false only while depth 0 holds D at 0, or a plain probe
     * runs. A block drafter's context pass runs either way; its query pass and every verify row
     * do not. */
    bool head_runs() const { return p_.max_depth > 0 && !zero_now(); }
    /* Depth 0's counters: cycles planned at D = 0, cycles of probes, and moves between 0 and the
     * drafting depth. For tests and the fn4 report. */
    int64_t zero_cycles() const { return n_zero_; }
    int64_t probe_cycles() const { return n_probe_; }
    int64_t zero_moves() const { return n_zero_moves_; }
    /* The window this sequence may draft into: min(D, its stop), starting its estimate on the
     * first ask; max_depth when the policy is off. Before any step chooses D, D is the ceiling. */
    int  window_for(DraftAdapt& s) const;
    /* As window_for() but never starts an estimate; 0 if not started. For reporting. */
    int  window_of(const DraftAdapt& s) const;
    /* One verify of this sequence: `drafted` proposed, a prefix of `accepted` taken. Updates the
     * estimate, and the stop once past the hold. Returns the stop. */
    int  adapt_observe(DraftAdapt& s, int drafted, int accepted) const;
    /* A finished sequence: its estimate joins the prior that new sequences start from.
     *
     * Per sequence, not per verify. Under this policy, pooled accepted(j) / reached(j) is biased:
     * only well-predicted texts get windows deep enough to measure deep positions. Here each
     * finished sequence counts once at every position, using its edge extrapolation where it never
     * reached (adapt_observe), so shallow texts pull deep positions down as much as deep ones hold
     * them up. */
    void adapt_retire(const DraftAdapt& s);
    /* The prior a sequence starting now is given at position `j`. For tests and logs. */
    double prior_at(int j) const;

    /* D for the step being opened. `seq` holds the estimates of the `n_seq` drafting sequences
     * (started here if needed), `n_rows` all decode rows (the rest emit one token and draft
     * nothing). `ctx_tokens` is the step's deepest context (lever DDC; 0 with the classes off, the
     * bucket of everything). Moves D past the hold and hysteresis; with nothing to draft, D stays.
     * Returns D. */
    int  plan_step(DraftAdapt* const* seq, int n_seq, int n_rows, int64_t ctx_tokens = 0);
    /* The step depth in force: 0 before the first step chose one, and while depth 0 holds D at 0
     * (head_runs() tells the two apart). */
    int  step_depth() const {
        if (zero_now()) return 0;
        return probe_left_ > 0 && probe_d_ > 0 ? probe_d_ : step_d_;
    }
    /* The deepest window a step at depth D carries: D capped at the deepest stop it was chosen
     * over; the ceiling before the first choice or with the policy off. Proposals from outside
     * the head (prompt lookup) are held to it, so they add no deeper pass shape. */
    int  step_window() const {
        if (zero_now()) return 0;
        return adapt_ && step_w_ > 0 ? step_w_ : next_depth();
    }

    /* T(depth, n): a decode step with deepest window `depth` and `n_rows` decode rows took `ms`
     * since the end of the previous step. Fed by Scheduler::step_finished; adaptive policy only.
     * Depth 0, a plain step at D = 0, only under depth 0. `ctx` is the step's context bucket
     * (lever DDC; -1 = the bucket of the step being planned). */
    void step_time(int depth, int n_rows, double ms, double tokens = -1.0, int lend = kLendResident,
                   int ctx = -1);
    /* Expected cost of a step at `depth` with `n_rows` rows: the key's mean (ms) if it has
     * samples; else the nearest measured key scaled by the prior's ratio (1 + 0.06 d); else the
     * unitless prior itself. The nearest key is in the step's own context bucket first, another
     * bucket's only when the step's own is empty (lever DDC; -1 = the step's bucket). */
    double step_cost(int depth, int n_rows, int ctx = -1) const;
    /* Samples behind a key: for tests and logs. */
    int64_t cost_samples(int depth, int n_rows, int ctx = -1) const;

    /* E(d) for `s`'s current estimate: expected tokens emitted by a verify of d drafts, the
     * verified token included. For tests and logs. */
    double yield(const DraftAdapt& s, int d) const;
    /* Histogram of verifies by window, counted only under the adaptive policy. */
    int64_t verified_at(int d) const {
        return (d >= 0 && d <= RAD_SCHED_MAX_SPEC) ? by_depth_[d] : 0;
    }

    /* One verify's outcome: `drafted` proposed, a prefix of `accepted` taken. Metrics only. */
    void observe(int drafted, int accepted);

    /* Metrics (spec §14). Cumulative and exact. */
    int64_t drafted()  const { return tot_drafted_; }
    int64_t accepted() const { return tot_accepted_; }
    float   acceptance() const {
        return tot_drafted_ ? (float)((double)tot_accepted_ / (double)tot_drafted_) : 0.0f;
    }

    /* Per-position acceptance, a diagnostic rather than a policy input. The pooled ratio cannot
     * tell a drafter that decays gradually from one that fails at a specific position.
     *
     * `reached`: every earlier position was accepted, so this one was evaluated. `hits`: and it
     * was accepted. Their ratio is the conditional acceptance. Unreached positions are not
     * charged, so a rejection at position 0 does not count against later positions. */
    int64_t reached(int j) const {
        return (j >= 0 && j < RAD_SCHED_MAX_SPEC) ? reach_[j] : 0;
    }
    int64_t hits(int j) const {
        return (j >= 0 && j < RAD_SCHED_MAX_SPEC) ? hit_[j] : 0;
    }
    /* The deepest position any draft has reached; bounds the meaningful part of both arrays. */
    int     depth_seen() const { return seen_; }

private:
    Params  p_;
    int64_t tot_drafted_ = 0, tot_accepted_ = 0;
    int64_t reach_[RAD_SCHED_MAX_SPEC] = {};
    int64_t hit_  [RAD_SCHED_MAX_SPEC] = {};
    int     seen_ = 0;

    /* The adaptive policy as configure() resolved it. */
    bool    adapt_ = false;
    double  alpha_ = 0.0;                         /* the smoothing step from kHalfLife */
    int64_t by_depth_[RAD_SCHED_MAX_SPEC + 1] = {};
    int32_t step_d_ = 0;                          /* D; 0 until a step chose one */
    int32_t step_w_ = 0;                          /* min(D, the deepest stop it saw) */
    int32_t step_held_ = 0;                       /* steps since D last moved */
    /* Depth 0. step_d_ stays the drafting depth (the policy above, unchanged); zero_ says D is 0
     * instead. A probe runs probe_left_ more cycles at probe_d_ (0: a plain probe from drafting;
     * else the drafting depth, from 0). */
    bool    depth0_ = false;
    bool    forced_ = false;                      /* depth0_forced() */
    bool    occ_only_ = false;                    /* depth0_occ_only() (draft_depth0 3) */
    int32_t probe_every_ = kProbeEvery;
    bool    zero_ = false;
    int32_t zero_held_ = 0;                       /* cycles since zero_ last moved */
    int32_t probe_left_ = 0;
    int32_t probe_d_ = 0;
    int32_t since_probe_ = 0;                     /* cycles at 0 since the last probe */
    int64_t cycles_ = 0;                          /* cycles planned */
    int64_t plain_at_[kCostClasses] = {};         /* cycles_ at each class's last plain sample */
    int64_t plain_probe_at_ = 0;                  /* cycles_ at the last plain probe's start */
    int32_t zero_run_ = 0;                        /* consecutive cycles the head has not run */
    /* The drafting steps' MEASURED tokens and time per class (moving averages, any depth): what
     * depth 0 is weighed against besides the estimates' E(D) / T(D), which can be optimistic
     * (a new sequence starts from the prior). */
    double  dtok_[kCostClasses] = {};
    double  dms_[kCostClasses] = {};
    int64_t dn_[kCostClasses] = {};
    int64_t n_zero_ = 0, n_probe_ = 0, n_zero_moves_ = 0;
    /* Probe back-off and the lend (see the top of this file). lent_ratio_: plain steps measured
     * while lent over the unlent plain mean at the time (a ratio follows a growing context as the
     * unlent mean does); lent_ms_: their mean, for a class with no unlent plain step. */
    int32_t backoff_max_ = 0, backoff_k_ = 0;
    int32_t lend_sw_ = 0;
    double  lent_ratio_[kCostClasses] = {};
    double  lent_ms_[kCostClasses] = {};
    int64_t lent_n_[kCostClasses] = {};
    int64_t lent_rn_[kCostClasses] = {};
    bool    borrow_ = false;
    int64_t n_borrow_ = 0;
    /* Lever Z0-H (lend_hyst()): the switch, the last step's lend state as step_time saw it, the holds. */
    int32_t lend_hyst_ = 0;
    bool    lent_seen_ = false;
    int64_t n_lend_hyst_ = 0;
    /* Lever Z0-O (occ()): the switch, the cycles, the state, the consecutive cycles at >= N and < N rows, counters. */
    int32_t occ_n_ = 0;
    int32_t occ_k_ = kOccK;
    bool    occ_on_ = false;
    int32_t occ_hi_ = 0, occ_lo_ = 0;
    int64_t n_occ_ = 0, n_occ_moves_ = 0;
    /* tp8 MERGE (set_merged): the lane is the merged one; this cycle's depth 0 is the merged rule's; its cycles */
    bool    merged_ = false, merged_zero_ = false;
    int64_t n_mzero_ = 0;
    /* SPB (dcap()): the switch, its row threshold, the counters. */
    int32_t dcap_d_ = 0;
    int32_t dcap_n_ = kDcapN;
    int32_t dcap_free_ = 0;                       /* cycles since the cap last bounded a choice */
    int64_t n_dcap_ = 0, n_dcap_moves_ = 0;
    int64_t n_dhold2_ = 0;   /* lever DLT */
    bool    dcap_hold_ = false;                   /* D20: draft_dcap_n 101 .. 164 */
    int64_t n_dhold_ = 0;
    int32_t fix_d_ = 0;                           /* DLH: the fixed window's held depth this cycle (0: the configured) */
    /* DCA (cost_age()): the switch, the decode steps step_time has seen, each key's step at its last sample. */
    int32_t cost_age_ = 0;
    int64_t steps_seen_ = 0;
    int64_t cost_at_[RAD_SCHED_MAX_SPEC + 1][kCostClasses][kCtxClasses] = {};
    /* DDC (ctx_class_of): the bucket of the step being planned (one step a time, as step_d_). */
    int32_t step_ctx_ = 0;
    int64_t n_ctx_cycles_ = 0;
    /* The ratio class `c` borrows (kBorrowMin, kBorrowDamp), or 0 when no neighbour has one. */
    double  borrowed_ratio(int c) const;
    bool    zero_now() const {
        return adapt_ && depth0_ && (probe_left_ > 0 ? probe_d_ == 0 : zero_);
    }
    /* The prior from finished sequences (adapt_retire), and how many are behind it. */
    float   prior_[RAD_SCHED_MAX_SPEC] = {};
    int64_t prior_n_ = 0;
    /* T(d, class): the mean step time of each key, and the steps behind it (lever DDC: each key in
     * each of the context buckets). */
    double  cost_ms_[RAD_SCHED_MAX_SPEC + 1][kCostClasses][kCtxClasses] = {};
    int64_t cost_n_ [RAD_SCHED_MAX_SPEC + 1][kCostClasses][kCtxClasses] = {};

    /* Depth 0's half of plan_step: tok[d] the expected tokens at each depth, `plain` the rows
     * that draft nothing. */
    void    plan_zero(const double* tok, double plain, int n_rows);
    /* Fill a sequence's estimate from the prior and set its first stop. */
    void    start(DraftAdapt& s) const;
    /* The deepest draft whose chance of being emitted is at least kDraftMinChance. */
    int     stop_of(const float* a) const;
    static int cost_class(int n_rows);
};

}  /* namespace rad */
