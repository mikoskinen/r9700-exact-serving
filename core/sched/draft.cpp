/* draft.cpp -- the static draft-depth policy and the adaptive one (`--draft-window adaptive`).
 * See draft.h.
 */
#include "draft.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace rad {

namespace {

/* Step-cost prior, a shape rather than a measurement: each draft adds 6% to a step (one serial
 * head round plus one verify row on a weight-bound step). Once anything is measured only its
 * ratios are used: an unmeasured depth is the nearest measured one scaled by prior(d) / prior(d'). */
constexpr double kCostSlope = 0.06;
double cost_prior(int d) { return 1.0 + kCostSlope * (double)d; }

/* A step-time mean is a running mean for the first steps, then a moving average with a half-life
 * of 32 steps: long enough to average out one-off costs (a tier copy, a recording, a prefix-cache
 * trim), short enough to follow a context growing by a few thousand tokens over a reply. */
constexpr double kCostHalfLife = 32.0;
/* Once a key has 4 samples, one step counts for at most 4x its mean. A step that waited on
 * something else (a first recording, an allocation, a host stall) says nothing about its depth's
 * cost. Below 4 samples the mean is not a trustworthy reference to clip against. */
constexpr double kCostOutlier = 4.0;
constexpr int64_t kCostClipAfter = 4;

/* The prior weighs as much as this many verifies. The (n+1)-th verify moves an estimate by
 * 1 / (n + k + 1), a running mean over prior and evidence, until that falls below the half-life's
 * step and the moving average takes over. Without it a sequence would spend its first ~16
 * verifies at the prior's window, most of a short answer. */
constexpr double kPriorWeight = 4.0;

/* The weight of the (n+1)-th sample in an estimate that is a running mean until 1 / (n + 1)
 * falls below a moving average's step at half-life `h` samples, and that average after. */
double settle_weight(double h, int64_t n) {
    return std::fmax(1.0 - std::exp2(-1.0 / h), 1.0 / (double)(n + 1));
}

}  /* namespace */

int DraftController::configure(const Params& p) {
    if (p.max_depth < 0 || p.max_depth > RAD_SCHED_MAX_SPEC) {
        RAD_ERR("draft depth %d is outside 0..%d -- the verify kernel band is %d query rows",
                p.max_depth, RAD_SCHED_MAX_SPEC, RAD_SCHED_MAX_SPEC);
        return RAD_E_INVAL;
    }
    if (p.ctx_b1 < 0 || p.ctx_b2 < 0 || (p.ctx_b2 > 0 && p.ctx_b2 <= p.ctx_b1)) {
        RAD_ERR("draft context borders %d / %d are not an increasing pair of token counts (0 / 0 is "
                "off)", p.ctx_b1, p.ctx_b2);
        return RAD_E_INVAL;
    }
    for (int x = 0; x < kCtxClasses; ++x) {
        if (p.ctx_depth[x] < 0 || p.ctx_depth[x] > p.max_depth) {
            RAD_ERR("draft context depth %d of bucket %d is outside 0..%d", p.ctx_depth[x], x,
                    p.max_depth);
            return RAD_E_INVAL;
        }
        if (p.ctx_depth[x] > 0 && p.ctx_b1 <= 0) {
            RAD_ERR("draft context depth %d of bucket %d needs the context borders "
                    "(--draft-ctx-borders)", p.ctx_depth[x], x);
            return RAD_E_INVAL;
        }
    }
    p_ = p;
    tot_drafted_ = tot_accepted_ = 0;
    for (int j = 0; j < RAD_SCHED_MAX_SPEC; ++j) { reach_[j] = 0; hit_[j] = 0; }
    seen_ = 0;

    adapt_ = p.adapt && p.max_depth > 0;
    alpha_ = 1.0 - std::exp2(-1.0 / kHalfLife);
    step_d_ = 0;
    step_w_ = 0;
    step_held_ = 0;
    prior_n_ = 0;
    for (int j = 0; j < RAD_SCHED_MAX_SPEC; ++j) prior_[j] = 0.0f;
    for (int d = 0; d <= RAD_SCHED_MAX_SPEC; ++d) {
        by_depth_[d] = 0;
        for (int c = 0; c < kCostClasses; ++c)
            for (int x = 0; x < kCtxClasses; ++x) { cost_ms_[d][c][x] = 0.0; cost_n_[d][c][x] = 0; cost_at_[d][c][x] = 0; }
    }
    steps_seen_ = 0;
    step_ctx_ = 0;
    n_ctx_cycles_ = 0;
    depth0_ = p.depth0;
    forced_ = p.depth0 && p.depth0_forced;
    occ_only_ = p.depth0 && p.depth0_occ && !forced_;
    probe_every_ = p.probe_every > 0 ? p.probe_every : kProbeEvery;
    zero_ = false;
    zero_held_ = kHold;
    probe_left_ = 0;
    probe_d_ = 0;
    since_probe_ = 0;
    cycles_ = 0;
    for (int c = 0; c < kCostClasses; ++c) {
        plain_at_[c] = 0;
        dtok_[c] = dms_[c] = 0.0;
        dn_[c] = 0;
    }
    plain_probe_at_ = -(int64_t)RAD_SCHED_MAX_SPEC * 4096;
    zero_run_ = 0;
    n_zero_ = n_probe_ = n_zero_moves_ = 0;
    set_backoff(p.backoff);
    set_lend(p.lend);
    borrow_ = p.borrow;
    n_borrow_ = 0;
    for (int c = 0; c < kCostClasses; ++c) {
        lent_ratio_[c] = lent_ms_[c] = 0.0;
        lent_n_[c] = lent_rn_[c] = 0;
    }
    if (adapt_)
        RAD_INFO("draft depth: adaptive, %d..%d; a sequence stops at the first draft emitted less "
                 "than %.0f%% of the time, and the depth moves at +%.0f%% at most every %d steps",
                 depth0_ ? 0 : kMinDepth, p_.max_depth, 100.0 * kDraftMinChance, 100.0 * kHyst,
                 kHold);
    if (adapt_ && depth0_)
        RAD_INFO("draft depth 0: a step drafts nothing and verifies nothing where a plain step, "
                 "measured, emits %.0f%% more tokens a millisecond than the window; at 0, %d "
                 "cycles of the drafting depth every %d keep its estimates measured",
                 100.0 * kHyst, kProbeSteps, probe_every_);
    if (adapt_ && forced_)
        RAD_INFO("draft depth 0 FORCED (RADIANCE_DRAFT_DEPTH0=2, a test hook): every cycle at 0 but the "
                 "probes; nothing is weighed");
    if (adapt_ && occ_only_)
        RAD_INFO("draft depth 0 by OCCUPANCY ONLY (RADIANCE_DRAFT_DEPTH0=3): 0 only where draft_occ's rule holds; "
                 "below it every cycle drafts, nothing measured or weighed (no probe, no back-off)");
    if (adapt_ && depth0_ && backoff_max_ > 0)
        RAD_INFO("draft probe back-off: each probe that leaves depth 0 in place doubles the interval to "
                 "the next, up to %d cycles; a move between 0 and drafting starts it over",
                 (int)std::min<int64_t>((int64_t)probe_every_ << backoff_max_, 4096));
    if (ctx_on())
        RAD_INFO("draft context classes (lever DDC): steps under %d tokens, %d .. %d, and %d and up; %s",
                 p_.ctx_b1, p_.ctx_b1, p_.ctx_b2 > p_.ctx_b1 ? p_.ctx_b2 - 1 : p_.ctx_b1, p_.ctx_b2,
                 adapt_ ? "the depth's price is kept per bucket"
                        : "the fixed window's depth is held per bucket's calibration");
    return RAD_OK;
}

void DraftController::observe(int drafted, int accepted) {
    if (drafted <= 0) return;
    if (drafted > RAD_SCHED_MAX_SPEC) drafted = RAD_SCHED_MAX_SPEC;
    if (accepted < 0) accepted = 0;
    if (accepted > drafted) accepted = drafted;
    tot_drafted_  += drafted;
    tot_accepted_ += accepted;

    /* Position j is evaluated only if every earlier position was accepted: 0..accepted-1 are
     * evaluated and accepted, position `accepted` (if drafted) evaluated and rejected, and nothing
     * past it is reached. */
    const int last = accepted < drafted ? accepted : drafted - 1;
    for (int j = 0; j <= last; ++j) {
        ++reach_[j];
        if (j < accepted) ++hit_[j];
    }
    if (drafted > seen_) seen_ = drafted;
    if (adapt_) ++by_depth_[drafted];
}

/* ------------------------------------------------------------------ the step's cost */
int DraftController::cost_class(int n_rows) {
    int c = 0;
    while (c + 1 < kCostClasses && n_rows >= (2 << c)) ++c;
    return c;
}

void DraftController::step_time(int depth, int n_rows, double ms, double tokens, int lend, int ctx) {
    if (!adapt_ || depth < (depth0_ ? 0 : 1) || depth > p_.max_depth || n_rows < 1 ||
        !(ms > 0.0) || !std::isfinite(ms))
        return;
    int x = ctx >= 0 ? ctx : step_ctx_;              /* lever DDC: the step's context bucket */
    if (!ctx_on()) x = 0;                            /* off: one key, whatever bucket was named */
    if (x < 0) x = 0;
    if (x >= kCtxClasses) x = kCtxClasses - 1;
    ++steps_seen_;                    /* DCA: the age of a cost key is counted in these steps */
    lent_seen_ = lend == kLendLent;   /* lever Z0-H: the lend's state at the last step */
    /* A plain step still warming up (kPlainWarm) is no sample. */
    if (depth == 0 && zero_run_ <= 1 + kPlainWarm) return;
    /* The drafter's lend (lever DL): a step while its slab moved is no sample; a drafting step
     * while it is lent read the drafter's experts over the link, which a drafting step does not
     * once the drafter is back, so it is none either. */
    if (lend == kLendTransit || (lend == kLendLent && depth > 0)) return;
    const int c = cost_class(n_rows);
    if (depth == 0) plain_at_[c] = cycles_;
    if (lend == kLendLent) {
        /* A plain step while lent: its own mean, and its ratio to the unlent plain step as last
         * measured (that mean does not move while lent: no unlent plain step runs). The ratio and
         * the lent mean stay per row class: they price a fraction of the step, not its window. */
        double t = ms;
        if (lent_n_[c] >= kCostClipAfter && t > kCostOutlier * lent_ms_[c]) t = kCostOutlier * lent_ms_[c];
        const double w = settle_weight(kCostHalfLife, lent_n_[c]);
        lent_ms_[c] = lent_n_[c] ? lent_ms_[c] + w * (t - lent_ms_[c]) : t;
        ++lent_n_[c];
        if (cost_n_[0][c][x] > 0 && cost_ms_[0][c][x] > 0.0) {
            const double r = std::fmin(std::fmax(t / cost_ms_[0][c][x], kLentRatioMin), kLentRatioMax);
            const double wr = settle_weight(kCostHalfLife, lent_rn_[c]);
            lent_ratio_[c] = lent_rn_[c] ? lent_ratio_[c] + wr * (r - lent_ratio_[c]) : r;
            ++lent_rn_[c];
        }
        return;
    }
    if (depth > 0 && tokens > 0.0 && std::isfinite(tokens)) {
        double t = ms;
        if (dn_[c] >= kCostClipAfter && t > kCostOutlier * dms_[c]) t = kCostOutlier * dms_[c];
        const double w = settle_weight(kCostHalfLife, dn_[c]);
        dtok_[c] = dn_[c] ? dtok_[c] + w * (tokens - dtok_[c]) : tokens;
        dms_[c]  = dn_[c] ? dms_[c] + w * (t - dms_[c]) : t;
        ++dn_[c];
    }
    /* DCA: a key sampled again after it went stale starts over -- its old mean is the other conditions'. */
    if (cost_stale(depth, c, x)) cost_n_[depth][c][x] = 0;
    double&  m = cost_ms_[depth][c][x];
    int64_t& n = cost_n_[depth][c][x];
    if (n >= kCostClipAfter && ms > kCostOutlier * m) ms = kCostOutlier * m;
    const double w = settle_weight(kCostHalfLife, n);
    m = n ? m + w * (ms - m) : ms;
    ++n;
    cost_at_[depth][c][x] = steps_seen_;
}

double DraftController::borrowed_ratio(int c) const {
    for (int d = 1; d < kCostClasses; ++d) {
        const int lo = c - d, hi = c + d;
        if (lo >= 0 && lent_rn_[lo] >= kBorrowMin) return lent_ratio_[lo];
        if (hi < kCostClasses && lent_rn_[hi] >= kBorrowMin)
            return 1.0 - (1.0 - lent_ratio_[hi]) * std::pow(kBorrowDamp, (double)d);
    }
    return 0.0;
}

double DraftController::plain_ms(int n_rows, bool* borrowed, int ctx) const {
    if (borrowed) *borrowed = false;
    int x = ctx >= 0 ? ctx : step_ctx_;
    if (!ctx_on()) x = 0;
    if (x < 0) x = 0;
    if (x >= kCtxClasses) x = kCtxClasses - 1;
    const int c = n_rows >= 1 ? cost_class(n_rows) : 0;
    const double base = cost_ms_[0][c][x];
    if (lend_hold() <= 0) return base;
    if (lent_n_[c] > 0 && cost_n_[0][c][x] <= 0) return lent_ms_[c];
    if (lent_rn_[c] > 0) return base * lent_ratio_[c];
    /* No ratio of its own: the unlent plain step, or under the borrow a neighbour's ratio on it. */
    if (borrow_ && cost_n_[0][c][x] > 0) {
        const double r = borrowed_ratio(c);
        if (r > 0.0) {
            if (borrowed) *borrowed = true;
            return base * r;
        }
    }
    return base;
}

int64_t DraftController::cost_samples(int depth, int n_rows, int ctx) const {
    if (depth < 0 || depth > RAD_SCHED_MAX_SPEC || n_rows < 1) return 0;
    int x = ctx >= 0 ? ctx : step_ctx_;
    if (!ctx_on()) x = 0;
    if (x < 0) x = 0;
    if (x >= kCtxClasses) x = kCtxClasses - 1;
    return cost_n_[depth][cost_class(n_rows)][x];
}

double DraftController::step_cost(int depth, int n_rows, int ctx) const {
    /* Depth 0 has a key of its own, and like an unmeasured depth borrows the nearest measured
     * window scaled by the prior's shape. plan_step never chooses 0 on a borrowed price: a plain
     * step costs much less than the prior's 1 / 1.06 of a one-draft step wherever verify rows
     * read experts, so it is measured first (a plain probe). */
    if (depth < 0 || depth > RAD_SCHED_MAX_SPEC) return 0.0;
    int x = ctx >= 0 ? ctx : step_ctx_;
    if (!ctx_on()) x = 0;
    if (x < 0) x = 0;
    if (x >= kCtxClasses) x = kCtxClasses - 1;
    const int c = n_rows >= 1 ? cost_class(n_rows) : 0;
    if (cost_n_[depth][c][x] > 0 && !cost_stale(depth, c, x)) return cost_ms_[depth][c][x];
    if (cost_age_ > 0 && depth > 0) {
        /* DCA: a stale or unmeasured drafting depth takes the nearest FRESH drafting key of this class (shallower
         * on a tie) by the prior's ratio; with none fresh here, its own mean if it has one, else the rule below. */
        int best = -1;
        for (int d = 1; d <= p_.max_depth; ++d) {
            if (cost_n_[d][c][x] <= 0 || cost_stale(d, c, x)) continue;
            if (best < 0 || std::abs(d - depth) < std::abs(best - depth)) best = d;
        }
        if (best > 0) return cost_ms_[best][c][x] * cost_prior(depth) / cost_prior(best);
        if (cost_n_[depth][c][x] > 0) return cost_ms_[depth][c][x];
    }
    /* Nearest measured key: the step's own context bucket first, another bucket's only when its
     * own has none (nearest bucket, the lower one on a tie, as the row classes below); within a
     * bucket this class first (nearest depth, shallower on a tie), then the nearest row class. Only
     * its ratio to the prior is borrowed, so D's comparison across depths in one class follows the
     * prior's shape until those depths are measured. */
    for (int dx = 0; dx < kCtxClasses; ++dx) {
        for (int sgn = 0; sgn < 2; ++sgn) {
            const int kx = sgn ? x + dx : x - dx;
            if (kx < 0 || kx >= kCtxClasses || (dx == 0 && sgn)) continue;
            for (int dc = 0; dc < kCostClasses; ++dc) {
                for (int sc = 0; sc < 2; ++sc) {
                    const int k = sc ? c + dc : c - dc;
                    if (k < 0 || k >= kCostClasses || (dc == 0 && sc)) continue;
                    int best = -1;
                    for (int d = 1; d <= p_.max_depth; ++d) {
                        if (cost_n_[d][k][kx] <= 0) continue;
                        if (best < 0 || std::abs(d - depth) < std::abs(best - depth)) best = d;
                    }
                    if (best > 0) return cost_ms_[best][k][kx] * cost_prior(depth) / cost_prior(best);
                }
            }
        }
    }
    return cost_prior(depth);
}

/* ------------------------------------------------------------------ one sequence */
int DraftController::stop_of(const float* a) const {
    double p = 1.0;
    int d = 0;
    while (d < p_.max_depth) {
        p *= (double)a[d];
        if (p < kDraftMinChance) break;
        ++d;
    }
    return d < kMinDepth ? kMinDepth : d;
}

double DraftController::prior_at(int j) const {
    if (j < 0 || j >= RAD_SCHED_MAX_SPEC) return 0.0;
    return prior_n_ >= kPriorMinSeqs ? (double)prior_[j] : kPrior;
}

void DraftController::start(DraftAdapt& s) const {
    /* From finished sequences once there are enough (adapt_retire), else the fixed kPrior. */
    for (int j = 0; j < p_.max_depth; ++j) {
        s.a[j] = (float)prior_at(j);
        s.n[j] = 0;
    }
    s.depth = stop_of(s.a);
    s.held  = 0;
}

void DraftController::adapt_retire(const DraftAdapt& s) {
    if (!adapt_ || s.depth <= 0 || (double)s.n[0] < kHalfLife) return;
    const double w = settle_weight(kPriorHalfLifeSeqs, prior_n_);
    for (int j = 0; j < p_.max_depth; ++j)
        prior_[j] = prior_n_ ? (float)((double)prior_[j] + w * ((double)s.a[j] - (double)prior_[j]))
                             : s.a[j];
    ++prior_n_;
}

double DraftController::yield(const DraftAdapt& s, int d) const {
    if (d > p_.max_depth) d = p_.max_depth;
    double e = 1.0, run = 1.0;
    for (int k = 1; k <= d; ++k) { run *= (double)s.a[k - 1]; e += run; }
    return e;
}

int DraftController::window_of(const DraftAdapt& s) const {
    if (!adapt_) return p_.max_depth;
    if (s.depth <= 0 || zero_now()) return 0;
    const int d = step_depth();
    const int D = d > 0 ? d : p_.max_depth;
    return s.depth < D ? s.depth : D;
}

int DraftController::window_for(DraftAdapt& s) const {
    if (!adapt_) return p_.max_depth;
    if (s.depth <= 0) start(s);
    return window_of(s);
}

int DraftController::adapt_observe(DraftAdapt& s, int drafted, int accepted) const {
    if (!adapt_) return p_.max_depth;
    if (s.depth <= 0) start(s);
    if (drafted <= 0) return s.depth;
    const int D = p_.max_depth;
    if (drafted > D) drafted = D;
    if (accepted < 0) accepted = 0;
    if (accepted > drafted) accepted = drafted;

    /* The positions this verify evaluated, by observe()'s rule. Positions past the first
     * rejection were never evaluated and are not updated here. */
    const int last = accepted < drafted ? accepted : drafted - 1;
    for (int j = 0; j <= last; ++j) {
        const double w = std::fmax(alpha_, 1.0 / ((double)s.n[j] + kPriorWeight + 1.0));
        const double x = j < accepted ? 1.0 : 0.0;
        s.a[j] = (float)((double)s.a[j] + w * (x - (double)s.a[j]));
        if (s.n[j] < UINT16_MAX) ++s.n[j];
    }
    /* Positions past the window drift toward its deepest one. Otherwise a sequence held shallow
     * by prose that turns into code would keep its stale deep estimates and never draft deep
     * enough to update them. Assumes acceptance decays smoothly with position; when wrong it costs
     * a move out and back. */
    const double edge = (double)s.a[drafted - 1];
    for (int j = drafted; j < D; ++j)
        s.a[j] = (float)((double)s.a[j] + alpha_ * (edge - (double)s.a[j]));

    /* The stop moves only past the hold: it is this sequence's share of the step's shape. */
    if (s.held < INT32_MAX) ++s.held;
    if (s.held < kHold) return s.depth;
    const int d = stop_of(s.a);
    if (d != s.depth) {
        s.depth = d;
        s.held  = 0;
    }
    return s.depth;
}

/* ------------------------------------------------------------------ the step */
int DraftController::plan_step(DraftAdapt* const* seq, int n_seq, int n_rows, int64_t ctx_tokens) {
    step_ctx_ = ctx_class_of(ctx_tokens);   /* lever DDC: the step's bucket, for its prices */
    if (!adapt_ || n_seq <= 0) return step_d_;
    if (n_rows < n_seq) n_rows = n_seq;
    const int M = p_.max_depth;

    /* Expected tokens at each head depth: sum_i E_i(min(D, stop_i)), plus one per non-drafting
     * row. Candidates end at the deepest stop, since a deeper D changes nothing. */
    double tok[RAD_SCHED_MAX_SPEC + 1] = {};
    int top = kMinDepth;
    for (int i = 0; i < n_seq; ++i) {
        DraftAdapt& s = *seq[i];
        if (s.depth <= 0) start(s);
        if (s.depth > top) top = s.depth;
        double e = 1.0, run = 1.0;
        for (int d = 1; d <= M; ++d) {
            if (d <= s.depth) { run *= (double)s.a[d - 1]; e += run; }
            tok[d] += e;
        }
    }
    const double plain = (double)(n_rows - n_seq);
    if (top > M) top = M;
    /* SPB (dcap()): from dcap_n() decode rows the choice is made over kMinDepth .. D only. */
    int lim = top;
    const bool capped = dcap_d_ > 0 && n_rows >= dcap_n_ && top > std::max(dcap_d_, (int32_t)kMinDepth);
    if (capped) {
        lim = std::max(dcap_d_, (int32_t)kMinDepth);
        ++n_dcap_;
        dcap_free_ = 0;
    } else if (dcap_free_ < INT32_MAX) {
        ++dcap_free_;
    }

    int best = kMinDepth;
    double best_g = -1.0;
    for (int d = kMinDepth; d <= lim; ++d) {
        const double g = (tok[d] + plain) / step_cost(d, n_rows);
        if (g > best_g) { best_g = g; best = d; }
    }

    /* tp8 loop D20: the hold (draft_dcap_n 100 + N) -- from its N rows the depth is the cap, at once, no yield choice */
    const bool held = dcap_hold_ && dcap_d_ > 0 && n_rows >= dcap_n_;
    /* Move only after kHold steps and only for kHyst more yield than the current depth. The
     * first drafting step takes the best outright. */
    if (held) {
        const int hd = std::max(dcap_d_, (int32_t)kMinDepth);
        if (step_d_ != hd)
            RAD_DEBUG("draft window: head depth %d -> %d held at the cap over %d drafting of %d rows (draft_dcap %d from %d rows, "
                      "held)", step_d_, hd, n_seq, n_rows, dcap_d_, dcap_n_);
        step_d_ = hd;
        step_held_ = 0;
        ++n_dhold_;
    } else if (step_d_ <= 0) {
        step_d_ = best;
        step_held_ = 0;
    } else if (capped && step_d_ > lim) {
        /* SPB: a depth above the cap in force moves down to the capped choice at once. */
        RAD_DEBUG("draft window: head depth %d -> %d over %d drafting of %d rows (draft_dcap %d from %d rows)", step_d_,
                  best, n_seq, n_rows, dcap_d_, dcap_n_);
        step_d_ = best;
        step_held_ = 0;
        ++n_dcap_moves_;
    } else {
        if (step_held_ < INT32_MAX) ++step_held_;
        const int cur = step_d_ < top ? step_d_ : top;
        const double cur_g = (tok[cur] + plain) / step_cost(cur, n_rows);
        /* SPB: above the cap only kHold cycles after it last held (with the cap off, always) */
        const bool rise_ok = dcap_d_ <= 0 || best <= dcap_d_ || dcap_free_ >= kHold;
        if (best != cur && step_held_ >= kHold && best_g > cur_g * (1.0 + kHyst) && rise_ok) {
            RAD_DEBUG("draft window: head depth %d -> %d over %d drafting of %d rows (%.3f -> "
                      "%.3f tokens per unit of step cost)", step_d_, best, n_seq, n_rows, cur_g,
                      best_g);
            step_d_ = best;
            step_held_ = 0;
        }
    }
    step_w_ = step_d_ < top ? step_d_ : top;
    if (depth0_) {
        plan_zero(tok, plain, n_rows);
        zero_run_ = zero_now() ? (zero_run_ < INT32_MAX ? zero_run_ + 1 : zero_run_) : 0;
    }
    return step_depth();
}

/* Depth 0, after the drafting depth is chosen: whether this cycle runs at D = 0 instead. The
 * drafting depth step_w_ is the window the step would verify; its yield per millisecond is weighed
 * against the measured plain step's, with the same hold and hysteresis as a move of D. */
void DraftController::plan_zero(const double* tok, double plain, int n_rows) {
    ++cycles_;
    if (zero_held_ < INT32_MAX) ++zero_held_;
    /* tp8 MERGE (set_merged): the merged lane's width decides at once -- >= occ() rows run depth 0 this cycle, no run counted */
    merged_zero_ = merged_ && occ_n_ > 0 && !forced_ && n_rows >= occ_n_;
    if (merged_zero_) {
        probe_left_ = 0;
        if (!zero_) {
            RAD_DEBUG("draft window: head depth %d -> 0, %d decode rows in the merged lane (draft_occ %d, tp8 MERGE)",
                      step_w_ > 0 ? step_w_ : kMinDepth, n_rows, occ_n_);
            zero_ = true;
            zero_held_ = 0;
            since_probe_ = 0;
            ++n_zero_moves_;
            backoff_k_ = 0;
        }
        ++n_zero_;
        ++n_mzero_;
        return;
    }
    /* Lever Z0-O, depth 0 by sustained occupancy (occ()): it decides first, before a probe runs its cycles out. */
    if (occ_n_ > 0 && !forced_) {
        if (n_rows >= occ_n_) { occ_lo_ = 0; if (occ_hi_ < INT32_MAX) ++occ_hi_; }
        else                  { occ_hi_ = 0; if (occ_lo_ < INT32_MAX) ++occ_lo_; }
        if (!occ_on_ && occ_hi_ >= occ_k_)     { occ_on_ = true;  ++n_occ_moves_; }
        else if (occ_on_ && occ_lo_ >= occ_k_) { occ_on_ = false; ++n_occ_moves_; }
        if (occ_on_) {
            probe_left_ = 0;   /* a probe under way ends: no single-step probe decides here */
            if (!zero_) {
                RAD_DEBUG("draft window: head depth %d -> 0, %d decode rows for %d cycles (draft_occ %d)",
                          step_w_ > 0 ? step_w_ : kMinDepth, n_rows, occ_k_, occ_n_);
                zero_ = true;
                zero_held_ = 0;
                since_probe_ = 0;
                ++n_zero_moves_;
                backoff_k_ = 0;
            }
            ++n_zero_;
            ++n_occ_;
            return;
        }
    }
    if (occ_only_) {
        /* draft_depth0 3: the occupancy rule did not hold this cycle -- draft; nothing measured or weighed below it. */
        probe_left_ = 0;
        if (zero_) {
            RAD_DEBUG("draft window: head depth 0 -> %d over %d rows (draft_depth0 3: occupancy released)",
                      step_w_ > 0 ? step_w_ : kMinDepth, n_rows);
            zero_ = false;
            zero_held_ = 0;
            since_probe_ = 0;
            ++n_zero_moves_;
            backoff_k_ = 0;
        }
        return;
    }
    const int c  = cost_class(n_rows);
    const int x  = step_ctx_;   /* lever DDC: the plain step's key in the step's context bucket */
    const int dd = step_w_ > 0 ? step_w_ : kMinDepth;

    /* A probe runs its cycles out first, and the decision below reads what it measured. */
    bool probed = false;   /* a probe at the drafting depth ran out at this cycle */
    if (probe_left_ > 0) {
        if (--probe_left_ > 0) {
            if (probe_d_ > 0) probe_d_ = dd;
            ++n_probe_;
            return;
        }
        probed = probe_d_ > 0;
    }

    /* The hold counts every cycle, probes included, and starts spent: the first measured plain
     * step decides at once, as the first drafting step takes the best depth outright. Under the
     * lend the plain step is the lent one where measured (plain_ms). */
    const bool measured = cost_n_[0][c][x] > 0 || (lend_hold() > 0 && lent_n_[c] > 0);
    bool moved = false;
    if (forced_) {
        /* Depth 0 forced (draft_depth0 2): to 0 at once and held there; only the probes below draft. */
        if (!zero_) {
            zero_ = true;
            zero_held_ = 0;
            since_probe_ = 0;
            ++n_zero_moves_;
            backoff_k_ = 0;
            moved = true;
        }
    } else if (measured) {
        /* The drafting side is the lower of the model's yield at the drafting depth and the
         * yield drafting steps measured here: E(D) comes from estimates a new sequence starts
         * optimistic, and a plain step's yield is n_rows a step by construction. Erring toward 0
         * corrects itself, since at 0 every plain step is a sample and every probe a drafting
         * one; erring toward drafting does not, since while drafting only plain probes sample
         * the plain step. */
        double g_d = (tok[dd] + plain) / step_cost(dd, n_rows);
        if (dn_[c] >= kCostClipAfter && dms_[c] > 0.0) g_d = std::fmin(g_d, dtok_[c] / dms_[c]);
        bool borrowed = false;
        const double g_0 = (double)n_rows / plain_ms(n_rows, &borrowed);
        if (borrowed) ++n_borrow_;
        /* Lever Z0-H: leaving a lent 0 (or one the lend is about to take) needs draft_lend_hyst % more yield. */
        const bool lent_zero = zero_ && lend_hyst_ > 0 && lend_hold() > 0 && (lent_seen_ || lend_wanted());
        const double hyst = lent_zero ? std::fmax(kHyst, 0.01 * (double)lend_hyst_) : kHyst;
        const bool want = zero_ ? !(g_d > g_0 * (1.0 + hyst)) : g_0 > g_d * (1.0 + kHyst);
        if (lent_zero && want && g_d > g_0 * (1.0 + kHyst) && zero_held_ >= kHold) ++n_lend_hyst_;
        if (want != zero_ && zero_held_ >= kHold) {
            RAD_DEBUG("draft window: head depth %d -> %d over %d rows (%.3f -> %.3f tokens a ms)",
                      zero_ ? 0 : dd, want ? 0 : dd, n_rows, want ? g_d : g_0, want ? g_0 : g_d);
            zero_ = want;
            zero_held_ = 0;
            since_probe_ = 0;
            ++n_zero_moves_;
            backoff_k_ = 0;
            moved = true;
        }
    }
    /* Probe back-off: a probe that ran out with 0 still chosen doubles the interval to the next. */
    if (probed && !moved && zero_ && backoff_k_ < backoff_max_) ++backoff_k_;

    if (zero_) {
        /* At 0: every probe_interval() cycles (probe_every, or more under the back-off),
         * kProbeSteps at the drafting depth. */
        if (++since_probe_ >= probe_interval()) {
            since_probe_ = 0;
            probe_d_ = dd;
            probe_left_ = kProbeSteps;
            ++n_probe_;
            return;
        }
        ++n_zero_;
        return;
    }
    /* Drafting: a plain probe where this class has no plain step measured, or only an old one,
     * once the drafting depth itself is measured here (otherwise the comparison has nothing to
     * weigh it against). Its first kPlainWarm plain steps are no samples; it takes 3 the first
     * time in a class and 1 at a refresh. At most one every probe_every
     * cycles: a probe whose steps all carried a prefill chunk measured nothing, and must not be
     * followed by another at once. */
    const bool stale = !measured || cycles_ - plain_at_[c] > (int64_t)kPlainStale * probe_every_;
    if (stale && cost_n_[dd][c][x] >= kCostClipAfter && cycles_ - plain_probe_at_ >= probe_every_) {
        plain_probe_at_ = cycles_;
        probe_d_ = 0;
        probe_left_ = 1 + kPlainWarm + (measured ? 1 : 3);
        ++n_probe_;
    }
}

}  /* namespace rad */
