/* draft_conf.h -- a chain block drafter's confidence plane and alternative branches, on the host
 * (ds41-acc: DeepSeek-V4.1's DSpark, levers C1 and T1; the engine's `dspark_conf` / `dspark_alt` switches,
 * core/runtime/fn4_switch.h).
 *
 * The confidence plane (rad_drafter_confidence) gives each proposal j of a drafting sequence a logit.
 * Policy: the sequence verifies the longest prefix whose sigmoid clears a threshold (exllamav3 1.6.5's
 * rule for DSpark; the release's inference/model.py computes the logit and applies nothing). That is a
 * row count, so the engine needs it before it builds the verify; it changes no proposal and no emitted
 * token, which follow core/sample/accept.h as ever.
 *
 * Tracker: what the plane and the branches would have bought, counted against what the target emitted.
 *   calibration  per draft position, the verified positions by the sigmoid's decile: reached, accepted.
 *   joint        (DRAFTER round 116, lever VLV's instrument) per draft position, by the CUMULATIVE confidence
 *                P_j = sigmoid(l_0) x .. x sigmoid(l_j) in twentieths: every verified position (also those after
 *                the first rejection) and whether the verify took it (j < accepted: the prefix event VLV ranks
 *                rows by), and every proposed position the verify did not carry (j >= drafted: the supply a
 *                fixed row budget could swap in). Counting only; no proposal, cut or token changes.
 *   shadow      the alternative branches (rad_drafter_alternatives) against a verify whose chain took no
 *                draft: when one branch's first token is the token the target emitted there, the branch is
 *                held to the next tokens the target emits until it disagrees or ends. A tree that verified
 *                the first `n` branches to depth L beside the chain would have emitted min(match, L) more
 *                tokens on that verify: greedy acceptance follows the path the target's own tokens take, so
 *                the count is exact for that verify (the steps after it would be cut differently).
 * The step thread feeds it; /stats reads it under the lock. */
#pragma once
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace rad {
namespace dconf {

/* A dspark_conf value read: 0 off, 1 gate, 2 observe, 3 budget (lever VLV form 2, values 300..399), 4 the cumulative cut (lever VF1,
 * values 401..499).
 * `replace`: the gate's prefix replaces the adaptive window's stop; else it is capped by it. `logit`:
 * the threshold as a logit. `budget10`: mode 3's verified drafts a drafting sequence, in tenths. */
struct Policy {
    int    mode = 0;
    bool   replace = true;
    double thr = 0.5;
    float  logit = 0.0f;
    int    budget10 = 0;
    /* whether the policy sets verify counts (and so waits for the plane before the next verify) */
    bool cuts() const { return mode == 1 || mode == 3 || mode == 4; }
};
Policy policy_of(int v);

/* Lever VLH (DRAFTER round 126): a dspark_conf value 1000 x N + V (N 2..64, V 300..399) is a LOAD-SPLIT policy -- at a
 * cycle whose step decoded at least N sequences the budget V (VLV form 2) acts and dspark_conf_rows is not consulted;
 * below N the reference gate (dspark_conf 1) acts under dspark_conf_rows as today. effective() returns the value the
 * cycle runs (V, 1 or `v` itself when it is not a split); `hi` says the budget side was taken.
 * Lever VLH2 (DRAFTER round 128): a TWO-TIER value 10^7 x N2 + 10^5 x (V2 - 300) + 1000 x N1 + V1 (2 <= N1 < N2 <= 64,
 * V1 / V2 300..399): the budget V2 from N2 decoded sequences, V1 from N1 to N2 - 1, the reference gate 1 below N1
 * (e.g. 122006330 = 2.0 drafts a sequence from 12 decoded sequences, 3.0 from 6 to 11, the gate below 6).
 * Lever VF1L (DRAFTER round 237; COORD-NOTE 07:54 26.11.: VF1 only where the budget tier does not act): `lo` is the value a
 * split's LOW side runs (below N / N1) -- 1 = the reference gate (today); rows_lo() of dspark_conf_rows gives 401..499 = VF1's
 * cumulative cut there. A value that is not a split ignores `lo`. */
bool split_ok(int v);
int effective(int v, int decoded, bool* hi, int lo = 1);

/* dspark_conf_rows = N + kRowsLo x T (lever VF1L): N 0..64 the gate's load bound as before (rows_cap), T 0 (today) or 1..99 =
 * below a split value's lower tier the cycle runs VF1's cumulative cut at T / 100 (dspark_conf 400 + T) in place of the
 * reference gate 1 (rows_lo; the load bound N still applies there). */
enum { kRowsLo = 1000 };
inline int rows_cap(int v) { return v > 0 ? v % kRowsLo : 0; }
inline int rows_lo(int v) { return v >= kRowsLo ? 400 + v / kRowsLo : 1; }
bool rows_ok(int v);

/* The longest prefix of `n` logits whose sigmoid is at least the policy's threshold. */
int prefix_len(const float* logits, int n, const Policy& p);

/* Lever VF1 (DRAFTER round 223; VLV form 1, flare-ultra report items 3 / 7, tp8 loop QUEUE DRF3): a dspark_conf value 401..499 (mode 4)
 * verifies the longest prefix whose CUMULATIVE confidence P_j = sigmoid(l_0) x .. x sigmoid(l_j) (budget_counts' key, in double) is
 * at least (v - 400) / 100 -- the priced cut: a draft is worth its verify row while its expected take P_j beats the row's price in
 * tokens (tokens a ms x ms a verify row; the pair's c1 ~0.15-0.19), in place of the gate's per-position sigmoid >= threshold. The
 * prefix replaces the window's stop as the gate's does; a NaN logit ends it. */
int cum_prefix_len(const float* logits, int n, const Policy& p);

/* Lever VLV form 2 (DRAFTER round 117): a fixed budget of verified drafts over one cycle's proposals.
 * Row i's logits are at logits + i * pitch, `steps` positions. Every (row, position) ranks by its
 * CUMULATIVE confidence P_j = sigmoid(l_0) x .. x sigmoid(l_j) (the tracker's joint key, in double);
 * the `budget` highest across the rows are verified, ties to the earlier position, then the earlier
 * row. P_j never rises along a row, so each row's share is a prefix; a NaN logit ends its row's
 * candidates. k[i] = row i's verify count; returns their sum (min(budget, the candidates)). `pn` is
 * scratch of `rows` doubles. Equal to sorting every candidate by (P desc, position, row) and taking
 * the first `budget` (a merge of the rows, no allocation).
 * Lever VLR (DRAFTER round 217): `scale` (may be null = today's order) multiplies every key of row i by scale[i] > 0 --
 * the row's keys keep their order along the row (each share still a prefix), only the order ACROSS rows moves. */
int budget_counts(const float* logits, int rows, int64_t pitch, int steps, int budget, int* k, double* pn,
                  const double* scale = nullptr);

/* Lever VLR (DRAFTER round 217; outside-1125-flare idea 5b: per-request recalibration of the cumulative confidence):
 * a BUDGET value (VLV form 2 300..399, VLH 1000 x N + V, VLH2 10^7 x N2 + ...) + kReq (2 x 10^9) ranks the budget's
 * candidates by rho_s x P_j in place of P_j, where rho_s is the sequence's own running calibration ratio
 * (Tracker::req_ratios: its decayed taken drafts + kReqPrior over its decayed sum of P_j on verified positions +
 * kReqPrior, clamped to [kReqLo, kReqHi]; 1 for a sequence with no verify yet). A sequence whose drafts the head has
 * under-promised gets more of the budget, one it over-promised less. Exclusive with FAC (+ 10^9: the sum does not fit).
 * Exact, rule A: it moves only how many drafts a verify carries. */
enum { kReq = 2000000000 };
/* `v` without the VLR flag; `req` (may be null) says whether it was set. */
int req_strip(int v, bool* req);
constexpr double kReqDecay = 0.95, kReqPrior = 2.0, kReqLo = 0.6, kReqHi = 1.4;
/* the instrument's ratio classes: kReqEdges[i] is the lower edge of class i + 1 (class 0 below the first) */
enum { kReqBins = 11 };
extern const double kReqEdges[kReqBins - 1];
int req_bin(double rho);

/* Levers VLP / VLX (DRAFTER round 218; outside-1125-flare idea 5b per POSITION, 5c ACROSS LANES): fn4 dspark_vl = M + 100 x R
 * (core/runtime/fn4_switch.h). On a budget cycle:
 *   VLP (M & 1)  each candidate's key is c_j(P_j), its position's CALIBRATED prefix acceptance at its cumulative confidence --
 *                Tracker::vlp_table: the running taken / verified counts by position x twentieth of P_j (every verified
 *                position, as the joint plane counts them), kVlpPrior pseudo-counts at the bin's midpoint, isotonic (pool
 *                adjacent violators) in P_j, halved every kVlpHalf added positions -- interpolated between the midpoints
 *                (cal_key); x the VLR scale where VLR is on; held non-increasing along the row (min with the previous key), so
 *                each row's share stays a prefix. With no counts the table is the midpoints and c_j(P) = P (+ the tie term).
 *   VLX (M & 2)  the cycle's budget is the number of its candidates whose key clears ONE threshold T pooled over every lane's
 *                recent budget cycles (Tracker::vlx_budget: a histogram of kVlxBins over [0, kVlxKeyMax) of the cycles' keys and
 *                their rows, both decayed kVlxDecay a cycle; T = where the pooled candidates above it are Bt drafts a row,
 *                Bt = V + I clamped to [0, steps], I += kVlxGain x (V - the cycle's drafts a row) after each pooled cycle, so the
 *                realised mean is V also where the cap binds), capped at R - rows when R > 0;
 *                until kVlxWarm rows are pooled the cycle runs floor(rows x V) (capped the same way).
 * keys[] = rows x steps, non-increasing along each row, -1 = no candidate from there on.
 * Lever MXD (DRAFTER round 225; flare-ultra 'c32 one-node dilution'): dspark_vl + 10^6 x T (T 1..99) -- on a budget cycle
 * whose NEXT plan carries a prefill (Scheduler::mixed_next: a running prompt has rows left, or a waiting request will be
 * admitted), every row verifies its longest prefix with cumulative P_j >= T / 100 (cum_prefix_len, up to the whole block)
 * in place of the budget, and the query pass before it runs the drafter's whole block (no short block). In a MIXED step a
 * verify row costs ~0.2 ms (lq339: 310-370 ms + 0.17-0.24 ms a row over ~1,100-row steps) against ~1 ms a row in a
 * 32 -> 48-row decode step, so the budget's price is wrong there. Exact, rule A: verify counts + the query pass's block
 * only. Without + 10^6 x T the path is today's, byte for byte. */
struct VlMode {
    bool vlp = false, vlx = false;
    int  rows_cap = 0;   /* VLX's R: drafting rows + drafts a lane step may reach, 0 = the block's own bound */
    int  mxd = 0;        /* lever MXD's T (hundredths of the cumulative threshold), 0 = off */
};
enum { kMxdUnit = 1000000 };
VlMode vl_mode(int v);
enum { kVlpPrior = 32, kVlxBins = 1024 };
constexpr double kVlpHalf = 65536.0, kVlxDecay = 0.99, kVlxKeyMax = 2.0, kVlxWarm = 256.0, kVlTie = 1e-9, kVlxGain = 0.02;
/* c_j at cumulative confidence p from position j's 20-point table (non-decreasing): linear between the twentieths' midpoints,
 * from (0, 0) to the first, flat past the last; + kVlTie x p so a flat stretch keeps the plain order. */
double cal_key(const double* tab20, double p);
/* the keys of a cycle's candidates: P_j (x scale[i]) as budget_counts multiplies them, or with `cal` (steps x 20, may be null)
 * scale[i] x cal_key(cal + 20 j, P_j) held non-increasing along the row. A NaN logit ends its row's candidates. */
void budget_keys(const float* logits, int rows, int64_t pitch, int steps, const double* scale, const double* cal,
                 double* keys);
/* budget_counts over a key plane (the same merge: the `budget` highest keys, ties to the earlier position, then the earlier
 * row); budget_counts(logits, ..., scale) == budget_keys(logits, ..., scale, null) + this, count for count. */
int budget_counts_keys(const double* keys, int rows, int steps, int budget, int* k, double* pn);

/* Lever FAC (DRAFTER round 189): a dspark_conf value + kFac (10^9) is the same policy reading, under
 * RADIANCE_DRAFT_FORCE_AL (sched/force_al.h, the AgentX measurement form), the FORCED TABLE's own confidences in place
 * of the drafter's. A forced verify of d drafts accepts m_d = AL(d) - 1 on average whatever the confidences say, so a
 * sequence's (j + 1)-th verified draft gains g_{j+1} = m_{j+1} - m_j tokens, the same on every row; ranked by the
 * drafter's confidences, VLV's budget spreads the drafts unevenly (some rows 5, some 1), which under a concave table
 * yields fewer tokens than the same drafts spread evenly (lq314's AgentX h1: +2.9 % tokens at the same rows, +4.5 % on
 * lanes of 12+ sequences). fac_logits gives position j the logit whose sigmoids' product along the row is g_{j+1}
 * (sigmoid(l_0) = g_1, sigmoid(l_j) = g_{j+1} / g_j, kept inside (0, 1)): every row then holds the same cumulative key,
 * so budget_counts takes whole positions in turn (ties: the earlier position, then the earlier row) = the even spread,
 * and the gate keeps a position whose conditional g_{j+1} / g_j clears its threshold (all of the DS golden table's at
 * 0.5). The verify count only: measurement form, never a served one (FORCE_AL's answers are not the model's). */
enum { kFac = 1000000000 };
/* `v` without the FAC flag; `fac` (may be null) says whether it was set. */
int fac_strip(int v, bool* fac);
/* m[d] = AL(d) - 1 for d = 1 .. steps (m[0] unused); out[j] = position j's logit, j = 0 .. steps - 1. */
void fac_logits(const double* m, int steps, float* out);
/* Rows' verify counts k[0 .. rows - 1]: whether they differ by at most one (the FAC spread, its self-check). */
bool fac_even(const int* k, int rows);
/* FAC where no plane is read (dspark_conf_rows above its bound): the rows' adaptive windows w[] (-1 = a row the
 * scheduler does not hold, left alone) re-spread evenly with the same sum -- k[i] = floor(W / n) + (one more for the
 * first W mod n held rows); returns how many held rows' counts differ from their window. Same rows a step. */
int fac_spread(const int* w, int rows, int* k);

class Tracker {
public:
    enum { kMaxLen = 16, kMaxAlt = 8, kDeciles = 10, kJointBins = 20 };

    /* A proposal published for `seq`'s next verify (step `step`): its logits (null: none) and branches
     * (null: none), `n_alt` of `len` tokens, -1 where there is none. `cut` is the verify count the gate
     * set, -1 when it set none. */
    void proposed(uint64_t seq, int step, const float* logits, int n_logits, const int32_t* alt, int n_alt,
                  int len, int cut);
    /* `seq`'s verify: `drafted` drafts carried, `accepted` taken, `emitted` the tokens it emitted in
     * order (the accepted drafts, then the target's own). */
    void verified(uint64_t seq, int step, int drafted, int accepted, const int32_t* emitted, int n_emitted);
    /* Records idle for `age` steps are closed (a finished request): its open branches end where they are. */
    void purge(int step, int age = 64);
    /* dspark_conf_rows: a cycle under a load bound (`bounded`), and whether its load was above it (`gated`). */
    void load_gate(bool bounded, bool gated);
    /* lever VLH: a cycle under a load-split value (`split`), and whether it ran the budget side (`hi`); lever VF1L: a low-side
     * cycle that ran VF1's cumulative cut (`lo_vf1`, dspark_conf_rows' T) */
    void load_split(bool split, bool hi, bool lo_vf1 = false);
    /* lever VLR: rho of `n` sequences into out[] (clamped; 1 for a sequence with no record), and a budget cycle that
     * ranked by it: `moved` drafts sit on other rows than the plain P_j order would have put them (counted only) */
    void req_ratios(const uint64_t* seqs, int n, double* out) const;
    void req_cycle(int64_t moved);
    /* lever VLP: position j's 20-point calibrated table for j < steps into out[20 j ..] */
    void vlp_table(int steps, double* out) const;
    /* lever VLX: this cycle's budget (drafts) from its keys (rows x steps), V drafts a row, the cap in drafts and the plain
     * budget floor(rows x V); pools the cycle's keys and rows afterwards. */
    int vlx_budget(const double* keys, int rows, int steps, double v, int cap, int plain);
    /* levers VLP / VLX: a budget cycle that ran them -- drafts on other rows than the plain order, its drafts and the plain's */
    void vl_cycle(bool vlp, bool vlx, int64_t moved, int64_t drafts, int64_t plain);
    /* lever MXD (DRAFTER round 225): count k += v -- kMxdCycles .. kMxdCapKept (/stats draft_conf.conf.vl.mxd) */
    enum { kMxdCycles, kMxdRows, kMxdDrafts, kMxdBudget, kMxdFull, kMxdMiss, kMxdCapKept, kMxdN };
    void mxd_add(int k, int64_t v);
    std::string json() const;

private:
    struct Open { int a = 0, matched = 0, len = 0; int32_t want[kMaxLen] = {}; };
    struct Rec {
        int step = 0;
        bool pending = false;
        int n_logits = 0, n_alt = 0, len = 0, cut = -1;
        float logits[kMaxLen] = {};
        bool has_logits = false;
        int32_t alt[kMaxAlt * kMaxLen] = {};
        std::vector<Open> open;
        double rq_t = 0.0, rq_p = 0.0;   /* lever VLR: decayed taken drafts and sum of P_j over its verified positions */
    };
    void close(const Open& o);

    mutable std::mutex mu_;
    std::map<uint64_t, Rec> recs_;
    /* calibration: [position][decile] */
    int64_t reached_[kMaxLen][kDeciles] = {}, hit_[kMaxLen][kDeciles] = {};
    /* joint: [position][twentieth of P_j] -- verified (taken or not), taken, proposed but not verified */
    int64_t jver_[kMaxLen][kJointBins] = {}, jhit_[kMaxLen][kJointBins] = {}, jsup_[kMaxLen][kJointBins] = {};
    int64_t cuts_ = 0, cut_hist_[kMaxLen + 1] = {}, cut_drafts_ = 0, cut_full_ = 0;
    int64_t lg_bounded_ = 0, lg_gated_ = 0;     /* dspark_conf_rows: cycles under a bound, cycles above it */
    int64_t ls_split_ = 0, ls_hi_ = 0;          /* lever VLH: cycles under a load-split value, cycles on its budget side */
    int64_t ls_vf1_ = 0;                        /* lever VF1L: low-side cycles that ran VF1's cut */
    /* lever VLR's instrument (always counted, as joint): [the sequence's ratio class at the verify][twentieth of P_j] --
     * verified, taken, proposed not verified (positions pooled); and the cycles ranked by rho, drafts moved */
    int64_t rver_[kReqBins][kJointBins] = {}, rhit_[kReqBins][kJointBins] = {}, rsup_[kReqBins][kJointBins] = {};
    int64_t req_cycles_ = 0, req_moved_ = 0;
    /* levers VLP / VLX (round 218): VLP's running counts [position][twentieth] (verified, taken; halved every kVlpHalf added),
     * VLX's pooled key histogram + rows + realised drafts (decayed a cycle), and the cycles' counts */
    double vp_ver_[kMaxLen][kJointBins] = {}, vp_hit_[kMaxLen][kJointBins] = {}, vp_add_ = 0.0;
    int64_t vp_halvings_ = 0;
    double vx_h_[kVlxBins] = {}, vx_rows_ = 0.0, vx_i_ = 0.0, vx_t_ = -1.0;
    int64_t vl_cycles_[2] = {}, vl_moved_ = 0, vl_drafts_ = 0, vl_plain_ = 0;
    int64_t vx_cycles_ = 0, vx_warm_ = 0, vx_capped_ = 0, vx_rows_sum_ = 0, vx_drafts_sum_ = 0, vx_plain_sum_ = 0;
    int64_t vx_dhist_[17] = {};   /* this cycle's drafts - plain, clipped to [-8, 8] */
    int64_t mx_[kMxdN] = {};      /* lever MXD's counts (mxd_add) */
    /* shadow */
    int64_t sh_verifies_ = 0, sh_chain_acc_ = 0, sh_p1_miss_ = 0, sh_zero_ = 0;
    int64_t sh_hit_[kMaxAlt] = {};
    int64_t sh_gain_[kMaxAlt][kMaxLen] = {};   /* [branches used - 1][depth - 1] */
    int     sh_n_alt_ = 0, sh_len_ = 0;
};

Tracker& tracker();

}  // namespace dconf
}  // namespace rad
