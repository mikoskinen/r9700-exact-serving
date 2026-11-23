/* ds41_index_split.h -- how deepseek41 scores a step's indexer rows in runs (index_runs() in
 * deepseek41.cpp) and, under tensor parallelism, deals those runs over the attention ranks (the
 * indexer's row split). Header-only so tests/r4d_emu/test_ds41idx.cpp checks the same arithmetic
 * the plugin issues by.
 *
 * A step of T rows is n = ceil(T / irows) runs of R = ceil(T / n) rows (the last may be shorter),
 * run p scoring step rows [p R, p R + R) into one R-row plane: exactly the unsplit op's rows, so
 * every run is the op the unsplit step issues (same parameters, same pass height, same kernel
 * form). The split hands rank r the runs [p0, p1) = [r q, min(n, r q + q)), q = ceil(n / world):
 * the rank scores, selects and writes their rows into a q R-row part, and an all_gather (plain
 * concatenation, rank r's part at r q R rows) lays every rank's part where the unsplit selection
 * puts it -- row p R + i of run p lands at row r q R + (p - p0) R + i = p R + i. A rank with no
 * run, or a short last run, contributes rows that land at or past T, which nothing reads.
 *
 * The balanced deal (`balance`, deepseek41's idx_split switch at 1). Where world does not divide n,
 * the deal above leaves ranks short: a mixed step of 2048 prefill rows beside decode rows is 9 runs,
 * dealt 3 / 3 / 3 / 0 at four ranks, so every rank waits at the gather for 3 R = 3/4 of the step's
 * rows on three of them (the max rank 33 % over the mean). Balanced, every rank takes an equal block
 * of the step's rows: B = ceil(T / world) rows a rank in q = ceil(B / irows) runs of R = ceil(B / q),
 * n = ceil(T / R) runs in all (world q but for a last rank the step ends inside), and the same
 * [p0, p1) = [r q, min(n, r q + q)) and the same gather (rank r's q R rows at r q R). Only the run
 * height and the rank that scores a row change; a row's arithmetic does not:
 *   - index_score computes each row alone (libr4d's WMMA form: a wave a row, the dot over its own q
 *     and the keys, the same instructions at any pass height; libref / libavx: a loop a row), so a
 *     row's bits depend on the kernel form only, which the kernels pick by the pass height: the
 *     balanced R is kept on the same side of kDs41IdxFormRows as the unbalanced one (else the step
 *     takes the unbalanced deal), and at deepseek41's irows >= 256 both are over 64 rows anyway;
 *   - index_candidates and index_topk are exact selections a row (ties to the lower block / position,
 *     the -1 fill), the same set whatever rows share a launch;
 *   - the gather lays rank r's part at r q R and rank r scored rows [r q R, r q R + q R): row t of the
 *     step lands at row t of sel, as before; rows past T are written by nothing that is read.
 * Where world divides n the balanced deal is the deal above exactly (q = n / world, R = ceil(T / n)),
 * so it is taken only where it differs. It needs n <= max_runs, the run ops declared (row_part 0 ..
 * max_runs - 1; 0 = no limit): a step past it (17 runs at 4160 rows, balanced 20) takes the deal
 * above. q <= ceil(max_tok / (world irows)) = qmax and R <= irows, so the part, sel and the score
 * plane hold it as declared.
 *
 * Every rank computes the same deal from the same T, so they issue the same collective. The
 * candidate layer and every layer that reads its blocks share a ratio (deepseek41 refuses
 * otherwise), so they share `live` and make the same split decision: a rank's keep rows are
 * always the ones it computed (`balance` is one value for a whole step: the switch moves only
 * between steps). */
#ifndef DS41_INDEX_SPLIT_H
#define DS41_INDEX_SPLIT_H

#include <cstdint>

struct Ds41IdxRuns {
    int64_t n = 0, R = 0;            /* n runs of R rows */
    bool    split = false;           /* dealt over the ranks */
    int64_t q = 0, p0 = 0, p1 = 0;   /* runs a rank (the gather's q R rows), this rank's [p0, p1) */
    bool    balanced = false;        /* the balanced deal, where it differs from the plain one */
};

/* The fewest positions a row may pass at a layer for the split to pay for its gather: below it a
 * layer's whole indexer is a few microseconds a run and the collective's latency (tens of
 * microseconds) would cost more than the three quarters it saves. */
static constexpr int64_t kDs41SplitMinLive = 4096;

/* The tallest pass an index_score kernel runs in its decode form (libr4d's scalar kernel, libref's
 * bits; taller passes take the WMMA form, another dot order: libr4d kWmRows). The balanced deal
 * never moves a run's height across it. */
static constexpr int64_t kDs41IdxFormRows = 48;

/* T rows, planes of irows rows, `live` positions at this layer, the attention world and this
 * rank's index in it; world 1 (or a split not asked for) is the unsplit deal. min_live: the split's
 * threshold (deepseek41 passes RADIANCE_DS41_SPLIT_MIN_LIVE when set). balance: the balanced deal
 * (above) within max_runs runs (0: no limit). Every rank reads the same values, so every rank makes
 * the same decision. */
inline Ds41IdxRuns ds41_idx_runs(int64_t T, int64_t irows, int64_t live, int world, int rank,
                                 bool want_split, int64_t min_live = kDs41SplitMinLive,
                                 bool balance = false, int64_t max_runs = 0) {
    Ds41IdxRuns r;
    if (T < 1 || irows < 1) return r;
    r.n = (T + irows - 1) / irows;
    r.R = (T + r.n - 1) / r.n;
    r.split = want_split && world > 1 && r.n >= 2 && live >= min_live;
    if (r.split) {
        r.q = (r.n + world - 1) / world;
        if (balance && r.n % world != 0) {
            const int64_t B = (T + world - 1) / world;
            const int64_t q = (B + irows - 1) / irows;
            const int64_t R = (B + q - 1) / q;
            const int64_t n = (T + R - 1) / R;
            if ((max_runs < 1 || n <= max_runs) && (R > kDs41IdxFormRows) == (r.R > kDs41IdxFormRows)) {
                r.n = n;
                r.R = R;
                r.q = q;
                r.balanced = true;
            }
        }
        r.p0 = (int64_t)rank * r.q < r.n ? (int64_t)rank * r.q : r.n;
        r.p1 = r.p0 + r.q < r.n ? r.p0 + r.q : r.n;
    } else {
        r.q = r.n;
        r.p0 = 0;
        r.p1 = r.n;
    }
    return r;
}

/* tp8 loop D87 (deepseek41's idx_split switch at v >= 2: the short-step split). A step (or lever BI's decode segment) that
 * the deal above leaves unsplit -- one run of its T rows (T <= irows), a decode segment's band runs, or a step below
 * split_min_live -- scores every row on EVERY rank: at a long context that is each rank's whole indexer for rows three of
 * four ranks could leave to the others. Here it is dealt over the ranks instead: n = ceil(T / R) runs of R = ceil(T /
 * world) rows (n <= world), rank r the run r (q = 1), the same all_gather joining the parts (rank r's R rows at r R, so
 * row p R + i lands at p R + i, as the header's split). Exact for the header's reasons: a row's score is its own at the
 * kernel form its run's height picks, and R stays on the side of kDs41IdxFormRows the unsplit runs' height u.R is on
 * (else the unsplit deal is kept); index_candidates / index_topk select a row alone. Taken only where `u` is unsplit in
 * fewer runs than the world (so R = ceil(T / world) <= u.R: the plane, the parts and the run ops hold it as declared),
 * the world is > 1, n >= 2, T >= min_rows, live >= min_live (> 0) and n <= max_runs (0: no limit). Every rank computes
 * the same deal from the same T and live, so every rank issues the same collective; the candidate layer and the layers
 * reading its blocks share a ratio, so they share live and the decision. */
inline Ds41IdxRuns ds41_idx_short_split(const Ds41IdxRuns& u, int64_t T, int64_t live, int world, int rank,
                                        int64_t min_live, int64_t min_rows, int64_t max_runs = 0) {
    if (u.split || u.n < 1 || u.n >= world || world < 2 || min_live < 1 || T < 2 || T < min_rows || live < min_live)
        return u;
    const int64_t R = (T + world - 1) / world;
    const int64_t n = (T + R - 1) / R;
    if (n < 2 || (max_runs > 0 && n > max_runs) || (R > kDs41IdxFormRows) != (u.R > kDs41IdxFormRows)) return u;
    Ds41IdxRuns r;
    r.n = n;
    r.R = R;
    r.split = true;
    r.q = 1;
    r.p0 = (int64_t)rank < n ? (int64_t)rank : n;
    r.p1 = r.p0 + 1 < n ? r.p0 + 1 : n;
    return r;
}

/* The idx_split switch's value (deepseek41 rad_fn4_*): bit 0 = the balanced deal (lever I1, as 0 / 1 always meant); from
 * bit 1, D87's short-step split: K = (v >> 1) & 1023 (live >= K x 1024 positions; 0 = off) and M = v >> 11 (at least M
 * rows; 0 = 2). v 0 / 1 = the switch before D87. */
struct Ds41IdxSwitch {
    bool    balance = false;
    int64_t min_live = 0;   /* 0: D87 off */
    int64_t min_rows = 2;
};
inline Ds41IdxSwitch ds41_idx_switch(int v) {
    Ds41IdxSwitch s;
    if (v < 0) return s;
    s.balance = (v & 1) != 0;
    s.min_live = (int64_t)((v >> 1) & 1023) * 1024;
    const int64_t m = (int64_t)(v >> 11);
    s.min_rows = m > 2 ? m : 2;
    return s;
}
/* The values the switch takes: 0 / 1, and with D87 K in 1 .. 1023 and M in 0 .. 48 (a decode segment's band). */
inline bool ds41_idx_switch_known(int v) {
    if (v == 0 || v == 1) return true;
    if (v < 0 || ((v >> 1) & 1023) == 0) return false;
    return (v >> 11) <= kDs41IdxFormRows;
}

/* Lever PSK's skip (deepseek41 step_bi): a run of a cut prefill segment whose rows [seg_r0 + q0, seg_r0 + q0 + qn) all lie
 * before the layer's cut row cut0 is not issued; a run reaching cut0 runs whole. One function, so the issue and the tests
 * (ds41_sp_test, tp8 loop P47) read the same rule. */
inline bool ds41_idx_run_skipped(int64_t seg_r0, int64_t q0, int64_t qn, int64_t cut0) { return seg_r0 + q0 + qn <= cut0; }

/* tp8 loop P47 (RADIANCE_DS41_CAND_SPLIT=1, both nodes): the candidate layer's keep words a row, padded to whole 16-byte
 * words so a rank's rows can ride an all_gather (r4d_ar_gather_admit: the message and both ends in 16-byte words). The
 * padding words are never written by index_candidates (it writes keep_words(live, block) <= the unpadded count) and never
 * read (every reader takes the same live count's columns); X2's keep part grows by them on both nodes alike. */
inline int64_t ds41_keep_pitch(int64_t kwords, bool pad) { return pad && kwords > 0 ? (kwords + 3) / 4 * 4 : kwords; }

#endif
