/* r4d_ar_dg.h -- tp8 loop D86 (DECODE round 81): THE DECODE ALL-REDUCE'S FORM IN PROCESS, read from libr4d's fn4 switch
 * "ar_xpush" (r4d_ds41_ggml.hip rad_fn4_*; core switch 63, a plugin switch: no core change). Its value is now
 *
 *     v = X + 10 x A + 1000 x G + 100000 x N + 1000000 x T
 *
 *   X  0 / 1   XPUSH as before (ds41-int13: the four-rank exact two-shot's first hop interleaved from 1,048,576 elements);
 *              v 0 and v 1 are exactly the switch's old values and meanings.
 *   A  0..24   blocks of the four-rank exact two-shot of the plain all-reduce (all_reduce's one-shot entry from ts_min on,
 *              the explicit two-shot row) and of lever ARPN's fused op (ar_mhc_post_collapse_rmsnorm / _w1k); 0 = the rule
 *              (nb_for_shard: one block a 2,688 words of a shard, floor 2, ceiling 8 -> 2 blocks from 7 to ~50 rows of 5120).
 *   G  0..24   blocks of the MoE gather's two-shot (moe_gather_all_reduce from ts_min on); 0 = its rule (nb_for_shard, at
 *              least one a 8,192 words of the message: 2 / 3 / 4 blocks at 8..48 rows).
 *   N  0..3    threads of those two-shots: 0 = the tuned point (1024), 1 / 2 / 3 = 256 / 512 / 1024.
 *   T  0..64   the plain all-reduce and ARPN's op keep a message of <= T rows of 5120 on the ONE-SHOT (one handshake, 3x the
 *              message out a rank) instead of handing it to the two-shot at ts_min (32,768 elements = 6.4 rows); 0 = the
 *              tuned ts_min. The MoE gather keeps its tuned band (its one-shot is another kernel family).
 *
 * Every field acts only on a DECODE-HEIGHT message (<= 64 rows of 5120 = 327,680 elements: lever BI's segments, the drafter's
 * and verify heights); a newcomer's or a cold prompt's all-reduce keeps today's grid and form. A RADIANCE_TUNE nblocks pin keeps
 * precedence over A / G. The SAME BYTES by construction: both forms and every grid fold each word in one thread, fp32 in
 * ascending rank order, rounded once (r4d_ar_twoshot_Nrank_exact.hip, r4d_ar_oneshot_Nrank_exact.hip; tests/r4d_emu ds41ar2s
 * runs the kernels at these grids and forms interleaved on one instance). A change applies at a step release with every rank
 * thread parked and re-records every pass (fn4's epoch), so the four ranks of a node always launch the same grid.
 * Why (QUEUE D86): the decode all-reduce is the one op class the stamps read fully exposed -- lq285 m0 card 0: leader c8
 * 1,642 us a lane step (gather two-shot 17.4 x 44.4 + plain 18.4 x 37.6), follower c32 2,550 us (17.2 x 86.1 + 17.2 x 61.6) --
 * and its form choices were tuned on the 31B's 5376-wide verify, never A/B'd for DeepSeek in process.
 * Pure functions here (tests/r4d_emu ds41ar2s checks them); the applied value lives in r4d_ar_entry.hip. */
#pragma once

enum { R4D_AR_DG_ROW = 5120, R4D_AR_DG_MAX_ROWS = 64, R4D_AR_DG_MAX_BLOCKS = 24, R4D_AR_DG_MAX_T = 64 };

inline int r4d_ar_dg_x(int v) { return v % 10; }
inline int r4d_ar_dg_a(int v) { return (v / 10) % 100; }
inline int r4d_ar_dg_g(int v) { return (v / 1000) % 100; }
inline int r4d_ar_dg_n(int v) { return (v / 100000) % 10; }
inline int r4d_ar_dg_t(int v) { return v / 1000000; }

/* a value the switch knows */
inline bool r4d_ar_dg_known(int v) {
    return v >= 0 && r4d_ar_dg_x(v) <= 1 && r4d_ar_dg_a(v) <= R4D_AR_DG_MAX_BLOCKS && r4d_ar_dg_g(v) <= R4D_AR_DG_MAX_BLOCKS &&
           r4d_ar_dg_n(v) <= 3 && r4d_ar_dg_t(v) <= R4D_AR_DG_MAX_T;
}
/* a decode-height message: the only ones the grid / form fields touch */
inline bool r4d_ar_dg_dec(long numel) { return numel > 0 && numel <= (long)R4D_AR_DG_MAX_ROWS * R4D_AR_DG_ROW; }

/* a two-shot's blocks: the pin if RADIANCE_TUNE set one, else field A (plain / ARPN) or G (the gather) at a decode height,
 * else the rule's count */
inline int r4d_ar_dg_blocks(int v, long numel, int pinned, int rule, bool gather) {
    if (pinned > 0) return pinned;
    const int f = gather ? r4d_ar_dg_g(v) : r4d_ar_dg_a(v);
    return f > 0 && r4d_ar_dg_dec(numel) ? f : rule;
}
/* a two-shot's threads: field N at a decode height, else the tuned point */
inline int r4d_ar_dg_threads(int v, long numel, int tuned) {
    const int n = r4d_ar_dg_n(v);
    return n > 0 && r4d_ar_dg_dec(numel) ? (n == 1 ? 256 : n == 2 ? 512 : 1024) : tuned;
}
/* the plain all-reduce's / ARPN's ts_min for this message: 0 (= the one-shot) for a decode-height message of <= T rows of 5120
 * when T is set and the tuned band has a two-shot at all, else the tuned value */
inline long r4d_ar_dg_ts_min(int v, long numel, long tuned) {
    const int t = r4d_ar_dg_t(v);
    return t > 0 && tuned > 0 && r4d_ar_dg_dec(numel) && numel <= (long)t * R4D_AR_DG_ROW ? 0L : tuned;
}
