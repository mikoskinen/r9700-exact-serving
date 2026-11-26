/* ds41_pmm_plan.h -- the routed-MoE passes of a segmented step (step_bi under ds41_bi 5 / 6 / 7), pure host arithmetic (no
 * RadCtx, no model), so tests/ds41_pmm_test.cpp checks the plan without a card.
 *
 * step_bi issues a segmented step's MoE (router, routed experts, shared arm, gather) a pass a segment: a prefill segment as one
 * pass, a decode segment in pieces of `piece` rows (ds41_bi 2 / 4 / 6: the EXL3 decode band) or whole. Lever PMM (ds41_bi 7,
 * ds41-pf2 17.11.2026) joins a prefill segment of >= `pmm_min` rows that follows the previous pass's rows (also such a segment)
 * into that pass, so a host-resident expert the prompts both route crosses the link once a layer, not once a prompt.
 *
 * Each pass carries `pf`: > 0 = the pass is prompt rows that may take deepseek41's int8 twins (tp8 loop P30t: TwinScope(pf > 0,
 * pf), the twin taken when pf >= the twin row floor), 0 = none (decode rows, decode pieces). Before this file the PMM-joined pass
 * carried pf 0, and ds41_bi 7 kept the shared arm's twin class (kTwShx) off in EVERY pass, so a prompt row's shared-arm bytes did
 * not depend on whether it was joined: ds41_bi 7 moved every prompt row's shared arm to GGUF (its own reference, rule B).
 *
 * `keep_twin` (tp8 loop D149, lever PMT = ds41_bi 7 + 16): a joined pass keeps the twin. Exact (rule A against ds41_bi 6) because
 * every joined segment has >= pmm_min (128) rows, above the int8 twin GEMM's narrow band (kTwinNarrowM 64), so the segment alone
 * and the joined pass both run the tiled band, whose rows are their own (r4d_emu test_ds41tw: gemm_i8a8_tiled row-invariant over
 * any sub-range; quant_act_i8g per (row, 128 columns)); and a pass joins only segments whose twin decision (n >= twin_rows) is
 * the same, its pf the smallest joined n, so TwinScope takes the twin for the joined pass exactly when each segment alone would.
 * Without keep_twin the plan is the one step_bi issued before (pf 0 for a joined pass, every join as before). */
#ifndef RAD_ARCH_DS41_PMM_PLAN_H
#define RAD_ARCH_DS41_PMM_PLAN_H

#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>

namespace ds41pmm {

struct Seg {
    int64_t r0 = 0, n = 0;
    bool dec = false;
};
struct Pass {
    int64_t r0 = 0, n = 0;
    int64_t pf = 0;   /* > 0: prompt rows, TwinScope(true, pf); 0: no twin */
    int segs = 1;     /* segments joined into the pass (a decode piece: 1) */
};

/* The passes of `sg` in issue order; returns the joins made (segments that rode a previous pass). `piece` = the decode segment's
 * piece (1 << 40: whole); `pmm` = ds41_bi 7; `keep_twin` = lever PMT; `twin_rows` = the twin row floor (twin_rows_now()). */
inline int64_t plan(const std::vector<Seg>& sg, int64_t piece, bool pmm, bool keep_twin, int64_t pmm_min, int64_t twin_rows,
                    std::vector<Pass>& out) {
    out.clear();
    bool prev_pf = false;
    int64_t merged = 0;
    for (const Seg& s : sg) {
        const bool pf = !s.dec && s.n >= pmm_min;
        if (pmm && pf && prev_pf && !out.empty() && out.back().r0 + out.back().n == s.r0) {
            Pass& p = out.back();
            /* lever PMT: join only a segment whose twin decision is the joined pass's (its pf: the smallest joined n) */
            const bool same = !keep_twin || ((s.n >= twin_rows) == (p.pf >= twin_rows));
            if (same) {
                p.n += s.n;
                p.pf = keep_twin ? std::min(p.pf, s.n) : 0;
                ++p.segs;
                ++merged;
                continue;
            }
        }
        prev_pf = pf;
        if (!s.dec || s.n <= piece) {
            out.push_back(Pass{ s.r0, s.n, s.dec ? 0 : s.n, 1 });
            continue;
        }
        for (int64_t a = 0; a < s.n; a += piece) out.push_back(Pass{ s.r0 + a, std::min(piece, s.n - a), 0, 1 });
    }
    return merged;
}

/* lever SPM (tp8 loop D150, DECODE round 121; ds41_bi 7 + 16 + 32): may a step of several prompt segments plan its layers
 * sequence-parallel as a lone prompt's (deepseek41 sp_pass)? Two or more segments, none decode, each >= pmm_min rows, consecutive
 * from row 0 to T, one twin decision (every n >= twin_rows, or none) -- then the SP layer's ONE MoE pass over [0, T) is PMT's
 * joined pass and its TwinScope takes the smallest segment's rows (*min_n). A lone segment is the existing SP rule, not this one. */
inline bool spm_ok(const std::vector<Seg>& sg, int64_t T, int64_t pmm_min, int64_t twin_rows, int64_t* min_n) {
    if (sg.size() < 2) return false;
    int64_t at = 0, mn = INT64_MAX;
    const bool tw = sg.front().n >= twin_rows;
    for (const Seg& s : sg) {
        if (s.dec || s.n < pmm_min || s.r0 != at || (s.n >= twin_rows) != tw) return false;
        at += s.n;
        mn = std::min(mn, s.n);
    }
    if (at != T) return false;
    if (min_n) *min_n = mn;
    return true;
}

/* Lever MX1 IN PROCESS (tp8 loop D153, DECODE round 123): fn4 ds41_bi + 64 = DRAFTER lever MX1 (RADIANCE_DS41_MX1, 97ff0a86) on a
 * taken pieces value (low bits 2 / 4 / 6 / 7, with + 8 / 16 / 32 as they are taken alone): an MXFP4 a8 layer's decode segment runs
 * its MoE in pieces of up to the start's RADIANCE_DS41_MX1 rows, or kBiBand (48) when that is unset, instead of kBiMoe (16). The
 * values ds41_bi took before (0, 1 .. 7, 9 .. 15 with BIW, 23, 31 with BIW, 55, 63 with BIW) keep their rule. */
constexpr int kBiMx1 = 64;
inline bool bi_pieces_value(int v) { const int lo = v & 7; return lo == 2 || lo == 4 || lo == 6 || lo == 7; }
inline bool bi_value_ok(int v, bool bi_ok, bool biw_ok) {
    if (v >= 0 && (v & kBiMx1)) {
        const int b = v & ~kBiMx1;
        return b > 0 && bi_pieces_value(b) && bi_value_ok(b, bi_ok, biw_ok);
    }
    return v == 0 || (v >= 1 && v <= 7 && bi_ok) || (v >= 9 && v <= 15 && bi_ok && biw_ok) || (v == 7 + 16 && bi_ok) ||
           (v == 7 + 8 + 16 && bi_ok && biw_ok) || (v == 7 + 16 + 32 && bi_ok) || (v == 7 + 8 + 16 + 32 && bi_ok && biw_ok);
}
/* The decode piece rows step_bi uses at a layer: `piece0` (kBiMoe in a pieces mode, else whole); MX1 -- the start's rows
 * (`env_rows` > 0) or the switch bit (`sw` & kBiMx1: `band` rows) -- raises it at an MXFP4 a8 layer (`expert_mx`) that is not a
 * PSK-cut layer (`cut`), in a pieces mode only. */
inline int64_t mx1_piece(int64_t piece0, bool pieces_mode, int64_t env_rows, int sw, bool expert_mx, bool cut, int64_t band) {
    if (!pieces_mode || !expert_mx || cut) return piece0;
    const int64_t r = env_rows > 0 ? env_rows : (sw >= 0 && (sw & kBiMx1)) ? band : 0;
    return r > piece0 ? r : piece0;
}

}   // namespace ds41pmm

#endif
