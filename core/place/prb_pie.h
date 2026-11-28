/* Lever PIE (tp8 loop P132, PREFILL round 111): lever PRB's body entered while the leader's pipeline is idle.
 *
 * Measured premise (STARTs 41 / 44, PRB at cut 12,32): the first head of every cold prompt (chunk 0, 2,048 rows) takes
 * 369-461 ms against 148-154 ms for every later 2,048-row head and 127-130 ms for chunk 0 under lever BLP (START 40, the
 * body pinned, no swap): PRB's ENTER copies 23-26 GiB over the leader's 4 ranks at chunk 0's head release and head 0's
 * layers wait for them. PIE makes the same swap ahead of time, once the pipeline has had nothing in flight for N ms
 * (RADIANCE_PP_PRB_IDLE_MS=N on the leader, with RADIANCE_PP_PRB=1). The next head release then ADOPTS the body when its
 * step is a lone long prompt's body pass (PRB's own enter rule, below) and otherwise LEAVES first (the victims restored as
 * PRB's leave restores them). Placement only: a GEMM reads the release's bytes at another address.
 *
 * The decisions are pure functions here so the host tests can drive them; Engine::prb_idle_tick / prb_release act on them. */
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <vector>

namespace rad {

/* Lever PRB's enter rule at a head release (engine.cpp prb_release): a body pass of a prompt-only step of >= min_tok rows
 * with >= rows still to come to the next PSK target. */
inline bool prb_enter_rule(bool body, int64_t n_tok_decode, int64_t n_tok, int64_t min_tok, int64_t ahead, int64_t rows) {
    return body && n_tok_decode == 0 && n_tok >= min_tok && ahead >= rows;
}

enum class PieAct { kNone, kAdopt, kLeave };

/* A head release with the body in from an idle entry: adopt it for the prompt PRB would have entered for, leave otherwise. */
inline PieAct pie_on_head_release(bool idle_on, bool body, int64_t n_tok_decode, int64_t n_tok, int64_t min_tok,
                                  int64_t ahead, int64_t rows) {
    if (!idle_on) return PieAct::kNone;
    return prb_enter_rule(body, n_tok_decode, n_tok, min_tok, ahead, rows) ? PieAct::kAdopt : PieAct::kLeave;
}

/* The idle tick (step_loop_lanes' empty-fifo branch): enter once the pipeline has been idle idle_ns since `since` (0 = the
 * stretch has not started) with the body out. */
inline bool pie_idle_enters(uint64_t idle_ns, uint64_t since, uint64_t now, bool prb_on) {
    return idle_ns > 0 && since > 0 && !prb_on && now >= since && now - since >= idle_ns;
}

/* Lever PEL (tp8 loop P133, RADIANCE_PP_PRB_EARLY_LEAVE=1): the leader leaves behind the head of the step whose tail release
 * would leave (prb_exit_step_, the prompt's last chunk; -1 = none), not at that tail release. Draft passes never decide. */
inline bool pel_leaves_at_head(bool pel_on, bool prb_on, int draft_pass, int exit_step, int step) {
    return pel_on && prb_on && draft_pass == 0 && exit_step >= 0 && step == exit_step;
}

/* Lever RGH (tp8 loop P152, fn4 pp_prb_x + 131072 on the leader): Engine::arena_tick holds the arena loan's regrow while lever PRB
 * holds the body for a cold prompt (prb_mode, prb_on); a follower (its own IFL sets its loan at FPIE's idle entry) never does. */
inline bool rgh_holds(bool leader, bool on, bool prb_mode, bool prb_on) { return leader && on && prb_mode && prb_on; }
/* Lever VHI (tp8 loop P161, PREFILL round 122; fn4 pp_prb_x + 524288, the FOLLOWER's): lever PRB's entry and top-ups take their victims
 * -- the resident units of the non-body layers dropped for the body's pooled ones -- from the HIGHEST non-body layer first, the coldest
 * first inside a layer, instead of the coldest over all of them (today: heat ascending, stable, so ties keep the unit order = the
 * LOWEST layers first). M (START 57's follower miss log, the cold's last pass before FRL): rank 0's live pooled units at layers 20-22
 * 229-333 vs 110-190 at 23-30, i.e. today's victims sit in the cone's FIRST layers, and under FRL those layers' MoE then runs 2.2-2.5x
 * layers 23-30 (mx143 / mx151) while their restores still land. With VHI the victims sit in the cone's LAST layers, which FRL restores
 * (lowest first) under the body and the cone's first layers, before they run. Every victim still comes back at the leave (the decode
 * residency after the prompt is the same set). A leader ignores it (its victims, the tail layers', land long before its X2). Placement
 * only: the same units, another order of choice. */
constexpr int kPrbXVhi = 524288;
inline bool vhi_on(bool follower, int prb_x) { return follower && prb_x > 0 && (prb_x & kPrbXVhi) != 0; }
struct VicCand { float h; int32_t layer; int32_t u; };
/* The victims' order of choice: off = heat ascending, stable (today's, ties in the given order); VHI = layer descending, then heat
 * ascending, then unit ascending. */
inline void vic_order(std::vector<VicCand>* v, bool vhi) {
    if (vhi)
        std::stable_sort(v->begin(), v->end(), [](const VicCand& a, const VicCand& c) {
            return a.layer != c.layer ? a.layer > c.layer : a.h != c.h ? a.h < c.h : a.u < c.u;
        });
    else
        std::stable_sort(v->begin(), v->end(), [](const VicCand& a, const VicCand& c) { return a.h < c.h; });
}
/* Lever RKL (tp8 loop P162, PREFILL round 123; fn4 pp_prb_x + 1048576, the FOLLOWER's): a follower pass at the full plan (Ctx level 0:
 * a cold prompt's 2,113 .. 4,160-row piece -- SSO's 4,096-row body chunks, the 2,688 / 2,849 / 3,489-row last pieces) takes the whole
 * arena loan back today (arena_lent[0] = 0), the prefill stager's ring region at the arena's top included, although such a pass under
 * lever PRB arms the stager with nothing to stage (its body layers are held: 'rank 0 pass N, 4096 rows: 0 routed layers staged') or is
 * not armed at all (FEL / FRL's last pass). M (mx151-hds / mx164-fsa follower logs): FPIE's idle entry lends 1.81 GiB a rank and IFL fills
 * its 425 slots from the hottest pooled units (the victims the entry just dropped), and the cold's first full-plan pass drops them again
 * ('the arena loan now 0 B on rank 0'), so FRL's last pass restores them or the cone reads them in place on the follower's link. Under
 * RKL such a pass keeps the ring region lent (its units stay resident; FRL's leave skips a victim that is resident: prb_pooled) and
 * reclaims only below it; a pass that would arm with a pooled unit in its routed layers on any rank takes it all back and arms as today.
 * A leader ignores the bit. Placement only: which address a GEMM reads, never its bytes. */
constexpr int kPrbXRkl = 1048576;
inline bool rkl_on(bool follower, int prb_x) { return follower && prb_x > 0 && (prb_x & kPrbXRkl) != 0; }
/* The bytes at the arena's top a full-plan pass keeps lent under RKL: from the ring region's start (Program::arena_stage_off, right above
 * the full plan's buffers) plus the lend guard, rounded up to `align`, to the top; 0 without a ring. */
inline int64_t rkl_ring_lend(int64_t top, int64_t stage_off, int64_t stage_bytes, int64_t guard, int64_t align) {
    if (stage_off < 0 || stage_bytes <= 0 || top <= stage_off || align <= 0) return 0;
    const int64_t edge = (stage_off + guard + align - 1) / align * align;
    return top > edge ? top - edge : 0;
}
/* Whether a follower pass tries RKL: the switch on, the full plan's level, no FSA segment (those arm at lever SA's place), a ring region
 * to lend on this rank. */
inline bool rkl_tries(bool on, int level, bool fsa, int64_t ring_lend) { return on && level == 0 && !fsa && ring_lend > 0; }
/* Whether a pass that tried keeps the ring lent: it would not arm today (no ring for it, the stager off, under its size rule), or it
 * would arm and no rank's routed layers up to the pass's layer end hold a pooled unit (`need_most`: the largest such stage need over
 * the ranks, in bytes, after the reclaim to the ring). */
inline bool rkl_keeps(bool would_arm, int64_t need_most) { return !would_arm || need_most <= 0; }
/* Lever RKR (tp8 loop P164, PREFILL round 124; fn4 pp_prb_x + 2097152, the FOLLOWER's, only WITH RKL's 1048576): a full-plan pass that
 * RKL keeps unarmed and whose rows fit one of the follower's RADIANCE_PP_ARENA_RUNGS_HIGH rungs runs at the smallest such rung (its
 * buffers end below the full plan's) and keeps that rung's whole lend lent -- the ring region plus the full plan's buffers above the
 * rung's -- growing the loan to it if the loan is below (the lent slots fill behind the pass, Engine::tiering_dispatch -> balance:
 * the hottest pooled units, i.e. the victims PRB's entry dropped). M (gpu03 mx165-m7-f, milestone 7's follower with RUNGS_HIGH
 * 2560,3072,3584): the arena lends 1.47 GiB at the 3,072-row rung and 1.28 at 3,584 against RKL's ~0.98-GiB ring region, and every
 * cold's last two pieces are rung-sized (16k 2,688 / 2,849, 64k 3,200 / 3,058, 131k 3,200 / 3,009: mx151-hds' follower timeline), so
 * a cold's END finds ~0.30-0.49 GiB a rank more of its cone / victims resident (A: ~-0.3..-0.5 GB a rank on the follower's link in
 * the last pass, -12..-20 ms at 25.7 GB/s). A pass that would arm (RKL's fallback) takes the full plan and the whole loan back as
 * today. Placement only: which buffers a pass's kernels address and which units are resident, never a byte of their arithmetic. */
constexpr int kPrbXRkr = 2097152;
inline bool rkr_on(bool follower, int prb_x) { return rkl_on(follower, prb_x) && (prb_x & kPrbXRkr) != 0; }
/* The level RKR runs a kept pass of `need` rows at: the index k (>= 1) into `rows` (the arena's levels: rows[0] the full plan) of the
 * smallest level among `rungs` with rows[k] >= need, if it lends more than the ring region (`lend[k]` > ring_lend on this rank); 0
 * (the full plan: RKL's ring region alone) when no rung fits, the rungs are unset, or none lends more. */
inline int rkr_level(const std::vector<int64_t>& rows, const std::vector<int64_t>& rungs, const std::vector<int64_t>& lend,
                     int64_t ring_lend, int64_t need) {
    int best = 0;
    for (size_t k = 1; k < rows.size(); ++k) {
        if (std::find(rungs.begin(), rungs.end(), rows[k]) == rungs.end() || rows[k] < need) continue;
        if (best != 0 && rows[k] >= rows[(size_t)best]) continue;
        best = (int)k;
    }
    return best > 0 && (size_t)best < lend.size() && lend[(size_t)best] > ring_lend ? best : 0;
}
/* The loan a kept pass grows to under RKR (never shrinks: a larger loan is reclaimed above by the level's own allowance) */
inline int64_t rkr_grow_to(int64_t loan, int64_t allow) { return allow > loan ? allow : loan; }
/* Lever RKG (tp8 loop P169, PREFILL round 126; fn4 pp_prb_x + 8388608, the FOLLOWER's, only WITH RKR's 2097152 and RKL's 1048576):
 * RKR's loan growth only on a prompt whose full-plan passes RKL has kept so far -- none taken back since the prompt's last PRB leave
 * (RklAcc::back of the prompt) -- so a cold whose body was not whole on the card (no FLIR recall at an idle entry, or no idle entry:
 * the straight cell) does not regrow the loan from the fallback's 0 and fill its new slots behind the last pieces. M (mx176-rkr, FINDINGS
 * PREFILL NOTE 01:51 28.11.): Y {4167547} = RKL + VHI + RKR without FLIR: RKL took the loan back in 3 of 8 passes, RKR regrew it
 * 0 -> 1.47 GiB on rank 0 and IFL filled 1,243 units (5.28 GiB over the ranks) behind the rung pass inside the END (the last pass's
 * cone 437-444 vs 378 ms; plan -> token 1,380 / 1,372 vs X's 1,313 / 1,334); the straight cell under Z {8361851} the same (+33 ms vs V:
 * RKL 3 back, RKR +1.47 GiB, 344 units filled); with FLIR (Z after an idle entry) RKL keeps all 8 passes and RKR grows +491 MiB from
 * the kept ring region. The pass still runs at the rung's level (its buffers fit; the loan stays where RKL's rule left it). Off (the bit
 * clear): RKR's rule exactly. Placement only. */
constexpr int kPrbXRkg = 8388608;
inline bool rkg_on(bool follower, int prb_x) { return rkr_on(follower, prb_x) && (prb_x & kPrbXRkg) != 0; }
/* Whether a kept rung pass grows the loan: always under RKR alone; under RKG only while the prompt has had no RKL fallback */
inline bool rkr_grows(bool rkg, int64_t prompt_backs) { return !rkg || prompt_backs <= 0; }
/* Lever BVD (tp8 loop P170 step 2, PREFILL round 127; fn4 pp_prb_x + 16777216, the FOLLOWER's): on a cold's last pass that is a
 * TAIL BAND pass (fn4 pp_tband 6 / 2 on the leader: the pass ends at t - j, the band layers [t - j, t) run on the leader) and runs as
 * FEL / FRL's segments, the PRB victims of the band layers are not restored inside the pass: FRL's partial leaves and FEL's leave
 * restore the victims of layers < t - j only and hold back, per slab class, as many of the dropped body units as there are band
 * victims still pooled, so the leave behind the pass (every segment issued, its copies gated behind them) puts the band victims
 * back into those slots. M (mx184-rkf, F's VHI): every one of layer 30's decode residents is a victim (rank 0 182 = 0.82 GB), restored
 * last inside the pass, where the cone's in-place reads hold the link (~23 GB/s a rank); the band layer is not read by the pass.
 * Off (the bit clear), no band (pass_t = t: no victim is at or above it) or no FEL pass: today's leaves exactly. Placement only. */
constexpr int kPrbXBvd = 16777216;
inline bool bvd_on(bool follower, int prb_x) { return follower && prb_x > 0 && (prb_x & kPrbXBvd) != 0; }
/* A leave part's units: `drop` = the body units it would drop (with their slab classes), `owed[c]` = class c's band victims still
 * pooled minus the body units of class c already held back. Moves up to owed[c] units of each class from the END of `drop` (the
 * segment's highest layers) into `held`, in drop order; returns how many it held. */
inline int64_t bvd_hold(std::vector<int32_t>* drop, const std::vector<int32_t>& klass, std::map<int32_t, int64_t> owed,
                        std::vector<int32_t>* held) {
    held->clear();
    if (owed.empty() || drop->empty() || klass.size() != drop->size()) return 0;
    std::vector<char> keep(drop->size(), 0);
    for (size_t i = drop->size(); i-- > 0;) {
        auto it = owed.find(klass[i]);
        if (it == owed.end() || it->second <= 0) continue;
        --it->second;
        keep[i] = 1;
    }
    std::vector<int32_t> rest;
    for (size_t i = 0; i < drop->size(); ++i) (keep[i] ? *held : rest).push_back((*drop)[i]);
    drop->swap(rest);
    return (int64_t)held->size();
}
/* prefill15 lever PBS (RADIANCE_PP_PRB_STREAM_MIB, Engine::prb_enter): of the body's pooled units an entry would copy in, the ones it
 * leaves pooled -- round-robin over the layers in ascending order, the coldest unit of each layer first (heat, then unit), each taken
 * only while the total stays within `budget` bytes -- so the budget is spread over every body layer and no layer leaves more than its
 * share (the prefill stager stages a layer beyond the next only up to half its ring). Returns the bytes left; `left` in pick order. */
struct PbsCand { int32_t u; int32_t layer; int64_t bytes; float heat; };
inline int64_t pbs_pick(std::vector<PbsCand> c, int64_t budget, std::vector<int32_t>* left) {
    left->clear();
    if (budget <= 0 || c.empty()) return 0;
    std::map<int32_t, std::vector<PbsCand>> by;
    for (const PbsCand& x : c) by[x.layer].push_back(x);
    for (auto& kv : by)
        std::stable_sort(kv.second.begin(), kv.second.end(), [](const PbsCand& a, const PbsCand& b) {
            return a.heat != b.heat ? a.heat < b.heat : a.u < b.u;
        });
    std::map<int32_t, size_t> pos;
    int64_t tot = 0;
    for (bool any = true; any;) {
        any = false;
        for (auto& kv : by) {
            size_t& k = pos[kv.first];
            if (k >= kv.second.size()) continue;
            const PbsCand& x = kv.second[k];
            if (tot + x.bytes > budget) continue;
            tot += x.bytes;
            left->push_back(x.u);
            ++k;
            any = true;
        }
    }
    return tot;
}

/* Lever TFL (tp8 loop P134, RADIANCE_PP_PRB_TAIL_FILL=1 with PEL): the fill PEL's leave adds to its swap. `tail` = the units of
 * layers >= the body's that are pooled and are not PRB's victims (those come back anyway), `body` = the body's resident units
 * that the leave does not drop anyway (not PRB's own entries). Per slab class as many of each as the other side has: the tail's
 * lowest layers first (the last tail runs 32 .. 39 in that order, so its first layers' copies land first), the body's coldest
 * first. Ties keep the unit order. `in` gets the fill's tail units (by layer), `out` the body units dropped for them. */
struct TflCand { int32_t u; int32_t klass; int32_t layer; float heat; };

inline void tfl_pick(std::vector<TflCand> tail, std::vector<TflCand> body, std::vector<int32_t>* in, std::vector<int32_t>* out) {
    std::stable_sort(tail.begin(), tail.end(), [](const TflCand& a, const TflCand& c) {
        return a.layer != c.layer ? a.layer < c.layer : a.u < c.u;
    });
    std::stable_sort(body.begin(), body.end(), [](const TflCand& a, const TflCand& c) {
        return a.heat != c.heat ? a.heat < c.heat : a.u < c.u;
    });
    std::map<int32_t, int64_t> room, take;
    for (const TflCand& b : body) ++room[b.klass];
    for (const TflCand& t : tail) {
        int64_t& r = room[t.klass];
        if (r <= 0) continue;
        --r;
        ++take[t.klass];
        in->push_back(t.u);
    }
    for (const TflCand& b : body) {
        int64_t& k = take[b.klass];
        if (k <= 0) continue;
        --k;
        out->push_back(b.u);
    }
}

/* The fill goes back behind the tail of the step PEL left at (lane_tail_issue, once the ranks issued it); never a draft pass. */
inline bool tfl_back_at_tail(int fill_step, int draft_pass, int step) {
    return fill_step >= 0 && draft_pass == 0 && step == fill_step;
}

/* RADIANCE_PP_PRB_IDLE_MS: unset, empty, 0 or not a whole number in 1 .. 600000 = off (0); else the milliseconds in ns. */
inline uint64_t pie_parse_ms(const char* e) {
    if (!e || !*e) return 0;
    char* end = nullptr;
    const long long v = std::strtoll(e, &end, 10);
    if (!end || *end || v < 1 || v > 600000) return 0;
    return (uint64_t)v * 1000000ull;
}

/* Lever FPIE (tp8 loop R113, PREFILL round 113): PIE on the FOLLOWER. Measured premise (START 57 mx57-p15, cut 10,31, PIE on the
 * leader only): the follower enters its body with the cold prompt's first frame (frame flags bit 12), so its ENTER (5.5 GiB a
 * rank, copies +0 .. +336 ms at 17.7 GB/s) runs inside its first pass: pass 0 = 334 ms (X1 for chunk 0 until +138, then layers
 * 11-17 at 18 ms each vs ~11 later), 300-342 ms in all 20 colds of that start; the cold 16k is follower-bound end to end, so
 * that ~100 ms is on its TTFT. FPIE makes the same swap after N ms without a step frame; the next run frame ADOPTS it when the
 * leader keeps its body for a long prompt's body pass (PRB's own follower rule: bit 12, a prompt-only pass of >= min_tok rows that
 * stops short of the last layer) and LEAVES first otherwise. Placement only, as PIE.
 *
 * The idle time: RADIANCE_PP_FOL_PRB_IDLE_MS=N at the follower's start (pie_parse_ms; on from the start), else fn4 pp_prb_x bit
 * 32 (the leader's request, in process) at kFpieDefaultMs; neither = off (0) = today. */
constexpr uint64_t kFpieDefaultMs = 3000;
constexpr int kPrbXFpie = 32;

inline uint64_t fpie_idle_ns(uint64_t env_ns, int prb_x) {
    if (env_ns > 0) return env_ns;
    return (prb_x > 0 && (prb_x & kPrbXFpie)) ? kFpieDefaultMs * 1000000ull : 0;
}

/* Lever FEL (tp8 loop R113, PREFILL round 113): the follower's EARLY LEAVE. Measured premise (START 57 F1, follower rank 0's
 * miss log): the prompt's last pass reads its cone layers' pooled experts IN PLACE -- 1,772 units, 7.75 GiB a rank in 461.7 ms
 * of cone (~18 GB/s), while PRB's leave, issued only behind that pass, restores 742 of them a rank at 25.2-25.7 GB/s (3.24 GiB in
 * 136 ms) for nobody. FEL runs that last pass as two segments, [h, L) (the body, L = PRB's body end, a declared segment boundary)
 * and [L, t) (the cone), and issues PRB's leave between them: its copies are gated behind the body segment's kernels and land
 * in layer order while the cone segment runs, each cone layer's weights waiting for its own layer's copies. With the fill (bit
 * 128 / RADIANCE_PP_FOL_EARLY_LEAVE=2) the leave also copies in the cone layers' units still pooled that are not victims, each
 * against one of its class's coldest resident body units (lever TFL's pick), swapped back at the follower's next frame. Only
 * where the pass runs whole today (a lone prefill pass, not already split) and, unless bit 256 / mode 3, unarmed. */
constexpr int kPrbXFel = 64;
constexpr int kPrbXFelFill = 128;
constexpr int kPrbXFelArmed = 256;
/* Lever FRL (tp8 loop R114, PREFILL round 114): FEL's leave ROLLED over the body: + 1024 (with 64) -- the last pass runs as its body
 * cut at every declared segment boundary inside [h, L) plus the cone [L, t), and behind each body segment the units of ITS layers
 * leave (dropped by address) while the victims come back into their slots, lowest cone layer first (Engine::prb_leave_part); the
 * last body segment's units go with PRB's ordinary leave before the cone. Each part's copies are gated behind the segments issued
 * before it, so the victims cross the link while the later body layers compute instead of after the whole body (START 61: FEL's
 * cone waited ~60 ms for its first layer's copies behind a 72-ms body; the 3,489-row body of a spanned 16k is 148 ms). */
constexpr int kPrbXFrl = 1024;
/* + 2048 (with 1024 and 256): the cone segment of a last pass the prefill stager would arm keeps its stager (it walks from L: the
 * cone's units still pooled after the leave are staged, the victims already back are not); without it the cone runs unarmed as
 * FEL's (START 61 E: FEL armed +46 / +89 ms at 64k / 130k with the cone read in place). */
constexpr int kPrbXFrlArm = 2048;
/* Lever FLH (tp8 loop R115, PREFILL round 115): + 4096 (with 64) -- a FEL / FRL last pass's segments that the prefill stager does
 * not arm take the card's link hold around their collectives, as an armed pass's do (Ctx::set_link_hold_next; issue.cpp's
 * stage_link_hold), so lever PRB's swap copies issued behind them (FRL's partial leaves, FEL's leave: RAD_COPY_YIELD lists) pause
 * during each collective instead of sharing the inbound link with it. Measured premise (START 75 mx75-frl, FINDINGS PREFILL NOTE
 * 03:02, the follower's PF_OPS at 64k): under {1915} the body segments [12, 20) ran their collectives r / h / g at 4.20-4.31 ms a
 * layer against 1.02-1.17 in A's armed pass and in FRL's first segment (no copies beside it yet), the cone's first layers' r at
 * 9.0-9.3 (F {891}: 7.9-9.2 at 20-23) against 1.3-2.2; the body [10, 20) 267.3 vs 145.4 ms. Placement of link time only (rule A:
 * the same copies, the same collectives, the same bytes). The follower's own. */
constexpr int kPrbXFlh = 4096;
inline bool flh_hold(int prb_x, bool fel_pass, bool armed) { return prb_x > 0 && (prb_x & kPrbXFlh) != 0 && fel_pass && !armed; }
/* fel_mode's flags */
constexpr int kFelOn = 1, kFelFill = 2, kFelArmed = 4, kFelRoll = 8, kFelConeArm = 16;

/* The flags in force: RADIANCE_PP_FOL_EARLY_LEAVE at the follower's start wins when set (1 = FEL, 2 = + the cone fill, 3 = + the
 * passes the prefill stager would arm, which then run unarmed: the 64k / 130k last pass, a spanned 16k's), else pp_prb_x's bits
 * 64 (FEL) / 128 (the fill) / 256 (armed passes too), 128 and 256 only with 64. 0 = off. */
inline int fel_mode(int env_mode, int prb_x) {
    if (env_mode > 0) return env_mode == 1 ? kFelOn : env_mode == 2 ? kFelOn | kFelFill : kFelOn | kFelFill | kFelArmed;
    if (prb_x <= 0 || !(prb_x & kPrbXFel)) return 0;
    const bool roll = (prb_x & kPrbXFrl) != 0, armed = (prb_x & kPrbXFelArmed) != 0;
    return kFelOn | ((prb_x & kPrbXFelFill) ? kFelFill : 0) | (armed ? kFelArmed : 0) | (roll ? kFelRoll : 0) |
           (roll && armed && (prb_x & kPrbXFrlArm) ? kFelConeArm : 0);
}

/* Lever FRL's parts of a last pass [h0, t) with PRB's body end L: [h0, b1), [b1, b2), .., [bk, L) at the declared boundaries
 * (`segs`, any order) strictly inside (h0, L), then [L, t). Without kFelRoll FEL's two parts are [h0, L), [L, t). */
inline std::vector<std::pair<int, int>> fel_parts(int flags, int h0, int L, int t, std::vector<int32_t> segs) {
    std::vector<std::pair<int, int>> p;
    int a = h0;
    if (flags & kFelRoll) {
        std::sort(segs.begin(), segs.end());
        for (int32_t x : segs)
            if (x > a && x < L) {
                p.emplace_back(a, (int)x);
                a = (int)x;
            }
    }
    p.emplace_back(a, L);
    p.emplace_back(L, t);
    return p;
}

/* Does this follower pass run as [h0, L) + [L, t) with PRB's leave between? `last` = PRB holds the body and this is the
 * prompt's last pass (prb_exit_now_), `lone` = a prompt-only pass, `split` = the pass is already segmented (M4 / BG), `armed` =
 * the prefill stager would be armed for it (lever FAL's ring; taken only with kFelArmed, the pass then runs unarmed), `declared`
 * = L is one of this node's declared segment boundaries. */
inline bool fel_splits(int flags, bool prb_on, bool last, bool lone, bool split, bool armed, bool declared, int h0, int L, int t) {
    return (flags & kFelOn) && prb_on && last && lone && !split && (!armed || (flags & kFelArmed)) && declared && h0 < L && L < t;
}

/* Lever IFL (tp8 loop R114, PREFILL round 114): the follower's IDLE FILL -- its arena loan settled at the level of a PRB body pass
 * and the lent slots filled at FPIE's idle entry, not inside the next cold prompt. Measured premise (START 57 / START 60 follower
 * logs, zero card): the follower ticks its arena's lend rule (Engine::arena_tick) only after a run frame, so after a long prompt
 * (the full plan lends nothing) the loan regrows at the first frame of the NEXT prompt and its lent-slot fills (~2.26 GiB a rank)
 * are issued behind that prompt's first passes; they cross the link while a body pass runs, the pass's collectives (attention
 * all-reduce, FFN-input all-gather, MoE reduce-scatter, PF_OPS r / h / g) run ~2x slower and one body pass of a 16k cold takes
 * +55..+75 ms (START 57 F1 pass 2 183.9 / E0 pass 1 180.5 ms, START 60 pass 2 168.4, against 94-124 for the others); when the
 * loan already stood above that level, the first frame's recall drains both streams with the entry's copies in flight and pass 0
 * starts behind them (START 57 R0 / F2: +162..+201 ms). IFL: at FPIE's idle entry the loan goes to the allowance of the level a
 * PRB body pass of min_tok rows takes (a recall above it before the entry picks its victims, a grow below it), and after the
 * entry the lent slots are filled from the hottest pooled units (the cone's, the body being in) behind the entry's copies --
 * so a cold whose passes run at that level finds the loan at its level (no recall, no regrow, no fills behind its body passes)
 * and its cone finds those units on the card. fn4 pp_prb_x bit 512 with FPIE (bit 32 or RADIANCE_PP_FOL_PRB_IDLE_MS); a leader
 * ignores it. Placement only (rule A): every unit keeps its host copy; a fill is a copy of the release's bytes into a lent slot. */
constexpr int kPrbXIfl = 512;
inline bool ifl_on(int prb_x) { return prb_x > 0 && (prb_x & kPrbXIfl) != 0; }

/* What IFL does to a rank's arena loan at the idle entry: `loan` / `held` = Mover::loan / loan_held of the arena lender, `cap` =
 * the allowance of the level a PRB body pass takes (Engine: arena_lent at arena_level(min_tok)). kShrink: recall to cap (the
 * slots above cap still hold units); kGrow: lend up to cap; kNone: already there. */
enum class IflAct { kNone, kGrow, kShrink };
inline IflAct ifl_act(int64_t loan, int64_t held, int64_t cap) {
    if (cap < 0) cap = 0;
    if (loan > cap || held > cap) return IflAct::kShrink;
    return loan < cap ? IflAct::kGrow : IflAct::kNone;
}

/* Lever LIR (tp8 loop P153, PREFILL round 120): the LEADER's idle recall -- at PIE's idle entry every rank's arena loan goes to 0
 * (the full plan's allowance) before the entry picks its victims. Measured premise (DRIFT start mxD1, 27.11., the leader's own
 * lines, zero card): the leader ticks the arena's lend rule only after a step, so the decode before an idle gap leaves its loan at
 * the decode level (2.79 GiB a card lent to the expert slab, 63 % of the minute) with body units among the lent slots' units; a unit
 * in a lent slot is neither PRB-resident nor PRB-pooled, so PIE's ENTER leaves them there, and the cold's first head's arena_step
 * recalls the loan to that head's level (0 at the full plan, 1.69 GiB at the 2,112-row level), pooling those body units, which PIE's
 * ADOPT tops up on the first head's critical path: 16k W16b 772 units /
 * 3.38 GiB (rank 0's copies 38.7 ms), its first head 134.9 ms vs 95.1 for the second; 131k 783-1,240 units / 3.43-5.43 GiB, the
 * first head 128.5-186.0 ms vs 105.3 with 0 B (after a cold, the loan already 0). With every lent slot gone before the entry no
 * body unit can sit where a recall reaches; with lever RGH (+ 131072) the loan then stays 0 while PRB holds the body (a cold of
 * 2,048-row pieces would regrow it inside: P152). Each rank parked, nothing in flight (PIE's idle entry), so the recall's drain
 * finds idle streams; the slots' units keep their host copies (a recall drops, it copies nothing). fn4 pp_prb_x bit 262144 (with
 * PIE: RADIANCE_PP_PRB_IDLE_MS); a follower ignores it (its IFL, bit 512, settles its own loan at FPIE's idle entry). Placement
 * only (rule A). `loan` / `held` = Mover::loan / loan_held of the arena lender: recall when either is above 0 (ifl_act's kShrink
 * at a cap of 0). */
constexpr int kPrbXLir = 262144;
inline bool lir_on(bool leader, int prb_x) { return leader && prb_x > 0 && (prb_x & kPrbXLir) != 0; }
/* Lever FLIR (tp8 loop P165, PREFILL round 124; fn4 pp_prb_x + 4194304, the FOLLOWER's): LIR on the follower -- at FPIE's idle entry
 * every rank's arena loan goes to 0 BEFORE IFL's loan step (which then grows it to a PRB body pass's level and fills it behind the
 * entry's copies, as after a cold) and before the entry picks its victims. M (mx167-c31m, milestone 7's form logged, the follower's
 * own lines): after decode the entry finds the loan at the decode level and IFL only shrinks it to the cap ('2.99 GiB -> 1.81 GiB
 * ..., 0 lent slots filled'), so the lent slots keep decode-time units, body units among them; the cold's first 4,096-row pass
 * reclaims them to the host, every body pass then stages them ('10 routed layers staged, 0.778 GiB' a pass, rank 0) and the unarmed
 * last pass reads them in place (V1 1,349 vs V2 / V3 1,315 / 1,325 ms first plan -> first token); after a cold the same step reads
 * '0 B -> 1.81 GiB, 1688 lent slots filled'. A leader ignores the bit (its own LIR is 262144). Placement only (rule A). */
constexpr int kPrbXFlir = 4194304;
inline bool flir_on(bool follower, int prb_x) { return follower && prb_x > 0 && (prb_x & kPrbXFlir) != 0; }
inline bool lir_recalls(int64_t loan, int64_t held) { return ifl_act(loan, held, 0) == IflAct::kShrink; }

/* Lever LRL (tp8 loop P163 (e), PREFILL round 128; fn4 pp_prb_x + 33554432, the LEADER's, with PEL (+ 8) and best with TFL (+ 16)):
 * PEL's leave + TFL's fill ROLLED under the prompt's last head. M (mx192-cbd C, 16k, rank 0): the leave + tail fill copies 10.13-10.20
 * GiB in 437-447 ms from a gate behind the WHOLE last head (126.7 ms, layers 0-9), and the tail's last layer needs them ~45-50 ms
 * after they end; the band at depth 2 (P171: layer 29 on the leader too, +1.73 GB a rank of fill) would make the fill bind by ~20 ms.
 * LRL: at the prompt's last head each rank's mover holds a plan of PARTS, one a cut layer b (RADIANCE_PP_LRL_CUTS, default 2,5;
 * cuts in (0, h)): part k drops the body units of layers [b_{k-1}, b_k) that the leave drops (PRB's own entries and TFL's picks),
 * and the units the leave restores (PRB's victims, TFL's fill units: lowest layer first) take the freed slots. The rank fires a part
 * on its own thread at the first op it issues past the last use of every unit the part drops (Ctx::issue -> Residency::lrl_at_op),
 * so its prompt_swap's gate lies behind those uses on the compute stream and its copies run under the head's later layers; PEL's
 * leave behind the whole head takes the rest (as today). Same units, same slots' sets, same bytes: placement only (rule A). Off
 * (the bit clear, a follower, no cut inside (0, h)): today's leave exactly. */
constexpr int kPrbXLrl = 33554432;
inline bool lrl_on(bool leader, int prb_x) { return leader && prb_x > 0 && (prb_x & kPrbXLrl) != 0; }
/* RADIANCE_PP_LRL_CUTS: unset or empty = "2,5"; else a comma list of whole layer numbers, each in 1 .. 255 (anything else in the
 * list = no cut at all: off). Returns the cuts strictly inside (0, h), ascending, without repeats. */
inline std::vector<int32_t> lrl_cuts(const char* e, int32_t h) {
    std::vector<int32_t> v;
    const char* s = e && *e ? e : "2,5";
    while (*s) {
        char* end = nullptr;
        const long x = std::strtol(s, &end, 10);
        if (end == s || x < 1 || x > 255) return {};
        v.push_back((int32_t)x);
        s = end;
        if (*s == ',') ++s;
        else if (*s) return {};
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    std::vector<int32_t> in;
    for (int32_t x : v) if (x > 0 && x < h) in.push_back(x);
    return in;
}
/* One unit the leave drops: its layer and the last op that reads it (MoveUnit::last_use_op). */
struct LrlUnit { int32_t u; int32_t layer; int32_t last_op; };
/* One part: the units of layers [lo, cut) and the op it fires at = one past their last use (the first op issued after every
 * reader); `cut` ascending, `op` never below an earlier part's. */
struct LrlPartPlan { int32_t lo = 0, cut = 0, op = 0; std::vector<int32_t> units; };
/* The parts for `cuts` (lrl_cuts) over the units the leave drops: part k takes the units of layers [cut_{k-1}, cut_k) (cut_0 = the
 * lowest layer); a part with no unit is left out; the rest (layers >= the last cut) stays for the leave behind the head. */
inline std::vector<LrlPartPlan> lrl_plan(const std::vector<LrlUnit>& drop, const std::vector<int32_t>& cuts) {
    std::vector<LrlPartPlan> parts;
    int32_t lo = INT32_MIN, op = 0;
    for (int32_t c : cuts) {
        LrlPartPlan p;
        p.lo = lo == INT32_MIN ? 0 : lo;
        p.cut = c;
        int32_t last = -1;
        for (const LrlUnit& x : drop)
            if (x.layer < c && (lo == INT32_MIN || x.layer >= lo)) {
                p.units.push_back(x.u);
                last = std::max(last, x.last_op);
            }
        lo = c;
        if (p.units.empty() || last < 0) continue;
        op = std::max(op, last + 1);
        p.op = op;
        parts.push_back(std::move(p));
    }
    return parts;
}

/* Lever PLG (tp8 loop D203, DECODE round 147; fn4 pp_prb_x + 67108864 x K, K 1 .. 15, the LEADER's -- a follower follows the
 * leader's frames, so it ignores it): lever PRB's body enters (ENTER at a head release, PIE's adopt) only while at most
 * 2 x (K - 1) running requests DECODE (their prompt wholly computed) over all the leader's lanes; with + 1073741824 (PLG-L, needs
 * K) a held body also LEAVES at a body release while more than 2 x (K - 1) + 2 requests decode (2 of hysteresis, so a load at the
 * bound does not swap 25 GiB in and out at every chunk). PRB was built for a LONE prompt (its enter rule asks a prompt-only step,
 * n_tok_decode 0, which every BG lane step is): M (mx209-agxkv2, AgentX c32, the leader's stop table) at 31-32 running the body is
 * held ~continuously (ENTER 0.25 s after each LEAVE: a time-sliced 400-600k cold's every stretch looks like its last chunk to PEL),
 * the tail layers 31-39 keep 2-5 of 385 units a rank resident, every episode swaps ~25 GiB a rank (enter, leave, TFL fill, back),
 * and warm turns whose BG pass overlaps an episode take p50 3,165 vs 1,644 ms (mx208, PREFILL NOTE 11:32). Placement only (rule A:
 * a GEMM reads the same bytes at another address); off (K 0) = today exactly; a lone cold (cells, a1) has 0 decoding: unchanged. */
constexpr int kPrbXPlgK = 67108864;          /* K in bits 26 .. 29 */
constexpr int kPrbXPlgLeave = 1073741824;    /* bit 30, with K >= 1 */
inline int plg_k(int prb_x) { return prb_x > 0 ? (prb_x / kPrbXPlgK) & 15 : 0; }
/* the most decoding requests at which the body may enter; -1 = off */
inline int64_t plg_bound(int prb_x) { const int k = plg_k(prb_x); return k > 0 ? 2 * (int64_t)(k - 1) : -1; }
inline bool plg_enters(int prb_x, int64_t decoding) { const int64_t b = plg_bound(prb_x); return b < 0 || decoding <= b; }
inline bool plg_leaves(int prb_x, int64_t decoding) {
    const int64_t b = plg_bound(prb_x);
    return b >= 0 && (prb_x & kPrbXPlgLeave) != 0 && decoding > b + 2;
}
/* the switch's own rule for PLG's bits (fn4_switch.cpp check / env): bit 30 only with K >= 1 */
inline bool plg_bits_ok(int prb_x) { return prb_x >= 0 && (!(prb_x & kPrbXPlgLeave) || plg_k(prb_x) > 0); }

/* The follower's frame after an idle entry (Engine::prb_follow): adopt for the frame PRB's follower rule would enter at,
 * leave first for any other frame. */
inline PieAct fpie_on_frame(bool idle_on, bool keep, bool body, int64_t n_tok_decode, int64_t n_tok, int64_t min_tok) {
    if (!idle_on) return PieAct::kNone;
    return keep && body && n_tok_decode == 0 && n_tok >= min_tok ? PieAct::kAdopt : PieAct::kLeave;
}

}  /* namespace rad */
