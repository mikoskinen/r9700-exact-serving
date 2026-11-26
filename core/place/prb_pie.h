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

}  /* namespace rad */
