/* stepcls.h -- AGX-CLEAN-1203 (03.12.2026): the engine's STEP CLASSES, so an AgentX window's per-second server metrics (AIPerf's
 * 1-s slices of /metrics) can separate decode steps that carried prefill work from the ones that did not.
 *
 * Why: the per-second decode-step counter (engine_step_seconds_decode / engine_steps_decode) mixes in the prefill passes issued
 * inside decode steps -- lever NCA issues a newcomer's lone prefill piece behind the decode step in flight, so that decode
 * step's host time holds the piece's issue (and, on a pipeline, another lane's BG prefill shares the cards with it). A zero-card
 * read that kept only the seconds with no prefill token and no mixed step cut the Qwen in-run A/B noise from ~3-5 % to
 * ~0.4-0.9 % sd, but those seconds were 13-18 % of the window. With these counters every clean decode step of every second
 * counts.
 *
 * Switch: fn4 step_cls (0 / 1; start word RADIANCE_FN4_STEP_CLS, default 0). At 0 the scheduler reads the switch once a step
 * and counts nothing; at 1 it opens a record when a step is issued and closes it in step_finished (two clock reads a step,
 * a few atomic adds). Metrics only: no plan, no batch and no device work reads anything here.
 *
 * Classes (a step is classified when it closes; its host time is the step_ns clock, step() / promote_next to step_finished):
 *   kScDecClean  a decode-only step during whose whole time NO step with prefill rows was in flight -- none issued ahead behind
 *                it (lever NCA), none running beside it on another lane (a pipeline's BG / MIXED steps);
 *   kScDecPf     a decode-only step that had a step with prefill rows in flight at some point of its time (the prefill pass
 *                issued ahead inside it, or one beside it);
 *   kScMixed     a step carrying prefill rows AND decode rows;
 *   kScPfLone    a prefill-only step (a lone prefill pass) with no step carrying decode rows in flight at any point of its time;
 *   kScPfIn      a prefill-only step that shared its time with a step carrying decode rows: issued ahead inside a decode step
 *                (NCA; its time then runs from that issue, not from its promotion) or beside another lane's decode step.
 * UNWAITED prefill passes: a step that samples no row (a prompt's piece that is not its last) is not waited for -- the engine's collect
 * returns at once (collect_step: no rows, no sync) and its pass runs on in the card while the next steps are planned and issued, so its
 * card time lands in the step(s) after it. Such a step stays IN FLIGHT for the classes (pf_open) until a step that waited (sampled a
 * row) and opened after it has closed (that step's wait covered it, in stream order): the decode steps in between are kScDecPf. Its own
 * class time is its host time only; the counts sc_pf_unwaited* name them (metrics.h).
 * A step opened while the switch was on is closed (and counted) even when the switch went off meanwhile, so the tracker's
 * in-flight counts never drift; a step opened while it was off is never counted.
 */
#pragma once
#include <atomic>
#include <cstdint>

namespace rad {

enum StepClass : int { kScDecClean = 0, kScDecPf = 1, kScMixed = 2, kScPfLone = 3, kScPfIn = 4, kScN = 5 };

/* What every lane of one engine shares (LaneSet points the lanes at lane 0's): the steps in flight with prefill rows / with decode
 * rows, and how many of each ever opened (an epoch moves when one opened while a step was in flight). */
struct ScTrack {
    std::atomic<int32_t> pf_open{0}, dec_open{0};
    std::atomic<int64_t> pf_epoch{0}, dec_epoch{0};
    /* unwaited prefill passes still on the card (counted in pf_open), the open sequence (seq) at the newest one's close; a waited step
     * opened after that point releases them all at its close */
    std::atomic<int64_t> seq{0};
    std::atomic<int32_t> pf_unwaited{0};
    std::atomic<int64_t> unwaited_seq{0};
};

/* One step's record from its open (its issue) to its close (step_finished). */
struct ScStep {
    bool    on = false;
    int     kind = 0;              /* 0 decode rows only, 1 mixed, 2 prefill rows only */
    int64_t t0_ns = 0;             /* steady_clock ns at the open */
    int64_t open_seq = 0;          /* ScTrack::seq at the open */
    int64_t pf_e0 = 0, dec_e0 = 0; /* the epochs at the open */
    bool    pf_busy0 = false, dec_busy0 = false;
    int64_t rows_dec = 0, rows_pf = 0, seqs_dec = 0;
    /* a two-node pipeline's leader (engine_lanes.cpp, its lanes' steps): the step's cross-node wait and its held time, added by
     * the engine before step_finished; 0 elsewhere */
    int64_t xwait_ns = 0, held_ns = 0;
};

/* Opens `s` for a step of kind 0 / 1 / 2 (decode only / mixed / prefill only). */
inline void sc_open(ScTrack& t, ScStep& s, int kind, int64_t rows_dec, int64_t rows_pf, int64_t seqs_dec, int64_t now_ns) {
    s = ScStep{};
    s.on = true;
    s.kind = kind;
    s.t0_ns = now_ns;
    s.rows_dec = rows_dec;
    s.rows_pf = rows_pf;
    s.seqs_dec = seqs_dec;
    /* what was in flight before this one opens (its own open below is not "another step") */
    s.pf_busy0 = t.pf_open.load(std::memory_order_acquire) > 0;
    s.dec_busy0 = t.dec_open.load(std::memory_order_acquire) > 0;
    if (kind != 0) {   /* carries prefill rows */
        t.pf_open.fetch_add(1, std::memory_order_acq_rel);
        t.pf_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    if (kind != 2) {   /* carries decode rows */
        t.dec_open.fetch_add(1, std::memory_order_acq_rel);
        t.dec_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    s.pf_e0 = t.pf_epoch.load(std::memory_order_acquire);
    s.dec_e0 = t.dec_epoch.load(std::memory_order_acquire);
    s.open_seq = t.seq.fetch_add(1, std::memory_order_acq_rel) + 1;
}

/* Closes `s` and returns its class (s.on must be set). `waited`: the engine waited for the step's card work (it sampled a row); a
 * prefill-carrying step that did not stays in pf_open (UNWAITED) until a waited step opened after it closes. */
inline int sc_close(ScTrack& t, ScStep& s, bool waited = true) {
    const bool pf_moved = t.pf_epoch.load(std::memory_order_acquire) != s.pf_e0;
    const bool dec_moved = t.dec_epoch.load(std::memory_order_acquire) != s.dec_e0;
    const int c = s.kind == 1 ? (int)kScMixed
                : s.kind == 0 ? ((s.pf_busy0 || pf_moved) ? (int)kScDecPf : (int)kScDecClean)
                              : ((s.dec_busy0 || dec_moved) ? (int)kScPfIn : (int)kScPfLone);
    if (s.kind != 2) t.dec_open.fetch_sub(1, std::memory_order_acq_rel);
    if (s.kind != 0) {
        if (waited) {
            t.pf_open.fetch_sub(1, std::memory_order_acq_rel);
        } else {   /* still on the card: stays in flight */
            t.pf_unwaited.fetch_add(1, std::memory_order_acq_rel);
            t.unwaited_seq.store(t.seq.load(std::memory_order_acquire), std::memory_order_release);
        }
    }
    if (waited && s.open_seq > t.unwaited_seq.load(std::memory_order_acquire)) {
        const int32_t u = t.pf_unwaited.exchange(0, std::memory_order_acq_rel);
        if (u > 0) t.pf_open.fetch_sub(u, std::memory_order_acq_rel);
    }
    s.on = false;
    return c;
}

/* A step that never ran (its staging failed, a test that never finishes it): out of the in-flight counts, counted nowhere. */
inline void sc_cancel(ScTrack& t, ScStep& s) {
    if (!s.on) return;
    if (s.kind != 0) t.pf_open.fetch_sub(1, std::memory_order_acq_rel);
    if (s.kind != 2) t.dec_open.fetch_sub(1, std::memory_order_acq_rel);
    s.on = false;
}

/* The class names /metrics uses (core/server/metrics.cpp). */
inline const char* sc_name(int c) {
    switch (c) {
        case kScDecClean: return "decode_clean";
        case kScDecPf:    return "decode_pf";
        case kScMixed:    return "mixed";
        case kScPfLone:   return "prefill_lone";
        case kScPfIn:     return "prefill_in";
        default:          return "?";
    }
}

}  /* namespace rad */
