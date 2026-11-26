/* prb_window.h -- prefill15 T2 (26.11.2026, ~/gpu/ds41/tp8/prefill15/READY-5.md; RADIANCE_PP_PRB_WINDOW=1 or a pass count, either node;
 * unset: nothing here runs, no event is made): lever PRB's swap copies (ENTER, PIE's idle entry / ADOPT top-up, PTU's top-up, LEAVE with
 * TFL's fill, TFL's back) placed on the CARD timeline of the passes that follow, on every rank. Log only: card-local events (the core's
 * rad_event_create_local: agent-scope release, no interrupt, never synced), read with rad_event_query once landed; no op, copy, wait or
 * placement changes.
 *
 * The clock: Mover::prompt_swap records `g` on the compute stream next to its gate (the point the swap's copies wait for), so every time
 * below is card ms after the compute stream reached the swap. On the transfer stream: `c0` once the gate has passed (the copies may
 * start), one mark after each layer's copy list (`done`, in the swap's layer order), `c1` after the last list. On the compute stream, for
 * each of the next N passes of that rank (until its next swap): a mark before the pass is issued (`b`, the card reaches the pass) and one
 * after (`e`), and around every FIRST stream wait the pass puts on one of the swap's layer events (Ctx::resolve_weight: the event is
 * pass-stable, Residency::stable_serial) a mark before (`pre`) and after (`post`) the wait: post - pre = the card time the pass's queue
 * stood on that layer's copies (PWD on: its one wait a lane; PWD off: the first of the layer's per-weight waits -- the rest find the
 * copies landed). A wait on an event of an earlier swap names that swap's layer when the event is still that swap's (the events are
 * reused after they settle: an unknown event prints as layer ?).
 *
 * The line (one a swap a rank, once every mark of it has landed):
 *   PRB window (RADIANCE_PP_PRB_WINDOW, prefill15 T2): rank R <what> at step S: <GiB> GiB, <units> units, <L> layers; card ms from the
 *   swap's compute mark: copies +c0 .. +c1 (<ms> ms, <GB/s> GB/s); layer copies done: <l> +t, ...; passes: [step s, <rows> rows @<pos0>
 *   (draft d) +b .. +e (<ms> ms); waited <W> ms on <k> layer copies: <l> +pre <w>, ...], ...
 * Host arithmetic on the read ms (prb_win_text) is tested in tests/place_test.cpp; the marks themselves at the Mover / Ctx level too. */
#pragma once

#include "../rad_core.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace rad {

struct PrbWinLayer {
    int32_t layer = -1;
    RadEvent res_ev = nullptr;   /* the residency's event of the layer (identity only: what a pass waits on) */
    RadEvent done = nullptr;     /* card-local mark after the layer's copy list, transfer stream */
};
struct PrbWinWait {
    int32_t layer = -1;          /* the swap layer whose event it is (-1: none known) */
    RadEvent res_ev = nullptr;   /* the event the pass waited on */
    RadEvent pre = nullptr, post = nullptr;   /* card-local marks around the stream wait, the pass's stream */
};
struct PrbWinPass {
    int step = -1;
    int draft = 0;
    int64_t n_tok = 0, pos0 = -1;
    RadEvent b = nullptr, e = nullptr;   /* card-local marks before / after the pass, the compute stream */
    std::vector<PrbWinWait> waits;
};
struct PrbWin {
    std::string what;
    int step = -1;                       /* the step the swap went out with (-1: an idle tick) */
    int64_t units = 0, bytes = 0;
    RadEvent g = nullptr;                /* compute stream, at the swap's gate: the clock's 0 */
    RadEvent c0 = nullptr, c1 = nullptr; /* transfer stream: the gate passed / the last list done */
    std::vector<PrbWinLayer> layers;
    std::vector<PrbWinPass> passes;
    bool open = true;                    /* still taking passes */
    uint64_t id = 0;                     /* Engine's serial */
};

/* The ms the line prints, read from the marks (or given by a test). A negative value: not timed. */
struct PrbWinMs {
    float c0 = -1.0f, c1 = -1.0f;
    std::vector<float> done;                     /* by layers[] */
    struct Pass { float b = -1.0f, e = -1.0f; std::vector<std::pair<int32_t, std::pair<float, float>>> waits; };  /* (layer, (pre, w)) */
    std::vector<Pass> passes;
};

inline std::string prb_win_text(int rank, const PrbWin& w, const PrbWinMs& m) {
    std::string o;
    char b[512];
    const double gib = (double)w.bytes / (double)(1ll << 30);
    std::snprintf(b, sizeof b, "PRB window (RADIANCE_PP_PRB_WINDOW, prefill15 T2): rank %d %s at step %d: %.3f GiB, %lld units, %zu layers; card "
                  "ms from the swap's compute mark: ", rank, w.what.c_str(), w.step, gib, (long long)w.units, w.layers.size());
    o += b;
    if (m.c0 >= 0.0f && m.c1 >= 0.0f) {
        const double d = (double)m.c1 - (double)m.c0;
        std::snprintf(b, sizeof b, "copies +%.1f .. +%.1f (%.1f ms, %.1f GB/s)", (double)m.c0, (double)m.c1, d,
                      d > 0.0 ? (double)w.bytes / (d * 1e6) : 0.0);
        o += b;
    } else {
        o += "copies untimed";
    }
    o += "; layer copies done:";
    for (size_t i = 0; i < w.layers.size(); ++i) {
        const float t = i < m.done.size() ? m.done[i] : -1.0f;
        if (t >= 0.0f) std::snprintf(b, sizeof b, "%s %d +%.1f", i ? "," : "", (int)w.layers[i].layer, (double)t);
        else std::snprintf(b, sizeof b, "%s %d untimed", i ? "," : "", (int)w.layers[i].layer);
        o += b;
    }
    o += "; passes:";
    if (w.passes.empty()) o += " none";
    for (size_t i = 0; i < w.passes.size(); ++i) {
        const PrbWinPass& p = w.passes[i];
        const PrbWinMs::Pass q = i < m.passes.size() ? m.passes[i] : PrbWinMs::Pass{};
        std::snprintf(b, sizeof b, "%s [step %d, %lld rows", i ? "," : "", p.step, (long long)p.n_tok);
        o += b;
        if (p.pos0 >= 0) {
            std::snprintf(b, sizeof b, " @%lld", (long long)p.pos0);
            o += b;
        }
        if (p.draft) {
            std::snprintf(b, sizeof b, " (draft %d)", p.draft);
            o += b;
        }
        if (q.b >= 0.0f && q.e >= 0.0f) std::snprintf(b, sizeof b, " +%.1f .. +%.1f (%.1f ms)", (double)q.b, (double)q.e, (double)(q.e - q.b));
        else std::snprintf(b, sizeof b, " untimed");
        o += b;
        double tw = 0.0;
        for (const auto& x : q.waits) tw += x.second.second > 0.0f ? (double)x.second.second : 0.0;
        std::snprintf(b, sizeof b, "; waited %.1f ms on %zu layer copies", tw, q.waits.size());
        o += b;
        for (size_t k = 0; k < q.waits.size(); ++k) {
            const auto& x = q.waits[k];
            if (x.first >= 0) std::snprintf(b, sizeof b, "%s %d +%.1f %.1f", k ? "," : ":", (int)x.first, (double)x.second.first,
                                            (double)x.second.second);
            else std::snprintf(b, sizeof b, "%s ? +%.1f %.1f", k ? "," : ":", (double)x.second.first, (double)x.second.second);
            o += b;
        }
        o += "]";
    }
    return o;
}

/* RADIANCE_PP_PRB_WINDOW: 0 = off; "1" / "on" = 24 passes a swap; N = 2 .. 256 passes a swap. Anything else: off (warned by the caller). */
inline int prb_window_passes(const char* e, bool* bad) {
    if (bad) *bad = false;
    if (!e || !*e || !std::string(e).compare("0") || !std::string(e).compare("off")) return 0;
    if (!std::string(e).compare("1") || !std::string(e).compare("on")) return 24;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end && *end == '\0' && v >= 2 && v <= 256) return (int)v;
    if (bad) *bad = true;
    return 0;
}

}  /* namespace rad */
