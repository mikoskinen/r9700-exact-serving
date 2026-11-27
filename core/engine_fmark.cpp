/* engine_fmark.cpp -- tp8 loop D157 / D158 (DECODE round 127): a rank's pass marked at its stream's queue position before it
 * is issued, under RADIANCE_FAULT_MARKS=1 (device/fault_marks.h). Log only: the line is read by nothing but a GPU memory
 * fault's report (aql.cpp on_system_event), which names the marks around its packet in flight. */
#include "engine_priv.h"
#include "device/device.h"
#include "device/fault_marks.h"
#include "runtime/fn4_switch.h"

#include <rad_pp.h>

#include <cinttypes>
#include <cstdio>

namespace rad {

void Engine::fault_mark_pass(Rank& r, const RadBatch& b, int what) {
    RadPpInfo pi{};
    const bool pp = rad_pp_info && rad_pp_info(&pi) == 0 && pi.nodes > 1;
    const char* kind = what == kIssueAll ? "model+sampler" : what == kIssueModel ? "model" : what == kIssueFollower ? "follower"
                                                                                                                    : "?";
    char* const want = r.stager.want();
    const char* ring = !want ? "unarmed" : want == r.stager.ring_low() ? "ring low" : want == r.stager.ring_full() ? "ring full"
                                                                                                                : "ring other";
    char t[768];   /* FaultMarks::add keeps the first kText - 1 chars */
    std::snprintf(t, sizeof t,
                  "rank %d step %d draft %d %s: %" PRId64 " rows, %" PRId64 " seq, %" PRId64 " decode rows, phase %d, ctx %" PRId64
                  " | node %d lane %d part %d layers [%d, %d) | arena level %d, stager %s%s | arena loan %" PRId64 " MiB held %" PRId64
                  " | fn4 stage_noyield %d pp_xo_skip %d",
                  r.index, b.step, (int)b.draft_pass, kind, b.n_tok, b.n_seq, b.n_tok_decode, b.phase, (int64_t)b.max_ctx_len,
                  pp ? pi.rank : 0, pp ? pi.lane : 0, pp ? pi.part : 0, pp ? pi.seg_l0 : 0, pp ? pi.seg_l1 : 0, r.ctx.level(), ring,
                  r.stager.has_held() ? " + held places" : "", r.mover.loan(Mover::kLendArena) >> 20,
                  r.mover.loan_held(Mover::kLendArena) >> 20, fn4::stage_noyield(), fn4::pp_xo_skip());
    dev_fault_mark(r.ctx.stream(), t);
}

}  /* namespace rad */
