/* latch.h -- the resolve's two control words and the rule that reads them (audit #9, 16.12.2026).
 *
 * The streamed resolve keeps its per-launch state in the group's 16-word control block, and two of
 * those words are LATCHES: the card sets them and never clears them. A latch that the engine reads
 * wrongly is a step served on another block's KV, so the offsets and the rule live here, in one
 * place, and both the engine (core/engine.cpp, stream_probe_take) and the host tests
 * (tests/ref_test.cpp) read them through these predicates.
 *
 *   ctl[3]   the resolve could not place a claim and rewrote that entry as slot 0
 *            (libr4d/r4d_kv_resolve.hip:1130/1239/1282, libref/ref_kvstream.cpp:323), so every row
 *            this rank served for the group is another block's KV. The ENGINE clears it: after
 *            each step's own copy, on that copy's stream (Engine::stream_probe_issue), and only
 *            on a step whose take will read that copy (latch_clear_after_copy) -- so no edge
 *            detection is needed and a latch is never cleared unread.
 *   ctl[13]  the strict resolve refused a selected block (no resident row, no store extent) and
 *            copied nothing for it (libr4d/r4d_kv_resolve.hip:1373). The latch stays set on the
 *            card, because a run that reaches it stops.
 *
 * Callers pass non-null pointers: every loop that reads a ctl guards on the group's stream and its
 * ctl pointer first. */
#pragma once
#include <cstdint>

namespace rad {
namespace kvstream {

inline bool latch_overflow(const int32_t* ctl) { return ctl[3] != 0; }
inline bool latch_strict(const int32_t* ctl) { return ctl[13] != 0; }

/* THE CLEAR'S RULE (review fix, 17.12.): ctl[3] is cleared after a step's copy only when that
 * step's own take will run and read the copy -- `take` is the engine's gate, `so.n_rows > 0`
 * (finish_step and lane_tail_finish take the probe only then). A step whose take is skipped (a
 * prefill chunk that finishes no prompt: the normal state of a full-plane prefill) leaves the word
 * LATCHED ON THE CARD, so the next step's copy carries the same word forward and the first take
 * that does run reports it -- the step is failed by name there, never served on the overflowed KV
 * with no counter moving. The pre-audit code read the sticky word at the next take; audit #9's
 * clear-then-read made every step's word its own but wiped a skipped step's latch unread.
 *
 * Why the clear cannot simply move to the take: by then issue_ahead has already enqueued the next
 * step's resolve on the same stream, so a clear enqueued there would wipe THAT step's latch
 * (engine.cpp, the take's overflow arm). The safe order is the one at issue -- this step's copy,
 * then the clear, then the next step's resolve -- so whether the copy will be read has to be
 * decided there, and the only read that can be guaranteed is the step's own take. */
inline bool latch_clear_after_copy(bool take) { return take; }

/* A follower rank's overflow is fatal unless rank 0 latched in the same step: if rank 0 latched
 * too, fail_prefilling already runs on the step (and the documented remedy is to raise
 * --kv-resident), so a second, fatal report would turn a handled case into a run kill. Rank 0's
 * own latch keeps that documented path either way; only a follower's unshared latch had no path at
 * all before this rule. */
inline bool follower_overflow_is_fatal(bool rank0_latched) { return !rank0_latched; }

}  // namespace kvstream
}  // namespace rad
