/* residency.h -- the seam the placement component plugs into.
 *
 * The run phase takes weight handles, never pointers (spec §3.2), and resolves them at issue time,
 * which is what lets the mover relocate a weight while serving. The run phase asks a non-blocking
 * question; the placement component answers from a table it owns.
 *
 * In an all-in-VRAM deployment no ResidencyTable is installed and the lookup collapses to
 * WeightInfo::ptr, already baked into the per-weight tensor template: no virtual call, no cost.
 */
#pragma once
#include "../rad_core.h"

#include <vector>

namespace rad {

/* Where a weight's bytes are now, and whether they have arrived.
 *
 * `ready` is the mover's event. Null means resident and settled (the common case, even under
 * expert offload). Non-null means a transfer into `ptr` is in flight and the compute stream must
 * wait on it -- a stream wait, never a host sync (spec §5.4).
 *
 * Invariant: the mover bumps `generation` whenever a new transfer into the slot begins. The run
 * phase waits once per (weight, generation) and skips later waits, since a stream wait orders
 * everything issued after it. Reusing an event without bumping the generation silently loses the
 * ordering and corrupts output.
 */
struct WeightSlot {
    void*    ptr;
    RadEvent ready;
    uint32_t generation;
};

class ResidencyTable {
public:
    virtual ~ResidencyTable() = default;

    /* Never blocks: called once per weight operand per issue, and a lock would serialise the
     * mover against compute. Null means no entry; the run phase falls back to WeightInfo::ptr. */
    virtual const WeightSlot* lookup(rad_weight) const = 0;

    /* Changes whenever any slot's pointer, event or generation does. Lookups resolved at one
     * epoch stay valid while it stands, so a routed layer's expert table is not re-walked at
     * every issue. */
    virtual uint64_t epoch() const = 0;

    /* The slots whose pointer or event changed since the last clear_changes(), each named once.
     * A step moves a handful of experts, so the run phase updates only these entries instead of
     * re-resolving every table when the epoch moves. A slot that only settled (same pointer) is
     * not named.
     *
     * One reader: this rank's run phase, on the thread that also drives the writers, so the two
     * calls do not race. */
    virtual const std::vector<rad_weight>& changes() const = 0;
    virtual void clear_changes() = 0;

    /* Lever PWD (PREFILL TEAM 1126 build round 2): nonzero when `e` is a "pass-stable" event of the placement -- one recorded only
     * between passes (lever PRB's bulk swap, one event a layer) -- and then the placement's stable serial, which every recording of
     * any such event bumps. A lane that already waited on `e` while the serial stood is ordered behind it (a stream wait orders every
     * later packet of its stream), so the run phase may skip a further wait on it (issue.cpp, fn4 pp_prb_x bit 1). 0: an ordinary
     * event, every wait put as before. */
    virtual uint64_t stable_serial(RadEvent e) const { (void)e; return 0; }

    /* Lever PFR (tp8 loop P146, fn4 pp_prb_x bit 16384, the leader's): true while the placement holds a bulk swap whose slots are
     * already published (in transfer, each with its layer's event) but whose copies are not issued yet -- those events are not
     * recorded, so a wait on one now would order nothing. The run phase calls prb_flush_deferred() before it puts the first wait on
     * a weight in transfer (Ctx::resolve_weight), before the first op with a weight-table operand (ahead of the stager's copies for
     * it), before a pass is recorded or played, and at the end of every pass (Ctx::run_step): the copies are then gated on the
     * compute stream at that point -- behind the pass's token ops and its first layer's attention -- and every reader waits on its
     * own layer's event as for an undeferred swap. Called on the rank thread that drives this placement. false / 0: none. */
    enum { kPfrRead = 0, kPfrPassEnd = 1, kPfrOther = 2 };
    virtual bool prb_deferred() const { return false; }
    virtual int  prb_flush_deferred(int why) { (void)why; return 0; }

    /* Lever LRL (tp8 loop P163 (e), fn4 pp_prb_x + 33554432, the leader's; core/place/prb_pie.h): true while the placement holds a
     * rolled leave armed for the pass this rank is issuing. The run phase calls lrl_at_op(h) before op h's tables are resolved
     * (Ctx::issue): the placement fires every part whose op is <= h (a prompt_swap gated behind what the rank issued so far) and
     * returns 1 when it changed the residency table (then sync_residency before the op), 0 when it did nothing, < 0 on an error.
     * Called on the rank thread that drives this placement. false / 0: none. */
    virtual bool    lrl_armed() const { return false; }
    virtual int64_t lrl_next_op() const { return -1; }   /* the next part's op (fires at the first op h >= it); -1: none */
    virtual int     lrl_at_op(rad_op h) { (void)h; return 0; }
};

}  /* namespace rad */
