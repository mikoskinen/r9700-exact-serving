/* engine_priv.h -- shared by the Engine's translation units only.
 *
 * `Engine` is one class split across several files by phase, which share little: bring-up runs
 * once and touches every subsystem, the step loop runs constantly and touches a few, the drafters
 * are extra passes, and the probe is debug-only. The public surface in engine.h is unchanged.
 *
 * `Engine::Rank` is defined here, not in engine.h, because it names every subsystem's concrete
 * type; engine.h is included by main.cpp and the tools, which then need only a forward
 * declaration.
 */
#pragma once
#include "engine.h"

#include "mem/pools.h"
#include "net/node_link.h"
#include "mem/kv.h"
#include "mem/prefix.h"
#include "mem/kvtier.h"
#include "runtime/tierexec.h"
#include "kvram/exec.h"
#include "build/rad_build.h"
#include "lora/declare.h"
#include "place/heat.h"
#include "place/planner.h"
#include "place/mover.h"
#include "place/stager.h"
#include "place/xstats.h"
#include "place/misslog.h"
#include "runtime/ctx.h"
#include "sample/sampler.h"
#include "sched/advance.h"

namespace rad {

/* ================================================================== per-rank state */
/* One tensor-parallel rank's state; see Engine::ranks_. */
struct Engine::Rank {
    int       index = 0;
    int       device = 0;
    Program   program;          /* declare runs once per rank: dimensions are already divided */
    /* Runtime LoRA: this rank's sites (core/lora/lora.h), the loader's map from an adapter's
     * modules to this rank's slot bytes. Empty with LoRA off. */
    std::vector<lora::Site> lora_sites;
    Plan      plan;
    Pools     pools;
    Mover     mover;
    /* The policy half of tiered placement, bound to the plan at bring-up and off unless the plan
     * is dynamic. `heat_seen[l]` is the last step whose layer-l histogram was credited: a
     * histogram stays in its bank until the next report overwrites it, and must not be counted
     * twice. */
    HeatEngine       heat;
    std::vector<int> heat_seen;
    /* tp8 loop D176 (the miss log only): rows of a split pass credited to the miss log after the layer had credited a newer step */
    uint64_t missl_late = 0;
    /* tp8 loop D181 (lever FSK): late split-pass rows of big steps fed to the stager's routing record (lever SA's pick) */
    uint64_t fsk_noted = 0;
    /* One sweep's histograms, found before any is credited; kept so a sweep allocates nothing. */
    struct HeatRow { int layer; int bank; const int32_t* h; };
    std::vector<HeatRow> heat_rows;
    /* Credited histograms, and layer sweeps that found nothing new. A histogram is skipped
     * either because its copy has not landed (the host ran ahead and the sample was lost) or
     * because its bank holds an already-credited step (the layer did not route). Counting these
     * apart keeps a placement engine starved of evidence from looking like idle layers. */
    uint64_t heat_credited = 0, heat_idle = 0;
    /* The rows of each trunk step this rank issued, by step number modulo the ring, for the share
     * a histogram of that step is credited at (HeatParams::prefill_share). Written at issue and
     * read by the drain a step or more later, both on this rank's thread. Larger than the route
     * ring's banks, so a landed histogram's step is still here. */
    struct HeatStepRows { int step = -1; int64_t n_tok = 0, n_tok_decode = 0; };
    static constexpr int kHeatStepRing = 256;
    std::vector<HeatStepRows> heat_steps;
    /* Trunk steps in a row whose pass the prefill stager did not arm (Engine::tiering_dispatch). */
    int unstaged_steps = 0;
    /* Lever PRB (PREFILL TEAM 1126): the body units this rank promoted for the prompt in flight (dropped at exit) and the
     * victims they displaced (restored at exit); both empty while PRB is off. */
    std::vector<int32_t> prb_in, prb_out;
    /* Lever TFL (tp8 loop P134): the tail units PEL's leave filled in and the body units it dropped for them (swapped back
     * behind the prompt's last tail); both empty otherwise. */
    std::vector<int32_t> tfl_in, tfl_out;
    /* Lever LRL (tp8 loop P163 (e)): TFL's picks made at the last head's release for the rolled leave's parts (the fill units, the
     * body units dropped for them); PEL's leave behind the head adds the ones that moved to tfl_in / tfl_out and clears both. */
    std::vector<int32_t> lrl_fin, lrl_fout;
    /* Lever CBL (tp8 loop P172): a mark on the compute stream behind this rank's last band tail (lent again only once it passed) */
    RadEvent bw_ev = nullptr;
    bool     bw_ev_live = false;
    /* prefill15 lever PBS (RADIANCE_PP_PRB_STREAM_MIB): the body units this rank's PRB entry left pooled on purpose (1 = left), so the
     * top-ups (FPIE / PIE's adopt, PTU) do not bring them in; cleared at the next entry. */
    std::vector<char> pbs_left;
    /* Lever IFL's quantity (tp8 loop R114, log only, every mode): the arena lent-slot fills this rank's dispatches issued behind
     * passes while lever PRB held the body (units, bytes; reset at each entry, read at LEAVE with the ranks parked). */
    int64_t ifl_fills = 0, ifl_fill_bytes = 0;
    /* prefill15 T2 (RADIANCE_PP_PRB_WINDOW): this rank's swap windows, oldest first (Engine::prbw_note adds, the rank thread fills
     * passes and prints), the pass / wait mark events (rank thread), the window the pass in flight belongs to. */
    std::mutex prbw_mu;
    std::deque<PrbWin> prbw;
    std::vector<RadEvent> prbw_pool;
    uint64_t prbw_cur = 0;
    KVManager kv;
    PrefixCache prefix;
    /* Idle session tiers (spec 7.3). Rank 0 owns the policy and session index, since a
     * conversation is not sharded; the transfer is per rank, since each holds its own shard of
     * every KV block. Both are inert unless --prefix-cache-mib sizes the host tier. */
    IdleTiers tiers;
    TierExec  tierx;
    /* KVRAM (core/kvram): this rank's host-backed groups -- the residency records applied on its stream. */
    KvramExec kvx;
    /* The activation arena's smaller levels, smallest step first (Engine::probe_arena_levels). */
    std::vector<ArenaLevel> arena_levels;
    /* Per Ctx level (0 is the full plan): the bytes at the top of this rank's arena that level
     * leaves to the expert slab. */
    std::vector<int64_t>    arena_lent;
    /* Lever RKL (tp8 loop P162, prb_pie.h rkl_ring_lend): the bytes at the arena's top a full-plan pass keeps lent when the stager would
     * stage nothing in it -- the ring region above the full plan's buffers and the guard; 0 without a ring or levels. */
    int64_t                 arena_lent_ring = 0;
    /* Where the prefill stager's ring is at the span's shared level, from the arena's base; -1
     * without that level. */
    int64_t                 arena_low_off = -1;
    /* Lever SA (ds41-sahb, fn4 stage_short): the ring's place at the span's shared level whether or not that level
     * keeps it (RADIANCE_STAGE_SPAN=0 lends it), -1 without the level; per Ctx level, the loan a stage_short step
     * keeps (below the place at the span's shared level, arena_lent elsewhere); the loan bytes stage_short steps took
     * back beyond their level's (cumulative). */
    int64_t                 arena_sa_off = -1;
    std::vector<int64_t>    arena_lent_sa;
    /* tp8 loop D173 (lever BRL, a pipeline leader's RADIANCE_PP_ARENA_RUNGS_HIGH rungs): per Ctx level, the prefill stager's place
     * at that rung (from the arena's base; -1 at every other level and at a rung whose place does not fit below the full plan's ring) */
    std::vector<int64_t>    arena_brl_off;
    int64_t                 sa_recall_bytes = 0;
    /* Prefill stager (core/place/stager.h): copies the next routed layer's pooled experts into the
     * top of this rank's arena while a full-plan step runs the layer before. */
    PrefillStager stager;
    /* File stager (core/place/stager.h): reads a routed layer's file-tier experts from the
     * container into one of the mover's two file buffers before the layer's first expert op, on
     * every pass. With both stagers in use, the chain hands each the passes it armed for. */
    FileStager  fstager;
    StagerChain stagers;
    Ctx       ctx;
    Sampler   sampler;          /* one per rank: each samples its own vocab shard (spec §9) */
    /* Scored rows' logits (Request::token_scores), this rank's vocabulary shard, copied into pinned
     * memory ahead of the sampler. Grown to the most rows a step has scored. */
    float*    score_host = nullptr;
    int64_t   score_rows_cap = 0;
    rad_buf   tok_buf = 0;      /* where the chain writes the sampled ids */
    /* The card's step state (sched/advance.h): one StepSlot per scheduler slot, and the sorted
     * end-of-generation ids acceptance stops at. Every rank keeps its own and computes the same
     * values from the same sampled ids. */
    StepSlot* step_slots = nullptr;
    int32_t*  eog = nullptr;
    int32_t   n_eog = 0;
};

/* The tiers' work in flight (Engine::tier_tick): one copy batch per rank's transfer stream at a
 * time. Each rank's result is kept until all ranks have one, so a landed rank is not polled again
 * and a failure is not lost. */
struct TierPump {
    std::vector<TierJob> copy;
    std::vector<int>     copy_st;    /* per rank: 0 in flight, 1 landed, negative failed */
    int64_t              max_copy = 0;
    int                  slow_budget = 0;   /* capacity drops one plan may make */
};

/* The buffer probe (engine_probe.cpp): the buffers RADIANCE_DUMP_BUF names, at -vv only. The step
 * loop dumps after a trunk step, and each drafter after its own passes, since a drafter's buffers
 * still hold the previous step's values when the step loop dumps. */
void dump_buffers(Ctx& ctx, int step, const char* phase = "");

}  /* namespace rad */
