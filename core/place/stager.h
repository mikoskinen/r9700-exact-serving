/* stager.h -- the prefill stager: routed layers' non-resident experts copied onto the card ahead
 * of the layers that read them.
 *
 * ---- why prefill needs it ---------------------------------------------------------------------
 *
 * An expert the slab has no room for lives in the pinned host pool, and a GEMM that routes to it
 * reads it across the link in place (Site::DeviceZeroCopy). That suits decode, which reads a few
 * experts per step from the host. A prefill chunk routes to nearly every expert of every layer, so
 * each layer's whole pooled part (~85 MB per card on Qwen3.8-Flash-Next) crosses the link inside
 * its two GEMMs, on the critical path, while the rest of the layer leaves the link idle. With
 * r4d_selftest --perfmoe, a 2048-token gate_up GEMM takes 1.53 ms with every expert on the card
 * and 4.34 ms with the coldest 13% in host memory.
 *
 * So for large enough steps the stager copies the pooled experts of the layers ahead into a VRAM
 * ring while earlier layers run, publishes the copies for each layer's ops, and publishes the host
 * addresses again once those ops are issued. The bytes are the same, so output is bit-identical.
 *
 * ---- the region --------------------------------------------------------------------------------
 *
 * One region, two layers' share of the experts the budget leaves off the card, at the top of the
 * activation arena (Program::arena_stage_off, sized by vram_budget_resolve). A step smaller than
 * the arena's full plan lends that top to the expert slab, so the region belongs to the stager
 * only in full-plan steps (the ones worth staging for). The scheduler says which, per pass
 * (set_ring).
 *
 * Under --prefill-span the ring has a second place. The full plan is sized for a spanned step,
 * and a step of one interval (a chunk that shares its step, a short prompt) runs at the level of
 * that size (Engine::probe_arena_levels). That level keeps the ring right above its own buffers,
 * so everything over it, the span's extra rows included, is lent to the slab while such steps
 * run, and the step is still staged. A pass whose ring is in the other place than the last one's
 * moves it first (rebase).
 *
 * ---- why a ring, not two buffers ---------------------------------------------------------------
 *
 * Layers leave unequal parts off the card: at depth, with the KV cache's loan taken back, the last
 * third of a Qwen3.8-Flash-Next stack pools about twice the median layer. With two fixed buffers,
 * a light layer's copy finishes early and the engine idles, and a heavy layer's copy delays every
 * layer after it. The ring packs each layer at its own size, so copies run ahead through light
 * layers and heavy ones start early. A layer staged beyond the next one takes at most half the
 * ring, so the next layer always has the room two buffers would give it.
 *
 * ---- order and safety --------------------------------------------------------------------------
 *
 *   the pass's first op     stage the first routed layer the pass issues, and the ones after it
 *                           as far as the pace and the ring allow
 *   a layer's first op      wait on its copies; publish the host addresses of earlier layers
 *                           again; stage further layers into the freed room
 *   a layer's last op       record "free" behind it on the op's stream
 *   the pass's end          the same for anything still staged; and, when the next step continues
 *                           a prompt, stage the first layers of its trunk pass
 *
 * A layer's place in the ring is counted in bytes handed out since bring-up, so a copy finds the
 * places it overwrites from the count alone. Before a copy is issued, the mover's stream waits on
 * the "free" event of every earlier place it laps (recorded behind that place's last reader, in
 * this pass or an earlier one). The layer's ops wait on the copies' event through one stream wait
 * before its first op: copies are published settled (see Mover::stage_units), and only the
 * layer's own ops resolve them.
 *
 * ---- how far ahead -----------------------------------------------------------------------------
 *
 * A layer's copies are released once the compute stream reaches the MoE of the layer kLead before
 * it (an event recorded at that layer's first op), not as soon as the ring has room: copies that
 * land long before use slow the layers they overlap. On Qwen3.8-Flash-Next TP2, unpaced copies
 * cost a 26K-token prompt 0.6% and one layer ahead cost a 160K-token prompt 2.4% (its heavy late
 * layers waited); three ahead covered the late layers at the least cost to short prompts.
 *
 * ---- the next step's first layers --------------------------------------------------------------
 *
 * A step carrying a prompt chunk is issued only after the previous step is read back, so its first
 * layer would otherwise wait for all its own copies. When the next step continues a prompt
 * (set_next_prefill), this pass's end stages the next trunk pass's first layers, paced on this
 * pass's last layers as if the passes were one, and publishes them at once. The next trunk pass
 * adopts them when armed; an unarmed trunk pass publishes their host addresses again in
 * begin_pass, which the run phase calls before updating the weight tables. A draft pass in
 * between reads none of the trunk's layers and leaves them.
 *
 * ---- trunk only --------------------------------------------------------------------------------
 *
 * A draft head's routed layer is not staged. The head runs in its own passes; over a prefill chunk
 * (the history pass) it needs its experts only on a prompt's last chunk, for the few rows that
 * draft, so its pooled experts are read in place as at decode. The head's layer is numbered past
 * the trunk's (RadModelMeta::n_layers) and left out at bring-up; a draft pass is never armed.
 */
#pragma once
#include "../runtime/stager.h"
#include "mover.h"
#include "planner.h"

#include <climits>
#include <deque>
#include <map>
#include <string>
#include <vector>

namespace rad {

/* Lever SA's arming rule (ds41-sahb, fn4 stage_short; Engine::arena_step): a step arms the prefill stager at lever
 * SA's place when the switch is on (N = stage_short > 0) and the engine set the place up on every rank (capable), the
 * step is no encoder pass and carries prefill rows, has at least N tokens, and runs at the span's shared level (not
 * the full plan: level 0 has its own ring), where RADIANCE_STAGE_MIXED allows a pass with decode rows (mixed_ok). The
 * stager's own size rule (begin_pass: at least min_rows tokens) still applies. */
inline bool sahb_arms(int stage_short, bool capable, bool enc, bool has_prefill, int64_t n_tok, int level,
                      int64_t level_rows, int64_t span_rows, bool mixed_ok) {
    return stage_short > 0 && capable && !enc && has_prefill && n_tok >= (int64_t)stage_short && level != 0 &&
           span_rows > 0 && level_rows == span_rows && mixed_ok;
}

/* Lever PHS's release rules (tp8 loop D179, DECODE round 145; Engine::phs_step, pure): a step's release may pre-stage a BGH-held
 * newcomer's head only when lever SA can arm (stage_short > 0, its place set up on every rank: capable), the step is no encoder pass,
 * runs at a level other than the full plan whose rows are at most the span's shared level's (its buffers stay below lever SA's place),
 * arms no stager itself, and no rank's stager holds early layers or FSA places (busy); and the held newcomer's rows are ones lever SA
 * would arm alone (stage_short .. the span's rows). */
inline bool phs_step_ok(int stage_short, bool capable, bool enc, int level, int64_t level_rows, int64_t span_rows, bool step_arms,
                        bool busy) {
    return stage_short > 0 && capable && !enc && level != 0 && span_rows > 0 && level_rows <= span_rows && !step_arms && !busy;
}
inline bool phs_rows_ok(int stage_short, int64_t span_rows, int64_t rows) {
    return stage_short > 0 && rows >= (int64_t)stage_short && rows <= span_rows;
}

/* Lever SP (ds41-int9, fn4 stage_full_min; Engine::arena_step): whether a full-plan step (arena level 0: on DeepSeek-V4.1
 * at --prefill-span 2 a LONE step of 2113 .. 4160 rows -- a new turn's tail, a lone short prompt, a long prompt's spanned
 * chunk) is left UNARMED, its pooled experts read in place by the grouped GEMMs (in-kernel streaming) as at every other
 * level. Only with the switch on (N = stage_full_min > 0), for a step that is no encoder pass, at the full plan, with
 * fewer than N tokens. 0, every level but the full plan, and every full-plan step of at least N tokens: today's rule (the
 * full plan's ring, the stager's own size rule in begin_pass). Placement only: which address a GEMM reads, never its bytes. */
inline bool sp_full_streams(int stage_full_min, bool enc, int64_t n_tok, int level) {
    return stage_full_min > 0 && !enc && level == 0 && n_tok < (int64_t)stage_full_min;
}

/* One routed layer a stager serves: its units and the span of ops that read them. */
struct StagedLayer {
    int32_t              layer = -1;
    std::vector<int32_t> units;
    int32_t              first_op = -1, last_op = -1;
};

class PrefillStager final : public OpStager {
public:
    ~PrefillStager() override;

    /* Binds the routed layers of `plan` and the ops that read them, with `bytes` of device memory
     * at `region` as the ring -- or at `low`, the ring's place under the span's shared level, when
     * there is one (null otherwise). `min_rows` is the smallest pass it arms for. Leaves enabled()
     * false when no routed layer has a pooled unit to stage. */
    int init(const Program& prog, const Plan& plan, Mover* mover, char* region, char* low,
             int64_t bytes, int64_t min_rows);

    /* Per pass, before release: where the ring is for the step -- the region at the full plan,
     * `low` at the span's shared level -- or null when the step's level lends both. */
    void set_ring(char* base) { want_ = base; }
    char* want() const { return want_; }   /* tp8 loop D157 / D158: what set_ring asked for this pass (the fault marks' line) */
    /* The ring's two places: at the full plan, and at the span's shared level (the same one when
     * there is no such level). */
    char*   ring_full() const { return region_; }
    char*   ring_low() const { return low_; }
    /* Per step, before release: whether the next step continues a prompt in a pass this stager
     * arms for, so this step's trunk pass stages that pass's first layers. */
    void set_next_prefill(bool more) { next_prefill_ = more; }

    /* ---- lever EKP (tp8 loop D148, DECODE round 120): the early layers KEPT across unarmed passes ----------------
     *
     * Today an unarmed trunk pass (every decode pass) withdraws the early layers a pass's end staged: their units go
     * home and the copies are dropped. On the pair's leader every BG newcomer's tail stages the next prompt pass's
     * first layers and a decode lane's head comes next, so the copies are always dropped and the next BG head copies
     * the same layers again (MXFP4 START 39: 64 of 64 tails, 0.58 GiB a rank each, 0 adopted). With `mode` 1 an
     * unarmed pass publishes the early units home (so nothing it issues reads the copies) but keeps the copies in the
     * ring; the next armed pass at the same ring publishes them at the copies again in begin_pass (before its tables
     * are written, as today's kept layers are) and adopts them at its first op if it starts at the first routed layer
     * (else withdraws them, as today). The ring must not be lent meanwhile: drop_early() before any loan of the region
     * grows (Engine::arena_tick). Placement only: an armed pass reads the pool's bytes from copies, as it would from
     * its own. 0 (default): today's rule exactly. Mode 2 = 1 + an armed pass whose first routed layer comes after the
     * early ones (a pipeline leader's tail part) keeps them too, published home, and stages no early layers of its own at
     * its end (the kept ones are the next pass's first layers). Per step, before release, like set_next_prefill. */
    void set_keep_early(int mode) { keep_early_ = mode == 1 || mode == 2 ? mode : 0; }
    int  keep_early() const { return keep_early_; }
    /* Withdraws kept early layers (none: nothing); counted as dropped for the loan. Rank thread parked. */
    void drop_early();
    bool has_early() const { return n_early_ > 0; }
    /* Lever EKP's counters (cumulative, every mode): early staging made (passes / layers / bytes), adopted by an
     * armed pass (passes / layers), kept across an unarmed pass (passes), withdrawn by an unarmed pass (mode 0), by
     * an armed pass not starting at the first routed layer, by a ring move, by drop_early. */
    struct EarlyStats {
        int64_t made = 0, made_layers = 0, made_bytes = 0, adopted = 0, adopted_layers = 0, kept = 0, kept_armed = 0;
        int64_t drop_unarmed = 0, drop_armed = 0, drop_rebase = 0, drop_loan = 0;
    };
    const EarlyStats& early_stats() const { return es_; }
    /* One line of EarlyStats (log only), on `rank`. */
    std::string early_text(int rank) const;
    /* ---- lever PHS (tp8 loop D179, DECODE round 145): a held newcomer's head PRE-STAGED -----------------------------
     *
     * On the pipeline leader BGH holds a BG lane's one whole newcomer up to H x 100 ms for company while the decode lanes run;
     * the pass that ends the hold is the newcomer's head (alone or with the company), copy-bound (milestone 7's c16 heads: 166-215 ms,
     * 141-169 ms of copy lists at ~17 GB/s). prestage_early(place, s, pick, layer_end), called by the engine between passes with
     * every rank thread parked and the arena's loan already below `place` (lever SA's place): the ring moves to `place` (its first
     * copy waits for the compute work queued on `s` so far, which may have used the memory: a rung's or the full plan's buffers;
     * every place in the ring is retired between passes), and the first routed layers before `layer_end` are staged there with lever
     * SA's pick (`pick` 0: every pooled unit; K: the units one of the last K recorded steps routed) as a pass's first op stages them
     * (the first layer up to its need, every later one whole and within half the ring), ungated (on the transfer stream behind the
     * decode passes queued so far) -- and published home at once (EKP's hide), so nothing a pass before the head issues reads them.
     * They are then EKP's early layers under mode 2's rule whatever keep_early() says: kept across unarmed passes and across an armed
     * pass that starts past them (the other BG lane's tail part), adopted by the next armed pass at the same ring that starts at the
     * first routed layer (the held newcomer's head when it arms at lever SA's place), withdrawn by a ring move (a head that arms at a
     * BRL rung or the full plan), drop_early (a loan growth) or drop_early_wait (a pass whose buffers reach the place). Placement only:
     * an armed pass reads the pool's bytes from copies; no pass reads a copy before its own first op waited on it. Nothing (returns
     * RAD_OK, *layers 0) when the stager is disabled, armed, holds early layers or held places, or no layer has room / a pooled unit. */
    int  prestage_early(char* place, RadStream s, int pick, int32_t layer_end, int32_t* layers);
    /* Whether the early layers now in the ring are PHS's. */
    bool phs() const { return phs_ && n_early_ > 0; }
    /* The early layers leave (none: nothing), `s` first waiting on their copies (a pass whose buffers reach them). Rank thread parked. */
    void drop_early_wait(RadStream s);
    /* PHS's counters (cumulative): pre-stagings made (layers, bytes), tries that staged nothing; the pre-staged layers' ends --
     * adopted by an armed pass (passes / layers), kept across an unarmed pass / an armed pass past them, withdrawn by an armed pass not
     * at the first routed layer, a ring move, a loan growth (drop_early), a pass's level (drop_early_wait). */
    struct PhsStats {
        int64_t made = 0, layers = 0, bytes = 0, none = 0, adopted = 0, adopted_layers = 0, kept = 0, kept_armed = 0;
        int64_t drop_armed = 0, drop_rebase = 0, drop_loan = 0, drop_level = 0;
    };
    const PhsStats& phs_stats() const { return ps_; }
    std::string phs_text(int rank) const;
    /* ---- lever FSA (tp8 loop D154, DECODE round 124): a split pass's segments, one walk ----------------------------
     *
     * A pipeline follower runs a BG newcomer's body (a lone prefill pass of >= RADIANCE_PP_SEG_ROWS rows) in layer segments,
     * each its own trunk pass (Ctx::run_step), with other lanes' decode passes between them (tp8 dev M4). Today such a pass
     * is never armed: its pooled experts are read in place, layer by layer, while the decode passes between leave the link
     * idle. With set_cont(id, more) before each armed segment of split pass `id` (> 0; `more`: segments follow), the
     * segments share one walk: a segment's end retires the layers it read (behind its last op, as end_pass does) and HIDES
     * the places of the layers it staged ahead -- their units published at their pool slots, the copies kept in the ring
     * and still landing (EKP's hide) -- with the walk's position and pace gates kept; an unarmed pass meanwhile (a decode
     * pass between the segments) neither reads nor withdraws them; the next armed segment of the same `id` at the same ring
     * publishes them at their copies again (republish_staged: a unit the slab took meanwhile keeps its slab address) before
     * its tables are written, and its layers' first ops wait on their copies as always. So the copies of the next segment's
     * layers cross the link while the passes between run. Any other armed pass, a ring move, drop_held (a pass whose level's
     * buffers reach the ring: its compute stream waits on the copies first) or a loan of the region (Engine::arena_tick)
     * withdraws the held places; the last segment (more false) retires everything as end_pass does today. id 0 (the
     * default, and every pass the engine does not split under the switch): today's rule exactly. Placement only: a layer's
     * GEMMs read the pool's bytes from a copy or in place. Not combined with EKP's early layers (the follower has none). */
    /* With id > 0 the pass arms below min_rows() too: the engine set its ring where no level of the pass lends it. */
    void set_cont(int64_t id, bool more) { cont_id_next_ = id > 0 ? id : 0; cont_more_next_ = id > 0 && more; }
    /* tp8 loop D157 (lever FSA's fixes, DECODE round 126), per pass before release beside set_cont: a set_cont segment's
     * first model layer, so its walk starts at the first routed layer from there whatever op the segment issues first
     * (START 65's follower: every segment after the first staged 0 layers -- its walk never found its own first layer, so
     * the pace gates of an unstarted walk held every layer back). INT32_MIN (default, and every pass without set_cont):
     * the first op's own layer, as today. */
    void set_seg_first(int32_t layer) { seg_first_next_ = layer; }
    /* tp8 loop D157: `place` (ring_low() / ring_full()) was written by a pass that did not arm the stager there -- an
     * unarmed pass whose level's buffers reach that place (the follower's MIXED or FEL full-plan pass under lever FSA). No
     * ring move orders the next copies there behind that pass's compute, so the next armed pass at that place moves the
     * ring as a ring move does (rebase: its first copies wait for the compute work queued so far, held places leave). Only
     * the place the ring is at now is noted (a ring elsewhere moves anyway). Rank thread parked. */
    void note_written(char* place) { if (place && place == base_) stale_ = true; }
    bool place_stale() const { return stale_; }
    bool has_held() const { return held_id_ > 0; }
    /* Withdraws held places (none: nothing). With `s`, `s` first waits on each held place's copies (the caller's pass may
     * write the ring's memory); without, the caller orders every writer of the region behind them (a loan's fills queue
     * behind the copies on the mover's stream). Rank thread parked. */
    void drop_held(RadStream s, bool loan);
    /* Lever FSA's counters (cumulative): segments armed with set_cont; segment ends that held places (layers / units) and
     * the unarmed passes run while places were held; continuations that republished them (layers / units published at
     * copies again, units the slab had taken); held places withdrawn by another armed pass, a ring move, drop_held for a
     * pass's level, a loan of the region; held places never resumed whose layer the next segment had passed. */
    struct FsaStats {
        int64_t segs = 0, holds = 0, held_layers = 0, held_units = 0, unarmed_between = 0;
        int64_t resumed = 0, resumed_layers = 0, resumed_units = 0, slab_took = 0;
        int64_t drop_other = 0, drop_rebase = 0, drop_level = 0, drop_loan = 0, passed = 0;
        /* tp8 loop D157: armed passes whose ring moved in place behind a noted write (note_written); segments whose walk
         * started at set_seg_first's layer where the first op's own layer was another one (or none) */
        int64_t stale_moves = 0, seg_starts = 0;
    };
    const FsaStats& fsa_stats() const { return fs_; }
    /* One line of FsaStats (log only), on `rank`. */
    std::string fsa_text(int rank) const;

    /* Per step, before release (lever PSK design 2, Engine::psk_release): the first model layer the trunk pass issues no
     * op of. Its routed layers from there on are not staged, and the next pass's first layers are paced on the last ones
     * the pass runs. INT32_MAX (the default, and every pass the plugin does not plan): every layer, as before. */
    void set_layer_end(int32_t layer) { layer_end_ = layer; }
    /* Lever RKL (tp8 loop P162, prb_pie.h): the bytes an armed pass would copy into the ring for its routed layers before the layer
     * end set_layer_end gave (the mover's stage need of each such layer's units, at the residency now); 0 when none of them is pooled.
     * Read only. */
    int64_t need_before_end() const;
    /* Routed layers armed passes did not stage for a layer end below their last (cumulative; lever PSK's /stats). */
    int64_t layers_skipped() const { return skipped_; }

    /* ---- lever SA (ds41-sahb, fn4 stage_short / stage_pick) ------------------------------------------------------
     *
     * Per step, before release: whether the step is a stage_short step (the engine armed it at the span's shared
     * level, Engine::arena_step) and, for such a step, which pooled units its layers copy: `pick` 0 every pooled unit
     * of the layer (the full-plan rule), K >= 1 only the units one of the last K trunk passes of the stager's size
     * routed (note_routed). The others stay at their pool slots and are read in place, as in an unarmed pass. A
     * full-plan step (short false) copies every pooled unit unless lever SP's stage_full_pick says otherwise
     * (set_full). Which address a GEMM reads changes; its bytes do not (the copies are the pool's bytes), so the pick
     * is placement only. */
    void set_short(bool on, int pick) { short_next_ = on; pick_next_ = on && pick > 0 ? pick : 0; }
    /* The routing of one trunk layer of trunk step `step`, a pass of the stager's size (the engine passes only those:
     * at least min_rows() tokens): every unit of `layer` whose expert `counts` routes (count > 0) is stamped with
     * `step`. A step number above the last one recorded starts a new entry of the recent-steps ring. Rank thread. */
    /* + hit_k > 0 with push false (lever FSK, D181, log only): each routed unit still pooled is counted, and whether the pick of the
     * last hit_k recorded steps had it (its stamp before this row) -- the in-flight body's hit share of FSK's copies. */
    void note_routed(int32_t layer, const int32_t* counts, int32_t n_expert, int32_t step, bool push = true, int hit_k = 0);
    struct FskStats { int64_t routed = 0, hit = 0; };
    const FskStats& fsk_stats() const { return fk_; }
    /* tp8 loop D181 (lever FSK): with push false the units are stamped but `step` does not become a recorded step yet (a
     * follower's split body still in flight: its later layers keep the last bodies' pick); note_step records it (after its end). */
    void note_step(int32_t step) {
        if (step < 0 || (!recent_.empty() && step <= recent_.back())) return;
        recent_.push_back(step);
        while ((int)recent_.size() > kRecent) recent_.pop_front();
        ++sa_.big_steps;
    }
    /* Whether unit `u` (a routed unit of a staged layer) was routed by one of the last `k` recorded steps. */
    bool picked(int32_t u, int k) const;
    /* Counters (the engine's GET "sahb"): short (stage_short) passes armed, their layers / units / bytes copied, the
     * pooled units the pick kept and left in place; recorded steps; and, at every armed or stager-size pass, the
     * pooled units (and bytes) the last recorded step routed -- what the pass would stream in place unstaged. */
    struct SahbStats {
        int64_t short_steps = 0, short_layers = 0, short_units = 0, short_bytes = 0, pick_kept = 0, pick_dropped = 0;
        int64_t big_steps = 0, expect_units = 0, expect_bytes = 0, expect_sum_units = 0, expect_n = 0;
    };
    const SahbStats& sahb() const { return sa_; }

    /* ---- lever SP (ds41-int9, fn4 stage_full_min / stage_full_pick) ----------------------------------------------
     *
     * Per step, before release: whether the step runs at the full plan with the full plan's ring (`full`, the engine's
     * level 0 with a ring: Engine::arena_step) and, for such a step, which pooled units its layers copy -- `pick` 0
     * every pooled unit of the layer (today's full-plan rule), K >= 1 only the units one of the last K trunk passes of
     * the stager's size routed (note_routed, lever SA's stamps); the rest are read in place, as in an unarmed pass.
     * `streamed`: the engine left this full-plan step unarmed under stage_full_min (sp_full_streams; the ring is null),
     * counted at begin_pass when the stager's own rule would have armed it. A stage_short step (set_short) is never a
     * full one. Which address a GEMM reads changes; its bytes do not (the copies are the pool's bytes). */
    void set_full(bool full, int pick, bool streamed) {
        full_next_ = full;
        fpick_next_ = full && pick > 0 ? pick : 0;
        sp_stream_next_ = streamed;
    }
    /* Counters (the engine's GET "sp"), cumulative: full-plan trunk passes armed, their tokens, layers / units / bytes
     * copied (the whole full-plan staging, every pick), the pooled units a stage_full_pick pass kept and left in place,
     * and the full-plan trunk passes stage_full_min left unarmed (that the stager's size rule would have armed) with
     * their tokens. */
    struct SpStats {
        int64_t full_steps = 0, full_rows = 0, full_layers = 0, full_units = 0, full_bytes = 0;
        int64_t full_pick_kept = 0, full_pick_dropped = 0, stream_steps = 0, stream_rows = 0;
    };
    const SpStats& sp() const { return sp_; }

    /* ---- the stager line (tp8 loop R106, RADIANCE_STAGE_LINE=1; log only) -----------------------------------------
     *
     * Where an armed pass's time goes when its pooled experts cross the link (the release's MXFP4 experts at tp4 / tp8:
     * every routed layer leaves most of its experts in the host pool). set_line(rank), rank >= 0, turns it on for this
     * stager (the engine passes the rank's index when the variable is set; -1, the default, is off: no event is made or
     * recorded). Each armed pass then records card-local events: on the compute stream at its first op and at end_pass;
     * on the mover's stream around each staged layer's copy list (the stream reaching the list -> the list done, so the
     * gate and lap waits before it are not counted: the DMA's own time); and on the compute stream around its wait on a
     * layer's copies at the layer's first op (once per pass of rows). When every event of a pass has completed -- polled
     * at the next begin_pass and at line_flush, never waited on -- one line (line_last): the rows, the routed layers
     * staged and those past lever PSK's layer end, the bytes / copy lists / units read in place over the link (the mover's
     * deltas, the early layers staged at end_pass for the next pass included), the pass's card time, the copy lists'
     * summed card time and the link rate it gives, and the compute stream's summed wait at the layer starts (the layers
     * that waited > 0.05 ms, the longest and its layer). Which address a GEMM reads, what is copied and in which order:
     * unchanged -- the line adds event records only. */
    struct LineRec {
        int64_t pass = 0, rows = 0, layers = 0, past_end = 0, bytes = 0, copies = 0, overflow = 0;
        float   pass_ms = 0.0f, copy_ms = 0.0f, wait_ms = 0.0f, wait_max_ms = 0.0f;
        int32_t lists = 0, waits = 0, waited = 0, wait_max_layer = -1;
        bool    timed = false;   /* every elapsed read succeeded */
        /* tp8 loop R107 (lever SNY): the pass's device collectives that took the card's link hold / that fn4 stage_noyield left
         * without one (Ctx's issue path, stage_link_hold) */
        int32_t holds = 0, holds_free = 0;
    };
    void set_line(int rank) { line_rank_ = rank; }
    bool line_on() const { return line_rank_ >= 0; }
    /* The last line printed, the lines printed, and the passes the line lost (more than kLinePend open, or no event). */
    const LineRec& line_last() const { return line_last_; }
    int64_t line_lines() const { return line_lines_; }
    int64_t line_dropped() const { return line_drop_; }
    /* Prints every pass whose events have completed (begin_pass does this itself; tests, and a caller at a run's end). */
    void line_flush() { line_poll(); }
    /* The line's text for one record (host arithmetic, place_test). */
    static std::string line_text(int rank, const LineRec& r);

    bool    enabled() const { return !layers_.empty(); }
    int64_t ring_bytes() const { return ring_; }
    /* The smallest pass, in tokens, the stager arms for; smaller steps read pooled experts in
     * place. The scheduler keeps a held-back prefill chunk at or above it
     * (Scheduler::set_stage_rows). */
    int64_t min_rows() const { return min_rows_; }
    size_t  n_layers() const { return layers_.size(); }
    /* Whether the last trunk pass armed (copied its pooled experts through the ring). A draft
     * pass leaves it unchanged. */
    bool    staged() const { return staged_; }
    static constexpr int32_t lead() { return kLead; }

    bool begin_pass(const RadBatch* b) override;
    int  before_op(rad_op h, RadStream s, bool* resync) override;
    int  after_op(rad_op h, RadStream s) override;
    int  end_pass(RadStream s) override;
    /* tp8 loop R107 (lever SNY): counts an armed pass's collectives by link hold, cumulative and into the open line record */
    void note_link_hold(bool held) override;
    /* cumulative over armed passes: collectives that held the card's link, and that fn4 stage_noyield left without a hold */
    int64_t link_holds() const { return holds_; }
    int64_t link_holds_free() const { return holds_free_; }

private:
    int64_t holds_ = 0, holds_free_ = 0;   /* tp8 loop R107 (lever SNY) */
    using Layer = StagedLayer;
    std::vector<Layer>   layers_;      /* the routed layers, in first-op order */
    std::vector<int32_t> first_of_;    /* by op: the layer whose first op it is, or -1 */
    std::vector<int32_t> last_of_;     /* by op: the layer whose last op it is, or -1 */

    /* One layer's place in the ring. [beg, end) is in bytes handed out since bring-up; the region
     * offset is beg modulo its size, and a place never straddles the region's end. */
    struct Place {
        int32_t  li = -1;                      /* index into layers_ */
        int64_t  beg = 0, end = 0;
        RadEvent done = nullptr;               /* behind its copies, on the mover stream */
        RadEvent free = nullptr;               /* behind its last reader */
        bool     free_rec = false;
        /* Its last op has been issued at least once and `free` is recorded behind it. A step
         * longer than the MoE block's pass of rows issues a layer's ops once per pass, so the last
         * op can repeat: each repeat moves `free` behind itself, and the copies are published away
         * only at the next layer's first op. */
        bool     read = false;
        bool     retired = false;              /* its units are published at their pool slots */
        std::vector<int32_t> staged;
        /* Lever EKP: each staged unit's copy address (staged's order), and whether the units are published home
         * while the copies stay (an early layer kept across an unarmed pass). */
        std::vector<char*>   dst;
        bool     hidden = false;
    };
    /* More places than a two-share ring can hold at the smallest per-layer share; a full table
     * only stops copies running further ahead. */
    static constexpr int kPlaces = 16;
    Place    place_[kPlaces];
    std::deque<int32_t>  ring_order_;  /* places in the ring, oldest first; retired ones stay until lapped */
    std::vector<int32_t> spare_;       /* places not in the ring */

    Mover*   mover_ = nullptr;
    char*    region_ = nullptr;
    char*    low_ = nullptr;           /* the ring's place at the span's shared level, or null */
    char*    base_ = nullptr;          /* where the places in the ring are */
    char*    want_ = nullptr;          /* where this pass wants it (set_ring) */
    bool     rebase_ = false;          /* the pass moves the ring before its first copy */
    RadEvent moved_t_ = nullptr;       /* the move's two waits: behind the mover's stream, */
    RadEvent moved_c_ = nullptr;       /* and behind the compute stream */
    int64_t  ring_ = 0;
    int64_t  head_ = 0;                /* bytes handed out since bring-up */
    int64_t  min_rows_ = 0;

    /* The pace (see the file header): layer k's copies wait on the compute-stream event recorded
     * at the first op of layer k - kLead. A layer within kLead of the pass's first routed layer
     * goes at once. */
    static constexpr int32_t kLead = 3;
    static constexpr int kGates = 64;
    RadEvent gate_[kGates] = {};
    int32_t  gate_li_[kGates] = {};    /* the layer each gate was recorded at this pass, or -1 */
    int32_t  first_li_ = -1;           /* the pass's first routed layer */
    /* prefill15 lever PXS (RADIANCE_STAGE_FIRST_NOW=1; unset = off, every pass as before): a pass's FIRST layer with pooled units
     * is staged at once and ungated -- it may take the whole ring, as the next layer may -- instead of waiting for the run to reach the
     * MoE of the layer kLead before it. Only a pass whose first kLead routed layers have nothing to stage changes: the follower's last
     * pass, whose body layers are resident (lever PRB), stages its first cone layer during its X1 wait and body. */
    bool     pxs_ = false;
    bool     staged_any_ = false;          /* lever PXS: a layer of this pass was staged (or adopted) */

    bool     armed_ = false;
    /* armed_ as the last trunk pass's begin_pass set it; end_pass leaves it, since the engine
     * asks after the pass has ended. */
    bool     staged_ = false;
    bool     next_prefill_ = false;
    bool     first_op_ = false;        /* the pass has issued nothing yet */
    int32_t  next_ = 0;                /* the next layer to stage this pass */
    /* The next trunk pass's first layers, staged at this pass's end: layers [0, n_early_). */
    int32_t  n_early_ = 0;
    FskStats fk_;   /* lever FSK (tp8 loop D181): note_routed's hit counts (log only) */
    /* Lever EKP: set_keep_early's mode and the counters. */
    int      keep_early_ = 0;
    int32_t  kept_n_ = 0;              /* mode 2: the early layers an armed pass keeps across itself (restored at its end) */
    EarlyStats es_;
    /* Lever PHS: the early layers now in the ring are prestage_early's (cleared when they leave or are adopted), the counters, the
     * move's wait event. */
    bool     phs_ = false;
    PhsStats ps_;
    RadEvent phs_c_ = nullptr;
    void     hide_early();
    int64_t  early_bytes() const;
    /* Lever FSA: the next pass's set_cont, this pass's (taken at begin_pass), the split pass whose places are held (0:
     * none), whether this pass resumes it (begin_pass -> the first op), the counters. */
    int64_t  cont_id_next_ = 0, cont_id_ = 0, held_id_ = 0;
    bool     cont_more_next_ = false, cont_more_ = false, resume_ = false;
    /* tp8 loop D157: set_seg_first's next / this pass's layer (INT32_MIN none); note_written's mark on the ring's place */
    int32_t  seg_first_next_ = INT32_MIN, seg_first_ = INT32_MIN;
    bool     stale_ = false;
    FsaStats fs_;
    void     withdraw_held(int64_t* counter);

    /* Lever SA: the next pass's set_short, this pass's (taken at begin_pass), the stamps (by plan unit: the last
     * recorded step that routed it, -1 never), each layer's units by expert, the recent recorded steps (newest last). */
    bool short_next_ = false, short_ = false;
    int  pick_next_ = 0, pick_ = 0;
    std::vector<int32_t> stamp_;
    std::vector<int32_t> layer_ix_;                  /* model layer -> layers_ index, -1 none */
    std::vector<std::vector<int32_t>> by_expert_;    /* layers_ index -> expert -> unit, -1 none */
    static constexpr int kRecent = 64;
    std::deque<int32_t> recent_;
    SahbStats sa_;
    std::vector<int32_t> pick_buf_, one_;
    /* Lever SP: the next pass's set_full, this pass's (taken at begin_pass; pick_ then holds the full pick), the counters. */
    bool full_next_ = false, full_ = false, sp_stream_next_ = false;
    int  fpick_next_ = 0;
    SpStats sp_;
    void expect_now();
    /* Lever PSK design 2: set_layer_end's layer, and the routed layers (layers_ entries) the armed pass runs. */
    int32_t layer_end_ = INT32_MAX;
    int32_t lim_ = 0;
    int64_t skipped_ = 0;
    enum { kStaged, kNone, kLater };
    int  stage_ahead(int32_t cur, bool* resync);
    int  stage_layer(int32_t li, bool now, RadEvent gate, int* got);
    void withdraw_early();
    int  take(int64_t want, bool partial, int32_t* out);
    int  recycle_front();
    int  rebase(RadStream s);
    void retire(Place& p);

    /* The stager line (R106, see above): the open pass's record (the back of line_pend_ while line_open_), the passes
     * whose events have not all completed, the event pool. */
    struct LinePend {
        LineRec r;
        RadEvent p0 = nullptr, p1 = nullptr;
        std::vector<RadEvent> cp, wt;            /* pairs: a copy list's start / end, a layer start's wait start / end */
        std::vector<int32_t>  wt_layer;          /* by wait pair: the model layer */
        bool lost = false;                       /* an event could not be had */
        uint64_t b0 = 0, c0 = 0, o0 = 0, l0 = 0; /* the mover's staged bytes / copies / overflow / layers at begin_pass */
    };
    static constexpr size_t kLinePend = 8;
    static constexpr int64_t kLineEvents = 4096;
    int      line_rank_ = -1;
    bool     line_open_ = false;
    std::deque<LinePend> line_pend_;
    std::vector<RadEvent> line_free_;
    int64_t  line_made_ = 0, line_drop_ = 0, line_lines_ = 0, line_pass_ = 0;
    LineRec  line_last_;
    LinePend* line_cur() { return line_open_ && !line_pend_.empty() ? &line_pend_.back() : nullptr; }
    RadEvent line_ev();
    void     line_mark(std::vector<RadEvent>& v, RadStream s);   /* one event into v, recorded on s */
    void     line_close();
    void     line_poll();
    void     line_give(LinePend& p);
    int      end_pass_body(RadStream s);   /* end_pass's work, between the line's two marks */
};

/* ---- the file stager: routed layers read from the container -------------------------------------
 *
 * A routed unit on the file tier (--weights-disk-tier) has no address of its own, and a grouped
 * GEMM is handed every expert's pointer at issue. So on every pass, decode included, each routed
 * layer's file-tier units are read into one of the mover's two file buffers before the layer's
 * first expert op and published there, then published as null when the next routed layer starts.
 *
 * ---- which experts -------------------------------------------------------------------------------
 *
 * Only the experts the layer's rows route to are read. Their counts are known only once the
 * layer's router has run, so a layer is read at its own trigger, its first expert op: the counts
 * are copied back behind the router on the same stream (one drain of the stream), and a unit
 * counted zero is published at the mover's zero region instead of being read. The read cannot
 * start earlier: counts taken before the router are another layer's, or the last pass's, and a
 * truly routed expert they count zero would be computed from zeros. The card waits for every
 * read either way, so reading at the trigger costs what reading the next layer ahead behind the
 * same drain did.
 *
 * A layer the count source cannot give counts for (the first pass, before any report) is read
 * whole, and since that read needs no counts it goes ahead of time as before: at the pass's
 * first op for the first routed layer, at a layer's trigger for the next one, into the buffer
 * just released.
 *
 * So is every layer of a pass large enough that its rows route nearly every expert, kWholeRows
 * rows an expert on average by the model's expert count and top-k (whole_rows()). An exact read
 * takes the same bytes there, and each layer costs the card's work plus the drive's, since the
 * card idles behind the drain while the drive reads. A whole read needs no counts, so nothing
 * drains the stream, and the drive reads the next layer while the card computes the one before.
 * At 64 rows an expert, one routed an eighth as often as the average is left out of about one
 * pass in 3000, and read for nothing then. Smaller passes skip enough to pay for the drain: at
 * decode nearly every file-tier expert.
 *
 *   the pass's first op      read the first routed layer the pass issues, if it is read whole
 *   a layer's first op       release the layer before (record its buffer free on the stream,
 *                            publish null), read this layer unless read ahead, wait on its
 *                            copies, and read the next layer ahead if it is read whole -- its
 *                            copies queue behind the free event of the buffer it takes
 *   a repeat of that op      another slice of rows: read what its counts route that the earlier
 *                            slices' did not, and wait on those copies
 *   the pass's end           release whatever is still held
 *
 * A layer is released when the next one starts, not at its own last op: a routed block that slices
 * a large step into passes of `rows` tokens issues its expert ops once per slice, so a release at
 * the last op would leave the next slice reading null. Each slice routes its own rows, which is
 * why a repeat reads again.
 *
 * Every read that issued a copy is waited on, a hot-cache admission's or a pool deposit's as much
 * as a staged unit's: all are published settled, so the wait is the only thing between the GEMM
 * and the slot's previous bytes.
 *
 * The read blocks the issuing thread while the card runs what was issued before it; a reader
 * thread would gain little and add a second writer of the residency table.
 *
 * A layer is read ahead only when the pass will issue it (a bound learned per draft_pass from the
 * last pass of that kind), so a trunk pass does not read the MTP head's layer.
 *
 * ---- which units -------------------------------------------------------------------------------
 *
 * Under a dynamic plan the pool is a cache of the file tier: a deposit may relabel a pooled unit
 * back to the file tier (Mover::stage_file_units). A pooled unit the plan put in the pool is then
 * on the file tier too, so the stager covers every movable routed unit of a class with file-tier
 * units, not only the plan's file-tier ones, and tells the mover so (Mover::cover_file_units); a
 * trigger whose layer has nothing on the file tier skips the read and its drain. Where covering
 * them would interleave two layers' spans, only the plan's file-tier units are covered, and the
 * mover relabels none of the others. */
class FileStager final : public OpStager {
public:
    ~FileStager() override;

    /* Routing-aware reads: the engine binds a source of a layer's per-expert routing counts
     * (Ctx::route_counts_device). It returns the device pointer of `n_expert` i32 counts that the
     * layer's router rewrites every pass before the layer's first expert op, which is the
     * stager's trigger, or null when it has none (the layer has not reported yet) -- the stager
     * then reads the whole layer. Null `routes` reads whole layers. */
    using RouteCounts = const int32_t* (*)(void* ud, int32_t layer, int64_t* n_expert);

    /* Binds the routed layers with file-tier units and the ops that read them, over the mover's
     * two file buffers. Leaves enabled() false when no routed unit is on the file tier. Refuses a
     * plan whose routed file-tier layers are read by interleaved ops, since a file-tier unit has
     * no other address to fall back on. */
    int init(const Program& prog, const Plan& plan, Mover* mover,
             RouteCounts routes = nullptr, void* routes_ud = nullptr);

    bool    enabled() const { return !layers_.empty(); }
    size_t  n_layers() const { return layers_.size(); }
    int64_t buffer_bytes() const { return cap_; }
    /* Stream waits on the stager's copies so far, one per read that issued any. Tests read it. */
    int64_t waits() const { return waits_; }
    /* The smallest pass, in tokens, whose layers are read whole and ahead (see "which experts"),
     * or 0 when every pass is read exactly (no routing source, or the model's top-k unknown). */
    int64_t whole_rows() const { return whole_rows_; }
    static constexpr int64_t kWholeRows = 64;

    bool begin_pass(const RadBatch* b) override;
    int  before_op(rad_op h, RadStream s, bool* resync) override;
    int  end_pass(RadStream s) override;

private:
    using Layer = StagedLayer;
    int64_t              waits_ = 0;
    std::vector<Layer>   layers_;      /* the routed layers the stager covers, in first-op order */
    std::vector<int32_t> first_of_;    /* by op: the layer whose first op it is, or -1 */

    Mover*   mover_ = nullptr;
    char*    buf_[2] = { nullptr, nullptr };
    int64_t  cap_ = 0;
    RouteCounts routes_ = nullptr;     /* routing-aware reads; null reads whole layers */
    void*    routes_ud_ = nullptr;
    int32_t* scratch_ = nullptr;        /* pinned, for the trigger's blocking counts copy */
    int64_t  scratch_n_ = 0;
    /* Per buffer: what its layer's reads staged (nulled at release), skipped (likewise) and read
     * into hot-cache slots (whose publications outlive the buffer -- the slot is their address
     * until heat evicts one). */
    Mover::FileRead rd_[2];
    std::vector<int32_t> again_;        /* a repeat's candidates: the layer's skipped units */
    RadEvent done_[2] = { nullptr, nullptr };   /* behind a buffer's copies, on the mover stream */
    RadEvent free_[2] = { nullptr, nullptr };   /* behind the ops that read a buffer's layer */
    bool     free_rec_[2] = { false, false };
    bool     pending_[2] = { false, false };     /* copies no stream has waited on yet */
    int32_t  holds_[2] = { -1, -1 };             /* the layer a buffer holds, or -1 */
    int32_t  cur_ = -1;                          /* the layer whose ops are being issued */

    bool     armed_ = false;
    bool     first_op_ = false;
    int32_t  pass_kind_ = 0;
    int32_t  last_issued_ = -1;
    std::map<int32_t, int32_t> pass_last_;   /* by draft_pass: the last op such a pass issued */
    int64_t  whole_rows_ = 0;
    bool     whole_ = false;                 /* this pass reads every layer whole (whole_rows) */

    bool will_issue(int32_t li) const;
    /* Whether layer `li` is read with counts, at its own trigger; otherwise it is read whole,
     * and may be read ahead. */
    bool counted(int32_t li) const;
    /* The counts of the rows about to run, copied back behind the router on `s`, or null. */
    int  counts(int32_t li, RadStream s, const int32_t** ecnt, int32_t* n_expert);
    int  start(int32_t li, RadStream s, bool* resync);
    int  top_up(int32_t li, RadStream s, bool* resync);
    int  wait(int32_t b, RadStream s);
    int  finish(int32_t b, RadStream s);
};

/* Lever HLE (tp8 loop P150, PREFILL round 119; fn4 pp_prb_x + 65536 on a two-node pipeline's leader): the layer end a leader's
 * HEAD part gives its prefill stager. A plain head (no band, no reverse pass) issues ops of layers [0, cut_h) only; the rank's
 * tail layers [cut_t, L) run in a later pass, after the follower's X2. PSK's end (psk_end) is the PASS's: INT32_MAX for a pass
 * with cone rows (a cold prompt's last chunk, a newcomer), so the head's walk staged the tail's first routed layer(s) while the
 * head ran its last layers and end_pass retired them unread; the tail pass then stages them again (START 100 mx109-flh, the
 * leader's rank 0: every last head 0.86-0.92 GiB in 24-36 copies '0 past the layer end' + 107-129 units counted in place, its
 * layers 7-9 +17.5..+18.8 ms over the piece before; the tail pass's own 0.86-0.92 GiB). Placement only: how far the head's walk
 * copies, never which bytes an op reads. Off, a band / reverse pass or no cut: psk_end, today's. */
inline int32_t hle_head_layer_end(bool on, int32_t psk_end, int cut_h, int band, int rband) {
    if (!on || band != 0 || rband != 0 || cut_h < 0) return psk_end;
    return psk_end < (int32_t)cut_h ? psk_end : (int32_t)cut_h;
}

}  /* namespace rad */
