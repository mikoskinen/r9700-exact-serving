/* metrics.h -- the scheduler's snapshot for the server's /metrics endpoint (spec §14).
 *
 * Plain numbers only; each exporter (Prometheus, the live view) does its own formatting. Fixed
 * arrays, so a scrape allocates nothing and never contends with the step path for the allocator.
 */
#pragma once
#include "rad_core.h"

namespace rad {

enum { RAD_SCHED_MAX_KV_GROUPS = 16 };

struct SchedMetrics {
    int64_t step = 0;

    /* Queue state, instantaneous. */
    int64_t queue_depth = 0;         /* requests waiting, including preempted ones */
    int64_t running = 0;
    int64_t preempted_waiting = 0;   /* of queue_depth, how many are awaiting recompute */

    /* Cumulative counters. Monotonic, so a scraper can rate() them. */
    int64_t admitted = 0;
    int64_t finished = 0;
    int64_t failed = 0;
    int64_t cancelled = 0;
    int64_t preemptions = 0;
    /* --preempt-wait-ms fallback: waits that ended by evicting cache blocks and forcing a running
     * victim, not just by the pool freeing itself. */
    int64_t preempt_forced = 0;
    int64_t steps = 0;

    /* Steps by shape. `steps_mixed` counts steps carrying both a prefill chunk and decode rows.
     * `decode_rows_unspeculated` counts every decode row that took no draft, for any reason
     * (depth 0, a request that may not speculate, a drafter with nothing to propose). */
    int64_t steps_prefill = 0;
    int64_t steps_mixed = 0;
    int64_t steps_decode = 0;
    /* --prefill-interleave: decode-only steps the hold inserted, issued ahead or not; each kept a
     * ready chunk out. */
    int64_t steps_held = 0;
    int64_t decode_rows_unspeculated = 0;
    /* Steps whose forward pass was enqueued behind the previous step before it committed
     * (Scheduler::step_next). Every other step leaves the card idle during the host's commit and
     * staging. */
    int64_t steps_ahead = 0;
    /* Prefill chunks capped to leave room for decode rows or a waiting admission in the same
     * step (--busy-prefill-chunk). Zero under `off`. */
    int64_t prefill_chunks_capped = 0;

    /* Cumulative nanoseconds spent inside steps, total and for decode steps only. Wall time over
     * a step count is not a step time: it charges idle gaps between requests to steps and mixes
     * prefill with decode. `step_ns_decode / steps_decode` is the decode step time. Measured from
     * `step_start_`, the clock `decode_tps` uses, so no extra synchronisation (spec §16). */
    int64_t step_ns = 0;
    int64_t step_ns_decode = 0;

    /* The single-sequence decode floor and the most recent window, nanoseconds: both window means
     * of single-sequence decode steps (DecodeFloor), 0 until a gated window completes. A decode
     * step at more sequences is a different measurement and does not count. */
    int64_t step_ns_decode_best = 0;
    int64_t step_ns_decode_recent = 0;

    /* AGX-CLEAN-1203 (stepcls.h; fn4 step_cls 1, else every one stays 0): steps by CLASS, counted when a step closes
     * (step_finished), cumulative -- [kScDecClean] decode-only steps with no prefill-carrying step in flight at any point of their
     * time, [kScDecPf] decode-only steps that had one (a piece issued ahead inside them, or another lane's), [kScMixed], [kScPfLone]
     * prefill-only steps with no decode-carrying step in flight, [kScPfIn] prefill-only steps that shared their time with one
     * (issued ahead inside a decode step: timed from that issue). ns = the step's host time (step_ns's clock); rows_dec / seqs_dec
     * = its decode query rows / sequences, rows_pf = its prefill rows, tok = the tokens its commit emitted. xwait_ns / held_ns: a
     * two-node pipeline leader's cross-node wait and held time of its lanes' steps (engine_lanes.cpp), 0 elsewhere. */
    int64_t sc_steps[5] = {}, sc_ns[5] = {}, sc_rows_dec[5] = {}, sc_rows_pf[5] = {}, sc_seqs_dec[5] = {}, sc_tok[5] = {};
    int64_t sc_xwait_ns[5] = {}, sc_held_ns[5] = {};
    /* prefill-only steps that sampled no row (stepcls.h UNWAITED: their card time lands in the steps after them), a subset of
     * [kScPfLone] / [kScPfIn]: count, host ns, prefill rows */
    int64_t sc_pf_unwaited = 0, sc_pf_unwaited_ns = 0, sc_pf_unwaited_rows = 0;
    int32_t sc_on = 0;   /* live: fn4 step_cls as the scheduler last read it */

    /* Per KV group. `name` points into the Program, which outlives any scrape. */
    int n_kv_groups = 0;
    struct Group {
        const char* name = "";
        int64_t blocks_total = 0;
        int64_t blocks_free = 0;
        float   utilisation = 0.0f;   /* 1 - free/total */
        /* Tokens one block covers, 0 for a stateful group. */
        int64_t block_tokens = 0;
        /* A windowed group recycles blocks below the window, so its size bounds how far back a
         * sequence sees, not how much context fits. */
        bool    window = false;
        /* The group in bytes, the only unit that sums across groups: a stateful group has no
         * token axis, and paged groups share one, so summed tokens overcount. */
        int64_t bytes_total = 0;
        int64_t bytes_used = 0;
        /* Bytes the group was carved to address. bytes_total is what the card holds now; the
         * difference is the VRAM the elastic pool released behind unheld blocks. */
        int64_t bytes_carved = 0;
    } kv[RAD_SCHED_MAX_KV_GROUPS];
    /* KV streaming: the rings' depth over every streamed group, and the resolve's cumulative misses
     * and bytes copied in from the host mirrors. Zero when nothing streams. */
    int64_t kv_resident_blocks = 0;
    int64_t kv_stream_misses = 0;
    int64_t kv_stream_bytes_in = 0;

    /* Prefix caching (§7.3). Attention and linear are reported separately because they hit at
     * different granularities. */
    int64_t prompt_tokens = 0;
    int64_t attn_cached_tokens = 0;
    int64_t linear_cached_tokens = 0;
    float   attn_hit_rate = 0.0f;
    /* Cumulative, from the prefix cache. Rising evictions under a steady workload mean the pool
     * cannot hold the working set. */
    int64_t prefix_evictions = 0;
    int64_t prefix_ckpt_evictions = 0;
    /* prefix_ckpt_evictions by reason (retention policy, least recently used of a full store),
     * and reservations that went without a snapshot. */
    int64_t prefix_ckpt_retired = 0, prefix_ckpt_lru = 0, prefix_ckpt_refused = 0;
    int64_t prefix_expired = 0, prefix_ckpt_expired = 0;   /* --prefix-cache-ttl */
    int64_t prefix_released = 0, prefix_ckpt_released = 0; /* DELETE /sessions */
    /* Admissions whose attention hit was cut to nothing: no snapshot at or below it (recurrent
     * state or a window snapshot), a windowed trunk group no window snapshot covers, or blocks
     * that could not be adopted. `hit_cut_resumed_below` counts those that resumed at a
     * snapshot more than one checkpoint interval below the hit: the previous reply was longer
     * than an interval (decode writes no snapshot), the retention policy kept nothing nearer, or
     * a restore was cut (prefix_restore_cuts). `hit_cut_tokens` is the checkpoint shortfall:
     * prompt tokens the attention cache held and the admission computed again, because the hit
     * resumed at a snapshot below it or was cut to nothing. */
    int64_t hit_cut_no_snapshot = 0, hit_cut_window = 0, hit_cut_adopt = 0;
    /* PREFIX-NM: hits refused under RADIANCE_KV_NVME_NOMIRROR because an adopted block has no
     * row in the tier and no extent in the store (the store-backed prefix tier is not built).
     * The request re-prefilled them; also counted in hit_cut_tokens. */
    int64_t hit_cut_nomirror = 0;
    /* S4-PFX: hits whose prefix was cut at the first block the store does not back under NOMIRROR
     * (RADIANCE_KV_NVME_PREFIX_TIER, default on). The blocks the store backs are adopted and the rest
     * is recomputed; the one line a start prints names the first cut. Also counted in hit_cut_tokens. */
    int64_t hit_cut_tier = 0;
    int64_t hit_cut_resumed_below = 0;
    int64_t hit_cut_tokens = 0;
    /* Restores from the host tier the pool could not hold whole, even after giving up the VRAM
     * copies of other conversations, counted once per admission (RestoreResult::Cut). */
    int64_t prefix_restore_cuts = 0;
    /* Tokens of context held only by the cache, i.e. what eviction would free. Excludes blocks
     * shared with a running sequence. Same token axis as the paged groups, so comparable with
     * kv_tokens_used. */
    int64_t prefix_held_tokens = 0;
    float   linear_hit_rate = 0.0f;
    int64_t checkpoints_written = 0;
    /* Lever PSK design 2 (ds41-int7-pskglue), live and cumulative: the plugin's ds41_psk as the scheduler plans by it
     * (-1 none) and ds41_psk_k; requests admitted planned (latched, on every admission path); steps that carried a
     * plan; snapshots taken at a planned request's target and dropped off one; admissions of a planned request whose
     * prefix hit resumed at a snapshot below its attention match (the anchor below), and the tokens that recomputed. */
    int32_t psk_mode = -1;
    int32_t psk_k = 0;
    int64_t psk_latched = 0;
    int64_t psk_planned_steps = 0;
    int64_t psk_ckpt_anchor = 0;
    int64_t psk_ckpt_dropped = 0;
    int64_t psk_fallback_resumes = 0;
    int64_t psk_fallback_tokens = 0;
    /* Lever PSK-CR (ds41-pskcr), live and cumulative, counted only while ds41_psk_cr is 1: the switch as run (-1 none);
     * hits served by a cone replay, the tokens their replay chunks covered (from - at summed) and the positions they
     * resumed at (at summed); hits a replay would have served but did not, by reason -- the request not planned, the
     * geometry (a trunk group the cache holds no window of, a runtime window, no reach), the adoption refused -- and
     * hits whose snapshot was already at the grid point (no replay needed); requests latched tail-only (ds41_psk 4 with
     * ds41_psk_cr 1) and admitted under 4 without it (planned as 2). ds41-pskcr2: hits with no snapshot at their grid
     * point that resumed at the snapshot below (or cold) because that recomputes at most one grid step -- the cheaper
     * exact path (Scheduler::psk_cr_resume) -- and snapshots taken at a replay's end. */
    int32_t psk_cr = -1;
    int64_t psk_cr_hits = 0;
    int64_t psk_cr_rows = 0;
    int64_t psk_cr_resume_tokens = 0;
    int64_t psk_cr_fb_unplanned = 0;
    int64_t psk_cr_fb_geometry = 0;
    int64_t psk_cr_fb_adopt = 0;
    int64_t psk_cr_not_needed = 0;
    int64_t psk_tail_only = 0;
    int64_t psk_tail_only_refused = 0;
    int64_t psk_cr_cheaper = 0;
    int64_t psk_cr_end_ckpts = 0;

    /* Throughput: tokens over wall time in a 1-second decaying window (Scheduler::step_finished);
     * the counters beside them are exact. */
    int64_t prefill_tokens = 0;
    int64_t decode_tokens = 0;
    float   prefill_tps = 0.0f;
    float   decode_tps = 0.0f;

    /* Speculation (§10). */
    int64_t draft_tokens = 0;
    int64_t draft_accepted = 0;
    /* Prefix hits ended early so a windowed block drafter has context (Scheduler::draft_refill_),
     * and the reusable tokens they gave back to be recomputed. */
    int64_t draft_refills = 0;
    int64_t draft_refill_tokens = 0;
    float   draft_acceptance = 0.0f;
    int     draft_depth = 0;          /* what the controller would choose right now */
    /* Per draft position: `reached` counts verifies where every earlier position was accepted,
     * `accepted` how often this one was then taken. Their ratio is the conditional acceptance,
     * which says what a deeper draft would buy. `draft_depth_seen` bounds the valid entries. */
    enum { RAD_METRICS_MAX_SPEC = 64 };
    int     draft_depth_seen = 0;
    int64_t draft_pos_reached [RAD_METRICS_MAX_SPEC] = {};
    int64_t draft_pos_accepted[RAD_METRICS_MAX_SPEC] = {};
    /* Adaptive window (--draft-window adaptive, draft.h); all zero while off. The gauge is the
     * mean window over running sequences; the cumulative histogram counts verifies by window,
     * index = drafts verified. */
    bool    draft_adaptive = false;
    float   draft_depth_adaptive = 0.0f;
    int64_t draft_verify_depth[RAD_METRICS_MAX_SPEC + 1] = {};
    /* Prompt lookup's verify gate (sched/lookup.h), when lookup is the only drafter: proposals
     * made, proposals held back unverified and their drafts, and of the held proposals scored
     * against the text that followed, the drafts that came true (what a verify would have
     * accepted). */
    int64_t lookup_proposals = 0;
    int64_t lookup_held = 0;
    int64_t lookup_held_drafts = 0;
    int64_t lookup_held_hits = 0;
};


/* Estimator for the single-sequence decode floor (SchedMetrics::step_ns_decode_best): a min over
 * window means, not over raw step brackets. A decode step issued ahead behind a step with long
 * host work (a prefill chunk, a KV checkpoint save) has its forward pass finished before its own
 * bracket opens, so the bracket holds only readback and commit, about a tenth of a real step; a
 * raw min would latch that forever. Such brackets are rejected before they enter a window, and the
 * window mean dilutes what remains. */
struct DecodeFloor {
    /* Steps averaged into one floor candidate: about what the dashboard's 500 ms poll spans at a
     * single-sequence step, so the engine's floor and the page's are over comparable windows. */
    static constexpr int kWindow = 32;
    static constexpr int64_t kHorizon = 8 * kWindow;

    void update(int64_t ns) {
        /* A degenerate bracket is ~0.09 of a real step and a real one ~0.96 of the mean, so half
         * the reference separates them. The reference is a running mean over every step, the
         * rejected ones included, with a horizon of kHorizon steps: degenerates are rare enough to
         * barely move it, and when the real step gets faster (a slow warm-up, a shorter context)
         * it follows instead of rejecting every later step. No rejection until a window's worth
         * of samples has been seen. */
        ++seen_;
        mean_ += (ns - mean_) / (double)(seen_ < kHorizon ? seen_ : kHorizon);
        if (seen_ > kWindow && ns * 2 < mean_) return;
        sum_ += ns;
        if (++count_ < kWindow) return;
        const int64_t mean = sum_ / count_;
        /* The first window ran before the gate could judge and may carry degenerates, so it is
         * recorded by neither side. */
        if (warmed_) {
            if (best_ == 0 || mean < best_) best_ = mean;
            recent_ = mean;
        }
        warmed_ = true;
        sum_ = 0;
        count_ = 0;
    }
    /* The fastest window mean seen. */
    int64_t best() const { return best_; }
    /* The most recent completed window mean, from the same stream and window size as best();
     * 0 until the first gated window completes. */
    int64_t recent() const { return recent_; }

private:
    int64_t sum_      = 0;
    int     count_    = 0;      /* samples in the window being accumulated */
    int64_t best_     = 0;
    int64_t recent_   = 0;
    bool    warmed_   = false;  /* one window has completed */
    int64_t seen_     = 0;      /* samples seen, rejected ones included */
    double  mean_     = 0.0;    /* the rejection reference */
};

}  /* namespace rad */
