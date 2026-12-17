/* fn4_switch.h -- runtime switches for in-process A/B blocks (test builds only).
 *
 * Ported to the DeepSeek-V4.1 line (ds41-gg, 10.11.2026) from fn4-c16 2d532ecc / 91f566cd: the core machinery only
 * (the registry, POST /admin/fn4, the apply at the step release, the epoch in the pass key, draft_adaptive,
 * epoch_bump), without fn4's qwen4exp and hc_* switches, so an A/B of an exact lever runs in one process and one
 * load instead of two starts (start-to-start spread is ~1-1.5 % on one config).
 *
 * A switch is set from the environment at start and may be changed while the server runs through POST /admin/fn4.
 * A request is checked whole before anything is queued: an unknown switch, a value the owner of the switch does not
 * take (the plugin that serves it, the deployment's drafter), or a switch nothing serves is refused in the response
 * (400, the reason by name), and nothing of that body is queued. An accepted change is queued by the server thread and
 * applied by the scheduler thread at the next step release (Engine::prepare_release), while every rank thread is
 * parked, so all ranks issue each step under one setting. Every applied change advances an epoch that Ctx::pass_key
 * mixes in, so no recorded pass from before the change is played after it. That holds for an architecture with a
 * pass-key callback and for one without (deepseek41 exports none; the core keys its decode, verify and draft passes
 * by the bucketed bound): the epoch is mixed into the core's own key after the callback's part, whichever applies.
 * At epoch 0 nothing is mixed in, so with the environment unset and no request every key is today's to the bit and
 * the same passes are recorded.
 *
 * GET reports what is APPLIED, read from its owner, never only what was asked:
 *   draft_adaptive  scheduler: 1 the adaptive draft window, 0 fixed -- the scheduler's own state (DraftController::
 *                   adaptive()), registered at its init and read back after every change; -1 when no scheduler has
 *                   registered. A request takes 1 / 0 / -1 (= back to --draft-window); 1 is refused when the
 *                   deployment's drafter cannot run the adaptive window ("draft_capable": 0).
 *   gg_gemv         libr4d (rad_fn4_*): gemm_nt_ggml's decode band (up to 48 rows), 0 the stock rows-a-wave / grid
 *                   rule, 1 the measured per-(type, N, K, M) form table (r4d_ds41_gg_forms.h), 2 lever D2's
 *                   multi-row form (r4d_ds41_ggml_mr.hip, gemm_nt_ggml and logits_gemm_ggml; what it declines runs
 *                   the stock rule); every form has the stock kernel's per-output arithmetic, so the bytes are the
 *                   same whichever runs. The value is the one libr4d applied (it reads RADIANCE_DS41_GG_GEMV at load
 *                   and takes only the forms it knows; another value there is the stock rule, named on stderr); -1
 *                   when no loaded object serves the switch. A request for a value the serving plugin does not know
 *                   is refused.
 *   draft_depth0    scheduler: 1 the adaptive window may choose depth 0 (no head pass, no verify row) where a measured
 *                   plain step beats the window (sched/draft.h), 0 not. RADIANCE_DRAFT_DEPTH0=1 at start. Acts while the
 *                   adaptive window runs; 1 is refused when the drafter cannot run that window. 2 (a test hook, also
 *                   RADIANCE_DRAFT_DEPTH0=2): depth 0 FORCED -- every cycle at 0 except the probes at the drafting depth
 *                   every draft_probe cycles, nothing measured or weighed; accepted wherever 1 is. Exact (it moves only
 *                   what a step verifies), so a one-sequence run exercises depth 0's paths.
 *                   3 (ds41-int10, also RADIANCE_DRAFT_DEPTH0=3): depth 0 by OCCUPANCY ONLY -- draft_occ's rule decides first
 *                   as under 1 (0 at >= draft_occ rows for draft_occ_k cycles, the lend under it as under 1); where it does
 *                   not hold the cycle drafts, nothing measured or weighed (no plain-vs-window choice, no probe, no
 *                   back-off). Exact as 1 is; accepted wherever 1 is.
 *   draft_probe     scheduler: cycles at depth 0 between probes at the drafting depth (2 .. 4096; 16 by default,
 *                   RADIANCE_DRAFT_PROBE at start).
 *   draft_hybrid    scheduler: 1 a sequence whose prompt lookup matches at least draft_hybrid_match tokens back verifies
 *                   the lookup's proposal instead of the head's (Scheduler::hybrid_), 0 the head's alone.
 *                   RADIANCE_DRAFT_HYBRID=1 at start; 1 is refused without a head drafting chains (a tree is
 *                   verified only on a step issued ahead, and the hybrid plans the steps behind a long match
 *                   after the commit).
 *   draft_hybrid_match  scheduler: that match length (1 .. 256; LookupGate::kLongMatch = 8 by default,
 *                   RADIANCE_DRAFT_HYBRID_MATCH at start).
 *   draft_probe_backoff scheduler (sched/draft.h): 0 off; N (1 .. 8) each probe at the drafting depth that
 *                   leaves depth 0 in place doubles the interval to the next, up to draft_probe << N (at most
 *                   4096); a move between 0 and drafting starts it over. RADIANCE_DRAFT_PROBE_BACKOFF at
 *                   start. Exact: it changes only how many drafts a step verifies. 1 refused when the
 *                   drafter cannot run the adaptive window.
 *   draft_lend      scheduler + every rank's mover (lever DL, place/mover.h): 0 off; 1 on, the drafter's
 *                   expert slab lent to the trunk's experts once depth 0 has held 32 cycles with probes at
 *                   least 64 cycles apart (draft_probe_backoff or draft_probe), taken back when drafting
 *                   resumes; 2 .. 4096 on, after that many cycles at 0; -1 lent at every step whatever the
 *                   depth (an identity check of the lent placement). RADIANCE_DRAFT_LEND set at start
 *                   (any value, 0 included) declares it: every drafter unit keeps a pinned host copy
 *                   (outside --host-pool-mib, the plan unchanged) and its slab is carved for the trunk;
 *                   the value is the start value. Unset: nothing declared, and 1 is refused. Exact:
 *                   placement only. The counters are GET's "lend" object (state_json).
 *   draft_lend_w    engine (lever Z0-W, Mover::draft_w_setup): 1 the drafter's static weights that only its query
 *                   pass reads (each block's q / o / shared expert / router / norms, the Markov walk's, the confidence
 *                   head) are lent to the trunk's experts while the slab's lend is wanted and a step runs no head,
 *                   recalled and copied back from a pinned host copy before a step whose head runs; 0 not.
 *                   RADIANCE_DRAFT_LEND_WEIGHTS at start declares it (needs RADIANCE_DRAFT_LEND); its value (1) starts
 *                   it on. 1 refused unless declared and set up on every rank. Exact: placement only -- the drafter
 *                   reads its weights' own bytes, copied back, at their own addresses. GET "lend" counts w_lends,
 *                   w_reclaims, w_lent_units, w_mib.
 *   arena_d0        engine (lever Z0-A, Engine::arena_step): 0 off -- decode and verify steps take the largest decode
 *                   rung of RADIANCE_DS41_ARENA_DECODE_ROWS (today's choice); 1 a decode step that verifies nothing and
 *                   runs no head (depth 0) takes the smallest rung holding its own rows (with "8,48": 8 at c8 depth 0
 *                   instead of 48), so the arena above it is lent to the expert slab as at NST 0. Starts 0. 1 refused
 *                   unless the variable declared a rung below the largest (arena_d0_register). Exact: placement only.
 *   draft_occ       scheduler (lever Z0-O, sched/draft.h DraftController::occ): 0 off (D7 as it was); 1 .. 64 = N: once
 *                   at least N decode rows have run draft_occ_k consecutive cycles, depth 0 holds with no probe; once
 *                   fewer than N have run draft_occ_k consecutive cycles, D7 decides again (its cost model and probes:
 *                   the 1 .. N-1 row region). Needs depth 0 on (draft_depth0 1); depth 0 forced (2) is left as it is.
 *                   Starts 0 (no environment). Above 0 refused without a drafter that runs the adaptive window. Exact:
 *                   it moves only D7's choice of depth. GET's "draft" object counts occ_cycles and occ_moves.
 *   draft_occ_k     scheduler (lever Z0-O, DraftController::occ_k): the consecutive cycles draft_occ counts each way,
 *                   1 .. 4096; starts 32 (DraftController::kOccK).
 *   place_lf        engine (lever LF, ds41-lf; Mover::fill): 0 off -- free lent slots (a KV / arena / drafter loan's) are
 *                   filled hottest pooled unit first by the heat engine's placement heat, as today; 1 by its long-memory
 *                   decode heat (the decode heat's credit at decay RADIANCE_PLACE_LF_DECAY, 0.998 a step: how often decode
 *                   routed an expert over the last few hundred steps), the same tie-break, slots and copies; every drop,
 *                   recall and swap as today. RADIANCE_PLACE_LF=1 at start starts it on. 1 refused unless every rank
 *                   places dynamically. Exact: placement only (which expert sits in which slot). /stats
 *                   experts.ranks[] carries the slot classes' hits / misses and each lender's occupancy, fills and drops.
 *   draft_lend_hyst scheduler (lever Z0-H, sched/draft.h DraftController::lend_hyst): 0 off (kHyst, 2 %, throughout);
 *                   1 .. 100: while the drafter's slab is lent or the lend is wanted, a move from depth 0 to drafting
 *                   needs the window's yield to beat the lent plain step's by that many percent (at least kHyst); a
 *                   move back to 0 and every move while not lent keep kHyst. Starts 0 (no environment). Above 0
 *                   refused unless the lend is set up (RADIANCE_DRAFT_LEND at start). Exact: it moves only D7's
 *                   choice of depth. GET's "lend" object counts the cycles it held 0 (hyst_holds).
 *   draft_lend_borrow  scheduler (lever DL, sched/draft.h kBorrowMin / kBorrowDamp): 1 a cost class with no lent
 *                   plain step of its own prices its plain step with the nearest class's lent ratio (16 samples
 *                   at least; a lower class's as it is, a higher one's gain damped 0.75 a class step), 0 not.
 *                   RADIANCE_DRAFT_LEND_BORROW=1 at start. 1 refused unless the lend is set up. Exact: it moves
 *                   only D7's choice of depth.
 *   drafter_mx      libr4d (rad_fn4_*): moe_gemm_ggml type=mxfp4 (the DSpark drafter's routed experts), 0 the stock
 *                   kernels, 1 the multi-row forms (r4d_ds41_mxfp4_mr.hip) in the stock path's summation order, the
 *                   same bits; RADIANCE_DS41_DRAFTER_MX=1 at load. -1 when no loaded object serves it.
 *   drafter_bf      libr4d (rad_fn4_*): gemm_nt bf16's decode band (the drafter's attention / main_proj / shared
 *                   expert), 0 the stock skinny WMMA kernel, 1 its prefetching form (r4d_gemm_bf16_nt_pf.hip), the
 *                   same chains and so the same bits; RADIANCE_DS41_DRAFTER_BF=1 at load.
 *   gg_pf           libr4d (rad_fn4_*; lever GPF): gemm_nt_ggml / logits_gemm_ggml's prefill WMMA rows (q5_K / q6_K /
 *                   q8_0 above the decode band), 0 the stock kernel (gg_wm_kernel), 1 the per-shape form table
 *                   (RADIANCE_DS41_GG_PF_TABLE at load, else the built-in one; a shape it does not name runs the
 *                   stock kernel), or a form code (r4d_ds41_ggml_pf.hip: 100 MT + 10 NT + WN / 4) for every shape.
 *                   Every form keeps the stock kernel's per-output WMMA chains and scale fmas, so the bytes are the
 *                   same; RADIANCE_DS41_GG_PF at load. -1 when no loaded object serves it.
 *   f32_pf          libr4d (rad_fn4_*; lever GPF-b): gemm_nt_f32's prefill rows (the router and the compressor's kv | gate
 *                   projection above 63 rows), 0 the stock tile kernel, 1 the tiled form (r4d_ds41_f32pf.hip, form 20),
 *                   20.. a form code. Every form keeps each output's 32 lane-strided fmaf chains and the xor butterfly,
 *                   so the bytes are the same for f32 and bf16 weight storage; RADIANCE_DS41_F32_PF at load.
 *   aql_acq         core (Ctx::haz_mark + the AQL replay): the address-based acquire rule in force, 0 off, 1 rule,
 *                   2 rule-w -- the switch once set, else RADIANCE_AQL_ACQ=rule | rule-w at start (ds41-ar-acq
 *                   4c9e6c2's start-time rule, now read through here). A change re-records every pass (the epoch),
 *                   since haz_mark marks the records at recording. RADIANCE_AQL_ACQ=none stays start-time only.
 *   idx_split       deepseek41 (rad_fn4_*; lever I1): the indexer row split's deal, 0 the plain deal (ceil(n / world)
 *                   runs a rank), 1 the balanced deal where the world does not divide a step's runs (an equal block of
 *                   rows a rank; arch/deepseek41/ds41_index_split.h). Exact: every row's selection is the same and the
 *                   gather lays it in the same place. RADIANCE_DS41_IDX_BALANCE=1 at start; 1 is refused where no rank
 *                   declared the row split. -1 when no loaded object serves it.
 *
 *   ds41_argather   deepseek41 (rad_fn4_*; lever D3): the MoE gather + all-reduce fusion's live row bound,
 *                   0..the bound the layers declared (RADIANCE_DS41_ARGATHER / _ARGATHER_MAX): a step of at most
 *                   that many rows issues moe_gather_all_reduce, a wider one moe_gather + all_reduce. Every form
 *                   is the same fold, so the bytes are the same at any value; a value past the declared bound is
 *                   refused. -1 when no loaded object serves it.
 *   ds41_shexp_lane deepseek41 (lever F4): 1 the shared expert on the second lane at decode / verify steps, 0 one
 *                   lane (RADIANCE_DS41_SHEXP_LANE at start); 1 is refused where no layer's arm is lane-safe.
 *                   2 lever F4P (prefill-height passes). + 4 (tp8 loop D42 SDF): the shared arm's down issued ahead
 *                   of the routed down at decode-height passes whose arm is on lane 0; the same bytes.
 *   ds41_kvfold     deepseek41 (lever K1 fold c): 1 the window key's rmsnorm_rope_roundtrip_kv_store (norm, rope,
 *                   round trip and the cache store in one launch), 0 rmsnorm_rope_roundtrip + kv_store as before.
 *                   RADIANCE_DS41_KVFOLD=1 declares the fold beside the pair (and starts at 1); unset declares
 *                   nothing and 1 is refused. Exact: the same bytes in y and the cache.
 *   ds41_ofold      deepseek41 (lever K1 fold d): 1 attn_sparse_sink_rope_roundtrip (the attention output's inverse
 *                   rope and round trip in the attention's epilogue at decode heights), 0 attn_sparse_sink +
 *                   rope_rows_roundtrip. RADIANCE_DS41_OFOLD=1 declares it (starts at 1); unset: 1 refused. Exact.
 *   ds41_onefill    deepseek41 (lever K1 fold f): 1 the ungated shared expert's gate plane of ones filled once a
 *                   step (MoeFP8 shared_one_external), 0 by every MoE layer as before. RADIANCE_DS41_ONEFILL=1
 *                   declares the step's fill (starts at 1); unset: 1 refused. Exact: the gathers read the same ones.
 *   dspark_walk     deepseek41 (lever W1): 1 the DSpark Markov walk over the whole vocabulary (dspark_walk_step a
 *                   step on each rank's vocabulary shard + an all_gather of the keys; one rank: dflash_markov_greedy_f32),
 *                   0 the head's top 32 re-ranked (dflash_select) as before; 2 the walk of 1 with libr4d's form 1 (lever
 *                   W1b: succ staged through LDS, the same bits). RADIANCE_DS41_DSPARK_WALK=0 / 1 / 2 declares the walk
 *                   (and starts at that value); unset: 1 / 2 refused. Exact: proposals only, the trunk verifies.
 *
 *   ds41_bi         deepseek41 (lever BI, batch invariance): 1 a step's rows are issued in segments by their own
 *                   sequence's shape -- the decode rows as one segment (dense GEMMs, attention and the indexer score
 *                   in one launch up to 48 rows, the fused norms in launches of at most 32), each prefill sequence as its
 *                   own segment at its own rows (attention and the indexer through a two-entry cu view), the MoE one pass
 *                   a segment -- so a row's arithmetic is the one its sequence gets alone; 0 one launch over the step as
 *                   before; 2 (arm BI-P) = 1 + the routed MoE over the decode rows in passes of at most 16 (the EXL3
 *                   experts' decode band), so a c4 / c8 verify's rows keep their alone bytes too, at a MoE pass a piece.
 *                   3 / 4 = 1 / 2 with the cheap issue (the query / key chains op by op across the segments, the
 *                   per-row ops that never flip once over the step). RADIANCE_DS41_BI=0..4 declares it (and starts at that
 *                   value); unset: 1..4 refused. A step with
 *                   one segment runs today's issue either way. Changes the bytes of rows that shared a step with other
 *                   sequences (toward their alone bytes); a one-sequence step is unchanged.
 *   sched_bi_chunk  scheduler (lever BI, class (ii)): how a prefill's chunk boundaries are planned beside other work
 *                   (core/sched/scheduler.cpp bi_chunk_plan): 0 today's (budget cuts, busy-chunk share); 1 alone's
 *                   boundaries, the step budget --max-num-batched-tokens; 2 the checkpoint-interval grid, alone too;
 *                   3 / 4 alone's pieces, beside other work cut on the interval / RADIANCE_SCHED_BI_GRID (1024) grid
 *                   inside them, >= 128 rows a side. RADIANCE_SCHED_BI_CHUNK at start; unset = 0. The scheduler reads
 *                   it at every step it plans, and a change is applied at a step release (after that step was
 *                   planned), so the value takes effect from the next planned step: an A/B pins it, runs one short
 *                   request, then measures. A prefill in flight keeps nothing of the old value's plan except the rest
 *                   of an alone piece 3 / 4 cut in two, which runs whole under any value.
 *   sched_interleave scheduler (lever DST): --prefill-interleave's count, the decode-only steps (admitting nothing)
 *                   after a prefill chunk that ran beside decoding sequences and left its prompt unfinished
 *                   (Scheduler::step, interleave_left_). 0 .. 64 (the flag's range): 0 = no hold, a chunk may ride
 *                   every step; -1 = back to the flag (which may be auto). Unset: the flag; GET reports the flag's
 *                   value (-1 = auto) until a value is set. Read at every step planned; applied at a step release,
 *                   so it acts from the next planned step: a hold under way is cut to the new count when that is
 *                   smaller (0 ends it), a larger count arms after the next chunk. Timing only: it moves which
 *                   step carries a chunk, never a chunk's own plan rules (the chunk's rows may still differ with
 *                   what that step carries, as today's cuts beside decode rows do; sched_bi_chunk 3 / 4 keep them
 *                   on the grid).
 *   sched_mixed_tok scheduler (lever DST): the token budget of a step that is not a lone prefill's span step (the
 *                   shared budget, ChunkGeometry::shared_tok, 2112 at MNBT 4160 / interval 2048 / span 2): 128 ..
 *                   shared_tok, a multiple of the quantum; 0 = back to shared_tok (the start value; GET reports
 *                   the budget in force). Only under --prefill-span > 1 (refused otherwise) and only smaller: the
 *                   plugin's arenas were sized for shared_tok (RadBuildCtx::max_mixed_tok). Under sched_bi_chunk 0
 *                   the chunk beside decode rows is cut as today from the smaller budget (budget less the rows
 *                   ahead, the busy-chunk share; off the interval grid); under 3 / 4 (option D) the cut grid inside
 *                   alone's piece is min(G, the largest divisor of the interval, a multiple of the quantum, that
 *                   leaves 64 rows of the budget to decode rows) -- 2112 / 1088 / 576 give 2048 / 1024 / 512-row
 *                   mixed chunks on the grid, >= 128 rows a side; under 1 (A: the step budget stays MNBT) and 2
 *                   (B: whole intervals) it has no effect. Read at every step planned; a prefill in flight keeps
 *                   its position and takes its next chunk at the new budget (an alone piece 3 / 4 cut in two
 *                   keeps its piece; the rest is cut on the new grid).
 *   sched_short_bypass scheduler (lever DST): 0 off (today); N (a multiple of the quantum, up to
 *                   --max-num-batched-tokens; 1280 / 2112 the A/B values): on a step the interleave holds (decode rows
 *                   only, no admission today), a WAITING request is admitted when its uncached rest (after its prefix
 *                   hit, as an admission computes it) is at most N rows AND is one whole piece of its alone plan (the
 *                   chunk an idle engine plans from the same position: span, interval, tail checkpoint) AND fits what
 *                   the step has left; it runs that one piece, so its rows are cut exactly as alone. Everything else
 *                   waits as today (a request turned away for length is not asked again on held steps); running
 *                   prefills stay held, and the held step counts toward the hold as a decode-only step, so the long
 *                   prefill's chunks and their timing are unchanged by it (under sched_bi_chunk 4 a request no longer
 *                   waiting at the long prefill's next chunk takes no grid step from it: that cut can be the larger grid
 *                   point). Composes with sched_bi_chunk 0 .. 4 and ds41_bi's per-sequence segments. Read at every step
 *                   planned; GET "dst" counts the bypassed and the turned-away admissions.
 *   sched_bypass_total scheduler (lever DST, with sched_short_bypass N > 0): 0 = the bypass takes a request only when its
 *                   uncached rest is ONE alone piece (above); T (a multiple of the quantum, up to 65536; 4096 the A/B value)
 *                   = it takes a waiting request whose uncached rest is at most T rows and then runs it piece by piece,
 *                   held steps included, until its prompt is done: each piece the next piece of its alone plan when that
 *                   is at most N and fits the step (alone's boundaries and checkpoints); under sched_bi_chunk 3 / 4 an
 *                   alone piece that does not is cut on the checkpoint-interval grid inside it, >= 128 rows a side
 *                   (option D's own rule, so exact as D is: alone's span pieces of a long conversation's tail are 4096
 *                   rows, over a held step's ~2112). Under 0 / 1 / 2 such a request is turned away (an ordinary
 *                   admission). With either switch back to 0 a request taken this way continues as an ordinary prefill.
 *   ds41_psk        deepseek41 (lever PSK, prefill skip above the last cache source): 1 a prefill sequence's chunk runs
 *                   the layers past the last kv source (21..39 of the 1017's 40) over its last 160 + (39 - l) x 128 rows
 *                   only -- the rows the chunk's end reads through the layers' 128-key windows (its window state, the
 *                   logits row, the DSpark taps) -- every row through the last source; 0 every row as before.
 *                   RADIANCE_DS41_PSK=0 | 1 declares it (and starts at that value); unset: 1 refused, today's issue.
 *                   Changes no row the step's end reads (the cut rows' streams feed nothing later); a computed row
 *                   sees a launch of >= 160 rows, above every row-count form switch -- bytes to be measured.
 *                   Design 2 (ds41-psk2): 2 = anchors -- the scheduler names, per prefill sequence, the positions its
 *                   window state must be whole at (the prompt's end, its tail snapshot, every ds41_psk_k-th periodic
 *                   checkpoint position, checkpoint_at), reserves window snapshots there only, and hands each step's plan
 *                   to the plugin (rad_psk_plan); a chunk runs layers 21..39 only over those targets' cones (none: the
 *                   layers are skipped whole, and their experts not staged); 3 = 2 + an anchor at the first checkpoint
 *                   position at or past 32768. Needs RADIANCE_DS41_BI declared (2 / 3 refused otherwise). A request takes
 *                   the mode and K at admission and keeps them while it prefills.
 *   ds41_psk_k      scheduler (lever PSK design 2): the anchor stride K, 1 .. 4096 (default 8): the K-th, 2K-th, ...
 *                   periodic checkpoint position (the exact grid's points from its origin, else the interval's
 *                   multiples) is a target under ds41_psk 2 / 3. Read at a request's admission.
 *   ds41_psk_l20    deepseek41 (lever PSK-L20, ds41-pskl20): 1 = wherever lever PSK cuts (ds41_psk >= 1), the last kv
 *                   source (layer 20 of the 1017, the decoder's first layer: its global KV is projected from the
 *                   encoder's final hidden state) is split -- its collapse + norm, compressor and latent / index-key
 *                   stores over every row, its query, indexer, attention, MoE and window store over its cone
 *                   160 + (39 - 20) x 128 = 2592 rows as layers 21..39 over theirs (a planned pass with no row there
 *                   stages none of its experts); 0 = every row at layer 20 (today). 1 refused where lever PSK is not
 *                   declared or layer 20 carries an Engram block / DSpark tap. RADIANCE_DS41_PSK_L20=0 | 1: the start
 *                   value (unset: 0). Exact by the cone rule (deepseek41.cpp); bytes to be measured.
 *   dspark_pfctx    deepseek41 (lever PSK-DS, ds41-pskl20): 1 = a DSpark context pass (draft_pass -1) runs each
 *                   entry's last window + 1 (129) rows only -- the keys a query can still read -- in runs of >= 160 rows
 *                   (the form band of today's one launch), such a pass not recorded; 0 = every row (today). 1 refused
 *                   where no DSpark context pass is declared. RADIANCE_DS41_DSPARK_PFCTX=0 | 1: the start value (unset:
 *                   0). Exact for the target by construction (it reads no draft); the drafter's readable keys unchanged.
 *   ds41_psk_cr     deepseek41 + scheduler (lever PSK-CR, ds41-pskcr): 1 = a prefix hit of a request planned under
 *                   ds41_psk 2 / 3 / 4 that has no snapshot at the deepest grid point H under its match resumes there by
 *                   an exact CONE REPLAY: the request adopts the cached global KV (latent + index keys, every row) up to
 *                   H, starts at the grid point at or below H - reach (reach = 160 + 39 x 128 = 5152) with no state
 *                   restored, and its chunks up to H -- the cold run's own grid chunks -- run every layer only over H's
 *                   cone (layer l: the last 160 + (39 - l) x 128 rows before H) with no global-KV store (the batch maps
 *                   their full-group slots and linear-state slots to -1); the window keys, the Engram token window and
 *                   the DSpark taps at H come out as a cold prefill's. Then the prompt goes on from H as ever. Replay
 *                   chunks take no snapshot but one at H (ds41-pskcr2: the state the request goes on from, so the next
 *                   turn of the conversation resumes there instead of replaying again). No replay where the snapshot
 *                   the hit has (or the prompt's start) lies at most one grid step below H: resuming there recomputes
 *                   at most one chunk, cheaper than the replay (ds41-pskcr2). 0 = the anchor below (today).
 *                   RADIANCE_DS41_PSK_CR=0 | 1: the start value
 *                   (unset: 0). 1 refused where design 2 is not available. ds41_psk 4 = TAIL-ONLY anchors (the prompt's
 *                   end, its tail snapshot, checkpoint_at; no K-th grid point): a request admitted under 4 with
 *                   ds41_psk_cr 1 latches tail-only, under ds41_psk_cr 0 it plans as 2 (counted refused).
 *   ds41_engdd      deepseek41 (lever E1, ds41-e1; arch/deepseek41/ds41_engram_dedup.h): 1 an Engram layer's lookup, copy
 *                   and kv GEMM of a pass with a prefill sequence run over the step's UNIQUE n-gram id rows (the kv row is
 *                   a function of the row's ids alone, inference/model.py:353), and gather_rows copies every row's kv row
 *                   from its unique row; launches of <= 48 rows (the decode band) are issued as today, and nothing is
 *                   deduplicated when the unique rows would be <= 48 or fewer than 1/16 of the pooled rows repeat;
 *                   0 today's issue. RADIANCE_DS41_ENGDD=0 | 1 declares it (and starts at that value); unset: 1 refused,
 *                   the program and the issue are today's. A pass it may act on is not recorded. Exact: the same bytes
 *                   (gemm_nt_ggml's per-row form above the band). Live counters: /stats "engdd".
 *   sched_noa       scheduler (lever NOA, ds41-noa: a prefill's piece over the shared budget): 0 off (today); 1 / 2 on,
 *                   under sched_bi_chunk 3 / 4 (option D) with --prefill-span > 1 (refused without a shared step). On a
 *                   step that is neither a lone prefill's span step nor a step the interleave holds, a prefill that D
 *                   turns away because ANOTHER prefill already holds the step's shared budget -- a waiting request at
 *                   admission (queue order, the walk stops at the first that does not fit: none is overtaken), or a
 *                   running prefill (planned after every decode row of the running set) -- takes D's piece at the
 *                   step's --max-num-batched-tokens room instead (max_tok less every row planned, decode and draft rows
 *                   included): its alone piece whole, else the largest end on D's grid inside it with >= 128 rows on
 *                   both sides that fits (Scheduler::bi_chunk_plan, the same rule at another room; a request the bypass
 *                   runs: Scheduler::bypass_piece). 1 = at most ONE such piece a step; 2 = as many as max_tok and
 *                   --max-num-seqs hold (several newcomers' whole pieces in one step, with or without a long prompt
 *                   beside them). The step's first prefill is planned as before, so a long prompt's chunks are D's
 *                   chunks; every piece is one D (or the bypass) plans, so exact as D is. When even D's smallest piece
 *                   does not fit, the request waits that step (counted) and is marked; the next such step DISPLACES
 *                   every other running prefill (their next chunks move one step later, unchanged) so it runs as the
 *                   step's only prefill (D's own over-budget rule, up to max_tok); a displaced prefill is not displaced
 *                   again before it ran its next chunk. Never preempts. Read at every step planned; GET "noa" counts
 *                   admitted (waiting requests), pieces, rows, displaced (chunks moved), waited (did not fit), steps
 *                   (steps with a NOA piece) and every step with prefill rows by its prefill entries (pf_steps_1 / 2 / 3
 *                   / 4plus, NOA or not). 0 plans as unset.
 *   stage_short     engine (lever SA, ds41-sahb: the prefill stager armed for short steps): 0 off (today); N >= 1 a
 *                   trunk step with prefill rows and at least N tokens that runs at the span's shared arena level
 *                   (--prefill-span: every step of more than the largest smaller level's rows -- 1024 under
 *                   RADIANCE_ARENA_LEVEL_MAX=1024 -- up to the shared budget, 2112 on DeepSeek-V4.1) arms the prefill
 *                   stager with its ring at that level's own place (the one RADIANCE_STAGE_SPAN=0 lends to the slab):
 *                   the step's arena loan stops below the ring (the slab gives that room back for the step, recalled
 *                   like any level change), and the loan grows back over it at the next arena tick. Placement only:
 *                   a staged unit's GEMM reads the same bytes from the ring (stager.h). RADIANCE_STAGE_MIXED still
 *                   decides which steps with decode rows may arm. Refused where no rank has a stager or the plan has
 *                   no shared level. Read at every step release.
 *   stage_pick      engine (lever SA): which pooled units a stage_short step copies. 0 every pooled unit of each
 *                   routed layer (the stager's rule for full-plan steps); K = 1 .. 64 only those that one of the last K
 *                   trunk steps of the stager's size (>= its smallest pass) routed (the histograms the heat engine
 *                   credits); the rest are read in place as without the stager. Full-plan steps always stage every
 *                   pooled unit.
 *   place_hb        engine (lever HB, host-link balance): 0 off (today); R = 1 .. 4096 on every rank named by
 *                   RADIANCE_PLACE_HB_RANKS (a comma list; unset: every rank) the heat engine keeps the R units of each
 *                   slab class with the highest long-memory prefill heat (prefill rows' credit, decayed
 *                   RADIANCE_PLACE_HB_DECAY (0.8) a step with prefill rows) ranked above every unprotected resident:
 *                   promoted by ordinary swaps, never a victim while reserved; the decode-pinned core
 *                   (RADIANCE_HEAT_DECODE_PIN) stays above them. Needs the dual heat (RADIANCE_HEAT_PREFILL_DECAY) on
 *                   every rank. Placement only (the same bytes from whichever tier).
 *   stage_full_min  engine (lever SP, ds41-int9: the prefill stager at the FULL plan): 0 off (today: every full-plan step
 *                   -- on DeepSeek-V4.1 at --prefill-span 2 a lone step of 2113 .. 4160 rows: a new turn's tail, a lone
 *                   short prompt, a long prompt's spanned chunk -- arms the stager, which copies every pooled unit of
 *                   every routed layer through the ring, ~12.7 GB a rank); N = 1 .. 1048576 a full-plan step of fewer
 *                   than N tokens is left unarmed (sp_full_streams, stager.h): its pooled experts are read in place by
 *                   the grouped GEMMs (in-kernel streaming), as at every other level; N above the full plan's rows
 *                   (4161 on DeepSeek-V4.1) streams every full-plan step. Placement only: the same weight bytes, from
 *                   the host pool instead of the ring, the same kernel. Refused where no rank has a prefill stager.
 *                   Read at every step release.
 *   stage_full_pick engine (lever SP): which pooled units an ARMED full-plan step copies. 0 every pooled unit of each
 *                   routed layer (today); K = 1 .. 64 only those that one of the last K trunk steps of the stager's size
 *                   (>= its smallest pass) routed (lever SA's stamps from the histograms the heat engine credits); the
 *                   rest are read in place. Placement only. GET "sp" counts, per rank, full_steps / full_rows /
 *                   full_layers / full_units / full_bytes (every armed full-plan pass, any pick), full_pick_kept /
 *                   full_pick_dropped, stream_steps / stream_rows (full-plan passes stage_full_min left unarmed).
 *   mhc_fuse        deepseek41 (lever M1, ds41-int9b): 0 off (today); 1 a pcn_a / pcn_f launch (mhc_post_collapse_rmsnorm: the
 *                   post, the next connection's collapse and norm) of at least 512 rows is issued as
 *                   mhc_post_collapse_rmsnorm_mix -- the same op with that connection's mhc_mix over the streams it wrote, in
 *                   one op -- and the mix is not issued for those rows; N in 2 .. 1048576 the same from N rows.
 *                   RADIANCE_DS41_MHC_FUSE=0 | 1 | N declares it (the fused op beside every pair) and starts at that value;
 *                   unset declares nothing and >= 1 is refused. Exact: the two ops' bytes (libr4d pcn_mix_body; mhc_mix's
 *                   arithmetic is a row's own, so mixing some rows in the fused launch and the rest in the mix is too).
 *   ix_lds          libr4d (lever IX-LDSR2): 0 / 1 -- index_score's prefill WMMA form without keep, over MXFP4 keys, with a
 *                   workgroup's keys unpacked once into LDS and two rows a wave (16 a workgroup); the stock form's
 *                   per-output arithmetic, so the same bytes. RADIANCE_DS41_IX_LDS=1 at load starts it at 1.
 *                   Bit 1 (values 2 / 3, lever IXW): the decode band on the WMMA forms too. Bit 2 (values 4 .. 7, lever BFR,
 *                   tp8 loop P38): the WMMA forms' roundings as selects instead of a branch each -- the same bytes by
 *                   construction (ds_round_bf16_sel); RADIANCE_DS41_IX_LDS=N (1 .. 7) at load starts it at N.
 *   ix_ni          libr4d (lever IX-NI) + deepseek41 (its count): 0 / 1 -- index_score writes no -inf past a row's reach
 *                   (index_topk reads a row only below its reach) and index_candidates reads a row only below its reach (a
 *                   -inf never moves a block maximum, so the same keep words). RADIANCE_DS41_IX_NI=1 starts it at 1.
 *                   GET "i9b" carries the three levers' counters (i9b_stats).
 *   ds41_arcoded    libr4d (lever ARC, ds41-int10): 0 off (today: the four-rank exact two-shot at overlap 0 sends the plain
 *                   wire); N in 1 .. 1048576 -- such a launch of at least N rows (the operand's elements over its last axis)
 *                   sends the coded wire instead (~12.2 bits a bf16 value, r4d_ar_coded.h, until now only at overlap 1),
 *                   at 8 / 16 / 24 blocks of 1024 threads by the message (r4d_ar_arc.h: the ARW item's best grid a size),
 *                   where the coded form fits (bf16, whole-wave shards, the slot); the rest plain. Exact: the coded wire
 *                   decodes the same values, folded in the same order. RADIANCE_DS41_ARCODED=N at load starts it at N.
 *                   GET "arc" carries its counters (arc_stats).
 *   ar_xpush        libr4d (XPUSH, ds41-int13; ported from fn4-x3-sp3 808866c2, FN RSF 204; 63 here, after exl3_x3d): 0 off
 *                   (today: lockstep); 1 -- the four-rank exact two-shot's plain launch of a message of >= 1048576 elements
 *                   (ds41-int14c, FN 5f0352a8; was 131072; RADIANCE_FN4_AR_XPUSH_MIN at start overrides it) pushes its first
 *                   hop interleaved over the peers (R4D_AR8_FORM_XPUSH, r4d_ar_xpush.h: all three links at once); smaller
 *                   messages and the coded wires as before. Exact: the same stores, the same fold.
 *                   RADIANCE_FN4_AR_XPUSH=1 at load starts it at 1.
 *   place_swap_lent engine (lever SWL, ds41-swl; 65 here, after gg_gemv_m16; Mover::issue): 0 off (today: a heat
 *                   promotion takes only a free budgeted swap slot, else it starves -- experts.starved_slab -- and its unit
 *                   comes in later through the lent slots' fill); 1 a heat promotion may also take a free LENT slot (a KV /
 *                   arena / drafter loan's), the lowest free slot either way. A unit promoted there keeps its host copy, as
 *                   a fill's does, and is dropped by every demotion, reserve rebuild and recall the fill's units are.
 *                   RADIANCE_PLACE_SWAP_LENT=1 at start starts it on. 1 refused unless every rank places dynamically.
 *                   Exact: placement only. /stats experts.ranks[].lent.<lender>.swaps counts those promotions,
 *                   .place_swl the setting.
 *   heat_min_gain_x100  engine (lever L2, ds41-swl; 66 here): the heat guard's additive half, HeatParams::min_gain x 100,
 *                   0 .. 10000 (a swap needs hot >= cold x hysteresis + min_gain). Starts at RADIANCE_HEAT_MIN_GAIN x 100
 *                   (two decimals) or the shipped 150. Set on every rank's heat engine between steps (read by the next
 *                   step()). Refused unless every rank places dynamically. Exact: placement only.
 *   heat_hyst_x100  engine (lever L2, ds41-swl; 67 here): the guard's ratio, HeatParams::hysteresis x 100, 100 .. 1000; starts
 *                   at RADIANCE_HEAT_HYSTERESIS x 100 or the shipped 125. As heat_min_gain_x100 otherwise. /stats
 *                   experts.ranks[].heat_min_gain_x100 / heat_hyst_x100 read each rank's engine back.
 *   ds41_rfuse      deepseek41 (lever FUSE-R, ds41-fuse; 68 here, after heat_hyst_x100): the trunk MoE layers' router chain
 *                   (gemm_nt_f32 -> router_scored_topk -> moe_scatter: two dependent launch gaps a layer) in fewer launches,
 *                   each form the stock code with only the launch boundaries removed: 1 the selection and the sort as one
 *                   launch (router_scored_topk_scatter, no gate); 2 the projection too (router_gemm_f32_scored_topk_scatter:
 *                   the GEMM's last workgroup ranks and sorts) at a pass of <= 48 rows, else 1; 0 the separate ops (today).
 *                   RADIANCE_DS41_RFUSE=0 / 1 / 2 declares the forms beside every trunk router and starts at that value;
 *                   unset declares nothing and >= 1 is refused. Exact: every form writes the separate ops' bytes at any
 *                   row count. GET "fuse".rf_* counts the passes issued in each form (rank 0).
 *   ds41_mix_fin    libr4d (lever FUSE-M, ds41-fuse; 69 here): 1 mhc_mix at <= 48 rows in its one-launch FIN form (the
 *                   split launch's last workgroup of a row group runs mix_finish_kernel's row over the same partials:
 *                   the finish kernel's bytes, one launch fewer; not where ds41_mix_wv's wide form acts); 0 the split
 *                   and finish launches (today). RADIANCE_DS41_MIX_FIN=1 at load starts it on. GET "fuse".mixfin_*
 *                   counts its launches (every rank).
 *   draft_dcap      scheduler (SPB, ds41-etp-spb; 74 here after sched_tail_grid, 73 on ds41-etp-spb; sched/draft.h DraftController::dcap): 0 off
 *                   (today); D = 1 .. 64: once a cycle plans at least draft_dcap_n decode rows, the adaptive window's head
 *                   depth is held to at most D -- the choice is made over depths 1 .. D only, and a depth above D in force
 *                   moves down to that choice at once (no hold); under draft_dcap_n rows the window chooses as before (its
 *                   hold and hysteresis, so a move back up waits kHold cycles). On the ETP build at 8 sequences the window
 *                   chose depth 4 in some starts (40 rows, 2.66 ms a token) where depth 3 runs 32 rows at 2.48 ms a token
 *                   (etp/FOLLOWUP.md STEP 1). Starts 0. Above 0 refused without a drafter that runs the adaptive window.
 *                   Exact: it moves only which depth a step verifies. GET "dcap": cycles it bounded the choice, moves it
 *                   forced.
 *   draft_dcap_n    scheduler (SPB; 75 here, 74 on ds41-etp-spb): the decode rows from which draft_dcap holds, 1 .. 64; starts 8.
 *   pp_merge        engine, the two-node leader (tp8 MERGE; 95 here, after pp_lead_seg (82 on ds41-pp-merge); core/sched/lanes.h merge_into / split_from):
 *                   0 = today; bit 1: the decode lanes run as ONE lane (lane 0) while a BG lane has a step in flight or a newcomer in
 *                   its inbox (the other decode lanes park; their sequences and free cards move to lane 0 once idle), and split back
 *                   when none; bit 2: merged always; bit 4: with RADIANCE_PP_LEAD_SEG declared, a BG step's leader parts run in
 *                   segments only with the merge on (bit 1 / 2: every BG step then runs beside the merged lane); bit 8: no BG leader segments at all (so ONE start with RADIANCE_PP_LEAD_SEG declared
 *                   compares whole BG parts (8 / 9) with segments while merged (5)); bit 16: while merged a newcomer the BG lanes have
 *                   no room for is HELD out of the merged lane's step (D11's hold, RADIANCE_PP_MERGE_HOLD_MS, default 1500) instead of
 *                   a MIXED step of every sequence; bit 32 (the relay lane): while merged a parked decode lane with nothing of its own
 *                   takes whole newcomers as a third BG lane (after the idle BG lanes), so the next newcomer's head starts beside the
 *                   others' parts; its frames say so (StepHdr flags bit 8) and the follower segments them; bit 64 (decode tails first, with
 *                   RADIANCE_PP_READY_FIRST=1): a decode-only step whose X2 landed takes its tail before a long pass's even when that pass's X2
 *                   landed too (works with or without the merge bits). RADIANCE_PP_MERGE is its start value; taken only with two decode lanes or more
 *                   (else 0). The merged lane's occupancy rule (draft_occ) acts at once. Exact: only lane composition and the
 *                   drafting depth change (the build's composition invariance; depth moves only what a step verifies).
 *   pp_merge_ms     engine, the leader (tp8 MERGE; 96 here, 83 on ds41-pp-merge): the merge's hysteresis -- the lanes stay merged this many ms after the
 *                   last BG work ended (0 .. 60000; 0 = split at once); start value RADIANCE_PP_MERGE_MS. Exact (composition only).
 *   draft_cost_age  scheduler (DCA, ds41-drafter; 81 here, after stage_lone; sched/draft.h DraftController::cost_age): 0 off
 *                   (today); A = 16 .. 65536: a drafting depth's step-cost key last sampled more than A decode steps of its
 *                   scheduler ago does not price that depth while a fresh drafting key of the same row class exists (that
 *                   key by the prior's ratio stands in, as for an unmeasured depth). lq141 c16w: one lane held depth 2 on a
 *                   depth-3 key measured before drafter_mx 2. Starts 0. Exact: it moves only which depth a step verifies.
 *   draft_short_blk the engine (tp8 loop D23; 82 here, after draft_cost_age; Engine::block_shape): 0 (today) = the short block the
 *                   start chose (--draft-short-from's tier = the first block the drafter declared, or each
 *                   RADIANCE_DRAFT_SHORT_TIERS tier's); N >= 1 = the short block of N rows a sequence wherever --draft-short-from's
 *                   tier (or the TOP tier: the one for the highest load) would run its short block -- refused unless the
 *                   drafter declared N (deepseek41: RADIANCE_DS41_DSPARK_SHORT=2,3 declares 2 and 3) and a short block is
 *                   served at all. So one start runs depth 2 (2-row block) and depth 3 (3-row block) at lanes of 16 in
 *                   process. Starts 0. Exact: it moves only which declared block a drafter cycle runs (D18 / D19's rule);
 *                   the trunk verifies what it proposes. GET "short_blk": the declared lengths (mask), query passes at it.
 *   ds41_prefetch   deepseek41 (tp8 loop D24; 83 here, after draft_short_blk): which weights a decode-only pass of <= 64
 *                   rows reads into the on-die cache beside its all-reduces (libr4d `prefetch`, rad_arch.h prefetch_beside:
 *                   the second lane, or the chained form) -- bit 0 the mix fns (hc_f_fn beside the attention all-reduce,
 *                   the next layer's hc_a_fn beside the MoE all-reduce: the fused post + mix right after each reads it
 *                   first), bit 1 the router projection + the shared arm's gate_up beside the attention all-reduce, bit 2
 *                   the next layer's q_a / kv projections beside the MoE all-reduce; 0 = none (today). RADIANCE_DS41_PREFETCH
 *                   =0 .. 7 declares every read (each weight's first RADIANCE_DS41_PREFETCH_MB, default 8) and starts at
 *                   that value; unset declares nothing and >= 1 is refused (so is it where no library serves `prefetch`:
 *                   the host backend). Exact: the op reads weights and writes nothing a pass reads.
 *   ds41_attn_dec   libr4d (tp8 loop D26; 84 here, after ds41_prefetch): the decode band's attention form (attn_sparse_sink /
 *                   _rope_roundtrip and their gathered / unpacked forms, ds41_attn_dec_kernel) at the passes of more than 256
 *                   keys a row (the compressed layers: window 128 + top-k 512) where the rule takes form 4 (8 heads a
 *                   workgroup, 512 threads, tiled PV: more than 256 row-head pairs, i.e. c16 / c32's 24 / 48-row passes at 16
 *                   heads a rank) -- 0 = the rule (today), N = 1 .. 9 = form N - 1 there (0 .. 3 direct PV at 1024 threads
 *                   with 1 / 2 / 4 / 8 heads a workgroup, 4 .. 6 tiled at 512 threads with 8 / 4 / 2, 7 / 8 direct PV at 512
 *                   threads with 8 / 4; a form the LDS refuses takes the rule's next form). Every form sums each output in the same order: the same bytes (r4d_emu
 *                   test_ds41attn's D26 case). RADIANCE_DS41_ATTN_DEC=N starts at N. -1 when no loaded object serves it.
 *   ds41_sphc       deepseek41 (tp8 loop P25s; 85 here, after ds41_attn_dec): the SP route's row threshold in process -- 0
 *                   (start) = RADIANCE_DS41_SPHC's; N >= it: a lone prefill pass / a follower segment pass is sequence-
 *                   parallel from N rows (above --max-num-batched-tokens: none). Refused without RADIANCE_DS41_SPHC.
 *   ds41_sphc_attn  deepseek41 (tp8 loop P25s; 86): 0 .. RADIANCE_DS41_SPHC_ATTN (starts at it): 0 = an SP layer's q_a / kv
 *                   after xn's gather (P26 off), 1 P26, 2 + P26b.
 *   ds41_sphc_seg   deepseek41 (tp8 loop P25s; 87): 0 .. RADIANCE_DS41_SPHC_SEG (starts at it): 0 = the follower's segment
 *                   passes whole (P25 off), 1 / 2 P25, 3 + P25b. Each only takes away what the env declared; exact at every
 *                   value (SP is the replicated pass's fold and bytes; X1 / X2 carry every row whichever side shards).
 *   pp_bg_room      engine, the two-node leader (tp8 loop P23s; 88 here, after ds41_sphc_seg): RADIANCE_PP_BG_ROOM in process --
 *                   0 = the shared budget (one ~1.1k newcomer a BG step), 256 .. 65536 rows a BG lane's inbox (lane_split_bg's
 *                   cap); starts at the env's; taken only with a BG lane (else 0). With ds41_bi 7 (PMM) a batched BG step runs its
 *                   newcomers' routed MoE as one pass a layer. Exact: multi-prefill steps are one process's (lever NOA / P23).
 *   pp_bg_join_ms   engine, the leader (tp8 loop P23s; 89): RADIANCE_PP_BG_JOIN_MS in process, 0 (off) or 1 .. 60000; with pp_bg_room.
 *   ds41_twin       deepseek41 (tp8 loop P30t; 90, after pp_bg_join_ms): mask + 256 x rows -- the twin classes (1 attn_q_a +
 *                   attn_kv, 2 attn_q_b, 4 attn_output_a + _b, 8 engram_kv, 16 the shared expert, 32 other) whose IQR twin ('<name>#pf' in the weight
 *                   sidecar) a PROMPT segment of >= rows rows (0 = RADIANCE_DS41_TWIN_ROWS) issues; decode rows keep the GGUF
 *                   launch. Starts at RADIANCE_DS41_TWIN; a subset of the env's classes (0 = every row GGUF). The follower takes
 *                   it with the leader's. Exact class: rule B (a prompt row's bytes are its own segment's).
 *   ds41_tsk        libr4d (lever TSK, ds41-drafter round 15; 91 here, after ds41_twin (85 before the merge of PREFILL's 85-90); 83 on ds41-drafter; r4d_ds41_sparse.hip):
 *                   0 off (today), 1 the compressing layers' decode-band attention (<= 48 rows) in the split-key WMMA form --
 *                   key chunks fixed by key index, a merge in ascending order with the o rope + fp8 round trip in it. Needs
 *                   RADIANCE_DS41_TSK=0 / 1 at load (the op's scratch sized; 1 starts it on). Rule B: deterministic and
 *                   batch-invariant against its own reference, not the decode band's bits. Where it serves a pass, ds41_attn_dec's
 *                   form choice does not apply (the decode band's forms are not issued).
 *   pp_fol_reserve  engine, the two-node FOLLOWER (tp8 loop IDEAS #9; 93 here, after draft_head_cut): 0 off, L = 1 .. 63 -- a BG
 *                   newcomer's body (a BG lane's split pass, RADIANCE_PP_BG_LANE) holds its parts from layer L until another BG
 *                   lane's frame arrives or RADIANCE_PP_FOL_RESERVE_MS (default 300) pass, every other frame running meanwhile.
 *                   RADIANCE_PP_FOL_RESERVE=L on the follower starts it at L; the follower takes the leader's request (its own
 *                   check: L a declared segment boundary inside W(h, t), a BG lane there; the leader checks the range only).
 *                   Order only: a pass's later segments go later, never another pass (rule A, as M4's segment gaps).
 *   pp_lead_seg     engine, the two-node LEADER (tp8 loop D32 = LSP; 94 here, after pp_fol_reserve): form + 16 x stride. Form 0 -- a BG
 *                   lane's step runs its leader head / tail whole (BEST's program beside the declared boundaries); 1 -- M9 as built
 *                   (RADIANCE_PP_LEAD_SEG_AHEAD as its env); 2 -- DECODE FIRST: a decode tail whose X2 landed goes before the BG
 *                   step's next segment (its lane's next head at the round's top, before that segment too), one BG segment in
 *                   the stream at a time, and a BG step runs its parts whole while no decode lane has a step in flight (a lone
 *                   prompt: the cold cells). Stride s (1 .. 15; 0 = 1): only every s-th declared boundary splits the part, so one
 *                   start with RADIANCE_PP_LEAD_SEG=1 compares k = 1 / 2 / 3 / 5 (v = 2, 34, 50, 82). Needs RADIANCE_PP_LEAD_SEG=k
 *                   on the leader at start (else only 0 is taken); its start value RADIANCE_PP_LEAD_SEG_FORM (default 1 =
 *                   today's M9 with the env set). Order of issue only, never a step's composition (rule A, as M9).
 *                   + 256 (tp8 loop D36): no band passes -- under RADIANCE_PP_BAND=1 a fresh BG step runs W(h, t)'s (the band layers
 *                   stay declared), so one start compares P28's band (with RADIANCE_PP_LEAD_SEG_BAND=1: its head in these segments)
 *                   with none: v = 2 vs 258, 0 vs 256.
 *                   + 1024 x N (tp8 loop D49b, N 1 .. 63): forms 1 / 2 segment a BG step only while the decode lanes' last steps
 *                   decoded <= N sequences (Scheduler::decoded_seqs summed over the decode lanes); above N the step's parts run
 *                   whole as under form 0 -- so ONE value segments at c8 (the leader's BG head stops both decode lanes there,
 *                   lq218) and keeps c16 / c32's whole parts (lq207: segments -1.7..-6.4 % there). 0 = no load rule.
 *                   Position-order guard (tp8 loop F81, on unless + 65536): a step whose prompt entries are not all WHOLE FRESH
 *                   prompts (context 0, the prompt's last row, no snapshot / replay) runs its parts whole -- a piece of a longer
 *                   prompt in segments let a later piece's head / tail run before its remaining segments (lq225 'all': layer 8's
 *                   compressed-KV copy differed). + 65536 = no guard (the F75 / F81 form, a negative control only).
 *   pp_seg_set      engine, the two-node FOLLOWER (tp8 loop D33; 95 here, after pp_lead_seg): which of the follower's declared
 *                   segment boundaries (RADIANCE_PP_SEG_LAYERS, at most RADIANCE_PP_SEG_MAX - 1 of them) split a pass: n + 64 x s,
 *                   n 0 .. 31, s 0 .. 7 -- every s-th boundary inside W(h, t) (0 = 1: all), then the first n of those (0: all
 *                   of them). 0 = every declared boundary (the start's program). With RADIANCE_PP_SEG_MAX=32 and SEG_LAYERS=1 at
 *                   W(10,32): 15 = 11..25 (the program before D33: [25,32) whole), 0 = 11..31, 128 = 12, 14 .. 30 (= SEG_LAYERS=2's
 *                   set). A body reserve's boundary (pp_fol_reserve) splits the pass whatever the set. RADIANCE_PP_SEG_SET=v on the
 *                   follower starts it at v; the follower takes the leader's request (its own check: boundaries declared; the
 *                   leader checks the range only). Order only: where a pass's segments end, never a pass's ops (rule A, M4).
 *   exl3_x3d_pf     exl3r4d (A10, ds41-x3d-pf 12.11.; tp8 loop PX1 on the served plugin line ds41-u14-band 4fd50e4; 96 here, after
 *                   pp_seg_set): 0 (today) or 1 -- K = 2's prefill-band (M > 16) map-form GEMM decodes a lane's eight trellis states
 *                   from ONE word pair (decode_frags_x3d, the decode band's X3D-F form): the same f16 weights, each output's WMMA
 *                   order unchanged -- the same bytes (Xeon GPU2: y at M 17 / 64 / 1,150 / 4,096 identical to 0). -1 when no loaded
 *                   object serves it (an exl3r4d before 4fd50e4).
 *   pp_rband        engine, the two-node LEADER (tp8 loop P41, the HEAD band on the follower; 100 here, after pp_merge_ms): v = p + 16 x
 *                   phase (+ 256): a lone prompt chunk i of a sequence with i % p == phase runs as a REVERSE pass -- the leader's head over
 *                   [0, h - 1) + layer h - 1's key chain, the follower from h - 1 (X1 of W(h - 1, t)); + 256: never the chunk before the
 *                   last; 0 = none; -1 = the start's RADIANCE_PP_RBAND_EVERY. Needs the plugin's reverse band (RADIANCE_DS41_PP_RBAND=1 on
 *                   both nodes, whose every prompt pass crosses layer h - 1's window keys); else no pass changes. Read at each lane step's
 *                   head; the same TP4 functions on either node (rule A), the follower's window copy whole for every reversed chunk.
 *   sched_srf       scheduler (tp8 loop P44, upstream 67cf57b8 'concurrent prefills take the span one at a time'; 101 here, after
 *                   pp_rband): 0 -- today's plan; 1 -- in each scheduler (one process, or each lane of a pipeline) running prompts with no
 *                   decode row and no admission possible take the step one at a time, the fewest prompt rows left to plan first: that
 *                   one is planned alone (its lone prefill's span / chunk plan), the others sit the step out (no share of it); the one
 *                   step after a request finished beside others is planned as today (a follow-up turn waits a shared step, not a
 *                   span); 2 -- 1, and across the decode lanes of a pipeline while no lane has a decode row: of every decode lane's
 *                   running prompts (rows left to plan) and waiting prompts (whole prompt) only the fewest plans prompt rows -- the
 *                   others sit out or stay queued, a waiting one is admitted into a step of its own -- and its chunks go over the
 *                   lanes as a lone cold prompt's (a wide span piece too: the borrowers' prompts sit out). Each prompt's chunks are
 *                   its lone plan (exact as a lone prompt's). Unset: the start's RADIANCE_SCHED_SRF (0 / 1 / 2).
 *   aql_hdp         core, the AQL backend (tp8 loop U1 = upstream 8f2e511f's first half; 102 here, after sched_srf): 0 -- a store
 *                   fence in front of a doorbell, as before; 1 -- the fence, then a store to the card's host data path flush register
 *                   (HSA_AMD_AGENT_INFO_HDP_FLUSH) in front of every doorbell (a live packet's publish and a played run's ring), so the
 *                   kernel arguments and chain records written into VRAM through the BAR are there before the packets that read them
 *                   are announced. Order of host writes only: no packet, argument or kernel changes (rule A). A card whose arguments
 *                   live in host memory, or whose driver gives no register, flushes nothing. Both nodes of a pipeline (a follower
 *                   switch). Unset: the start's RADIANCE_AQL_HDP_FLUSH (0 / 1).
 *   pp_tband        engine, the two-node LEADER (tp8 loop D39, the TAIL band; 97 here, after exl3_x3d_pf): 1 -- a BG lane's step of
 *                   fresh prompts runs as a tail band pass (the follower over [h, t - j) + layer t - j's key chain, the leader's tail
 *                   from t - j); 0 -- such a step runs W(h, t)'s (the band layer stays declared on the leader, so the KV pool is the
 *                   same in both arms); 2 (tp8 loop D39b) -- 1 + a step of prompt rows only on ANY lane (a lone cold prompt plans
 *                   on its home decode lane) + a prompt's LATER chunks while every chunk of it so far ran as a tail band pass (the
 *                   leader holds the band layer's keys of all its rows): the cold prompts' chunks, with RADIANCE_PP_BAND_MAX_ROWS
 *                   at or above the chunk (4160). Needs RADIANCE_PP_TAIL_BAND=1 or 2 on the leader at start (its start value; else only 0 is taken)
 *                   and the plugin's tail band (RADIANCE_DS41_PP_TBAND=1 on both nodes). Read at each BG step's head; never a pass's
 *                   ops (both forms issue the published ops: rule A, as P28's band).
 *                   3 (tp8 loop D46, needs the plugin's tail copy) -- 1 + a decode lane's step while a BG step is in flight when every
 *                   sequence of it is held (core/sched/tcopy.h). 4 (tp8 loop D50) -- 3 in EVERY stretch; 4 + 1024 x N (N 1 .. 63) -- 3,
 *                   and in a clean stretch only while the decode lanes' last steps decoded > N sequences. At --pp-cut h,t+1 a decode
 *                   band pass is W(h, t)'s decode: 4 is the in-process control of the published cut, 3 puts layer t on the follower in
 *                   the leader-bound clean stretches (lq222 D45: L 93-97 / F 82-90 % working at c4 .. c32) and on the leader in the
 *                   follower-bound BG ones, 4 + 1024 x N keeps it on the leader in clean stretches above N (c16 / c32).
 *                   5 (tp8 loop D51) -- a held decode step bands while the FOLLOWER's card worked more than the leader's over the last
 *                   RADIANCE_PP_TBAND_BOUND_MS (default 200) by > RADIANCE_PP_TBAND_BOUND_H permille (default 20; the follower's share
 *                   from its heartbeat load report, RADIANCE_PP_LOAD_REPORT_MS=N on the follower, RADIANCE_PP_NODE_IDLE on both), not
 *                   while the leader's did, else as the last step; no fresh report -> 3's rule. Where the band layer runs only (rule A).
 *   draft_head_cut  engine (DHD, ds41-drafter round 11; 92 here, after ds41_tsk (82 on ds41-drafter, after draft_cost_age); Engine::issue_block_drafter): 0 off (today),
 *                   1: with RADIANCE_DRAFT_HEAD_CUT=1 at start, a query pass at a block drafter's own block (every row
 *                   proposing, block = depth: DSpark) runs its head and walk on the first D rows of each block, D = the head
 *                   depth in force under the adaptive window; the verify of the step issued ahead reads those D. Starts 0.
 *                   Exact: the first D proposals are the same tokens (a row's head row and the walk's first D steps).
 *   exl3_dng        exl3r4d (SPB-G, ds41-etp-spb-plug; 76 here, 75 on ds41-etp-spb): 0 (today) or 2 / 4 / 8 -- the K = 2 (X3D-F) and K = 2.5 (K25U)
 *                   down kernels take that many 128-column blocks a workgroup (ceil(40 / G) x slots workgroups instead of
 *                   40 x slots), each block the one-block workgroup's code on the same data: every output byte is
 *                   today's. -1 when no loaded object serves it.
 *   ds41_moe1       deepseek41 (lever P, ds41-p1pass; 72 here after ds41_wmk, 71 on ds41-p1pass): 1 a step that is ONE decode segment of
 *                   17 .. 48 rows runs its MoE as ONE pass -- the router, the shared arm, the gather and the all-reduce
 *                   once, the routed EXL3 experts through moe_exl3_gate_up_dk / moe_exl3_down_dk (the decode kernels over
 *                   the whole pass: an expert decoded once), which write per (token, slot) the bytes of the <= 16-row
 *                   pieces ds41_bi 2 / 4 / 6 issue; 0 the pieces (today). A step with a prefill segment keeps the pieces.
 *                   RADIANCE_DS41_MOE1=0 / 1 declares the two ops beside every trunk layer's EXL3 pair and starts at
 *                   that value; unset declares nothing and 1 is refused. Exact (a decode row keeps its alone bytes).
 *   route_copy_ov   core (lever RCO, ds41-launch; 70 here (68 on ds41-launch), after ds41_mix_fin; Ctx::haz_mark at recording): 0 off (today:
 *                   a routed layer's report copy -- the card-side copy of its expert counts into the routing row,
 *                   Ctx::route_report_impl -- is an op-less dispatch, so haz_mark plays it ordered AND opaque, and the
 *                   dispatch after it waits for it to finish: on deepseek41 two such copies a routed layer, before the
 *                   routed GEMMs' prep and before the next layer's post-collapse norm, 80 a decode pass); 1 the copy is
 *                   recorded with its two ranges (reads the counts source, writes its routing row), so it stays ordered
 *                   behind whatever writes its source (the scatter) or anything opaque, and the next dispatch may start
 *                   unordered beside it when it touches neither range. Nothing in a pass reads a routing row but the
 *                   pass-end flush (route_flush: an op-less copy, ordered behind everything), and the acquire rule
 *                   treats the copy as before (a window it cannot see into). Launch mechanics only: the same kernels on
 *                   the same bytes; the routing rows and the heat engine's histograms are the same. A change re-records
 *                   every pass (the epoch), as aql_acq's does. RADIANCE_AQL_ROUTE_OV=1 at start starts it on. GET "rco":
 *                   in_force, and since start the passes recorded under it, the copies tracked and the dispatches after
 *                   one that play unordered (each recording counts once).
 *   ds41_f32dec     libr4d (lever SPD-F, ds41-etp-spd; 77 here after exl3_dng, 73 on ds41-etp-spd): the decode band's (<= 63 rows) f32
 *                   projections in wider tile forms -- 1 the router's fused launch (router_gemm_f32_scored_topk_scatter) and
 *                   gemm_nt_f32 (the compressor's kv | gate), 2 the router only, 3 gemm_nt_f32 only; 0 the stock rule (today).
 *                   Every form keeps each output's stock arithmetic: the same bytes. RADIANCE_DS41_F32DEC at load.
 *   exl3_xr         exl3r4d (lever XR, ds41-etp-xr, 73 there; SPEED-C order 3, ds41-etp-spc-plug; 78 here after ds41_f32dec):
 *                   gate_up's map form: the order of a chunk's groups -- 0 longest first (today), 1 VRAM-read first, 2 host-read
 *                   first, 3 INTERLEAVE (SPEED-C: the host-read entries spread evenly over the chunk; 11 / 19 / 27 over its first
 *                   3/4 / 1/2 / 1/4); bit 2 XR's ring copy (only with RADIANCE_DS41_XRING). The same entries in another order:
 *                   the same bytes. Needs the host pools at bringup (host_pools / rad_host_pool_ranges).
 *   ds41_wmk        libr4d (lever WMK, ds41-wmk2; 71 here, after route_copy_ov): 1 every dense GGUF GEMM of <= 48 rows
 *                   (gemm_nt_ggml, logits_gemm_ggml, gemm_nt_ggml_pair as one launch, the K1 folds a / e after their
 *                   producer's own launch) in the part-order WMMA form (gg_wk_kernel: K split into P = 8 / 4 / 2 / 1 parts
 *                   by K alone, each part the WMMA form's arithmetic, the parts' f32 partials added in part order and
 *                   rounded once). A ONE-TIME REFERENCE CHANGE (user OK 13.11.2026): the bytes are not the decode band's;
 *                   a row's bytes do not depend on M, its place or the launch geometry. Above 48 rows the stock WMMA /
 *                   GPF forms run as before. 0 = today's paths. RADIANCE_DS41_WMK=1 at load starts it on. GET "wmk":
 *                   in_force, launches / rows issued in the form, calls declined to today's path (every rank; recorded
 *                   passes replay without issuing).
 *   sched_tail_grid scheduler (lever G, ds41-tailgrid; 73 here, after ds41_moe1; Scheduler::tail_checkpoint): 0 off (today:
 *                   under --prefix-resume exact a prompt's tail snapshot is where its last chunk starts on the resume
 *                   grid -- every 4096 tokens from 2048 on the DS line -- so a follow-up turn re-prefills up to one grid
 *                   step of rows the cache already holds); F = 128 / 256 / 512 / 1024 / 2048: the tail snapshot of a plain
 *                   prompt of N tokens is at the deepest multiple of F at or below N - 128, when that lies past the grid
 *                   point (so the prompt's last chunk is cut there, each part >= 128 rows: the row count above which no
 *                   kernel form of the line depends on a piece's rows, option D's floor, sched_bi_chunk 3 / 4), and the
 *                   next turn resumes there: it re-prefills 128 .. 128 + F - 1 old rows instead of 1 .. 4096. The
 *                   snapshot is a chunk's end like every other (linear state, window and n-gram state as its last row
 *                   leaves them) and one of lever PSK's targets (its cone is run), so the hit restores what a cold run
 *                   holds there; from it the request runs to the end of the cold piece that holds it (cut where option D
 *                   cuts) and goes on on the cold run's grid. A request latches the value at its admission (a change
 *                   never moves the targets of a prompt in flight); inert (counted) where F is not a multiple of the
 *                   quantum and a divisor of the interval and the grid, or the resume is not exact. Not on a cone replay,
 *                   a media / embedding / scored request or a runtime window. RADIANCE_SCHED_TAIL_GRID=F at start.
 *                   GET "tailgrid": in_force, latched (requests), tails / tail_rows (fine tail snapshots planned and the
 *                   rows between each and its prompt's end), resumes / resume_rows_saved (hits resumed off the grid and
 *                   the rows below them the grid point would have re-prefilled), rejoins (plans from an interval
 *                   boundary off the grid kept inside the cold piece; counted a plan, not a step), inert (admissions
 *                   where F does not fit the geometry), declined (a fine snapshot within 128 rows of a prompt's end not
 *                   resumed at, or a request's fine tail dropped beside a shared head's snapshot).
 *   sched_row_cap   scheduler (lever CAP48, ds41-cap48, merged into ds41-int10 after ds41_arcoded: a cap on a step's decode rows): 0 off (today); N = 1 .. 4096 a
 *                   step's decode rows (every decoding sequence's own row + its drafts) are held to N by trimming drafts,
 *                   the deepest proposals first (equal depths: the later sequence in the plan's priority order first),
 *                   never a sequence's own row. At N = 48 every decode piece of the step stays in the decode band's
 *                   kernel forms (gemm_nt_ggml's <= 48-row GEMV, attention's decode band, index_score's scalar dot), whose
 *                   rows are batch-invariant. Prefill rows are not counted, and every prefill piece is planned as
 *                   without the cap (the trimmed rows' budget is not handed on). A step whose decoding sequences alone
 *                   exceed N (more than N at depth 0: --max-num-seqs > N) is left as planned (noted once). Both the step
 *                   planned after a commit and the one issued ahead are capped. Exact: only how many drafts a step
 *                   verifies moves, and the verify keeps the output (greedy, or a seeded sample whose rows the drafter
 *                   does not couple; under draft_sample >= 1 at T > 0 the coupled rows keep the target's law, as at
 *                   every other depth choice). RADIANCE_DECODE_ROW_CAP=N at start is the value until the switch is set
 *                   (unset / 0: off). Read at every step planned. GET "cap": the cap in force, steps_capped,
 *                   drafts_trimmed, ahead_capped (of them, steps issued ahead), steps_over (left: the sequences alone
 *                   exceed it), steps_gt48 (steps whose decode rows exceed 48, at any setting), max_rows (the most decode
 *                   rows a step carried), decode_steps (steps with decode rows).
 *   ds41_mix_wv     libr4d (lever 1U-MX, ds41-int11, appended after sched_row_cap): 0 off (today: mhc_mix's split kernel at
 *                   decode heights, <= 8 rows a launch, runs 8 waves a chunk, three of the 24 dots a wave); 12 / 16 / 24 the
 *                   same launch with that many waves a chunk (two / two / one dot a wave; the sum of squares on wave
 *                   24 % WV). Exact: a partial (row, chunk, dot) is the same sum in the same order whichever wave forms it
 *                   (mix_split_kernel's note: lane L the columns L, L + 32, .. from zero, unfused adds, r4d_wave_sum), and
 *                   the finish is unchanged. RADIANCE_DS41_MIX_WV=N at load starts it at N. GET "i11".mx counts the
 *                   launches it took (every rank).
 *   ds41_gq         deepseek41 (lever 1U-GQ = K1 fold b, ds41-int11): a mask -- 1 the query's q_a and the latent kv
 *                   projection (both GEMVs over the attention norm's output, one weight type a layer) as ONE launch, 2
 *                   attention_output_a's two group GEMVs (g0 + g1) as one launch, 3 both; 0 the separate launches.
 *                   gemm_nt_ggml_pair: lever D2's multi-row form with the two weights' rows side by side in one grid,
 *                   each output's operations exactly D2's (any form gives the same bytes), decode band only (above it,
 *                   or with D2 off, the two launches). RADIANCE_DS41_GQ=1|2|3 declares the pair ops (where a library
 *                   serves them) and starts at that value; unset declares nothing and >= 1 is refused.
 *   ds41_e2         deepseek41 (lever 1U-E2 = E2 / audit 6, ds41-int11): 1 the Engram kv projection at a decode-band
 *                   pass (<= 48 rows) computed by output columns over the ranks -- rank r the rows [r N/W, (r+1) N/W) of
 *                   the replicated weight (a view, nothing loaded twice) into a [rows, N/W] part -- then one
 *                   row-interleaved all_gather into engram_kv; 0 the whole GEMV on every rank. Exact: each output's dot is
 *                   gemm_nt_ggml's per-output sequence on a row slice, and the gather only copies.
 *                   RADIANCE_DS41_E2=1 declares the part, the GEMV and the gather (and starts at 1); unset declares
 *                   nothing and 1 is refused. GET "i11".gq / .e2 carry the two levers' issue counts (rank 0).
 *   sched_cb_hold_ms  scheduler (lever CBH, ds41-int10b bafca0c, merged into ds41-int11 after ds41_e2: co-batch hold): 0 off (today, byte
 *                   for byte); H = 1 .. 60000 the admission of waiting newcomers is held while at least two decoding
 *                   sequences run, so several newcomers start in ONE step (one link-bound host-expert read for 2-3 of
 *                   them). A hold covers fresh requests only (waiting, not preempted, no media, not an embedding, never
 *                   asked by an admission before); any other waiting request means no hold. It ends -- and the step
 *                   admits exactly as without the switch -- when sched_cb_hold_k newcomers wait, when fewer than two
 *                   sequences decode (an idle server is never held), or H ms after the oldest one's arrival. A request
 *                   is held at most once: every newcomer a release finds waiting is asked as today from then on.
 *                   While a hold stands, the step issued ahead (step_next) keeps running behind the step in flight, as
 *                   it does with nothing waiting. Admission order and every piece stay as sched_bi_chunk / sched_noa
 *                   plan them; only the step a newcomer is admitted in moves. Exact: scheduling only (under D3 + NOA
 *                   every piece is a whole alone piece wherever it runs). RADIANCE_SCHED_CB_HOLD_MS=H at start is the
 *                   value until the switch is set (unset / 0: off, nothing logged). Read at every step planned.
 *   sched_cb_hold_k   scheduler (lever CBH): 2 .. 64, the newcomers waiting that end a hold (default 2:
 *                   RADIANCE_SCHED_CB_HOLD_K at start, else 2). GET "cbh": in_force_ms, k, holds, by_k, by_timeout,
 *                   by_idle, by_other (a hold ended by a request that may not be held, the switch turned off, no
 *                   newcomer left, no admission possible), hold_ms (the holds' summed wall), held_steps (steps planned
 *                   while a hold stood, issued ahead included), cob_steps / cob_newcomers (steps that admitted >= 2
 *                   waiting requests, and those requests), single_steps (steps that admitted one) -- the last three at
 *                   any setting.
 *   gg_gemv_m16     libr4d (lever A4, ds41-a4; 64 here, after ar_xpush): 0 off (gemm_nt_ggml / its pair / folds a and e /
 *                   logits_gemm_ggml in the decode band take lever D2's form as with gg_gemv 2 alone); 1 under gg_gemv 2 a
 *                   call of M <= 16 rows takes the A4 table's form where it has an entry (the XP slab one ahead, the grid
 *                   fit's waves a block, H1R2, larger MT; libr4d r4d_ds41_ggml_mr.hip mr_choose). Exact: tiling, lane
 *                   map, loads and pipelining only, each output D2's operation sequence (the stock kernel's bytes, every
 *                   row count). RADIANCE_DS41_GG_M16=1 at load starts it; RADIANCE_DS41_GG_M16_FORMS=FILE adds a
 *                   measured table (r4d_selftest --perfm16) ahead of the compiled one.
 *   ds41_qnfold     deepseek41 (lever K1 fold a): 1 the query's rmsnorm (q_a_norm) computed in q_b's GEMV activation
 *                   staging (rmsnorm_gemm_nt_ggml, decode band), 0 rmsnorm + gemm_nt_ggml as before.
 *                   RADIANCE_DS41_QNFOLD=1 declares the fold beside the pair (and starts at 1); unset declares nothing
 *                   and 1 is refused. Exact: the same bytes in q (and in the normed rows the indexer reads).
 *   ds41_swfold     deepseek41 (lever K1 fold e): 1 the shared expert's swiglu_clamped computed in its down GEMV's
 *                   activation staging (swiglu_clamped_gemm_nt_ggml, decode band), 0 swiglu_clamped + gemm_nt_ggml.
 *                   RADIANCE_DS41_SWFOLD=1 declares it (starts at 1); unset: 1 refused. Exact.
 *   draft_ctxskip   the core's (a windowed block drafter; the depth-0 context skip): 1 a block drafter's context pass
 *                   is skipped on a plain decode step (every row one decode token) while the head does not run (depth 0,
 *                   not a probe), the trunk's tapped rows kept in a ring on the card, and the drafter's window refilled
 *                   from them (context passes over the kept rows, the last `window` a sequence) before the head next
 *                   runs, on any step that cannot skip, when the ring is full, before a checkpoint carrying the drafter's
 *                   window, and after a switch back to 0; 0 the context pass every step as before.
 *                   RADIANCE_DRAFT_CTXSKIP=0 | 1 at start sets it up (the ring allocated) and starts at that value;
 *                   unset sets nothing up, the issue is today's, and 1 is refused. Exact for the target: the drafter
 *                   only proposes and every emitted token is the target's (core/engine_draft.cpp).
 *
 *   dspark_conf     engine (ds41-acc, lever C1): what a chain block drafter's confidence plane does
 *                   (rad_drafter_confidence; deepseek41 with RADIANCE_DS41_DSPARK_CONF): 0 nothing (the plugin
 *                   issues no head, the engine reads nothing: today's passes); 1 the reference rule -- each
 *                   sequence verifies the longest prefix of its proposal whose sigmoid(logit) >= 0.5, in place
 *                   of the adaptive window's stop; 5..95 the same at threshold v / 100; 101, 105..195 the same
 *                   rule capped by the window (min of the two; 101 = 0.5); 2 observe -- the head runs and its
 *                   calibration is counted (/stats draft_conf), nothing is cut. A gate waits for the query
 *                   pass before the step issued ahead is built (the cut is a row count). Exact: it changes how
 *                   many drafts a verify carries, never a proposal or an emitted token. Nonzero is refused
 *                   where no confidence plane is declared.
 *   dspark_alt      engine (ds41-acc, lever T1): 1 the drafter's alternative branches (rad_drafter_alternatives;
 *                   deepseek41 with RADIANCE_DS41_DSPARK_ALT) are computed and compared with the tokens the
 *                   target emits -- a shadow of a tree that branches at the first draft, counted under
 *                   /stats draft_conf.shadow, never verified; 0 nothing. 1 refused where none is declared.
 *   dspark_conf_rows engine (ds41-small: dspark_conf's load gate): 0 the confidence plane acts at every drafter
 *                   cycle (as ds41-acc measured it); N in 1..64 only at a cycle whose step decoded at most N
 *                   sequences -- above that the engine neither reads the plane nor waits for it (no cut, no host
 *                   wait before the step issued ahead), as at dspark_conf 0. Exact as dspark_conf: verify counts
 *                   only. Nonzero is refused where no confidence plane is declared.
 *
 *   draft_sample    engine (lever SD, sampled drafting, 11.11.2026; the user's GO: distribution-exact, NOT byte-identical
 *                   to non-speculative sampling at temperature > 0): 0 today's rule -- greedy drafts, a draft accepted
 *                   when it equals the target's own sampled draw at its RNG coordinate (core/sample/accept.h); 1 a sampled
 *                   request's drafts are drawn from the drafter's law Q (deepseek41: the W1 walk's eight best keys,
 *                   softmax at the request's temperature, x ~ Q at the request's seed, r4d_ds41_wsamp_math.h) and the
 *                   verify keeps x with probability min(1, P(x) / Q(x)), else draws from norm(max(0, P - Q)) (the
 *                   sampler's mtp_couple_verify); 2 .. 200 the same with Q at the request's temperature x v / 100.
 *                   A greedy request (temperature 0 / top_k 1) drafts and verifies as at 0 at every value, so
 *                   temperature 0 stays byte-identical. A prompt-lookup proposal never couples. Needs --draft-coupling
 *                   on and a drafter whose walk declares the coupling planes (refused otherwise); RADIANCE_DRAFT_SAMPLE
 *                   at start (unset: 0). The counters are GET's "sample" object.
 *                   A serial MTP head declares the planes too: the Qwen line's head samples x ~ Q from its final
 *                   reranked top eight a round (the propose op over the head's own shortlist), and that op's Q is at
 *                   temperature 1 -- its declaration has no per-row q_temp column -- so on the Qwen line 2 .. 200
 *                   change nothing and 0 / 1 are the values the comparison runs.
 *
 * "epoch_bump": 1 in a request starts a new epoch without changing a switch, so an A/A block pair re-records
 * exactly as an A/B pair does.
 *
 * A plugin takes part by exporting (each optional but the first)
 *   extern "C" int rad_fn4_switch(const char* name, int value)    apply: 1 applied, 0 not its switch, < 0 refused
 *   extern "C" int rad_fn4_accepts(const char* name, int value)   check only: 1 it would apply it, 0 not its switch,
 *                                                                 < 0 its switch but not that value
 *   extern "C" int rad_fn4_value(const char* name, int* applied)  1 and the value it applies, 0 not its switch
 * The kernel and architecture plugins are dlopen'ed RTLD_LOCAL, so the core finds the hooks in every loaded object
 * through its own handle (fn4_switch.cpp). */
/* THE QWEN FLASH-NEXT LINE'S SWITCHES (qfn-on-ds 20.11.2026: fn4-x3-pf 6fdca84a's registry, carried over as it was; numbered
 * after the DeepSeek line's from kQwenFirst). Their start value is their environment variable as that line read it (env_val:
 * unset / empty / 0 -> 0, a number > 1 as given, else 1), GET reports the applied value, and a request is checked against
 * that line's ranges. The text below is that line's header, unchanged:
 *
 *
 * A switch is set from the environment at start (RADIANCE_FN4_*), and may be changed while the server
 * runs through POST /admin/fn4. A change is queued by the server thread and applied by the scheduler
 * thread at the next step release (Engine::prepare_release), while every rank thread is parked, so all
 * ranks issue each step under one setting. Every applied change advances an epoch that Ctx::pass_key
 * mixes in, so no recorded pass from before the change is played after it.
 *
 *   no_route        core (Ctx::route_report): no routing reports                  RADIANCE_FN4_NO_ROUTE
 *   gather_inv      architecture plugin (rad_fn4_switch): the fused gather inverse RADIANCE_FN4_GATHER_INV
 *                   -- runtime changes need RADIANCE_FN4_SWITCHABLE=1 at start (both paths declared)
 *   hc_fusedown     libr4d (rad_fn4_switch): hc_read's folded down reduce          RADIANCE_FN4_HC_FUSEDOWN
 *                   -- 1 the first tail, 2 the low-register tail (v2)
 *   hc_normwave     libr4d (rad_fn4_switch): hc_read's wave norm scales            RADIANCE_FN4_HC_NORMWAVE
 *                   -- 1 at every row count, N >= 2 from N rows
 *   draft_adaptive  scheduler: --draft-window adaptive (1) or fixed (0); -1 = the configured window
 *   hc_writevec     libr4d (rad_fn4_switch): hc_write eight elements a thread      RADIANCE_FN4_HC_WRITEVEC
 *                   -- 1 at every row count, N >= 2 from N rows
 *   hc_readv        libr4d (rad_fn4_switch): hc_read's faster forms, a mask         RADIANCE_FN4_HC_READV
 *                   -- 1 the decode tiles (17-64 rows), 2 PF2's down product (prefill), 4 PF2's norm scales in the down product,
 *                   8 the norm scales from the preceding hc_write (W1b; the trunk hands them over only when started with
 *                   RADIANCE_FN4_HC_SS=1, which declares their buffer), 16 / 32 / 48 the codes stage at 2 / 4 / 5 groups a
 *                   wave (W2); 64 / 128 / 256 / 512 / 1024 the bi_dec kernel-A' forms (G16, PF2 column split, G16p, scales
 *                   once, G16q); 2048 / 4096 / 6144 (qfn-on-ds lever B3R, 20.11.2026) kernel B3 under bi_dec past 16 rows
 *                   with 2 / 4 / every 16-row group(s) a block, W_up loaded once a block (the same bytes); 8192 (qfn-on-ds lever
 *                   HWC, 21.11.2026) hc_write's chained forms up to 128 rows (the same bodies); 16384 (qfn-on-ds PF probe HCF,
 *                   Qwen loop round 28) every decode read of more than 16 rows reads 16 (WRONG BYTES, timing only); 32768
 *                   (qfn-on-ds lever HCX, Qwen loop round 34) kernel A' with RADIANCE_FN4_HC_X (5) W_down tiles a block, N
 *                   built once a block, from RADIANCE_FN4_HC_X_MIN (32) rows (the same bytes); 65536 (qfn-on-ds lever B3X,
 *                   round 34) kernel B3 with a 128-channel quantiser group a block, from RADIANCE_FN4_HC_B3X_MIN (32) rows (the
 *                   same bytes); 131072 (qfn-on-ds lever SSB, round 35; with bits 3 + 8) kernel A' takes the norm scales its
 *                   hc_write handed (`ss`) from 32 rows: no norm pass, no scale launch (the same bits); 262144 (qfn-on-ds lever
 *                   PLF, Qwen loop round 100; with bit 8) kernel A' as G16p from 17 rows instead of 32 (G16's two 16-row groups
 *                   take two rounds of blocks; the same bytes); 0..524287
 *   ar_lanethreads  libr4d (rad_fn4_switch): the prefill all-reduce lane's block    RADIANCE_FN4_AR_LANE_THREADS
 *                   width -- 0 the resolved tunable, 256 / 512 / 1024
 *   hc_upmix        libr4d (rad_fn4_switch): hc_read's up-mix tile                  RADIANCE_FN4_HC_UPMIX
 *                   -- value & 7 PF2's form (0 stock, 1-4), + 8 the 64-row decode tile pipelined
 *   ar_laneblocks   libr4d (rad_fn4_switch): the prefill all-reduce lane's blocks   RADIANCE_FN4_AR_LANE_BLOCKS
 *                   -- 0 the resolved tunable (4), 4..24 in steps of 4
 *   aql_acq         core (Ctx::haz_mark + the AQL replay): the address-based acquire rule, 0 off, 1 rule,
 *                   2 rule-w (cohbench2 7.11.: a CU can serve a line it stored after another CU rewrote it, so
 *                   rule-w is the safe one); -1 until set = RADIANCE_AQL_ACQ=rule | rule-w at start
 *   exl3_pfprep     exl3r4d (rad_fn4_switch): gate_up's prep in the EXL3 prefill band -- 0 the build's (the map,
 *                   then the prep by map entry), 2 the map and the prep by row in one launch; no start value (the
 *                   plugin reads no environment), so it is set through POST /admin/fn4 only
 *
 *   exl3_dz         exl3r4d (rad_fn4_switch): fn4 DZ at run time -- the decode band's spare workgroups zero their own
 *                   dead rows directly (1) or by the scan (0); a plugin built at EXL3R4D_DZ 2 takes both  RADIANCE_FN4_X3DZ
 *   exl3_bi         exl3r4d (rad_fn4_switch): fn4 BI -- the decode band computes every row as the prefill band does (no
 *                   EPIC in down, no small-M split-K in gate_up); 0 the adopted forms                RADIANCE_FN4_X3BI
 *   hc_bi           libr4d + qwen4exp (rad_fn4_switch): fn4 BI -- 1 hc_read up to 64 rows through one form family
 *                   (tiled from a single row, the one-tile K split, hc_norm_scale_kernel's scales: a one-time change
 *                   at 1..7 rows); 2 up to 64 rows through today's per-row kernels (bf16 mixing: today's alone bytes
 *                   kept); both: the architecture reads a step's decode rows / each prefill sequence alone; 3 the
 *                   E4M3 decode rows <= 8 a read (form G), the final read a sequence a read; 5 as 3, the connections
 *                   with the inject gains read the decode rows in one launch (bi_dec twin: form G / B3 in row groups
 *                   on grid.y, the same bytes; needs RADIANCE_FN4_BIDEC or RADIANCE_FN4_X3DUAL at start, else as 3);
 *                   0 today                                                                          RADIANCE_FN4_HC_BI
 *   bi_seg          architecture plugin (rad_fn4_switch): fn4 BI -- every trunk linear (LinearFP8) cut at the step's
 *                   segments (decode rows, each prefill sequence): a decode row's linears at its own height (the
 *                   narrow tiles, M-invariant to 64); 2 also the lm_head at each output row's alone height class
 *                   (a prompt's last row its own M = 1 launch: logits_gemm runs a matvec at M <= 2, WMMA from 3);
 *                   3 (20.11.) + the decode rows in one launch at any verify depth when they are >= 3 (a capped
 *                   step keeps the published depth's WMMA class); 0 one launch over the step      RADIANCE_FN4_BI_SEG
 *   att_bi          architecture plugin (rad_fn4_switch): fn4 BI -- a step's prefill sequences' dense attention each in
 *                   a launch shaped as its alone step's (its rows, its band, its table row and seqused), every sparse
 *                   sequence in launches of its own; 2 as 1, the sparse decode sequences in one launch whose split law
 *                   counts 1 + n_spec rows (libr4d split_rows; RADIANCE_FN4_BIDEC / X3DUAL declare it); 3 + a run of
 *                   dense decode sequences in one pinned launch; 4 (15.11.) + each sequence of a sparse step on the
 *                   path of its alone step's context bound (qwen/build2/LONGPROMPT.md); 5 (20.11.) + a DENSE
 *                   step (no sparse sequence) through the same per-sequence launches (its one attn_paged over
 *                   n_seq sequences splits a row's keys by n_seq); 6 (20.11., qwen loop round 3) + every sparse
 *                   decode row at any verify depth, alone too, on the depth-3 split law (split_rows 4): answers
 *                   the same at every draft depth (a depth rule's enabler); 7 (24.11., Qwen loop round 63, lever
 *                   DSP) + every DECODE sequence sparse at every context, alone and beside load (a decode row's path
 *                   no longer follows its verify block's start: the 1,024-key edge); 0 today's launches
 *                                                                                                  RADIANCE_FN4_ATT_BI
 *   arw_rows        architecture plugin (rad_fn4_switch): fn4 ARW -- the four-rank fused exact write / gather-write
 *                   (one-shot) only up to this many rows, above them the separate all-reduce (two-shot) and write;
 *                   byte-identical; 0 = today                                                      RADIANCE_FN4_ARW_ROWS
 *   sched_bi_chunk  core scheduler: fn4 BI -- a prompt's prefill chunk boundaries the same alone and beside other work
 *                   (ported from ds41-bi: 1 alone's boundaries, 2 the interval grid, 3 / 4 alone's pieces cut on the
 *                   interval / RADIANCE_SCHED_BI_GRID grid, >= 128 rows a side; 5 every prefill piece alone in its
 *                   step; 6 (15.11.) alone's piece whole where it fits beside other work, else alone in its step, never
 *                   cut); 0 today                                                                  RADIANCE_SCHED_BI_CHUNK
 *   exl3_dual       architecture plugin (rad_fn4_switch): fn4 BI-dual -- every trunk MoE layer's EXL3 down takes the
 *                   step's row bands (libr4d bi_band, exl3 interface v12): a mixed step's decode rows get the decode
 *                   band's bytes in the prefill band's pass; needs RADIANCE_FN4_X3DUAL=1 at start (declares the
 *                   bands)                                                                            RADIANCE_FN4_X3DUAL
 *   moe_pair        architecture plugin (rad_fn4_switch): fn4 P2x, a pipelined prefill step's two pieces through
 *                   ONE routed-expert pass (0 off, 1 the shared arm a piece after it, 2 the shared arms inside it);
 *                   needs RADIANCE_FN4_P2X=1 at start (the expert buffers declared two pieces tall). qfn-on-ds lever
 *                   P2S: under hc_sp 2 a step of an even number of full pieces pairs them ((0, 1), (2, 3)) in the SP
 *                   order; 3 = that order with each piece's own pass (exact, no P2X), 4 = the joint pair only where two
 *                   pieces follow it (K = 4: (0, 1) joint, 2 and 3 single)                         RADIANCE_FN4_MOE_PAIR
 *   ar_sdma         libr4d (rad_fn4_switch): fn4 SDMA-AR -- a prefill piece's lane all-reduce and SP's raw
 *                   reduce-scatter / all-gather move their peer bytes on the SDMA copy engines (the same fold, the
 *                   same bytes); needs RADIANCE_FN4_AR_SDMA set at start (0 / 1: builds the copy-engine contexts; such
 *                   passes stay untaped)                                                          RADIANCE_FN4_AR_SDMA
 *
 *   bi_wide         architecture plugin (rad_fn4_switch): fn4 BI wide (14.11.2026) -- the forms a step above 64 decode
 *                   rows takes, a mask: 1 the trunk's int8 linears over the decode rows in libr4d's gemm_nt_q_dec (the
 *                   narrow tile in 64-token groups: each row its alone bytes), 2 the hc reads' decode rows in one bi_dec
 *                   launch up to 128 rows, 4 the fused router up to 128 rows, 8 the fused attention / QSA prologues up to
 *                   128 rows; RADIANCE_FN4_BI_WIDE at start declares the forms (its value the start value); 0 today
 *                                                                                                  RADIANCE_FN4_BI_WIDE
 *
 *   sp_serial       architecture plugin (rad_fn4_switch): fn4 SP-serial (14.11.2026) -- a serial step's prefill rows (the
 *                   newcomer step, a lone prompt of up to a pass) take the sequence-parallel gated residual: the block's
 *                   reduce-scatter, the write and read on this rank's quarter of the rows (a prefill segment's part with the
 *                   segment's K split pinned), the all-gather and the codes on every row; the same bytes; needs
 *                   RADIANCE_FN4_SPSERIAL set at start (declares; its value the start value); 2 the step in two halves,
 *                   one half's collectives on the second lane beside the other half's write and read; 3 (qfn-on-ds
 *                   lever MX2, Qwen loop round 85): two runs for a MIXED step only, split nearest the middle where both
 *                   shard (2's fixed middle refuses most MIXED steps), a lone step one run; the same bytes; 4 = 3 +
 *                   its bound, the PF probe NOWAIT on the two-run steps (lane 0 never waits for lane 1: WRONG BYTES,
 *                   timing only); 0 today
 *                                                                                                 RADIANCE_FN4_SPSERIAL
 *
 *   hc_pinpf2       libr4d (rad_fn4_switch): fn4 SP-serial (14.11.2026) -- a read whose K split is pinned to a taller height
 *                   (SP's part reads) takes the PF2 form below 512 rows too, where its band holds the planes; the same bytes
 *                   (PF2 = the wide form at one split); 0 today                                   RADIANCE_FN4_HC_PINPF2
 *
 *   hc_plane        libr4d (rad_fn4_switch; Qwen loop round 88 lever HPR, QUEUE Q177): N 1..4 = PF2's decoded weight planes
 *                   (the prologue's mix_down fragment plane + mix_up bf16, the weights' bytes alone under hc_readv bit 3)
 *                   kept in N slots a (device, stream) of libr4d's own memory, keyed by the weights: a read whose planes a
 *                   slot holds skips the decode (a pipelined step reads each connection once a piece: at span 2 every
 *                   plane twice in a row); never while a tape is captured; the same bytes; 0 today RADIANCE_FN4_HC_PLANE
 *
 *   resume_cold     core scheduler (15.11.2026, qwen/EXACT-PRESSURE.md): a prefix hit answers as a cold run -- 1: the hit
 *                   resumes only at a snapshot where this prompt's idle cold prefill starts a chunk (Scheduler::cold_starts:
 *                   its own pieces from 0 with the alone span, keep_at 0), the deepest such at or below the hit
 *                   (HitCap::resume_at), and a head other prompts share (CacheHit::branch_at) takes no snapshot cut
 *                   (Request::checkpoint_at stays 0); 2 (qfn-on-ds lever TIP): as 1, and every piece start inside a
 *                   spanned chunk is a resume point too (a next turn that crosses a span resumes at the earlier prompt's
 *                   last piece start); 0 today                                                    RADIANCE_FN4_RESUME_COLD
 *   preempt_keep    core scheduler + KV manager (15.11.2026, qwen/EXACT-PRESSURE.md): a decoding request preempted for
 *                   KV is not recomputed -- 1: it publishes its prefix as today, gives up its whole blocks only
 *                   (KVManager::preempt_keep), keeps its state slots (linear with the replay copies, conv, QSA tail, PLE),
 *                   its partial last blocks, its card's StepSlot and its drafter state, and rejoins at the same position
 *                   once the pool holds its next verify (rejoin_kept: the cache's hit puts the whole blocks back, nothing
 *                   is prefilled); a hit the cache can no longer give falls back to today's recompute (counted); 0 today
 *                                                                                                   RADIANCE_FN4_PREEMPT_KEEP
 *   kvs_bi          arch + core (15.11.2026, qwen/KV-STREAM-EXACT.md): KV streaming (--kv-resident) exact under load, a mask
 *                   0..3 -- 1: a streamed group's decode sequences take their alone step's attention in every pass
 *                   (sparse, launches of their own rows through att_bi's per-sequence path, on the ring and on the stage;
 *                   rad_block_attn_gated_fp8.h); 2: the residency maps are reset when a staged pass begins on the aliased
 *                   stage, so its streamed store never writes a ring slot's offset inside the stage (core/kvstream/
 *                   stage.cpp); 0 today                                                              RADIANCE_FN4_KVS_BI
 *   kvs_vic         libr4d (16.11.2026, qwen/KV-STREAM-EXACT.md): kv_resolve's victims by order-keeping compactions of
 *                   the ring (a free list, CLOCK in rotations) instead of thread 0 walking it slot by slot; the same
 *                   placement (libref's); 0 today                                                    RADIANCE_FN4_KVS_VIC
 *   qsa_split       architecture (16.11.2026, qwen/QSA-SPLIT.md): the QSA indexer's score and selection split, a mask --
 *                   bit 1 across the ranks by block range (all_gather + exact merge), bit 2 in chunks on one card at any
 *                   decode height; the same table byte for byte; RADIANCE_FN4_QSA_SPLIT at start declares; 0 today;
 *                   bit 4 = lever QRD (Qwen loop round 71): by ROWS across the ranks -- a rank scores + selects its quarter of
 *                   a decode-height step's rows over whole histories, three all_gathers place the slices (the same table);
 *                   RADIANCE_FN4_QRD=1 at start declares it; bit 64 (qwen4-bkshe) = lever BKSH's wide
 *                   shard select beside bit 32 (one workgroup a row from 256 rows); bits 128 / 256 / 512 reserved (the BKSH follow-ups:
 *                   the QNP-shard audit, the bound-first exchange, the gather lane); range 0..1023
 *                                                                                                    RADIANCE_FN4_QSA_SPLIT
 *   sp_ple          qwen4exp (16.11.2026, qwen/SP-SERIAL-EXACT.md): a pipelined SP-hc step keeps the layers before the
 *                   PLE's replicated (their all-reduces, whole-row reads and writes), so the PLE reads the whole stream
 *                   on every rank and every rank leaves the same convolution window; 0 today            RADIANCE_FN4_SP_PLE
 *   rg_tail         libr4d (qfn-on-ds lever RGT, 21.11.2026): the fused decode router (router_gemm_topk_scatter) ranks
 *                   each 16-row tile's rows in that tile's last block and sorts in the last tile's, from N rows (at
 *                   least two tiles); the same bytes; 0 today (the grid's last block ranks every row)  RADIANCE_FN4_RG_TAIL
 *                   + lever RGU's form (Qwen loop round 36): 256 / 512 = the router GEMM's 20 / 40-step load batch,
 *                   1024 / 2048 / 3072 = at most 4 / 2 / 1 column tiles a block; the same bytes; range 0..4095 (libr4d
 *                   refuses a row field above 128 and 768 in the batch field)
 *   gnq8            qwen4exp (qfn-on-ds lever GNQ8, 21.11.2026): a delta-net layer's prefill rows take gdn_gated_rmsnorm_i8g
 *                   (the gated norm writes quant_act_i8g's codes of its output in the same pass; the pair's bytes) instead
 *                   of gdn_gated_rmsnorm + quant_act_i8g; RADIANCE_FN4_GNQ8 declares it; 0 today        RADIANCE_FN4_GNQ8
 *   draft_dmask     core scheduler (qfn-on-ds lever DLM, 21.11.2026, Qwen loop COORD 05:36): under DLH's hold (fixed window,
 *                   draft_dcap D + draft_dcap_n 100 + N) a mask of decoding-sequence counts replaces the threshold N: a
 *                   cycle opening with k = 1 .. 30 decoding sequences drafts the configured depth when bit k - 1 is set,
 *                   else D (k > 30: D); e.g. 55 = depth 4 at 1-3 and 5-6 sequences; 0 = the threshold (today)
 *                                                                                    RADIANCE_FN4_DRAFT_DMASK
 *   aql_chi         core/device (qfn-on-ds lever CHI, Qwen loop round 8, COORD 05:43; the DRAFTER's r53 form): while lever IKA
 *                   plays (RADIANCE_AQL_IKA=1) a CHAINED record (chained launches on: RADIANCE_FN4_CHAIN=1) is recorded as
 *                   self-acquiring and plays with the packet's release none, and its acquire none where Ctx::haz_mark allows
 *                   and its argument slot's previous use lies before the queue's last ordered packet with an acquire;
 *                   0 today                                                          RADIANCE_FN4_AQL_CHI
 *   exl3_drz        exl3r4d (rad_fn4_switch; qfn-on-ds lever DRZ, Qwen loop round 13, X3P GO): 1 = the prefill band's map-form
 *                   ZERO entries (the rows no run owns -- under expert parallelism the other ranks' dropped slots, ~3/4 of
 *                   M x top_k at EP 4) write nothing instead of zero rows of h / y; every reader skips those rows (down's
 *                   ZERO entries, the gather's dropped slots), so the bytes any reader sees are today's; 0 today;
 *                   4..7 = readings (NaN / largest-finite rows where the zeros were, Qwen loop round 14)
 *                                                                                    RADIANCE_FN4_X3DRZ
 *   draft_uni       core scheduler (qfn-on-ds, Qwen loop round 14, QUEUE Q33 / FINDINGS F42): 1 = one draft depth a step at
 *                   every start -- when a step's decode entries carry proposals of two depths (the context-limit cut beside
 *                   full-depth rows, a newcomer drafted in another cycle), every one is cut to the shallowest (cap_rows, the
 *                   cut draft_dmask already takes); 0 today (mixed depths planned as drafted)        RADIANCE_FN4_DRAFT_UNI
 *   ar_lanethreads_s / ar_laneblocks_s  libr4d (rad_fn4_switch; qfn-on-ds lever LSK, Qwen loop round 27, QUEUE Q51): the lane
 *                   form's SECOND pair (the values ar_lanethreads / ar_laneblocks take), used by the rows collectives whose op
 *                   declares lane_kind 1 -- qwen4exp's SP-serial ops, declared on their own only with RADIANCE_FN4_SPSER_LANE=1
 *                   at start (MIXED and serial prefill steps); lone pipelined prefill keeps the first pair. 0 = the first
 *                   pair's value (today); the bytes do not depend on either pair       RADIANCE_FN4_AR_LANE_THREADS_S
 *                                                                                    RADIANCE_FN4_AR_LANE_BLOCKS_S
 *   f8_pp           libr4d (rad_fn4_switch; qfn-on-ds lever F8P, Qwen loop round 37, QUEUE Q66): 1 = the int8 narrow decode
 *                   GEMM (gemm_nt_q / gemm_nt_q_dec at MW 4-16: GDN in / out, attention, shared down) runs its twin with two
 *                   weight K tiles in flight a wave; the same bytes; 0 today                        RADIANCE_FN4_F8_PP
 *   hc_x_lb         libr4d (rad_fn4_switch; qfn-on-ds lever XLB, Qwen loop round 38, QUEUE Q67): a mask 0..3 for the bi_dec
 *                   hc read's kernel A' in HCX's PRE form at 4 tiles a block (the hero's HXS): bit 1 an LDS-only barrier at
 *                   each W_down tile boundary, bit 2 the group-scale fold on its own tile's scales (no mid-tile loadcnt 0);
 *                   the same bytes; 0 today                                                       RADIANCE_FN4_HC_X_LB
 *   hc_b3x_e        libr4d (rad_fn4_switch; qfn-on-ds lever B3E, Qwen loop round 38, QUEUE Q68): 1 = kernel B3X's pass
 *                   epilogue operands issued as one batch in the pass's last quarter step; the same bytes; 0 today
 *                                                                                                  RADIANCE_FN4_HC_B3X_E
 *   hc_b3x_p        libr4d (rad_fn4_switch; qfn-on-ds lever B3P, Qwen loop round 39, QUEUE Q71): N = kernel B3X with a pair
 *                   of 16-row groups a block (each W_up fragment loaded and converted once for both) at reads of >= N rows
 *                   (N < 32 taken as 32); the same bytes; 0 today                                  RADIANCE_FN4_HC_B3X_P
 *   hc_b3x_d        libr4d (rad_fn4_switch; qfn-on-ds lever B3D, Qwen loop round 40, QUEUE Q74): 1 = kernel B3X (B3E's form) with
 *                   its d rows padded by 8 bf16 in LDS, so the d fragment reads leave a 4-way bank conflict; the same bytes;
 *                   0 today                                                                        RADIANCE_FN4_HC_B3X_D
 *   gdn_epd         libr4d (rad_fn4_switch; qfn-on-ds lever EPD, Qwen loop round 41, QUEUE Q78): 1 = the GDN decode update (conv
 *                   fold, anchor fp32 state) runs its per-token row norm, bf16 output and the out projection's codes + scales after
 *                   its token loop (two barriers a call, no spill) instead of inside every token; the same bytes; 0 today
 *                   2 = 1 + lever QKS (QUEUE Q79): each token's l2-normalised q and k staged once in LDS as f32 instead of
 *                   converted, summed and scaled by every thread in every token; the same bytes
 *                   3 = 1 + lever GRP (QUEUE Q80): the A replayed tokens' factor blocks staged into LDS in one batch beside
 *                   the state load instead of one block loaded at the head of each replay step; the same bytes
 *                   4 = lever QSC (Qwen loop round 47, QUEUE Q84; WITHOUT EPD's deferred epilogue): the T tokens' q / k l2
 *                   scales once a call (STG's staging after the convolution's barrier: one lane per (token, half) sums its 64
 *                   squares in the per-row order) instead of every thread summing the same 2 x 64 squares in every token;
 *                   the same bytes
 *                   8 = lever ZXL (Qwen loop round 48, QUEUE Q90): today's update with its prologue's 16-bit loads (conv
 *                   inputs, history taps, bias, a / b, gate rows) each in a whole register, issued together, instead of packed
 *                   two to a VGPR (every d16_hi load waited for its other half: a chain of memory round trips before the state
 *                   load); the same bytes. 12 = 4 + 8. libr4d refuses 5..7 and 9..11
 *                                                                                                  RADIANCE_GDN_EPD
 *   hc_rf           libr4d (rad_fn4_switch; qfn-on-ds lever HRF, Qwen loop round 44): N = from N (>= 32) rows the bi_dec read's
 *                   served HXS form (A' on the write's scales, NTS 4, XLB 3; B3X with B3E + B3D) runs as ONE launch, hc_read_hrf:
 *                   role by ticket, a row group's B3X blocks wait for that group's A' blocks only; the same bytes; 0 today
 *                                                                                                  RADIANCE_FN4_HC_RF
 *   mtp_dec         qwen4exp (rad_fn4_switch; qfn-on-ds lever MTD, Qwen loop round 45, QUEUE Q85): the MTP head's draft passes
 *                   in the trunk's decode forms (drafts only: the trunk verifies every draft greedily on batch-invariant rows, so
 *                   a draft's bytes move acceptance, never an answer); a mask: 1 = the head's MoE told one row a sequence
 *                   (MoeFP8::set_qmax(1): its 17..RADIANCE_FN4_X3GD_HI-row passes take the fused EXL3 decode chain, not the
 *                   M > 16 prefill band), 2 = the head's attention and feed-forward connection reads through the bi_dec twin
 *                   (HyperConn::read_bd) up to its declared rows; 4 (libr4d, lever MTE) = mtp_enter at RADIANCE_FN4_MTE_MIN (8)..128
 *                   tokens in a split-K prefill form (both products one launch, K in RADIANCE_FN4_MTE_SK (4) pieces, a fixed-order sum;
 *                   other bytes than today's mtp_enter, drafts only); 8 (libr4d, lever W2K, round 47) = the w2a8 draft head's
 *                   untuned GEMM at sk 4 / nt 0 where DFlash2's SK-8 pin cannot divide K (the Qwen head, K 2,560; slot w1's
 *                   best point; other bytes, drafts only); 16 (libr4d, lever W2N, round 49) = with 8, the head keeps its non-temporal weight
 *                   loads (sk 4 / nt 1: line 109's c1 cost of nt 0, a 40 MB temporal read a pass through the 64 MB last-level cache;
 *                   the same split, so W2K's bytes); 0 today
 *                                                                                                  RADIANCE_FN4_MTP_DEC
 *   kvs_flat        libr4d (qfn-on-ds lever KVF, Qwen loop round 52, QUEUE Q101): kv_resolve (a streamed KV group's residency
 *                   map, ONE workgroup a launch) runs its lookups (step 2) and its rewrite (step 7) over the flat entry space,
 *                   every thread busy and 8 entries a thread in flight, instead of row by row (one entry a thread a row: at 64
 *                   rows x 513 half the threads idle and each walks 64 dependent load -> atomic chains); the same placement, maps,
 *                   counters and rewritten selection (libref's); 0 today
 *                   + 2 (lever KVM, Qwen loop round 66, QUEUE Q137): step 2 in a launch of its own over the flat entry space on
 *                   many workgroups (one CAS a block across the grid, one heat bump a slot), the one-workgroup kernel from step 3
 *                   on, for launches of 16..128 rows whose scratch holds the claim list and entry cache -- RADIANCE_FN4_KVS_FLAT=2
 *                   at start sizes it (else 2 runs 1's form); the same placement, maps, counters and selection
 *                   + 3 (lever KVW, Qwen loop round 68): 2 with step 7 (the rewrite of every entry as its slot) in a launch of its
 *                   own on the lookup launch's grid instead of the one workgroup's walk (59.4 of 63.2 in-kernel us at 128 rows /
 *                   0 % misses, R111 kit) at 32 rows or more (2's two launches below); RADIANCE_FN4_KVS_FLAT=3 at start sizes 2's
 *                   scratch; where 2 runs 1's form, so does 3
 *                   + 4 (lever KVE, Qwen loop round 68): 2 with the lookup launch rewriting each entry whose lookup read a slot (a hit's
 *                   slot cannot move during the call) and the one-workgroup step 7 only the others -- at a call with few misses one
 *                   cache read an entry instead of the dependent sel -> cache / map -> sel chain; no third launch, no row floor
 *                                                                                                  RADIANCE_FN4_KVS_FLAT
 *   kvs_fix         libr4d (qfn-on-ds lever KVX, Qwen loop round 54, QUEUE Q105): kv_resolve's passes over EVERY ring slot cut to
 *                   one -- step 3b's free count also counts step 4b's unstamped slots and their largest heat (4b keeps its pass only
 *                   after a heat above 3), and 4b's CLOCK rotations list their victims in coalesced windows from the hand, stopping
 *                   at the window that holds the last one; the same placement, maps, heats, counters and rewritten selection; 0 today
 *                   + 2 (lever CRF, Qwen loop round 67): 1 with each 4b CLOCK rotation's victim list AND its heat halving in ONE walk
 *                   of 8,192-slot windows (kv_rot_fused: a slot's halving at its own visit, stopping at the rotation's last victim;
 *                   the window counts summed by one wave's shuffle scan) instead of the list's walk then a second sweep over its
 *                   reach; acts where 4b runs (kvs_vic 1); the same placement, maps, heats, counters and selection
 *                                                                                                  RADIANCE_FN4_KVS_FIX
 *   sched_bi_srpt   scheduler (qfn-on-ds lever SRB, Qwen loop round 58, QUEUE Q113): under sched_bi_chunk 5 the lone prefill step
 *                   goes to the prompt with the FEWEST ROWS LEFT -- among the running prefills (rows to its prompt's end) and, where
 *                   an admission is possible, the waiting prompts (rows past the prefix cache's hit, PrefixCache::probe, once a
 *                   request) -- instead of the first running prefill / the queue's head (FIFO); a prefill whose wait for its next
 *                   piece reaches N ms (N >= 2) goes first, the longest-waiting first. Only WHEN a piece runs changes: every piece
 *                   keeps its own position, rows and snapshot row (bytes unchanged). 0 today, 1 on, N >= 2 on with the age bound
 *                                                                                                  RADIANCE_SCHED_BI_SRPT
 *   sched_ahead_all scheduler (qfn-on-ds lever AHA, Qwen loop round 59, QUEUE Q119): a step issued ahead (step_next) carries the
 *                   in-flight step's sequences only; where that step left a DECODING sequence out (BI chunking 5's lone step
 *                   for another request's last piece: that request then decoded ALONE step after step while every other decoder
 *                   waited -- agx21 105 runs, 6,804 one-sequence steps, 82 s), 1 plans the next step in full instead of issuing
 *                   it ahead. Which steps carry which rows changes, never a row's arithmetic. 0 today, 1 on. Bit 2 (lever NCA,
 *                   qwen-port/prefill-1130 qnewc): under BI chunking 5 a waiting newcomer's first lone piece -- the step step()
 *                   plans once the step in flight commits -- planned during that step and issued right behind it (the cards
 *                   no longer wait for the commit, the drafter's tail and the admission walk: q5m1s 14.4 ms p50 a new prompt);
 *                   declined where the commit could change that plan; bit 4 lets its admission evict from the prefix cache
 *                   (unset: an admission that would evict waits for the commit, as today). 3 = AHA + NCA
 *                                                                                                  RADIANCE_SCHED_AHEAD_ALL
 *   sched_bi_ride   scheduler (qfn-on-ds lever TLR, Qwen loop round 60, QUEUE Q120): under BI chunking 5 every prefill piece takes
 *                   a lone step and the decode rows the step after it; with N > 0 a running prompt whose alone piece (the piece
 *                   its BI5 lone step would plan: position, rows, snapshot row) is the prompt's LAST piece and at most N rows
 *                   rides the decode rows' turn instead -- one such piece a turn, where it fits the step's budget beside every
 *                   decoder still to plan and its blocks without taking another sequence's. The piece is its alone piece and the
 *                   decode rows are their decode rows (a MIXED step; on a streamed form with lever RIDE, RADIANCE_FN4_KVS_RIDE=1,
 *                   the riders stay on the ring -- without it the step stages every sequence). Non-last pieces never ride (FINDINGS
 *                   DEV answer 10:30: RIDE beside non-last pieces is not exact yet). 0 today, N = rows        RADIANCE_SCHED_BI_RIDE
 *   sched_bi_rwc    scheduler (qamd lever RWC, 03.12.2026; GO-BISC's read: under chunking 6 a fresh newcomer's piece beside the
 *                   decode rows cost 31.6 ms over its lone step, the c32 decode turn it saved ~45 ms + 3.3 ms of the first decode
 *                   after a newcomer): under BI chunking 5, in the decode rows' turn where no running prompt rode (TLR), the
 *                   queue's FIRST request rides the turn when it is FRESH (no output, not preempted / kept, no media / embed), its
 *                   OWN HISTORY IS 0 (no prefix-cache hit: its rows start at position 0), its uncached rest is ONE piece of its
 *                   alone plan (alone's span rule, the tail snapshot row: the DST bypass's whole-piece test) of at most N rows,
 *                   it fits the step's shared budget beside the turn's decoders, its blocks come without another sequence's
 *                   and, under lever CST, the turn's MTP history pass can stage every sequence with it (TLR's own tests) --
 *                   AND the run's own ride model says riding is cheaper: X(b) < D(b) + 3.3 ms, X(b) = a ride step's wall time
 *                   less the lone-step fit L(rows) = a + b x rows (BI5 lone steps of a last piece), D(b) = a decode-only step's
 *                   wall time, both EMAs by the turn's decoders in buckets of 8 (step_finished feeds them). Until a bucket holds
 *                   2 rides and the lone fit 4 steps it explores (rides while X is unknown, a lone step while L is); after that
 *                   every 16th eligible turn takes the other branch (rwc_probe), so both stay measured. The rider is its alone
 *                   piece and the decode rows are their decode rows (TLR / BI6's MIXED step: exact by batch invariance, rule B);
 *                   which turn carries it follows the device's timing (as --prefill-interleave auto). RADIANCE_SCHED_RWC_MARGIN_US
 *                   (default 3300) the margin at start. 0 today, N = rows                                 RADIANCE_SCHED_BI_RWC
 *   sched_bi_rwf    scheduler (qamd lever RWF, 04.12.2026; RWC2-g2's read: RWC rode 23 of 127 mb c32 newcomers because its gate
 *                   ran only on BI5's decode turn -- on every other step lever SRB's pick (sched_bi_srpt 20000, served) had set
 *                   the waiting slot and RWC's 'srb_wslot_ < 0' skipped the gate, so only a newcomer that arrived during another
 *                   newcomer's lone step rode): under BI chunking 5, on the step that would run a waiting request's lone step
 *                   (SRB's pick, else the queue's head) and on BI5's decode turn, with no running prompt holding a piece and at
 *                   least M decoding sequences (M = the value), that request rides the decode rows' step instead -- NO model --
 *                   when it is FRESH (no output, not preempted / kept, no media / embed, never refused a ride), its OWN HISTORY
 *                   IS 0 both by the prefix cache's probe before the step is chosen (no cached rows; SRB's estimate, once a
 *                   request) and at the admission (from position 0: no hit, no snapshot, no replay), its whole prompt is ONE
 *                   alone piece of at most RADIANCE_SCHED_RWF_ROWS rows (start, default 2048) that fits the shared budget beside
 *                   the decoders, and under lever CST the step's MTP history pass can stage every sequence with it (RWC's
 *                   tests). A ride the admission refuses (history found there, not one piece, blocks) leaves the request its
 *                   lone step next. The rider is its alone piece and the decode rows are their decode rows (TLR / BI6 / RWC's
 *                   MIXED step: exact by batch invariance, rule B). Price (mb step logs, ride - lone fit vs a decode step):
 *                   saves 5.8 / 6.0 / 11.1 / 13.7 ms a newcomer at 1-8 / 9-16 / 17-24 / 25-32 decoders (GO-BISC chunk 6),
 *                   3.8 / 7.3 / 10.5 / 11.8 (RWC2-g2). Ahead of RWC where both are set (RWC as before below M / when RWF
 *                   declines). 0 today, M = decoders                                                    RADIANCE_SCHED_BI_RWF
 *   sched_lone_span scheduler (qamd lever L84, 04.12.2026; GO-Z84 qz84-1204-0452: the candidate form at 8192 / 4 with P4J, cold 64k
 *                   +12.4 % / 128k +14.3 % over INT2b's ALL at 4096 / 2, identity 4 / 4; 8192 / 4 as the SERVED form lost AgentX, CST7b
 *                   919 vs 969): with S > the start's --prefill-span and a multiple of it, a prompt that runs ALONE -- under BI chunking
 *                   5 the only running request, no decode row, nobody waiting, no lanes -- takes S intervals a step from a resume-grid
 *                   point (an 8,192-row step = four 2,048-row pieces at S 4, interval 2,048), its chunk ending on the grid again; every
 *                   other step keeps the start's span (4,096 / 2: BI5's lone steps beside decoders, the decode turns, mixed steps).
 *                   The GRID stays the start's (--prefix-resume exact: grid = interval x the start's span), so every resume point, the
 *                   tail snapshot row (TIF / TIP / lever G) and the pieces (2,048 rows, the interval) are today's; a lone chunk ends on
 *                   a grid point and snapshots there (one snapshot an entry: the grid point inside it, every other one, is not taken).
 *                   Needs --max-num-batched-tokens >= S x the interval (else inert, said once). 0 today          RADIANCE_SCHED_LONE_SPAN
 *   pc_keep         prefix cache + scheduler (qwen4-pck lever PCK, 05.12.2026; the Qwen 4 1M work list item 3, next/1M-AUDIT-1204.md
 *                   row 4 = the DS line's tp8 loop P82 switch of the same name and values, its retention part P now read in this tree):
 *                   P + 4 x R (0 .. 19). P = the snapshot retention a FULL store runs (PrefixCache::retain, called when a reservation
 *                   finds every slot taken, before the retain order's victim): 0 the start's --checkpoint-policy (today), 1
 *                   geometric-backoff, 2 tip-only, 3 keep-all, each made at configure at the resolved interval with the drafter floor.
 *                   R = the publish trim's free reserve (Scheduler::trim_prefix_cache; lever PCR, which read RADIANCE_PC_KEEP / 4 at
 *                   start): 0 a quarter, 1 an eighth, 2 a sixteenth, 3 a thirty-second, 4 none. Why (1M-AUDIT-1204 row 4, checked
 *                   05.12.): the Qwen 4 forms start --checkpoint-policy keep-all with 1,024 slots of 63.73 MiB (63.7 GiB pinned host);
 *                   under --prefix-resume exact a cold 1,040,025-token prompt leaves 128 snapshots (every lone 8,192-row chunk end on
 *                   the grid + its fine tail: q4qsr2-1205-a / q4mtph-1205-a, 216 written of which the long identity cells 88), a
 *                   span-2 prefill up to 256, and every turn of a conversation adds its tail, all kept: 1,024 slots hold ~4-8 full 1M
 *                   ladders; geometric-backoff keeps ~log2(tip / interval) + 2 a conversation (9 at that 1M tip). Which snapshot a hit
 *                   resumes from moves, never a byte of an answer (--prefix-resume exact: a hit resumes only where a cold prefill
 *                   starts a chunk, and retention frees only snapshots no one holds this step): rule A. Start value RADIANCE_PC_KEEP
 *                   as the scheduler parsed it (every Qwen form: 8 = R 2, P 0). 0 .. 19                            RADIANCE_PC_KEEP
 *   aql_waitk       core/device (Qwen loop round 64, lever WAITK in process = the DS line's tp8 loop W1s form of switch 106 in the
 *                   Qwen range): 0 an event / ride wait is its barrier-AND alone; 1 an event wait still pending at enqueue gets the
 *                   one-wave wait kernel (aql_blit.hip aql_wait_signal, an aside packet) ahead of its UNCHANGED barrier-AND; 2 = 1
 *                   + ride waits. Read at every wait the AQL backend enqueues, a played tape's waits included (a_tape_play calls
 *                   a_event_wait). Why (FINDINGS DEV note 15:xx 24.11., agx48's stamps): in a played 4,096-row prefill pass the
 *                   compute queue waits ~20 us before an ordered dispatch whenever the second lane runs no kernel (its head =
 *                   a pending barrier-AND) and 4-7 us while a lane-1 kernel runs, the same kernel pairs both ways. Start value
 *                   = RADIANCE_AQL_WAITK by the backend's own parse (aql.h waitk_mode_of), so a start without a POST issues the
 *                   packets it issued before. Scheduling only: no kernel's bytes change.                    RADIANCE_AQL_WAITK
 *   moe_sdf         the Qwen plugins (Qwen loop round 64, lever SDF = the DS line's tp8 loop D42 form): 1 issues every trunk
 *                   layer's shared-arm down right behind the arm's quantiser, AHEAD of the routed down, at a pass of at most 256
 *                   rows (MoeFP8::sdf_rows); 0 after the routed down. Why (agx48's stamps): the shared down plays ordered behind
 *                   the routed down, 7.4 us p50 a layer, 0.37 ms of a 51.74-ms 32-sequence pass. Issue order only: the same ops
 *                   over the same operands. 0 today, 1 on. Qwen loop round 101: + 2 lever SXL = the whole shared arm on the
 *                   second lane beside the router and the routed experts at a one-pass step of <= 256 rows (RADIANCE_FN4_SXL_ROWS
 *                   at start), joined back before the gather; + 4 lever SAF = the whole arm issued ahead of the router on lane 0
 *                   where lane 1 is not taken. Why (q5m1s, 1 sequence): the int8 arm costs ~18-24 us a layer behind the plain
 *                   EXL3 kernel. Issue order / queue only: the same ops over the same operands. 0..7  RADIANCE_FN4_MOE_SDF
 *   pc_walk         core/mem (Qwen loop round 65, lever PCW): 1 = PrefixCache::insert and ::lookup find each chain entry in the
 *                   index ONCE and keep its Entry for the rest of the call (the walk, the LRU touch, EGN's born values before and
 *                   after the walk, the pin pass, the hit's blocks); 0 = today, a hash-map find in every one of those passes (an
 *                   insert at EXACT 3 with snapshots finds each 4-token entry 5 times). Why (agx55's step-host lines, FINDINGS DEV
 *                   note 16:27 + round 65): a publish costs 0.206 ms per 1k of context (0.82 us an entry; 45 ms at 192-224k),
 *                   an admission lookup + SRB probe up to ~23 ms, with the cards idle under BI5. The same entries, blocks,
 *                   born / pinned / n_children values, LRU order and stats as 0 (mem_test pcw_*); host time only. Read at every
 *                   insert / lookup. 0 today, 1 on                                                                RADIANCE_PC_WALK
 *   pf_hide         the Qwen plugin qwen4exp_fp8 (Qwen loop round 69, lever PFH): two waits of the pipelined prefill's hc_sp 2
 *                   MoE tail moved. Bit 1 (WLR): the last piece's ffn write waits for the last MoE reduce-scatter alone (lane
 *                   mark 14), not for the whole second lane, which also holds the next block's gather of the piece before;
 *                   bit 2 (RSE, under P2S): the last pair's first reduce-scatter goes out right after its piece's finish,
 *                   beside the second piece's finish; bit 4 (RFP, under P2S): the last pair's first piece's router GEMM + top-k
 *                   and shared arm right after its codes, beside the second piece's gather; bit 8 (MXA, round 70, K 2 steps):
 *                   a delta-net layer's piece 1 gather + codes joined right before its piece-1 in-projection (lane mark 12,
 *                   ArPieces::before), so piece 0's delta-net chain runs beside that gather. Why (agx48's stamps, the AgentX
 *                   form's played 4,096-row pieces): 16.2, 17.3, 16.1 and 11.8 ms of the 85.7 ms of collectives exposed a
 *                   ~480-ms pass sit at these four places. Issue order and lane-0 waits only: the same ops over the same
 *                   operands (arch_test flashnext_pfh_*: no race, lane 1's list = today's, lane 0's a reorder of disjoint ops).
 *                   bit 16 (lever OMS, Qwen loop round 93): a trunk step with no logits row skips the output mixer's read
 *                   (nothing reads its x: the MTP head gathers the wide stream); dead work only.
 *                   bits 64 / 128 (DECODE probe DLA, Qwen loop round 97, POST only): at <= 256 rows every MoE layer's
 *                   gather (64) / shared gated quant (128) issued four more times over the same operands -- the same
 *                   bytes, four launches more a layer; the step's growth prices a tiny launch on the decode path.
 *                   Measurement only.
 *                   0 today, 1..31 the bits at start, 0..255 by POST                                       RADIANCE_FN4_PF_HIDE
 *
 * Start-time only (not switches): RADIANCE_FN4_HC_SS=1 (qwen4exp declares the hc_write -> hc_read scale buffer),
 * RADIANCE_FN4_CHAIN=1 (qwen4exp's probe says chained launches pay, so the core turns them on at bring-up).
 *
 * "epoch_bump": 1 in a request starts a new epoch without changing a switch, so an A/A block pair
 * re-records exactly as an A/B pair does.
 *
 * A plugin takes part by exporting  extern "C" int rad_fn4_switch(const char* name, int value):
 * 1 = applied, 0 = not its switch, < 0 = refused. */
#ifndef RAD_RUNTIME_FN4_SWITCH_H
#define RAD_RUNTIME_FN4_SWITCH_H

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace rad {
namespace fn4 {

enum Switch { kDraftAdaptive = 0, kGgGemv, kAqlAcq, kDs41Argather, kDs41ShexpLane, kDs41KvFold, kDs41OFold,
              kDs41OneFill, kDraftDepth0, kDraftProbe, kDraftHybrid, kDraftHybridMatch, kDraftProbeBackoff,
              kDraftLend, kDraftLendBorrow, kDrafterMx, kDrafterBf,
              kIdxSplit, kDs41QnFold, kDs41SwFold, kDraftCtxSkip,
              kDsparkConf, kDsparkAlt, kDsparkConfRows, kGgPf, kF32Pf, kDsparkWalk, kDs41Bi, kDraftSample,
              kDraftLendHyst, kArenaD0, kDraftLendW, kDraftOcc, kDraftOccK, kPlaceLf, kSchedBiChunk,
              kSchedInterleave, kSchedMixedTok, kSchedShortBypass, kSchedBypassTotal, kDs41Psk, kDs41PskK,
              kDs41PskL20, kDsparkPfctx, kDs41PskCr, kDs41Engdd, kSchedNoa,
              kStageShort, kStagePick, kPlaceHb, kStageFullMin, kStageFullPick, kMhcFuse, kIxLds, kIxNi, kDs41Arcoded,
              kSchedRowCap, kDs41MixWv, kDs41Gq, kDs41E2, kSchedCbHoldMs, kSchedCbHoldK, kExl3X3d,
              kArXpush, kGgGemvM16, kPlaceSwapLent, kHeatMinGainX100, kHeatHystX100, kDs41Rfuse, kDs41MixFin,
              kRouteCopyOv, kDs41Wmk, kDs41Moe1, kSchedTailGrid, kDraftDcap, kDraftDcapN, kExl3Dng, kDs41F32Dec,
              kExl3Xr, kSchedTailInner, kStageLone, kDraftCostAge, kDraftShortBlk, kDs41Prefetch, kDs41AttnDec, kDs41Sphc,
              kDs41SphcAttn, kDs41SphcSeg, kPpBgRoom, kPpBgJoinMs, kDs41Twin, kDs41Tsk, kDraftHeadCut,
              kPpFolReserve, kPpLeadSeg, kPpSegSet, kExl3X3dPf, kPpTband, kPpMerge, kPpMergeMs, kPpRband, kSchedSrf, kAqlHdp,
              /* qfn-on-ds (20.11.2026): the Qwen Flash-Next line's switches (fn4-x3-pf 6fdca84a), after the DeepSeek
               * line's, which keep their numbers (the DeepSeek line's own after 0735a8e2 -- pp_rband 100, sched_srf 101,
               * aql_hdp 102 -- go before kQwenFirst, so the Qwen block moves up with them: the 20.11. merge of ds41-pp-dev 1bee48aa); draft_adaptive, aql_acq, sched_bi_chunk and ar_xpush are both lines' and
               * keep the DeepSeek numbers. kQwenFirst is the first of these (qwen_switch). */
              kNoRoute, kGatherInv, kHcFuseDown, kHcNormWave, kHcWriteVec, kHcReadV,
              kArLaneThreads, kHcUpMix, kArLaneBlocks, kExl3PfPrep, kExl3MapShare, kExl3Gd, kMoePair,
              kExl3Dz, kExl3Bi, kExl3Dual, kHcBi, kBiSeg, kAttBi, kArwRows,
              kHcSpProbe, kHcSp, kMtpFlat, kArSdma, kBiWide, kSpSerial, kHcPinPf2,
              kResumeCold, kPreemptKeep, kKvsBi, kKvsVic, kQsaSplit, kSpPle, kArFence, kSpRoute,
              kRgTail,   /* qfn-on-ds lever RGT (Qwen loop round 5, 21.11.2026): libr4d, the fused router ranks per row tile */
              kGnq8,     /* qfn-on-ds lever GNQ8 (Qwen loop round 7, 21.11.2026): qwen4exp, the GDN prefill gated norm writes the codes */
              kDraftDmask,   /* qfn-on-ds lever DLM (Qwen loop round 7, COORD 05:36): the scheduler, DLH's depth by a mask of counts */
              kAqlChi,   /* qfn-on-ds lever CHI (Qwen loop round 8, COORD 05:43): core/device, chained records without the packet fences */
              kExl3Drz,  /* qfn-on-ds lever DRZ (Qwen loop round 13): exl3r4d, the prefill band's ZERO entries write nothing */
              kDraftUni,   /* qfn-on-ds Qwen loop round 14 (F42 / Q33): the scheduler, one draft depth a step at every start */
              kArLaneThreadsS, kArLaneBlocksS,   /* qfn-on-ds lever LSK (Qwen loop round 27, Q51): libr4d, the lane form's second pair */
              kF8Pp,     /* qfn-on-ds lever F8P (Qwen loop round 37, Q66): libr4d, the int8 narrow decode GEMM's two-tiles-in-flight twin */
              kHcXLb, kHcB3xE,   /* qfn-on-ds levers XLB / B3E (Qwen loop round 38, Q67 / Q68): libr4d, the HXS hc read's load streams */
              kHcB3xP,   /* qfn-on-ds lever B3P (Qwen loop round 39, Q71): libr4d, B3X with a pair of 16-row groups a block */
              kHcB3xD,   /* qfn-on-ds lever B3D (Qwen loop round 40, Q74): libr4d, B3X's d rows padded in LDS (no bank conflict) */
              kGdnEpd,   /* qfn-on-ds lever EPD (Qwen loop round 41, Q78): libr4d, the GDN decode update's epilogue after its token loop */
              kHcRf,     /* qfn-on-ds lever HRF (Qwen loop round 44): libr4d, the HXS hc read's A' + B3X as one launch, a row group at a time */
              kMtpDec,   /* qfn-on-ds lever MTD (Qwen loop round 45, Q85): qwen4exp, the MTP head's draft passes in the trunk's decode forms */
              kKvsFlat,  /* qfn-on-ds lever KVF (Qwen loop round 52, Q101): libr4d, kv_resolve's lookups / rewrite over the flat entry space */
              kKvsFix,   /* qfn-on-ds lever KVX (Qwen loop round 54, Q105): libr4d, kv_resolve's passes over every ring slot cut to one */
              kSchedBiSrpt,   /* qfn-on-ds lever SRB (Qwen loop round 58, Q113): the scheduler, BI5's lone step by fewest rows left */
              kSchedAheadAll, /* qfn-on-ds lever AHA (Qwen loop round 59, Q119): the scheduler, no step issued ahead that leaves a decoder out */
              kSchedBiRide,   /* qfn-on-ds lever TLR (Qwen loop round 60, Q120): the scheduler, a prompt's last piece rides BI5's decode turn */
              kAqlWaitk,      /* Qwen loop round 64: core/device, lever WAITK in process (the wait kernel ahead of a pending barrier-AND) */
              kMoeSdf,        /* Qwen loop round 64: the Qwen plugins, lever SDF (the shared down ahead of the routed down) */
              kPcWalk,        /* Qwen loop round 65: core/mem, lever PCW (the prefix cache finds a chain entry once a call) */
              kPfHide,        /* Qwen loop round 69: the Qwen plugin (qwen4exp_fp8), lever PFH (the hc_sp 2 MoE tail's two waits moved) */
              kRoleSplit,     /* IDEAS track lever IRS (ideas/STATE.md item 1): the plugins, a MIXED pass's row-mixing ops per role */
              kSchedBiKpiece, /* IDEAS track lever KPC (ideas/STATE.md item 6): the scheduler, up to k lone pieces before BI5's decode turn */
              kDraftVba,      /* IDEAS track lever VBA (ideas/STATE.md item 5): the scheduler, P verify rows by joint survival */
              kVbaForms,      /* IDEAS track lever VBA: the plugins, a step at two depths in each sequence's alone forms */
              kChainRows,     /* IDEAS track lever CRW: libr4d, families chained past the 32-row rule (mask) */
              kDraftDcap2,    /* Qwen loop round 74 lever DLT: the scheduler, DLH's hold at a THIRD depth from more decode rows */
              kDraftVconf,    /* Qwen loop round 87 lever VCF: the engine + scheduler, VBA's survival from the MTP head's own per-step scores */
              kHcPlane,       /* Qwen loop round 88 lever HPR: libr4d, PF2's decoded weight planes kept in N slots (0 = today) */
              kMemForm,       /* qwen-mem lane (01.12.2026): libr4d, the memory-side kernels' forms (bits: 1 the MXF gate_up's SiLU table,
                               * 2 / 4 the MXF3 gate_up / down prefill forms, 8 MXF3 one launch a layer, 16 hc H3; 0 = today) */
              kSchedForm,     /* qwen-amd sched lane (01.12.2026): libr4d + the Qwen plugin, the step's launch / schedule forms (bit 1 lever PFC:
                               * the prefill hc chain's chained launches, r4d_pfc.h; 2 PPW, 4..64 the lane's, 128 the GEMM lane's FOLD-V; 0 = today) */
              kDecForm,       /* qwen-amd decode lane (01.12.2026, coordinator 23:2x: sched_form fully assigned): the Qwen plugin, the decode
                               * step's forms (bit 1 lever MXC: libr4d's one-launch MXF decode chain wired in MoeFP8; 2..128 the lane's; 0 = today) */
              kStructForm,    /* qwen-amd CORUN-STRUCT lane (01.12.2026; sched_form / dec_form full): the Qwen plugin, the prefill step's
                               * structure in step_pipelined (bit 1 lever PR: the last mixer reduce-scatter right after the block + per-piece
                               * waits; 2 with 1: lever TBO, two micro-batches each with its own joint routed pass; 4..128 the lane's; 0 = today) */
              kCoreForm,      /* qwen-amd decode-fusion lane (02.12.2026; every plugin form switch full): the CORE's decode-step forms, read by
                               * the core only (bit 1 fix TC-a: the sampled ids' copy carries the tok_end_ record, no barrier packet;
                               * 2..128 the lane's; 0 = today). Start env RADIANCE_FN4_CORE_FORM. */
              kFusForm,       /* integration qamd-int1203 (03.12.2026; the word cherry-picked from the decode-fusion lane's 840ec061): read by
                               * the plugin and libr4d -- bit 2 lane L4 MWT, 8 L4 LMRB, 16 L4 KVF pick (with RADIANCE_FN4_KVF=1 declared),
                               * 32 lane L2 FWT (moved here from struct_form 32: L4's DPE + EMBV keep struct_form 32); 0 = today. The
                               * decode-fusion (fus) line's own map differs (KVC 1, ARWS 2-3 / 16 / 64 / 128, GQRQ 32): never mix the two.
                               * Start env RADIANCE_FN4_FUS_FORM (the kits POST it; L4's libr4d also reads that env once before any POST). */
              kStepCls,       /* AGX-CLEAN-1203 (03.12.2026; core/sched/stepcls.h): the core's step-class counters for the per-second
                               * server metrics -- 1 = every step is classified (decode clean / decode with a prefill pass inside /
                               * mixed / lone prefill / prefill inside a decode step) with its host time and rows; 0 = nothing counted
                               * (today). Metrics only: read by the scheduler, never by a plugin. Start env RADIANCE_FN4_STEP_CLS. */
              kSchedBiRwc,    /* qamd lever RWC (03.12.2026, GO-BISC's read): the scheduler, a fresh prompt's one alone piece rides BI5's
                               * decode turn where the run's own ride model says it is cheaper than the turn it saves; start env
                               * RADIANCE_SCHED_BI_RWC */
              kSchedBiRwf,    /* qamd lever RWF (04.12.2026, RWC2-g2's refusal read): the scheduler, the request a step would run alone
                               * rides the decode rows' step when it is fresh, history 0 (probe + admission), one alone piece of at most
                               * RADIANCE_SCHED_RWF_ROWS rows and the step carries at least M decoders (M = the value); start env
                               * RADIANCE_SCHED_BI_RWF */
              kSchedLoneSpan, /* qamd lever L84 (04.12.2026, GO-Z84's read): the scheduler, a prompt running ALONE takes S intervals a step
                               * (8,192 rows at S 4) where everything else keeps the start's span (4,096 / 2); start env
                               * RADIANCE_SCHED_LONE_SPAN */
              kPcKeep,        /* qwen4-pck lever PCK (05.12.2026, the Qwen 4 1M work list item 3 = the DS line's tp8 loop P82 pc_keep, same
                               * name and values P + 4 x R): the prefix cache, the snapshot retention a FULL store runs (P) and the publish
                               * trim's free reserve (R); start env RADIANCE_PC_KEEP (by the scheduler's own atoi parse) */
              kSwitches };
static constexpr int kQwenFirst = kNoRoute;
/* The switches the scheduler owns: apply_pending hands their new values over, and the scheduler reports what it
 * runs (note_sched). */
bool sched_switch(int i);

const char* switch_name(int i);
int  switch_index(const std::string& name);   /* -1 when unknown */
int  value(int i);                            /* the applied value, as GET reports it */
uint64_t epoch();                             /* applied changes so far; 0 until the first */
/* The AQL acquire rule: 0 off, 1 rule, 2 rule-w -- the aql_acq switch once set, else RADIANCE_AQL_ACQ (rule |
 * rule-w) at start. aql_acq_none: RADIANCE_AQL_ACQ=none (the unsafe experiment; start-time only). */
int  aql_acq_rule();
bool aql_acq_none();
/* The Qwen line's core-read switches (qfn-on-ds; see that line's text above): no_route (Ctx::route_report), resume_cold /
 * preempt_keep (the scheduler), kvs_bi (core/kvstream); the applied value, the environment's at start. */
bool no_route();
int  resume_cold();
int  preempt_keep();
int  kvs_bi();
int  draft_dmask();                           /* lever DLM: the scheduler's mask of counts (0 = DLH's threshold) */
int  aql_chi();                               /* lever CHI: chained records play without the packet fences under IKA */
int  draft_uni();                             /* Q33: one draft depth a step (cap_rows' cut at every start) */
int  sched_bi_srpt();                         /* lever SRB (round 58): 0 off, 1 fewest rows left first, N >= 2 + an N-ms age bound */
int  sched_ahead_all();                       /* lever AHA (round 59): bit 1 = a step that would leave a decoder out is planned in
                                               * full; lever NCA (qnewc): bit 2 = a newcomer's first piece issued ahead, bit 4 = + evict */
int  sched_bi_ride();                         /* lever TLR (round 60): N > 0 = a prompt's last piece of at most N rows rides BI5's decode turn */
int  sched_bi_rwc();                          /* qamd lever RWC: N > 0 = a fresh prompt (history 0) of at most N rows rides BI5's decode turn
                                               * when the run's ride model says it is cheaper than that turn */
int  sched_bi_rwf();                          /* qamd lever RWF: M > 0 = a fresh prompt (history 0, one piece, <= RADIANCE_SCHED_RWF_ROWS rows)
                                               * rides the decode rows' step it would otherwise wait for or take alone, at >= M decoders */
int  sched_lone_span();                       /* qamd lever L84: S = the intervals a step of a prompt running ALONE takes (0 = the start's span) */
int  aql_waitk();                             /* lever WAITK in process (round 64): 0 off, 1 event waits, 2 + ride waits; start = RADIANCE_AQL_WAITK */
int  core_form();                             /* qwen-amd decode-fusion lane: the core's decode-step forms (bit 1 fix TC-a); 0 = today */
int  step_cls();                              /* AGX-CLEAN-1203: the scheduler's step-class counters, 0 off (today) / 1 on */
int  pc_walk();                               /* lever PCW (round 65): 1 = the prefix cache finds a chain entry once an insert / lookup */
/* qwen4-pck lever PCK (the DS line's tp8 loop P82 pc_keep, same name and values; 0 .. 19): P = v % 4 the snapshot retention a full
 * store runs (0 the start's --checkpoint-policy, 1 geometric-backoff, 2 tip-only, 3 keep-all), R = v / 4 the publish trim's free
 * reserve (0 a quarter = today, 1 an eighth, 2 a sixteenth, 3 a thirty-second, 4 none). The switch once set, else RADIANCE_PC_KEEP
 * at start as the scheduler read it before (atoi; unset / not a number / <= 0 -> 0; above 19 -> 16 = R 4, P 0, what the scheduler made
 * of it before). Read at every retention run
 * (PrefixCache::retain) and every publish trim (Scheduler::trim_prefix_cache). */
int  pc_keep();
/* qwen4-pck: pc_keep's start value (env_pc_keep at the registry's first use). The publish trim keeps its own start parse of
 * RADIANCE_PC_KEEP (Scheduler::pcr_sel_, read at each scheduler's init) while pc_keep is at this value, and takes R = pc_keep / 4 once a
 * POST moved it: a start without a POST trims exactly as before the switch existed, whatever a test sets between schedulers. */
int  pc_keep_start();
int  sched_bi_kpiece();                       /* IDEAS lever KPC: k >= 2 = up to k lone pieces in a row before BI5's decode turn (0 / 1 = today) */
int  draft_vba();                             /* IDEAS lever VBA: P > 0 = P verify rows a step allocated by joint draft survival (0 = today) */
int  vba_forms();                             /* IDEAS lever VBA: 1 = the plugins serve a step at two depths in each sequence's alone forms */
/* Qwen loop round 74 lever DLT (QUEUE Q157; RADIANCE_FN4_DRAFT_DCAP2, POST draft_dcap2): 0 = today; D2 x 100 + N2 (D2 1 .. 9, N2 1 .. 64) =
 * under DLH's hold (fixed window, draft_dcap D + draft_dcap_n 100 + N) a cycle that opens with at least N2 decode rows drafts D2 where D2 is
 * under the depth the hold gives it -- three depths by load (the configured one under N rows, D from N, D2 from N2), one depth a step */
int  draft_dcap2();
/* Qwen loop round 87 lever VCF (RADIANCE_FN4_DRAFT_VCONF, POST draft_vconf; needs draft_vba > 0 and a serial drafter that declares its
 * round scores, rad_drafter_round_scores: the Qwen plugins under RADIANCE_FN4_DRAFT_CONF=1): VBA's joint survival from each proposal's
 * OWN probability under the drafter (the top-R softmax of its exact reranked scores, read back behind every round) in place of the
 * sequence's half-life acceptance. 0 = today (half-life); 1 = FRESH: the step issued ahead waits for the drafter's scores of the
 * proposal it verifies (one wait a step); 2 = LAGGED: no wait -- the scores of the proposal published last (one step older); 3 = FRESH x
 * rho_s: form 1's scores times the sequence's own calibration (its verified positions' outcomes over their scores, half-life 32). */
int  draft_vconf();
/* Whether switch i is one of the Qwen line's (kQwenFirst on). */
inline bool qwen_switch(int i) { return i >= kQwenFirst && i < kSwitches; }
/* Lever RCO (ds41-launch): the route_copy_ov switch once set, else RADIANCE_AQL_ROUTE_OV (1 = on) at start; read by
 * Ctx::route_report_impl and Ctx::haz_mark while a pass is recorded. note_rco adds one recording's counts (the
 * routing copies tracked, the dispatches after one left unordered) to GET "rco". */
int  route_copy_ov();
void note_rco(int64_t copies, int64_t freed);

/* The scheduler, at its init: whether its drafter can run the adaptive window, and whether it does. */
void draft_register(bool capable, bool adaptive);
/* tp8 loop D23 (draft_short_blk): the engine, once its short block is resolved at bring-up -- bit N set for each short
 * block of N rows (1 .. 63) the drafter declared, 0 when no short block is served (no drafter, --draft-short-from 0, no
 * declared block); and each query pass the switch moved (its rows). */
void short_register(uint64_t mask);
/* tp8 loop IDEAS #9 (pp_fol_reserve): the follower, at its loop's start -- bit L set for each layer L the body reserve may
 * start at (its declared segment boundaries inside W(h, t)), 0 when it has no BG lane / no segments; -1 until registered (the
 * leader never registers: it checks the range, the follower's verdict decides). */
void reserve_register(uint64_t mask);
/* tp8 loop D32 (pp_lead_seg): the leader's lane loop at its start -- whether it took leader boundaries (RADIANCE_PP_LEAD_SEG
 * with a BG lane); -1 until registered (one machine, the follower: the switch is the leader's, its range checked only). */
void lead_seg_register(bool capable);
/* tp8 loop D39 (pp_tband): the leader's lane loop at its start -- whether it took RADIANCE_PP_TAIL_BAND=1 (the plugin's tail band,
 * a BG lane); -1 until registered (one machine, the follower: the switch is the leader's, its range checked only). tp8 loop D46:
 * level 2 = the tail band WITH the plugin's copy (rad_pp_tail_copy): pp_tband 3 taken; 1 = without (3 refused). */
void tband_register(int level);
/* tp8 loop D33 (pp_seg_set): the follower, at its loop's start -- how many declared segment boundaries lie inside its W(h, t)
 * (0: none: RADIANCE_PP_SEG_LAYERS unset / one lane); -1 until registered (the leader never registers: it checks the range, the
 * follower's verdict decides). */
void segset_register(int n);
void note_short_blk(int64_t rows);
/* The scheduler, at its init: whether its drafter can run the hybrid (a head drafting chains beside prompt lookup). */
void hybrid_register(bool capable);
/* The scheduler thread, after it applied a draft_adaptive change: the window the scheduler now runs. */
void note_draft_adaptive(bool adaptive);
/* The scheduler, at its init and after it applied a change: the value it runs for one of its switches. */
void note_sched(int i, int value);
/* The scheduler's draft counters for the report (GET "draft"): cycles at depth 0, probe cycles, moves between 0 and
 * the drafting depth, hybrid proposals taken from the lookup and left to the head, steps not issued ahead for it. */
void note_draft_counts(int64_t zero, int64_t probe, int64_t moves, int64_t hyb_lookup, int64_t hyb_head,
                       int64_t hyb_unahead, int64_t occ_cycles = 0, int64_t occ_moves = 0);
/* SPB (draft_dcap): the cycles whose depth choice the cap bounded, and the moves down it forced (GET "dcap"). */
void note_draft_dcap(int64_t cycles, int64_t moves);
/* Lever DL. The scheduler, once the engine set the lend up: whether a slab can be lent (draft_lend=1 is
 * refused otherwise). */
void lend_register(bool capable);
/* The scheduler, after every step: cycles planned while lent; decode steps while lent, plain and drafting
 * (a probe reading the drafter's experts over the link), and steps while the slab moved, each with their wall
 * ms; the probe back-off's doublings now and the probe interval they give. */
void note_lend_sched(int64_t lent_cycles, int64_t plain_steps, int64_t plain_ms, int64_t probe_steps,
                     int64_t probe_ms, int64_t transit_steps, int64_t transit_ms, int64_t backoff_k,
                     int64_t probe_interval, int64_t borrow_cycles = 0, int64_t hyst_holds = 0);
/* The engine, at every step release (lever Z0-W): whether the weights are lent now, lends and recalls so far,
 * trunk units in their memory, and the lendable bytes in MiB (rank 0's). */
void note_lend_w(int64_t lent, int64_t lends, int64_t reclaims, int64_t lent_units, int64_t mib);
/* The engine, at every step release: the lend's state over the ranks (0 resident, 1 moving, 2 lent), rank 0's
 * lends and recalls begun, trunk units in the drafter's memory, the drafter's units in VRAM and in all, and
 * the drafter's slab in MiB. */
void note_lend_engine(int64_t state, int64_t lends, int64_t reclaims, int64_t lent_units, int64_t draft_resident,
                      int64_t draft_units, int64_t slab_mib);
/* The engine, at its init: whether its drafter declared a confidence plane / alternative branches, and the
 * switches' values at start (0 when not capable). */
void dspark_register(bool conf_capable, bool alt_capable, int conf_start, int alt_start);
/* Lever SD. The engine, at its init: whether --draft-coupling is live with a drafter that declared the coupling
 * planes (draft_sample >= 1 is refused otherwise), and the start value (RADIANCE_DRAFT_SAMPLE). */
void sample_register(bool capable, int start);
/* The engine, after every drafter cycle that ran the sampled walk: drafting rows staged sampled (mode 1) and greedy,
 * rounds bound to the verify, rounds the walk marked status -1, rows whose readback could not bind (cleared: the
 * ordinary rule applies to them), and prompt-lookup proposals whose coupling was cleared before a build. */
void note_sample(int64_t rows_sampled, int64_t rows_greedy, int64_t rounds_bound, int64_t rounds_malformed,
                 int64_t bind_fallback, int64_t lookup_cleared);
/* Whether `v` is a dspark_conf value (see above). */
bool dspark_conf_value_ok(int v);
/* The applied value of a core switch without the lock (the step path reads it each step); -1 unregistered. */
int  get(int i);
/* Lever BI's chunking (sched_bi_chunk): the switch once set, else RADIANCE_SCHED_BI_CHUNK (0 .. 4) at start, else 0.
 * The scheduler reads it at every step it plans. */
int  sched_bi_chunk();
/* Lever DST. The scheduler, at its init: --prefill-interleave as configured (-1 auto), the shared budget a non-lone step
 * is planned at (ChunkGeometry::shared_tok), whether a shared step exists (--prefill-span > 1), and the chunk quantum.
 * sched_interleave(): the switch once set (0 .. 64), else -1 (the flag applies). sched_mixed_tok(): the switch once set
 * (a budget), else 0 (shared_tok applies). The scheduler reads both at every step it plans. */
void sched_register(int interleave_flag, int64_t shared_tok, bool shared_capable, int64_t quantum, int64_t max_tok = 0);
int  sched_interleave();
int  sched_mixed_tok();
/* Lever DST, sched_short_bypass: the switch once set, else 0 (off). The scheduler reads it at every step it plans, and
 * after every step reports its counts (GET "dst"): requests the bypass admitted on a held step, and requests it turned
 * away because their uncached rest is longer than N or is not one piece of their alone plan. */
int  sched_short_bypass();
/* sched_bypass_total: the switch once set, else 0 (the bypass takes one-piece requests only). */
int  sched_bypass_total();
void note_sched_dst(int64_t bypassed, int64_t bypass_refused);
/* Lever NOA (sched_noa): the switch once set, else 0 (off). The scheduler reads it at every step it plans and after every
 * step reports its counts (GET "noa", kNoaCounts values): waiting requests it admitted over the shared budget, its pieces
 * (admissions and running prefills) and their rows, chunks it displaced, prefills that did not fit even so, steps that
 * carried a NOA piece, and the steps with prefill rows by how many prefill entries they carried (1, 2, 3, 4 or more). */
int  sched_noa();
/* Lever G (ds41-tailgrid, sched_tail_grid): the switch once set, else RADIANCE_SCHED_TAIL_GRID at start (0 = off). The
 * scheduler reads it when it admits a request (Request::tail_grid) and reports its counts every step (GET "tailgrid",
 * kTailGridCounts values: latched, tails, tail_rows, resumes, resume_rows_saved, rejoins, inert, declined). */
static constexpr int kTailGridCounts = 8;
/* tp8 loop P21 (b): 128 too -- kTailMinPiece, a multiple of the quantum and of every compressor ratio (DeepSeek's 4 / 128),
 * dividing the interval and the resume grid: the 64k / 128k cold cells' fine tails 242 / 193 rows before the end, not 370 / 321 */
inline bool tail_grid_ok(int v) { return v == 0 || v == 128 || v == 256 || v == 512 || v == 1024 || v == 2048; }
int  sched_tail_grid();
void note_sched_tail_grid(const int64_t* v);
/* Lever TI (ds41-pf2, sched_tail_inner; 79 here, after exl3_xr): 1 takes lever G's fine tail snapshot INSIDE the prompt's
 * last chunk instead of cutting the chunk there (Scheduler::plan_chunk), where the engine can save the snapshot's state at
 * that row (Engine::save_checkpoints: the window pages are held through the chunk; a CONV group's window is patched from
 * the plugin's rad_ckpt_conv_src; a LINEAR state is the chunk end's, which a resume at a multiple of every ratio never
 * reads -- deepseek41's compressor tails). 0 = today (the cut). RADIANCE_SCHED_TAIL_INNER=1 at start. Qwen line: 3 TIF,
 * 4 TIF strict (F71), 5 + TMG, 6 + LGF, 7 + TIF-lone, 8 + UPS (qamd L1 lane, scheduler.h kLgfBit / kLoneBit / kUpsBit). */
int  sched_tail_inner();
/* tp8 loop P44 (sched_srf): the switch once set, else RADIANCE_SCHED_SRF at start (0 = off); read at every step planned. */
int  sched_srf();
/* tp8 loop U1 (aql_hdp): the switch once set, else RADIANCE_AQL_HDP_FLUSH at start (0 = off); read at every doorbell. */
int  aql_hdp();
/* Lever TI: the plugin's source of a CONV group's window at a row inside a step (rad_ckpt_conv_src): for rank `rank`, the
 * device address of the step's mapped token ids (one i32 a row, in the batch's row order) and the window's ids `ctx`
 * (conv_width - 1). 1 when a plugin serves it, else 0. */
int  ckpt_conv_src(int rank, const void** ids, int* ctx);
/* qfn-on-ds lever TIP (Qwen loop round 21; RADIANCE_FN4_TIP=1): lever TI's snapshot at the start of the step's last piece,
 * staged by the plugin. tip_set names the row inside the step rank `rank` issues next (0: none) and the engine's staging
 * callback stage(u, group, layer, stream) the plugin calls between a state op's two launches (every plugin that serves
 * rad_tip_set is told; 1 when one accepted, -1 when none serves it). tip_free lists the stateful groups a resume at a piece
 * start does not read (saved as the step leaves them): their count, or -1 when no plugin serves the lever. */
int  tip_set(int rank, long long row, int (*stage)(void*, int, int, void*), void* u);
int  tip_free(int rank, int* groups, int max);
/* Lever SAL (ds41-pf2, stage_lone; 80 here, after sched_tail_inner): 1 = lever SA's stage_short arms the prefill stager only on a
 * step with no decode rows (a lone prefill's chunk at the span's shared level: a prompt shorter than the span's minimum, a long
 * prompt's first interval, a turn's tail), never beside decoding sequences; 0 = stage_short as built (any step it admits). The
 * engine's (handed over at a step release, as stage_short). */
static constexpr int kNoaCounts = 10;   /* admitted, pieces, rows, displaced, waited, steps, pf_steps_1 .. 4plus */
void note_sched_noa(const int64_t* v);
/* Lever CAP48 (sched_row_cap): the switch once set, else RADIANCE_DECODE_ROW_CAP (0 .. 4096) at start, else 0 (off). The
 * scheduler reads it at every step it plans (step_next's step issued ahead takes the value of the step before it) and after
 * every step reports its counts (GET "cap", kCapCounts values): steps it capped, drafts it trimmed, how many of those steps
 * were issued ahead, steps it left because their decoding sequences alone exceed the cap, steps whose decode rows exceed 48,
 * the most decode rows a step carried, steps with decode rows. */
int  sched_row_cap();
static constexpr int kCapCounts = 7;   /* steps_capped, drafts_trimmed, ahead_capped, steps_over, steps_gt48, max_rows, decode_steps */
void note_sched_cap(const int64_t* v);
/* Lever CBH (sched_cb_hold_ms / sched_cb_hold_k): the switches once set, else RADIANCE_SCHED_CB_HOLD_MS (0 .. 60000; 0 off) /
 * RADIANCE_SCHED_CB_HOLD_K (2 .. 64; unset 2) at start. The scheduler reads them at every step it plans (the step issued ahead
 * takes the step before it's) and after every step reports its counts (GET "cbh", kCbhCounts values, in this order). */
int  sched_cb_hold_ms();
int  sched_cb_hold_k();
static constexpr int kCbhCounts = 10;   /* holds, by_k, by_timeout, by_idle, by_other, hold_ms, held_steps, cob_steps,
                                          cob_newcomers, single_steps */
void note_sched_cbh(const int64_t* v);
/* Lever XR (ds41-etp-xr): hand rank `rank`'s pinned host pools ([lo, hi) as its card addresses them, Mover::pool_ranges)
 * to every loaded plugin that takes them (rad_host_pool_ranges; exl3r4d's gate_up map form tests its experts' codes
 * against them). Call with the rank's card current. Returns the plugins that took them. */
int  host_pools(int rank, int n, const uint64_t* lo, const uint64_t* hi);
/* Lever PSK design 2: hand the scheduler's plan for trunk pass `step` to the plugin that cuts by it (rad_psk_plan, every
 * rank thread parked): per prefill sequence `ahead` and chunk rows, and the step's decode rows. Returns the first layer
 * the pass issues nothing from (the plugin's n_layer when every layer runs), -1 when no plugin takes a plan. */
int  psk_plan(int step, int64_t dec_tok, int n, const int32_t* ahead, const int32_t* rows, const int32_t* flags = nullptr);
/* Lever PSK-CR (ds41-pskcr): the rows before a replay's end a cone replay runs from (the plugin's deepest cone,
 * rad_psk_cr_reach: 160 + (n_layer - 1) x window, 5152 on the 1017), -1 when no plugin serves one. `flags` above: per
 * prefill sequence, bit 0 = the chunk is a cone replay (rad_psk_plan2; no global-KV store, every layer cut to its end's
 * cone). */
int  psk_cr_reach();
/* Lever PSK's live counters (ds41-int7-pskglue, /stats "psk"). The engine, at every step release: trunk passes it handed a
 * plan to, those that ended before the last layer, and the routed layers rank 0's stager did not stage for it. The
 * plugin's (rad_psk_stats, rank 0's): planned passes, passes with a cut, layers skipped whole, layer-rows not run at the
 * first nine cut layers and at the rest, plans dropped as not matching -- 0s and a return of 0 with no plugin serving it. */
void note_psk_engine(int64_t planned, int64_t ended_early, int64_t stager_skipped);
void psk_engine(int64_t out[3]);
/* out[0..5] as above; lever PSK-L20 (ds41-pskl20): [6] passes whose split layer was cut, [7] its rows not run in the cone
 * part, [8] passes it ran its all-row part only, [9] planned passes told to end at it (its experts not staged) -- 0s
 * from a plugin that writes 6. Returns how many the plugin wrote. */
/* Lever PSK-CR (ds41-pskcr): [10] replay passes the plugin cut, [11] their layer-rows run, [12] their layer-rows not run
 * below the first PSK layer, [13] kv-source compressor chains a replay pass skipped, [14] replay passes that were not
 * all-replay (decode rows or another prefill beside them: the chain ran, its stores masked) -- 0s from an older plugin. */
constexpr int kPskStats = 16;
int  psk_stats(int64_t out[kPskStats]);
/* Lever PSK-DS's live counters (ds41-pskl20, /stats "dspark_pfctx", the plugin's rad_dspark_pfctx_stats, rank 0's):
 * [0] dspark_pfctx (-1: no plugin serves it), [1] context passes cut, [2] their rows not run, [3] the rows they ran. */
int  dspark_pfctx_stats(int64_t out[4]);
/* Levers M1 / IX-LDSR2 / IX-NI's live counters (ds41-int9b, GET /admin/fn4 "i9b"), cumulative, counted at issue (a
 * recorded pass when it is recorded): out[0..5] deepseek41's rad_i9b_stats (rank 0): M1 declared, fused launches, their
 * rows, launches left unfused below the switch's rows, index_score runs issued under ix_ni, the plane bytes they leave
 * unwritten; out[6..9] libr4d's rad_ix_stats (every rank summed): LDS-form launches, their rows, index_score launches under
 * ix_ni, index_candidates launches under ix_ni; out[10] (tp8 loop P38) WMMA-form index_score launches under lever BFR (ix_lds
 * bit 2). 0s where no plugin serves them. */
constexpr int kI9bStats = 11;
void i9b_stats(int64_t out[kI9bStats]);
/* Lever ARC's live counters (ds41-int10, GET /admin/fn4 "arc"; libr4d's rad_arc_stats, cumulative, launches of the
 * four-rank exact two-shot at overlap 0 counted when issued -- a recorded pass when it is recorded): [0] coded launches
 * (rank 0), [1] their rows, [2] plain launches (rank 0, any ds41_arcoded), [3] their rows, [4] plain launches below the
 * threshold, [5] plain launches at or above it (the coded form declined the message), [6] coded launches over every rank.
 * 0s where no plugin serves them. */
constexpr int kArcStats = 7;
void arc_stats(int64_t out[kArcStats]);
/* Levers 1U-MX / 1U-GQ / 1U-E2's live counters (ds41-int11, GET /admin/fn4 "i11"), cumulative, counted at issue (a recorded
 * pass when it is recorded): out[0..5] deepseek41's rad_i11_stats (rank 0): GQ layers declared, q_a + kv pair launches, out_a
 * g0 + g1 pair launches, E2 layers declared, E2 split launches, their rows; out[6..7] libr4d's rad_mx_stats (every rank):
 * mhc_mix launches in a wide-wave form, their rows. 0s where no plugin serves them. */
constexpr int kI11Stats = 8;
void i11_stats(int64_t out[kI11Stats]);
/* Levers FUSE-R / FUSE-M (ds41-fuse): deepseek41's rad_rfuse_stats [0..3] (forms declared, layers, passes in form 1, in
 * form 2; rank 0) then libr4d's rad_fuse_stats [4..7] (mhc_mix FIN launches under ds41_mix_fin, their rows, the fused
 * router's launches, their rows; every rank); 0s where no plugin serves them. */
constexpr int kFuseStats = 8;
void fuse_stats(int64_t out[kFuseStats]);
/* Lever WMK (ds41-wmk2): libr4d's rad_wmk_stats [0..3] (ds41_wmk now, part-order launches issued, their rows, calls declined
 * to today's path); 0s where no plugin serves it. */
constexpr int kWmkStats = 4;
void wmk_stats(int64_t out[kWmkStats]);
/* Lever E1's live counters (ds41-e1, /stats "engdd"; the plugin's rad_engdd_stats, rank 0's, cumulative): Engram layer
 * passes deduplicated, rows not computed in them, rows pooled in them, layer passes kept whole by the 48-row guard, layer
 * passes below the repeat share, steps with a deduplicated layer, layer passes with no launch above the band -- 0s and a
 * return of 0 with no plugin serving it. */
int  engdd_stats(int64_t out[7]);
/* The scheduler, after every step: drafts verified and accepted, the head's and prompt lookup's apart (GET
 * "accept"; under draft_depth0 2 every head draft is a probe's). */
void note_draft_accept(int64_t head_drafted, int64_t head_accepted, int64_t lookup_drafted, int64_t lookup_accepted);
/* The depth-0 context skip (draft_ctxskip). The engine, at bring-up: whether it set the skip up (draft_ctxskip=1 is
 * refused otherwise; GET "ctxskip" only once registered). */
void ctxskip_register(bool capable);
/* tp8 S5 review: a two-node pipeline leader with lanes, whose steps interleave in the ring the skip keeps:
 * draft_ctxskip=1 is refused naming that (GET "ctxskip" capable 2), so a run's switch probe drops it by name. */
void ctxskip_refuse_lanes();
/* The engine, at bring-up (lever Z0-A): whether arena_d0 can act (a decode rung below the largest declared). */
void arena_d0_register(bool capable);
/* The engine, at bring-up (lever Z0-W): whether draft_lend_w can act (declared and set up on every rank). */
void draft_w_register(bool capable);
/* The engine, at bring-up (lever LF): whether place_lf can act (every rank places dynamically). */
void place_lf_register(bool capable);
/* The engine, at bring-up (levers SWL / L2, ds41-swl): whether place_swap_lent, heat_min_gain_x100 and heat_hyst_x100
 * can act (every rank places dynamically: a heat engine and a mover that move). */
void swl_register(bool capable);
/* The engine, after every block drafter's turn: steps whose context pass was skipped, refill passes and their
 * rows, kept rows dropped (a sequence finished or preempted, or older than the drafter's window), refills forced
 * by a full ring, rows kept now, and the ring's step slots and MiB a rank. */
void note_ctxskip(int64_t skipped, int64_t refill_passes, int64_t refill_rows, int64_t dropped_rows,
                  int64_t ring_full, int64_t pending_rows, int64_t ring_slots, int64_t ring_mib);

/* Lever SA / HB (ds41-sahb). The engine, at bring-up: whether stage_short can act (a prefill stager and a span's shared
 * level on every rank) and whether place_hb can (the dual heat on every rank). */
void sahb_register(bool stage_capable, bool hb_capable);
/* The engine, at every step release (every rank thread parked): lever SA / HB's live counters (GET "sahb"), kSahbN
 * per rank for up to kSahbRanks ranks (see state_json). */
constexpr int kSahbN = 16, kSahbRanks = 8;
void note_sahb(int rank, const int64_t* v);
/* Lever SP (ds41-int9). The engine, at bring-up: whether stage_full_min / stage_full_pick can act (a prefill stager on
 * every rank). At every step release: lever SP's live counters (GET "sp"), kSpN per rank for up to kSahbRanks ranks. */
void sp_register(bool capable);
constexpr int kSpN = 9;
void note_sp(int rank, const int64_t* v);
/* Whether a request may set `name` to `value` (epoch_bump included); false with the reason. On a
 * two-node pipeline's leader (set_peer_check) a plugin switch this node refuses is taken when the
 * other node takes it. */
bool check(const std::string& name, int value, std::string* err);

/* ---- tp8 S4: the two-node pipeline (review F2 / F3). Unused on one machine: no peer is set, the
 * request counts are only counted and no "peer" object is reported. ---- */
/* The switches a pipeline's follower takes from its leader: those that act on a node's own passes
 * or placement -- every plugin switch, aql_acq, route_copy_ov, place_lf, place_swap_lent,
 * heat_min_gain_x100, heat_hyst_x100, place_hb. The scheduler's and the drafter's are the leader's. */
bool follower_switch(int i);
/* Every request this node applied (apply_pending) per switch: how many so far, and the last value
 * asked (as asked, not as applied: a leader that holds no layer of a lever reports it 0). */
void requests(uint32_t* count, int32_t* value);
/* The follower: request every follower_switch whose count advanced past `taken` (updated); a value
 * this node refuses is skipped with its reason in `skipped` (a lever it does not declare), never a
 * failure. Returns how many were requested; apply_pending applies them. */
int  follow(const uint32_t* count, const int32_t* value, int n, uint32_t* taken, std::vector<std::string>* skipped);
/* The leader, once the link serves: asks the follower for its verdict on name = value (1 takes, -1
 * refuses with the reason, 0 no answer). */
using PeerCheck = std::function<int(const std::string&, int, std::string*)>;
void set_peer_check(PeerCheck f);
/* This node's own verdict, 1 or -1 (the follower's answer to the leader's ask). */
int  check_node(const std::string& name, int value, std::string* err);
/* The leader: the follower's applied values as it reported them (GET's "peer" object). */
void note_peer(const int32_t* v, int n);
/* Server thread: queue a value; false (with the reason) for anything check() refuses. */
bool request(const std::string& name, int value, std::string* err);
/* Scheduler thread, every rank thread parked: apply what is queued. Returns true when anything
 * changed; sched[i] (kSwitches entries) is the value to set for each scheduler switch, kNoChange
 * where it did not change: draft_adaptive 1 adaptive, 0 fixed (a request for -1 arrives here as the
 * configured window), the others their value. */
constexpr int kNoChange = -2;
bool apply_pending(int step, int* sched);
/* {"switches": {...}, "pending": {...}, "epoch": n, "applied_step": n, "plugins": n, "draft_capable": n,
 *  "draft": {...}, "accept": {...}, "lend": {...}, "ctxskip": {...}} -- "lend" only once a scheduler registered
 *  (lend_register), "ctxskip" only once the engine did (ctxskip_register). */
std::string state_json();

}  // namespace fn4
}  // namespace rad

#endif
