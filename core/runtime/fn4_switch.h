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
 *                   0 today's issue. 2 (tp8 loop P48b) = 1, and where a launch takes the Engram twin (RADIANCE_DS41_TWIN
 *                   class 8) the dedup runs on it: launches of <= 64 rows kept, the unique rows on the int8 GEMM. RADIANCE_DS41_ENGDD=0 | 1 declares it (and starts at that value); unset: 1 refused,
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
 *                   Bit 3 (values 8 .. 15, lever MXU, tp8 loop LC5 (a)): over MXFP4 index keys the WMMA forms unpack
 *                   each key without a branch (e4m3 by a byte permute, v_cvt_pk_f32_fp8, an exact power-of-two
 *                   multiply) -- the same bf16 keys, so the same bytes; bf16 keys move nothing. N up to 15 at load.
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
 *                   + 100000 x P (lever PHG, tp8 loop D170, DECODE round 133; P 1 .. 100): also the DUAL heat's prefill gain
 *                   (HeatParams::prefill_gain, a prompt row's credit to the prefill heat) = P / 100 on every rank, read by the
 *                   next credited histogram; P 0 (every value 0 .. 10000, i.e. today's) puts back the start's gain
 *                   (RADIANCE_HEAT_PREFILL_GAIN, else 1.0). So {"heat_min_gain_x100": 500150} = min_gain 1.50 + prefill gain
 *                   0.05, {"heat_min_gain_x100": 150} = today. Why (M START 57 mx57-p15's T1 miss logs, zero card): the decode
 *                   passes that run BETWEEN a newcomer body's segments read 119 / 159 host-pool units a pass in place on the
 *                   follower / leader rank 0 against 16 / 12 in steady decode, the extra ones in the layers just past the body
 *                   (follower 20-24, leader 31-37), while the body layers' misses fall: the body's prefill credit (gain 1.00)
 *                   promotes its own layers' units during the body (16 moves a step) and the victims are units decode reads
 *                   next. The reported value is min_gain x 100 + 100000 x the P last set (0 = the start's gain).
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
 *                   101 .. 164 (tp8 loop D20): from n - 100 rows the depth is HELD at draft_dcap. Each + 200 (201 .. 264 / 301 ..
 *                   364; tp8 loop D89, lever DLH; + 400 = 401 .. 464 / 501 .. 564: held at the drafter's maximum instead, the
 *                   max form): also UNDER those rows the head depth is held at the deepest stop of the
 *                   cycle's drafting sequences (at most the drafter's maximum) -- no yield choice there, each sequence still
 *                   drafts min(D, its own stop); refused without a drafter that runs
 *                   the adaptive window. Exact: it moves only which depth a step verifies. The pipeline's run line 'draft depth
 *                   under N decode rows (tp8 loop D89)' gives each lane's cycles under N rows, those whose head depth cut the
 *                   window under the deepest stop, those the hold set, and the cycles by head depth (counted whatever the value).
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
 *                   + 128 x N (tp8 loop P81, lever MLB; N 1 .. 63, with bit 1 or 2): the merge acts only while the decode lanes' last
 *                   steps decoded <= N sequences (Scheduler::decoded_seqs over the lanes that are not parked); above N the lanes run
 *                   split as under 0 (merged lanes split back once no decode step is in flight) -- one value merges at c4 / c8 and
 *                   leaves c16 / c32 split (lq187 mg1: c32 -6.0 %). The merge run line counts the rounds over the bound.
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
 *                   after xn's gather (P26 off), 1 P26, 2 + P26b, 3 + P26c (the kv / index sources of ratio > 1 without xn's
 *                   gather: the indexer's projection over the quarter, iw gathered; tp8 loop PREFILL round 38).
 *   ds41_sphc_seg   deepseek41 (tp8 loop P25s; 87): 0 .. RADIANCE_DS41_SPHC_SEG (starts at it): 0 = the follower's segment
 *                   passes whole (P25 off), 1 / 2 P25, 3 + P25b. Each only takes away what the env declared; exact at every
 *                   value (SP is the replicated pass's fold and bytes; X1 / X2 carry every row whichever side shards).
 *   pp_bg_room      engine, the two-node leader (tp8 loop P23s; 88 here, after ds41_sphc_seg): RADIANCE_PP_BG_ROOM in process --
 *                   0 = the shared budget (one ~1.1k newcomer a BG step), 256 .. 65536 rows a BG lane's inbox (lane_split_bg's
 *                   cap); starts at the env's; taken only with a BG lane (else 0). With ds41_bi 7 (PMM) a batched BG step runs its
 *                   newcomers' routed MoE as one pass a layer. Exact: multi-prefill steps are one process's (lever NOA / P23).
 *                   + 1048576 x K (tp8 loop D146, lever BGC; K 1 .. 8; rows 0 = the shared budget): while K or more BG lanes are
 *                   busy, a lent newcomer tries the busy BG lanes first (idle ones only when no busy one has room / the join
 *                   window), so the newcomers that arrive during a BG step ride the next BG pass together (LaneSet::bg_coal).
 *                   + 16777216 x H (tp8 loop D146b, lever BGH; H 1 .. 20, needs K): a BG lane whose inbox holds ONE whole
 *                   newcomer, with no step in flight, does not plan while a decode lane runs requests and the newcomer has waited
 *                   < H x 100 ms, so BGC's next newcomer joins it (LaneSet::bg_hold_c, Scheduler::bgh_hold); costs <= H x 100 ms of TTFT.
 *                   + 536870912 x L (tp8 loop D178, lever BGL, DECODE round 137; L 1 .. 3, needs H): BGH holds only while the decode
 *                   lanes run at most 8 x L requests (LaneSet::bg_hold_max_seqs); above that the newcomer plans at once (BGC alone).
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
 *                   Order only: a pass's later segments go later, never another pass (rule A, as M4's segment gaps). -1 (tp8
 *                   loop R78) = back to the start's value (the table's 'never requested', GET's value before any request).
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
 *                   + 131072 (tp8 loop D64): a TAIL BAND BG step (fn4 pp_tband 1 / 3 / 4 / 5: every fresh BG step at --pp-cut
 *                   10,33 with D50 / D51) runs its HEAD in these segments, its tail whole -- the held frame keeps the tail band
 *                   flag, the follower's parts end at t - j and the leader's tail starts there, as lane_head's band step; without
 *                   it such a step runs its parts whole (D39), so LSP never segmented a BG step beside D51. Order only (rule A).
 *                   + 262144 (tp8 loop D64b, with + 131072): that step's TAIL in segments too -- the first from t - j (X2's receive at
 *                   the band layer), then at the declared tail boundaries (all above t), the last with the sampler; without it the
 *                   tail runs whole.
 *                   + 524288 (tp8 loop D95, lever LSO): a BG step whose prompt entries are PIECES of longer prompts (context > 0 or not
 *                   the prompt's last row; no snapshot restore, no cone replay, no snap_head entry) runs in segments too, beside the
 *                   position-order guard, with two rules that keep the order it guarded: (1) before any head (whole or a first
 *                   segment) of a step carrying one of its requests goes out, the step issues its remaining head segments; (2) its
 *                   tail starts only after every older step in flight carrying one of its requests had its tail taken. Not with
 *                   RADIANCE_PP_LEAD_SEG_SHIP=1 (P27); + 65536 (no guard) wins over it. Order of issue only (rule A). Why: the
 *                   AgentX shape's LBG pieces (2,048 rows at 30-130k context) run their leader parts whole, so a decode step
 *                   beside one takes p50 152 ms vs 24 ms (lq308 l2).
 *                   + 1048576 (tp8 loop D95): segments for those pieces ONLY -- a BG step of whole fresh prompts runs its parts whole
 *                   (LSP's own segments off), so the bit's A/B moves the pieces alone (a c4 / c8 newcomer keeps BEST's whole parts).
 *                   + 2097152 (tp8 loop D113, lever DHA): a BG step of >= RADIANCE_PP_SEG_ROWS rows planned while a decode lane's step in
 *                   flight has its X2 landed (its tail is the next one taken) HOLDS its head -- the step stays planned, its head (whole or
 *                   a first segment) goes out once each of those decode steps has had its tail taken (that lane's next head planned and
 *                   issued at the round's top first), at most RADIANCE_PP_DHA_BOUND_MS (default 200) later --
 *                   so the decode lanes' next heads reach rank 0's stream before it and their passes run on the follower while it runs
 *                   here, instead of behind it (lq321b x1: one decode step a decode lane between two piece heads at every depth, a
 *                   decode tail taken behind a 120-208 ms piece head holds the host in its collect). Every prompt-carrying step planned
 *                   behind a held one is held behind it (plan order = issue order among them); decode-only steps go at once. Order of
 *                   issue only (rule A, as ready-first's tails). Works with any form (0 = whole parts) beside RADIANCE_PP_LEAD_SEG=k.
 *   pp_seg_set      engine, the two-node FOLLOWER (tp8 loop D33; 95 here, after pp_lead_seg): which of the follower's declared
 *                   segment boundaries (RADIANCE_PP_SEG_LAYERS, at most RADIANCE_PP_SEG_MAX - 1 of them) split a pass: n + 64 x s,
 *                   n 0 .. 31, s 0 .. 7 -- every s-th boundary inside W(h, t) (0 = 1: all), then the first n of those (0: all
 *                   of them). 0 = every declared boundary (the start's program). With RADIANCE_PP_SEG_MAX=32 and SEG_LAYERS=1 at
 *                   W(10,32): 15 = 11..25 (the program before D33: [25,32) whole), 0 = 11..31, 128 = 12, 14 .. 30 (= SEG_LAYERS=2's
 *                   set). A body reserve's boundary (pp_fol_reserve) splits the pass whatever the set. RADIANCE_PP_SEG_SET=v on the
 *                   follower starts it at v; the follower takes the leader's request (its own check: boundaries declared; the
 *                   leader checks the range only). Order only: where a pass's segments end, never a pass's ops (rule A, M4).
 *                   -1 (tp8 loop R78) = back to the start's value (the table's 'never requested', GET's value before any request).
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
 *   ds41_csplit     deepseek41 (tp8 loop P47; 103 here, after aql_hdp): 0 -- the candidate layer's indexer unsplit where its keep
 *                   words cross (the follower of W(10, 32): layer 20, every rank every row's full-width index_score), as before; 1 --
 *                   split there as at every other index layer, the keep rows all-gathered after it. Needs RADIANCE_DS41_CAND_SPLIT=1
 *                   at load on BOTH nodes (keep's pitch padded to 16-byte words, X2's keep part with it; the follower declares the
 *                   part + gather), which starts it at 1; without the env 1 is refused. Exact either way (lever I1's split + a word
 *                   gather). The follower takes it with the leader's; the leader holds nothing it changes.
 *   pp_send_ash     engine, BOTH nodes (tp8 loop P46; 105 here, after sched_lane_room): 1 -- a row-sharded payload (an SP pass's X1
 *                   on the leader, X2 on the follower under RADIANCE_DS41_SPHC_X2) of >= N rows: every rank packs its share into its
 *                   own card staging buffer on the pass's stream and a side stream of the card copies it into the send ring (the
 *                   split send's handshake unchanged), so the pass's stream goes on with the next pass while the share crosses PCIe;
 *                   0 -- every share on the pass's stream, as before. The ring's bytes are the same either way (a copy's order only).
 *                   Needs RADIANCE_PP_SEND_ASH=N at start (the staging buffers, kept by the budget on every rank; passes of >= N
 *                   rows issued live), which starts it at 1; without the env 1 is refused. The follower takes the leader's request.
 *   aql_waitk       core, the AQL backend, BOTH nodes (tp8 loop W1s, PREFILL round 42; 106 here, after pp_send_ash): lever WAITK
 *                   (DRAFTER round 49, reviewed in DECODE W1: core/device/aql.h) in process. 0 -- an event / ride wait is its
 *                   barrier-AND alone, as before; 1 -- an event wait (rad_event_wait) whose signal is still pending at enqueue gets a
 *                   one-wave wait kernel (an aside packet) on the waiting stream AHEAD of the unchanged barrier-AND, so the packet
 *                   processor never holds a pending barrier (one costs every other queue of its CP pipe ~+40 us a packet); 2 -- 1, and
 *                   ride waits (rad_ride_wait) too; 3 -- lever ASK (tp8 loop P155, PREFILL round 120, in process only): 1 only for an
 *                   event wait enqueued on a LATE stream, one made after Engine::serve sealed the engine's streams (libr4d's AsyncCard
 *                   side streams: lever ASH's share copy waits there on `packed` for nearly the whole head -- the pending barrier the
 *                   27.11. drift ran through, drift-1127/REPORT.md); the engine's own streams' waits and every ride wait stay plain.
 *                   Scheduling only: no kernel's bytes change (rule A). Read at every wait; nothing
 *                   is allocated, so 1 / 2 / 3 are taken without the env. Unset: the start's RADIANCE_AQL_WAITK (0 / 1 / 2, the parse of
 *                   rad::aql::waitk_mode_of). A follower switch (each node's own waits). A tape capture keeps its waits plain either way.
 *   aql_ika         core, the AQL backend, BOTH nodes (tp8 loop W3s, DECODE round 45; 107 here, after aql_waitk): lever IKA (DRAFTER
 *                   round 50, reviewed in DECODE W3: core/device/aql.h) in process. 0 -- every played packet keeps the fences it had
 *                   without the lever (the acquire rule's own marks, the packet release); 1 -- a self-acquiring kernel's played packet
 *                   (its module lists it in r4d_ika_kernels: libr4d / exl3r4d built with R4D_IKA) drops the packet release unless a
 *                   record or ride completes on it, and the acquire where haz_mark's IKA walk allows; the other packets take that
 *                   walk's rule marks. Both mark sets are made when a pass is recorded, so the switch picks at play: no re-recording,
 *                   and 0 is exactly the packets of a start without RADIANCE_AQL_IKA. Fences only: no kernel's bytes change (rule A).
 *                   2 (DRAFTER round 53, lever IKB) -- 1, and core's own device-local copies / fills (core/device/aql_blit.hip) are
 *                   LAUNCHED in their self-acquiring forms (the same loads / stores), so a routing copy also goes through haz_mark's
 *                   IKA walk on its exact ranges; the kernel is picked at launch, so a pass re-records (the epoch) as at every change.
 *                   Needs RADIANCE_AQL_IKA=1 at start (which kernels are self-acquiring is read at their first launch), which starts
 *                   it at 1; without the env 1 / 2 are refused and it reads 0. A follower switch (each node's own played packets).
                   3 (DRAFTER round 64, lever CBL) -- 2, and where lever CIK is on (RADIANCE_AQL_CIK=1 at start) those copies / fills
                   launch in their CHAIN-CAPABLE forms (aql_blit.hip *_cik: CIK's entry and exit), which the backend chains as it chains
                   CIK kernels; the same loads / stores (rule A); without CIK 3 launches as 2. Re-records as 2 does.
 *   sched_lane_room scheduler (tp8 loop D56; 104 here, after ds41_csplit): 0 -- a lane's admission room gates (a fresh prompt's whole
 *                   rest, a preempted request's whole recompute, beside every runner's rest of prompt + a block each) count the asking
 *                   lane's running requests, as before; 1 -- they count every lane's (each lane's running set and the ones its plan left
 *                   out), as one process's gate counts its one running set: a long prompt in one lane waits instead of being admitted
 *                   beside another lane's unfinished one (both then run out: a preemption by recompute). One lane / one process: the
 *                   same either way. Admission order only (rule A). Read at every gate the scheduler asks; the leader's (not a follower
 *                   switch, not handed over). Unset: the start's RADIANCE_SCHED_LANE_ROOM (0 / 1).
 *   ds41_rr1        deepseek41 (DRAFTER round 54, lever RR1; 108 here, after aql_ika): 1 -- after a step's ONE MoE pass from row 0,
 *                   the step's end routing report names the core's counts row (rad_route_counts), which that pass's own report
 *                   (right after its router) already filled with the same counts, so the core takes it in place: one copy
 *                   dispatch fewer a routed layer and step on the compute stream (trunk and DSpark layers); the report's count,
 *                   step and tape route step are as before. 0 -- both reports copy, as before. Host bookkeeping and one
 *                   op-less copy only: no kernel's bytes change (rule A). A plugin switch (the follower takes the leader's);
 *                   read at issue (a flip re-records). Unset: the start's RADIANCE_DS41_RR1 (0 / 1).
 *   dspark_mhr      deepseek41 (levers DMR / DML / DOF; 109 here, after ds41_rr1 -- tp8 loop R45): the DSpark drafter's mHC
 *                   forms 0..5 (1 lever DMR, 2 + fold c, 3 + pcn, 4 + DML (the late attention mix), 5 + DOF (o_rope + o_q in
 *                   one launch where RADIANCE_DS41_DSPARK_MHR=5 declared it)); the plugin serves the name, but before 109
 *                   the core did not list it, so every POST naming it was refused as an unknown switch (a kit arm with it
 *                   was skipped). Proposals only. A plugin switch (the follower takes the leader's); read at issue (a flip
 *                   re-records). Unset: the start's RADIANCE_DS41_DSPARK_MHR (0..5).
 *   dspark_hs       deepseek41 (lever DHS, DRAFTER round 57; 110 here -- tp8 loop R45): 1 -- at a DHD-cut DSpark query pass the
 *                   last stage's post-attention ops run on the S x H head rows only (gather_rows after its attention, the
 *                   stage's stream buffers swapped, the head reads the compacted rows); 0 -- the whole block's rows as before.
 *                   1 is taken only where RADIANCE_DS41_DSPARK_HS=0 / 1 declared its ops (refused where a rank's declare
 *                   failed; a node without the env takes the value and issues as before). Proposals only. A plugin switch;
 *                   read at issue. Unset: the start's RADIANCE_DS41_DSPARK_HS (0 / 1).
 *   host_spin       core, BOTH nodes (tp8 loop D61, DECODE round 48; 111 here, after dspark_hs): how a host thread waits on the
 *                   pipeline's critical path. v = N + 256 x M: N 0..255 = spin up to N x 100 us (a pause loop on the condition)
 *                   before blocking as before; 0 -- every wait blocks at once, as before (today's program); M 0..15 = the sites
 *                   (0 = every site): 1 the rank barrier (a release and a join: core/runtime/rank_barrier.cpp), 2 the leader's
 *                   wait for a lane's drafter passes (Engine::lane_tail_finish's step_end_), 4 a frame's way in (net::NodeLink:
 *                   the receive thread's socket read, polled without blocking, and recv's queue wait), 8 the lane loops' poll naps (sleep_for 20 / 50 / 100 us: a spin of that length, so a
 *                   poll lands every ~20 us instead of every ~80 with the default 50-us timer slack). Timing only: no issue
 *                   order, step, byte or plan rule reads it (rule A). Read at every wait. Unset: the start's RADIANCE_HOST_SPIN
 *                   (the same values; anything else = 0). A follower switch (each node's own threads); one machine takes it too
 *                   (its rank barrier).
 *                   + 4096 (tp8 loop D91, lever SAI, DECODE round 88; 4096 .. 8191 = any of the above + it): the two-node LEADER
 *                   issues a whole lane head (Engine::lane_head) BEFORE it sends that step's frame -- the frame is made where
 *                   it is today (pp_frame, the same bytes from the same state), the ranks are released, and only once they are
 *                   back does the host send the drafter builds queued and the frame (the link's message order unchanged: the
 *                   builds, then the frame; X1 may now leave before the frame, lever P27's order). Only when the host's sends
 *                   happen moves, never a pass, a plan or a byte (rule A). Why: at c1 the leader host's path from the drafter's
 *                   end to the next head is ~0.46 ms, ~0.31 of it these sends (lq268, D78's parts), while the follower waits
 *                   ~3.4 ms a step on its card for X1 (lq301): the sends go where the follower has slack. Not where pp_ship owes
 *                   a KV-copy check before the frame (one lane); M9 / P27's segmented heads keep their own ship. The follower
 *                   takes the value and ignores the bit.
 *                   + 8192 x L (tp8 loop D91b, lever SAI's LOAD BOUND, DECODE round 89; L 1 .. 63, only with + 4096: up to
 *                   8191 + 8192 x 63 = 524287): SAI acts on a head only while the decode lanes' last steps decoded <= L
 *                   sequences in all (Scheduler::decoded_seqs over the lanes that are not BG: the load PREFILL's lever MLB and
 *                   D49b read); above L that head ships first, as without the bit (counted). One value = SAI at c1 / c4 and
 *                   today's ship at c8 and up (COORD 04:06: lq306 sa c1 -0.115 ms a step, c4 +2.4 %, c8 -1.6 % one run).
 *                   RADIANCE_HOST_SPIN takes the same values at start. Rule A as SAI (only when the sends happen).
 *   pp_bg_split     engine, the two-node LEADER's lanes (tp8 loop D62, DECODE round 49; 112 here, after host_spin): how a BG newcomer
 *                   is lent (Scheduler::lane_split_bg) with two BG lanes or more (RADIANCE_PP_BG_LANE >= 2): 0 -- whole, to one BG
 *                   lane (today's program); 1 -- tp8 dev M8's RADIANCE_PP_BG_SPLIT=1: cut at the 512-grid point nearest its middle
 *                   (>= 128 rows a side; answer-neutral: only which rows share a pass), the first piece to the first BG lane with
 *                   room, the rest to a later one; 2 -- as 1, but only where both lanes are IDLE (an empty inbox and no BG step in
 *                   flight), else whole (the low-load form: the follower starts on the first piece's body while the leader runs
 *                   the second piece's head). Read at each lend. Unset: the start's RADIANCE_PP_BG_SPLIT (0 / 1 / 2). The
 *                   leader's own (the follower skips it by name).
 *   aql_cik         core, the AQL backend, BOTH nodes (tp8 loop W9, DECODE round 50; 113 here, after pp_bg_split): lever CIK (DRAFTER
 *                   round 62) in process -- 1 = a chain-capable kernel (KernelRec::cik: RADIANCE_AQL_CIK=1 / 2 at start with lever IKA
 *                   and a module exporting r4d_ika_chain() = 1) chains: it waits in-kernel on its queue's counter and adds a lane at
 *                   its exit (with CHI / CTA where their env is on); 0 = it issues and plays as the IKA kernel it also is (its record
 *                   off: no wait, no add; the packets lever IKA gives it). Read at every live issue and every played packet (a tape
 *                   records the capability; a change bumps the epoch anyway). The plugins' named chained forms (RADIANCE_AQL_CIK=2)
 *                   are chosen at start and do not follow it. Unset: 1 where RADIANCE_AQL_CIK=1 / 2 at start, else 0; 1 needs that env
 *                   (which kernels are chain-capable is read at their first launch). Rule A: the launch-order mechanism only.
 *                   Lever CKW (DRAFTER round 108): N >= 2 = 1 for dispatches of at most N work-items only; a wider chain-capable
 *                   dispatch issues and plays as the IKA kernel it also is (RADIANCE_AQL_CIK_LANES=N's bound, in process).
 *   host_slack      core, BOTH nodes (tp8 loop D63, DECODE round 51; 114 here, after aql_cik): the TIMER SLACK of the host threads
 *                   that poll the pipeline's critical path with short sleeps -- the lane loops' naps (fn4::nap_us where host_spin
 *                   leaves them sleeping), the link's send proxy (its scan of the send rings after 64 idle scans), the verbs
 *                   receive-completion thread (after 1,024 idle polls) and the ring waits (ring_put / ring_take after 256 spins).
 *                   v = 1 .. 1000: each of those threads sets its own slack to v us (prctl PR_SET_TIMERSLACK) before its next
 *                   covered sleep, so a sleep_for(20 us) ends ~v us late instead of ~50 (the kernel's default slack for a normal
 *                   thread: 20 -> 82.8 us p50, tp8 loop D61's M); 0 = every thread back to its default slack (today's program: no
 *                   call is made while the switch was never above 0). No spin, no CPU held; the sleeps' lengths, counts and every
 *                   other rule unchanged (rule A: timing only). Once it was above 0, the covered sleeps are counted per site (asked
 *                   / slept us) and print beside host_spin's line. Read at every covered sleep. Unset: the start's RADIANCE_HOST_SLACK
 *                   (0 .. 1000; anything else = 0 with a line). A follower switch (each node's own threads); one machine takes it.
 *   pp_tband_bound  engine, BOTH nodes (tp8 loop D65, DECODE round 53; 115 here, after host_slack): fn4 pp_tband 5's WINDOW and
 *                   HYSTERESIS in process -- v = W + 10000 x H, W = 20 .. 5000 ms, H = 0 .. 500 permille: the leader judges the
 *                   follower's recent card working share against its own over the last W ms and bands once the follower's is
 *                   higher by > H (keeps the layer on the follower once the leader's is), a load report older than 4 W falls back
 *                   to 3's rule; the follower's load report covers its last W ms. -1 / 0 = the start's RADIANCE_PP_TBAND_BOUND_MS /
 *                   _H (defaults 200 / 20) on both, i.e. today's program (e.g. 200200 = the defaults as a value, 100 = 100 ms with
 *                   H 0, 200050 = 50 ms with H 20). Read at every decode step pp_tband 5 judges (the leader) and at every load
 *                   report (the follower: a follower switch, so both nodes use one window); inert at every other pp_tband. Where
 *                   the band layer runs only (rule A, D50's forms). One machine takes it (no pipeline: nothing reads it).
 *   sample_narrow   core, the sampler, BOTH nodes (DRAFTER track round 79, lever SNW; 116 here, after pp_tband_bound): 1 -- a
 *                   step whose every sampled row is a top-1 chain row (greedy over the split vocabulary, every row of a greedy
 *                   build), none asking for logprobs, no late temperature, no coupled verify, runs the vocabulary-parallel chain
 *                   at 2 candidates a rank (the served sample_topk, the gather of the first 2 pairs of its rows: 16 bytes a row
 *                   a peer, the merge of world x 2 pairs, the pick over 2) instead of the served 1024 (a gather of 8 KiB a row a
 *                   peer, a 4096-word merge a row); 0 = the served width. The same token by construction (each rank's argmax
 *                   word is in both sets; the merge's maximum is the global argmax, the lower id on a tie): rule A. Read at every
 *                   sampler run (live issue). Unset: 1 where RADIANCE_SAMPLE_NARROW=1 at start (which declares the narrow chain),
 *                   else 0; 1 needs that env. A follower switch (each node's own sampler); one machine takes it.
 *   exl3_x6w        exl3r4d (X6w, tp8 loop DECODE round 62 = QUEUE X6w-S; plugin ds41-x6w-rt; 117 here, after sample_narrow): 0
 *                   (today) or 1 -- the decode band's X3D-F (K = 2) and K25U (K = 2.5: gate_up G3, down U4) kernels with the K loop's
 *                   WMMAs replaced by per-row v_dot2_f32_f16 dots over 4-row windows of a run (each row's two half sums joined in
 *                   one order, moved into the WMMA's D layout; split-K, epilogue unchanged): a row's bytes depend on its own
 *                   activations and the weights alone, NOT the WMMA form's bytes -- rule B (user 18.11.; COORDINATOR 02:43
 *                   22.11.: its own reference, deterministic and the same alone and beside load). -1 when no loaded object serves
 *                   it (an exl3r4d before ds41-x6w-rt). A plugin switch: a pipeline's follower takes it from its leader.
 *                   X6w was dropped (QUEUE X6w-S); the same switch carries lever SWK (tp8 loop DECODE round 64 = QUEUE X12; plugin
 *                   ds41-swk 3602fc5a, which refuses 1): 2 -- the same kernels with the K loop's WMMA pairs as gfx1201's 2:4 sparse
 *                   v_swmmac_f32_16x16x32_f16, each token's K over two sparse-A rows, 8 tokens a pass, the rows' sums added once
 *                   and moved into the WMMA's D layout (rule B, its own reference); 3 -- 2 with the other index nibble order (the
 *                   card decides which of 2 / 3 is the right one; the wrong one is far off, not a rounding). The card named 2
 *                   (Xeon GPU2 slot s4, COORD 11:54 22.11.). 4 (tp8 loop DECODE round 67 = QUEUE X15; plugin ds41-swk
 *                   d4b42d9) -- 2 + the codebook fold's twins: with exl3_x3d 5 (X5F) the fold's kernels take the same sparse K loop
 *                   over the integer codes and apply the fold in SWK's row layout before the split-K sum (rule B, its own
 *                   reference); elsewhere 4 = 2; at 2 / 3 the fold keeps its own WMMA kernel. 5 (QUEUE X15b / X15c; plugin
 *                   ds41-swk 104f670 / b2cca12) -- 4 at K = 2 only: the K = 2.5 layers under exl3_x3d 5 run SWK's own twins (the
 *                   fold's K2.5 twins lost to them, Xeon GPU2 slots s6 / s7); the arm the cards run (ORDER 14:46 4 (a)).
 *   sched_pub_inc   scheduler (tp8 loop P61, lever PCI; 119 here, after pp_cold_bg): 1 -- a RUNNING prompt's chunk-by-chunk publish
 *                   (RADIANCE_SCHED_PUB_PROMPT=2, D55b) goes through PrefixCache::insert_inc: the same insert, done only over the
 *                   entries that changed since the request's last publish (its new chunk, entries that held another copy, the
 *                   snapshot pin's new range), not the whole computed prefix again (~9.9 ms a 4096-row chunk at 128k on the host,
 *                   O(context) a chunk on the leader's engine thread between a lane's tail and its next head), the last chunk's
 *                   publish (D55, before its first token) too; the close still publishes whole. Planning only, the cache's entries / blocks / pins / snapshots as the
 *                   whole insert leaves them (the LRU place of entries the running sequence holds differs until its close):
 *                   rule A. 0 = today (every chunk publish inserts the whole prefix). Read at every chunk publish; each node's
 *                   scheduler's own (the follower publishes nothing). Unset: the start's RADIANCE_SCHED_PUB_INC (0 .. 3).
 *                   Bit 2 (tp8 loop P63): a snapshot's key (PCBinding::prefix_hash, at every reserve and commit of a window snapshot,
 *                   every 2,048 rows on DeepSeek) extends the request's PROMPT chain from its memo instead of hashing from block 0
 *                   (host: 72.7 -> 1.2 ms over a 128k prompt, 4.43 -> 0.04 ms in its last chunk); the same keys (rule A). 1 = PCI
 *                   alone (READY 04:58), 2 = the memo alone, 3 = both.
 *                   Bit 4 (tp8 loop P98, lever PHL): past RADIANCE_SCHED_PUB_HOLD_MS's bound a fresh prompt whose head a RUNNING
 *                   sibling (any lane) is computing keeps waiting while that sibling's committed end moved within the last
 *                   RADIANCE_SCHED_PHL_MS (default the bound): two cold copies of one long prompt are computed once (lq321b: three
 *                   pairs of 645k prompts 1-7 s apart computed twice); the held prompt then hits the sibling's chunk publishes (D55b):
 *                   rule A. 0 = today (at the bound it computes the head itself). Read at every admission walk. Total cap (tp8 loop
 *                   P98b; lq333-stk arm tq held one prompt 84.2 s past the bound behind a sibling moving one chunk every < 3 s): the
 *                   hold ends for good at max(bound, the shared head's rows / RADIANCE_SCHED_PHL_ROWS_S) from the arrival (default
 *                   2,000 rows a second; 0 = P98's uncapped form); the lanes line names a wait the cap ended.
 *   pp_bg_restore   scheduler, the two-node LEADER (tp8 loop P67, lever RBG; 122 here, after pp_wait_steal): 1 -- a FOLLOW-UP TURN
 *                   under load (a prefix hit whose admission restores a snapshot: the Claude Code shape) beside its lane's decode rows
 *                   goes to a BG lane as a fresh newcomer does: its whole rest lent whole (M8) and, under pp_long_bg, the first
 *                   interval-grid piece of a longer rest (LBG), each carrying its StepEntry::ckpt_restore -- the BG lane's head
 *                   restores it on the leader's stream, the follower applies it from the frame before its pass, as any lane's step
 *                   does (M56 sec. 1). The snapshot is PINNED in the prefix cache (IPrefixCache::pin_snapshot) from the lend to the
 *                   piece's commit (begin_step's hand-out protection ends at the next lane's plan); a restore entry is never held
 *                   (D11 / LBG holds would drop the consumed restore). Why (lq283 p67a, read-only): the warm turn's restore chunk kept
 *                   home = one MIXED step (768 rows at 19,712 beside 3 decoders: 470 ms between its lane's steps vs 38-50 ms) and
 *                   the --prefill-interleave arm behind it (a newcomer on that lane admitted at its plan 9, 603.7 ms at the
 *                   scheduler). The rows, the restore and the cut are the home plan's own; only step composition changes: rule A
 *                   (M8's argument). 0 = today (kept home, kBgRestore). Read at every plan of a decode lane; the leader's (not a
 *                   follower switch). Unset: the start's RADIANCE_PP_BG_RESTORE (0 / 1 / 2).
 *                   2 (tp8 loop P77, lever RBH): 1 + a restore entry that no BG lane takes NOW (M8: no room; LBG: no idle BG lane) is
 *                   HELD for one -- out of this step, planned again at the next -- instead of running home as a MIXED chunk: its
 *                   SchedReq::ckpt_src is set back (the next plan's entry restores again) and its snapshot pinned once
 *                   (SchedReq::rbh_pin) across the hold, released when the re-planned entry is lent (the lend pins its own) or
 *                   runs home (at this lane's next plan: its step has committed) or the request leaves; the bound is LBG's,
 *                   RADIANCE_PP_LONG_BG_HOLD_MS (default 5000) from its first hold, then home as at 1. Why (lq292-stk50's RBG arms,
 *                   read-only): 8 of 65 follow-up turns found no BG lane for the restore and ran it home -- plan -> first token
 *                   749-1,989 ms (mean 1,405) vs 762-768 ms lent. The same restore, rows and cut a later step: rule A.
 *   pp_snap_head    scheduler + engine, the two-node LEADER (tp8 loop P70; 123 here, after pp_bg_restore): 1 -- at a cut W(h > 0, t)
 *                   a chunk whose snapshot sits at its END, of a sequence that started from a prefix hit (a follow-up turn: never
 *                   a P28 band / D39 tail band / P41 reverse pass, which need fresh / clean sequences), no longer holds its
 *                   sequence until its commit: the entry carries StepEntry::snap_head, the lending walks go on past it, and the
 *                   leader saves the snapshot's head-layer rows right behind the step's head (KVManager::checkpoint_save by row
 *                   parts) and the rest behind its tail, so the next chunk's head (issued later on the same rank streams) cannot
 *                   overwrite them. Why (FINDINGS PREFILL NOTE 15:58 23.11.): 54.7 % of the AgentX corpus's Claude Code requests
 *                   are follow-up turns whose rest crosses a 2,048 checkpoint point and pay that hold (lq283 p67a: ~0.4 s of a
 *                   1.40 s warm turn at c16). The same bytes saved (rule A); 0 = today. Unset: the start's RADIANCE_PP_SNAP_HEAD.
 *   pc_keep         scheduler + prefix cache, the two-node LEADER or one process (tp8 loop P82, lever PCK; 124 here, after
 *                   pp_snap_head): what the prefix cache keeps when it is full, P + 4 x R (0 .. 19). P = the snapshot retention in
 *                   force: 0 the start's --checkpoint-policy, 1 geometric-backoff, 2 tip-only, 3 keep-all (PrefixCache::retain runs
 *                   it when a reservation finds the store full, before the least recently used snapshot is evicted). R = the
 *                   pool's free reserve the publish trim keeps (Scheduler::trim_prefix_cache): 0 a quarter (today), 1 an eighth,
 *                   2 a sixteenth, 3 a thirty-second, 4 none (entries go only when an admission / a growth needs the room). Why
 *                   (lq308-agx l0, the DS AgentX A/B, harness export read-only): 21 of 164 measured requests were follow-up turns
 *                   whose session had a prefix and resumed at 0 (46 % of the arm's summed TTFT), with keep-all's ~49 snapshots a
 *                   100k session in 512 slots and the pool held at 75 % by the trim. Which snapshot or entry a hit resumes from
 *                   moves, never a byte of an answer (--prefix-resume exact: a hit resumes only where a cold prefill starts a
 *                   chunk): rule A. 0 = today. Unset: the start's RADIANCE_PC_KEEP.
 *   sched_bi_srpt   scheduler, one process or the two-node LEADER's decode lanes (tp8 loop P87, lever SRB = the Qwen line's
 *                   switch of the same name and values; 125 here, after pc_keep): under sched_bi_chunk 3 / 4 the step's prefill goes
 *                   to the prompt with the FEWEST ROWS LEFT -- the scheduler's running prefills by the rows to their prompt's end,
 *                   its fresh waiting prompts (where a card is free) by the rows past the prefix cache's probe (lookup's walk with no
 *                   LRU touch, no counter, no snapshot taken over; once a request, at most 2 a plan; unprobed = the whole prompt);
 *                   ties: a running one, then the lower id. A running choice plans first (the running prefills ahead of it sit the
 *                   plan out; the ones behind it may fill what its chunk leaves, as today); a waiting choice is admitted with every
 *                   running prefill sitting the plan out and the prompts ahead of it in the queue keeping their places (the ones
 *                   behind it may fill what it leaves). N >= 2: a prompt whose wait for its next chunk (a waiting one: since its
 *                   arrival) reaches N ms goes first, the longest-waiting first. Not on a BG lane, a --prefill-interleave hold, a
 *                   DST / NOA displacement / CBH / sched_srf step, nor while a running prefill carries a restore, a replay or a
 *                   bypass run or the queue holds a preempted / media / embedding request ahead; a choice refused (pool, budget)
 *                   is not chosen again for 200 ms. Why (QUEUE R87 / P87, lq308-agx read-only): the requests with an uncached rest
 *                   < 8k held 43.0 % of l0's summed TTFT, the <= 8-chunk prompts' TTFT 93 % at the scheduler -- behind a running
 *                   prompt's chunk and a FIFO queue; the Qwen line's SRB took TTFT p50 9.18 -> 1.31 s in process. Only WHEN a chunk
 *                   runs changes: each chunk is bi_chunk_plan's from its own request's state (rule A). 0 = today. Unset: the
 *                   start's RADIANCE_SCHED_BI_SRPT (0 .. 600000).
 *   tape_cap        core, BOTH nodes (tp8 loop D101, lever TCAP in process; 126 here, after sched_bi_srpt): N = 8 .. 1024 recorded
 *                   passes a lane (x the node's lanes) in each rank's tape LRU instead of the start's (RADIANCE_TAPE_CAP, D99, or
 *                   kTapes 24); 0 = the start's. Read at every recording: a lower cap drops the least recently used tapes first,
 *                   a higher one keeps more. A play writes the recorded dispatches, so the cap moves no byte (rule A); the change
 *                   bumps the epoch as every switch does (every pass records once more). Why (QUEUE D101): the env form needs a
 *                   start of its own; the Qwen line's AgentX decode passes after a prefill piece were issued live (19 % of the
 *                   wall, KEPT at 256), the pair's BEST re-records 7.9-10.7 % of the leader's keyed passes at c16 / c32.
 *   pc_unrest       scheduler + prefix cache, the two-node LEADER or one process (tp8 loop D103, lever UNR3 in process; 127 here,
 *                   after tape_cap): the prefix cache's F72 mode (D102) -- 0 off (today), 1 F72's rule (a publisher's own snapshots
 *                   deeper than an entry the cache keeps another publisher's copy of are retired), 3 UNR3 (its own copies stay as an
 *                   overlay of those snapshots); 2 = 1, as RADIANCE_PREFIX_UNREST. Unset: the start's RADIANCE_PREFIX_UNREST. The cache
 *                   TAKES the value at the next /reset_prefix_cache (Scheduler::reset_prefix_cache, after the drop), so a mode starts
 *                   on an empty cache as a fresh start's would (the AgentX arms' protocol: POST, then reset). Moves no byte by itself
 *                   (rule A: which snapshot a hit resumes, and over whose copy). Why (QUEUE D103): the env form needs an AgentX start of
 *                   its own (20-75 min) for READY 14:44's room-cost A/B.
 *   pc_entry        scheduler + prefix cache, the two-node LEADER or one process (tp8 loop D116, lever PCE in process; 128 here,
 *                   after pc_unrest): the prefix cache's entry in tokens (D110's lever PCE) -- 0 the groups' lcm (today: 2 tokens on
 *                   DeepSeek), N an N-token entry (a multiple of the lcm, <= 4096, dividing the chunk quantum, where every snapshot
 *                   lands). Unset: the start's RADIANCE_PREFIX_ENTRY_TOKENS. The cache TAKES the value at the next
 *                   /reset_prefix_cache (Scheduler::reset_prefix_cache, after the drop) when the drop left it empty (no snapshot handed
 *                   out / reserved that step, no incremental publish state, no host tier); else, or for an N the geometry refuses, it
 *                   keeps its entry and says why in one line. Never POSTed: no call, no line (the program of before). Moves no byte by
 *                   itself (rule A: the same hits, D110's mem_test d110_pce). Why (QUEUE D116): the env form needs an AgentX start of its
 *                   own (START 2p, ~60-90 card min) with only a cross-start control; in process it is an arm of any AgentX start.
 *   pp_dha          the two-node LEADER's lanes loop (tp8 loop D117, lever DHA without the LSO ring; 129 here, after pc_entry): 1 =
 *                   lever DHA's hold rule (tp8 loop D113: a BG step of >= RADIANCE_PP_SEG_ROWS rows planned while decode lanes' tails
 *                   are ready -- X2 landed, no BG segments, nothing lent -- holds its head until each of those tails was taken, at most
 *                   RADIANCE_PP_DHA_BOUND_MS (200 ms); the prompt-carrying steps planned behind it wait behind it in plan order) WITH OR
 *                   WITHOUT RADIANCE_PP_LEAD_SEG -- pp_lead_seg + 2097152 is the same rule but needs that env (the segment ring, 276.7
 *                   MiB a leader card at the AgentX form), which the AgentX release form does not carry. 0 = today; unset = the start's
 *                   RADIANCE_PP_DHA (1 = on, else 0) -- set on BOTH nodes: the rendezvous compares every switch's value (the follower
 *                   never reads it), so the leader alone with the env refuses the start. Either switch turns the rule on (OR). Order of
 *                   issue only (rule A, as D113).
 *   pp_kvf          core, BOTH nodes (tp8 build lane, lever KVF; 130 here, after pp_dha): N = 2 .. 64 -- the KV-copy check's
 *                   CRC-32C (RADIANCE_PP_KV_CHECK; Engine::pp_kv_crc, on each node's step thread while the pipeline is drained) over N
 *                   threads, parts of >= 4 MiB combined in order (net::crc32c_par / crc32c_combine: the same value for every byte),
 *                   a host-backed group's bytes read in place in its pinned mirror and a card group's through two pinned 64-MiB
 *                   staging buffers in turn (the next part's copy beside this part's CRC) instead of one pageable 64-MiB vector
 *                   copied and hashed serially (M lq331 x1 / x1p: ~1-2 GiB/s, ~180-200 ms a check on each node, ~120 s of the
 *                   pair's 1,880-s arm stalled). 0 = today's serial form; unset = the start's RADIANCE_PP_KV_CHECK_THREADS (0 if
 *                   unset). Set on BOTH nodes (each node hashes its own copy; the follower takes the leader's request); the values
 *                   compared are the same, so no byte moves (rule A); RADIANCE_PP_KV_CHECK_DUMP keeps the serial form.
 *   pp_lbp          the two-node LEADER's lanes loop (tp8 build lane, lever LBP, item 2; 131 here, after pp_kvf): 1 = an idle BG lane
 *                   with an empty inbox, about to plan, first has each decode lane lend its running LBG prompt's next interval-grid
 *                   piece to it (Scheduler::lbp_pull: lane_long_bg's walk from n_computed + the rows in flight, the lend the home's next
 *                   plan would make), so the piece's head goes out at the BG lane's commit, not up to a decode cycle later (FINDINGS
 *                   PREFILL NOTE 09:05: the follower's receive spin at a piece's segment 0 = 88 % of its X1 wait in BG stretches).
 *                   Needs pp_long_bg > 0 (LBG). 0 = today; unset = the start's RADIANCE_PP_LBP (1 / 2 = on, else 0) -- set on BOTH
 *                   nodes (the rendezvous compares every switch's value; the follower never reads it). Order of issue only (rule A).
 *                   2 (tp8 loop PREFILL round 97, lever LBO; FINDINGS PREFILL NOTE 16:24 25.11.: at 1 the pull goes to the FIRST
 *                   running LBG prompt of decode lane 0, 1, ..., so a 645k prompt took 71 % of an arm's BG rows and 20-26k cold rests
 *                   behind it waited 47-112 s, 'held 218 plans for a BG lane') = the same pull for the eligible LBG prompt with the
 *                   FEWEST rows left over every decode lane (SRB's order, sched_bi_srpt); ties: lane order, then running order.
 *                   + 4 (tp8 loop D127, DECODE round 112 = QUEUE P102 (b), lever LBL; 4 / 5 / 6 = LBL alone / with LBP / with LBO): a
 *                   decode lane's TOKEN-PRODUCING entry (the last chunk) of a prompt whose LBG pieces are in flight (s.lent > 0, or a
 *                   piece still in a BG inbox, or LBG's snapshot hold) goes through LBG's walk (lane_long_bg) -- its pieces, the token
 *                   piece last, lent to idle BG lanes on the one-process grid with their own snapshots -- and, when none is idle or a
 *                   refusal stops the walk, is HELD out of the home's step (planned again at the next plan) instead of running home as
 *                   a MIXED step beside the lane's decode rows (M lq333: 116-169 such last chunks an arm, 54.7-81.9 lane-s = 25-41 % of
 *                   the decode lanes' MIXED excess). Nothing of it in flight: M8's whole lend / home as today. Needs pp_long_bg > 0.
 *                   Order and placement of the prompt's own grid pieces only (rule A).
 *                   + 8 x K, K 1..3 (tp8 loop D141, DECODE round 117, lever LBK; on a pull form 1 / 2, with or without LBL: 9, 10, 13, 14,
 *                   17, 18, 21, 22, 25, 26, 29, 30): the pull is made only while fewer than K OTHER BG lanes have a step in flight or a
 *                   piece in their inbox, so at most K BG lanes run pulled pieces of the running LBG prompts and the rest stay for the
 *                   homes' own LBG walks (newcomers) and give the leader's card back to the decode lanes (M lq350-sta ilm3b, FINDINGS
 *                   DECODE ANSWER 10:0x 26.11.: LBP over three BG lanes ran 5.0 BG steps a second through two 645k prompts' prefill, decode
 *                   105 tok/s vs 168-238 in the other arms, admission waits in 87 % of the window, six 20-75k newcomers 61-104 s TTFT).
 *                   Order of issue only (rule A).
 *   stage_noyield   core, BOTH nodes (tp8 loop R107, lever SNY, PREFILL round 107; 132 here, after pp_lbp): 1 = in a pass the
 *                   prefill stager armed, a collective takes no link hold (issue.cpp: rad_link_hold), so the stager's copy lists
 *                   (RAD_COPY_YIELD) never pause between their ~1 MB pieces while a collective runs -- today a collective holds the
 *                   card's link from its issue to its end, the wait for the other ranks included. Why (M mx02-xmc 26.11., the release's
 *                   MXFP4 experts on tp8, cold 64k 15.19 s): the follower's 4,096-row passes run back to back at 761-886 ms, the MoE
 *                   ('f') 149.6 ms a 1k rows against ~42.5 of MoE compute (Xeon xm form, 10 layers), and its collectives r + h + g
 *                   35.5 ms a 1k rows (~145 ms a pass) -- time the next layer's copies stand still while every layer's MoE waits on
 *                   them. Placement of link time only: the same copies and the same collectives, so the same bytes (rule A). Set on
 *                   BOTH nodes (each node's own passes; the follower takes the leader's request); 0 = today; unset = the start's
 *                   RADIANCE_STAGE_NOYIELD (1 = on, else 0). Read at every armed pass's start. A pass the stager does not arm (every
 *                   pass with all experts on the card, e.g. EXL3 2.25 on the pair) takes no hold either way.
 *                   + 8 lever FSA (D154; 8 .. 13), + 16 FSA without its loan hold (24 .. 29), + 32 FSA on one-prompt split passes
 *                   only (D160, lever FS1; 40 .. 45, 56 .. 61), + 64 x K (K 1 .. 3, with + 8: FSA copies only the units
 *                   one of the last K big steps routed; D181, lever FSK; 72 .. 253): see stage_noyield_fsa / _hold / _one / _fsk.
 *                   + 512 on any value (tp8 loop D179, lever PHS, DECODE round 145; the LEADER's): a BGH-held newcomer's head's first
 *                   routed layers pre-staged at lever SA's place while the hold lasts (stage_noyield_phs).
 *   arena_hold      core, BOTH nodes (tp8 loop D151, lever ALH, DECODE round 122; 133 here, after stage_noyield): H = 1 .. 60000 --
 *                   the activation arena's loan to the expert slab regrows H ms after the last step larger than today's (the floor
 *                   falls to the latest step's level), instead of the start's RADIANCE_ARENA_HOLD_MS (unset: 2000 ms); a step whose
 *                   prompt continues (a long prompt's next chunk follows) keeps today's hold, so a chunked prompt does not recall the
 *                   slab at every chunk. Why (M START 48 26.11., the MXFP4 pair at c16 / c32, read-only logs): the cells are LEADER-
 *                   bound (rank 0 in parts 95-99 %, the follower 69-75 % working) and the leader's decode lane step follows its slab:
 *                   in BG-free windows c32 58 ms at ~5,870 slab units a rank, 78 at ~5,620, 88-98 at ~5,400 (c16 39 / 49 / 70-75); a
 *                   1.0-1.6k-row BG newcomer's step lends 1.07 GiB (lever SA's ring, stage_short) or 2.09 GiB instead of the decode
 *                   rung's 3.06-3.50, and the 2 s hold after each BG head / tail release keeps the slab cut 71-77 % of a cell at a
 *                   newcomer every ~1.6 s. Placement only (rule A): a unit's bytes are the same in the slab and in the pool; a
 *                   regrow's fills wait on the compute gate (Mover::record_gate) and a recall drains both streams, as today.
 *                   0 = today; unset = the start's RADIANCE_ARENA_ALH_MS (H, else 0; set it on BOTH nodes: the rendezvous compares
 *                   env). A follower (lever FAL's arena) takes the leader's request; its passes carry no prompt plan, so there a
 *                   full-plan pass (a long prompt's chunk) keeps today's hold and a smaller one (a BG newcomer's body) takes H. At
 *                   --pp-cut 10,32 (START 49) the FOLLOWER binds c16 / c32 (in parts 95-99.7 %, the leader 51-55 % during BG) and its
 *                   loan sits at the 2,112 level's 2.28 GiB instead of 3.25-3.79 most of a cell. Read at every lane step's / follower
 *                   pass's end (Engine::arena_tick).
 *                   + 100000 (tp8 loop D172, lever BRP, DECODE round 134; 100000 .. 160000 = H + 100000): a pipeline FOLLOWER's split
 *                   pass (a BG newcomer's body, a pair of them, a MIXED step run in segments) of more rows than the span's shared
 *                   level takes the smallest rung of RADIANCE_PP_ARENA_RUNGS_HIGH (follower start env) that holds it instead of the
 *                   full plan, so the arena above that rung stays lent to the expert slab through it and through the hold after it.
 *                   A pass that arms or may arm the prefill stager (a lone prefill pass run whole, FEL's segments, an FSA segment,
 *                   IFL's PRB level) keeps today's level rule; without the variable, or below 100000, today's rule exactly. The
 *                   leader ignores the + 100000 and takes H as before. Placement only (rule A).
 *                   + 200000 (tp8 loop D173, lever BRL: 200000 .. 260000, with BRP's 300000 .. 360000): a pipeline LEADER's lone step
 *                   of 2+ prompts that continues no prompt (a BG pair / triple's head or tail) of more rows than the span's level
 *                   takes the smallest RADIANCE_PP_ARENA_RUNGS_HIGH rung (then the LEADER's start env too) that holds it, with the
 *                   prefill stager's ring at that rung's own place right above its buffers (a rung whose place would not fit below
 *                   the full plan's ring is not offered), instead of the full plan; every other leader step keeps today's level.
 *   pp_xo_skip      core, BOTH nodes (tp8 loop D156, lever XSK, DECODE round 125; 135 here, after pp_prb_x): bits, 0 = today --
 *                   1 = the in-layer expert staging (lever XO, RADIANCE_XO_SLOTS) stages nothing: Ctx::xo_stage_run launches no
 *                   xo_begin and hands the serve thread no list, so the layer's xo_gub / xo_dnb / xo_end are not launched either
 *                   (xo_split_run keys on the stage having run) and its pooled units are read in place; 2 = the expert prefetch
 *                   (RADIANCE_XPREFETCH) predicts nothing for the next layer (xp_predict_run launches no xp_logits / xp_plan; the
 *                   next xp_step only restores what an earlier prediction patched). Why (M START 60 mx60-mxk 26.11., read zero card
 *                   on its own stamps): after the loadid32 blocks every c16 / c32 cell is LEADER-bound and the leader's c32 decode
 *                   head pass is 33.4 ms against 24.9 fresh with the same kernel time (busy 22.2 / 22.5): its gaps grow 2.4 -> 11.5
 *                   ms, 8.2 of them at the play-stretch boundaries of the MoE block, where these host steps launch their kernels live
 *                   (router -> qi 1.51, qi -> gate_up 2.33, gate_up -> pooled gate_up / down -> pooled down 1.89, down -> gather 0.70,
 *                   copy -> qi 0.67 ms a pass); XO lands 31-38 % of its gate_up units in time, the rest are read in place anyway.
 *                   Placement only (rule A): a pooled unit's bytes are the same from a staged copy and in place. Read at every call;
 *                   a layer whose staging ran finishes it (the splits key on it), so a flip mid-layer leaves no table patched.
 *                   Each node's own (the follower takes the leader's request); unset = the start's RADIANCE_PP_XO_SKIP (0 .. 2047).
 *                   4 (tp8 loop D158, DECODE round 127) = XO's gate_up copy job ends at the next 64 KiB above the down codes' start
 *                   (kXoCutAlign) instead of at it, so the bytes right after the gate_up region land with the gate_up part (a unit
 *                   whose rounded cut reaches its stride goes whole as one job): the A / B of the one XO data path found that only
 *                   XO's split copy exposes -- at R4D_MXF_D3=2 PAD4K=0 the gate_up d ends exactly at the down codes, so until the
 *                   down job lands the slot holds the previous unit's bytes there (FINDINGS DECODE NOTE 03:18 (4), H1). Same bytes.
 *                   + 8 x K, K 1 .. 15 (tp8 loop D171, lever FSB, DECODE round 135; 8 .. 127, bits 1 / 2 / 4 beside it): a pipeline
 *                   FOLLOWER's BG newcomer body run in segments (a lone prefill pass of prompt rows only, split, no FSA / FEL, PRB not
 *                   holding a body) copies, right behind each segment it issues, up to 16 x K pooled units a rank of the NEXT segment's
 *                   layers (hottest first) into the slab slots of as many resident units of the layers the body has passed (coldest
 *                   first, dropped to their host copies at once), on the transfer stream behind that segment's kernels; the copied
 *                   units stay published at their host copies through the passes issued between the segments (read in place, waiting
 *                   on nothing) and are published at their slots right before the next segment goes out -- settled where the copy
 *                   landed, else in transfer with their layer's event (Engine::fsb_issue / fsb_publish, Mover::fsb_swap). Why (M
 *                   START 57's miss logs, FINDINGS DECODE NOTE 11:40 + ADDENDA 11:53 / 11:54): a follower newcomer's MoE reads ~5.8-6.3
 *                   GiB a rank in place (~constant per newcomer) while the link idles ~120 ms p50 between its body's segments (START 88
 *                   P22b); the same prize as lever FSA without the stager's ring (where START 65's fault sat). Placement only (rule
 *                   A): a unit's bytes are the same in its slot and in its host copy; needs RADIANCE_PP_PRB=1 on the follower (the
 *                   trunk classes' host copies). The leader ignores the + 8 x K.
 *                   + 128 (with K >= 1: 136 .. 255): a swap of up to 16 x K units right before EACH other pass issued in the gap
 *                   (beside a decode pass, never beside the next segment), none in a gap no pass runs in.
 *                   + 256 x J, J 1 .. 7 (tp8 loop D176, lever FSP, DECODE round 136; 256 .. 2047, every value below 256 beside it):
 *                   when a pipeline FOLLOWER takes a BG lane's run frame with prompt rows while idle (its main loop: no split pass
 *                   in flight, every rank parked; PRB mode, PRB holding no body) and that lane's X1 has NOT landed yet, it copies,
 *                   before the pass is issued, up to 64 x J pooled units a rank of the body's first 8 layers [h, h + 8) (layer order,
 *                   hottest first) into the slab slots of as many resident units of the body's other layers [h + 8, t) (coldest
 *                   first, dropped to their host copies at once), on the transfer stream behind the compute stream's work so far;
 *                   they are published at the pass's first segment (settled where landed, else in transfer with their layer's
 *                   event). Why (M, mx143-c31b = milestone 4 logged, follower P22b): ~40 % of c16 / c32 newcomer bodies spin on X1
 *                   at their first segment (mean 44-50 ms a body, ~110 ms where it waits) with the link idle, and FSB copies only
 *                   from segment 1 on. Placement only (rule A), FSB's mechanism; with K 0 too.
 *   xpf_klist       core, BOTH nodes (dev1129 XPF, lever XKP, 29.11.; 136 here, after pp_xo_skip): 0 = today; bits 1 / 2 / 4 --
 *                   the mover's copy lists of that path go as the core's gated link-copy kernels (lever SDK's aql_copy_link_gated,
 *                   in list order on the list's stream, the link gate polled before each 1-MiB piece) instead of the card's SDMA
 *                   queue: 1 = the prefill stager's lists (Mover::stage_units), 2 = lever PRB's and FSB's swap lists
 *                   (prompt_swap, its deferred lists, fsb_swap), 4 = the heat moves (flush_moves: promotions + the demotions that
 *                   write back); + 8 x (W - 1), W 1 .. 16 = workgroups a copy (each 128 threads x 16 loads = 32 KiB in flight).
 *                   Why (zero card 29.11., dev1129/xpf/STATE.md): on the AgentX leader the stager's lists carry ~8 of the ~10 GB/s
 *                   a rank the mover copies, beside long passes, where SDMA copies cost VRAM-bound kernels +8..+18 % (pair card,
 *                   LEVERS SDK) and kernel copies -1..-3 %; at drafter heights the 1-WG kernel copy lost (+13..+29 %) -- so per
 *                   path, in process. RADIANCE_AQL_LIST_SDMA=0 (lever SDK) still sends every list to the kernels, width 1.
 *                   Placement only (rule A: the same bytes land in the same list order). Read at every list; each node's own;
 *                   unset = the start's RADIANCE_XPF_KLIST (0 .. 127).
 *   pp_prb_x        core, BOTH nodes (PREFILL TEAM 1126 build round 2; 134 here, after arena_hold (133); PREFILL round 112 renumbered it at the merge with DECODE's ALH), bits, 0 = today:
 *                   1 = lever PWD: a rank's compute lane puts ONE stream wait on each event of lever PRB's bulk swap
 *                   (Mover::prompt_swap, one event a layer) instead of one a weight -- today every weight of every moved unit
 *                   puts its own barrier-AND packet (4 a unit: ~1,536 a layer a rank, ~18,400 in the first chunk of a cold
 *                   64k prompt). Sound for the same reason as lever TRB's play-time memo: a stream wait orders every later
 *                   packet on that stream, and a PRB event is recorded only between passes (every recording bumps the
 *                   residency's stable serial, which empties the memo). 2 = lever PTU: while PRB holds the body, every body
 *                   release swaps in the body units that went back to the host since the entry / the adoption (the arena
 *                   loan taken back from lent slots at the first full-level pass: START 44's leader re-staged ~0.39 GiB a
 *                   rank and the follower 1.045 GiB a rank in EVERY body pass), with the coldest non-body units as victims,
 *                   restored at LEAVE -- on the leader; 4 = PTU on the follower too (its victims are cone units its last pass
 *                   then reads from the host, so it pays only where the follower binds). Placement / order of waits only
 *                   (rule A). PREFILL round 112: 8 = lever PEL on the leader (as RADIANCE_PP_PRB_EARLY_LEAVE=1: the body leaves behind the
 *                   prompt's last head, its victims' restore gated behind its kernels), 16 = lever TFL with PEL (as
 *                   RADIANCE_PP_PRB_TAIL_FILL=1: that leave also fills the tail layers' pooled units, the coldest body units
 *                   dropped for them, swapped back after the tail); a follower ignores 8 / 16. PREFILL round 113: 32 = lever
 *                   FPIE on the follower (a leader ignores it): its body enters after 3,000 ms without a step frame (PIE on the
 *                   follower; RADIANCE_PP_FOL_PRB_IDLE_MS=N at its start turns it on from the start at N ms), the next run frame
 *                   adopts it when the leader holds its body for a long prompt's body pass (frame bit 12) and leaves first
 *                   otherwise -- START 57: the follower's ENTER (5.5 GiB a rank, 336 ms) sits in its first pass of every cold, and
 *                   the cold 16k is follower-bound. 64 = lever FEL on the follower: the prompt's last pass (run whole and unarmed
 *                   today) runs as its body segment [h, L) and cone segment [L, t) (L = PRB's body end, a declared
 *                   RADIANCE_PP_SEG_LAYERS boundary) with PRB's leave issued between them, so its cone reads the victims from the
 *                   card as their copies land (START 57: that pass read 7.75 GiB a rank of cone experts in place in 462 ms while
 *                   the leave behind it restored 3.24 GiB at 25.5 GB/s for nobody); + 128 = that leave also fills the cone's other
 *                   pooled units (lever TFL's pick), swapped back at the next frame; + 256 = also a last pass the prefill stager
 *                   would arm (the 64k / 130k last pass; a spanned 16k's), which then runs unarmed; RADIANCE_PP_FOL_EARLY_LEAVE=1 /
 *                   2 / 3 at the follower's start = 64 / 192 / 448. PREFILL round 114: 512 = lever IFL on the follower (with FPIE;
 *                   a leader ignores it): at FPIE's idle entry its arena loan goes to the allowance of the level a PRB body pass
 *                   takes (recalled before the entry picks its victims, or grown) and the lent slots are filled behind the entry's
 *                   copies, so the next cold's passes neither recall nor regrow it -- START 57 / 60: the loan regrew at a cold's
 *                   first frame and its fills (~2.26 GiB a rank) shared the link with a body pass whose collectives ran ~2x
 *                   slower (+55..+75 ms on one pass of a 16k cold); 59 + 512 = 571. 1024 (with 64) = lever FRL: FEL's leave rolled over
 *                   the last pass's body, cut at every declared segment boundary inside it: behind each body segment but the last its
 *                   layers' body units leave by address and the victims take their slots (lowest cone layer first), so their copies
 *                   cross the link while the later body layers run (START 61: FEL's cone waited ~60 ms for its first layer behind the
 *                   whole body); + 2048 (with 1024 and 256): an armed last pass's cone segment keeps its prefill stager (walking
 *                   from L: the units still pooled after the leave are staged). PREFILL round 115: 4096 (with 64) = lever FLH: the
 *                   FEL / FRL segments the prefill stager does not arm take the card's link hold around their collectives (as an
 *                   armed pass's do), so PRB's swap copy lists beside them pause during each collective (START 75: FRL's body
 *                   segments ran r / h / g at 4.2-4.3 ms against 1.0-1.2 ms; the follower's own). PREFILL round 116: 8192 = lever
 *                   PSS: each node's PRB swaps (prompt_swap: enter / top-up / leave / tail fill / back) copy on a transfer stream of
 *                   their own, gated on the compute stream as before, so they never queue behind the prefill stager's lists (which
 *                   wait on compute-stream progress) or other transfer work; the shared transfer stream waits for each swap's end,
 *                   so later transfer work is ordered behind it as before (START 75: the leader's last tail ran layers 32-39 in
 *                   372-403 ms after the first switch write following a cold, op f ~ a layer's fill copy time; QUEUE P143). Set on
 *                   BOTH nodes. PREFILL round 117: 16384 = lever PFR on the LEADER (a follower ignores it): the swap a head release
 *                   makes (PRB's ENTER, PIE's adopt top-up, PTU) issues its copies at the pass's first routed op instead of before
 *                   the pass, so the token ops and layer 0's attention run before the DMA engine takes the link (START 57: with the
 *                   copies at 24-26 GB/s right behind the gate the first chunk's token ops waited 34-164 ms = ~ the copies' time,
 *                   PF 'pre'; QUEUE P146). PREFILL round 118: 32768 = lever SSO on the LEADER (a follower ignores it):
 *                   RADIANCE_PP_SPAN_SHORT acts as 0, so a lone prompt of any length plans the span plan's pieces an idle engine
 *                   plans (SPAN_TAIL and the cone rules as without it) -- on the MXF pair the start's SPAN_SHORT 24576 runs the cold
 *                   16k in 7 pieces of 2,048 (+ the joined end) where the span plan runs 5, and a leader head costs ~35 ms a piece
 *                   whatever its rows (STARTs 61 / 65 / 97 PF lines; QUEUE P148); exact as SPAN_SHORT's cut is (every boundary the
 *                   span plan's or an interval's). Read at every lone prefill piece's plan (Scheduler::lane_span_cut). PREFILL
 *                   round 119: 65536 = lever HLE on the LEADER (a follower ignores it): a plain head part (no band, no reverse
 *                   pass) gives its prefill stager the layer end h (place/stager.h hle_head_layer_end), so a pass with cone rows
 *                   (PSK end none: a cold prompt's last chunk, a newcomer) no longer stages the tail's first routed layer during the
 *                   head's last layers only for end_pass to retire it unread (START 100: 0.86-0.92 GiB a rank a last head, its
 *                   layers 7-9 +17.5..+18.8 ms; QUEUE P150); placement only. Read at every head part's issue (Engine::lane_head).
 *                   131072 = lever RGH on the LEADER (a follower ignores it; its own IFL, bit 512, sets its loan at FPIE's idle
 *                   entry): Engine::arena_tick does not regrow the activation arena's loan while PRB holds the body for a cold
 *                   prompt -- the leader ticks the lend rule only after a step, so after a long prompt the loan regrew inside the
 *                   next cold of 2,048-row pieces and its lent-slot fills shared the body heads' link (START 100: rank 0 175 units /
 *                   784 MiB every 16k cold, 0 at 64k / 130k; heads 1-3 +27..+64 ms over the steady 105.8 ms), and the last head's
 *                   full-plan recall dropped them again; one 'lever RGH ...' line a prompt it held a regrow in (QUEUE P152);
 *                   placement only.
 *                   262144 = lever LIR on the LEADER (a follower ignores it; its IFL, bit 512, settles its own loan): at PIE's idle
 *                   entry (Engine::prb_idle_tick) every rank's activation arena loan is recalled to 0, the full plan's allowance,
 *                   before the entry picks its victims -- the decode before an idle gap left the loan at the decode level, PIE's
 *                   ENTER placed body units in lent slots and the cold's first head's recall pooled them for PIE's adopt to top up
 *                   on that head (DRIFT mxD1: 16k 772 units / 3.38 GiB, chunk 0 134.9 vs 95.1 ms; 131k 3.43-5.43 GiB, chunk 0
 *                   128.5-186.0 vs 105.3 at 0 B); with RGH the loan then stays 0 while PRB holds the body; one 'lever LIR ...' line
 *                   an entry (QUEUE P153); placement only.
 *                   524288 = lever VHI on the FOLLOWER (tp8 loop P161, PREFILL round 122; a leader ignores it): PRB's entry, its idle
 *                   entry (FPIE) and the top-ups take their victims from the HIGHEST non-body layer first (the coldest first inside a
 *                   layer; prb_pie.h vic_order) instead of the coldest over all non-body layers, whose ties fall to the lowest layers
 *                   (START 57's miss log: rank 0's pooled live units at the 16k's last pass 229-333 at layers 20-22 vs 110-190 at 23-30;
 *                   under FRL those layers' MoE runs 2.2-2.5x the rest while their restores land, mx143 / mx151); every victim still
 *                   comes back at the leave; one 'lever VHI ...' line an entry on the follower (every mode: rank 0's victims by
 *                   layer); placement only.
 *                   1048576 = lever RKL on the FOLLOWER (tp8 loop P162, PREFILL round 123; a leader ignores it): a follower pass at the
 *                   full plan (level 0: a cold's 4,096-row body chunk, its 2,688 / 2,849 / 3,489-row last piece) that the prefill stager
 *                   would stage nothing in (unarmed, or armed with no pooled unit in its routed layers before its layer end: PRB holds
 *                   the body) keeps the ring region at the arena's top lent (rank 0 ~0.98 GiB) instead of taking the whole loan back, so
 *                   the units in it (IFL's fills: the victims FPIE's entry just dropped) stay resident and FRL's leave skips them
 *                   (mx151 / mx164: 'the arena loan now 0 B on rank 0' after every cold); one 'lever RKL ...' line a prompt's leave on
 *                   the follower; placement only.
 *                   2097152 = lever RKR on the FOLLOWER WITH RKL (tp8 loop P164, PREFILL round 124; alone, or on a leader, nothing): such a
 *                   kept full-plan pass whose rows fit a RADIANCE_PP_ARENA_RUNGS_HIGH rung (milestone 7: 2560,3072,3584) runs at the smallest
 *                   one -- its buffers end below the full plan's -- and keeps that rung's whole lend (1.47 GiB at 3,072 / 1.28 at 3,584 on
 *                   m7's follower vs RKL's ~0.98-GiB ring region), the loan grown to it and its new slots filled behind the pass from the
 *                   hottest pooled units; every cold's last two pieces are rung-sized (16k 2,688 / 2,849, 64k / 131k 3,200 / 3,0xx); one
 *                   'lever RKR ...' line a prompt's leave on the follower; placement only.
 *                   4194304 = lever FLIR on the FOLLOWER (tp8 loop P165, PREFILL round 124; a leader ignores it): the leader's LIR there --
 *                   at FPIE's idle entry the arena loan recalled to 0 before IFL's step (which grows it to the cap and fills it behind
 *                   the entry's copies) and before the entry's victims, so the decode-time units of the lent slots (body units among
 *                   them: mx167 V1 '2.99 GiB -> 1.81 GiB, 0 lent slots filled', then 0.778 GiB of body staged in every body pass and
 *                   read in place in the last) are dropped first and the entry copies the body in whole; one 'lever FLIR ...' line an
 *                   entry; placement only.
 *                   8388608 = lever RKG on the FOLLOWER with RKR (tp8 loop P169, PREFILL round 126; a leader ignores it): RKR's loan
 *                   growth only while the prompt's full-plan passes have all been kept (no RKL fallback since its last PRB leave), so a cold
 *                   whose body was not whole (no FLIR recall, or no idle entry) does not regrow the loan from 0 and fill it behind its last
 *                   pieces (mx176-rkr: Y +55-60 ms, the straight cell under Z +33 ms); the RKR line names the passes it held; placement only.
 *                   16777216 = lever BVD on the FOLLOWER (tp8 loop P170 step 2, PREFILL round 127; a leader ignores it): a cold's last pass
 *                   that is a TAIL BAND pass (the leader's fn4 pp_tband 6 / 2: it ends at t - j) and runs FEL / FRL's leaves restores
 *                   the victims of layers < t - j only inside it and holds as many body units for the band layers' victims, which the
 *                   leave behind the pass (its copies gated behind every segment) puts back; one 'lever BVD' line a pass; placement only.
 *                   33554432 = lever LRL on the LEADER with PEL (tp8 loop P163 (e), PREFILL round 128; a follower ignores it): the
 *                   prompt's last head rolls PEL's leave (+ TFL's fill) -- at RADIANCE_PP_LRL_CUTS (default 2,5) every rank swaps the
 *                   body units of the layers before a cut out and PRB's victims / TFL's fill units (lowest layer first) into their slots
 *                   at the first op it issues past their last use, gated behind what it issued (the head's collectives take the link hold
 *                   unless RADIANCE_PP_LRL_HOLD=0); PEL's leave behind the head takes the rest; one 'lever LRL' line a head; placement only.
 *                   Unset = RADIANCE_PP_PRB_X at start (0 .. 67108863).
 *   pp_wait_steal  scheduler, the two-node LEADER (tp8 loop P65, lever WST; 121 here, after pp_long_bg): D = 1 .. 8 -- a decode
 *                   lane's plan first takes FRESH waiting requests (never planned, nothing looked up or held) from the other decode
 *                   lanes' queues while it has a free card for each and the two lanes' live counts (running + waiting) stay within D
 *                   of each other after the move; it admits them in this plan (M8 then lends a newcomer whole to a BG lane as before)
 *                   and they are its sequences for life. Why (lq280, read-only): a newcomer's wait at the scheduler is its home
 *                   decode lane's next plan -- the closed loop lands it on the lane that just lost a request 3-4 ms after that lane
 *                   planned, so it waits one lane cycle (c16 / c32 p50 44 / 52 ms) while the other decode lane plans p50 ~20 ms
 *                   earlier at c16. A request's tokens do not depend on its lane (batch invariance across lanes): rule A. 0 =
 *                   today. Read at every plan of a decode lane; the leader's (not a follower switch, not handed over). Unset: the
 *                   start's RADIANCE_PP_WAIT_STEAL (0 .. 8, 257 .. 264, 513 .. 520, 769 .. 776).
 *                   + 256 (tp8 loop P76, lever WSH): ALSO a waiting request that its own lane's plans have only HELD under
 *                   --prefill-interleave (every one of them a hold: no admission walk asked for it, nothing looked up or reserved) while
 *                   that lane's hold goes on, when the taking lane holds none -- the same free-card and D rule. Why (FINDINGS PREFILL
 *                   NOTE 19:xx 23.11., lq292 read-only): the hold (after a MIXED chunk of a continuing prompt, N steps admit nothing)
 *                   kept 1-7 newcomers a c16 follow-up-turn arm out for 241-873 ms mean (17-38 % of the arm's wait at the scheduler)
 *                   and 204 of loadid32's 470 short newcomers for 2,151 ms; WST's fresh rule never takes them (their lane planned).
 *                   The held lane keeps its decode-only steps; the request rides the taking lane's plan (M8 lends a newcomer whole to an
 *                   idle BG lane as before). Rule A as WST. D + 256 with D 1 .. 8; 256 alone is not taken.
 *                   + 512 (tp8 loop P80, lever WSL; on D or D + 256): THE BOUND SHRINKS AT LOW LOAD -- a move must also leave the
 *                   two lanes' live counts within (a + b) / 4 of each other (a + b = their live total, integer division): D_eff =
 *                   min(D, (a + b) / 4). One or two sequences never move (c1 / c2), four keep 2 + 2 (a 3 + 1 split refused), eight
 *                   and more as D. Why (FINDINGS PREFILL NOTE 22:56 23.11., lq301 vs lq293 read-only): at D 2 a c4 cell ran 3 + 1
 *                   splits in 21-25 % of its decode-lane steps (2-sequence steps 36-38 % vs 81-85 % without WST; c4 -5.0 %) and a
 *                   lone c1 request alternated the decode lanes; D 1 alone also refuses the c16 / c32 takes (7 + 1 -> 9 + 7) that
 *                   carried WST's -26..-32 % wait. Rule A as WST. 512 alone is not taken.
 *   pp_long_bg      scheduler, the two-node LEADER (tp8 loop P59b, lever LBG; 120 here, after sched_pub_inc): N = 1 .. 8 -- a LONG
 *                   prompt under load: a chunk a decode lane plans beside its decode rows (a MIXED step) whose prompt continues past
 *                   it leaves the step, and its rows from there go as the chunks an idle engine plans with no span (lane_alone_chunk
 *                   at the checkpoint-interval grid: the pieces one process plans beside other work, <= the shared budget) one a
 *                   lane to the first N BG lanes that are IDLE (an empty inbox, no step in flight), in the planning order; with no
 *                   idle BG lane it is held (left out of the step, planned again at the next) while pieces of the prompt are in
 *                   flight, else up to RADIANCE_PP_LONG_BG_HOLD_MS (leader start env, 0 .. 60000, default 5000) from its first such
 *                   hold; either way the home's step goes out with its decode rows alone and arms no --prefill-interleave hold.
 *                   After that, or on a KV / slab refusal with nothing of it in flight, the chunk stays: today's MIXED step. The pieces are ordinary
 *                   lent pieces of a BG lane (segmented on the follower as a newcomer's, M8), on the interval grid, >= the quantum;
 *                   a KV refusal or a snapshot at h > 0 stops the walk as the lending walk's: rule A, the same tokens. Measured
 *                   case (lq278 / lq279 loadid32): a 31,416-token cold prompt into c32 = TTFT 17.1-25.0 s vs ~2.2 s alone, one
 *                   ~2,048-row piece every ~12 home steps (sched_interleave 8) while the BG lanes idle ~85-90 %. 0 = today. Read at
 *                   every plan of a decode lane; the leader's (not a follower switch, not handed over). Unset: the start's
 *                   RADIANCE_PP_LONG_BG (0 .. 8).
 *                   + 16 (tp8 loop R79, LBT): ALSO while its lane's --prefill-interleave hold runs (the plan carries no prompt row
 *                   home), a running prompt's next interval-grid chunk is planned FOR THE IDLE BG LANES ONLY -- lent there as above
 *                   or left out of the step, never run home, the hold going on -- so the BG lanes keep taking a burst's pieces while
 *                   home chunks hold their lanes. Planned after the step's own rows and admissions (they lose no budget), never with
 *                   a restore, a cone replay or a last chunk (those wait for the hold's end as before), never preempting (a KV
 *                   refusal stops the walk). Why (FINDINGS PREFILL NOTE 22:xx 23.11., lq297's lc32l burst read-only): both nodes
 *                   worked ~55-62 % while 32 x ~75k cold prompts went in beside decode: every decode lane ran one ~4.1k-row MIXED
 *                   step + 7-8 decode-only hold steps a cycle and the BG lanes ran 11 steps in 6 min. + 32 (LBN): no time hold
 *                   (RADIANCE_PP_LONG_BG_HOLD_MS acts as 0): with no idle BG lane and nothing of it in flight the chunk runs home at
 *                   once (today's MIXED chunk + hold), so home chunks and BG pieces run side by side. The pieces are LBG's: rule A.
 *                   + 64 (tp8 loop P79b, LBW): a piece for an IDLE BG lane (empty inbox, no step in flight) is the chunk an idle
 *                   engine plans from there WITH its span (lane_alone_chunk: one process's grid for this prompt alone, e.g. 4,096
 *                   rows at --prefill-span 2, as lever CDP lends a lone cold prompt's chunks) instead of the no-span interval piece
 *                   (<= the shared budget): a piece wider than the shared budget is that BG step's one sequence (lane_reserve; M8's
 *                   room check keeps newcomers out of its inbox), so not while RADIANCE_PP_BG_ROOM is raised. Why (QUEUE P79b,
 *                   lq297's burst): a BG pass has a fixed part (~68 ms follower / ~95 ms leader, F44), so twice the rows a pass is
 *                   half the round trips a BG lane and -10..-15 % node time a prompt row (A). Rule A as CDP / LBG (one process's
 *                   grid). Any N + 64 with N 1 .. 8, with or without + 16 / + 32.
 *                   + 128 x k, k = 1 .. 16 (tp8 loop P86, LBA: LBG-aware admission of short whole rests): on a decode lane's plan
 *                   (not under its --prefill-interleave hold, decode rows planned, a request waiting) LBG's walk runs over the
 *                   running prompts' continuing chunks BEFORE the admission walk (the same lane_long_bg: a chunk lent or held leaves
 *                   the plan and its rows become room); when the admission walk then stops at a head refused for BUDGET (a free card
 *                   left, not a restore's wait), it goes on over the queue from that head for fresh requests whose uncached rest is
 *                   ONE whole alone piece of <= 256 x k rows (lever DST's whole path: the piece one process plans there, rule A) on
 *                   the budget plus those rows, keeping one free card for a head it leaves waiting; each such rest then goes the M8 /
 *                   RBG / RBH way of any newcomer beside decode rows. Long prompts keep their place behind the head (no new MIXED
 *                   chunk at home). Why (QUEUE P86, lq308-agx l2 leader log read-only): under BI a waiting prompt's head is refused for
 *                   the budget the running prompt's chunk took although LBG then lends or holds that chunk out of the step -- long
 *                   prompts waited 110.8 s mean at the scheduler with 37,675 of their plans 'behind a refused request'. Rule A.
 *                   + 4096 (tp8 loop P107, HXP: a time hold's expiry stands for its plan) on any of them: under LBA, lane_long_bg runs
 *                   twice a plan over a running prompt's chunk (the early walk, then lane_split_own's), and a time hold whose bound ran
 *                   out in the first call (RADIANCE_PP_LONG_BG_HOLD_MS from its first hold: LBG's for a chunk with nothing in flight,
 *                   lever RBH's for a held restore entry, fn4 pp_bg_restore 2) was opened again by the second -- a fresh window every
 *                   plan, so neither hold ended while no BG lane was idle (FINDINGS F91 / PREFILL ANSWER 23:01 25.11.: lq337 rbh's
 *                   request 1195 held 136.6 s against 5,000 ms, 18 expiries re-armed). With + 4096 the expiry stands for the rest
 *                   of the plan it fell in: the chunk runs home in that plan (today's MIXED chunk), as one walk a plan does without
 *                   LBA. Timing only (rule A: a held chunk is the same rows later). The run-end line 'tp8 loop P107' counts the hold
 *                   episodes (first hold to lend / home), the longest, the re-armed and the stood expiries in either form.
 *                   + 8192 (tp8 loop D129, CRL: cone replays lent) on any of them: a lever PSK-CR cone replay's chunk planned beside
 *                   decode rows goes through LBG's walk as a cold chunk does (today every lend path excludes it, so it rides its home
 *                   decode lane's MIXED step: lq337 K 45 steps / 24.5 lane-s, 22.9 s of decode holes inside them, FINDINGS DECODE NOTE
 *                   00:17 26.11.). Its pieces are the cold run's grid chunks (lane_alone_chunk: chunk_end stops them at the replay's end
 *                   cr_end), each flagged a replay chunk (StepEntry::cr_replay: the batch masks its full-group / linear-state slots, the
 *                   PSK plan its cone) while it starts below cr_end, the one snapshot at cr_end (psk_ckpt); the pieces after cr_end are
 *                   the prompt's ordinary ones. Order and placement only (rule A).
 *                   + 16384 (tp8 loop D137, BGN: N caps every BG lend path) on any of them: the value's N is also the number of BG
 *                   lanes lane_split_bg (a newcomer's whole / M8 lend, RBG's restore with it), a lone cold prompt's chunks (fn4
 *                   pp_cold_bg, at most N) and M5b's borrowed half (RADIANCE_PP_LEND_MIXED) may lend to -- the first N in the lanes'
 *                   order; LBG / LBT / LBP's walks already keep to them. The BG lanes from N on then take no work, so a start with
 *                   --pp-lanes 5 + RADIANCE_PP_BG_LANE=3 runs today's two-BG-lane form in process (COORD 03:43 26.11.: the ref arm
 *                   beside lever MLN's m3b in ONE start; 1026 + 16384 = 17410 vs m3b's 1027). Which lane runs a piece only (rule A).
 *                   The run-end line 'lever BGN' counts the lends a BG lane took (set once in the run).
 *                   + 32768 and / or + 65536 (tp8 loop P107b, HRB: held / lent rows back to the step's budget) on a value with LBA
 *                   (+ 128 x k; without it nothing changes): the rows of the chunks LBA's early walk HELD for a BG lane (+ 32768) and
 *                   / or LENT to one (+ 65536) go back to the decode lane's step budget before the admission walk and stop counting
 *                   as the plan's prefill -- option D's over-budget first-prefill rule, NOA's room and the inbox's room_taken see the
 *                   step as it goes out (those rows do not run in it). Today (P86) they still count and only LBA's short whole rests
 *                   may take them, so while a long prompt's pieces are on every BG lane its next chunk is held at every plan (no time
 *                   bound: pieces in flight) and the lane's waiting head is refused 'no budget with nothing admitted' for the whole
 *                   prefill (RESULTS lq345 rbh-fix 26.11.: 471.3 s of W with HXP on). With + 32768 such a head takes its option D
 *                   piece in that plan (the one-process cut at the returned budget), then goes the M8 / RBG / RBH way of any newcomer
 *                   beside decode rows. Admission order only (rule A). The run-end line 'tp8 loop P107b' counts the plans that gave
 *                   rows back, the rows, and the admissions those plans made.
 *                   + 131072 (tp8 loop P107c, HRW; with + 32768 and / or + 65536, else nothing): the running walk stops at the first
 *                   chunk the budget cannot hold, so a running prompt behind a chunk LBA's early walk then holds / lends is not
 *                   planned in that plan; with HRW the running prompts it did not reach take their option D chunk from the rows HRB
 *                   gave back, in running order, before the admission walk (lever NOA's second-pass form: bi_chunk_plan at that
 *                   budget, KV without preemption, the chunk then through lane_split_own's LBG walk as any). Rule A. Counted on
 *                   the 'tp8 loop P107b' line.
 *   pp_cold_bg     scheduler, the two-node LEADER (tp8 loop P58, lever CDP; 118 here, after exl3_x6w): N = 1 .. 8 -- a LONE cold
 *                   prompt (its home lane plans a step of prompt rows only and no other lane runs a sequence of its own) lends its
 *                   chunks to the first N BG lanes too where one has an empty inbox, not only to the decode lanes: up to decode
 *                   lanes + N chunks in flight, so the lane round trip (head, X1, the follower's pass, X2, tail, plan) stops gating
 *                   the next head. Such a step's frame carries flag bit 128 and the follower runs it WHOLE as a decode lane's (no
 *                   RADIANCE_PP_SEG_LAYERS segments). The chunks are the ones the walk lends today (the one-process grid,
 *                   lane_alone_chunk; a KV refusal stops the walk): rule A, the same tokens. The window pool must hold the chunks in
 *                   flight AND one waiting in each other lane's inbox (2 x lanes used - 1 chunks from the keep floor), else a lane
 *                   idles until the home plans again: at the DS geometry (4096-row chunks, RADIANCE_PP_WIN_STEPS=3: 18,112 window
 *                   tokens) N = 1 fits (4 chunks), N = 2 wants WIN_STEPS 5 or more. 0 = today (M8: a cold prompt's chunks keep to the
 *                   decode lanes). Read at every lending walk; the leader's (not a follower switch, not handed over). Unset: the
 *                   start's RADIANCE_PP_COLD_BG (0 .. 8).
 *   pp_tband       engine, the two-node LEADER (tp8 loop D39, the TAIL band; 97 here, after exl3_x3d_pf): 1 -- a BG lane's step of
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
 *                   6 (tp8 loop P170, lever CBD; needs no copy) -- only a LONG COLD prompt's chunks band, on any lane: a prompt-only
 *                   step whose first-chunk entries are prompts of more than one chunk and >= RADIANCE_PP_TBAND_COLD_MIN rows (default
 *                   8192; read at start), and their later chunks while every chunk so far banded (2's rule); a one-chunk newcomer,
 *                   a MIXED / decode step keeps W(h, t)'s. The cold's cone layer t - j then runs on the leader (its fill takes the
 *                   layer's units behind the last head, TFL), the follower's last pass ends at t - j. Rule A as 2.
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
 *                   rule capped by the window (min of the two; 101 = 0.5); 300..399 lever VLV form 2 (DRAFTER
 *                   round 117): a fixed budget of floor(rows x (v - 300) / 10) verified drafts over the cycle's
 *                   drafting rows, given to the (row, position) pairs with the highest cumulative confidence
 *                   P_j = sigmoid(l_0) x .. x sigmoid(l_j) (ties: earlier position, then earlier row; each row's
 *                   share a prefix), in place of the adaptive window's stop (dconf::budget_counts); 2 observe -- the head runs and its
 *                   calibration is counted (/stats draft_conf), nothing is cut. A gate waits for the query
 *                   pass before the step issued ahead is built (the cut is a row count). Lever VLH (DRAFTER round 126):
 *                   1000 x N + V (N 2..64, V 300..399) splits by load -- at a cycle whose step decoded at least N
 *                   sequences the budget V acts (dspark_conf_rows is not consulted), below N the reference rule 1
 *                   under dspark_conf_rows; /stats draft_conf.conf split_cycles / split_hi count the cycles and the
 *                   budget side. Lever VLH2 (DRAFTER round 128): 10^7 x N2 + 10^5 x (V2 - 300) + 1000 x N1 + V1
 *                   (2 <= N1 < N2 <= 64, V1 / V2 300..399) = two tiers -- V2 from N2 decoded sequences, V1 from N1 to
 *                   N2 - 1, the reference rule 1 below N1 (122006330: 2.0 from 12, 3.0 from 6). Exact: it changes how
 *                   many drafts a verify carries, never a proposal or an emitted token. Nonzero is refused
 *                   where no confidence plane is declared. Lever FAC (DRAFTER round 189): any cutting value
 *                   + 1000000000 = that policy reading, under RADIANCE_DRAFT_FORCE_AL (the AgentX measurement form),
 *                   the forced table's confidences in place of the drafter's (dconf::fac_logits: the same on every
 *                   row, so a budget spreads evenly; the gate keeps what the table's conditionals clear); without
 *                   FORCE_AL the base value runs (a warning once).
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
              kPpFolReserve, kPpLeadSeg, kPpSegSet, kExl3X3dPf, kPpTband, kPpMerge, kPpMergeMs, kPpRband, kSchedSrf, kAqlHdp, kDs41Csplit, kSchedLaneRoom, kPpSendAsh, kAqlWaitk, kAqlIka, kDs41Rr1, kDsparkMhr, kDsparkHs, kHostSpin, kPpBgSplit, kAqlCik, kHostSlack, kPpTbandBound, kSampleNarrow, kExl3X6w, kPpColdBg, kSchedPubInc, kPpLongBg, kPpWaitSteal, kPpBgRestore, kPpSnapHead, kPcKeep, kSchedBiSrpt, kTapeCap, kPcUnrest, kPcEntry, kPpDha, kPpKvf, kPpLbp, kStageNoyield, kArenaHold, kPpPrbX, kPpXoSkip, kXpfKlist, kSwitches };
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
 * reads -- deepseek41's compressor tails). 0 = today (the cut). RADIANCE_SCHED_TAIL_INNER=1 at start.
 * tp8 loop P128 (lever CONE1): a value R >= kCone1Min (rows, up to kCone1Max) is lever TI AND lever CONE1 at reach R -- a
 * lone prefill's piece whose next lever-PSK target lies less than R rows past its end runs through the prompt's end when
 * that fits the room (Scheduler::plan_chunk), so the target's cone runs in one pass; R = deepseek41's cone at its first cut
 * layer (kPskBase + 19 x window = 2,592 under PSK-L20 on the 1017). RADIANCE_SCHED_TAIL_INNER=R at start too. The
 * scheduler counts the pieces into GET "cone1" (note_cone1): merged, no_room, target_in_way, cut_back. R + 131072 (kCone1Cut)
 * also cuts a piece back where the join does not fit (tp8 loop P128b). */
int  sched_tail_inner();
static constexpr int kCone1Min = 128, kCone1Max = 65536;
/* tp8 loop P128b: R + kCone1Cut = CONE1 at reach R and, where the rest does not fit the room, the piece cut back to the deepest
 * multiple of kTailMinPiece (128) at or below T1 - R, so the next piece holds the whole cone and fits (Scheduler::plan_chunk). */
static constexpr int kCone1Cut = 131072;
/* tp8 loop P128c: R + kCone1Wide (with or without kCone1Cut) = the join may take the full plan for a lone prompt shorter than the
 * span minimum (8 intervals: 16,384 rows on the MXFP4 pair, whose 16k cell is 15,777) -- its pieces run at the span's shared level
 * (2,112 rows), so without this the join (3,489 rows) never fits there; the joined pass then recalls the arena's loan once. */
static constexpr int kCone1Wide = 262144;
inline int cone1_reach(int v) {
    if (v < kCone1Min || v >= 2 * kCone1Wide) return 0;
    const int r = v % kCone1Cut;
    return r >= kCone1Min && r <= kCone1Max ? r : 0;
}
inline bool cone1_cut(int v) { return cone1_reach(v) > 0 && (v / kCone1Cut) % 2 == 1; }
inline bool cone1_wide(int v) { return cone1_reach(v) > 0 && v >= kCone1Wide; }
inline bool tail_inner_ok(int v) { return v == 0 || v == 1 || cone1_reach(v) > 0; }
void note_cone1(int kind);
/* tp8 loop P44 (sched_srf): the switch once set, else RADIANCE_SCHED_SRF at start (0 = off); read at every step planned. */
int  sched_srf();
/* tp8 loop D56 (sched_lane_room): the switch once set, else RADIANCE_SCHED_LANE_ROOM at start (0 = off); read at every room gate. */
int  sched_lane_room();
/* tp8 loop U1 (aql_hdp): the switch once set, else RADIANCE_AQL_HDP_FLUSH at start (0 = off); read at every doorbell. */
int  aql_hdp();
/* tp8 loop P46 (pp_send_ash): the switch once set, else 1 where RADIANCE_PP_SEND_ASH=N allocated the staging buffers (0 = off); the
 * engine writes it into this node's send rings (RadPpRing::ash_on) whenever a switch changes. */
int  pp_send_ash();
/* tp8 loop W1s (aql_waitk): the switch once set (0 .. 3; 3 = lever ASK, tp8 loop P155), else RADIANCE_AQL_WAITK at start (0 / 1 / 2; unset = 0); read at every event / ride
 * wait the AQL backend enqueues (rad::aql's wait_ahead). */
int  aql_waitk();
/* tp8 loop W3s (aql_ika): the switch once set, else 1 where RADIANCE_AQL_IKA=1 at start (0 = off); read at every played packet
 * (rad::aql's PlayRun::put): 1 = lever IKA's fences, 0 = the packets without the lever; 2 (lever IKB) = 1 + core's copies / fills
 * in their self-acquiring forms (read at their launch: rad::aql::ikb_live_now). */
int  aql_ika();
/* tp8 loop D61 (host_spin): the switch once set, else RADIANCE_HOST_SPIN at start (0 = every wait blocks at once, as before). */
int  host_spin();
/* tp8 loop D91 (lever SAI, host_spin + 4096): the two-node leader issues a whole lane head before it sends that step's frame. */
bool ship_after_issue();
/* tp8 loop D91b (lever SAI's load bound, host_spin + 8192 x L with + 4096): L 1 .. 63, 0 = no bound (SAI at every load). */
int  ship_after_bound();
/* tp8 loop W9 (aql_cik): the switch once set, else 1 where RADIANCE_AQL_CIK=1 / 2 at start (0 = off); read at every live issue and
 * played packet of a chain-capable kernel (rad::aql's dispatch / PlayRun::put, with lever CIK on). Lever CKW (DRAFTER round 108):
 * N >= 2 = CIK for dispatches of at most N work-items only (wider ones issue / play as IKA kernels). */
int  aql_cik();
/* The sites host_spin's M names (bits); kSpinAll = every site. */
static constexpr int kSpinBarrier = 1, kSpinDrafterEnd = 2, kSpinFrame = 4, kSpinNap = 8, kSpinAll = 15;
/* Not a site of its own: the link's receive thread reading the socket (site 4's bound), counted apart ('socket read'). */
static constexpr int kSpinSock = 16 | kSpinFrame;
/* How long a wait at `site` spins before it blocks, ns (0 = it blocks at once: host_spin's N is 0 or M leaves the site out). */
int64_t host_spin_ns(int site);
/* One wait at `site` ended: `caught` when the spin saw the condition (no block), `ns` the time it spun. Counted per site. */
void note_spin(int site, bool caught, uint64_t ns);
/* "host_spin V's waits: rank barrier N caught / M blocked (spun S ms), ..." for the sites with any wait since the last change;
 * empty while nothing spun. */
std::string spin_line();
/* spin_line's counts under host_spin = `label`, then zeroed (apply_pending prints them when host_spin changes). */
std::string spin_take(int label);
/* A pause-loop spin of `us` microseconds where host_spin_ns(kSpinNap) > 0, else std::this_thread::sleep_for(us) as before. */
void nap_us(int us);
/* tp8 loop D63 (host_slack): the switch once set, else RADIANCE_HOST_SLACK at start (0 = each thread keeps its default timer slack). */
int  host_slack();
/* The sleeps host_slack counts, one site each: the lane loops' naps, the link's send proxy, its receive-completion thread (verbs),
 * the ring waits (ring_put / ring_take). */
static constexpr int kSlackNap = 0, kSlackLinkSend = 1, kSlackLinkRecv = 2, kSlackRing = 3, kSlackSites = 4;
/* The calling thread's timer slack follows host_slack(): set (prctl PR_SET_TIMERSLACK, v x 1000 ns; 0 = the thread's default)
 * when the value differs from what this thread applied last; a no-op while the switch was never above 0. */
void slack_apply();
/* slack_apply(), then std::this_thread::sleep_for(us); counted at `site` (asked / slept) once host_slack was ever above 0. */
void slack_sleep_us(int us, int site);
/* "host_slack V's sleeps: lane naps N (asked A us, slept S us mean), link send proxy ..." for the sites with any sleep since
 * the last change; empty while nothing was counted. */
std::string slack_line();
/* slack_line's counts under host_slack = `label`, then zeroed (apply_pending prints them when host_slack changes). */
std::string slack_take(int label);
/* tp8 loop D65 (pp_tband_bound): true with the window (ms) and hysteresis (permille) once a request set them (v = W + 10000 x H);
 * false (both untouched) while unset / -1 / 0 = the start's RADIANCE_PP_TBAND_BOUND_MS / _H. */
bool pp_tband_bound(int* ms, int* h);
/* DRAFTER round 79 (sample_narrow, lever SNW): the switch once set, else RADIANCE_SAMPLE_NARROW at start (1 = the narrow
 * chain declared and issued for all-top-1 steps); sample_narrow_env is the start's env alone (the sampler's declare). */
int  sample_narrow();
int  sample_narrow_env();
/* tp8 loop P58 (pp_cold_bg, lever CDP): the switch once set, else RADIANCE_PP_COLD_BG at start (0 = off, N = BG lanes); read at every lending walk. */
int  pp_cold_bg();
/* tp8 loop P61 (sched_pub_inc, lever PCI): the switch once set, else RADIANCE_SCHED_PUB_INC at start (0 = off); read at every chunk publish. */
int  sched_pub_inc();
/* tp8 loop P59b (pp_long_bg, lever LBG): the switch once set, else RADIANCE_PP_LONG_BG at start (0 = off, N = BG lanes); read at every plan of a decode lane. */
int  pp_long_bg();
/* tp8 loop R79: pp_long_bg's value = N (1 .. 8 BG lanes) + 16 (LBT: through its lane's --prefill-interleave hold) + 32 (LBN: no time
 * hold) + 64 (tp8 loop P79b, LBW: span pieces on idle BG lanes) + 128 x k (tp8 loop P86, LBA: k = 1 .. 16, short whole rests of <= 256 x k
 * rows admitted past a head refused for budget on the rows LBG takes out of the plan) + 4096 (tp8 loop P107, HXP: a time hold's expiry
 * stands for the rest of its plan) + 8192 (tp8 loop D129, CRL: a cone replay's chunks go through LBG's walk too) + 16384 (tp8 loop D137,
 * BGN: N caps every BG lend path, not LBG's walks alone) + 32768 / + 65536 (tp8 loop P107b, HRB: the rows LBA's early walk HELD / LENT
 * out of the plan go back to the step's budget) + 131072 (tp8 loop P107c, HRW: with HRB, the running prompts the running walk did not reach
 * take those rows first), or 0. The lanes, LBT, LBN, LBW, LBA, HXP, CRL, BGN, HRB, HRW of a value. */
constexpr int kLongBgFlagBits = 4096 | 8192 | 16384 | 32768 | 65536 | 131072;   /* HXP / CRL / BGN / HRB / HRW: on any N, outside LBA's 128 x k field */
inline bool pp_long_bg_ok(int v) {
    /* tp8 loop P107: + 4096 (HXP); D129: + 8192 (CRL); D137: + 16384 (BGN); P107b: + 32768 / + 65536 (HRB) -- on any N */
    const int u = v & ~kLongBgFlagBits;
    return v == 0 || ((u & 15) >= 1 && (u & 15) <= 8 && v >= 0 && (u >> 7) <= 16);
}
inline int  long_bg_lanes(int v) { return pp_long_bg_ok(v) ? (v & 15) : 0; }
inline bool long_bg_lbt(int v) { return long_bg_lanes(v) > 0 && (v & 16) != 0; }
inline bool long_bg_lbn(int v) { return long_bg_lanes(v) > 0 && (v & 32) != 0; }
inline bool long_bg_lbw(int v) { return long_bg_lanes(v) > 0 && (v & 64) != 0; }
/* tp8 loop P86 (LBA): the longest whole rest the admission walk takes past a head refused for budget (256 x k rows; 0: off) */
inline int  long_bg_lba_rows(int v) { return long_bg_lanes(v) > 0 ? 256 * ((v & ~kLongBgFlagBits) >> 7) : 0; }
inline int  long_bg_lba_k(int v) { return long_bg_lanes(v) > 0 ? (v & ~kLongBgFlagBits) >> 7 : 0; }
/* tp8 loop P107 (HXP, + 4096): a time hold's expiry (LBG's RADIANCE_PP_LONG_BG_HOLD_MS, RBH's) stands for the rest of its plan */
inline bool long_bg_hxp(int v) { return long_bg_lanes(v) > 0 && (v & 4096) != 0; }
/* tp8 loop D129 (CRL, + 8192): a PSK-CR cone replay's chunk beside decode rows goes through LBG's walk (lane_long_bg) as a cold chunk
 * does -- its pieces the cold run's grid chunks (chunk_end stops them at the replay's end), each flagged a replay chunk while it starts
 * below that end, the one snapshot at the end (psk_ckpt); 0 = today (a replay rides its home's step only) */
inline bool long_bg_crl(int v) { return long_bg_lanes(v) > 0 && (v & 8192) != 0; }
/* tp8 loop D137 (BGN, + 16384): the value's N BG lanes are the only BG lanes that take work on ANY lend path -- lane_split_bg's whole /
 * M8 newcomer lends, a lone cold prompt's chunks (fn4 pp_cold_bg), M5b's borrowed half -- as LBG / LBT / LBP's walks already are; BG
 * lanes from N on stay idle (a start with --pp-lanes 5 + RADIANCE_PP_BG_LANE=3 then runs the two-BG-lane form in process: the A/B arm
 * of lever MLN's third BG lane). Which lane runs a piece only (rule A). 0 = every BG lane (today). */
inline bool long_bg_bgn(int v) { return long_bg_lanes(v) > 0 && (v & 16384) != 0; }
/* tp8 loop P107b (HRB, + 32768 held / + 65536 lent; acts with LBA only: its early walk is where chunks leave a plan before the admission
 * walk): bit 1 = the rows of the chunks LBA's early walk HELD for a BG lane go back to the step's budget and stop counting as the plan's
 * prefill (option D's over-budget rule, NOA's room, room_taken); bit 2 = the same for the rows it LENT to a BG lane. 0 = today (P86: they
 * still count, only LBA's own asks take them). Admission order only (rule A: every piece is the one-process cut, the held chunk is the
 * same rows later). */
inline int  long_bg_hrb(int v) {
    return long_bg_lanes(v) > 0 && long_bg_lba_rows(v) > 0 ? ((v & 32768) ? 1 : 0) | ((v & 65536) ? 2 : 0) : 0;
}
/* tp8 loop P107c (HRW, + 131072, with HRB): once HRB gave rows back to a plan's budget, the running prompts the running walk did not reach
 * (it stops at the first chunk the budget cannot hold) take their option D chunk from that budget BEFORE the admission walk, in running
 * order, as lever NOA's second pass plans one (no preemption) -- so a running prompt behind a held chunk is not starved while a newcomer
 * takes the rows. 0 without HRB's bits. Rule A (the one-process cut). */
inline bool long_bg_hrw(int v) { return long_bg_hrb(v) != 0 && (v & 131072) != 0; }
/* tp8 loop P65 (pp_wait_steal, lever WST): the switch once set, else RADIANCE_PP_WAIT_STEAL at start (0 = off, D = the lanes' live
 * count bound); read at every plan of a decode lane. */
int  pp_wait_steal();
/* tp8 loop P80: pp_wait_steal's values = 0, or D (1 .. 8) + 256 (WSH) and / or + 512 (WSL: the bound shrinks at low load). */
inline bool pp_wait_steal_ok(int v) { return v == 0 || (v > 0 && (v & 255) >= 1 && (v & 255) <= 8 && (v & ~(255 | 256 | 512)) == 0); }
/* tp8 loop P67 (pp_bg_restore, lever RBG): the switch once set, else RADIANCE_PP_BG_RESTORE at start (0 = off); read at every plan of
 * a decode lane. */
int  pp_bg_restore();
/* tp8 loop P70 (pp_snap_head): the switch once set, else RADIANCE_PP_SNAP_HEAD at start (0 = off); read at every plan of a lane. */
int  pp_snap_head();
/* tp8 loop P82 (pc_keep, lever PCK): the switch once set, else RADIANCE_PC_KEEP at start (0 = today); P = v % 4 (retention:
 * 0 the start's, 1 geometric-backoff, 2 tip-only, 3 keep-all), R = v / 4 (the publish trim's free reserve: a quarter, an eighth,
 * a sixteenth, a thirty-second, none). Read at every publish trim and every snapshot reservation. */
int  pc_keep();
/* tp8 loop P87 (sched_bi_srpt, lever SRB on the pair): the switch once set, else RADIANCE_SCHED_BI_SRPT at start (0 = today); 1 the
 * fewest rows left first, N >= 2 + an N-ms age bound. Read at every plan of a scheduler that plans prompts. */
int  sched_bi_srpt();
/* tp8 loop D101 (tape_cap, lever TCAP in process): the switch once set, else 0; 0 = the start's cap (Ctx::tape_base:
 * RADIANCE_TAPE_CAP 8 .. 1024 or kTapes, read when a Ctx is made), N = N recorded passes a lane. Read at every recording. */
int  tape_cap();
/* tp8 loop D103 (pc_unrest, lever UNR3 in process): the switch once set, else RADIANCE_PREFIX_UNREST at start (0 off, 1 F72's
 * rule, 3 UNR3; 2 = 1). The scheduler hands it to the prefix cache at every /reset_prefix_cache (after the drop). */
int  pc_unrest();
/* tp8 loop D116 (pc_entry, lever PCE in process): the switch once set, else RADIANCE_PREFIX_ENTRY_TOKENS at start (0 .. 4096;
 * anything else, or unset, is 0 = the groups' lcm). pc_entry_set(): whether a request set it (the scheduler hands the value to the
 * prefix cache at a /reset_prefix_cache only then: never POSTed = the start's entry, no call). */
int  pc_entry();
bool pc_entry_set();
/* tp8 loop D117 (pp_dha, lever DHA without the LSO ring): the switch once set, else RADIANCE_PP_DHA at start (1 on, else 0). */
int  pp_dha();
/* tp8 build lane (pp_kvf, lever KVF): the switch once set, else RADIANCE_PP_KV_CHECK_THREADS at start (2 .. 64 threads; anything
 * else, or unset, is 0 = today's serial CRC). Each node's own, read at every KV-copy check's CRC (Engine::pp_kv_crc). */
int  pp_kvf();
/* tp8 build lane (pp_lbp, lever LBP): the switch once set, else RADIANCE_PP_LBP at start (1 / 2 on, else 0; 2 = lever LBO's order). The
 * leader's lanes loop, read at every planning round. */
int  pp_lbp();
/* tp8 loop D127 (lever LBL = pp_lbp + 4): the pull's own form (0 / 1 LBP / 2 LBO) and whether LBL is on, from a pp_lbp value */
inline int  lbp_pull_form(int v) { return v > 0 ? (v & 3) : 0; }
inline bool lbp_lbl(int v) { return v > 0 && (v & 4) != 0; }
/* tp8 loop D141 (lever LBK = pp_lbp + 8 x K, K 1..3, DECODE round 117): an idle BG lane pulls only while fewer than K OTHER BG lanes have a
 * step in flight or a piece in their inbox; 0 = no cap (today) */
inline int  lbp_cap(int v) { return v > 0 ? (v >> 3) & 3 : 0; }
/* tp8 loop R107 (stage_noyield, lever SNY): the switch once set, else RADIANCE_STAGE_NOYIELD at start (1 = on; anything else, or
 * unset, is 0 = today). Each node's own, read at every armed prefill-stager pass (Ctx::run_step): 1 = that pass's collectives take no
 * link hold, so the stager's copy lists never pause for them (stage_link_hold, runtime/stager.h). */
int  stage_noyield();
/* PREFILL TEAM 1126 build round 2 (pp_prb_x, levers PWD / PTU): the switch once set, else RADIANCE_PP_PRB_X at start (0 .. 67108863: bits 1 PWD, 2 / 4 PTU, 8 PEL, 16 TFL, 32 FPIE, 64 / 128 / 256 FEL, 512 IFL, 1024 / 2048 FRL, 4096 FLH, 8192 PSS, 16384 PFR, 32768 SSO,
 * 65536 HLE, 131072 RGH, 262144 LIR, 524288 VHI (the follower's PRB entries / top-ups), 1048576 RKL (the follower's full-plan passes' loan), 2097152 RKR (with RKL: such a pass at a RUNGS_HIGH rung), 4194304 FLIR (the follower's idle entry recall), 8388608 RKG (with RKR: growth only without an RKL fallback), 16777216 BVD (the follower's band victims behind a tail band last pass), 33554432 LRL (the leader's leave rolled under the last head); anything else, or unset, is 0 = today); read at every weight wait (bit 1) and at every PRB release (bit 2: the leader's, bit 4: the
 * follower's; bit 32 at the follower's idle ticks, 64 / 128 / 256 / 1024 / 2048 / 4096 at its prompt's last pass, 512 at its idle entry; 32768 at the leader's every lone prefill piece's plan;
 * 65536 at the leader's every head part's issue; 131072 at the leader's every arena tick; 262144 at the leader's PIE idle entry; 1048576 / 2097152 at the follower's every
 * full-plan pass's arena step and every PRB leave; 4194304 at the follower's FPIE idle entry). */
int  pp_prb_x();
/* tp8 loop D148 (lever EKP in process): stage_noyield's value = SNY's bit 0 + 2 x EKP's mode (0 .. 2) */
inline int stage_noyield_sny(int v) { return v > 0 ? v & 1 : 0; }
inline int stage_noyield_ekp(int v) { return v > 0 ? (v >> 1) & 3 : 0; }
/* tp8 loop D154 (lever FSA in process, DECODE round 124): stage_noyield + 8 -- a pipeline FOLLOWER's lone prefill pass run in
 * segments (a BG newcomer's body under RADIANCE_PP_SEG_LAYERS, other lanes' decode passes between its segments) arms the prefill
 * stager at lever SA's place (its level's SA loan, Engine::fol_arena_step, RADIANCE_PP_FOL_ARENA=3) and keeps the layers it staged
 * ahead across the passes between (PrefillStager::set_cont), so their copies cross the link while those passes run. The leader
 * ignores the bit (its newcomer heads arm through stage_short). 0 = today; the SNY / EKP bits keep their meaning beside it. */
inline int stage_noyield_fsa(int v) { return v > 0 ? (v >> 3) & 1 : 0; }
/* + 16 (with FSA's + 8 only: 24 .. 29): the follower's arena loan regrows between newcomers as lever SA's does today (no hold at
 * SA's loan after the last armed segment: each newcomer's first segment then takes the region back, the tick after it lends it
 * again) -- the A / B of FSA's VRAM price (a smaller slab through a stretch of newcomers) against that churn. */
inline bool stage_noyield_fsa_hold(int v) { return stage_noyield_fsa(v) != 0 && (v & 16) == 0; }
/* + 32 (with FSA's + 8: 40 .. 45, 56 .. 61; tp8 loop D160 = lever FS1, DECODE round 128): FSA arms a split pass only when it carries
 * ONE prompt -- a BG pass of 2 or more newcomers runs unarmed, its pooled experts read in place, as today. Why: lever FSA's only
 * engagements on cards (START 65's loadid32 under {9}) were two 2-prompt split passes right before the follower's GPU memory fault,
 * and no host case runs FSA over a multi-prompt pass; the c16 / c32 cells' newcomers arrive one at a time (START 60: 2 of 141 BG
 * steps carried 2), so FS1 keeps FSA's decode case and leaves out the one form no test reached. */
inline bool stage_noyield_fsa_one(int v) { return stage_noyield_fsa(v) != 0 && (v & 32) != 0; }
/* Whether FSA arms a lone prefill pass run in segments that carries `prompts` sequences (the follower's fsa_id rule). */
inline bool stage_noyield_fsa_takes(int v, int prompts) {
    return stage_noyield_fsa(v) != 0 && (!stage_noyield_fsa_one(v) || prompts <= 1);
}
/* + 64 x K (K 1 .. 3, with FSA's + 8: 72 .. 253; tp8 loop D181 = lever FSK, DECODE round 138): an FSA segment copies only the pooled
 * units that one of the last K recorded big steps routed (lever SA's stage_pick rule; the rest are read in place, as without FSA),
 * and the follower records a split BG body's routing for it (the late rows the heat engine never credits). Why (M, mx164-fsa 27.11.):
 * FSA's segments copy EVERY pooled unit of their two layers -- 0.85-0.98 GiB a segment, ~9.3 GiB a newcomer body a rank, 3x the
 * 2.9-3.4 GB a body reads in place (mx153) -- so the copies (126-455 % of a segment's pass, the compute stream waiting 12-22 ms a
 * segment) made c32 -22 % / c16 -11 % with the loan hold or without (N); the leader's heads already copy by stage_pick 1. 0: FSA's
 * every-pooled-unit rule (as it is). */
inline int stage_noyield_fsk(int v) { return v > 0 && stage_noyield_fsa(v) != 0 ? (v >> 6) & 3 : 0; }
/* + 256 (with FSK: 328 .. 509; tp8 loop D186 = lever FSW, DECODE round 139): FSK arms only a body whose X1 has NOT landed when its
 * first segment is issued -- it will wait for that X1 and its gaps carry other lanes' passes -- and a body whose X1 is already in runs
 * unarmed, its pooled units read in place as without FSA. Why (M, mx171-fsk 27.11.): under FSK {104} the X1-waiting bodies (39 % at
 * c32, 6-12 passes and 188-283 ms between their segments) ran -10..-12 % own time, the others (0-2 passes between segments) +1..+7 %
 * with the copies on their critical path. Placement only: arming or not is FSA's choice of where a unit is read from. */
inline bool stage_noyield_fsw(int v) { return stage_noyield_fsk(v) > 0 && (v & 256) != 0; }
/* stage_noyield's values: SNY bit 0 + 2 x EKP mode (0 .. 2) = 0 .. 5, each + 8 for FSA, + 16 more for FSA without its loan hold,
 * + 32 more (with + 8) for FSA on one-prompt split passes only (D160), + 64 x K (with + 8) for FSA's pick (D181), + 256 (with
 * the pick) for the pick on X1-waiting bodies only (D186) */
inline bool stage_noyield_ok(int v) {
    const int f = (v >> 3) & 7, k = (v >> 6) & 3, w = (v >> 8) & 1;   /* tp8 loop D179: + 512 (bit 9) is lever PHS's, on any value */
    return v >= 0 && v < 1024 && (v & 7) <= 5 && (f == 0 || f == 1 || f == 3 || f == 5 || f == 7) && (k == 0 || (f & 1) != 0) &&
           (w == 0 || k != 0);
}
/* tp8 loop D179 (lever PHS, DECODE round 145): stage_noyield + 512 -- a pipeline LEADER pre-stages a BGH-held newcomer's head's first
 * routed layers at lever SA's place while the hold lasts (Engine::phs_step, PrefillStager::prestage_early); a follower ignores it.
 * Placement only (rule A). */
inline bool stage_noyield_phs(int v) { return v > 0 && (v & 512) != 0; }
/* tp8 loop D151 (arena_hold, lever ALH): the switch once set, else RADIANCE_ARENA_ALH_MS at start (H 1 .. 60000; anything else 0) --
 * 0 = today: the start's RADIANCE_ARENA_HOLD_MS, else 2000 ms. */
int  arena_hold();
/* tp8 loop D172 / D173 (levers BRP / BRL, DECODE round 134): arena_hold = H + kArenaHoldBrp x B -- H the ALH hold in ms (0 .. 60000, as
 * before), B bits: 1 = a FOLLOWER's split pass above the span's shared level takes the smallest RADIANCE_PP_ARENA_RUNGS_HIGH rung that
 * holds it (BRP); 2 = a LEADER's lone step of 2+ prompts that continues no prompt (a BG pair's head / tail) does, with the prefill
 * stager's ring right above the rung's buffers (BRL). Each node acts on its own bit only. Pure. */
constexpr int kArenaHoldBrp = 100000;
inline bool arena_hold_ok(int v) { return v >= 0 && v % kArenaHoldBrp <= 60000 && v / kArenaHoldBrp <= 3; }
inline int  arena_hold_ms(int v) { return v > 0 ? v % kArenaHoldBrp : 0; }
inline bool arena_hold_brp(int v) { return arena_hold_ok(v) && ((v / kArenaHoldBrp) & 1) != 0; }
inline bool arena_hold_brl(int v) { return arena_hold_ok(v) && ((v / kArenaHoldBrp) & 2) != 0; }
/* tp8 loop D156 (pp_xo_skip, lever XSK): the switch once set, else RADIANCE_PP_XO_SKIP at start (0 .. 2047; anything else 0) -- bit 1: the
 * in-layer staging (XO) stages nothing; bit 2: the expert prefetch (XP) predicts nothing; bit 4 (tp8 loop D158, DECODE round 127): XO's
 * gate_up copy job ends at the next 64 KiB above the down codes' start (kXoCutAlign), not at it. 0 = today. */
int  pp_xo_skip();
/* dev1129 XPF (xpf_klist, lever XKP): the switch once set, else RADIANCE_XPF_KLIST at start (0 .. 127; anything else 0) -- bits
 * kXpfKlistStage / kXpfKlistSwap / kXpfKlistHeat, + kXpfKlistWgStride x (W - 1). */
int  xpf_klist();
constexpr int kXpfKlistStage = 1, kXpfKlistSwap = 2, kXpfKlistHeat = 4, kXpfKlistWgStride = 8, kXpfKlistWgMax = 16;
inline bool xpf_klist_ok(int v) { return v >= 0 && v <= kXpfKlistWgStride * kXpfKlistWgMax - 1; }
inline int  xpf_klist_paths(int v) { return xpf_klist_ok(v) ? v % kXpfKlistWgStride : 0; }
inline int  xpf_klist_wg(int v) { return xpf_klist_ok(v) ? 1 + v / kXpfKlistWgStride : 1; }
/* tp8 loop D171 (lever FSB, DECODE round 135): pp_xo_skip = bits (1 / 2 / 4, as above) + kXoSkipFsbStride x K, K 0 .. 15 -- a pipeline
 * FOLLOWER copies up to kFsbUnitsPerK x K pooled units a rank of a BG body's next segment into slab slots behind the segment it issued
 * (Engine::fsb_issue). K 0 = today. Pure. */
constexpr int kXoSkipFsbStride = 8, kXoSkipFsbMax = 15, kFsbUnitsPerK = 16, kXoSkipFsbAtPass = 128;
/* + 256 x J (tp8 loop D176, lever FSP, DECODE round 136; J 1 .. 7, beside every value below 256): a pipeline FOLLOWER that takes a BG
 * lane's run frame with prompt rows while idle (no split pass in flight) and whose X1 for that lane has not landed copies, before the
 * pass is issued, up to kFspUnitsPerJ x J pooled units a rank of the body's first kFspLayers layers into the slots of as many coldest
 * residents of its other layers (Engine::fsb_issue), published at the pass's first segment: the copies run while that segment spins on
 * X1. J 0 = today. */
constexpr int kXoSkipFspStride = 256, kXoSkipFspMax = 7, kFspUnitsPerJ = 64, kFspLayers = 8;
inline bool pp_xo_skip_ok(int v) { return v >= 0 && v <= kXoSkipFspStride * (kXoSkipFspMax + 1) - 1; }
inline int  pp_xo_skip_fsp(int v) { return pp_xo_skip_ok(v) ? v / kXoSkipFspStride : 0; }
inline int  pp_xo_skip_fsp_units(int v) { return kFspUnitsPerJ * pp_xo_skip_fsp(v); }
inline int  pp_xo_skip_fsb(int v) { return pp_xo_skip_ok(v) ? (v % kXoSkipFsbAtPass) / kXoSkipFsbStride : 0; }
/* + 128 (tp8 loop D171, DECODE round 135, with K >= 1: 136 .. 255): FSB swaps right before EACH other pass issued between the two
 * segments (up to 16 x K units each, of the next segment's units still pooled) instead of once right behind the segment, and not at all
 * in a gap no pass runs in (the next segment then reads in place as
 * today), so its copies run beside a decode pass and never beside the next segment (mx136-nmx: 26 % of the decode cells' newcomer
 * bodies ran no pass between any two segments; p50 4 passes a body over 10 gaps). */
inline bool pp_xo_skip_fsb_at_pass(int v) { return pp_xo_skip_fsb(v) > 0 && (v & kXoSkipFsbAtPass) != 0; }
inline int  pp_xo_skip_fsb_units(int v) { return kFsbUnitsPerK * pp_xo_skip_fsb(v); }
/* tp8 loop D170 (lever PHG, DECODE round 133): heat_min_gain_x100 = M + kHeatPgStride x P carries the guard's min_gain x 100 (M 0 ..
 * 10000, as before) and the dual heat's prefill gain x 100 (P 1 .. 100; 0 = the start's gain). Pure; fn4 refuses any other value. */
constexpr int kHeatPgStride = 100000, kHeatPgMax = 100;
inline bool heat_min_gain_ok(int v) { return v >= 0 && v % kHeatPgStride <= 10000 && v / kHeatPgStride <= kHeatPgMax; }
inline int  heat_min_gain_part(int v) { return v < 0 ? 0 : v % kHeatPgStride; }
inline int  heat_prefill_gain_part(int v) { return v < 0 ? 0 : v / kHeatPgStride; }
/* Lever ALH's floor rule (Engine::arena_tick), pure: the hold in ns a floor set at a step whose prompt continues (`more`) or
 * not keeps -- the switch's H ms for a step whose prompt does not continue, else `today_ns` (the start's hold). */
inline uint64_t alh_hold_ns(int sw, bool more, uint64_t today_ns) {
    return sw > 0 && sw <= 60000 && !more ? (uint64_t)sw * 1000000ull : today_ns;
}
/* Lever TI: the plugin's source of a CONV group's window at a row inside a step (rad_ckpt_conv_src): for rank `rank`, the
 * device address of the step's mapped token ids (one i32 a row, in the batch's row order) and the window's ids `ctx`
 * (conv_width - 1). 1 when a plugin serves it, else 0. */
int  ckpt_conv_src(int rank, const void** ids, int* ctx);
/* tp8 loop H1: the serving architecture plugin's rad_ckpt_conv_src (null: it exports none), set at declare; once set,
 * ckpt_conv_src asks it alone (the hook scan's first exporter could be another loaded architecture). */
void set_ckpt_conv_arch(int (*fn)(int, const void**, int*));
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
/* DRAFTER track round 129, probe FRSP (scheduler.h frsp_rank_; start env RADIANCE_DRAFT_FRS_PROBE): the thresholds once
 * (GET "frs_probe" only once registered), then each lane's additions a committed row: [rows, drafted, accepted, tokens,
 * then per threshold k: lost, out, alt at 4 + 3 k]. Log only. */
constexpr int kFrspN = 16;
void frsp_register(const int32_t* m, int n);
void note_frsp_add(const int64_t v[kFrspN]);
/* The thresholds and the sums so far; returns their count (-1: not registered). */
int  frsp_read(int32_t m[4], int64_t v[kFrspN]);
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
