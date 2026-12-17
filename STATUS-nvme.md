# NVMe KV tier — status (updated 17.12.; rewrite at EVERY stop)

## 17.12. — the exactness round: S3/NOMIRROR closed at host-and-counter level, the fill hold becomes an exclusion set, and the release's LRU insert is one ordered merge
- The 16.-17.12. audit (7 groups) landed in the shared dev tree: fill lowering under built descriptors, the
  defer gate in the pooled fetch/hot step, the rowless deferred free, the ctl read before its ordering event,
  the refused read's incarnation, the already-rowed arm's pin, hot_step's same-commit frees, the ctl[3]
  overflow latch, the doorbell timeout / non-final counting, the read/write failure classes, the report's
  rank identity, the riding fill's share. Host suite green: 145 tests, 140 passed / 0 failed / 5 justified
  skips; kvnvmes3 56 cases / 2,258 checks.
- THE BUILD HOLD BECAME AN EXCLUSION SET: a per-row refcount (`prot`) reuses the pinned-row unlink, so a named
  row is never a victim and `victim_row()` stays O(1); the piece row cap (`plane_rows - room`), the
  block-verified registration, the 60-s build wait removed (only-named-rows -> RAD_E_NOMEM by name), and
  build/piece overlap as a defined state with a counter.
- THE LRU RELEASE FIX (17.12.): `clear_protected_locked()` re-inserted every named row with its ORIGINAL stamp,
  so `lru_insert` walked the equal-stamp block, O(N^2/4): the 565,248-row cell reported 274,392,474,350 walk
  steps over 959 releases (36,670 named rows, ~10 s a release) and prefill p50 1,284.8 ms vs 417.6 ms on the
  16.12 core. Now one ordered batch merge (sort + a monotone splice; stamps untouched, recency unchanged):
  4,096 named rows release = 2,227,728 -> 66 walk steps (test bound 65,601); a 20,000-trial offline
  simulation matched the reference list exactly.
- CARD (gpu01 TP4, NOMIRROR, the accepted form, tier on): cells 1-4 green — identity 6/6 SAME; rule B 0
  differing bytes; corruption at 565,248 rows = named stop rank 3 block 78,765 step 1,198; corruption at
  196,640 rows KVRESERVE=1 = named stop rank 3 block 8,415 step 791; cell 5 (forced pressure) accepted from
  counters: piece rows lowered 0, stale registrations 0, floor calls denied 0, 59,335 named rows, hold
  1,175/1,174, overlap 1,186,296 (defined), 0 OOM, 0 RankBarrier, engine exit 0.
- PREFILL GATE on the fixed core (`radiance-lrufix1217-429817db`; accepted form 565,248 rows, tier on, 41
  min, rc 0): prefill p50 434.7 ms (16.12. 417.6; regressed 1,284.8), ranks wait 157.3 ms (150.3), decode
  17.9 ms (18.9), `lru insert walk` 37.0e6, 0 named stops, 0 OOM/RankBarrier; tier 4,202,043 writes /
  1,830,107 store reads (41.2 GB), 0 errors, 0 CRC, 0 evictions. The cell's AgentX c32 (15.2 min): 229
  requests, 137.7 out tok/s, ITL p50 26.7 ms, TTFT p50 1,165 ms, cache 78.3 %.
- CAPACITY FACT: at 5,592,404 tokens the tier is a precondition, not a cost — with the tier off the same plan
  needs ~250 GiB of host rows on a 184-GiB machine (refused before start). The tier on/off A/B therefore runs
  at 9x1M (KVS_CTX 9,437,184, KVNVME_GIB 60, rows 565,248 vs KVNVME_OFF=1, RAWMIN_OVR=150, HFLOOR_OVR=16).
- OPEN: the 9x1M A/B pair; five card-only claims (fill-exit hold, skipped-take latch, riding make-room, bell
  age from 0, engine verdict texts); the host-side read-pool merge for adjacent blocks (host-verified: 32
  consecutive jobs 32 -> 2 transfers; off by default).

## 14.12. — the hot policy's LRU victim is an index (commit on d93b90b6; core md5 44c29fbb)
- `victim_row()` was a sweep of the whole plane (282,624 rows, 9.04 MB) per successful victim even
  after d93b90b6's once-a-call latch: **477,751 sweeps** in the fixed s3wo2fx cell (rank 0's
  `lru evictions 477751`). It is now the front of a positional min-heap of the CANDIDATES (block >= 0,
  unpinned), keyed (lru, row) — the scan's own key and tie-break (its strict `<` keeps the lowest row
  index), so the victim is the SAME ROW. `victim_row_scan()` keeps the old walk as the tests' oracle;
  nothing in the tier calls it. O(1) victim, O(log n) update, rows x 8 B. Every write of block /
  pinned / lru ends in `lru_refresh(row)`; a missed free/pin is erased at the victim (never served).
- tests: `kvnvmehot_test` case `states_and_the_index_agree` — 4,000 randomized states through the
  public API (ensure / evict / pin / unpin / forget + complete / hot_step with random lists),
  `victim_row() == victim_row_scan()` after EVERY operation (4,199 checks). A mutation (candidates cut
  at `block > 0`) fails the case by name.
- suites: 11/11 rc 0 (kvnvme, kvnvmetier, kvnvmes3, kvnvmes4, kvnvmes5, kvnvmehot, kvnvmpool,
  kvnvmegroup, kvnvmegroupm, kvcst, kvx_pieces) on the new build. Core files
  `radiance-s3rows4` (stripped, **44c29fbb**) in bld-s3rows; the d93b90b6 core (9d89bc52) untouched.

## State
- Branch `build1206nvme/s5` @ **caf13d18** (+ 56ee6742 the not-final resolve fix, caf13d18 its
  row-order correction, the STATUS commits), tree clean. Host: nine suites green (six tier + kvcst +
  kvx_pieces + kvnvmegroup); ref_test's kv_resolve_rows cases green (incl. the new not-final case);
  ref_test's op_vocabulary 274 vs 282 / sweep-geometry / rope_rows drift unchanged, untouched.
- **The mirror-control regression is the CORE, pinned by the bracket** (all with libr4d ca5dae5a,
  mirror, KVS_CTX 5,592,404): core **b41c5a13 = SMOKE rc 0, 7 phases**; core 78d00e08 = wedge;
  core 84b2ff3c = wedge. The lib is exonerated (d1ba30e1 is not reproducible from a commit — its
  13:09 build was ef6c5c84 + uncommitted hunks; a rebuild of 043c5fde gives 2f77627d).
- Fixes in: B1 (the non-final skip advanced — the infinite spin), B2 (kv_store_streamed_rows reads
  plane 5 / host_row 6 in libr4d AND libref; new test in ref_test), M2 (the stage fill's DMA batches
  sized in DWORDS; a timed-out batch keeps its event), M1 (the per-segment >= 1 MiB refusal dropped),
  B3 (Cfg::mirror_placeholder: the NOMIRROR carve-skip placeholder is no payload source), the LOUD
  failure path (Ctx::step_fail/abort_step* abort the RankBarrier; Engine::rank_fault names the fault;
  fail_loop exits via rad::fatal; 600-s barrier timeout), the follower's pre-release group fetch, and
  the rank-view/n_kv_groups/run-choice assertions in Engine::kvstream_stage_fetch + prepare_release's
  hard failures.
- Fixed core built: **053f5948** (radiance.stripped), libref **3de0540b**, libavx babee687. Kit
  `qwen-base-q4g1kvc3` carries core+libref+libavx in lib/ and the scripts mount them
  (`run-base-q4g1kvc3mirY.sh`, `-3aY.sh`; `gatec-fixed.sh` runs the two fast cells).
- BRACKET TABLE (one lib ca5dae5a, one kit, mirror fast cell, KVS_CTX 5,592,404):
  b41c5a13 PASS | 430806f3 PASS | **7a6afd4f (9dc37dce) PASS** | **4f097f07 (6af9bfd8) WEDGE** |
  78d00e08 WEDGE | 84b2ff3c WEDGE | 053f5948 (all fixes) WEDGE.
  **THE WEDGE COMMIT IS e3601863** ("bound the stage fill's DMA lists by the ring's depth, with a wait
  between batches"): the only commit between the passing 7a6afd4f and the wedging 4f097f07.
  The AR wedge is `r4dchain_ar_hc_write_wide` (053f5948, 29-set arm) and
  `r4d_ar_twoshot_hcw2_kernel` (84b2ff3c), devices 1-3, `device: nothing has advanced in the 5 s`.
- CORRECTION (07.12. 17:4x): the fn4-lead was a misattribution -- the PASSING arm c-b41c5a13's own
  start-full carries the SAME 1-set as the wedging arms (sched_bi_chunk=6, ar_laneblocks=12,
  arw_rows=30, hc_sp=2, ar_xpush=1, ar_fence=1, sp_route=44544); the 29-set lines I compared came
  from the gatec-hist* runs' files. Switch delivery is IDENTICAL across the bracket -> the wedge is
  CODE, in the window 430806f3 (PASS) .. 78d00e08 (WEDGE).
- NEXT: bisect that window by commit at the mirror fast cell (~4 min an arm, one variable):
  1de8a2af, 70c392ad, 7a6afd4f, e3601863, 4f097f07, 798f90de, 42330eb1 (build a core each in the
  bld-core-qnvme tree, strip -> kit lib/, run `gatec-core2.sh`-style arm with COREF_OVR/COREMD5_OVR).
  Mirror-mode suspects in that window: e3601863's DMA split still (the M2 fix did not cure it, but
  its pipe handover/timed path could still wedge), 7a6afd4f's row merge (rows mode), 1de8a2af's
  deferred frees (NOMIRROR-gated), 42330eb1's is_final hook (rows mode), 70c392ad/4f097f07 (BLKDBG).

## THE FIX (07.12. 18:10, commit ae119708)
e3601863's host spin on w2 is replaced by `rad_event_wait(c->stream(), ev)` after each split batch:
the arm patch and the list stay stream-ordered, the wait is a barrier packet after the list, so the
next batch's arm can only run after the ring drained; the step thread blocks on nothing. The event
is kept for the process (the stream still names its word). M2 dword sizing and the named failures
unchanged; a single-list stage keeps today's pipe protocol byte for byte.
**SHAPE-2 RESULT (07.12. 18:59, core 1c028a29 = clean tree + b4b5e09d): the mirror fast cell fx5-mir
WEDGES again (SMOKE rc 124) and the engine log shows NO split at all (`split into bounded`: 0
occurrences) -- so the split is EXONERATED, the wedge persists in the single-list path. Full queue
dump: device 0/1/3 `~25k written, ~24.7k read -> kernel r4d_ar_twoshot_hcw2_kernel`, device 2
`barrier-and dep[0]=1`, all other queues idle; step thread in futex at the join, ranks 9/10 in
`kfd_wait_on_events`. The e3601863 stage.cpp delta is ONLY the split block (the tail call is the same), so with 0 splits
the mirror path is code-equivalent -- which means the BISECT ARMS THEMSELVES are now suspect: 6af9bfd8
(4f097f07) and 9dc37dce (7a6afd4f) were INCREMENTAL builds over different /src trees in the same
bld-core-qnvme (the same mixed-object class that made 6247cc44 stall at start). NEXT: rebuild
**7a6afd4f** and **4f097f07** with a CLEAN tree each (touch all sources, as your e4a1af26 rebuild
did) and rerun those two mirror cells; only a clean 7a6afd4f PASS + clean 4f097f07 WEDGE re-establishes
the e3601863 boundary.

Fixed core **6247cc44** -- BUT IT IS A SUSPECT BUILD: the bisect worktrees (/tmp/s5-4f09 at 4f097f07
then 7a6afd4f) built into the same bld-core-qnvme tree, and after switching back only the two
files that failed to link (nvmetier.cpp, dispatch.cpp) were rebuilt; the rest are objects from those
older trees (the link errors proved the staleness). Two mirror cells on it (fx2-mir 18:10, fx3-mir
18:26) never became HEALTHY: rc 9 after 904 s, and the engine log shows the server listening and
1.6 s later `the device has advanced nothing for 4294967 s` -- that number is the UINT32_MAX
sentinel (no stamp ever seen), i.e. a start-gate artifact/no-advance, NOT a 15-minute wedge; no
kernel is named anywhere. So this arm says nothing about the stream-wait fix.
NEXT (first): CLEAN rebuild of the tip -- touch every source in the build (~15 min: `find core abi
arch lib* vendor -name '*.cpp' -o -name '*.h' | xargs touch`, or a fresh build dir), re-strip, then
re-run the mirror fast cell (`gatec-bisect.sh <core> <md5> fx4-mir`). Then NOMIRROR d1 fast cell
(`run-base-q4g1kvc3aY.sh` with COREF_OVR/COREMD5_OVR=6247cc44, SMOKEONLY=1 SMOKETO=240); then the
gate C chain (gatec-chain4.sh with COREMD5_OVR=6247cc44).

## THE NAMED COMMIT AND THE MECHANISM (07.12. 17:5x)
e3601863, core/kvstream/stage.cpp `arm_and_submit`'s bounded-batch loop: for each batch it patches an
arm word on the COMPUTE stream (`WtabPatch a2` -> w2), takes a ride, launches the DMA list with
`rad_xp_list`, then the RANK THREAD SPINS ON THE HOST on w2 (1, then 0, 20-s bound) before the next
batch, and destroys the event. Mechanism in one sentence: the host spin orders this rank's NEXT batch
(and next issue) after a DMA list whose arm it just placed on the compute stream, but the compute
stream can be behind an AR kernel that is itself waiting on the peers' host-issued packets -- so the
rank that must issue them spins in w2 and the peers spin in kfd: the AR kernel wedge (the mirror
stage runs are multi-MiB, so they split into batches; the small NOMIRROR/d1 fills rarely do). The M2
dword sizing fixes only the batch COUNT; the wait protocol is the defect. Fix direction: do not spin
on the arm/list from the step thread -- keep the arm and the wait on the compute stream (an event
wait, like the single-list pipe protocol), or move the split to the DMA queue's own completion word
without a host spin.

## MOUNTS AND THE ENVIRONMENT DELTA (07.12. 19:0x)
Kit qwen-base-q4g1kvc3 mounts, per arm: core (lib/radiance-kvnvme-s5 or COREF_OVR), plugins
qwen4exp_fp8-qnvme.so **df2e563a** and qwen4exp_x3-qnvme.so **f29297f5** (both unchanged since 12:43),
libr4d-qnvme.so **ca5dae5a** (14:21), and -- since the Y scripts (16:57) -- libref.so **3de0540b**
and libavx.so **babee687**. EVERY passing bracket arm (c-b41c5a13 16:48, c-430806f3, c-7a6afd4f)
ran the OLD X scripts WITHOUT the libref/libavx mounts; every wedging arm after 16:57 ran with them.
That is the one environment delta between the passing and wedging runs; the plugins themselves did
not change today.
ENVIRONMENT CONTROL DONE: core b41c5a13 on TODAY's kit (Y script, both mounts) PASSES -- SMOKE rc 0,
7 phases, 0 wedges (env-b41, 19:03). The environment/mounts are CLEAN; the regression is the core.
NEXT: the clean pair -- rebuild 7a6afd4f and 4f097f07 each in its OWN FRESH build directory
(cmake configure + ninja there, never the shared bld-core-qnvme; touch-all not needed in a fresh
dir), strip, mirror fast cell each. Clean 7a6afd4f PASS + clean 4f097f07 WEDGE re-establishes the
e3601863 boundary; anything else -> the axis is build provenance, not the commit, and the next
step is a clean build of the tip vs b41c5a13 with a diff of the object set.

## CELL E'S NAMED ERROR AND THE WAC FIX (07.12. 19:2x, commit on top of the chain report)
Cell E (`a block could not be served ... absent 1`, `completed 0, partials 4`, WAC on): complete_blocks
marked a block FINAL and the write half gathers the extent from the block's ROW, but nothing pinned
those rows between mark and gather -> a reuse/eviction left a FINAL block with neither row nor
extent. Fix: the write half pins the commit's rowed blocks until the writes land (scope guard
restores on every return) and a completed block with no row under NOMIRROR fails BY NAME. Nine host
suites green; core **b513f532**.
RESULT: the NOMIRROR d1 fast cell on b513f532 **PASSES** -- SMOKE rc 0, 7 phases, 0 refusals, 0
wedges (nm-fix, 21:15). NEXT: cells A/C/D on this core (1M 5x1M with the batch counters; 64 GiB
10x1M; AgentX c32 x2), the mirror fast cell (must stay 7/7), the pool cell, then the full chain
report (plan, cold time/tok/s, req + out tok/s, absent 0 / stale 0 / bad 0 / VERIFY / identity).

## CHAIN 5 IN FLIGHT (07.12. 21:29, core b513f532)
`gatec-chain5.sh` (kit qwen-base-q4g1kvc3) runs, without stopping on failure:
g5-mir (mirror fast cell, KVS_CTX 5,592,404, must be 7/7 and the pass trace must say 1 list)
-> g5-nm32 (NOMIRROR 5x1M, identity + 1M cold, KVNVME_STAGE_TRACE=1, SKIPAX)
-> g5-nm64ax (64 GiB 10x1M + AgentX c32) -> g5-nm32ax (32 GiB + AgentX c32)
-> g5-pool8 (32 GiB + READ_POOL=8, SKIPAX). Per-cell out: runs/<name>.out; the chain log
logs/gatec-chain5.log ends each cell with `<name> rc N: ...`. Report fields: plan (x1M), cold
time/tok/s, req + out tok/s (AX cells), absent 0 / stale 0 / bad 0 / VERIFY / identity (rule A + B).

## CHAIN 5 PARTIAL RESULTS (07.12. 21:3x-22:0x, core b513f532)
| cell | result |
|---|---|
| g5-mir (mirror fast) | SMOKE rc 0, 7 phases (then rc 6 at a later gate) |
| g5-nm32 (NOMIRROR 5x1M) | 1M cold **WEDGES**: stall at ~19:33Z, and the LOUD path names it after 600 s: `RankBarrier: generation 44807 did not complete for 600 s (2 of 5 arrived): a rank stopped mid-pass` -> `step 3994 failed: called in the wrong phase`. Two ranks in kfd waits: the device-class wedge again, now named instead of silent. The d1 part of the same stack passes (nm-fix). |
| g5-nm64ax | same COLDGATE failure (`q4comb1m.py ... rc 5`) |
| g5-nm32ax / g5-pool8 | running when this was written |
The 1M cold's queue dump is in runs/g5-nm32/CB/engine.log.gz around 19:33Z; the wedge is at step
3994 of the cold with 2 ranks in kfd -- the same AR/device class as the mirror bracket, at scale.

## THIRD SHAPE (07.12. 22:0x, core 14ed1964) -- per-batch word written by the DMA list itself
The 1M cold's dump named the k_sdma_waitq jam again (written 507355 / read 504771), so issuing all
batches back-to-back still overruns the ring at 1M. The split now gives each batch its OWN word:
rad_xp_list's done/done_val contract writes 0 to a pinned uncached word at the list's end, and the
host waits (bounded, 20 s, named failure) on that word -- no arm patch on the compute stream, no
event_dma, so only DMA progress can satisfy the wait. A single-list fill (dword test) is untouched
and keeps the pipe protocol byte for byte; the tail batch keeps the pipe's arm/event protocol; no
lock is held during the wait. Built core **14ed1964**.
CHAIN 6 IN FLIGHT (22:02): g6-mir (mirror fast, KVS_CTX 5,592,404, must be 7/7 and the trace must
say 1 list) -> g6-nm32 (NOMIRROR 5x1M identity + 1M cold with KVNVME_STAGE_TRACE=1). Out:
runs/g6-mir.out, runs/g6-nm32.out; chain log logs/gatec-chain6.log.

## CHAIN 6 RESULT AND THE RIDE FIX (07.12. 22:07, core 11d3c003, commit db642a18)
g6-mir: **SMOKE 7/7, rc 0** (mirror control green on the third-shape core). g6-nm32: the 1M cell
failed in 3.5 min with the NAMED line `a bounded DMA batch of the stage fill did not complete within
20 s (the DMA queue's own word)` -> the loud path exited. Root cause: the batch's list still took a
RIDE as its mark, and a ride is released by the compute stream -- the stream that can be parked
behind the AR kernel. Fix: a split batch now passes rad_xp_list a NULL mark (starts at once; the
ring's room check, DMA progress, is the backpressure; one batch outstanding thanks to the per-batch
word). The tail keeps the pipe's ride/arm/event protocol; unsplit fills byte for byte.
CHAIN 7 IN FLIGHT (22:08): g7-mir (must stay 7/7) -> g7-nm32 (NOMIRROR 5x1M identity + 1M cold,
stage trace). Out: runs/g7-mir.out, runs/g7-nm32.out; log logs/gatec-chain7.log.

## CHAIN 7: THE 1M COLD RUNS (07.12. 22:28, core 11d3c003)
g7-mir: SMOKE 7/7 rc 0. g7-nm32: THE 1M COLD COMPLETED (no wedge): `COLDGATE ttft 640.471 s /
COLDSERVED ttft 241.114 s (decode 159.78 / 131.06 tok/s)`, gate text served True (first differing
char -1), c1 served True (ttft 3.865 s, cached 1,038,336), QNP-shard audit 4 ranks 17,713 launches
0 rows differ, ENGAGE U green. The ride was the last circularity: split batches now start with no
mark and complete on their own DMA word. Remaining: the cell's c4 phase and then the chain's D
(64 GiB + AgentX c32), C (32 GiB + AgentX c32), E (pool) on core 11d3c003, for the full table.

## NIGHT CHAIN 8: THREE ITEMS (07.12./08.12.)
(3) POOL ARM -- FIXED (commit 234e880e, core c3b09e80): ensure_ids_pooled failed a NON-final id under
NOMIRROR while ensure() answers it as a cache event; it now takes the same ActSkip, counters in the
publish pass (pool fixture on == off green). Pool d1 cell e-fix running now.
(2) AGENTX c32 32 GiB: `the strict resolve refused block 15276 with no row` at step 14684. NEXT: read
block 15276's BLKDBG history in runs/c8-nm32ax/CB/engine.log.gz (reserve/fill/forget/evict actors);
the class is a FINAL block whose row was taken before the resolve -- check the completion's pin vs
the deferred free vs the resolve's pre-check, in that order.
(1) ROWS SIZING (recommendation from the code): the per-step WRITE set is bounded small -- the
builder's chunk is max-num-batched-tokens/block_size + n_seq tails (~2080 blocks at 8192 tokens), so
per-step headroom is not the issue. What fills the plane is the ACCUMULATED live set: a block keeps
its row from its build until forget (sequence end / prefix retire), so a 1M session holds ~262k rows;
10 sessions = ~2.6M blocks ~ 56 GiB across 4 ranks. Non-owner ranks cannot refetch under NOMIRROR,
so their plane must hold the whole live set. Recommend: price RADIANCE_KV_NVME_ROWS per admitted
session in the kit's hostfit (rows = sessions x ctx_blocks + ring slack, and subtract rows x pitch
from the host term), cap admission at rows/(ctx blocks a session), OR -- the structural fix -- the
S3 row policy (evictable selected rows + fetch on miss). 540k rows is only ~2 sessions' worth; it
cannot carry a 10x1M AgentX plan without the policy.

## c9-dbg IN FLIGHT (coordinator-run) AND THE RESOLVE-FIX DECISION TREE (08.12.)
- POOL ARM CONFIRMED: e-fix rc 0 (the pooled non-final skip, 234e880e/c3b09e80).
- ROWS SIZING: recorded -- the plane must hold the live set; the capacity claim moves to fetch-on-miss
  (S3 evictable selected rows + the M2 latch). Do not re-run the 64 GiB cell as a fit fix.
- c9-dbg (core c3b09e80, NOMIRROR 32 GiB + AgentX c32, RADIANCE_KV_NVME_BLKDBG=1) is RUNNING (02:48:
  smoke + identity + mb + cold 16k green -- loadid32 IDENTICAL 20/20, cold 16k 16,313 tok/s; the
  AgentX cell is last); do NOT start another card cell on gpu01 until it ends. It either passes (the refusal is load-timing-
  dependent; its history-less counter lines locate the window) or fails at a block whose BLKDBG
  history is captured in runs/c9-dbg/CB/engine.log.gz.
- RESOLVE FIX (item 2), keyed on that history's last actor before the resolve found row_map[b] = -1:
  * a `forget(...)`/defer(apply) after the block's last use -> the deferred free's window is too
    short for the pipelined resolve; lengthen it to "the next step's resolve has passed" (a step
    epoch the free waits on), or have the resolve's selection re-reserve;
  * an `evict`/lower (policy) with HOT off -> the policy should not be running; check the hot_on
    arming in that cell;
  * no transition (never rowed since its last reserve) -> the completion's pin missed it: the
    reservation epoch must join the pin rule (the draft-rollback rule, 05d242ce).
  The WAC named alarm did NOT fire in c8, so the extent exists; the fix is row lifetime, not the
  write. Implement only after the history names the actor.

## c9-dbg's HISTORY AND THE RESOLVE FIX (08.12. 02:5x)
`HISTORY block 14269: row -1 kind -1 pinned -1 final 0 bad 0 ext -1 evs 16167445341` with no events:
the strict resolve named a NON-FINAL block -- one the step never wrote/reserved. Its bytes belong to
the ring/mask, so the kernel's "any -1 row is fatal" latch is wrong for it; `ensure()` already
treats it as a cache event.
SHAPES: (a) host pre-check masks non-final ids out of the strict set -- NOT implementable host-side
with the current ABI: the strict flag is a single per-launch `rows < 0` signal, the kernel sees no
finality, and the only host-visible per-block word (host_row) is the TIER'S OWN row map, which must
not be repurposed (-2 corruption class). (b) a per-block finality word passed to kv_resolve_rows
(the tier's final_ array as an operand, `final[b] == 0` -> skip the copy, `final[b] == 1 && row < 0`
-> latch) -- the correct shape; it touches core/arch/common/rad_arch.h, libr4d and libref/ref_attn
(+ their test), a cross-layer change that could not be implemented and verified within this
session's remaining budget. CHOSEN: (b); NOT landed here -- the next session implements it with the
c9-dbg cell as the gate (must pass, or fail naming a FINAL block only).

## THE NOT-FINAL RESOLVE FIX LANDED (08.12., commit 56ee6742)
Shape (b), exactly as specified: `kv_resolve_rows` takes the tier's per-block finality map as an
OPTIONAL trailing operand (`final`, u8 [blocks], 1 = final; 11 operands, the 11th optional in libr4d
AND libref -- the loader refuses a disagreement). Kernel (r4d_kv_resolve.hip): `final[b] == 0` ->
the copy is skipped and nothing latches (the block is not final: its bytes belong to the ring and
the pass's mask, the event the tier's ensure() counts as `not_final`); `final[b] == 1 && row < 0` ->
the strict latch (ctl[13]) exactly as today. No operand -- an older host, or the mirror, whose issue
never passes it -- is today's launch, byte for byte.
Host: `KVNvmeTier::final_` is now PINNED host memory (the kernel reads it on the card; the row_map_
rule, a pageable buffer faults the first launch), `final_map()` the accessor; the weak hook
`rad_kv_nvme_final_map` (arch/common/rad_arch.h) feeds kv_resolve_issue under STRICT only. The only
new cost is one extra view lookup per resolve issue (the row-map view's own lookup today).
HOST SUITES ALL GREEN (bld-s5fix, 08.12. 03:5x): six tier (kvnvme, kvnvmetier, kvnvmes4, kvnvmes5,
kvnvmehot, kvnvmpool) + kvcst + kvx_pieces + kvnvmegroup, 0 failures. ref_test: both kv_resolve_rows
cases green (the new `kv_resolve_rows_skips_a_non_final_block_and_refuses_a_final_one`: final 0 +
row -1 -> no latch, no copy; final 1 + row -1 -> the latch; no final -> today's latch; final 1 + a row
-> the ROW's bytes), and the tree's known drift is unchanged (8 failures: op_vocabulary 274 vs 282,
rope_rows, 6 sweep-geometry).
BUILD (radiance-ds41-build:main-e736c019, full config): core **radiance-s5fin c0c4a991** (bld-s5fix,
stripped), libref **23a398a8** (same build). The kit's plugins and libr4d are the qwen line's, so the
same hunks were ported uncommitted to /home/mikoskinen/gpu/qwen-port/qwen4/src-l-qnvme
(rad_arch.h + r4d_kv_resolve.hip + r4d_rows.cpp) and built there (bld-s5qfix): libr4d **25c25dd6**,
qwen4exp_fp8 **d445052f**, qwen4exp_x3 **4a7fdd09**. Kit qwen-base-q4g1kvc3 got NEW file names
(lib/*-s5fin*, never over its pins; MD5SUMS untouched), `run-base-q4g1kvc3aZ.sh` /
`run-base-q4g1kvc3mirZ.sh` (the Y scripts + SOF/X3F/LIBREF override hooks, s5fin as the default) and
`gatec-s5fin.sh` (the three cells; both Z scripts dry-run clean).
GATE (gpu01, attempt 2, 04:00-05:11; the binaries above):
| cell | result |
|---|---|
| 1 g9-nm32ax -- NOMIRROR 32 GiB + AgentX c32, BLKDBG | **THE RESOLVE REFUSAL IS GONE: 0 `strict resolve refused` / 0 `HISTORY block` lines in the whole log.** Smoke 7/7 rc 0; identity id-a1 20/20, id-c8 20/20, long-a1 10/10, long-c8 10/10, rule B identical; loadid32 20/20 identical; 1M cell COLDGATE 644.744 s / COLDSERVED 246.653 s (decode 158.95 / 117.78 tok/s), gate text served True, c1 True (3.93 s, cached 1,038,336), c4 True, QNP-shard audit 17,713 launches 9,069,056 rows 0 differ; mb (agg dec tok/s) c1 53.1 / c8 324.9 / c16 493.8 / c32 758.1; cold 16k 0.962 s 16,512.9 tok/s, 64k 4.163 s 15,199.3, 1M 400.472 s 2,523. **AgentX c32 did NOT pass: after 19 min it stopped on the ROW-PLANE capacity wall** -- `E kv group 1: rank 0: 1024 block(s) this step writes have no row in the NVMe tier's plane (out of memory)` (and `build_groups -> out of memory`), then a step-failure loop (0 requests completing). The plane is 270336 rows x 4 tokens a block = 1.08M tokens: about ONE 1M session, while the AX full dataset runs 13+ long sessions at once -- exactly the ROWS SIZING item recorded on 07.12. (S3 evictable rows + fetch-on-miss). NOT a FINAL-block refusal, not caused by this fix (row reservation is untouched; the reference binaries died at 1 min on the resolve and never reached the wall). I stopped it with the kit's STOP file (cell rc 6). |
| 2 g9-pool8 -- NOMIRROR 32 GiB + READ_POOL 8, smoke | **PASS**: SMOKE rc 0, 7 phases, errors 0, wedges 0, rc 0. |
| 3 g9-mir -- MIRROR, KVS_CTX 5,592,404, smoke | **PASS**: SMOKE rc 0, 7 phases (7/7), errors 0, wedges 0, rc 0. |
gpu01 left container-free, cards idle (57-65 MiB), MemAvailable 179.4 GiB.

THE ROW ARITHMETIC (the sizing rule; coordinator 08.12.): a block covers **4 tokens**, so the live
set in rows is **(sum of live tokens) / 4**. The kit's default plane (270,336 rows) is 1.08M tokens --
about ONE 1M session -- and AgentX c32 over these traces (ISL ~86k and longer in the tail) is ~700k+
blocks = ~2.6x the default. The 270,336 default stays the SERVED-SHAPE number; the kit's hostfit must
price the rows per admitted session (rows = sessions x ctx_blocks + ring slack) or the S3 policy
(evictable selected rows + fetch-on-miss) must land.

CELL 1 RE-RUN WITH A SIZED PLANE (05:12, runs/g9b-nm32ax, KVNVME_ROWS=786432 = 16.5 GiB a rank, a
TEST setting): the tier opens 786432 rows (MemAvailable 76.9 GiB after the start); smoke 7/7, identity
and loadid32 identical, 1M cell COLDGATE 642.377 s / COLDSERVED 238.996 s (decode 157.23 / 122.98
tok/s, gate text served True, c1 3.851 s cached 1,038,336, c4 True, audit 0 differ), mb c1 52.1 / c8
326.9 / c16 512.9 / c32 751.7, cold 16k 16,571.3 / 64k 15,137.4 / 1M 2,545 tok/s. **AgentX c32 hit the
ROW WALL AGAIN, now with every row in use**: the BLKDBG shows `reserve block 786431 -> row 786431`
(the last row) and then `1024 block(s) this step writes have no row` -> the step-failure loop; the
warm-up had completed 31 of 66 requests with 0 errors before it. Demand > 786,432 blocks (3.14M
tokens) at the warm-up -- the c32 load is up to 32 concurrent agentic sessions of ~86k+ tokens
(the tail much longer), i.e. ~2.75M+ tokens before any retention. I stopped that run with the STOP
file after the loop was clear (the coordinator's note confirms the STOP was the gate's, not the
engine's).
CELL 1 CAP PROBE (06:23, runs/g9c-nm32ax, KVNVME_ROWS=1398101 = the whole id space, 29.3 GiB a
rank / 117 GiB over 4): **the start does not come up** -- the engine dies during the load (before the
tier's open; no "not healthy" detail, the container is gone). 117 GiB of pinned rows does not fit
gpu01 with the engine's ~35 GiB. So the plane cannot be raised to the plan's own bound on this node.
THE SIZING RULE, STATED: rows >= (peak live tokens)/4; the plan admits KVS_CTX 5,592,404 tokens, so a
NOMIRROR plan that admits it needs 1,398,101 rows (the id-space cap, 29.3 GiB a rank) -- which
neither the default 270,336 (1.08M tokens) nor 786,432 (3.14M tokens) covers, and which gpu01 cannot
pin. The served shape therefore has to come from S3 (evictable selected rows + fetch-on-miss) or a
hostfit that prices rows = admitted tokens / 4 and shrinks the plan to the node; the finality fix's
own boundary is clean in both runs (0 `strict resolve refused`, 0 `HISTORY block`; the reference
binaries died at ~1 min on the resolve, the fixed build ran the whole warm-up load).

## GATE ATTEMPT 1 AND THE ROW-ORDER FIX (08.12. 03:5x, commit caf13d18)
Attempt 1 (03:51) failed its FIRST strict cell: `VIRHE: IDENTITY rule A (single request, strict):
long-a1 vs CMTPAX C: DIFFERENT: 1 2 3 4 5 6 7 8 9 (of 10 / 10)` (id-a1/c8 identical; the words
differ subtly, content preserved). CAUSE, in my kernel/reference: the not-final skip was placed
BEFORE the row lookup, so the step's own PARTIAL TAIL block -- NOT final (its commit has not run)
but reserved and stored into its row every step -- lost its copy from the row; the ring's tail was
stale and every long single-request text diverged (short prompts stay on the dense path below
qsa_exact_to, no resolve, hence identical). The brief's "final[b] == 0 -> skip the copy" can only
mean the NO-ROW case: A ROW ALWAYS WINS. Corrected rule (kernel + libref): the source is the row
when the map names one (today's copy, final or not); finality is read ONLY under STRICT with no
row: NOT FINAL -> skip (ring's bytes, a cache event), FINAL -> the latch. ref_test's new case E pins
it (not final + a row -> the row's bytes copied, nothing latched; 76 checks over the two rows
cases). Nine host suites green again; libref a939479e, libr4d (qwen port) c3ea838e; the core binary
is unchanged (c0c4a991).
ATTEMPT 2 (04:00): the same three cells, same binaries otherwise.

## OPEN ITEMS (08.12.)
1. **S3: evictable selected rows + fetch-on-miss.** The AgentX c32 cell's live set is bounded by the
   plan (KVS_CTX 5.6M tokens = 1.4M blocks) and the row plane cannot carry it on gpu01 (786,432 rows
   fills; the id-space cap 1,398,101 = 117 GiB does not start). Until S3 (or a hostfit that prices
   rows = admitted tokens / 4 and shrinks the plan), the NOMIRROR AgentX c32 cell cannot complete --
   the resolve itself is clean. The 64 GiB cell waits for the same work.
2. The qwen line's port of this fix is UNCOMMITTED in `/home/mikoskinen/gpu/qwen-port/qwen4/src-l-qnvme`
   (rad_arch.h, r4d_kv_resolve.hip, r4d_rows.cpp); the kit's s5fin binaries are its build. Decide
   whether to commit it on `qwen4-qnvme-l`.
3. e3601863's host-spin wait is DONE (the ride/word fixes above); the gate C chain's remaining cells
   (the 1M / 64 GiB ones) are the S3 item's.

## Next command
```
cd /home/mikoskinen/gpu/ds41/tp8/dev1130/next/qwen-base-q4g1kvc3
cat logs/gatec-s5fin.log            # the three cells' result lines
grep -E 'SMOKE rc|IDENTITY|loadid32|THE 1M CELL|mb:|cold |AgentX harness|END CB' runs/g9-nm32ax.out runs/g9-pool8.out runs/g9-mir.out
# the sized-plane probes: runs/g9b-nm32ax.out (the wall at 786,432 rows), runs/g9c-nm32ax.out (the cap cannot start)
```
gpu01 must stay container-free between runs; gpu02/gpu03 are production (never touch).

## S3 LANE (branch `build1206nvme/fom`, worktree `wt/wt/fom`) -- 08.12., after the crash resume
The S3 fetch-on-miss work that the crashed Claude Code process left half-written is preserved and
continued. Full detail: `STATUS-fom.md` in this worktree. gpu01 was NOT touched in this stage (it has
another owner); gpu02/gpu03 untouched.

COMMITS: **8e77d1aa** WIP (the dead agent's 9 files + `tests/kvnvmes3_test.cpp` + STATUS-fom.md,
verbatim, +601/-33 off d09cbff7); **8a947a52** the resume fixes; a1dc03e1 the fom STATUS.

WHAT IS IMPLEMENTED (S3: rows are a cache, a FINAL miss fetches from the store, the latch is only
the alarm): the row cache (`Cfg::row_cache`/`row_reserve`, NOMIRROR only; `RADIANCE_KV_NVME_RESERVE`
default 16384, capped at rows/2), the free-row reserve kept at every commit with THE GUARD's one-step
parking (`maintain_reserve`, `lower_row` -- which KEEPS its row when the store refuses the only-copy
write-back), the doorbell in the finality map's pinned allocation (header {u32 n, i32 refused} then
4096 x 16 B entries {block, req, ack, row}), the per-process service thread (`bell_service`: FREE
rows only, drain before the lock, a claimed-but-unpublished extent stays PENDING, capacity sweep every
16th pass), the fetch driver's NOMIRROR deferral (a full plane counts `missing`, never fails the
step), the per-rank store files (`.r<rank>`) with every rank's completion writing its own extents and
rank 0's filled list fanning out to the peers, and the stage's host fetch for rowless FINAL blocks.
Fixes from the audit: the refused block is named in the bell header, NOT ctl[14] (kvs_flat's claim
counter) -- `rad_kv_nvme_refused_block`; acquire fences on both sides; `static_assert` on the 16-B
entry; the bell registry is leaked so a tier closing at process exit cannot use a destroyed registry;
the fit line states the row pricing (plan's blocks = admitted tokens / block_size; the cache needs
ring + one row a sequence + RESERVE).

WHAT COMPILES: bld-fom clean (image radiance-ds41-build:main-e736c019): `bin/radiance` **36fea011**
(stripped; 07b5cdbc unstripped), `libref.so` **a939479e** (== s5fin), all eleven suite binaries
incl. the new `tests/kvnvmes3_test`. The changed kernel `libr4d/r4d_kv_resolve.hip` compiled ([258]);
the mainline `libr4d.so`'s link still waited on two unrelated DeepSeek kernel objects at the stop (not
shipped by this lane). NOT built: the kit's qwen-port libr4d (bld-foml resumed; its last DeepSeek
kernel compile was in flight) -- the gate must rebuild it after the four port deltas below.

SUITES (host, ctest, `ROCR_VISIBLE_DEVICES=99`, `-perf_`): ALL TEN TIER/KV SUITES PASS --
kvnvme 18,057 checks / 9 cases, kvnvmetier 1,245/5, **kvnvmes3 (new) 135/7**, kvnvmes4 177/4,
kvnvmes5 531/13, kvnvmehot 195/5, kvnvmpool 137/5, kvnvmegroup 89/4, kvcst 134/5, kvx_pieces 14,005
checks / 2,000 cases. ref_test: 330 cases ok, 8 KNOWN drift failures unchanged (op_vocabulary 274 vs
282, rope_rows, 6 sweep-geometry); both `kv_resolve_rows` cases ok (incl. final+no-row refusal).

THE GATE (not run: gpu01 has another owner) -- install then run:
```
K=/home/mikoskinen/gpu/ds41/tp8/dev1130/next/qwen-base-q4g1kvc3
cp /home/mikoskinen/gpu/build-1206-nvme/scratch/fom-out/radiance-fom $K/lib/radiance-fom
cp <bld-foml>/radiance_home/kernels/libr4d.so $K/lib/libr4d-fom.so
cd $K
COREF_OVR=$K/lib/radiance-fom COREMD5_OVR=36fea011 \
LIBF_OVR=$K/lib/libr4d-fom.so LIBMD5_OVR=<md5> bash gatec-s3.sh
```
(SOF/X3F/LIBREF stay s5fin; libref is the same binary.) MUST SHOW: cell 1 s3-nm32ax (NOMIRROR 32 GiB,
rows 270,336, AgentX c32) = SMOKE 7/7 rc 0, identities + rule B identical, loadid32 20/20, cold/mb in
the s5fin band (COLDGATE ~644 s / COLDSERVED ~246 s; mb c1 ~53/c8 ~325/c16 ~494/c32 ~758; cold 16k
~16.5k/64k ~15.2k/1M ~2.5k tok/s), and **AgentX c32 COMPLETES: no `blocks this step writes have no
row`, no `strict resolve refused`, no `HISTORY block`, doorbell fetched > 0 / refused 0, 0 latched
steps**. Cell 2 s3-nm64ax = the same. PRECONDITION: the store is PER RANK, so /data needs 4 x GIB
(cell 1 128 GiB, cell 2 256 GiB) -- check `df /data`; 32 GiB also covers the AgentX load. A cell
that stops on a doorbell refusal with no free row, or on `block(s) this step writes have no row` at a
build, raises `RADIANCE_KV_NVME_RESERVE` (default 16384, capped at rows/2; e.g. 32768) -- the F
script needs a one-line plumbing edit for it (beside its KVNVME_ROWS line, as in STATUS-fom.md).

OPEN: the qwen-port libr4d needs the four kernel deltas (header refused word + kv_bell_refuse, the
acquire fence after the ack, the 16-B static_assert, the comment) -- its current dirty hunk writes
ctl[14] (the engine's fallback names the block; the claim-counter landmine stays). Head-mate store
dedup (design "a pair writes once") not built -> the 2x disk. libref has no bell model. M1/M2 A/B,
the row sizing R, and the gate measurements are the next stage's.
