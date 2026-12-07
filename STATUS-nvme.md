# NVMe KV tier — status (updated 07.12. 16:58; rewrite at EVERY stop)

## State
- Branch `build1206nvme/s5` @ **61413a21** (+ 76d8647f B2, 059c6ff0 B1/M1/M2, b3b7c945 B3, 0bcb4648 loud
  failure path), tree clean. Host: nine suites green (six tier + kvcst + kvx_pieces + kvnvmegroup),
  `ref_test`'s new op test green (ref_test's op_vocabulary 274 vs 282 / sweep-geometry / rope_rows are
  pre-existing tree drift, untouched).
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
  b41c5a13 PASS | 430806f3 PASS | **4f097f07 (6af9bfd8) WEDGE** | 78d00e08 WEDGE | 84b2ff3c WEDGE |
  053f5948 (all fixes) WEDGE. Midpoint result: the wedge is in {1de8a2af, 70c392ad, 7a6afd4f, e3601863}.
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

## IN FLIGHT (07.12. 17:5x)
Bisect arm 1 DONE: core 6af9bfd8 (the worktree at **4f097f07**) WEDGES: SMOKE rc 124, 'a synchronisation
has seen no queue advance for 5 s' -> the wedge is in {1de8a2af, 70c392ad, 7a6afd4f, e3601863}.
Bisect arm 2 IN FLIGHT: /tmp/s5-4f09 checked out at **7a6afd4f**, building in container b7a6
(md5 in /tmp/b7a6.out); then
`bash gatec-bisect.sh bld-core-qnvme/radiance.stripped <md5> b-7a6afd4f`. PASS -> wedge = e3601863
(the DMA split; read its mark/event protocol against the AR signalling); WEDGE -> next 70c392ad.
Prime suspect if the later half: e3601863's mark/event protocol vs the AR kernel's signalling
(read arm_and_submit's wait order against the AR launch); earlier half: 7a6afd4f, then 70c392ad/1de8a2af.

## ONE open item
The AR wedge's code cause: bisect 430806f3 (PASS) .. 78d00e08 (WEDGE) by commit at the mirror fast
cell. The fn4 lead is dead (corrected above). Build a core per commit, run one arm each; the
commit that turns PASS into WEDGE is the fix's target. Then the NOMIRROR d1 cell, then the gate C
chain (cells i–vi); F1/F2/F3 only after.

## Next command
```
cd /home/mikoskinen/gpu/ds41/tp8/dev1130/next/qwen-base-q4g1kvc3
cat logs/gatec-fixed.log            # the two arms' SMOKEONLY lines (health / first E / wedges)
grep -E 'SMOKE rc|SMOKEONLY|VIRHE' runs/fx-mir.out runs/fx-nm32.out
# if both green:
bash gatec-chain3.sh                # the gate C chain, with COREF_OVR/COREMD5_OVR=053f5948 set in it
```
gpu01 must stay container-free between runs; gpu02/gpu03 are production (never touch).
