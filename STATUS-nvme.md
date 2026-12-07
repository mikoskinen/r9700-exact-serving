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
- Card, fixed core 053f5948 (gatec-fixed arm M, mirror, KVS_CTX 5,592,404): STILL WEDGES, and NOT in
  the DMA stage: the live queue dump names `r4d_ar_twoshot_hcw2_kernel` on devices 1-3 (`device: nothing
  has advanced in the 5 s`). M1/M2/B1/B2/B3 are therefore not the mirror wedge's cause. The bracket
  already pinned the core (b41c5a13 SMOKE rc 0 vs 78d00e08/84b2ff3c wedges), and the NEW named suspect
  is a CORE-SIDE fn4 default change between those builds: the effective switch line differs hugely
  (passing core: ar_fence=29, ar_laneblocks=8, arw_rows=1054, sp_route=18918920, ar_sdma=1,
  sched_bi_chunk=5; wedging cores: ar_fence=1, ar_laneblocks=12, arw_rows=30, sp_route=44544,
  ar_xpush=1, hc_sp=2, sched_bi_chunk=6) with the same kit env and plugins -- the plugin then picks a
  different AR form. POST readbacks are IDENTICAL in both arms (fn4-start.json: ar_fence 1,
  sp_route 44544, ar_laneblocks 12, arw_rows 30, sched_bi_chunk 6 -- the BISPPOST set), while the
  EFFECTIVE start line differs (passing core: 29 / 18918920 / 8 / 1054 / 5). So the 29-set reached
  the old core from the container env and the new core neither receives nor applies it: the one-cell
  test is the wedging core with the 29-set forced (RADIANCE_FN4_AR_FENCE=29 RADIANCE_FN4_SP_ROUTE=
  18918920 RADIANCE_FN4_AR_LANE_BLOCKS=8 RADIANCE_FN4_ARW_ROWS=1054 RADIANCE_FN4_AR_SDMA=1 in LEVENV,
  or the same as POST words), mirror fast cell.

## ONE open item
The AR wedge's core-side cause: bisect the core's fn4 defaults between b41c5a13 (passes) and 78d00e08
(wedges) at the mirror fast cell -- `gatec-core2.sh` runs core 430806f3 (the 15:2x core the TODO records
as mirror-identical) and splits the range. Fix the default (or pin the FORM's value) and re-run the
mirror cell; then the NOMIRROR d1 cell, then the gate C chain (cells i–vi). F1/F2/F3 only after
(TODO.md 16:35 item).

## Next command
```
cd /home/mikoskinen/gpu/ds41/tp8/dev1130/next/qwen-base-q4g1kvc3
cat logs/gatec-fixed.log            # the two arms' SMOKEONLY lines (health / first E / wedges)
grep -E 'SMOKE rc|SMOKEONLY|VIRHE' runs/fx-mir.out runs/fx-nm32.out
# if both green:
bash gatec-chain3.sh                # the gate C chain, with COREF_OVR/COREMD5_OVR=053f5948 set in it
```
gpu01 must stay container-free between runs; gpu02/gpu03 are production (never touch).
