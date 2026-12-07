# NVMe KV tier — status (updated 07.12. 16:58; rewrite at EVERY stop)

## State
- Branch `build1206nvme/s5` @ **0bcb4648** (+ 76d8647f B2, 059c6ff0 B1/M1/M2, b3b7c945 B3, 0bcb4648 loud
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
- Card cells running now (gatec-fixed): arm M = mirror SMOKE (must pass), arm N = NOMIRROR 32 GiB
  SMOKE (must pass or fail BY NAME). Results land in `runs/fx-mir.out`, `runs/fx-nm32.out`.

## ONE open item
Confirm the fixed core on the two fast cells (mirror green, NOMIRROR d1 green or named), then run the
gate C chain once on it (cells i–vi). Nothing else starts before that; F1 multi-queue, F2 submit/
finish batch and F3 the pool cell come only after (TODO.md 16:35 item).

## Next command
```
cd /home/mikoskinen/gpu/ds41/tp8/dev1130/next/qwen-base-q4g1kvc3
cat logs/gatec-fixed.log            # the two arms' SMOKEONLY lines (health / first E / wedges)
grep -E 'SMOKE rc|SMOKEONLY|VIRHE' runs/fx-mir.out runs/fx-nm32.out
# if both green:
bash gatec-chain3.sh                # the gate C chain, with COREF_OVR/COREMD5_OVR=053f5948 set in it
```
gpu01 must stay container-free between runs; gpu02/gpu03 are production (never touch).
