# NVMe KV tier -- S3 fetch-on-miss (branch `build1206nvme/fom`, worktree `wt/wt/fom`)

## What this stage is

Under NOMIRROR a resolve that finds a *FINAL* block with no row used to latch and fail the step by
name (`ctl[13]`); a block held its row from build to forget, so the plane had to hold the whole live
set (5.6M tokens = 1.4M rows = 29.3 GiB a rank, which gpu01 cannot pin). S3 makes the plane a CACHE:

* a resolve's miss on a FINAL block RINGS the tier's doorbell; the tier's service fetches the block's
  extent (CRC-32C + the incarnation checked, the `ensure()`/`fill_row` machinery), puts it in a FREE
  row, publishes the row map, and answers the row the kernel copies from -- the resolve proceeds;
* the plane keeps a free-row RESERVE at every commit (`RADIANCE_KV_NVME_RESERVE`, 16384 rows); the
  least recently used unpinned rows above it are lowered one step ahead (THE GUARD's delay), so the
  rows are a cache and the strict latch is the alarm only (FINAL + no row + no extent);
* the mirror's path is untouched: with `RADIANCE_KV_NVME_NOMIRROR` unset every line runs as before.

## The pieces (files)

* `core/mem/kvnvmetier.{h,cpp}` -- the row cache: `Cfg::row_cache`/`row_reserve`, the doorbell area in
  the finality map's allocation (`bell_bytes`, layout in the header), `bell_service()`/`bell_fetch()`
  (FREE rows only, never a victim), `maintain_reserve()`, `last_refused_block()`, and the fetch
  driver's NOMIRROR deferral (a full plane is a cache event, not the step's failure).
* `core/kvstream/nvmetier.{h,cpp}` -- the doorbell's SERVICE THREAD (one per process, every
  bell-armed tier, ~200 us a pass, 20 us after a pass that answered something), the per-rank STORE
  PATHS (`RADIANCE_KV_NVME_PATH` + `.r<rank>`), `nvmetier_view_rank`, the peer prefetch
  (`nvmetier_fetch_ids`), and the `rad_kv_nvme_refused_block` hook.
* `core/sched/batch.cpp`, `core/sched/batch_wire.cpp` -- the rank of each step view, stated before
  the pass is issued.
* `core/engine.cpp` -- the completion writes EVERY rank's extents (each rank's tier owns its own store
  file), rank 0's filled list goes to the group's other ranks, and the strict refusal names the block
  the kernel wrote into the bell header.
* `core/kvstream/stage.cpp` -- the prefill stage's rowless FINAL block is fetched on the host before
  the DMA list names it (the stage knows its block list; no bell needed).
* `libr4d/r4d_kv_resolve.hip` -- the kernel's doorbell (same hunk ported to the kit's library tree,
  `qwen-port/qwen4/src-l-qnvme/libr4d/r4d_kv_resolve.hip` -- see the port deltas below): under
  STRICT, a placed FINAL block with no row claims a compact bell entry (`atomicAdd` on a shared
  counter), writes {block, req = ack+1}, raises the header's `n`, and spins on the ack (2 s bound,
  iteration backstop for the emulator); the answer's row is the copy's source. No new operand: the
  bell sits past the finality map, at `fin + align_up(blocks, 64)`.
* `tests/kvnvmes3_test.cpp` -- the host proof, 7 cases / 135 checks (see Results).

## The doorbell's memory

```
final_[blocks]                       the finality map (the resolve's `fin` operand)
at align_up(blocks, 64): u32 n       the largest entry count a launch has published (lossy raise)
at +4:                   i32 refused the block the last strict refusal named (-1: none)
at +64: entries[k], 16 B             { i32 block; u32 req; u32 ack; i32 row }
```

The kernel writes block, then req = ack + 1 (a system fence between), then raises n; the service
scans `[0, max(n seen))` -- and the WHOLE capacity every 16th pass, because the raise is a racy
read-modify-write and a lost raise must not lose an entry -- answers row (>= 0) or -1, then ack = req.
Stream-ordered launches mean one writer an entry; a stale entry has req == ack and is skipped.
Capacity 4096 entries a launch (a launch beyond it latches -- the alarm), sized in both the tier and
the kernel. A refused block is named in the header, never in `ctl[14]` (that word is kvs_flat 2/3's
claim counter, which the same op's step 1 reads and zeroes).

## Safety (why a row is never rewritten under a launch)

The service takes FREE rows only; free rows come from `release_parked()`, whose rows were lowered a
COMMIT earlier (THE GUARD), and every commit waits for the previous step's end event. So no launch
that could have read a row's presence word is still running when the row becomes free. Evictions at
the commit (`maintain_reserve`) lower rows, never reuse them; the reuse is one commit later.
`lower_row()` KEEPS a row when its write-back is refused under NOMIRROR (the row is the block's only
copy); with WRITE_AT_COMPLETION (the kit's form) the extent is resident and that never fires.

## Builds

* core + tests: `scratch/fom-build-tests.sh` (image `radiance-ds41-build:main-e736c019`, worktree at
  /src, build at /build, rdma at /w/build/pp/rdma:ro; `-j 12`, no 30-job builds on this host -- the
  08.12. crash was memory exhaustion). The full-world clean build is `scratch/fom-build4.sh`.
* `libr4d` for the kit: `scratch/fom-lib-build2.sh` over the qwen-port library tree (see Results).
* the stripped core for the gate: `scratch/fom-out/radiance-fom` (md5 below).

## Results (08.12., after the crash resume)

### Commits

* **8e77d1aa** -- WIP: the dead agent's work preserved verbatim (9 modified files + `tests/
  kvnvmes3_test.cpp` + `STATUS-fom.md`; +601/-33 off d09cbff7).
* **8a947a52** -- the resume fixes (the bell's name channel, the pending fetch, the acquire fences,
  the 16-B layout assert, the only-copy rule, the registry lifetime, the report/fit lines).

### What the audit called half-written, and what the resume decided

1. `ctl[14]` collision -- FIXED: the refused block goes to the bell header's word 1; the engine reads
   it via `rad_kv_nvme_refused_block` (fallback: the ctl word, for a kernel without the header).
2. `bell_fetch` did not drain -- FIXED: `bell_service()` drains before the lock and leaves an entry
   whose extent is claimed but not yet published (a write in flight) PENDING; the next pass retries.
3. Fences / layout -- FIXED: kernel acquire after the ack, service acquire after the req,
   `static_assert(sizeof(KvBellEnt) == 16)`.
4. PIN-row prefetch -- NOT a separate read: the commit driver already fetches the ring's ids
   (`slot_block` -> `stream_sel_p_`, the previous step's selection, one step ahead -- the same ids
   PIN would record), and rank 0's filled list goes to the peers (`nvmetier_fetch_ids`). A launch's
   misses past that ring its own doorbell.
5. M1 vs M2 A/B -- NOT in this stage: M1 (the 2 s spin) is the only form; the gate's `0 latched
   steps` decides whether M2 is needed.
6. S3 gate measurements -- the counters exist (`bell_fetches`/`refused`/`retried`/`scans`,
   `cache_evictions`, `lower_kept`, `free_rows`) and the cache line prints under NOMIRROR; the gate
   itself is the next lane's (gpu01 has another owner).
7. libref/emulator bell -- NOT built: libref keeps S6's strict semantics (a FINAL block with no row
   is refused), which is what ref_test's two `kv_resolve_rows` cases assert; a bell-modelling
   emulator is a TODO. The kernel's writes past the `fin` operand's declared extent are deliberate
   and documented (only the tier may issue the STRICT form).
8. Row sizing `R = max_seqs*(1+n_spec)*(topk+1)` -- not computed anywhere; the kit pins
   `RADIANCE_KV_NVME_ROWS` and the fit line now states the rule (plan's blocks = admitted tokens /
   block_size; the cache's requirement = ring blocks + one row a sequence + RESERVE).
9. Hostfit `rows = admitted tokens / 4` -- the kit's F script carries it (the no-`KV_S3` path caps
   the plan at `rows x 4` tokens; `KV_S3=1` lifts it and states the cache rule); the core's fit line
   was extended to state the same arithmetic.

### Build (image radiance-ds41-build:main-e736c019)

* `bld-fom` (clean, touch-all): `bin/radiance` (**36fea011** stripped, / 07b5cdbc unstripped),
  `radiance_home/kernels/libref.so` **a939479e** (== the s5fin libref, unchanged by S3),
  `radiance_home/kernels/libr4d.so` (the mainline tree, rebuilt -- not the kit's LIBF, which is
  the qwen tree's build), all eleven suite binaries (incl. the new `tests/kvnvmes3_test`).
* The changed kernel `libr4d/r4d_kv_resolve.hip` compiles (the build's [258] object line); the
  mainline `libr4d.so`'s link was still waiting on two unrelated DeepSeek kernel objects
  (`r4d_ds41_ggml*`, `r4d_gemm_iqr`) at the lane's stop -- not a binary this lane ships.
* `bld-foml` (the kit's qwen-port libr4d, resumed after the crash): its remaining DeepSeek kernel
  (`r4d_ds41_wmk.hip`) compile was still in flight at the stop; no `libr4d.so` yet. The gate's LIBF
  must be built from that tree after the four port deltas (below).

### Suites (host, ctest `-R`, ROCR_VISIBLE_DEVICES=99, `-perf_`)

| suite | result | counts |
|---|---|---|
| kvnvme_test | PASS | 18,057 checks / 9 cases |
| kvnvmetier_test | PASS | 1,245 / 5 |
| kvnvmes3_test (new) | PASS | **135 / 7** |
| kvnvmes4_test | PASS | 177 / 4 |
| kvnvmes5_test | PASS | 531 / 13 |
| kvnvmehot_test | PASS | 195 / 5 |
| kvnvmpool_test | PASS | 137 / 5 |
| kvnvmegroup_test | PASS | 89 / 4 |
| kvcst_test | PASS | 134 / 5 |
| kvx_pieces_test | PASS | 14,005 checks / 2,000 cases, 0 FAIL |
| ref_test | 330 cases ok, 8 KNOWN drift failures | kv_resolve_rows cases both ok; the 8 are the tree's unchanged op_vocabulary (274 vs 282), rope_rows and 6 sweep-geometry |

### The gate (RUN 08.12. on gpu01: both cells stop in the 1M cold, by name -- see the run below)

Install the binaries (new names; the kit's pins and MD5SUMS untouched), then run `gatec-s3.sh` with
the F script's override hooks:

```
K=/home/mikoskinen/gpu/ds41/tp8/dev1130/next/qwen-base-q4g1kvc3
cp /home/mikoskinen/gpu/build-1206-nvme/scratch/fom-out/radiance-fom $K/lib/radiance-fom
cp /home/mikoskinen/gpu/build-1206-nvme/bld-foml/radiance_home/kernels/libr4d.so $K/lib/libr4d-fom.so
cd $K
COREF_OVR=$K/lib/radiance-fom      COREMD5_OVR=36fea011 \
LIBF_OVR=$K/lib/libr4d-fom.so      LIBMD5_OVR=<md5 of that file> \
bash gatec-s3.sh
```

(`SOF`/`X3F`/`LIBREF` stay s5fin: the plugins declare the same ops -- S3 adds no operand -- and the
fom libref is the same binary, a939479e.)

**Cell 1 `s3-nm32ax` (NOMIRROR, 32 GiB, rows 270,336, AgentX c32) must show**: SMOKE rc 0 / 7
phases / 0 errors / 0 wedges; identity id-a1, id-c8, long-a1, long-c8 identical and rule B identical;
loadid32 20/20 identical; cold 16k/64k/1M and mb in the s5fin cell's band (COLDGATE ~644 s /
COLDSERVED ~246 s, decode ~159/~118 tok/s; mb c1 ~53 / c8 ~325 / c16 ~494 / c32 ~758; cold 16k
~16,500 / 64k ~15,200 / 1M ~2,523 tok/s); **AgentX c32 completes -- the 08.12. wall is gone**: no
`block(s) this step writes have no row in the NVMe tier's plane`, no `strict resolve refused`, no
`HISTORY block`; the cache line shows `doorbell N fetched (0 refused, ...)` and 0 latched steps.
**Cell 2 `s3-nm64ax` (NOMIRROR, 64 GiB, 10 x 1M plan)**: the same, and it is the cell the row wall
blocked.

**Sizing warnings for the gate**: the store file is PER RANK (each rank writes its own extents; the
head-mate pair dedup of the design is not built), so the node needs `n_ranks x KVNVME_GIB` of
/data free: cell 1 = 4 x 32 GiB = 128 GiB, cell 2 = 4 x 64 GiB = 256 GiB. Check `df -h /data` on
gpu01 first; if short, run cell 2 with a GIB that fits (32 GiB = 4.8M tokens a rank still covers the
AgentX load). The reserve is `RADIANCE_KV_NVME_RESERVE` (default 16384); a gate that stops on a
doorbell refusal with no free row -- or on `block(s) this step writes have no row` at a build, i.e. the
commit's driver consumed the pool the next build needs -- should raise it (e.g. 32768; the reserve is
capped at rows/2), priced as rows x 22528 B a rank. The F script has no `KVNVME_RESERVE` plumbing
yet: add `[ -n "${KVNVME_RESERVE:-}" ] && LEVENV="$LEVENV RADIANCE_KV_NVME_RESERVE=$KVNVME_RESERVE"`
beside its `KVNVME_ROWS` line (a one-line kit edit).

### The run (08.12. 10:34-11:02 EET, `gatec-s3d.sh` -- `gatec-s3.sh`'s copy with cell 2 at **40 GiB**
(4 x 40 GiB = 172 GB fits gpu01 /data's 219 GB free; the 4 x 64 GiB cell needs 256 GiB) and the
per-rank store file removed before each cell)

Both cells pass every pre-measurement gate, then stop in the 1M cold by name:

* **cell 1 `s3-nm32ax`** (NOMIRROR 32 GiB, rows 270,336, KVS_CTX 5,592,404 / BKS 4,543,828): SMOKE rc 0,
  7/7 phases; identity id-a1, id-c8, long-a1, long-c8 IDENTICAL and rule B (a1 vs c8) identical;
  loadid32 20/20 identical; then `THE 1M CELL ... COLDGATE FAILED ... rc 5` at **step 4146**:
  `E kv streaming: a prefill stage block 15872 has no row in the NVMe tier (NOMIRROR): the stage
  cannot be filled from the store, so the step fails by name` -> the CST stage refusal (`a translated
  range of the pass lies outside the layer's mirror row or the stage`) -> engine exit 70; END CB rc 6.
  mb, cold 16k / 64k and AgentX never ran (the runner stops the cell on the strict failure).
* **cell 2 `s3-nm40ax`** (NOMIRROR 40 GiB, the 10 x 1M plan, KVS_CTX 6,990,504 / BKS 5,941,928): the
  same -- SMOKE 7/7, identity + rule B identical, loadid32 20/20, the same named refusal at **step
  4103**, END CB rc 6.
* **The doorbell was never exercised**: every tick reads `doorbell 0 fetched (0 refused, 0 retried,
  0 scans)`; 0 latched steps; `blocks this step writes have no row` 0, `strict resolve refused` 0,
  `HISTORY block` 0. The wall is the **prefill stage fill** (lever CST / the KVS staging), a path that
  reads the tier's rows directly and has no fetch fallback -- not the resolve's doorbell. The s5fin
  baseline passes the same 1M cell on the same store size (COLDGATE 644.58 s, COLDSERVED 255.1 s), so
  this is an S3-side (or S3 libr4d line) failure.
* Binaries of the run: core radiance-fom (36fea011), libr4d-fom **073338e3** (built from qwen4-qnvme-l
  at 17ad07ad in `bld-foml`), plugins / libref / libavx s5fin. An attribution probe confirmed the
  pair: fom core + s5fin libr4d passes the smoke 7/7; fom core + the old qwen libr4d (ca5dae5a) is
  refused at load (`kv_resolve_rows ... 10 operands vs 11`).

### Open items (after this resume)

1. **DONE (08.12.)**: the four kernel deltas are committed on qwen4-qnvme-l (**17ad07ad**): the bell
   header's refused word via `kv_bell_refuse` (never ctl[14]), the acquire fence after the ack, the
   16-byte static_assert and the comment; the staged libr4d is **073338e3**. Build it in **bld-foml**
   (a fresh configure): `bld-l-qnvme` is a MIXED build dir -- its objects came from more than one
   source state (r4d_model_bf16.hip.o 500,528 B there vs 499,744 B in bld-foml, same source file), and
   a build there links stale objects whose libr4d the engine then refuses at issue
   (`kv_store_streamed_rows ... invalid argument`).
2. **NEW**: the prefill stage fill (lever CST / the KVS staging) must fill a missing tier block from
   the store as the doorbell does -- the 1M cold's named refusal above, both cells, block 15872.
3. The head-mate store dedup (design §2: a pair writes once) -- the doubling above.
4. libref's bell model (item 7).
5. M2 (latch + rollback) if the gate's latched count is not 0.
6. The row sizing `R` computation (item 8).
