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

## S3-P: the staged pass's row return (09.12., branch `build1206nvme/fom`)

### What was diagnosed

A staged pass fills the stage ONE LAYER at a time out of the tier's rows (core/kvstream/stage.cpp,
`stage_src`), and every staged block must have a row when that layer's DMA list is armed. Rows are
only freed at the commit, so a pass whose staged set exceeds `RADIANCE_KV_NVME_ROWS` - reserve stops
by name (`a prefill stage block N has no row in the NVMe tier (NOMIRROR)`). The 08.12 1M cold is that
wall exactly: 262,144 staged blocks + the 16,384-row RESERVE > 270,336 rows. AgentX c32 stages ~700k
blocks into the same plane, so more rows cannot carry it (they would be pinned host RAM).

### The lever (switch `RADIANCE_KV_NVME_STAGE_RETURN`, default on in the rows mode; =0 = the old code)

* `core/mem/kvnvmetier.{h,cpp}` -- the tier's staged-pass window:
  `stage_open()` re-adopts the rows the policy PARKED (the same block published into the same row --
  nothing is scattered into a parked row, so this is not the reuse THE GUARD forbids) and
  `maintain_reserve()` lowers nothing until the commit restores the reserve;
  `stage_return(blocks, n)` / `stage_return_any(n)` lower a row (store first) and release it INSIDE the
  pass instead of parking it to the commit; `stage_close()` ends the window (a pass that does not
  stage, or the commit). Counters: `stage_readopts` / `stage_returns` / `stage_kept` (the cache line).
* `core/kvstream/nvmetier.{h,cpp}` -- `nvmetier_stage_return_on()`, `nvmetier_stage_pass(st, on)`,
  `nvmetier_stage_return()`, `nvmetier_stage_return_any()`: the per-rank entry, and the switch.
* `core/kvstream/stage.cpp` -- `kvstream_enter` opens the window for a STAGED, NON-RIDING pass (such a
  pass issues no resolve, so its rows' only readers are the host-built stage lists; a riding pass
  resolves its decode rows on the card and keeps every row until the commit). `stage_src` fills a
  layer in PIECES when the free rows cannot take the whole list: a piece is copied into the stage and
  HOST-WAITED (new `stage_copy_now`, the pipe's own list protocol, no ride), its rows are then taken
  back, and the walk resumes at the block it stopped on; the LAST piece keeps today's arm/ride
  protocol. A plane that holds the staged set therefore runs the old code byte for byte (the window's
  only effect there is the re-adoption and the reserve's delay).

### Why a row return is exact (rule A / rule B)

The returned row's block's extent is written before the row is released (write-on-eviction; with
write-at-completion it is already resident), and every read validates the CRC-32C and the
incarnation, so a later layer's need is one exact re-fetch: a cache event, never a data-path change.
A row is handed to another fetch only after every launch that could read it has completed: the stage
lists are host-built and host-waited (a piece's rows go back only after its list landed), the store's
launches read only the step's own written blocks -- whose rows the engine reserved and PINNED, and took
rows never are -- and a non-riding staged pass issues no resolve. Pinned rows (tails, reserved blocks)
are never taken.

### Build + suites (FRESH dir `bld-fomr` -- `bld-l-qnvme` is a mixed dir with stale objects)

`scratch/fom-build-r.sh` (image `radiance-ds41-build:main-e736c019`, configure + `ninja -j 12`, suite
targets only); `scratch/fom-suite-counts-r.sh` builds and runs each binary. The engine for the gate:
`ninja radiance` in the same dir + `strip` -> `bld-fomr/radiance-fom` (**0c974e2e**, 16.2 MB; the
kit's name). Suites (host, `ROCR_VISIBLE_DEVICES=99`), ALL TEN GREEN:

| suite | result | counts (this tree; the task's list was the pre-S3 tree: kvnvme 18,057 / 9, pool 137) |
|---|---|---|
| kvnvme_test | PASS | 24,209 checks / 10 cases |
| kvnvmetier_test | PASS | 1,245 / 5 |
| kvnvmes3_test | PASS | 225 / 9 (was 135 / 7: +the two S3-P cases) |
| kvnvmes4_test | PASS | 177 / 4 |
| kvnvmes5_test | PASS | 531 / 13 |
| kvnvmehot_test | PASS | 195 / 5 |
| kvnvmpool_test | PASS | 1,680 / 6 |
| kvnvmegroup_test | PASS | 89 / 4 |
| kvcst_test | PASS | 134 / 5 |
| kvx_pieces_test | PASS | 2,000 cases / 14,005 checks, 0 FAIL |

### The gate (gpu01, NOT run by this lane -- gpu01 was in an FP8 cell)

Install the core built here and the kit's libr4d (the S3 one, 073338e3, unchanged by this lever: no
kernel and no operand changed), then run cell 1 with the lever's default (on):

```
K=/home/mikoskinen/gpu/ds41/tp8/dev1130/next/qwen-base-q4g1kvc3
cp /home/mikoskinen/gpu/build-1206-nvme/bld-fomr/radiance-fom $K/lib/radiance-fom   # 0c974e2e
cd $K
COREF_OVR=$K/lib/radiance-fom  COREMD5_OVR=0c974e2e \
LIBF_OVR=$K/lib/libr4d-fom.so  LIBMD5_OVR=073338e3 \
bash gatec-s3.sh
```

**Cell 1 `s3-nm32ax` (NOMIRROR 32 GiB, rows 270,336, AgentX c32) must show**: SMOKE rc 0 / 7 phases;
identity id-a1 / id-c8 / long-a1 / long-c8 IDENTICAL and rule B identical; loadid32 20/20 identical;
the cold 16k / 64k / 1M and mb in the s5fin band (COLDGATE ~644 s / COLDSERVED ~246 s, decode
~159/~118 tok/s, mb c1 ~53 / c8 ~325 / c16 ~494 / c32 ~758, cold 16k ~16,500 / 64k ~15,200 / 1M
~2,523 tok/s); **the 1M cold and AgentX c32 complete -- no `prefill stage block ... has no row`, no
`strict resolve refused`, no `block(s) this step writes have no row`**; the tier's new line reads
`nvme kv tier stage: window ... N row(s) re-adopted, M returned in-pass`; 0 latched steps. The 1M
cold is the cell this lever was built for: with 270,336 rows its pass re-adopts the rows the reserve
had parked instead of losing its staged set, so it reads NOTHING extra from the store.

### Open item -- what the c32 cell costs (named, not hidden)

AgentX c32 (~700k staged blocks, plane 270,336) cannot hold its set: the fill will take rows back
inside each pass, and a later layer re-fetches them one block at a time (~1.9 ms a block on the 08.12
run, the stage's per-block `rad_kv_nvme_fetch`). The cost per staged pass is
`(staged - rows) x n_layers` extents = ~430k x 11 = ~4.7M reads (~116 GB) -- minutes a pass at the
08.12 rate. The gate cell therefore decides the wall (gone) and the price; the price's fix is a
BATCHED fill (the misses of a piece fetched in one `ensure_ids` call so the O_DIRECT read pool,
`RADIANCE_KV_NVME_READ_POOL`, serves them in parallel -- ~8x), and past that the plane has to hold the
pass's set. Neither is in this lever.

### The run (S3-P gate, gpu01, 08.12.: cell 1 stops in the served cold, by name -- the row wall is gone)

Binaries: core `bld-fomr/radiance-fom` **0c974e2e** (staged as the kit's `lib/radiance-fom`), libr4d-fom
**073338e3** (unchanged by the lever). Script `gatec-s3p.sh` = `gatec-s3.sh`'s cells with new names (the
08.12 run's `s3-nm32ax` / `s3-nm40ax` kept); cell 1 `s3p-nm32ax` (NOMIRROR, store 32 GiB, the DEFAULT
rows 270,336, AgentX c32), run `CELLS=1`. gpu01 `/data` 218.5 GiB free at the start; the store is sparse
(24 GiB written at the stop, not the nominal 128).

**Cell 1 passes every pre-measurement gate and the row wall's own cell:**

| gate | result |
|---|---|
| SMOKE | rc 0, 7/7 phases |
| identity rule A (id-a1, long-a1 strict; id-c8, long-c8 information) | IDENTICAL (20 / 20 / 10 / 10 answers) |
| rule B (a1 vs c8, long a1 vs long c8) | IDENTICAL (20 / 10) |
| loadid32 | 20/20 IDENTICAL |
| 1M cold gate (qsa_split 253) | **COLDGATE PASSES: ttft 615.75 s / total 624.16 s (s5fin band ~644 s), 512 tok at 60.87 tok/s -- no `prefill stage block ... has no row`**; the 08.12 stop's step 4146 is passed |
| the S3-P line | `nvme kv tier stage: window shut, 19367 row(s) re-adopted, 0 returned in-pass (0 kept: no store copy)` after the cold gate (38,736 by the served cold) |
| cache | reserve 16,384 rows, lowered 89,729; doorbell 14 fetched (0 refused, 0 retried, 13 scans) on three ranks and 5,675 fetched (0 refused, 0 retried, 1,053 scans) on the fourth; completed 732,897 extents (failed 0), partials 8,767, plane full 0 |
| row wall / strict / HISTORY | 0 `prefill stage block`, 0 `strict resolve refused`, 0 `blocks this step writes have no row`, 0 `HISTORY block` |

The lever did what it was built for: the 1M cold's staged fill re-adopted the reserve's parked rows
(19,367) instead of losing its set, and no in-pass return was needed at 270,336 rows.

**The stop**: the served cold (qsa_split 637, the same prompt) ends `finish: "error"` after 13 generated
tokens (ttft 292.69 s / total 295.94 s) and the engine stops at **step 4397**, by name:

```
E nvme kv tier: 1 partial block(s) (a sequence's tail) could not be written to the store: under NOMIRROR a selection of one has no source
E nvme kv tier: step 4397 completed 1 block(s) in group 'kv_attn' and 0 could not be written to the store (called in the wrong phase): the step cannot be served from it
E stopping: the step loop failed with called in the wrong phase
```

Client `COMB1M cold COLDSERVED FAILED: error rc 8`; CB rc 6; counts errors 0 / stalls 0 / refused 0 /
**stepfail 1**; container exit 1, oom false. mb, the cold cells and AgentX never ran; cell 2
(`s3p-nm64ax`) was not run (a failure by name is the result; both cells run this same served-cold phase).
gpu01 was left container-free.

**What the stop is**: NOT the row wall and NOT a strict refusal -- it is the commit's forced tail write
(`write_partials`, `core/mem/kvnvmetier.cpp:877`): the step's own tail block did not become resident in the
store (`store_.resident` false after flush + drain; io_fail 0, bad 0, absent 0), and under NOMIRROR
`store_block(force)`'s source is the tail's ROW (S6) -- the loop reached the resident check, so the source
rule's refusal is not the printed path; the next lane must name which half: the row taken/missed, or the
store writer's staging (`stage.get()` null, a dropped claim). The seam is the S3 line's completion path
(it is in 36fea011 too, which never reached this phase); S3-P's `stage_return` skips the step's pinned rows,
so the lever itself is not implicated by inspection. The s5fin core passed this cell (COLDSERVED 255.1 s).

**Next lever (named)**: `write_partials` under NOMIRROR -- the tail's source must exist at the commit, and
a tail the engine did not row must fail earlier naming the block, never be turned into `RAD_E_STATE`
("called in the wrong phase") at the store seam.

## The tail-write step 4397 stop: fixed (08.12., core bc0c4534) -- and the S3-P gate re-run

### What the stop was, from the code and the run's counters

The message's premise was false: the tail's source was never missing. `write_partials` returns its
`bad_n > 0` line only after `store_block(force)` returned RAD_OK, and every other return of
`store_block` is an error code (no row / no payload / a refused claim). So the write WAS queued with
the tail's row as its source; the run's counters confirm it landed: `bad 0, absent 0, io_fail 0`
(a driver refusal would have counted io_fail in whoever applied it; a stale completion would have
left the block with no extent, which the next fetch would have named). The refusal was the SETTLE
CHECK: `store_.resident()` false after `flush()` + `drain()`.

`KVNvmeStore::done()` (`core/mem/kvnvme.cpp:257`) swapped the completion log under one lock and
applied it under a SECOND (`got.swap(done_)` ... release ... re-lock ... apply). Between them a
completion is out of the log but not in the index, so another caller's `done()` sees an empty log,
returns, and reads the index as `writing` (state 1) for a write that had landed. The doorbell
SERVICE THREAD is exactly such a caller: `bell_service()` runs `drain()` on every bell pass
(`core/mem/kvnvmetier.cpp:1718`), and the served cold's first decode commits after the 1M cold are
where it is busiest (5,675 fetches / 1,053 scans on the fourth rank at the stop). The tier's settle
checks (`complete_blocks`, `write_partials`) read the index right after `drain()`, so the race turned
a landed tail write into "a selection of one has no source" -- and would have done the same to a
completed block's write.

Fix: the swap and the apply are ONE critical section, so "the index is current when done() returns"
holds for every caller. No data-path change: same rows, same gather, same CRC/incarnation
invariants, rule A/B untouched. Also: `write_partials`' refusal now names the block, and the tier
report carries the store's own counts (`nvme kv tier store: N write(s) (0 failed, 0 stale), 0
eviction(s), 0 read(s) absent, 0 CRC refused`), so this seam is visible in every later run.

Suites (FRESH build dir `bld-fomw`, never `bld-l-qnvme`; `cmake`+`ninja -j 12`): **10/10 green** --
kvnvme 24,209 / kvnvmetier 1,245 / kvnvmes3 225 / kvnvmes4 177 / kvnvmes5 531 / kvnvmehot 195 /
kvnvmpool 1,680 / kvnvmegroup (rc 0) / kvcst 134 / kvx_pieces 2,000 cases / 14,005 checks, 0 FAIL.

### The gate re-run (cell 1 `s3pw-nm32ax`, NOMIRROR 32 GiB, default rows 270,336)

Binaries: core **bc0c4534** (`bld-fomw/bin/radiance`, stripped into the kit as `lib/radiance-fom`),
libr4d-fom **073338e3** unchanged. Script `gatec-s3pw.sh` = `gatec-s3p.sh` with the new core md5 and
run names; `CELLS=1`.

| gate | result |
|---|---|
| SMOKE | rc 0, 7/7 phases |
| identity rule A + batched | IDENTICAL: id-a1 20 / id-c8 20 / long-a1 10 / long-c8 10 |
| rule B (a1 vs c8) | IDENTICAL 20 / 10 |
| loadid32 | 20/20 IDENTICAL |
| 1M cell | COLDGATE **615.221 s** / **COLDSERVED 296.201 s** (decode 61.07 / 58.59 tok/s) -- **the served cold COMPLETES** (the 08.12 stop was step 4397); gate text = served, first differing char -1; c1 re-serve ttft **7.357 s with 1,038,336 tokens cached**; c4 True; ends at 637 |
| stage line after the colds | `window shut, 109,619 row(s) re-adopted, 0 returned in-pass` |
| cache / store | reserve 16,384 rows; lowered 298,314 (rank 0) / 319,548; doorbell 614 / 21,681 fetched (0 refused); store 1,892,842 write(s), **0 failed, 0 stale**, 0 evictions |
| mb | 4/4 phases |
| cold 16k / 64k / 1M | 13,895.4 tok/s (1.143 s) / 11,942.1 tok/s (5.299 s) / ttft 454.088 s |
| row wall / strict / HISTORY / partial | **0** of each |
| AgentX c32 | **STOPPED at 30 min**: `kv group 1: rank 0: 719 block(s) this step writes have no row in the NVMe tier's plane (out of memory)` -> `build_groups -> out of memory` |
| END CB | rc 6 (VIRHE: AGENTX FAIL FAST + harness exit 9, no summary) |

The tail-write seam is gone: the 1M cell (cold + served) passes end to end for the first time, and the
store line shows 0 failed / 0 stale / 0 absent writes across the whole run.

### The AgentX c32 stop: (b) a free-pool / return-ordering gap, not a capacity shortfall

Numbers from the saved container log (`/data/q4g1kvc3-s3pw-nm32ax-container.log`, 1,668,865 lines):

* the plane is 270,336 rows; the cell serves 32 sequences whose contexts reach **161,792 tokens**
  (`ctx=157,696` + a 4,096-token chunk = **40,448 blocks** for one sequence), so the live set is far
  larger than the plane BY DESIGN: rows are a cache. It behaved as one -- **173,682 blocks served
  from the store**, 5,225 full-plane fetches deferred as cache events, **0 refused, 0 bad, 0 absent,
  0 failed/stale writes**. More rows would not have prevented this stop.
* the build's write rows are a HARD requirement (S6: the device writes each block's row in the pass),
  and `reserve_rows` needs FREE rows at every build. At the stop it wanted **719-1,024** rows and
  `free_rows_` was empty, while the previous pass had **16,176 rows parked** (the S3-P re-adoption set,
  re-adopted 11,056 -> 12,080 -> ... -> 16,176 over the last six prefill steps).
* the parked pool is deliberately unavailable to the build: it is re-adopted inside the staged pass
  (`stage_open`, AFTER the build) or released at the NEXT commit (`release_parked`) -- THE GUARD's
  one-commit delay. So the build's headroom is `reserve - parked carry`: with reserve 16,384, carry
  16,176 and a write set of 1,024 the headroom is **208 rows** -- the arithmetic of the stop.

So the lever's parking (which is what makes the 1M cold read nothing extra) competes for the same
16,384-row pool with the build's write set, and the pool is one staged set too small.

### The sizing arm, measured four times: NOT the reserve

Kit copy `run-base-q4g1kvc3aFW.sh` (= `run-base-q4g1kvc3aF.sh` + the one-line `KVNVME_RESERVE`
plumbing + `AXONLY=1`, which skips the cells that already passed: no baseline re-runs). Four AX-only
runs, each on the same plan (KVS_CTX 5,592,404), each stopped by the same line:

| run | rows | reserve | build's write set | carry parked by the last commit | free at the build |
|---|---|---|---|---|---|
| 1 | 270,336 | 16,384 | 719 | 16,176 | 208 |
| 2 | 270,336 | 65,536 | 1,024 | 64,880 | 656 |
| 3 | 270,336 | 131,072 | 1,024 | 130,864 | 208 |
| 4 | 540,672 | 200,000 | 1,024 | 199,440 | 560 |

The carry is `reserve - ~500` in EVERY run, independently of the plane's size: the staged pass's
fill consumes the whole free pool whenever its set fits, `maintain_reserve` parks R rows, and the
NEXT build -- which runs before the next `release_parked` (THE GUARD's one-commit delay) -- finds
`free_rows_` at zero. **No reserve value can fix it**; rows 2x kept the plan byte for byte
(`HOST FIT ... KVS_CTX 5592404`, the fit's row term is priced once, so the doubled plane did not
shrink it) but not the build's rows.

### The fix: THE FILL FLOOR (code, not a knob)

`KVNvmeTier::kFillFloor` (8,192 rows -- the slack the 1M cold has by construction: 262,144 staged
blocks + 8,192 = 270,336 rows; every write set the engine has measured is <= 2,048, a 8,192-token
chunk). A **cache fill** now stops at that line instead of at zero:

* `choose_row(block, above_floor)` (`core/mem/kvnvmetier.{h,cpp}`): the fetch driver (`ensure`,
  `ensure_ids_pooled`, the policy's prefetch and hot set) passes true; the build's reservation and
  the resolve's doorbell pass false -- the floor is exactly theirs (S6's write rows and a launch's
  miss).
* `core/kvstream/stage.cpp`: the staged fill's walk stops its piece when the tier reports no rows
  above the floor (`nvmetier_free_above_floor`); the piece lands, `stage_return` hands its rows back
  and the walk resumes with a fresh budget. Only a pass that CAN piece stops (`pieces`): a riding
  pass's list is its whole set by protocol and still must fit the plane.
* The floor is `kFillFloor` on a served plane and 0 on a plane smaller than four floors (a host
  fixture's, whose exact fills the S3 tests pin); `Cfg::fill_floor` pins it in a test.

The effect: the free pool never drains below the floor, so every build finds its write rows; the
pass still re-adopts its whole carry when the plane holds the set, so the 1M cold's fill (262,144
blocks in 270,336 rows) is unchanged. Suites: `kvnvmes3_test` gains
`the_fill_leaves_the_next_builds_rows` (8 rows, floor 3: the fills stop at 3 free, the driver defers,
the build takes them); all ten green (below).

**AX re-run pending** (gpu01 is the coordinator's format lane): rows 540,672 (2x plane; the fit
kept 5x1M) + reserve 240,000 so the pass's whole set (<= 230k blocks) fits without in-pass returns,
floor 8,192 so the build always has its rows.

### Stand-down (08.12. evening)

The owner put S3 down for the night before the AX re-run could take the lane. State left for the next
session: the fix is built and green (core **575321bf** installed as the kit's `lib/radiance-fom`;
commit **bb464dbd**), `scratch/fom-ax-run.sh` runs the AX-only cell (rows 540,672 + reserve 240,000,
floor 8,192) and clears its own harness dir; gpu01 was not started by this lane again after the last
stop. The 1M/cold/identity cells are the tail-write core's evidence (bc0c4534); the AX cell is the
fill floor's.

## 13.12. the identity isolation: the fill floor is not exact -- reverted (the exact S3 core is e39d3ea1)

The 13.12. S3e gate on gpu01 (282,624 rows) stopped at IDENTITY rule A with the installed fill-floor
core 575321bf: s3e-nm32ax 08:32 (long-a1, one answer: index 4), s3e-nm40ax 08:33 (long-a1 index 2)
and s3e-on270 08:49 (id-a1 index 19). A verdict line `DIFFERENT: i (of M / M)` names the DIFFERING
ANSWER INDEX(ES), not a count: every stop was ONE answer of the M. The 13.12. "S3 OFF" run
(s3e-off32) is not a control -- its FORM.used, env-all.txt and docker-run are byte-identical to
s3e-nm32ax (the tier ON, the same 5.59M-token plan); it passed on the same build's run-to-run
variance.

### Isolation (gpu01 TP4, /data 162 GB free, libr4d-fom 073338e3 in every run, KV_S3=1 NOMIRROR)

Identity-only runs: `run-base-q4g1kvc3aH.sh` = `run-base-q4g1kvc3aG.sh` + `IDONLY=1` (stop after the
identity verdict: smoke + the four texts + rule B, ~2 min). Rule A strict = id-a1 / long-a1 (single
request); id-c8 / long-c8 / rule B are information (TESTING.md 05.12.).

| core md5 | source | rows | rule A (strict) |
|---|---|---|---|
| 36fea011 | 8a947a52 (`bld-fom`) | 270,336 | IDENTICAL -- s3-nm32ax, s3-nm40ax (08.12.) |
| 0c974e2e | 39a3f59e (`bld-fomr`) | 270,336 | IDENTICAL -- s3p-nm32ax (08.12.) |
| bc0c4534 | 9cb36322 (`bld-fomw`) | 270,336 | IDENTICAL + loadid32 -- s3pw-nm32ax (08.12.) |
| 575321bf | bb464dbd (`bld-fomw`) | 282,624 | DIFFERENT long-a1 #4 / #2 -- s3e-nm32ax / s3e-nm40ax |
| 575321bf | bb464dbd | 282,624 | IDENTICAL -- s3e-off32 (the same ON config; a lucky pass) |
| 575321bf | bb464dbd | 270,336 | DIFFERENT id-a1 #19 -- s3e-on270 |
| e39d3ea1 | 9cb36322, fresh build 13.12. | 282,624 | IDENTICAL (all four texts + rule B) -- s3bg-282 |
| e39d3ea1 | 9cb36322, fresh build | 270,336 | IDENTICAL rule A; rule B information long-c8 #7 -- s3bg-270 |
| 6166e496 | bb464dbd, fresh build 13.12. | 282,624 | DIFFERENT long-a1 #7 -- s3bf-282a |
| 6166e496 | bb464dbd, fresh build | 282,624 | IDENTICAL -- s3bf-282b |
| 6166e496 | bb464dbd, fresh build | 270,336 | DIFFERENT id-a1 #11 -- s3bf-270 |

The fresh builds separate code from artifact: the fill-floor CODE fails rule A (2 of 3 fresh runs;
5 of 7 runs including 575321bf), the tail-write code passes it (6 of 6 runs). The fill floor is
REVERTED (the commit below; its code restores 9cb36322 byte for byte, and a build of the reverted
tree is byte-identical to e39d3ea1). The exact S3 core is **e39d3ea1** -- a fresh build of commit
9cb36322 with the fom recipe: image `radiance-ds41-build:main-e736c019`; `cmake -S /src -B /build -G
Ninja -DRAD_GPU_TARGETS=gfx1201 -DRAD_VERBS_INCLUDE_DIR=/w/build/pp/rdma/usr/include
-DRAD_WITH_FFMPEG=ON -DRAD_DEFAULT_HOME=/opt/radiance/share/radiance
-DRAD_HIP_VOPD_REPEATABLE=ON`; `ninja -j 12 radiance`; `strip --strip-all` (16,177,872 B). The fill
floor's AX purpose (the AgentX c32 build-row wall) stays OPEN: any re-attempt must prove rule A at
identity over several runs before an AX cell.

### The exact core's full s3e cell (cell 1, 282,624 rows, 13.12.)

Run `s3e9-nm32ax` (13.12. 09:32-), core e39d3ea1 (9cb36322 + the fill-floor revert; byte-identical to
the reverted tree's build), libr4d-fom 073338e3, NOMIRROR 32 GiB store, rows 282,624:

| gate | result |
|---|---|
| SMOKE | rc 0, 7/7 phases |
| identity (rule A strict) | IDENTICAL: id-a1 20 / long-a1 10; the batched id-c8 one answer (index 3) differs = information (QWEN4-RUNVAR-1205) |
| loadid32 | IDENTICAL 20/20 |
| 1M cell | COLDGATE ttft 601.902 s / COLDSERVED 249.699 s (decode 170.56 / 140.74 tok/s); gate text served (first differing char -1); C1 3.624 s with 1,038,336 cached; C4 True x4; 0 stage re-adopts / 0 in-pass returns |
| QNP-shard audit | 17,713 launches, 9,069,056 rows compared, 0 rows differ on every rank |
| mb | 4/4 phases: c1 58.7 / c8 342.4 / c16 501.9 / c32 717.6 tok/s, 0 errors |
| colds | 16k 15,239.5 tok/s (1.043 s) / 64k 13,961.3 (4.532 s) / 1M 2,551.6 (396.03 s ttft) |
| AgentX c32 | the known NVMe row wall (the fill floor's AX target, unfixed by the revert): engine `1024 block(s) this step writes have no row in the NVMe tier's plane (out of memory)` + `build_groups -> out of memory` (~82,400 lines in 8 min); the harness stuck at warm-up 21/66, 13 in flight, 0 errors; the kit's STOP file closed it after 8 min; 0 `refused op`; harness exit 9 (no summary) |
| END CB | rc 6 (the 2 VIRHE lines are the AgentX wall only); the engine halted cleanly (`exit 0 oom false refused 0 stalls 0 stepfail 1`); the cell 45 min |

The 08.12. s3pw band for reference: 1M 615.221 / 296.201 s; mb 53.1 / 324.9 / 493.8 / 758.1; colds 16k
13,895.4 / 64k 11,942.1 / 1M 2,523 tok/s. At 282,624 rows the 1M cold's staged set fits the plane (no
in-pass returns, 0 doorbell fetches), which is the row-count effect the 08.12. gate could not show at
270,336.

## 13.12. the build's rows -- and the staged fill's own: the AgentX c32 row wall fixed, the fill's next limit (branch `s3rows-1213`, core b799bbb1)

### What the wall was

The exact core e39d3ea1's full s3e9 cell (282,624 rows) passed every gate through the colds and then
stopped AgentX c32 in warm-up: ~82,400 lines of `E kv group 1: rank 0: N block(s) this step writes
have no row in the NVMe tier's plane` (warm-up stuck 21/66; the kit's STOP file closed the phase).
The 13.12. log names the exact state (08:15:40-41): the staged fill logs `15856 row(s) the policy had
parked are re-adopted` and 0.6 s later the build fails -- `stage_open` had re-adopted the WHOLE parked
pool into the live plane, so the build (the engine's ahead-issued one: no step line precedes it)
found `free_rows_` empty AND `parked_` empty while the plane held the staged set plus the step's own
pinned write rows. No reserve value could fix it (the 08.12 arms: the carry is `reserve - ~500` at
every size and a 2x plane kept the plan byte for byte), and more rows only price host RAM. The fill
floor's attempt (bb464dbd) changed the fetch driver's row choices -- and failed rule A.

### Part 1 -- THE BUILD'S SPARE (core 96a97fa6)

`reserve_rows()` -- the S6 rows the step's own DEVICE store writes, which no host copy ever touches --
takes a row from the first pool that has one:

1. `free_rows_` (S2's pool, unchanged);
2. else a row PARKED by the last commit's maintain_reserve(), the entry REMOVED from `parked_`
   (`take_parked_row()`): the in-loop build after a commit can use the reserve the commit just
   parked -- `release_parked()` no longer frees it twice and `stage_open()` no longer re-adopts it;
3. else the COLDEST UNPINNED LIVE ROW, lowered in place (`lower_row_impl(row, park=false)`: the
   block's extent written first, the presence word cleared with a release fence, the row re-published
   for its own device store in the same call) -- the stop's state, free 0 / parked 0. The gate is
   `stage_pass_`: allowed only while a STAGED, NON-RIDING pass's window is open (`depth == 1 && !ride`).
   That pass issues NO resolve (its selection stays block ids), its only row readers are the host-built
   stage lists -- waited for per layer -- so no launch can miss a lowered row. A resolving pass closes
   the window; the parked pool survives it and part 1.2 covers it.

Why a DEVICE-written row is safe where a HOST fill is not (THE GUARD): a parked/lowered row's block
was written to its extent and its presence word published -1; the only write that lands in the row is
the step's own device store -- a launch ordered behind every launch that could have read the old word
-- while a host fill could land at any time. No host path ever writes a row that is not in
`free_rows_`, the row is pinned and mapped the instant it is published, and the take removes it from
every list. Every HOST fill keeps the full one-commit delay.

### Part 2 -- THE STAGED FILL'S OWN ROWS (core 0298687a)

The first gate run of part 1 (core 96a97fa6, 13.12. 12:12-13:00) passed SMOKE, rule A identity,
loadid32, the QNP audit (0 differ), mb and the colds -- then AgentX c32's warm-up filled the plane
(0 free, 261,888 rows re-adopted, 266,782 returned in-pass) and the fill failed by name four times:
`a staged pass's piece (layer 40, 1 segment(s), 2048 B) could not be copied into the stage` (the 20 s
bound), the last one a rank fault mid-pass (fatal). Two causes, both the fill's own row management:

- the make-room take was ONE row, so with 0 free the piece was ONE BLOCK: a host-waited DMA list, a
  store read and a `victim_row()` linear walk of the plane a block (~0.3-0.6 ms a block on the
  served form: a 4096-token chunk ~34k misses, 20-90 s a chunk);
- the piece list passed lever KVX-T's gate (`RAD_XP_GATE_AR`), so every copy first waited for the
  card's SDMA-AR busy word to read 0 -- a collective's whole duration inside the step.

Fixed: `stage_return_any(n)` picks the n coldest unpinned rows in ONE scan (nth_element, the rows
`victim_row()`'s own); the fill's make-room take is `kStageTake = 4,096` rows, so the piece the walk
builds is the batch (8 MiB a layer, one list a piece); and the piece lists take no gate.

### Part 3 -- THE PIECE'S STORE READS AS ONE BATCH (core 1e8772bf, the read pool)

The second run (core 0298687a, an AgentX-only cell at 14:06) showed the fill's remaining cost: at a
full plane a 4096-token chunk re-fetches ~38k of its session's blocks and the walk found each miss
ONE block at a time (drain + lock + pread + CRC-32C + incarnation), 10-25 s a chunk. The fill now
hands the piece's next 4,096 block ids to the fetch driver ONCE (`ensure_ids`' batch: one drain a
batch, and the store's O_DIRECT read pool's readers when `RADIANCE_KV_NVME_READ_POOL` is armed -- the
runner sets 8 a rank), and the walk's own per-block fetch is a hit. Same extents, same CRC and
incarnation checks, same rows (`kvnvmpool_test`'s batch contract).

### Part 4 -- THE STAGE PATH TAKES NO KVX-T GATE (core b799bbb1)

That same run wedged the device 7.5 min into AgentX c32: `a full DMA ring has seen no queue advance
for 5 s` twelve times, every card naming a hung `aql_wait_signal` / `k_sdma_waitq` kernel, and then
the fill failed by name at its 20 s bounds -- piece copies of 2 KiB, 22 KiB and 8 MiB alike. The
1M cold, mb and colds cells were green on the same core; only the c32 staged fill's churn reaches
this, and the one wait the stage path shared with the SDMA-AR copies was lever KVX-T's gate. Its
measured share (6.33 ms of a 4,096-row pass, 03.12.) is timing only, not worth a wedged device: the
stage path (`arm_and_submit`'s split batches and tail, `stage_copy_now`) now issues the pre-KVX-T
packets -- the same bytes in the same order, ungated. Lever KVX (engine 0) is untouched.

### Exactness (rule A / rule B)

The served bytes are the same bytes: a row's content is the step's own KV written by the device in
the pass (`store_cache` is issued before the resolver in the same Ctx), and the kernel copies it from
`plane + row * block_bytes` -- only the host address differs (the design's section 3). The
prefetch/selection semantics do not change: the fetch driver, the doorbell, hot_step and the staged
fill see the same row map and the same free pool. A block whose parked/lowered row was taken, or whose
row the fill returned in-pass, is one CRC-32C + incarnation checked re-fetch (a cache event). The
fill's stage bytes are the same blocks, bytes and order at the same stage offsets; the copy packets
cover the same bytes in the same order (the ungated section is the pre-KVX-T loop dword for dword,
`kvx_pieces_test`). No aliasing by construction: a take removes the entry from every list, and the
accounting `free + parked + live == rows` is asserted in the tests at every take.

### Build + suites

`bld-s3rows` (the fom recipe: image `radiance-ds41-build:main-e736c019`, configure + `ninja -j 12
radiance`): `radiance-s3rows` **b799bbb1** (16,181,840 B stripped), unstripped 22b557de.

| suite | result | counts |
|---|---|---|
| kvnvme_test | PASS | 24,209 / 10 |
| kvnvmetier_test | PASS | 1,245 / 5 |
| kvnvmes3_test | PASS | **397 / 12** (was 225 / 9) |
| kvnvmes4_test | PASS | 177 / 4 |
| kvnvmes5_test | PASS | 531 / 13 |
| kvnvmehot_test | PASS | 195 / 5 |
| kvnvmpool_test | PASS | 1,680 / 6 |
| kvnvmegroup_test | PASS | rc 0 |
| kvcst_test | PASS | 134 / 5 |
| kvx_pieces_test | PASS | 2,000 cases / 14,005 checks, 0 FAIL |

The invariant tests (`kvnvmes3_test`): `the_build_takes_the_parked_rows_and_the_no_row_wall_is_gone`
(full plane, the commit's reserve parked, a build with no free row succeeds from the parked pool, the
entries leave the parked list, distinct `Reserved` rows, `free + parked + live == rows`, exact
re-fetch, the failure only when free + parked is short);
`the_build_lowers_a_staged_passes_live_rows_when_parked_is_gone` (the stop's exact state, free 0 /
parked 0 after stage_open: the coldest live rows lowered and re-published, accounting, exact
re-fetch, and the window-shut control takes nothing);
`a_staged_passs_bulk_take_returns_the_coldest_rows_in_one_scan` (the fill's batch take: the coldest n
unpinned, the pinned step rows never taken, the accounting at every take, one exact re-fetch, 0
without a window).

### The gate (gpu01)

`cd /home/mikoskinen/gpu/ds41/tp8/dev1130/next/qwen-base-q4g1kvc3s3r && CELLS=1 bash gatec-s3r.sh`
= the `gatec-s3e9.sh` pair's cell 1 (NOMIRROR 32 GiB, rows 282,624, AgentX c32) with the new core;
`lib/radiance-fomS3rows` 0298687a, libr4d-fom 073338e3 unchanged.

### The runs (gpu01, 13.12.)

Four cells were run with four successive cores; every one of them passed SMOKE and the *early* cells
and failed only at AgentX c32, each time one layer deeper into the staged fill:

| core | what ran | result |
|---|---|---|
| 8eec8251 | the exact core's s3e9 cell (13.12. morning) | the ROW WALL in warm-up (21/66): `N block(s) this step writes have no row`, ~82,400 lines |
| 96a97fa6 | the full gate cell, cell 1 (12:12-13:00) | SMOKE 7/7; rule A IDENTICAL (id-a1 20, long-a1 10), id-c8 IDENTICAL 20, long-c8 DIFFERENT 4/10 (information); loadid32 20/20 IDENTICAL; 1M COLDGATE 608.603 s / COLDSERVED 252.204 s; QNP audit 17,713 launches / 9,069,056 rows / 0 differ; mb c1 58.3 / c8 345.9 / c16 508.2 / c32 712.4 tok/s; colds 16k 15,113.2 / 64k 13,575.9 / 1M 2,533 tok/s. AgentX: **the wall is gone** (warm-up ran past 21/66 to step 15569, ctx 149,504) and the fill then failed by name -- `piece (layer 40, 1 segment(s), 2048 B) could not be copied` x4 at the 20 s bound, the last a fatal rank fault |
| 0298687a | the full gate cell, cell 1 (13:23-14:00) + one AgentX-only cell (14:06-14:28) | SMOKE 7/7; identity **all IDENTICAL** (id-a1 20, long-a1 10, id-c8 20, long-c8 10; rule B both IDENTICAL); loadid32 20/20 IDENTICAL; 1M COLDGATE 605.058 s / COLDSERVED 240.3 s (176.61 / 137.33 tok/s); QNP audit 17,713 launches / 9,069,056 rows / 0 differ on every rank, DIFF 0; mb 57.1 / 338.9 / 510.0 / 717.0 tok/s; colds 16k 15,039.3 / 64k 13,896.4 / 1M 2,587.4 tok/s. AgentX: warm-up 23/66 then the DEVICE WEDGED (12 x `a full DMA ring has seen no queue advance for 5 s`, a hung `aql_wait_signal` / `k_sdma_waitq` kernel on every card) and the fill failed by name |
| b799bbb1 | SMOKE + one AgentX-only cell (14:35-14:47) | SMOKE 7/7; AgentX warm-up 24/66, NO wedge (the KVX-T gate is gone from the stage path), 2 piece copies still timed out at 20 s (16 KiB / 40 KiB), and each failed fill cascaded: 289,594 `have no row` lines, `doorbell 52 refused`, `errors 579188`. The tier's own line at the stop: `reserve 16384 rows (0 free), lowered 930,716, 38,999 build row(s) from parked, 0 lowered live`; `stage: window shut, 891,717 re-adopted, 85,712 returned in-pass` |

What this fixes and what it does not:

- THE TASK'S DEFECT IS FIXED BY CONSTRUCTION. The build's rows no longer come from the free pool
  alone: free -> parked (entry removed) -> a staged pass's live row, and the reserve is priced above
  every write set (2,080 < 16,384). The exact core's wall (82,400 lines at warm-up 21/66) does not
  recur: the same cell ran 9 minutes of c32 warm-up and the build's counter shows 38,999 takes from
  the parked pool per run. The unit tests assert the accounting (`free + parked + live == rows`) and
  the "no row" condition at every step.
- WHAT STILL STANDS IN THE WAY OF c32 IS THE FILL, NOT THE BUILD. At a full plane a staged pass
  re-stages a session's whole history every 4,096-token chunk (~38k missing blocks a chunk). The
  batch take (4,096 rows), the one-scan victim and the batched store reads took it from 20-90 s a
  chunk to sub-second at ctx ~120k (steps 0.65 s apart at 14:10), and the stage path no longer
  wedges the device. But a piece's host-waited DMA list still times out at its 20 s bound now and
  then under AgentX c32 (2 in 10 minutes; 2 KiB, 16 KiB and 8 MiB lists alike), and ONE failed fill
  cascades: the failed step skips its commit, `maintain_reserve` never parks the reserve, and every
  later build at the full plane fails (`free 0, parked 0`, window shut) -- the 289,594-line wall.
  That cascade and the fill's timeout are the next two work items (a failed pass must re-park its
  reserve; and the missing blocks should be read into the stage from their extents -- the staging
  map of the design -- instead of through rows at all).

## 13.12. the fill's own ordering, the build's floor, and one failed fill's cleanup (branch `s3rows-1213`, core 2bd687b9)

### The two failures the s3r cell left (b799bbb1, AgentX c32, 14:35-14:47)

The s3r core's AgentX-only cell passed the SMOKE and reached warm-up 24/66 with no device wedge,
then a host-waited piece's DMA list was not copied in 20 s twice (layers 15 and 23; 8 and 20
segments, 16 KiB and 40 KiB), each failing the fill by name, and the second one's failed step
cascaded: 289,594 `have no row` lines and `errors 579188`. The cell was closed by the kit's STOP.

### Part 1 -- the pieces' ordering (stage.h rule 4 for a list with no ride)

Every layer aliases offset 0 of the stage. The PIPELINED tail list is ordered by its ride (a patch
dispatch on the compute stream after the layer's attention launches). A HOST-WAITED piece has no
ride: its only ordering was queue order behind the previous layer's tail -- and that tail lands
BEFORE layer L's attention starts (its ride is after layer L-1's). So a piece could overwrite the
stage under an attention still reading it, and its host wait fell on whatever the compute stream
still held -- the 20 s bound then failed the fill.

Fix: stage_src() takes ONE host wait a FILL (`rad_stream_sync`) before its first row take or piece
copy. Layer L's attention, its store and every earlier launch have completed, so the pieces are
ordered by rule 4 exactly as the tail is, and the copy is issued into an empty queue (it lands in
ms). A layer whose blocks are all resident still runs the pipelined path untouched (no wait). This
subsumes the old once-a-pass sync (the earlier pass's resolve included). It is also exactness --
the pieces were a race on the one stage buffer, not only a timeout.

### Part 2 -- one failed fill no longer cascades (stage_settle)

The commit was the only place that closed the staged pass's window and ran maintain_reserve(); a
step refused after a failed fill never commits, so the window stayed open, the reserve was never
parked, and every later build at the full plane found free 0 / parked 0. `stage_settle()` (the tier)
closes the window and runs maintain_reserve_locked() -- the missed commit's own restore -- and
kvstream_enter calls it at a STEP boundary (the batch's step number changed), not at a pass
boundary: a pass that follows another pass of the same step (the drafter's / the head's own) is
normal and keeps its window. A step whose predecessor committed finds the window shut: a no-op.

### Part 3 -- a timed-out piece list is re-issued once

The same descriptors write the same bytes to the same stage offsets, so a second list is exact (the
first may still land and writes the same bytes again). One re-issue, then the fill fails by name;
the re-issue logs the queue's depth (`behind N list(s)`).

### Part 4 -- THE BUILD WAITS FOR A ROW (the gate cell's own wall)

The gate cell at 282,624 rows (core c1807336, 13.12. 16:18-16:56) passed SMOKE, identity (all
IDENTICAL), loadid32, the 1M cell (COLDGATE 170.183 s / COLDSERVED 107.744 s, QNP audit 0 differ),
mb (c1 72.8 / c8 432.5 / c16 656.1 / c32 1006.7 tok/s) and the colds (16k 15,215.1 / 64k 17,007.5 /
1M 9,808.7 tok/s) -- and then, 3.5 min into the AgentX warm-up at a full plane, hit THE ROW WALL:
`E kv group 1: rank 1: 1024 block(s) this step writes have no row in the NVMe tier's plane (out of
memory)`, 120,885 lines, errors 1,034,642. The exact state: the staged fill's `stage_open` had just
re-adopted the 16,384 parked rows (`fill begins: 16384 row(s) ... re-adopted`, 0.3 s before the
first wall line), so free 0 / parked 0, and `reserve_rows` returned RAD_E_NOMEM on its FIRST block
with no row -- and every later build failed the same way. The live-row take (`build_from_live`) never
succeeded in either run (0 in the s3r cell's report too).

First attempt (core bd029b4f): `reserve_rows` WAITS for a row instead of refusing the step (polling
free -> parked -> a staged window's live rows for up to 4 s, RELEASING the tier's lock between polls,
then failing by name). The second gate cell proved it insufficient: the wait fired on every step and
timed out (one step a 4 s, 58 wall lines in 4 min) -- the step loop is the thread that runs the
BUILD **and** the COMMIT, so the commit that would park the reserve is behind the wait: a
self-sustaining state. The wait stays as a safety net.

THE REAL CAUSES, both fixed:

1. THE BUILD'S FLOOR.  `stage_open` re-adopted the WHOLE parked pool, so the build of the step ahead
   had free 0 / parked 0. It now leaves `min(RADIANCE_KV_NVME_BUILD_FLOOR, parked)` rows PARKED and
   untouched (default 2,048 rows = 46 MB a rank; one 4,096-token chunk = 1,024 blocks, so the floor
   covers two). The build takes its write set from them.

2. THE LIVE TAKE'S GATE.  `take_lowered` required `stage_pass_` -- the OPEN window -- but every build
   runs after the previous step's commit CLOSED it, so the live-row take never succeeded (0
   `build_from_live` in every run's report, the s3r cell included). The tier now keeps
   `last_staged_`: set at the commit from the pass that just closed (true only for a staged,
   non-riding pass, whose lists are host-built and landed), CLEARED when a non-staging pass opens and
   when a failed step is settled. The build may lower a live row when the window is open OR the pass
   that just closed was staged -- which is exactly the safety the design states (the rows' only
   readers have landed).

Tests: kvnvmes3_test **432 / 13** (a new case, `the_staged_fill_leaves_the_builds_floor_parked_and_
the_build_takes_it`; the two cases that state the pre-floor behaviour run with the floor 0).

### Build + suites

`bld-s3rows` (the fom recipe): `radiance-s3rows` **2bd687b9** (16,185,232 B stripped), unstripped
**fa1e81a6**. Suites (host, ROCR_VISIBLE_DEVICES=99): kvnvme_test 24,209 / 10 PASS; kvnvmetier_test
1,245 / 5 PASS; kvnvmes3_test **432 / 13 PASS** (8.4 s: the two no-row cases take the build's
4 s wait each); kvnvmpool_test 1,680 / 6 PASS; kvcst_test 134 / 5 PASS; kvx_pieces_test 2,000 cases
/ 14,005 checks, 0 FAIL. (kvnvme/kvcst/kvx_pieces ran on c1807336; the cases the tier changes touch
-- kvnvmes3, kvnvmetier, kvnvmpool -- were re-run on the final build.)

### The probe (gpu01, AXONLY, 10 min window, the same cell's start: SMOKE 7/7, 0 wedge)

Core c1807336, KVNVME_GIB 32, rows 282,624, the same form. The plane filled (0 free) and the fill's
heavy path ran for the whole window: `lowered 2,402,345`, `stage: 2,341,395 re-adopted, 892,367
returned in-pass`, `read pool 31 batches / 71,772 reads (0 failed)`, `completed 738,025 (failed 0)`.
**0 `could not be copied into the stage`; 0 `nothing has been logged` (no >21 s step); 0 `no queue
advance`**; the step cadence was the reference's (median 0.253 s, p90 0.334 s). The probe was closed
by the kit's STOP after its evidence window (rc 6 = the stop only).

## 13.12. THE DOORBELL'S STOP (the third gate cell, core 2bd687b9) -- and its margin

The third gate cell (s3fix-nm32ax, 17:51--18:18) passed every gate before AgentX: SMOKE 7/7;
identity rule A IDENTICAL (id-a1 20, long-a1 10, long-c8 10; the batched id-c8 DIFFERENT: 18 is
known information); loadid32 20/20; the 1M cell (COLDGATE 170.709 s / COLDSERVED 108.18 s, gate
text = served True, C1 0.943 s cached 1,038,336, C4 True x4; QNP audit 4 ranks x 17,713 launches,
9,069,056 rows, 0 differ); mb (c1 70.8 / c8 434.8 / c16 659.6 / c32 1,014.3 tok/s, 0 errors);
colds (16k 1.044 s = 15,224.9 tok/s, 64k 3.728 s = 16,973.0, 1M 103.234 s = 9,8xx). Then, 4.5 min
into the AgentX warm-up, **the engine stopped**: `E nvme kv tier: the strict resolve refused block
33778 with no row (group 'kv_attn', step 18296)`, the step loop failed ("stopping: the step loop
failed with called in the wrong phase"), exit 1, stepfail 1; the harness FAIL FAST'd. 0 "have no
row" lines, 0 piece timeouts, 0 stalls: the fill's fixes held.

**What the state was.** Step 18296 was the last prefill chunk (3,938 tokens) of a 214,882-token
prompt; eight more 226k--690k-token prompts were prefilling in the same stretch. The tier's report
at the drop, rank 0: `fills failed 2,014,172, plane full 2,014,187` and `reserve 16384 rows (0
free), ... doorbell 6 fetched (15 refused, 0 retried, 6 scans)`. The staged fill begins lines show
the parked pool emptying (1866, 3149, 4666, ... 264 rows re-adopted over the last steps).

**The cause.** The staged fill's fetch driver DEFERS every block it cannot row at a full plane
(ensure_ids_pooled's ActDefer: "a cache event, the doorbell's business"). The doorbell's service
then needs a FREE row of its own (never a victim: THE GUARD), and the fill had taken them all: the
reserve `maintain_reserve()` keeps is PARKED (the build's and the fill's), not free. So the service
answered FAILED, and the kernel's strict latch -- by design an alarm, never a served byte -- stopped
the step. The header's own contract ("the plane keeps a reserve of free rows at every commit ... a
miss with no free row is answered FAILED") was not met: the reserve was parked, not free.

**The fix: THE DOORBELL'S MARGIN.** The tier keeps `RADIANCE_KV_NVME_BELL_KEEP` rows (default
4,096 = one full bell, capped at an eighth of the plane; 0 = the old behaviour) for the doorbell
alone, OUTSIDE the free pool and the parked pool -- the fill's re-adoption and the build's takes
cannot reach them. They follow the parked reserve's ONE-COMMIT LAG: at a commit, the tranche taken
at the previous commit is promoted (THE GUARD: every launch that could have read its old presence
word has completed), and a new tranche is taken -- from the free pool first (no store write), the
coldest unpinned rows after it. The margin is counted in the reserve's arithmetic (it is part of
"the reserve for the next build and misses"), and the report states it: `reserve 16384 rows (N
free, M kept for the doorbell), ... doorbell X fetched (...; Y from the margin)`.

**Tests.** kvnvmes3_test **451 / 14** (a new case, `the_doorbell_keeps_a_margin_of_rows_a_full_
plane_cannot_take`: the margin is taken at a commit, usable only at the next one, the consumers can
fill the plane without touching it, and the doorbell's fetch still succeeds with 0 free); the
margin is off (0) in every case that states the earlier behaviour. kvnvmetier 1,245 / 5;
kvnvmpool 1,680 / 6; kvnvmes5 531 / 13 -- 0 FAIL. Build `bld-s3rows`: `radiance-s3rows`
**75fd9c0d** (16,187,472 B stripped), unstripped **8723486a**.
## 13.12. THE RIDING FILL'S SHARE (the fourth gate cell, core 75fd9c0d) -- and the fifth cell

The fourth gate cell (s3keep-nm32ax, 19:40--20:32) passed every gate before AgentX and held the
doorbell's margin through the whole warm-up (doorbell 3,155 fetched, 0 refused, all 3,155 from the
margin; 0 strict refusals, 0 "have no row", 0 piece timeouts; "plane full" 26,799,730 = the fill's
DEFERRALS, not failures). Then, 2 min into the 20-min profiling window, the engine stopped:
`E kv streaming: a prefill stage block 57292 has no row in the NVMe tier (NOMIRROR): the stage
cannot be filled from the store, so the step fails by name`, then lever CST's latch ("a translated
range of the pass lies outside the layer's mirror row or the stage"), step 20269 failed, exit 70
(stepfail 3, errors 1, stalls 0, refused 0). The whole warm-up had taken 26 min because the
second wave's 32 big prompts prefill at 100k--460k context; the step watchdog's 20-s lines
(12 of them, 21--161 s) were those prefills, the S3 tier streaming the KV a 400k-context chunk
reads (3.8M "hot block(s) had no row" a report -- the same miss storm cell 3's core showed).

**What step 20269 was.** `MIXED n_seq=6 n_tok=230` -- five decode sequences (q=5) and one prefill
chunk (q=205 at ctx 127,232). Lever RIDE (`RADIANCE_FN4_KVS_RIDE=1`, on in this kit) makes exactly
this shape a RIDING pass: the trunk MIXED pass stages ONLY the prefill sequences' ranges, its
decode rows resolve and attend on the ring (kvstream_ride_shape: MIXED, draft 0, 0 < n_seq_decode <
n_seq, n_tok_decode == n_decode x qd, one streamed group). stage_window states a RIDING pass as
`nvmetier_stage_pass(st, 0)` -- its window stays SHUT, because a live row must not be lowered
under a resolve on the card.

**The cause.** A shut window made `stage_return_any()` and `stage_return()` return 0 for the
riding pass's fill (both read `!stage_pass_` as "the fill may take nothing, and nothing comes
back"). The fill could still stage blocks that already had rows, so the cell ran 28 minutes and
20,269 steps; the first prefilled context whose older blocks had been lowered earlier in the run
needed a MISS -- and a miss needs a row. Block 57292: `nvmetier_stage_return_any(4096)` answered
0 (rank reports at the stop: `reserve 16384 rows (0 free, 4096 kept for the doorbell)`, parked +
retiring = the rest), the fill retried the batch 9 times, then failed by name.

**The fix: THE RIDING FILL'S SHARE.** A staged RIDING pass now states its own mode (2):
`stage_ride_open()` sets `stage_ride_` -- the window stays shut (`stage_pass_` false,
`last_staged_` false: neither this pass's fill nor the next build may take a LIVE row) -- and
`stage_return_any()` serves the fill from the PARKED RESERVE instead: rows whose blocks are final
and already in the store, their presence word published nowhere, so no launch can name them (the
same rows, and the same safety argument, as the build's own parked take). The take stops at the
build's floor (build_floor_ rows stay parked for the step-ahead build). `stage_return()` accepts
the riding pass's pieces too (pinned rows are never taken, exactly as before), so the share is
recycled piece by piece, not drained. The report states it: `... %lld from the riding share`.

**Tests.** kvnvmes3_test **488 / 15** (451 / 14 before; a new case,
`a_riding_staged_fill_is_served_from_the_parked_reserve`: the control with no pass is still 0;
the riding open re-adopts nothing; the take comes from the parked pool and stops at the floor; a
fetch lands in a taken row, its piece's return frees it, and the re-fetch is one exact read; the
close ends the share). kvnvmetier 1,245 / 5; kvnvmpool 1,680 / 6; kvnvmes5 531 / 13;
kvcst 134 / 5 -- 0 FAIL. Build `bld-s3rows`: `radiance-s3rows` **e982e923** (16,189,520 B
stripped), unstripped **ce70f37e**.

**The fifth cell stopped too (s3ride-nm32ax, 21:48--22:44): the share's own limit.** Same gates
green (SMOKE 7/7; identity rule A STRICT id-a1 + long-a1 IDENTICAL, long-c8 ONE answer of ten
DIFFERENT = the batched information cell; loadid32 20/20; 1M COLDGATE 170.352 s / COLDSERVED
106.848 s, gate text served, C1 cached 1,038,336, QNP 9,069,056 rows 0 differ; mb c1 72.1 / c8
430.8 / c16 659.1 / c32 1,013.5 tok/s 0 errors; colds 16k 1.033 s, 64k 3.767 s, 1M 103.416 s), and
the engine reached 4 min into the profiling window -- double cell 4 -- before
`E kv streaming: a prefill stage block 64512 has no row in the NVMe tier (NOMIRROR)` (step 20034,
the same MIXED 5-decode + 1-prefill riding shape). The report settled it: `0 from the riding
share` on all four ranks, `reserve 16384 rows (0 free, 4096 kept for the doorbell)`. The parked
share was never reached because the SAME STEP's other passes re-adopt the parked pool first
(stage_open, 1.4M rows re-adopted over the run) and the build takes from it, so by the trunk
riding pass's fill only `build_floor_` was left.

**The fix: THE FILL'S MARGIN.** The tier keeps `RADIANCE_KV_NVME_FILL_KEEP` rows (default 4,096 =
four kStageTake pieces' room, an eighth of the plane at most, 0 = off) for the staged fill's own
take alone -- OUTSIDE the free and the parked pools, with the doorbell's margin's one-commit lag
(taken at a commit: the free pool first, else the coldest unpinned row lowered in place; usable at
the next) -- and counted in the reserve's arithmetic. `stage_return_any()` serves the margin first,
then the parked reserve above the build's floor, then the ordinary scan (the coldest UNPINNED rows;
`hot_step` pins every block a launch of the step may name, so an unpinned row cannot strand one).
The report states it: `reserve N rows (F free, B kept for the doorbell, K kept for the fill)` and
`... N from the riding share, K from the fill's margin`.

**Tests and build.** kvnvmes3_test **510 / 16** (two new cases: the riding share's, and
`the_fill_margin_is_kept_outside_the_free_and_parked_pools`: the tranche is taken at a commit from
the free pool, usable only at the next, the riding fill takes it first, the parked pool and the
build's floor untouched); kvnvmetier 1,245 / 5; kvnvmpool 1,680 / 6; kvnvmes5 531 / 13; kvcst
134 / 5 -- 0 FAIL. Build: `radiance-s3rows` **ca8081f3** (16,192,144 B stripped), unstripped
**ff01a4ce**; kit `lib/radiance-fomS3fill`.

**Cells 6 and 7: the same fill stop, then the margin's lag.** Cell 6 (s3fill2, core ca8081f3:
the fill's margin) stopped 1 min 40 s into the window -- "a prefill stage block 23497 has no row",
with the report showing `4096 kept for the fill, 0 from the fill's margin` on every rank: the
tranche taken at a commit was promoted only at the NEXT per-commit entry, and a riding pass's fill
runs BEFORE that entry in its step, so the whole margin sat in `fill_next_`. Cell 7 (s3fill2,
a9020187: the margin's lazy promotion at the fill) then ran **15.8 min into the window** -- 4x any
cell before -- with the fill's margin serving **57,344 rows** (`57344 from the fill's margin`,
0 refusals of the fill's path) and stopped at a different wall: `the strict resolve refused block
508226 with no row` at step 20307. Its report: `4080 kept for the doorbell, 4096 kept for the
fill` and `doorbell 26819 fetched (1108 refused, ...)`, `absent 0, bad 0, io_fail 0` -- the
doorbell's margin had ALL its rows in `bell_next_` (the same lag, in the service thread, which runs
between commits). The kernel then latched the first entry it could not answer.

**The fix: THE DOORBELL'S LAZY PROMOTION.** `take_bell_row()` promotes `bell_next_` -> `bell_ready_`
itself when the ready pool is empty -- one commit after the rows were taken, THE GUARD's lag
unchanged -- so the service never sees a full margin it cannot use. Tests: kvnvmes3_test **543 /
18** (case 16: the fill's tranche is usable at a pass's first fill, no per-commit entry; case 17:
the doorbell's tranche is usable at the service, no per-commit entry). Build `radiance-s3rows`
**8f343654** (16,193,296 B stripped), unstripped **9f515f2f**; kit `lib/radiance-fomS3bell`;
cell 8 `s3bell-nm32ax` queued.

## 14.12. THE COMPLETION WRITE'S ORDER (the mirror+HOT+WAC VERIFY audit's wrong write) -- core 9a645c43

### What the 03:00 diagnosis cell found (`s3mirrorhotv-m32ax`, core 75fd9c0d, VERIFY=1, 282,624 rows)

Every pre-AgentX gate green, AgentX c32 THROUGH (377 req / 20.5 min / 202.6 out tok/s, exit 0), and
the store path's verdict one rank: `from store 0, from mirror 5, bad 1 006 -> 1 075` (growing),
`stale extent 5 == VERIFY fail 5`, `evictions 0`, `completed 4 043 111 (failed 0), partials 196 557`
(~105 GB written). The audit's first differing block: 1208608, layer 0 byte 0 -- index, CRC and
INCARNATION all matched (`3158478` = published `3158478`), the PAYLOAD was wrong ("the write
captured bytes that were not the block's final ones"). So: not drive damage, not a stale read -- the
extent holds exactly the bytes a completion wrote, and those are not the block's.

### The mechanism (line evidence)

`Engine::finish_step` (core/engine.cpp) commits and then calls `stream_complete_blocks`, which hands
the step's completed ids to the tier; the tier's `complete_blocks` (core/mem/kvnvmetier.cpp, the
write half) gathers each block's layers out of the HOST MIRROR (`gather_block`; no rows exist in the
mirror form -- `rows_reserved` was 0 in the cell), claims an extent, queues it, and publishes.

The host's only wait before that commit is the sampled ids' copy: with early ids
(`collect_issue(so, /*fence=*/true)` records `tok_end_`) `collect_step` waits `tok_end_` ALONE
(engine.cpp, `rad_event_sync(so.early ? tok_end_ : step_end_)`), and the step's own end
(`step_end_`) was waited only AFTER the commit. Worse, a step that produces NO logits row -- a
mid-prompt prefill chunk -- returns from `collect_step` at its first line (`if (so.n_rows <= 0)
return RAD_OK;`) and the `if (so.early)` wait is skipped for it: such a step waited for NOTHING, and
it is exactly the step whose completion writes carry a whole chunk's blocks (commit's
`r.n_computed += e.n_tokens` for a prefill entry; [before, after) is then many whole blocks). The
ahead-issued step (issue_ahead runs before finish_step) writes only positions >= the committed end,
so it is not the writer of a completed block; the step's OWN device store was. The gather therefore
raced the step that computed the bytes: a block whose mirror row had not been written yet came out
as the previous occupant's bytes (a difference at layer 0 byte 0 = the whole row foreign), and the
store's CRC was computed over the copied garbage, so the extent was "valid" forever.

### Part 1 -- THE ORDER (engine)

`Engine::complete_order_mark()` records the step's end on EVERY rank (one event a rank, created on
first use on that rank's device; the `bgl2b_setup` pattern) at `mark_step_end`, i.e. BEFORE the step
is issued ahead; `complete_order_wait()` waits them and is called in `finish_step` before
`stream_complete_blocks`, under the write-at-completion switch only. For a step that produces a row
this is a FREE reordering (the loop waits that very event a few lines later); for a no-row prefill
chunk it is a new wait, which is the price of exactness under the switch (off by default; the
served form does not set it). The tail seam (`write_partials`, same commit) is covered by the same
wait -- its payload has the same source.

### Part 2 -- THE SETTLE CHECK (tier)

The tier cannot see the card's store, so it states what it CAN: `inc_gen_` (one count a block id,
bumped under mu_ by `forget_block`, the only event that ends an incarnation -- a re-reserved tail row
is the same block and does not bump). `store_block` captures the id's generation with its payload
(`id_gen`, `ext_out`); after flush+drain, `complete_blocks` (and `write_partials`) publishes only
while it is unchanged. A completion whose id was freed under it takes ITS OWN extent back
(`ext == ext_out` only, never a newer write's) and leaves the id unarmed in `ext_inc_`
(`settle refused`): no read can be served those bytes, the block is not condemned, the step does not
fail. `KVNvmeTier::set_test_write_seam` is the unit test's window between the gather and the
publication (null on every start).

### Part 3 -- the store's own line in the mirror form (diagnostic, no behaviour)

The `nvme kv tier store: ...` line was printed only with the row cache (NOMIRROR), so the mirror
form could not tell `absent` from `CRC refused` -- the 03:00 cell's 1 006 bad reads. It now prints
whenever the store is open, and names `other generation` and `settle refused` too. The main line
gains `settle refused N`.

### Tests and build

kvnvmes3_test **576 / 19** (543 / 18 before: case 18,
`a_completion_whose_ids_incarnation_ends_is_refused_not_served` -- the control publishes and is
served from the store; with the seam the id's bytes change and its incarnation ends between the
gather and the publication, the completion is refused (queued 0, failed 0, settle refused 1), its
extent is gone, the read path answers the mirror's CURRENT bytes, and the final incarnation's own
completion publishes and is served). kvnvmetier 1,245 / 5; kvnvmes5 531 / 13; kvnvmpool 1,680 / 6;
kvnvmegroup 89 / 4 (its pre-existing `rad_dev_free` warning unchanged); kvcst 134 / 5 -- 0 FAIL
everywhere. Build `bld-s3rows`: `radiance-s3rows` **9a645c43** (16,199,184 B stripped), unstripped
**32613f32**; kit `lib/radiance-fomS3wo`; cell `s3wforder-m32ax` (gatec-s3wforder.sh, DRYRUN-clean,
NOT run: gpu01 busy).

### What the cell must show, and what it would mean if it does not

`VERIFY fail 0`, `from store > 0`, `bad 0`, `settle refused 0`, `completed > 0 (failed 0)`. If
`bad` is still > 0 with `VERIFY fail 0`, the new store line splits it: `read(s) absent` (the index
moved under the read -- an extent re-claimed between the check and the pread) vs `CRC refused` (the
same race, caught by the CRC) -- a READ-path item, not this write path (which the same run's
`completed`/`stale` counters vouch for).

**Cell 8 and the identity gate (14.12. 02:48--03:35): the tier work is no longer the front.** Cell 8
(s3bell, core 8f343654: the doorbell's lazy promotion) stopped at the STRICT rule-A cell before any
measurement: `long-a1 vs CMTPAX C: DIFFERENT: 2 (of 10 / 10)` (02:50:06); an identity-only re-run of
the same core differed at item **7**, and one more at 10: the difference is ONE tail token (item 7:
"the task is" vs "the task its", common prefix 523 of 524 chars). The previous core's samples the
same hour: a9020187 -- 4 identity-only runs, long-a1 IDENTICAL 4/4, but **loadid32 differed once**
(1 of 20, p7 char 552 tok 119) and long-c8 one item in 2 of 4. Cells 4--7 (cores 75fd9c0d,
e982e923, ca8081f3, a9020187) all passed the strict cells. So the form's exactness is intermittent
on the IDENTITY cells themselves, at the last token -- the run-variable class tracked as
QWEN4-RUNVAR-1205 -- on more than one of tonight's cores, and the strict gate stops the kit on the
first occurrence. (The parallel agent's own in-flight change in this worktree -- "THE COMPLETION
WRITE'S ORDER", engine.h 02:57: the WAC gather can copy a mirror row the device has not written
yet -- names the same symptom class; it is UNCOMMITTED and not in any of tonight's builds.)

**Where the tier stands.** The fill/bell margin chain is proven by counters, not by luck: cell 7 ran
15.8 min into the 20-min window (4--8x every earlier cell), the fill's margin served 57,344 rows,
the doorbell served 26,819 with its margin, `absent 0, bad 0, io_fail 0`. The remaining walls, in
order: (1) THE IDENTITY RUN-VARIABLE above (blocks every cell at the strict gate when it strikes);
(2) capacity pressure -- cell 7's stop was the strict resolve at a full plane under a 15-min c32
window (`plane full` 51.6M deferrals, `fills failed` 51.6M), the wall the lever note calls the
NOMIRROR form's own (mirror authority or pressure, not another row fix).

## 14.12. (04:35) THE MIRROR FORM'S STORE IDENTITY -- one file a rank, one writer (core 7b360bf1)

**Defect.** With `RADIANCE_KV_NVME_NOMIRROR` unset all four ranks opened the SAME store file: the
`.r<rank>` suffix was taken only under NOMIRROR, each open O_TRUNC'd the ring, and the commit calls
nvmetier_complete on every rank's tier with write-at-completion on -- so every rank claimed the same
extent numbers and wrote over them. The only reader (rank 0) read foreign bytes: the CRC refused,
fill_row marked the block bad, and the row miss had no fall-through (`from store 0, from mirror 5,
bad 1,006 -> 1,075`; four `ring /data/kvnvme/q4.ring` opens in the log).

**Fix (chosen over "every rank writes its own file").** The path is the rank's own in BOTH forms
(`<path>` for rank 0, `<path>.r<rank>` above); with the mirror only rank 0's tier writes or reads an
extent (`store_owner = nomirror || rank == 0`; a non-owner's completion is note_complete, its tails
write nothing). The mirror form's store is the mirror's backing beside rank 0 and no peer's extents
are read, so option (a) would write three files of completed blocks for nobody (4x traffic and /data
footprint). NOMIRROR unchanged. The tier report's gate prints whenever the tier is on: the store's
own line now appears in the mirror form even at `from store 0` (print only).

**Test.** New `tests/kvnvmegroupm_test.cpp` (mirror form, two simulated ranks on ONE store env path):
the peer's completion of the same id leaves its file empty and rank 0's fetch serves rank 0's exact
bytes from its store (mirror mutated after the completion, so the row can only be the store's copy);
the peer's fetch is its mirror's current bytes, no extent claimed. Pre-fix sources: RED (11 failures,
`bad 1`); fix: 35 checks / 2 cases PASS.

**Suites** (host, ROCR_VISIBLE_DEVICES=99, -perf_): kvnvme 18,057/9, kvnvmetier 1,245/5, kvnvmes3
578/19, kvnvmes4 177/4, kvnvmes5 531/13, kvnvmehot 195/5, kvnvmpool 137/5, kvnvmegroup 89/4,
kvnvmegroupm 35/2 (new), kvcst 134/5, kvx_pieces 14,005/2,000 -- 0 FAIL everywhere.

**Core / cell.** `bld-s3rows2.sh` (the bld-s3rows.sh recipe + the tier test targets):
`bld-s3rows/radiance-s3rows2` **7b360bf1** (16,199,312 B stripped), unstripped **414fbd02**; not
installed into the kit. Cell `gatec-s3wo2.sh` + `driver-s3wo2.sh` (new names; the parent s3wforder
pair untouched) -- `COREF_OVR` points at the build output, `DRYRUN` clean, NOT run (the coordinator
queues it). Must show: `from store > 0`, `bad 0`, `read(s) absent 0`, `CRC refused 0`, rank 0's
store line writes > 0 and each peer's 0 writes (its file empty).
