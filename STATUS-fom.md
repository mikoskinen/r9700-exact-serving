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
