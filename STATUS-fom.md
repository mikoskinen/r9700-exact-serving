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
  (FREE rows only, never a victim: a launch in flight may name one), `maintain_reserve()`, and the
  fetch driver's NOMIRROR deferral (a full plane is a cache event, not the step's failure).
* `core/kvstream/nvmetier.{h,cpp}` -- the duty cycle: the doorbell's SERVICE THREAD (one per process,
  every bell-armed tier, ~200 us a pass, 20 us after a pass that answered something), the per-rank
  STORE PATHS (`RADIANCE_KV_NVME_PATH` + `.r<rank>`), `nvmetier_view_rank` (the engine states each
  step view's rank), and the peer prefetch (`nvmetier_fetch_ids`).
* `core/sched/batch.cpp`, `core/sched/batch_wire.cpp` -- the rank of each step view, stated before
  the pass is issued.
* `core/engine.cpp` -- the completion writes EVERY rank's extents (each rank's tier owns its own store
  file; without it a non-owner rank's misses could never be served), and the fetch driver hands rank
  0's filled list to the group's other ranks.
* `core/kvstream/stage.cpp` -- the prefill stage's rowless FINAL block is fetched on the host before
  the DMA list names it (the stage knows its block list; no bell needed).
* `libr4d/r4d_kv_resolve.hip` -- the kernel's doorbell (same hunk ported to the kit's library tree,
  `qwen-port/qwen4/src-l-qnvme/libr4d/r4d_kv_resolve.hip`): under STRICT, a placed FINAL block with
  no row claims a compact bell entry (`atomicAdd` on a shared counter), writes {block, req = ack+1},
  raises the header's `n`, and spins on the ack (2 s bound, iteration backstop for the emulator); the
  answer's row is the copy's source. No new operand: the bell sits past the finality map, at
  `fin + align_up(blocks, 64)`, so the existing plugins (which declare the resolve op) are unchanged.
* `tests/kvnvmes3_test.cpp` -- the host proof (see below).

## The doorbell's memory

```
final_[blocks]                       the finality map (the resolve's `fin` operand)
at align_up(blocks, 64): u32 n       the entries this launch wrote (the host keeps a watermark)
at +64: entries[k], 16 B             { i32 block; u32 req; u32 ack; i32 row }
```

The kernel writes block, then req = ack + 1 (a system fence between), then n; the service scans
`[0, max(n seen))` for `req != ack`, answers row (>= 0) or -1, then ack = req. Stream-ordered launches
mean one writer an entry; a stale entry has req == ack and is skipped. Capacity 4096 entries a launch
(a launch beyond it latches -- the alarm), sized in both the tier and the kernel.

## Safety (why a row is never rewritten under a launch)

The service takes FREE rows only; free rows come from `release_parked()`, whose rows were lowered a
COMMIT earlier (THE GUARD), and every commit waits for the previous step's end event. So no launch
that could have read a row's presence word is still running when the row becomes free. Evictions at
the commit (`maintain_reserve`) lower rows, never reuse them; the reuse is one commit later.

## Builds

* core: `docker run ... radiance-ds41-build:main-e736c019`, worktree at /src, build at /build (fresh),
  rdma at /w/build/pp/rdma:ro; `cmake -G Ninja -DRAD_GPU_TARGETS=gfx1201
  -DRAD_VERBS_INCLUDE_DIR=/w/build/pp/rdma/usr/include -DRAD_WITH_FFMPEG=ON
  -DRAD_DEFAULT_HOME=/opt/radiance/share/radiance`; touch all sources first.
* `libr4d` for the kit: the same image over the qwen-port library tree (see scratch scripts).

## Results

(filled at each stop)
