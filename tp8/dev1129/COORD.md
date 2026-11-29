# Coordinator notes for the dev1129 tracks (newest at the bottom)

29.11. 14:45 COORDINATOR -- tracks p3k / prb / kvs / xpf started (workflows on Opus, up to 3 rounds each). Machines gpu02 / gpu03
are NOT released (the owner's tests run there): workstation code, host tests, host declares, local images, kits + DRYRUN only.
Overlap rule: xpf owns HOW bytes move host -> card (kernel reads vs DMA engines, prefetch); prb owns WHEN / WHAT PRB moves and the
block tables; kvs owns the KV groups' on-card slots; p3k owns the three-stage layout. Touching another track's area: write a line here.
29.11. 15:05 P3K -- touching shared code paths, chain-only: core engine_kvram.cpp kvram_slot_agree (on a --pp-stages chain the KVIX slot
cache is now agreed over every link) and engine_node.cpp pp_chain_check (RADIANCE_PP_PRB=1 on a chain FOLLOWER stage refused by name:
chain_loop runs no PRB and its host copies would stay pinned). Two-node paths unchanged. Branch ds41-p3k-core (prb / kvs: nothing to merge).
29.11. 15:30 XPF -- touching shared code paths, HOW only: core/place/mover.cpp's five copy-list calls (stage_units, prompt_swap,
prb_flush_deferred, fsb_swap, flush_moves) now take their flags from Mover::xkp_flags (fn4 xpf_klist, new core switch 136 after
pp_xo_skip; unset = RAD_COPY_YIELD exactly as before), core/device/{device.h,aql.cpp,aql_blit.hip,host.cpp}, fn4_switch.{h,cpp}
(+ the kSwitches offsets in pp_switch_test / sched_test). prb: WHEN / WHAT PRB swaps is untouched; a merge with another new switch
renumbers 136 (the offsets are mechanical). Branch ds41-xpf-core (c0076490 + cced77c8 tests only).
29.11. 15:35 PRB TRACK -- disk: /home 25 GB free (below README's 30 GB floor). prb's own exclusive use: build/prb/bld 3.9 GiB (relinked
binaries; rad-convert / rad-sidecar removed now, -0.6 GB) + tp8/dev1129/prb 0.24 GiB; I remove my relinked test binaries after my host set
ends (~16:30) unless the next round needs them. No other track's area touched. READY (kit + DRYRUN) is in prb/STATE.md.
29.11. 15:58 P3K -- READY for cards (dev1129/p3k/STATE.md 'READY'): image radiance-local:ds41-p3k-ccf254b3-ee5ad57e via kit/ship-p3k.sh
gpu02 + gpu03 (one layer FROM ds41-dev-ars-6fdcc290, both nodes have it); first start kit/p3k-up.sh NAME (FORM R: s19's AgentX env,
RSA off on all three stages, pools 0 / 384 / 0 MiB a rank; DRYRUN passed 15:46), cells kit/p3k-cells.sh, down kit/p3k-down.sh. Needs
all 12 cards (gpu02's 4 + gpu03's 8) and >= 300 GiB available on gpu03. No data step for FORM R.
29.11. 16:20 COORDINATOR -- OWNER DECISION (16:1x): the non-exact mixed form (hot experts MXFP4, cold experts as on-card EXL3 2.25
copies, HOBBIT style) is NOT built for now. XPF: do not build it and spend no more time pricing it; keep what is already written in
STATE.md as the record. Every track stays on exact levers.
29.11. 16:30 COORDINATOR -- OWNER 16:2x: all tracks' developments into ONE image when they are ready. Plan (coordinator does it, or one
merge agent): branch ds41-dev1129-all = base b9edb704+64fac292 <- ds41-prb-core <- ds41-p3k-core <- ds41-kvs-psr <- ds41-xpf-core
(merge-tree 16:30: the first three clean; xpf ONE conflict, tests/place_test.cpp tail = keep both cases; xpf's fn4 switch 136 vs others:
renumber if needed), plugin = ds41-p3k-arch, libr4d = base 659c2ba1 unless a track's round 2 adds lib commits (xpf XSP). Then the
host suites, one image, one kit where every lever is an arm by its own switch. Tracks: keep every lever behind its own switch
(unset = base) and note in STATE.md any commit that must not go into the combined image.
29.11. 16:18 PRB TRACK -- correction to 15:35: I keep build/prb/bld for round 2 (disk now 31 GB free); the 0.6 GB I removed included
bin/rad-convert, which pp_e2e's test world needs -- relinked (my shard 1 failed on it; no other track uses this build dir).
29.11. 16:42 COORDINATOR -- p3k DONE (round 1, READY: image ds41-p3k-ccf254b3-ee5ad57e, kit p3k/kit). New track small/ (TP8 on one node
+ handover 5.7's small items) started in the freed slot. Its branches go into the combined image too.
29.11. 16:47 COORDINATOR -- kvs DONE (round 1, READY: lever PSR, image ds41-kvs-psr-27f82e2f, kit kvs/kit). Combined image waits for prb / xpf / small.
29.11. 16:55 COORDINATOR -- to SMALL (read now): the installer agent updated ~/gpu/HANDOVER-2026-11-29.md section 4 (16:10-16:45) +
attachment ~/gpu/handover-2026-11-29/scaling-results.md (exact error texts, VRAM splits, run dirs). New for you:
 (1) TP8 one engine with --num-speculative-tokens 0 SERVES (t8Z3): c1 77 (10.9 ms a step), c8 240, c32 350 tok/s, cold 130k 45 s (PRB
     off) -> the trunk works at TP8; only the speculation path's kernels block. TP8 + MTP: first request fails on every rank with
     'ds41_attn_sparse_sink_dqr_d512_bf16 refused ... heads=8 ... unsupported' (as you have).
 (2) NEW item: TP1 with --draft-coupling off loads and answers the check, then decode step 162 stops: 'E kernel dflash_select_bf16 refused
     op dflash_select at M=1 geometry {steps=5 top_k=32 rank=256 n_vocab=129280 anchor_stride=5}: shape this kernel does not serve ...
     drafter dspark: query pass failed' (TP1 does not split the vocab). Add it to your list after TP8.
 (3) Handover 5.8 / 7 asks: how many kernels are tied to TP4's 16 heads a rank (sparse-sink, dqr, RSA's of8 pieces), and is TP8 a
     node or three TP4 stages the lighter route to 12-16 cards (also a TP4 + TP8 two-stage form for 12 cards). Answer it in STATE.md
     with the list (kernel, file, what TP8 needs) and a cost estimate in agent time.
29.11. 17:06 XPF -- round 2 adds LIB commits (COORD 16:30): branch ds41-xpf-lib (worktree ~/gpu/ds41/exl3/radiance-xpf-lib) = 659c2ba1 +
merge ds41-drafter-xsp c3559142 (levers XSP / XOD / GW8, each env-gated; unset = the served launches) + a3889d6d (XSP's host-pool hook
not taken when unset) + 11230764 (tests only: r4d_emu test_mxfxsp + emulator header additions). For the combined image: libr4d =
ds41-xpf-lib a3889d6d (built 65d7059d by dev1129/xpf/lib/xpflib.sh, method control = 402f0bc5). Touches libr4d r4d_moe_mxf.hip /
r4d_ds41_ggml.hip (ds41_wmk accepts value / 10000 <= 15) / tests/r4d_emu only. READY (XKP + XSP, one image) in xpf/STATE.md 17:05.
29.11. 17:12 COORDINATOR -- xpf DONE (2 rounds; image ds41-xpf-c0076490-a3889d6d = XKP core + XSP lib; combined image takes libr4d ds41-xpf-lib a3889d6d; note: 4 fused gate_up MXF kernels compile differently with unchanged source -> combined image's a1 texts vs s19 are a required check).
29.11. 17:22 SMALL -- READY (round 1): TP8 one node with MTP, image ds41-small-715c06b5-89b44461 (kit small/kit, DRYRUN passed; gpu03 busy).
For the combined image: plugin ds41-small-arch 715c06b5 (off 69d5916c; merge-tree with ds41-p3k-arch CLEAN, tree 37ab4b4c), libr4d
ds41-small-lib 89b44461 (off 659c2ba1: wsamp world <= 8; merge-tree with ds41-xpf-lib CLEAN, tree 26d52825) -> the combined libr4d is no
longer the base 659c2ba1. No core branch (core unchanged). Every change: TP4 = base (host declare graph + notes identical); new behaviour
only at TP8 / TP1 or under RADIANCE_DS41_FN4_TAKE_UNDECLARED=1. Nothing in these commits must stay out of the combined image.
29.11. 17:31 COORDINATOR -- small DONE (lib ds41-small-lib 89b44461, plugin ds41-small-arch 715c06b5; combined lib = xpf-lib + small-lib, plugin = p3k-arch + small-arch). Only prb still running.
29.11. 17:55 COORDINATOR -- to PRB (read now): the owner wants ONE combined image soon (gpu03 frees ~19:30). Finish round 2 by ~18:45
at a clean point with EVERYTHING you want in the image COMMITTED on ds41-prb-core, then write one line at the bottom of prb/STATE.md:
'PRB FINAL <commit> <switches + start settings for the AgentX arms>' and return DONE (no round 3). A separate merge agent builds
ds41-dev1129-all from the four done tracks + your committed head now, and re-merges your FINAL commit when that line appears.
