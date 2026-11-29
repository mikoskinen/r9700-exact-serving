# XPF STATE (expert host path: HOW bytes move host -> card; newest at the bottom)

29.11. 14:48 round 1 start. Read README / COORD / handover sections 4-5 / mbench. Plan: (1) zero-card ranking of host expert
traffic by path from existing logs (pair runs of handover section 2, 8C1N one-node run); (2) build the exact lever(s) for HOW
bytes move (kernel reads vs DMA engines, per-node DMA cap); (3) price CPU compute of cold experts + HOBBIT-style copies;
(4) host tests, local ctx, kit + DRYRUN. Base = ds41-pp-dev-kvix b9edb704 (64fac292 tests only), lib 659c2ba1, arch 69d5916c.
Found at once: lever SDK (RADIANCE_AQL_LIST_SDMA=0, mover lists via aql_copy_link_gated, 1 WG / 32 KiB in flight) is IN the base
(5562b3a9 is an ancestor of b9edb704); never run on cards (TESTQUEUE 794 mxNN-sdk queued 28.11., not run).

29.11. 15:10 ZERO-CARD READING so far (tools/linkcells.py over the engine's cumulative live 'link' counters, logs copied read-only to
xpf/logs/): AgentX s19 (PRB 0, the handover's best) = LEADER-bound (rank 0 working 80.7 %, waits 1.5 %; follower waits on X1 15.4 %);
leader per rank over the run: mover h2d 9.6 GB/s (heat promotions ~1.3, the prefill stager's lists ~8.1 by promotions x unit size),
priced in-place stream 19.4 GB/s (heat's miss x passes; counts staged units too, so an upper bound), d2h 0.13 GB/s. 8C1N leader
(switch cards) c32: h2d 1.78 + stream 4.40 + d2h 0.10 GB/s a rank = ~25 GB/s for the group vs the uplink's 28.5 (DMA) / 31.0 (kernel).
bw4's 'all N at once' = N x bytes / the SLOWEST card's time: by that arithmetic mbench's kernel reads give 8 x 10.74 GB / 1.689 s =
50.9 GB/s (DMA 46.1, -9 %), not 132.8 -> the handover's 'DMA collapse' compares two different sums. Like for like: 4 direct cards at
once DMA 95.7 (12:09) / 106.1 (26.11.) vs kernel 116.9 GB/s (+10..+22 %); 4 switch cards DMA 28.5 vs kernel 31.0 (+9 %).
BUILD PLAN (round 1): lever XKP = copy lists by mover PATH as the core's gated link-copy kernels (SDK's form), in process: fn4
xpf_klist (core, each node's own) bits 1 stager / 2 PRB + FSB swaps / 4 heat moves, + 8 x (W-1) = W workgroups a copy (1..16);
start env RADIANCE_XPF_KLIST; unset = base. Branch ds41-xpf-core off 64fac292, worktree ~/gpu/ds41/exl3/radiance-xpf-core, build dir
~/gpu/ds41/exl3/build/xpf/bld (reflink of build/kvix/bld), container xpf-build. lib / arch unchanged (base 659c2ba1 / 69d5916c).

29.11. 15:35 XKP code written (uncommitted in ~/gpu/ds41/exl3/radiance-xpf-core): fn4 xpf_klist (136, core, each node's own;
env RADIANCE_XPF_KLIST), device.h RAD_COPY_KERNEL / RAD_COPY_KWG, aql.cpp list kernel path per flag + width, aql_link_w.h
(W-workgroup gated link copy, emulator-testable), aql_blit.hip launcher, mover xkp_flags at the 5 list sites + stop lines (only
when set), host.cpp list-flag record for tests. Building bin/radiance in container xpf-build (incremental; log build/xpf/bld/xpf-b1.log).

29.11. 15:16 COMMITTED ds41-xpf-core c0076490 (lever XKP + RADIANCE_XPF_KPRIO; on 64fac292). Emulator test_xkpcopy 668 checks 0 FAIL
(3 mutations caught); place_test lever_xkp_* 1375 checks 0 FAIL; pp_switch_test xpf_klist case 54 checks 0 FAIL. Full host suites
running now: dev1129/xpf/host/testsxpf.sh full1 -> host/tests-full1.out (~60 min; base = tp8/kvix/host/tests-full1.out).

29.11. 15:30 (1) ZERO-CARD RANKING (tools/linkcells.py, linkwin.py over the leader's cumulative live 'link' counters; follower PRB copy
lines; logs copied read-only to xpf/logs/). Paths: h2d = the mover's copy lists (heat promotions + the prefill stager's lists + PRB /
FSB swaps; SDMA), stream = the heat engine's price of in-place kernel reads of pooled units (miss bytes x passes; counts staged units
too, so prefill windows over-count; decode windows are clean), d2h = demotions that write back (PRB 0 only).
| leader, cell | h2d GB/s a rank | stream | d2h | host bytes / step / rank | share of the step at the link rate |
|---|---|---|---|---|---|
| AgentX s19 (PRB 0), decode windows t 721-841 s (211-287 tok/s) | 4.8-5.9 | 15.2-15.5 | 0.35-0.39 | -- | 20.4-21.8 of ~29 GB/s = 70-75 % busy |
| AgentX s19, run mean (1978 s) | 9.6 (stager ~86 % of it: 587k promotions x ~4.2 MiB = 2.4 of 17.4 TiB) | 19.4 (over-counted) | 0.13 | -- | leader binds: working 80.7 %, follower waits on X1 15.4 % |
| pair mx199 (PRB 1) c32 | 4.65 | 9.8 | 0 | 250 + 530 MB of a 54 ms step | ~27 ms at 29 GB/s = ~50 % |
| 8C1N leader on the SWITCH cards (PRB 0) c32 | 1.78 | 4.40 | 0.10 | 237 + 585 + 13 MB of a 134 ms step | 108-118 ms at 7.1-7.75 GB/s a card (uplink 28.5 DMA / 31.0 kernel over 4) = 81-88 % |
| 8C1N leader cold 130k | 3.2-3.5 | 3.9-4.6 | 0 | 2.4 + 3.4 GB a 2.4k-row step | uplink-bound: 41 s vs the pair's 7.1 s (315 vs 64 GB a rank) |
| PRB swaps (pair mx199, SDMA lists) | enter 21.4 (lead) / 23.8 (fol), leave+tail fill 25.2, idle entry 25.7-26.3 GB/s a card | | | | vs DMA 4 at once 24-26.5, kernel 29.2 a card |
Decode split on the AgentX leader: in-place kernel reads ~72 %, the mover's DMA copy lists ~27 %, d2h ~2 %. Per byte, kernel vs DMA
(like for like, mbench / bw4): 4 direct cards at once +10..+22 %, 4 switch cards +9 %, one card alone ~+5 %. The handover's 'all 8 at once
DMA 46 / 50 vs kernel 132.8 GB/s' compares bw4's N x bytes / slowest-card time with mbench's sum of per-card rates: mbench by bw4's
arithmetic = 8 x 10.74 GB / 1.689 s = 50.9 GB/s (DMA 46.1 = -9 %) -> no DMA collapse established; a per-node DMA-engine cap is NOT built
(nothing to recover by it); the premise is checked by the bench below (per-card times all at once).
Prize bound for HOW on the copy lists (lever XKP): their ~27 % of decode link bytes x 9-22 % faster bytes <= 2.5-6 % of link time, plus
SDMA's interference on VRAM-bound kernels (DMT: ~0.8 % a GB/s of concurrent SDMA -> ~4-5 % at the AgentX leader's 5-6 GB/s; beside kernel
copies -1..-3 %, SDK row) -> A AgentX c32 +2..+6 % IF the kernel copies keep their link share beside compute (the 1-WG form moved only
1.7-1.8 GB/s beside drafter passes, SDK row r285b: hence W workgroups and KPRIO); PRB swaps (PRB-on forms) -10..-20 % copy time.
Prediction / prefetch for bigger passes: NOT built -- passes > 1024 tokens already stage every pooled unit up to 3 layers ahead (a 1.1k-row
body touches ~100 % of a layer's experts: nothing to predict, PRACTICE-4 section 0); decode prefetch closed (LEVERS 338 / 467 / XPZ 1532).
The dominant term (in-place reads, ~72 %) is bytes x the link, not the copy mechanism: lever XSP (LEVERS 1533, libr4d in-launch staging of
pooled units, -24..-36 % a routed layer chain on one card) failed on the pair only by a side effect (the drafter's >= 33-token MXF calls
got launch A + B: 102-117 KB kernel args could not be placed; leader OOM) -> round-2 candidate: XSP on the base lib, FOLLOWER-only first
(no drafter there; zero-build arm FOLX in its row), then the leader with the drafter's calls excluded.

29.11. 15:30 (3) PRICES (no build):
(i) CPU computes cold experts, exact: needs a bit model of gfx1201's fp8 WMMA sum + the MXF kernel's per-128-K fold order (MCL built the
f16 one for EXL3, LEVERS 271: byte for byte, but at int64 speed, 43.2 ms a unit a thread); an MXFP4 fit = new work (~4-8 h like MCL G0).
Load: the AgentX / c32 leader reads ~120 pooled units a rank a step (530-585 MB / 4.36 MiB) = ~480 unit-reads a node a step of 54-134 ms;
even at 10 ms a unit a core (4x faster than MCL) 16 Zen 2 cores need ~300 ms a step = 2-6x the step; a 1.1k-row body ~1.4 TFLOP a node
(PRACTICE-4 row 6) vs ~1.5 TFLOP/s fp32 AVX2 peak -> >= 1 s vs ~0.3 s. On gpu03 one EPYC 7282 also runs both stages' host threads.
LOSES 2-10x; MCL's revisit rule stands (>= 32-64-core host). Not proposed.
(ii) HOBBIT-style cold experts at EXL3 2.25 bpw on card, hot MXFP4 (NOT exact = a new reference; the owner decides): 0.51x a unit's bytes ->
all experts on the pair's cards with ~43 % MXFP4 + ~57 % 2.25 (0.43 + 0.57 x 0.51 = 0.72 = today's expert budget, PRACTICE-4 row 7); then
the AgentX leader's ~20 GB/s a rank of expert link traffic goes to ~0 (decode toward the all-resident rate); in the three-stage form (384 GB)
MXFP4 nearly fits whole, so it pays only for the pair / 8C1N. Must be a STATIC split (route counts at load) to stay deterministic +
batch-invariant (rule B vs its own reference); a residency-driven precision is not. Build ~10-16 agent h (per-unit format table, a mixed
MXF + EXL3 trellis routed layer with a fixed fold order, ~80 GB of 2.25 cold units, KL / MRCR gates). Quality evidence against: MRCR EXL3
2.25 0.325 vs MXFP4 0.489 (LEVERS:517; cold-only would sit between).

29.11. 15:35 READY (cards, after the release; kit dev1129/xpf/kit/, DRYRUN OK -> kit/dryrun-xkp.out; md5s: ship-xkp.sh 44aaff3b,
fill-imgid.sh 495dabd6, arms-xkp.txt de9f7aca, env-xkp-agx-gpu02.sh 9a8ba219 / -gpu03 6aabc90b, env-xkp-agx-kp-gpu02.sh 10c235fe /
-gpu03 a8ed79f0, run-xkpbench.sh see below, ctx bin f7b4b9e6; local image = ctx/ (FROM radiance-local:ds41-dev-kvix-b9edb704 + bin;
the base image is not on the workstation, so the image is built on each node by ship-xkp.sh, one 17.7 MB layer)):
 1. BENCH first, read-only, ~3 card min a node: `bash ~/gpu/ds41/tp8/dev1129/xpf/kit/run-xkpbench.sh gpu03`, then `... gpu02`
    (bench/xkpbench 9ba9a362 run in the base image; output bench/NODE-<group>.txt). Reads, per card, every card of the group at once:
    SDMA vs XKP's kernel at W 1 / 4 / 16 (H2D + D2H) on gpu03 all 8 / direct 4 / switch 4 and gpu02's 4 -- settles the 'DMA collapse'
    premise (sum of per-card rates vs bw4's slowest-card figure) and picks W; then one card's VRAM-bound kernel beside dma / kern 1 /
    kern 4 / kern 4 at high priority (its slowdown + the copy's GB/s there) = XKP's oracle. RULE: if no kern W reaches dma's per-card
    rate in a group at <= dma's slowdown of the compute kernel, XKP's AgentX start is not run (DROP on its own quantity).
 2. SHIP: `cd ~/gpu/ds41/tp8/dev1129/xpf/kit && bash ship-xkp.sh gpu02 && bash ship-xkp.sh gpu03 && bash fill-imgid.sh gpu02 &&
    bash fill-imgid.sh gpu03 && bash dryrun-xkp.sh` (readback: bin f7b4b9e6, libr4d 402f0bc5, deepseek41.so 0ac1b995).
 3. ONE held AgentX c32 start on the handover's s19 form (PRB 0) exactly as s19-prb0 ran (the installer's tp8-s4 harness), with
    env-xkp-agx-<node>.sh in place of env-s19-prb0.sh on each node (= s19 + the XKP image + SET_SWITCHES xpf_klist 0). Exactness first:
    a1 at xpf_klist 0 (SELFREF), POST {"xpf_klist":31}, a1x + loadid32 -> 20 / 20 IDENTICAL expected; then in-process arms
    (arms-xkp.txt, agx-arms.sh protocol: POST + read back + /reset_prefix_cache, 10 min each): r 0 / s1 1 (stager lists as 1-WG kernels =
    SDK's form there only) / s1w4 25 / a7w4 31 (all paths, W 4) / r2 0. Read per arm: client tok/s; the leader's lane-step p50 ms
    (RADIANCE_LOG_STEPS is in ENVSET) and node-idle working %; the stop lines 'lever XKP ... as link-copy kernels' (lists / GiB by
    path) and 'prefill stager (lever XKP's reading)' (staged GiB, overflow). KEEP: >= +5 % vs the r / r2 mean with exact identity;
    under 5 %: PARKED with the step p50 before / after. ~60 min.
 4. Only if 3 is within noise and the bench's 'beside' line improved with priority: one start with env-xkp-agx-kp-<node>.sh
    (RADIANCE_XPF_KPRIO=1), arms r 0 / a7w4 31.
 Not READY (no kit): 8C1N with XKP (p3's kit8c1n runs the advns image; adapting it = p3k / coordinator) -- the bench's switch-group
 lines price it first.

29.11. 15:35 NEXT (round 2, workstation): (a) XSP on the base lib -- `git merge-tree` of ds41-drafter-xsp onto ds41-pp-dev-lib-kvix
659c2ba1 is CLEAN (tree a163df12; the base never touched r4d_moe_mxf.hip / r4d_ds41_ggml.hip since the merge base d14b8f88), so the
measured kernel code (47 / 47 one-card cells identical, LEVERS 1533) ports as is. Its pair loss (mx205-xsp2: drafter passes 'cannot be
recorded: 102-117 KB of kernel arguments could not be placed in VRAM') is a leader VRAM-margin / kernarg question, not the staging:
under RADIANCE_DS41_DSPARK_WIL=1 (s19's PPENV) the drafter's routed calls are moe_gemm_mxil (rad_block_moe_fp8.h expert_ggml_op), not
r4d_moe_mxf -- so the extra launch B + XspArgs of every trunk MXF call grow the recorded tapes' kernel arguments; round 2 reads where those
args live (aql.cpp kernarg ring / tape copies) and sizes them, then builds lib = 659c2ba1 + XSP (+ a smaller XspArgs if that is the
term), r4d_emu coverage of mxf_gemm_kernel_xsp needs the emulator's raw_buffer_load_b128 / b32 / b8 + make_buffer_rsrc + rcpf (absent
today). (b) After the bench reads: pick W (and whether KPRIO), possibly a per-path default; nothing else of XKP needs the workstation.
  (a) read 15:37: a recorded pass's kernel arguments are ONE VRAM allocation a tape (aql.cpp:2905-2933, hsa_amd_memory_pool_allocate on
  d.vram unless the device's host_kargs puts them in pinned host memory); XSP's launch A + B with MxfArgs + XspArgs on every trunk MXF call
  grows each tape, and the leader's least free VRAM is 50-76 MiB (8C1N / s19 logs), so the failure is the tapes' VRAM, sized in round 2
  (XspArgs bytes x MXF calls a pass x tapes held vs the margin; or the host_kargs form for tapes).

29.11. 16:34 END OF ROUND 1 (clean point). HOST SUITES ds41-xpf-core cced77c8 (host/tests-full1.out) vs base kvix (tp8/kvix/host/
tests-full1.out), FAIL lines: pp_e2e-0 / -1 / -2 0 / 0 / 0 (base 0 / 19 / 4, all passing on its rerun: load), engine_e2e 0 (0),
place_test 11 (11, the same 11 case lines: file-stager cases), mem_test 47 (47), build_test 2 (2), kvram / kv_window / advance /
device 0 (0), pp_switch_test 0 (0; 8504 checks, +1 case), sched_test 0 after cced77c8 (full1 had 1: the kSchedLaneRoom + 32 offset,
fixed; rerun 160263 checks 0 FAIL), runtime_test 0 alone (full1's 1 = the_miss_log_classes... spin limit under load ~30; 3 / 3 alone
and the whole suite alone 346334 checks 0 FAIL). r4d_emu test_xkpcopy 668 checks 0 FAIL. Host declares = base (graph af964c7c /
1ccef84b, sorted logs f690d627 / b6404396, VRAM trace 8028 MiB free a card +0, unset and xpf_klist 31 + KPRIO). READY above (15:35).
Disk: workstation 31 GB free after freeing 7 relinkable test binaries of build/xpf/bld (5.1 GiB exclusive before); container xpf-build
(sleep) kept for round 2; scratch mutation trees in the session scratchpad only.

29.11. 16:38 ROUND 2 start. Plan: lever XSP on the base lib (lib branch ds41-xpf-lib = 659c2ba1 + merge ds41-drafter-xsp c3559142,
merge-tree clean), size the recorded tapes' kernel arguments with XSP on (the mx205-xsp2 leader failure), a fix for that term,
r4d_emu coverage of the XSP kernel, host suites, one local image (lib + XKP core), kit + DRYRUN. COORD 16:20 / 16:30 read: no HOBBIT
pricing; combined image later -> lib commits of this round listed here for the merge.
29.11. 16:43 lib branch ds41-xpf-lib (worktree ~/gpu/ds41/exl3/radiance-xpf-lib): c66cdfe3 = merge ds41-drafter-xsp c3559142 onto 659c2ba1
(clean; brings XSP + XOD + GW8, each env-gated: R4D_MXF_XSP / R4D_MXF_XOD / R4D_MXF_GW8 unset = the served launches) + the hook edit
below. Building: lib/xpflib.sh control (method check vs 402f0bc5) then xsp (logs lib/build-*.log), reflink build/xpf/bld-lib.
29.11. 16:53 XSP host coverage DONE: lib a3889d6d (hook: R4D_MXF_XSP unset = rad_host_pool_ranges NOT taken (-1), so the core's
'host pools ... named to N of M ranks' line is the base lib's) + tests-only commit (r4d_emu test_mxfxsp + the emulator's raw buffer
loads / make_buffer_rsrc / rcpf / __shfl_up / hipMemcpy). r4d_emu test_mxfxsp (tools/emu-xsp.sh, host/emu-xsp-full.out): XSP unset 48 /
S 8 XB 8 335 / S 2 XB 3 184 / S 1 XB 1 131 / S 8 with the 8-bit d plane (R4D_MXF_D3=0) 335 checks, 0 FAIL (8 cases: decode + prefill
forms, 0 / 3 / 4 / 12 pooled incl. a rowless one and a resident d plane, a 72-row expert = 2 items, a slot too small for gate_up, the row
gate at 32 tokens, the decode form's edge TR 96; slots poisoned before every XSP call; XSP twice identical). Mutations (tools/mut-xsp.py,
host/emu-xsp-mut.out) caught 4 / 4: copy tail lost 117 FAIL, planned-in-A one more 2, d plane not copied 64, rowless candidate 17.
Lib method check: lib/xpflib.sh control (659c2ba1, the two XSP units recompiled too) = 402f0bc5 byte for byte, both units = o-dq64's.

29.11. 16:59 XSP ON THE KVIX LIB -- BUILT + HOST-TESTED (round 2). Lib branch ds41-xpf-lib: c66cdfe3 (merge ds41-drafter-xsp c3559142 onto
659c2ba1: levers XSP / XOD / GW8, each env-gated, unset = the served launches) + a3889d6d (rad_host_pool_ranges NOT taken when
R4D_MXF_XSP is unset) + 11230764 (tests only: r4d_emu test_mxfxsp + emulator builtins). lib 65d7059d (lib/xpflib.sh xsp; the method's
control build of 659c2ba1 = the served 402f0bc5 byte for byte). FOR THE COMBINED IMAGE (COORD 16:30): libr4d = ds41-xpf-lib a3889d6d
(11230764 is tests only and may go too); nothing of it changes the served launches with R4D_MXF_XSP / _XOD / _GW8 unset.
HOST: r4d_emu test_mxfxsp 1033 checks over 5 env sets, 0 FAIL; mutations 4 / 4 caught (16:53 line). Host declares with lib 65d7059d +
core c0076490 (host/hostdg.log 'xsp-*'): graph lead af964c7c / fol 1ccef84b with R4D_MXF_XSP unset AND =8 (= base and round 1), error
logs = round 1's line for line except the gbnf build-time line (37-56 ms); the declare stops before bringup's host-pool hook, so XSP's
VRAM never shows there (it is outside the budget by design: see sizing). Core suites not re-run: core unchanged since cced77c8 (16:34).
SIZING (the mx205-xsp2 leader refusals, read 16:50): (a) XSP touches ONLY trunk MXF calls -- deepseek41.cpp:6381 'MXF ENGINE: the trunk
only', and s19's RADIANCE_DS41_DSPARK_WIL=1 declares the drafter's routed experts as moe_gemm_mxil (r4d_rows.cpp, never mxf_launch4);
mx205's 447 refused blocks were the DRAFTER's own tapes (102-117 KB) failing at the leader cards' floor, not grown by XSP. (b) Kernel
argument blocks (code-object .kernarg_segment_size, o-xsp/r4d_moe_mxf.hip.o): served mxf_gemm_kernel 192 B; XSP launch A
mxf_gemm_kernel_xsp 584 B (328 + 256 implicit), launch B _xspb 328 B -> tape blocks 64-aligned 192 -> 640 + 384 = +832 B a call >= 33
tokens; a leader trunk pass <= 40 MXF calls (20 layers x gate_up + down) = +33 KB a tape; tape LRU 96 a rank (s19 'leader node tapes':
cap 96, 0 refused) -> <= 3.2 MiB a card. (c) Slots 8 x 3328 KiB = 26.0 MiB + stab 8 KiB + plan 512 B a card, hipMalloc'd at the
bringup hook AFTER the slab carve (outside the budget). Total <= 29.3 MiB a card; s19's least free over the run: leader cards 75 / 103 /
103 / 132 MiB, follower 119 / 125 / 135 / 123 MiB (both nodes --gpu-headroom-mib 256) -> the XSP start runs --gpu-headroom-mib 288 on
BOTH nodes (+32 MiB out of the slab = ~7 units of 4.36 MiB a card). The leader's floor is not visible in sysfs (DRAFTER r288: refusals
at >= 187 MiB sysfs free in mx205): the arm reading carries the tapes' 'refused' count as a validity gate.

29.11. 17:00 READY (round 2 -- the LEVERS row XPF1129-XSPK and COORD 17:06 call it "READY 17:05"; SUPERSEDES the 15:35 READY's steps 2-4: one combined image for XKP and XSP; round 1's kit files are kept
in kit/r1/). Image radiance-local:ds41-xpf-c0076490-a3889d6d = ONE layer FROM ds41-dev-kvix-b9edb704 from ctx/ (bin f7b4b9e6 = XKP core
c0076490, libr4d 65d7059d = ds41-xpf-lib a3889d6d, deepseek41.so the base's 0ac1b995). Kit dev1129/xpf/kit/, DRYRUN OK (kit/dryrun-xpf.out).
md5: ship-xpf.sh 804a94f9, fill-imgid.sh 1bb64742, arms-xkp.txt de9f7aca, arms-xsp.txt 6927fa36, env-xkp-agx-gpu02.sh abba0b35 / -gpu03
12fe4e0c, env-xkp-agx-kp-gpu02.sh 9ab4d1aa / -gpu03 16200688, env-xsp-agx-gpu02.sh 26ac54dc / -gpu03 dfc4b68e, run-xkpbench.sh and
bench/xkpbench 9ba9a362 unchanged.
 1. XKP BENCH first, read-only (~3 card min a node), unchanged: `bash ~/gpu/ds41/tp8/dev1129/xpf/kit/run-xkpbench.sh gpu03`, then gpu02.
 2. SHIP: `cd ~/gpu/ds41/tp8/dev1129/xpf/kit && bash ship-xpf.sh gpu02 && bash ship-xpf.sh gpu03 && bash fill-imgid.sh gpu02 &&
    bash fill-imgid.sh gpu03 && bash dryrun-xpf.sh` (readback: bin f7b4b9e6, libr4d 65d7059d, deepseek41.so 0ac1b995; 17.7 + ~200 MB).
 3. XKP start = the 15:35 READY's step 3 word for word with env-xkp-agx-<node>.sh (same form; only the image tag changed: R4D_MXF_XSP
    unset = the base lib's launches), arms-xkp.txt, ~60 min. 4. KPRIO conditional as 15:35's step 4.
 5. XSP start, ONE held AgentX c32 start on the s19 form with env-xsp-agx-<node>.sh in place of env-s19-prb0.sh on each node (= s19 +
    the image + xpf_klist 0 + ds41_wmk 80019 (XSP off at start) + PPENV R4D_MXF_XSP=8 on both nodes + --gpu-headroom-mib 288 on both).
    At start read: 8 lines 'libr4d: lever XSP: card N (the core's host-pool hook) stages the first 8 pooled live units ... slots 8 x
    3.25 MiB = 26.0 MiB' (4 a node; 'the card refused' = that card served: say so), the settle 'room' lines vs s19's (both nodes 256).
    Exactness: a1 at 80019 (SELFREF), POST {"ds41_wmk":19}, read back, a1x + loadid32 -> 20 / 20 IDENTICAL expected (rule A: the same
    served block on the same bytes; r4d_emu byte-identical in every case). Then in-process arms (arms-xsp.txt, agx-arms.sh protocol: POST
    + read back + /reset_prefix_cache, 10 min each): r 80019 / x 19 / r2 80019 / x2 19. Read per arm: client tok/s; the leader's
    lane-step p50 ms + node-idle working %; 'leader node tapes ... N refused' (VALIDITY GATE: > 0 in an x arm = the leader cards' floor
    hit, the arm is a DEFECT reading, not XSP's speed) and 'drafter pass ... cannot be recorded' lines; least free a card (NODE_IDLE)
    per node. KEEP: x / x2 mean >= +5 % vs the r / r2 mean, exact identity, 0 refused; under +5 %: PARKED with the step p50 before /
    after; r vs s19's own numbers = the price of 32 MiB less slab a card (reference, no re-run). ~55 min.
 Not READY: XSP on 8C1N / the three-stage form (p3k's kits run their own images; the combined image carries the lib).

29.11. 17:02 CHECKS after this READY. (1) Emulator header regression (tools/emu-compile-all.sh, -fsyntax-only of every r4d_emu unit +
test of tests/CMakeLists.txt): XSP tree 74 ok / 2 not (r4d_ds41_walk.hip unit, test ds41arc), base 659c2ba1 72 ok / 4 not (the same two
+ r4d_moe_mxfp4.hip and the new mxfxsp absent) -> the additions break nothing; they make r4d_moe_mxfp4.hip compile again (lever MXJ
26.11. uses __shfl_up). Its test r4d_emu_moemx then RUNS and fails 32 / 47 (kernel-name expectations stale since MXJ, e.g. 'ran
moe_mxfp4_p64_kernel<BM, BN, SK, CT, false, C> want <BM, BN, SK, 1, false>', + words): PRE-EXISTING (it could not build on the base),
outside XSP, not touched -- an item for whoever owns MXJ / the drafter MXFP4 unit. (2) Served MXF kernels' ISA, o-control (659c2ba1) vs
o-xsp: 11 of 15 functions identical; the 4 fused gate_up instances differ (8062 = 8062 and 8011 = 8011 instructions, 14071 -> 14241 and
14064 -> 14236): the source is the same by construction (RBI / XSPC compile out, r0 = r0w), so this is code generation in a larger
unit, not arithmetic; card evidence on the same merged MXF code: mx205-xsp2 a1x 20 / 20 with texts = mx199-xpz's. Zero-cost card check
added to step 3: the XKP start's a1 texts vs s19-prb0's a1 texts (base image) -> identical expected (the harness's a1 output files).
(3) Step 5 reading + : the share of the leader's lane steps with >= 33 decode rows (RADIANCE_LOG_STEPS in ENVSET) -- XSP takes only
calls of >= R4D_MXF_XSP_ROWS (33) tokens; c32's 4 lanes give ~8-16 sequences x (1 + draft) rows a verify pass, so part of the decode
passes may sit below the gate (17-32 tokens never measured on one card: no lower gate shipped).

29.11. 17:04 END OF ROUND 2 (clean point; track's workstation work DONE: XKP + XSP READY for cards, READY 17:00 above). Commits: core
ds41-xpf-core c0076490 + cced77c8 (round 1, unchanged); lib ds41-xpf-lib c66cdfe3 (merge) + a3889d6d + 11230764 (tests). Nothing of either
branch must stay out of the combined image (every lever env / fn4 gated, unset = base). Open for after the cards: XKP's W / KPRIO by the
bench; XSP's gate below 33 tokens (needs a one-card measurement); the leader cards' invisible VRAM floor (DRAFTER r288) is the XSP start's
main risk (gate: tapes 'refused' = 0). Container xpf-build removed; build dirs build/xpf/bld (core), build/xpf/bld-lib (lib, reflink),
build/xpf/remu-lib (3.7 MB) kept for the merge; workstation 33 GB free.
