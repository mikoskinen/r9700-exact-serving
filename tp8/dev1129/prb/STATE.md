# prb track STATE (newest at the bottom)

29.11. ~14:55 round 1 start (wf PRB dev agent). Read README / COORD / handover 2, 5.2, 5.7 / LEVERS PLG, NBT, SBT (vram-audit/B/RESULT.md) /
loop COORD 28.11. 12:49-13:41 (DECODE r147: PLG READY on ds41-pp-dev-advns 4f712793 + a6d681b7 over 96d4a80a, never run on cards) / QUEUE D203 D204.
Copied (read-only scp) s16 / s18 / s19 / s20 / s21 / s24 engine logs (leader + follower) to prb/logs/. Step 1 = zero-card read of PRB's eviction cost.

29.11. ~14:58 (clock misread fixed 15:32: every stamp in this file is now the wall clock) ZERO-CARD READ DONE (tools/prbcost.py over prb/logs/<run>/gpu02 leader logs; 20-min AgentX window by run >= 8):
| run | PRB ENTERs / held % of time | resident mean (held / out) | decode_tps mean (held / out) | at run >= 25: decode_tps held / out |
| s16 PRB on + sub-levers, BT 1M | 155 / 53 % | 41.4 % (40.0 / 42.9); vram units 5057 -> 1160 of 8064 by +28 min | 82 (42 / 127) | 77 / 62 |
| s18 PRB on, pp_prb_x 0 | 117 / 61 % | 51.4 % (50.2 / 53.3); 5057 -> 2194, back to 4950 when held fell | 115 (56 / 207) | 102 / 190 |
| s24 PRB rows >= 131072, BT 256k | 70 / 44 % | 59.4 % (57.2 / 61.1) | 126 (44 / 190) | 88 / 179 |
| s19 PRB 0, BT 1M | 0 / 0 | 60.4 % flat (4870-5150 units) | 164 | 219 |
| s21 (= s19 repeat) | 0 / 0 | 59.8 % | 148 | 202 |
| s20 s19 + KVRAM slots 6.3M (-1.85 GiB experts) | 0 / 0 | 54.9 % | 127 (-23 % vs s19) | 193 |
Reading: while PRB holds, decode_tps is 23-50 % of the PRB-out level at the same run count (held 42-102 vs out 127-207); and under
continuous episodes the slab DRAINS (s16: vram units 63 % -> 14 %, s18 -> 27 %) because heat swaps are held while PRB holds, so the
slots the arena recalls / episodes leave stay empty. PRB off (s19) keeps residency flat at ~60 %. => (a) on AgentX c32 can at best
equal s19 (PRB never pays under >= 25 running: s24's large-prompt-only PRB still -37 % client); its value = PRB's cold cells (16k /
64k / 131k) in the SAME config as AgentX. PLG (DECODE r147, never run) is that gate -> port first.
(c) STEP_BT_TOKENS: 1M costs 0.68 GiB a card of experts (step staging 950.9 MiB vs ~117 MiB at 131072; s19 19.95 vs s5b 20.70 GiB
experts); s20's slope (-1.85 GiB = -5.5 pts resident, -23 % decode_tps) prices +0.68 GiB at ~+2 pts resident / ~+8 % decode_tps.
The 131072 refusals are a LIVELOCK DEFECT in SBT's bt_trim (s4 / s5b / s8 / cl2): a BG lane (8 rows) plans 2 FIXED rows (lent pieces
with a snapshot restore / write: never held) beside a ~690k row, 2 x 354304 > 593920 entries, build() refuses, the same plan
comes back ~600 times a second for the rest of the run (s5b lane 2 from 23:18:48 to the stop; s4 / cl2 BOTH BG lanes) -- fixable.
(b) host copies: 77.63 GiB pinned a leader node with PRB=1 (19.3-19.4 GiB a rank, 2 trunk classes x 7680 units); 0 with PRB=0.
Prize ranking for AgentX c32: c (+~8 % on the s19 form, both nodes) > a (= s19 on AgentX + PRB's colds in one config) > b (0 on the
pair at PRB=0; enabler for one-node forms / PLG's PRB=1 host RAM).
~15:00 branch ds41-prb-core = 64fac292 + PLG cherry-picked clean (868e82e1 + e7752c94); worktree ~/gpu/ds41/exl3/radiance-prb-core
(mtimes from radiance-pp-dev-kvix), build ~/gpu/ds41/exl3/build/prb/bld (reflink of build/kvix/bld), scripts prb/build/{nj,rt,suites}.sh.
Next: build bin/radiance + tests; lever SBF (SBT livelock fix) in sched; host tests; image; kit.

29.11. ~15:03 lever SBF (the SBT livelock fix) written: Scheduler::bt_trim -- when the FIXED rows alone are past the rule, only own fixed
rows stay fixed; fixed LENT pieces (snapshot write / restore) are kept longest-held first while they fit (the first always), the rest
go back to their inbox as a failed build's (lane_return_piece). Unreached while the fixed rows fit (= SBT word for word); inert with
RADIANCE_STEP_BT_TOKENS unset. Test hook Scheduler::bt_trim_for_test + sched_test lanes_sbf_* (34 checks: ok with the fix; FAIL on
the control build without it). Next: rebuild, host suites in background, then PRB-host-copy (b) design / kit.

29.11. ~15:09 committed ds41-prb-core 602536e3 (= 64fac292 + PLG 868e82e1 / e7752c94 cherry-picked + SBF 602536e3). Host so far (t1):
sched 160,324 / 408 0 FAIL (base KVIX tip: 160,091-160,290 / 407 + my case), place = the 11 known base lines (same names as advns
tip2), pp_switch 8,493 / 43, kvram 2,967 / 18, config 2,928 / 71, kv_window / advance / device 0 FAIL, pp_e2e d203 (PLG) 44 / 1 ok;
engine_e2e / runtime / pp_e2e 3 shards running (prb/out/tests/t1-summary.txt). Host declares (prb/host/hostdg.log, image
ds41-pt-pwd-rsa-63cf3c3d + my bin + KVIX's so 0ac1b995 / libr4d 402f0bc5): unset lead af964c7c / fol 1ccef84b = KVIX's base.
(c) VRAM a card (M, the card logs' budget lines): leader step staging 950.89 MiB at BT 1M / 352.43 at 262144 / 250.43 at 131072,
experts 19.95 / 20.59 / 20.70 GiB (s19 / s24 / s5b); follower 817.15 / 218.69 MiB, experts 20.47 / 21.11 GiB (s19 / s24).
(b) NOT built this round (design below in the round-end entry). Next: image ctx + ship + kit (start P: PRB=1 + PLG; start C: s19 + SBT 131072 + SBF).

29.11. ~15:22 ROUND 1 STATE ENTRY (tests still finishing: prb/out/tests/t1-summary.txt, t1b-summary.txt, t2-summary.txt)
BUILT: ds41-prb-core bba32409 (worktree ~/gpu/ds41/exl3/radiance-prb-core, build ~/gpu/ds41/exl3/build/prb/bld) = KVIX 64fac292
  + PLG cherry-picked (868e82e1 / e7752c94) + lever SBF 602536e3 (SBT livelock fix in Scheduler::bt_trim) + bba32409 (SBT / SBF stop line a lane).
IMAGE (ctx, built on each node by the ship): radiance-local:ds41-prb-bba32409 = ONE layer FROM ds41-dev-ars-6fdcc290 (441 layers on gpu02
  as the KVIX image): ctx ~/gpu/ds41/tp8/dev1129/prb/ctx = bin/radiance 0c9c552c (stripped --strip-unneeded; method check: build/kvix/bld's
  bin stripped = 9af60f7f = the KVIX image's) + KVIX's libr4d 402f0bc5 / deepseek41.so 0ac1b995 + prb-PROVENANCE.txt. No local docker image:
  the base ars-6fdcc290 is not on the workstation (both nodes have it; gpu02 7.2 GB free, the layer ~220 MB).
HOST DECLARES (prb/host/hostdg.log; image ds41-pt-pwd-rsa-63cf3c3d + bin 0c9c552c + KVIX so / lib): unset lead af964c7c / fol 1ccef84b
  = KVIX's; set (RADIANCE_PP_PRB_X=1163892603 + RADIANCE_STEP_BT_TOKENS=131072) the same graphs (placement / scheduling only).
HOST MEMORY (M, run.log 'memory healthy' at HEALTHY, leader node): PRB=1 used 452.2 GB / available 84.0 GB (s16; s24 450.7 / 85.4) vs
  PRB=0 310.0 / 226.1 GB (s19) = +132.4 GiB with PRB on; keep pools: leader 19.30-19.43 GiB a rank (77.6 GiB), follower 20.39-20.55 GiB
  a rank (82.0 GiB). => start P leaves the leader ~84 GB available (the kits' 40 GiB MemAvailable stop rule holds).
READY FOR CARDS (kit ~/gpu/ds41/tp8/dev1129/prb/kit; md5 prbagx.sh 13c601d1, ship-prb.sh f68a2a92, env gpu02 / gpu03: P 965fdaa9 /
  21ea6740, C b2f48dc3 / a74196cf, C2 95cea9c2 / c39972a4; DRYRUN=1 passed for P / C / C2 at ~15:20, read-only node facts):
  0. bash kit/ship-prb.sh gpu02 ; bash kit/ship-prb.sh gpu03   (expect bin 0c9c552c, libr4d 402f0bc5, deepseek41.so 0ac1b995)
  1. NODEDRY=1 DRYRUN=1 kit/prbagx.sh mxprbP P   (mx4-lq-run.sh DRYRUN on both nodes, env inline, no writes)
  2. INSTALL=1 kit/prbagx.sh mxprbP P   = s16's env (RADIANCE_PP_PRB=1, BT 1M) + PLG; arms gl (pp_prb_x 1163892603 = 23041915 + PLG K 1
     + PLG-L) then g (90150779 = K 1), 20 min each, after run1.sh's four posts (ref/s19-prb0-run1-posts.txt, read from s19's leader log).
     Vs s19 / s21 (PRB 0): 206.5 / 189.1 out tok/s, 473 / 456 req. Own quantity: the 'lever PLG' lines (refusals), prbcost.py's PRB held
     % (s16 53 %, s18 61 %), residency mean (s19 60.4 %), decode_tps at run >= 25 (s19 219).
  3. INSTALL=1 kit/prbagx.sh mxprbC C   = s19's env + RADIANCE_STEP_BT_TOKENS=131072 (+ SBF), arm c 20 min. Vs s19 206.5 / 473.
     Own quantity: 'experts' budget line (expect ~20.70 vs 19.95 GiB a leader card), 'step is refused' = 0, 'lever SBT at the stop'
     (trims / rows held / SBF holds a lane). C2 = the same at 262144 (expect ~20.59 GiB) if C's trims are high.
  Cards ~2 h for P (start ~10 min + 2 x ~30 min with each arm's warm-up) + ~45 min for C. No PRB-on reference arm first on purpose
  (an unbounded PRB arm drains the slab, s16: 63 % -> 14 %, and would poison the arms after it); s19 / s21 are the reference (no re-run).
NOT BUILT: (b) PHK (DESIGN, LEVERS PRB1129-PHK): the Mover already drops kept units copylessly and demotes unkept ones with D2H through
  pool_slot_for (free slot, else a donor's host copy); a mixed tkeep class would erode the tail's keep copies through donor_slot unless
  body-layer promotions FREE their slot (classic) and only PRB's own swap-ins keep theirs until LEAVE -- that rule + its place_test
  cases is next round's build. (c) BTL (dynamic lend of the tables' tail, LEVERS PRB1129-BTL): only if start C's stop lines show a real
  trim cost; SBT + SBF is the zero-risk form of (c) now.
OPEN: the handover's client run1.sh lives on xmg (not reachable from here: no host entry); the kit uses this workstation's
  ~/gpu/agentx/run-agentx.sh (harness 1.0.14, same settings as lq350 / agx-arms.sh: thinking high, WARMUP_PER_LANE=1, DATASET=full).
NEXT ROUND: PHK build + host tests; read P / C when the cards are released (coordinator).

29.11. ~15:27 extra in round 1: lever PHK being built (uncommitted WIP in ds41-prb-core: mover.h / mover.cpp / engine_bringup.cpp +
place_test lever_phk_*): RADIANCE_PP_PRB_KEEP_FROM=L -> MoverConfig::trunk_keep_from; bring-up gives host copies only to resident
trunk units of layers >= L; promote_to frees a classic (layer < L) unit's pool slot; prompt_swap's swap-ins keep theirs (copyless leave);
a classic heat demotion takes a free slot (D2H) or is refused (starved_pool); donor_slot only takes KV-lent units' copies (no erosion).
engine_e2e with RADIANCE_STEP_BT_TOKENS=512 + RADIANCE_PP_PRB_X=1163892603: 2,238 / 67 0 FAIL (the stand-in caps nothing: inert).

29.11. 15:34 READY (supersedes the ~15:22 entry's image / md5s; the rest of that entry stands)
ds41-prb-core d0847b9b = 64fac292 + PLG (868e82e1 / e7752c94) + SBF (602536e3, stop line bba32409) + PHK (d0847b9b). Clean tree.
IMAGE radiance-local:ds41-prb-d0847b9b (ctx prb/ctx: bin/radiance 895203e2 stripped from build/prb/bld, libr4d 402f0bc5, deepseek41.so
  0ac1b995, prb-PROVENANCE 4e8ca90c; host code only, 0 .hip objects rebuilt). Ship: bash kit/ship-prb.sh gpu02 ; bash kit/ship-prb.sh gpu03.
HOST: sched 160,324 / 408 0 FAIL; place = the 11 known base lines (168 ok cases = 166 base + PLG's + PHK's; lever_phk_* 416 checks);
  pp_switch 8,493 / 43; kvram 2,967 / 18; config 2,928 / 71; kv_window / advance / device / runtime 0 FAIL; engine_e2e 2,238 / 67 0 FAIL
  unset and with RADIANCE_STEP_BT_TOKENS=512 + RADIANCE_PP_PRB_X=1163892603 (inert in the stand-in); pp_e2e d203 44 / 1; pp_e2e shards
  0 / 1 / 2 running (shard 2 has 3 FAIL lines in d154_fsa: 'no leader connected within 60 s' while two shards + other tracks load the
  box -- the memory-pressure flake DECODE r147 saw; re-run alone at the end). DECLARES af964c7c / 1ccef84b unset and set
  (PRB_X 1163892603 + STEP_BT 131072 + KEEP_FROM 20).
KIT prb/kit (tar of kit + ctx md5 4bcb669e): prbagx.sh 3e36e1c7 (RUN P|PB|C|C2; DRYRUN=1 / NODEDRY=1 / INSTALL=1), ship-prb.sh ac87f97c,
  readprb.sh 902cfa69 (the read after a start: own quantities + prbcost per arm + client numbers), env gpu02 / gpu03: P 95fea4c2 / bab65558,
  PB 53c92ed8 / eba7a7fc, C cc69228f / d95da7a8, C2 75c9f292 / 8611a6ed; ref/s19-prb0-run1-posts.txt 750452cd. DRYRUN=1 passed for all four.
ORDER for the coordinator after the release (each = s19's harness form; no baseline re-run: s19 / s21 are the reference):
  1. ship both nodes; 2. NODEDRY=1 DRYRUN=1 kit/prbagx.sh mxprbC C; 3. INSTALL=1 kit/prbagx.sh mxprbC C (lever c: BT 131072 + SBF, 20 min);
  4. INSTALL=1 kit/prbagx.sh mxprbP P (lever a: PLG gl + g, 2 x 20 min); 5. INSTALL=1 kit/prbagx.sh mxprbPB PB (a+b: gl + PHK 20,
  20 min); 6. bash kit/readprb.sh <RUN> after each. C2 (BT 262144) only if C's 'lever SBT at the stop' shows many rows held.
15:35 ORDER CHANGE (zero-card, s19's leader log: 811 prompts, 21 % > 131,072 tokens, 59 > 262,144, 22 > 524,288; p50 90,075, p90
  186,384, max 696,498): at T 131072 lane 0 (32-row carve) holds ~22 rows beside a 186k row, ~12 beside 350k, ~6 beside 690k; lane 1
  (20 rows) ~14 / ~7 / ~4 -- with ~16 decode rows a lane at c32, lane 1 trims whenever a >= ~170k session decodes there (common:
  p90 186k). At T 262144 lane 0 keeps ~24 rows beside 350k and ~12 beside 690k, lane 1 ~15 / ~7, for ~0.11 GiB less (experts 20.59
  vs 20.70 GiB a leader card). => run C2 (262144) FIRST, C (131072) only if C2's 'lever SBT at the stop' shows few rows held.
  Coordinator order: ship; C2; P; PB; (C).
15:35 BTL DESIGN NOTES for round 2 (lever c's dynamic form; build if C2 shows a trim cost, or as the exact successor of SBT):
  - Carve as today at --max-model-len (BatchBuilder::size_set / carve, core/sched/batch.cpp ~164-231); each paged group's region past
    SBT's capacity C_T = max(R x P(T), max_blocks) is a LoanStrip (core/place/mover.h:383; top = region end, bytes = region - C_T x 4)
    lent once to every rank's expert slab: Mover::lend_from(kLendBT, strips) beside kLendKV / kLendSlots / kLendArena / kLendBandW.
  - A plan past C_T (bt_fits at T false; Scheduler::bt_trim's entry) asks a reclaim callback instead of trimming, as the KV cache does
    (engine_bringup.cpp ~6108: ranks_[0]->kv.set_reclaim -> r->mover.reclaim(kLendKV, tokens, &r->heat) on every rank, 'from the
    scheduler between dispatches, with every rank thread parked'); the lane's capacity then follows the plan (BatchBuilder: bt_cap_now
    per group <= bt_cap; build()'s refusal checks bt_cap_now); the loan tick (engine.cpp ~2600-2645) re-lends when the lane's last
    long row left (hysteresis: N steps with every row <= T).
  - THE HAZARD: the follower writes the leader's tables into its own slab (batch_wire.cpp wire_in_carve ~122 / wire_replay ~218), so
    its lent tail must be reclaimed BEFORE a wide step's tables land: a frame bit 'wide lane L' (step frame flags), the follower's
    follower_loop reclaims kLendBT on its ranks (parked between frames) before wire_replay, and the leader never issues a wide step
    ahead (step_next_* already refuse issue-ahead while SBT holds rows). Exactness: rule A (tables' bytes unchanged; experts' bytes the
    same in a lent slot or the pool); test: pp_e2e case with T small, a long row arriving mid-run on both lanes, KV-copy checks,
    every request = the unset run's; place_test: kLendBT lend / reclaim with readers in flight.
  - Prize vs SBT 262144: +0.1 GiB a card (to the 131072 carve) when no long row is live, and NO trims (rows past T reclaim instead);
    vs today's 1M: +0.68-0.75 GiB a leader card while no row past T is live.
15:37 NOTE on (c)'s ceiling (zero-card, s19: 811 prompts in 31 min = 0.44 / s; > 131k 21 %, > 262k 7.3 %, > 524k 2.7 %; a reply
  ~65 s of decode at ITL ~93 ms x OSL ~700): ~6 sessions > 131k, ~2.1 > 262k and ~0.8 > 524k live at a time. So under AgentX a row past T
  is live almost always: BTL ('sized by the longest live sequence') would hold ~the 1M carve most of the time (little gain), and SBT's
  trims at 262144 can be real (lane 0 ~12 rows beside a 690k row vs ~16 decode rows a lane; lane 1 ~7). The better form if C2's
  'lever SBT at the stop' shows held rows: LLP = per-lane T (lane 1's carve at 1M: 240 MiB, lanes 0 / 2 / 3 at T) + long requests
  (prompt > T) homed on lane 1 at admission -> ~0.48 GiB a card back (vs 0.68 for all lanes at 131072) with ~no trims. LLP changes which
  lane a request runs in (rule A holds: batch invariance), so it needs its own A/B. Round 2 candidate after C2's read.
15:38 MERGE CHECK (git merge-tree, read-only): ds41-prb-core d0847b9b + ds41-p3k-core c17fc1e0 = clean; + ds41-xpf-core cced77c8 =
  core clean (mover.cpp / mover.h / fn4_switch.cpp auto-merge: XPF's copy-list flags vs my bring-up / promote_to / log lines), ONE
  conflict in tests/place_test.cpp at the file's end (both appended cases: keep both). No fn4 switch added by prb (PLG uses pp_prb_x bits
  26-30), so XPF's new switch 136 needs no renumbering against prb.
16:18 HOST pp_e2e (binaries at 602536e3 = PLG + SBF; bba32409 / d0847b9b add a stop line and PHK, which pp_e2e's stand-in never reaches:
  no expert slab): shard 0 6,520 checks / 68 cases 0 FAIL (3,943 s under the box's load); shard 2 67 cases ok + d154_fsa FAIL x3
  'no leader connected within 60 s' (run in parallel with shard 0 and the other tracks) -> d154 alone 129 checks 0 FAIL (t1d);
  shard 1: my mistake -- I removed bin/rad-convert at 15:34 for disk and the test world needs it (t1-summary 'pp_e2e-1: 67 FAIL in 1 s',
  t1c) -> relinked, shard 1 re-running alone since 16:18 (t1e-pp_e2e-1.log, line in t1b-summary.txt). PHK prbagx.sh md5 now 6d8e3c55
  (+ the 40 GiB MemAvailable stop rule, readprb.sh at the end).

29.11. 17:07 ROUND 1 END (clean point). ds41-prb-core d0847b9b, tree clean. HOST vs base (FAIL counts): sched 0 (160,324 / 408), place = the
  base's 11 known lines (168 ok cases), pp_switch / kvram / config / kv_window / advance / device / runtime 0, engine_e2e 0 (unset and with
  SBT 512 + PLG bits), pp_e2e shard 0 6,520 / 68 0 FAIL, shard 1 5,881 / 68 0 FAIL (rerun alone), shard 2 67 ok + d154_fsa contention
  flake (alone 129 checks 0 FAIL); pp_e2e d203 (PLG) 44 / 1. Declares af964c7c / 1ccef84b unset and set. READY = the 15:34 entry + the
  15:35 order change (ship; C2; P; PB; (C)); kit + ctx tar md5 f86ba61c, prbagx.sh 6d8e3c55, readprb.sh 902cfa69, ship-prb.sh ac87f97c.
  Round 2 candidates: LLP (per-lane T + long requests homed on one lane; the home-lane choice sits in the request submit path ->
  LaneSet) if C2's 'lever SBT at the stop' shows rows held; BTL parked behind LLP (a long row is almost always live under AgentX);
  reading P / PB / C2 when the coordinator runs them.

29.11. 17:15 ROUND 2 START (wf PRB dev agent). COORD read (combined image plan 16:30: keep every lever behind its own switch). Machines still
  not released; C2 / P / PB not run yet -> LLP is built as a READY arm beside C2 (not gated on C2's read). Disk /home 33 GB free.
  Zero-card (s19 leader 'req' lines, 556 chat requests): max_tokens is finite and small under AgentX (p50 ~120-200; 66 x 1), prompt > 131072
  113 (20 %), > 262144 35 (6 %); prompt + max_tokens moves those counts by 2 / 0 -> a request's reach at admission = prompt + max_tokens
  (capped) is a sound long / short test. Old BT-capped runs (s4 / s5b / s8 / cl2 at 131072, s24 at 262144): decode lanes 0 / 1 trimmed
  beside rows at 220k-694k (first lines; < 4096 trims a lane: no periodic line), BG lanes 2 / 3 = the SBF livelock (12k-25k trims).
  LLP PLAN (two switches, each unset = base):
   LLP-T RADIANCE_STEP_BT_LANE_TOKENS=T0,T1,.. : lane l's SBT capacity (0 = uncapped = today's --max-model-len carve; empty / missing =
     RADIANCE_STEP_BT_TOKENS). BatchBuilder::set_bt_tokens (Scheduler::init, every lane, both nodes; the layout hash carries it) +
     device_bytes(.., T) in the bring-up's per-lane budget.
   LLP-H RADIANCE_PP_LONG_LANE=L[,M] : LaneSet::pick(reach) -- reach = prompt + min(max_tokens, M=16384); a request whose reach passes the
     load-picked lane's capacity goes to decode lane L when L holds more; WST never moves a request to a lane its reach passes; the
     decode-lane lend walk (lane_split_own) lends no piece whose end passes a capped borrower's T (kept home: the walk's kRoom path).
   Arm for the kit: C2's env + LLP-T "131072,0" (lane 0 at 131072, lane 1 uncapped, BG lanes at C2's 262144) + LLP-H 1.
29.11. 17:20 LLP written (uncommitted in ds41-prb-core over d0847b9b): batch.h/.cpp (set_bt_tokens, bt_lane_tokens_env, bt_row_tokens,
  device_bytes(.., T), the step-batch line names a lane's T), scheduler.cpp (init: lane T, refusal of a bad list; SBT / SBF lines print the
  lane's T), engine_bringup.cpp (per-lane slab budget at the lane's T), lanes.h/.cpp (long_lane_env, pick(reach), row_tokens, WST rule,
  decode-lane lend rule, one init line), adapters.h (submit's reach), engine_lanes.cpp (stop line). sched_test llp_* (4 cases). Building
  sched_test + bin/radiance now (build/prb/bld, out/build-7.log).
29.11. 17:38 COMMITTED ds41-prb-core 8a183112 = d0847b9b + lever LLP (LLP-T + LLP-H, code + tests). sched_test llp_* 163 checks / 4 cases
  0 FAIL (two-lane loop: LLP-T alone trims lane 0 2x beside 15 lent pieces; LLP 0 trims, 27 lends kept home, tokens = unset). pp_e2e
  llp_long_lane_* 46 checks 0 FAIL (237 s): SBT 256 control trims (2 lanes' lines), LLP 0 trims, LLP-H sent 3, LLP-T lines on BOTH nodes
  (the per-lane layout hash agrees), 9 / 9 requests = one process in both arms. Full host set t5 running in background
  (build/hostset2.sh t5 -> out/tests/t5-summary.txt; pp_e2e shards 0 + 1 in parallel, 2 after).

29.11. 17:44 READY (round 2; supersedes round 1's image / md5s; round 1's order and starts stand, plus start L)
ds41-prb-core 8a183112 = d0847b9b (PLG + SBF + PHK on KVIX 64fac292) + lever LLP (LLP-T + LLP-H). Clean tree. Every lever behind its own switch;
  nothing in it must stay out of the combined image. merge-tree: + ds41-p3k-core ccf254b3 clean, + ds41-kvs-psr 27f82e2f clean, + ds41-xpf-core
  cced77c8 = the one known tests/place_test.cpp tail conflict (keep both cases).
IMAGE radiance-local:ds41-prb-8a183112 (ctx prb/ctx: bin/radiance 581a5688 stripped from build/prb/bld -- method check: build/kvix/bld's bin
  stripped = 9af60f7f = the KVIX image's, again 17:39 -- libr4d 402f0bc5 / deepseek41.so 0ac1b995 from the base, prb-PROVENANCE 609ad70d;
  host code only, no .hip object rebuilt). Ship: bash kit/ship-prb.sh gpu02 ; bash kit/ship-prb.sh gpu03 (expects bin 581a5688).
HOST vs base (FAIL counts; t5 = HEAD 8a183112): sched 0 (160,487 / 412 = round 1's 160,324 / 408 + LLP's 163 / 4), place = the base's 11 known
  lines (same names as round 1; 168 ok cases), pp_switch 0 (8,493 / 43), kvram 0 (2,967 / 18), config 0 (2,928 / 71), kv_window / advance /
  device / runtime 0, engine_e2e 0 (2,238 / 67); pp_e2e llp_* 46 / 1 0 FAIL (t4); pp_e2e d203 + shards 0 / 1 / 2 running (out/tests/t5-summary.txt).
DECLARES (host/hostdg.log llp-*): af964c7c (leader) / 1ccef84b (follower) unset AND with RADIANCE_STEP_BT_TOKENS=262144 +
  RADIANCE_STEP_BT_LANE_TOKENS=131072,0 + RADIANCE_PP_LONG_LANE=1 = KVIX's base (placement / scheduling only).
VRAM (M, card logs' per-lane slab lines, leader, MiB a card): s19 (BT 1M) 384.3 / 240.3 / 96.3 / 96.3 = 817.1; C2 (262144) 102.7 / 64.3 /
  25.9 / 25.9 = 218.7; C (131072) 54.7 / 34.3 / 13.9 / 13.9 = 116.7. Start L (E from those lines): 54.7 / 240.3 / 25.9 / 25.9 = 346.7 MiB
  -> 470 MiB (0.46 GiB) a card back vs s19 (C2: 598 MiB) with no decode-lane trims; the follower's slabs the same carve.
KIT prb/kit (tar of kit + ctx md5 27212310): prbagx.sh 69a48ba2 (RUN P|PB|C|C2|L), ship-prb.sh 175f5745, readprb.sh b8324c28 (+ LLP lines:
  per-lane slabs, 'lever LLP-H ... over the run', kvram / KVIX residency at the stop); env L gpu02 17ff737d / gpu03 24f26bc5 (= C2's env +
  RADIANCE_STEP_BT_LANE_TOKENS=131072,0 + RADIANCE_PP_LONG_LANE=1, both nodes), C2 25806807 / d5479cfa (retagged). DRYRUN=1 passed 17:41 for
  C2 / L / P / PB / C (read-only node facts: base ars-6fdcc290 on both, gpu02 7.2 GB free / gpu03 351 GB, image not shipped yet).
ORDER for the coordinator after the release (s19's harness form; no baseline re-run: s19 / s21 = 206.5 / 189.1 out tok/s are the reference):
  1. ship both nodes; 2. NODEDRY=1 DRYRUN=1 kit/prbagx.sh mxprbC2 C2; 3. INSTALL=1 kit/prbagx.sh mxprbC2 C2 (20 min);
  4. INSTALL=1 kit/prbagx.sh mxprbL L (LLP, arm l, 20 min; read vs C2: same BG lanes, decode lanes 0 at 131072 / 1 not capped);
  5. P (PLG gl + g); 6. PB (gl + PHK 20); 7. C only if C2 and L both beat s19; bash kit/readprb.sh <RUN> after each. Cards ~45 min a C-type start.
  What L must show: 'lever SBT at the stop' only for BG lanes 2 / 3 (none for 0 / 1); 'lever LLP-H ... over the run' sent ~20 % of requests;
  experts GiB a card ~+0.46 vs s19 (19.95 on the leader); decode-row residency (kvram at the stop) not worse than C2's -- lane 1's steps
  carry every long row (s19: 37.8 % of decode rows on a sequence not wholly resident).
OPEN: LLP-H with MERGE (fn4 pp_merge >= 1) is not gated (merged lane takes all; its split may move a long row into a capped lane -> SBT trims,
  exact); the AgentX form runs pp_merge 0. Lane 1 holds 16 cards: > 16 long requests live at once would queue on lane 1 (s19: ~6 > 131k live).
  (stamp note: LEVERS row PRB1129-LLP says 'UPDATE / READY 17:50'; the wall clock was 17:44 -- the row is append-only, left as written.)

29.11. 19:20 ROUND 2 END (clean point). ds41-prb-core 8a183112, tree clean; READY = the 17:44 entry (image ds41-prb-8a183112, kit + ctx tar md5
  27212310; order: ship; C2; L; P; PB; (C)). HOST t5 (HEAD 8a183112) complete, FAIL counts vs base: sched 0 (160,487 / 412), place = the base's
  11 known lines, pp_switch / kvram / config / kv_window / advance / device / runtime 0, engine_e2e 0 (2,238 / 67), pp_e2e d203 0 (44 / 1),
  pp_e2e shard 0 6,566 / 69 0 FAIL (= round 1's 6,520 / 68 + the LLP case's 46 / 1), shard 1 5,879 / 68 0 FAIL (d59 skipped as on the base;
  the same ok cases as round 1), shard 2 6,807 / 68 0 FAIL (d154 passes this time; shards 0 + 1 ran in parallel).
  Next (round 3 or the coordinator): read C2 / L when the cards are released (readprb.sh); if L beats C2 and s19, LLP is the block-table form
  for the combined image's AgentX start; optional zero-cost variant for a later start: BG lanes not capped too (LANE_TOKENS 131072,0,0,0:
  +140 MiB a card vs L) if L's BG lanes hold many pieces ('lever SBT at the stop' lanes 2 / 3). No further workstation build is queued.
