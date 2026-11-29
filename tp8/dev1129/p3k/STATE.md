# P3K STATE (newest at the bottom)

29.11. 15:00 round 1 start. Plan: (1) ds41-p3k-core = ds41-pp-dev-kvix 64fac292 + merge p3-core 4461b71d (git merge-tree: textually
clean, tree f0d459ba); ds41-p3k-arch = ds41-pp-dev-arch-kvix 69d5916c + merge p3-arch fd5902ef (clean, tree c2529f54); libr4d = base
659c2ba1 unchanged. Worktrees ~/gpu/ds41/exl3/radiance-p3k-core / -arch; build dir ~/gpu/ds41/exl3/build/p3k/bld (reflink of build/kvix/bld).
(2) build + host suites; (3) host declares; (4) gpu03 RAM plan; (5) sidecars; (6) ctx + kit + DRYRUN.
29.11. 14:48 build: ninja all in build/p3k/bld at c8818057 (J=12), log out/build-1.log
29.11. 15:00 fixes in worktree (chain KVIX agreement + ' kvix' fact, PRB refused on a follower stage, 2 pp_chain_test cases); rebuilding
29.11. 15:04 host suites started (suites-p3k.sh full1 at 0cf3d974; out/tests/full1.sum)
29.11. 15:16 RADIANCE_HOST_BUDGET_ONLY knob added (worktree, bin rebuilt while full1 suites run: unset = the same program)
29.11. 15:19 host budgets: c19 control reproduces s19 cards; P3 layout 0-6+35-39/7-13+21-27/14-20+28-34 on s19 env, pool 0: margins +0.81 / -0.81 / -0.43 GiB (budget-p3k.py). Pricing variants (lanes 4, RSA off on gpu03 stages, KV_TOKENS 8M, KVRAM slots 2M)
29.11. 15:25 core ds41-p3k-core c17fc1e0 (= 64fac292 + merge p3-core c8818057 + chain KVIX agreement / ' kvix' fact / PRB refused on a
stage 8309e271 + test fix 0cf3d974 + RADIANCE_HOST_BUDGET_ONLY host tool c17fc1e0); plugin ds41-p3k-arch ee5ad57e (= 69d5916c + merge
p3-arch fd5902ef; deepseek41.so 65003923 stripped, 11 warnings = base); libr4d = base 402f0bc5. Host budgets (hostdg/variants1.md, budget-p3k.py,
the engine's own budget on 4 fake 32,624 MiB devices moved to cards by s19's card-vs-host offsets): s19 env + P3 layout pool 0: +0.81 / -0.81
/ -0.43 GiB; levers priced (GiB a card): RSA off on a gpu03 stage +0.59 / +0.50, STEP_BT 524288 +0.43, KVRAM slots 2M +0.43..0.57, lanes 4
+0.10, KV_TOKENS 8M +0.05. Every expert resident on all 12 cards = RSA off on stages 1-2 + STEP_BT_TOKENS 524288: +1.24 / +0.21 / +0.50.
gpu03 stages at RSA=0 take gpu03's plain twin sidecar p30t-i8-w8s-mx4.rad (host declare: 0 absent; RSA=1 on it refused = control).

## 29.11. 15:40 round 1 -- built, host-declared, kit READY (DRYRUN passed); suites full1 still running (pp_e2e shards)

**Code.** core ds41-p3k-core c17fc1e0 (worktree ~/gpu/ds41/exl3/radiance-p3k-core): 64fac292 + merge p3-core 4461b71d (textually clean)
+ 8309e271: on a --pp-stages chain (1) KVIX's strict-class slot cache (RADIANCE_KVIX_SLOT_TOKENS) is agreed over every link (the merge
left it node-own: the two-node exchange was not on the chain path), (2) rendezvous 2's group facts carry ' kvix' (KVIX on some stages
only is refused by name), (3) RADIANCE_PP_PRB=1 on a FOLLOWER stage refused by name (chain_loop never runs prb_follow; its host copies of
every unit would stay pinned: ~24 GiB a rank); + 0cf3d974 (test) + c17fc1e0 RADIANCE_HOST_BUDGET_ONLY (host backend only: a start that
prints the card budget and stops). plugin ds41-p3k-arch ee5ad57e = 69d5916c + merge p3-arch fd5902ef (clean; 11 warnings = base).
libr4d unchanged (402f0bc5). Per stage: PRB leader-only (stages 0), KVRAM / KVIX / IDXKEY / latent nvfp4 / STEP_BT the same on every
node (group facts / crossing bytes / wire layout are compared), slot caches agreed as the least, HPM / headroom / RSA / twins per stage.
KVRAM records ride the frames' checkpoint words (kind 2) and are applied at a frame's first pass; a records frame is a keeps frame,
so records apply in arrival order (the keeps rule), and a reader sees the mirror's bytes whatever the slot state (residency.h).

**Host tests (full1, 0cf3d974 bin; c17fc1e0 bin from 15:16, unset = same):** pp_chain_test 16 cases 0 FAIL (new:
a_looped_chain_serves_one_process_tokens_with_kvram_and_the_kvix_strict_class: KVRAM 256 / KVIX 6144 / KVIX 256 at 3 lanes 0 of 15
differ, verify clean on all 3 nodes, 64-85 passes went before an older frame's; promotion-copy control caught (7 of 15 differ, 296
verify failures); KVIX on 2 of 3 nodes refused by ' kvix'; lever_prb_on_a_follower_stage_is_refused_by_name ok), config_test 73 / 0,
node_link_test 21 / 0, kvram_test 18 / 0, sched 406 / 0, kv_window, advance, runtime, pp_switch, device, mem_test 0 FAIL; engine_e2e
67 cases 0 FAIL; place_test 11 FAIL = the base's 11 (same names), build_test 36 failures in the_architecture_plugin_is_picked_by_id_
and_quantisation = the base's -b log (same); tests/arch_test does not link on the base either (llama_fp8.cpp's KVIX call, pre-existing);
ds41_chain_test 4 cases 0 FAIL, ds41_layers_test 18 / 0 (plugin). pp_e2e: see the next entry.

**Host declares / budgets (hostdg/, GiB a card, rank 0).** The engine's own budget on 4 fake devices of 32,624 MiB (hostbud-p3k.sh,
RADIANCE_HOST_BUDGET_ONLY) moved to cards by s19's card-vs-host offsets (budget-p3k.py; control c19 = s19's two-node form reproduces
s19's card elastic 24.76 / 24.91 by construction). s19 env, --max-model-len 1048576, lanes 5, layout 0-6+35-39 / 7-13+21-27 /
14-20+28-34 (P3's), pool 0:
| form | leader 12 + drafter | S1 7-13+21-27 (direct) | S2 14-20+28-34 (switch) |
|---|---:|---:|---:|
| s19 env as is (RSA=1, STEP_BT 1M) | +0.81 | -0.81 | -0.43 |
| FORM R: RSA=0 on all (kit default) | +1.39 | -0.22 (pool 384 MiB a rank: 23.25 of 23.53 GiB resident) | +0.07 (all resident) |
| FORM R + STEP_BT_TOKENS 524288 | +1.82 | +0.21 (all resident) | +0.50 |
static 2.00 / 1.35 / 1.47, arena 2.06 / 2.44 / 2.45, step staging 1.04 / 0.91 / 0.91 (0.60 / 0.48 / 0.48 at 512k), KV floor
(RADIANCE_KV_TOKENS 12,582,912) 2.69 / 3.07 / 2.65 (S1 stores source 20's copy), experts + spare 21.98 / 23.62 / 23.62. Prices
(a card): RSA declare 0.58-0.59, STEP_BT 1M -> 512k 0.43, KVRAM slots 3M -> 2M 0.43-0.57, lanes 5 -> 4 0.10, KV_TOKENS 12M -> 8M 0.05.
RSA is not free: s19 ISSUED it on both nodes (logs 'lever RSA ... + 192', 192 SP passes; the pair's cold +4-5 %), so FORM R trades it for
residency; a stage at RSA=0 refuses fn4 ds41_sphc_attn bits 64 / 128, hence off on the leader too.

**gpu03 host RAM, FORM R [A] (TTM pages_limit 400 GiB, RAM 499 GiB; s19 pair follower for comparison ~265 GiB pinned incl. a 112 GiB
host pool):** KVRAM + KVIX host mirrors (per rank 696 B a token S1 / 552 S2 from the declares' kv groups; id space 12.6-15.3 M tokens)
S1 32.7-39.7 + S2 25.9-31.5 GiB; checkpoint slots 512 x ~9 MiB = ~4.5 GiB a stage; host pools S1 1.5 GiB (384 MiB x 4), S2 0; pinned
rings ~10.6 GB (P3 section 8, 5 lanes); lever PRB copies 0 (refused); n-gram table 103 GiB (one shared /dev/shm/ds41ng file; 206 if
both stages' registrations count) => ~182-195 GiB pinned (285-298 GiB worst) < 400; gpu02 leader ~135-141 GiB pinned (s19's leader had
a 115 GiB pool). The kit refuses a start with < 300 GiB available on gpu03.

**Sidecars.** FORM R needs no data step: leader = gpu02's s19 file p108-rsa-w8s-mx4-1028.rad (layers 0-9 + 28-42 + dspark), gpu03
stages = gpu03's p30t-i8-w8s-mx4.rad (every layer's twins; host declare at RSA=0: 0 absent weights; at RSA=1 refused = the control).
FORM S19 needs kit/data-0735.sh on gpu03 (mk-p108-sidecar-mx4.sh ROLE=fol LEAN=1 CUT=7,35: layers 7-34, slices 7-19; ~5 GB of 351 free).

**TP8 on ONE node (handover 5.7 / 7), from the code + the owner's runs gs-t8Z / gs-t8Z2 (gpu03, read-only):** the core runs it
(R4D_MAX_RANKS 8, Nrank exact collectives; gs-t8Z2 was HEALTHY at --tp 8: experts 23.40 GiB 94 %, KV 751 MiB, pool 14.23 GiB a rank).
Blockers: (1) --draft-coupling on refused at TP8 -- lever SD's dspark_walk_sample_step takes world <= 4 (libr4d r4d_ds41_wsamp.hip:244),
so no mtp_couple planes are declared (deepseek41.cpp ~8150); (2) the first drafted step stops the engine: lever DQR's
attn_sparse_sink_dqr is declared without a heads check, and at TP8 a rank holds 64 / 8 = 8 heads while the kernel needs heads % 16
(r4d_ds41_sparse.hip attn_dqr_body; 'drafter dspark: query pass of step 0 failed: unsupported'); (3) the TP4 switch file's
ds41_argather 48 / ds41_moe1 1 / draft_lend 1 are refused at TP8 (6 refused). Fix list (not built): the DQR why-chain + 'heads a rank %
16' (plugin, ~10 lines: the unfused rope + attn_sparse_sink form at TP8), wsamp at 8 ranks (lib), a TP8 switch file; the world == 4
levers (AR_PCN, W1P / WRP walk forms, RSA's one-launch fold) fall back (speed, not bytes).

**READY for cards (P3K READY 15:40):**
- image: ship-p3k.sh gpu02 / gpu03 (coordinator) -> radiance-local:ds41-p3k-c17fc1e0-ee5ad57e = ONE layer FROM ds41-dev-ars-6fdcc290
  (both nodes have it) from image/ctx: bin 45e6dd1b, deepseek41.so 65003923, libr4d 402f0bc5, p3k-PROVENANCE (image/p3k-ctx.md5 a3dfc871).
  Local: the stripped bin runs (--help lists --pp-stages / --pp-peers) in a local image with the ctx files mounted; a local docker build
  of the ctx is not possible (the base is not on the workstation; a 440-layer local base hits 'mount options is too long').
- kit (kit/, KIT.md5): DRYRUN=1 bash kit/p3k-up.sh NAME passed 15:36 (read-only on both nodes: docker lines for deepseek-s2 / -s1 /
  deepseek with --pp-rank 2 / 1 / 0, pools 0 / 384 / 0, cards by unique_id, sidecars present 7,502,987,264 / 5,267,079,168 B); then
  bash kit/p3k-up.sh NAME, kit/p3k-cells.sh NAME (a1 / c16 / c32 / loadid32 / a1b / colds vs s19-prb0's ref-a1.jsonl), kit/p3k-read.sh
  NAME all, kit/p3k-down.sh NAME. Arms: EDITS='ALL=RADIANCE_STEP_BT_TOKENS=524288' HPM1=0 (every expert resident on all 12; refuses
  steps of sequences > 524,288 tokens), FORM=S19 (after data-0735.sh; post ds41_sphc_attn 195 for RSA on all three).
- What it must show: 'stage K of 3 is ready' x 3; 'KVIX slot cache agreed at 8388608 tokens on every stage'; S2's budget 'the whole
  expert plane is resident'; a1 / a1b / loadid32 IDENTICAL vs s19's reference (rule A); gpu03 MemAvailable; c32 vs the owner's 1,200
  tok/s; cold 130k vs 22,000 tok/s; then the AgentX 32 arm (handover 2's method) vs lq350 446.7.
29.11. 15:40 FOUND: the chain leader's plugin declares the tail band from s19's env (RADIANCE_DS41_PP_TBAND=1) and RADIANCE_PP_TAIL_BAND=6 would ship tail band passes that every stage refuses -> fixing in core (leader of a chain takes no band / tail band / rband) + test; rebuilding bin + pp_chain_test while pp_e2e shards run

## 29.11. 15:50 the tail band trap fixed (ccf254b3); image + kit re-made; READY entry above holds with these changes
- FOUND (host declare of the chain leader on s19's env): the leader's plugin declares the tail band of W(7,35) (RADIANCE_DS41_PP_TBAND=1)
  and s19's RADIANCE_PP_TAIL_BAND=6 would ship tail band passes, which every chain stage refuses by name ('a band / tail band / reverse
  pass, which a chain does not run') -> the chain would go down at the first long cold prompt. Fix ccf254b3 (core engine_lanes.cpp): a
  chain's leader takes no band / tail band / reverse band whatever its env says (warned once). pp_chain_test
  a_chains_leader_takes_no_tail_band_whatever_its_env_says: 0 of 15 differ; its control on a scratch build of c17fc1e0 (the binary
  without the rule): a stage refused a band pass, 15 of 15 failed. The kit also unsets the band envs on every stage (BANDS_OFF), which
  frees the tail band's layer-34 statics on the leader: FORM R margins now +1.51 / -0.22 / +0.07 GiB (+1.94 / +0.21 / +0.50 at STEP_BT 512k).
- image: radiance-local:ds41-p3k-ccf254b3-ee5ad57e (image/TAG), bin 4f69effe (stripped, ccf254b3), deepseek41.so 65003923, libr4d
  402f0bc5; image/p3k-ctx.md5 40dc7f52; ship-p3k.sh expects those. The 45e6dd1b ctx (c17fc1e0) is superseded (never shipped).
- kit DRYRUN 15:46 passed again on the new tag (runs/p3kdry3/dry.log: 3 docker lines, pools 0 / 384 / 0, no band env); KIT.md5 below.
- disk: my build dir had 21.6 GiB exclusive after 'ninja all' (179 test binaries relinked); removed the relinked test binaries / objects
  outside the suite list -> 32 GB free. Later rounds: build only bin/radiance + the suite tests (pp_e2e_test pp_chain_test engine_e2e_test
  config_test node_link_test kvram_test sched_test kv_window_test advance_test runtime_test pp_switch_test device_test place_test mem_test
  build_test).
80d08719  p3k-cells.sh
fecf25ef  p3k-down.sh
112e21c0  p3k-read.sh
b7f1a5d7  p3k-stage.sh
b5a0bc24  p3k-up.sh
354a030a  p3k-env.py
1b7ba0b8  ship-p3k.sh
80f0617e  data-0735.sh
- layout arm B priced (host budget, FORM R + STEP_BT 512k, pool 0): 0-6+34-39 / 7-13+21-26 / 14-20+27-33 (13 / 13 / 14) = every expert
  resident on all 12: +0.14 / +1.99 / +0.50 GiB (layout A at the same form +1.94 / +0.21 / +0.50). Kit arm:
  STAGES=0-6+34-39/7-13+21-26/14-20+27-33 EDITS='ALL=RADIANCE_STEP_BT_TOKENS=524288' HPM1=0 bash kit/p3k-up.sh NAME (decode balance
  between a 13-layer leader with the drafter and the stages is the cards' reading).
- pp_e2e_test d56b (1 failed request in one arm of full1 shard 2, 0 differ, 0 E lines) rerun alone: ok (0 failed in every arm) -> load.
29.11. 16:10 full1 done: pp_e2e shards 0 / 1 0 FAIL (68 / 68 cases), shard 2 2 FAIL (d56b: ok alone; kvix_strict_class: its ONE-PROCESS arm 'out of memory' at start under rt.sh's --memory 12g) -> rerun kvix_strict_class alone at MEM=32g

## 29.11. 16:35 round 1 end -- host suites complete
- pp_e2e_test (full1, 3 shards at once, rt.sh --memory 12g): shard 0 68 cases 0 FAIL, shard 1 68 (1 skipped) 0 FAIL, shard 2 67 cases 2 FAIL,
  both ok alone: d56b (1 failed request in one arm under load, 0 differ) and kvix_strict_class (its one-process arm 'out of memory' under
  the 12 GiB cgroup; alone at MEM=32g: ok, 90 checks, every arm 0 of 16 differ, controls caught) -> 0 new FAIL vs the base (whose full1
  had 8 load FAILs in shard 1 and the kvix case in shard 2, all ok on rerun). The two-node paths are the base's code (textually clean
  merges; the chain-only changes are behind pp_chain()).
- pp_chain_test on ccf254b3: 17 cases (1 skipped by level) 0 FAIL.
- Status: P3K READY (entries 15:40 + 15:50). Open for cards / owner: the first start (both nodes free), FORM R vs RSA (the cold cells
  read RSA's loss on layers 0-19), STEP_BT 512k arm (needs the AgentX traces' longest sequence <= 524,288 tokens or the prb track's
  dynamic block tables), layout arm B (13 / 13 / 14). TP8 one node: priced (LEVERS P3K-TP8), not built.
