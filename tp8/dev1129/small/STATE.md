# SMALL STATE (newest at the bottom)

29.11. 16:43 round 1 start. Track: TP8 on ONE node (handover 5.7 / 8) first, then 5.7's small items. Read: README, COORD (to 16:42),
LEVERS P3K-TP8 (l. 1551), p3k/STATE 'TP8 on ONE node', owner's runs gs-t8Z / t8Z2 / t8Z3 / t1Z3 (gpu03, read-only).
Facts from the owner's runs: t8Z3 (TP8, --num-speculative-tokens 0) serves: c1 76.7-87.1, c8 240.3, c32 350.0 tok/s, cold 130k
45.4 s (ttft), 0 E lines -> the trunk runs at TP8; t8Z2 (TP8, MTP on, coupling off) stops at the first query pass:
ds41_attn_sparse_sink_dqr_d512_bf16 refused heads=8 (lib attn_dqr_body: s.H % 16). TP8 refused switches (t8Z2): ds41_argather 48,
ds41_moe1 1, draft_lend 1, ds41_sphc 768, ds41_sphc_seg 4, ds41_sphc_attn 3 (t4Z TP4 one engine: only draft_lend 1 + ds41_moe1 1;
sphc / argather are world == 4 declares: 'the rows collectives are four-rank', g.world == 4 && gather_ar_rows()).
Plan: lib ds41-small-lib (659c2ba1 +) dspark_walk_sample_step at world <= 8 (+ r4d_emu ds41wsamp W 5..8);
plugin ds41-small-arch (69d5916c +) lever SD at world <= 8 + DQR 'heads a rank % 16' why; core: none unless needed.
Worktrees ~/gpu/ds41/exl3/radiance-small-lib / -arch (the old ds41-small / -conf / -ctx / -ear / -k1ae / -try branches are another,
older line: not touched).
29.11. 16:44 lib ds41-small-lib 89b44461 committed (wsamp world <= 8; r4d_emu ds41wsamp 185 cases 0 failures, base 105 / 0, base lines
identical); lib method check: smalllib.sh control -> 402f0bc5 (= base, wsamp.hip recompiled too); small lib de20db1f. Plugin worktree
edits (SD world <= 8, DQR heads % 16); plugin method check: archbuild.sh on 69d5916c -> 0ac1b995 (= base). Host declares at TP8 next
(host/hostdg8.sh: the owner's gs-t8Z2 env + args, coupling on).
29.11. 16:52 plugin ds41-small-arch 47f5179a committed (deepseek41.so bfd0b43f stripped, 11 warnings = base). Host declares
(host/hostdg8.sh, the owner's gs-t8Z2 env + args + coupling on): TP4 base vs small sorted graph md5 fba3f3da both (86571 lines,
-RADIANCE_DS41_MXF: the host backend has no MXF ops), plugin notes with libr4d's device rows kept (RADIANCE_TEST_HOST_DEVICE_ROWS=libr4d)
identical (6284 lines). TP8 with the rows: base 'DQR declared' (the card refuses it at launch: the owner's t8Z2 stop) + 'SD NOT declared:
2 .. 4 shards'; small 'DQR NOT declared: a rank's heads are not a multiple of 16' + 'SD declared (8 ranks, all_gather ar_gather_8rank
row 16 matched)'. Next: image ctx, TP8 switch file, card kit + DRYRUN.

## 29.11. 17:00 READY for cards: TP8 on ONE node (gpu03's 8 cards) with MTP -- image ctx + kit, DRYRUN passed 16:57 (read-only)
- image: kit/ship-small.sh gpu03 (coordinator, after the release) -> radiance-local:ds41-small-47f5179a-89b44461 = ONE layer FROM
  ds41-dev-ars-6fdcc290 (gpu03 has it) from image/ctx (= the base kvix ctx with two files replaced): bin 9af60f7f (the base's),
  libr4d de20db1f (ds41-small-lib 89b44461), deepseek41.so bfd0b43f (ds41-small-arch 47f5179a), small-PROVENANCE; image/ctx.md5 cad5ecc5
  (ship-small.sh refuses a ctx that differs from it). Local load check: the host declares ran bin 9af60f7f + this .so + this lib.
- start: ARM=S bash kit/small-up.sh NAME (DRYRUN=1 first) = the OWNER'S harness as is (gs-scaling/gs-single.sh -> gs-cells.sh ->
  p3kit8/kit/mx4-qcell2.sh, md5s 20f63e5b / 6763bdc4 / 1bc91ad2 checked; t8Z.sh 1c66ff79) sourced with kit/env-t8S.sh = his t8Z (TP8,
  cards 0-7, host pool 16384 MiB a rank, PRB off, RSA off, n-gram on disk, sidecar p30t) on the SMALL image with --draft-coupling on
  (his t8Z2 needed off), the TP8 switch file (DROP_SWITCHES ds41_argather, ds41_moe1, draft_lend, ds41_sphc, ds41_sphc_seg,
  ds41_sphc_attn -> 0: the values this engine does not declare), REFA1 = the run's own id/a1.jsonl. ARM=X = coupling off (the DQR fix
  alone). Read: bash kit/small-read.sh NAME. Stop: the harness stops itself after the cells (trap fin); never sweep.stop.
- cells (rule B card check): gs:a1 c1:1:g1 c8:2:b1 c32:1:u1 loadid32:l32 gs:a1b sw:ds1:{"draft_sample":1} gs:a1s loadid32:l32s
  sw:ds0:{"draft_sample":0} cold16000:U1 cold130000:U1 (ARM X without the ds1 part). ~25 min.
- What it must show: plugin 'DSpark lever SD: ... declared (... over 8 rank(s))' + 'lever DQR ... NOT declared: a rank's heads are not a
  multiple of 16'; core 'DFlash/MTP coupled LIVE'; the switch file POST HTTP 200; the check answer; identity a1b / l32 / a1s / l32s each
  0 of 20 differ vs a1 (deterministic + batch-invariant; a1s / l32s = SD's 8-rank step issued at temperature 0 = W1's tokens);
  0 '^E ' lines. Numbers vs t8Z3 (TP8, no speculation): c1 76.7-87.1, c8 240.3, c32 350.0 tok/s, cold 130k 45.36 s; the pair: c1 195,
  c8 461, c32 676. Budget at t8Z2 (coupling off): static 3.19 GiB, experts 23.40 GiB 94 %, KV 751 MiB, host pool 14.23 GiB a rank;
  SD's planes add 0.36 MiB a card (draws 1 KiB + qtemp 128 B + state 23.8 KiB persistent; keys 10 KiB + gathered 80 KiB + scratch 254 KiB
  + count, arena; from the declared shapes at max_seqs 32, block 5, 16,160 vocabulary columns a rank).
- Risk not removable on the workstation: other drafter ops at 8 heads a rank that resolve but refuse at launch. libr4d scan: the only
  head-count launch check in the DeepSeek ops is attn_dqr_body's (now avoided); the stage attention's WMMA form tiles (H + 15) / 16 (8
  heads = half a tile: speed, not a refusal; the TP8 trunk's prefill ran it in t8Z3).
KIT.md5 (kit/):
14cf34b4  ship-small.sh
0fd5398f  env-t8S.sh
dd51643b  small-up.sh
befcd085  small-read.sh

## 29.11. 17:05 COORD 16:55 (2): TP1's stop is lever DHD's head cut, not the unsplit vocabulary -- fixed (plugin 1e883415)
- gs-t1Z2's engine log (gpu03, read): W1 at TP1 = dflash_markov_greedy_f32 (one rank), and RADIANCE_DRAFT_HEAD_CUT=1 is taken because
  rad_draft_head_cut_ok returned 1 unconditionally. At the first cut step (162, the first depth chosen) N = sequences x H < x block, the
  issue's cutw needs d.wfill + Dsp::wcut (the W1 dspark_walk_step forms, world > 1 only) -> false -> the top-K walk's dflash_select reads
  block x sequences candidate rows from a plane of N rows -> RAD_E_SHAPE ('shape this kernel does not serve'). n_vocab 129280 is not the
  cause (the select gathers codebooks by global id at every TP).
- Fix: rad_draft_head_cut_ok = 0 where a real declare took the env without a complete cut walk (line 'lever DHD ...: no cut walk
  declared here'); the core then runs whole blocks (its existing W line). Host declares (libr4d rows kept): TP1 the line; TP4 / TP8 no
  line; TP4 graph fba3f3da + notes identical to the base. Latent, same cause, not fixed: at TP2..TP8 a runtime fn4 dspark_walk 0 with
  draft_head_cut 1 would issue the same short select (cutw needs wsw >= 1) -- the switch files keep dspark_walk 1.
- Not in the image yet (the READY image above is 47f5179a); the next image takes 1e883415 (TP8 unaffected: its cut walk is declared).

## 29.11. 17:07 COORD 16:55 (3): TP4-tied kernels and the route to 12-16 cards (answer)
libr4d scan (rows + launch checks; the plugin's world == 4 gates): ONE launch-time head check in the DeepSeek ops (DQR's heads % 16);
the rest are FOUR-RANK collectives with no 8-rank row, so the plugin falls back to the plain op + all_reduce / all_gather (8-rank rows
exist: ar_oneshot_8rank_exact, ar_twoshot_8rank_exact, ar_gather_8rank). Gains below are the TP4 pair's, from LEVERS rows.
| # | kernel (file) | lever | TP8 today | TP8 needs | TP4 gain | agent time |
|---|---|---|---|---|---|---:|
| 1 | dspark_walk_sample_step (r4d_ds41_wsamp.hip) | SD | DONE 89b44461 (world <= 8) | card check | coupling at all | done |
| 2 | attn_sparse_sink_dqr (r4d_ds41_sparse.hip attn_dqr_body) | DQR | not declared (47f5179a) | an 8-head epilogue (r4d_xor_max<4> DPP over 16 lanes -> 8) + r4d_emu | -2.2..-3.3 us a stage (x3 a pass) | 2 h |
| 3 | dspark_walk_step_ag(_w8)_4rank (r4d_ar_entry / walk) | W1P | not declared | the 8-rank gather tail in the walk step | c8 -41..-51, c16 -20..-29, c32 -15..-18 us a pass | 1.5 h |
| 4 | dspark_walk_run_ag_w8_4rank | WRP | not declared | after 3 | -3..-11 us a pass | 1 h |
| 5 | moe_gather_all_reduce_4rank | ARGATHER | not declared (switch refused) | gather + 8-rank two-shot fused | c4 +2.2 %; 64-row pass -0.1..-0.45 ms | 2 h |
| 6 | sp_rs_rows_4rank_ti8, sp_ag_rows_4rank(_f32) (r4d_ar_sp_rows.hip) | SPHC (P20/25/26) | off: 'the rows collectives are four-rank' | 8-rank halves + the plugin's 'quarter' row shards -> 1 / world (X1 send / recv, SEG boundaries) | colds 16k -7 %, 64k / 128k -5..-6 % | 4-5 h |
| 7 | RSA's one-launch fold (plugin g.world == 4) + the q_b twin slices | RSA (P108) | off (needs 6) | after 6: sidecar slices at 8 (rad-sidecar --slice, existing tool) + fold by world | cold +4-5 % | 2 h + data |
| 8 | ar_mhc_post_collapse_rmsnorm(_w1k)_4rank, ar_hc_write_4rank, ar_gather_hc_write_4rank | AR_PCN / W51 | off | 8-rank forms | measured no gain 10.11. (+0.8 % guard) | skip |
| 9 | ar_rmsnorm_quant_i8_4rank | four-rank junction | off | 8-rank form | (row only) | skip |
| 10 | the WMMA attention tiles of 16 heads ((H + 15) / 16 groups) | trunk + drafter | serves, half a tile idle at 8 heads | an 8-head tile form IF the card profile shows it | unknown: profile first | -- |
Sum for TP4 parity at TP8 (2-7): ~13 h agent + one card window each for 2 / 3 / 5 / 6 (r4d_selftest / a1 + loadid).
Route (one node = gpu03's 8 cards, two nodes = 12-16):
- 12 cards: three TP4 stages = P3K, READY now, zero kernel work, every TP4 lever (1-9) declares (FORM R trades RSA for residency: its
  host budgets put every expert on the cards with RSA off + STEP_BT 512k). TP4 + TP8 two stages needs the TP8 list above for the same levers plus a pipeline whose stages differ
  in TP (crossings carry whole rows, but group facts / slot agreement were only ever compared at equal TP: unknown) -> heavier.
- 16 cards: 2 x TP8 needs (1) + (2) serving (this round), the parity list (~13 h) and the two-node pipeline at TP8 (the pair code's
  KVRAM / PRB / KVIX at TP8: never run); 4 x TP4 stages = P3K's chain at 4 stages (if --pp-stages takes 4: the chain code is N-stage)
  with zero kernel work. Lighter route to 12-16 cards = TP4 stages. TP8 wins only if its per-card decode beats the chain's at equal
  cards: the number to read = this kit's TP8 + MTP cells (c32, ms a step) against P3K's 12-card cells. Today's only TP8 number is
  t8Z3 without speculation: c32 350.0 tok/s on 8 cards (the TP4 one-node pipeline 10,28 + tcp: 335-352 WITH MTP; the pair 676).

## 29.11. 17:15 READY (supersedes 17:00's image; kit / cells / criteria as there) -- plugin 86a644d4 in the image
- plugin ds41-small-arch 86a644d4 (deepseek41.so 23258d1b stripped, 11 warnings = base) = 47f5179a + 1e883415 (DHD capability, TP1's
  stop) + 86a644d4 (lever SD at TP1: one rank, no gather, the keys plane is the next step's). Host declares (libr4d rows kept): TP1 'SD
  declared over 1 rank(s), no gather' + the DHD line; TP4 graph md5 fba3f3da (= 69d5916c, 86571 lines) and plugin notes = 69d5916c's
  (6284 lines); TP8 graph md5 fbb29751 and notes = 47f5179a's (SD over 8 ranks, DQR not declared: heads).
- image: kit/ship-small.sh gpu03 -> radiance-local:ds41-small-86a644d4-89b44461 (image/TAG): bin 9af60f7f, libr4d de20db1f,
  deepseek41.so 23258d1b, small-PROVENANCE; image/ctx.md5 6afb3c9a. The 47f5179a ctx is superseded (never shipped).
- DRYRUN 17:14 again (runs/smdry2/): refuses correctly now -- gpu03 runs [deepseek deepseek-fol] (the owner's tests), MemAvailable 83 GiB
  (< 300), image not shipped; harness md5s unchanged; env resolves TPN 8, cards 0-7, pool 16384, DROP six, REFA1 the run's own a1.
- TP1 on cards (owner's t1Z form: one card, coupling on now allowed): not in the kit (7 tok/s, no use for serving); it would show the
  DHD line, 'SD declared over 1 rank(s)' and no stop at the first cut step.
KIT.md5 (kit/):
b76b63c1  ship-small.sh
0fd5398f  env-t8S.sh
dd51643b  small-up.sh
befcd085  small-read.sh

## 29.11. 17:22 items (4) / (5) / (6) + READY image updated to plugin 715c06b5 (supersedes 17:15's 86a644d4 image)
- (4) BUILT, behind its own env: RADIANCE_DS41_FN4_TAKE_UNDECLARED=1 (plugin 715c06b5) TAKES switch values of levers the declare does
  not hold at all instead of refusing them: ds41_argather (no fused gather: TP8), ds41_moe1 1 (no lever P: t4Z / t8Z), ds41_sphc /
  ds41_sphc_seg (no SP route: TP8), ds41_sphc_attn's level (no SP route) and its RSA bits without RADIANCE_DS41_RSA=1 / RSAP bits
  without RADIANCE_DS41_RSAP=1 (the one-engine 195 -> issued as 3). Each is gated at issue by its own declared ops (MoeFP8::op_gar,
  g_sw_p1_ok, Model::sphc / sp_seg / sp_ag_*, rsa_now / rsap_now's env), so the issue is the declare's; rad_fn4_value reports it.
  Still refused: a level above a DECLARED one, RSA / RSAP bits with the env set but no route, malformed values. draft_lend 1 is the
  CORE's refusal (no drafter slab to lend: a static plan) -- not touched. Host test tools/fn4take.cpp (dlopen the .so, 23 cases,
  out/fn4take.txt): env unset 69d5916c = 715c06b5 in all 23; env set 9 more taken (argather 48 / 64, moe1 1, sphc 768, seg 4,
  attn 3 / 64 / 195 / 51), still refused attn 240 / 256, seg 16, moe1 2, argather -1. Host declares: TP4 graph fba3f3da + notes = base,
  TP8 graph fbb29751 with the env set or unset. Kit: TAKE=1 bash kit/small-up.sh NAME = the env instead of the drop list
  (DROP_SWITCHES=draft_lend only): the ov1 file and gs-cells' kept / dr sets POST whole.
- (5) BUILT: TP1 --draft-coupling on (plugin 86a644d4, lever SD at one rank, no gather). Plus TP1's real stop (1e883415, entry 17:05).
- (6) PRICED, not built: --num-speculative-tokens is locked to the drafter's trained block (dsp_config: ctx->max_spec != dspark.block_size
  -> RAD_E_UNSUPPORTED). 3 / 4 proposals a step are served TODAY by the short block (tp8 loop D18): RADIANCE_DS41_DSPARK_SHORT=3 (or 4)
  with --draft-short-from 1 (Scheduler::short_block_on: decoded >= from -> on; every decode step) at --num-speculative-tokens 5 --
  zero build, one card cell to read (acceptance, tokens a step, tok/s at c1 / c8 / c32 vs 5; s19 already runs SHORT=2,3 from 12
  sequences). Making the option itself take 3 / 4 = core: a block drafter's --num-speculative-tokens N below its own block -> its short
  block N from one sequence (when declared), plugin: dsp_config takes N < block and adds N to the short blocks; ~1 h agent + engine_e2e
  + one card cell. Exact either way (rule A: the trunk verifies; drafts change acceptance only).
- image: kit/ship-small.sh gpu03 -> radiance-local:ds41-small-715c06b5-89b44461 (image/TAG): bin 9af60f7f, libr4d de20db1f,
  deepseek41.so 36034efd (ds41-small-arch 715c06b5), small-PROVENANCE; image/ctx.md5 e0181661. 47f5179a / 86a644d4 ctxs superseded.
- DRYRUN 17:21 (runs/smdry4, TAKE=1 runs/smdry3): as 17:14 (gpu03 busy with the owner's deepseek / deepseek-fol, 83 GiB available:
  refused correctly); env resolves as before, TAKE=1 adds the env to ENVSET and drops only draft_lend.
KIT.md5 (kit/):
924ea9fa  ship-small.sh
d58f5640  env-t8S.sh
90f07ae7  small-up.sh
befcd085  small-read.sh

## 29.11. 17:23 round 1 end -- DONE for the workstation (READY for cards); nothing left to build before the TP8 card numbers
- Branches: libr4d ds41-small-lib 89b44461 (off 659c2ba1), plugin ds41-small-arch 715c06b5 (off 69d5916c: 47f5179a SD at <= 8 ranks + DQR
  heads why, 1e883415 DHD capability, 86a644d4 SD at TP1, 715c06b5 FN4_TAKE_UNDECLARED). No core branch (core unchanged: the core suites
  are the base's; not re-run, no baseline re-runs). merge-tree: ds41-p3k-arch + ds41-small-arch clean (37ab4b4c), ds41-xpf-lib +
  ds41-small-lib clean (26d52825). Every commit may go into the combined image (COORD 17:23).
- Host tests vs base: r4d_emu ds41wsamp 185 cases 0 failures (base 105 / 0, its 105 lines identical); tools/fn4take 23 cases env unset
  = base; plugin header tests ds41_layers_test (18 cases, 357,914 checks) / ds41_pmm_test ok (headers unchanged); host declares: TP4
  graph md5 fba3f3da = base (86,571 lines), TP4 plugin notes = base (6,284 lines, libr4d rows kept); TP8 graph fbb29751 (85,204 lines).
- READY: image radiance-local:ds41-small-715c06b5-89b44461 (ship-small.sh gpu03; ctx.md5 e0181661), kit small/kit (KIT.md5 above:
  ship 924ea9fa, env d58f5640, up 90f07ae7, read befcd085); needs gpu03's 8 cards free and >= 300 GiB available; ~25 min of cells.
- Disk: build/small/bld-lib (reflink of kvix/bld-lib; own objects o-small 31 MB + lib-small.so 201 MB), out/ ~0.2 GB; /home 33 GB free.
- Next (after the card run): if TP8 + MTP serves and a1 / loadid hold, the card profile (PF_OPS / step log) ranks the parity list
  (17:07 table); if another drafter op refuses at 8 heads, its why-chain fix is the next round.
