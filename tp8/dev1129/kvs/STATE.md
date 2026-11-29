# KVS track (dev1129): on-card KV slots -> experts. Newest entry at the bottom.

## 29.11. 14:58 round 1 -- read-in done, ledger built, lever chosen
- Read: dev1129 README / COORD, HANDOVER-2026-11-29 (s19/s20), LEVERS KVRAM / KVIX / D136 KMS / D138 / D138-KSL / NBT / D100 / D125 KVTAIL,
  tp8/kvram/DESIGN.md + STATE.md, tp8/kvix (provenance, host declares), kv-offload-research.md, FINDINGS 7345 (bytes a token by group).
- s19 logs copied read-only: kvs/logs/s19-lead.log.gz (gpu02), s19-fol.log.gz (gpu03), s19-start-lead.txt.
- Code read (base b9edb704 / lib 659c2ba1 / arch 69d5916c): residency.cpp plan_step (mandatory prompt residency, decode tails +
  DEC_MB promotions, victims), libr4d ds_centry (every latent reader: slot or mirror row in place), latent_gather (decode: the
  selected entries once a (row, selection) a index-source group, TDD shares a sequence's rows), latent_unpack (prefill plan of the
  newest LATUNPACK x T entries; older selections read by the WMMA tiles per row and layer -> why prompt steps need residency).
- Ledger + lever: see LEDGER.md (this dir). Next: build lever PSR on ds41-kvs-psr (core residency policy only), kvram_test cases,
  carve declare at s19, kit + DRYRUN.

## 29.11. 15:02 building lever PSR
- Branch ds41-kvs-psr (worktree ~/gpu/ds41/exl3/radiance-kvs-psr, cut at 64fac292 = b9edb704 + KVIX tests), build dir
  ~/gpu/ds41/exl3/build/kvs/bld (reflink of kvix/bld; worktree mtimes copied from the base worktree), container kvs-build.
- Code (uncommitted until the suites pass): core/kvram/kvram.{h,cpp} RADIANCE_KVRAM_PSR; residency.{h,cpp} (step 5 skipped,
  victims ranked done-before-prefilling, need / over / victims stats, stop-line PSR part); engine_bringup.cpp start line;
  tests: kvram_test 4 PSR cases; pp_e2e kvram case + 3 PSR arms + PSR control (ctl 1 under PSR).
- Building bin/radiance + tests/kvram_test + tests/pp_e2e_test (ninja -j 12), then kvram_test, pp_e2e kvram case.

## 29.11. 15:08 built + kvram_test green; pp_e2e kvram case running
- bin/radiance + tests built in kvs/bld (15:03). kvram_test 22 cases 3072 checks 0 FAIL (base suite 18 cases + 4 PSR cases);
  log kvs/host/kvram_test-psr2.log. Next: pp_e2e kvram case (3 PSR arms + PSR control), then the suites, then dg + kit.

## 29.11. 15:20 pp_e2e kvram case green; committed 7af74772; full suites next
- Commit ds41-kvs-psr 7af74772 (= the built + tested tree). pp_e2e kvram case 402 checks 0 FAIL (274 s): 3 PSR arms 0 of 16 requests
  differ from one plain process, KV checks 0 differ, verify clean, PSR start / stop lines; PSR control (copy skipped) caught (134 verify E).
- Host declares (kit/dgkvs.sh): PSR bin unset / set lead af964c7c, fol 1ccef84b = KVIX's published.
- ctx (kvs/ctx: bin 0f6bbfeb stripped) + kit/ship-kvs.sh + kit/mk-env-psr.sh (DRYRUN both nodes' s19 envs: exactly IMG, IMGID, 2 slot lines,
  PSR in PPENV, ALLOWDIFF) written. LEDGER.md written. Next: kit/testskvs.sh full suites, then READY + LEVERS row.

## 29.11. 15:20 d801017b (the PSR part's need histogram) built in kvs/bld2: kvram_test 3,072 / 0 FAIL, pp_e2e kvram case 402 / 0 FAIL
- ctx bin -> 868c8e15 (d801017b, stripped); provenance / ship-kvs.sh / mk-env-psr.sh renamed to radiance-local:ds41-kvs-psr-d801017b.
- Host declares with 868c8e15 unset / PSR set: leader af964c7c, follower 1ccef84b (= KVIX's published). kit/dryrun-kvs.sh: DRYRUN PASS
  (host/dryrun1.out; env-s25-psr gpu02 a375fac7 / gpu03 68f25a50 with IMGID DRYRUN000000 -- the real files carry each node's image id).
- Full suites (kit/testskvs.sh full1, on 7af74772's binaries in kvs/bld) running since 15:11.

## 29.11. 15:34 27f82e2f (KVIX pinned-max sizing stat) -- the image candidate
- ds41-kvs-psr: 7af74772 (lever PSR) + d801017b (need histogram) + 27f82e2f (KVIX strict slots pinned at most; check() holds the count).
  Built in kvs/bld2: kvram_test 23 cases 3,486 checks 0 FAIL; pp_e2e kvram case 0 FAIL (335 s); kvix case running.
- ctx bin -> fcad301a (27f82e2f stripped); tag radiance-local:ds41-kvs-psr-27f82e2f; DRYRUN PASS (host/dryrun2.out: env gpu02 76d1711a /
  gpu03 bae3c08b at IMGID DRYRUN000000); host declares psr3-* unset / set = af964c7c / 1ccef84b.
- full1 (7af74772): engine_e2e 2,238 checks 0 FAIL; pp_e2e 2 shards running (104 cases 0 FAIL at 15:33). Plan: full2 at 27f82e2f in kvs/bld.

## 29.11. 15:57 waiting on tests; READY entry drafted (kit/READY-entry.md), LEVERS row drafted (kit/levers-row.txt)
- 27f82e2f in kvs/bld2: pp_e2e kvram + kvix cases 492 checks 0 FAIL (1,331 s); now the other four KVRAM pp_e2e cases (d114, d115, kvf,
  p98b). full1 (7af74772): engine_e2e 0 FAIL, pp_e2e 136 cases 0 FAIL at 15:56, serial suites after.

## 29.11. 16:44 ROUND 1 END -- lever PSR READY for cards (no card used)
- Branch ds41-kvs-psr (worktree ~/gpu/ds41/exl3/radiance-kvs-psr): 7af74772 lever PSR + d801017b need histogram + 27f82e2f KVIX
  pinned-max stat, on ds41-pp-dev-kvix 64fac292. Build dir ~/gpu/ds41/exl3/build/kvs/bld (= 27f82e2f; container kvs-build, stopped).
- Host tests: full set at 7af74772 (host/tests-full1.out): pp_e2e 203 cases 19,276 checks 0 FAIL, engine_e2e 2,238 0 FAIL, kvram 3,072,
  sched 160,263, runtime 346,334, device 98,702, advance 73,663, kv_window 52,618, pp_switch 8,448 0 FAIL; mem 47 / build 2 / place 11
  FAIL lines = the base's own (identical sorted FAIL-line md5s vs KVIX's full1). At 27f82e2f (host/tests-27f-serial.out,
  pp_e2e-kvix-kvram-psr3.log, pp_e2e-kvram4-27f.log): kvram_test 23 cases 3,486 0 FAIL, every KVRAM pp_e2e case (kvram, kvix, d114,
  d115, kvf, p98b) 849 checks 0 FAIL, serial set the same counts. Logs host/suite-logs/.
- Host declares (host/hostdg.log psr3-*): bin fcad301a unset and PSR set -> leader af964c7c / follower 1ccef84b = KVIX's published.
- VRAM (LEDGER.md 3): SLOT 3,145,728 -> 1,081,344 frees 1,134 MiB = 1.107 GiB a card on both nodes (8.86 GiB over 8 cards); pool leader
  3.60 -> 2.49, follower 3.25 -> 2.14 GiB. LEVERS row KVS-PSR appended.
- Removed: kvs/bld2 + container kvs-build2 (folded into kvs/bld). Disk 33 GB free at 16:45.
- Open (need the cards, LEDGER.md 4): per-source staging / decode hot set / KVIX at the live need / a step-composition guard -- each only
  if s25's own counters ask for it.

## READY (KVS lever PSR, 29.11.2026) -- cards none yet; for the coordinator after the owner releases gpu02 / gpu03

What: lever PSR (RADIANCE_KVRAM_PSR=1, both nodes) + RADIANCE_KVRAM_SLOT_TOKENS 3,145,728 -> 1,081,344 on the s19 configuration:
the latent slot cache serves prompt steps only, decode rows read the rest from the host mirror in place (LEDGER.md sections 2-3).
Own quantity: -1.107 GiB of KV a card on both nodes (latent slots 1,728 -> 594 MiB; pool leader 3.60 -> 2.49 GiB, follower 3.25 ->
2.14 GiB) that goes to the experts (A on the s19 / s20 carve rows). Exact by construction; host tests in STATE.md.

Image: radiance-local:ds41-kvs-psr-27f82e2f = ONE layer FROM radiance-local:ds41-dev-kvix-b9edb704 (on both nodes) with bin/radiance
fcad301a (ds41-kvs-psr 27f82e2f, stripped); libr4d 402f0bc5 / deepseek41.so 0ac1b995 stay the base's. Context ~/gpu/ds41/tp8/dev1129/kvs/ctx
(Dockerfile 06b29851, provenance 32a7fde1).
Kit (~/gpu/ds41/tp8/dev1129/kvs/kit): ship-kvs.sh 789b1912, mk-env-psr.sh 29eb0851, dryrun-kvs.sh 15a7fa25 (workstation DRYRUN PASS,
host/dryrun2.out), dgkvs.sh 764e3224 (host declares).

Steps (machines released; the s19 runner and switch file as in the handover):
1. From the workstation, one node at a time: `bash ~/gpu/ds41/tp8/dev1129/kvs/kit/ship-kvs.sh gpu02` then `... gpu03` (one zstd stream at
   20 MB/s; refuses without the base or with the tag present). Readback must print bin/radiance fcad301a, libr4d.so 402f0bc5,
   deepseek41.so 0ac1b995.
2. Copy kit/mk-env-psr.sh into ~/gpu/ds41/tp8-s4/kit/ on both nodes and run there:
   `cd ~/gpu/ds41/tp8-s4/kit && bash mk-env-psr.sh env-s19-prb0.sh env-s25-psr.sh` (reads that node's image id; the diff vs s19 must be
   the DRYRUN's 8 words: IMG, IMGID, the two KVRAM_SLOT_TOKENS entries, RADIANCE_KVRAM_PSR=1 in PPENV, env RADIANCE_KVRAM_PSR in ALLOWDIFF).
3. ONE AgentX arm, s19's method (20 min, 32 sessions, full set): `run1.sh s25-psr env-s25-psr.sh '{"pp_prb_x":0}'`.
4. Read (both nodes' engine logs + the client export), against s19-prb0 (206.5 tok/s, 473 requests, ITL 93.5 ms, TTFT p50 / p90
   1.91 / 16.55 s; repeat s21 189.1 = the noise width):
   - own quantity first: the start lines 'vram split ... weights X GiB (experts Y GiB), KV cache Z GiB' (want experts ~21.0 vs 19.95 GiB,
     kv 2.49 / 2.14 vs 3.60 / 3.25 GiB) and 'kvram: ... decode promotions off (lever PSR ...'; the 'live' lines' experts resident % vs s19's 60-66 %;
   - the leader's 'kvram at the stop' line: 'prompt blocks left in place' (want 0), the PSR part -- largest step's mandatory need, steps
     past a group's slots (want 0), the need histogram (512k / 1M / 1.5M / 2M / 3M), victims done / prefilling, KVIX slots pinned at most
     (of 12,582,912: sizes the strict cache next); decode rows on a sequence not wholly resident (~100 % expected); promoted GiB a rank vs
     s19's 68.32;
   - then client tok/s, requests, ITL, TTFT p50 / p90.
5. Fallback (only if step 4 shows steps past the slots or prompt blocks left in place > 0): the same arm with
   `bash mk-env-psr.sh env-s19-prb0.sh env-s26-psr15.sh 1572864` (-0.844 GiB a card instead of -1.107).
Unset RADIANCE_KVRAM_PSR = the base program (host declares equal); removing the image: `docker rmi radiance-local:ds41-kvs-psr-27f82e2f`.
