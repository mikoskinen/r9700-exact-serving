# ALL track STATE (dev1129 combined image; newest at the bottom)

29.11. 17:40 round 1 start. Read README / COORD (to 17:55) / p3k / kvs / xpf / small / prb STATE.md (prb: no 'PRB FINAL' yet; committed head
8a183112 = d0847b9b + LLP). No 'do not merge' note in any track.
Branches (shared repo ~/gpu/ds41/exl3/radiance; worktrees ~/gpu/ds41/exl3/radiance-all-{core,lib,arch}):
- engine ds41-dev1129-all b8b99d07 = ds41-pp-dev-kvix 64fac292 + merge ds41-prb-core 8a183112 (abea73ca) + ds41-p3k-core ccf254b3 (64b2c559)
  + ds41-kvs-psr 27f82e2f (e69e0744) + ds41-xpf-core cced77c8 (b8b99d07; the one conflict tests/place_test.cpp's end: both kept, 173 TEST
  cases = 168 base + 2 prb + 3 xpf). No other track added an fn4 switch: xpf_klist stays 136 (prb's PLG uses pp_prb_x bits 26-30).
- libr4d ds41-dev1129-all-lib a496ed43 = 659c2ba1 + merge ds41-xpf-lib 11230764 (a3889d6d + its tests-only commit: test_mxfxsp) + ds41-small-lib
  89b44461; tree 26d52825 = small's merge-tree check.
- plugin ds41-dev1129-all-arch 8f2ac486 = 69d5916c + merge ds41-p3k-arch ee5ad57e + ds41-small-arch 715c06b5; tree 37ab4b4c = small's check.
Build dir ~/gpu/ds41/exl3/build/all/bld = reflink of build/p3k/bld (ccf254b3's objects; 31 files differ: worktree mtimes copied from
radiance-p3k-core for the rest). Building bin/radiance + bin/rad-convert + the suite tests (all/build/nj.sh, log all/out/build-1.log).
29.11. 17:49 built (all/out/build-1.log, 86 steps 216 s, rc 0): bin/radiance + rad-convert + suite tests in build/all/bld; plugin
deepseek41.so 05cda91b stripped (build/archbuild.sh, 11 warnings = base); r4d_emu xkpcopy 668 checks 0 failure(s) (= xpf). libr4d building
(lib/alllib.sh all = xpflib.sh's method + small's wsamp TU). ctx all/image/ctx: bin 7d3403c3 (strip --strip-unneeded; the method check: the
workstation strip on build/kvix/bld's bin = 9af60f7f = the base image's). Host suites starting: build/suites-all.sh full1 -> out/tests/full1.sum.
29.11. 18:09 built + host-checked; pp_e2e shards running (full1 since 17:48; 0 + 1 in parallel, 2 after the serial set).
- libr4d a496ed43 -> libr4d.so 197749b3 (lib/alllib.sh all, 429 s): every recompiled object = its track's byte for byte (r4d_moe_mxf /
  r4d_ds41_ggml = xpf's o-xsp; r4d_ds41_wsamp / r4d_rows = small's o-small; ar_entry / sp_rows / oneshot / sparse = both) -> by construction
  xpf's XSP lib + small's wsamp lib (no own control build: each track's control = 402f0bc5 with the same method).
- Host suites (full1, b8b99d07; FAIL lines vs base, p3k's runner): pp_chain 380 / 17 cases 0, config 3,005 / 73 0, node_link 11,753 / 21 0,
  kvram 3,486 / 23 0 (= kvs 27f82e2f), sched 160,487 / 412 0 (= prb 8a183112), pp_switch 8,549 / 44 0 (= prb 8,493 / 43 + xpf's case),
  runtime 346,334 / 94 0, device 98,702 / 71 0, engine_e2e 2,238 / 67 0, mem 123,027 / 234 0, place 11 (the base's 11 lines, same names),
  build 36 (= p3k's lines: the base's -b log); plugin ds41_chain_test 79 / 4 0. (kvix's runner counts mem 47 / build 2 on the base; under
  p3k's rt.sh runner the base form gives mem 0 / build 36 -- same runner here.) r4d_emu: xkpcopy 668 / 0, mxfxsp 48 + 335 + 184 + 131 + 335
  / 0 (xpf's five env sets), ds41wsamp 185 cases / 0, ds41kvix 998 / 0, ds41idx 534 / 0, ds41i9b 53 / 0.
- Host declares (host/hostdg.log, image ds41-pt-pwd-rsa-63cf3c3d + ctx bin / so / lib): s19's pair env (kvs's set) leader af964c7c / follower
  1ccef84b unset AND with PSR + slots 1081344 + BT 262144 + LLP-T 131072,0 + LLP-H 1 + PRB_X 1163892603 + KEEP_FROM 20 + XKP 31 + KPRIO + XSP 8
  (= base); sorted error logs = kvs's base declare but the DHD capability lines (small 1e883415: on the host backend without libr4d rows no W1
  walk is declared -> 'no cut walk declared here'; with RADIANCE_TEST_HOST_DEVICE_ROWS=libr4d at TP4 the notes = the base's, below).
  TP4 one engine (small's hostdg8.sh) graph fba3f3da (= base), TP8 fbb29751 (= small's), plugin notes with libr4d rows = small's base4r /
  g4r / g8r but '112 options at their default' (110: the core's two chain options --pp-stages / --pp-peers) and host RAM lines.
  FORM R three-stage budgets (host/p3k, p3k's hostbud): budget blocks = p3k's line for line; with p3k's c19 control logs the margins are
  p3k's +1.51 / -0.22 / +0.07 GiB (STEP_BT 512k +1.94 / +0.21 / +0.50); with a fresh c19 control the leader reads +1.54 (p3k's stored c19
  log is an EXPERTS_FIRST variant: control static 3.21 vs 3.25 GiB), stages 1 / 2 unchanged.
- ctx all/image/ctx (Dockerfile FROM ds41-dev-kvix-b9edb704; bin 7d3403c3, libr4d 197749b3, deepseek41.so 05cda91b, provenance bd26e937;
  ctx.md5 74484142); tag radiance-local:ds41-dev1129-all-b8b99d07-a496ed43-8f2ac486 (kit/TAG). No local docker build (the base image is
  not on the workstation; the declares ran this ctx's three files mounted).
- kit all/kit: ship-all.sh, capnow.sh (read-only caps), pair/ (agx-all.sh FORM B / H / PSR / C2 / L / C / P / PB / A+B, mkenv-all.py =
  the tracks' env files word for word, read-all.sh), p3k/ (p3k's kit, IMG = kit/TAG), tp8/ (small's kit, IMG = kit/TAG, ARM Z = t8Z3's
  form), README-ASENTAJA.md. dryrun-all.sh PASS 18:04 (both nodes 300 W / 0 mV now; gpu03 runs the owner's deepseek).
- FOUND (kit bug avoided): s19's run1 post 2 sets ds41_wmk 40019 (DQ64 bit); xpf's XSP arms 80019 / 19 would drop DQ64 after the posts ->
  H's post 2 -> 120019 and arms 120019 (XSP off) / 40019 (XSP on).
29.11. 18:49 pp_e2e full1 done (b8b99d07): shard 0 6,566 checks / 69 cases 0 FAIL (3,285 s), shard 1 5,896 / 68 (1 skipped) 0 FAIL
(2,987 s), shard 2 6,919 / 68 0 FAIL (2,644 s) = 205 cases 19,381 checks 0 FAIL (kvs's full1 on the base line: 203 / 19,276; the base's
own full1 had load FAILs in shards 1 / 2 that passed alone). Lib link line = small's word for word (and xpf's but r4d_ds41_wsamp's object
from the rebuilt dir), so with the byte-equal objects the combined lib is the tracks' union by construction. Local load check: the ctx bin
with the ctx lib / so mounted lists --pp-stages / --pp-peers; 22 lever texts (PSR / LLP / XKP / PLG / PHK / SBF). Relinked test binaries
debug-stripped (mtimes kept) -> /home 31.5 GB free. LEVERS row ALL1129 appended. build/mkctx.sh remakes ctx + TAG + env files + KIT.md5
(re-run 18:08: ctx.md5 unchanged).

## READY-1 radiance-local:ds41-dev1129-all-b8b99d07-a496ed43-8f2ac486 (29.11. 18:49)
Heads: engine ds41-dev1129-all b8b99d07 (prb part = ds41-prb-core 8a183112; no 'PRB FINAL' line yet), lib ds41-dev1129-all-lib a496ed43,
plugin ds41-dev1129-all-arch 8f2ac486. ctx ~/gpu/ds41/tp8/dev1129/all/image/ctx (ctx.md5 74484142: bin 7d3403c3, libr4d 197749b3,
deepseek41.so 05cda91b, provenance bd26e937, Dockerfile 06b29851 FROM radiance-local:ds41-dev-kvix-b9edb704).
Kit ~/gpu/ds41/tp8/dev1129/all/kit (KIT.md5 5f581593; README-ASENTAJA.md 4d73a71a): ship-all.sh be31b95f (NOT run), capnow.sh b13f44e1,
dryrun-all.sh cd0c661d (PASS 18:04: both nodes 300 W / 0 mV, gpu03 runs the owner's deepseek, image not shipped), pair/agx-all.sh 73e90263
+ mkenv-all.py ce87ab11 + read-all.sh 833411eb + env/ (B H PSR C2 L C P PB), p3k/ (p3k-up.sh 4d7a1d93, rest = p3k's md5s), tp8/
(small-up.sh 8b4d5306, env-t8S.sh f1a96c95). Order for the installer: gpu03 first -> ship gpu03, TP8 ARM Z (if cap != 210 W) + S;
both nodes -> ship gpu02, pair B (if cap != 210 W) / H / PSR / C2 / L / P / PB, then three stages (p3k/p3k-up.sh). References in the
README table (210 W / -50 mV: s19 206.5 tok/s, t8Z3, pair c32 676; another cap: that cap's B / Z start).
Round 2: wait for 'PRB FINAL <commit>' in prb/STATE.md, merge it, rebuild (build/nj.sh same targets), re-run the suites it touches
(sched / place / pp_switch / kvram / engine_e2e / pp_e2e + pp_chain), re-declare (host/dgall.sh unset + set), build/mkctx.sh, dryrun-all.sh.

29.11. 18:55 round 2 start. No 'PRB FINAL' line yet (prb/STATE.md last entry 17:44 READY round 2 = 8a183112, the head already merged in
b8b99d07). prb's round-2 agent is alive, waiting on its own t5 host set (pp_e2e shard 2 since 18:37, 24 / 68 cases at 18:44). Waiting in
the background for 'PRB FINAL' or the prb workflow's result. If FINAL = 8a183112: the engine is unchanged -> no rebuild / re-run (no
baseline re-runs); READY-FINAL = READY-1's tag. If FINAL is a newer commit: merge into ds41-dev1129-all, nj.sh, suites it touches + pp_e2e,
dgall.sh unset + set, mkctx.sh, dryrun-all.sh.

29.11. 19:22 round 2. prb's workflow returned DONE at 19:19 (journal) without a 'PRB FINAL' line in prb/STATE.md (its 19:20 entry: ROUND 2
END, ds41-prb-core 8a183112, tree clean; t5 host set at 8a183112 complete, 0 FAIL, pp_e2e shard 2 6,807 / 68). COORD 19:27: PRB FINAL =
8a183112, already merged in ds41-dev1129-all b8b99d07 (git merge-base --is-ancestor: yes) -> READY-FINAL = READY-1's tag; no rebuild, no
re-run (the same engine commit; no baseline re-runs). COORD 19:25: gpu02's overlayfs takes at most 441 layers and kvix-b9edb704 has 441
there, so the ctx FROM kvix failed on gpu02 ('mount options is too long'). The coordinator made image/ctx-ars (FROM ds41-dev-ars-6fdcc290)
and gave ship-all.sh CTX / BASE / MD5 settings (ship-all.sh 5f0b0822; the old copy is ship-all.sh.bak-1925).
Checked ctx-ars here: ctx-ars.md5 73ad0a50 passes (md5sum -c); Dockerfile 93631982 = tp8/kvix/ctx's (FROM ars + COPY opt); the three
binaries = ctx's (7d3403c3 / 197749b3 / 05cda91b, mode 755); the 7 provenance texts (kvix + r126 / r128 / r142-r145) = tp8/kvix/ctx's md5
for md5 (mode 644), + dev1129-all-PROVENANCE bd26e937. So ars + ctx-ars = ars + kvix's layer + ctx, file for file. (The provenance text's
first line still says 'FROM kvix-b9edb704': true for gpu03's image, a text inaccuracy for gpu02's; left as is so the md5 lists stay valid.)
Read-only on the nodes: gpu02 has the tag, image id ad8129c5, 441 layers, built 19:18 (FROM ars); gpu03 has it, image id da3d48a8, 422
layers, built 19:12 (FROM kvix), and runs container 'deepseek' from it (the coordinator's TP8 ARM S t8A-s, kit/tp8/runs/t8A-s 19:13).
Edited ship-all.sh: bash -n OK; DRYRUN=1 CTX=ctx-ars BASE=ars MD5=ctx-ars.md5 gpu02: local checks pass, REFUSED only because the tag
already exists (correct). dryrun-all.sh PASS 19:11:57 (the coordinator's run, dry/dryrun-all.out). README-ASENTAJA.md: the image paragraph
and ship lines now say the two layer forms (gpu02 ctx-ars command written out) -> b721088f; KIT.md5 regenerated -> 3c3f2f80 (changes:
README 4d73a71a -> b721088f, ship-all.sh be31b95f -> 5f0b0822; every other entry unchanged). Disk /home 31 GB free.

## READY-FINAL radiance-local:ds41-dev1129-all-b8b99d07-a496ed43-8f2ac486 engine ds41-dev1129-all b8b99d07 / lib ds41-dev1129-all-lib a496ed43 / arch ds41-dev1129-all-arch 8f2ac486 (29.11. 19:22)
engine b8b99d07 = ds41-pp-dev-kvix 64fac292 + ds41-prb-core 8a183112 (= PRB FINAL) + ds41-p3k-core ccf254b3 + ds41-kvs-psr 27f82e2f +
ds41-xpf-core cced77c8; lib a496ed43 = 659c2ba1 + ds41-xpf-lib 11230764 + ds41-small-lib 89b44461; arch 8f2ac486 = 69d5916c + ds41-p3k-arch
ee5ad57e + ds41-small-arch 715c06b5. Host results = READY-1's (0 new FAIL; pp_e2e 205 cases / 19,381 checks 0 FAIL; declares = base).
ctx (gpu03, FROM kvix-b9edb704) image/ctx.md5 74484142; ctx-ars (gpu02, FROM ars-6fdcc290) image/ctx-ars.md5 73ad0a50; same three
binaries bin 7d3403c3 / libr4d 197749b3 / deepseek41.so 05cda91b. Shipped by the coordinator: gpu02 ad8129c5 (441 layers), gpu03 da3d48a8
(422 layers). Kit ~/gpu/ds41/tp8/dev1129/all/kit, KIT.md5 3c3f2f80, README-ASENTAJA.md b721088f.
(stamp note: the LEVERS row ALL1129-F and the COORD line say 19:30; the wall clock was 19:22 -- both are append-only, left as written.)
