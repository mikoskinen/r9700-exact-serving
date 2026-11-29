# DeepSeek: engine dev tracks from the 29.11. handover (coordinator, 29.11.2026 14:45)

Source of the work list: ~/gpu/HANDOVER-2026-11-29.md section 5 (+ attachments ~/gpu/handover-2026-11-29/).
Four tracks, one directory each: p3k/ (three-stage pipeline on the current line), prb/ (PRB policy + block tables),
kvs/ (on-card KV slots -> experts), xpf/ (expert host path: copy mechanism + prefetch).
Each track keeps STATE.md (newest entry at the bottom, wall-clock time). The coordinator writes COORD.md here (newest at the bottom):
read it at the start and between steps.

Common rules (short; method and history already exist -- do not write new rule files):
1. Read first: ~/gpu/TESTING.md (method), ~/gpu/ds41/tp8/loop/README.md section LEAN MODEL, the handover, and your lever's
   history in ~/gpu/LEVERS.md (2.7 MB: grep it, do not read it whole).
2. MACHINES ARE NOT AVAILABLE: gpu02 and gpu03 run the owner's tests until he releases them. No card use, no docker
   run / load / rm / image ship, no writes on gpu02 / gpu03 / xmg. Read-only ssh (cat / ls / grep of logs and run files) is fine.
   Card work = a kit + DRYRUN + a READY entry in your STATE.md; the coordinator runs it after the release (COORD.md says when).
3. Base = the handover's recommended image radiance-local:ds41-dev-kvix-b9edb704: engine ds41-pp-dev-kvix b9edb704
   (worktree ~/gpu/ds41/exl3/radiance-pp-dev-kvix; 64fac292 above it is tests only), libr4d 659c2ba1
   (radiance-pp-dev-kvix-lib), plugin 69d5916c (radiance-pp-dev-kvix-arch). Own branches with your track prefix
   (ds41-p3k-*, ds41-prb-*, ds41-kvs-*, ds41-xpf-*), own worktrees, own build dir (reflink copy of an existing one).
   Never commit to the base branches or another track's branch.
4. Exact only: every lever deterministic + batch-invariant vs its own reference, same outputs as the base by construction or by
   host test; unset switch = the base word for word. A non-exact idea is written down and priced, not built.
5. Workstation disk: ~55 GB free on 29.11. Keep >= 30 GB free; at most one local image per track; remove your own scratch trees.
6. Host tests: the suites your change touches + pp_e2e / engine_e2e / config_test / kvram_test / r4d_emu as relevant;
   report FAIL counts vs the same suites on the base.
7. Registry: one row per lever in ~/gpu/LEVERS.md, appended with the shell only (cat >> ~/gpu/LEVERS.md <<'EOF' ... EOF),
   never with the Edit tool (other tracks append too). Write STATE.md before any long build / test and at the end of a round.
8. Numbers with units and their reference. No baseline re-runs.
