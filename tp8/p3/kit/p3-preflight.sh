#!/bin/bash
# p3-preflight.sh S2_BUS... (P3 build 26.11.2026; FROM THE WORKSTATION, once the four switch cards are in gpu03) -- the reads that
# must pass before the first chain start (p3-up.sh), in this order; stops at the first that fails:
#   1. the hardware checklist (twelve-card prep kit/check12.sh, its steps 1-10: tree / link speed + width / BAR0 / KFD, switch ids,
#      boot log, the root reads (ACS, AtomicOps; SUDO=1), caps 210 W on all 8, bw4 on all 8 and on the four switch cards, link
#      soak, the 8-rank exact all-reduce, the NIC) -- its summary lines;
#   2. THE P2P GATE: the switch-only ring of step 7 (four switch cards, each -> the next at once). In-switch peer writes give
#      ~4 x 26 GB/s; <= ~30 GB/s means the PEX88096 does not route P2P downstream (ACS redirect on, or a turnaround through the
#      uplink): stage 2's every 4-rank collective would then cross the one x16 uplink (pricing b: prefill ~16.2-17.8k tok/s, not
#      ~19.5-21.8k). STOP and fix that first (amd_iommu=off or pci=disable_acs_redir=<the PEX downstream ports>: the owner's root
#      change, a reboot) -- the chain start is not run on a redirected switch;
#   3. the 15-layer fit (pricing b's A15 question): p3-fitcheck.sh on the switch cards (one strict-mode group, every expert
#      resident at --host-pool-mib 0, VEF unset) with twins on, then RADIANCE_DS41_TWIN=0 -- the start's budget lines say fits or
#      'fits in no tier'. The host declares (tp8/p3/hostdg) say: 15 layers SHORT 282 / 401 MiB with twins, fits (+0.50 / +0.38
#      GiB) without; 14 layers fit (+1.54 / +1.41 GiB).
#   4. (the pair agent's, a READY entry in the README) today's pair with its follower on the four switch cards: the follower's
#      c16 pass wall against START 34's 38.9 ms and its 4-rank all-reduce ms in the stamps at decode (48-row, ~480 KB) and
#      prefill (4,096-row, ~40 MiB) sizes -- the switch group's collectives in situ.
# Env: H (gpu03), SKIP ("3" skips the fit starts), CHECK12 (path).
set -u
[ $# -eq 4 ] || { echo "usage: p3-preflight.sh BUS BUS BUS BUS (the four switch cards on gpu03, BB:DD)"; exit 2; }
K=$(cd "$(dirname "$0")" && pwd); TS=$(date +%m%d-%H%M); OUT=$K/runs/preflight-$TS; mkdir -p $OUT
C12=${CHECK12:-$HOME/gpu/ds41/tp8/twelve-card-prep-1126/kit/check12.sh}
echo "== 1. check12.sh $* (output $OUT/check12)"
OUT=$OUT/check12 bash $C12 "$@" > $OUT/check12.log 2>&1
grep -E "^(PASS|CHECK|INFO)" $OUT/check12/summary.txt 2>/dev/null | head -60
[ -n "$(grep -E '^CHECK' $OUT/check12/summary.txt 2>/dev/null)" ] && echo "-- step 1: CHECK lines above: read them before going on"
echo "== 2. the P2P gate (switch-only ring)"
RING=$(grep -oP 'ring: every card -> next card at once \K[\d.]+' $OUT/check12/bw4-switch4.txt 2>/dev/null | head -1)   # check12.sh step 7's own parse
if [ -z "$RING" ]; then echo "STOP: no switch-only ring total in $OUT/check12/bw4-switch4.txt (step 7 did not run: caps not 210 W? FORCE_LOAD)"; exit 1; fi
python3 - "$RING" <<'P' || exit 1
import sys
r = float(sys.argv[1])
if r >= 80: print("PASS  switch-only ring %.1f GB/s: the switch routes P2P downstream (stage 2's collectives stay inside it)" % r)
elif r <= 30: print("STOP  switch-only ring %.1f GB/s: P2P goes through the uplink (ACS redirect / turnaround) -- fix before the chain start" % r); sys.exit(1)
else: print("CHECK switch-only ring %.1f GB/s: between in-switch (~100) and redirected (<= ~27): read bw4-switch4.txt's matrix first" % r); sys.exit(1)
P
case " ${SKIP:-} " in *" 3 "*) echo "== 3. skipped"; exit 0 ;; esac
echo "== 3. the 15-layer fit on the switch cards (twins on, then off)"
BUSES="$*" bash $K/p3-fitcheck.sh fit15-tw 13:21,29:36 | tee $OUT/fit15-tw.txt
BUSES="$*" bash $K/p3-fitcheck.sh fit15-tw0 13:21,29:36 RADIANCE_DS41_TWIN=0 | tee $OUT/fit15-tw0.txt
BUSES="$*" bash $K/p3-fitcheck.sh fit14 14:21,28:35 | tee $OUT/fit14.txt
echo "preflight done: $OUT"
