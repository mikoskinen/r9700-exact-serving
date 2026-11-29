#!/bin/bash
# st2-one.sh NAME (DRAFTER round 224, FINDINGS DRAFTER ASK 02:3x; STATE Next 5): ONE stamped one-node start = lq339-vlb's form (lq336-one210b:
# KVRAM off, 210 W / -50 mV, the one-node switch set as published) on radiance-local:ds41-drafter-b7-7a0d7fad (unset = the release program,
# host declares a8cf2165) with STAMP=1 (RADIANCE_AQL_STAMP=1 in the container: the kernel stamps CSV in its /tmp, copied out by lq-run.sh).
# Purpose: the 2-ROW drafter pass by op at 48 rows (c24 b7s2 = 24 x 2) and 64 rows (c32 b5s2 = 32 x 2) + the trunk step at the same cells
# vs the undrafted u (stamped timings are for the split only; tok/s of this start is not a verdict). a1 at the start; arms of
# kit/swx-st2-one.txt; no hold (HOLDMIN 0: END right after the arms).
cd ~/gpu/ds41/tp8-s4/kit && . ./env-hero1125-tp4-rel.sh
export IMG=radiance-local:ds41-drafter-q8w-db97d47d IMGID=27172e1cc6e7   # DRAFTER r227: b7-7a0d7fad's program at these switches (+ MXD bin unset, + Q8W lib: 132 / 132 code objects = b3e14ed4)
export PPENV="$(echo "$PPENV" | sed "s/RADIANCE_KVRAM=1//")" TP4HOLD=0 CELLS=none MBCELLS=0 SKIPA1=0 CAPW=210 VOFF=-50 NOFANCHK=0 COOLTO=90 STAMP=1
export ARMS=$HOME/gpu/ds41/tp8-s4/kit/swx-st2-one.txt HOLDMIN=${HOLDMIN:-0}
echo "KVRAM in env: $(echo "$PPENV" | grep -c KVRAM) | STAMP $STAMP | image $IMG"
exec ./lq-run.sh ${1:-lq34x-st2} tp4ref
