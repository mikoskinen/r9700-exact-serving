#!/bin/bash
# mxi-one.sh NAME (DRAFTER round 237; COORD-NOTE 07:54: name MXD's +99.8 ms a MIXED step; FINDINGS DRAFTER ASK 09:2x): ONE start of lq348-mxd's one-node form
# (mxd-one.sh: KVRAM off, 210 W / -50 mV, the release one-node switch set; the START set unchanged = the release one, so a1 = the reference) on
# radiance-local:ds41-drafter-vfl-9e301462 (FLAT; carries MXD f8b03bb8 + GPP step 0 + VF1L, all off unless set) with leader env
# RADIANCE_SLOW_ISSUE_MS=10 RADIANCE_SLOW_ISSUE_ROWS=600 (core/runtime/issue.cpp, tp8 loop P31: timing only; a pass whose issue took >= 50 ms prints
# its issues' sum / the plugin's own code between issues / the slowest issue, an issue >= 10 ms its own line; <= 128 lines each a process; passes of
# >= 600 rows = the MIXED / prefill steps only); then kit swx-mxi-one.txt's cells (c32 u / b5s2 / b5s2m / b5s2b, ~1 min each); hold HOLDMIN.
cd ~/gpu/ds41/tp8-s4/kit && . ./env-hero1125-tp4-rel.sh
export IMG=radiance-local:ds41-drafter-vfl-9e301462 IMGID=a3eb7288792a
export PPENV="$(echo "$PPENV" | sed "s/RADIANCE_KVRAM=1//") RADIANCE_SLOW_ISSUE_MS=10 RADIANCE_SLOW_ISSUE_ROWS=600" TP4HOLD=0 CELLS=none MBCELLS=0 SKIPA1=0 CAPW=210 VOFF=-50 NOFANCHK=0 COOLTO=90
export ARMS=$HOME/gpu/ds41/tp8-s4/kit/swx-mxi-one.txt HOLDMIN=${HOLDMIN:-5}
echo "KVRAM in env: $(echo "$PPENV" | grep -c KVRAM) | slow issue: $(echo "$PPENV" | grep -o 'RADIANCE_SLOW_ISSUE_[A-Z]*=[0-9]*' | tr '\n' ' ')"
exec ./lq-run.sh ${1:-lq35x-mxi} tp4ref
