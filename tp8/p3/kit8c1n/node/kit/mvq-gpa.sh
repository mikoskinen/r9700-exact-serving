#!/bin/bash
# mvq-gpa.sh NAME (DRAFTER round 235: = r234/mvq-one.sh 24169340 on image ds41-drafter-gpa-70a1b326 + RADIANCE_LOG_AHEAD=10; round 234, FINDINGS DRAFTER note + ASK 07:07 + UPDATE 07:13): ONE UNSTAMPED one-node start = lq348-mxd's form
# (kit/r225/mxd-one.sh: lq339-vlb's one-node form, KVRAM off, 210 W / -50 mV, the one-node release switch set and env) on the SAME image
# radiance-local:ds41-drafter-mxd-f8b03bb8 (dspark_vl 0 in every arm = the release program, as lq348's u / b7s2 / b5s2 / b5s2b cells),
# start set = the release set (no MXD). Purpose: the MOVER-QUIET cells h (fn4 heat_min_gain_x100 10000: a swap needs hot >= cold x 1.25
# + 100; 75 = the start's value) in process, A B B A against b7s2 / b7s2b (c24) and b5s2 / b5s2b (c32): lq347's one-node drafter passes
# run inside the mover's swap-copy window (~27 swaps a step) in 96-97 % of drafted steps. Exact (placement only, rule A): a1 must be
# 5a5e4449. Arms kit/r234/swx-mvq-one.txt; HOLDMIN 0.
cd ~/gpu/ds41/tp8-s4/kit && . ./env-hero1125-tp4-rel.sh
# DRAFTER round 235: image radiance-local:ds41-drafter-gpa-70a1b326 (= mxd-f8b03bb8 + bin c2011c93: GPP step 0) -- RADIANCE_LOG_AHEAD=10
# = one 'ahead' line every 10 s (issue_ahead's host path by part, gated / ungated; log only) and host_spin site 2 now also spins the
# conf gate's wait (the sp cells: host_spin 60 = every site); unset / host_spin 0 = mxd-f8b03bb8's program (= the release program).
export IMG=radiance-local:ds41-drafter-gpa-70a1b326 IMGID=373d8016fc6a
export PPENV="$(echo "$PPENV" | sed "s/RADIANCE_KVRAM=1//") RADIANCE_LOG_AHEAD=10" TP4HOLD=0 CELLS=none MBCELLS=0 SKIPA1=0 CAPW=210 VOFF=-50 NOFANCHK=0 COOLTO=90 STAMP=0
export ARMS=$HOME/gpu/ds41/tp8-s4/kit/swx-mvq-one.txt HOLDMIN=${HOLDMIN:-0}
echo "KVRAM in env: $(echo "$PPENV" | grep -c KVRAM) | $(echo "$PPENV" | grep -o "RADIANCE_LOG_AHEAD=[0-9]*") | STAMP $STAMP | image $IMG"
exec ./lq-run.sh ${1:-lq34x-mvq} tp4ref
