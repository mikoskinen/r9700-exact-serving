#!/bin/bash
# st2-gpa.sh NAME (DRAFTER round 235: = r233/st2-dch0.sh dbea7afb on image ds41-drafter-gpa-70a1b326 + RADIANCE_LOG_AHEAD=10; round 233, FINDINGS DRAFTER note + ASK 06:4x): lq347-st2's stamped one-node start (kit/r227/st2-one.sh,
# image q8w-db97d47d, KVRAM off, 210 W / -50 mV, the one-node release switch set) with lever DCH OFF: RADIANCE_DRAFT_COLD removed
# from the release env, so all 384 drafter expert units a rank sit on the card (713 MiB a rank more VRAM for them, less for the KV).
# Purpose: lq347 shows the one-node drafter pass at 48 / 64 rows (c24 b7s2 / c32 b5s2) 4.16 / 5.21 ms stamped vs the pair's 2.47 ms
# at 48 rows; its routed experts (xm_wm / xm_wt) are 1.8-2.2x the pair's at stages 0 / 1 with a long tail (stage 0 xm_wm p10 349 /
# p50 543 / p90 778 us vs the pair's 252 / 284 / 308): the price of DCH's host-resident units on this load is read here by op.
# a1 at the start (placement only: rule A, a1 must equal lq347's 5a5e4449); arms kit/r233/swx-st2-dch0.txt; HOLDMIN 0.
# DRAFTER round 234 (FINDINGS DRAFTER ASK 07:07 + ADDENDUM 07:22): RADIANCE_LOG_STEP_HOST=1 instead of the release env's 250 = a step-host line
# for EVERY step (log only: the step thread's phases + the scheduler's own split), read beside the stamps' drafter-end -> verify-start idle
# (lq347: 1,521 / 1,574 us a drafted step at c24 / c32 vs 257 us trunk -> trunk undrafted).
cd ~/gpu/ds41/tp8-s4/kit && . ./env-hero1125-tp4-rel.sh
# DRAFTER round 235: image radiance-local:ds41-drafter-gpa-70a1b326 (= mxd-f8b03bb8 + bin c2011c93; at ds41_wmk 19 and dspark_vl 0 the
# release program = lq347's q8w-db97d47d program) + RADIANCE_LOG_AHEAD=10 (issue_ahead's host path by part, log only).
export IMG=radiance-local:ds41-drafter-gpa-70a1b326 IMGID=373d8016fc6a
export PPENV="$(echo "$PPENV" | sed -e "s/RADIANCE_KVRAM=1//" -e "s#RADIANCE_DRAFT_COLD=[^ ]*##" -e "s/RADIANCE_LOG_STEP_HOST=250/RADIANCE_LOG_STEP_HOST=1/") RADIANCE_LOG_AHEAD=10" TP4HOLD=0 CELLS=none MBCELLS=0 SKIPA1=0 CAPW=210 VOFF=-50 NOFANCHK=0 COOLTO=90 STAMP=1
export ARMS=$HOME/gpu/ds41/tp8-s4/kit/swx-st2-dch0.txt HOLDMIN=${HOLDMIN:-0}
echo "KVRAM in env: $(echo "$PPENV" | grep -c KVRAM) | DRAFT_COLD in env: $(echo "$PPENV" | grep -c DRAFT_COLD) | $(echo "$PPENV" | grep -o 'RADIANCE_LOG_STEP_HOST=[0-9]*') $(echo "$PPENV" | grep -o 'RADIANCE_LOG_AHEAD=[0-9]*') | STAMP $STAMP | image $IMG"
exec ./lq-run.sh ${1:-lq34x-dch0} tp4ref
