#!/bin/bash
# vlb-one.sh (TEST round 4, 26.11.; TESTQUEUE 22:04 + DRAFTER READY 22:33 / 22:58 / 23:16 / 00:03): the one-node c24 / c32 budget slot
# = lq336-one210b's form (KVRAM off, 210 W) on radiance-local:ds41-drafter-b96-4effa9dc (VLR / VLP / VLX bin + B96 lib; unset = release program).
# The start's switch set = the one-node set with b5's two values (draft_occ 0, dspark_conf 120506330) so the start's a1 is rule A's a1 at b5;
# then the in-process arms of kit/swx-vlb-one.txt (each sets all five varied keys); then a hold (HOLDMIN) for loadid32 at b5 by hand.
cd ~/gpu/ds41/tp8-s4/kit && . ./env-hero1125-tp4-rel.sh
export IMG=radiance-local:ds41-drafter-b96-4effa9dc IMGID=559bc4a6374d
export SET_SWITCHES="$(echo "$SET_SWITCHES" | sed 's/"draft_occ": 17/"draft_occ": 0/; s/"dspark_conf": 122006330/"dspark_conf": 120506330/')"
export PPENV="$(echo "$PPENV" | sed "s/RADIANCE_KVRAM=1//")" TP4HOLD=0 CELLS=none MBCELLS=0 SKIPA1=0 CAPW=210 VOFF=-50 NOFANCHK=0 COOLTO=90
export ARMS=$HOME/gpu/ds41/tp8-s4/kit/swx-vlb-one.txt HOLDMIN=${HOLDMIN:-30}
echo "KVRAM in env: $(echo "$PPENV" | grep -c KVRAM) | start switches: $(echo "$SET_SWITCHES" | grep -o '"draft_occ": [0-9]*\|"dspark_conf": [0-9]*' | tr '\n' ' ')"
exec ./lq-run.sh ${1:-lq339-vlb} tp4ref
