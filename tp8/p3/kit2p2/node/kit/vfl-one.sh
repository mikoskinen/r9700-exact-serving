#!/bin/bash
# vfl-one.sh NAME (DRAFTER round 237, lever VF1L; COORD-NOTE 07:54 26.11.; READY 09:4x): ONE start of lq349-db5's one-node form (db7-one.sh with DB7
# unset: lq339-vlb / lq336-one210b, KVRAM off, 210 W / -50 mV, the release one-node switch set) on radiance-local:ds41-drafter-vfl-9e301462 (FLAT;
# = gpa-70a1b326 + bin VF1L; unset = the release program, host declares a8cf2165). The START set = the one-node set + "dspark_conf_rows": 17000,
# so the start's a1 (one sequence = VF1L's low side) is rule A's check of VF1L (must equal lq349's / lq335's a1); then kit swx-vfl-one.txt's arms
# (c1 / c4 / c8: s vs v17, A B B A); hold HOLDMIN (a loadid4 there = VF1L at four in flight).
cd ~/gpu/ds41/tp8-s4/kit && . ./env-hero1125-tp4-rel.sh
export IMG=radiance-local:ds41-drafter-vfl-9e301462 IMGID=a3eb7288792a
export SET_SWITCHES="$(echo "$SET_SWITCHES" | sed 's/}[[:space:]]*$/, "dspark_conf_rows": 17000}/')"
export PPENV="$(echo "$PPENV" | sed "s/RADIANCE_KVRAM=1//")" TP4HOLD=0 CELLS=none MBCELLS=0 SKIPA1=0 CAPW=210 VOFF=-50 NOFANCHK=0 COOLTO=90
export NSPEC=5
export ARMS=$HOME/gpu/ds41/tp8-s4/kit/swx-vfl-one.txt HOLDMIN=${HOLDMIN:-10}
echo "KVRAM in env: $(echo "$PPENV" | grep -c KVRAM) | start switches: $(echo "$SET_SWITCHES" | grep -o '"dspark_conf": [0-9]*\|"dspark_conf_rows": [0-9]*' | tr '\n' ' ')| NSPEC $NSPEC"
exec ./lq-run.sh ${1:-lq35x-vfl} tp4ref
