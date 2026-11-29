#!/bin/bash
# mxd-one.sh NAME (DRAFTER round 225, lever MXD; READY 03:2x): ONE start of lq339-vlb's one-node form (lq336-one210b: KVRAM off, 210 W / -50 mV,
# the published one-node switch set) on radiance-local:ds41-drafter-mxd-f8b03bb8 (= b7-7a0d7fad + bin MXD 730bf545; unset = the release program,
# host declares a8cf2165). The start's switch set = the one-node set with b5s2's values + MXD (draft_occ 0, dspark_conf 120506330, draft_short_blk 2,
# dspark_vl 15000000), so the start's a1 and the hold's loadid32 are rule A's check of MXD; then kit/swx-mxd-one.txt's arms; hold HOLDMIN.
cd ~/gpu/ds41/tp8-s4/kit && . ./env-hero1125-tp4-rel.sh
export IMG=radiance-local:ds41-drafter-mxd-f8b03bb8 IMGID=d30f1d0403f8
export SET_SWITCHES="$(echo "$SET_SWITCHES" | sed 's/"draft_occ": 17/"draft_occ": 0/; s/"dspark_conf": 122006330/"dspark_conf": 120506330/; s/"draft_short_blk": 3/"draft_short_blk": 2/; s/}[[:space:]]*$/, "dspark_vl": 15000000}/')"
export PPENV="$(echo "$PPENV" | sed "s/RADIANCE_KVRAM=1//")" TP4HOLD=0 CELLS=none MBCELLS=0 SKIPA1=0 CAPW=210 VOFF=-50 NOFANCHK=0 COOLTO=90
export ARMS=$HOME/gpu/ds41/tp8-s4/kit/swx-mxd-one.txt HOLDMIN=${HOLDMIN:-10}
echo "KVRAM in env: $(echo "$PPENV" | grep -c KVRAM) | start switches: $(echo "$SET_SWITCHES" | grep -o '"draft_occ": [0-9]*\|"dspark_conf": [0-9]*\|"draft_short_blk": [0-9]*\|"dspark_vl": [0-9]*' | tr '\n' ' ')"
exec ./lq-run.sh ${1:-lq34x-mxd} tp4ref
