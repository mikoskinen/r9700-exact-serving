#!/bin/bash
# db7-one.sh NAME (DRAFTER round 223, READY 01:51 + UPDATE 02:00; QUEUE DRF6 lever DB7 + DRF3 incl. lever VF1): ONE start of the one-node form of lq339-vlb (lq336-one210b:
# KVRAM off, 210 W / -50 mV, the one-node switch set as published = served) on radiance-local:ds41-drafter-b7-7a0d7fad (= hx96-b028d4fd + bin VF1 5c47f3d6 +
# deepseek41 DB7; unset = the release program, host declares = a8cf2165). DB7=7 -> leader PPENV += RADIANCE_DS41_DSPARK_BLOCK=7 and
# --num-speculative-tokens 7 (the DSpark query pass at 7 rows a sequence = 7 proposals); unset = block 5 (the control start).
# a1 at the start (rule A: block 7's a1 must equal block 5's = the one-node reference); then kit/swx-db7-one.txt's arms; hold HOLDMIN.
cd ~/gpu/ds41/tp8-s4/kit && . ./env-hero1125-tp4-rel.sh
export IMG=radiance-local:ds41-drafter-b7-7a0d7fad IMGID=51d5992fe38e
export PPENV="$(echo "$PPENV" | sed "s/RADIANCE_KVRAM=1//")${DB7:+ RADIANCE_DS41_DSPARK_BLOCK=$DB7}" TP4HOLD=0 CELLS=none MBCELLS=0 SKIPA1=0 CAPW=210 VOFF=-50 NOFANCHK=0 COOLTO=90
export NSPEC=${DB7:-5}
export ARMS=$HOME/gpu/ds41/tp8-s4/kit/swx-db7-one.txt HOLDMIN=${HOLDMIN:-10}
echo "KVRAM in env: $(echo "$PPENV" | grep -c KVRAM) | DB7 env: $(echo "$PPENV" | grep -o 'RADIANCE_DS41_DSPARK_BLOCK=[0-9]*' || echo unset) | NSPEC $NSPEC"
exec ./lq-run.sh ${1:-lq34x-db} tp4ref
