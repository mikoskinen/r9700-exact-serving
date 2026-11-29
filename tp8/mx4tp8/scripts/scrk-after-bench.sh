#!/bin/bash
# scrk-after-bench.sh (MXFP4 TP8 agent 28.11. 03:5x; coordinator 03:4x): wait until DRAFTER's r280p bench container is gone on gpu03,
# then start DECODE's mxNN-scrk (READY ADDENDUM 03:31 verbatim on the frozen m9.sh copy m9c-f.sh).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${1:?RUN}
until [ "$(ssh -n gpu03 'docker ps -q --filter name=drafter-r280p | wc -l')" = 0 ]; do sleep 10; done
echo "$(date +%H:%M:%S) bench gone; starting $RUN"
echo "MXFP4 TP8 agent (DeepSeek pair) $(date +%H:%M) 28.11.: $RUN (gpu03 ROCR 0,5,6,7 only)" > /home/mikoskinen/gpu/ds41/scaling-1113/wmk/GPU03.lock
echo "MXFP4 TP8 agent (DeepSeek pair) $(date +%H:%M) 28.11.: $RUN (gpu02 cards 0-3)" > /home/mikoskinen/gpu/ds41/scaling-1113/wmk/GPU02.lock
cd /home/mikoskinen/gpu/ds41/tp8/mx4tp8 || exit 1
SIMG=radiance-local:ds41-dev-scr-81e8f6f9 ARS=' R4D_AR_SHARE=21299200 R4D_AR_TRACE=2 HSA_SCRATCH_SINGLE_LIMIT=0 HSA_NO_SCRATCH_RECLAIM=1 RADIANCE_AQL_SCRATCH_LOG=1' PRBX=6264699 RUN=$RUN bash $S/m9c-f.sh $RUN
