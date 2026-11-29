#!/bin/bash
# rcurve.sh RUNBASE (DECODE round 140, 27.11. 22:3x; COORDINATOR 22:24 (A)): the RESIDENCY CURVE on milestone 7's form = TWO starts of
# rcm7.sh, one after the other, with mx167-c31m's image + env (m7 image, BOTHX = m7's + RADIANCE_DS41_PF_OPS=3, LEADX = m7's, no FOLX)
# + RADIANCE_DS41_PF_EVERY=16 (log only: the short prompts' MOP summary every 16 prompts instead of 128, so each cell has its own u / w
# window; mx167 printed one 128-prompt window) and ONLY --gpu-headroom-mib changed on both nodes:
#   RUNBASE-h2304  headroom 2304 MiB = expert slab -2.0 GiB a card (~-470 slots a rank of 4.35 MiB)
#   RUNBASE-h1280  headroom 1280 MiB = expert slab -1.0 GiB a card (~-235 slots a rank)
# Today's point (headroom 256) is NOT re-run (the owner's no-baseline-re-run rule): it is mx167-c31m (22:08, the same image / env / logging,
# cells c16 v1 v2, c32 v1, cold 16k V1 V2, a1v under the same names) + the m7 c32 / c16 spread of mx165-m7 / mx173-tcn B.
# PREV = the run to wait for (its DONE); the second start waits for the first's DONE.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; KD=/home/mikoskinen/gpu/ds41/tp8/dev/r140/kit; B=${1:?RUNBASE}
OUT=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/rcurve-$B.out
export SIMG=radiance-local:ds41-m7-65e21259-99dd82c8-870a78b4 D3=2 XOS=0
export BOTHX="R4D_MXF_PAD4K=0 RADIANCE_DS41_MX1_MAX=64 RADIANCE_DS41_BI_DBAND=2 RADIANCE_DS41_DKV_GPIECE=2 RADIANCE_RGS_ROWS=64 RADIANCE_DS41_CP64=1 RADIANCE_DS41_ARGATHER_MAX=64 RADIANCE_PP_ARENA_RUNGS_HIGH=2560,3072,3584 RADIANCE_DS41_PF_OPS=3 RADIANCE_DS41_PF_EVERY=16"
export LEADX="RADIANCE_DS41_DSPARK_SHORT=2,3,1,4 RADIANCE_DS41_DRO=/opt/radiance/share/radiance/dro/dro-dch-1116.txt"
unset FOLX XC
echo "$(date +%H:%M:%S) rcurve $B: rcm7-f.sh md5 $(md5sum < /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/rcm7-f.sh | cut -c1-8), image $SIMG" > $OUT
PREV=${PREV:-} RUN=$B-h2304 bash /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/rcm7-f.sh $B-h2304 2304 >> $OUT 2>&1
PREV=$B-h2304 RUN=$B-h1280 bash /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/rcm7-f.sh $B-h1280 1280 >> $OUT 2>&1
echo "$(date +%H:%M:%S) rcurve $B ended" >> $OUT
