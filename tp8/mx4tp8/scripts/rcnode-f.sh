#!/bin/bash
# rcnode.sh RUNBASE (DECODE round 140, 27.11. 23:4x; QUEUE D187): the residency curve SPLIT BY NODE = TWO short starts of rcm7.sh at today's
# headroom 256 with mx177-rc's image / env (rcurve.sh c2e51ff7's exports), each with ONE node's slab cut by the -2.2-GiB step of
# mx177-rc-h2304 (both nodes there: c16 -16.2 %, c32 -13.9 %):
#   RUNBASE-l2304  the LEADER only: MXLX="--gpu-headroom-mib 2304" (mx4-relidx XLX -> start-twb LXFLAGS, after the kit's COMMON
#                  '--gpu-headroom-mib 256' on the leader's command line: the later option wins, core/config.cpp has no repeat check;
#                  --gpu-headroom-mib is a node-own option, core/engine_node.cpp node_own_options)
#   RUNBASE-f2304  the FOLLOWER only: MXFX="--gpu-headroom-mib 2304" (XFX -> FXFLAGS on the follower's command line)
# Purpose: which node's GiB pays (the cut, the twins, the 12-card layout and every VRAM lever choose a node). PREV = the run to wait for.
KD=/home/mikoskinen/gpu/ds41/tp8/dev/r140/kit; B=${1:?RUNBASE}
OUT=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/rcnode-$B.out
export SIMG=radiance-local:ds41-m7-65e21259-99dd82c8-870a78b4 D3=2 XOS=0
export BOTHX="R4D_MXF_PAD4K=0 RADIANCE_DS41_MX1_MAX=64 RADIANCE_DS41_BI_DBAND=2 RADIANCE_DS41_DKV_GPIECE=2 RADIANCE_RGS_ROWS=64 RADIANCE_DS41_CP64=1 RADIANCE_DS41_ARGATHER_MAX=64 RADIANCE_PP_ARENA_RUNGS_HIGH=2560,3072,3584 RADIANCE_DS41_PF_OPS=3 RADIANCE_DS41_PF_EVERY=16"
export LEADX="RADIANCE_DS41_DSPARK_SHORT=2,3,1,4 RADIANCE_DS41_DRO=/opt/radiance/share/radiance/dro/dro-dch-1116.txt"
unset FOLX XC MXFX
echo "$(date +%H:%M:%S) rcnode $B: rcm7-f.sh md5 $(md5sum < /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/rcm7-f.sh | cut -c1-8), image $SIMG" > $OUT
MXLX="--gpu-headroom-mib 2304" PREV=${PREV:-} RUN=$B-l2304 bash /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/rcm7-f.sh $B-l2304 256 >> $OUT 2>&1
unset MXLX
MXFX="--gpu-headroom-mib 2304" PREV=$B-l2304 RUN=$B-f2304 bash /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/rcm7-f.sh $B-f2304 256 >> $OUT 2>&1
echo "$(date +%H:%M:%S) rcnode $B ended" >> $OUT
