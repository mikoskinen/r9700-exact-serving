#!/bin/bash
# rkfrun.sh RUN (PREFILL round 126, 28.11. 02:0x) = the test side's rkrrun.sh (md5 1cc7c668) with SIMG / XSRC defaults changed (SIMG radiance-local:ds41-devpf-5e92b707-m7 = d3108398-m7 + lever RKG, XSRC devpf/r126/xc-rkf2.txt) and its own .out name; was: rkrrun.sh RUN (MXFP4 TP8 agent 27.11. 22:3x, updated 28.11. 00:2x; coordinator 22:13 / 00:13 + PREFILL READY 22:20 ... TESTQUEUE
# 00:11 / 00:19): PREFILL's mxNN-rkr = READY 22:08's command with SIMG ds41-devpf-d3108398-m7, BOTHX + RADIANCE_DEBUG_MISS_ITEMS=64 and
# XC = devpf/r125/xc-rkr4.txt (4876512d at 00:19); the cells file is copied (frozen) when PREV ends; its md5 goes to the .out file.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${1:?RUN}; OUT=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/rkf-$RUN.out
XSRC=${XSRC:-/home/mikoskinen/gpu/ds41/tp8/devpf/r126/xc-rkf2.txt}
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
cp $XSRC $S/xc-rkf-f.txt
echo "$(date +%H:%M:%S) $RUN cells $(basename $XSRC) md5 $(md5sum < $S/xc-rkf-f.txt | cut -c1-8)" > $OUT
cd /home/mikoskinen/gpu/ds41/tp8/mx4tp8 || exit 1
SIMG=${SIMG:-radiance-local:ds41-devpf-5e92b707-m7} D3=2 XOS=0 \
 BOTHX="R4D_MXF_PAD4K=0 RADIANCE_DS41_MX1_MAX=64 RADIANCE_DS41_BI_DBAND=2 RADIANCE_DS41_DKV_GPIECE=2 RADIANCE_RGS_ROWS=64 RADIANCE_DS41_CP64=1 RADIANCE_DS41_ARGATHER_MAX=64 RADIANCE_PP_ARENA_RUNGS_HIGH=2560,3072,3584 RADIANCE_DEBUG_MISS_LOG=/tmp/miss.log RADIANCE_DEBUG_MISS_ITEMS=64" \
 LEADX="RADIANCE_DS41_DSPARK_SHORT=2,3,1,4 RADIANCE_DS41_DRO=/opt/radiance/share/radiance/dro/dro-dch-1116.txt" FOLX="RADIANCE_PP_PRB_WINDOW=4" \
 XC="$(cat $S/xc-rkf-f.txt)" RUN=$RUN bash $S/p15cut-m7.sh $RUN 10,31 >> $OUT 2>&1
