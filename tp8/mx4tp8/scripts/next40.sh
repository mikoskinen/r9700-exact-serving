#!/bin/bash
# START 40 mx40-blp1032 (MXFP4 TP8 agent 2, 26.11.) = PREFILL TEAM READY-1 (15:46, prefill-team-1126/READY-1.md): START 36's exact BLP form
# (ds41-vram-m1xo2 + XO2 + RADIANCE_HEAT_BODY_PIN=1, BODY_LAYERS 20) with ONE change, --pp-cut 10,32 (body balance). Pools re-sized for the cut:
# leader 18 trunk layers + drafter (needs ~6 GiB of pool a rank: 15360 kept), follower 22 (needs ~13.6 GiB a rank at START 34's slab: 13312 -> 16384).
# Cells = READY-1's list + cold 130k a2 before gs. Base START 36 (prefill / decode with the pin at cut 12,32), START 34 for decode without it.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:-mx40-blp1032}
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold16000:a1 cold64000:a1 cold130000:a1 c1:1:a c16:1:a c32:1:a cold64000:a2 c16:1:b cold16000:a2 cold130000:a2 gs:a1x)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_HEAT_BODY_PIN=1'
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
PREV=${PREV:-mx39-stack} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain.sh $RUN "RIMG=radiance-local:ds41-vram-m1xo2 A8=1 STAMP=1 RADDB=\"$V\" CUTV=10,32 HPL=15360 HPF=16384 $M" "${C[@]}"
