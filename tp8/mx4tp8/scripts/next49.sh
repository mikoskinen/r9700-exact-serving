#!/bin/bash
# START 49 mx49-cut10 (MXFP4 TP8 agent 2, 26.11.) = PREFILL TEAM READY-5 (18:18): the kept form PRB + follower FAL=3 (START 44's env, image
# ds41-devpf-6818c393-prb, sched_tail_inner unset) at --pp-cut 10,32 with START 40's pools (15360 / 16384); BODY_LAYERS 20 stays (body = leader 0-9,
# follower 10-19); no BODY_PIN. Cells = READY-5's list. Base START 44 (cut 12,32), START 40 (the cut on BLP).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:-mx49-cut10}
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold16000:a1 cold64000:a1 cold130000:a1 c1:1:a c16:1:a c32:1:a cold64000:a2 c16:1:b cold16000:a2 cold130000:a2 gs:a1x loadid32:F)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1'
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
PREV=${PREV:-mx48-pmtbg} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain.sh $RUN "XFPPX=\"RADIANCE_PP_FOL_ARENA=3\" RIMG=radiance-local:ds41-devpf-6818c393-prb A8=1 STAMP=1 RADDB=\"$V\" CUTV=10,32 HPL=15360 HPF=16384 $M" "${C[@]}"
