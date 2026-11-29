#!/bin/bash
# START 44 mx44-prbfal (MXFP4 TP8 agent 2, 26.11.): CONFIRMATION of the new best candidate PRB + FAL=3 (START 42) = START 34's form on
# radiance-local:ds41-devpf-6818c393-prb (PRB + FAL + CONE1 + cut back; unset = pt-prb-167d3f0c) + RADIANCE_PP_PRB=1 both + follower RADIANCE_PP_FOL_ARENA=3, the stack's full cells (START 39) + one more
# c16 / c32 pair, a1x + loadid32; then PREFILL r110's lever CONE1 in process (READY ADDENDUM 17:10): cold 16k A B B A {"sched_tail_inner": 1 / 2592}
# (the join), cold 64k A B B A {1 / 133664} (the cut back), 130k once each. Bases: the stack START 39 (decode, prefill), START 34; CONE1 = its own sched_tail_inner 1 cells.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:-mx44-prbfal}
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold64000:a1 cold130000:a1 c1:1:a c16:1:a c32:1:a cold64000:a2 c16:1:b cold130000:a2 cold16000:a1 gs:a1x loadid32:F c16:1:c c32:1:b
   'sw:t1:{"sched_tail_inner":1}' cold16000:k1a 'sw:t2592:{"sched_tail_inner":2592}' cold16000:k2a cold16000:k2b 'sw:t1b:{"sched_tail_inner":1}' cold16000:k1b
   cold64000:k1a 'sw:tcb:{"sched_tail_inner":133664}' cold64000:kca cold64000:kcb cold130000:kc 'sw:t1c:{"sched_tail_inner":1}' cold64000:k1b cold130000:k1)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1'
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
PREV=${PREV:-mx43-merge} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain.sh $RUN "XFPPX=\"RADIANCE_PP_FOL_ARENA=3\" RIMG=radiance-local:ds41-devpf-6818c393-prb A8=1 STAMP=1 RADDB=\"$V\" CUTV=12,32 HPL=15360 HPF=13312 $M" "${C[@]}"
