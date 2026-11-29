#!/bin/bash
# nextspm.sh (MXFP4 TP8 agent 2, 26.11.) = DECODE r121 READY 19:25 / TESTQUEUE 19:25: lever SPM = fn4 ds41_bi 55 (PMT + a batched step of several
# prompts planned sequence-parallel) on radiance-local:ds41-dev-cb5a878d-prbx (= 98d110c6-prbx + SPM), START 48's env (START 44's form, cut 12,32) so
# its base {23, BGH 1 s} is like for like with START 48. In process: EXACTNESS FIRST at {55, room 168824896}: a1x + loadid32 + cold 64k; then c16 x2 /
# c32; base {23, room 168824896} c16 / c32; back {6, room 0} c16 / c32.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:?RUN}
C=('sw:hb:{"place_hb":960}' c1:1:w0
   'sw:spm:{"ds41_bi":55,"pp_long_bg":2,"pp_bg_room":168824896}' gs:a1s loadid32:S cold64000:s1 c16:1:s c16:1:sb c32:1:s
   'sw:bgh23:{"ds41_bi":23,"pp_long_bg":2,"pp_bg_room":168824896}' c16:1:h23 c32:1:h23
   'sw:back:{"ds41_bi":6,"pp_long_bg":2,"pp_bg_room":0}' c16:1:b c32:1:b)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1'
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
PREV=${PREV:?PREV} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain.sh $RUN "XFPPX=\"RADIANCE_PP_FOL_ARENA=3\" RIMG=radiance-local:ds41-dev-cb5a878d-prbx A8=1 STAMP=1 RADDB=\"$V\" CUTV=12,32 HPL=15360 HPF=13312 $M" "${C[@]}"
