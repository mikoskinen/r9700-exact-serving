#!/bin/bash
# START 48 mx48-pmtbg (MXFP4 TP8 agent 2, 26.11.) = DECODE r121 READY 18:02 (lever PMT, fn4 ds41_bi 23) + READY ADDENDUM 18:13 (the production-shaped
# batching arms) in ONE start on radiance-local:ds41-dev-98d110c6-prbx (PRB + FAL + CONE1 + BGC / BGH + D143 + EKP + PMT; unset = 6818c393-prb's
# program = the best form) with START 44's env (PRB=1 both, follower FAL=3). In process: A {ds41_bi 6, room 0} c16 / c32; PMT {23}: a1p, cold 64k,
# c16 / c32, loadid32; bound without / with PMT {6 / 23 + pp_long_bg 16385 + pp_bg_room 4160} c16 / c32; BGC + PMT {23, room 1052736} c16 x2 / c32 /
# loadid32; BGH 1 s + PMT {23, room 168824896} c16 / c32; back to A: c16 / c32 + cold 64k. Base = this start's A cells (and START 44).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:-mx48-pmtbg}
C=('sw:hb:{"place_hb":960}' c1:1:w0 c16:1:a c32:1:a
   'sw:pmt:{"ds41_bi":23}' gs:a1p cold64000:p1 c16:1:p c32:1:p loadid32:P
   'sw:bat6:{"ds41_bi":6,"pp_long_bg":16385,"pp_bg_room":4160}' c16:1:g6 c32:1:g6
   'sw:bat23:{"ds41_bi":23,"pp_long_bg":16385,"pp_bg_room":4160}' c16:1:g23 c32:1:g23
   'sw:bgc23:{"ds41_bi":23,"pp_long_bg":2,"pp_bg_room":1052736}' c16:1:c23 c16:1:c23b c32:1:c23 loadid32:C
   'sw:bgh23:{"ds41_bi":23,"pp_long_bg":2,"pp_bg_room":168824896}' c16:1:h23 c32:1:h23
   'sw:back:{"ds41_bi":6,"pp_long_bg":2,"pp_bg_room":0}' c16:1:b c32:1:b cold64000:a1)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1'
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
PREV=${PREV:-mx47-rsa} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain.sh $RUN "XFPPX=\"RADIANCE_PP_FOL_ARENA=3\" RIMG=radiance-local:ds41-dev-98d110c6-prbx A8=1 STAMP=1 RADDB=\"$V\" CUTV=12,32 HPL=15360 HPF=13312 $M" "${C[@]}"
