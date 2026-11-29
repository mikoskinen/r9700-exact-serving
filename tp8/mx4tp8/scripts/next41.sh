#!/bin/bash
# START 41 mx41-merge (MXFP4 TP8 agent 2, 26.11.; coordinator's zero-build item, hypothesis: decode experts are bound by bytes a touched expert, so
# 32 sequences in ONE decode step read each layer once instead of twice a cycle): the stack form WITHOUT RADIANCE_PP_LANE0_ROWS=1 (it holds fn4
# pp_merge at 0, READY VRAM audit), in process: pp_merge 0 (A) / 2 (always merged: one decode lane of every sequence) / 1 (merged while a BG step is
# in flight) / 0 (A again); a1x + loadid32 under pp_merge 2; colds at 0 for the hashes. Base = this start's own pp_merge 0 cells (and the stack START 39).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:-mx41-merge}
C=('sw:hb:{"place_hb":960}' c1:1:w0 c32:1:a c16:1:a 'sw:mg2:{"pp_merge":2}' c32:1:m2 c16:1:m2 gs:a1x loadid32:M2 'sw:mg1:{"pp_merge":1}' c32:1:m1 c16:1:m1
   'sw:mg0:{"pp_merge":0}' c16:1:b c32:1:b cold64000:a1 cold130000:a1)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1'
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
PREV=${PREV:-mx40-blp1032} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain.sh $RUN "RIMG=radiance-local:ds41-vram-m1xo2 A8=1 STAMP=1 RADDB=\"$V\" CUTV=12,32 HPL=15360 HPF=13312 $M" "${C[@]}"
