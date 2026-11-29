#!/bin/bash
# START 46 mx46-bgc (MXFP4 TP8 agent 2, 26.11.): ONE start on PREFILL's combined image radiance-local:ds41-devpf-af53f72f-mx (= m1xo2 + DECODE BGC / BGH /
# D143 + FAL; unset = m1xo2's program) with the stack's env: (1) FAL B = RADIANCE_PP_FOL_ARENA=1 on the follower (start env; base = the stack START 39's
# cells), (2) in process DECODE's BGC / BGH arms {"pp_bg_room": 1052736 / 84938816 / 168824896} at c16 / c32, back to 0 (base = this start's own cells).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:-mx46-bgc}
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold64000:a1 cold130000:a1 c1:1:a c16:1:a c32:1:a cold64000:a2 c16:1:b cold130000:a2 gs:a1x
   'sw:bgc:{"pp_bg_room":1052736}' c16:1:c c32:1:c 'sw:bgh5:{"pp_bg_room":84938816}' c16:1:d c32:1:d 'sw:bgh1:{"pp_bg_room":168824896}' c16:1:e c32:1:e
   'sw:bg0:{"pp_bg_room":0}' c16:1:f c32:1:f)
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
FAL=${FALV-RADIANCE_PP_FOL_ARENA=3}
PREV=${PREV:-mx45-span4prb} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain.sh $RUN "RIMG=radiance-local:ds41-devpf-af53f72f-mx A8=1 STAMP=1 XFPPX=\"$FAL\" RADDB=\"$V\" CUTV=12,32 HPL=15360 HPF=13312 $M" "${C[@]}"
