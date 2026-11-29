#!/bin/bash
# START 39 mx39-stack (MXFP4 TP8 agent 2, 26.11.): THE STACK of what is kept = START 34's XO2 form (+ M5 KSL when M5=1), stamped, full quick cells +
# a1x vs the split reference + loadid32, then in-process the zero-build BG bound (DECODE 14:34: {"pp_long_bg": 16385, "pp_bg_room": 4160}) at c16 / c32
# and back to the base switches (A B A order). After START 38's DONE.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:-mx39-stack}
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold64000:a1 cold130000:a1 c1:1:a c16:1:a c32:1:a cold64000:a2 c16:1:b cold130000:a2 cold16000:a1 gs:a1x loadid32:F
   'sw:bgb:{"pp_long_bg":16385,"pp_bg_room":4160}' c16:1:g c32:1:g 'sw:bg0:{"pp_long_bg":2,"pp_bg_room":0}' c16:1:h c32:1:h)
KSL=""; [ "${M5:-0}" = 1 ] && KSL=' RADIANCE_KVRAM_LEND=1 RADIANCE_KVRAM_LEND_PAIR=1 RADIANCE_KVRAM_ORPHAN_DROP=1'
SLOT=262144; [ "${M5:-0}" = 1 ] && SLOT=1052672
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=$SLOT$KSL RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
PREV=${PREV:-mx38-m5ksl} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain.sh $RUN "RIMG=radiance-local:ds41-vram-m1xo2 A8=1 STAMP=1 RADDB=\"$V\" CUTV=12,32 HPL=15360 HPF=13312 $M" "${C[@]}"
