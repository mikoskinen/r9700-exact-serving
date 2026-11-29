#!/bin/bash
# START 42 mx42-span4 (MXFP4 TP8 agent 2, 26.11.): PREFILL's SPAN4 (TESTQUEUE 14:23 / 15:17 / 15:21, tp8/devpf/r109/arms109.txt; zero build) on the
# stack form = START 39's env + --prefill-span 4 --max-num-batched-tokens 8256 + RADIANCE_PP_SPAN_SHORT=0 RADIANCE_PP_SPAN_TAIL=0 (last value wins)
# (+ RADIANCE_PP_WIN_STEPS=3 when WS3=1). Cells = START 39's minus loadid / BG arms; base START 39. Rule A expected for a1; the cold grid moves
# (if a cold text differs: rule B on its own a1 / a2 repeat).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:-mx42-span4}
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold64000:a1 cold130000:a1 c1:1:a c16:1:a c32:1:a cold64000:a2 c16:1:b cold130000:a2 cold16000:a1 gs:a1x)
KSL=""; [ "${M5:-0}" = 1 ] && KSL=' RADIANCE_KVRAM_LEND=1 RADIANCE_KVRAM_LEND_PAIR=1 RADIANCE_KVRAM_ORPHAN_DROP=1'
SLOT=262144; [ "${M5:-0}" = 1 ] && SLOT=1052672
WS=""; [ "${WS3:-0}" = 1 ] && WS=' RADIANCE_PP_WIN_STEPS=3'
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=$SLOT$KSL RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_PP_SPAN_SHORT=0 RADIANCE_PP_SPAN_TAIL=0$WS"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
PREV=${PREV:-mx41-merge} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain.sh $RUN "RIMG=radiance-local:ds41-vram-m1xo2 A8=1 STAMP=1 MNBT=8256 PSPAN=4 RADDB=\"$V\" CUTV=12,32 HPL=15360 HPF=13312 $M" "${C[@]}"
