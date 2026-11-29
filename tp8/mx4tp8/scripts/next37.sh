#!/bin/bash
# START 37 mx37-m6tw (MXFP4 TP8 agent 2, 26.11.): M6 twins off = RADIANCE_DS41_TWIN=0 (TWINV) + switch ds41_twin 0 (SWJO mx4-sw-tw0.json) on START 34's
# XO2 form (rule B: prompt rows on the GGUF body -> its own reference: a1x vs this start's own a1, cold a1 = a2). Base = START 34. After START 36's DONE.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=mx37-m6tw
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold64000:a1 cold130000:a1 c1:1:a c16:1:a c32:1:a cold64000:a2 c16:1:b cold130000:a2 gs:a1x)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1'
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
PREV=${PREV:-mx36-blpxo} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/id/a1.jsonl bash $S/mxchain.sh $RUN "RIMG=radiance-local:ds41-vram-m1xo2 A8=1 STAMP=1 TWINV=0 SWJO=mx4-sw-tw0.json RADDB=\"$V\" CUTV=12,32 HPL=15360 HPF=13312 $M" "${C[@]}"
