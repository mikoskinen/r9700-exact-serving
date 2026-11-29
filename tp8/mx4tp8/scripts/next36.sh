#!/bin/bash
# START 36 mx36-blpxo (MXFP4 TP8 agent 2, 26.11. 15:2x): lever BLP (RADIANCE_HEAT_BODY_PIN=1 with BODY_LAYERS 20) on START 34's XO2 form
# (ds41-vram-m1xo2 + XO_SLOTS 8, M1-M3, VEF, KV_TOKENS 1081344, slot 262144, LANE0_ROWS, MXJ v2, stamped). Cells = START 34's order + cold 130k a2 at
# the end (cold after the decode stretch); identity a1x vs the split reference (mx15 a1.jsonl = 35b05c4b). Base = START 34.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold64000:a1 cold130000:a1 c1:1:a c16:1:a c32:1:a cold64000:a2 c16:1:b cold130000:a2 gs:a1x)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_HEAT_BODY_PIN=1'
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain.sh mx36-blpxo "RIMG=radiance-local:ds41-vram-m1xo2 A8=1 STAMP=1 RADDB=\"$V\" CUTV=12,32 HPL=15360 HPF=13312 $M" "${C[@]}"
