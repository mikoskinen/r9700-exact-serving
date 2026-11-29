#!/bin/bash
# PRB starts (MXFP4 TP8 agent 2, 26.11.) = PREFILL TEAM READY-2 (16:12, updated 16:25; prefill-team-1126/READY-2.md): lever PRB (the prompt-resident
# body) on radiance-local:ds41-pt-prb-167d3f0c (PRB + FAL, one layer over ds41-vram-m1xo2; gpu02's copy a 439-layer rebuild, files equal), cut 12,32.
# START A (B=0): START 34's exact form (next36.sh without RADIANCE_HEAT_BODY_PIN; BODY_LAYERS 20 + XO_SLOTS 8 stay) + RADIANCE_PP_PRB=1 on BOTH nodes.
# START B (B=1, after A if A's texts hold): A's form + RADIANCE_PP_FOL_ARENA=3 on the follower only; B's own cells.
# Bases: START 36 (prefill), START 34 / the stack START 39 (decode).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:?RUN}; B=${B:-0}
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold16000:a1 cold64000:a1 cold130000:a1 c1:1:a c16:1:a c32:1:a cold64000:a2 c16:1:b cold130000:a2 gs:a1x loadid32:P)
[ "$B" = 1 ] && C=('sw:hb:{"place_hb":960}' c1:1:w0 cold16000:a1 cold64000:a1 cold130000:a1 c16:1:a c32:1:a cold64000:a2 gs:a1x)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1'
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
FX=""; [ "$B" = 1 ] && FX='XFPPX="RADIANCE_PP_FOL_ARENA=3" '
REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain.sh $RUN "${FX}RIMG=radiance-local:ds41-pt-prb-167d3f0c A8=1 STAMP=1 RADDB=\"$V\" CUTV=12,32 HPL=15360 HPF=13312 $M" "${C[@]}"
