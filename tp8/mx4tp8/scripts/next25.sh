#!/bin/bash
# START 25 (after START 24 ends): V3 + MXJ on xp3 at 1M = EF + KVRAM slot 262144 + lane0 rows + R4D_MX_DJ=1, SEG + ASH on, pools 15360 / 13312
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts
until grep -q 'started mx24-1mxp' /tmp/claude-1000/-home-mikoskinen-gpu/c8e0bc3e-7a4c-491f-804b-e6ccde393dce/tasks/bk3r5uzna.output 2>/dev/null; do sleep 10; done
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold64000:a1 cold130000:a1 c1:1:a c16:1:a c32:1:a cold64000:a2 c16:1:b)
B='RIMG=radiance-local:ds41-mx4-xp3 A8=1 RADDB="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1" CUTV=12,32 HPL=15360 HPF=13312'
bash $S/mxchain.sh mx25-v3j "$B MXENV=\"RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3\"" "${C[@]}"
