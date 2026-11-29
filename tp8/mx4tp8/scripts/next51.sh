#!/bin/bash
# START 51 mx51-mile2 (MXFP4 TP8 agent 2, 26.11.): the new best form (START 34's + PRB + FAL=3, START 44) read at THE MILESTONE's cells and serving
# settings (START 31: RADIANCE_KV_TOKENS 4194304, unstamped; cold 16k / 64k / 130k x2, 1u essay / code, c1 / c8 / c16 / c32 x 3 gens, a1b + loadid32;
# no pfx32: the long-session cell stays parked). Base = START 31 cell for cell. Cut 10,32 + pools 15360 / 16384 (START 49 = READY-5 kept).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:-mx51-mile2}
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold16000:L1 cold64000:L1 cold130000:L1 u1e:w u1e:r1 u1e:r2 u1c:w u1c:r1 u1c:r2 c1:3:F c8:3:F c16:3:F c32:3:F gs:a1b loadid32:F cold16000:L2 cold64000:L2 cold130000:L2)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=4194304 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1'
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
PREV=${PREV:-mx50-pie} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain.sh $RUN "XFPPX=\"RADIANCE_PP_FOL_ARENA=3\" RIMG=radiance-local:ds41-devpf-6818c393-prb A8=1 RADDB=\"$V\" CUTV=10,32 HPL=15360 HPF=16384 $M" "${C[@]}"
