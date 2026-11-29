#!/bin/bash
# START 50 mx50-pie (MXFP4 TP8 agent 2, 26.11.) = PREFILL r111 READY 18:38 / TESTQUEUE 18:38: lever PIE (RADIANCE_PP_PRB_IDLE_MS=3000 on the leader: PRB
# enters the body while the leader is idle; a cold adopts it) on radiance-local:ds41-devpf-f0a38a21-prb (= 98d110c6-prbx + PIE + P128c's span minimum;
# unset = 98d110c6-prbx program) with START 49 env (the kept cut 10,32, pools 15360 / 16384). Arms by the gap before a cold (mx4-qcell2.sh): A = coldnc (a 2-token request, then the cold at
# once, no cool), B = idle:5 then the cold; 16k A B B A, 64k A B B A, 130k B; c16 x2 / c32 / a1x / loadid32 as START 44; a1 after 5 s idle (the price).
# Then DECODE r120's EKP in process (READY ADDENDUM 17:14; in this image): {"stage_noyield": 2 / 4 / 0} each with c16 / c32 / an A-form cold 64k.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:-mx50-pie}
C=('sw:hb:{"place_hb":960}' c1:1:w0
   coldnc16000:A1 idle:5 cold16000:B1 idle:5 cold16000:B2 coldnc16000:A2
   coldnc64000:A1 idle:5 cold64000:B1 idle:5 cold64000:B2 coldnc64000:A2
   idle:5 cold130000:B1 c16:1:a c32:1:a c16:1:b gs:a1x loadid32:F idle:5 gs:a1i
   'sw:ekp2:{"stage_noyield":2}' c16:1:e2 c32:1:e2 coldnc64000:E2 'sw:ekp4:{"stage_noyield":4}' c16:1:e4 c32:1:e4 coldnc64000:E4
   'sw:ekp0:{"stage_noyield":0}' c16:1:e0 c32:1:e0 coldnc64000:E0)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1'
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
PREV=${PREV:-p3dry1} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain2.sh $RUN "XFPPX=\"RADIANCE_PP_FOL_ARENA=3\" RADDL=\"RADIANCE_PP_PRB_IDLE_MS=3000\" RIMG=radiance-local:ds41-devpf-f0a38a21-prb A8=1 STAMP=1 RADDB=\"$V\" CUTV=10,32 HPL=15360 HPF=16384 $M" "${C[@]}"
