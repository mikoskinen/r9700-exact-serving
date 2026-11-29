#!/bin/bash
# nextpwd.sh (MXFP4 TP8 agent 2, 26.11.) = PREFILL TEAM READY-6 (18:53, updated 19:05): levers PWD + PTU on PRB, image radiance-local:ds41-pt-pwd-5e459406
# (= f0a38a21-prb + PWD + PTU split by node; fn4 pp_prb_x 0..7: bit 1 PWD, bit 2 leader PTU, bit 4 follower PTU; unset = f0a38a21-prb's program).
# Form: START 44's env at the cut START 49 kept (10,32, pools 15360 / 16384); PIEMS=<ms> adds RADIANCE_PP_PRB_IDLE_MS on the leader and PIE's two arms
# (set it to what START 53 PIE kept; unset = PIE not in the form). Cells = READY-6's list (mx4-qcell2.sh: coldnc / idle).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${RUN:?RUN}
C=('sw:hb:{"place_hb":960}' c1:1:w0
   'sw:x0:{"pp_prb_x":0}' c1:1:a1 coldnc64000:A1 'sw:x3:{"pp_prb_x":3}' c1:1:b1 coldnc64000:B1 c1:1:b2 coldnc64000:B2
   'sw:x0b:{"pp_prb_x":0}' c1:1:a2 coldnc64000:A2
   c1:1:a3 coldnc16000:A1 'sw:x3b:{"pp_prb_x":3}' c1:1:b3 coldnc16000:B1 c1:1:b4 coldnc16000:B2 'sw:x0c:{"pp_prb_x":0}' c1:1:a4 coldnc16000:A2
   'sw:x1:{"pp_prb_x":1}' c1:1:p1 coldnc64000:P1 c1:1:p2 coldnc16000:P1
   'sw:x2:{"pp_prb_x":2}' c1:1:t1 coldnc64000:T1 c1:1:t2 coldnc16000:T1
   'sw:x7:{"pp_prb_x":7}' c1:1:f1 coldnc64000:F1 c1:1:f2 coldnc16000:F1
   'sw:x3c:{"pp_prb_x":3}' c1:1:b5 coldnc130000:B1 'sw:x0d:{"pp_prb_x":0}' c1:1:a5 coldnc130000:A1)
[ -n "${PIEMS:-}" ] && C+=('sw:x0e:{"pp_prb_x":0}' c1:1:a6 idle:5 cold64000:IA 'sw:x3d:{"pp_prb_x":3}' c1:1:b6 idle:5 cold64000:IB)
C+=('sw:x3e:{"pp_prb_x":3}' c16:1:a c32:1:a gs:a1x loadid32:F 'sw:x0f:{"pp_prb_x":0}' c16:1:b)
V='RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1'
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
L=""; [ -n "${PIEMS:-}" ] && L="RADDL=\"RADIANCE_PP_PRB_IDLE_MS=$PIEMS\" "
PREV=${PREV:?PREV} REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxchain2.sh $RUN "XFPPX=\"RADIANCE_PP_FOL_ARENA=3\" ${L}RIMG=radiance-local:ds41-pt-pwd-5e459406 A8=1 STAMP=1 RADDB=\"$V\" CUTV=10,32 HPL=15360 HPF=16384 $M" "${C[@]}"
