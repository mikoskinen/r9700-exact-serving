#!/bin/bash
# sbest54u-1n.sh (P3 builder 28.11., the 8C1N test) = loop kit mx4-sbest54u.sh word for word but its last call (start-twbu-1n.sh)
# mx4-sbest54u.sh (MXFP4 TP8 agent 26.11. 22:2x) = mx4-sbest54.sh calling mx4-start-twbu.sh (the unlogged read); otherwise word for word.
# mx4-sbest54.sh (26.11. MXFP4 TP8 agent) = sbest54.sh calling mx4-start-twb.sh; + NOASH=1 (no leader RADIANCE_PP_SEND_ASH) and SEGLX (SEGL, default 2; 'none' drops it) for the VRAM audit's MR arms; otherwise word for word.
# sbest54.sh NAME (TEST n9r9 23.11. 22:5x): BEST's start (BEST.md 22:42 = lq301-ms54) on PREFILL UPDATE 54 radiance-local:ds41-devpf-fc7ac1b8, served DEFAULT home
# (no RADIANCE_HOME): the stack + ARF + WKG + WCN + D87 + DXS + W8S + SNH 1 + WST 258 + RBG 1 + LBG 2; START switches kit/ms54-sw.json (5c1ee0f9).
# Env knobs: IMGX (image), KVC=64 (KV check 64 + ROLL 16 + PACE 1; default 0), CELLS (vq | ms), SWXF (arms file in the nodes' tp8-s4/kit), HOLD / HOLDMIN,
# G16 / G32 (quick-screen gens, default 1), VG1 / VG4 / VG8 / VG16 / VG32 (variant gens), NOC16 / NOC32 / NOCOLD (start-twb.sh reads them from the env).
# Low-load hunt (COORD 22:43, first start of the next DeepSeek pair window):
#   NOC16=1 NOC32=1 NOCOLD=1 VG1=3 VG4=3 VG8=3 SWXF=swx-lowload.txt bash sbest54.sh lq302-low
#   then: ssh gpu02 'cd ~/gpu/ds41/exl3-test/runs/xdsm/tp8loop/lq302-low && python3 -I ~/gpu/ds41/tp8-s4/kit/lanesplit.py . && python3 -I ~/gpu/ds41/tp8-s4/kit/steps.py . && python3 -I ~/gpu/ds41/tp8-s4/kit/clientrate.py .'
cd /home/mikoskinen/gpu/ds41/tp8/loop/kit
BXPPX="RADIANCE_DS41_ATTN_SKIP=1 RADIANCE_DS41_ROPE8=1 RADIANCE_DS41_DSPARK_WIL=1 RADIANCE_PP_NODE_IDLE=2 RADIANCE_PP_NODE_IDLE_S=10 RADIANCE_DS41_GATHER_W=1 RADIANCE_DS41_DSPARK_FCS=1 RADIANCE_DS41_SPHC_ATTN=3 RADIANCE_DS41_CAND_SPLIT=1 RADIANCE_DS41_Q6IL=1 RADIANCE_DS41_Q8IL=1 RADIANCE_DS41_Q5IL=1 RADIANCE_DS41_DSPARK_RF=1 RADIANCE_AQL_HDP_FLUSH=1"
BXLPPX="$( [ "${NOASH:-0}" = 1 ] || printf "RADIANCE_PP_SEND_ASH=2048 ")RADIANCE_SCHED_PUB_PROMPT=2 RADIANCE_SCHED_PUB_HOLD_MS=3000 RADIANCE_SCHED_LANE_ROOM=1"
BXAD="switches,env RADIANCE_PP_SEND_ASH,env RADIANCE_SCHED_PUB_PROMPT,env RADIANCE_SCHED_PUB_HOLD_MS,env RADIANCE_SCHED_LANE_ROOM"
PCN="RADIANCE_DS41_AR_PCN=1 RADIANCE_DS41_AR_PCN_BI=1"; [ "${KVC:-0}" != 0 ] && PCN="$PCN RADIANCE_PP_KV_CHECK_ROLL=16 RADIANCE_PP_KV_CHECK_ROLL_PACE=1 RADIANCE_PP_KV_CHECK_DEFER=1"
# r7 (TEST 24.11. 05:08; FINDINGS F87 UPDATE 05:08 = DECODE NOTE 04:45): a KVC start defers a due KV-copy check past prompt rows (lever P37), so its low-load arms read like a KV-off start.
DXS="RADIANCE_DS41_GSE=0 RADIANCE_DS41_DSPARK_DSF=0 RADIANCE_DS41_DSPARK_DPR=0 RADIANCE_DS41_DSPARK_DPH=0 RADIANCE_DS41_DSPARK_DQR=0 RADIANCE_DS41_DSPARK_DKP=0 RADIANCE_DS41_DSPARK_EMG=0"
LDX="RADIANCE_PREFIX_RESET_TRIM=1 RADIANCE_DS41_DSPARK_W1P=0 RADIANCE_DS41_DSPARK_CWK=0 RADIANCE_DS41_DSPARK_PWO=0 RADIANCE_DS41_DSPARK_DKF=1 RADIANCE_DS41_WALK_W8=0 RADIANCE_DS41_DSPARK_ARF=2 RADIANCE_DS41_DSPARK_ARF_NB=8 RADIANCE_DS41_DSPARK_ARF_NT=256"
# n10r10 (TEST round 4, kit for the next DS window): ADDB = extra env on BOTH nodes (e.g. RADIANCE_DS41_IDXKEY=mxfp4), ADDL = extra LEADER env
# (e.g. RADIANCE_DS41_DSPARK_DPC=0 RADIANCE_DS41_DSPARK_CNL=0); their names join the allow-diff. SIDECX = sidecar (default p30t-i8-w8s.rad).
# STAMP / CUTV pass through from the env to start-twb.sh. Unset = the 22:5x script byte for byte in effect.
XA=""; for v in $DXS $LDX ${ADDB:-} ${ADDL:-}; do XA="$XA,env ${v%%=*}"; done
# TEST 24.11. 20:47 (lq321 refused: 'env file RADIANCE_DRAFT_COLD: this node <hash>, the peer has none'): XADX = more allow-diff keys
# (e.g. XADX="env file RADIANCE_DRAFT_COLD" for the leader-only DCH stats file); unset = as before.
[ -n "${XADX:-}" ] && XA="$XA,$XADX"
IMGO=${IMGX:-radiance-local:ds41-devpf-fc7ac1b8} SEGL=${SEGLX:-2} MHR=7 DSS=2,3 KVCHECK=${KVC:-0} SIDEC=${SIDECX:-p30t-i8-w8s.rad} SW="$(cat ${SWJ:-ms54-sw.json})" \
 XPPX="$BXPPX RADIANCE_SCHED_PREEMPT_REPLAY=1 $PCN $DXS${ADDB:+ $ADDB}" XLPPX="$BXLPPX $LDX${ADDL:+ $ADDL}" XAD="$BXAD$XA" \
 G16=${G16:-1} G32=${G32:-1} VG16=${VG16:-1} VG32=${VG32:-1} SWXF="${SWXF:-}" HOLD="${HOLD:-}" HOLDMIN="${HOLDMIN:-25}" CELLS=${CELLS:-vq} bash /home/mikoskinen/gpu/ds41/tp8/p3/kit8c1n/start-twbu-1n.sh ${1:?NAME}
