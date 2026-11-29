#!/bin/bash
# relidxu-1n.sh (P3 builder 28.11., the 8C1N test) = loop kit mx4-relidxu.sh word for word but its last call (sbest54u-1n.sh)
# mx4-relidxu.sh (MXFP4 TP8 agent 26.11. 22:2x, the owner's UNLOGGED read) = mx4-relidx.sh with SIDECX overridable, without RADIANCE_DS41_TK2_STATS / PF_LAYERS / PF_OPS (both) and RADIANCE_LOG_STEP_HOST / RADIANCE_PC_MISS (leader), through mx4-sbest54u.sh; otherwise word for word.
# mx4-relidx.sh NAME (26.11.2026, MXFP4 TP8 agent; tp8/mx4tp8, write-up tp8/mx4tp8-1126.md): THE RELEASE'S MXFP4 EXPERT CONTAINER on the pair =
# relidx.sh's release form (lq341-id: no FORCE_AL, RGATE 61, WIN_STEPS 6, TK2_STATS) through the mx4-* copies of sbest54 / start-twb / lq-start /
# lq-run (mx4-lq-run.sh on the nodes), with these and only these differences:
#   model      gpu02 ~/models/ds41-mx4-lead (SPARSE: header + layers 0-9 + globals + 32-42 = the leader's bytes at --pp-cut 10,32),
#              gpu03 ~/models/ds41-mx4 (the whole file); both deepseek-v4.1-flash-1017-mxfp4-official.rad (415,036,870,656 B)
#   sidecar    p30t-i8-w8s-mx4.rad on both = each node's p30t-i8-w8s.rad with sidecar.container_bytes rebound (entries untouched)
#   env file   RADIANCE_DS41_ETP=0 (+ MXENV, e.g. RADIANCE_XPREFETCH=1)
#   host pool  --host-pool-mib HPL on the leader / HPF on the follower (allow-diff 'option --host-pool-mib')
#   allow-diff 'model': the leader's SPARSE copy (holes where the follower's layers are) has another sampled fingerprint (core/engine_node.cpp:454 net::sampled_identity, 17 x 4 MiB samples) by design
#   cells      NOCOLD=1, no SWX variants (RSWX), HOLD=1 HOLDMIN (240): the quick loop drives cells by kit mx4-qcell.sh on gpu02
#   per-op     RADIANCE_DS41_PF_LAYERS=8192 RADIANCE_DS41_PF_OPS=2 on both nodes (lq340-arc's prefill lines)
# Start-flag knobs pass through: MNBT PSPAN PINTER HEADROOM PCM CKI NSPECX (mx4-lq-run.sh). KVC (default 0 = no KV-copy check).
# XMC=1 (lever XMC, 26.11.): image radiance-local:ds41-mx4-xmc1 (= ds41-dev-eb89cc25 + share/radiance-xmc/kernels/libr4d.so = the base's
#   dfdf66cd with g_xm_cap 512 -> 65536) and RADIANCE_HOME=/opt/radiance/share/radiance-xmc:/opt/radiance/share/radiance on both nodes, so
#   every moe_gemm_ggml type=mxfp4 call takes drafter_mx's form (prefill too); XMC unset = the base's files.
cd /home/mikoskinen/gpu/ds41/tp8/loop/kit
# A8=1 (lever A8 / P64, the (b) build of 26.11., COORD 09:45 READY): image radiance-local:ds41-mx4-a8v1, RADIANCE_HOME=radiance-a8 (libr4d 0417633c =
#   dfdf66cd + the DS P64 rule, deepseek41 54ce7d94 = daf49aa5 + MX_A8) + RADIANCE_DS41_MX_A8=1 (trunk experts as moe_gemm_mxfp4a8, fp8 activations)
#   + R4D_MX_P64_DS=1 (the P64 / pipelined tiles for DS shapes) on both nodes. Rule B (its own reference).
[ "${A8:-0}" = 1 ] && { RIMG=${RIMG:-radiance-local:ds41-mx4-a8v1}; RADDB="RADIANCE_HOME=/opt/radiance/share/radiance-a8:/opt/radiance/share/radiance RADIANCE_DS41_MX_A8=1 R4D_MX_P64_DS=1${RADDB:+ $RADDB}"; }
[ "${XMC:-0}" = 1 ] && { RIMG=${RIMG:-radiance-local:ds41-mx4-xmc1}; RADDB="RADIANCE_HOME=/opt/radiance/share/radiance-xmc:/opt/radiance/share/radiance${RADDB:+ $RADDB}"; }
# MRA=1 / MRB=1 (VRAM AUDIT READY 11:55): --max-model-len 262144, no RADIANCE_PP_SEG_LAYERS (both), no leader RADIANCE_PP_SEND_ASH + switch
#   pp_send_ash 0 (kit/mx4-sw-mra.json); MRB adds RADIANCE_DS41_TWIN=0 + switch ds41_twin 0 (kit/mx4-sw-mrb.json). Pools = the caller's HPL / HPF.
SWJX=${SWJO:-ms59i-sw.json}
{ [ "${MRA:-0}" = 1 ] || [ "${MRB:-0}" = 1 ]; } && { export MML=262144 NOASH=1 SEGLX=none; SWJX=mx4-sw-mra.json; }
[ "${MRB:-0}" = 1 ] && { export TWINV=0; SWJX=mx4-sw-mrb.json; }
export MDIR_gpu02=/home/mikoskinen/models/ds41-mx4-lead MDIR_gpu03=${MDIR2P2:-/home/mikoskinen/models/ds41-mx4} MFILE=deepseek-v4.1-flash-1017-mxfp4-official.rad
export HPM_X8_gpu02=${HPL:?HPL = leader host pool MiB a rank} HPM_X8_gpu03=${HPF:?HPF = follower host pool MiB a rank}
export ENVSET="RADIANCE_DS41_ETP=0${MXENV:+ $MXENV}"
IMGX=${RIMG:-radiance-local:ds41-dev-eb89cc25} SWJ=$SWJX XLX="--keep-alive-timeout 1800${MXLX:+ $MXLX}" XFX="--keep-alive-timeout 1800${MXFX:+ $MXFX}" KVC=${KVC:-0} \
 NOC16=1 NOC32=1 NOCOLD=1 XADX="env file RADIANCE_DRAFT_COLD,option --host-pool-mib,model${MXAD:+,$MXAD}" SWXF=${RSWX:-} HOLD=1 HOLDMIN=${HOLDMIN:-240} \
 SIDECX=${SIDECX:-p30t-i8-w8s-mx4.rad} \
 ADDB="RADIANCE_DS41_IDXKEY=mxfp4 RADIANCE_PP_BG_ROWS=8 RADIANCE_PP_LANE_ROWS=4 RADIANCE_STEP_NULL_BT=1 RADIANCE_KVRAM=1 RADIANCE_PP_WIN_STEPS=6${RADDB:+ $RADDB}" \
 ADDL="RADIANCE_SCHED_ADMIT_GATE=${RGATE:-61} RADIANCE_PC_WALK_SKIP=1 RADIANCE_PREFIX_EXACT=5 RADIANCE_SCHED_SRB_SEAT=1 RADIANCE_DRAFT_CTXSKIP_SLOTS=32 RADIANCE_DRAFT_COLD=/opt/radiance/share/radiance/dch/xstats-dsp16-1116.json${RADDL:+ $RADDL}" \
 bash /home/mikoskinen/gpu/ds41/tp8/p3/kit2p2/sbest54u-2p2.sh ${1:?NAME}
