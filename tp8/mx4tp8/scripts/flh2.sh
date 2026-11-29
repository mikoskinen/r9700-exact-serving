#!/bin/bash
# flh.sh RUN (MXFP4 TP8 agent 27.11. 08:0x) = frl.sh on PREFILL r115 radiance-local:ds41-devpf-db11ffbc-mxf: lever FLH (pp_prb_x + 4096) arms: throwaway {571} 64k, then A {571} / R {1915} / RF {6011} / RF / R / A at idle 16k / 64k / 130k; a1 + loadid32 under {6011}.
# radiance-local:ds41-devpf-4921b703-mxf (FRL + the armed last pass's cone segment staged; unset below 2048 = f2274a88-mxf's program), arms on
# the kept form's IFL base (512 on every arm): A {571} / F {891 = FEL + armed} / R {1915 = FRL} / RA {3963 = FRL + armed cone segment},
# idle colds 16k / 64k / 130k each, order A R RA F F RA R A; a1 + loadid32 under {3963} vs the MXF reference at the end.
# fsa.sh RUN (MXFP4 TP8 agent 27.11. 00:3x) = mxfv.sh (stamped, MXF D3) on radiance-local:ds41-devpf-94f82828-mxf (= DECODE's ds41-dev-fsamxf-859461d5
# (FPIE / FEL + FSA over the MXF base) + PREFILL r114's IFL bin) on THE NIGHT'S KEPT FORM (leader SPAN_MIN 8192, pp_prb_x 59, ds41_bi 70, cut back,
# RSA 195): (1) PREFILL READY 00:16 IFL: [idle, cold 130k, idle, cold 16k] blocks {59} / {571} A B B A + a 16k-after-16k control pair under
# {571}; (2) fresh decode A {stage_noyield 0} c16 / c32; (3) DECODE READY 23:28 / 23:50 FSA exactness first under F9 {stage_noyield 9}: a1 +
# loadid32 + cold 64k / 16k vs the MXF reference; (4) A {0} / F9 {9} / F25 {25} / F8 {8} / A' {0}: c16 + c32 each.
# mxfv.sh RUN (MXFP4 TP8 agent 26.11. 23:0x) = mxfk.sh (MXF on the kept form) for ONE zero-build START-env variant: FOLX = extra follower
# env (e.g. RADIANCE_PP_PRB_LAYERS=15, PREFILL P135 (a)), LEADX = extra leader env; cells = the R form only {ds41_sphc_attn 195}: idle colds
# 130k x2 / 64k x2 / 16k x2, straight 130k, c16 / c32, a1 vs REFM (default START 59's a1m = MXF's rule-B reference). Read vs START 59's R.
# mxfk.sh RUN (MXFP4 TP8 agent 26.11. 22:3x) = mxf-engine-1126/kit/mxf-start.sh (f32d5206) ON THE KEPT FORM (START 57): cut 10,31 + SIDECX
# p108-rsa-w8s-mx4-1031.rad, RSA_MIN_ROWS 4096, fn4 + sched_tail_inner 133664 (cone cut back); image default ds41-pt-mxf-5cfebce2 (hand-over 2,
# CHAIN 0) with PRBX 3 (its core has no PEL / TFL); an MXF image over the one stack image takes PRBX=27. STAMPX (default 1) = STAMP.
# NOTIMERS-equivalent: no T1-T4 (the MXF image has none). Everything else word for word.
# mxf-start.sh RUN (MXF integration 26.11.; for the MXFP4 TP8 pair agent) -- ONE pair start of lever MXF (RADIANCE_DS41_MXF=1, both nodes,
# a START switch: the expert weights are relaid at load) on THE STACK = mx4tp8/scripts/mxstack.sh's form (START 55: PRB + FAL=3, cut 10,32,
# pools 15360 / 16384, PIE 3000 + RADIANCE_PP_SPAN_TAIL=0 on the leader, PWD + PTU fn4 pp_prb_x 3, RSA=1 + RSA_MIN_ROWS 2048, SIDECX
# p108-rsa-w8s-mx4.rad) on radiance-local:ds41-pt-mxf-644fecd7 (hand-over 3 = ds41-pt-pwd-rsa-63cf3c3d + the MXF a8 plugin / lib) with
# R4D_MXF_D3=1 (MXF2's 3-bit d records; D3=0 = the release-bytes form) and RADIANCE_DS41_MXF_CHAIN=192 (the one-launch decode chain on
# passes of <= 192 routed rows that XO does not stage; CHAIN=0 = three launches). SIMG=radiance-local:ds41-pt-mxf-5cfebce2 CHAIN=0 =
# hand-over 2. In process, A B B A:
#   M = {"ds41_sphc_attn":3}   MXF alone (no RSA)          R = {"ds41_sphc_attn":195}  MXF + RSA (= START 55's stack + MXF)
#   cold 130k / 64k / 16k idle-entered: M1, R1, R2, M2; then c16 / c32 under R and under M; identity under M: a1m vs the a8 reference
#   (35b05c4b, info: MXF is a NEW rule-B reference), then a second process of cells with REFA1 = this run's a1m: a1m2 (repeat) + loadid32.
# Env knobs: SIMG, PRBX (3), EXTRA_B / EXTRA_L / EXTRA_SW (as mxstack.sh), MXF=0 (the same start without MXF: the image's 63cf3c3d program).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; K=/home/mikoskinen/gpu/ds41/tp8/loop/kit; RUN=${RUN:-${1:?RUN}}
IMG=${SIMG:-radiance-local:ds41-devpf-db11ffbc-mxf}; PRBX=${PRBX:-571}; MXFV=${MXF:-1}; D3V=${D3:-1}; CHV=${CHAIN:-0}
for h in gpu02 gpu03; do ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { echo "$h: no $IMG (kit/ship-mxf.sh)"; exit 1; }; done
sed 's/^ SIDECX=p30t-i8-w8s-mx4.rad \\$/ SIDECX=${SIDECX:-p30t-i8-w8s-mx4.rad} \\/' $K/mx4-relidx.sh > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/flh2-relidx.sh
[ "$(diff $K/mx4-relidx.sh /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/flh2-relidx.sh | grep -c '^[<>]')" = 2 ] || { echo "mx4-relidx.sh changed: the SIDECX line not found once"; exit 1; }
X="\"pp_prb_x\":$PRBX,\"sched_tail_inner\":133664${EXTRA_SW:+,$EXTRA_SW}"
SM="{\"ds41_sphc_attn\":3,$X}"; SR="{\"ds41_sphc_attn\":195,$X}"
K='"ds41_bi":70,"pp_bg_room":0,"arena_hold":0,"stage_noyield":0,"pp_send_ash":0'
arm() { C+=("sw:p$1$2:{\"pp_prb_x\":$1}" idle:5 "cold16000:$2" idle:5 "cold64000:$2" idle:5 "cold130000:$2"); }
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:k:${SR%\}},$K}")
C+=("sw:p571t:{\"pp_prb_x\":571}" idle:5 cold64000:T0); arm 571 A1; arm 1915 R1; arm 6011 RF1; arm 6011 RF2; arm 1915 R2; arm 571 A2
C+=('sw:p6011z:{"pp_prb_x":6011}' gs:a1rf loadid32:RF 'sw:p571z:{"pp_prb_x":571}')
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1 RADIANCE_DS41_RSA=1 RADIANCE_DS41_RSA_MIN_ROWS=4096 RADIANCE_DS41_MXF=$MXFV R4D_MXF_D3=$D3V RADIANCE_DS41_MXF_CHAIN=$CHV${EXTRA_B:+ $EXTRA_B}"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
L="RADDL=\"RADIANCE_PP_PRB_IDLE_MS=3000 RADIANCE_PP_SPAN_TAIL=0${EXTRA_L:+ $EXTRA_L}${LEADX:+ $LEADX}\" "
ENVS="XFPPX=\"RADIANCE_PP_FOL_ARENA=3${FOLX:+ $FOLX}\" ${L}SIDECX=p108-rsa-w8s-mx4-1031.rad RIMG=$IMG A8=1 STAMP=${STAMPX:-1} RADDB=\"$V\" CUTV=10,31 HPL=15360 HPF=16384 $M"
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
cd /home/mikoskinen/gpu/ds41/tp8/loop || exit 1
eval "env $ENVS bash /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/flh2-relidx.sh $RUN" > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out 2>&1
tail -1 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out | cut -c1-140
REFA1=${REFM:-/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx60-mxk/id/a1m.jsonl} bash $S/mxwait2.sh $RUN "${C[@]}"; rc=$?; rc2=0
for h in gpu02:deepseek gpu03:deepseek-fol; do ssh -n ${h%%:*} "docker logs ${h#*:} 2>&1 | grep -E 'lever MXF|moe_mxf|could not produce|E8M0 row|relaid|one-launch|lever RSA \(tp8|lever PIE: (ENTER|ADOPT)|lever PRB: (ENTER|LEAVE)|weights by tier|relayout' | cut -c1-250 | tail -8"; done
[ "${KEEP:-0}" = 1 ] || ssh -n gpu02 "touch gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/cmd/END"
until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/DONE ]"; do sleep 5; done
echo "$RUN ended rc $rc / $rc2 $(date +%H:%M:%S)"
