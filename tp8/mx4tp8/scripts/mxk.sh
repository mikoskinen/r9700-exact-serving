#!/bin/bash
# mxk.sh RUN (MXFP4 TP8 agent 26.11. 22:5x; coordinator OWNER 22:5x) = mxfk.sh on radiance-local:ds41-pt-mxfmx1-41522f4e (bin 7511339d: PEL / TFL,
# PIE, PWD / PTU, ALH + plugin b6ef8b94: MXF D3 + MX1 / SPM / TBG + lib afcb1c4a): THE FULL KEPT FORM (pp_prb_x 27, cone cut back, RSA 4096 {195},
# cut 10,31, sidecar -1031) + RADIANCE_DS41_MXF=1 R4D_MXF_D3=1. Process 1 (info vs START 59's a1m): colds 130k x2 / 64k / 16k idle + straight,
# c16 / c32, gs a1m. Process 2 (vs THIS run's a1m = the image's rule-B reference): a1m2, loadid32; MX1 {ds41_bi 70}: a1 + loadid32;
# MX1 + SPM {119 + room}: a1 + loadid32 + cold 64k; c16 x2 / c32 under A / M / S / H {arena_hold 100} / MSH; A' c32; the c16-spread probe.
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
IMG=${SIMG:-radiance-local:ds41-pt-mxfmx1-41522f4e}; PRBX=${PRBX:-27}; MXFV=${MXF:-1}; D3V=${D3:-1}; CHV=${CHAIN:-0}
for h in gpu02 gpu03; do ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { echo "$h: no $IMG (kit/ship-mxf.sh)"; exit 1; }; done
sed 's/^ SIDECX=p30t-i8-w8s-mx4.rad \\$/ SIDECX=${SIDECX:-p30t-i8-w8s-mx4.rad} \\/' $K/mx4-relidx.sh > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/mxk-relidx.sh
[ "$(diff $K/mx4-relidx.sh /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/mxk-relidx.sh | grep -c '^[<>]')" = 2 ] || { echo "mx4-relidx.sh changed: the SIDECX line not found once"; exit 1; }
X="\"pp_prb_x\":$PRBX,\"sched_tail_inner\":133664${EXTRA_SW:+,$EXTRA_SW}"
SM="{\"ds41_sphc_attn\":3,$X}"; SR="{\"ds41_sphc_attn\":195,$X}"
A='"ds41_bi":6,"pp_bg_room":0,"arena_hold":0'
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:k:${SR%\}},$A}"
   idle:5 cold130000:K1 idle:5 cold130000:K2 idle:5 cold64000:K idle:5 cold16000:K coldnc130000:KS coldnc64000:KS coldnc16000:KS
   c16:1:k c32:1:k gs:a1m)
C2=("sw:k2:{$A}" gs:a1m2 loadid32:K
   'sw:m:{"ds41_bi":70}' gs:a1mx1 loadid32:M
   'sw:msp:{"ds41_bi":119,"pp_bg_room":2101312}' gs:a1msp loadid32:S cold64000:S
   "sw:a:{$A}" c16:1:a c16:1:a2 c32:1:a
   'sw:m2:{"ds41_bi":70,"pp_bg_room":0,"arena_hold":0}' c16:1:m c16:1:m2 c32:1:m
   'sw:s:{"ds41_bi":55,"pp_bg_room":2101312,"arena_hold":0}' c16:1:s c16:1:s2 c32:1:s
   'sw:h:{"ds41_bi":6,"pp_bg_room":0,"arena_hold":100}' c16:1:h c16:1:h2 c32:1:h
   'sw:msh:{"ds41_bi":119,"pp_bg_room":2101312,"arena_hold":100}' c16:1:msh c16:1:msh2 c32:1:msh
   "sw:a3:{$A}" c32:1:a3
   idle:5 cold130000:Z idle:5 cold64000:Z c16:1:z0 idle:120 c16:1:z2)
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1 RADIANCE_DS41_RSA=1 RADIANCE_DS41_RSA_MIN_ROWS=4096 RADIANCE_DS41_MXF=$MXFV R4D_MXF_D3=$D3V RADIANCE_DS41_MXF_CHAIN=$CHV${EXTRA_B:+ $EXTRA_B}"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
L="RADDL=\"RADIANCE_PP_PRB_IDLE_MS=3000 RADIANCE_PP_SPAN_TAIL=0${EXTRA_L:+ $EXTRA_L}\" "
ENVS="XFPPX=\"RADIANCE_PP_FOL_ARENA=3\" ${L}SIDECX=p108-rsa-w8s-mx4-1031.rad RIMG=$IMG A8=1 STAMP=${STAMPX:-1} RADDB=\"$V\" CUTV=10,31 HPL=15360 HPF=16384 $M"
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
cd /home/mikoskinen/gpu/ds41/tp8/loop || exit 1
eval "env $ENVS bash /home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts/mxk-relidx.sh $RUN" > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out 2>&1
tail -1 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out | cut -c1-140
REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx59-mxf/id/a1m.jsonl bash $S/mxwait2.sh $RUN "${C[@]}"; rc=$?
REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/id/a1m.jsonl bash $S/mxwait2.sh $RUN "${C2[@]}"; rc2=$?
for h in gpu02:deepseek gpu03:deepseek-fol; do ssh -n ${h%%:*} "docker logs ${h#*:} 2>&1 | grep -E 'lever (MXF|MX1|SPM|ALH|PEL|TFL)|moe_mxf|could not produce|E8M0 row|relaid|one-launch|lever RSA \(tp8|lever PIE: (ENTER|ADOPT)|lever PRB: (ENTER|LEAVE)|weights by tier|relayout' | cut -c1-250 | tail -8"; done
[ "${KEEP:-0}" = 1 ] || ssh -n gpu02 "touch gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/cmd/END"
until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/DONE ]"; do sleep 5; done
echo "$RUN ended rc $rc / $rc2 $(date +%H:%M:%S)"
