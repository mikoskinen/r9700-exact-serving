#!/bin/bash
# mxstack.sh RUN (MXFP4 TP8 agent 2, owner 20:4x: ONE stacked start, short cells) -- the prefill push's stack on radiance-local:ds41-pt-pwd-rsa-63cf3c3d:
# PRB + FAL=3, cut 10,32 (pools 15360 / 16384), PIE 3000 + RADIANCE_PP_SPAN_TAIL=0 on the leader (PREFILL15 item), PWD + PTU (fn4 pp_prb_x $PRBX, default 3),
# RSA=1 + RSA_MIN_ROWS 2048 issued by fn4 ds41_sphc_attn 195, SIDECX p108-rsa-w8s-mx4.rad (gpu03's cut-10,32 sidecar). EXTRA_L / EXTRA_B / EXTRA_SW add a
# READY's leader env / both-node env / fn4 JSON on top. Cells: 130k / 64k / 16k once idle-entered (idle 5 s) and once straight (coldnc), c16 / c32 once, a1x.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; K=/home/mikoskinen/gpu/ds41/tp8/loop/kit; RUN=${RUN:?RUN}
IMG=${SIMG:-radiance-local:ds41-pt-pwd-rsa-63cf3c3d}; PRBX=${PRBX:-3}
sed 's/^ SIDECX=p30t-i8-w8s-mx4.rad \\$/ SIDECX=${SIDECX:-p30t-i8-w8s-mx4.rad} \\/' $K/mx4-relidx.sh > $S/stack-relidx.sh
[ "$(diff $K/mx4-relidx.sh $S/stack-relidx.sh | grep -c '^[<>]')" = 2 ] || { echo "mx4-relidx.sh changed: the SIDECX line not found once"; exit 1; }
SW="{\"ds41_sphc_attn\":195,\"pp_prb_x\":$PRBX${EXTRA_SW:+,$EXTRA_SW}}"
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:stack:$SW" idle:5 cold130000:I coldnc130000:S idle:5 cold64000:I coldnc64000:S idle:5 cold16000:I coldnc16000:S c16:1:a c32:1:a gs:a1x)
# CELLS=r3: PREFILL15 READY-3 (20:45) cells on this exact form: CONE1 cut back A K K A at idle 130k + 64k, SNY once, a1x / c16 / c32 under K
[ "${CELLS:-}" = r3 ] && C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:stack:$SW" idle:5 cold130000:A1 'sw:k:{"sched_tail_inner":133664}' idle:5 cold130000:K1 idle:5 cold64000:K1 idle:5 cold130000:K2 'sw:k0:{"sched_tail_inner":1}' idle:5 cold64000:A1 idle:5 cold130000:A2 'sw:s:{"stage_noyield":1}' idle:5 cold130000:S1 'sw:s0:{"stage_noyield":0}' 'sw:k2:{"sched_tail_inner":133664}' gs:a1x c16:1:k c32:1:k)
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=8 RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1 RADIANCE_DS41_RSA=1 RADIANCE_DS41_RSA_MIN_ROWS=2048${EXTRA_B:+ $EXTRA_B}"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
L="RADDL=\"RADIANCE_PP_PRB_IDLE_MS=3000 RADIANCE_PP_SPAN_TAIL=0${EXTRA_L:+ $EXTRA_L}\" "
ENVS="XFPPX=\"RADIANCE_PP_FOL_ARENA=3\" ${L}SIDECX=p108-rsa-w8s-mx4.rad RIMG=$IMG A8=1 STAMP=1 RADDB=\"$V\" CUTV=10,32 HPL=15360 HPF=16384 $M"
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
cd /home/mikoskinen/gpu/ds41/tp8/loop || exit 1
eval "env $ENVS bash $S/stack-relidx.sh $RUN" > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out 2>&1
tail -1 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out | cut -c1-140
REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxwait2.sh $RUN "${C[@]}"; rc=$?
for h in gpu02:deepseek gpu03:deepseek-fol; do ssh -n ${h%%:*} "docker logs ${h#*:} 2>&1 | grep -E 'lever RSA \(tp8|lever PIE: (ENTER|ADOPT)|lever PRB: (ENTER|LEAVE)' | cut -c1-250 | tail -3"; done
[ "${KEEP:-0}" = 1 ] || ssh -n gpu02 "touch gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/cmd/END"
until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/DONE ]"; do sleep 5; done
echo "$RUN ended rc $rc $(date +%H:%M:%S)"
