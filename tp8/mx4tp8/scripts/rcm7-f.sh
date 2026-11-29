#!/bin/bash
# rcm7.sh RUN HEADROOM_MIB (DECODE round 140, 27.11. 22:3x; COORDINATOR 22:24 (A): the RESIDENCY CURVE on milestone 7's form) =
# mx4tp8/scripts/p15cut-m7.sh (the form mx167-c31m ran: m7 image, cut 10,31, logged, PF_OPS=3 on both nodes) with these and only these
# changes: (1) --gpu-headroom-mib HEADROOM_MIB on BOTH nodes (HEADROOM, passed through mx4-relidx -> sbest54 -> start-twb -> lq-start ->
# mx4-lq-run.sh: '--gpu-headroom-mib ${HEADROOM:-256}'): under RADIANCE_VRAM_EXPERTS_FIRST=1 + RADIANCE_KV_TOKENS the KV pool is at its
# floor, so every MiB of headroom comes out of the expert slab (placement only, rule A: which tier a unit is read from); (2) the cells
# = the coordinator's set in mx167-c31m's order: c1 w0, the kept switches, c16 x2, c32 x2, idle cold 16k x2, a1v (no 64k / 130k / V3 /
# VS / loadid32); (3) the relidx copy is written under tp8/dev/r140/kit (not the test side's scripts dir). SIMG / D3 / XOS / BOTHX /
# LEADX / FOLX as p15cut-m7.sh (rcurve.sh sets mx167's values).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; K=/home/mikoskinen/gpu/ds41/tp8/loop/kit; P=/home/mikoskinen/gpu/ds41/tp8/prefill15
KD=/home/mikoskinen/gpu/ds41/tp8/dev/r140/kit
RUN=${1:?RUN}; H=${2:?HEADROOM MiB}; CUT=10,31; C1=31
case $H in ''|*[!0-9]*) echo "HEADROOM $H: not a number"; exit 1;; esac
export HEADROOM=$H
IMG=${SIMG:-radiance-local:ds41-m7-65e21259-99dd82c8-870a78b4}; D3V=${D3:-2}; XOS=${XOS:-0}
SIDE=p108-rsa-w8s-mx4-1031.rad
for h in gpu02 gpu03; do ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { echo "$h: no $IMG"; exit 1; }; done
ssh -n gpu02 "test -s ~/models/ds41-mx4-lead/$SIDE" || { echo "gpu02: no ~/models/ds41-mx4-lead/$SIDE"; exit 1; }
ssh -n gpu03 "test -s ~/models/ds41-mx4/$SIDE" || { echo "gpu03: no ~/models/ds41-mx4/$SIDE"; exit 1; }
sed 's/^ SIDECX=p30t-i8-w8s-mx4.rad \\$/ SIDECX=${SIDECX:-p30t-i8-w8s-mx4.rad} \\/' $K/mx4-relidx.sh > $KD/rcm7-relidx.sh
[ "$(diff $K/mx4-relidx.sh $KD/rcm7-relidx.sh | grep -c '^[<>]')" = 2 ] || { echo "mx4-relidx.sh changed: the SIDECX line not found once"; exit 1; }
X='"pp_prb_x":497531,"sched_tail_inner":133664,"ds41_bi":119,"pp_bg_room":1159729216,"arena_hold":300000,"stage_noyield":0,"pp_send_ash":0'; DR7='{"sched_row_cap":64,"pp_merge":0,"dspark_conf":123006330,"draft_short_blk":4,"draft_occ":17,"draft_dcap":4,"ds41_e2":35,"ds41_wmk":40019,"ds41_argather":64,"dspark_mhr":17237759,"drafter_bf":120}'
SR="{\"ds41_sphc_attn\":195,$X}"
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:r:$SR" "sw:dr:$DR7" c16:1:v1 c16:1:v2 c32:1:v1 c32:1:v2
   idle:5 cold16000:V1 idle:5 cold16000:V2 gs:a1v)
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=$XOS RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1 RADIANCE_DS41_RSA=1 RADIANCE_DS41_RSA_MIN_ROWS=4096 RADIANCE_DS41_MXF=1 R4D_MXF_D3=$D3V RADIANCE_DS41_MXF_CHAIN=0${BOTHX:+ $BOTHX}"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
L="RADDL=\"RADIANCE_PP_PRB_IDLE_MS=3000 RADIANCE_PP_SPAN_TAIL=0 RADIANCE_SCHED_SPAN_MIN=8192${LEADX:+ $LEADX}\" "
ENVS="XFPPX=\"RADIANCE_PP_FOL_ARENA=3${FOLX:+ $FOLX}\" MXAD=\"env file RADIANCE_DS41_DRO\" ${L}SIDECX=$SIDE RIMG=$IMG A8=1 STAMP=0 RADDB=\"$V\" CUTV=$CUT HPL=${HPL:-15360} HPF=${HPF:-16384} $M"
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
cd /home/mikoskinen/gpu/ds41/tp8/loop || exit 1
eval "env $ENVS bash $KD/rcm7-relidx.sh $RUN" > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out 2>&1
tail -1 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out | cut -c1-140
# the headroom check: both budgets must print it, both movers' slab slots go into the .out (vs mx167-c31m: leader / follower rank 0 5394)
for h in gpu02:deepseek gpu03:deepseek-fol; do
  until ssh -n ${h%%:*} "docker logs ${h#*:} 2>&1 | grep -q 'mover: .*slab slots'"; do sleep 10; ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/DONE ]" && break; done
  echo "${h%%:*} headroom / slab: $(ssh -n ${h%%:*} "docker logs ${h#*:} 2>&1 | grep -E -- '--gpu-headroom-mib [0-9.]+ MiB|  experts  .*of it|I\[[0-3]\] mover: [0-9]+ slab slots' | cut -c32-130 | tr '\n' '|'")"
done
REFA1=${REFM:-/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx60-mxk/id/a1m.jsonl} bash $S/mxwait2.sh $RUN "${C[@]}"; rc=$?
for h in gpu02:deepseek gpu03:deepseek-fol; do ssh -n ${h%%:*} "docker logs ${h#*:} 2>&1 | grep -E 'layer ranges RADIANCE_DS41_LAYERS|mover: .*slab slots|lever TFL: [0-9]+ units|lever PRB: LEAVE|lever RSA \(tp8' | cut -c1-230 | tail -6"; done
[ "${KEEP:-0}" = 1 ] || ssh -n gpu02 "touch gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/cmd/END"
until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/DONE ]"; do sleep 5; done
echo "$RUN ended rc $rc headroom $H $(date +%H:%M:%S)"
