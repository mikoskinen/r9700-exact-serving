#!/bin/bash
# nmx.sh RUN (MXFP4 TP8 agent 27.11. 08:1x; coordinator 07:5x + DRAFTER round 249 READY 07:15) -- the merge / depth-3 start on DRAFTER's
# lever NMX image radiance-local:ds41-drafter-nmx-cd691696 (= ds41-devpf-94f82828-mxfk-e03a03ab + deepseek41.so c64e9a21) in START 91's
# form (D3=2, PAD4K 0, XO_SLOTS 0, leader SPAN_MIN 8192, fn4 {195, 571, 133664, ds41_bi 70, 0, 0, 0}), LOGGED + STAMPED as START 88
# (mxfv.sh's chain), with start env on BOTH nodes RADIANCE_DS41_MX1_MAX=64 RADIANCE_DS41_BI_DBAND=1 RADIANCE_DS41_DKV_GPIECE=1 and
# RADIANCE_PP_LANE0_ROWS UNSET on both (DECODE 07:50: =1 holds fn4 pp_merge at 0). In process:
#   A  = {sched_row_cap 48, pp_merge 0, dspark_conf 122006330, draft_short_blk 3}   (START 91's switches)
#   M0 = {sched_row_cap 48, pp_merge 2, ...A}       M = {sched_row_cap 64, pp_merge 2, draft_short_blk 2}
#   D3 = {sched_row_cap 64, pp_merge 0, dspark_conf 123006330, draft_short_blk 3}
# Order (exactness first, rule B vs the MXF reference a1m): a1 + loadid32 under M, then under D3; then c16 / c32 in A M D3 M0 M0 D3 M A.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; K=/home/mikoskinen/gpu/ds41/tp8/loop/kit; RUN=${RUN:-${1:?RUN}}
IMG=${SIMG:-radiance-local:ds41-drafter-nmx-cd691696}
for h in gpu02 gpu03; do ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { echo "$h: no $IMG"; exit 1; }; done
sed 's/^ SIDECX=p30t-i8-w8s-mx4.rad \\$/ SIDECX=${SIDECX:-p30t-i8-w8s-mx4.rad} \\/' $K/mx4-relidx.sh > $S/nmx-relidx.sh
[ "$(diff $K/mx4-relidx.sh $S/nmx-relidx.sh | grep -c '^[<>]')" = 2 ] || { echo "mx4-relidx.sh changed: the SIDECX line not found once"; exit 1; }
SR='{"ds41_sphc_attn":195,"pp_prb_x":571,"sched_tail_inner":133664,"ds41_bi":70,"pp_bg_room":0,"arena_hold":0,"stage_noyield":0,"pp_send_ash":0}'
A='{"sched_row_cap":48,"pp_merge":0,"dspark_conf":122006330,"draft_short_blk":3}'
Z='{"sched_row_cap":48,"pp_merge":2,"dspark_conf":122006330,"draft_short_blk":3}'
MM='{"sched_row_cap":64,"pp_merge":2,"dspark_conf":122006330,"draft_short_blk":2}'
D='{"sched_row_cap":64,"pp_merge":0,"dspark_conf":123006330,"draft_short_blk":3}'
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:r:$SR" "sw:a0:$A"
   "sw:m0:$MM" gs:a1M loadid32:M
   "sw:d0:$D" gs:a1D loadid32:D
   "sw:a1:$A" c16:1:A1 c32:1:A1 "sw:m1:$MM" c16:1:M1 c32:1:M1 "sw:d1:$D" c16:1:D1 c32:1:D1 "sw:z1:$Z" c16:1:Z1 c32:1:Z1
   c16:1:Z2 c32:1:Z2 "sw:d2:$D" c16:1:D2 c32:1:D2 "sw:m2:$MM" c16:1:M2 c32:1:M2 "sw:a2:$A" c16:1:A2 c32:1:A2)
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=${XOS:-0} RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1 RADIANCE_DS41_RSA=1 RADIANCE_DS41_RSA_MIN_ROWS=4096 RADIANCE_DS41_MXF=1 R4D_MXF_D3=${D3:-2} RADIANCE_DS41_MXF_CHAIN=0 R4D_MXF_PAD4K=0 RADIANCE_DS41_MX1_MAX=64 RADIANCE_DS41_BI_DBAND=1 RADIANCE_DS41_DKV_GPIECE=1"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
L="RADDL=\"RADIANCE_PP_PRB_IDLE_MS=3000 RADIANCE_PP_SPAN_TAIL=0 RADIANCE_SCHED_SPAN_MIN=8192\" "
ENVS="XFPPX=\"RADIANCE_PP_FOL_ARENA=3${FOLX:+ $FOLX}\" ${L}SIDECX=p108-rsa-w8s-mx4-1031.rad RIMG=$IMG A8=1 STAMP=1 RADDB=\"$V\" CUTV=10,31 HPL=15360 HPF=16384 $M"
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
cd /home/mikoskinen/gpu/ds41/tp8/loop || exit 1
eval "env $ENVS bash $S/nmx-relidx.sh $RUN" > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out 2>&1
tail -1 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out | cut -c1-140
for h in gpu02:deepseek gpu03:deepseek-fol; do
  until ssh -n ${h%%:*} "docker inspect ${h#*:} > /dev/null 2>&1"; do sleep 5; done
  echo "${h%%:*} LANE0_ROWS (want none): $(ssh -n ${h%%:*} "docker inspect ${h#*:} --format '{{range .Config.Env}}{{println .}}{{end}}'" | grep -E '^RADIANCE_PP_LANE0_ROWS' | tr '\n' ' ')"
done
REFA1=${REFM:-/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx60-mxk/id/a1m.jsonl} bash $S/mxwait2.sh $RUN "${C[@]}"; rc=$?
for h in gpu02:deepseek gpu03:deepseek-fol; do ssh -n ${h%%:*} "docker logs ${h#*:} 2>&1 | grep -E 'lever NMX|lever MX1|DBAND|GPIECE|pp_merge|pieces of' | cut -c1-250 | sort | uniq -c | sort -rn | head -8"; done
[ "${KEEP:-0}" = 1 ] || ssh -n gpu02 "touch gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/cmd/END"
until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/DONE ]"; do sleep 5; done
echo "$RUN ended rc $rc $(date +%H:%M:%S)"
