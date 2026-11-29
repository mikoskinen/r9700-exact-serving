#!/bin/bash
# m5x.sh RUN (DRAFTER round 267, 27.11.) -- ONE stamped start on MILESTONE 5's form (= milestone 4 + RADIANCE_XO_SLOTS=0) with the two arms
# mx149-m4dr left open for it: D3x at c32 (+3.4 % over Z / +1.5 % over D3 there, exact) and ARO's one-shot drafter all-reduces at c1 / c4 / c8.
# = kit/r265/m4dr.sh (84363e2a: image, env, allow-diff, relidx copy, waits) with XOS default 0 and these cells; SC=0 = leader card 0 stamps.
#   image   radiance-local:ds41-drafter-m4dq64-870a78b4 (both nodes since 15:25): milestone 4's db11ffbc-mxfk-e03a03ab + deepseek41.so 12fe45ae
#           + libr4d 870a78b4 (f0b68fff + DQ64; ARO's one-shot fp8 forms present: r4d_ar_oneshot_4rank_fp8 / r4d_ar_gather_oneshot_4rank_fp8)
#   form    milestone 5 (mx146-xo0): D3=2 PAD4K 0 XO_SLOTS 0, kept fn4 {195, 6011, 133664, 70, 0, 0, 0, ash 0}
# Arms (every arm carries its full drafter set; DRO OFF in all = the milestone's drafter selection, mhr 17237759):
#   Z = row cap 48, block 3, occ 17, dcap 3, e2 3, wmk 19, argather 48, drafter_bf 120 (today's)
#   X = Z + row cap 64 + dspark_conf 123006330 (depth 3 from 12 decoded sequences) + e2 35 (CP64) + wmk 40019 (DQ64) + argather 64 (AG64)
#   B = X + draft_short_blk 4 + draft_dcap 4 (D3b4: 4 proposals a sequence, 48 of 64 picked by cumulative confidence; the leader env
#       DSPARK_SHORT=2,3,1,4 is already in LX) -- COORDINATOR 17:43: D3b4 as one more arm in the D3x start, ABBA against X (r269)
#   O = Z + drafter_bf 1608120 (ARO: the drafter's fp8 all-reduces one-shot at <= 8 rows plain / <= 16 rows gather, two-shot bytes)
# Order: c1 w0; a1 + loadid32 under X, a1 under O (texts = the MXF reference a1m); then at each load a WARM cell first (mx149: the first
# cell after a load change reads 2-6 % low), then A B B A: c1 Z O O Z, c4 Z O O Z, c8 Z O O Z, c32 Z X B B X Z (X vs B inside Z vs X),
# c16 Z X X Z; back to Z. a1 under B too. ~34-38 card min. DRYRUN=1: prints only.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; K=/home/mikoskinen/gpu/ds41/tp8/loop/kit; DK=/home/mikoskinen/gpu/ds41/tp8/drafter/kit/r265; DK7=/home/mikoskinen/gpu/ds41/tp8/drafter/kit/r267
RUN=${RUN:-${1:?RUN}}; IMG=${SIMG:-radiance-local:ds41-drafter-m4dq64-870a78b4}
[ "${DRYRUN:-0}" = 1 ] || for h in gpu02 gpu03; do ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { echo "$h: no $IMG"; exit 1; }; done
sed 's/^ SIDECX=p30t-i8-w8s-mx4.rad \\$/ SIDECX=${SIDECX:-p30t-i8-w8s-mx4.rad} \\/' $K/mx4-relidx.sh > $DK7/m5x-relidx.sh
[ "$(diff $K/mx4-relidx.sh $DK7/m5x-relidx.sh | grep -c '^[<>]')" = 2 ] || { echo "mx4-relidx.sh changed: the SIDECX line not found once"; exit 1; }
SR='{"ds41_sphc_attn":195,"pp_prb_x":6011,"sched_tail_inner":133664,"ds41_bi":70,"pp_bg_room":0,"arena_hold":0,"stage_noyield":0,"pp_send_ash":0}'
Z='{"sched_row_cap":48,"pp_merge":0,"dspark_conf":122006330,"draft_short_blk":3,"draft_occ":17,"draft_dcap":3,"ds41_e2":3,"ds41_wmk":19,"ds41_argather":48,"dspark_mhr":17237759,"drafter_bf":120}'
X='{"sched_row_cap":64,"pp_merge":0,"dspark_conf":123006330,"draft_short_blk":3,"draft_occ":17,"draft_dcap":3,"ds41_e2":35,"ds41_wmk":40019,"ds41_argather":64,"dspark_mhr":17237759,"drafter_bf":120}'
B='{"sched_row_cap":64,"pp_merge":0,"dspark_conf":123006330,"draft_short_blk":4,"draft_occ":17,"draft_dcap":4,"ds41_e2":35,"ds41_wmk":40019,"ds41_argather":64,"dspark_mhr":17237759,"drafter_bf":120}'
O='{"sched_row_cap":48,"pp_merge":0,"dspark_conf":122006330,"draft_short_blk":3,"draft_occ":17,"draft_dcap":3,"ds41_e2":3,"ds41_wmk":19,"ds41_argather":48,"dspark_mhr":17237759,"drafter_bf":1608120}'
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:r:$SR"
   "sw:x0:$X" gs:a1X loadid32:X "sw:o0:$O" gs:a1O "sw:b0:$B" gs:a1B
   "sw:z1:$Z" c1:1:W1 c1:1:Z1 "sw:o1:$O" c1:1:O1 c1:1:O2 "sw:z2:$Z" c1:1:Z2
   c4:1:W4 c4:1:Z3 "sw:o3:$O" c4:1:O3 c4:1:O4 "sw:z4:$Z" c4:1:Z4
   c8:1:W8 c8:1:Z5 "sw:o5:$O" c8:1:O5 c8:1:O6 "sw:z6:$Z" c8:1:Z6
   c32:1:W32 c32:1:Z7 "sw:x7:$X" c32:1:X7 "sw:b7:$B" c32:1:B7 c32:1:B8 "sw:x8:$X" c32:1:X8 "sw:z8:$Z" c32:1:Z8
   c16:1:W16 c16:1:Z9 "sw:x9:$X" c16:1:X9 c16:1:X10 "sw:z10:$Z" c16:1:Z10)
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=${XOS:-0} RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1 RADIANCE_DS41_RSA=1 RADIANCE_DS41_RSA_MIN_ROWS=4096 RADIANCE_DS41_MXF=1 R4D_MXF_D3=${D3V:-2} RADIANCE_DS41_MXF_CHAIN=0 R4D_MXF_PAD4K=0 RADIANCE_DS41_MX1_MAX=64 RADIANCE_DS41_BI_DBAND=2 RADIANCE_DS41_DKV_GPIECE=2 RADIANCE_RGS_ROWS=64 RADIANCE_DS41_CP64=1 RADIANCE_DS41_ARGATHER_MAX=64"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
LX="RADIANCE_DS41_DSPARK_SHORT=2,3,1,4 RADIANCE_DS41_DRO=/opt/radiance/share/radiance/dro/dro-dch-1116.txt$( [ "${SC:-0}" = 0 ] || printf ' RADIANCE_AQL_STAMP_CARDS=%s' ${SC:-0})"
L="RADDL=\"RADIANCE_PP_PRB_IDLE_MS=3000 RADIANCE_PP_SPAN_TAIL=0 RADIANCE_SCHED_SPAN_MIN=8192 $LX\" "
ENVS="XFPPX=\"RADIANCE_PP_FOL_ARENA=3${FOLX:+ $FOLX}\" MXAD=\"env file RADIANCE_DS41_DRO\" ${L}SIDECX=p108-rsa-w8s-mx4-1031.rad RIMG=$IMG A8=1 STAMP=1 RADDB=\"$V\" CUTV=10,31 HPL=15360 HPF=16384 $M"
if [ "${DRYRUN:-0}" = 1 ]; then echo "IMG $IMG"; echo "ENVS $ENVS"; printf '%s\n' "${C[@]}"; exit 0; fi
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
cd /home/mikoskinen/gpu/ds41/tp8/loop || exit 1
eval "env $ENVS bash $DK7/m5x-relidx.sh $RUN" > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out 2>&1
tail -1 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out | cut -c1-140
for h in gpu02:deepseek gpu03:deepseek-fol; do
  until ssh -n ${h%%:*} "docker inspect ${h#*:} > /dev/null 2>&1"; do sleep 5; done
  echo "${h%%:*} env (LANE0_ROWS must be absent): $(ssh -n ${h%%:*} "docker inspect ${h#*:} --format '{{range .Config.Env}}{{println .}}{{end}}'" | grep -E '^(RADIANCE_PP_LANE0_ROWS|RADIANCE_DS41_ARGATHER_MAX|RADIANCE_DS41_DSPARK_SHORT|RADIANCE_DS41_DKV_GPIECE|RADIANCE_DS41_BI_DBAND|RADIANCE_RGS_ROWS|RADIANCE_DS41_CP64|RADIANCE_DS41_DRO|RADIANCE_XO_SLOTS|R4D_MXF_PAD4K|RADIANCE_AQL_STAMP_CARDS)=' | tr '\n' ' ')"
done
REFA1=${REFM:-/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx60-mxk/id/a1m.jsonl} bash $S/mxwait2.sh $RUN "${C[@]}"; rc=$?
for h in gpu02:deepseek gpu03:deepseek-fol; do ssh -n ${h%%:*} "docker logs ${h#*:} 2>&1 | grep -E 'lever (NMX|MX1|DRO|DQ64|CP64)|declare it up to|DBAND|GPIECE|may run|pp_merge|pieces of|ran as ONE gather' | cut -c1-250 | sort | uniq -c | sort -rn | head -12"; done
[ "${KEEP:-0}" = 1 ] || ssh -n gpu02 "touch gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/cmd/END"
until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/DONE ]"; do sleep 5; done
echo "$RUN ended rc $rc $(date +%H:%M:%S)"
