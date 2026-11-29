#!/bin/bash
# m4dr.sh RUN (DRAFTER round 265, 27.11.; COORDINATOR 14:59 item 2) -- READY ADDENDUM 14:48's ONE combined stamped start, moved onto
# MILESTONE 4's form. = mx4tp8/scripts/nmx.sh (mx136-nmx's logged + stamped chain, LANE0_ROWS unset: =1 holds fn4 pp_merge at 0) with:
#   image   radiance-local:ds41-drafter-m4dq64-870a78b4 = ONE layer FROM radiance-local:ds41-devpf-db11ffbc-mxfk-e03a03ab (milestone 4:
#           bin 0dd5aa6c FLH) + deepseek41.so 12fe45ae (NMX DRO DRO2 TLF CP64 RGS_ROWS, off unless set) + libr4d.so 870a78b4 (f0b68fff +
#           DQ64, off unless ds41_wmk + 40000) + the DRO mask (drafter/kit/r265/ship-m4dq64.sh; files read back on both nodes)
#   form    milestone 4 (mx142-m4): R4D_MXF_D3=2 R4D_MXF_PAD4K=0 RADIANCE_XO_SLOTS=8, kept fn4 {195, pp_prb_x 6011, 133664, ds41_bi 70,
#           0, 0, 0, pp_send_ash 0}
#   both    RADIANCE_DS41_MX1_MAX=64 RADIANCE_DS41_BI_DBAND=2 RADIANCE_DS41_DKV_GPIECE=2 RADIANCE_RGS_ROWS=64 RADIANCE_DS41_CP64=1
#           RADIANCE_DS41_ARGATHER_MAX=64 (-e wins over the env file's 48: docker takes the last value)
#   leader  RADIANCE_DS41_DSPARK_SHORT=2,3,1,4 (after the kit's 2,3: the last -e wins) RADIANCE_DS41_DRO=<mask>
#           RADIANCE_AQL_STAMP_CARDS=${SC:-4} (SC=0 drops it: 4 card files ~7 GB on gpu02 for this start, card 0 alone ~1.8 GB)
# Arms (fn4 over the kept set; every arm carries its full drafter set, so the order does not leak values):
#   A / D1 = row cap 48, block 3, occ 17, dcap 3, e2 3, wmk 19, argather 48, mhr 460543 (DRO on)     D0 = A + mhr 17237759 (DRO off)
#   D3 = A + row cap 64 + conf 123006330     D3x = D3 + e2 35 (CP64) + wmk 40019 (DQ64) + argather 64
#   MD1 = A + merge 2 + row cap 64 + block 1 + occ 0 + e2 35 + wmk 40019 + argather 64     D3b4 = D3x + block 4 + dcap 4
# Order: a1 + loadid32 under D3x, a1 + loadid32 under MD1, a1 under D3b4 (rule A: texts = the MXF reference a1m); c1 D1 D0; c16 D1 D0 D0 D1;
# c32 D1 D0 D0 D1; c32 D3 D3x D3b4 MD1 MD1 D3b4 D3x D3; c32 K H H K (round 265: lever MDE's mover test = READY 09:04's mover arm Q on A:
# H = heat_min_gain_x100 10000 = promotions stop, K = the kept 75 / hyst 125); c16 D3x; back to A. ~53-58 card min. DRYRUN=1: prints only.
# round 266 FIX (mx147-m4dr 15:42 refused at the rendezvous: 'env file RADIANCE_DS41_DRO: this node 6f9e8cef-1127, the peer has none' -- the
# kit allows the leader-only ADDL names as "env K" only, core/engine_node.cpp:477-479 adds a file-valued env as "env file K" too): MXAD adds
# "env file RADIANCE_DS41_DRO" to the allow-diff (mx4-relidx.sh XADX, as "env file RADIANCE_DRAFT_COLD" since lq321).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; K=/home/mikoskinen/gpu/ds41/tp8/loop/kit; DK=/home/mikoskinen/gpu/ds41/tp8/drafter/kit/r265
RUN=${RUN:-${1:?RUN}}; IMG=${SIMG:-radiance-local:ds41-drafter-m4dq64-870a78b4}
[ "${DRYRUN:-0}" = 1 ] || for h in gpu02 gpu03; do ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { echo "$h: no $IMG"; exit 1; }; done
sed 's/^ SIDECX=p30t-i8-w8s-mx4.rad \\$/ SIDECX=${SIDECX:-p30t-i8-w8s-mx4.rad} \\/' $K/mx4-relidx.sh > $DK/m4dr-relidx.sh
[ "$(diff $K/mx4-relidx.sh $DK/m4dr-relidx.sh | grep -c '^[<>]')" = 2 ] || { echo "mx4-relidx.sh changed: the SIDECX line not found once"; exit 1; }
SR='{"ds41_sphc_attn":195,"pp_prb_x":6011,"sched_tail_inner":133664,"ds41_bi":70,"pp_bg_room":0,"arena_hold":0,"stage_noyield":0,"pp_send_ash":0}'
A='{"sched_row_cap":48,"pp_merge":0,"dspark_conf":122006330,"draft_short_blk":3,"draft_occ":17,"draft_dcap":3,"ds41_e2":3,"ds41_wmk":19,"ds41_argather":48,"dspark_mhr":460543}'
D0='{"sched_row_cap":48,"pp_merge":0,"dspark_conf":122006330,"draft_short_blk":3,"draft_occ":17,"draft_dcap":3,"ds41_e2":3,"ds41_wmk":19,"ds41_argather":48,"dspark_mhr":17237759}'
D3='{"sched_row_cap":64,"pp_merge":0,"dspark_conf":123006330,"draft_short_blk":3,"draft_occ":17,"draft_dcap":3,"ds41_e2":3,"ds41_wmk":19,"ds41_argather":48,"dspark_mhr":460543}'
X='{"sched_row_cap":64,"pp_merge":0,"dspark_conf":123006330,"draft_short_blk":3,"draft_occ":17,"draft_dcap":3,"ds41_e2":35,"ds41_wmk":40019,"ds41_argather":64,"dspark_mhr":460543}'
Q='{"sched_row_cap":64,"pp_merge":2,"dspark_conf":122006330,"draft_short_blk":1,"draft_occ":0,"draft_dcap":3,"ds41_e2":35,"ds41_wmk":40019,"ds41_argather":64,"dspark_mhr":460543}'
B='{"sched_row_cap":64,"pp_merge":0,"dspark_conf":123006330,"draft_short_blk":4,"draft_occ":17,"draft_dcap":4,"ds41_e2":35,"ds41_wmk":40019,"ds41_argather":64,"dspark_mhr":460543}'
KA='{"sched_row_cap":48,"pp_merge":0,"dspark_conf":122006330,"draft_short_blk":3,"draft_occ":17,"draft_dcap":3,"ds41_e2":3,"ds41_wmk":19,"ds41_argather":48,"dspark_mhr":460543,"heat_min_gain_x100":75,"heat_hyst_x100":125}'
HA='{"sched_row_cap":48,"pp_merge":0,"dspark_conf":122006330,"draft_short_blk":3,"draft_occ":17,"draft_dcap":3,"ds41_e2":3,"ds41_wmk":19,"ds41_argather":48,"dspark_mhr":460543,"heat_min_gain_x100":10000,"heat_hyst_x100":125}'
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:r:$SR"
   "sw:x0:$X" gs:a1X loadid32:X "sw:q0:$Q" gs:a1Q loadid32:Q "sw:b0:$B" gs:a1B
   "sw:a1:$A" c1:1:A1 "sw:z1:$D0" c1:1:Z1
   "sw:a2:$A" c16:1:A2 "sw:z2:$D0" c16:1:Z2 c16:1:Z3 "sw:a3:$A" c16:1:A3
   "sw:a4:$A" c32:1:A4 "sw:z4:$D0" c32:1:Z4 c32:1:Z5 "sw:a5:$A" c32:1:A5
   "sw:d1:$D3" c32:1:D1 "sw:x1:$X" c32:1:X1 "sw:b1:$B" c32:1:B1 "sw:q1:$Q" c32:1:Q1 c32:1:Q2 "sw:b2:$B" c32:1:B2 "sw:x2:$X" c32:1:X2
   "sw:d2:$D3" c32:1:D2 "sw:k1:$KA" c32:1:K1 "sw:h1:$HA" c32:1:H1 c32:1:H2 "sw:k2:$KA" c32:1:K2 "sw:x3:$X" c16:1:X3 "sw:a9:$A")
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_STAGE_LINE=1 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 R4D_MX_DJ=1 RADIANCE_VRAM_TRACE=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=${XOS:-8} RADIANCE_XP_LOG=1 RADIANCE_PP_PRB=1 RADIANCE_DS41_RSA=1 RADIANCE_DS41_RSA_MIN_ROWS=4096 RADIANCE_DS41_MXF=1 R4D_MXF_D3=${D3V:-2} RADIANCE_DS41_MXF_CHAIN=0 R4D_MXF_PAD4K=0 RADIANCE_DS41_MX1_MAX=64 RADIANCE_DS41_BI_DBAND=2 RADIANCE_DS41_DKV_GPIECE=2 RADIANCE_RGS_ROWS=64 RADIANCE_DS41_CP64=1 RADIANCE_DS41_ARGATHER_MAX=64"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1"'
LX="RADIANCE_DS41_DSPARK_SHORT=2,3,1,4 RADIANCE_DS41_DRO=/opt/radiance/share/radiance/dro/dro-dch-1116.txt$( [ "${SC:-4}" = 0 ] || printf ' RADIANCE_AQL_STAMP_CARDS=%s' ${SC:-4})"
L="RADDL=\"RADIANCE_PP_PRB_IDLE_MS=3000 RADIANCE_PP_SPAN_TAIL=0 RADIANCE_SCHED_SPAN_MIN=8192 $LX\" "
ENVS="XFPPX=\"RADIANCE_PP_FOL_ARENA=3${FOLX:+ $FOLX}\" MXAD=\"env file RADIANCE_DS41_DRO\" ${L}SIDECX=p108-rsa-w8s-mx4-1031.rad RIMG=$IMG A8=1 STAMP=1 RADDB=\"$V\" CUTV=10,31 HPL=15360 HPF=16384 $M"
if [ "${DRYRUN:-0}" = 1 ]; then echo "IMG $IMG"; echo "ENVS $ENVS"; printf '%s\n' "${C[@]}"; exit 0; fi
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
cd /home/mikoskinen/gpu/ds41/tp8/loop || exit 1
eval "env $ENVS bash $DK/m4dr-relidx.sh $RUN" > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out 2>&1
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
