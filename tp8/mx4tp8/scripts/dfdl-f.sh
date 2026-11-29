#!/bin/bash
# dfdl.sh RUN (DRAFTER round 268, 27.11.) -- = r265/dfd.sh (68b4ae6a, ran as mx152-dfd) with LONG-CONTEXT cells only: the DF2 tau read at
# 8k-64k (NOTE 17:58 + ADDENDUM: the one 16k cold read DFly2 +25 % over DSpark, the one 66k -6 %, n 25 / 22 = too few). Same image / form / env.
# mount: the tracer writes into each container's /tmp, which the node kit's keeplogs copies to <run dir>/ctmp-<container>-p1/ at the end.
# = mx4tp8/scripts/chkd.sh (UNLOGGED chain mx4-relidxu.sh, STAMP 0) with:
#   image   radiance-local:ds41-drafter-dfd-24779bc0 (on both nodes since 12:45 / 12:56: 94f82828-mxfk-e03a03ab + deepseek41.so c529260d =
#           bb125841 + lever DFD; DFD is off unless RADIANCE_DS41_BITRACE_VAL is set)
#   form    START 91's decode form (D3=2, PAD4K 0, XO_SLOTS 0), kept fn4 {195, 571, 133664, 70, 0, 0, 0, pp_send_ash 0}; the tracer turns
#           recorded passes off: speed of this start is NOT a result; texts = the MXF reference (gs:dfd vs a1m) is
#   both    RADIANCE_DS41_BITRACE=/tmp RADIANCE_DS41_BITRACE_PMAX=256 RADIANCE_DS41_BITRACE_VAL=20,28t,32t,36t,ft (a node issues only its
#           own layers: leader 32 / 36 / f, follower 20 / 28)
# Cells: c1 w0, kept, cold8192 / 12288 / 16384 / 24576 / 32768 / 49152 / 65536 :dfdl (64 out each, prefix reset before each). ~10-12 card min.
# Start lines to see: "lever BI's tracer ON", "lever DFD's value points ON (...): 5 items, 3 slots" (leader) / "2 slots" (follower).
# If a node says "cannot open" or "tracer ... off": END at once and post the line (nothing else is judged on this start).
# After DONE: copies bt-* / bv-* of both nodes to drafter/in/r268l/{lead,foll}/ (rsync, one stream, 40 MB/s; ~3 GB). DRYRUN=1 prints only.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; K=/home/mikoskinen/gpu/ds41/tp8/loop/kit; RUN=${RUN:-${1:?RUN}}
IMG=${SIMG:-radiance-local:ds41-drafter-dfd-24779bc0}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN; IN=/home/mikoskinen/gpu/ds41/tp8/drafter/in/r268l
[ "${DRYRUN:-0}" = 1 ] || for h in gpu02 gpu03; do ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { echo "$h: no $IMG"; exit 1; }; done
B='{"ds41_sphc_attn":195,"pp_prb_x":571,"sched_tail_inner":133664,"ds41_bi":70,"pp_bg_room":0,"arena_hold":0,"stage_noyield":0,"pp_send_ash":0}'
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:kept:$B" cold8192:dfdl cold12288:dfdl cold16384:dfdl cold24576:dfdl cold32768:dfdl cold49152:dfdl cold65536:dfdl)
T="RADIANCE_DS41_BITRACE=/tmp RADIANCE_DS41_BITRACE_PMAX=256 RADIANCE_DS41_BITRACE_VAL=20,28t,32t,36t,ft"
V="RADIANCE_PLACE_BODY_LAYERS=20 RADIANCE_VRAM_EXPERTS_FIRST=1 RADIANCE_KV_TOKENS=1081344 RADIANCE_KVRAM_SLOT_TOKENS=262144 RADIANCE_PP_LANE0_ROWS=1 R4D_MX_DJ=1 RADIANCE_DS41_ROPE_ROWS=1 RADIANCE_STEP_BT_TOKENS=131072 RADIANCE_DS41_DEC_IRUN=12 RADIANCE_XO_SLOTS=0 RADIANCE_PP_PRB=1 RADIANCE_DS41_RSA=1 RADIANCE_DS41_RSA_MIN_ROWS=4096 RADIANCE_DS41_MXF=1 R4D_MXF_D3=2 RADIANCE_DS41_MXF_CHAIN=0 R4D_MXF_PAD4K=0 $T"
M='MXENV="RADIANCE_DS41_ETP=1 RADIANCE_PLACE_HB_RANKS=0,1,2,3 RADIANCE_XPREFETCH=1 RADIANCE_LOG_STEPS"'
L="RADDL=\"RADIANCE_PP_PRB_IDLE_MS=3000 RADIANCE_PP_SPAN_TAIL=0 RADIANCE_SCHED_SPAN_MIN=8192\" "
ENVS="XFPPX=\"RADIANCE_PP_FOL_ARENA=3\" ${L}SIDECX=p108-rsa-w8s-mx4-1031.rad RIMG=$IMG A8=1 STAMP=0 RADDB=\"$V\" CUTV=10,31 HPL=15360 HPF=16384 $M"
if [ "${DRYRUN:-0}" = 1 ]; then echo "IMG $IMG"; echo "ENVS $ENVS"; printf '%s\n' "${C[@]}"; exit 0; fi
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
cd /home/mikoskinen/gpu/ds41/tp8/loop || exit 1
eval "env $ENVS bash $K/mx4-relidxu.sh $RUN" > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out 2>&1
tail -1 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out | cut -c1-140
for h in gpu02:deepseek gpu03:deepseek-fol; do
  until ssh -n ${h%%:*} "docker inspect ${h#*:} > /dev/null 2>&1"; do sleep 5; done
  echo "${h%%:*} tracer env: $(ssh -n ${h%%:*} "docker inspect ${h#*:} --format '{{range .Config.Env}}{{println .}}{{end}}'" | grep -E '^RADIANCE_DS41_BITRACE' | tr '\n' ' ')"
done
REFA1=${REFM:-/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx60-mxk/id/a1m.jsonl} bash $S/mxwait2.sh $RUN "${C[@]}"; rc=$?
for h in gpu02:deepseek gpu03:deepseek-fol; do ssh -n ${h%%:*} "docker logs ${h#*:} 2>&1 | grep -E \"tracer|lever DFD|value points|recorded passes\" | cut -c1-250 | sort | uniq -c | head -8"; done
[ "${KEEP:-0}" = 1 ] || ssh -n gpu02 "touch $R/cmd/END"
until ssh -n gpu02 "[ -e $R/DONE ]"; do sleep 5; done
mkdir -p $IN/lead $IN/foll
rsync -a --bwlimit=40000 --include='b[tv]-*' --exclude='*' gpu02:$R/ctmp-deepseek-p1/ $IN/lead/
rsync -a --bwlimit=40000 --include='b[tv]-*' --exclude='*' gpu03:$R-f/ctmp-deepseek-fol-p1/ $IN/foll/
echo "$RUN ended rc $rc $(date +%H:%M:%S); copied: lead $(du -sh $IN/lead | cut -f1), foll $(du -sh $IN/foll | cut -f1)"
