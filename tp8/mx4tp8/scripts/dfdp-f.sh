#!/bin/bash
# dfdp.sh RUN (DRAFTER round 271, 27.11.) -- = r268/dfdl.sh (ab534c12, ran as mx162-dfdl) with the DFly2 CALIBRATION prompts instead of the
# colds (COORDINATOR 20:01: our reference on the model card's own prompts): AngelSpec's vendored online-eval prompts (kit/r271/pset.py ->
# drafter/in/r271p/pset.jsonl md5 21cfdff6: gsm8k / math500 / mbpp / humaneval / livecodebench / mtbench x 10, Random(42) as AngelSpec picks),
# sent by kit/r271/psend.py on gpu02 (chat, thinking disabled, temperature 0, max_tokens 1024, concurrency 1) while the start holds. Same image /
# form / env / tracer as mx162.
# mount: the tracer writes into each container's /tmp, which the node kit's keeplogs copies to <run dir>/ctmp-<container>-p1/ at the end.
# = mx4tp8/scripts/chkd.sh (UNLOGGED chain mx4-relidxu.sh, STAMP 0) with:
#   image   radiance-local:ds41-drafter-dfd-24779bc0 (on both nodes since 12:45 / 12:56: 94f82828-mxfk-e03a03ab + deepseek41.so c529260d =
#           bb125841 + lever DFD; DFD is off unless RADIANCE_DS41_BITRACE_VAL is set)
#   form    START 91's decode form (D3=2, PAD4K 0, XO_SLOTS 0), kept fn4 {195, 571, 133664, 70, 0, 0, 0, pp_send_ash 0}; the tracer turns
#           recorded passes off: speed of this start is NOT a result; texts = the MXF reference (gs:dfd vs a1m) is
#   both    RADIANCE_DS41_BITRACE=/tmp RADIANCE_DS41_BITRACE_PMAX=256 RADIANCE_DS41_BITRACE_VAL=20,28t,32t,36t,ft (a node issues only its
#           own layers: leader 32 / 36 / f, follower 20 / 28)
# Cells: c1 w0, kept; then the 60 calibration prompts (psend.py; ~45-60 k tokens of prompts + replies). ~12-16 card min.
# Start lines to see: "lever BI's tracer ON", "lever DFD's value points ON (...): 5 items, 3 slots" (leader) / "2 slots" (follower).
# If a node says "cannot open" or "tracer ... off": END at once and post the line (nothing else is judged on this start).
# After DONE: copies bt-* / bv-* of both nodes to drafter/in/r271p/{lead,foll}/ (rsync, one stream, 40 MB/s; ~1-2 GB) + psend's replies.
# DRYRUN=1 prints only.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; K=/home/mikoskinen/gpu/ds41/tp8/loop/kit; RUN=${RUN:-${1:?RUN}}
IMG=${SIMG:-radiance-local:ds41-drafter-dfd-24779bc0}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN; IN=/home/mikoskinen/gpu/ds41/tp8/drafter/in/r271p; PK=/home/mikoskinen/gpu/ds41/tp8/drafter/kit/r271
[ "${DRYRUN:-0}" = 1 ] || for h in gpu02 gpu03; do ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { echo "$h: no $IMG"; exit 1; }; done
B='{"ds41_sphc_attn":195,"pp_prb_x":571,"sched_tail_inner":133664,"ds41_bi":70,"pp_bg_room":0,"arena_hold":0,"stage_noyield":0,"pp_send_ash":0}'
C=('sw:hb:{"place_hb":960}' c1:1:w0 "sw:kept:$B")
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
if [ $rc = 0 ]; then
  scp -q $PK/psend.py $IN/pset.jsonl gpu02:$R/
  ssh -n gpu02 "curl -s -m 60 -o /dev/null -X POST -d '' http://127.0.0.1:8090/reset_prefix_cache; cd $R && timeout 3600 python3 -I psend.py http://127.0.0.1:8090 pset.jsonl psend.jsonl 1024 > psend.txt 2>&1; tail -1 psend.txt"
  scp -q gpu02:$R/psend.jsonl gpu02:$R/psend.txt $IN/
fi
[ "${KEEP:-0}" = 1 ] || ssh -n gpu02 "touch $R/cmd/END"
until ssh -n gpu02 "[ -e $R/DONE ]"; do sleep 5; done
mkdir -p $IN/lead $IN/foll
rsync -a --bwlimit=40000 --include='b[tv]-*' --exclude='*' gpu02:$R/ctmp-deepseek-p1/ $IN/lead/
rsync -a --bwlimit=40000 --include='b[tv]-*' --exclude='*' gpu03:$R-f/ctmp-deepseek-fol-p1/ $IN/foll/
echo "$RUN ended rc $rc $(date +%H:%M:%S); copied: lead $(du -sh $IN/lead | cut -f1), foll $(du -sh $IN/foll | cut -f1)"
