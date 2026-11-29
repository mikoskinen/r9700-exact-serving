#!/bin/bash
# run-8c1n.sh RUNBASE [AB|A|B] (P3 builder 28.11.2026; the owner 07:2x: "gpu03 nopeustestit 8 kortilla ... 8gpu 1 node vs 8 gpu 2 node";
# the coordinator: two placements back to back + each group's host rate) -- the kept DeepSeek form (milestone 10 + D196 + XPZ, mx199-xpz's
# command) on gpu03's EIGHT cards as ONE node: the leader stage on one 4-card group, the follower stage (layers 10-30) on the other,
# joined over gpu03's own ConnectX-6 (verbs, RoCE loopback). Placements:
#   A  follower on the 4 DIRECT cards (c4 9d 48 03 = ROCR 0,5,6,7: the pair's follower cards), leader on the 4 SWITCH cards (87 8c 92 95)
#   B  swapped: follower on the switch cards, leader on the direct cards
# Each placement: a 30-60 s bw4 read of each group (each card alone and the four at once, H2D / D2H) and the eight at once, then ONE start
# (m9c-xpz-1n.sh RUNBASE-a / -b: the kept form's env, fn4 files and unlogged milestone cells), then the next. Before anything: 210 W and
# -50 mV on all 8 cards (read only; any card off -> stop), no container on gpu03, the image there, >= 400 GiB available host RAM.
# FORM: noprb (default) = the kept form with RADIANCE_PP_PRB=0 on both stages -- gpu03's 499 GiB cannot hold both stages with lever PRB's
# host copies (README '8C1N'; its pair control: m9c-xpz-pair-noprb.sh); kept = the kept form exactly (does NOT fit: for a larger host).
# DRYRUN=1: the checks, the staging and both starts' DRYRUN (env, cells, the node's docker lines); starts nothing, no bw4.
set -u
B=${1:?RUNBASE e.g. mx8c1n}; WHICH=${2:-AB}
P=$(cd "$(dirname "$0")" && pwd); OUT=$P/runs; mkdir -p $OUT
H=gpu03; KD=gpu/ds41/tp8/p3kit8
IMG=radiance-local:ds41-dev-advns-739e8af8
DIRECT_IDX=0,5,6,7
DIRECT_UID=GPU-cabfff1e09a35eb4,GPU-df207ee75b0e876f,GPU-e4f8ef6105f05a9e,GPU-d4660e8e8534ddc7   # c4 9d 48 03 (= ROCR 0,5,6,7)
SWITCH_UID=GPU-91217ed47ce0ab0d,GPU-6d2ad65633ab7c1e,GPU-6119072a6658bef1,GPU-413e2c0a9a5401f2   # 87 8c 92 95 (= ROCR 1-4)
case ${FORM:-noprb} in noprb) PRBV=0 ;; kept) PRBV=1 ;; *) echo "FORM noprb or kept"; exit 2 ;; esac
say() { echo "$(date '+%F %T') $*" | tee -a $OUT/$B.log; }
# ---- the machine, read only
pw=$(ssh -n $H 'for d in /sys/class/drm/card*/device; do [ -e $d/pp_od_clk_voltage ] || continue; r=$(readlink -f $d); h=$(ls -d $d/hwmon/hwmon* | head -1); echo "$(basename $r | cut -c6-10) $(( $(cat $h/power1_cap) / 1000000 )) $(grep -A1 OD_VDDGFX_OFFSET: $d/pp_od_clk_voltage | tail -1)"; done')
say "power / offset on gpu03: $(echo "$pw" | tr '\n' ' ')"
[ "$(echo "$pw" | grep -c .)" = 8 ] && [ "$(echo "$pw" | awk '$2 == 210 && $3 == "-50mV"' | grep -c .)" = 8 ] || { say "STOP: not 8 cards at 210 W / -50 mV (above): nothing started -- tell the coordinator"; exit 1; }
ssh -n $H "docker image inspect $IMG > /dev/null 2>&1" || { say "STOP: gpu03 lacks $IMG"; exit 1; }
# ---- the staged kit (the pair's node kit + the x1 arm + the a1 reference), every start's own copy
ssh -n $H "mkdir -p $KD/kit" && rsync -a --delete $P/node/kit/ $H:$KD/kit/ && rsync -a $P/node/a1m.jsonl $H:$KD/a1m.jsonl || { say "STOP: staging the kit on gpu03 failed"; exit 1; }
say "kit staged on gpu03:$KD (node script md5 $(md5sum $P/node/kit/mx4-lq-run-1n.sh | cut -c1-8), a1m $(md5sum $P/node/a1m.jsonl | cut -c1-8)); form ${FORM:-noprb} (RADIANCE_PP_PRB=$PRBV)"
BW="docker run --rm --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined --ulimit memlock=-1:-1 -e LD_LIBRARY_PATH=/opt/rocm/lib -v ~/gpu/bench/runs/rocm-bw:/k:ro"
bw() {   # bw LABEL ROCR: bw4 on that group (each card alone, the group at once, the ring), into OUT/RUN-bw-LABEL.txt; prints the H2D summary
  ssh -n $H "timeout 300 $BW ${2:+-e ROCR_VISIBLE_DEVICES=$2} rdma-perftest:rocm-slim /k/bw4" > $OUT/$RUN-bw-$1.txt 2>&1
  echo "$1: $(grep -E 'card [0-9]+ h2d|h2d at once|d2h at once' $OUT/$RUN-bw-$1.txt | sed 's/ GB\/s//g' | tr '\n' ';' | cut -c1-400)"
}
for pl in $(echo $WHICH | grep -o .); do
  case $pl in
    A) RUN=$B-a; LC=$SWITCH_UID; FC=$DIRECT_IDX; desc="A: follower on the direct cards, leader on the switch cards" ;;
    B) RUN=$B-b; LC=$DIRECT_IDX; FC=$SWITCH_UID; desc="B: follower on the switch cards, leader on the direct cards" ;;
    *) echo "placement A or B"; exit 2 ;;
  esac
  if [ "${DRYRUN:-0}" = 1 ]; then
    say "DRYRUN $RUN ($desc)"
    (cd $P && LCARDS_1N=$LC FCARDS_1N=$FC PRBV=$PRBV SIMG=$IMG ARS=' R4D_AR_SHARE=21299200 R4D_AR_TRACE=1 HSA_SCRATCH_SINGLE_LIMIT=0 HSA_NO_SCRATCH_RECLAIM=1 RADIANCE_ADV_NOSPILL=1' \
      HRL=224 PRBX=6264699 DRYRUN=1 DRYRUN_NODE=1 bash $P/m9c-xpz-1n.sh $RUN) 2>&1 | tee -a $OUT/$B.log | tail -12
    continue
  fi
  # ---- before the start: nothing on the cards, the host RAM free
  until [ -z "$(ssh -n $H 'docker ps -q')" ]; do sleep 10; done
  av=$(ssh -n $H "awk '/^MemAvailable:/ {print int(\$2 / 1048576)}' /proc/meminfo")
  ng=$(ssh -n $H "du -s --block-size=1G /dev/shm/ds41ng 2>/dev/null | cut -f1"); ng=${ng:-0}   # the n-gram tables a start reuses (same model file)
  [ $((av + ng)) -ge 400 ] || { say "STOP: gpu03 has $av GiB available host RAM + $ng GiB of reusable n-gram tables (< 400): nothing started"; exit 1; }
  say "$RUN ($desc): gpu03 free, $av GiB host RAM available (+ $ng GiB n-gram tables in /dev/shm/ds41ng, reused); bw4 reads"
  say "bw4 $(bw leader $LC)"
  say "bw4 $(bw follower $FC)"
  say "bw4 $(bw all8 '')"
  say "$RUN: starting (kept form m10 + D196 + XPZ, mx199-xpz's command, on gpu03 alone; leader $LC, follower $FC)"
  (cd $P && LCARDS_1N=$LC FCARDS_1N=$FC PRBV=$PRBV SIMG=$IMG ARS=' R4D_AR_SHARE=21299200 R4D_AR_TRACE=1 HSA_SCRATCH_SINGLE_LIMIT=0 HSA_NO_SCRATCH_RECLAIM=1 RADIANCE_ADV_NOSPILL=1' \
    HRL=224 PRBX=6264699 bash $P/m9c-xpz-1n.sh $RUN) > $OUT/$RUN.out 2>&1
  say "$RUN: $(tail -1 $OUT/$RUN.out | cut -c1-200)"
  R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN
  mkdir -p $OUT/$RUN && rsync -a $H:$R/run.log $H:$R/identity.txt $H:$R/mb.jsonl $H:$R/cold.jsonl $H:$R/cold $OUT/$RUN/ 2>/dev/null
  say "$RUN cells: $(grep -hE 'QCELL (mb|cold|identity|loadid)' $OUT/$RUN/run.log 2>/dev/null | cut -c21-200 | tr '\n' '|' | cut -c1-1500)"
  say "$RUN host RAM: $(grep -E 'memory (healthy|pre-start)' $OUT/$RUN/run.log 2>/dev/null | grep -oE 'available [0-9]+' | tr '\n' ' ')"
done
say "done: $WHICH"
