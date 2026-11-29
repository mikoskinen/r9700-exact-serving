#!/bin/bash
# run-2p2.sh RUN (P3 builder 28.11.2026; the coordinator for the owner's scaling series: "does a 2 + 2 split run more in parallel, with
# fewer stalls than one 4-wide pipeline?") -- the kept DeepSeek form (milestone 10 + D196 + XPZ, mx199-xpz's command) as TWO TP2 stages
# on gpu03's four DIRECT cards, ONE node: the leader stage (layers 0-9 + 31-39, head, drafter) on ROCR 0,5 (c4:00, 9d:00), the follower
# stage (layers 10-30) on ROCR 6,7 (48:00, 03:00), joined over gpu03's own ConnectX-6 (verbs, RoCE loopback) as in 8C1N. Compared with
# the MXF agent's one-node TP4 on the same four cards.
# = run-8c1n.sh's one placement with: TPN_1N=2 (the node script's x1 arm: --tp 2 on both stages), RADIANCE_PLACE_HB_RANKS=0,1 (HBR),
# the host pools a rank for TP2 (HPL / HPF, below), the kit staged in its own dir (gpu03:~/gpu/ds41/tp8/p3kit2p2; 8C1N's p3kit8 untouched).
# Host pools [A] (from 8C1N A's TP4 start lines, 28.11. 09:0x: units a rank 7680 leader / 8064 follower, slab 5661 / 5650 slots of
# 4.355 MiB (24.10 / 24.03 GiB), pool slots 2044 / 2430 in 15,360 + 714 / 16,384 MiB): at TP2 a unit is 2 x 4.355 = 8.71 MiB and the slab
# ~19 GiB (static + arena grow by ~5 GiB a card) = ~2,230 slots, so ~5,450 / ~5,830 units a rank go to the pool = 46.4 / 49.5 GiB, + the
# KV tier's ~6-7 GiB the TP4 pools held beside the units -> HPL 54,272 MiB, HPF 57,344 MiB. The start's own placement lines say whether
# every unit fits (a short pool is refused by name before /health).
# Host RAM [A]: per stage RssAnon = 2 x (pool + ~3.5 GiB) + 2.75 GiB KV mirror ~ 120 / 125 GiB (8C1N A TP4 noprb measured 76.3 / 78.4 GiB
# at 4 x 15-16 GiB pools), + 103 GiB n-gram tables -> ~350 GiB of 499. FORM kept: lever PRB holds a host copy of EVERY unit of the rank
# (the pair's stage 215 GiB vs 8C1N's 78 GiB = ~34 GiB a rank at TP4 = 8,064 x 4.355 MiB), ~69 GiB a rank at TP2 = +~275 GiB: does not
# fit; noprb is the default, as in 8C1N and the MXF agent's one-node TP4 / TP2 / TP1.
# Exactness: TP2 folds differ from TP4's, so a1x vs the TP4 reference (a1m) is expected to DIFFER (rule B: deterministic + batch
# invariant vs its own reference) -- the run reads loadid32 (32 probes beside load vs alone) and a second a1 at the end (gs:a1x twice).
# DRYRUN=1: the checks, the staging and the start's DRYRUN (env, cells, the node's docker lines); starts nothing, no bw4.
set -u
RUN=${1:?RUN e.g. mx2p2}
P=$(cd "$(dirname "$0")" && pwd); OUT=$P/runs; mkdir -p $OUT
H=gpu03; KD=gpu/ds41/tp8/p3kit2p2
IMG=radiance-local:ds41-dev-advns-739e8af8
LC=0,5; FC=6,7    # c4:00 + 9d:00 (leader), 48:00 + 03:00 (follower): ROCR indices of gpu03's direct cards (0,5,6,7)
HPLV=${HPL:-54272}; HPFV=${HPF:-57344}
# the model dir + sidecar of BOTH stages: the MXF agent's one-node data (tpn-data.sh, COORD 09:15): hard links of the container +
# dspark-conf.f32 and p30t-tpn12.rad = gpu03's p30t (all 40 layers + drafter) + the leader's DSpark twins, no RSA slices (the engine
# turns SPHC / RSA off below four ranks) -- the same files as its TP2 arm. The pair's p108 sidecars hold TP4 slices of their own node only.
MD=${MDIR2P2:-/home/mikoskinen/models/ds41-mx4-tpn}; SC=${SIDECX:-p30t-tpn12.rad}
case ${FORM:-noprb} in noprb) PRBV=0 ;; kept) PRBV=1 ;; *) echo "FORM noprb or kept"; exit 2 ;; esac
say() { echo "$(date '+%F %T') $*" | tee -a $OUT/$RUN.log; }
# ---- the machine, read only: the four direct cards at 210 W / -50 mV (all 8 printed)
pw=$(ssh -n $H 'for d in /sys/class/drm/card*/device; do [ -e $d/pp_od_clk_voltage ] || continue; r=$(readlink -f $d); h=$(ls -d $d/hwmon/hwmon* | head -1); echo "$(basename $r | cut -c6-10) $(( $(cat $h/power1_cap) / 1000000 )) $(grep -A1 OD_VDDGFX_OFFSET: $d/pp_od_clk_voltage | tail -1)"; done')
say "power / offset on gpu03: $(echo "$pw" | tr '\n' ' ')"
[ "$(echo "$pw" | grep -E '^(c4|9d|48|03):00' | awk '$2 == 210 && $3 == "-50mV"' | grep -c .)" = 4 ] || { say "STOP: the four direct cards are not all at 210 W / -50 mV (above): nothing started -- tell the coordinator"; exit 1; }
ssh -n $H "docker image inspect $IMG > /dev/null 2>&1" || { say "STOP: gpu03 lacks $IMG"; exit 1; }
for f in deepseek-v4.1-flash-1017-mxfp4-official.rad $SC dspark-conf.f32; do
  ssh -n $H "[ -s $MD/$f ]" || { say "STOP: gpu03 lacks $MD/$f (run bash ~/gpu/ds41/tp8/mxf-engine-1126/tpn/tpn-data.sh first)"; exit 1; }; done
# ---- the staged kit (8C1N's node kit + TPN_1N), its own dir
ssh -n $H "mkdir -p $KD/kit" && rsync -a --delete $P/node/kit/ $H:$KD/kit/ && rsync -a $P/node/a1m.jsonl $H:$KD/a1m.jsonl || { say "STOP: staging the kit on gpu03 failed"; exit 1; }
say "kit staged on gpu03:$KD (node script md5 $(md5sum $P/node/kit/mx4-lq-run-1n.sh | cut -c1-8), a1m $(md5sum $P/node/a1m.jsonl | cut -c1-8)); form ${FORM:-noprb} (RADIANCE_PP_PRB=$PRBV); TP2 + TP2, host pools $HPLV / $HPFV MiB a rank, model dir $MD, sidecar $SC"
ENVX="MDIR2P2=$MD MDIR_1L=$MD SIDECX=$SC TPN_1N=2 HBR=0,1 HPL=$HPLV HPF=$HPFV LCARDS_1N=$LC FCARDS_1N=$FC PRBV=$PRBV SIMG=$IMG HRL=224 PRBX=6264699"
ARSV=' R4D_AR_SHARE=21299200 R4D_AR_TRACE=1 HSA_SCRATCH_SINGLE_LIMIT=0 HSA_NO_SCRATCH_RECLAIM=1 RADIANCE_ADV_NOSPILL=1'
if [ "${DRYRUN:-0}" = 1 ]; then
  say "DRYRUN $RUN (2P2: leader TP2 on ROCR $LC, follower TP2 on ROCR $FC)"
  (cd $P && env $ENVX ARS="$ARSV" DRYRUN=1 DRYRUN_NODE=1 bash $P/m9c-xpz-2p2.sh $RUN) 2>&1 | tee -a $OUT/$RUN.log | tail -14
  exit 0
fi
BW="docker run --rm --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined --ulimit memlock=-1:-1 -e LD_LIBRARY_PATH=/opt/rocm/lib -v ~/gpu/bench/runs/rocm-bw:/k:ro"
bw() {   # bw LABEL ROCR: bw4 on that group into OUT/RUN-bw-LABEL.txt; prints the H2D summary
  ssh -n $H "timeout 300 $BW ${2:+-e ROCR_VISIBLE_DEVICES=$2} rdma-perftest:rocm-slim /k/bw4" > $OUT/$RUN-bw-$1.txt 2>&1
  echo "$1: $(grep -E 'card [0-9]+ h2d|h2d at once|d2h at once' $OUT/$RUN-bw-$1.txt | sed 's/ GB\/s//g' | tr '\n' ';' | cut -c1-400)"
}
until [ -z "$(ssh -n $H 'docker ps -q')" ]; do sleep 10; done
av=$(ssh -n $H "awk '/^MemAvailable:/ {print int(\$2 / 1048576)}' /proc/meminfo")
ng=$(ssh -n $H "du -s --block-size=1G /dev/shm/ds41ng 2>/dev/null | cut -f1"); ng=${ng:-0}
[ $((av + ng)) -ge 400 ] || { say "STOP: gpu03 has $av GiB available host RAM + $ng GiB of reusable n-gram tables (< 400): nothing started"; exit 1; }
say "$RUN: gpu03 free, $av GiB host RAM available (+ $ng GiB n-gram tables reused); bw4 reads"
say "bw4 $(bw leader $LC)"
say "bw4 $(bw follower $FC)"
say "bw4 $(bw all4 0,5,6,7)"
say "$RUN: starting (kept form m10 + D196 + XPZ on gpu03's four direct cards: leader TP2 $LC, follower TP2 $FC)"
(cd $P && env $ENVX ARS="$ARSV" bash $P/m9c-xpz-2p2.sh $RUN) > $OUT/$RUN.out 2>&1
say "$RUN: $(tail -1 $OUT/$RUN.out | cut -c1-200)"
R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN
mkdir -p $OUT/$RUN && rsync -a $H:$R/run.log $H:$R/identity.txt $H:$R/mb.jsonl $H:$R/cold.jsonl $H:$R/cold $OUT/$RUN/ 2>/dev/null
say "$RUN cells: $(grep -hE 'QCELL (mb|cold|identity|loadid)' $OUT/$RUN/run.log 2>/dev/null | cut -c21-200 | tr '\n' '|' | cut -c1-1500)"
say "$RUN host RAM: $(grep -E 'memory (healthy|pre-start)' $OUT/$RUN/run.log 2>/dev/null | grep -oE 'available [0-9]+' | tr '\n' ' ')"
# after: the n-gram tables are left for the next start (same model file); 'rm -f /dev/shm/ds41ng/*' on gpu03 when the queue says so
say "done: $RUN (table: python3 $P/../kit8c1n/res8c1n.py '2+2 one node=$OUT/$RUN')"
