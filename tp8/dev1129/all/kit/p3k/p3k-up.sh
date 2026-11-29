#!/bin/bash
# (dev1129 ALL 29.11.: = p3k/kit/p3k-up.sh with IMG default = the combined image (kit/TAG) and a read-only power line (kit/capnow.sh):
#  the chain runs at whatever cap the cards have; the cap is printed so its numbers are read against a reference at the same cap)
# p3k-up.sh NAME (P3K 29.11.2026 = tp8/p3/kit/p3-up.sh on the KVIX line's AgentX s19 form; run FROM THE WORKSTATION once the coordinator
# shipped the image with ship-p3k.sh to both nodes) -- the first start of the twelve-card chain: stage 2 (gpu03 switch cards), stage 1
# (gpu03 direct cards), then the leader (gpu02), each by p3k-stage.sh on its node; waits for the leader's /health, posts s19's switch
# file (s19-prb0's run-used switches.sh), prints the receipt (p3k-read.sh receipt). Never touches power / fans / OD / host settings;
# refuses when any container runs on gpu02 / gpu03.
# DRYRUN=1: read-only on the nodes (docker ps / image inspect, the cards' unique_ids, the sidecars' sizes, free RAM / disk, the TTM limit);
# writes only the workstation's runs/NAME/ (env files, switch file, dry.log): prints every docker / scp / ssh line it would run.
# Env:
#   IMG (default image/TAG), FORM (R default | S19: p3k-env.py), STAGES (default 0-6+35-39/7-13+21-27/14-20+28-34), LANES (5)
#   HPM0 / HPM1 / HPM2 (--host-pool-mib a stage; FORM R defaults 0 / 384 / 0 MiB a rank: the host budgets' card margins +0.81 / -0.22 /
#   +0.07 GiB -- S1's ~225 MiB a rank go to a pool; under the lender split every pool MiB moves an expert MiB off the card, so the pool
#   is the shortfall + slack, no more. HPM1=0 with EDITS='ALL=RADIANCE_STEP_BT_TOKENS=524288' = every expert resident: +1.24 / +0.21 /
#   +0.50. FORM S19 defaults 0 / 1024 / 512: margins +0.81 / -0.81 / -0.43)
#   S2_BUSES (gpu03 switch cards, default "87:00 8c:00 92:00 95:00"), S1_BUSES (gpu03 direct, default "c4:00 9d:00 48:00 03:00" = the
#   pair's follower cards), L_BUSES (gpu02, default "c4:00 83:00 48:00 03:00"), EDITS ("1=K=V 2=K=V ALL=K=V" -> p3k-env.py)
#   X0 / X1 / X2 (more flags for one stage), PEERS (default 10.200.0.2:29517,10.200.0.3:29527,10.200.0.3:29537), STAMP
set -u
NAME=${1:?NAME}
K=$(cd "$(dirname "$0")" && pwd); P=$(dirname $K)
IMG=${IMG:-$(cat $K/../TAG)}; FORM=${FORM:-R}; export FORM
S2_BUSES=${S2_BUSES:-87:00 8c:00 92:00 95:00}; S1_BUSES=${S1_BUSES:-c4:00 9d:00 48:00 03:00}; L_BUSES=${L_BUSES:-c4:00 83:00 48:00 03:00}
STAGES=${STAGES:-0-6+35-39/7-13+21-27/14-20+28-34}
if [ "$FORM" = R ]; then HPM0=${HPM0:-0}; HPM1=${HPM1:-384}; HPM2=${HPM2:-0}; else HPM0=${HPM0:-0}; HPM1=${HPM1:-1024}; HPM2=${HPM2:-512}; fi
DRY=${DRYRUN:-0}
L=$K/runs/$NAME; mkdir -p $L
say() { echo "$(date '+%F %T') P3KUP $NAME $*" | tee -a $L/up.log; }
run() { if [ "$DRY" = 1 ]; then echo "DRYRUN would run: $*" | tee -a $L/dry.log; else eval "$@"; fi; }
R2D=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$NAME; R3D=gpu/ds41/tp8/p3kruns/$NAME
S19=gpu/ds41/exl3-test/runs/xdsm/tp8loop/s19-prb0
say "FORM $FORM, image $IMG, stages $STAGES, lanes ${LANES:-5}, pools $HPM0 / $HPM1 / $HPM2 MiB a rank, EDITS [${EDITS:-}]${DRY:+ (DRYRUN=$DRY)}"
# ---- read-only checks on both nodes
for h in gpu02 gpu03; do
  up=$(ssh -n -o ConnectTimeout=10 $h "docker ps --format '{{.Names}}'" | tr '\n' ' ')
  if [ -n "${up// /}" ] && [ "${FORCE:-0}" != 1 ]; then
    say "$( [ "$DRY" = 1 ] && echo 'DRYRUN NOTE' || echo REFUSED ): $h runs [$up] (the owner's tests or a pair): free it first"; [ "$DRY" = 1 ] || exit 1; fi
  if ! ssh -n $h "docker image inspect $IMG > /dev/null 2>&1"; then
    say "$( [ "$DRY" = 1 ] && echo 'DRYRUN NOTE' || echo REFUSED ): $h has no $IMG yet (ship-all.sh $h)"; [ "$DRY" = 1 ] || exit 1; fi
  say "$h: $(ssh -n $h "free -g | awk '/^Mem/{print \"RAM \" \$2 \" GiB, available \" \$7 \" GiB\"}'; echo -n ', TTM pages_limit '; cat /sys/module/ttm/parameters/pages_limit; echo -n ', root disk free '; df -h --output=avail / | tail -1" | tr -d '\n')"
done
say "power (read-only, nothing set): gpu02 [$(bash $K/../capnow.sh gpu02 2>&1)] gpu03 [$(bash $K/../capnow.sh gpu03 2>&1)]"
# gpu03 holds two stages: the shared ring dir must be empty, and the gpu03 host RAM plan (README) wants >= 300 GiB available
avail3=$(ssh -n gpu03 "free -g | awk '/^Mem/{print \$7}'")
[ "${avail3:-0}" -lt 300 ] && { say "$( [ "$DRY" = 1 ] && echo 'DRYRUN NOTE' || echo REFUSED ): gpu03 has ${avail3} GiB available (< 300: the two stages' pinned mirrors / checkpoints / rings + the n-gram table)"; [ "$DRY" = 1 ] || exit 1; }
python3 $K/p3k-env.py $L/env ${EDITS:-} | tee -a $L/up.log
python3 - $K/ref19/switches.json $L/switches.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
# s19's switch file as it ran (ds41_sphc_attn 3: no RSA bit on any rank); nothing in it names a pp rank but RSA's bits
json.dump(d, open(sys.argv[2], 'w'))
print('switch file: s19-prb0 run-used (%d switches; pp_snap_head %s, ds41_sphc_attn %s, ds41_argather %s)' % (len(d), d.get('pp_snap_head'), d.get('ds41_sphc_attn'), d.get('ds41_argather')))
PY
SIDE0=$(grep -m1 '^RADIANCE_WEIGHT_SIDECAR=' $L/env/stage0.env | cut -d= -f2); SIDE1=$(grep -m1 '^RADIANCE_WEIGHT_SIDECAR=' $L/env/stage1.env | cut -d= -f2)
SIDE2=$(grep -m1 '^RADIANCE_WEIGHT_SIDECAR=' $L/env/stage2.env | cut -d= -f2)
IMGID2=$(ssh -n gpu02 "docker image inspect -f '{{.Id}}' $IMG 2>/dev/null" | cut -c8-19); IMGID3=$(ssh -n gpu03 "docker image inspect -f '{{.Id}}' $IMG 2>/dev/null" | cut -c8-19)
run "ssh -n gpu02 'mkdir -p gpu/ds41/tp8/p3kkit $R2D/cfg $R2D/repo/run/deepseek'"
run "ssh -n gpu03 'mkdir -p gpu/ds41/tp8/p3kkit $R3D/cfg'"
run "scp -q $K/p3k-stage.sh gpu02:gpu/ds41/tp8/p3kkit/ && scp -q $K/p3k-stage.sh gpu03:gpu/ds41/tp8/p3kkit/"
run "scp -q $L/env/stage0.env gpu02:$R2D/ && scp -q $K/ref19/m16-forms.txt gpu02:$R2D/cfg/ && scp -q $L/switches.json $K/ref19/m16-forms.txt gpu02:$R2D/repo/run/deepseek/ && scp -q $L/env/stage0.env gpu02:$R2D/repo/run/deepseek/deepseek.env"
run "scp -q $L/env/stage1.env $L/env/stage2.env gpu03:$R3D/ && scp -q $K/ref19/m16-forms.txt gpu03:$R3D/cfg/"
run "ssh -n gpu02 \"cd $R2D && touch run.log marks.jsonl && echo '\$(date '+%F %T') START $NAME (P3K chain, $STAGES, FORM $FORM, image $IMG) by p3k-up.sh' >> run.log\""
COMMON="NAME=$NAME IMG=$IMG STAGES=$STAGES LANES=${LANES:-5} ${STAMP:+STAMP=$STAMP} ${PEERS:+PEERS=$PEERS}"
run "ssh -n gpu03 \"[ -z \\\"\\\$(docker ps -q -f name=^/deepseek-s1\\\$ -f name=^/deepseek-s2\\\$)\\\" ] && rm -f /dev/shm/p3ring/rad-p3-* /dev/shm/p3ring/p3-coloc-*\""
stage() {   # stage HOST K BUSES HPM X SIDE IMGID
  if [ "$DRY" = 1 ]; then   # the node script over stdin: nothing written on the node; it prints its docker line
    ssh $1 "DRYRUN=1 SIDE=$6 $COMMON IMGID=$7 HPM=$4 BUSES='$3' XFLAGS='$5' bash -s up $2" < $K/p3k-stage.sh 2>&1 | tee -a $L/dry.log
  else
    ssh -n $1 "$COMMON IMGID=$7 HPM=$4 BUSES='$3' XFLAGS='$5' bash gpu/ds41/tp8/p3kkit/p3k-stage.sh up $2" | tee -a $L/up.log
  fi
}
say "stage 2 on gpu03 (switch cards $S2_BUSES)"; stage gpu03 2 "$S2_BUSES" $HPM2 "${X2:-}" $SIDE2 "$IMGID3"
say "stage 1 on gpu03 (direct cards $S1_BUSES)"; stage gpu03 1 "$S1_BUSES" $HPM1 "${X1:-}" $SIDE1 "$IMGID3"
say "the leader on gpu02 (cards $L_BUSES)"; stage gpu02 0 "$L_BUSES" $HPM0 "${X0:-}" $SIDE0 "$IMGID2"
if [ "$DRY" = 1 ]; then say "DRYRUN done: $L/dry.log ($(grep -c 'DRYRUN' $L/dry.log) lines)"; exit 0; fi
t0=$(date +%s)
until ssh -n gpu02 "curl -sf -m 5 http://127.0.0.1:8090/health > /dev/null"; do
  sleep 10
  alive=$(ssh -n gpu02 "docker ps -q -f name=^/deepseek$" ; ssh -n gpu03 "docker ps -q -f name=^/deepseek-s1$; docker ps -q -f name=^/deepseek-s2$")
  [ $(echo "$alive" | grep -c .) -lt 3 ] && { say "VIRHE: a stage exited before /health:"; bash $K/p3k-read.sh $NAME errors | tee -a $L/up.log; exit 1; }
  [ $(( $(date +%s) - t0 )) -ge 3600 ] && { say "VIRHE: no /health after 3600 s"; exit 1; }
done
say "HEALTHY after $(( $(date +%s) - t0 )) s; posting s19's switch file"
ssh -n gpu02 "bash ~/$S19/run-used/switches.sh ~/$R2D/repo/run/deepseek/switches.json" 2>&1 | tail -3 | tee -a $L/up.log
bash $K/p3k-read.sh $NAME receipt | tee -a $L/up.log
