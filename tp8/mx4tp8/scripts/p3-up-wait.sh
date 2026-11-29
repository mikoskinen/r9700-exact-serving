#!/bin/bash
# p3-up-wait.sh NAME = p3-up.sh with ONE change (MXFP4 TP8 agent 2, P3 FINDING 19:5x): stage 1 starts only after stage 2 printed its budget reading.
# p3-up.sh NAME (P3 build 26.11.2026; run FROM THE WORKSTATION once the coordinator shipped the image, p3-ship.sh) -- the first start
# of the twelve-card chain: stage 2 (gpu03 switch cards), stage 1 (gpu03 root-port cards), then the leader (gpu02), each by
# p3-stage.sh on its node; waits for the leader's /health, posts START 34's switch file (its switches.sh), prints the start receipt
# (p3-read.sh receipt). Never touches power / fans / OD / host settings; refuses when a pair or stage container is up.
# Env:
#   IMG (required: the shipped tag, the same on both nodes), S2_BUSES (required: the four switch cards' BB:DD on gpu03, rank order)
#   S1_BUSES (gpu03 root cards, default "c4:00 83:00 48:00 03:00" = today's follower's HIP order 0-3), L_BUSES (gpu02, the same default)
#   STAGES (default 0-6+35-39/7-13+21-27/14-20+28-34), LANES (5), HPM (0), STAMP (unset; 1 = AQL stamps on every stage)
#   EDITS ("1=K=V 2=K=V ALL=K=V ..." -> p3-env.py: per-stage env, e.g. "1=RADIANCE_DS41_TWIN=0 2=RADIANCE_DS41_TWIN=0")
#   X0 / X1 / X2 (more flags for one stage), PEERS (default 10.200.0.2:29517,10.200.0.3:29527,10.200.0.3:29537)
set -u
NAME=${1:?NAME}; : ${IMG:?IMG} ${S2_BUSES:?S2_BUSES (the four switch cards, BB:DD)}
K=/home/mikoskinen/gpu/ds41/tp8/p3/kit   # p3-up-wait.sh: a copy in mx4tp8/scripts, the kit's own files used
S1_BUSES=${S1_BUSES:-c4:00 9d:00 48:00 03:00}; L_BUSES=${L_BUSES:-c4:00 83:00 48:00 03:00}   # 26.11. 22:1x: gpu03 8 cards, the pair's four = c4 9d 48 03 (gpu02 unchanged)
STAGES=${STAGES:-0-6+35-39/7-13+21-27/14-20+28-34}
L=$K/runs/$NAME; mkdir -p $L
say() { echo "$(date '+%F %T') P3UP $NAME $*" | tee -a $L/up.log; }
R2=gpu02:gpu/ds41/exl3-test/runs/xdsm/tp8loop/$NAME; R3=gpu03:gpu/ds41/tp8/p3runs/$NAME
for h in gpu02 gpu03; do
  up=$(ssh -n -o ConnectTimeout=10 $h "docker ps --format '{{.Names}}'" | tr '\n' ' ')
  [ -n "$up" ] && [ "${FORCE:-0}" != 1 ] && { say "REFUSED: $h runs [$up] (the pair or a stage): free it first (FORCE=1 overrides)"; exit 1; }
  ssh -n $h "docker image inspect $IMG > /dev/null 2>&1" || { say "REFUSED: $h has no $IMG (p3-ship.sh)"; exit 1; }
done
python3 $K/p3-env.py $L/env ${EDITS:-} | tee -a $L/up.log
# START 34's switch file; review F1 (P3 round 2): the shipped image cf0a40ad saves a looped stage's snapshot after a chunk lent past
# it may have rewritten its first range -> pp_snap_head 0 on that image (fixed from dc29375a on: the file's 1 stays)
python3 - $K/ref34-run/switches.json $L/switches.json "$IMG" <<'P'
import json, sys
d = json.load(open(sys.argv[1]))
if 'cf0a40ad' in sys.argv[3]:
    d['pp_snap_head'] = 0
json.dump(d, open(sys.argv[2], 'w'))
print('switch file: pp_snap_head %s%s' % (d.get('pp_snap_head'), ' (image cf0a40ad: review F1)' if 'cf0a40ad' in sys.argv[3] else ''))
P
IMGID2=$(ssh -n gpu02 "docker image inspect -f '{{.Id}}' $IMG" | cut -c8-19); IMGID3=$(ssh -n gpu03 "docker image inspect -f '{{.Id}}' $IMG" | cut -c8-19)
ssh -n gpu02 "mkdir -p gpu/ds41/tp8/p3kit gpu/ds41/exl3-test/runs/xdsm/tp8loop/$NAME/cfg gpu/ds41/exl3-test/runs/xdsm/tp8loop/$NAME/repo/run/deepseek"
ssh -n gpu03 "mkdir -p gpu/ds41/tp8/p3kit gpu/ds41/tp8/p3runs/$NAME/cfg"
scp -q $K/p3-stage.sh gpu02:gpu/ds41/tp8/p3kit/ && scp -q $K/p3-stage.sh gpu03:gpu/ds41/tp8/p3kit/
scp -q $L/env/stage0.env $R2/ && scp -q $K/ref34-run/m16-forms.txt $R2/cfg/ \
  && scp -q $L/switches.json $K/ref34-run/m16-forms.txt $R2/repo/run/deepseek/ && scp -q $L/env/stage0.env $R2/repo/run/deepseek/deepseek.env
scp -q $L/env/stage1.env $L/env/stage2.env $R3/ && scp -q $K/ref34-run/m16-forms.txt $R3/cfg/
ssh -n gpu02 "cd gpu/ds41/exl3-test/runs/xdsm/tp8loop/$NAME && touch run.log marks.jsonl && echo '$(date '+%F %T') START $NAME (P3 chain, $STAGES, image $IMG) by p3-up.sh' >> run.log"
COMMON="NAME=$NAME IMG=$IMG STAGES=$STAGES LANES=${LANES:-5} HPM=${HPM:-0} ${STAMP:+STAMP=$STAMP} ${PEERS:+PEERS=$PEERS}"
say "stage 2 on gpu03 (cards $S2_BUSES)"
ssh -n gpu03 "$COMMON IMGID=$IMGID3 BUSES='$S2_BUSES' XFLAGS='${X2:-}' bash gpu/ds41/tp8/p3kit/p3-stage.sh up 2" | tee -a $L/up.log
say "waiting for stage 2 to size its VRAM budget before stage 1 starts (P3 FINDING 19:5x: S1 1 s after S2 took card 0 under S2's budget)"
t2=$(date +%s); until ssh -n gpu03 "docker logs deepseek-s2 2>&1 | grep -qE \"experts +[0-9.]+ GiB +[0-9]+% of it|startup stopped\" || ! docker ps -q -f name=^/deepseek-s2\$ | grep -q ."; do sleep 5; [ $(( $(date +%s) - t2 )) -ge 900 ] && break; done
say "stage 2: $(ssh -n gpu03 "docker logs deepseek-s2 2>&1 | grep -E \"experts +[0-9.]+ GiB +[0-9]+% of it|startup stopped\" | head -1 | cut -c1-200")"
say "stage 1 on gpu03 (cards $S1_BUSES)"
ssh -n gpu03 "$COMMON IMGID=$IMGID3 BUSES='$S1_BUSES' XFLAGS='${X1:-}' bash gpu/ds41/tp8/p3kit/p3-stage.sh up 1" | tee -a $L/up.log
say "the leader on gpu02 (cards $L_BUSES)"
ssh -n gpu02 "$COMMON IMGID=$IMGID2 BUSES='$L_BUSES' XFLAGS='${X0:-}' bash gpu/ds41/tp8/p3kit/p3-stage.sh up 0" | tee -a $L/up.log
t0=$(date +%s)
until ssh -n gpu02 "curl -sf -m 5 http://127.0.0.1:8090/health > /dev/null"; do
  sleep 10
  alive=$(ssh -n gpu02 "docker ps -q -f name=^/deepseek$" ; ssh -n gpu03 "docker ps -q -f name=^/deepseek-s1$; docker ps -q -f name=^/deepseek-s2$")
  [ $(echo "$alive" | grep -c .) -lt 3 ] && { say "VIRHE: a stage exited before /health:"; bash $K/p3-read.sh $NAME errors | tee -a $L/up.log; exit 1; }
  [ $(( $(date +%s) - t0 )) -ge 3600 ] && { say "VIRHE: no /health after 3600 s"; exit 1; }
done
say "HEALTHY after $(( $(date +%s) - t0 )) s; posting START 34's switch file"
ssh -n gpu02 "bash ~/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx34-xo2/run-used/switches.sh ~/gpu/ds41/exl3-test/runs/xdsm/tp8loop/$NAME/repo/run/deepseek/switches.json" 2>&1 | tail -3 | tee -a $L/up.log
bash $K/p3-read.sh $NAME receipt | tee -a $L/up.log
