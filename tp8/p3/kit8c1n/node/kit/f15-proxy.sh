#!/bin/bash
# f15-proxy.sh NAME (18.11.2026, tp8 loop TEST side; tp8/loop/FINDINGS.md F15 ask (1) / (3)) -- the W(0,20) follower's layers ALONE
# on gpu03: ONE process, TP4, RADIANCE_DS41_LAYERS=$LAY (0:20), --pp-nodes 1, undrafted (spec 0, --draft-coupling off), the PIPELINE's
# switch file (ov1 minus exl3_xr + the loop's SET_SWITCHES pf2 set), published flags otherwise (--host-pool-mib 0, prefix cache on),
# then mb c16 b1 (one block). PROF=1: + --profile-ops and RADIANCE_PROFILE_EVERY=$EVERY (8): the per-op tables in the engine log
# (timing NOT comparable); PROF=0: the unprofiled walls (mb ms a step). Machine rules = lq-lib.sh. Output runs/xdsm/tp8loop/NAME.
# Env IMG, IMGID.
set -u
NAME=${1:?NAME}
IMG=${IMG:?IMG}; IMGID=${IMGID:?IMGID}
PROF=${PROF:-1}; EVERY=${EVERY:-8}; LAY=${LAY:-0:20}; SEQS=${SEQS:-32}; MBN=${MBN:-16}   # 18.11.: MBN = mb clients (SEQS 16 + MBN 32 = 16 always-full streams)
KIT=$HOME/gpu/ds41/tp8-s4/kit; REF=$KIT/ref/ov1
MDIR=$HOME/models/ds41-exl3; MFILE=deepseek-v4.1-flash-1017-exl3-2.25bpw.rad
T=$HOME/gpu/ds41/exl3-test; QA=$T/queue-ar; D=$HOME/gpu/ds41
O=$T/runs/xdsm/tp8loop/$NAME; LOG=$O/run.log
URL=http://127.0.0.1:8090; CN=f15s; CNF=""
MBP=$D/mb.py; NCMB=$QA/dsmain/harness/ncmb3.py
SETSW=${SET_SWITCHES:-'{"stage_short": 1025, "stage_pick": 1, "ds41_shexp_lane": 2, "sched_tail_inner": 1, "stage_lone": 1}'}
. $KIT/lq-lib.sh

[ -e $T/runs/sweep.stop ] && { echo "runs/sweep.stop exists: not starting"; exit 1; }
[ -e $O ] && { echo "$O exists: not starting"; exit 1; }
[ "$(docker image inspect -f '{{.Id}}' $IMG 2>/dev/null | cut -c8-19)" = $IMGID ] || { echo "$IMG is not $IMGID"; exit 1; }
for f in $MBP $NCMB $REF/run-used/switches.sh $REF/run-used/deepseek/deepseek.env $REF/run-used/deepseek/switches.json $MDIR/$MFILE; do
  [ -s $f ] || { echo "missing $f"; exit 1; }; done
[ $(df -BM --output=avail $HOME | tail -1 | tr -dc 0-9) -ge 4000 ] || { echo "less than 4 GB free on /"; exit 1; }
why=$(preflight) || { echo "preflight: $why"; exit 1; }
mkdir -p $O/mb $O/fn $O/repo; cp -r $REF/run-used $O/repo/run
echo "RADIANCE_DS41_LAYERS=$LAY" >> $O/repo/run/deepseek/deepseek.env
[ $PROF = 1 ] && echo "RADIANCE_PROFILE_EVERY=$EVERY" >> $O/repo/run/deepseek/deepseek.env
python3 -c '
import json, sys
d = json.load(open(sys.argv[1])); d.pop("exl3_xr", None); d.update(json.loads(sys.argv[2]))
eb = d.pop("epoch_bump", None)
if eb is not None: d["epoch_bump"] = eb
json.dump(d, open(sys.argv[1], "w"))' $O/repo/run/deepseek/switches.json "$SETSW"
md5sum $0 $KIT/lq-lib.sh $MBP $NCMB $O/repo/run/deepseek/* > $O/md5.txt

SAMP=""; WATCH=""; TS0=$(date '+%F %T')
fin() {
  local rc=$?
  trap - EXIT INT TERM HUP
  say "END (exit $rc): stopping"
  if docker ps -a -q -f name=^/$CN$ | grep -q .; then
    docker stop -t 90 $CN > /dev/null 2>&1; docker logs -t $CN 2>&1 | gzip -1 > $O/engine-$CN.log.gz; docker rm $CN > /dev/null 2>&1
  fi
  [ -n "$SAMP" ] && stopbg
  rm -rf /dev/shm/f15-ng
  finlines
  say "DONE $NAME (exit $rc)"; echo $rc > $O/EXIT; touch $O/DONE
}
trap fin EXIT
trap 'exit 130' INT TERM HUP
say "START $NAME: F15 proxy, image $IMG ($IMGID), RADIANCE_DS41_LAYERS=$LAY, PROF $PROF (every $EVERY), max-num-seqs $SEQS, spec 0 | power: $(capshow) | AER before: $(aershow) | $(nicshow)"
startbg
cool pre-start
PF=""; [ $PROF = 1 ] && PF="--profile-ops"
mkdir -p /dev/shm/f15-ng
cd $O/repo || exit 1
docker run -d --name $CN --init --network host \
  --device /dev/kfd --device /dev/dri \
  --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
  --security-opt seccomp=unconfined --ulimit memlock=-1 --user $(id -u):$(id -g) \
  -v $MDIR:/models:ro -v /dev/shm/f15-ng:/ngram -v "$PWD/run/deepseek":/cfg:ro \
  --env-file run/deepseek/deepseek.env \
  $IMG \
  --model /models/$MFILE --mm-max-patches 0 --served-model-name deepseek-v4.1-flash \
  --host 127.0.0.1 --port 8090 --tp 4 --tp-wire exact \
  --placement expert_tiered --host-pool-mib 0 --ngram-placement ram=/ngram \
  --max-num-seqs $SEQS --max-model-len 1048576 --max-num-batched-tokens 4160 \
  --kv-cache-dtype bf16 --checkpoint-interval 2048 --num-speculative-tokens 0 \
  --prefix-cache-mib 86016 --prefix-cache-ttl 28800 --checkpoint-slots 512 --checkpoint-policy keep-all \
  --prefill-span 2 --prefill-interleave 8 --live --draft-window adaptive --draft-coupling off \
  --gpu-headroom-mib 256 $PF > $O/docker-run.txt 2>&1
cd $O
say "docker run ($CN, layers $LAY, $PF): $(head -c 12 $O/docker-run.txt)"
T0=$(date +%s)
until curl -sf $URL/health > /dev/null; do
  sleep 5
  stopped && { say "VIRHE: a stop rule fired during the start: $(cat $O/STOP-* | tr '\n' ' ')"; exit 1; }
  [ -n "$(docker ps -q -f name=^/$CN$)" ] || { say "VIRHE: $CN exited before /health: $(docker logs $CN 2>&1 | grep -E '^E |error|refused|out of memory' | head -8 | tr '\n' ' ' | cut -c1-1500)"; exit 1; }
  [ $(( $(date +%s) - T0 )) -ge 1500 ] && { say "VIRHE: no /health after 1500 s"; exit 1; }
done
say "HEALTHY after $(( $(date +%s) - T0 )) s"
F=$O/repo/run/deepseek/switches.json
code=$(curl -s -m 30 -o $O/fn/post-all.json -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d @$F $URL/admin/fn4)
if [ "$code" != 200 ]; then
  python3 -c '
import json, sys, urllib.request, urllib.error
url, f, out = sys.argv[1:4]
d = json.load(open(f)); bad = {}
for k, v in d.items():
    if k == "epoch_bump": continue
    req = urllib.request.Request(url + "/admin/fn4", json.dumps({k: v}).encode(), {"Content-Type": "application/json"})
    try: urllib.request.urlopen(req, timeout=30).read()
    except urllib.error.HTTPError as e: bad[k] = v
keep = {k: v for k, v in d.items() if k not in bad}
eb = keep.pop("epoch_bump", None)
if eb is not None: keep["epoch_bump"] = eb
open(out, "w").write(json.dumps(keep))
print("%d refused: %s" % (len(bad), " ".join(sorted(bad))))' $URL $F $O/repo/run/deepseek/switches-node.json > $O/fn/probe.txt 2>&1
  F=$O/repo/run/deepseek/switches-node.json
fi
$O/repo/run/switches.sh $F $URL > $O/fn/switches-sh.txt 2>&1; rc=$?
say "switches: POST HTTP $code, $(cat $O/fn/probe.txt 2>/dev/null | cut -c1-400); switches.sh exit $rc: $(tr '\n' ' ' < $O/fn/switches-sh.txt | cut -c1-200)"
curl -s -m 30 $URL/admin/fn4 > $O/fn/fn-applied.json
cool c$MBN
nm=c$MBN-b1; warm=10
mark mb $nm start
(cd $D && timeout 1600 python3 -I -B $NCMB --mb $MBP --mode phase --n $MBN --temperature 0 --tag f15-$nm --dur $((warm + 35)) \
   --warm $warm --reqs $O/mb/$nm-reqs.jsonl --stats-prefix $O/mb/$nm-st --samples $O/mb/$nm-samp.jsonl --sched fixed --pattern 1x$MBN \
   --seed 1 --window gens --gens 1 --edge 0.5 --ignore-eos 1 --prompt-set fixed --reset-per-block 1 > $O/mb/$nm.txt 2>&1)
mark mb $nm end
j=$(grep -m1 '^MB ' $O/mb/$nm.txt | cut -c4-)
[ -n "$j" ] && python3 -c 'import json,sys; d = json.loads(sys.argv[1]); d.update(name=sys.argv[2], n=int(sys.argv[3])); print(json.dumps(d))' "$j" $nm $MBN >> $O/mb.jsonl
say "mb $nm: $(echo "${j:-NO MB LINE: $(tail -2 $O/mb/$nm.txt | tr '\n' ' ')}" | python3 -c 'import json,sys
s = sys.stdin.read()
try:
    d = json.loads(s); print("agg %s tok/s, %s tok / %s ms a decode step, TTFT p50 %s s, %s requests, %s errors" % (d.get("agg_dec_tps"), d.get("tok_per_decode_step"), d.get("ms_decode_step"), d.get("ttft_p50"), d.get("requests"), d.get("errors")))
except Exception: print("VIRHE " + s[:300])')"
say "engine error lines: $(docker logs $CN 2>&1 | grep -ciE 'device error|hipError|HSA_STATUS_ERROR|memory access fault|page fault|out of memory|illegal|aborted|segfault')"
exit 0
