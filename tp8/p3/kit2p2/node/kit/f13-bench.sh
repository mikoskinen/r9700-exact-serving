#!/bin/bash
# f13-bench.sh NAME (18.11.2026, tp8 loop TEST side; tp8/loop/FINDINGS.md F13) -- do two engine PROCESSES' passes overlap on the
# same four R9700? Two containers on gpu03's four cards, TP4 each, the S3 stage kit's docker line (tp8-s3hw/s3hw-stage.sh) with:
#   D  f13d, port 8090, RADIANCE_DS41_LAYERS=$DLAY (20:25), --max-num-seqs 16, spec 0, --draft-coupling off, --prefix-cache-mib 0,
#      --gpu-memory-mib $DMEM (14000), started FIRST
#   P  f13p, port 8091, RADIANCE_DS41_LAYERS=$PLAY (20:25 as D: f13-1 found the 25:30 proxy refused, its layers read
#      layer 20 / 24 sources another node computes; own weights, own queues), --max-num-seqs ${PSEQS:-16} (at 4 its KV sat at the ceiling and f13-2 refused the start: 1,600 expert units found no slab slot), same otherwise, --gpu-headroom-mib $PHEAD (what D
#      left; --gpu-memory-mib would count D's VRAM as 'already held' and claim nothing), started after D is healthy
#   both: --host-pool-mib 0, own /dev/shm n-gram dir, the ov1 switches file (per-switch probe: spec 0 refuses the draft ones)
# Arms (one window each): dA = D alone mb c16 b1 (undrafted); pA1 = P alone, f13p.py ~1,100-token prompts one at a time, max_tokens 1,
# back to back, 60 s; tg1 = P's loop running + D's mb c16 b1 in the same window; pA2 / tg2 = the same with ~2,200-token prompts.
# Machine rules = s3hw-lib.sh (heat / AER / amdgpu / engine fault -> both stopped). Output runs/xdsm/tp8loop/NAME. Env IMG, IMGID.
set -u
NAME=${1:?NAME}
IMG=${IMG:?IMG}; IMGID=${IMGID:?IMGID}
KIT=$HOME/gpu/ds41/tp8-s3hw; REF=$KIT/ref
MDIR=$HOME/models/ds41-exl3; MFILE=deepseek-v4.1-flash-1017-exl3-2.25bpw.rad
T=$HOME/gpu/ds41/exl3-test; QA=$T/queue-ar; D=$HOME/gpu/ds41
O=$T/runs/xdsm/tp8loop/$NAME; LOG=$O/run.log
URL=http://127.0.0.1:8090; URLP=http://127.0.0.1:8091; CN=f13d; CNF=f13p
MBP=$D/mb.py; NCMB=$QA/dsmain/harness/ncmb3.py; F13P=$KIT/f13p.py
DLAY=${DLAY:-20:25}; PLAY=${PLAY:-20:25}; DMEM=${DMEM:-14000}; PHEAD=${PHEAD:-1024}; PDUR=${PDUR:-60}
ARMS=${ARMS:-"dA pA1 tg1 pA2 tg2"}
. $HOME/gpu/ds41/tp8-s4/kit/lq-lib.sh   # = s3hw-lib.sh + the NIC >= 95 C rule + nicshow

[ -e $T/runs/sweep.stop ] && { echo "runs/sweep.stop exists: not starting"; exit 1; }
[ -e $O ] && { echo "$O exists: not starting"; exit 1; }
[ "$(docker image inspect -f '{{.Id}}' $IMG 2>/dev/null | cut -c8-19)" = $IMGID ] || { echo "$IMG is not $IMGID"; exit 1; }
for f in $MBP $NCMB $F13P $REF/run-used/switches.sh $REF/run-used/deepseek/deepseek.env $REF/run-used/deepseek/switches.json $MDIR/$MFILE; do
  [ -s $f ] || { echo "missing $f"; exit 1; }; done
[ $(df -BM --output=avail $HOME | tail -1 | tr -dc 0-9) -ge 4000 ] || { echo "less than 4 GB free on /"; exit 1; }
why=$(preflight) || { echo "preflight: $why"; exit 1; }
mkdir -p $O/mb $O/p $O/fn
for w in d p; do
  mkdir -p $O/repo-$w; cp -r $REF/run-used $O/repo-$w/run
  L=$DLAY; [ $w = p ] && L=$PLAY
  echo "RADIANCE_DS41_LAYERS=$L" >> $O/repo-$w/run/deepseek/deepseek.env
  # F13 arm (5): the HSA runtime's per-process CU mask (the engine's AQL queues come from hsa_queue_create, so ROCclr's
  # ROC_GLOBAL_CU_MASK would not reach them): DCU / PCU = "0:0-15;1:0-15;2:0-15;3:0-15" style (device:CU list)
  M=${DCU:-}; [ $w = p ] && M=${PCU:-}
  [ -n "$M" ] && echo "HSA_CU_MASK=$M" >> $O/repo-$w/run/deepseek/deepseek.env
done
md5sum $0 $HOME/gpu/ds41/tp8-s4/kit/lq-lib.sh$MBP $NCMB $F13P > $O/md5.txt

dstart() {   # dstart d|p
  local w=$1 nm port seqs mem ng
  if [ $w = d ]; then nm=$CN; port=8090; seqs=16; mem="--gpu-memory-mib $DMEM"; else nm=$CNF; port=8091; seqs=${PSEQS:-16}; mem="--gpu-headroom-mib $PHEAD"; fi
  ng=/dev/shm/f13$w-ng; mkdir -p $ng
  cd $O/repo-$w || exit 1
  docker run -d --name $nm --init --network host \
    --device /dev/kfd --device /dev/dri \
    --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
    --security-opt seccomp=unconfined --ulimit memlock=-1 --user $(id -u):$(id -g) \
    -v $MDIR:/models:ro -v $ng:/ngram -v "$PWD/run/deepseek":/cfg:ro \
    --env-file run/deepseek/deepseek.env \
    $IMG \
    --model /models/$MFILE --mm-max-patches 0 --served-model-name deepseek-v4.1-flash \
    --host 127.0.0.1 --port $port --tp 4 --tp-wire exact \
    --placement expert_tiered --host-pool-mib 0 --ngram-placement ram=/ngram \
    --max-num-seqs $seqs --max-model-len 1048576 --max-num-batched-tokens 4160 \
    --kv-cache-dtype bf16 --checkpoint-interval 2048 --num-speculative-tokens 0 \
    --prefix-cache-mib 0 --checkpoint-slots 512 --checkpoint-policy keep-all \
    --prefill-span 2 --prefill-interleave 8 --live --draft-window adaptive --draft-coupling off \
    $mem > $O/docker-run-$w.txt 2>&1
  cd $O
  say "docker run $w ($nm, port $port, layers $( [ $w = d ] && echo $DLAY || echo $PLAY), max-num-seqs $seqs, $mem): $(head -c 12 $O/docker-run-$w.txt)"
  local T0=$(date +%s)
  until curl -sf http://127.0.0.1:$port/health > /dev/null; do
    sleep 5
    stopped && { say "VIRHE: a stop rule fired during the start: $(cat $O/STOP-* | tr '\n' ' ')"; exit 1; }
    [ -n "$(docker ps -q -f name=^/$nm$)" ] || { say "VIRHE: $nm exited before /health: $(docker logs $nm 2>&1 | grep -E '^E |error|refused|not built|reads layer|out of memory' | head -8 | tr '\n' ' ' | cut -c1-1500)"; exit 1; }
    [ $(( $(date +%s) - T0 )) -ge 1200 ] && { say "VIRHE: $nm no /health after 1200 s"; exit 1; }
  done
  say "$nm HEALTHY after $(( $(date +%s) - T0 )) s; VRAM budget: $(docker logs $nm 2>&1 | grep -m1 -A24 'VRAM budget, per card' | grep -E 'already held|activation arena|claimable|static weights|experts|kv cache|unclaimed|headroom' | sed 's/   */ /g' | tr '\n' '|' | cut -c1-900)"
  applysw $w http://127.0.0.1:$port
}
applysw() {   # applysw d|p URL: the ov1 switches file; refused keys dropped (per-switch probe), then switches.sh
  local w=$1 u=$2 code F=$O/repo-$w/run/deepseek/switches.json
  code=$(curl -s -m 30 -o $O/fn/post-all-$w.json -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d @$F $u/admin/fn4)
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
print("%d refused: %s" % (len(bad), " ".join(sorted(bad))))' $u $F $O/repo-$w/run/deepseek/switches-node.json > $O/fn/probe-$w.txt 2>&1
    F=$O/repo-$w/run/deepseek/switches-node.json
  fi
  $O/repo-$w/run/switches.sh $F $u > $O/fn/switches-sh-$w.txt 2>&1; local rc=$?
  say "switches $w: POST HTTP $code, $(cat $O/fn/probe-$w.txt 2>/dev/null | cut -c1-400); switches.sh exit $rc: $(tr '\n' ' ' < $O/fn/switches-sh-$w.txt | cut -c1-200)"
}
mb16() {   # mb16 LABEL: D's mb c16 b1 (undrafted), the s3hw-stage.sh cell
  local nm=c16-$1 warm=10
  mark mb $nm start
  (cd $D && timeout 1600 python3 -I -B $NCMB --mb $MBP --mode phase --n 16 --temperature 0 --tag f13-$nm --dur $((warm + 35)) \
     --warm $warm --reqs $O/mb/$nm-reqs.jsonl --stats-prefix $O/mb/$nm-st --samples $O/mb/$nm-samp.jsonl --sched fixed --pattern 1x16 \
     --seed 1 --window gens --gens 1 --edge 0.5 --ignore-eos 1 --prompt-set fixed --reset-per-block 1 > $O/mb/$nm.txt 2>&1)
  mark mb $nm end
  local j; j=$(grep -m1 '^MB ' $O/mb/$nm.txt | cut -c4-)
  [ -n "$j" ] && python3 -c 'import json,sys; d = json.loads(sys.argv[1]); d.update(name=sys.argv[2]); print(json.dumps(d))' "$j" $nm >> $O/mb.jsonl
  say "mb $nm: $(echo "${j:-NO MB LINE: $(tail -2 $O/mb/$nm.txt | tr '\n' ' ')}" | python3 -c 'import json,sys
s = sys.stdin.read()
try:
    d = json.loads(s); print("agg %s tok/s, %s tok / %s ms a decode step, TTFT p50 %s s, per-stream p50 %s, %s requests, %s errors" % (d.get("agg_dec_tps"), d.get("tok_per_decode_step"), d.get("ms_decode_step"), d.get("ttft_p50"), d.get("per_stream_dec_p50"), d.get("requests"), d.get("errors")))
except Exception: print("VIRHE " + s[:300])')"; }
ploop() {   # ploop LABEL CTX DUR [STOPFILE]
  mark p $1 start
  (cd $D && timeout $(( ${3%.*} + 600 )) python3 -I -B $F13P --mb $MBP --url $URLP --ctx $2 --dur $3 ${4:+--stop $4} --out $O/p/$1-reqs.jsonl > $O/p/$1.txt 2>&1)
  mark p $1 end
  say "P $1 (ctx $2): $(grep -m1 '^F13P ' $O/p/$1.txt | cut -c6- || tail -2 $O/p/$1.txt | tr '\n' ' ' | cut -c1-300)"; }
together() {   # together LABEL CTX: P's loop started, 5 s, D's mb c16, P stopped
  rm -f $O/p/$1.stop
  ploop p-$1 $2 3000 $O/p/$1.stop & local PP=$!
  sleep 5
  mb16 $1
  touch $O/p/$1.stop; wait $PP
  python3 - $O/marks.jsonl $O/p/p-$1-reqs.jsonl c16-$1 <<'P' | tee -a $LOG
import json, statistics, sys
mk = [json.loads(l) for l in open(sys.argv[1])]
s = [m["t"] for m in mk if m["name"] == sys.argv[3] and m["ev"] == "start"][-1] + 10.0
e = [m["t"] for m in mk if m["name"] == sys.argv[3] and m["ev"] == "end"][-1]
rs = [json.loads(l) for l in open(sys.argv[2])]
w = [r for r in rs if not r["err"] and r["t0"] >= s and r["t_end"] <= e]
tps = [r["prompt"] / r["t_resp"] for r in w if r["prompt"]]
print("P inside D's measured window (mb start + 10 s .. end, %.1f s): %d prompts, prompt p50 %s, t_resp p50 %.4f s, tps p50 %.1f, rows / wall s %.1f, busy %.3f" % (
    e - s, len(w), statistics.median([r["prompt"] for r in w]) if w else None, statistics.median([r["t_resp"] for r in w]) if w else 0,
    statistics.median(tps) if tps else 0, sum(r["prompt"] for r in w) / (e - s), sum(r["t_resp"] for r in w) / (e - s)))
P
}

SAMP=""; WATCH=""; TS0=$(date '+%F %T')
fin() {
  local rc=$? c
  trap - EXIT INT TERM HUP
  say "END (exit $rc): stopping both"
  for c in $CNF $CN; do
    if docker ps -a -q -f name=^/$c$ | grep -q .; then
      docker stop -t 60 $c > /dev/null 2>&1; docker logs -t $c 2>&1 | gzip -1 > $O/engine-$c.log.gz; docker rm $c > /dev/null 2>&1
    fi
  done
  [ -n "$SAMP" ] && stopbg
  rm -rf /dev/shm/f13d-ng /dev/shm/f13p-ng
  finlines
  say "DONE $NAME (exit $rc)"
  echo $rc > $O/EXIT; touch $O/DONE
}
trap fin EXIT
trap 'exit 130' INT TERM HUP
say "START $NAME: F13 bench, image $IMG ($IMGID), D layers $DLAY (max-num-seqs 16, --gpu-memory-mib $DMEM), P layers $PLAY (max-num-seqs 4, --gpu-headroom-mib $PHEAD), arms [$ARMS], HSA_CU_MASK D [${DCU:-none}] P [${PCU:-none}] | power: $(capshow) | AER before: $(aershow) | $(nicshow)"
startbg
cool pre-start
dstart d
dstart p
say "card memory after both starts: $(for i in ${!CARDS[@]}; do echo -n "${PCI[$i]}:$(( $(cat ${CARDS[$i]}/mem_info_vram_used) / 1048576 ))MiB "; done)"
curl -s -m 60 $URL/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hello", "max_tokens": 4, "temperature": 0}' > $O/fn/warm-d.json
curl -s -m 60 $URLP/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hello", "max_tokens": 4, "temperature": 0}' > $O/fn/warm-p.json
for a in $ARMS; do
  stopped && exit 1
  alive || { say "VIRHE: D not alive"; exit 1; }
  curl -sf -m 10 $URLP/health > /dev/null || { say "VIRHE: P not alive"; exit 1; }
  cool $a
  case $a in
    dA)  mb16 dA ;;
    pA1) ploop pA1 1000 $PDUR ;;
    tg1) together tg1 1000 ;;
    pA2) ploop pA2 2000 $PDUR ;;
    tg2) together tg2 2000 ;;
  esac
done
say "engine logs: error lines D $(docker logs $CN 2>&1 | grep -ciE 'device error|hipError|HSA_STATUS_ERROR|memory access fault|page fault|out of memory|illegal|aborted|segfault') P $(docker logs $CNF 2>&1 | grep -ciE 'device error|hipError|HSA_STATUS_ERROR|memory access fault|page fault|out of memory|illegal|aborted|segfault') | $(nicshow)"
exit 0
