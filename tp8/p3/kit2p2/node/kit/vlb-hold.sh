#!/bin/bash
# vlb-hold.sh RUN [JSON] [LABEL] (TEST round 4, 26.11.): in a tp4ref ARMS hold on gpu02: POST the arm's switches (default b5), prefix reset,
# loadid32 (kit loadid.py, 20 cold 32k prompts at 32 in flight), then compare it and the start's a1 with lq335-one300's one-node a1 (rule A).
set -u
RUN=${1:?RUN}; JS=${2:-'{"draft_occ":0,"dspark_conf":120506330,"draft_short_blk":3,"dspark_vl":0,"ds41_wmk":19}'}; LB=${3:-b5}
T=$HOME/gpu/ds41/exl3-test; O=$T/runs/xdsm/tp8loop/$RUN; URL=http://127.0.0.1:8090; D=$HOME/gpu/ds41
LD=$T/queue-ar/dsmain/stack4/loadid.py; GS=$T/queue/tools/greedyset.py; MBP=$D/mb.py; R1=$T/runs/xdsm/tp8loop/lq335-one300/id/a1.jsonl
say() { echo "$(date -u '+%F %T') $*" | tee -a $O/run.log; }
curl -s -m 30 -X POST -H 'Content-Type: application/json' -d "$JS" $URL/admin/fn4 > $O/fn/set-hold-$LB.json
curl -s -m 10 $URL/admin/fn4 > $O/fn/get-hold-$LB.json
say "HOLD $LB: switches $(python3 -c 'import json,sys; w=json.loads(sys.argv[1]); g=json.load(open(sys.argv[2])).get("switches",{}); print({k:g.get(k) for k in w})' "$JS" $O/fn/get-hold-$LB.json)"
curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache
(cd $D && timeout 1800 python3 -I $LD run --url $URL --gs $GS --mb $MBP --out $O/id/loadid32-$LB.jsonl --conc 32 > $O/id/loadid32-$LB.txt 2>&1)
say "loadid c32 $LB: $(grep -m1 '^LOADID ' $O/id/loadid32-$LB.txt | cut -c1-600)"
for p in "a1-vs-lq335 $R1 $O/id/a1.jsonl" "loadid32-$LB-vs-lq335 $R1 $O/id/loadid32-$LB.jsonl" "loadid32-$LB-vs-a1 $O/id/a1.jsonl $O/id/loadid32-$LB.jsonl"; do
  set -- $p; r=$(timeout 300 python3 -I $LD cmp --url $URL --json $O/id/cmp-$1.json --label "$1" "$2" "$3" 2>&1 | grep -m1 '^CMPLINE ' | cut -c9-)
  echo "$1: ${r:-compare failed}" | tee -a $O/identity.txt; done
say "HOLD $LB done"
