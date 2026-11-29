#!/bin/bash
# po-hand.sh RUNDIR DEADLINE_EPOCH (PREFILL round 54, 22.11.2026; QUEUE P52 = START PO1 / PO2): run on gpu02 while the kit's lq-run.sh tp4ref waits
# in TP4HOLD with kit/env-po-tp4-pfops.sh (PO1: PLACE unset; PO2: PLACE=ram). The kit's own cold / cool / mark / say / fn4 lines (pds-hand.sh
# 58e5226a's, verbatim from lq-run.sh d9a62909). Cells: one read-only mapping line of the engine process (the n-gram table's pages: smaps_rollup's
# AnonHugePages / ShmemPmdMapped / Shared_Hugetlb + the THP settings), then cold 16000 / 64000 / 130000 (deepq, prefix reset first, one at a time),
# then the PF lines out of the engine log into RUNDIR/hand/pf-lines.txt and kit/pfops.py's tables into RUNDIR/hand/pfops.txt. At the end cmd/END +
# cmd/GO: the kit's ARMS file holds no cell, so the kit stops the server (keeplogs) and writes DONE. No switch is POSTed (the start's own set).
set -u
O=${1:?RUNDIR}; DEADLINE=${2:?DEADLINE_EPOCH}
LOG=$O/run.log; CN=deepseek; URL=http://127.0.0.1:8090
KIT=$HOME/gpu/ds41/tp8-s4/kit; D=$HOME/gpu/ds41; T=$HOME/gpu/ds41/exl3-test; QA=$T/queue-ar
DQ=$QA/deepq.py
COOLTO=${COOLTO:-150}
. $KIT/lq-lib.sh
mkdir -p $O/hand $O/cold $O/fn
hsay() { say "HAND $*"; }
# ---- verbatim from pds-hand.sh 58e5226a (= lq-run.sh d9a62909)
stats() { curl -s -m 20 $URL/stats > $O/fn/stats-$1.json 2>/dev/null; }
pcreset() { curl -s -m 60 -o $O/fn/reset-$1.json -w '%{http_code}' -X POST -d '' $URL/reset_prefix_cache 2>/dev/null; }
cold() {   # cold DEPTH
  local c n=$1; cool cold-$n; say "cold $n"; if [ "${NORESET:-0}" = 1 ]; then c=skipped; else c=$(pcreset cold-$n); fi
  stats cold-$n-w0; mark cold $n start
  (cd $D && timeout 2400 python3 $DQ $O/cold/cold-$n.txt $1 64 > $O/cold/cold-$n.out 2>&1)
  mark cold $n end; stats cold-$n-w1
  local j; j=$(grep -m1 '^DEEPQ ' $O/cold/cold-$n.out | cut -c7-)
  [ -n "$j" ] && python3 -c 'import json,sys; d = json.loads(sys.argv[1]); d.update(depth=int(sys.argv[2])); print(json.dumps(d))' "$j" $1 >> $O/cold.jsonl
  say "cold $n (reset HTTP $c): ${j:-VIRHE no DEEPQ line: $(tail -2 $O/cold/cold-$n.out | tr '\n' ' ' | cut -c1-300)}"; }
# ---- the hand parts
idle() {   # wait (<= 90 s) until /metrics shows no running / waiting request
  local i r
  for i in $(seq 45); do
    r=$(curl -s -m 10 $URL/metrics | awk '/^vllm:num_requests_(running|waiting)/ {s += $2; n++} END {if (n) print s + 0; else print "none"}')
    [ "$r" = 0 ] && return 0; [ "$r" = none ] && return 0
    sleep 2; done
  hsay "idle: still $r requests after 90 s"; }
fits() { [ $(( $(date +%s) + $2 )) -le $DEADLINE ] && return 0
  hsay "SKIP $1: estimate $2 s passes the deadline ($(date -d @$DEADLINE '+%T'))"; echo "$1" >> $O/hand/skipped.txt; return 1; }
up() { alive || { hsay "VIRHE: the server is not alive: stopping the hand cells"; touch $O/cmd/END $O/cmd/GO; exit 1; }; }
maps() {   # maps TAG -- read-only: the engine process's page sizes (PREFILL ANSWER 23:54 question 8) + the host THP settings. The image's
  # entrypoint is radiance in exec form, so it is PID 1 inside the container (root there: no sudo on the host).
  hsay "maps $1: THP enabled '$(cat /sys/kernel/mm/transparent_hugepage/enabled)', shmem_enabled '$(cat /sys/kernel/mm/transparent_hugepage/shmem_enabled)'; host $(grep -E '^(AnonHugePages|ShmemHugePages|ShmemPmdMapped)' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
  docker exec $CN cat /proc/1/smaps_rollup > $O/hand/smaps_rollup-$1.txt 2>&1
  docker exec $CN cat /proc/1/smaps > $O/hand/smaps-$1.txt 2>&1
  hsay "maps $1: engine smaps_rollup $(grep -E '^(Rss|Pss_Shmem|AnonHugePages|ShmemPmdMapped|Shared_Hugetlb|Locked):' $O/hand/smaps_rollup-$1.txt | tr -s ' ' | tr '\n' ' ')"
  hsay "maps $1: mappings >= 1 GiB (size kB / KernelPageSize kB / AnonHugePages kB / ShmemPmdMapped kB / name): $(awk '
    /^[0-9a-f]+-[0-9a-f]+ / {nm = (NF >= 6 ? $6 : "[anon]")}
    /^Size:/ {sz = $2} /^KernelPageSize:/ {kp = $2} /^AnonHugePages:/ {ah = $2}
    /^ShmemPmdMapped:/ {if (sz >= 1048576) printf "%s / %s / %s / %s / %s; ", sz, kp, ah, $2, nm}' $O/hand/smaps-$1.txt | cut -c1-1200)"; }

hsay "po-hand.sh start (deadline $(date -d @$DEADLINE '+%F %T'), PLACE '${PLACE:-}'); md5 $(md5sum < $0 | cut -c1-8)"
cp $0 $O/hand/
up; maps before
for dep in 16000 64000 130000; do fits cold-$dep $([ $dep = 130000 ] && echo 90 || echo 45) && { idle; cold $dep; up; }; done
maps after
docker logs $CN 2>&1 | grep 'PF layers (RADIANCE_DS41_PF_LAYERS' > $O/hand/pf-lines.txt
python3 -I -B $KIT/pfops.py $O/hand/pf-lines.txt > $O/hand/pfops.txt 2>&1
hsay "PF lines $(wc -l < $O/hand/pf-lines.txt), pfops tables $(wc -l < $O/hand/pfops.txt) lines (hand/pfops.txt)"
hsay "po-hand.sh done; skipped: [$(cat $O/hand/skipped.txt 2>/dev/null | tr '\n' ' ')]; cmd/END + cmd/GO"
touch $O/cmd/END $O/cmd/GO
