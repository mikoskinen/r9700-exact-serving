#!/bin/bash
# hostset2.sh TAG (PRB track round 2): the host suites at the worktree's HEAD -- unit suites one after another, engine_e2e / runtime,
# then pp_e2e shards 0 + 1 in parallel and shard 2 after; logs prb/out/tests/TAG-*.log, summary TAG-summary.txt
O=$HOME/gpu/ds41/tp8/dev1129/prb/out/tests; mkdir -p $O; TAG=${1:?tag}; S=$O/$TAG-summary.txt; : > $S
B=$HOME/gpu/ds41/tp8/dev1129/prb/build
one() {  # name test args...
  local nm=$1 t=$2; shift 2; local s0=$(date +%s)
  TMO=${TMO:-5400} CPUS=${CPUS:-8} MEM=${MEM:-20g} $B/rt.sh $t "$@" > $O/$TAG-$nm.log 2>&1
  echo "$nm: $(grep -E 'check\(s\) over' $O/$TAG-$nm.log | tail -1) | $(grep -c '  FAIL' $O/$TAG-$nm.log) FAIL lines | $(tail -1 $O/$TAG-$nm.log) | $(( $(date +%s) - s0 )) s" >> $S
}
echo "HEAD $(git -C $HOME/gpu/ds41/exl3/radiance-prb-core rev-parse --short HEAD) dirty=$(git -C $HOME/gpu/ds41/exl3/radiance-prb-core diff --quiet HEAD && echo 0 || echo 1) $(date '+%F %T')" >> $S
for t in sched_test place_test pp_switch_test kvram_test config_test kv_window_test advance_test device_test runtime_test; do one $t $t; done
one engine_e2e engine_e2e_test
one pp_e2e-d203 pp_e2e_test d203
MEM=18g one pp_e2e-0 pp_e2e_test --shard 0/3 &
MEM=18g one pp_e2e-1 pp_e2e_test --shard 1/3 &
wait
one pp_e2e-2 pp_e2e_test --shard 2/3
echo "HOSTSET-DONE $(date '+%F %T')" >> $S
