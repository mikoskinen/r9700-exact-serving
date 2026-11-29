#!/bin/bash
# suites-all.sh TAG (dev1129 ALL 29.11.; = p3k/build/suites-p3k.sh with ALL's paths, at most 3 suites at once): pp_e2e shards 0 + 1 in
# parallel with the serial set (unit suites, engine_e2e, the plugin's ds41_chain_test), then shard 2; logs all/out/tests/TAG-*.log,
# one line a suite in all/out/tests/TAG.sum
TAG=${1:?tag}; O=$HOME/gpu/ds41/tp8/dev1129/all/out/tests; B=$HOME/gpu/ds41/tp8/dev1129/all/build; mkdir -p $O; S=$O/$TAG.sum; : > $S
echo "HEAD $(git -C $HOME/gpu/ds41/exl3/radiance-all-core rev-parse --short=8 HEAD) dirty=$(git -C $HOME/gpu/ds41/exl3/radiance-all-core diff --quiet HEAD && echo 0 || echo 1) $(date '+%F %T')" >> $S
one() { local nm=$1; shift; local s=$(date +%s); TMO=7200 CPUS=${CPUS:-6} MEM=${MEM:-20g} $B/rt.sh "$@" > $O/$TAG-$nm.log 2>&1
  echo "$nm: $(grep -E 'check\(s\) over' $O/$TAG-$nm.log | tail -1), $(grep -E '^[0-9]+ failure\(s\)' $O/$TAG-$nm.log | tail -1), $(grep -c '^  FAIL' $O/$TAG-$nm.log) FAIL lines, $(( $(date +%s) - s )) s, $(tail -1 $O/$TAG-$nm.log)" >> $S; }
for sh in ${SHARDS_A:-0 1}; do one pp_e2e-$sh pp_e2e_test --shard $sh/3 & done
( for t in ${SERIAL:-pp_chain_test config_test node_link_test kvram_test sched_test pp_switch_test runtime_test device_test place_test mem_test build_test}; do one $t $t; done
  one engine_e2e engine_e2e_test
  s=$(date +%s); $B/archtest.sh ds41_chain_test > $O/$TAG-ds41_chain_test.log 2>&1
  echo "ds41_chain_test: $(tail -2 $O/$TAG-ds41_chain_test.log | tr '\n' ' ') $(( $(date +%s) - s )) s" >> $S
  for sh in ${SHARDS_B:-2}; do one pp_e2e-$sh pp_e2e_test --shard $sh/3; done ) &
wait; echo SUITES-DONE $(date '+%F %T') >> $S
