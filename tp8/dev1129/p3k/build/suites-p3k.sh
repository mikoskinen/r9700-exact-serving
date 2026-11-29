#!/bin/bash
# suites-p3k.sh TAG (P3K 29.11.): the host suites of the round -- pp_e2e in 3 shards at once (each its own container), then the others in
# turn; logs in tp8/dev1129/p3k/out/tests/TAG-*.log, one line a suite into out/tests/TAG.sum (= tp8/kvix/kit/testskvix.sh's suite list
# + pp_chain_test / config_test / node_link_test, the P3 suites)
TAG=${1:?tag}; O=$HOME/gpu/ds41/tp8/dev1129/p3k/out/tests; B=$HOME/gpu/ds41/tp8/dev1129/p3k/build; S=$O/$TAG.sum; : > $S
one() { local nm=$1; shift; local s=$(date +%s); TMO=7200 CPUS=${CPUS:-6} MEM=${MEM:-12g} $B/rt.sh "$@" > $O/$TAG-$nm.log 2>&1
  echo "$nm: $(grep -E 'check\(s\) over' $O/$TAG-$nm.log | tail -1), $(grep -E '^[0-9]+ failure\(s\)' $O/$TAG-$nm.log | tail -1), $(grep -c '^  FAIL' $O/$TAG-$nm.log) FAIL cases, $(( $(date +%s) - s )) s, $(tail -1 $O/$TAG-$nm.log)" >> $S; }
for sh in 0 1 2; do one pp_e2e-$sh pp_e2e_test --shard $sh/3 & done
( for t in pp_chain_test config_test node_link_test kvram_test sched_test kv_window_test advance_test runtime_test pp_switch_test device_test place_test mem_test build_test; do one $t $t; done
  one engine_e2e engine_e2e_test ) &
wait; echo SUITES-DONE >> $S
