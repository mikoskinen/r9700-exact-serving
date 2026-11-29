#!/bin/bash
# testskvs.sh TAG (dev1129 KVS 29.11.; = tp8/kvix/kit/testskvix.sh's suites in MY container kvs-build at ds41-kvs-psr's tip): pp_e2e in 2 shards
# (not 3: the workstation is shared with three other tracks) beside engine_e2e, then kvram / mem / build / sched / kv_window / advance / runtime /
# pp_switch / device / place one after another. One line a suite into dev1129/kvs/host/tests-TAG.out.
TAG=${1:?tag}; OUT=$HOME/gpu/ds41/tp8/dev1129/kvs/host/tests-$TAG.out; : > $OUT
docker exec -e TAG=$TAG kvs-build bash -c '
cd /tmp
run() {  # name cmd...
  local nm=$1; shift; local s=$(date +%s)
  ( timeout 7200 nice -n 10 "$@" > /build/kvs-$TAG-$nm.log 2>&1 ); local rc=$?
  echo "$nm: exit $rc, $(grep -E "check\(s\) over" /build/kvs-$TAG-$nm.log | tail -1), $(( $(date +%s) - s )) s, $(grep -c "  FAIL" /build/kvs-$TAG-$nm.log) FAIL lines"
}
for sh in 0 1; do run pp_e2e-$sh /build/tests/pp_e2e_test --shard $sh/2 & done
run engine_e2e /build/tests/engine_e2e_test &
wait
for t in kvram_test mem_test build_test sched_test kv_window_test advance_test runtime_test pp_switch_test device_test place_test; do run $t /build/tests/$t; done
echo TESTS-DONE' >> $OUT 2>&1
