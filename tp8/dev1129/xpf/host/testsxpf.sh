#!/bin/bash
# testsxpf.sh TAG (dev1129 XPF 29.11.; = tp8/kvix/kit/testskvix.sh in MY build container xpf-build, branch ds41-xpf-core's tip): build the
# suites' targets, then the host suites as the tracks run them (pp_e2e 3 shards, engine_e2e, sched / kv_window / advance / runtime /
# pp_switch / device / place + kvram_test, mem_test, build_test). One line a suite into dev1129/xpf/host/tests-TAG.out.
TAG=${1:?tag}; OUT=$HOME/gpu/ds41/tp8/dev1129/xpf/host/tests-$TAG.out; : > $OUT
docker exec -e TAG=$TAG xpf-build bash -c '
cd /build && nice -n 10 ninja -j12 tests/pp_e2e_test tests/engine_e2e_test tests/kvram_test tests/mem_test tests/build_test tests/sched_test tests/kv_window_test tests/advance_test tests/runtime_test tests/pp_switch_test tests/device_test tests/place_test > /build/xpf-$TAG-build.log 2>&1 || { echo "BUILD FAILED"; tail -5 /build/xpf-$TAG-build.log; exit 1; }
cd /tmp
run() {  # name cmd...
  local nm=$1; shift; local s=$(date +%s)
  ( timeout 7200 nice -n 5 "$@" > /build/xpf-$TAG-$nm.log 2>&1 ); local rc=$?
  echo "$nm: exit $rc, $(grep -E "check\(s\) over" /build/xpf-$TAG-$nm.log | tail -1), $(( $(date +%s) - s )) s, $(grep -c "  FAIL" /build/xpf-$TAG-$nm.log) FAIL lines"
}
for sh in 0 1 2; do run pp_e2e-$sh /build/tests/pp_e2e_test --shard $sh/3 & done
run engine_e2e /build/tests/engine_e2e_test &
for t in kvram_test mem_test build_test sched_test kv_window_test advance_test runtime_test pp_switch_test device_test place_test; do run $t /build/tests/$t; done
wait
echo TESTS-DONE' >> $OUT 2>&1
