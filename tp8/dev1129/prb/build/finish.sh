#!/bin/bash
# finish.sh (PRB track round 1): after the parallel shard 2 (t1b) ends, d154 alone; after hostset's shard 1 ends, stop hostset before
# its duplicate shard 2; then DONE in t1-summary.txt
B=$HOME/gpu/ds41/tp8/dev1129/prb/build; T=$HOME/gpu/ds41/tp8/dev1129/prb/out/tests
until [ -s $T/t1b-summary.txt ]; do sleep 20; done
TMO=1800 $B/rt.sh pp_e2e_test d154 > $T/t1c-pp_e2e-d154-alone.log 2>&1
echo "pp_e2e d154 alone: $(grep -E 'check\(s\) over' $T/t1c-pp_e2e-d154-alone.log | tail -1) | $(grep -c '  FAIL' $T/t1c-pp_e2e-d154-alone.log) FAIL lines" >> $T/t1b-summary.txt
until grep -q '^pp_e2e-1:' $T/t1-summary.txt; do sleep 20; done
pkill -f 'hostset.sh t1' ; sleep 2; for c in $(docker ps --format '{{.Names}}' | grep '^prb-rt-'); do docker kill $c > /dev/null; done
echo "HOSTSET-STOPPED after shard 1 (shard 2 = t1b) $(date '+%F %T')" >> $T/t1-summary.txt
