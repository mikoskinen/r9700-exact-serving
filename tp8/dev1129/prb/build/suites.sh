#!/bin/bash
# suites.sh TAG TEST... (PRB track): each test in its own container run (rt.sh), log in tp8/dev1129/prb/out/tests/TAG-TEST.log, one summary line each
O=$HOME/gpu/ds41/tp8/dev1129/prb/out/tests; mkdir -p $O
TAG=$1; shift
for t in "$@"; do
  TMO=${TMO:-7200} $HOME/gpu/ds41/tp8/dev1129/prb/build/rt.sh $t > $O/$TAG-$t.log 2>&1
  echo "$t: $(grep -E 'check\(s\) over|failure\(s\)' $O/$TAG-$t.log | tr '\n' ' ') $(tail -1 $O/$TAG-$t.log)"
done
