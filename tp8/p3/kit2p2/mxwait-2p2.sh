#!/bin/bash
# mxwait-1n.sh (P3 builder 28.11., the 8C1N test) = mx4tp8/scripts/mxwait2.sh with gpu03 in place of gpu02 (the leader runs there) and
# the staged kit (~/gpu/ds41/tp8/p3kit2p2/kit: mx4-qcell2.sh, steps.py); otherwise word for word.
# mxwait2.sh (= mxwait.sh with mx4-qcell2.sh)
# mxwait.sh RUN CELL... (MXFP4 TP8 agent 26.11.): wait for RUN's HOLD (or VIRHE / DONE), print the receipt lines (experts / KV on both
# nodes, KV cap), and if the start holds and its KV cap is >= MINCAP tokens (default 140000), run the cells with mx4-qcell.sh + steps.py.
set -uo pipefail
RUN=${1:?RUN}; shift; MINCAP=${MINCAP:-140000}
R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN
until ssh -n gpu03 "grep -qE 'HOLD: polling|VIRHE' $R/run.log 2>/dev/null || [ -e $R/DONE ]"; do sleep 10; done
ssh -n gpu03 "grep -E 'HEALTHY|VIRHE|HOLD:|check answer p1' $R/run.log | cut -c1-220 | head -4"
ssh -n gpu03 "docker logs deepseek 2>&1 | grep -E 'experts  .*of it|kv cache  .*of it|KV capped|XP|xprefetch' | head -6 | cut -c1-220"
ssh -n gpu03 "docker logs deepseek-fol 2>&1 | grep -E 'experts  .*of it|kv cache  .*of it' | head -2 | cut -c1-220"
ssh -n gpu03 "grep -q 'HOLD: polling' $R/run.log" || { echo "no HOLD"; exit 1; }
CAP=$(ssh -n gpu03 "docker logs deepseek 2>&1 | grep -oE 'KV capped on both nodes before the carve at [0-9]+' | head -1 | grep -oE '[0-9]+$'")
[ "${CAP:-0}" -ge "$MINCAP" ] || { echo "KV cap ${CAP:-none} < $MINCAP: no cells"; exit 1; }
ssh -n gpu03 "cd ~/gpu/ds41/tp8/p3kit2p2/kit && ${REFA1:+REFA1=$REFA1 }./mx4-qcell2.sh $RUN $(printf "'%s' " "$@")" 2>&1 | grep -E "QCELL (mb|cold|experts c|identity|loadid|u1)" | cut -c20-340
ssh -n gpu03 "cd $R && DLANES=2 python3 -I ~/gpu/ds41/tp8/p3kit2p2/kit/steps.py . 2>&1 | grep -E 'c16|c32|c1-' | cut -c1-200"
for h in gpu03:deepseek gpu03:deepseek-fol; do ssh -n ${h%%:*} "docker logs ${h#*:} 2>&1 | grep -E 'expert prefetch (on|window|resting)|RADIANCE_DS41_XP=1' | tail -6 | cut -c1-230"; done
date '+%H:%M:%S'
