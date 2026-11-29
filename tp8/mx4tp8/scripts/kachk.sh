#!/bin/bash
# kachk.sh RUN NODE (MXFP4 TP8 agent 27.11. 11:2x; coordinator 11:10): chkd.sh (milestone 2's form unlogged, CHECK cells) with the old SMU
# poller (keepawake.py --interval-ms 5 --node gpu_metrics) running on NODE for the whole start: gpu02 = its cmdline (--cards all = the
# four pair cards); gpu03 = the pair's four cards only (unique_ids of c4 / 9d / 48 / 03; the owner's four switch cards are never read).
RUN=${1:?RUN}; N=${2:?NODE}; S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
if [ $N = gpu02 ]; then CMD=$(ssh -n gpu02 'cat ~/gpu/ds41/exl3-test/runs/keepawake.cmdline'); else
  U=$(ssh -n gpu03 'for b in c4:00 9d:00 48:00 03:00; do cat /sys/bus/pci/devices/0000:$b.0/unique_id; done' | tr '\n' ',' | sed 's/,$//')
  CMD="python3 -I /home/mikoskinen/gpu/ds41/exl3-test/queue-ar/tools/keepawake.py --interval-ms 5 --node gpu_metrics --cards $U --log /home/mikoskinen/gpu/watch/keepawake-$RUN.log --report-s 60"; fi
ssh -n $N "nohup $CMD > ~/gpu/watch/keepawake-$RUN.out 2>&1 & echo \$! > ~/gpu/watch/keepawake-$RUN.pid"
sleep 2; echo "$(date +%H:%M:%S) poller on $N: pid $(ssh -n $N "cat ~/gpu/watch/keepawake-$RUN.pid"): $(ssh -n $N "head -1 ~/gpu/watch/keepawake-$RUN.out" | cut -c1-160)"
unset PREV; bash $S/chkd.sh $RUN; rc=$?
ssh -n $N "kill \$(cat ~/gpu/watch/keepawake-$RUN.pid) 2>/dev/null; sleep 1; tail -3 ~/gpu/watch/keepawake-$RUN.out | cut -c1-200"
echo "$RUN kachk ended rc $rc $(date +%H:%M:%S)"
