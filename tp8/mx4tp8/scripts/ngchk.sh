#!/bin/bash
# ngchk.sh RUN (MXFP4 TP8 agent 27.11. 05:3x; COORDINATOR 04:54): ONE start of milestone 2's form, logged + stamped (scripts/mxfv.sh on
# radiance-local:ds41-devpf-94f82828-mxf, {571}, XO 8, D3=1, span) with gpu02's /dev/shm/ds41ng MOVED ASIDE (not deleted) so the leader
# REBUILDS its n-gram / Engram tables; vmstat compact / thp counters before and after on both nodes; the leader's smaps_rollup mid-run.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${1:?RUN}; O=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/ngchk-$RUN; mkdir -p $O
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
for h in gpu02 gpu03; do ssh -n $h "grep -E 'compact_stall|compact_fail|thp_fault_fallback|thp_fault_alloc|thp_collapse_alloc ' /proc/vmstat; grep -E 'MemAvailable|ShmemHugePages|AnonHugePages' /proc/meminfo" > $O/vmstat-$h-before.txt; done
ssh -n gpu02 "[ -d /dev/shm/ds41ng ] && mv /dev/shm/ds41ng /dev/shm/ds41ng.pre-$RUN && echo moved" > $O/move.txt 2>&1
ssh -n gpu02 "grep MemAvailable /proc/meminfo" >> $O/move.txt
( until ssh -n gpu02 "grep -q 'QCELL cold 130000 V1' gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/run.log" 2>/dev/null; do sleep 10; done
  ssh -n gpu02 'p=$(pgrep -x radiance | head -1); cat /proc/$p/smaps_rollup; grep MemAvailable /proc/meminfo' > $O/smaps-gpu02.txt 2>&1
  ssh -n gpu03 'p=$(pgrep -x radiance | head -1); cat /proc/$p/smaps_rollup' > $O/smaps-gpu03.txt 2>&1 ) &
SIMG=radiance-local:ds41-devpf-94f82828-mxf PRBX=571 EXTRA_SW='"ds41_bi":70' LEADX="RADIANCE_SCHED_SPAN_MIN=8192" RUN=$RUN bash $S/mxfv.sh $RUN
wait
for h in gpu02 gpu03; do ssh -n $h "grep -E 'compact_stall|compact_fail|thp_fault_fallback|thp_fault_alloc|thp_collapse_alloc ' /proc/vmstat; grep -E 'MemAvailable|ShmemHugePages|AnonHugePages' /proc/meminfo" > $O/vmstat-$h-after.txt; done
echo "ngchk $RUN done $(date +%H:%M:%S)"
