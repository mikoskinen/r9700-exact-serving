#!/bin/bash
# fsarun.sh RUN (MXFP4 TP8 agent 27.11. 19:0x; owner 'aja vaan lainamuistijuttu', coordinator 18:55 / 19:0x): DECODE's FSA read = READY
# 17:53's command verbatim (fspml-fbf02259, xc-fsa.txt 48256ceb) on my p15cut-a kit (frozen copy), with a FAULT WATCH on both nodes for
# the whole start: the kernel log (journalctl -k -f) and both engines' container logs; an amdgpu / GPU memory fault line = stop the start
# at once (cmd/END + docker stop both nodes), no retry, remove both nodes' n-gram tables, write the line + the cell to COORD.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${1:?RUN}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN
O=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/fsa-$RUN.watch; : > $O
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
grep -E "^[0-9:]+ DECODE.*FSA GO" /home/mikoskinen/gpu/ds41/tp8/loop/COORD.md > /dev/null && echo "$(date +%H:%M:%S) a 'DECODE FSA GO' line exists: check it against READY 17:53 before this start (running READY 17:53 verbatim)" >> $O
PAT='amdgpu.*(fault|GCVM|VM_L2|timeout|reset)|[Mm]emory access fault|GPU memory fault|HSA_STATUS_ERROR|page fault.*kfd|hardware error'
for n in gpu02 gpu03; do
  ( ssh -n $n "journalctl -k -f -n 0 --no-pager" 2>/dev/null | grep --line-buffered -iE "$PAT" | while read -r l; do echo "$(date +%H:%M:%S) $n KERNEL: $l" >> $O; done ) &
done
WP=$(jobs -p)
XCF="$(cat $S/xc-fsa-f.txt)"
SIMG=radiance-local:ds41-dev-fspml-fbf02259 D3=2 XOS=0 BOTHX="R4D_MXF_PAD4K=0 RADIANCE_DEBUG_MISS_LOG=/tmp/miss.log RADIANCE_NGRAM_ORPHAN=2 RADIANCE_FAULT_MARKS=1" \
  XC="$XCF" RUN=$RUN nohup bash $S/p15cut-a-f.sh $RUN 10,31 > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/fsa-$RUN.out 2>&1 &
KP=$!
# container-log watch once the containers exist
( until ssh -n gpu02 "docker inspect deepseek >/dev/null 2>&1" && ssh -n gpu03 "docker inspect deepseek-fol >/dev/null 2>&1"; do sleep 5; done
  for h in gpu02:deepseek gpu03:deepseek-fol; do ( ssh -n ${h%%:*} "docker logs -f --since 1s ${h#*:}" 2>&1 | grep --line-buffered -E "$PAT" | while read -r l; do echo "$(date +%H:%M:%S) ${h%%:*} ENGINE: $l" >> $O; done ) & done; wait ) &
CW=$!
while kill -0 $KP 2>/dev/null; do
  if grep -qE "KERNEL|ENGINE" $O; then
    CELL=$(ssh -n gpu02 "tail -1 $R/run.log" | cut -c1-160)
    echo "$(date +%H:%M:%S) FAULT seen -> stopping; last run.log line: $CELL" >> $O
    ssh -n gpu02 "mkdir -p $R/cmd; touch $R/cmd/END; docker stop -t 10 deepseek >/dev/null 2>&1"; ssh -n gpu03 "docker stop -t 10 deepseek-fol >/dev/null 2>&1"
    for p in $(pgrep -f "mx4-qcell2.sh $RUN"); do :; done
    sleep 20; for n in gpu02 gpu03; do ssh -n $n 'rm -f /dev/shm/ds41ng/ngram-*.tab /dev/shm/ds41ng/ngram-*.tab.lock'; done
    echo "$(date +%H:%M) MXFP4 TP8 -- DeepSeek: **FSA READ $RUN STOPPED ON A FAULT LINE** (no retry): $(grep -E 'KERNEL|ENGINE' $O | head -2 | cut -c1-300 | tr '\n' ' ') -- last cell line: $CELL; both nodes' n-gram tables removed." >> /home/mikoskinen/gpu/ds41/tp8/loop/COORD.md
    break
  fi
  sleep 5
done
wait $KP 2>/dev/null
kill $WP $CW 2>/dev/null; pkill -P $$ 2>/dev/null
echo "$(date +%H:%M:%S) fsarun $RUN ended" >> $O
