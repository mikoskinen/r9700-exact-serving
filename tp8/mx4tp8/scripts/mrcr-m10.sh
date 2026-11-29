#!/bin/bash
# mrcr-m10.sh RUN (MXFP4 TP8 agent 28.11. 07:3x; coordinator 07:07, owner 07:2x): ONE MRCR quality start on the kept form = agx-m10.sh with
# kept form: KIT (a frozen m9c kit: m9c-f.sh or m9c-xpz-f.sh) with its start env (SIMG / ARS / HRL / PRBX from the caller) and SHORT cells
# AIPERF_HTTP_KEEPALIVE_TIMEOUT=300, DATASET=full, run-agentx.sh URL deepseek-v4.1-flash ds41 32 20 OUT); then cmd/END.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${1:?RUN}; KIT=${KIT:?KIT}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN
O=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/mrcr-$RUN.log; LP=${LP:-18197}; U=http://127.0.0.1:$LP
say() { echo "$(date '+%F %T') $*" | tee -a $O; }
sed -E '/^C=\(/,/loadid32:U\)$/c\C=('"'"'sw:hb:{"place_hb":960}'"'"' c1:1:w0 "sw:kept:$KB7" "sw:dr:$DR7" gs:a1x)' $S/$KIT > $S/agxkit-$RUN.sh
grep -q 'gs:a1x)' $S/agxkit-$RUN.sh || { say "cells not replaced"; exit 1; }
[ "${DRYRUN:-0}" = 1 ] && { DRYRUN=1 bash $S/agxkit-$RUN.sh $RUN; exit 0; }
say "start $RUN on $KIT (SIMG $SIMG)"
KEEP=1 RUN=$RUN nohup bash $S/agxkit-$RUN.sh $RUN > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/agxkit-$RUN.out 2>&1 &
until ssh -n gpu02 "grep -q 'QCELL identity a1x' $R/run.log 2>/dev/null"; do sleep 15
  ssh -n gpu02 "test -e $R/DONE" && { say "$RUN ended before a1x"; exit 1; }; done
say "$(ssh -n gpu02 "grep 'QCELL identity a1x' $R/run.log | cut -c12-120")"
ssh -n gpu02 "grep -q 'QCELL identity a1x: IDENTICAL: 20 of 20' $R/run.log" || { say "a1x not 20 / 20: no harness"; ssh -n gpu02 "touch $R/cmd/END"; exit 1; }
until ssh -n gpu02 "grep -qE 'HOLD' $R/run.log"; do sleep 10; ssh -n gpu02 "test -e $R/DONE" && { say "ended before HOLD"; exit 1; }; done
ssh -N -o ExitOnForwardFailure=yes -L $LP:127.0.0.1:8090 gpu02 & TP=$!; sleep 3
kill -0 $TP 2>/dev/null || { say "tunnel $LP failed"; ssh -n gpu02 "touch $R/cmd/END"; exit 1; }
say "fn4 in force: $(curl -s -m 10 $U/admin/fn4 | head -c 600)"
curl -s -m 60 -o /dev/null -X POST -d '' $U/reset_prefix_cache
say "MRCR arms 1 2 (run-arms.sh: 8-needle 50 samples, 4 workers, prefix reset before each arm; 1 = thinking off 0.7 / 0.8 / top_k 20 / 8192; 2 = thinking on, template-default effort, 1.0 / 1.0, 65536)"
bash /home/mikoskinen/gpu/eval/ds41-1117-mx4/run-arms.sh $U q-mrcr-${MRP:-$RUN} "${ARMS:-1 2}" > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/mrcr-$RUN.arms.out 2>&1; rc=$?
say "arms exit $rc: $(tail -3 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/mrcr-$RUN.arms.out | tr '\n' ' ' | cut -c1-600)"
kill $TP 2>/dev/null; ssh -n gpu02 "touch $R/cmd/END"; until ssh -n gpu02 "[ -e $R/DONE ]"; do sleep 5; done
say "$RUN ended"
