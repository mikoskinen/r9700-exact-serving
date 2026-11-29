#!/bin/bash
# agx-m10.sh RUN (MXFP4 TP8 agent 28.11. 07:xx; coordinator 07:05, owner 'voisi ainakin sen agentx 32 ajaa'): ONE AgentX c32 start on the
# kept form: KIT (a frozen m9c kit: m9c-f.sh or m9c-xpz-f.sh) with its start env (SIMG / ARS / HRL / PRBX from the caller) and SHORT cells
# (sw hb, c1, kept, dr, a1x = exactness before the harness), KEEP=1 so the server holds; then lq350-sta's harness word for word
# (kit/agxstk.sh: tunnel to gpu02:8090, reset_prefix_cache, EXTRA_INPUTS thinking true + reasoning_effort high, WARMUP_PER_LANE=1,
# AIPERF_HTTP_KEEPALIVE_TIMEOUT=300, DATASET=full, run-agentx.sh URL deepseek-v4.1-flash ds41 32 20 OUT); then cmd/END.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${1:?RUN}; KIT=${KIT:?KIT}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN
O=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/agx-$RUN.log; LP=${LP:-18196}; U=http://127.0.0.1:$LP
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
ssh -n gpu02 "python3 -c 'import json,time; print(json.dumps({\"section\": \"mb\", \"name\": \"agx-c32\", \"ev\": \"start\", \"t\": time.time()}))' >> $R/marks.jsonl"
say "harness c32 20 min"
( cd $HOME/gpu/agentx && EXTRA_INPUTS='{"chat_template_kwargs":{"thinking":true,"reasoning_effort":"high"}}' WARMUP_PER_LANE=1 AIPERF_HTTP_KEEPALIVE_TIMEOUT=300 \
  DATASET=full ./run-agentx.sh $U deepseek-v4.1-flash ds41 32 20 $HOME/gpu/agentx/runs/$RUN > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/agx-$RUN.harness.out 2>&1 ); rc=$?
ssh -n gpu02 "python3 -c 'import json,time; print(json.dumps({\"section\": \"mb\", \"name\": \"agx-c32\", \"ev\": \"end\", \"t\": time.time()}))' >> $R/marks.jsonl"
say "harness exit $rc: $(tail -3 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/agx-$RUN.harness.out | tr '\n' ' ' | cut -c1-600)"
kill $TP 2>/dev/null; ssh -n gpu02 "touch $R/cmd/END"; until ssh -n gpu02 "[ -e $R/DONE ]"; do sleep 5; done
say "$RUN ended"
