#!/bin/bash
# resume43.sh (MXFP4 TP8 agent 2): START 43 mx43-merge was launched by the kit at 16:54:45 although its chain was stopped; run its planned cells
# (next41.sh's list) with mxwait.sh, then END it -- the same steps mxchain.sh does after the launch.
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=mx43-merge
C=('sw:hb:{"place_hb":960}' c1:1:w0 c32:1:a c16:1:a 'sw:mg2:{"pp_merge":2}' c32:1:m2 c16:1:m2 gs:a1x loadid32:M2 'sw:mg1:{"pp_merge":1}' c32:1:m1 c16:1:m1
   'sw:mg0:{"pp_merge":0}' c16:1:b c32:1:b cold64000:a1 cold130000:a1)
REFA1=/home/mikoskinen/gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx15-a8v2/id/a1.jsonl bash $S/mxwait.sh $RUN "${C[@]}"; rc=$?
ssh -n gpu02 "docker logs deepseek 2>&1 | grep -E 'KV token cap|merge so far|pp_merge' | head -4 | cut -c1-220"
ssh -n gpu02 "touch gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/cmd/END"
until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/DONE ]"; do sleep 5; done
echo "$RUN ended rc $rc $(date +%H:%M:%S)"
