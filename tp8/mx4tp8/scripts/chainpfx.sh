#!/bin/bash
# chainpfx.sh RUN PREV "ENV ASSIGNMENTS" (MXFP4 TP8 agent 26.11.): after PREV's DONE, start RUN (mxchain, KEEP=1, quick cells, stamped),
# then the pfx32 32-stream ~100k shared-prefix cell + its /stats delta + KVRAM / KSL lines, then END. The 32-session decider (coordinator 15:0x).
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts; RUN=${1:?RUN}; PREV=${2:?PREV}; ENVS=${3:?ENV}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN
C=('sw:hb:{"place_hb":960}' c1:1:w0 cold64000:a1 cold130000:a1 c1:1:a c16:1:a c32:1:a cold64000:a2 c16:1:b)
KEEP=1 PREV=$PREV bash $S/mxchain.sh $RUN "$ENVS" "${C[@]}" &
CH=$!
until ssh -n gpu02 "grep -qE 'QCELL experts c16-b' ~/$R/run.log 2>/dev/null || [ -e ~/$R/DONE ]"; do sleep 15; done
sleep 30
ssh -n gpu02 "[ -e ~/$R/DONE ] || { cd ~/gpu/ds41 && echo \"\$(date '+%F %T') QCELL pfx32 start\" >> ~/$R/run.log && timeout 2400 python3 -I ~/gpu/ds41/tp8-s4/kit/pfx32.py ~/$R/pfx32 --prefixes 8 --streams 32 --depth 100000 --gen 256 > ~/$R/pfx32.txt 2>&1; tail -1 ~/$R/pfx32.txt; python3 -I ~/gpu/ds41/tp8-s4/kit/mx4-expstat.py ~/$R/pfx32/st-w0.json ~/$R/pfx32/st-w1.json 2>&1 | tail -1; docker logs deepseek 2>&1 | grep -E 'kvram|KSL|lend' | tail -4 | cut -c1-260; }"
ssh -n gpu02 "touch ~/$R/cmd/END"
wait $CH
