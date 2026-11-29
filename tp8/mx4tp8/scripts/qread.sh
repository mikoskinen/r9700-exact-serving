#!/bin/bash
# qread.sh NAME [OUT] (workstation, 26.11. MXFP4 TP8): read a running (or ended) mx4 pair start's quick cells: both nodes' engine logs
# (live: docker logs -t to the run dirs; ended: the kept .gz), then kit/ladderread.py per arm (PF_OPS body by op group, ms a 1k rows,
# both nodes; marks = mx4-qcell's 'ladder cold-LABEL-DEPTH' windows), steps.py (full-row decode lane steps per mb cell, DLANES 2), and the
# run.log QCELL / experts lines.
N=${1:?NAME}; OUT=${2:-/home/mikoskinen/gpu/ds41/tp8/mx4tp8/read-$N.txt}
R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$N; K=/home/mikoskinen/gpu/ds41/tp8/loop/kit
ssh -n gpu02 "cd $R && if [ ! -e DONE ] && docker ps -q -f name=^/deepseek$ | grep -q .; then docker logs -t deepseek 2>&1 | gzip -1 > live-lead.log.gz; else cp engine-deepseek-p1.log.gz live-lead.log.gz 2>/dev/null; fi"
ssh -n gpu03 "cd $R-f && if [ ! -e DONE ] && docker ps -q -f name=^/deepseek-fol$ | grep -q .; then docker logs -t deepseek-fol 2>&1 | gzip -1 > live-fol.log.gz; else cp engine-deepseek-fol-p1.log.gz live-fol.log.gz 2>/dev/null; fi"
{ echo "== $N $(date '+%F %T')"; grep -E "QCELL (mb|cold|1u|experts|sw|identity|gs|loadid)" <(ssh -n gpu02 "cat $R/run.log") | cut -c1-600
  echo "== ladderread"; timeout 900 python3 -I $K/ladderread.py gpu02:$R/live-lead.log.gz gpu03:$R-f/live-fol.log.gz gpu02:$R/cold.jsonl marks=gpu02:$R/marks.jsonl 2>&1 | grep -vE "^  (in|n |c |m |o ) " | head -150
  echo "== steps"; ssh -n gpu02 "cd $R && DLANES=2 python3 -I ~/gpu/ds41/tp8-s4/kit/steps.py . 2>&1 | tail -30"; } > $OUT 2>&1
echo "$OUT: $(wc -l < $OUT) lines"
