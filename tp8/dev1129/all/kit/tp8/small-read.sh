#!/bin/bash
# small-read.sh NAME (track small 29.11.; read-only on gpu03) -- what the TP8 run must show, from the owner's harness files of tp8loop/NAME:
#   the start: HEALTHY, the budget line (t8Z2: experts 23.40 GiB 94 %), the switch POST (the TP8 file: HTTP 200 wanted), the plugin's lines
#     'DSpark lever SD: the sampled full-vocabulary walk declared ... over 8 rank(s)' and 'lever DQR ... NOT declared: a rank's heads are not
#     a multiple of 16', the core's 'MTP coupled LIVE' / 'DFlash coupled LIVE' (ARM S), no 'cannot couple', 0 '^E ' lines;
#   identity.txt: a1 (vs itself), loadid32-l32, a1b, a1s, loadid32-l32s -> each '0 of 20 answers differ' (rule B: deterministic +
#     batch-invariant vs the run's own TP8 a1; a1s / l32s under draft_sample 1 = SD's 8-rank step issued, IDENTICAL by construction);
#   the cells: c1 / c8 / c32 tok/s and ms a decode step vs t8Z3 (TP8, no speculation: c1 76.7-87.1, c8 240.3, c32 350.0 tok/s; cold 130k
#     45.36 s ttft) and the pair (handover 4: c1 195, c8 461, c16 632, c32 676).
NAME=${1:?NAME}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$NAME
ssh -n gpu03 "cd $R 2>/dev/null || { echo 'no run dir $R'; exit 1; }
echo '== run.log'; grep -E 'START|HEALTHY|budget:|POST of|per-switch|switches.sh|check answer|SWAPPLY|QCELL (mb|cold|gs|loadid|identity|sw|cells)|VIRHE|STOP|END|DONE' run.log | cut -c1-700
echo '== identity.txt'; cat identity.txt 2>/dev/null | cut -c1-400
echo '== engine lines'; ( zcat engine-deepseek-p1.log.gz 2>/dev/null || docker logs deepseek 2>&1 ) | grep -E 'lever SD|lever DQR|coupled LIVE|cannot couple|^E |query pass of step|refused op' | sort | uniq -c | sort -rn | head -20 | cut -c1-400
echo '== switches refused'; cat switches-refused-p1.json 2>/dev/null | head -c 1500; echo"
