#!/usr/bin/env python3
# mrcr-report-tp8.py RUN (MXFP4 TP8 agent 28.11.): ~/gpu/eval/ds41-1117-mx4/report.py's tables with the tp8 final-milestone arms added
# (labels q-mrcr-RUN-1 = thinking off, q-mrcr-RUN-2 = thinking on) and the pairs the coordinator asked for: arm 1 vs q-mrcr-mx4tp2-1, arm 2 vs EXL3 arm C.
import sys
sys.path.insert(0, "/home/mikoskinen/gpu/eval/ds41-1117-mx4")
import report as r
run = sys.argv[1]
r.RUNS = [("T1", f"q-mrcr-{run}-1", "MXFP4 tp8 final milestone: off, 0.7 / 0.8 / top_k 20, 8,192"),
          ("T2", f"q-mrcr-{run}-2", "MXFP4 tp8 final milestone: on, effort 75 (default), 1.0 / 1.0, 65,536")] + r.RUNS
r.PAIRS = [("T1", "M1t2"), ("T1", "L"), ("T1", "F1"), ("T2", "C"), ("T2", "F3"), ("T2", "F3b"), ("T2", "T1")]
r.main()
