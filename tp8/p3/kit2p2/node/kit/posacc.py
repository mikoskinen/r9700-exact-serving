#!/usr/bin/env python3
# posacc.py RUN_DIR (gpu02; TEST side round 8, TESTQUEUE 3b): per mb cell, draft acceptance by position from /stats before / after the
# cell window (mb/<cell>-st-w0.json, -st-w1.json: draft_positions reached / accepted, cumulative) -> rate at positions 1..3 in the window.
import json, sys, os, glob
d = sys.argv[1]
for w0 in sorted(glob.glob(os.path.join(d, "mb", "*-st-w0.json"))):
    cell = os.path.basename(w0)[:-len("-st-w0.json")]
    w1 = w0[:-len("w0.json")] + "w1.json"
    if not os.path.exists(w1): continue
    a = json.load(open(w0)).get("draft_positions") or []; b = json.load(open(w1)).get("draft_positions") or []
    out = []
    for i in range(min(3, len(b))):
        r0 = a[i]["reached"] if i < len(a) else 0; c0 = a[i]["accepted"] if i < len(a) else 0
        r = b[i]["reached"] - r0; c = b[i]["accepted"] - c0
        out.append("p%d %s (%d / %d)" % (i + 1, ("%.3f" % (c / r)) if r else "-", c, r))
    print("POSACC %s: %s" % (cell, "; ".join(out)))
