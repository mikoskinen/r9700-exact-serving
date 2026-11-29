#!/usr/bin/env python3
"""clkwin.py RUNDIR CELL (MXFP4 TP8 agent 2): per card, mean power W / sclk MHz / junction C over the CELL's mb window (temps.csv, marks.jsonl)."""
import sys, json, csv, collections
D, CELL = sys.argv[1], sys.argv[2]
w = {}
for l in open(D + "/marks.jsonl"):
    m = json.loads(l)
    if m.get("section") == "mb" and m.get("name") == CELL: w[m["ev"]] = m["t"]
S = collections.defaultdict(list)
for r in csv.DictReader(open(D + "/temps.csv")):
    t = float(r["epoch"])
    if w["start"] <= t <= w["end"]: S[r["pci"]].append((float(r["power_w"]), float(r["sclk_mhz"]), float(r["junction_c"])))
for k, v in sorted(S.items()):
    n = len(v); print("%s %s: %d samples, power %.0f W, sclk %.0f MHz, junction %.0f C" % (CELL, k, n, sum(x[0] for x in v) / n, sum(x[1] for x in v) / n, sum(x[2] for x in v) / n))
