#!/usr/bin/env python3
# byop3.py STAMPS.csv MARKS.jsonl REGEX CELL... : per mb cell (middle 80 %), card kernels whose name matches REGEX (group 1 = the short name):
# calls and p50 / mean us a call. OFF = wall - CLOCK_MONOTONIC of THIS node (run it ON the node that wrote the stamps).
import csv, json, re, sys, time, statistics as st, collections
off = time.time() - time.monotonic()
csvf, marks, rx, cells = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
W = {}
for l in open(marks):
    m = json.loads(l)
    if m.get("section") == "mb" and m["name"] in cells: W.setdefault(m["name"], {})[m["ev"]] = m["t"]
win = {}
for c, w in W.items():
    a, b = w["start"], w["end"]; a, b = a + 0.1 * (b - a), b - 0.1 * (b - a)
    win[c] = (int((a - off) * 1e9), int((b - off) * 1e9))
pat = re.compile(rx)
D = {c: collections.defaultdict(list) for c in win}
lo = min(v[0] for v in win.values()); hi = max(v[1] for v in win.values())
with open(csvf) as f:
    for r in csv.reader(f):
        if len(r) < 10 or not r[6].isdigit(): continue
        s = int(r[6])
        if s < lo or s > hi: continue
        m = pat.search(r[3])
        if not m: continue
        k = m.group(1)
        for c, (A, B) in win.items():
            if A <= s <= B: D[c][k].append((int(r[7]) - s) / 1000.0)
for c in cells:
    if c not in D: continue
    print(c, " | ".join("%s %d calls p50 %.2f mean %.2f us" % (k, len(v), st.median(v), st.mean(v)) for k, v in sorted(D[c].items())))
