#!/usr/bin/env python3
# gaps.py STAMPS_CSV CLUSTER [PPST]: the card-0 idle gaps of one cluster's middle half by size, with what is around them, and
# (leader) the host stage stamps that overlap each long gap (same clock if the device stamps are CLOCK_MONOTONIC based).
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lanetl
cl = lanetl.clusters(sys.argv[1])[int(sys.argv[2])]
t0, t1 = cl[0]["s"], cl[-1]["e"]; q0, q1 = t0 + (t1 - t0) // 4, t1 - (t1 - t0) // 4
ps = [d for d in cl if d["s"] >= q0 and d["e"] <= q1]
G = []
pe = None
for i, d in enumerate(ps):
    if pe is not None: G.append((d["s"] - pe, i))
    pe = max(pe or 0, d["e"])
W = q1 - q0
for lo, hi in ((0, 0.5e6), (0.5e6, 2e6), (2e6, 5e6), (5e6, 20e6), (20e6, 1e12)):
    g = [x for x, _ in G if lo <= x < hi]
    print("gap %5.1f-%5.1f ms: n %4d, sum %7.1f ms = %4.1f %% of the window" % (lo / 1e6, min(hi, 1e9) / 1e6, len(g), sum(g) / 1e6, 100.0 * sum(g) / W))
pp = []
if len(sys.argv) > 3:
    for l in open(sys.argv[3]):
        w = l.split()
        if len(w) == 5: pp.append((w[0], int(w[1]), int(w[2]), int(w[3]), int(w[4])))
big = sorted(G, reverse=True)[:6]
for g, i in sorted(big, key=lambda x: x[1]):
    a, b = ps[i - 1], ps[i]
    s = "gap %.1f ms between %s (ends %.1f) and %s" % (g / 1e6, a["kind"], (a["e"] - q0) / 1e6, b["kind"])
    if pp:
        ov = [x for x in pp if x[4] > a["e"] and x[3] < b["s"]]
        s += " | host stamps inside: " + ", ".join("%s l%d s%d %.1f-%.1f" % (x[0], x[1], x[2], (x[3] - q0) / 1e6, (x[4] - q0) / 1e6) for x in ov[:6])
    print(s)
if pp:
    inwin = [x for x in pp if q0 <= x[3] <= q1]
    import statistics as st
    for k in ("head", "tail"):
        v = [(x[4] - x[3]) / 1e6 for x in inwin if x[0] == k]
        if v: print("host %s stamps in the window: n %d, p50 %.2f ms, mean %.2f ms" % (k, len(v), st.median(v), sum(v) / len(v)))
    # host time between one lane step's head start and the same lane's tail start = X1 + follower + X2 + waits as the host sees it
    hd = {(x[1], x[2]): x for x in inwin if x[0] == "head"}; tl = {(x[1], x[2]): x for x in inwin if x[0] == "tail"}
    rt = [(tl[k][3] - hd[k][4]) / 1e6 for k in hd if k in tl]
    if rt: print("host: a lane step's head end -> its tail start (X1 + follower + X2 + waits): n %d, p50 %.2f ms, mean %.2f" % (len(rt), st.median(rt), sum(rt) / len(rt)))
    # the tail's host stamp t0 = X2 taken; device tail start after it
