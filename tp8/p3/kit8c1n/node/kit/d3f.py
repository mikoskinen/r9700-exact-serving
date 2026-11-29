#!/usr/bin/env python3
# d3f.py STAMPS_CSV [GAP_S] (TEST side 18.11. round 5, audit D3): one node's AQL stamps -> passes (f42load.passes), clusters separated
# by idle gaps > GAP_S (default 3 s) = the run's cells in order; per cluster (middle 80 %): passes, card time a pass (end - start - recv
# spin) p50 / p90, recv spin p50, busy share of the span. No clock alignment needed: cells are separated by the kit's cool-downs.
import csv, collections, sys, statistics as st
path = sys.argv[1]; gap = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
P = collections.defaultdict(lambda: [None, None, 0, 0])
for r in csv.reader(open(path)):
    if not r[6].isdigit(): continue
    s, e = int(r[6]), int(r[7]); p = P[int(r[0])]
    p[0] = s if p[0] is None else min(p[0], s); p[1] = e if p[1] is None else max(p[1], e)
    if "stage_recv" in r[3]: p[2] += e - s
    p[3] += 1
L = sorted(P.values(), key=lambda x: x[0])
cl = [[L[0]]]
for a, b in zip(L, L[1:]):
    if b[0] - a[1] > gap * 1e9: cl.append([])
    cl[-1].append(b)
pc = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))]
for i, c in enumerate(cl):
    t0, t1 = c[0][0], max(x[1] for x in c); span = t1 - t0
    a, b = t0 + 0.1 * span, t1 - 0.1 * span
    w = [x for x in c if x[0] >= a and x[1] <= b]
    if len(w) < 20: print("CLUSTER %d: %.1f s, %d passes (too few in the middle)" % (i, span / 1e9, len(c))); continue
    ct = [(x[1] - x[0] - x[2]) / 1e6 for x in w]; rv = [x[2] / 1e6 for x in w]; busy = sum(ct) / ((b - a) / 1e6)
    print("CLUSTER %d: start %.3f s span %.1f s, %d passes; middle 80 %%: %d passes, card time a pass p50 %.3f / p90 %.3f ms, recv spin p50 %.3f ms, kernels a pass p50 %d, card busy (no spin) %.1f %%" % (
        i, t0 / 1e9, span / 1e9, len(c), len(w), pc(ct, .5), pc(ct, .9), pc(rv, .5), pc([x[3] for x in w], .5), 100 * busy))
