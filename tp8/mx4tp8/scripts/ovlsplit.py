#!/usr/bin/env python3
"""ovlsplit.py RUNDIR CELL TAPE (MXFP4 TP8 agent 2): for each complete pass of TAPE in CELL's burst (card-0 stamps), its wall / idle and how much of
its wall other passes' kernels overlap (by the other pass's tape: kernel count class), then idle p50 for passes with / without overlap."""
import sys, os, glob, json, csv, collections, statistics as st
D, CELL, T = sys.argv[1], sys.argv[2], int(sys.argv[3])
cs = sorted(glob.glob(D + "/ctmp-*/radiance-stamps-*.csv"), key=os.path.getsize); lcsv = cs[-1]
cellw = []
for l in open(D + "/marks.jsonl"):
    m = json.loads(l)
    if m.get("section") != "mb": continue
    if m.get("ev") == "start": cellw.append([m.get("name"), m["t"], None])
    elif m.get("ev") == "end":
        for c in reversed(cellw):
            if c[0] == m.get("name") and c[2] is None: c[2] = m["t"]; break
rows = []
for r in csv.reader(open(lcsv)):
    if len(r) < 10 or not r[6].isdigit(): continue
    rows.append((int(r[6]), int(r[7]), int(r[0]), sys.intern(r[3]), int(r[9])))
rows.sort()
bursts = []; b0 = rows[0][0]; last = rows[0][1]; i0 = 0
for i, x in enumerate(rows):
    if x[0] - last > 2e9: bursts.append((b0, last, i0, i)); b0 = x[0]; i0 = i
    last = max(last, x[1])
bursts.append((b0, last, i0, len(rows)))
bi = 0; j = None
for c in cellw:
    if c[2] is None: continue
    cand = [(abs((bursts[q][1] - bursts[q][0]) / 1e9 - (c[2] - c[1])), q) for q in range(bi, len(bursts))]
    _, q = min(cand); bi = q + 1
    if c[0] == CELL: j = q; break
A, B, i0, i1 = bursts[j]; a, b = A + 0.1 * (B - A), B - 0.1 * (B - A)
P = collections.defaultdict(list)
for s, e, p, k, t in rows[i0:i1]:
    if a - 1e9 <= s <= b + 1e9: P[p].append((s, e, k, t))
tapeof = {p: (R[0][3], len(R)) for p, R in P.items()}
X = [(p, sorted(R)) for p, R in P.items() if R[0][3] == T and a <= R[0][0] <= b]
n = collections.Counter(len(R) for _, R in X).most_common(1)[0][0]; X = [(p, R) for p, R in X if len(R) == n]
others = sorted((s, e, p) for p, R in P.items() for s, e, _, _ in R)
import bisect
starts = [o[0] for o in others]
res = []
for p, R in X:
    s0, e0 = R[0][0], max(e for _, e, _, _ in R)
    hi = s0; idle = 0
    for s, e, _, _ in R: idle += max(0, s - hi); hi = max(hi, e)
    ov = collections.Counter()
    for s, e, q in others[bisect.bisect_left(starts, s0 - 5e6):bisect.bisect_right(starts, e0)]:
        if q == p: continue
        o = min(e, e0) - max(s, s0)
        if o > 0: ov[tapeof[q]] += o
    res.append((e0 - s0, idle, sum(ov.values()), ov))
w = [r[0] for r in res]; idl = [r[1] for r in res]
withov = [r for r in res if r[2] > 0.05 * r[0]]; noov = [r for r in res if r[2] <= 0.05 * r[0]]
print("TAPE %d %s: %d passes, wall p50 %.1f ms, idle p50 %.2f ms; overlapped (> 5 %% of wall by other passes' kernels) %d: idle p50 %.2f ms, wall p50 %.1f; not %d: idle p50 %s, wall p50 %s"
      % (T, CELL, len(res), st.median(w) / 1e6, st.median(idl) / 1e6, len(withov), st.median([r[1] for r in withov]) / 1e6 if withov else 0, st.median([r[0] for r in withov]) / 1e6 if withov else 0,
         len(noov), "%.2f" % (st.median([r[1] for r in noov]) / 1e6) if noov else "-", "%.1f" % (st.median([r[0] for r in noov]) / 1e6) if noov else "-"))
tot = collections.Counter()
for r in res: tot.update(r[3])
print("  overlapping passes by (tape, kernels): " + ", ".join("%s: %.1f ms a pass" % (k, v / len(res) / 1e6) for k, v in tot.most_common(6)))
