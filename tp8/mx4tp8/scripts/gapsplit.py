#!/usr/bin/env python3
"""gapsplit.py RUNDIR CELL TAPE[,TAPE] (MXFP4 TP8 agent 2): for complete passes of the given tapes inside the CELL's mb burst (st2trunk.py's
matching rule, card-0 stamps), the idle gap BEFORE each kernel position (start - max end of the earlier kernels of the pass), p50 over passes;
prints per tape the total p50 idle and the top positions with the kernel before / after and their p50 durations. Output as JSON lines too."""
import sys, os, glob, json, csv, collections, statistics as st, re
D, CELL, TAPES = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
GAP = 2.0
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
    rows.append((int(r[6]), int(r[7]), int(r[0]), int(r[1]), sys.intern(r[3]), int(r[9])))
rows.sort()
bursts = []; b0 = rows[0][0]; last = rows[0][1]; i0 = 0
for i, x in enumerate(rows):
    if x[0] - last > GAP * 1e9: bursts.append((b0, last, i0, i)); b0 = x[0]; i0 = i
    last = max(last, x[1])
bursts.append((b0, last, i0, len(rows)))
def short(k):
    m = re.match(r"_ZN12_GLOBAL__N_1(\d+)", k)
    if m: n = int(m.group(1)); return k[len(m.group(0)):][:n]
    m = re.match(r"_Z(\d+)", k)
    if m: n = int(m.group(1)); return k[2 + len(m.group(1)):][:n]
    return k[:50]
bi = 0; j = None
for c in cellw:
    if c[2] is None: continue
    dur = c[2] - c[1]
    cand = [(abs((bursts[q][1] - bursts[q][0]) / 1e9 - dur), q) for q in range(bi, len(bursts))]
    if not cand: break
    _, q = min(cand); bi = q + 1
    if c[0] == CELL: j = q; break
A, B, i0, i1 = bursts[j]; a, b = A + 0.1 * (B - A), B - 0.1 * (B - A)
P = collections.defaultdict(list)
for s, e, p, qq, k, t in rows[i0:i1]:
    if a <= s <= b and t in TAPES: P[p].append((s, e, k, t))
for T in TAPES:
    X = [sorted(R) for R in P.values() if R[0][3] == T]
    n = collections.Counter(len(R) for R in X).most_common(1)[0][0]; X = [R for R in X if len(R) == n]
    gaps = [[] for _ in range(n)]; durs = [[] for _ in range(n)]; walls = []
    for R in X:
        hi = R[0][0]; walls.append(max(e for _, e, _, _ in R) - R[0][0])
        for i, (s, e, k, _) in enumerate(R):
            gaps[i].append(max(0, s - hi)); durs[i].append(e - s); hi = max(hi, e)
    g50 = [st.median(g) / 1e3 for g in gaps]; d50 = [st.median(d) / 1e3 for d in durs]
    names = [short(k) for _, _, k, _ in X[0]]
    print("TAPE %d: %d passes x %d kernels, wall p50 %.1f ms, sum of p50 gaps %.2f ms, sum of p50 durations %.2f ms" % (T, len(X), n, st.median(walls) / 1e6, sum(g50) / 1e3, sum(d50) / 1e3))
    for i in sorted(range(n), key=lambda i: -g50[i])[:12]:
        print("  pos %3d gap p50 %7.1f us before %-38s (%6.1f us), after %-38s (%6.1f us)" % (i, g50[i], names[i][:38], d50[i], names[i - 1][:38] if i else "-", d50[i - 1] if i else 0))
    print("JSON " + json.dumps({"tape": T, "gap": g50, "dur": d50, "names": names}))
