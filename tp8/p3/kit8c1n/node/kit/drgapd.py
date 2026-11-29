#!/usr/bin/env python3
# drgapd.py DIR CELL [CELL ...] (DRAFTER round 118) = drgapc.py with (a) one read of the stamps cached as DIR/drp-<cells hash>.pkl
# (the 4.8 GB lq253 file takes ~6 min a read), (b) a pass is COMPLETE when it holds its tape's record count (len == records; drgapc's
# distinct-name rule dropped every tape under 100 kernels: lq253's x23 crashed it), (c) a cell without a drafter tape is reported, not
# fatal, (d) FULL=cell1,cell2: every record of those cells' windows (both queues, the queue id kept) into DIR/full-<cell>.pkl for
# lane-level reads (SL2). OFF env as drgapc (stamp clock -> wall). Output = drgapc's listing (partab3.py reads it).
import sys, glob, json, collections, statistics as st, os, re, pickle, hashlib
D, CELLS = sys.argv[1], sys.argv[2:]
FULL = [x for x in os.environ.get("FULL", "").split(",") if x]
off = float(os.environ["OFF"])
lcsv = sorted(glob.glob(D + "/l/ctmp-deepseek-p1/radiance-stamps-*.csv"))[-1]
marks = [json.loads(l) for l in open(D + "/l/marks.jsonl")]
WIN = {}
for c in sorted(set(CELLS) | set(FULL)):
    w = {m["ev"]: m["t"] for m in marks if m.get("section") == "mb" and m.get("name") == c}
    a, b = w["start"], w["end"]; a, b = a + 0.1 * (b - a), b - 0.1 * (b - a)
    WIN[c] = (int((a - off) * 1e9), int((b - off) * 1e9))
key = hashlib.md5((" ".join(sorted(WIN)) + "|" + ",".join(sorted(FULL)) + "|%.3f" % off).encode()).hexdigest()[:10]
pk = D + "/drp-%s.pkl" % key
if os.path.exists(pk):
    names, P, F = pickle.load(open(pk, "rb"))
else:
    names = collections.defaultdict(set); P = {c: collections.defaultdict(list) for c in CELLS}; F = {c: [] for c in FULL}
    LO = min(v[0] for v in WIN.values()); HI = max(v[1] for v in WIN.values())
    W = sorted((A, B, c) for c, (A, B) in WIN.items())
    with open(lcsv) as fh:
        fh.readline()
        for l in fh:
            r = l.rstrip("\n").split(",")
            if len(r) < 10 or not r[6].isdigit(): continue
            t = int(r[9]); names[t].add(r[3])
            s = int(r[6])
            if s < LO or s > HI: continue
            for A, B, c in W:
                if A <= s <= B:
                    rec = (s, int(r[7]), r[3], int(r[1]), r[4], t, int(r[2]), int(r[0]))
                    if c in P: P[c][int(r[0])].append(rec)
                    if c in F: F[c].append(rec)
    names = dict(names); P = {c: dict(v) for c, v in P.items()}
    pickle.dump((names, P, F), open(pk, "wb"), protocol=4)
for c in FULL:
    pickle.dump(F[c], open(D + "/full-%s.pkl" % c, "wb"), protocol=4)
def short(k):
    m = re.match(r"_ZN12_GLOBAL__N_1(\d+)", k)
    if m: n = int(m.group(1)); return k[len(m.group(0)):][:n]
    m = re.match(r"_Z(\d+)", k)
    if m: n = int(m.group(1)); return k[2 + len(m.group(1)):][:n]
    return k[:50]
for c in CELLS:
    tapes = collections.Counter(); rows = collections.defaultdict(list)
    for p in P[c]:
        R = sorted(P[c][p], key=lambda x: x[3])
        t = R[0][5]
        if not any("dspark" in k for k in names[t]): continue
        if len(R) != t: continue
        t0 = R[0][0]; last = {}; out = []
        for s, e, k, seq, o, tt, q, pa in R:
            g = (s - last[o]) / 1e3 if o in last else 0.0
            last[o] = max(e, last.get(o, e))
            out.append(((s - t0) / 1e3, (e - t0) / 1e3, (e - s) / 1e3, o, short(k), g))
        tapes[(t, len(R))] += 1
        rows[(t, len(R))].append(out)
    if not tapes:
        print("%s: no complete drafter pass (%d passes in the window)\n" % (c, len(P[c]))); continue
    (t, n), cnt = tapes.most_common(1)[0]
    X = rows[(t, n)]
    walls = [max(x[1] for x in r) for r in X]
    print("%s: %d complete passes of tape %d (%d kernels), wall p50 %.1f us" % (c, cnt, t, n, st.median(walls)))
    S = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for i in range(n):
        s = st.median(r[i][0] for r in X); e = st.median(r[i][1] for r in X); d = st.median(r[i][2] for r in X)
        g = st.median(r[i][5] for r in X); o = X[0][i][3]
        S[o][0] += d; S[o][1] += g; S[o][2] += 1
        print("%4d o%s %8.1f %8.1f %7.1f gap %6.1f  %s" % (i, o, s, e, d, g, X[0][i][4]))
    for o, (d, g, k) in sorted(S.items()):
        print("  stream o%s: %d kernels, sum p50 duration %.1f us, sum p50 gap %.1f us (%.2f us a kernel)" % (o, k, d, g, g / max(k - 1, 1)))
    print()
