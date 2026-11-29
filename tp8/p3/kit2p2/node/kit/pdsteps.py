#!/usr/bin/env python3
# pdsteps.py RUNDIR (lq232-tp4-pdsplit, 21.11.2026; one machine, steplog1.py's step-line form "<ts>Z I step N KIND n_seq=S n_tok=R  [i] slot= q= ctx="):
# per window -- mb cells (marks.jsonl section mb, whole cell), oracle O1 windows (oracle-windows.jsonl, un-trimmed back to the /metrics window
# [WARM, DUR]) and prefill cells (marks section pf / cold) -- the decode steps (count, p50 ms = next step line minus its own), the non-decode
# (prefill / MIXED) steps, tokens a decode step (ctx growth to the next line of the same slot), and the full-row decode step p50 at the
# row count most common among n_seq = N decode steps over ALL windows of that N (so D and M are read at the same row count).
# Prefill cells: prefill rows summed and the engine wall from the first non-decode step to the end of the last one -> engine prompt tok/s.
import sys, os, re, json, gzip, datetime, statistics as st, collections, glob
D = sys.argv[1]
pat = re.compile(r"(\S+)Z I step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)(.*)")
seqp = re.compile(r"\[(\d+)\] slot=(\d+) q=(\d+) ctx=(\d+)")
L = []
for l in gzip.open(sorted(glob.glob(os.path.join(D, "engine-deepseek-p*.log.gz")))[-1], "rt", errors="replace"):
    m = pat.match(l)
    if not m: continue
    t = datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
    L.append((t, m.group(3), int(m.group(4)), int(m.group(5)), [(int(b), int(c), int(d)) for a, b, c, d in seqp.findall(m.group(6))]))
win = []   # (kind, name, t0, t1, n)
mk = collections.defaultdict(dict)
for x in (json.loads(l) for l in open(os.path.join(D, "marks.jsonl"))):
    mk[(x["section"], x["name"])][x["ev"]] = x["t"]
for (sec, nm), v in mk.items():
    if "start" not in v or "end" not in v: continue
    if sec == "mb": win.append(("M", nm, v["start"], v["end"], int(re.match(r"c(\d+)-", nm).group(1))))
    if sec in ("pf", "cold"): win.append(("P", "%s-%s" % (sec, nm), v["start"], v["end"], 0))
ow = os.path.join(D, "oracle-windows.jsonl")
if os.path.exists(ow):
    for x in (json.loads(l) for l in open(ow)):
        w = (x["t1"] - x["t0"]) / 0.8
        win.append(("D", x["name"], x["t0"] - 0.1 * w, x["t1"] + 0.1 * w, int(x["n"])))
win.sort(key=lambda w: w[2])
ms = lambda i: 1e3 * (L[i + 1][0] - L[i][0])
def idx(a, b): return [i for i in range(len(L) - 1) if a <= L[i][0] <= b]
# the full-row count per N over all decode windows of that N
rows = collections.defaultdict(collections.Counter)
for k, nm, a, b, n in win:
    if k in "DM":
        for i in idx(a, b):
            if L[i][1] == "decode" and L[i][2] == n: rows[n][L[i][3]] += 1
full = {n: c.most_common(1)[0][0] for n, c in rows.items() if c}
print("%d step lines; full-row decode step = n_seq N at %s rows" % (len(L), ", ".join("c%d %d" % (n, full[n]) for n in sorted(full))))
for k, nm, a, b, n in win:
    ii = idx(a, b)
    dec = [i for i in ii if L[i][1] == "decode"]; nd = [i for i in ii if L[i][1] != "decode"]
    if k == "P":
        if not nd: print("%-14s P no non-decode step" % nm); continue
        r = sum(L[i][3] for i in nd); wall = L[nd[-1] + 1][0] - L[nd[0]][0]
        print("%-14s P prefill / mixed steps %d, rows %d, engine wall %.3f s (first such step -> end of the last) = %.0f rows/s; decode steps between %d" % (
            nm, len(nd), r, wall, r / wall if wall > 0 else 0, sum(1 for i in dec if L[nd[0]][0] <= L[i][0] <= L[nd[-1]][0])))
        continue
    fr = [i for i in dec if L[i][2] == n and L[i][3] == full.get(n)]
    tok = []
    for i in dec:
        nx = {s: c for s, q, c in L[i + 1][4]}
        g = sum(nx[s] - c for s, q, c in L[i][4] if s in nx and nx[s] >= c)
        if g: tok.append(g)
    span = (L[dec[-1] + 1][0] - L[dec[0]][0]) if dec else 0
    print("%-14s %s c%-2d window %.1f s: decode steps %d (p50 %.2f ms, mean rows %.1f), tokens a decode step %.2f; full-row (%d seq, %s rows) %d = %.0f %%: p50 %.2f ms (p25 %.2f, p75 %.2f); NON-decode (prefill / MIXED) steps %d (%d rows, %.2f s)" % (
        nm, k, n, b - a, len(dec), st.median([ms(i) for i in dec]) if dec else 0, st.mean([L[i][3] for i in dec]) if dec else 0, st.mean(tok) if tok else 0,
        n, full.get(n), len(fr), 100.0 * len(fr) / max(1, len(dec)), st.median([ms(i) for i in fr]) if fr else 0,
        st.quantiles([ms(i) for i in fr], n=4)[0] if len(fr) > 3 else 0, st.quantiles([ms(i) for i in fr], n=4)[2] if len(fr) > 3 else 0,
        len(nd), sum(L[i][3] for i in nd), sum(ms(i) for i in nd) / 1e3))
