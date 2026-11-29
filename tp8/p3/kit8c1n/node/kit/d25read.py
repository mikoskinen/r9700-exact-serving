#!/usr/bin/env python3
# d25read.py OUTDIR (DECODE round 21) -- run-d25.sh's perf-<code>.txt (WMGPERF lines of --perfwmg 48,56,64 under --wmk 70724 / 595012 / 52499524):
# per (type, shape, M) the W arm's mean us under each code and the fastest; per code and M the rank-0 dense step a 64-row lane step would pay
# (sum over the shapes of calls x us, the a4st 'calls' column = the shape's launches a step) -> which ds41_wmk 5 / 6 / 7 the 49..64-row
# table should take per shape (the next build's mode 8). Also prints the summary.txt verdict lines.
import sys, os, re, glob, collections
d = sys.argv[1]
codes = {"70724": "5 (70724)", "595012": "6 (595012)", "52499524": "7 (G2x4)"}
W = collections.defaultdict(dict)      # (type, shape, M) -> code -> us
calls = {}
for f in sorted(glob.glob(os.path.join(d, "perf-*.txt"))):
    c = re.search(r"perf-(\d+)\.txt", f).group(1)
    for l in open(f, errors="replace"):
        if not l.startswith("WMGPERF"): continue
        x = l.rstrip("\n").split("|")
        ty, sh, M = x[1], x[2], int(x[6].split("=")[1]); n = int(x[7].split("=")[1])
        w = float(x[9].split()[1]); W[(ty, sh, M)][c] = w; calls[(ty, sh)] = n
if os.path.exists(os.path.join(d, "summary.txt")):
    for l in open(os.path.join(d, "summary.txt")):
        if l.startswith(("wmkroute", "wmgcheck", "WMKCROSS")): print(l.rstrip()[:200])
print("%-6s %-22s %3s %6s  %s" % ("type", "shape", "M", "calls", "  ".join("%12s" % codes[c] for c in codes)) + "   best")
step = collections.defaultdict(float)
for (ty, sh, M), v in sorted(W.items()):
    n = calls.get((ty, sh), 0)
    best = min(v, key=v.get) if v else "-"
    print("%-6s %-22s %3d %6d  %s   %s" % (ty, sh, M, n, "  ".join("%12.2f" % v[c] if c in v else "%12s" % "-" for c in codes), codes.get(best, best)))
    for c, us in v.items(): step[(c, M)] += n * us
    if v: step[("best", M)] += n * min(v.values())
for M in sorted({k[1] for k in step}):
    print("M %d rank-0 dense a step (calls x us, ms): " % M + "  ".join("%s %.3f" % (codes.get(c, c), step[(c, M)] / 1e3) for c in list(codes) + ["best"] if (c, M) in step))
