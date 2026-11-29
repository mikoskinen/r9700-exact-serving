# d3.py DIR CELL (TEST side 18.11. round 5, audit D3; = f42.py's alignment + per-pass p50s): f42.py: DIR/l (leader: ctmp-deepseek-p1/, engine-deepseek-p1.log.gz, marks.jsonl), DIR/f (follower ctmp);
# tape classes from their kernels (head = stage_send, tail = stage_recv, drafter = dspark, small = the rest; follower pass = both), the
# epoch<->card offset from the lane-step lines vs ppst issues, the follower clock offset from the X1 spins, window = the c32 block's middle 80 %.
import sys, os, csv, glob, json, bisect, collections, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from load import passes, ppst, steplines
except ImportError:
    from f42load import passes, ppst, steplines
D = sys.argv[1]; CELL = sys.argv[2] if len(sys.argv) > 2 else "c32-b1"
lcsv = sorted(glob.glob(D + "/l/ctmp-deepseek-p1/radiance-stamps-*.csv"))[-1]; fcsv = sorted(glob.glob(D + "/f/ctmp-deepseek-fol-p1/radiance-stamps-*.csv"))[-1]
def classes(path):
    names = collections.defaultdict(set)
    for r in csv.reader(open(path)):
        if not r[6].isdigit(): continue
        names[int(r[9])].add(r[3])
    out = {}
    for t, ks in names.items():
        s = any("stage_send" in k for k in ks); rv = any("stage_recv" in k for k in ks); dr = any("dspark" in k for k in ks)
        out[t] = "pass" if (s and rv) else "head" if s else "tail" if rv else "drafter" if dr else "small"
    return out
CL = classes(lcsv); CF = classes(fcsv)
L = passes(lcsv); F = passes(fcsv)
pp = ppst(glob.glob(D + "/l/ctmp-deepseek-p1/ppst.leader")[0]); sl = steplines(D + "/l/engine-deepseek-p1.log.gz")
# epoch offset: lane-step line epoch vs the ppst head issue t0 of the same (lane, step)
offs = [sl[(x["lane"], x["step"])][0] - x["t0"] / 1e9 for x in pp if x["k"] == "head" and (x["lane"], x["step"]) in sl]
off = st.median(offs)
marks = [json.loads(l) for l in open(D + "/l/marks.jsonl")]
w = {m["ev"]: m["t"] for m in marks if m.get("section") == "mb" and m.get("name") == CELL}
a, b = w["start"], w["end"]; a, b = a + 0.1 * (b - a), b - 0.1 * (b - a)
W0, W1 = int((a - off) * 1e9), int((b - off) * 1e9)
# follower clock offset c: follower recv_end - c ~ just after a leader head end
he = sorted(p["e"] for p in L if CL[p["tape"]] == "head")
spun = [p["recv_end"] for p in F if p["recv"] > 200000 and p["recv_end"]]
import math
# coarse: the median difference of the nearest pairs over a +-2 s search on a 1 ms grid
def score(c):
    n = 0
    for r in spun[::5]:
        i = bisect.bisect_right(he, r - c) - 1
        if i >= 0 and 0 <= (r - c) - he[i] <= 1500000: n += 1
    return n
c0 = int(os.environ.get("C0", "0"))
best = (0, int(os.environ["C"])) if os.environ.get("C") else max(((score(c0 + k * 1000000), c0 + k * 1000000) for k in range(-3000, 3001, 1)), key=lambda z: z[0])
cc = best[1]
best2 = max(((score(cc + k * 20000), cc + k * 20000) for k in range(-60, 61)), key=lambda z: z[0]); c = best2[1] - 50000
print("align: off %.6f, c %d (coarse score %d / %d, fine %d), window %s %.1f s" % (off, c, best[0], len(spun[::5]), best2[0], CELL, (W1 - W0) / 1e9))
for p in F:
    p["s"] -= c; p["e"] -= c; p["recv_end"] = p["recv_end"] - c if p["recv_end"] else None

kind = lambda x: sl.get((x["lane"], x["step"]), (0, "?"))[1]
inw = lambda p: p["s"] >= W0 and p["e"] <= W1
pc = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))] if v else float("nan")
toks = [sl[(x["lane"], x["step"])][3] for x in pp if x["k"] == "head" and x["lane"] in (0, 1) and kind(x) == "decode" and W0 <= x["t0"] <= W1]
nseq = [sl[(x["lane"], x["step"])][2] for x in pp if x["k"] == "head" and x["lane"] in (0, 1) and kind(x) == "decode" and W0 <= x["t0"] <= W1]
print("D3STEPS %s: decode lane steps %d, n_tok p50 %d mean %.2f, n_seq p50 %d" % (CELL, len(toks), st.median(toks), sum(toks) / len(toks), st.median(nseq)))
for nm, P, CC in (("leader", L, CL), ("follower", F, CF)):
    by = collections.defaultdict(list)
    for p in P:
        if inw(p): by[CC[p["tape"]]].append((p["e"] - p["s"] - p["recv"]) / 1e6)
    print("D3PASS %s %s: %s" % (CELL, nm, "; ".join("%s n %d p50 %.3f p90 %.3f sum %.2f s" % (k, len(v), pc(v, .5), pc(v, .9), sum(v) / 1e3) for k, v in sorted(by.items()))))
