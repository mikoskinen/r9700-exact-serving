# f42.py DIR (TEST side 18.11.; = f28.py generalized): DIR/l (leader: ctmp-deepseek-p1/, engine-deepseek-p1.log.gz, marks.jsonl), DIR/f (follower ctmp);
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
W = W1 - W0
def clip(s, e): return max(0, min(e, W1) - max(s, W0))
def gaps(P):
    P = [p for p in P if p["e"] > W0 and p["s"] < W1]; G = []; pe = W0
    for p in P:
        if p["s"] > pe: G.append((pe, min(p["s"], W1)))
        pe = max(pe, p["e"])
    if pe < W1: G.append((pe, W1))
    return P, G
res = {}
for nm, P, CC in (("leader", L, CL), ("follower", F, CF)):
    Pw, G = gaps(P)
    sums = collections.defaultdict(float); spin = 0
    for p in Pw:
        x = clip(p["s"], p["e"]); r = min(p["recv"], x); spin += r; sums[CC[p["tape"]]] += x - r
    g = sum(b_ - a_ for a_, b_ in G)
    print("%s window %.1f s: recorded decode parts %s; on-card X wait (recv spin) %.2f s (%.1f %%); not in a recorded part %.2f s (%.1f %%)" % (nm, W / 1e9,
        ", ".join("%s %.2f s (%.1f %%)" % (k, v / 1e9, 100 * v / W) for k, v in sorted(sums.items())), spin / 1e9, 100 * spin / W, g / 1e9, 100 * g / W))
    res[nm] = (Pw, G)
LP, LG = res["leader"]; FP, FG = res["follower"]
bg = sorted([x for x in pp if x["lane"] == 2 and W0 <= x["t0"] <= W1], key=lambda x: x["t0"])
mx = sorted([x for x in pp if x["lane"] in (0, 1) and kind(x) != "decode" and W0 <= x["t0"] <= W1], key=lambda x: x["t0"])
dec = sorted([x["t0"] for x in pp if x["lane"] in (0, 1) and kind(x) == "decode"])
LGs = [g for g in LG if g[1] - g[0] > 500000]; ge = [g[1] for g in LGs]
def fol_in(a_, b_):
    busy = sum(max(0, min(p["e"], b_) - max(p["s"], a_)) for p in FP); return busy / max(b_ - a_, 1)
pc = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))]
kinds = collections.Counter(x["k"] for x in bg); print("ppst kinds on lane 2 in the window:", dict(kinds))
for lab, X in [("BG " + k, [x for x in bg if x["k"] == k]) for k in sorted(kinds)] + [("MIXED/prefill head", [x for x in mx if x["k"] == "head"]), ("MIXED/prefill tail", [x for x in mx if x["k"] == "tail"])]:
    gl = []; q = []; qn = []; fd = []
    for x in X:
        i = bisect.bisect_right(ge, x["t0"])
        if i >= len(LGs): continue
        a_, b_ = LGs[i]; a_ = max(a_, x["t0"]); gl.append((b_ - a_) / 1e6)
        k0, k1 = bisect.bisect_left(dec, a_), bisect.bisect_left(dec, b_)
        q.append(sum(b_ - t for t in dec[k0:k1]) / 1e6); qn.append(k1 - k0); fd.append(100 * fol_in(a_, b_))
    if not gl: print(lab, "none"); continue
    print("%s: n %d; leader card gap that runs it p50 %.1f / p90 %.1f / sum %.2f s; decode parts issued meanwhile p50 %d, their queued ms p50 %.1f / p90 %.1f / sum %.2f s; follower in recorded decode passes meanwhile p50 %.0f %% / mean %.0f %%" % (
        lab, len(gl), pc(gl, .5), pc(gl, .9), sum(gl) / 1e3, pc(qn, .5), pc(q, .5), pc(q, .9), sum(q) / 1e3, pc(fd, .5), sum(fd) / len(fd)))
toks = [sl[(x["lane"], x["step"])][3] for x in pp if x["k"] == "head" and x["lane"] in (0, 1) and kind(x) == "decode" and W0 <= x["t0"] <= W1]
print("decode lane steps in the window %d, n_tok p50 %d mean %.1f; lane-2 issues %d" % (len(toks), st.median(toks), sum(toks) / len(toks), len(bg)))

# gap-based reading (works with or without segmented BG heads): the leader card's gaps outside recorded decode parts, by length; the decode parts
# (ppst lanes 0 / 1, head + tail issues) issued inside a gap and their queued time (gap end - issue); the follower's recorded decode share inside
alld = sorted(x["t0"] for x in pp if x["lane"] in (0, 1) and kind(x) == "decode")
for lo, hi in ((1e6, 5e6), (5e6, 20e6), (20e6, 60e6), (60e6, 1e12)):
    G = [g for g in LG if lo < g[1] - g[0] <= hi]
    if not G: print("leader gaps %d-%d ms: none" % (lo / 1e6, hi / 1e6)); continue
    q = 0.0; qn = 0; fb = 0.0
    for a_, b_ in G:
        k0, k1 = bisect.bisect_left(alld, a_), bisect.bisect_left(alld, b_)
        q += sum(b_ - t for t in alld[k0:k1]); qn += k1 - k0; fb += fol_in(a_, b_) * (b_ - a_)
    tot = sum(b_ - a_ for a_, b_ in G)
    print("leader gaps %d-%s ms: n %d, sum %.2f s (%.1f %% of the window), p50 %.1f ms; decode parts issued inside %d, queued sum %.2f s; follower recorded decode inside %.0f %%" % (
        lo / 1e6, "inf" if hi > 1e11 else "%d" % (hi / 1e6), len(G), tot / 1e9, 100 * tot / W, st.median([(b_ - a_) / 1e6 for a_, b_ in G]), qn, q / 1e9, 100 * fb / max(tot, 1)))
