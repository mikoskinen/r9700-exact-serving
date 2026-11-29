import sys; sys.path.insert(0, ".")
from load import *
import bisect
L = passes("l/ctmp-deepseek-p1/radiance-stamps-7.csv"); F = passes("f/ctmp-deepseek-fol-p1/radiance-stamps-7.csv")
A = json.load(open("align.json")); c = A["c"] + 17800000; W0, W1 = A["W0"], A["W1"]
for p in F: p["s"] -= c; p["e"] -= c; p["recv_end"] = p["recv_end"] - c if p["recv_end"] else None
pp = ppst("l/ctmp-deepseek-p1/ppst.leader"); sl = steplines("l/engine-deepseek-p1.log.gz")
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
cat = {288: "head", 318: "head", 215: "tail", 240: "tail", 139: "drafter", 148: "drafter", 18: "small", 569: "pass", 635: "pass"}
for nm, P in (("leader", L), ("follower", F)):
    Pw, G = gaps(P)
    sums = collections.defaultdict(float); spin = 0
    for p in Pw:
        w = clip(p["s"], p["e"]); r = min(p["recv"], w); spin += r; sums[cat[p["tape"]] + ("(drafted)" if p["tape"] in (318, 240, 148, 635) else "")] += w - r
    g = sum(b - a for a, b in G)
    print("%s window %.1f s: recorded decode parts %s; on-card X wait (recv spin) %.2f s (%.1f %%); not in a recorded part %.2f s (%.1f %%; gaps > 1 ms: %d, %.2f s)" % (nm, W / 1e9,
        ", ".join("%s %.2f s (%.1f %%)" % (k, v / 1e9, 100 * v / W) for k, v in sorted(sums.items())), spin / 1e9, 100 * spin / W, g / 1e9, 100 * g / W,
        sum(1 for a, b in G if b - a > 1e6), sum(b - a for a, b in G if b - a > 1e6) / 1e9))
    globals()[nm[0].upper() + "G"] = G; globals()[nm[0].upper() + "P"] = Pw
# BG parts on the leader: the first leader gap (> 0.5 ms) that ends after the lane-2 issue
bg = sorted([x for x in pp if x["lane"] == 2 and W0 <= x["t0"] <= W1], key=lambda x: x["t0"])
mx = sorted([x for x in pp if x["lane"] in (0, 1) and kind(x) != "decode" and W0 <= x["t0"] <= W1], key=lambda x: x["t0"])
dec = sorted([x["t0"] for x in pp if x["lane"] in (0, 1) and kind(x) == "decode"])
LGs = [g for g in LG if g[1] - g[0] > 500000]; ge = [g[1] for g in LGs]
def fol_in(a, b):
    busy = sum(max(0, min(p["e"], b) - max(p["s"], a)) for p in FP); return busy / max(b - a, 1)
for lab, X in (("BG head", [x for x in bg if x["k"] == "head"]), ("BG tail", [x for x in bg if x["k"] == "tail"]), ("MIXED/prefill head", [x for x in mx if x["k"] == "head"]), ("MIXED/prefill tail", [x for x in mx if x["k"] == "tail"])):
    gl = []; q = []; qn = []; fd = []
    for x in X:
        i = bisect.bisect_right(ge, x["t0"])
        if i >= len(LGs): continue
        a, b = LGs[i]; a = max(a, x["t0"]); gl.append((b - a) / 1e6)
        k0, k1 = bisect.bisect_left(dec, a), bisect.bisect_left(dec, b)
        q.append(sum(b - t for t in dec[k0:k1]) / 1e6); qn.append(k1 - k0); fd.append(100 * fol_in(a, b))
    if not gl: print(lab, "none"); continue
    pc = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))]
    print("%s: n %d; leader card gap that runs it p50 %.1f / p90 %.1f / sum %.2f s; decode parts issued meanwhile p50 %d, their queued ms p50 %.1f / p90 %.1f / sum %.2f s; follower in recorded decode passes meanwhile p50 %.0f %% / mean %.0f %%" % (
        lab, len(gl), pc(gl, .5), pc(gl, .9), sum(gl) / 1e3, pc(qn, .5), pc(q, .5), pc(q, .9), sum(q) / 1e3, pc(fd, .5), sum(fd) / len(fd)))
# follower: BG body windows = leader BG head gap end -> the BG tail issue of the same step; follower recorded-decode share inside and outside
heads = {x["step"]: x for x in bg if x["k"] == "head"}; tails = {x["step"]: x for x in bg if x["k"] == "tail"}
win = []
for s_, h in heads.items():
    if s_ not in tails: continue
    i = bisect.bisect_right(ge, h["t0"])
    if i < len(LGs): win.append((LGs[i][1], tails[s_]["t0"]))
win.sort(); tw = sum(b - a for a, b in win)
inb = sum(fol_in(a, b) * (b - a) for a, b in win)
FGs = [g for g in FG]
def gap_in(a, b): return sum(max(0, min(g[1], b) - max(g[0], a)) for g in FGs)
gin = sum(gap_in(a, b) for a, b in win)
print("follower BG-body windows (leader BG head done -> its BG tail issued): n %d, p50 %.1f ms, sum %.2f s (%.1f %% of the window); inside them the follower card: recorded decode %.2f s, not in a recorded part %.2f s; outside them: not in a recorded part %.2f s" % (
    len(win), st.median([(b - a) / 1e6 for a, b in win]), tw / 1e9, 100 * tw / W, inb / 1e9, gin / 1e9, (sum(b - a for a, b in FG) - gin) / 1e9))
# idle-gap classification (gaps > 1 ms outside BG / MIXED runs): leader -> what the next recorded part is and whether it was issued before the gap began
def classify(G, P, issues, lab):
    st_ = sorted(P, key=lambda p: p["s"]); ss = [p["s"] for p in st_]
    out = collections.defaultdict(lambda: [0, 0.0])
    for a, b in G:
        if b - a <= 1e6: continue
        i = bisect.bisect_left(ss, b); nxt = st_[i] if i < len(st_) else None
        if nxt is None: continue
        k = cat[nxt["tape"]]
        late = "issued after the gap began" if any(a < t < b for t in issues) else "issued before"
        out[(k, late)][0] += 1; out[(k, late)][1] += (b - a) / 1e9
    print(lab, "; ".join("next %s %s: %d gaps %.2f s" % (k[0], k[1], v[0], v[1]) for k, v in sorted(out.items())))
classify(LG, LP, [x["t0"] for x in pp], "leader gaps > 1 ms by the next recorded part:")
print("--- counts in the window")
dh = [x for x in pp if x["k"] == "head" and x["lane"] in (0, 1) and W0 <= x["t0"] <= W1]
print("leader ppst heads lanes 0/1: %d (decode %d, other %d); lane 2 heads %d tails %d" % (len(dh), sum(1 for x in dh if kind(x) == "decode"), sum(1 for x in dh if kind(x) != "decode"), sum(1 for x in bg if x["k"] == "head"), sum(1 for x in bg if x["k"] == "tail")))
print("leader recorded heads %d tails %d drafter %d small %d; follower recorded passes %d" % tuple([sum(1 for p in LP if cat[p["tape"]] == k and W0 <= p["s"] <= W1) for k in ("head", "tail", "drafter", "small")] + [sum(1 for p in FP if W0 <= p["s"] <= W1)]))
toks = [sl[(x["lane"], x["step"])][3] for x in dh if kind(x) == "decode"]
print("decode lane steps n_tok p50 %d mean %.1f; n_seq p50 %d" % (st.median(toks), sum(toks) / len(toks), st.median([sl[(x["lane"], x["step"])][2] for x in dh if kind(x) == "decode"])))
nb = [sl[(x["lane"], x["step"])][3] for x in bg if x["k"] == "head"]; print("BG lane steps n_tok p50 %d mean %.0f" % (st.median(nb), sum(nb) / len(nb)))
# unrecorded decode: ppst decode heads with no recorded head pass starting within 30 ms after t0 ... use FIFO: count heads per gap
hs = sorted(p["s"] for p in LP if cat[p["tape"]] == "head")
print("--- leader / follower gaps > 1 ms that do NOT run a BG / MIXED part (leader: the gap after a lane-2 / MIXED issue excluded)")
runs = set()
for x in bg + mx:
    i = bisect.bisect_right(ge, x["t0"])
    if i < len(LGs): runs.add(LGs[i])
rest = [g for g in LGs if g not in runs and g[1] - g[0] > 1e6]
print("leader: BG/MIXED-running gaps %d, %.2f s; other gaps > 1 ms %d, %.2f s" % (len(runs), sum(b - a for a, b in runs) / 1e9, len(rest), sum(b - a for a, b in rest) / 1e9))
classify(rest, LP, [x["t0"] for x in pp], "leader other gaps by the next recorded part:")
# follower: gaps > 1 ms -- was the next pass's X1 already there (leader's head ended + 0.3 ms before the gap began)?
he_ = sorted(p["e"] for p in LP if cat[p["tape"]] == "head")
fst = sorted(FP, key=lambda p: p["s"]); fss = [p["s"] for p in fst]
o = collections.defaultdict(lambda: [0, 0.0])
for a, b in FG:
    if b - a <= 1e6: continue
    i = bisect.bisect_left(fss, b)
    if i >= len(fst): continue
    j = bisect.bisect_right(he_, b) - 1          # the latest leader head end before the pass started = its X1
    k = "X1 landed (leader head end) inside the gap: waiting for the leader" if j >= 0 and he_[j] > a else "X1 there before the gap: not a decode wait"
    inbg = any(wa <= a <= wb for wa, wb in win)
    o[(k, "inside a BG-body window" if inbg else "outside")][0] += 1; o[(k, "inside a BG-body window" if inbg else "outside")][1] += (b - a) / 1e9
for k, v in sorted(o.items()): print("follower gap: %s, %s: %d gaps %.2f s" % (k[0], k[1], v[0], v[1]))
