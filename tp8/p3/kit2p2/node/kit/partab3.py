#!/usr/bin/env python3
# partab3.py GAPFILE (DRAFTER round 107): partab.py's partition of a drgap / drgapc listing with (a) the walk = the dspark_walk kernels
# AFTER the head (lever WSP's dspark_walk_wm_pre beside stage 0's attention AR is not the walk), (b) the embedding all-reduce (the pass's
# first r4d_ar_ kernel, PFX's prefetch beside it) split out of stage 0's attention as 'embAR', (c) per AR its p50 duration listed.
import re, sys, collections
secs = collections.OrderedDict(); cur = None
for l in open(sys.argv[1]):
    m = re.match(r'^(\S+): (\d+) complete passes .* wall p50 ([\d.]+)', l)
    if m: cur = m.group(1); secs[cur] = {'wall': float(m.group(3)), 'rows': []}; continue
    m = re.match(r'^\s*(\d+) o(\d)\s+([\d.-]+)\s+([\d.-]+)\s+([\d.-]+) gap\s+([\d.-]+)\s+(\S+)', l)
    if m and cur: secs[cur]['rows'].append((float(m.group(3)), float(m.group(4)), m.group(7)))
K = ("embAR", "attention", "AR", "router", "experts", "down->AR", "tail", "head", "walk+conf")
for c, d in secs.items():
    R = d['rows']; S = [r[0] for r in R]; E = [r[1] for r in R]; nm = [r[2] for r in R]; n = len(R)
    gu = [i for i in range(n) if nm[i].startswith("xm_wm")]; dn = [i for i in range(n) if nm[i].startswith("xm_wt")]
    ar = [i for i in range(n) if nm[i].startswith("r4d_ar_")]; wk = [i for i in range(n) if "dspark_walk" in nm[i] and "_pre" not in nm[i]]
    hd = max(i for i in range(wk[0]) if nm[i].startswith("gg_wk"))   # the head: gg_wk3 or (c8 a8b) gg_wk
    agg = collections.OrderedDict((k, 0.0) for k in K); prev = 0.0; ars = []
    e0 = ar[0]; agg["embAR"] = E[e0] - S[e0]
    for g, dd in zip(gu, dn):
        aa = max(i for i in ar if i < g); am = min(i for i in ar if i > dd)
        agg["attention"] += S[aa] - prev; agg["AR"] += (E[aa] - S[aa]) + (E[am] - S[am]); agg["router"] += S[g] - E[aa]
        agg["experts"] += E[dd] - S[g]; agg["down->AR"] += S[am] - E[dd]; prev = E[am]; ars += [E[aa] - S[aa], E[am] - S[am]]
    agg["attention"] -= agg["embAR"]
    agg["tail"] = S[hd] - prev; agg["head"] = E[hd] - S[hd]; agg["walk+conf"] = d['wall'] - E[hd]
    print("%-10s wall %7.1f | %s | ARs %s" % (c, d['wall'], " | ".join("%s %.1f" % kv for kv in agg.items()), " ".join("%.1f" % x for x in ars)))
