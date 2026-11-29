#!/usr/bin/env python3
# lanetl.py LEADER_CSV FOLLOWER_CSV MARKS_JSONL CELL [PPST_LEADER] [PPST_FOLLOWER]
# The lane-step timeline of one mb cell from RADIANCE_AQL_STAMP=1 (card 0 of each node, device clock) and optionally
# RADIANCE_PP_STAMPS (host clock): per pass kind (tape length + its kernels) the count, median wall, the median busy and the
# idle gap before it on the same card; per node the busy share of the cell's window. Device clocks of the two nodes are NOT
# aligned: cross-node numbers come from the step wall minus each node's own busy time. Standard library only.
import csv, json, sys, statistics
from collections import defaultdict

def union(iv):
    tot, a0, b0 = 0, None, None
    for a, b in sorted(iv):
        if b0 is None or a > b0:
            if b0 is not None: tot += b0 - a0
            a0, b0 = a, b
        elif b > b0: b0 = b
    if b0 is not None: tot += b0 - a0
    return tot

def passes(path):
    P = defaultdict(list)
    for r in csv.DictReader(open(path), fieldnames=["pass", "seq", "queue", "kernel", "ordered", "chained", "start", "end", "play", "records"]):
        if not r["start"] or not r["end"] or not r["start"].isdigit(): continue
        P[int(r["pass"])].append((int(r["start"]), int(r["end"]), r["kernel"], int(r["records"])))
    out = []
    for p, rows in P.items():
        s = min(x[0] for x in rows); e = max(x[1] for x in rows)
        ks = defaultdict(int)
        for x in rows: ks[x[2].split("(")[0][:40]] += x[1] - x[0]
        kind = classify(rows[0][3], ks)
        out.append(dict(p=p, s=s, e=e, busy=union([(x[0], x[1]) for x in rows]), rec=rows[0][3], kind=kind, ks=ks))
    out.sort(key=lambda d: d["s"])
    return out

def classify(rec, ks):
    names = " ".join(ks).lower()
    if "dspark" in names or "draft" in names: base = "drafter"
    elif "sampl" in names or "argmax" in names or "topk" in names: base = "tail+sampler"
    elif "embed" in names and len(ks) < 6: base = "head(embed)"
    else: base = "pass"
    return "%s/%d" % (base, rec)

SEQ = int(__import__('os').environ.get('SEQ', '0'))
def med(v): return statistics.median(v) / 1e6 if v else 0.0

def node_ps(ps, label):
    if not ps: print("%s: no passes in the window" % label); return
    t0, t1 = ps[0]["s"], ps[-1]["e"]
    busy = union([(d["s"], d["e"]) for d in ps])
    print("%s: %d passes over %.1f ms of card-0 time, busy (union of pass walls) %.1f %%" % (label, len(ps), (t1 - t0) / 1e6, 100.0 * busy / (t1 - t0)))
    K = defaultdict(list)
    prev_e = None
    for d in ps:
        d["gap"] = (d["s"] - prev_e) if prev_e is not None else 0
        prev_e = max(prev_e or 0, d["e"])
        K[d["kind"]].append(d)
    print("  | pass kind / tape len | n | wall ms p50 | busy ms p50 | idle before ms p50 / mean / sum share of window | top kernels |")
    print("  |---|---|---|---|---|---|")
    for k, v in sorted(K.items(), key=lambda kv: -sum(x["e"] - x["s"] for x in kv[1])):
        tot = defaultdict(int)
        for x in v:
            for n, t in x["ks"].items(): tot[n] += t
        s = sum(tot.values()) or 1
        top = ", ".join("%s %.0f%%" % (n, 100.0 * t / s) for n, t in sorted(tot.items(), key=lambda kv: -kv[1])[:3])
        g = [x["gap"] for x in v]
        print("  | %s | %d | %.2f | %.2f | %.2f / %.2f / %.1f %% | %s |" % (k, len(v), med([x["e"] - x["s"] for x in v]), med([x["busy"] for x in v]), med(g), sum(g) / len(g) / 1e6, 100.0 * sum(g) / (t1 - t0), top))
    if SEQ:
        mid = len(ps) // 2
        print("  sequence (kind: start offset ms, wall ms, gap before ms):")
        b = ps[mid]["s"]
        print("   " + " | ".join("%s %.1f+%.1f g%.1f" % (x["kind"].split("/")[0][:6] + "/" + str(x["rec"]), (x["s"] - b) / 1e6, (x["e"] - x["s"]) / 1e6, x["gap"] / 1e6) for x in ps[mid:mid + SEQ]))

def clusters(path, gap_s=2.5):
    ps = passes(path); out = []; cur = []
    for d in ps:
        if cur and d["s"] - max(x["e"] for x in cur[-50:]) > gap_s * 1e9: out.append(cur); cur = []
        cur.append(d)
    if cur: out.append(cur)
    return out

if __name__ == "__main__":
    # lanetl.py CSV list                    -> the clusters (separated by > 2.5 s of card idle)
    # lanetl.py CSV IDX[,IDX] LABEL          -> the middle half of those clusters, per pass kind
    path = sys.argv[1]
    cl = clusters(path)
    if len(sys.argv) < 3 or sys.argv[2] == "list":
        for i, c in enumerate(cl): print("cluster %d: %d passes, %.1f s, kinds %s" % (i, len(c), (c[-1]["e"] - c[0]["s"]) / 1e9, sorted(set(x["kind"] for x in c))[:6]))
        sys.exit(0)
    for i in [int(x) for x in sys.argv[2].split(",")]:
        c = cl[i]; t0, t1 = c[0]["s"], c[-1]["e"]; q0, q1 = t0 + (t1 - t0) // 4, t1 - (t1 - t0) // 4
        tmp = [d for d in c if d["s"] >= q0 and d["e"] <= q1]
        node_ps(tmp, "%s cluster %d (middle half, %.1f s)" % (sys.argv[3] if len(sys.argv) > 3 else path, i, (q1 - q0) / 1e9))
