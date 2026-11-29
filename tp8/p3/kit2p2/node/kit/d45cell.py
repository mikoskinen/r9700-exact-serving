#!/usr/bin/env python3
# d45cell.py RUN (workstation; DECODE round 32, 20.11., QUEUE D45): per mb cell of tp8loop/RUN, the node-idle time BY STRETCH
# (image ds41-dev-<D45 or later> with RADIANCE_PP_NODE_IDLE=2 on both nodes; RADIANCE_PP_NODE_IDLE_S=10 so a cell holds whole
# windows): every 'node idle by stretch' line whose window lies inside the cell, both nodes (leader log on gpu02, follower log
# on gpu03 over ssh, read-only), summed by stretch -- covered seconds and the time-weighted shares in parts / waiting for the
# other node's crossing / between parts / working. The leader's stretch = a BG step in flight anywhere (the D32 BG-rate
# line's definition); the follower's = a BG lane's frame in pass on the follower. Prints D45CELL lines.
import json, re, subprocess, sys, datetime
run = sys.argv[1]; R = "gpu/ds41/exl3-test/runs/xdsm/tp8loop"
sh = lambda h, c: subprocess.run(["ssh", h, c], capture_output=True, text=True).stdout
cells = {}
for l in sh("gpu02", f"cat {R}/{run}/marks.jsonl").splitlines():
    if not l.strip(): continue
    m = json.loads(l)
    if m.get("section") == "mb": cells.setdefault(m["name"], {})[m["ev"]] = m["t"]
num = r"([\d.]+)"
half = (r"{c} s covered \({o} % of it\): in parts {p} % \((\d+) parts\), waiting on the card for the other node's X\d {w} %, "
        r"between parts {b} % -> working {k} %").format(c=num, o=num, p=num, w=num, b=num, k=num)
rx = re.compile(r"^(\S+)Z .*node idle by stretch .*over the last (minute|\d+ s): with a BG step in flight " + half + "; without " + half)
def lines(h, f):
    out = []
    for l in sh(h, f"zcat {f} | grep 'node idle by stretch'").splitlines():
        m = rx.match(l)
        if not m: continue
        t1 = datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
        per = 60.0 if m.group(2) == "minute" else float(m.group(2).split()[0])
        g = [float(x) for x in m.groups()[2:]]
        out.append((t1 - per, t1, g[0:7], g[7:14]))   # (c, of, parts %, n parts, wait %, between %, working %)
    return out
def agg(ws, k):
    c = sum(w[2 + k][0] for w in ws)
    if c <= 0: return "0.0 s"
    f = lambda i: sum(w[2 + k][0] * w[2 + k][i] for w in ws) / c
    return f"{c:.1f} s: parts {f(2):.1f} %, waiting {f(4):.1f} %, between {f(5):.1f} % -> working {f(6):.1f} %"
L = lines("gpu02", f"{R}/{run}/engine-deepseek-p1.log.gz"); F = lines("gpu03", f"{R}/{run}-f/engine-deepseek-fol-p1.log.gz")
for name, w in sorted(cells.items(), key=lambda x: x[1].get("start", 0)):
    a, b = w.get("start", 0), w.get("end", 0)
    li = [x for x in L if x[0] >= a - 0.5 and x[1] <= b + 0.5]; fi = [x for x in F if x[0] >= a - 0.5 and x[1] <= b + 0.5]
    if not li and not fi: print(f"D45CELL {run} {name}: no by-stretch window inside the cell"); continue
    print(f"D45CELL {run} {name}: leader ({len(li)} windows) BG {agg(li, 0)} | clean {agg(li, 1)} ;; "
          f"follower ({len(fi)} windows) BG {agg(fi, 0)} | clean {agg(fi, 1)}")
