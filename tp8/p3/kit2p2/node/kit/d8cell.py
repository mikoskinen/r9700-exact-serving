#!/usr/bin/env python3
# d8cell.py RUN (workstation; TEST side 18.11. round 5, DECISION item 3): per mb cell of tp8loop/RUN, the D8 'node idle' minutes that lie
# inside the cell on both nodes (leader log on gpu02, follower log on gpu03 over ssh, only the D8 lines are read) -> working % (in parts minus
# the X wait), waiting = 1 - working, and node-ms a token (1000 / the cell's tok/s, D1's form) per node and pair. Prints D8CELL lines.
import json, re, subprocess, sys, datetime
run = sys.argv[1]; R = "gpu/ds41/exl3-test/runs/xdsm/tp8loop"
sh = lambda h, c: subprocess.run(["ssh", h, c], capture_output=True, text=True).stdout
marks = [json.loads(l) for l in sh("gpu02", f"cat {R}/{run}/marks.jsonl").splitlines() if l.strip()]
mbs = {d["name"]: d for d in (json.loads(l) for l in sh("gpu02", f"cat {R}/{run}/mb.jsonl").splitlines() if l.strip())}
cells = {}
for m in marks:
    if m.get("section") == "mb": cells.setdefault(m["name"], {})[m["ev"]] = m["t"]
rx = re.compile(r"^(\S+)Z .*node idle .*over the last minute \(([\d.]+) s wall.*?in parts ([\d.]+) s \(([\d.]+) %.*?other node's X\d ([\d.]+) s \(([\d.]+) %.*?between parts ([\d.]+) s \(([\d.]+) %")
def d8(h, f):
    out = []
    for l in sh(h, f"zcat {f} | grep 'node idle'").splitlines():
        m = rx.match(l)
        if m:
            t1 = datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
            out.append((t1 - float(m.group(2)), t1, float(m.group(4)), float(m.group(6)), float(m.group(8))))
    return out
L = d8("gpu02", f"{R}/{run}/engine-deepseek-p1.log.gz"); F = d8("gpu03", f"{R}/{run}-f/engine-deepseek-fol-p1.log.gz")
for name, w in sorted(cells.items(), key=lambda x: x[1].get("start", 0)):
    tps = mbs.get(name, {}).get("agg_tps") or mbs.get(name, {}).get("agg") or None
    if tps is None:
        for k, v in mbs.get(name, {}).items():
            if "tps" in k or "tok_s" in k: tps = v; break
    a, b = w["start"], w["end"]
    li = [x for x in L if x[0] >= a and x[1] <= b]; fi = [x for x in F if x[0] >= a and x[1] <= b]
    if not li or not fi or not tps: print(f"D8CELL {run} {name}: tok/s {tps}, leader minutes {len(li)}, follower {len(fi)} -- no reading"); continue
    lw = sum(x[2] - x[3] for x in li) / len(li); fw = sum(x[2] - x[3] for x in fi) / len(fi); ms = 1000.0 / tps
    print(f"D8CELL {run} {name}: {tps:.1f} tok/s = {ms:.3f} ms a token a node; minutes L {len(li)} F {len(fi)}; leader working {lw:.1f} % (X2 {sum(x[3] for x in li)/len(li):.1f}, between {sum(x[4] for x in li)/len(li):.1f}), follower working {fw:.1f} % (X1 {sum(x[3] for x in fi)/len(fi):.1f}, between {sum(x[4] for x in fi)/len(fi):.1f}); work L {ms*lw/100:.3f} F {ms*fw/100:.3f} = pair {ms*(lw+fw)/100:.3f}; waiting L {ms*(1-lw/100):.3f} F {ms*(1-fw/100):.3f} = pair {ms*(2-(lw+fw)/100):.3f}")
