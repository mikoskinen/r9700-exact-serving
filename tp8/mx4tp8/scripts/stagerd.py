#!/usr/bin/env python3
"""stagerd.py RUN [NODE] (MXFP4 TP8 agent 26.11.): the prefill stager's own quantities a cold cell, from RADIANCE_STAGE_LINE=1 lines.
For each cold cell window in RUN's marks.jsonl (gpu02), sums rank 0's armed passes on NODE (gpu02 = leader, gpu03 = follower):
passes, rows, GiB staged, copy-list ms, pass card ms, compute-stream wait ms, units read in place; prints per cell and per 4,096 rows."""
import sys, json, re, subprocess, datetime as dt
run = sys.argv[1]; node = sys.argv[2] if len(sys.argv) > 2 else "gpu02"
R = "gpu/ds41/exl3-test/runs/xdsm/tp8loop/" + run
logf = (R + "/engine-deepseek-p1.log.gz") if node == "gpu02" else (R + "-f/engine-deepseek-fol-p1.log.gz")
marks = [json.loads(l) for l in subprocess.run(["ssh", "-n", "gpu02", "cat " + R + "/marks.jsonl"], capture_output=True, text=True).stdout.splitlines() if l.strip()]
lines = subprocess.run(["ssh", "-n", node, "zcat " + logf + " | grep -F 'prefill stager line (RADIANCE_STAGE_LINE, tp8 loop R106): rank 0 pass'"],
                       capture_output=True, text=True).stdout.splitlines()
rx = re.compile(r"^(\S+) .*rank 0 pass \d+, (\d+) rows: (\d+) routed layers staged.*?, ([\d.]+) GiB in (\d+) copies \((\d+) lists\), (\d+) units read in place.*?pass ([\d.]+) ms, copy lists ([\d.]+) ms[^;]*; the compute stream waited ([\d.]+) ms")
P = []
for l in lines:
    m = rx.match(l)
    if not m: continue
    t = dt.datetime.fromisoformat(m.group(1)[:26].rstrip("Z")).replace(tzinfo=dt.timezone.utc).timestamp()
    P.append((t, int(m.group(2)), float(m.group(4)), float(m.group(9)), float(m.group(8)), float(m.group(10)), int(m.group(7))))
win = {}
for m in marks:
    if m.get("section") != "cold": continue
    win.setdefault(m.get("name"), {})[m.get("ev")] = m["t"]
for name, w in win.items():
    if "start" not in w or "end" not in w: continue
    s = [p for p in P if w["start"] - 1 <= p[0] <= w["end"] + 1]
    if not s: print("STAGER %s %s: no armed pass" % (node, name)); continue
    rows = sum(p[1] for p in s); gib = sum(p[2] for p in s); cl = sum(p[3] for p in s); ps = sum(p[4] for p in s); wt = sum(p[5] for p in s)
    k = rows / 4096.0
    print("STAGER %s %s: %d passes, %d rows; staged %.1f GiB (%.2f GiB a 4,096 rows), copy lists %.0f ms (%.0f a 4,096 rows), pass card %.0f ms (%.0f a 4,096 rows), compute waited %.0f ms, in-place units %d"
          % (node, name, len(s), rows, gib, gib / k, cl, cl / k, ps, ps / k, wt, sum(p[6] for p in s)))
