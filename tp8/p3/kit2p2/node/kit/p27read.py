#!/usr/bin/env python3
# p27read.py RUN [MINROWS] (workstation; TEST side 18.11. round 6, DECISION item 4 / READY 17:48 PREFILL): per mb cell of tp8loop/RUN,
# the follower's P22 PF_TIMELINE prompt lines (RADIANCE_PP_PF_TIMELINE=1) of prompts >= MINROWS rows (default 512 = the BG newcomers)
# whose line lies inside the cell: X1 wait a newcomer p50 / p90 ms, receives on the rings a prompt (p50; share >= 3), passes ms p50;
# + the leader's M9 / SHIP summary lines (last of each). Prints P27 lines.
import json, re, subprocess, sys, datetime, statistics as st
run = sys.argv[1]; mn = int(sys.argv[2]) if len(sys.argv) > 2 else 512; R = "gpu/ds41/exl3-test/runs/xdsm/tp8loop"
sh = lambda h, c: subprocess.run(["ssh", h, c], capture_output=True, text=True).stdout
marks = [json.loads(l) for l in sh("gpu02", f"cat {R}/{run}/marks.jsonl").splitlines() if l.strip()]
cells = {}
for m in marks:
    if m.get("section") == "mb": cells.setdefault(m["name"], {})[m["ev"]] = m["t"]
rx = re.compile(r"^(\S+)Z I follower prefill timeline \(RADIANCE_PP_PF_TIMELINE=1.*?prompt (\d+), (\d+) passes, (\d+) rows.*?passes ([\d.]+) ms.*?waiting for X1 ([\d.]+) ms \((\d+) receives")
P = []
for l in sh("gpu03", f"zcat {R}/{run}-f/engine-deepseek-fol-p1.log.gz | grep 'follower prefill timeline (RADIANCE'").splitlines():
    m = rx.match(l)
    if m and int(m.group(4)) >= mn:
        t = datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
        P.append((t, int(m.group(4)), float(m.group(5)), float(m.group(6)), int(m.group(7))))
q = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))] if v else float("nan")
for name, w in sorted(cells.items(), key=lambda x: x[1].get("start", 0)):
    s = [p for p in P if w.get("start", 0) <= p[0] <= w.get("end", 0)]
    if not s: print(f"P27 {run} {name}: no prompt >= {mn} rows"); continue
    x1 = [p[3] for p in s]; rc = [p[4] for p in s]
    print(f"P27 {run} {name}: {len(s)} newcomers >= {mn} rows (rows p50 {st.median(p[1] for p in s):.0f}); X1 wait a newcomer p50 {st.median(x1):.1f} / p90 {q(x1, 0.9):.1f} ms, mean {st.mean(x1):.1f}; receives a prompt p50 {st.median(rc):.0f}, >= 3 in {sum(1 for r in rc if r >= 3)} of {len(rc)}; passes p50 {st.median(p[2] for p in s):.1f} ms")
for k in ("RADIANCE_PP_LEAD_SEG, tp8 dev M9", "RADIANCE_PP_LEAD_SEG_SHIP=1, tp8 loop P27"):
    l = sh("gpu02", f"zcat {R}/{run}/engine-deepseek-p1.log.gz | grep -F '({k})' | tail -1").strip()
    if l: print(f"P27 {run} leader: {l[31:].strip()[:600]}")
