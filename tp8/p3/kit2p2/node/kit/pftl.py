#!/usr/bin/env python3
# pftl.py LOG(.gz) [MINROWS] (tp8 loop TEST side): the RADIANCE_PP_PF_TIMELINE=1 lines of the leader's log for every lone prefill
# of >= MINROWS rows (default 15000): the summary line's numbers + the per-chunk head / tail ms by chunk size.
import gzip, re, sys, statistics
p = sys.argv[1]; mn = int(sys.argv[2]) if len(sys.argv) > 2 else 15000
f = gzip.open(p, "rt", errors="replace") if p.endswith(".gz") else open(p, errors="replace")
summ = {}
for l in f:
    m = re.search(r"prefill timeline \(RADIANCE_PP_PF_TIMELINE=1.*?request (\d+), (\d+) chunks, (\d+) rows; .*?heads ([\d.]+) ms \((\d+); ([\d.]+) ms a 1k rows\), tails ([\d.]+) ms \((\d+) before the last.*?the last tail ([\d.]+) ms.*?idle or other work between parts ([\d.]+) ms \(before heads ([\d.]+) in (\d+), before tails ([\d.]+) in (\d+); the longest ([\d.]+) before ([^)]*)\); host a chunk: plan ([\d.]+) \+ head release ([\d.]+) .*?head issue ([\d.]+) .*?tail issue ([\d.]+), collect \+ commit \+ drafter finish ([\d.]+) ms", l)
    if m:
        g = m.groups()
        if int(g[2]) >= mn:
            summ[g[0]] = dict(chunks=int(g[1]), rows=int(g[2]), heads=float(g[3]), per1k=float(g[5]), tails=float(g[6]), ntails=int(g[7]),
                              last=float(g[8]), idle=float(g[9]), idle_h=float(g[10]), idle_t=float(g[12]), longest=g[14] + " " + g[15],
                              host="plan %s / release %s / head issue %s / tail issue %s / collect+commit+drafter %s ms" % g[16:21])
        continue
    m = re.search(r"prefill timeline request (\d+) chunks [\d-]+ \(rows@context.*?\): (.*)$", l)
    if m and m.group(1) in summ:
        s = summ[m.group(1)]; s.setdefault("ch", [])
        for mm in re.finditer(r"(\d+):(\d+)@(\d+) ([-\d.]+)\|([-\d.]+) ([-\d.]+)\|([-\d.]+)", m.group(2)):
            s["ch"].append(tuple(float(x) for x in mm.groups()))
for r, s in summ.items():
    ch = s.get("ch", [])
    by = {}
    for c in ch: by.setdefault(int(c[1]), []).append(c[4])
    tl = sorted(((c[6], int(c[0])) for c in ch[:-1] if c[6] >= 0), reverse=True)[:3]
    print("PFTL request %s: %d chunks, %d rows: heads %.1f ms (%.1f ms a 1k rows), tails before the last %.1f ms (%d; longest %s), the last tail %.1f ms, idle between parts %.1f ms (before heads %.1f, before tails %.1f; longest %s); host a chunk %s; heads by rows: %s" % (
        r, s["chunks"], s["rows"], s["heads"], s["per1k"], s["tails"], s["ntails"], ", ".join("chunk %d %.1f" % (c, t) for t, c in tl), s["last"], s["idle"],
        s["idle_h"], s["idle_t"], s["longest"], s["host"],
        "; ".join("%d rows x%d %.1f-%.1f ms (p50 %.1f)" % (k, len(v), min(v), max(v), statistics.median(v)) for k, v in sorted(by.items(), reverse=True))))
