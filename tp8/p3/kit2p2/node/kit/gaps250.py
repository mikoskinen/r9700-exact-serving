#!/usr/bin/env python3
# gaps250.py RUN_DIR (gpu02; TEST round 14, TESTQUEUE 22 / IDEAS #1): per mb cell (marks.jsonl window), from the leader's lane-step lines
# ("<ts>Z I lane L step N KIND n_seq= n_tok="): gaps between consecutive lane-step lines (any lane) > 100 ms and > 250 ms -- count, seconds,
# share of the cell's span, and counts per minute; = stalls.py's rule with the 250-ms class added (IDEAS: 36 stops of ~400 ms = two bodies).
import gzip, glob, json, os, re, sys, datetime
d = sys.argv[1]
win = {}
for l in open(os.path.join(d, "marks.jsonl")):
    m = json.loads(l)
    if m.get("section") == "mb": win.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
steps = []
rx = re.compile(r"(\S+)Z I lane (\d) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)")
for l in src:
    m = rx.match(l)
    if m: steps.append(datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp())
mb = {}
if os.path.exists(os.path.join(d, "mb.jsonl")):
    for l in open(os.path.join(d, "mb.jsonl")): x = json.loads(l); mb[x["name"]] = x.get("agg_dec_tps")
for nm, w in sorted(win.items(), key=lambda x: x[1].get("start", 0)):
    if "start" not in w or "end" not in w: continue
    s = [t for t in steps if w["start"] <= t <= w["end"]]
    if len(s) < 2: print("%s: no lane-step lines" % nm); continue
    span = s[-1] - s[0]; g = [b - a for a, b in zip(s, s[1:])]
    g1 = [x for x in g if x > 0.1]; g2 = [x for x in g if x > 0.25]
    print("GAPS %s: %s tok/s | span %.1f s | > 100 ms: %d, %.2f s (%.1f %%), %.1f a min | > 250 ms: %d, %.2f s (%.1f %%), %.1f a min, p50 %.0f ms" % (
        nm, mb.get(nm), span, len(g1), sum(g1), 100 * sum(g1) / span, 60 * len(g1) / span, len(g2), sum(g2), 100 * sum(g2) / span, 60 * len(g2) / span,
        1000 * sorted(g2)[len(g2) // 2] if g2 else 0))
