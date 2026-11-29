#!/usr/bin/env python3
# stalls.py RUN_DIR: per mb cell (marks.jsonl window), the PROFILE's stall counter from the leader's engine log: gaps > 100 ms
# between consecutive lane-step lines ("I lane L step N KIND n_seq= n_tok="), their count and total seconds, the cell's span.
import json, re, sys, os, gzip, glob, datetime
d = sys.argv[1]
marks = [json.loads(l) for l in open(os.path.join(d, "marks.jsonl"))]
win = {}
for m in marks:
    if m["section"] != "mb": continue
    win.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt") if logs else os.popen("docker logs -t deepseek 2>&1")
steps = []
for l in src:
    m = re.match(r"(\S+)Z I lane (\d) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)", l)
    if m: steps.append((datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp(), m.group(4), int(m.group(6))))
mb = {}
if os.path.exists(os.path.join(d, "mb.jsonl")):
    for l in open(os.path.join(d, "mb.jsonl")): x = json.loads(l); mb[x["name"]] = x.get("agg_dec_tps")
for nm, w in win.items():
    if "start" not in w or "end" not in w: continue
    s = [x for x in steps if w["start"] <= x[0] <= w["end"]]
    g = [(b[0] - a[0], a[1]) for a, b in zip(s, s[1:]) if b[0] - a[0] > 0.1]
    nd = sum(1 for x in s if x[1] != "decode")
    print("%s: %s tok/s | stalls > 100 ms: %d, %.1f s of %.1f s (%.0f %%) | non-decode steps %d of %d" % (nm, mb.get(nm), len(g), sum(x[0] for x in g), (s[-1][0] - s[0][0]) if s else 0, 100.0 * sum(x[0] for x in g) / max(1e-9, (s[-1][0] - s[0][0]) if s else 1), nd, len(s)))
