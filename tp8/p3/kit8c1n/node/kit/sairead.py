#!/usr/bin/env python3
# sairead.py RUN_DIR [NAME ...] (tp8 loop DECODE round 88, QUEUE D91 = lever SAI, fn4 host_spin + 4096; zero card, read-only): per mb window of
# marks.jsonl (middle 80 %, NAMEs = prefixes to keep, e.g. c1-f0 c1-sa), from the leader's lane-step lines ('<ts>Z I lane L step N decode
# n_seq= n_tok='): the decode lane steps whose lane carried n_seq = the cell's streams / 2 (c1: 1, c4: 2, c8: 4) -- p50 / p10 / p90 ms from a
# step to the same lane's next one, their count and rows a step -- and, for c1, ALL single-sequence decode steps (the lever's own quantity:
# the chain drafter end -> head is on every c1 step). Then the leader's last lever SAI line before each window's end and after it (heads
# issued before their frame, the sends' ms after the issue) and D60's 'drafter's end -> its next head issued' if RADIANCE_PP_POST_PHASES is on.
import datetime, glob, gzip, json, os, re, statistics, sys
d = sys.argv[1]; keep = sys.argv[2:]
w = {}
for l in open(os.path.join(d, "marks.jsonl")):
    m = json.loads(l)
    if m.get("section") == "mb": w.setdefault(m["name"], {})[m["ev"]] = m["t"]
win = []
for nm, x in w.items():
    if "start" in x and "end" in x and (not keep or any(nm.startswith(k) for k in keep)):
        n = int(re.match(r"c(\d+)", nm).group(1)); a, b = x["start"], x["end"]
        win.append((nm, a + 0.1 * (b - a), b - 0.1 * (b - a), n, a, b))
win.sort(key=lambda t: t[1])
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
if not logs: sys.exit("no engine-deepseek-p*.log.gz in " + d)
ts = lambda s: datetime.datetime.fromisoformat(s[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
steps, sai, d60 = [], [], []
pat = re.compile(r"(\S+)Z I lane (\d+) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)")
for l in gzip.open(logs[-1], "rt", errors="replace"):
    m = pat.match(l)
    if m:
        steps.append((ts(m.group(1)), int(m.group(2)), m.group(4), int(m.group(5)), int(m.group(6)))); continue
    if "whole heads issued before their frame was sent" in l:
        k = re.search(r"pipeline: (\d+) whole heads.*after the ranks' issue ([0-9.]+) ms a head", l)
        if k: sai.append((ts(l.split("Z ")[0]), int(k.group(1)), float(k.group(2))))
    elif "tp8 loop D60)" in l and "drafter's end -> its next head issued" in l:
        k = re.search(r"the drafter's end -> its next head issued ([0-9.]+) / ([0-9.]+)", l)
        if k: d60.append((ts(l.split("Z ")[0]), float(k.group(1)), float(k.group(2))))
nxt = {}
for i in range(len(steps) - 1, -1, -1):
    t, ln = steps[i][0], steps[i][1]
    steps[i] = steps[i] + (nxt.get(ln),)
    nxt[ln] = t
def q(v, p): return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
print("window                 rows/lane  n    p10 ms   p50 ms   p90 ms   rows/step | SAI heads in window, ms a head after issue | D60 end->head p50")
for nm, a, b, n, a0, b0 in win:
    want = max(1, n // 2)
    per = sorted((s[5] - s[0]) * 1e3 for s in steps if a <= s[0] <= b and s[2] == "decode" and s[3] == want and s[5])
    rows = [s[4] for s in steps if a <= s[0] <= b and s[2] == "decode" and s[3] == want]
    s0 = [x for x in sai if x[0] <= a0]; s1 = [x for x in sai if x[0] <= b0 + 65]
    sh = (s1[-1][1] - (s0[-1][1] if s0 else 0)) if s1 else 0
    sm = s1[-1][2] if s1 else float("nan")
    dd = [x[1] for x in d60 if a0 <= x[0] <= b0 + 10]
    print("%-22s %4d %6d %8.2f %8.2f %8.2f %8.2f   | %6d %.3f | %s" % (nm, want, len(per), q(per, .1), q(per, .5), q(per, .9),
          statistics.mean(rows) if rows else float("nan"), sh, sm, ("%.2f" % statistics.median(dd)) if dd else "-"))
