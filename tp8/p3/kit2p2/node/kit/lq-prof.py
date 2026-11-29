#!/usr/bin/env python3
# lq-prof.py RUN_DIR (gpu02): per mb cell (marks.jsonl window, middle 80 %), from the leader's lane-step lines
# ("<ts>Z I lane L step N KIND n_seq= n_tok="): per lane the step period p50 in steady state (no MIXED / prefill step of any lane
# in the 2 s before) and inside the 2 s after a MIXED step; the wall share of gaps between consecutive lane-step lines (any lane)
# < 100 ms / 100-300 ms / > 300 ms; the lane-step count and the MIXED count.
import json, re, sys, os, gzip, glob, datetime, statistics
d = sys.argv[1]
marks = [json.loads(l) for l in open(os.path.join(d, "marks.jsonl"))]
win = {}
for m in marks:
    if m.get("section") == "mb": win.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
st = []
for l in src:
    m = re.match(r"(\S+)Z I lane (\d) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)", l)
    if m: st.append((datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp(), int(m.group(2)), m.group(4), int(m.group(6))))
mbr = {}
if os.path.exists(os.path.join(d, "mb.jsonl")):
    for l in open(os.path.join(d, "mb.jsonl")): x = json.loads(l); mbr[x["name"]] = x
med = lambda v: statistics.median(v) * 1000 if v else float("nan")
for nm, w in win.items():
    if "start" not in w or "end" not in w: continue
    a, b = w["start"], w["end"]; a, b = a + 0.1 * (b - a), b - 0.1 * (b - a)
    s = [x for x in st if a <= x[0] <= b]
    if len(s) < 3: continue
    mixed = [x[0] for x in s if x[2] != "decode"]
    def after_mixed(t): return any(0 <= t - u <= 2.0 for u in mixed)
    out = []
    for ln in sorted(set(x[1] for x in s)):
        ls = [x for x in s if x[1] == ln]
        per_st = [q[0] - p[0] for p, q in zip(ls, ls[1:]) if not after_mixed(q[0])]
        per_mx = [q[0] - p[0] for p, q in zip(ls, ls[1:]) if after_mixed(q[0])]
        out.append("lane %d: %d steps, period p50 steady %.1f ms (n %d) / in the 2 s after a MIXED %.1f ms (n %d)" % (ln, len(ls), med(per_st), len(per_st), med(per_mx), len(per_mx)))
    g = [q[0] - p[0] for p, q in zip(s, s[1:])]
    wall = s[-1][0] - s[0][0]
    b1 = sum(x for x in g if x < 0.1); b2 = sum(x for x in g if 0.1 <= x < 0.3); b3 = sum(x for x in g if x >= 0.3)
    r = mbr.get(nm, {})
    print("%s (%.1f tok/s, %s tok a decode step, %s ms a decode step): middle 80 %% = %.1f s, %d lane steps (%d MIXED / prefill); gaps between lane-step lines: < 100 ms %.1f s (%.0f %%), 100-300 ms %.1f s (%.0f %%, %d), >= 300 ms %.1f s (%.0f %%, %d); %s" % (
        nm, r.get("agg_dec_tps") or 0, r.get("tok_per_decode_step"), r.get("ms_decode_step"), wall, len(s), len(mixed), b1, 100 * b1 / wall, b2, 100 * b2 / wall,
        sum(1 for x in g if 0.1 <= x < 0.3), b3, 100 * b3 / wall, sum(1 for x in g if x >= 0.3), " | ".join(out)))
