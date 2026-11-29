#!/usr/bin/env python3
# steps.py RUN_DIR [WINDOWS.jsonl] (gpu02; tp8 loop TEST side 18.11., README LEAN MODEL 1 / TESTING.md SMALL DECODE LEVERS): per window
# (marks.jsonl mb cells + optional extra windows {"name", "t0", "t1", "n"}), from the leader's lane-step lines
# ("<ts>Z I lane L step N KIND n_seq= n_tok="): the full-row decode lane steps (KIND decode, n_seq = the cell's streams / the decode lanes)
# -- p50 ms of a full-row lane step (the same lane's next line minus its own) and their count; and the share of full-row steps.
import json, re, sys, os, gzip, glob, datetime, statistics
d = sys.argv[1]; extra = sys.argv[2] if len(sys.argv) > 2 else None
LANES = int(os.environ.get("DLANES", "2"))
win = []
mp = os.path.join(d, "marks.jsonl")
if os.path.exists(mp):
    w = {}
    for l in open(mp):
        m = json.loads(l)
        if m.get("section") == "mb": w.setdefault(m["name"], {})[m["ev"]] = m["t"]
    for nm, x in w.items():
        if "start" in x and "end" in x:
            n = int(re.match(r"c(\d+)", nm).group(1)); a, b = x["start"], x["end"]
            win.append((nm, a + 0.1 * (b - a), b - 0.1 * (b - a), n))
if extra and os.path.exists(extra):
    for l in open(extra):
        x = json.loads(l); win.append((x["name"], x["t0"], x["t1"], int(x["n"])))
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
st = []
for l in src:
    m = re.match(r"(\S+)Z I lane (\d) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)", l)
    if m: st.append((datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp(), int(m.group(2)), m.group(4), int(m.group(5)), int(m.group(6))))
nxt = {}
by = {}
for i, x in enumerate(st): by.setdefault(x[1], []).append(x)
for ln, ls in by.items():
    for p, q in zip(ls, ls[1:]): nxt[(ln, p[0])] = q[0] - p[0]
for nm, a, b, n in sorted(win, key=lambda z: z[1]):
    full = n // LANES if n >= LANES else n
    dec = [x for x in st if a <= x[0] <= b and x[2] == "decode"]
    fr = [x for x in dec if x[3] == full and (x[1], x[0]) in nxt]
    per = [nxt[(x[1], x[0])] * 1000 for x in fr]
    rows = [x[4] for x in fr]
    print("STEPS %s: full-row (n_seq %d) decode lane steps %d of %d decode lane steps (%.0f %%): p50 %.1f ms a lane step (p10 %.1f / p90 %.1f), rows a step p50 %s" % (
        nm, full, len(fr), len(dec), 100.0 * len(fr) / max(1, len(dec)), statistics.median(per) if per else float("nan"),
        sorted(per)[len(per) // 10] if per else float("nan"), sorted(per)[(9 * len(per)) // 10] if per else float("nan"), statistics.median(rows) if rows else "-"))
