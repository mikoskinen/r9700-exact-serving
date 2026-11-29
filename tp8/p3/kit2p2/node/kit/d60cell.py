#!/usr/bin/env python3
# d60cell.py RUN_DIR (gpu02; DECODE round 47, 21.11., QUEUE D60; image ds41-dev-d3e31698 and later, leader env RADIANCE_PP_POST_PHASES=1 +
# the kit's RADIANCE_PP_BGRATE_LINE_S): per mb cell (marks.jsonl window) the leader's 'two-node pipeline: the leader host after a decode lane's
# collect, by phase over the last S s (tp8 loop D60)' window lines whose whole window lies inside the cell, combined by their chain counts:
# mean ms of each phase (commit, the drafter's end on the card, drafter finish, bookkeeping, the loop until the lane plans, plan, release +
# ship, the ranks' issue), the host part = the drafter's end -> the lane's next head issued (its p50 range over the windows), the share of
# chains whose drafter ended before the host waited, and the card-side gap (the drafter's end -> the head's issue) of the chains during
# which another lane's X2 had landed (% of the cell's windows = the upper bound of the leader card's idle the host path causes). Prints D60CELL lines. Standard library only; reads the gz'd engine log,
# else docker logs of the running 'deepseek' container.
import gzip, glob, json, os, re, sys, datetime
d = sys.argv[1]
win = {}
for l in open(os.path.join(d, "marks.jsonl")):
    m = json.loads(l)
    if m.get("section") == "mb": win.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
F = r"([\d.]+) / ([\d.]+)"
rx = re.compile(r"^(\S+)Z .*the leader host after a decode lane's collect, by phase over the last ([\d.]+) s \(tp8 loop D60\): (\d+) chains "
                r"\((\d+) not closed\); p50 / mean ms -- commit " + F + r", the drafter's end \(card\) " + F + r" \(([\d.]+) % had ended "
                r"before the wait\), drafter finish " + F + r", bookkeeping " + F + r", the loop until the lane plans " + F + r", plan " + F +
                r", release \+ ship " + F + r", the ranks' issue " + F + r"; the drafter's end -> its next head issued " + F +
                r", collect -> head issued " + F + r"; another lane's X2 had landed at the drafter's end in ([\d.]+) % of chains: "
                r"([\d.]+) ms from their drafter's end to their next head's issue")
def ts(s): return datetime.datetime.fromisoformat(s[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
NAMES = ["commit", "drafter end", "finish", "book", "loop", "plan", "ship", "issue", "HOST (drafter end -> head)", "collect -> head"]
L = []
for l in src:
    m = rx.search(l)
    if not m: continue
    g = m.groups()
    t, ws, n, nc = ts(g[0]), float(g[1]), int(g[2]), int(g[3])
    pm = [(float(g[4 + 2 * k]), float(g[5 + 2 * k])) for k in range(2)]
    ended = float(g[8])
    pm += [(float(g[9 + 2 * k]), float(g[10 + 2 * k])) for k in range(8)]
    L.append(dict(t=t, ws=ws, n=n, nc=nc, pm=pm, ended=ended, x2p=float(g[25]), x2ms=float(g[26])))
print(f"D60 LINES {len(L)}")
for name, w in sorted(win.items(), key=lambda x: x[1].get("start", 0)):
    a, b = w.get("start", 0), w.get("end", 0)
    inside = [x for x in L if x["t"] - x["ws"] >= a - 0.5 and x["t"] <= b + 0.5 and x["n"] > 0]
    if not inside:
        print(f"D60CELL {name}: no whole window line inside the cell (RADIANCE_PP_POST_PHASES=1 not set on the leader, or the period "
              f"RADIANCE_PP_BGRATE_LINE_S is longer than half the cell)"); continue
    n = sum(x["n"] for x in inside)
    span = sum(x["ws"] for x in inside)
    mean = [sum(x["pm"][k][1] * x["n"] for x in inside) / n for k in range(10)]
    p50 = [x["pm"][8][0] for x in inside]
    ended = sum(x["ended"] * x["n"] for x in inside) / n
    x2p = sum(x["x2p"] * x["n"] for x in inside) / n
    x2ms = sum(x["x2ms"] for x in inside)
    parts = ", ".join(f"{NAMES[k]} {mean[k]:.3f}" for k in range(8))
    print(f"D60CELL {name} ({len(inside)} windows, {span:.1f} s, {n} chains, {sum(x['nc'] for x in inside)} not closed): mean ms {parts}; "
          f"{NAMES[8]} mean {mean[8]:.3f} (window p50 {min(p50):.2f}..{max(p50):.2f}; minus the ranks' issue = the card-side gap before the "
          f"head's first packet ~{mean[8] - mean[7]:.3f}), {NAMES[9]} mean {mean[9]:.3f}; drafter ended before "
          f"the wait {ended:.0f} %; another lane's X2 landed at the drafter's end {x2p:.1f} % of chains, {x2ms:.1f} ms from their drafter's end to their next head's issue = "
          f"{100.0 * x2ms / (1000.0 * span):.2f} % of the windows (the leader card's idle bound)")
