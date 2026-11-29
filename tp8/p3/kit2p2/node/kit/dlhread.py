#!/usr/bin/env python3
# dlhread.py RUN_DIR [NAME ..] (DECODE round 87, QUEUE D89 lever DLH = fn4 draft_dcap_n + 200; zero card time): per marks mb window
# (middle 80 %), each decode lane's steps from the leader's step lines ('<ts>Z I lane L step N decode n_seq= n_tok= [i] slot= q= ctx=',
# RADIANCE_LOG_STEPS=1): the WINDOW of its multi-sequence steps (max q - 1 = min(head depth, the deepest stop)) by value, the share at
# the deepest, tokens a lane step (each sequence's ctx advance to its next step) and rows a sequence -- DLH's quantity (lq301 c4: lane 0
# window 5 in 559 / 570, lane 1 window 4 in 395 / 519). Then the window's tokens a decode step over both lanes. NAMEs filter windows.
# Reads RUN_DIR/marks.jsonl + the last RUN_DIR/engine-deepseek-p*.log.gz (or `docker logs -t deepseek`).
import json, re, sys, os, gzip, glob, datetime, collections
d = sys.argv[1]; want = sys.argv[2:]
w = {}
for l in open(os.path.join(d, "marks.jsonl")):
    m = json.loads(l)
    if m.get("section") == "mb": w.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
st = collections.defaultdict(list)   # lane -> [(t, n_seq, [(slot, q, ctx)])]
rx = re.compile(r"(\S+)Z I lane (\d+) step (\d+) decode n_seq=(\d+) n_tok=(\d+)(.*)")
for l in src:
    m = rx.match(l)
    if not m: continue
    t = datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
    qs = [(int(a), int(b), int(c)) for a, b, c in re.findall(r"slot=(\d+) q=(\d+) ctx=(\d+)", m.group(6))]
    st[int(m.group(2))].append((t, int(m.group(4)), qs))
for nm, x in sorted(w.items(), key=lambda z: z[1].get("start", 0)):
    if "start" not in x or "end" not in x or (want and not any(k in nm for k in want)): continue
    a, b = x["start"], x["end"]; a, b = a + 0.1 * (b - a), b - 0.1 * (b - a)
    parts = []; tt = ts = 0
    for lane in sorted(st):
        ss = st[lane]; win = collections.Counter(); toks = steps = rows = seqs = 0
        for i, (t, n, qs) in enumerate(ss):
            if not (a <= t <= b) or not qs or i + 1 >= len(ss): continue
            nctx = {s: c for s, _, c in ss[i + 1][2]}
            k = sum(nctx[s] - c for s, q, c in qs if s in nctx and nctx[s] > c)
            toks += k; steps += 1; rows += sum(q for _, q, _ in qs); seqs += len(qs)
            if n >= 2: win[max(q for _, q, _ in qs) - 1] += 1
        if not steps: continue
        tt += toks; ts += steps
        nm2 = sum(win.values()); top = max(win) if win else 0
        parts.append("lane %d: %d steps, %.2f tok a step, %.2f rows a sequence; multi-sequence windows %s (%d at %d = %.0f %%)" % (
            lane, steps, toks / steps, rows / max(1, seqs), " ".join("%d:%d" % kv for kv in sorted(win.items())), win.get(top, 0), top,
            100.0 * win.get(top, 0) / max(1, nm2)))
    if parts: print("DLH %s: %s | both lanes %.2f tok a step" % (nm, " || ".join(parts), tt / max(1, ts)))
