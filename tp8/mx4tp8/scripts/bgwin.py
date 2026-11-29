#!/usr/bin/env python3
"""bgwin.py RUN (MXFP4 TP8 agent 2, 26.11.): per mb cell window (marks.jsonl section mb), the leader's D32 'decode beside BG steps so far' deltas:
BG steps committed, ms a BG step, decode tokens / s with a BG step in flight and without, share of the window with a BG step in flight."""
import sys, json, re, subprocess, datetime as dt
run = sys.argv[1]; R = "gpu/ds41/exl3-test/runs/xdsm/tp8loop/" + run
marks = [json.loads(l) for l in subprocess.run(["ssh", "-n", "gpu02", "cat " + R + "/marks.jsonl"], capture_output=True, text=True).stdout.splitlines() if l.strip()]
lines = subprocess.run(["ssh", "-n", "gpu02", "zcat " + R + "/engine-deepseek-p1.log.gz | grep -F 'decode beside BG steps so far'"], capture_output=True, text=True).stdout.splitlines()
rx = re.compile(r"^(\S+) .*with a BG step in flight (\d+) in ([\d.]+) s = [\d.]+ tok/s, without (\d+) in ([\d.]+) s .*BG steps committed (\d+) \(([\d.]+) ms a BG step\)")
P = []
for l in lines:
    m = rx.match(l)
    if not m: continue
    t = dt.datetime.fromisoformat(m.group(1)[:26].rstrip("Z")).replace(tzinfo=dt.timezone.utc).timestamp()
    P.append((t, int(m.group(2)), float(m.group(3)), int(m.group(4)), float(m.group(5)), int(m.group(6)), float(m.group(7))))
win = {}
for m in marks:
    if m.get("section") != "mb": continue
    win.setdefault(m.get("name"), {})[m.get("ev")] = m["t"]
def at(t):
    s = [p for p in P if p[0] <= t]
    return s[-1] if s else None
for name, w in win.items():
    if "start" not in w or "end" not in w: continue
    a, b = at(w["start"]), at(w["end"])
    if not a or not b: print("BGWIN %s: no lines" % name); continue
    tw, ts, nw, ns = b[1] - a[1], b[2] - a[2], b[3] - a[3], b[4] - a[4]
    nb = b[5] - a[5]; msb = (b[5] * b[6] - a[5] * a[6]) / nb if nb else 0.0
    print("BGWIN %-7s: BG steps %3d (%.0f ms a BG step); decode with a BG step %5d tok in %5.1f s (%.0f tok/s), without %5d in %5.1f s (%.0f tok/s); BG share %.0f %%"
          % (name, nb, msb, tw, ts, tw / ts if ts else 0, nw, ns, nw / ns if ns else 0, 100 * ts / (ts + ns) if ts + ns else 0))
