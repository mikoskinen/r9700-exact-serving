#!/usr/bin/env python3
# newstall.py RUN_DIR [NAME ..] (DECODE round 87; zero card time): THE DECODE STALL A NEWCOMER CAUSES -- per marks mb window (middle 80 %),
# the stretches with NO lane step planned (consecutive 'lane L step N ...' lines of the leader, any lane, RADIANCE_LOG_STEPS=1) longer
# than GAP ms (default 30; a decode lane step plans every ~12 ms at c4 with two decode lanes), split by whether a request arrived
# ('chat stream from' / 'completion' request lines) within NEAR s (default 0.4) before the stretch ended: per window the arrivals, the
# stall near arrivals (s, ms an arrival), the other stretches, and their share of the window; the next step's kind (decode / home
# prefill / BG prefill). lq293-ms50 c4: 22 arrivals, 103 ms an arrival; lq301-ms54 c4: 145 ms (the 3 + 1 lane's newcomer planned home
# after 269-296 ms). + the leader's 'node idle by stretch' lines (RADIANCE_PP_NODE_IDLE=2, every 10 s) inside the window: its card's
# working % with a BG step in flight vs without (lq293 c4: 67.1-69.2 % vs 91.8-96.5 %, BG in flight 27.7-35.6 % of the time).
# Reads RUN_DIR/marks.jsonl + the last RUN_DIR/engine-deepseek-p*.log.gz (or `docker logs -t deepseek`).
import json, re, sys, os, gzip, glob, datetime, collections
d = sys.argv[1]; want = sys.argv[2:]
GAP = float(os.environ.get("GAP", "30")) / 1000.0; NEAR = float(os.environ.get("NEAR", "0.4"))
w = {}
for l in open(os.path.join(d, "marks.jsonl")):
    m = json.loads(l)
    if m.get("section") == "mb": w.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
steps, arr, idl = [], [], []
rs = re.compile(r"(\S+)Z I lane (\d+) step \d+ (\w+) n_seq=")
ri = re.compile(r"(\S+)Z I two-node pipeline, leader node idle by stretch .*?with a BG step in flight ([\d.]+) s covered \(([\d.]+) % of it\).*?"
                r"-> working ([\d.]+) %; without ([\d.]+) s covered.*?-> working ([\d.]+) %")
for l in src:
    mi = ri.match(l)
    if mi:
        t = datetime.datetime.fromisoformat(mi.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
        idl.append((t, float(mi.group(2)), float(mi.group(4)), float(mi.group(5)), float(mi.group(6))))
        continue
    m = rs.match(l)
    if m:
        t = datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
        steps.append((t, int(m.group(2)), m.group(3)))
    elif " chat stream from " in l or (" completion" in l and " from 127." in l and " req " in l):
        arr.append(datetime.datetime.fromisoformat(l[:26]).replace(tzinfo=datetime.timezone.utc).timestamp())
bg = int(os.environ.get("BGLANE", "2"))
for nm, x in sorted(w.items(), key=lambda z: z[1].get("start", 0)):
    if "start" not in x or "end" not in x or (want and not any(k in nm for k in want)): continue
    a, b = x["start"], x["end"]; a, b = a + 0.1 * (b - a), b - 0.1 * (b - a)
    ss = [s for s in steps if a <= s[0] <= b]
    na = sum(1 for t in arr if a <= t <= b)
    near = collections.Counter(); nearn = collections.Counter(); other = 0.0; othern = 0
    for (t0, l0, k0), (t1, l1, k1) in zip(ss, ss[1:]):
        g = t1 - t0
        if g <= GAP: continue
        last = max([t for t in arr if t <= t1] + [-1e9])
        if t1 - last <= NEAR:
            kind = ("BG " if l1 >= bg else "") + k1
            near[kind] += g; nearn[kind] += 1
        else:
            other += g; othern += 1
    tn = sum(near.values())
    ii = [i for i in idl if x["start"] <= i[0] - 10.0 + 0.5 and i[0] <= x["end"] + 0.5]
    bgs = sum(i[1] for i in ii); nos = sum(i[3] for i in ii)
    idline = ("; leader card (%d idle lines): BG step in flight %.1f s, working %.1f %% vs %.1f %% without" % (
        len(ii), bgs, sum(i[1] * i[2] for i in ii) / bgs if bgs else 0.0, sum(i[3] * i[4] for i in ii) / nos if nos else 0.0)) if ii else ""
    print("NEWSTALL %s: %.1f s, %d lane steps, %d arrivals; no step planned > %.0f ms: near an arrival %d stretches %.2f s (%.0f ms an arrival; next %s), "
          "elsewhere %d %.2f s; %.1f %% of the window" % (nm, b - a, len(ss), na, GAP * 1000, sum(nearn.values()), tn, 1000.0 * tn / max(1, na),
          ", ".join("%s %d / %.2f s" % (k, nearn[k], near[k]) for k in sorted(near)) or "-", othern, other, 100.0 * (tn + other) / max(1e-9, b - a)) + idline)
