# mstep.py RUN_DIR: per mb cell (measured window), lane-0 decode steps with n_seq = the cell's n (merged form): count, p50 ms to the next lane-0 step, rows / tokens
import json, os, re, sys, glob, gzip, datetime, statistics
d = sys.argv[1]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
rx = re.compile(r"(\S+)Z I lane (\d) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)")
st = []
for l in src:
    m = rx.match(l)
    if m: st.append((datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp(), int(m.group(2)), m.group(4), int(m.group(5)), int(m.group(6))))
for f in sorted(glob.glob(os.path.join(d, "mb", "*-st-w0.json"))):
    name = os.path.basename(f)[:-len("-st-w0.json")]
    try:
        t0 = json.load(open(f))["now_ms"] / 1000.0; t1 = json.load(open(f.replace("-w0", "-w1")))["now_ms"] / 1000.0
    except Exception: continue
    n = int(re.match(r"c(\d+)", name).group(1))
    l0 = [s for s in st if s[1] == 0 and t0 <= s[0] <= t1]
    ms = []; tok = []
    for a, b in zip(l0, l0[1:]):
        if a[2] == "decode" and a[3] > n // 2 + 1: ms.append((b[0] - a[0]) * 1000); tok.append(a[4])
    if ms: print("MSTEP %s: lane-0 decode steps with n_seq > %d (merged form): %d, p50 %.1f ms (p10 %.1f / p90 %.1f), n_tok p50 %d" % (name, n // 2 + 1, len(ms), statistics.median(ms), sorted(ms)[len(ms)//10], sorted(ms)[len(ms)*9//10], statistics.median(tok)))
    else: print("MSTEP %s: no lane-0 decode step with n_seq %d" % (name, n))
