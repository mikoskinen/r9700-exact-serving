#!/usr/bin/env python3
# lanesplit.py RUN_DIR (TEST n9r9 23.11., COORD 22:43 low-load hunt; zero card time): per mb cell window (marks.jsonl, middle 80 %), the leader's decode
# lane steps ("<ts>Z I lane L step N decode n_seq= n_tok=") by n_seq summed over the lanes: share % of each n_seq, the even-split share (n_seq = the
# cell's streams / DLANES) and the mean n_seq a lane -- lq293-ms50 c4: n_seq 2 = 87 %; lq301-ms54 c4: 1 / 2 / 3 = 37 / 37 / 27 %.
import json, re, sys, os, gzip, glob, datetime, collections
d = sys.argv[1]; LANES = int(os.environ.get("DLANES", "2"))
w = {}
for l in open(os.path.join(d, "marks.jsonl")):
    m = json.loads(l)
    if m.get("section") == "mb": w.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
st = []
for l in src:
    m = re.match(r"(\S+)Z I lane (\d) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)", l)
    if m and m.group(4) == "decode":
        st.append((datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp(), int(m.group(2)), int(m.group(5))))
for nm, x in sorted(w.items(), key=lambda z: z[1].get("start", 0)):
    if "start" not in x or "end" not in x: continue
    n = int(re.match(r"c(\d+)", nm).group(1)); a, b = x["start"], x["end"]; a, b = a + 0.1 * (b - a), b - 0.1 * (b - a)
    c = collections.Counter(s[2] for s in st if a <= s[0] <= b)
    tot = sum(c.values())
    if not tot: continue
    full = n // LANES if n >= LANES else n
    mean = sum(k * v for k, v in c.items()) / tot
    print("LANESPLIT %s: %d decode lane steps; n_seq share %% %s; even split (n_seq %d) %.0f %%; mean n_seq a lane step %.2f" % (
        nm, tot, " ".join("%d:%.0f" % (k, 100.0 * v / tot) for k, v in sorted(c.items()) if v / tot >= 0.02), full, 100.0 * c.get(full, 0) / tot, mean))
