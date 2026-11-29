#!/usr/bin/env python3
# lq-sum.py RUN_DIR (run on gpu02): one compact summary of a loop run for a RESULTS row: identity lines, every mb cell
# (tok/s, distance to the target), the stall counter per cell (stalls.py's rule), every cold cell (TTFT, tok/s, text),
# the leader's per-prompt lane lines and the engine's stall line over the run, KV tokens, error counts.
import json, re, sys, os, gzip, glob, datetime
d = sys.argv[1]
TGT = {16: 637.0, 32: 756.0}
PT = {16000: 15777, 64000: 65650, 130000: 131137}
CT = {16000: 1.70, 64000: 5.66, 130000: 11.29}
out = []
idt = open(os.path.join(d, "identity.txt")).read() if os.path.exists(os.path.join(d, "identity.txt")) else ""
out.append("identity: " + " | ".join(l.strip() for l in idt.splitlines() if l.strip()))
mb = [json.loads(l) for l in open(os.path.join(d, "mb.jsonl"))] if os.path.exists(os.path.join(d, "mb.jsonl")) else []
marks = [json.loads(l) for l in open(os.path.join(d, "marks.jsonl"))] if os.path.exists(os.path.join(d, "marks.jsonl")) else []
win = {}
for m in marks:
    if m.get("section") != "mb": continue
    win.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
lines = []
if logs:
    lines = gzip.open(logs[-1], "rt", errors="replace").read().splitlines()
else:
    lines = os.popen("docker logs -t deepseek 2>&1").read().splitlines()
steps = []
for l in lines:
    m = re.match(r"(\S+)Z I lane (\d) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)", l)
    if m: steps.append((datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp(), m.group(4), int(m.group(6))))
for r in mb:
    nm = r["name"]; n = r.get("n"); v = r.get("agg_dec_tps") or 0
    s = ""
    w = win.get(nm, {})
    if "start" in w and "end" in w:
        st = [x for x in steps if w["start"] <= x[0] <= w["end"]]
        g = [b[0] - a[0] for a, b in zip(st, st[1:]) if b[0] - a[0] > 0.1]
        span = (st[-1][0] - st[0][0]) if st else 0
        s = "; stalls %d / %.1f s of %.1f s" % (len(g), sum(g), span)
    t = TGT.get(n)
    out.append("mb %s: %.1f tok/s%s%s (acc %s, %s ms/step, TTFT p50 %s, %s req, %s err)" % (nm, v, " (target %d: %+.1f %%)" % (t, 100 * (v / t - 1)) if t else "", s,
               r.get("acceptance"), r.get("ms_decode_step"), r.get("ttft_p50"), r.get("requests"), r.get("errors")))
cold = [json.loads(l) for l in open(os.path.join(d, "cold.jsonl"))] if os.path.exists(os.path.join(d, "cold.jsonl")) else []
for c in cold:
    dp = c.get("depth"); tt = c.get("ttft") or 0
    pt = PT.get(dp, 0)
    out.append("cold %s: %.2f s = %.0f tok/s (target %.2f s: %+.1f %%) %s" % (dp, tt, pt / tt if tt else 0, CT.get(dp, 0), 100 * (tt / CT[dp] - 1) if dp in CT and tt else 0,
               json.dumps({k: c[k] for k in c if k in ("prompt_tokens", "text_md5", "gen_tokens", "finish")})))
for l in lines:
    if re.search(r"lanes: request \d+'s prompt", l): out.append("PROMPT " + l[:700])
for l in lines:
    if "over the run" in l or "not lent / waited" in l or "lane steps' model parts" in l or "planning rounds" in l: out.append("STOPLINE " + l[:900])
for l in lines:
    if re.search(r"KV capped", l): out.append("KV " + l[:300])
e = sum(1 for l in lines if re.search(r"Z E |^E ", l))
out.append("leader E lines %d" % e)
print("\n".join(out))
