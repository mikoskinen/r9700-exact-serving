#!/bin/bash
# lq-row.sh NAME [LABEL]: the numbers of one loop run (base screen, or variant LABEL) as one line for RESULTS.md
N=${1:?NAME}; LB=${2:-b1}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop
timeout 60 ssh gpu02 "cd $R/$N && python3 - $LB" <<'P'
import json, sys, re, os, datetime
lb = sys.argv[1]
mb = [json.loads(l) for l in open("mb.jsonl")] if os.path.exists("mb.jsonl") else []
def agg(n):
    r = [d for d in mb if d.get("name") == "c%d-%s" % (n, lb)]
    return ("%.1f (acc %.2f, %.1f ms/step)" % (r[0]["agg_dec_tps"], r[0].get("acceptance") or 0, r[0].get("ms_decode_step") or 0)) if r else "--"
idt = open("identity.txt").read() if os.path.exists("identity.txt") else ""
if lb == "b1":
    a1 = re.search(r"a1-vs-ref: (\w+: \d+ of \d+)", idt); ck = re.search(r"check answer vs ov1: (\w+)", idt)
    ct = re.search(r"^cold-16000 text vs ov1: (\w+)", idt, re.M)
    a1s = (a1.group(1) if a1 else "--") + ", check " + (ck.group(1) if ck else "--")
else:
    a1 = re.search(r"a1-%s-vs-ref: (\w+: \d+ of \d+)" % re.escape(lb), idt); ct = re.search(r"variant %s cold-16000 text vs ov1: (\w+)" % re.escape(lb), idt)
    a1s = a1.group(1) if a1 else "--"
cold = [json.loads(l) for l in open("cold.jsonl")] if os.path.exists("cold.jsonl") else []
log = open("run.log").read().splitlines()
# the cold row of this label: base = the first cold 16000, a variant = the one after its VARIANT line
k = 0
if lb != "b1":
    vi = [i for i, l in enumerate(log) if "VARIANT %s:" % lb in l]
    k = sum(1 for l in log[:vi[0]] if re.search(r"cold 16000 \(reset", l)) if vi else 99
c16 = [c for c in cold if c.get("depth") == 16000]
cs = ("%.2f s" % c16[k]["ttft"]) if len(c16) > k else "--"
t0 = log[0][:19]; t1 = log[-1][:19]
mins = (datetime.datetime.fromisoformat(t1) - datetime.datetime.fromisoformat(t0)).total_seconds() / 60
err = [l for l in log if "engine error lines" in l]
print("a1 %s | c8 %s | c16 %s | c32 %s | cold16k %s / %s | %s | %.0f min (log %s..%s UTC)" % (a1s, agg(8), agg(16), agg(32), cs, ct.group(1) if ct else "--", err[-1][20:] if err else "", mins, t0[11:16], t1[11:16]))
P
