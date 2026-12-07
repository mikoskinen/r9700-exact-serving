#!/usr/bin/env python3
# pfN.py -- cold prefill beside N decoding requests.
# mb.py's pf phase generalised: N closed-loop decode streams (mb.py's code prompts + tasks, server-default sampling,
# reasoning_effort medium = thinking on) + ONE fresh cold prompt of D tokens (a unique nonce first = no prefix reuse; thinking on,
# chat_template_kwargs thinking true + reasoning_effort high; max_tokens 1). Per cell: prefill tok/s (prompt / TTFT), the decoders'
# chunk rate before vs during the prefill (decode_kept), the longest gap a decoder saw, and the engine's steps / ms a step over the prefill.
# Usage: pfN.py URL OUT.jsonl [--reps 2] [--sizes 16000,64000,130000] [--ns 0,1,2,4]
import argparse, json, sys, threading, time
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mb  # mb.py beside this file; only URL / MODEL are set here

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("out")
ap.add_argument("--reps", type=int, default=2); ap.add_argument("--sizes", default="16000,64000,130000"); ap.add_argument("--ns", default="0,1,2,4")
ap.add_argument("--warm", type=float, default=25); ap.add_argument("--ctx", type=int, default=1000); ap.add_argument("--gen", type=int, default=512)
a = ap.parse_args()
mb.URL = a.url.rstrip("/")
import urllib.request
with urllib.request.urlopen(mb.URL + "/v1/models", timeout=60) as _r:
    mb.MODEL = json.load(_r)["data"][0]["id"]
THINK = {"chat_template_kwargs": {"thinking": True, "reasoning_effort": "high"}}


def cell(n, size, rep):
    stop = threading.Event(); recs = []; stamps = {i: [] for i in range(n)}
    th = mb.closed_loop(n, 0, a.ctx, a.gen, stop, recs, stamps) if n else []
    time.sleep(a.warm if n else 8)
    b = mb.metrics()
    q = f"# pfN {time.time_ns()} n{n} r{rep}\n" + mb.text(int(size * 3.9), 777 + rep) + "\n\nSummarise the code above in one sentence."
    r = mb.stream([{"role": "user", "content": q}], 1, effort=None, extra=THINK)
    m = mb.metrics()
    p0, p1 = r["t0"], r["t0"] + (r["ttft"] or 0)
    time.sleep(10); stop.set()
    for t in th:
        t.join(timeout=900)
    allst = sorted(s for v in stamps.values() for s in v)
    before = [s for s in allst if p0 - 20 <= s < p0]; during = [s for s in allst if p0 <= s < p1]
    rb = len(before) / 20.0; rd = len(during) / max(1e-9, p1 - p0)
    gaps = []
    for v in stamps.values():
        w = [s for s in v if p0 - 1 <= s <= p1 + 1]
        gaps += [y - x for x, y in zip(w, w[1:])]
    d = mb.mdelta(b, m)
    out = dict(rep=rep, n=n, want=size, prompt=r.get("prompt"), ttft=round(r["ttft"], 3) if r.get("ttft") else None,
               prefill_tps=round(r["prompt"] / r["ttft"], 1) if r.get("ttft") and r.get("prompt") else None,
               chunk_rate_before=round(rb, 1) if n else None, chunk_rate_during=round(rd, 1) if n else None,
               decode_kept=round(rd / max(1e-9, rb), 3) if n and rb else None, max_gap_s=round(max(gaps), 2) if gaps else None,
               steps_during=d.get("steps"), ms_step_during=round(1000 * d["busy_s"] / max(1, d["steps"]), 1) if d.get("steps") else None,
               errors=sum(1 for x in recs if "err" in x), t=time.strftime("%H:%M:%S"))
    print(json.dumps(out), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(out) + "\n")


sizes = [int(x) for x in a.sizes.split(",")]; ns = [int(x) for x in a.ns.split(",")]
for rep in range(1, a.reps + 1):
    for size in sizes:
        for n in (ns if rep % 2 else list(reversed(ns))):   # A B / B A order across reps: drift shows as a rep difference
            cell(n, size, rep)
print("PFN DONE", time.strftime("%H:%M:%S"), flush=True)
