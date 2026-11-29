#!/usr/bin/env python3
# oracle-grp.py N GEN CTX WARM DUR NAME OUTDIR [G] (DECODE track 18.11., = oracle.py with newcomers arriving in GROUPS of G (default 2):
# N / G group workers, each sends G requests at once and starts its next group when all G ended -- the BG lane then takes G prompts a
# step; the upper bound of batching newcomers into one BG pass, LEAN MODEL 3). oracle.py's own header:
# oracle.py N GEN CTX WARM DUR NAME OUTDIR (gpu02; tp8 loop TEST side 18.11., FINDINGS F41 / F42 upper-bound cells): N closed-loop streams on
# the running pair (mb.py's prompts / stream / metrics; ignore_eos, temperature 0, max_tokens GEN, ~CTX-token code prompt + task, fresh nonce);
# window [WARM, DUR] s by the engine's /metrics (mb.py mdelta). O1 = GEN so large that no request ends inside the window and every prompt is
# admitted before it (prefill tokens in the window ~0, 0 requests started in it); O2 = GEN 512 with CTX ~4 (a ~16-token prompt + task: churn
# without the prompt work). One line 'ORACLE {json}'; appends {"name", "t0", "t1", "n"} to OUTDIR/oracle-windows.jsonl for steps.py.
import importlib.util, json, sys, threading, time, statistics, urllib.request
n, gen, ctx, warm, dur, name, od = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6], sys.argv[7]
grp = int(sys.argv[8]) if len(sys.argv) > 8 else 2
spec = importlib.util.spec_from_file_location("mbmod", "/home/mikoskinen/gpu/ds41/mb.py"); mb = importlib.util.module_from_spec(spec); spec.loader.exec_module(mb)
with urllib.request.urlopen(mb.URL + "/v1/models", timeout=60) as r: mb.MODEL = json.load(r)["data"][0]["id"]
stop = threading.Event(); recs = []; sends = []
def one(i, k):
    q = f"# req {time.time_ns()} {i}\n" + mb.text(int(ctx * 3.9), i * 11 + k) + "\n\n" + mb.TASKS[(i + k) % len(mb.TASKS)]
    t0 = time.time(); stp = []; sends.append((t0, stp))
    try:
        r = mb.stream([{"role": "user", "content": q}], gen, stamps=stp, extra={"ignore_eos": True, "temperature": 0}); r["w"] = i; r["t_end"] = time.time(); recs.append(r)
    except Exception as e:
        recs.append(dict(err=str(e)[:200], t0=t0, t_end=time.time()))
def worker(gi):
    k = 0
    while not stop.is_set():
        ts_ = [threading.Thread(target=one, args=(gi * grp + j, k), daemon=True) for j in range(grp)]
        for t in ts_: t.start()
        for t in ts_: t.join()
        k += 1
th = [threading.Thread(target=worker, args=(g,), daemon=True) for g in range(n // grp)]
ts = time.time()
for t in th: t.start()
time.sleep(warm); b = mb.metrics(); tw0 = time.time()
time.sleep(dur - warm); m = mb.metrics(); tw1 = time.time()
stop.set()
dd = mb.mdelta(b, m)
first = [x for x in sends if x[0] < tw0]
res = dict(name=name, n=n, grp=grp, gen=gen, ctx=ctx, window_s=round(tw1 - tw0, 1), agg_dec_tps=round(dd["dec_tok"] / (tw1 - tw0), 1),
           started_in_window=sum(1 for x in sends if tw0 <= x[0] < tw1), ended_in_window=sum(1 for r in recs if tw0 <= r.get("t_end", 0) < tw1),
           first_token_last_s=round(max(x[1][0] - ts for x in first if x[1]), 2) if any(x[1] for x in first) else None,
           no_first_token_at_window=sum(1 for x in first if not x[1] or x[1][0] > tw0),
           ttft_p50=round(statistics.median(x[1][0] - x[0] for x in sends if x[1]), 2) if any(x[1] for x in sends) else None,
           requests=len(recs), errors=sum(1 for r in recs if r.get("err")), prompt_p50=statistics.median(r["prompt"] for r in recs if r.get("prompt")) if any(r.get("prompt") for r in recs) else None, **dd)
print("ORACLE " + json.dumps(res), flush=True)
open(od + "/oracle-windows.jsonl", "a").write(json.dumps(dict(name=name, t0=tw0 + 0.1 * (tw1 - tw0), t1=tw1 - 0.1 * (tw1 - tw0), n=n)) + "\n")
import os; os._exit(0)   # the open streams close; the server cancels them (ncmb3 --mode win's exit)
