#!/usr/bin/env python3
# oraclewin.py N GEN CTXS NAME OUTDIR WINDOWS (gpu02; tp8 loop DECODE round 84, COORD 18:43): kit/oracle.py's O1 cell with SEVERAL windows
# on the SAME sequences -- N closed-loop streams (mb.py's prompts / stream / metrics; ignore_eos, temperature 0, max_tokens GEN, ~CTX-token
# code prompt + task, fresh nonce; CTXS a comma list, stream i takes CTXS[i % len]) are started; the warm-up ends ADAPTIVELY when every
# stream has its first token (then SETTLE s more; MAXWARM s at most, else the windows run anyway and say how many were still prefilling);
# then each window "name=JSON=SECONDS" (WINDOWS: space-separated) POSTs JSON to /admin/fn4, waits until it is in force (<= 60 s), and
# reads the engine's /metrics over SECONDS. One prefill serves every window, so an A / B / A' of a plugin switch at 64k-128k contexts costs
# the prompts once (the contexts grow by the reply, ~25 tok/s a stream). One line 'ORACLE {json}' a window (name NAME-window); appends
# {"name", "t0", "t1", "n"} to OUTDIR/oracle-windows.jsonl for steps.py (DLANES=2: full rows = N / 2 a decode lane).
# Env: SETTLE (10), MAXWARM (900), DS41_URL (mb.py's URL). GEN must outlast warm + windows (no request may end: 'ended_in_window' 0).
import importlib.util, json, os, sys, threading, time, statistics, urllib.request
n, gen, name, od = int(sys.argv[1]), int(sys.argv[2]), sys.argv[4], sys.argv[5]
ctxs = [int(c) for c in sys.argv[3].split(",")]
wins = []
for w in " ".join(sys.argv[6:]).split():
    a, j, s = w.split("=", 2); wins.append((a, json.loads(j), float(s)))
spec = importlib.util.spec_from_file_location("mbmod", "/home/mikoskinen/gpu/ds41/mb.py"); mb = importlib.util.module_from_spec(spec); spec.loader.exec_module(mb)
if os.environ.get("DS41_URL"): mb.URL = os.environ["DS41_URL"]
with urllib.request.urlopen(mb.URL + "/v1/models", timeout=60) as r: mb.MODEL = json.load(r)["data"][0]["id"]
stop = threading.Event(); recs = []; sends = []
def worker(i):
    k = 0
    while not stop.is_set():
        q = f"# req {time.time_ns()} {i}\n" + mb.text(int(ctxs[i % len(ctxs)] * 3.9), i * 11 + k) + "\n\n" + mb.TASKS[(i + k) % len(mb.TASKS)]
        t0 = time.time(); stp = []; sends.append((t0, stp, i))
        try:
            r = mb.stream([{"role": "user", "content": q}], gen, stamps=stp, extra={"ignore_eos": True, "temperature": 0}); r["w"] = i; r["t_end"] = time.time(); recs.append(r)
        except Exception as e:   # a failed stream: named once on stderr, then 1 s before the next try (no hot loop)
            recs.append(dict(err=str(e)[:200], t0=t0, t_end=time.time()))
            if sum(1 for x in recs if x.get("err")) == 1: print("stream error: %s" % str(e)[:300], file=sys.stderr, flush=True)
            time.sleep(1)
        k += 1
def fn4_get():
    with urllib.request.urlopen(mb.URL + "/admin/fn4", timeout=10) as r: return json.load(r).get("switches", {})
def fn4_set(sw):   # True once every switch reads back; False when the server refuses (the window then runs on the switches as they are)
    req = urllib.request.Request(mb.URL + "/admin/fn4", json.dumps(sw).encode(), {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=30).read()
    except Exception as e:
        print("fn4 %s refused: %s" % (json.dumps(sw), str(e)[:200]), file=sys.stderr, flush=True)
        return False
    for _ in range(120):
        g = fn4_get()
        if all(g.get(k) == v for k, v in sw.items()): return True
        time.sleep(0.5)
    return False
th = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
ts = time.time()
for t in th: t.start()
settle, maxwarm = float(os.environ.get("SETTLE", "10")), float(os.environ.get("MAXWARM", "900"))
while time.time() - ts < maxwarm:
    if len(sends) >= n and all(x[1] for x in sends[:n]): break
    time.sleep(1)
admitted_s = round(time.time() - ts, 1); waiting = sum(1 for x in sends[:n] if not x[1])
time.sleep(settle)
for wn, sw, dur in wins:
    ok = fn4_set(sw) if sw else True
    b = mb.metrics(); tw0 = time.time()
    time.sleep(dur); m = mb.metrics(); tw1 = time.time()
    dd = mb.mdelta(b, m)
    res = dict(name=name + "-" + wn, n=n, gen=gen, ctxs=ctxs, switches=sw, in_force=ok, all_first_token_s=admitted_s, waiting_at_warm_end=waiting,
               window_s=round(tw1 - tw0, 1), agg_dec_tps=round(dd["dec_tok"] / (tw1 - tw0), 1),
               started_in_window=sum(1 for x in sends if tw0 <= x[0] < tw1), ended_in_window=sum(1 for r in recs if tw0 <= r.get("t_end", 0) < tw1),
               reply_tokens_at_window_start_p50=statistics.median(sum(1 for s in x[1] if s < tw0) for x in sends[:n]),
               requests=len(recs), errors=sum(1 for r in recs if r.get("err")), **dd)
    print("ORACLE " + json.dumps(res), flush=True)
    open(od + "/oracle-windows.jsonl", "a").write(json.dumps(dict(name=name + "-" + wn, t0=tw0 + 0.1 * (tw1 - tw0), t1=tw1 - 0.1 * (tw1 - tw0), n=n)) + "\n")
stop.set()
os._exit(0)   # the open streams close; the server cancels them (ncmb3 --mode win's exit)
