#!/usr/bin/env python3
"""pfx32.py OUTDIR [--prefixes 8] [--streams 32] [--depth 100000] [--gen 256] [--tail 600] (MXFP4 TP8 agent 26.11.; runs on gpu02)
The milestone's 32-stream long-context cell (coordinator 13:5x, scaled back): 32 streams over P distinct ~DEPTH-token prefixes
(P x DEPTH > the KVRAM slot cache, so prefix hits are restored from KVRAM's host mirror), each request = its prefix + a short
stream-unique tail, greedy, GEN tokens out (ignore_eos). Steps: POST /reset_prefix_cache; warm each prefix once (cold, 1 token out,
sequential: the prefix KV lands in the pool / host mirror); /stats snapshot; the 32 streams at once; /stats snapshot.
Writes OUTDIR/pfx32.jsonl (one line a request: prefix, stream, prompt / cached tokens, TTFT, decode tok/s, finish) and prints
'PFX32 {json}': warm TTFTs, the 32 requests' cached share, TTFT p50 / p90 / max, aggregate decode tok/s over the window,
per-stream p50. Standard library + ~/gpu/ds41/ds41_tests.py (text_chars, chat) only; never changes power / fans."""
import argparse, importlib.util, json, os, statistics, threading, time, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--prefixes", type=int, default=8)
ap.add_argument("--streams", type=int, default=32); ap.add_argument("--depth", type=int, default=100000)
ap.add_argument("--gen", type=int, default=256); ap.add_argument("--tail", type=int, default=600)
ap.add_argument("--url", default="http://127.0.0.1:8090")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
spec = importlib.util.spec_from_file_location("t", os.path.expanduser("~/gpu/ds41/ds41_tests.py"))
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t); t.MODEL = t.model_id()
CPT = 3.95
def post(path):
    req = urllib.request.Request(a.url + path, data=b"", method="POST"); urllib.request.urlopen(req, timeout=60).read()
def stats(name):
    with urllib.request.urlopen(a.url + "/stats", timeout=30) as r: open(os.path.join(a.out, name), "wb").write(r.read())
pref = ["# pfx32 session %d\n" % p + t.text_chars(int(a.depth * CPT), offset=p * (len(t.SRC) // max(a.prefixes, 1))) for p in range(a.prefixes)]
def tail(s): return ("\n\n[stream %d] " % s) + t.text_chars(int(a.tail * CPT), offset=(len(t.SRC) - 1 - 7 * s) % len(t.SRC)) + \
    "\n\nWrite a detailed technical review of the code above."
def ask(msgs, n):
    t0 = time.time(); r = t.chat({"messages": msgs, "max_tokens": n, "temperature": 0.0, "reasoning_effort": "none",
                                  "ignore_eos": True}, timeout=7200)
    u = r.get("usage") or {}; ttft = r.get("ttft") or r.get("time_to_first_token")
    return {"wall": time.time() - t0, "ttft": ttft, "prompt": u.get("prompt_tokens"),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", u.get("cached_tokens")),
            "tokens": u.get("completion_tokens"), "finish": r.get("finish_reason") or r.get("finish")}
post("/reset_prefix_cache")
warm = []
for p in range(a.prefixes):
    w = ask([{"role": "user", "content": pref[p] + "\n\nSay OK."}], 1); w["prefix"] = p; warm.append(w)
stats("st-w0.json"); res = [None] * a.streams; t0 = time.time()
def run(s):
    p = s % a.prefixes
    r = ask([{"role": "user", "content": pref[p] + tail(s)}], a.gen); r.update(prefix=p, stream=s); res[s] = r
th = [threading.Thread(target=run, args=(s,)) for s in range(a.streams)]
[x.start() for x in th]; [x.join() for x in th]; T = time.time() - t0; stats("st-w1.json")
with open(os.path.join(a.out, "pfx32.jsonl"), "w") as f:
    for r in warm + res: f.write(json.dumps(r) + "\n")
ok = [r for r in res if r and r.get("tokens")]
tt = sorted(r["ttft"] for r in ok if r.get("ttft") is not None)
dec = [r["tokens"] / max(r["wall"] - (r.get("ttft") or 0), 1e-3) for r in ok]
q = lambda v, f: v[min(len(v) - 1, int(f * len(v)))] if v else None
print("PFX32 " + json.dumps({"prefixes": a.prefixes, "streams": a.streams, "depth": a.depth, "gen": a.gen,
      "warm_ttft_s": [round(w["ttft"] or w["wall"], 2) for w in warm], "answered": len(ok),
      "cached_share": round(sum(r.get("cached") or 0 for r in ok) / max(sum(r.get("prompt") or 0 for r in ok), 1), 4),
      "ttft_p50_s": q(tt, .5), "ttft_p90_s": q(tt, .9), "ttft_max_s": tt[-1] if tt else None, "window_s": round(T, 1),
      "agg_out_tok_s": round(sum(r["tokens"] for r in ok) / T, 1), "per_stream_decode_p50": round(statistics.median(dec), 1) if dec else None}))
