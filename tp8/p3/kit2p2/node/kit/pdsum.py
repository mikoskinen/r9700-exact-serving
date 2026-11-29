#!/usr/bin/env python3
# pdsum.py RUNDIR (lq232-tp4-pdsplit, 21.11.2026): the D (kit oracle.py O1) / M (kit mb) / P (kit cold, ds41_tests.py prefill x N) numbers of
# one start in one place: per N the D and M cells (tok/s, tokens / ms a decode step from /metrics, acceptance, requests started / ended
# and prefill tokens inside the D window), D vs M (means of the cells), the P cells; reads mb.jsonl, mb/o1-*.txt, cold.jsonl, pf/*.txt.
import sys, os, json, glob, statistics as st, collections
D = sys.argv[1]
M = collections.defaultdict(list); O = collections.defaultdict(list)
for l in open(os.path.join(D, "mb.jsonl")):
    x = json.loads(l)
    if x["name"].endswith("-warm"): print("warm %-10s %.1f tok/s (discarded)" % (x["name"], x["agg_dec_tps"])); continue
    M[x["n"]].append(x)
for f in sorted(glob.glob(os.path.join(D, "mb", "o1-*.txt"))):
    for l in open(f):
        if l.startswith("ORACLE "): x = json.loads(l[7:]); O[x["n"]].append(x)
for n in sorted(set(M) | set(O)):
    for x in O[n]:
        print("D c%-2d %-9s %.1f tok/s | %.2f tok / %.1f ms a decode step, acceptance %.3f | window %.1f s: started %d, ended %d, prefill tok %d, no first token at the window %d, last first token %.2f s, TTFT p50 %s s, prompt p50 %s, errors %d" % (
            n, x["name"], x["agg_dec_tps"], x["tok_per_decode_step"], x["ms_decode_step"], x["acceptance"], x["window_s"], x["started_in_window"], x["ended_in_window"],
            x["prefill_tok"], x["no_first_token_at_window"], x["first_token_last_s"] or -1, x["ttft_p50"], x["prompt_p50"], x["errors"]))
    for x in M[n]:
        print("M c%-2d %-9s %.1f tok/s | %.2f tok / %.1f ms a decode step, acceptance %.3f | window %.1f s, %d requests, prefill tok %d (%.0f a newcomer), TTFT p50 %s s, per-stream p50 %s, errors %d" % (
            n, x["name"], x["agg_dec_tps"], x["tok_per_decode_step"], x["ms_decode_step"], x["acceptance"], x["window_s"], x["requests"], x["prefill_tok"],
            x["prefill_tok"] / max(1, (x.get("mix_client") or {}).get("newcomers") or x["requests"]), x["ttft_p50"], x["per_stream_dec_p50"], x["errors"]))
    if O[n] and M[n]:
        d = st.mean(x["agg_dec_tps"] for x in O[n]); m = st.mean(x["agg_dec_tps"] for x in M[n])
        dt = st.mean(x["tok_per_decode_step"] for x in O[n]); mt = st.mean(x["tok_per_decode_step"] for x in M[n])
        dm = st.mean(x["ms_decode_step"] for x in O[n]); mm = st.mean(x["ms_decode_step"] for x in M[n])
        da = st.mean(x["acceptance"] for x in O[n]); ma = st.mean(x["acceptance"] for x in M[n])
        adj = "" if da == 0 else " | ARITHMETIC acceptance-matched D = D x M's / D's tokens a step = %.1f (%+.1f %% vs M)" % (d * mt / dt, 100 * (d * mt / dt / m - 1))
        print("=> c%d D %.1f vs M %.1f tok/s = %+.1f %% | tok a step %.2f vs %.2f | ms a decode step %.1f vs %.1f | acceptance %.3f vs %.3f%s" % (
            n, d, m, 100 * (d / m - 1), dt, mt, dm, mm, da, ma, adj))
for f in [os.path.join(D, "cold.jsonl")]:
    if os.path.exists(f):
        for l in open(f):
            x = json.loads(l); print("P(i) cold %d: %d prompt tokens, cached %s, TTFT %.2f s = %.0f tok/s" % (x["depth"], x["prompt_tokens"], x["cached"], x["ttft"], x["prompt_tokens"] / x["ttft"]))
for nm in ("pf1", "pf4", "pf8"):
    r = []
    for f in sorted(glob.glob(os.path.join(D, "pf", nm + "-[0-9]*.txt"))):
        for l in open(f):
            if l.startswith("J "): r.append(json.loads(l[2:]))
    if not r: continue
    t = sorted(x["ttft"] for x in r if x.get("ttft")); p = sum(x["prompt_tokens"] or 0 for x in r)
    ln = [float(l.split()[1]) for l in open(os.path.join(D, "pf", nm + "-launch.txt"))]
    print("P(ii) %s: %d prompts x %s tokens, cached %s, TTFT p50 %.3f / max %.3f s, launches spread %.3f s; sum prompt / max TTFT = %.0f tok/s" % (
        nm, len(r), sorted(set(x["prompt_tokens"] for x in r)), sorted(set(x["cached"] for x in r)), st.median(t), t[-1], ln[-1] - ln[0], p / t[-1]))
