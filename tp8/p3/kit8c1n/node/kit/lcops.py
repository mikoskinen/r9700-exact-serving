#!/usr/bin/env python3
# lcops.py STAMPS.csv LANES.log WINDOWS.jsonl A B [TOP] (tp8 loop DECODE round 85, QUEUE LC2) -- ONE node's stamped card time BY OP in two
# oracle windows (kit/lcx.sh / lc32.sh: RUN_DIR/lcx/oracle-windows.jsonl, names like lc32s-d / lc32l-d), per full-row decode lane step
# of the leader (LANES.log = the leader's engine log or 'docker logs -t deepseek' text, .gz ok: its 'I lane L step S decode n_seq= n_tok='
# lines; full rows = the window's n / 2). Env OFF = THIS node's stamp clock -> epoch seconds (the stamp file's ns are that clock).
# Prints, a window: lane steps, rows a step, the card's busy union a lane step; per family (d77pass.py's FAM) and per kernel short name:
# us a lane step as the SUM of kernel durations + calls a lane step, ranked by B - A. Middle 80 % of each window.
import csv, gzip, json, os, re, sys, datetime, collections
S, LG, WF, A, B = sys.argv[1:6]; TOP = int(sys.argv[6]) if len(sys.argv) > 6 else 25
off = float(os.environ["OFF"])
win = {w["name"]: w for w in map(json.loads, open(WF))}
FAM = [("recv", r"stage_recv"), ("experts", r"exl3r4d_gemm_(x3d|k25|pdx|kernel)|exl3r4d_prep"), ("router", r"router_"),
       ("allreduce", r"r4d_ar_"), ("indexer", r"index_"), ("attention", r"attn|latent|tsk|sparse_sink|kv_store|window_store|entry_store|compress|qsa_|softmax_pool"),
       ("sort/gather", r"scatter|gather|moe_"), ("send/copy", r"stage_send|ring|xpush|copy"), ("dense", r"gg_|gemm|wmk|wk3|gemv"),
       ("mix_split", r"mix_split"), ("norm/mhc/rope", r"norm|collapse|mix_|rope|mhc|hc_"),
       ("drafter-own", r"dspark|dspx|xm_w|mxil|mx_mr|walk|conf_")]
REX = [(n, re.compile(p, re.I)) for n, p in FAM]
def fam(k): return next((n for n, x in REX if x.search(k)), "other")
def short(k):
    for pat in (r"_ZN12_GLOBAL__N_1(\d+)", r"_Z(\d+)", r"_ZN\d+r4d_\w+?(\d+)"):
        m = re.match(pat, k)
        if m:
            n = int(m.group(1)); return k[m.end():][:n]
    return k[:50]
op = gzip.open if LG.endswith(".gz") else open
lanes = []
with op(LG, "rt", errors="replace") as fh:
    for l in fh:
        m = re.match(r"(\S+)Z I lane (\d) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)", l)
        if m: lanes.append((datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp(), m.group(4), int(m.group(5)), int(m.group(6))))
R = {}
for nm in (A, B):
    w = win[nm]; a, b = w["t0"], w["t1"]; a, b = a + 0.1 * (b - a), b - 0.1 * (b - a)
    full = int(w["n"]) // 2
    dec = [x for x in lanes if a <= x[0] <= b and x[1] == "decode"]
    fr = [x for x in dec if x[2] == full]
    R[nm] = dict(a=a, b=b, W0=int((a - off) * 1e9), W1=int((b - off) * 1e9), steps=len(dec), full=len(fr),
                 rows=(sum(x[3] for x in fr) / len(fr)) if fr else float("nan"), k=collections.Counter(), c=collections.Counter(), busy=0)
iv = {nm: [] for nm in R}
with open(S) as fh:
    for r in csv.reader(fh):
        if len(r) < 8 or not r[6].isdigit(): continue
        s, e = int(r[6]), int(r[7])
        for nm, x in R.items():
            if s >= x["W0"] and e <= x["W1"] and e > s:
                k = short(r[3]); x["k"][k] += (e - s) / 1e3; x["c"][k] += 1; iv[nm].append((s, e))
for nm, x in R.items():
    end, busy = 0, 0
    for s, e in sorted(iv[nm]):
        if e > end: busy += e - max(s, end); end = e
    x["busy"] = busy / 1e3
    n = x["steps"] or 1
    print("LCOPS %s: %.1f s (middle 80 %%), decode lane steps %d (full-row %d, rows a step %.1f), card busy union %.1f us a lane step, "
          "kernels %.1f a lane step" % (nm, x["b"] - x["a"], x["steps"], x["full"], x["rows"], x["busy"] / n, sum(x["c"].values()) / n))
na, nb = (R[A]["steps"] or 1), (R[B]["steps"] or 1)
F = collections.defaultdict(lambda: [0.0, 0.0])
for k, v in R[A]["k"].items(): F[fam(k)][0] += v / na
for k, v in R[B]["k"].items(): F[fam(k)][1] += v / nb
print("LCOPS families, us a lane step (%s -> %s, B - A):" % (A, B))
for f, (u, v) in sorted(F.items(), key=lambda kv: -(kv[1][1] - kv[1][0])):
    print("  %-14s %9.1f -> %9.1f  %+8.1f" % (f, u, v, v - u))
keys = set(R[A]["k"]) | set(R[B]["k"])
rows = sorted(((R[B]["k"][k] / nb - R[A]["k"][k] / na, k) for k in keys), reverse=True)
print("LCOPS kernels, us a lane step (calls a lane step) %s -> %s, the %d largest B - A:" % (A, B, TOP))
for d, k in rows[:TOP]:
    print("  %-44s %-12s %8.1f (%5.1f) -> %8.1f (%5.1f)  %+8.1f" % (k[:44], fam(k), R[A]["k"][k] / na, R[A]["c"][k] / na, R[B]["k"][k] / nb, R[B]["c"][k] / nb, d))
print("LCOPS sum of kernel time a lane step: %.1f -> %.1f us (%+.1f); busy union %.1f -> %.1f us (%+.1f)" % (
    sum(R[A]["k"].values()) / na, sum(R[B]["k"].values()) / nb, sum(R[B]["k"].values()) / nb - sum(R[A]["k"].values()) / na,
    R[A]["busy"] / na, R[B]["busy"] / nb, R[B]["busy"] / nb - R[A]["busy"] / na))
