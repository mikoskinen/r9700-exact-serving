#!/usr/bin/env python3
"""KVS track: the latent slot cache's prompt-step need over an engine log (read-only).
Each 'lanes: request R's prompt of N tokens: ... first chunk's plan to its first token Y ms' line is printed at the
request's first token; its prompt steps ran in [t - Y, t] and needed its whole sequence (N tokens) resident in the
latent slot cache (KVRAM's rule: a sequence with prompt rows in a step is wholly resident before the pass).
Need(t) = sum of N over the requests whose interval holds t (an upper bound: a sequence grows chunk by chunk)."""
import gzip, re, sys, datetime
pat = re.compile(r"^(\S+) I lanes: request (\d+)'s prompt of (\d+) tokens: .*?first chunk's plan to its first token ([0-9.]+) ms")
iv = []
op = gzip.open if sys.argv[1].endswith('.gz') else open
with op(sys.argv[1], 'rt', errors='replace') as f:
    for ln in f:
        m = pat.match(ln)
        if not m: continue
        ts = datetime.datetime.fromisoformat(m.group(1)[:26].replace('Z', ''))
        t1 = ts.timestamp(); t0 = t1 - float(m.group(4)) / 1000.0
        iv.append((t0, t1, int(m.group(3)), int(m.group(2))))
ev = []
for t0, t1, n, r in iv:
    ev.append((t0, n)); ev.append((t1, -n))
ev.sort()
cur = peak = 0; hist = []; last = None; dur = {}
for t, d in ev:
    if last is not None:
        dur[cur] = dur.get(cur, 0) + (t - last)
    cur += d; last = t
    peak = max(peak, cur)
tot = sum(dur.values())
print(f"requests {len(iv)}, prompt tokens max {max(x[2] for x in iv)}, mean {sum(x[2] for x in iv)/len(iv):.0f}")
print(f"peak concurrent prompt-sequence tokens {peak} ({peak*576/2**30:.2f} GiB at 576 B a token a leader card)")
for q in (0.5, 0.9, 0.99, 0.999, 1.0):
    acc = 0
    for lvl in sorted(dur):
        acc += dur[lvl]
        if acc >= q * tot: print(f"  time-weighted p{q*100:g} (of time with >= 0 prompts): {lvl} tokens"); break
over = lambda L: sum(v for k, v in dur.items() if k > L) / tot * 100
for L in (524288, 1048576, 1572864, 2097152, 3145728):
    print(f"  share of time the need exceeds {L} tokens: {over(L):.2f} %")
