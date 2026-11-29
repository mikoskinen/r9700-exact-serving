#!/usr/bin/env python3
# burstread.py LEADER_LOG_GZ [MIN_TOKENS] [T0 T1] (tp8 loop PREFILL round 78) -- a BURST of long cold prompts beside decode (kit/lc32.sh's lc32l /
# lc24l cells: 32 x 64k / 24 x 128k sent at once, each stream decoding once its first token is in): per prompt of >= MIN_TOKENS (default 32768)
# whose lanes line falls in [T0, T1] (UTC epoch seconds; default: the whole log) -- its first token's time, plan -> first token, the wait at the
# scheduler, chunks / lent / MIXED chunks beside decode rows (P59), its lane's plans that did not admit it by why (P68) -- and over the burst:
# prompt tokens / s from the first arrival to the last first token, how many were planned (in flight) at once, and the steps that carried
# their rows: home MIXED steps (rows a step, decode rows beside), BG-lane prefill steps, from the lane step lines (RADIANCE_LOG_STEPS=1:
# printed at the tail issue). Read-only; no card. PREFILL round 80: + the prompts' LBG pieces (P59b) and of them LBT's (R79) / LBW's span pieces
# (P79b, fn4 pp_long_bg + 64) from their lanes lines.
import gzip, re, sys
from datetime import datetime, timezone
LOG = sys.argv[1]; MIN = int(sys.argv[2]) if len(sys.argv) > 2 else 32768
T0 = float(sys.argv[3]) if len(sys.argv) > 4 else 0.0; T1 = float(sys.argv[4]) if len(sys.argv) > 4 else 1e18
def ts(s):
    return datetime.strptime(s[:26], '%Y-%m-%dT%H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
lanes = re.compile(r"^(\S+)Z I lanes: request (\d+)'s prompt of (\d+) tokens: (\d+) chunk\(s\) planned by its lane (-?\d+), (\d+) lent.*?"
                   r"first token ([0-9.]+) ms; at the scheduler ([0-9.-]+) ms")
stepl = re.compile(r"^(\S+)Z I lane (\d+) step (\d+) (prefill|MIXED|decode) n_seq=(\d+) n_tok=(\d+)(.*)$")
P, steps = [], []
for l in gzip.open(LOG, 'rt', errors='replace'):
    if ' n_seq=' in l and ' step ' in l:
        m = stepl.match(l)
        if m and m.group(4) != 'decode':
            t = ts(m.group(1))
            if T0 - 600 <= t <= T1:
                ents = re.findall(r"q=(\d+) ctx=(\d+)( \(lane \d+'s\))?", m.group(7))
                big = sum(int(q) for q, c, o in ents if int(q) > 64)
                dec = sum(int(q) for q, c, o in ents if int(q) <= 64)
                steps.append(dict(t=t, lane=int(m.group(2)), kind=m.group(4), n_tok=int(m.group(6)), big=big, dec=dec,
                                  lent=any(o for q, c, o in ents if int(q) > 64)))
        continue
    if ' I lanes: request ' not in l: continue
    m = lanes.match(l)
    if not m or int(m.group(3)) < MIN: continue
    t = ts(m.group(1))
    if not (T0 <= t <= T1): continue
    why = {}
    if '; tp8 loop P68: ' in l:
        body = l.split("; tp8 loop P68: its lane's plans that did not admit it: ", 1)[-1].split(';', 1)[0].strip()
        if body != 'none':
            for part in body.split(', '):
                k, _, v = part.rpartition(' ')
                if v.isdigit(): why[k] = why.get(k, 0) + int(v)
    p59 = re.search(r"tp8 loop P59: (\d+) of its (\d+) home chunk\(s\) in MIXED steps beside ([0-9.]+) decode sequence\(s\) / ([0-9.]+) row", l)
    lbg = re.search(r"lever LBG \(fn4 pp_long_bg, tp8 loop P59b\): (\d+) piece", l)
    lbt = re.search(r"; LBT \(\+ 16, tp8 loop R79\): (\d+) of the pieces", l)
    lbw = re.search(r"; LBW \(\+ 64, tp8 loop P79b\): (\d+) of the pieces", l)
    P.append(dict(lbg=int(lbg.group(1)) if lbg else 0, lbt=int(lbt.group(1)) if lbt else 0, lbw=int(lbw.group(1)) if lbw else 0,
                  t=t, id=int(m.group(2)), tok=int(m.group(3)), chunks=int(m.group(4)), lane=int(m.group(5)), lent=int(m.group(6)),
                  p2t=float(m.group(7)) / 1e3, sched=float(m.group(8)) / 1e3, why=why,
                  mixed=int(p59.group(1)) if p59 else 0, home=int(p59.group(2)) if p59 else 0, beside=float(p59.group(3)) if p59 else 0.0))
if not P: sys.exit('no prompt of >= %d tokens in the window' % MIN)
P.sort(key=lambda r: r['t'])
arr = [r['t'] - r['p2t'] - r['sched'] for r in P]
first, last = min(arr), max(r['t'] for r in P)
tok = sum(r['tok'] for r in P)
print(f"burst: {len(P)} prompts of >= {MIN} tokens ({tok:,} tokens, mean {tok / len(P):,.0f}); first arrival -> last first token {last - first:.1f} s "
      f"= {tok / (last - first):,.0f} prompt tok/s (a lone cold 64k on BEST: 4.17 s = 15.7k tok/s)")
for q in (0.0, 0.25, 0.5, 0.75, 1.0):
    k = min(len(P) - 1, int(q * (len(P) - 1)))
    r = P[k]
    print(f"  first token #{k + 1}: {r['t'] - first:7.1f} s after the first arrival; its plan -> token {r['p2t']:.1f} s, at the scheduler {r['sched']:.1f} s, "
          f"{r['chunks']} chunks, {r['lent']} lent, {r['mixed']} of {r['home']} home chunks in MIXED steps beside {r['beside']:.1f} decode seqs")
n = len(P)
print(f"  means: plan -> token {sum(r['p2t'] for r in P) / n:.1f} s, at the scheduler {sum(r['sched'] for r in P) / n:.1f} s, chunks {sum(r['chunks'] for r in P) / n:.1f}, "
      f"lent {sum(r['lent'] for r in P) / n:.1f}, home MIXED {sum(r['mixed'] for r in P) / n:.1f} of {sum(r['home'] for r in P) / n:.1f}; "
      f"LBG pieces {sum(r['lbg'] for r in P) / n:.1f} (of them LBT's {sum(r['lbt'] for r in P) / n:.1f}, LBW span pieces {sum(r['lbw'] for r in P) / n:.1f})")
W = {}
for r in P:
    for k, v in r['why'].items(): W[k] = W.get(k, 0) + v
if W: print("  plans that did not admit them (P68, summed): " + ', '.join(f"{k} {v}" for k, v in sorted(W.items(), key=lambda x: -x[1])))
# in flight: planned (arrival + sched) .. first token
ev = sorted([(a + r['sched'], 1) for a, r in zip(arr, P)] + [(r['t'], -1) for r in P])
cur = mx = 0; area = 0.0; prev = ev[0][0]
for t, d in ev:
    area += cur * (t - prev); prev = t; cur += d; mx = max(mx, cur)
print(f"  prompts planned and not yet at their first token: max {mx}, mean {area / (last - first):.1f} over the burst")
S = [s for s in steps if first <= s['t'] <= last]
mixed = [s for s in S if s['kind'] == 'MIXED' and s['big'] > 0]
pf = [s for s in S if s['kind'] == 'prefill' and s['big'] > 0]
dur = last - first
if mixed:
    print(f"  MIXED steps with prompt rows: {len(mixed)} ({len(mixed) / dur:.2f}/s), prompt rows a step {sum(s['big'] for s in mixed) / len(mixed):,.0f}, "
          f"decode rows beside {sum(s['dec'] for s in mixed) / len(mixed):.1f}; prompt rows {sum(s['big'] for s in mixed):,} ({sum(s['big'] for s in mixed) / dur:,.0f}/s)")
if pf:
    print(f"  prefill steps (no decode rows): {len(pf)} ({len(pf) / dur:.2f}/s), rows a step {sum(s['big'] for s in pf) / len(pf):,.0f}, of them on BG lanes / lent "
          f"{sum(1 for s in pf if s['lent'])}; prompt rows {sum(s['big'] for s in pf):,} ({sum(s['big'] for s in pf) / dur:,.0f}/s)")
