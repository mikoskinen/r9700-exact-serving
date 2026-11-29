#!/usr/bin/env python3
"""linkcells.py RUNDIR [RANKS] -- XPF track 29.11.: per-cell host link traffic on the LEADER node from the engine's own cumulative
live lines (liveview.cpp: link h2d = mover copies [promotions, PRB swaps, stage lists], d2h = mover demotions that write back,
stream = heat's priced in-place reads of pooled units [miss bytes x passes; a unit re-read per 64-row item counts once],
ar = rank 0's collective bytes) differenced over marks.jsonl's cells. Sums over the node's ranks; RANKS (default 4) divides.
Output: one row a cell: wall s, decode tok (mb.jsonl dec_tok) / steps, GB a rank, GB/s a rank, MB a rank a step."""
import datetime, gzip, json, re, sys
d = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 4
pat = re.compile(r'^(\S+) live step=(\d+) .*? link ar=(\d+) h2d=(\d+) d2h=(\d+)(?: stream=(\d+))?')
rows = []
for line in gzip.open(d + '/engine-deepseek-p1.log.gz', 'rt', errors='replace'):
    m = pat.match(line)
    if not m: continue
    ts = m.group(1).rstrip('Z'); ts = ts[:26] if '.' in ts else ts
    t = datetime.datetime.fromisoformat(ts).replace(tzinfo=datetime.timezone.utc).timestamp()
    rows.append((t, int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6) or 0)))
def at(t):
    best = None
    for r in rows:
        if r[0] <= t: best = r
        else: break
    return best
marks = [json.loads(l) for l in open(d + '/marks.jsonl') if l.strip()]
mb = {}
try:
    for l in open(d + '/mb.jsonl'):
        if l.strip():
            j = json.loads(l); mb[j.get('tag', '').replace('mx4tp8-', '')] = j
except OSError: pass
st = {}
print('| cell | wall s | steps | dec tok | h2d GB/rk | d2h GB/rk | stream GB/rk | ar GB | h2d GB/s/rk | d2h GB/s/rk | stream GB/s/rk | h2d MB/rk/step | stream MB/rk/step |')
print('|---|' + '---|' * 12)
for k in marks:
    if k['section'] not in ('mb', 'cold', 'id'): continue
    key = (k['section'], k['name'])
    if k['ev'] == 'start': st[key] = k['t']; continue
    if key not in st: continue
    a, b = at(st[key]), at(k['t'])
    if not a or not b: continue
    w = k['t'] - st[key]; steps = b[1] - a[1]
    g = lambda i: (b[i] - a[i]) / 1e9
    h2d, d2h, stm, ar = g(3) / R, g(4) / R, g(5) / R, g(2)
    dt = mb.get(k['name'], {}).get('dec_tok', '')
    ps = lambda x: '%.1f' % (x * 1e3 / steps) if steps else '-'
    print('| %s:%s | %.1f | %d | %s | %.1f | %.1f | %.1f | %.1f | %.2f | %.2f | %.2f | %s | %s |' % (k['section'], k['name'], w, steps, dt,
          h2d, d2h, stm, ar, h2d / w, d2h / w, stm / w, ps(h2d), ps(stm)))
