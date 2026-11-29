#!/usr/bin/env python3
"""prbcost.py LEADER_LOG.gz [T0 T1] -- zero-card read of lever PRB's eviction cost on one AgentX run (prb track, 29.11.).
Per live line (0.25 s): run / wait / kv / decode_tps / experts vram units / resident / h2d / stream; PRB ENTER / LEAVE events.
Prints: PRB-held share of the window, decode_tps and residency held vs out (by run bucket), residency by 2-min window,
'after-LEAVE' recovery, the h2d + in-place stream rates, and refused-step counts."""
import sys, gzip, re
from datetime import datetime
f = sys.argv[1]
T0 = sys.argv[2] if len(sys.argv) > 2 else None
T1 = sys.argv[3] if len(sys.argv) > 3 else None
rx = {k: re.compile(r' ' + k + r'=([0-9.]+)') for k in ('run', 'wait', 'kv', 'decode_tps', 'prefill_tps', 'h2d', 'stream', 'promo', 'demo')}
rv = re.compile(r'experts vram=(\d+) pinned=(\d+).*?resident=([0-9.]+)%')
def ts(l):
    return datetime.strptime(l[:26], '%Y-%m-%dT%H:%M:%S.%f').timestamp()
rows = []; ev = []; refused = 0; first_harness = None
held = False
for l in gzip.open(f, 'rt', errors='replace'):
    if len(l) < 27 or l[4] != '-': continue
    if 'lever PRB: ENTER' in l or 'idle entry' in l and 'lever PRB' in l and 'ENTER' in l:
        held = True; ev.append((ts(l), 'E')); continue
    if 'lever PRB: LEAVE' in l:
        held = False; ev.append((ts(l), 'L')); continue
    if 'the step is refused' in l: refused += 1; continue
    if ' live step=' not in l: continue
    m = rv.search(l)
    if not m: continue
    d = {k: (float(x.group(1)) if (x := r.search(l)) else 0.0) for k, r in rx.items()}
    d['t'] = ts(l); d['vram'] = int(m.group(1)); d['pinned'] = int(m.group(2)); d['res'] = float(m.group(3)); d['held'] = held
    rows.append(d)
if not rows: print('no live lines'); sys.exit()
# window: from the first line with run >= 8 (harness load) to the last with run >= 8, unless given
if T0: t0 = datetime.strptime(T0, '%Y-%m-%dT%H:%M:%S').timestamp()
else: t0 = next(r['t'] for r in rows if r['run'] >= 8)
if T1: t1 = datetime.strptime(T1, '%Y-%m-%dT%H:%M:%S').timestamp()
else: t1 = max(r['t'] for r in rows if r['run'] >= 8)
W = [r for r in rows if t0 <= r['t'] <= t1]
dur = t1 - t0
def wmean(rs, k):
    return sum(r[k] for r in rs) / len(rs) if rs else float('nan')
nE = sum(1 for t, k in ev if k == 'E' and t0 <= t <= t1)
hs = [r for r in W if r['held']]; os_ = [r for r in W if not r['held']]
print(f"window {datetime.fromtimestamp(t0):%H:%M:%S}-{datetime.fromtimestamp(t1):%H:%M:%S} (log clock) = {dur/60:.1f} min, {len(W)} live lines; PRB ENTERs {nE}, held {100*len(hs)/len(W):.1f} % of lines; refused steps {refused}")
units = W[0]['vram'] + W[0]['pinned']
print(f"units a node (rank lines' sum): {units}; vram mean {wmean(W,'vram'):.0f} (held {wmean(hs,'vram'):.0f} / out {wmean(os_,'vram'):.0f}); resident mean {wmean(W,'res'):.1f} % (held {wmean(hs,'res'):.1f} / out {wmean(os_,'res'):.1f})")
print(f"decode_tps mean {wmean(W,'decode_tps'):.0f} (held {wmean(hs,'decode_tps'):.0f} / out {wmean(os_,'decode_tps'):.0f}); run mean {wmean(W,'run'):.1f}, wait mean {wmean(W,'wait'):.1f}, kv mean {wmean(W,'kv'):.2f}")
for lo, hi in ((0, 8), (8, 16), (16, 25), (25, 99)):
    b = [r for r in W if lo <= r['run'] < hi]
    bh = [r for r in b if r['held']]; bo = [r for r in b if not r['held']]
    if not b: continue
    print(f"  run {lo:2d}-{hi-1:2d}: {100*len(b)/len(W):5.1f} % of time; decode_tps held {wmean(bh,'decode_tps'):6.0f} (n {len(bh):5d}) / out {wmean(bo,'decode_tps'):6.0f} (n {len(bo):5d}); resident held {wmean(bh,'res'):5.1f} / out {wmean(bo,'res'):5.1f} %")
# 2-min windows
print("  2-min windows: start  res%  vram  decode_tps  run  wait  held%  h2d GB/s  stream GB/s")
w = 120.0; s = t0
while s < t1:
    b = [r for r in W if s <= r['t'] < s + w]
    if len(b) > 2:
        dh = (b[-1]['h2d'] - b[0]['h2d']) / (b[-1]['t'] - b[0]['t']) / 1e9
        dst = (b[-1]['stream'] - b[0]['stream']) / (b[-1]['t'] - b[0]['t']) / 1e9
        print(f"   +{(s-t0)/60:4.0f} min {wmean(b,'res'):5.1f} {wmean(b,'vram'):5.0f} {wmean(b,'decode_tps'):8.0f} {wmean(b,'run'):5.1f} {wmean(b,'wait'):5.1f} {100*sum(r['held'] for r in b)/len(b):5.0f} {dh:8.1f} {dst:8.1f}")
    s += w
# total decode tokens (integral of decode_tps) held vs out
dec_h = dec_o = 0.0
for a, b in zip(W, W[1:]):
    dt = b['t'] - a['t']
    if dt > 5: continue
    if a['held']: dec_h += a['decode_tps'] * dt
    else: dec_o += a['decode_tps'] * dt
th = sum(b['t'] - a['t'] for a, b in zip(W, W[1:]) if a['held'] and b['t'] - a['t'] <= 5)
to = sum(b['t'] - a['t'] for a, b in zip(W, W[1:]) if not a['held'] and b['t'] - a['t'] <= 5)
print(f"decode tokens (integral): held {dec_h/1e3:.0f}k over {th:.0f} s = {dec_h/max(th,1):.0f}/s; out {dec_o/1e3:.0f}k over {to:.0f} s = {dec_o/max(to,1):.0f}/s")
