#!/usr/bin/env python3
"""linkwin.py RUNDIR [RANKS] -- XPF 29.11.: the leader's link counters (live lines) per 120-s window over the whole run: GB/s a rank
of mover h2d, d2h and priced in-place stream, plus decode tok/s from the live line (decode_tps) as printed."""
import datetime, gzip, re, sys
d = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 4
pat = re.compile(r'^(\S+) live step=(\d+) .*?decode_tps=([\d.]+).*? link ar=(\d+) h2d=(\d+) d2h=(\d+)(?: stream=(\d+))?')
rows = []
for line in gzip.open(d + '/engine-deepseek-p1.log.gz', 'rt', errors='replace'):
    m = pat.match(line)
    if not m: continue
    ts = m.group(1).rstrip('Z')[:26]
    t = datetime.datetime.fromisoformat(ts).timestamp()
    rows.append((t, int(m.group(2)), float(m.group(3)), int(m.group(5)), int(m.group(6)), int(m.group(7) or 0)))
W = 120.0; i = 0; out = []
while i < len(rows):
    j = i
    while j < len(rows) and rows[j][0] - rows[i][0] < W: j += 1
    if j >= len(rows): break
    a, b = rows[i], rows[j]; dt = b[0] - a[0]
    dec = sum(r[2] for r in rows[i:j]) / max(1, j - i)
    out.append((a[0], dt, b[1] - a[1], dec, (b[3] - a[3]) / 1e9 / R / dt, (b[4] - a[4]) / 1e9 / R / dt, (b[5] - a[5]) / 1e9 / R / dt))
    i = j
t0 = out[0][0] if out else 0
print('| t+ s | steps | decode tok/s (mean of live) | h2d GB/s/rk | d2h GB/s/rk | stream GB/s/rk | sum |')
print('|---|---|---|---|---|---|---|')
for o in out:
    print('| %.0f | %d | %.0f | %.2f | %.2f | %.2f | %.2f |' % (o[0] - t0, o[2], o[3], o[4], o[5], o[6], o[4] + o[5] + o[6]))
