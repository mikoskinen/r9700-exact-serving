#!/usr/bin/env python3
# proflayer.py LOG(.gz) RANK T0 T1 [LAYERS] (tp8 loop PREFILL track round 33, 20.11.2026): the --profile-ops tables of RANK in a
# docker -t log are cumulative; this differences the last table that ends at or before T0 (epoch s, or an ISO time) against the
# last one that ends at or before T1 and prints the window BY LAYER: each op instance is put on the layer of its first weight
# ('blk.N.'), an op without a blk weight on the layer of the nearest blk op declared before it (op index order = declaration
# order, layer by layer), ops before layer 0's first op on 'pre'. Prints PLAYER lines (layer, op instances, max calls in the window =
# passes that ran the layer, ms, ms a call of its busiest op) and, for LAYERS (e.g. 21-31, default every layer with calls), PLOP
# lines (layer-range total by op name: calls, ms, us a call) -- e.g. the decoder layers of a cold prompt's cone passes
# (layers past PSK's first run only there) against a body layer. The window must hold whole passes (tables at step ends).
import gzip, re, sys, datetime, collections
path, rank = sys.argv[1], int(sys.argv[2])
def ep(s):
    try: return float(s)
    except ValueError: return datetime.datetime.fromisoformat(s.replace("Z", "")[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
t0, t1 = ep(sys.argv[3]), ep(sys.argv[4])
sel = None
if len(sys.argv) > 5:
    a, _, b = sys.argv[5].partition("-"); sel = set(range(int(a), int(b or a) + 1))
ts = lambda s: datetime.datetime.fromisoformat(s[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
row = re.compile(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(dev|host)\s+(\S+)\s+([\d.]+)\s+(\S+)\s+(.*?)\s+#(\d+)\s+(\S+)\s*$")
f = gzip.open(path, "rt", errors="replace") if path.endswith(".gz") else open(path, errors="replace")
tables, cur = [], None
for l in f:
    if len(l) < 32 or l[4] != "-": continue
    t, body = l[:30], l[31:].rstrip("\n")
    m = re.match(r"\s*per-op timing, rank (\d+)\.", body)
    if m: cur = {} if int(m.group(1)) == rank else None; continue
    if cur is None: continue
    if re.match(r"^\s+total\s+[\d.]+", body): tables.append((ts(t), cur)); cur = None; continue
    m = row.match(body)
    if m: cur[int(m.group(9))] = (int(m.group(1)), float(m.group(2)), m.group(7), m.group(10))
a = [x for x in tables if x[0] <= t0 + 1e-6]; b = [x for x in tables if x[0] <= t1 + 1e-6]
if not b: sys.exit("PLAYER no table ends at or before T1")
A = a[-1][1] if a else {}; B = b[-1][1]
print("PLAYER window: table at %.3f -> %.3f (%d tables of rank %d in the log)" % (a[-1][0] if a else 0.0, b[-1][0], len(tables), rank))
lay_of, last = {}, "pre"
for i in sorted(set(A) | set(B)):
    w = (B.get(i) or A.get(i))[3]
    m = re.match(r"blk\.(\d+)\.", w)
    if m: last = int(m.group(1))
    lay_of[i] = last
per = collections.defaultdict(lambda: [0, 0, 0.0, 0.0, ""])   # layer -> [instances, max calls, ms, busiest ms, busiest op]
byop = collections.defaultdict(lambda: [0, 0.0])
tot = 0.0
for i, (c, ms, op, w) in B.items():
    c0, ms0 = (A[i][0], A[i][1]) if i in A else (0, 0.0)
    dc, dm = c - c0, ms - ms0
    if dc <= 0: continue
    L = lay_of[i]; p = per[L]
    p[0] += 1; p[1] = max(p[1], dc); p[2] += dm; tot += dm
    if dm > p[3]: p[3], p[4] = dm, op
    if sel is None or (isinstance(L, int) and L in sel): byop[op][0] += dc; byop[op][1] += dm
print("PLAYER total %.3f ms in the window" % tot)
for L in sorted(per, key=lambda x: -1 if x == "pre" else x):
    p = per[L]
    print("PLAYER layer %s: %d op instances, %d calls max (passes), %.3f ms (%.3f ms a pass); busiest %s %.3f ms" %
          (L, p[0], p[1], p[2], p[2] / max(p[1], 1), p[4], p[3]))
for op, (c, ms) in sorted(byop.items(), key=lambda x: -x[1][1]):
    print("PLOP %s: %d calls, %.3f ms, %.1f us a call" % (op, c, ms, 1000.0 * ms / max(c, 1)))
