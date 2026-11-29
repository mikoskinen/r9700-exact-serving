#!/usr/bin/env python3
# d3p.py LOG.gz MARKS.jsonl CELL [RANK] [DRAFT_IDX] (TEST side 18.11. round 5, audit D3): the leader's cumulative --profile-ops tables (rank
# RANK, default 0) differenced over the mb cell's middle 80 % (marks); instances split into MAIN (idx < DRAFT_IDX) and DRAFTER (idx >= DRAFT_IDX,
# default = the first instance whose geometry names dspark / blk.40-42); per lane step = per call of the main model's first router instance.
# Prints D3PROF (window, lane steps, main ms a step, drafter ms a step) and D3OP lines by (part, op), ms a lane step, slowest first. LIST=1: the instance list.
import gzip, re, sys, json, os, datetime, collections
log, mk, cell = sys.argv[1], sys.argv[2], sys.argv[3]; rank = int(sys.argv[4]) if len(sys.argv) > 4 else 0
ts = lambda s: datetime.datetime.fromisoformat(s[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
row = re.compile(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(dev|host)\s+(\S+)\s+([\d.]+)\s+(\S+)\s+(.*?)\s+#(\d+)\s+(\S+)\s*$")
w = {}
for l in open(mk):
    m = json.loads(l)
    if m.get("section") == "mb" and m.get("name") == cell: w[m["ev"]] = m["t"]
a, b = w["start"], w["end"]; t0, t1 = a + 0.1 * (b - a), b - 0.1 * (b - a)
tables = []; cur = None; geo = {}; steps_l = []
if os.environ.get("DEC") == "1" and os.environ.get("STEPLOG"):   # the follower prints no step lines: take the leader's (NTP-synced wall clocks)
    for l in gzip.open(os.environ["STEPLOG"], "rt", errors="replace"):
        mm = re.search(r"I lane (\d) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)", l)
        if mm and l[4] == "-": steps_l.append((ts(l[:30]), mm.group(3), int(mm.group(5))))
DEC = os.environ.get("DEC") == "1"   # DEC=1: only table-to-table intervals whose lane-step lines (any lane) are all decode
stepre = re.compile(r"I lane (\d) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)")
for l in gzip.open(log, "rt", errors="replace"):
    if len(l) < 32 or l[4] != "-": continue
    t, body = l[:30], l[31:]
    if DEC:
        ms_ = stepre.match(body)
        if ms_: steps_l.append((ts(t), ms_.group(3), int(ms_.group(5)))); continue
    m = re.match(r"\s*per-op timing, rank (\d+)\.", body)
    if m: cur = {} if int(m.group(1)) == rank else None; continue
    if cur is None: continue
    if re.match(r"^\s+total\s+([\d.]+)", body): tables.append((ts(t), cur)); cur = None; continue
    m = row.match(body)
    if m:
        calls, ms, usc, site, join, wait, op, g, idx, wn = m.groups()
        cur[(op, int(idx))] = (int(calls), float(ms), float(wait) * int(calls) / 1000.0); geo[(op, int(idx))] = g + " " + wn
A = [x for x in tables if x[0] <= t0][-1]; B = [x for x in tables if x[0] <= t1][-1]
didx = int(sys.argv[5]) if len(sys.argv) > 5 else min(i for (o, i), g in geo.items() if re.search(r"dspark|blk\.4[0-9]\.", g))
if os.environ.get("LIST"):
    for k in sorted(geo, key=lambda k: k[1]):
        if k[1] >= didx - 40: print(k[1], k[0], geo[k][-80:])
d = {}
pairs = [(A[1], B[1])]; ninfo = ""
if DEC:
    import bisect
    win = [x for x in tables if A[0] <= x[0] <= B[0]]; stt = [x[0] for x in steps_l]; pairs = []; nst = ntok = 0
    for (ta, TA), (tb, TB) in zip(win, win[1:]):
        i0, i1 = bisect.bisect_right(stt, ta), bisect.bisect_right(stt, tb); ks = steps_l[i0:i1]
        if ks and all(x[1] == "decode" for x in ks): pairs.append((TA, TB)); nst += len(ks); ntok += sum(x[2] for x in ks)
    ninfo = " DECODE-ONLY: %d of %d intervals, %d lane-step lines, n_tok %.2f a line;" % (len(pairs), len(win) - 1, nst, ntok / max(nst, 1))
for TA, TB in pairs:
    for k, (c, ms, wt) in TB.items():
        c0, ms0, w0 = TA.get(k, (0, 0.0, 0.0)); e = d.get(k, (0, 0.0, 0.0)); d[k] = (e[0] + c - c0, e[1] + ms - ms0, e[2] + wt - w0)
rt = sorted((k for k in d if k[0].startswith("router_gemm") and k[1] < didx), key=lambda k: k[1])
steps = d[rt[0]][0] if rt else 0
dr = [k for k in d if k[1] >= didx and d[k][0] > 0]
dsteps = max((d[k][0] for k in dr if k[0].startswith("router_gemm") or "router" in k[0]), default=0)
main = sum(v[1] for k, v in d.items() if k[1] < didx); draft = sum(v[1] for k, v in d.items() if k[1] >= didx)
print("D3PROF %s rank %d:" % (cell, rank) + ninfo + " tables %.1f..%.1f (%.1f s), lane steps (main router #%d calls) %d, drafter instance >= #%d (its router calls %d); main %.3f ms a lane step, drafter %.3f ms a lane step (%.3f a drafter call); waited main %.3f / drafter %.3f ms a step" % (
    A[0], B[0], B[0] - A[0], rt[0][1] if rt else -1, steps, didx, dsteps, main / max(steps, 1), draft / max(steps, 1), draft / max(dsteps, 1),
    sum(v[2] for k, v in d.items() if k[1] < didx) / max(steps, 1), sum(v[2] for k, v in d.items() if k[1] >= didx) / max(steps, 1)))
g = collections.defaultdict(lambda: [0, 0.0])
for k, (c, ms, wt) in d.items():
    if c <= 0: continue
    part = "drafter" if k[1] >= didx else "main"; e = g[(part, k[0])]; e[0] += c; e[1] += ms
for (part, op), (c, ms) in sorted(g.items(), key=lambda x: -x[1][1])[:int(os.environ.get("TOP", "40"))]:
    print("D3OP %s %-7s %-40s %8.3f ms a lane step, %8d calls, %8.2f us a call" % (cell, part, op, ms / max(steps, 1), c, 1000 * ms / c))
