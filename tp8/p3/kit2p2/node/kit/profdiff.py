#!/usr/bin/env python3
# profdiff.py LOG.gz T0 T1 [RANK] (tp8 loop TEST side, FINDINGS F15): the --profile-ops tables of one rank in a docker -t log are
# cumulative; this takes the last table that ENDS before T0 and the last that ends before T1 (epoch seconds) and prints the window's
# per-op delta, grouped by op name over its instances (layers): passes (= the median delta calls over the op's instances), ms a pass,
# us a call, wait us a call. Prints "PROFTOTAL ..." and one "PROFOP ..." line an op name, slowest first.
import gzip, re, sys, statistics, datetime, json
path, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); rank = int(sys.argv[4]) if len(sys.argv) > 4 else 0
f = gzip.open(path, "rt", errors="replace") if path.endswith(".gz") else open(path, errors="replace")
def ts(s):
    return datetime.datetime.fromisoformat(s[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
tables = []   # (t_end, {key: (calls, ms, wait_ms, site)})
DEC = len(sys.argv) > 5 and sys.argv[5] == "decode"   # 5th arg 'decode': sum only the table-to-table intervals whose steps were all decode
steps = []   # (t, kind) from the engine's step lines (RADIANCE_LOG_STEPS=1)
stepre = re.compile(r"I (?:lane \d )?step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)")
cur = None; cur_rank = None
row = re.compile(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(dev|host)\s+(\S+)\s+([\d.]+)\s+(\S+)\s+(.*?)\s+#(\d+)\s+(\S+)\s*$")
for l in f:
    if len(l) < 32 or l[4] != "-": continue
    t, body = l[:30], l[31:]
    if DEC:
        ms_ = stepre.match(body)
        if ms_: steps.append((ts(t), ms_.group(2), int(ms_.group(4)))); continue
    m = re.match(r"\s*per-op timing, rank (\d+)\.", body)
    if m:
        cur_rank = int(m.group(1)); cur = {} if cur_rank == rank else None; continue
    if cur is None: continue
    m = re.match(r"^\s+total\s+([\d.]+)\s+\(waited ([\d.]+) ms besides\)", body)
    if m:
        tables.append((ts(t), cur)); cur = None; continue
    m = row.match(body)
    if m:
        calls, ms, usc, site, join, wait, op, geo, idx, wn = m.groups()
        cur[(op, int(idx))] = (int(calls), float(ms), float(wait) * int(calls) / 1000.0, site, geo)
a = [x for x in tables if x[0] <= t0]; b = [x for x in tables if x[0] <= t1]
if t0 <= 0: a = [(0.0, {})]   # T0 0: the cumulative table itself (the follower prints one table, at exit)
if not a or not b:
    print("PROFTOTAL none: %d tables, first %s last %s" % (len(tables), tables[0][0] if tables else None, tables[-1][0] if tables else None)); sys.exit(1)
ta, A = a[-1]; tb, B = b[-1]
pairs = [(A, B)]; ndec = None
if DEC:
    win = [x for x in tables if ta <= x[0] <= tb]
    pairs = []; ndec = [0, 0, 0]
    import bisect
    st = sorted(steps); stt = [x[0] for x in st]
    for (t_a, TA), (t_b, TB) in zip(win, win[1:]):
        i0, i1 = bisect.bisect_right(stt, t_a), bisect.bisect_right(stt, t_b)
        ks = [x[1] for x in st[i0:i1]]
        if ks and all(k == "decode" for k in ks): pairs.append((TA, TB)); ndec[0] += 1; ndec[1] += len(ks); ndec[2] += sum(x[2] for x in st[i0:i1])
inst = {}
for A, B in pairs:
    for k, (c, ms, w, site, geo) in B.items():
        c0, ms0, w0 = A.get(k, (0, 0.0, 0.0, site, geo))[:3]
        e = inst.setdefault(k, [0, 0.0, 0.0, site, geo]); e[0] += c - c0; e[1] += ms - ms0; e[2] += w - w0
grp = {}
for k, (dc, dms, dw, site, geo) in inst.items():
    if dc <= 0: continue
    g = grp.setdefault(k[0], dict(calls=[], ms=0.0, wait=0.0, n=0, site=site, geo=geo))
    g["calls"].append(dc); g["ms"] += dms; g["wait"] += dw; g["n"] += 1
# passes: an op that runs once a layer a pass (the MoE router), its median calls an instance; else the old median of medians
rk = [g for n_, g in grp.items() if n_.startswith("router_gemm")]
passes = statistics.median(rk[0]["calls"]) if rk else (statistics.median([statistics.median(g["calls"]) for g in grp.values()]) if grp else 0)
if DEC: print("PROFDECODE %d table intervals with decode steps only, %d steps, %d tokens (%.1f a step)" % (ndec[0], ndec[1], ndec[2], ndec[2] / max(ndec[1], 1)))
tot = sum(g["ms"] for g in grp.values()); totw = sum(g["wait"] for g in grp.values())
print("PROFTOTAL rank %d window %.1f s (tables %.1f .. %.1f, %d tables): passes ~%d (median calls an op instance), %.3f ms of op time a pass, %.3f ms waited a pass, %d op names" % (
    rank, tb - ta, ta, tb, len(tables), passes, tot / passes if passes else 0, totw / passes if passes else 0, len(grp)))
for name, g in sorted(grp.items(), key=lambda x: -x[1]["ms"]):
    dc = sum(g["calls"])
    print("PROFOP %-34s %3d inst, %7d calls, %8.3f ms a pass, %8.2f us a call, wait %7.2f us a call, %s [%s]" % (
        name, g["n"], dc, g["ms"] / passes if passes else 0, g["ms"] * 1000.0 / dc, g["wait"] * 1000.0 / dc, g["site"], g["geo"][:60]))
