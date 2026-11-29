#!/usr/bin/env python3
# profrows.py TABLE_LOG STEP_LOG T0 T1 RANK ROWLO ROWHI [PAD_MS] (tp8 loop TEST side, FINDINGS F15 like for like, 18.11.)
# = profdiff.py's decode-only cut with a rows filter: the --profile-ops tables of RANK in TABLE_LOG (docker -t log, cumulative tables,
# e.g. the follower's periodic RADIANCE_PROFILE_EVERY dump) are differenced table to table inside [T0, T1] (epoch s); an interval is
# kept only when every step line of STEP_LOG (the leader's 'lane L step N KIND n_seq n_tok' or one process's 'step N KIND ...')
# in [t_a - PAD, t_b + PAD] is 'decode' and the interval's rows a step (sum n_tok / steps) is in [ROWLO, ROWHI].
# STEP_LOG may be the same file (one process) or the other node's log (wall clocks NTP-synced; PAD default 40 ms covers one pass).
# Prints PROFROWS (kept intervals, steps, rows a step), PROFTOTAL and PROFOP lines (ms a pass by op, slowest first).
import gzip, re, sys, statistics, datetime, bisect
tab, stp, t0, t1, rank, lo, hi = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])
pad = (float(sys.argv[8]) if len(sys.argv) > 8 else 40.0) / 1000.0
op_ = lambda p: gzip.open(p, "rt", errors="replace") if p.endswith(".gz") else open(p, errors="replace")
ts = lambda s: datetime.datetime.fromisoformat(s[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
stepre = re.compile(r"I (?:lane \d )?step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)")
row = re.compile(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(dev|host)\s+(\S+)\s+([\d.]+)\s+(\S+)\s+(.*?)\s+#(\d+)\s+(\S+)\s*$")
steps = []
for l in op_(stp):
    if len(l) < 32 or l[4] != "-": continue
    m = stepre.search(l[31:])
    if m: steps.append((ts(l[:30]), m.group(2), int(m.group(4))))
steps.sort(); stt = [x[0] for x in steps]
tables = []; cur = None
for l in op_(tab):
    if len(l) < 32 or l[4] != "-": continue
    t, body = l[:30], l[31:]
    m = re.match(r"\s*per-op timing, rank (\d+)\.", body)
    if m: cur = {} if int(m.group(1)) == rank else None; continue
    if cur is None: continue
    m = re.match(r"^\s+total\s+([\d.]+)\s+\(waited ([\d.]+) ms besides\)", body)
    if m: tables.append((ts(t), cur)); cur = None; continue
    m = row.match(body)
    if m:
        calls, ms, usc, site, join, wait, op, geo, idx, wn = m.groups()
        cur[(op, int(idx))] = (int(calls), float(ms), float(wait) * int(calls) / 1000.0, site, geo)
win = [x for x in tables if t0 <= x[0] <= t1]
kept = []; nst = 0; ntok = 0; rej = [0, 0, 0]
for (ta, A), (tb, B) in zip(win, win[1:]):
    i0, i1 = bisect.bisect_left(stt, ta - pad), bisect.bisect_right(stt, tb + pad)
    s = steps[i0:i1]
    if not s: rej[0] += 1; continue
    if any(k != "decode" for _, k, _ in s): rej[1] += 1; continue
    # rows a step from the steps strictly inside the interval (the pads only widen the decode-only test)
    j0, j1 = bisect.bisect_right(stt, ta), bisect.bisect_right(stt, tb)
    si = steps[j0:j1] or s
    r = sum(x[2] for x in si) / len(si)
    if not (lo <= r <= hi): rej[2] += 1; continue
    kept.append((A, B)); nst += len(si); ntok += sum(x[2] for x in si)
inst = {}
for A, B in kept:
    for k, (c, ms, w, site, geo) in B.items():
        c0, ms0, w0 = A.get(k, (0, 0.0, 0.0, site, geo))[:3]
        e = inst.setdefault(k, [0, 0.0, 0.0, site, geo]); e[0] += c - c0; e[1] += ms - ms0; e[2] += w - w0
grp = {}
for k, (dc, dms, dw, site, geo) in inst.items():
    if dc <= 0: continue
    g = grp.setdefault(k[0], dict(calls=[], ms=0.0, wait=0.0, n=0, site=site, geo=geo))
    g["calls"].append(dc); g["ms"] += dms; g["wait"] += dw; g["n"] += 1
rk = [g for n_, g in grp.items() if n_.startswith("router_gemm")]
passes = statistics.median(rk[0]["calls"]) if rk else 0
print("PROFROWS %d of %d table intervals kept (rejected: no step %d, a non-decode step %d, rows outside [%.1f, %.1f] %d); %d steps, %d tokens = %.2f rows a step" % (
    len(kept), max(len(win) - 1, 0), rej[0], rej[1], lo, hi, rej[2], nst, ntok, ntok / max(nst, 1)))
tot = sum(g["ms"] for g in grp.values()); totw = sum(g["wait"] for g in grp.values())
print("PROFTOTAL rank %d: passes ~%d (median router calls an instance), %.3f ms of op time a pass, %.3f ms waited a pass, %d op names" % (
    rank, passes, tot / passes if passes else 0, totw / passes if passes else 0, len(grp)))
for name, g in sorted(grp.items(), key=lambda x: -x[1]["ms"]):
    dc = sum(g["calls"])
    print("PROFOP %-40s %3d inst, %7d calls, %8.3f ms a pass, %8.2f us a call, wait %7.2f us a call, %s" % (
        name, g["n"], dc, g["ms"] / passes if passes else 0, g["ms"] * 1000.0 / dc, g["wait"] * 1000.0 / dc, g["site"]))
