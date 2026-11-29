#!/usr/bin/env python3
# kvroll.py (tp8 loop DECODE round 80, QUEUE D85): the KV-copy check's COST and COVERAGE from a FOLLOWER log -- the lines
#   '<ISO time>Z I follower: KV-copy check after trunk step N: <group> layer L, <what> (<size>): CRC-32C .. on both nodes (C checks, D differ)'
# where <what> is 'B blocks' (today's full check, RADIANCE_PP_KV_CHECK=N) or 'blocks [a, b) of t (RADIANCE_PP_KV_CHECK_ROLL)' (D85).
# Per check (= one trunk step N): the MiB compared (all layers), the first -> last layer line span in ms (the time the follower spent
# on the check after its first layer, which gives a lower bound on the check's own cost), and for ROLL lines each layer's cursor.
# Prints: checks, differ lines, MiB a check (first / median / last / max), span ms (median / max), and per decile of the start the
# median MiB and span -- the growth the full check shows and ROLL should flatten; with ROLL, full sweeps a layer (consecutive ranges
# 0 .. t at one t) and the longest run of checks between two sweeps' ends.
# tp8 loop D85b (DECODE round 81, RADIANCE_PP_KV_CHECK_ROLL_PACE=1): a sweep also counts when the top GREW during it (consecutive ranges
# from 0 to the top of the check that reaches it, no restart between) -- PACE's sweeps run under a growing pool; 'at one t' kept beside
# it for lq287-style comparisons. 'the most checks between two sweeps' ends' now counts every sweep.
# Usage: kvroll.py FOLLOWER.log[.gz]  (docker logs --timestamps or the engine log; plain or gzip; without time stamps the span is 0)
#        kvroll.py --selftest
import gzip, re, statistics as st, sys, datetime, tempfile, os

LINE = re.compile(r"^(?:(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)Z?\s)?.*KV-copy check after trunk step (\d+): (\S+) layer (\d+), "
                  r"(?:(\d+) blocks|blocks \[(\d+), (\d+)\) of (\d+) \(RADIANCE_PP_KV_CHECK_ROLL\)) \(([\d.]+) ([KMGT]?i?B|B)\): "
                  r"CRC-32C [0-9a-f]+ (on both nodes|.*NOT)")
BAD = re.compile(r"KV-copy check after trunk step .*NOT the owner's bytes")
UNIT = {"B": 1, "KiB": 1024, "MiB": 1 << 20, "GiB": 1 << 30, "TiB": 1 << 40}


def ts(s):
    if "." in s:
        a, b = s.split(".")
        s = a + "." + (b + "000000")[:6]
        return datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%f").timestamp()
    return datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%S").timestamp()


def read(path):
    op = gzip.open if path.endswith(".gz") else open
    checks, bad = {}, 0
    with op(path, "rt", errors="replace") as f:
        for line in f:
            if "KV-copy check after trunk step" not in line:
                continue
            if BAD.search(line):
                bad += 1
            m = LINE.search(line)
            if not m:
                continue
            t = ts(m.group(1)) if m.group(1) else 0.0; step = int(m.group(2)); grp, layer = m.group(3), int(m.group(4))
            mib = float(m.group(9)) * UNIT.get(m.group(10), 1) / (1 << 20)
            roll = m.group(6) is not None
            rng = (int(m.group(6)), int(m.group(7)), int(m.group(8))) if roll else (0, int(m.group(5)), int(m.group(5)))
            c = checks.setdefault(step, {"t0": t, "t1": t, "mib": 0.0, "layers": {}, "roll": roll})
            c["t0"] = min(c["t0"], t); c["t1"] = max(c["t1"], t); c["mib"] += mib; c["layers"][(grp, layer)] = rng
    return checks, bad


def report(checks, bad, out=print):
    if not checks:
        out("no KV-copy check lines"); return {}
    steps = sorted(checks)
    mib = [checks[s]["mib"] for s in steps]
    span = [(checks[s]["t1"] - checks[s]["t0"]) * 1e3 for s in steps]
    roll = any(checks[s]["roll"] for s in steps)
    out("KV-copy checks %d (steps %d .. %d), %s; differ lines %d" % (len(steps), steps[0], steps[-1],
        "ROLL (ranges)" if roll else "full ([0, top) every check)", bad))
    out("MiB a check: first %.1f, median %.1f, last %.1f, max %.1f; first -> last layer line span ms: median %.1f, max %.1f" % (
        mib[0], st.median(mib), mib[-1], max(mib), st.median(span), max(span)))
    n = len(steps)
    dec = []
    for d in range(10):
        a, b = d * n // 10, (d + 1) * n // 10
        if b > a:
            dec.append("%d: %.1f MiB / %.1f ms" % (d, st.median(mib[a:b]), st.median(span[a:b])))
    out("by decile of the start (median MiB / span): " + "; ".join(dec))
    res = {"checks": n, "bad": bad, "mib_med": st.median(mib), "mib_max": max(mib), "roll": roll}
    if roll:
        layers = sorted({k for s in steps for k in checks[s]["layers"]})
        sweeps_all, one_all, worst_all, notnext = [], [], 0, 0
        for k in layers:
            seq = [checks[s]["layers"][k] for s in steps if k in checks[s]["layers"]]
            sweeps, one, since, worst, start = 0, 0, 0, 0, None
            for i, (a, b, t) in enumerate(seq):
                if i:
                    pa, pb, pt = seq[i - 1]
                    if a != (0 if pb >= pt or pb >= t else pb):
                        notnext += 1
                since += 1
                if a == 0:
                    start = (i, t)
                if start is not None and b == t and t > 0:
                    sweeps += 1; worst = max(worst, since); since = 0
                    one += all(x[2] == t for x in seq[start[0]:i + 1])
                    start = None
            sweeps_all.append(sweeps); one_all.append(one); worst_all = max(worst_all, worst)
        out("ROLL coverage: %d layer(s), full sweeps a layer %s (at one top %s), the most checks between two sweeps' ends %d, ranges not "
            "consecutive %d" % (len(layers), "/".join(map(str, sweeps_all)), "/".join(map(str, one_all)), worst_all, notnext))
        res.update({"sweeps": sweeps_all, "one_top": one_all, "notnext": notnext, "worst": worst_all})
    return res


def selftest():
    td = tempfile.mkdtemp(); p = os.path.join(td, "f.log")
    with open(p, "w") as f:
        t = 1000.0
        for i in range(1, 41):   # today's form: growing MiB, span grows
            for j, (g, l) in enumerate((("kv_compressed_r2", 8), ("kv_compressed_r1", 20), ("kv_index_r1", 20))):
                ts_ = datetime.datetime.fromtimestamp(t + i * 2 + j * 0.01 * i).strftime("%Y-%m-%dT%H:%M:%S.%f") + "000Z"
                f.write("%s I follower: KV-copy check after trunk step %d: %s layer %d, %d blocks (%.2f MiB): CRC-32C 0000abcd on both "
                        "nodes (%d checks, 0 differ)\n" % (ts_, 64 * i, g, l, 10 * i, 1.5 * i, 3 * i + j))
    c, b = read(p); r = report(c, b, out=lambda s: None)
    ok = r["checks"] == 40 and not r["roll"] and abs(r["mib_max"] - 3 * 1.5 * 40) < 1e-6 and b == 0
    q = os.path.join(td, "g.log")
    with open(q, "w") as f:
        cur, top, K = 0, 12, 3
        for i in range(1, 31):
            n = (top + K - 1) // K; a = cur if cur < top else 0; cnt = min(n, top - a); cur = 0 if a + cnt >= top else a + cnt
            ts_ = datetime.datetime.fromtimestamp(2000.0 + i).strftime("%Y-%m-%dT%H:%M:%S.%f") + "000Z"
            f.write("%s I follower: KV-copy check after trunk step %d: kv_attn layer 0, blocks [%d, %d) of %d (RADIANCE_PP_KV_CHECK_ROLL) "
                    "(%.2f KiB): CRC-32C 1716d8d7 on both nodes (%d checks, 0 differ)\n" % (ts_, i, a, a + cnt, top, 8.0 * cnt, i))
        f.write("2026-11-23T10:00:00.000000000Z E follower: KV-copy check after trunk step 99: kv_attn layer 0, blocks [0, 4) of 12 "
                "(RADIANCE_PP_KV_CHECK_ROLL): the leader's CRC-32C 1 (1 bytes), this node's 2 (1 bytes) -- the copy is NOT the owner's bytes\n")
    c, b = read(q); r2 = report(c, b, out=lambda s: None)
    ok = ok and r2["roll"] and r2["checks"] == 30 and r2["sweeps"] == [10] and r2["notnext"] == 0 and r2["worst"] == 3 and b == 1
    # tp8 loop D85b: a pool growing 3 blocks a check, K 4 -- D85's cursor vs PACE's (+ the growth since the last check)
    r3 = {}
    for pace in (0, 1):
        q = os.path.join(td, "p%d.log" % pace)
        with open(q, "w") as f:
            cur, K, prev = 0, 4, -1
            for i in range(1, 61):
                top = 12 + 3 * i
                n = (top + K - 1) // K + (top - prev if pace and prev >= 0 and top > prev else 0); prev = top
                a = cur if cur < top else 0; cnt = min(n, top - a); cur = 0 if a + cnt >= top else a + cnt
                ts_ = datetime.datetime.fromtimestamp(3000.0 + i).strftime("%Y-%m-%dT%H:%M:%S.%f") + "000Z"
                f.write("%s I follower: KV-copy check after trunk step %d: kv_attn layer 0, blocks [%d, %d) of %d (RADIANCE_PP_KV_CHECK_ROLL) "
                        "(%.2f KiB): CRC-32C 1716d8d7 on both nodes (%d checks, 0 differ)\n" % (ts_, i, a, a + cnt, top, 8.0 * cnt, i))
        c, b = read(q); r3[pace] = report(c, b, out=lambda s: None)
    ok = ok and r3[1]["sweeps"][0] >= 15 and r3[1]["worst"] <= 4 and r3[1]["one_top"] == [0] and r3[0]["worst"] > 4 and \
        r3[0]["sweeps"][0] < r3[1]["sweeps"][0] and r3[0]["notnext"] == 0 and r3[1]["notnext"] == 0
    print("kvroll selftest:", "PASS" if ok else "FAIL", r, r2, {"d85": r3[0], "pace": r3[1]})
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(selftest())
    if len(sys.argv) != 2:
        print(__doc__ or "usage: kvroll.py FOLLOWER.log[.gz] | --selftest"); sys.exit(2)
    c, b = read(sys.argv[1]); report(c, b)
