#!/usr/bin/env python3
"""lsoread.py LEADER_LOG.gz MARKS.jsonl CELL [CELL ...]   or   lsoread.py LEADER_LOG.gz - NAME:T0:T1 [NAME:T0:T1 ...]
(tp8 loop DECODE round 91, QUEUE D95 lever LSO; zero card, read-only)

Per window (an mb cell of marks.jsonl, or NAME:T0:T1 in UTC epoch seconds, e.g. kit/lcburst.sh's 'BURST arm T0 T1' lines):
  - each DECODE lane's decode -> decode step periods (the leader's 'I lane L step N decode ...' lines, RADIANCE_LOG_STEPS=1), split by whether
    a BG lane's step line (a lent piece / BG newcomer: lanes >= the first BG lane, default 2) fell inside the period: n, p50 / p90 ms, share
    of the window's time -- lq308-agx l2 (BEST, LBG 2, pieces whole) before F87's stall: with a BG step 151.6 / 174.7 ms (29-31 %), without
    23.5 / 30.5 ms;
  - per decoding sequence (slot): tokens a step (its ctx advance) and tokens / s while decoding (sum of advances / sum of gaps);
  - the window's last lever LSO line (pieces in segments, heads that flushed another's head segments, tail starts held) and LSP's
    position-order guard count, as the leader printed them last before the window's end (run totals: subtract the window start's).
"""
import sys, gzip, json, re, collections, statistics as st, datetime, bisect

BG0 = 2
rx = re.compile(r"^(\S+)Z I lane (\d+) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)\s*(.*)$")
sub = re.compile(r"\[(\d+)\] slot=(-?\d+) q=(\d+) ctx=(\d+)")
lso_rx = re.compile(r"lever LSO \(pp_lead_seg \+ 524288, tp8 loop D95\)[^:]*: (\d+) steps carrying a piece.*?\((\d+) of them their head\), (\d+) heads "
                    r"first issued.*?\((\d+) segments\), (\d+) tail starts")
guard_rx = re.compile(r", (\d+) steps ran their parts whole by the position-order guard")


def ts(s):
    d = datetime.datetime.strptime(s[:26], "%Y-%m-%dT%H:%M:%S.%f")
    return d.replace(tzinfo=datetime.timezone.utc).timestamp()


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(2)
    log, marks, cells = sys.argv[1], sys.argv[2], sys.argv[3:]
    W = []
    if marks == "-":
        for c in cells:
            n, a, b = c.split(":")
            W.append((n, float(a), float(b)))
    else:
        m = {}
        for x in map(json.loads, open(marks)):
            if x.get("section") == "mb" and x.get("name") in cells:
                m.setdefault(x["name"], {})[x["ev"]] = x["t"]
        W = [(c, m[c]["start"], m[c]["end"]) for c in cells if c in m and "start" in m[c] and "end" in m[c]]
    ev, lso, guard = [], [], []
    with gzip.open(log, "rt", errors="replace") as f:
        for l in f:
            if " I lane " in l and " step " in l:
                mm = rx.match(l)
                if mm:
                    ev.append((ts(mm.group(1)), int(mm.group(2)), mm.group(4), sub.findall(mm.group(7))))
                continue
            if "lever LSO (pp_lead_seg + 524288" in l:
                mm = lso_rx.search(l)
                if mm:
                    lso.append((ts(l.split()[0]), tuple(int(x) for x in mm.groups())))
            if "position-order guard" in l:
                mm = guard_rx.search(l)
                if mm:
                    guard.append((ts(l.split()[0]), int(mm.group(1))))
    for name, a, b in W:
        E = [e for e in ev if a <= e[0] <= b]
        bg = sorted(e[0] for e in E if e[1] >= BG0)
        print(f"== {name}: {b - a:.0f} s, {len(E)} step lines, {len(bg)} BG lane step lines")
        for L in sorted({e[1] for e in E if e[1] < BG0}):
            S = [e for e in E if e[1] == L]
            cls = collections.defaultdict(list)
            for i in range(len(S) - 1):
                if S[i][2] != "decode" or S[i + 1][2] != "decode":
                    continue
                p = S[i + 1][0] - S[i][0]
                nb = bisect.bisect_right(bg, S[i + 1][0]) - bisect.bisect_left(bg, S[i][0])
                cls["with a BG step" if nb else "without"].append(p)
            out = []
            for k in ("with a BG step", "without"):
                v = sorted(cls.get(k, []))
                if v:
                    out.append(f"{k}: n {len(v)} p50 {1e3 * v[len(v) // 2]:.1f} p90 {1e3 * v[int(.9 * len(v))]:.1f} ms, "
                               f"{100 * sum(v) / (b - a):.1f} % of the window")
            print(f"  decode lane {L}: " + " | ".join(out))
        last, g, adv = {}, [], []
        for e in E:
            if e[2] != "decode":
                continue
            for (_, slot, q, ctx) in e[3]:
                k = (e[1], int(slot))
                ctx = int(ctx)
                if k in last and 0 < ctx - last[k][1] <= 16 and e[0] - last[k][0] < 5:
                    g.append(e[0] - last[k][0])
                    adv.append(ctx - last[k][1])
                last[k] = (e[0], ctx)
        if g:
            gs = sorted(g)
            print(f"  per decoding sequence: tokens a step {st.mean(adv):.2f}, {sum(adv) / sum(g):.1f} tok/s while decoding, step gap p50 "
                  f"{1e3 * gs[len(gs) // 2]:.1f} p90 {1e3 * gs[int(.9 * len(gs))]:.1f} ms (n {len(g)})")
        x0 = [v for t, v in lso if t <= a]
        x1 = [v for t, v in lso if t <= b]
        if x1:
            d = tuple(x1[-1][i] - (x0[-1][i] if x0 else 0) for i in range(5))
            print(f"  lever LSO in the window (from its lines): {d[0]} piece steps in segments ({d[1]} heads), {d[2]} heads flushed another's "
                  f"head segments ({d[3]} segments), {d[4]} tail starts held")
        g0 = [v for t, v in guard if t <= a]
        g1 = [v for t, v in guard if t <= b]
        if g1:
            print(f"  F81 guard: {g1[-1] - (g0[-1] if g0 else 0)} steps kept whole in the window")


if __name__ == "__main__":
    main()
