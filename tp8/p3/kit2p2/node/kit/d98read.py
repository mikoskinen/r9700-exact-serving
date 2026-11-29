#!/usr/bin/env python3
"""d98read.py (tp8 loop DECODE round 93, QUEUE D98 + D99) -- per arm window of a start, from the leader's (and optionally the
follower's) engine log:
  D98 (RADIANCE_PREFIX_EXACT): the run line 'two-node pipeline: prefix cache exactness (tp8 loop D98, ...)' is cumulative, so an arm's
      numbers = the last line at or before its end minus the last line at or before its start: S stale lookups, T tokens of resume a
      refusal costs, R refused, retired, re-owned, seals, F72 publishes / snapshots; + the per-lookup lines inside the window.
  D99 (the tapes line beside each node-idle line): the window lines 'two-node pipeline, <node> node tapes (tp8 loop D99): rank 0's
      passes over the last N s: P played, R recorded (...), A audited, ...' whose time falls inside the arm: summed P / R / A and
      R / (P + R + A) %.
Usage: python3 -I d98read.py LEADER_LOG(.gz) MARKS.jsonl [FOLLOWER_LOG(.gz)] [--section mb]
       python3 -I d98read.py --selftest
Windows = marks.jsonl's start / end pairs of the section (default every section). Times: the log's ISO UTC stamps vs marks' epoch s.
"""
import sys, re, gzip, json, datetime

D98 = re.compile(r"prefix cache exactness \(tp8 loop D98, RADIANCE_PREFIX_EXACT=(\d+)[^)]*\): (\d+) lookups found their deepest snapshot "
                 r"over an entry indexed again since its owner published \((\d+) tokens of resume a refusal costs; (\d+) refused\); (\d+) "
                 r"stale snapshots retired by a re-indexing publish, (\d+) re-owned by a re-save, (\d+) seals; (\d+) publishes whose own "
                 r"(\d+) snapshots")
TAPE = re.compile(r"node tapes \(tp8 loop D99\): rank 0's passes over the last [0-9.]+ s(?:econds)?: (\d+) played, (\d+) recorded "
                  r"\(.*?\), (\d+) audited, (\d+) issued live at a non-decode key's first sight, (\d+) unkeyed")
TAPE_ANY = re.compile(r"node tapes \(tp8 loop D99\): rank 0's passes over (the last [^:]+|the run): (\d+) played, (\d+) recorded "
                      r"\(.*?\), (\d+) audited, (\d+) issued live at a non-decode key's first sight, (\d+) unkeyed")
LOOK = re.compile(r"rests on an entry indexed again since \(born \d+\): (handed out \(observe\)|refused[^(]*)")


def ts(line):
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)Z", line)
    if not m:
        return None
    s = m.group(1)
    if "." in s:
        a, b = s.split(".")
        s = a + "." + b[:6]
        f = "%Y-%m-%dT%H:%M:%S.%f"
    else:
        f = "%Y-%m-%dT%H:%M:%S"
    return datetime.datetime.strptime(s, f).replace(tzinfo=datetime.timezone.utc).timestamp()


def lines(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", errors="replace") as fh:
        for ln in fh:
            yield ln


def scan(path):
    d98, tapes, looks = [], [], []
    for ln in lines(path):
        if "tp8 loop D9" not in ln:
            continue
        t = ts(ln)
        if t is None:
            continue
        m = D98.search(ln)
        if m:
            d98.append((t, [int(x) for x in m.groups()]))
            continue
        m = TAPE_ANY.search(ln)
        if m and m.group(1) != "the run":
            tapes.append((t, [int(x) for x in m.groups()[1:]]))
            continue
        m = LOOK.search(ln)
        if m:
            looks.append((t, m.group(1).startswith("handed")))
    return d98, tapes, looks


def windows(marks, section):
    st, out = {}, []
    for ln in open(marks):
        ln = ln.strip()
        if not ln:
            continue
        j = json.loads(ln)
        if section and j.get("section") != section:
            continue
        k = (j.get("section"), j.get("name"))
        if j.get("ev") == "start":
            st[k] = j["t"]
        elif j.get("ev") == "end" and k in st:
            out.append((k[1], st.pop(k), j["t"]))
    return out


def last_before(rows, t):
    v = None
    for tt, x in rows:
        if tt <= t:
            v = x
        else:
            break
    return v


def report(name, a, b, d98, tapes, looks, who):
    out = []
    lo, hi = last_before(d98, a), last_before(d98, b)
    if hi is not None:
        base = lo if lo is not None else [hi[0]] + [0] * (len(hi) - 1)
        dd = [h - l for h, l in zip(hi[1:], base[1:])]
        out.append("D98 bits %d: %d stale lookups (%d tokens a refusal costs), %d refused, %d retired, %d re-owned, %d seals, F72 %d "
                   "publishes / %d snapshots; per-lookup lines %d handed / %d refused" % (
                       hi[0], dd[0], dd[1], dd[2], dd[3], dd[4], dd[5], dd[6], dd[7],
                       sum(1 for t, h in looks if a < t <= b and h), sum(1 for t, h in looks if a < t <= b and not h)))
    P = R = A = n = 0
    for t, x in tapes:
        if a < t <= b:
            P += x[0]; R += x[1]; A += x[2]; n += 1
    if n:
        k = P + R + A
        out.append("D99 %s tapes: %d windows, %d played, %d recorded, %d audited -> recorded %.2f %% of the keyed" % (
            who, n, P, R, A, 100.0 * R / k if k else 0.0))
    return out


def main(argv):
    if argv and argv[0] == "--selftest":
        return selftest()
    sec = None
    if "--section" in argv:
        i = argv.index("--section"); sec = argv[i + 1]; del argv[i:i + 2]
    if len(argv) < 2:
        print(__doc__); return 2
    lead, marks = argv[0], argv[1]
    fol = argv[2] if len(argv) > 2 else None
    d98, tl, looks = scan(lead)
    tf = scan(fol)[1] if fol else []
    for name, a, b in windows(marks, sec):
        rows = report(name, a, b, d98, tl, looks, "leader")
        if fol:
            rows += [r for r in report(name, a, b, [], tf, [], "follower") if r.startswith("D99")]
        print("%-16s %.0f s: %s" % (name, b - a, " | ".join(rows) if rows else "no D98 / D99 line in the window"))
    return 0


def selftest():
    import tempfile, os
    d = tempfile.mkdtemp()
    L = os.path.join(d, "lead.log"); M = os.path.join(d, "marks.jsonl")
    base = datetime.datetime(2026, 11, 24, 14, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
    def iso(t):
        return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "000Z"
    def l98(t, s, tok, ref):
        return ("%s I two-node pipeline: prefix cache exactness (tp8 loop D98, RADIANCE_PREFIX_EXACT=4: observe only): %d lookups found "
                "their deepest snapshot over an entry indexed again since its owner published (%d tokens of resume a refusal costs; %d "
                "refused); 0 stale snapshots retired by a re-indexing publish, 1 re-owned by a re-save, 9 seals; 0 publishes whose own 0 "
                "snapshots rest deeper than an entry the cache keeps another publisher's copy of (Qwen F72's case: counted, not refused); "
                "5 erase / republish stamps (an evict, a trim, an expiry, a release, a reset, a republish)\n" % (iso(t), s, tok, ref))
    def ltp(t, p, r, a):
        return ("%s I two-node pipeline, leader node tapes (tp8 loop D99): rank 0's passes over the last 10 s: %d played, %d recorded (a "
                "decode key's first sight or a pass the tape LRU pushed out: issued live and recorded again; 1.00 %% of the keyed), %d "
                "audited, 0 issued live at a non-decode key's first sight, 7 unkeyed, 0 refused; tape cap 96 (RADIANCE_TAPE_CAP unset = "
                "24 x the lanes)\n" % (iso(t), p, r, a))
    with open(L, "w") as f:
        f.write(l98(base + 5, 1, 100, 0))
        f.write(ltp(base + 15, 900, 100, 0))
        f.write("%s I prefix cache: request 7: the snapshot at 512 (request 3's, sealed 9) rests on an entry indexed again since (born 12): "
                "handed out (observe) (tp8 loop D98; 2 so far)\n" % iso(base + 20))
        f.write(ltp(base + 25, 800, 200, 0))
        f.write(l98(base + 30, 3, 400, 0))
        f.write(ltp(base + 45, 1000, 0, 0))
    with open(M, "w") as f:
        f.write(json.dumps({"section": "mb", "name": "agx-a0", "ev": "start", "t": base + 10}) + "\n")
        f.write(json.dumps({"section": "mb", "name": "agx-a0", "ev": "end", "t": base + 35}) + "\n")
    d98, tl, looks = scan(L)
    w = windows(M, "mb")
    rows = report(w[0][0], w[0][1], w[0][2], d98, tl, looks, "leader")
    ok = (len(rows) == 2 and "2 stale lookups (300 tokens" in rows[0] and "1 handed / 0 refused" in rows[0]
          and "2 windows, 1700 played, 300 recorded" in rows[1] and "15.00 %" in rows[1])
    print("selftest:", "PASS" if ok else "FAIL", rows)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
