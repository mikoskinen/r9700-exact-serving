#!/usr/bin/env python3
# cardskew.py (tp8 loop DECODE round 78, QUEUE D83): the PER-RANK profile of a stamped start run with RADIANCE_AQL_STAMP_CARDS=N --
# one node's card files (card 0 = RADIANCE_AQL_STAMP_OUT's file, card k = '-c<k>' before '.csv'), rows joined across the cards by
# (pass, record) = the same dispatch on every rank. HSA gives the times in the system-time domain, so starts / ends compare across
# cards. Per kernel family (the kernel name shortened), over passes whose first start falls in [--from-ns, --to-ns) and whose
# tape length (records) is in --records LO-HI:
#   collectives (r4d_ar_* / *gather_twoshot* / *oneshot* / *twoshot*): us a call p50 per card; START SPREAD p50 (last rank's start -
#     first rank's); LAST-START duration p50 (the rank that started last waited for nobody: the call's own cost); WAIT a pass = sum of
#     the mean over ranks of (last start - own start), i.e. what the other ranks spent waiting for the last one; who started last.
#   everything else: us a call p50 per card; IMBALANCE a pass = sum of (max over ranks - mean over ranks) of the duration.
#   END SPREAD p50 of the collectives = the clock check: every rank leaves an all-reduce after the same last flag, so a spread far
#     above the assemble's few us (or one card always late) says the cards' times do not line up.
# FIX (DECODE round 80, FINDINGS TEST 13:41 on lq285-pcv): the cards' pass counters do NOT name the same pass (the ranks play
# the head / tail / drafter passes in their own order; rank 0's head passes carry stage_send and its drafter passes conf_kernel,
# one record more), and the cards' times are NOT one clock (lq285 pass 1: card 0's all-reduce ends 159.8 ms after card 1's).
# So the join is now BY PASS SIGNATURE: a pass = (its first kernel, its collectives' names in order); the k-th pass of a signature
# on card 0 is the k-th of that signature on card c, and inside it the dispatches pair in order with card 0's extra kernels
# skipped (card 0 a superset). Clocks: every rank leaves a collective after the same last flag, so each card's offset to card 0
# is the median of (end_c - end_0) over the collectives of each --clock-win passes (default 200) of card 0, and every time is
# moved by it before a spread is read (a pass with collectives takes its own collectives' median, so drift inside a window does
# not reach it; a card whose gate opened a pass apart is found by the ordinal shift -4 .. 4 whose start differences sit tightest);
# END SPREAD is then the residual (0 by construction in a pass of one collective). --raw-join keeps the
# old (pass, record) join and raw clocks (for a run whose cards do agree).
# Usage: cardskew.py CARD0.csv [--cards N] [--records LO-HI] [--from-ns A --to-ns B] [--top K] [--clock-win P] [--raw-join 1]
#        cardskew.py --selftest      (synthetic four-card files with a known skew and imbalance; exit 1 on a wrong reading)
import bisect, csv, os, re, sys, collections, statistics as st, tempfile

COLL = re.compile(r"r4d_ar_|gather_twoshot|_oneshot|_twoshot|all_reduce|allreduce", re.I)


def short(k):
    m = re.search(r"(?:N12_GLOBAL__N_1\d+|^_Z\d+|N\d+r4d_dspx\d+)([A-Za-z_][A-Za-z0-9_]*?)(?:I|E|Ev|P|$)", k)
    return (m.group(1) if m else k)[:34]


def card_path(p0, k):
    return p0[:-4] + "-c%d.csv" % k if p0.endswith(".csv") else p0 + "-c%d" % k


def load(path, rec_lo, rec_hi, a, b):
    rows = {}
    with open(path) as f:
        for r in csv.reader(f):
            if len(r) < 10 or not r[6].isdigit() or not r[7].isdigit():
                continue
            rec = int(r[9])
            if not (rec_lo <= rec <= rec_hi):
                continue
            rows[(int(r[0]), int(r[1]))] = (int(r[6]), int(r[7]), r[3])
    if a is not None or b is not None:   # keep passes whose first start is in the window
        first = {}
        for (p, _), (s, _, _) in rows.items():
            first[p] = min(first.get(p, s), s)
        keep = {p for p, s in first.items() if (a is None or s >= a) and (b is None or s < b)}
        rows = {k: v for k, v in rows.items() if k[0] in keep}
    return rows


def load_seq(path, rec_lo, rec_hi):
    """the card's rows in file (issue) order, grouped by pass: [(pass, [(name, start, end)])]"""
    out, cur, cp = [], None, None
    with open(path) as f:
        for r in csv.reader(f):
            if len(r) < 10 or not r[6].isdigit() or not r[7].isdigit():
                continue
            rec = int(r[9])
            if not (rec_lo <= rec <= rec_hi + 1):   # card 0's passes carry one record more
                continue
            p = int(r[0])
            if p != cp:
                cur = []; out.append((p, cur)); cp = p
            cur.append((sys.intern(r[3]), int(r[6]), int(r[7])))
    return out


def signature(rows):
    return (short(rows[0][0]), tuple(short(n) for n, _, _ in rows if COLL.search(n)))


def pair_rows(a, b):
    """dispatch pairs (i in a, j in b) in order, a = card 0's pass (a superset), extra kernels of a skipped; None if b does not fit.
    By the SHORT name: a rank may run another template instance of one op (lq285: gg_wk_kernel<2,2,..,2> on card 0, <2,4,..,1>
    on cards 1-3 for the same GEMM)"""
    out, i = [], 0
    sa = [short(x[0]) for x in a]
    for j, (nb, _, _) in enumerate(b):
        nb = short(nb)
        while i < len(a) and sa[i] != nb:
            i += 1
        if i == len(a):
            return None
        out.append((i, j)); i += 1
    return out


def read(p0, cards, rec_lo=0, rec_hi=1 << 30, a=None, b=None, clock_win=200, raw=False):
    if raw:
        return read_raw(p0, cards, rec_lo, rec_hi, a, b)
    S = [load_seq(p0 if k == 0 else card_path(p0, k), rec_lo, rec_hi) for k in range(cards)]
    # the k-th pass of a signature on every card
    bysig = []
    for k in range(cards):
        d = collections.defaultdict(list)
        for p, rows in S[k]:
            d[signature(rows)].append(rows)
        bysig.append(d)
    joined = []   # (card 0 first start, [rows per card], pairs per card)
    unfit = 0
    for sig, L0 in bysig[0].items():
        # each card's pass for card 0's pass i: the ordinal shift (-4 .. 4) whose start differences sit tightest gives the clock
        # offset m; then each card 0 pass takes the card's pass whose start - m is nearest, if within 0.3 x the median spacing of
        # this signature's passes on card 0 (at least 200 us) and unused -- the ranks may play the lanes' passes in another order
        pick = [None] * cards
        for k in range(1, cards):
            Lk = bysig[k].get(sig, [])
            best = None
            for d_ in (0, -1, 1, -2, 2, -3, 3, -4, 4):   # nearer shifts first; another must be at least twice as tight
                df = [Lk[i + d_][0][1] - L0[i][0][1] for i in range(min(len(L0), 400)) if 0 <= i + d_ < len(Lk)]
                if len(df) < max(3, min(len(L0), len(Lk), 400) // 2):
                    continue
                m = st.median(df); mad = st.median([abs(x - m) for x in df])
                if best is None or mad < 0.5 * best[0]:
                    best = (mad, d_, m)
            if best is None:
                continue
            mad, _, m = best
            # half-way to the next pass of this signature would be ambiguous: 0.3 x card 0's median spacing (at least 200 us)
            gaps = sorted(L0[i + 1][0][1] - L0[i][0][1] for i in range(len(L0) - 1))
            tol = max(200000, 0.3 * gaps[len(gaps) // 2]) if gaps else 200000
            starts = [r[0][1] - m for r in Lk]
            order = sorted(range(len(Lk)), key=lambda j: starts[j])
            ss_ = [starts[j] for j in order]
            used = set(); pk = {}
            for i, r0 in enumerate(L0):
                t = r0[0][1]
                q = bisect.bisect_left(ss_, t)
                cand = [c for c in (q - 1, q, q + 1) if 0 <= c < len(ss_)]
                cand = [c for c in cand if order[c] not in used and abs(ss_[c] - t) <= tol]
                if cand:
                    c = min(cand, key=lambda c: abs(ss_[c] - t))
                    used.add(order[c]); pk[i] = order[c]
            pick[k] = pk
        for i in range(len(L0)):
            if any(pick[k] is None or i not in pick[k] for k in range(1, cards)):
                continue
            R = [L0[i]] + [bysig[k][sig][pick[k][i]] for k in range(1, cards)]
            prs = [pair_rows(R[0], R[k]) for k in range(1, cards)]
            if any(x is None for x in prs):
                unfit += 1; continue
            # card 0's indices common to every card
            common = set(i0 for i0, _ in prs[0])
            for x in prs[1:]:
                common &= set(i0 for i0, _ in x)
            maps = [dict(x) for x in prs]
            idx = [[i0] + [maps[k - 1][i0] for k in range(1, cards)] for i0 in sorted(common)]
            joined.append((R[0][0][1], R, idx))
    joined.sort(key=lambda x: x[0])
    if a is not None or b is not None:
        joined = [j for j in joined if (a is None or j[0] >= a) and (b is None or j[0] < b)]
    # clocks: offset of card k to card 0 = median (end_k - end_0) over the collectives of each clock_win passes
    offs = []
    for w0 in range(0, len(joined), clock_win):
        smp = [[] for _ in range(cards)]
        for _, R, idx in joined[w0:w0 + clock_win]:
            for ii in idx:
                if COLL.search(R[0][ii[0]][0]):
                    for k in range(1, cards):
                        smp[k].append(R[k][ii[k]][2] - R[0][ii[0]][2])
        offs.append([0] + [st.median(smp[k]) if smp[k] else 0 for k in range(1, cards)])
    fam = collections.defaultdict(lambda: {"d": [[] for _ in range(cards)], "ss": [], "es": [], "dl": [], "wait": 0.0,
                                           "imb": 0.0, "last": collections.Counter(), "n": 0, "coll": False})
    nd = 0
    for w, (_, R, idx) in enumerate(joined):
        off = list(offs[w // clock_win])
        own = [[R[k][ii[k]][2] - R[0][ii[0]][2] for ii in idx if COLL.search(R[0][ii[0]][0])] for k in range(cards)]
        for k in range(1, cards):
            if own[k]:
                off[k] = st.median(own[k])   # the pass's own collectives (drift inside a window does not reach it)
        for ii in idx:
            name = R[0][ii[0]][0]
            F = fam[short(name)]
            F["coll"] = bool(COLL.search(name))
            s = [R[k][ii[k]][1] - off[k] for k in range(cards)]
            e = [R[k][ii[k]][2] - off[k] for k in range(cards)]
            d = [(e[k] - s[k]) / 1e3 for k in range(cards)]
            for k in range(cards):
                F["d"][k].append(d[k])
            F["n"] += 1; nd += 1
            L = max(range(cards), key=lambda k: s[k])
            F["ss"].append((s[L] - min(s)) / 1e3)
            F["es"].append((max(e) - min(e)) / 1e3)
            F["dl"].append(d[L])
            F["last"][L] += 1
            F["wait"] += sum(s[L] - s[k] for k in range(cards)) / cards / 1e3
            F["imb"] += max(d) - sum(d) / cards
    global LAST_CLOCK
    LAST_CLOCK = (offs, unfit, [len(x) for x in S], sum(len(v) for v in bysig[0].values()))
    return fam, len(joined), unfit, nd


LAST_CLOCK = None


def read_raw(p0, cards, rec_lo=0, rec_hi=1 << 30, a=None, b=None):
    C = [load(p0 if k == 0 else card_path(p0, k), rec_lo, rec_hi, a, b) for k in range(cards)]
    keys = set(C[0])
    for c in C[1:]:
        keys &= set(c)
    mism = 0
    fam = collections.defaultdict(lambda: {"d": [[] for _ in range(cards)], "ss": [], "es": [], "dl": [], "wait": 0.0,
                                           "imb": 0.0, "last": collections.Counter(), "n": 0, "coll": False})
    passes = set()
    for key in keys:
        names = {C[k][key][2] for k in range(cards)}
        if len(names) != 1:
            mism += 1
            continue
        name = names.pop()
        F = fam[short(name)]
        F["coll"] = bool(COLL.search(name))
        s = [C[k][key][0] for k in range(cards)]
        e = [C[k][key][1] for k in range(cards)]
        d = [(e[k] - s[k]) / 1e3 for k in range(cards)]
        for k in range(cards):
            F["d"][k].append(d[k])
        F["n"] += 1
        passes.add(key[0])
        L = max(range(cards), key=lambda k: s[k])
        F["ss"].append((s[L] - min(s)) / 1e3)
        F["es"].append((max(e) - min(e)) / 1e3)
        F["dl"].append(d[L])
        F["last"][L] += 1
        F["wait"] += sum(s[L] - s[k] for k in range(cards)) / cards / 1e3
        F["imb"] += max(d) - sum(d) / cards
    return fam, len(passes), mism, len(keys)


def report(fam, npass, mism, nkeys, cards, top=30, out=sys.stdout):
    P = max(npass, 1)
    if LAST_CLOCK is None:
        print("CARDSKEW %d cards (--raw-join): %d dispatches joined over %d passes (%d with differing kernel names left out)" %
              (cards, nkeys - mism, npass, mism), file=out)
    else:
        offs, unfit, npk, n0 = LAST_CLOCK
        print("CARDSKEW %d cards: %d passes joined by signature (of %s passes a card; %d left out: a card's dispatches did not fit "
              "card 0's), %d dispatches" % (cards, npass, "/".join(map(str, npk)), mism, nkeys), file=out)
        if offs:
            print("clock offsets to card 0 (ms, median of collectives' end differences, first / last window of %d): %s" % (
                len(offs), "; ".join("c%d %.3f / %.3f" % (k, offs[0][k] / 1e6, offs[-1][k] / 1e6) for k in range(1, cards))), file=out)
    print("collectives (us; WAIT a pass = what the other ranks spent waiting for the last rank to start):", file=out)
    print("  %-34s %6s %s  %8s %8s %8s %10s  %s" % ("kernel", "calls/p", " ".join("c%d p50" % k for k in range(cards)),
                                                  "startspr", "lastdur", "endspr", "WAIT/pass", "last starter"), file=out)
    rows = sorted(((n, F) for n, F in fam.items() if F["coll"]), key=lambda x: -x[1]["wait"])
    for n, F in rows[:top]:
        print("  %-34s %6.1f %s  %8.1f %8.1f %8.1f %10.1f  %s" % (
            n, F["n"] / P, " ".join("%6.1f" % st.median(F["d"][k]) for k in range(cards)), st.median(F["ss"]),
            st.median(F["dl"]), st.median(F["es"]), F["wait"] / P,
            " ".join("c%d %d%%" % (k, round(100 * F["last"][k] / F["n"])) for k in range(cards))), file=out)
    print("everything else (us; IMBAL a pass = the slowest rank's duration over the ranks' mean, summed):", file=out)
    print("  %-34s %6s %s  %10s" % ("kernel", "calls/p", " ".join("c%d p50" % k for k in range(cards)), "IMBAL/pass"), file=out)
    rows = sorted(((n, F) for n, F in fam.items() if not F["coll"]), key=lambda x: -x[1]["imb"])
    for n, F in rows[:top]:
        print("  %-34s %6.1f %s  %10.1f" % (n, F["n"] / P, " ".join("%6.1f" % st.median(F["d"][k]) for k in range(cards)),
                                           F["imb"] / P), file=out)


def selftest():
    # 40 passes of: gemm (card 2 +10 us), r4d_ar_twoshot (each rank starts after its gemm; ends 20 us after the LAST start
    # + a 1-us assemble), router (even), r4d_ar_gather_twoshot (each rank's experts differ by pass: card (pass % 4) +16 us).
    d = tempfile.mkdtemp(prefix="cardskew-")
    p0 = os.path.join(d, "radiance-stamps-1.csv")
    hdr = "pass,seq,queue,kernel,ordered,chained,start_ns,end_ns,play,records\n"
    fs = [open(p0 if k == 0 else card_path(p0, k), "w") for k in range(4)]
    for f in fs:
        f.write(hdr)
    for p in range(1, 41):
        t = [1000000 * p] * 4
        seq = 0

        def put(name, s, e):
            nonlocal seq
            for k in range(4):
                fs[k].write("%d,%d,1032,%s,1,0,%d,%d,0,400\n" % (p, seq, name, s[k], e[k]))
            seq += 1

        s = list(t); e = [s[k] + (30000 + (10000 if k == 2 else 0)) for k in range(4)]
        put("_Z9gg_gemm_kernelv", s, e)
        s = e; last = max(s); e = [last + 20000 + 1000 for _ in range(4)]
        put("_Z30r4d_ar_twoshot_wide_exact_kernelv", s, e)
        s = e; e = [x + 5000 for x in s]
        put("_Z13router_kernelv", s, e)
        s = [x + 2000 for x in e]; e = [s[k] + 40000 + (16000 if k == p % 4 else 0) for k in range(4)]
        put("_Z17x3d_expert_kernelv", s, e)
        s = e; last = max(s); e = [last + 25000 for _ in range(4)]
        put("_Z29r4d_ar_gather_twoshot_kernelILi4EEv", s, e)
    for f in fs:
        f.close()
    # a fifth line on card 3 only (a dispatch the others lack) and one record with another kernel name: both must be left out
    with open(card_path(p0, 3), "a") as f:
        f.write("41,0,1032,_Z9gg_gemm_kernelv,1,0,90000000,90030000,0,400\n")
    with open(card_path(p0, 1), "a") as f:   # the same record of pass 40 under another name on card 1 (it replaces the router's)
        f.write("40,2,1032,_Z12other_kernelv,1,0,40100000,40105000,0,400\n")
    fam, npass, mism, nkeys = read(p0, 4)
    report(fam, npass, mism, nkeys, 4)
    ok = True

    def want(what, got, exp, tol=0.05):
        nonlocal ok
        good = abs(got - exp) <= tol * max(1.0, abs(exp))
        ok = ok and good
        print("%s %s: %.2f (want %.2f)" % ("ok  " if good else "FAIL", what, got, exp))

    ar = fam[short("_Z30r4d_ar_twoshot_wide_exact_kernelv")]
    ga = fam[short("_Z29r4d_ar_gather_twoshot_kernelILi4EEv")]
    gm = fam[short("_Z9gg_gemm_kernelv")]
    ex = fam[short("_Z17x3d_expert_kernelv")]
    want("passes joined (pass 40 left out: card 1's extra dispatch does not fit card 0's)", npass, 39)
    want("passes left out", mism, 1)
    want("router calls joined", fam[short("_Z13router_kernelv")]["n"], 39)
    want("all-reduce start spread p50 (card 2's gemm +10)", st.median(ar["ss"]), 10.0)
    want("all-reduce last starter's duration p50 = its own cost", st.median(ar["dl"]), 21.0)
    want("all-reduce WAIT a pass = mean over ranks of (last - own) = 3 x 10 / 4", ar["wait"] / npass, 7.5)
    want("all-reduce end spread p50 (clock check)", st.median(ar["es"]), 0.0)
    want("all-reduce: card 2 starts last in every pass (%)", 100.0 * ar["last"][2] / ar["n"], 100.0)
    want("gather WAIT a pass (the slow card rotates, +16)", ga["wait"] / npass, 12.0)
    want("gemm IMBAL a pass = 40 - 32.5", gm["imb"] / npass, 7.5)
    want("experts IMBAL a pass = 56 - 44", ex["imb"] / npass, 12.0)
    want("gemm card 2 p50 us", st.median(gm["d"][2]), 40.0)
    # DECODE round 80 (FINDINGS TEST 13:41): the cards' own clocks (card 0 +160 ms, card 2 -7 ms, card 3 drifting +1 us a pass),
    # rank 0's extra kernel in every pass (stage_send) and the two pass kinds played in another order on card 0 -- the same reading
    d2 = tempfile.mkdtemp(prefix="cardskew2-")
    q0 = os.path.join(d2, "radiance-stamps-1.csv")
    fs = [open(q0 if k == 0 else card_path(q0, k), "w") for k in range(4)]
    for f in fs:
        f.write(hdr)
    rows = [[] for _ in range(4)]   # per card: (kind, list of (name, s, e)) in true time order
    for p in range(1, 61):
        t = [3000000 * p] * 4
        # kind A (head): gemm (card 2 +10 us), all-reduce, x3d (card p % 4 +16), gather
        s = list(t); e = [s[k] + 30000 + (10000 if k == 2 else 0) for k in range(4)]
        A = [("_Z9gg_gemm_kernelv", s, e)]
        s = e; last = max(s); e = [last + 21000] * 4
        A.append(("_Z30r4d_ar_twoshot_wide_exact_kernelv", s, e))
        s = e; e = [s[k] + 40000 + (16000 if k == p % 4 else 0) for k in range(4)]
        A.append(("_Z17x3d_expert_kernelv", s, e))
        s = e; last = max(s); e = [last + 25000] * 4
        A.append(("_Z29r4d_ar_gather_twoshot_kernelILi4EEv", s, e))
        # kind B (drafter), 1 ms later: router, oneshot (card 1 starts 5 us late)
        s = [x + 1000000 for x in e]; e = [x + 5000 + (5000 if k == 1 else 0) for k, x in enumerate(s)]
        B = [("_Z13router_kernelv", s, e)]
        s = e; last = max(s); e = [last + 9000] * 4
        B.append(("_Z31r4d_ar_oneshot_wide_exact_kernelv", s, e))
        for k in range(4):
            a = [(n, x[k], y[k]) for n, x, y in A]; b = [(n, x[k], y[k]) for n, x, y in B]
            if k == 0:
                a.append(("_Z17stage_send_kernelv", a[-1][2] + 1000, a[-1][2] + 3000))   # rank 0 only
            rows[k].append(a); rows[k].append(b)
    clk = [160000000, 0, 7000000, 0]
    for k in range(4):
        L = rows[k]
        if k == 0:   # card 0 plays each head / drafter pair in the other order in its file (its own pass numbers)
            L = [L[i + 1] if i % 2 == 0 else L[i - 1] for i in range(len(L))]
        for pn, r in enumerate(L, 1):
            for sq, (n, s_, e_) in enumerate(r):
                dr = (pn * 1000) if k == 3 else 0
                fs[k].write("%d,%d,1032,%s,1,0,%d,%d,0,%d\n" % (pn, sq, n, s_ + clk[k] + dr, e_ + clk[k] + dr, len(r)))
    for f in fs:
        f.close()
    fam2, np2, mm2, nk2 = read(q0, 4, clock_win=10)
    report(fam2, np2, mm2, nk2, 4)
    ar2 = fam2[short("_Z30r4d_ar_twoshot_wide_exact_kernelv")]
    on2 = fam2[short("_Z31r4d_ar_oneshot_wide_exact_kernelv")]
    ga2 = fam2[short("_Z29r4d_ar_gather_twoshot_kernelILi4EEv")]
    want("drift: passes joined (60 head + 60 drafter)", np2, 120)
    want("drift: none left out", mm2, 0)
    want("drift: all-reduce start spread p50 (card 2's gemm +10)", st.median(ar2["ss"]), 10.0)
    want("drift: all-reduce end spread p50 after the clock fit", st.median(ar2["es"]), 0.0, tol=0.6)
    want("drift: card 2 starts the all-reduce last (%)", 100.0 * ar2["last"][2] / ar2["n"], 100.0)
    want("drift: gather WAIT a pass (+16 rotating)", ga2["wait"] / 60, 12.0)
    want("drift: oneshot start spread p50 (card 1's router +5)", st.median(on2["ss"]), 5.0)
    want("drift: stage_send (card 0 only) left out of the join", fam2[short("_Z17stage_send_kernelv")]["n"] if short("_Z17stage_send_kernelv") in fam2 else 0, 0)
    return 0 if ok else 1


def main(argv):
    if argv[1:2] == ["--selftest"]:
        return selftest()
    if len(argv) < 2:
        print(__doc__ or "usage: cardskew.py CARD0.csv [--cards N] [--records LO-HI] [--from-ns A --to-ns B] [--top K]")
        return 2
    p0, cards, lo, hi, a, b, top, cw, raw = argv[1], 4, 0, 1 << 30, None, None, 30, 200, False
    i = 2
    while i < len(argv):
        o, v = argv[i], argv[i + 1]
        if o == "--cards": cards = int(v)
        elif o == "--records": lo, hi = (int(x) for x in v.split("-"))
        elif o == "--from-ns": a = int(v)
        elif o == "--to-ns": b = int(v)
        elif o == "--top": top = int(v)
        elif o == "--clock-win": cw = int(v)
        elif o == "--raw-join": raw = v not in ("0", "")
        else: raise SystemExit("unknown option " + o)
        i += 2
    fam, npass, mism, nkeys = read(p0, cards, lo, hi, a, b, cw, raw)
    report(fam, npass, mism, nkeys, cards, top)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
