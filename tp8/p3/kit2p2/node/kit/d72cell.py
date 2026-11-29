#!/usr/bin/env python3
# d72cell.py RUN_DIR [CELL ...] (gpu02 or a copy; DECODE round 58, 21.11., QUEUE D72; any image with RADIANCE_LOG_STEPS=1 and
# RADIANCE_PP_PF_TIMELINE=1, i.e. every kit start since 18.11.): per mb cell the SLOT OCCUPANCY of the decode lanes in the cell's
# STEADY window -- from the first moment all N client requests are outstanding to the last (the engine's 'req ... stream from' /
# 'req ... done' lines; the closed-loop client sends its next request ~3 ms after a done, so inside the window N are outstanding
# but for those gaps; the mb harness's own gens window sits inside it) -- split into the stretches with a BG / newcomer step in
# flight and the clean ones:
#   * decoding sequences: each decode lane's 'lane L step S decode n_seq=K' line holds K until that lane's next step line (at most
#     1.5 s); summed over the decode lanes and integrated -> mean decoding sequences vs mean outstanding requests; the difference
#     = requests the server holds but does not decode (admission + the newcomer's prompt pass + its join), in slot-seconds;
#   * BG in flight: from each 'lanes: request R's prompt ... first chunk's plan to its first token X ms; at the scheduler Y ms'
#     line (printed at the first token): [t - X, t];
#   * the clean lane period by n_seq: p50 ms between a decode lane's consecutive steps whose span holds no newcomer step, tokens a
#     step; from the two most common n_seq the ELASTICITY d ln(rate a lane) / d ln(n_seq) and (A) the upper bound of every
#     newcomer-latency lever in the clean stretches: (outstanding / decoding) ** elasticity -- it prices the empty slots only;
#     the newcomer's own prompt work is not removed by it.
# Prints D72CELL lines. Standard library only; reads the gz'd engine log (engine-deepseek-p*.log.gz), else docker logs of 'deepseek'.
import bisect, collections, datetime, glob, gzip, json, math, os, re, statistics, sys

d = sys.argv[1]
want = set(sys.argv[2:])
HOLD = 1.5   # s: a lane line's n_seq holds at most this long without a next line (an idle lane prints none)
win = {}
for l in open(os.path.join(d, "marks.jsonl")):
    m = json.loads(l)
    if m.get("section") == "mb": win.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
rs = re.compile(r"^(\S+) I lane (\d+) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)")
rq = re.compile(r"^(\S+) I lanes: request (\d+)'s prompt of (\d+) tokens: .*first chunk's plan to its first token ([\d.]+) ms; "
                r"at the scheduler ([\d.-]+) ms")
rr = re.compile(r"^(\S+) I req (\S+) (chat stream from|stream from|done from) ")
def ts(s): return datetime.datetime.fromisoformat(s[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
steps, pf, ev, live = [], [], [], set()
for l in src:
    m = rs.match(l)
    if m:
        g = m.groups()
        steps.append((ts(g[0]), int(g[1]), g[3], int(g[4]), int(g[5])))
        continue
    m = rq.match(l)
    if m:
        g = m.groups()
        t = ts(g[0])
        pf.append((t - float(g[3]) / 1000.0, t, int(g[2]), float(g[3]), float(g[4])))
        continue
    m = rr.match(l)
    if m:   # a done counts only for a request whose arrival line was read (probe forms print other arrival lines)
        if m.group(3) != "done from": live.add(m.group(2)); ev.append((ts(m.group(1)), 1))
        elif m.group(2) in live: live.discard(m.group(2)); ev.append((ts(m.group(1)), -1))
dec_lanes = sorted({s[1] for s in steps if s[2] == "decode"})
pf.sort()
ev.sort()
def overlap(a, b):   # seconds of [a, b] with a newcomer step in flight
    o, cur = 0.0, a
    for s, e, *_ in pf:
        if e <= a or s >= b: continue
        s, e = max(s, cur), min(e, b)
        if e > s: o += e - s; cur = e
    return o
# outstanding requests as a step function: (t, count after t)
out, c = [], 0
for t, dv in ev:
    c += dv
    out.append((t, c))
out_t = [x[0] for x in out]
def outstanding(t):
    i = bisect.bisect_right(out_t, t) - 1
    return out[i][1] if i >= 0 else 0
mbj = {}
if os.path.exists(os.path.join(d, "mb.jsonl")):
    for l in open(os.path.join(d, "mb.jsonl")):
        try:
            x = json.loads(l); mbj[x["name"]] = x
        except Exception:
            pass
print(f"D72 LINES steps {len(steps)}, newcomer lines {len(pf)}, request lines {len(ev)}, decode lanes {dec_lanes}")
lane_steps = {lane: [s for s in steps if s[1] == lane and s[2] == "decode"] for lane in dec_lanes}
for name, w in sorted(win.items(), key=lambda x: x[1].get("start", 0)):
    if want and name not in want: continue
    if "start" not in w or "end" not in w: continue
    mc = re.match(r"c(\d+)-", name)
    N = int(mc.group(1)) if mc else 0
    if N < 2: continue
    full = [(t, k) for t, k in out if w["start"] <= t <= w["end"] and k >= N]
    if not full:
        print(f"D72CELL {name}: never {N} requests outstanding (request lines missing?)"); continue
    a = full[0][0]
    # the last moment N were outstanding: the end of the last interval with count >= N
    last_i = max(i for i, (t, k) in enumerate(out) if w["start"] <= t <= w["end"] and k >= N)
    b = out[last_i + 1][0] if last_i + 1 < len(out) else w["end"]
    if b - a < 2.0:
        print(f"D72CELL {name}: steady window {b - a:.1f} s, too short"); continue
    # integrate decoding sequences and outstanding requests over [a, b]
    seqsec = bgseq = cleanseq = 0.0
    per = collections.defaultdict(list)
    for lane in dec_lanes:
        ls = lane_steps[lane]
        ts_ = [s[0] for s in ls]
        i0 = max(0, bisect.bisect_right(ts_, a) - 1)
        for i in range(i0, len(ls)):
            if ls[i][0] >= b: break
            t0 = max(ls[i][0], a)
            nxt = ls[i + 1][0] if i + 1 < len(ls) else b
            t1 = min(nxt, ls[i][0] + HOLD, b)
            if t1 <= t0: continue
            k = ls[i][3]
            ov = overlap(t0, t1)
            seqsec += k * (t1 - t0)
            bgseq += k * ov; cleanseq += k * (t1 - t0 - ov)
            if ls[i][0] >= a and nxt <= b and nxt - ls[i][0] < HOLD and overlap(ls[i][0], nxt) == 0.0:
                per[k].append(((nxt - ls[i][0]) * 1000.0, ls[i][4]))
    outsec = 0.0
    j = bisect.bisect_right(out_t, a) - 1
    t, k = a, outstanding(a)
    for tt, kk in out[j + 1:]:
        if tt >= b: break
        outsec += k * (tt - t); t, k = tt, kk
    outsec += k * (b - t)
    span = b - a
    bg_w = overlap(a, b)
    cl_w = span - bg_w
    occ, occ_o = seqsec / span, outsec / span
    occ_bg = bgseq / bg_w if bg_w > 0 else 0.0
    occ_cl = cleanseq / cl_w if cl_w > 0 else 0.0
    nc = [p for p in pf if a <= p[1] <= b]
    line = (f"D72CELL {name}: N {N}, steady window {span:.1f} s (+{a - w['start']:.1f} .. -{w['end'] - b:.1f} s inside the cell), newcomer "
            f"step in flight {bg_w:.1f} s ({100 * bg_w / span:.0f} %): outstanding {occ_o:.2f}, decoding {occ:.2f} = "
            f"{100 * occ / occ_o:.1f} % (newcomer stretches {occ_bg:.2f}, clean {occ_cl:.2f}); held but not decoding "
            f"{outsec - seqsec:.1f} slot-s")
    if nc:
        adm = [p[4] for p in nc if p[4] >= 0]
        line += (f"; newcomers {len(nc)}: {statistics.mean(p[2] for p in nc):.0f} rows, plan -> first token p50 "
                 f"{statistics.median(p[3] for p in nc):.0f} ms, admitted after p50 {statistics.median(adm) if adm else -1:.0f} ms, "
                 f"held-not-decoding {(outsec - seqsec) / len(nc):.2f} s a newcomer")
    print(line)
    rows = []
    for k in sorted(per):
        v = per[k]
        if len(v) < 5: continue
        rows.append((k, len(v), statistics.median(x[0] for x in v), statistics.mean(x[1] for x in v)))
    if rows:
        print(f"D72CELL {name}: clean lane period by n_seq (p50 ms, tokens a step, lane steps): " +
              ", ".join(f"{k} seq {p:.1f} ms {t:.1f} tok ({n})" for k, n, p, t in rows))
    # the elasticity of a lane's rate in its sequences, from the mb cells at N / 2 and N (the harness's accepted tokens a decode
    # step over its ms a decode step = a lane's rate; lanes of N / 2 / lanes and N / lanes sequences); the step bins' n_tok are
    # ROWS (drafts included) and their depth policy moves with n_seq, so they are printed, not used
    el = None
    if name in mbj and f"c{N // 2}-" + name.split("-", 1)[1] in mbj:
        h, f_ = mbj[f"c{N // 2}-" + name.split("-", 1)[1]], mbj[name]
        if h.get("ms_decode_step") and f_.get("ms_decode_step"):
            el = math.log((f_["tok_per_decode_step"] / f_["ms_decode_step"]) / (h["tok_per_decode_step"] / h["ms_decode_step"])) / math.log(2)
    if el is not None and occ > 0:
        print(f"D72CELL {name}: elasticity of a lane's rate in its sequences {el:.2f} (mb c{N // 2} -> c{N}: tokens a decode step / ms a "
              f"step); A: every held request decoding = x{(occ_o / occ) ** el:.3f} of the cell's decode rate = the upper bound of "
              f"every newcomer-latency lever (admission, the prompt pass's wall, the join); the prompt's node work stays")
