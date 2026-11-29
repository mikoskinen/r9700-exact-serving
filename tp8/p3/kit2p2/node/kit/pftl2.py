#!/usr/bin/env python3
# pftl2.py LEADER_LOG(.gz) FOLLOWER_LOG(.gz) [MINROWS] (tp8 loop, PREFILL track round 29, 20.11.2026; round 31: + a second line a prompt with
#   the lanes line's plan->token / scheduler wait and any drain inside the prompt (a non-last tail > 20 ms; P37's KV-check lines)): BOTH sides of every lone cold
# prompt of >= MINROWS rows (default 15000) from the RADIANCE_PP_PF_TIMELINE=1 lines -- the leader's (P7, request N) and the follower's
# (P22, prompt N; matched by rows, in order). One line a prompt:
#   TTFT model = the leader's heads + idle + tails (= its rank-0 card from the first head to the first token);
#   fill = the follower's first X1 wait (it idles until the first head's X1 lands);
#   follower busy = its passes less every X1 wait; X1 waits after the fill = the follower idle because the leader was behind;
#   cone = the follower's last two passes less their rows at the median ms a row of its middle passes (PSK's layers 20-31 on the
#          cone rows ride the last two passes); leader tail own = the last tail less what it waited for the follower's last pass
#          (approx.: the last tail - (the follower's last pass - the leader's idle before the last tail is not separable: printed raw).
# Bound: "leader" when heads >= follower busy, else "follower".
import gzip, re, statistics, sys

def opn(p):
    return gzip.open(p, "rt", errors="replace") if p.endswith(".gz") else open(p, errors="replace")

def ts(l):   # seconds of the day from a log line's ISO stamp (None if it has none)
    m = re.match(r"\d{4}-\d\d-\d\dT(\d\d):(\d\d):(\d\d(?:\.\d+)?)Z", l)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else None

def leader(p, mn):
    out, cur, byr, lanes, kvc = [], {}, {}, {}, []
    for l in opn(p):
        # round 31: the lanes line (first plan -> first token, the scheduler wait before it = F68's reset) and P37's check lines
        m = re.search(r"lanes: request (\d+)'s prompt of (\d+) tokens: .*?first chunk's plan to its first token ([\d.]+) ms; at the scheduler ([-\d.]+) ms", l)
        if m:
            lanes[m.group(1)] = (float(m.group(3)), float(m.group(4)))
            continue
        if "the KV-copy check due after trunk step" in l and "tp8 loop P37" in l:
            kvc.append((ts(l), "drained" if "drained the pipeline" in l else "deferred"))
            continue
        m = re.search(r"prefill timeline request (\d+) chunks \d+-\d+ \(rows@context: idle before \| head ms, idle before \| tail ms.*?\): (.*)$", l)
        if m and m.group(1) in byr:
            for mm in re.finditer(r"(\d+):(\d+)@\d+ [-\d.]+\|[-\d.]+ [-\d.]+\|([-\d.]+)", m.group(2)):
                byr[m.group(1)]["tl"].append((int(mm.group(1)), float(mm.group(3))))
            continue
        m = re.search(r"prefill timeline \(RADIANCE_PP_PF_TIMELINE=1.*?request (\d+), (\d+) chunks, (\d+) rows; .*?heads ([\d.]+) ms .*?"
                      r"tails ([\d.]+) ms \((\d+) before the last.*?the last tail ([\d.]+) ms.*?idle or other work between parts ([\d.]+) ms "
                      r"\(before heads ([\d.]+) in \d+, before tails ([\d.]+)", l)
        if m:
            g = m.groups()
            if int(g[2]) >= mn:
                cur = dict(req=g[0], chunks=int(g[1]), rows=int(g[2]), heads=float(g[3]), tails=float(g[4]), last=float(g[6]),
                           idle=float(g[7]), idle_t=float(g[9]), t=ts(l), tl=[])
                out.append(cur); byr[g[0]] = cur
            continue
    for a in out:
        a["lane"] = lanes.get(a["req"])
        w0 = a["t"] - (a["lane"][0] / 1000.0 if a["lane"] else (a["heads"] + a["last"]) / 1000.0) if a["t"] is not None else None
        a["kvc"] = [k for t, k in kvc if t is not None and w0 is not None and w0 <= t <= a["t"]]
    return out

def follower(p, mn):
    out, byp = [], {}
    for l in opn(p):
        m = re.search(r"follower prefill timeline \(RADIANCE_PP_PF_TIMELINE=1, tp8 loop P22\): prompt (\d+), (\d+) passes, (\d+) rows .*?"
                      r"passes ([\d.]+) ms .*?waiting for X1 ([\d.]+) ms .*?the last two passes ([\d.]+) / ([\d.]+) ms", l)
        if m:
            g = m.groups()
            if int(g[2]) >= mn:
                d = dict(prompt=g[0], passes=int(g[1]), rows=int(g[2]), total=float(g[3]), x1=float(g[4]), l2=float(g[5]), l1=float(g[6]), ch=[])
                out.append(d); byp[g[0]] = d
            continue
        m = re.search(r"follower prefill timeline prompt (\d+) passes [\d-]+ \(rows@context.*?\): (.*)$", l)
        if m and m.group(1) in byp:
            for mm in re.finditer(r"(\d+):(\d+)@(\d+) l\d+ a-?\d+ ([-\d.]+)\|([-\d.]+)", m.group(2)):
                byp[m.group(1)]["ch"].append((int(mm.group(2)), float(mm.group(5))))
    return out

mn = int(sys.argv[3]) if len(sys.argv) > 3 else 15000
L, F = leader(sys.argv[1], mn), follower(sys.argv[2], mn)
used = set()
for a in L:
    b = next((f for i, f in enumerate(F) if f["rows"] == a["rows"] and i not in used), None)
    if b is None:
        print("PFTL2 %d rows: no follower line (the follower's log lacks RADIANCE_PP_PF_TIMELINE=1?)" % a["rows"]); continue
    used.add(F.index(b))
    ch = b["ch"]
    mid = [ms / r * 1000.0 for r, ms in ch[2:-2] if r >= 2048]
    rate = statistics.median(mid) if mid else float("nan")   # ms a 1k rows, the middle passes
    cone = (b["l2"] - ch[-2][0] * rate / 1000.0) + (b["l1"] - ch[-1][0] * rate / 1000.0) if len(ch) >= 2 else float("nan")
    fill = ch[0][1] - ch[0][0] * rate / 1000.0 if ch else float("nan")
    busy = b["total"] - b["x1"]
    ttft = a["heads"] + a["idle"] + a["tails"] + a["last"]
    print("PFTL2 %d rows (%d chunks): leader card %.0f ms = heads %.0f + idle %.0f (before tails %.0f) + tails %.0f + last tail %.0f | "
          "follower busy %.0f ms (passes %.0f - X1 waits %.0f: fill ~%.0f, after it ~%.0f) at %.1f ms a 1k rows (middle passes) | "
          "cone ~%.0f ms on the follower (last two passes %.0f / %.0f) | bound %s (heads %.0f vs follower busy %.0f: %+.1f %%)" % (
          a["rows"], a["chunks"], ttft, a["heads"], a["idle"], a["idle_t"], a["tails"], a["last"], busy, b["total"], b["x1"], fill,
          b["x1"] - fill, rate, cone, b["l2"], b["l1"], "leader" if a["heads"] >= busy else "follower", a["heads"], busy,
          100.0 * (busy - a["heads"]) / a["heads"]))
    # round 31: a non-last tail that waited > 20 ms = the pipeline drained inside the prompt (a KV-copy check due, F76 addendum 3 /
    # FINDINGS PREFILL 03:55); the leader's P37 lines inside the prompt's window say which; the lanes line splits the TTFT
    big = [(k, ms) for k, ms in a["tl"][:-1] if ms > 20.0]
    extra = []
    if a["lane"]:
        extra.append("first plan -> first token %.1f ms, at the scheduler %.1f ms before it" % a["lane"])
    if big:
        extra.append("DRAIN inside the prompt: " + ", ".join("chunk %d's tail %.1f ms" % x for x in big) +
                     (" (P37 line: %s)" % "/".join(a["kvc"]) if a["kvc"] else " (a KV-copy check due? read it on a P37 image)"))
    elif a["kvc"]:
        extra.append("KV-copy check inside the prompt: %s" % "/".join(a["kvc"]))
    if extra:
        print("PFTL2 %d rows   %s" % (a["rows"], "; ".join(extra)))
