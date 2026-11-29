#!/usr/bin/env python3
# p31read.py LOG [LOG ...] (tp8 loop P31, PREFILL round 19) -- reads RADIANCE_SLOW_ISSUE_MS lines from engine logs (.gz or plain,
# the leader's and / or the follower's): per log, the pass lines (rows, issue ms, the issues' sum, the rest, the slowest op,
# first-launch resolves) in order, the issue lines summed by op (count, own, launch, resolves) and by rows class, and the
# leader's prefill timeline 'first chunk's / longest' head issue per prompt. Read-only; prints text.
import gzip, re, sys
from collections import defaultdict

RX_ISS = re.compile(r"slow issue \(RADIANCE_SLOW_ISSUE_MS, tp8 loop P31\): card (\d+) rank (\d+) step (-?\d+) \((-?\d+) rows\) lane (\d+): "
                    r"op '([^']*)' kernel (\S+) \(band (\d+), (\w+), n (-?\d+)\): own ([\d.]+) ms \+ launch ([\d.]+) ms, (\d+) "
                    r"first-launch resolve\(s\) ([\d.]+) ms")
RX_PASS = re.compile(r"slow pass issue \(RADIANCE_SLOW_ISSUE_MS, tp8 loop P31\): card (\d+) rank (\d+) step (-?\d+) \((-?\d+) rows\) "
                     r"issued in ([\d.]+) ms: (\d+) issue\(s\) ([\d.]+) ms \(the slowest '([^']*)' ([\d.]+) ms\), the rest ([\d.]+) ms "
                     r".*?, (\d+) first-launch resolve\(s\) ([\d.]+) ms")
RX_MS = re.compile(r"aql: a synchronous hipMemset of (\d+) bytes on card (\d+) took ([\d.]+) ms \(([^;]*);")
RX_PL = re.compile(r"RADIANCE_AQL_PRELOAD=2 \(tp8 loop P31\): card (\d+): (\d+) kernel\(s\) resolved now \(([\d.]+) ms\).*?first use here ([-\d.]+) ms")
RX_TL = re.compile(r"prefill timeline \(RADIANCE_PP_PF_TIMELINE=1.*?request (\d+), (\d+) chunks, (\d+) rows;.*?head issue ([\d.]+) "
                   r"\(the ranks' issue; the first chunk's ([-\d.]+), the longest ([\d.]+) at chunk (\d+)\)")


def lines(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", errors="replace") as f:
        for l in f:
            yield l


for path in sys.argv[1:]:
    passes, by_op, tl, ms, pl = [], defaultdict(lambda: [0, 0.0, 0.0, 0, 0.0]), [], [], []
    for l in lines(path):
        m = RX_PASS.search(l)
        if m:
            passes.append(m.groups())
            continue
        m = RX_ISS.search(l)
        if m:
            g = m.groups()
            e = by_op[(g[5], g[6], g[8])]
            e[0] += 1; e[1] += float(g[10]); e[2] += float(g[11]); e[3] += int(g[12]); e[4] += float(g[13])
            continue
        m = RX_MS.search(l)
        if m:
            ms.append(m.groups())
            continue
        m = RX_PL.search(l)
        if m:
            pl.append(m.groups())
            continue
        m = RX_TL.search(l)
        if m and int(m.group(3)) >= 512:
            tl.append(m.groups())
    print("== %s: %d pass line(s), %d op(s) in issue lines, %d prompt timeline(s) >= 512 rows" % (path, len(passes), len(by_op), len(tl)))
    for g in passes[:40]:
        print("  pass card %s rank %s step %s rows %s: issued in %s ms = issues %s (%s) + rest %s; slowest '%s' %s ms; resolves %s / %s ms"
              % (g[0], g[1], g[2], g[3], g[4], g[6], g[5], g[9], g[7], g[8], g[10], g[11]))
    if len(passes) > 40:
        print("  ... %d more pass lines" % (len(passes) - 40))
    for (opn, k, dom), e in sorted(by_op.items(), key=lambda kv: -(kv[1][1] + kv[1][2]))[:20]:
        print("  op %-32s %-40s %-6s %4d issue(s): own %8.2f + launch %8.2f ms, resolves %d / %.2f ms" % (opn, k[:40], dom, e[0], e[1], e[2], e[3], e[4]))
    for g in pl:
        print("  PRELOAD=2 card %s: %s kernels resolved in %s ms, HIP allocator first use %s ms" % g)
    if ms:
        print("  synchronous memsets >= the threshold: %d, %.1f ms in all, longest %.1f ms; by queue: %s" % (
            len(ms), sum(float(g[2]) for g in ms), max(float(g[2]) for g in ms),
            ", ".join("%s x%d" % (q, n) for q, n in sorted(((q, sum(1 for g in ms if g[3] == q)) for q in set(g[3] for g in ms))))))
        for g in ms[:12]:
            print("    memset %s B card %s %s ms (%s)" % g)
    for g in tl[:20]:
        print("  prompt request %s: %s chunks, %s rows, head issue %s ms a chunk (first chunk %s, longest %s at chunk %s)" % g)
