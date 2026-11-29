#!/usr/bin/env python3
# d32cell.py RUN_DIR (gpu02 or a copy; DECODE round 49, 21.11., QUEUE R49; every image since D32, the kit's RADIANCE_PP_BGRATE_LINE_S):
# per mb cell (marks.jsonl window) the leader's 'decode beside BG steps so far (tp8 loop D32)' counters taken as deltas across the cell
# (the line at or just after the cell's start, the first line at or after its end before the next cell starts; the counters do not move
# while nothing decodes, so a line in the gap between cells is as good as one at the edge): seconds and decode tokens with / without a
# BG step in flight, both rates, their ratio, the BG share of the cell's decode time, and -- for the cells with a 2x gpu02 reference --
# the ratio the BG stretches would need for the cell to reach it at today's stretch times; plus the cell's newcomers from the
# 'prefill timeline' lines (count, mean rows, mean leader head / last tail ms). Prints D32CELL lines. Standard library only; reads the
# gz'd engine log, else docker logs of the running 'deepseek' container.
import gzip, glob, json, os, re, sys, datetime

d = sys.argv[1]
TWO_X = {4: 454.2, 8: 563.2, 16: 637.4, 24: 684.9, 32: 756.2}   # 2x gpu02 alone, published cells (README / BEST.md)
win = {}
for l in open(os.path.join(d, "marks.jsonl")):
    m = json.loads(l)
    if m.get("section") == "mb": win.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
rx = re.compile(r"^(\S+)Z .*decode beside BG steps so far \(tp8 loop D32\): decode tokens with a BG step in flight (\d+) in ([\d.]+) s"
                r" = [\d.]+ tok/s, without (\d+) in ([\d.]+) s")
rp = re.compile(r"^(\S+)Z .*prefill timeline \(RADIANCE_PP_PF_TIMELINE=1, tp8 loop P7\): request \d+, (\d+) chunks, (\d+) rows; .*?heads "
                r"([\d.]+) ms .*?the last tail ([\d.]+) ms")
def ts(s): return datetime.datetime.fromisoformat(s[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
D, P = [], []
for l in src:
    m = rx.search(l)
    if m:
        g = m.groups()
        D.append((ts(g[0]), int(g[1]), float(g[2]), int(g[3]), float(g[4])))
        continue
    m = rp.search(l)
    if m:
        g = m.groups()
        P.append((ts(g[0]), int(g[1]), int(g[2]), float(g[3]), float(g[4])))
print(f"D32 LINES {len(D)}, PF TIMELINE LINES {len(P)}")
cells = sorted(win.items(), key=lambda x: x[1].get("start", 0))
for i, (name, w) in enumerate(cells):
    a, b = w.get("start", 0), w.get("end", 0)
    nxt = cells[i + 1][1].get("start", 1e18) if i + 1 < len(cells) else 1e18
    before = [x for x in D if x[0] <= a + 0.5]
    after = [x for x in D if b - 0.5 <= x[0] <= nxt + 0.5]
    if not before or not after:
        print(f"D32CELL {name}: no D32 line on both sides of the cell (RADIANCE_PP_BGRATE_LINE_S unset, or the period longer than the gap)")
        continue
    x0, x1 = before[-1], after[0]
    bt, bs, ct, cs = x1[1] - x0[1], x1[2] - x0[2], x1[3] - x0[3], x1[4] - x0[4]
    if bs + cs <= 0:
        print(f"D32CELL {name}: the counters did not move"); continue
    rb = bt / bs if bs > 0 else 0.0
    rc = ct / cs if cs > 0 else 0.0
    allr = (bt + ct) / (bs + cs)
    line = (f"D32CELL {name}: BG in flight {bs:.1f} of {bs + cs:.1f} s ({100 * bs / (bs + cs):.0f} %) at {rb:.0f} tok/s, without {cs:.1f} s at "
            f"{rc:.0f} tok/s, ratio {rb / rc if rc else 0:.2f}, all {allr:.0f} tok/s (bracket {x0[0] - a:+.1f} / {x1[0] - b:+.1f} s)")
    mc = re.match(r"c(\d+)-", name)
    n = int(mc.group(1)) if mc else 0
    if n in TWO_X and rc > 0 and bs > 0:
        need = (TWO_X[n] * (bs + cs) - ct) / (rc * bs)
        line += f"; 2x gpu02 ({TWO_X[n]}) needs the BG stretches at {need:.2f} of the clean rate"
    pf = [x for x in P if a <= x[0] <= b + 0.5]
    if pf:
        k = len(pf)
        line += (f"; newcomers {k}: {sum(x[2] for x in pf) / k:.0f} rows, {sum(x[1] for x in pf) / k:.1f} chunks, leader head "
                 f"{sum(x[3] for x in pf) / k:.1f} ms + last tail {sum(x[4] for x in pf) / k:.1f} ms (mean)")
    print(line)
