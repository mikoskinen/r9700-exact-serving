#!/usr/bin/env python3
"""pfops.py READFILE (MXFP4 TP8 agent 2): from a ladderread.py output, per node / arm / prompt: f (routed MoE), q + a + p + r, sum (ms a 1k rows)."""
import re, sys
who = None; hdr = None
for l in open(sys.argv[1]):
    m = re.match(r"== (leader|follower), arm (\S+) rank 0", l)
    if m: who = (m.group(1), m.group(2)); hdr = None; continue
    if l.strip().startswith("prompt") and who: hdr = l.replace("mean dep", "meandep").split(); continue
    if hdr and who:
        p = l.split()
        if len(p) == len(hdr) and p[0] in ("15777", "65650", "131137"):
            d = dict(zip(hdr, p)); g = lambda k: float(d.get(k, 0) or 0)
            print("%-8s %-3s %7s: f %6.2f | g %5.2f | q+a+p+r %6.2f | sum %6.2f" % (who[0], who[1], p[0], g("f"), g("g"), g("q")+g("a")+g("p")+g("r"), g("sum")))
