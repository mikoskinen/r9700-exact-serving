#!/usr/bin/env python3
# burstfill.py RUN_DIR FOLLOWER_LOG_GZ [ARM_LINES_FILE] (tp8 loop PREFILL round 79, QUEUE R79 / P79) -- per arm of kit/lcburst.sh (its
# 'BURST arm T0 T1' lines in RUN_DIR/burst/burst.txt, UTC epoch s), from the logs the pair already writes (zero card):
#   both nodes' NODE-IDLE lines (RADIANCE_PP_NODE_IDLE=1/2, one every RADIANCE_PP_NODE_IDLE_S) whose end falls in [T0 + 10 s, T1]: rank 0's card
#   time in parts, waiting on the other node's crossing (X2 on the leader, X1 on the follower), between parts -> working %;
#   the leader's lane step lines (RADIANCE_LOG_STEPS=1): MIXED / decode / prefill steps a lane, prompt rows (q > 64) home vs on the BG lanes,
#   decode-only steps per MIXED step on the decode lanes, the decode lanes' mean decode sequences; the leader's 'by stretch' lines
#   (RADIANCE_PP_NODE_IDLE=2): the share of time a BG step was in flight (LBT's own quantity: the BG lanes fed through the holds).
# lq297's lc32l burst (BEST's b0) read this way: leader working 61.3 %, follower 60.4 % (X1 wait 34.8 %) vs 86.8-90.6 / 83.2-86.6 % in the
# decode-only windows; decode lanes 286 / 287 MIXED + 2,122 decode-only steps each (7.4 a MIXED step), BG lanes 17 prefill steps in 440 s.
# Read-only; no card.
import gzip, re, sys, os
from datetime import datetime, timezone
from collections import defaultdict
RUN, FOL = sys.argv[1], sys.argv[2]
ARMF = sys.argv[3] if len(sys.argv) > 3 else os.path.join(RUN, 'burst', 'burst.txt')
LEAD = os.path.join(RUN, 'engine-deepseek-p1.log.gz')
arms = []
for l in open(ARMF, errors='replace'):
    m = re.search(r' BURST (\S+) (\d+) (\d+)\s*$', l)
    if m: arms.append((m.group(1), float(m.group(2)), float(m.group(3))))
if not arms: sys.exit('no BURST arm T0 T1 lines in ' + ARMF)
def ts(s):
    return datetime.strptime(s[:26], '%Y-%m-%dT%H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
idle = re.compile(r"\(([0-9.]+) s wall, ([0-9.]+) s covered.*?in parts ([0-9.]+) s \(.*?other node's X[12] ([0-9.]+) s .*?between parts ([0-9.]+) s ")
step = re.compile(r"^(\S+)Z I lane (\d+) step \d+ (prefill|MIXED|decode) n_seq=(\d+) n_tok=(\d+)(.*)$")
def node(path):
    out = []
    for l in gzip.open(path, 'rt', errors='replace'):
        if 'node idle (RADIANCE_PP_NODE_IDLE' not in l or 'by stretch' in l: continue
        m = idle.search(l)
        if m: out.append((ts(l.split('Z ', 1)[0]), float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))))
    return out
L, F = node(LEAD), node(FOL)
# the leader's 'by stretch' lines (RADIANCE_PP_NODE_IDLE=2): seconds covered with a BG step in flight / without, and the leader working % in each
bys = re.compile(r"with a BG step in flight ([0-9.]+) s covered.*?-> working ([0-9.]+) %; without ([0-9.]+) s covered.*?-> working ([0-9.]+) %")
BY = []
for l in gzip.open(LEAD, 'rt', errors='replace'):
    if 'node idle by stretch' not in l: continue
    m = bys.search(l)
    if m: BY.append((ts(l.split('Z ', 1)[0]), float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
steps = []
for l in gzip.open(LEAD, 'rt', errors='replace'):
    if ' n_seq=' not in l or ' step ' not in l: continue
    m = step.match(l)
    if not m: continue
    ents = re.findall(r"q=(\d+) ctx=\d+", m.group(6))
    steps.append((ts(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5)), sum(int(q) for q in ents if int(q) <= 64)))
for nm, t0, t1 in arms:
    print(f"arm {nm} ({t1 - t0:.0f} s):")
    for who, X, x in (('leader', L, 'X2'), ('follower', F, 'X1')):
        S = [r for r in X if t0 + 10 <= r[0] <= t1]
        cov = sum(r[1] for r in S)
        if cov <= 0: print(f"  {who}: no node-idle line inside the arm"); continue
        parts, wait, betw = sum(r[2] for r in S), sum(r[3] for r in S), sum(r[4] for r in S)
        print(f"  {who}: {len(S)} lines, {cov:.0f} s covered: in parts {100 * parts / cov:.1f} %, waiting for {x} {100 * wait / cov:.1f} %, "
              f"between parts {100 * betw / cov:.1f} % -> working {100 * (parts - wait) / cov:.1f} %")
    S = [r for r in BY if t0 + 10 <= r[0] <= t1]
    bg, nb = sum(r[1] for r in S), sum(r[3] for r in S)
    if bg + nb > 0:
        wb = sum(r[1] * r[2] for r in S) / bg if bg else float('nan')
        wn = sum(r[3] * r[4] for r in S) / nb if nb else float('nan')
        print(f"  leader by stretch: a BG step in flight {100 * bg / (bg + nb):.1f} % of {bg + nb:.0f} s (working {wb:.1f} % then, {wn:.1f} % without)")
    c = defaultdict(lambda: defaultdict(int)); rows = defaultdict(int); dseq = defaultdict(list)
    for t, lane, kind, nseq, ntok, dec in steps:
        if not (t0 <= t <= t1): continue
        c[lane][kind] += 1
        if kind == 'decode': dseq[lane].append(nseq)
        else: rows[lane] += ntok - dec
    for lane in sorted(c):
        k = c[lane]
        per = k['decode'] / k['MIXED'] if k['MIXED'] else float('nan')
        print(f"  lane {lane}: MIXED {k['MIXED']}, decode {k['decode']}, prefill {k['prefill']} steps; prompt rows {rows[lane]:,} "
              f"({rows[lane] / max(1.0, t1 - t0):,.0f} a s); decode-only steps a MIXED step {per:.1f}; mean decode seqs "
              f"{sum(dseq[lane]) / max(1, len(dseq[lane])):.1f}")
