#!/bin/bash
# opsplit.sh RUN CELL (MXFP4 TP8 agent 26.11., owner 13:2x running table): the c16 lane step's per-op split from a STAMP=1 pair start.
# st2trunk.py (DRAFTER r233, /tmp/mx4-st2trunk.py on both nodes) on the leader's card-0 stamps (TOPT 2: head + tail tapes) and the
# follower's (TOPT 1); families summed over the lane's passes (ms), stage_recv_kernel (waiting for the other node) left out of 'other'.
# EXL3 pair reference (lq295b-dstk c16, ms a lane's passes): experts 21.2, all-reduce 3.8, dense 7.9, attention 2.6.
set -uo pipefail
RUN=${1:?RUN}; CELL=${2:-c16-a}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop
ssh -n gpu03 "[ -e ~/$R/$RUN-f/marks.jsonl ]" || ssh -n gpu02 "cat ~/$R/$RUN/marks.jsonl" | ssh gpu03 "cat > ~/$R/$RUN-f/marks.jsonl"
L=$(ssh -n gpu02 "TOPT=2 python3 /tmp/mx4-st2trunk.py ~/$R/$RUN $CELL 2>&1")
F=$(ssh -n gpu03 "TOPT=1 python3 /tmp/mx4-st2trunk.py ~/$R/$RUN-f $CELL 2>&1")
python3 - "$CELL" <<P
import re, sys
cell = sys.argv[1]
def parse(txt, who):
    out = []; cur = None; mode = None
    for l in txt.splitlines():
        m = re.match(r'\s+tape (\d+) \((\d+) kernels\): (\d+) passes, wall p50 ([\d.]+) us, busy p50 ([\d.]+)', l)
        if m: cur = {'who': who, 'tape': m.group(1), 'wall': float(m.group(4)), 'busy': float(m.group(5)), 'fam': {}, 'recv': 0.0}; out.append(cur); mode = None; continue
        if cur is None: continue
        if 'families' in l: mode = 'f'; continue
        if 'top kernels' in l: mode = 'k'; continue
        m = re.match(r'\s+([a-z/]+)\s+(\d+)\s+([\d.]+)\s+([\d.]+) %', l)
        if mode == 'f' and m: cur['fam'][m.group(1)] = float(m.group(3)); continue
        m = re.match(r'\s+(\d+)\s+([\d.]+)\s+(\S+)$', l)
        if mode == 'k' and m and m.group(3) == 'stage_recv_kernel': cur['recv'] = float(m.group(2))
    return out
T = parse('''$L''', 'leader') + parse('''$F''', 'follower')
if not T: print('OPSPLIT %s: no stamped passes' % cell); sys.exit()
tot = {}
for t in T:
    for k, v in t['fam'].items():
        if k == 'other': v = max(v - t['recv'], 0.0)
        tot[k] = tot.get(k, 0.0) + v
g = lambda k: tot.get(k, 0.0) / 1000
other = sum(v for k, v in tot.items() if k not in ('experts', 'allreduce', 'dense', 'attention')) / 1000
walls = ' / '.join('%s %.1f' % (t['who'][0], t['wall'] / 1000) for t in T)
print('OPSPLIT %s (ms a lane\'s passes, %d tapes): experts %.1f (EXL3 21.2) | all-reduce %.1f (3.8) | dense %.1f (7.9) | attention %.1f (2.6) | other %.1f | pass walls %s ms (recv waits excluded: %s)'
      % (cell, len(T), g('experts'), g('allreduce'), g('dense'), g('attention'), other, walls, ' / '.join('%.1f' % (t['recv'] / 1000) for t in T)))
P
