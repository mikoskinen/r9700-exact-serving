#!/bin/bash
# readrun.sh RUN [CELL] (MXFP4 TP8 agent 26.11.): the quantities a start row carries beside tok/s.
#  1. receipt: experts / kv / prefill staging a card (both nodes), KV token cap
#  2. EXPSTAT per cell: % routed from VRAM, host-read (pool streamed) MB a step, slab units a rank
#  3. ladderread: cold rows, and the 64k / 130k body rows' f (MoE pass), g (MoE all-reduce), rx (receive) ms a 1k rows by node + arm
#  4. opsplit (if STAMP=1): the c16 lane step by op
set -uo pipefail
RUN=${1:?RUN}; CELL=${2:-c16-a}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop; S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts
echo "== receipt"
ssh -n gpu02 "zcat ~/$R/$RUN/engine-deepseek-p1.log.gz | grep -E '^.{31}    (experts|kv cache|prefill staging) ' | head -3 | cut -c32-170 | sed 's/^/  leader  /'"
ssh -n gpu03 "zcat ~/$R/$RUN-f/engine-deepseek-fol-p1.log.gz | grep -E '^.{31}    (experts|kv cache|prefill staging) ' | head -3 | cut -c32-170 | sed 's/^/  follower/'"
ssh -n gpu02 "zcat ~/$R/$RUN/engine-deepseek-p1.log.gz | grep -oE 'KV capped on both nodes before the carve at [0-9]+' | head -1"
echo "== cells"
ssh -n gpu02 "grep -E 'QCELL (experts c|mb |cold |1u |identity|loadid)' ~/$R/$RUN/run.log | sed -E 's/^.{20}//; s/EXPSTAT [0-9]+ steps: routed [0-9]+, //; s/; staged.*//' | cut -c1-230"
echo "== ladderread (ms a 1k rows: f MoE pass, g MoE all-reduce, rx receive)"
python3 -I /home/mikoskinen/gpu/ds41/tp8/loop/kit/ladderread.py gpu02:$R/$RUN/engine-deepseek-p1.log.gz gpu03:$R/$RUN-f/engine-deepseek-fol-p1.log.gz gpu02:$R/$RUN/cold.jsonl marks=gpu02:$R/$RUN/marks.jsonl 2>&1 | python3 -c '
import sys, re
who = None; hdr = None
for l in sys.stdin:
    m = re.match(r"== (leader|follower), arm (.+?) rank 0", l)
    if m: who = m.group(1) + " " + m.group(2); hdr = None; continue
    if l.strip().startswith("prompt") and who: hdr = l.replace("mean dep", "meandep").split(); continue
    if re.match(r"\s+L?\w*\s+\d+\s+\d+ cached", l) or l.startswith("== cold"): print(l.rstrip()); continue
    if hdr and who:
        p = l.split()
        if len(p) == len(hdr) and p[0] in ("65650", "131137"):
            d = dict(zip(hdr, p)); print("  %-14s %7s rows: f %6s  g %6s  rx %5s  sum %7s" % (who, p[0], d.get("f"), d.get("g"), d.get("rx", "-"), d.get("sum")))
'
ssh -n gpu02 "[ -n \"\$(ls ~/$R/$RUN/ctmp-*/radiance-stamps-*.csv 2>/dev/null)\" ]" && bash $S/opsplit.sh $RUN $CELL
true
