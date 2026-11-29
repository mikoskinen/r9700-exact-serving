#!/bin/bash
# term130.sh RUN (MXFP4 TP8 agent 2, owner 19:55): every cold 130k of RUN as 'ms a 1k rows by term' against the EXL3 pair (7.93 s = 60.5 ms a 1k
# rows; 15,000 tok/s = 66.7): total TTFT, leader heads, idle before tails, drain (the last tail), follower passes and their X1 wait (input wait),
# from cone110read.py / fal109read.py on the run's logs (copied to mx4tp8/logs).
RUN=${1:?RUN}; L=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/logs; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop
scp -q gpu02:$R/$RUN/engine-deepseek-p1.log.gz $L/$RUN-lead.log.gz; scp -q gpu03:$R/$RUN-f/engine-deepseek-fol-p1.log.gz $L/$RUN-fol.log.gz
ssh -n gpu02 "cat $R/$RUN/cold.jsonl" > $L/$RUN-cold.jsonl
timeout 600 python3 -I ~/gpu/ds41/tp8/devpf/r110/cone110read.py $L/$RUN-lead.log.gz $L/$RUN-fol.log.gz > $L/$RUN-cone.txt 2>&1
timeout 600 python3 -I ~/gpu/ds41/tp8/devpf/r109/fal109read.py $L/$RUN-lead.log.gz $L/$RUN-fol.log.gz > $L/$RUN-fal.txt 2>&1
python3 - $L/$RUN-cone.txt $L/$RUN-fal.txt $L/$RUN-cold.jsonl <<'P'
import re, sys, json
cone = [l for l in open(sys.argv[1]) if re.match(r"request \d+, 131137 rows", l)]
fal = [l for l in open(sys.argv[2]) if re.search(r"request \d+, 131137 rows", l)]
colds = [json.loads(l) for l in open(sys.argv[3]) if '"prompt_tokens": 131137' in l]
k = 131.137
for i, c in enumerate(cone):
    h = float(re.search(r"heads ([\d.]+) ms", c).group(1)); idl = float(re.search(r"idle before tails ([\d.]+) ms", c).group(1))
    t = float(re.search(r"the last tail ([\d.]+) ms", c).group(1))
    f = fal[i] if i < len(fal) else ""
    fp = re.search(r"follower passes ([\d.]+) ms", f); xw = re.search(r"X1 wait ([\d.]+)", f)
    tt = colds[i]["ttft"] * 1000 if i < len(colds) else float("nan")
    print("130k #%d: TTFT %.2f s = %.1f ms a 1k rows (EXL3 60.5; 15k tok/s = 66.7) | leader heads %.1f | idle before tails %.1f | drain (last tail) %.1f | follower passes %s (X1 wait %s)"
          % (i + 1, tt / 1000, tt / k, h / k, idl / k, t / k, "%.1f" % (float(fp.group(1)) / k) if fp else "-", "%.1f" % (float(xw.group(1)) / k) if xw else "-"))
P
