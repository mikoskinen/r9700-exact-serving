#!/bin/bash
# coldtab.sh RUN (MXFP4 TP8 agent 26.11. 22:1x): every cold of RUN in order: arm, depth, prompt tokens, TTFT s, tok/s, text md5 (8) vs the
# references (130k af79d11e, 64k 07145608, 16k 29099ff3); then the mb / identity QCELL lines.
RUN=${1:?RUN}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN
ssh -n gpu02 "cd $R && cat cold.jsonl && echo ---- && md5sum cold/*.txt && echo ---- && grep -E 'QCELL (mb|identity|loadid|gs )' run.log | cut -c21-260" | python3 -c '
import sys, json, re
ref = {130000: "af79d11e", 64000: "07145608", 16000: "29099ff3"}
parts = sys.stdin.read().split("----\n")
colds = [json.loads(l) for l in parts[0].splitlines() if l.strip()]
md5 = {}
for l in parts[1].splitlines():
    h, f = l.split()
    m = re.search(r"cold-(.+)-(\d+)\.txt$", f)
    if m: md5[(m.group(1), int(m.group(2)))] = h[:8]
for c in colds:
    d, a = c["depth"], c["arm"]; h = md5.get((a, d), "?")
    print("%-4s %6d  %6d tok  %5.2f s  %6.0f tok/s  %s %s" % (a, d, c["prompt_tokens"], c["ttft"], c["prompt_tokens"] / c["ttft"], h, "= ref" if h == ref.get(d) else "DIFFERS"))
print(parts[2] if len(parts) > 2 else "")
'
