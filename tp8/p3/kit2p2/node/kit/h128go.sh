#!/bin/bash
# on gpu02 (COORD 13:01 (a): LBG at ~128k prompts): for each HOLD cell c16-<arm> / c32-<arm>, DELAY s after its mb start one cold ~128k prompt
# (deepq.py 130000 64 = the kit's cold130 prompt, text vs ov1 cold-130000) rides the block; logs DEEPQ + md5 + send / block-end times.
O=$HOME/gpu/ds41/exl3-test/runs/xdsm/tp8loop/${1:?NAME}; DQ=$HOME/gpu/ds41/exl3-test/queue-ar/deepq.py; REF=$HOME/gpu/ds41/tp8-s4/kit/ref/ov1
DELAY=${DELAY:-8}; CELLS=${2:-c16-g0 c32-g0 c16-g2 c32-g2 c16-g2b c32-g2b c16-g0b c32-g0b}; mkdir -p $O/h128; S=$O/h128/h128.txt
for c in $CELLS; do
  t0=$(date +%s); until grep -q "\"name\": \"$c\", \"ev\": \"start\"" $O/marks.jsonl 2>/dev/null; do sleep 0.5; [ -e $O/S4-DONE ] && exit 1; [ $(( $(date +%s) - t0 )) -gt 2400 ] && { echo "$c: no start mark in 40 min" >> $S; exit 1; }; done
  sleep $DELAY; ts=$(date +%s.%N)
  (cd $HOME/gpu/ds41 && timeout 900 python3 $DQ $O/h128/$c.txt 130000 64 > $O/h128/$c.out 2>&1); te=$(date +%s.%N)
  be=$(python3 -c 'import json,sys
for l in open(sys.argv[1]):
    d=json.loads(l)
    if d.get("name")==sys.argv[2] and d.get("ev")=="end": print(d["t"])' $O/marks.jsonl $c | tail -1)
  bs=$(python3 -c 'import json,sys
for l in open(sys.argv[1]):
    d=json.loads(l)
    if d.get("name")==sys.argv[2] and d.get("ev")=="start": print(d["t"])' $O/marks.jsonl $c | tail -1)
  cmp -s $O/h128/$c.txt $REF/cold/cold-130000.txt && id=IDENTICAL || id=DIFFERENT
  echo "$c sent +$(python3 -c "print(round($ts-$bs,1))")s after block start, done +$(python3 -c "print(round($te-$bs,1))")s, block end +${be:+$(python3 -c "print(round($be-$bs,1))")}s; text vs ov1 cold-130000 $id md5 $(md5sum < $O/h128/$c.txt | cut -c1-8); $(grep -m1 '^DEEPQ' $O/h128/$c.out)" >> $S
  echo "{\"section\": \"h128\", \"name\": \"$c\", \"ev\": \"sent\", \"t\": $ts}" >> $O/h128/marks.jsonl; echo "{\"section\": \"h128\", \"name\": \"$c\", \"ev\": \"done\", \"t\": $te}" >> $O/h128/marks.jsonl
done
echo "$(date '+%F %T') h128 done" >> $S
