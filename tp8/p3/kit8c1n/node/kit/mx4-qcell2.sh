#!/bin/bash
# mx4-qcell2.sh NAME CELL... (= mx4-qcell.sh + cells idle:SEC and coldnc<D>:LABEL, MXFP4 TP8 agent 2 26.11. for PIE)
# mx4-qcell.sh NAME CELL... (26.11.2026, MXFP4 TP8 agent; gpu02 = the pair leader, while NAME's start HOLDs) -- the quick loop's cells on the
# running pair, with lq-run.sh's own harness calls (mb = ncmb3 phase window, cold = deepq.py after a prefix reset, u1 = resprobe 512,
# gs = greedyset 20 probes) so the readers (ladderread / steps / admread) and the EXL3 references stay comparable. Cells, in order:
#   sw:LABEL:JSON          POST fn4 JSON, read back until in force (<= 20 tries, a 2-token request between); the cells after it run under it
#   c<N>:<GENS>:LABEL      mb N GENS (warm 6 / 8 / 10 s as lq-run), files mb/c<N>-LABEL*, a line in mb.jsonl
#   cold<D>:LABEL          prefix reset + one cold prompt of D tokens, 64 out (files cold/cold-LABEL-D.*, a line in cold.jsonl)
#   coldnr<D>:LABEL        the same WITHOUT the reset (a warm repeat)
#   u1e:LABEL / u1c:LABEL  resprobe essay / code, 512 tokens (files u1/<prompt>-LABEL*, lines in u1.jsonl); TESTING.md 12.11.: a warm read
#                          (label w) before the counted ones, essay reads together and code reads together (alternating moves residency)
#   gs:LABEL               the 20 greedy probes alone (id/LABEL.jsonl); with REFA1=FILE also compared (identity.txt)
#   loadid<C>:LABEL        loadid.py at C streams (the probes beside load), compared with REFA1 when set
# Each cell: lq-lib's cool (COOLC 45 C) first, marks.jsonl start / end, one 'QCELL' line in the run's run.log. Never changes power / fans.
set -u
NAME=${1:?NAME}; shift
T=$HOME/gpu/ds41/exl3-test; QA=$T/queue-ar; D=$HOME/gpu/ds41; KIT=${KIT:-$(cd "$(dirname "$0")" && pwd)}   # P3 8C1N: the staged kit
O=$T/runs/xdsm/tp8loop/$NAME; LOG=$O/run.log; URL=http://127.0.0.1:8090; CN=deepseek; CNF=deepseek-fol
GS=$T/queue/tools/greedyset.py; LD=$QA/dsmain/stack4/loadid.py; MBP=$D/mb.py; NCMB=$QA/dsmain/harness/ncmb3.py
DQ=$QA/deepq.py; SPB=$QA/dsmain/yswl/resprobe.py
[ -d $O ] || { echo "no run $O"; exit 1; }
. $KIT/lq-lib.sh
say() { echo "$(date '+%F %T') QCELL $*" | tee -a $LOG; }
up() { ! stopped && [ -n "$(docker ps -q -f name=^/$CN$)" ] && curl -sf -m 10 $URL/health > /dev/null; }
mkdir -p $O/mb $O/cold $O/id $O/u1 $O/fn
setsw() {   # setsw LABEL JSON
  local i code; code=$(curl -s -m 30 -o $O/fn/qset-$1.json -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d "$2" $URL/admin/fn4)
  [ "$code" = 200 ] || { say "sw $1 $2: HTTP $code $(head -c 600 $O/fn/qset-$1.json)"; return 1; }
  for i in $(seq 20); do curl -s -m 10 $URL/admin/fn4 > $O/fn/qget-$1.json
    python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("switches", {}); sys.exit(0 if all(g.get(k) == v for k, v in w.items()) else 1)' "$2" $O/fn/qget-$1.json && break
    curl -s -m 60 -o /dev/null $URL/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; sleep 1; done
  say "sw $1 $2: HTTP $code, in force after $i tries; peer $(python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("peer", {}).get("switches", {}); print(json.dumps({k: g.get(k) for k in w}))' "$2" $O/fn/qget-$1.json 2>&1)"; }
mbq() {   # mbq N GENS LABEL (= lq-run.sh's mb with PATTERN 1xN)
  local n=$1 g=$2 nm=c$1-$3 warm=10 spx=""
  case $n in 1) warm=6 ;; 4) warm=8 ;; esac
  [ $(( 512 - (512 / n) * (n - 1) )) -lt 16 ] && spx="--spacing $(( (512 - 16) / (n - 1) ))"
  cool $nm > /dev/null; curl -s -m 20 $URL/stats > $O/fn/qst-$nm-w0.json 2>/dev/null; mark mb $nm start
  (cd $D && timeout $((warm + 35 + 2400)) python3 -I -B $NCMB --mb $MBP --mode phase --n $n --temperature 0 --tag mx4tp8-$nm --dur $((warm + 35)) \
     --warm $warm --reqs $O/mb/$nm-reqs.jsonl --stats-prefix $O/mb/$nm-st --samples $O/mb/$nm-samp.jsonl --sched fixed --pattern 1x$n \
     --seed 1 $spx --window gens --gens $g --edge 0.5 --ignore-eos 1 --prompt-set fixed --reset-per-block 1 > $O/mb/$nm.txt 2>&1)
  mark mb $nm end; curl -s -m 20 $URL/stats > $O/fn/qst-$nm-w1.json 2>/dev/null
  local j; j=$(grep -m1 '^MB ' $O/mb/$nm.txt | cut -c4-)
  [ -n "$j" ] && python3 -c 'import json,sys; d = json.loads(sys.argv[1]); d.update(name=sys.argv[2], n=int(sys.argv[3]), gens=int(sys.argv[4])); print(json.dumps(d))' "$j" $nm $n $g >> $O/mb.jsonl
  say "experts $nm: $(python3 -I $KIT/mx4-expstat.py $O/fn/qst-$nm-w0.json $O/fn/qst-$nm-w1.json 2>&1 | tail -1)"
  say "mb $nm (c$n, gens $g): $(echo "${j:-NO MB LINE: $(tail -2 $O/mb/$nm.txt | tr '\n' ' ')}" | python3 -c 'import json,sys
s = sys.stdin.read()
try:
    d = json.loads(s); print("agg %s tok/s, %s tok / %s ms a decode step, acceptance %s, TTFT p50 %s s, per-stream p50 %s, %s requests, %s errors" % (d.get("agg_dec_tps"), d.get("tok_per_decode_step"), d.get("ms_decode_step"), d.get("acceptance"), d.get("ttft_p50"), d.get("per_stream_dec_p50"), d.get("requests"), d.get("errors")))
except Exception: print("VIRHE " + s[:300])')"; }
coldq() {   # coldq DEPTH LABEL RESET(1|0)
  local c=skipped nm=$2-$1; [ "${NOCOOL:-0}" = 1 ] || cool cold-$nm > /dev/null
  [ $3 = 1 ] && c=$(curl -s -m 60 -o $O/fn/reset-$nm.json -w '%{http_code}' -X POST -d '' $URL/reset_prefix_cache 2>/dev/null)
  curl -s -m 20 $URL/stats > $O/fn/qst-cold-$nm-w0.json 2>/dev/null; mark cold $nm start; mark ladder cold-$2-$1 start   # ladderread.py marks= windows (arm = LABEL)
  (cd $D && timeout 3600 python3 $DQ $O/cold/cold-$nm.txt $1 64 > $O/cold/cold-$nm.out 2>&1)
  mark cold $nm end; mark ladder cold-$2-$1 end; curl -s -m 20 $URL/stats > $O/fn/qst-cold-$nm-w1.json 2>/dev/null
  local j; j=$(grep -m1 '^DEEPQ ' $O/cold/cold-$nm.out | cut -c7-)
  [ -n "$j" ] && python3 -c 'import json,sys; d = json.loads(sys.argv[1]); d.update(depth=int(sys.argv[2]), arm=sys.argv[3]); print(json.dumps(d))' "$j" $1 $2 >> $O/cold.jsonl
  say "experts cold-$nm: $(python3 -I $KIT/mx4-expstat.py $O/fn/qst-cold-$nm-w0.json $O/fn/qst-cold-$nm-w1.json 2>&1 | tail -1)"
  say "cold $1 $2 (reset HTTP $c): ${j:-VIRHE no DEEPQ line: $(tail -2 $O/cold/cold-$nm.out | tr '\n' ' ' | cut -c1-300)}"; }
u1q() { local p; for p in $2; do curl -s -m 20 $URL/stats > $O/fn/qst-u1-$p-$1-w0.json 2>/dev/null; mark u1 $p-$1 start
    (cd $D && timeout 1200 python3 $SPB $p 512 $O/u1/$p-$1-text.json > $O/u1/$p-$1.txt 2>&1); mark u1 $p-$1 end; curl -s -m 20 $URL/stats > $O/fn/qst-u1-$p-$1-w1.json 2>/dev/null
    local j; j=$(grep -m1 '^J ' $O/u1/$p-$1.txt | cut -c3-)
    [ -n "$j" ] && python3 -c 'import json,sys; d = json.loads(sys.argv[1]); d.update(label=sys.argv[2]); print(json.dumps(d))' "$j" $p-$1 >> $O/u1.jsonl
    say "experts u1-$p-$1: $(python3 -I $KIT/mx4-expstat.py $O/fn/qst-u1-$p-$1-w0.json $O/fn/qst-u1-$p-$1-w1.json 2>&1 | tail -1)"
    say "1u $p-$1: ${j:-VIRHE no J line: $(tail -2 $O/u1/$p-$1.txt | tr '\n' ' ' | cut -c1-300)}"; done; }
cmpq() { [ -n "${REFA1:-}" ] || return 0
  local r; r=$(timeout 300 python3 -I $LD cmp --url $URL --json $O/id/cmp-$1.json --label "$1" "$REFA1" "$2" 2>&1 | grep -m1 '^CMPLINE ' | cut -c9-)
  echo "$1: ${r:-compare failed} ($(basename $REFA1) vs $(basename $2))" | tee -a $O/identity.txt; say "identity $1: ${r:-compare failed}"; }
for cell in "$@"; do
  up || { say "the pair is not up: stop at $cell"; exit 1; }
  case $cell in
    sw:*) r=${cell#sw:}; setsw "${r%%:*}" "${r#*:}" || exit 1 ;;
    c[0-9]*:*) r=${cell#c}; n=${r%%:*}; r=${r#*:}; mbq $n ${r%%:*} ${r#*:} ;;
    idle:*) sleep ${cell#idle:}; say "idle ${cell#idle:} s" ;;
    coldnc[0-9]*:*) r=${cell#coldnc}; curl -s -m 60 -o /dev/null $URL/v1/completions -H "Content-Type: application/json" -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; NOCOOL=1 coldq ${r%%:*} ${r#*:} 1 ;;
    coldnr[0-9]*:*) r=${cell#coldnr}; coldq ${r%%:*} ${r#*:}-nr 0 ;;
    cold[0-9]*:*) r=${cell#cold}; coldq ${r%%:*} ${r#*:} 1 ;;
    u1e:*) u1q ${cell#u1e:} essay ;;
    u1c:*) u1q ${cell#u1c:} code ;;
    gs:*) l=${cell#gs:}; mark id $l start; curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache
          (cd $D && timeout 1800 python3 $GS $URL $O/id/$l.jsonl --conc 1 --max-tokens 192 > $O/id/$l.txt 2>&1); mark id $l end
          say "gs $l: $(tail -1 $O/id/$l.txt | cut -c1-300)"; cmpq $l $O/id/$l.jsonl ;;
    loadid[0-9]*:*) r=${cell#loadid}; c=${r%%:*}; l=${r#*:}; mark id loadid$c-$l start
          (cd $D && timeout 1800 python3 -I $LD run --url $URL --gs $GS --mb $MBP --out $O/id/loadid$c-$l.jsonl --conc $c > $O/id/loadid$c-$l.txt 2>&1)
          mark id loadid$c-$l end; say "loadid c$c $l: $(grep -m1 '^LOADID ' $O/id/loadid$c-$l.txt | cut -c1-600)"; cmpq loadid$c-$l $O/id/loadid$c-$l.jsonl ;;
    *) say "unknown cell $cell"; exit 1 ;;
  esac
done
say "cells done: $*"
