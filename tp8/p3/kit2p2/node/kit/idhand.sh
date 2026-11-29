#!/bin/bash
# idhand.sh RUNDIR (25.11.2026, one-node tp4 300 W hero, COORD 14:05 / 15:59): the identity block while the kit's lq-run.sh tp4ref waits in
# TP4HOLD (after its check + a1): a1b (a1 again, deterministic), loadid32 (the 20 a1 prompts one at a time beside 32 decode streams,
# batch-invariant) vs the start's a1; md5 lines for the check / a1 / a1b / loadid32. Then cmd/GO: the kit goes on to CELLS=ms.
# Helpers = one-hand.sh (79b01450) verbatim (lq-run.sh d9a62909 lines); no decode / cold cells here.
set -u
O=${1:?RUNDIR}
LOG=$O/run.log; CN=deepseek; URL=http://127.0.0.1:8090
KIT=$HOME/gpu/ds41/tp8-s4/kit; D=$HOME/gpu/ds41; T=$HOME/gpu/ds41/exl3-test; QA=$T/queue-ar
MBP=$D/mb.py; NCMB=$QA/dsmain/harness/ncmb3.py; DQ=$QA/deepq.py
GS=$T/queue/tools/greedyset.py; LD=$QA/dsmain/stack4/loadid.py; SPB=$QA/dsmain/yswl/resprobe.py
COOLTO=${COOLTO:-300}   # the kit's cool (<= 45 C), at most 300 s before the loadid32 block
. $KIT/lq-lib.sh
mkdir -p $O/hand
hsay() { say "HAND $*"; }
# ---- verbatim from lq-run.sh (d9a62909)
tgd() { curl -s -m 10 $URL/admin/fn4 | python3 -c 'import json,sys; g = json.load(sys.stdin); print("tailgrid %s | dcap %s" % (json.dumps(g.get("tailgrid")), json.dumps(g.get("dcap"))))' 2>&1; }
stats() { curl -s -m 20 $URL/stats > $O/fn/stats-$1.json 2>/dev/null; }
pcreset() { curl -s -m 60 -o $O/fn/reset-$1.json -w '%{http_code}' -X POST -d '' $URL/reset_prefix_cache 2>/dev/null; }
cmpid() {
  local r; r=$(timeout 300 python3 -I $LD cmp --url $URL --json $O/id/cmp-$1.json --label "$1" "$2" "$3" 2>&1 | grep -m1 '^CMPLINE ' | cut -c9-)
  echo "$1: ${r:-compare failed} ($(basename $2) vs $(basename $3))" | tee -a $O/identity.txt >> $LOG; }
fn4() { local i; for i in 1 2 3 4 5 6; do curl -s -m 20 $URL/admin/fn4 > $O/fn/fn-$1.json 2>/dev/null
    python3 -c 'import json,sys; json.load(open(sys.argv[1]))' $O/fn/fn-$1.json 2>/dev/null && break; sleep 5; done
  python3 -c '
import json, sys
want = json.load(open(sys.argv[1])); got = json.load(open(sys.argv[2])); now = got.get("switches", {})
peer = got.get("peer", {}).get("switches", {})
fol = sorted(k for k, v in want.items() if now.get(k) != v and peer.get(k) == v)
off = {k: [v, now.get(k)] + ([peer[k]] if k in peer else []) for k, v in want.items() if now.get(k) != v and peer.get(k) != v}
extra = {k: now[k] for k in now if k not in want}
print("%d of %d switches = want%s%s%s%s" % (len(want) - len(off), len(want), "" if not fol else " (%d on the follower: %s)" % (len(fol), ",".join(fol)),
      "" if not off else " -- DIFFERENT (want, leader[, follower]): " + json.dumps(off),
      "" if not extra else " | not in want: " + json.dumps(extra), "" if not got.get("pending") else " | pending " + json.dumps(got.get("pending"))))' \
  $O/want-switches.json $O/fn/fn-$1.json 2>&1; }
mb() {   # mb N GENS LABEL [PATTERN]
  local n=$1 g=$2 nm=c$1-$3 warm=10 spx="" pat=${4:-1x$1}
  case $n in 1) warm=6 ;; 4) warm=8 ;; esac
  [ -z "${4:-}" ] && [ $(( 512 - (512 / n) * (n - 1) )) -lt 16 ] && spx="--spacing $(( (512 - 16) / (n - 1) ))"
  cool $nm
  say "mb $nm: switches $(fn4 mb-$nm) | $(tgd)"
  mark mb $nm start
  (cd $D && timeout $((warm + 35 + 1500)) python3 -I -B $NCMB --mb $MBP --mode phase --n $n --temperature 0 --tag tp8s4hw-$nm --dur $((warm + 35)) \
     --warm $warm --reqs $O/mb/$nm-reqs.jsonl --stats-prefix $O/mb/$nm-st --samples $O/mb/$nm-samp.jsonl --sched fixed --pattern $pat \
     --seed 1 $spx --window gens --gens $g --edge 0.5 --ignore-eos 1 --prompt-set fixed --reset-per-block 1 > $O/mb/$nm.txt 2>&1)
  mark mb $nm end
  local j; j=$(grep -m1 '^MB ' $O/mb/$nm.txt | cut -c4-)
  [ -n "$j" ] && python3 -c 'import json,sys; d = json.loads(sys.argv[1]); d.update(name=sys.argv[2], n=int(sys.argv[3]), gens=int(sys.argv[4])); print(json.dumps(d))' "$j" $nm $n $g >> $O/mb.jsonl
  say "mb $nm (c$n, gens $g): $(echo "${j:-NO MB LINE: $(tail -2 $O/mb/$nm.txt | tr '\n' ' ')}" | python3 -c 'import json,sys
s = sys.stdin.read()
try:
    d = json.loads(s); print("agg %s tok/s, %s tok / %s ms a decode step, acceptance %s, TTFT p50 %s s, per-stream p50 %s, %s requests, %s errors" % (d.get("agg_dec_tps"), d.get("tok_per_decode_step"), d.get("ms_decode_step"), d.get("acceptance"), d.get("ttft_p50"), d.get("per_stream_dec_p50"), d.get("requests"), d.get("errors")))
except Exception: print("VIRHE " + s[:300])')"; }
cold() {   # cold DEPTH
  local c n=$1; cool cold-$n; say "cold $n: switches $(fn4 cold-$n)"; if [ "${NORESET:-0}" = 1 ]; then c=skipped; else c=$(pcreset cold-$n); fi
  stats cold-$n-w0; mark cold $n start
  (cd $D && timeout 2400 python3 $DQ $O/cold/cold-$n.txt $1 64 > $O/cold/cold-$n.out 2>&1)
  mark cold $n end; stats cold-$n-w1
  local j; j=$(grep -m1 '^DEEPQ ' $O/cold/cold-$n.out | cut -c7-)
  [ -n "$j" ] && python3 -c 'import json,sys; d = json.loads(sys.argv[1]); d.update(depth=int(sys.argv[2])); print(json.dumps(d))' "$j" $1 >> $O/cold.jsonl
  say "cold $n (reset HTTP $c): ${j:-VIRHE no DEEPQ line: $(tail -2 $O/cold/cold-$n.out | tr '\n' ' ' | cut -c1-300)}"; }
gs() { mark id $2 start; pcreset $2 > /dev/null
  (cd $D && timeout 1800 python3 $GS $URL $O/id/$2.jsonl --conc $1 --max-tokens 192 > $O/id/$2.txt 2>&1); mark id $2 end; }
u1() {   # u1 PROMPT LABEL: one 1-user read (resprobe, 512 tokens; = g3tp4-ds.sh's)
  mark u1 $2 start
  (cd $D && timeout 900 python3 $SPB $1 512 $O/u1/$2-text.json > $O/u1/$2.txt 2>&1)
  mark u1 $2 end
  local j; j=$(grep -m1 '^J ' $O/u1/$2.txt | cut -c3-)
  [ -n "$j" ] && python3 -c 'import json,sys; d = json.loads(sys.argv[1]); d.update(label=sys.argv[2]); print(json.dumps(d))' "$j" $2 >> $O/u1.jsonl
  say "1u $2: ${j:-VIRHE no J line: $(tail -2 $O/u1/$2.txt | tr '\n' ' ' | cut -c1-300)}"; }
loadid() {   # loadid C LABEL (runvar's loadid line)
  cool loadid$1; mark id loadid$1-$2 start
  (cd $D && timeout 1800 python3 -I $LD run --url $URL --gs $GS --mb $MBP --out $O/id/loadid$1-$2.jsonl --conc $1 > $O/id/loadid$1-$2.txt 2>&1)
  mark id loadid$1-$2 end; say "loadid c$1 $2: $(grep -m1 '^LOADID ' $O/id/loadid$1-$2.txt | cut -c1-900)"
  cmpid loadid$1-$2-vs-a1 $O/id/a1.jsonl $O/id/loadid$1-$2.jsonl; }
# ---- the identity block
up() { alive || { hsay "VIRHE: the server is not alive: stopping"; touch $O/cmd/END $O/cmd/GO; exit 1; }; }
md() { md5sum < $1 | cut -c1-8; }
hsay "idhand.sh start; md5 $(md5sum < $0 | cut -c1-8); switches $(fn4 hand-start)"
cp $0 $O/hand/
hsay "check answer content md5 $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["choices"][0]["message"].get("content"))' $O/check-answer-p1.json | md5sum | cut -c1-8) (file md5 $(md $O/check-answer-p1.json))"
gs 1 a1b; up; cmpid a1b-vs-a1 $O/id/a1.jsonl $O/id/a1b.jsonl; hsay "a1 md5 $(md $O/id/a1.jsonl) / a1b md5 $(md $O/id/a1b.jsonl)"
loadid 32 h; up; hsay "loadid32 md5 $(md $O/id/loadid32-h.jsonl)"
hsay "switches at the end of the identity block: $(fn4 hand-end)"
hsay "idhand.sh done: cmd/GO"
touch $O/cmd/GO
