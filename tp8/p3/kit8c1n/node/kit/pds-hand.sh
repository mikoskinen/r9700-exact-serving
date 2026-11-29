#!/bin/bash
# pds-hand.sh RUNDIR DEADLINE_EPOCH (lq232-tp4-pdsplit, 21.11.2026; run on gpu02 while the kit's lq-run.sh tp4ref waits in TP4HOLD): the
# prefill / decode split ceiling on ONE machine, kit tools only (the kit's own mb / orc / cold / setsw / fn4 / tgd lines, copied verbatim
# from lq-run.sh d9a62909; lq-lib.sh sourced for cool / mark / say). Arm A of lq231 (the pair draft set + dspark_mhr 4 / dspark_hs 0) is
# POSTed once; draft_occ 17 = drafted at c8 / c16, undrafted at c24 / c32 (lq-hero300-tp4f's best one-machine form per load). Order:
#   warm  mb c16 gens 1 (discarded: the first cell after a start reads low, lq231 / tp4f)
#   c16   D = kit oracle.py O1 (16 streams, GEN 4000, ~1k-token prompts, nonce first, window [20, 55] s), M = kit mb c16 gens 3; D M M D
#   c32   D (32, [25, 65] s), M = mb c32 gens 2; D M M D
#   P(i)  kit cold 16000, 64000 (deepq, prefix reset first)
#   c8    D (8, [15, 50] s), M = mb c8 gens 2; D M M D
#   P(ii) ds41_tests.py prefill 16000 (nonce first, max_tokens 8, cache_prompt false) in 1 / 4 / 8 processes launched together
# Before every cell: the kit's cool (<= 45 C) and a wait until the server runs no request (oracle.py leaves its streams to the server's cancel).
# A cell whose estimate passes DEADLINE_EPOCH is skipped (logged). At the end cmd/END + cmd/GO: the kit's ARMS file holds no cell, so the kit
# stops the server (keeplogs) and writes DONE.
set -u
O=${1:?RUNDIR}; DEADLINE=${2:?DEADLINE_EPOCH}
LOG=$O/run.log; CN=deepseek; URL=http://127.0.0.1:8090
KIT=$HOME/gpu/ds41/tp8-s4/kit; D=$HOME/gpu/ds41; T=$HOME/gpu/ds41/exl3-test; QA=$T/queue-ar
MBP=$D/mb.py; NCMB=$QA/dsmain/harness/ncmb3.py; DQ=$QA/deepq.py
COOLTO=${COOLTO:-150}   # the kit's cool, at most 150 s here (lq231: 0-31 s a cell)
. $KIT/lq-lib.sh
mkdir -p $O/hand $O/pf
ARMA='{"draft_occ": 17, "draft_dcap": 3, "draft_dcap_n": 108, "sched_tail_grid": 256, "draft_cost_age": 256, "draft_head_cut": 1, "dspark_mhr": 4, "dspark_hs": 0}'
hsay() { say "HAND $*"; }
# ---- verbatim from lq-run.sh (d9a62909)
tgd() { curl -s -m 10 $URL/admin/fn4 | python3 -c 'import json,sys; g = json.load(sys.stdin); print("tailgrid %s | dcap %s" % (json.dumps(g.get("tailgrid")), json.dumps(g.get("dcap"))))' 2>&1; }
stats() { curl -s -m 20 $URL/stats > $O/fn/stats-$1.json 2>/dev/null; }
pcreset() { curl -s -m 60 -o $O/fn/reset-$1.json -w '%{http_code}' -X POST -d '' $URL/reset_prefix_cache 2>/dev/null; }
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
orc() { cool $1; mark oracle $1 start; (cd $D && timeout 900 python3 $KIT/oracle.py $2 $3 $4 $5 $6 $1 $O > $O/mb/$1.txt 2>&1); mark oracle $1 end
  say "oracle $1: $(grep -m1 '^ORACLE ' $O/mb/$1.txt | cut -c1-900)"; }
setsw() {
  local i code; code=$(curl -s -m 30 -o $O/fn/set-$2.json -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d "$1" $URL/admin/fn4)
  for i in $(seq 20); do curl -s -m 10 $URL/admin/fn4 > $O/fn/get-$2.json; python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("switches", {}); sys.exit(0 if all(g.get(k) == v for k, v in w.items()) else 1)' "$1" $O/fn/get-$2.json && break
    curl -s -m 30 -o /dev/null $URL/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; sleep 1; done
  say "setsw $2 $1: HTTP $code, in force after $i tries"; }
# ---- the hand parts
idle() {   # wait (<= 90 s) until /metrics shows no running / waiting request
  local i r
  for i in $(seq 45); do
    r=$(curl -s -m 10 $URL/metrics | awk '/^vllm:num_requests_(running|waiting)/ {s += $2; n++} END {if (n) print s + 0; else print "none"}')
    [ "$r" = 0 ] && return 0; [ "$r" = none ] && { hsay "idle: no vllm:num_requests_* metric; going on"; return 0; }
    sleep 2; done
  hsay "idle: still $r requests after 90 s"; }
fits() {   # fits NAME EST_S
  [ $(( $(date +%s) + $2 )) -le $DEADLINE ] && return 0
  hsay "SKIP $1: estimate $2 s passes the deadline ($(date -d @$DEADLINE '+%T'))"; echo "$1" >> $O/hand/skipped.txt; return 1; }
up() { alive || { hsay "VIRHE: the server is not alive: stopping the hand cells"; touch $O/cmd/END $O/cmd/GO; exit 1; }; }
dcell() { fits $1 $3 || return 0; idle; orc $1 $2 4000 1000 $4 $5; up; }      # dcell NAME N EST WARM DUR
mcell() { fits $1 $3 || return 0; idle; mb $2 $4 ${1#c$2-}; up; }            # mcell NAME(cN-LABEL) N EST GENS
pfcell() {   # pfcell NAME N EST: N ds41_tests.py prefill 16000 processes launched together (nonce first: distinct prompts)
  local nm=$1 n=$2 k; fits $nm $3 || return 0; idle; cool pf-$nm
  say "pf $nm: switches $(fn4 pf-$nm)"; pcreset pf-$nm > /dev/null; stats pf-$nm-w0
  mark pf $nm start; : > $O/pf/$nm-launch.txt
  for k in $(seq $n); do echo "$k $(date +%s.%N)" >> $O/pf/$nm-launch.txt
    (cd $D && exec python3 -I $D/ds41_tests.py prefill --depths 16000 --reps 1 --calibrate 0 --cpt 3.95 > $O/pf/$nm-$k.txt 2>&1) & done
  wait; mark pf $nm end; stats pf-$nm-w1
  say "pf $nm (x$n together): $(python3 -c '
import json, sys, glob, statistics as st
nm, od = sys.argv[1], sys.argv[2]; r = []
for f in sorted(glob.glob(od + "/" + nm + "-[0-9]*.txt")):
    for l in open(f):
        if l.startswith("J "): r.append(json.loads(l[2:]))
t = [x["ttft"] for x in r if x.get("ttft")]; p = sum(x.get("prompt_tokens") or 0 for x in r)
print("%d of %s J lines, prompt tokens %d (each %s), cached %s, TTFT p50 %.3f / max %.3f s, sum prompt / max TTFT %.0f tok/s, errors %s" % (
      len(r), sys.argv[3], p, sorted(set(x.get("prompt_tokens") for x in r)), [x.get("cached") for x in r], st.median(t) if t else -1, max(t) if t else -1,
      p / max(t) if t else -1, [x.get("err") for x in r if x.get("err")]))' $nm $O/pf $n 2>&1 | cut -c1-900)"
  up; }

hsay "pds-hand.sh start (deadline $(date -d @$DEADLINE '+%F %T')); md5 $(md5sum < $0 | cut -c1-8)"
cp $0 $O/hand/
setsw "$ARMA" armA
up
fits warm-c16 75 && { idle; mb 16 1 warm; up; }
dcell o1-c16a 16 90 20 55; mcell c16-m16a 16 140 3; mcell c16-m16b 16 140 3; dcell o1-c16b 16 90 20 55
dcell o1-c32a 32 100 25 65; mcell c32-m32a 32 175 2; mcell c32-m32b 32 175 2; dcell o1-c32b 32 100 25 65
for dep in 16000 64000; do fits cold-$dep 60 && { idle; cold $dep; up; }; done
dcell o1-c8a 8 80 15 50; mcell c8-m8a 8 80 2; mcell c8-m8b 8 80 2; dcell o1-c8b 8 80 15 50
pfcell pf1 1 45; pfcell pf4 4 55; pfcell pf8 8 70
hsay "$(curl -s -m 10 $URL/admin/fn4 | python3 -c 'import json,sys; g = json.load(sys.stdin)["switches"]; print("switches at the end:", {k: g.get(k) for k in ("draft_occ", "draft_dcap", "draft_dcap_n", "sched_tail_grid", "draft_cost_age", "draft_head_cut", "dspark_mhr", "dspark_hs")})' 2>&1)"
hsay "pds-hand.sh done; skipped: [$(cat $O/hand/skipped.txt 2>/dev/null | tr '\n' ' ')]; cmd/END + cmd/GO"
touch $O/cmd/END $O/cmd/GO
