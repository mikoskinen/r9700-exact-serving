#!/bin/bash
# srfrun.sh OUTDIR [CELLS] (tp8 loop P44, PREFILL round 36) -- fn4 sched_srf's A/B on a RUNNING pair (a HOLD start of the image that carries the
# switch; run on gpu02 next to the kit, after the start's own cells): concurrent cold prompts (kit/srfcell.py) with the prefix cache reset before
# every cell, sched_srf POSTed before it and applied by one tiny request (a switch lands at a step release). Cells (CELLS, default all):
#   alone     16000 x4 one after another (each prompt's lone text and TTFT; prompt 0 = deepq's cold-16000 = the cold cell's text vs ov1)
#   t2-s0 / t2-s2      16000,16000 together at sched_srf 0 / 2
#   t4-s0 / t4-s2      16000 x4 together at 0 / 2
#   u2-s0 / u2-s2      16000,8000 together at 0 / 2 (the shorter second: 2 runs it first)
#   w2-s0 / w2-s2      64000,16000 together at 0 / 2 (a span prompt: its wide pieces go over the lanes while the other sits out)
#   aloneu             64000 + 8000 alone (the lone texts of w2's first and u2's second prompt: prompt k of a cell is at offset 1200 + k x 400000)
# Prints one line a cell (mean / max TTFT, wall, md5s) and a text check: every together cell's prompt k vs the same prompt alone.
# Leaves sched_srf at 0. Needs ~/gpu/ds41/ds41_tests.py (as deepq.py). ~20 min at BEST's rates. Checks the texts first (srfcell.py plan:
# distinct prompts, prompt 0 = deepq's) and stops with SRFRUN-ABORT if they are not.
set -u
O=${1:?OUTDIR}; CELLS=${2:-alone t2-s0 t2-s2 t4-s0 t4-s2 u2-s0 u2-s2 aloneu w2-s0 w2-s2}
URL=${DS41_URL:-http://127.0.0.1:8090}; K=$(cd "$(dirname "$0")" && pwd)
mkdir -p $O; S=$O/srfrun.txt
# the prompt texts first (no request): every cell's prompts distinct, prompt 0 = deepq's (srfcell.py plan; PREFILL round 53)
for p in 16000,16000,16000,16000 64000,8000 16000,8000 64000,16000; do
  python3 -I $K/srfcell.py $O/plan $p plan 2>&1 | tee -a $S | grep -q '^SRFPLAN ' || { echo "SRFRUN-ABORT texts $p: see above" | tee -a $S; exit 2; }
done
sw() { curl -s -m 20 -X POST -H 'Content-Type: application/json' -d "{\"sched_srf\": $1}" $URL/admin/fn4 > $O/fn4-post-$1.json
       python3 -I -c 'import json,sys,urllib.request
b = json.dumps({"model": sys.argv[2], "messages": [{"role": "user", "content": "ok"}], "max_tokens": 1, "temperature": 0}).encode()
urllib.request.urlopen(urllib.request.Request(sys.argv[1] + "/v1/chat/completions", b, {"Content-Type": "application/json"}), timeout=120).read()' \
         $URL deepseek-v4.1-flash > /dev/null 2>&1
       curl -s -m 20 $URL/admin/fn4 | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["switches"].get("sched_srf"))'; }
cell() {   # cell NAME SRF DEPTHS MODE
  local got; got=$(sw $2)
  curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache
  local l; l=$(timeout 900 python3 -I $K/srfcell.py $O/$1 $3 $4 2>&1 | grep -m1 '^SRFCELL ' | cut -c9-)
  python3 -I -c 'import json,sys
d = json.loads(sys.argv[1]) if sys.argv[1] else {}
p = d.get("prompts") or []
print("%s sched_srf %s (read back %s) %s %s: ok %s, TTFT mean %.3f / max %.3f s, wall %.3f s; per prompt %s" % (sys.argv[2], sys.argv[3], sys.argv[4],
      sys.argv[6], sys.argv[5], d.get("ok"), d.get("ttft_mean", -1), d.get("ttft_max", -1), d.get("wall", -1),
      ", ".join("%d: %.3f s %s (text %s, %s tok, cached %s)" % (x["depth"], x["ttft"], x["md5"], x.get("pmd5"), x["prompt_tokens"], x["cached"]) for x in p if x)))' \
    "$l" $1 $2 "$got" $3 $4 | tee -a $S; }
for c in $CELLS; do
  case $c in
    alone)  cell alone 0 16000,16000,16000,16000 alone ;;
    aloneu) cell aloneu 0 64000,8000 alone ;;
    t2-s0)  cell t2-s0 0 16000,16000 together ;;   t2-s2) cell t2-s2 2 16000,16000 together ;;
    t4-s0)  cell t4-s0 0 16000,16000,16000,16000 together ;;   t4-s2) cell t4-s2 2 16000,16000,16000,16000 together ;;
    u2-s0)  cell u2-s0 0 16000,8000 together ;;   u2-s2) cell u2-s2 2 16000,8000 together ;;
    w2-s0)  cell w2-s0 0 64000,16000 together ;;   w2-s2) cell w2-s2 2 64000,16000 together ;;
    *) echo "unknown cell $c" | tee -a $S ;;
  esac
done
sw 0 > /dev/null
# texts: prompt k of a together cell vs the same prompt (depth and offset k) alone -- alone/ or aloneu/ p<k>-<depth>.txt
for d in $O/t2-* $O/t4-* $O/u2-* $O/w2-*; do
  [ -d $d ] || continue
  for f in $d/p*.txt; do
    [ -s $f ] || continue; b=$(basename $f); r=""
    for a in alone aloneu; do [ -s $O/$a/$b ] && r=$O/$a/$b; done
    [ -n "$r" ] || continue
    cmp -s $f $r && echo "$(basename $d) $b vs alone: IDENTICAL" || echo "$(basename $d) $b vs alone: DIFFERENT"
  done
done | tee -a $S
echo "SRFRUN-DONE $(date '+%F %T')" | tee -a $S
