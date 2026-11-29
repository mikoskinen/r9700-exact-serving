#!/bin/bash
# d55run.sh OUTDIR [HEAD_TOKENS] (tp8 loop D55, DECODE round 40) -- siblings over one long head (kit/d55cell.py) on a RUNNING pair (a HOLD start;
# run on gpu02 next to the kit, after the start's own cells). Cells, the prefix cache reset before each request / cell:
#   alone   A, B, C, D one after another, a reset before each (the reference texts; each TTFT = a cold head + its task)
#   burst   A, then B / C / D at once as soon as A's first token is out (A still has ~400 tokens to decode)
#   burst2  the same again (the repeat)
#   together / together2  A, B, C, D at once (tp8 loop D55b: siblings at the same moment; only RADIANCE_SCHED_PUB_HOLD_MS helps them)
# Prints one line a cell (TTFT, cached tokens, md5 per request) and a text check: burst / burst2 vs alone, request by request.
# Read: with RADIANCE_SCHED_PUB_PROMPT=1 in the start's XPPX, B / C / D's cached ~ the head (~HEAD_TOKENS) and their TTFT well under alone's;
# without it, cached ~0 and TTFT ~ a cold head each; 'together' gets cached only with the hold (D55b). Texts IDENTICAL always.
# ~5 min at BEST's rates (HEAD 15000).
# LONG=1 (tp8 loop D57): + L alone (its reference) and cells long / long2 (L = the head + ~30k tokens of its own, B / C / D 0.3 s after it:
# with fn4 sched_srf 2 + RADIANCE_SCHED_PUB_HOLD_MS, before D57 the burst waited for the hold's bound; with D57 B / C / D hit the head and
# their TTFT ~ L's head time + their own); texts vs alone. ~+3 min.
set -u
O=${1:?OUTDIR}; H=${2:-15000}
URL=${DS41_URL:-http://127.0.0.1:8090}; K=$(cd "$(dirname "$0")" && pwd)
mkdir -p $O; S=$O/d55run.txt
reset() { curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache; }
line() {   # line CELL JSONLINE...
  python3 -I -c 'import json,sys
rs = []
for a in sys.argv[2:]:
    if a: rs += json.loads(a).get("requests") or []
print("%s: %s" % (sys.argv[1], ", ".join("%s TTFT %.3f s, %s / %s cached, %s" % (r["name"], r["ttft"], r["cached"], r["prompt_tokens"],
      r["md5"] + ("" if r["status"] == 200 and not r["err"] else " ERR %s %s" % (r["status"], r["err"]))) for r in rs)))' "$@" | tee -a $S; }
a=()
for k in A B C D; do
  reset
  a+=("$(timeout 900 python3 -I $K/d55cell.py $O/alone alone $H $k 2>&1 | grep -m1 '^D55CELL ' | cut -c9-)")
done
[ "${LONG:-0}" = 1 ] && { reset; a+=("$(timeout 900 python3 -I $K/d55cell.py $O/alone alone $H L 2>&1 | grep -m1 '^D55CELL ' | cut -c9-)"); }
line alone "${a[@]}"
CELLS="burst burst2 together together2"; [ "${LONG:-0}" = 1 ] && CELLS="$CELLS long long2"
for c in $CELLS; do
  reset
  line $c "$(timeout 900 python3 -I $K/d55cell.py $O/$c ${c%2} $H 2>&1 | grep -m1 '^D55CELL ' | cut -c9-)"
done
for c in $CELLS; do
  for k in A B C D L; do
    [ -e $O/$c/$k.txt ] || [ "$k" != L ] || continue
    [ "${c%2}" = long ] && [ "$k" = A ] && continue
    if [ ! -s $O/$c/$k.txt ] || [ ! -s $O/alone/$k.txt ]; then echo "$c $k vs alone: EMPTY (no text)"
    elif cmp -s $O/$c/$k.txt $O/alone/$k.txt; then echo "$c $k vs alone: IDENTICAL"; else echo "$c $k vs alone: DIFFERENT"; fi
  done
done | tee -a $S
echo "D55RUN-DONE $(date '+%F %T')" | tee -a $S
