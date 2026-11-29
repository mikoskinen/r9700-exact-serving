#!/bin/bash
# warmrun.sh OUTDIR [CELLS] (tp8 loop P49, PREFILL round 41) -- WARM TURNS on a RUNNING server (a HOLD start of the pair, or a one-machine tp4ref start; run
# next to the kit): a long head the prefix cache holds + N new rows, the shape of a Claude Code turn. Each cell HEAD/NEW (tokens, ~25 a line):
#   reset -> t1 (the head + the task, cold) -> t2 (the head + NEW new lines + the task: a prefix hit) -> reset -> t2c (t2's prompt cold)
# and prints one line: t2's TTFT / prompt / cached tokens against t2c's cold TTFT, t1's TTFT, and t2 vs t2c text (IDENTICAL = the resume is exact).
# Cells (CELLS, default all): 16k-2k 64k-2k 64k-4k 64k-8k 128k-2k (16000/2048 ...). Read with it the leader's (and with RADIANCE_PP_PF_TIMELINE=1
# the follower's) PF timeline line of each t2: heads / passes / waits of a one-chunk prompt (P49: ~2k new rows at 64k = ONE chunk on the
# one-process grid, the two nodes one after the other: A 133.7 + 312.3 + 60.5 ms + the crossings ~0.51 s from START P42's last 64k chunk).
# WARM_COMPLETIONS=1 for a model without a chat template (the host smoke). ~3 min at BEST's rates.
set -u
O=${1:?OUTDIR}; CELLS=${2:-16k-2k 64k-2k 64k-4k 64k-8k 128k-2k}
URL=${DS41_URL:-http://127.0.0.1:8090}; K=$(cd "$(dirname "$0")" && pwd)
mkdir -p $O; S=$O/warmrun.txt
reset() { curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache; }
one() { timeout 900 python3 -I $K/warmcell.py $O/$1 $2 $3 $4 2>&1 | grep -m1 '^WARMCELL ' | cut -c10-; }
for c in $CELLS; do
  h=${c%-*}; n=${c#*-}   # 64k = 64,000 head tokens, 2k = 2,048 new; plain numbers as given (the host smoke: 600-200)
  case $h in *k) H=$(( ${h%k} * 1000 )) ;; *) H=$h ;; esac; case $n in *k) N=$(( ${n%k} * 1024 )) ;; *) N=$n ;; esac
  reset; a=$(one $c t1 $H $N); b=$(one $c t2 $H $N); reset; d=$(one $c t2c $H $N)
  python3 -I -c 'import json,sys
def j(s):
    try: return json.loads(s)
    except Exception: return {}
a, b, d = j(sys.argv[2]), j(sys.argv[3]), j(sys.argv[4])
same = "IDENTICAL" if b.get("status") == 200 and d.get("status") == 200 and b.get("tokens") and b.get("md5") == d.get("md5") else "DIFFERENT"
print("%s: t2 TTFT %.3f s (prompt %s, cached %s, new %s) vs t2c cold %.3f s (prompt %s, cached %s) = %+.1f %%; t1 cold %.3f s (prompt %s); t2 vs t2c text %s (%s / %s)%s" % (
    sys.argv[1], b.get("ttft", -1), b.get("prompt_tokens"), b.get("cached"),
    (b.get("prompt_tokens") or 0) - (b.get("cached") or 0), d.get("ttft", -1), d.get("prompt_tokens"), d.get("cached"),
    100.0 * (b.get("ttft", 0) / d["ttft"] - 1) if d.get("ttft", 0) > 0 else 0.0, a.get("ttft", -1), a.get("prompt_tokens"), same,
    b.get("md5"), d.get("md5"), "" if all(x.get("status") == 200 for x in (a, b, d)) else " -- STATUS %s / %s / %s" % (a.get("status"), b.get("status"), d.get("status"))))' \
    "$c" "$a" "$b" "$d" | tee -a $S
done
echo "WARMRUN-DONE $(date '+%F %T')" | tee -a $S
