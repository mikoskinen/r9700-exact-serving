#!/bin/bash
# d53prun.sh OUTDIR (tp8 loop D53, DECODE round 68) -- PREEMPTION BY RECOMPUTE that the cards actually reach (kit/d53pcell.py), on a RUNNING
# pair (a HOLD start with a small KV pool; run on gpu02 next to the kit after the start's own cells). Steps, the prefix cache reset before each run:
#   plan    the pool from /metrics (radiance:kv_cache_max_tokens), N = D53_N (32) prompts of P = 0.90 x pool / N tokens, G = 0.30 x pool / N
#           tokens out each (ignore_eos, greedy): the set is 1.20 x the pool, its prompts 0.90 x
#   ref     the N requests through R workers (R x (P + G) <= 0.80 x the pool): the reference texts, 0 preemptions expected
#   press   all N at once: the decode growth runs the pool out -> preemption by recompute (vllm:num_preemptions_total > 0)
#   press2  (REPEAT=1, default) the same again: the victims and their recompute points differ run to run, the texts may not
# Pass: press / press2 vs ref IDENTICAL N / N, preemptions > 0 in press / press2 and 0 in ref, 0 HTTP errors. Prints one line a step.
set -u
O=${1:?OUTDIR}
URL=${DS41_URL:-http://127.0.0.1:8090}; K=$(cd "$(dirname "$0")" && pwd)
mkdir -p $O; S=$O/d53prun.txt
reset() { curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache; }
echo "D53PRUN-START $(date '+%F %T') url $URL" | tee -a $S
timeout 900 python3 -I $K/d53pcell.py $O plan 2>&1 | tee -a $S | grep -q '^D53PLAN ' || { echo "D53PRUN: plan failed" | tee -a $S; exit 1; }
PH="ref press"; [ "${REPEAT:-1}" = 1 ] && PH="$PH press2"
for p in $PH; do
  reset
  timeout 3600 python3 -I $K/d53pcell.py $O run $p 2>&1 | tee -a $S | grep -m1 '^D53P ' > /dev/null || echo "D53PRUN: $p gave no D53P line" | tee -a $S
done
rc=0
for p in ${PH#ref }; do python3 -I $K/d53pcell.py $O cmp ref $p 2>&1 | tee -a $S || rc=1; done
python3 -I - "$O" "$PH" <<'EOF' | tee -a $S
import json, os, sys
o, ph = sys.argv[1], sys.argv[2].split()
for p in ph:
    f = os.path.join(o, p, "summary.json")
    if not os.path.exists(f):
        print("D53PSUM %s: no summary" % p); continue
    s = json.load(open(f))
    want = (s["preemptions"] == 0) if p == "ref" else (s["preemptions"] > 0)
    print("D53PSUM %s: conc %d, wall %.1f s, preemptions %d (forced %d, first at %s s) -- %s; KV usage max %.3f, waiting max %d, running max %d, "
          "HTTP errors %d, short replies %s" % (p, s["conc"], s["wall_s"], s["preemptions"], s["forced"], s["first_preemption_s"],
          "as wanted" if want else ("NOT WANTED (ref preempted: lower D53_REFFILL)" if p == "ref" else "NO PREEMPTION: the cell did not reach the path"),
          s["kv_usage_max"], s["waiting_max"], s["running_max"], s["errors"], s["not_full"] or "none"))
EOF
echo "D53PRUN-DONE $(date '+%F %T') rc $rc" | tee -a $S
exit $rc
