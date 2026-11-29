#!/bin/bash
# lcd87.sh RUN_DIR [V] (tp8 loop DECODE round 82: QUEUE LC1 + lever DSPLIT = QUEUE D87) -- on a RUNNING pair (a HOLD start of BEST's served
# form on the D87 image; run on gpu02 next to the kit, DS41_URL = the leader): LC1's zero-build cells (kit/oracle.py O1: 8 closed-loop streams,
# every prompt admitted before the window) at ~1.1k / 64k / 128k contexts, with D87's in-process A/B at 64k and 128k over deepseek41's fn4
# idx_split: 1 (today: the balanced deal, nothing short split) vs V (default 18449 = 1 + 2 x 8 + 2048 x 9: the short-step split from live >= 8,192
# positions and >= 9 rows). Order lc1 (1) / lc64 (1) / lc64d (V) / lc128d (V) / lc128 (1), then IDENTITY: the three cold texts (16k / 64k / 130k,
# 64 tokens, prefix cache reset each) at idx_split 17 (K 8, M 2: one sequence's 2-6 decode rows split too) vs the kit's ov1 texts, and the
# switch put back. Reads: kit/steps.py RUN_DIR RUN_DIR/lc/oracle-windows.jsonl (full-row lane step p50 a window; DLANES=2) and the ORACLE
# lines (agg_dec_tps, tokens a step) in RUN_DIR/lc/lc.txt; with STAMP=1 the stamps' ds41_index_score* / ds41_index_topk* / index_candidates
# us a lane step by node per window. ~18 min (each 64k window prefills 8 x 64k fresh prompts, each 128k window 8 x 131k, each MIX window
# 4 x 131k + 4 x 2k; MIX=0 leaves the three MIX windows out).
set -u
O=${1:?RUN_DIR}; V=${2:-18449}; VI=${VI:-17}
URL=${DS41_URL:-http://127.0.0.1:8090}; K=$(cd "$(dirname "$0")" && pwd)
QA=$HOME/gpu/ds41/exl3-test/queue-ar; DQ=$QA/deepq.py; REF=$K/ref/ov1
L=$O/lc; mkdir -p $L $O/cold; S=$L/lc.txt
say() { echo "$(date '+%F %T') $*" | tee -a $S; }
UNDO=$(curl -s -m 10 $URL/admin/fn4 | python3 -c 'import json,sys; g = json.load(sys.stdin).get("switches", {}); print(json.dumps({"idx_split": g.get("idx_split", 1), "ix_ni": g.get("ix_ni", 0)}))')
setsw() {   # setsw JSON: POST, then read until in force (<= 20 tries)
  local i; curl -s -m 30 -o $L/set.json -X POST $URL/admin/fn4 -H 'Content-Type: application/json' -d "$1"
  for i in $(seq 20); do curl -s -m 10 $URL/admin/fn4 > $L/get.json
    python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("switches", {}); sys.exit(0 if all(g.get(k) == v for k, v in w.items()) else 1)' "$1" $L/get.json && return 0
    curl -s -m 30 -o /dev/null $URL/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; sleep 1
  done; say "setsw $1: NOT in force after 20 tries ($(head -c 300 $L/set.json))"; return 1; }
cell() {   # cell NAME CTX WARM DUR IDX_SPLIT [IX_NI] -- CTX a comma list = kit/oraclemix.py (one context a stream)
  setsw "{\"idx_split\": $5, \"ix_ni\": ${6:-0}}" || exit 1
  curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache
  local r o=oracle.py; case $2 in *,*) o=oraclemix.py ;; esac
  r=$(timeout $(( ${4%.*} + 300 )) python3 -I $K/$o 8 4000 $2 $3 $4 $1 $L 2>&1 | grep -m1 '^ORACLE ' | cut -c8-)
  say "$1 (ctx $2, idx_split $5, ix_ni ${6:-0}): ${r:-no ORACLE line}"
  sleep 20   # the canceled streams drain; cool
}
say "LC1 + D87 on $URL: arms idx_split 1 / $V, identity at $VI; undo $UNDO"
cell lc1    1100   20  55 1
cell lc64   65536  60 100 1
cell lc64d  65536  60 100 $V
cell lc128d 131072 110 150 $V
cell lc128  131072 110 150 1
# MIX (default on): 4 streams at ~128k beside 4 at ~2k (kit/oraclemix.py) -- lanes whose rows reach very differently, as Claude Code's mixed
# sessions: today / D87 / D87 + fn4 ix_ni 1 (lever IX-NI, exact, in every image: index_score writes no -inf past a row's reach, which today
# every short row of such a lane writes up to the long row's reach at each index layer)
if [ "${MIX:-1}" = 1 ]; then
  cell lcmix   131072,2000 70 130 1
  cell lcmixd  131072,2000 70 130 $V
  cell lcmixn  131072,2000 70 130 $V 1
fi
# identity (rule A): the cold texts with one sequence's decode rows split over the ranks
setsw "{\"idx_split\": $VI, \"ix_ni\": 0}" || exit 1
for d in 16000 64000 130000; do
  curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache
  t0=$(date +%s.%N)
  (cd $HOME/gpu/ds41 && timeout 2400 python3 $DQ $O/cold/cold-$d-d87.txt $d 64 > $O/cold/cold-$d-d87.out 2>&1)
  echo "{\"name\": \"cold$d-d87\", \"t0\": $t0, \"t1\": $(date +%s.%N)}" >> $L/cold-windows.jsonl
  say "cold $d at idx_split $VI: $(cmp -s $O/cold/cold-$d-d87.txt $REF/cold/cold-$d.txt && echo IDENTICAL || echo DIFFERENT) vs ov1 ($(md5sum < $O/cold/cold-$d-d87.txt | cut -c1-8)); $(grep -m1 '^DEEPQ ' $O/cold/cold-$d-d87.out | cut -c7-200)"
done
setsw "$UNDO"; say "switches back: $UNDO"
say "D87 lines on the leader: $(docker logs deepseek 2>&1 | grep -c 'tp8 loop D87'); last: $(docker logs deepseek 2>&1 | grep 'tp8 loop D87' | tail -1 | cut -c1-300)"
DLANES=2 python3 $K/steps.py $O $L/oracle-windows.jsonl 2>&1 | tee -a $S
# the colds' one-sequence decode steps at idx_split 17 (D87 at 2-6 rows): p50 ms of consecutive single-sequence decode steps and rows a
# step, beside lq280-vlh2ms at idx_split 1 (16k / 64k / 130k: p50 16.83 / 15.47 / 15.86 ms at q 3.7 / 2.5 / 2.4; FINDINGS DECODE NOTE 15:50)
docker logs -t deepseek 2>&1 | python3 -c '
import sys, re, json, datetime, statistics as st
W = [json.loads(l) for l in open(sys.argv[1])]
pat = re.compile(r"^(\S+)Z I lane (\d+) step (\d+) decode n_seq=1 n_tok=(\d+) .* ctx=(\d+)")
rows = []
for l in sys.stdin:
    m = pat.match(l)
    if m: rows.append((datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp(), int(m.group(3)), int(m.group(4)), int(m.group(5))))
for w in W:
    s = [r for r in rows if w["t0"] <= r[0] <= w["t1"]]
    d = [1000 * (s[i + 1][0] - s[i][0]) for i in range(len(s) - 1) if s[i + 1][1] == s[i][1] + 1]
    print("%s: %d one-sequence decode steps at ctx %s, step p50 %s ms, rows a step %.2f" % (w["name"], len(s), s[0][3] if s else "-", round(st.median(d), 2) if d else "-", st.mean(r[2] for r in s) if s else 0))
' $L/cold-windows.jsonl 2>&1 | tee -a $S
say LCD87-DONE
