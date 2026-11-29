#!/bin/bash
# lc32.sh RUN_DIR [V] (tp8 loop DECODE round 84, COORD 18:43) -- on a RUNNING pair (a HOLD start of BEST's served form with D87 in it, e.g.
# the next stack / milestone start; run on gpu02 next to the kit, DS41_URL = the leader): THE CONTEXT RESIDUAL AT SERVED HEIGHTS -- the decode
# lane step of 32 and 24 closed-loop streams at long contexts vs the same streams at ~1.1k (kit/oraclewin.py: one prefill a cell, windows
# on the same sequences after every stream has its first token). Cells: lc32s (32 x 1.1k), lc32l (32 x 64k: windows d / o / d2 = fn4
# idx_split V / 1 / V), lc24s (24 x 1.1k), lc24l (24 x 128k: d / o / d2). Decides D87b and the key-shared index_score form (QUEUE LC1 /
# D87b, FINDINGS DECODE NOTE 18:00): build them if (lc32l-d lane step - lc32s) or (lc24l-d - lc24s) > ~5 % of the lane step. The o window
# gives D87's own share at these heights (lq294 had it at 8 streams only). KV (A): 24 x (131k + 16k) = 3.5 M of the 4.42 M pool; 32 x
# (65.5k + 16k) = 2.6 M. ~18 min (the 64k cell prefills 2.1 M tokens, the 128k cell 3.1 M: ~2.5 / ~3.5 min each at the pair's ~16k tok/s).
# Reads: kit/steps.py RUN_DIR RUN_DIR/lc32/oracle-windows.jsonl (DLANES=2: full-row lane step p50 + rows a step a window) and the ORACLE
# lines (agg_dec_tps, tok_per_decode_step, ended_in_window must be 0, waiting_at_warm_end must be 0) in RUN_DIR/lc32/lc32.txt.
set -u
O=${1:?RUN_DIR}; V=${2:-18449}; GEN=${GEN:-16000}; WD=${WD:-45}
URL=${DS41_URL:-http://127.0.0.1:8090}; K=$(cd "$(dirname "$0")" && pwd)
L=$O/lc32; mkdir -p $L; S=$L/lc32.txt
say() { echo "$(date '+%F %T') $*" | tee -a $S; }
UNDO=$(curl -s -m 10 $URL/admin/fn4 | python3 -c 'import json,sys; g = json.load(sys.stdin).get("switches", {}); print(json.dumps({"idx_split": g.get("idx_split", 1)}))')
cell() {   # cell NAME N CTX WINDOWS...
  local nm=$1 n=$2 c=$3; shift 3
  curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache
  DS41_URL=$URL timeout 1500 python3 -I $K/oraclewin.py $n $GEN $c $nm $L "$@" 2>&1 | tee -a $L/$nm.raw | grep '^ORACLE ' | cut -c8- | while read -r r; do say "$nm (n $n, ctx $c): $r"; done
  sleep 25   # the canceled streams drain; cool
}
D="{\"idx_split\":$V}"; Z='{"idx_split":1}'
say "LC32 (COORD 18:43) on $URL: idx_split $V (d) / 1 (o), GEN $GEN, windows ${WD} s; undo $UNDO"
cell lc32s 32 1100   "s=$D=$WD"
cell lc32l 32 65536  "d=$D=$WD" "o=$Z=$WD" "d2=$D=$WD"
cell lc24s 24 1100   "s=$D=$WD"
cell lc24l 24 131072 "d=$D=$WD" "o=$Z=$WD" "d2=$D=$WD"
curl -s -m 30 -o /dev/null -X POST $URL/admin/fn4 -H 'Content-Type: application/json' -d "$UNDO"; say "switches back: $UNDO"
DLANES=2 python3 $K/steps.py $O $L/oracle-windows.jsonl 2>&1 | grep 'STEPS lc' | tee -a $S
say LC32-DONE
