#!/bin/bash
# lcx.sh RUN_DIR (tp8 loop DECODE round 85, QUEUE LC2 / LC3) -- lc32.sh's cells with the cells and windows as ARGUMENTS (lc32.sh d283bb8b
# stays as it is): on a RUNNING pair (a HOLD start; run on gpu02 next to the kit, DS41_URL = the leader). Each cell = N closed-loop streams
# at ~CTX tokens prefilled ONCE (kit/oraclewin.py), then its windows on the same sequences, each window an fn4 JSON held WD s.
#   CELLS  "name:N:CTX ..."              default "lc32s:32:1100 lc32l:32:65536"
#   WINS   "w=JSON ..."  (every cell)    default "d={\"idx_split\":18449}"
#   UNDO   the fn4 JSON written back at the end (default: the GET values of every key the WINS name; a key whose GET value is -1
#          ('never requested', e.g. pp_tband) may be refused on POST -- pass UNDO = the start's value then; a refusal is printed)
# LC2 (the long-context residual BY OP): a start with RADIANCE_AQL_STAMP=1 (card 0, both nodes), default CELLS / WINS (~12 min), then
#   kit/lcops.py on each node's stamps: lc32s-d vs lc32l-d.
# LC3 (the cut for the long-context shape, at --pp-cut 10,33 + D46 / D50 / D51's envs): WINS='t4={"pp_tband":4} b0={"pp_tband":0}
#   t5={"pp_tband":5}' CELLS="lc32l:32:65536 lc24l:24:131072" (t4 = W(10,32)'s decode in process, b0 = static 10,33, t5 = D51's bound rule).
# GEN (default 24000, lc32.sh's 16000): a stream must not END before the last window -- lq297's lc32l (warm 465 s) and lc24l (warm 778 s)
# streams finished their 16000 tokens at ~23-25 tok/s during the later windows and restarted with a fresh prompt (finish=length in the
# leader log), so lc32l-o / -d2 and every lc24l window held prefill. KV (A): 32 x (~73k + 24k) = 3.1 M of a 4.42 M (10,32) pool.
# Reads: RUN_DIR/lcx/lcx.txt -- ORACLE lines (ended_in_window and waiting_at_warm_end must be 0) and the STEPS lines (kit/steps.py,
# DLANES=2: full-row lane step p50 + rows a step a window); RUN_DIR/lcx/oracle-windows.jsonl (t0 / t1 a window) for kit/lcops.py.
set -u
O=${1:?RUN_DIR}; GEN=${GEN:-24000}; WD=${WD:-45}
CELLS=${CELLS:-"lc32s:32:1100 lc32l:32:65536"}; WINS=${WINS:-'d={"idx_split":18449}'}
URL=${DS41_URL:-http://127.0.0.1:8090}; K=$(cd "$(dirname "$0")" && pwd)
L=$O/lcx; mkdir -p $L; S=$L/lcx.txt
say() { echo "$(date '+%F %T') $*" | tee -a $S; }
KEYS=$(for w in $WINS; do echo "${w#*=}"; done | python3 -c 'import json,sys; k=[]; [k.extend(x for x in json.loads(l) if x not in k) for l in sys.stdin if l.strip()]; print(" ".join(k))')
UNDO=${UNDO:-$(curl -s -m 10 $URL/admin/fn4 | python3 -c 'import json,sys; g = json.load(sys.stdin).get("switches", {}); ks = sys.argv[1:]; print(json.dumps({k: g.get(k) for k in ks if k in g}))' $KEYS)}
ARGS=(); for w in $WINS; do ARGS+=("${w%%=*}=${w#*=}=$WD"); done
say "LCX on $URL: cells '$CELLS', windows ${WINS} (${WD} s each), GEN $GEN; undo $UNDO"
for c in $CELLS; do
  IFS=: read -r nm n ctx <<< "$c"
  curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache
  DS41_URL=$URL timeout 1800 python3 -I $K/oraclewin.py $n $GEN $ctx $nm $L "${ARGS[@]}" 2>&1 | tee -a $L/$nm.raw | grep '^ORACLE ' | cut -c8- | while read -r r; do say "$nm (n $n, ctx $ctx): $r"; done
  sleep 25   # the canceled streams drain; cool
done
HC=$(curl -s -m 30 -o $L/undo.out -w '%{http_code}' -X POST $URL/admin/fn4 -H 'Content-Type: application/json' -d "$UNDO")
say "switches back: $UNDO (HTTP $HC$( [ "$HC" = 200 ] || echo ": REFUSED -- $(head -c 300 $L/undo.out); set them by hand or pass UNDO=..." ))"
RX=$(for c in $CELLS; do printf '%s|' "${c%%:*}"; done); RX=${RX%|}
DLANES=2 python3 $K/steps.py $O $L/oracle-windows.jsonl 2>&1 | grep -E "^STEPS ($RX)-" | tee -a $S
say LCX-DONE
