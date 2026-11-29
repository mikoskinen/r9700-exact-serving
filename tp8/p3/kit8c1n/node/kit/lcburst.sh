#!/bin/bash
# lcburst.sh RUN_DIR [N] [CTX] (tp8 loop PREFILL round 78, QUEUE P79) -- on a RUNNING pair (a HOLD start of BEST's served form; run on gpu02 next
# to the kit, DS41_URL = the leader): A BURST OF LONG COLD PROMPTS BESIDE DECODE (AgentX's session starts) -- N streams send a CTX-token cold prompt
# at once and decode once their first token is in (kit/oraclewin.py: the warm-up ends when every stream has its first token; one 15-s window
# after it); the cell's number is all_first_token_s (the burst's last first token). lq297's lc32l (32 x 64k, BEST's switches, pp_long_bg 0):
# 465.1 s = 4.3k prompt tok/s vs 15.7k for a lone 64k; the --prefill-interleave hold kept the prompts' lanes from admitting them 19,584 plans
# and their chunks ran as ~3.7k-row home MIXED steps beside ~22 decode rows (kit/burstread.py). Arms (switches POSTed BEFORE the burst):
#   b0  {"pp_long_bg": 0}                           = BEST (lq297's form)
#   lb  {"pp_long_bg": 2}                           = lever LBG: a long prompt's chunks to the idle BG lanes, no interleave hold armed
#   lbi {"pp_long_bg": 2, "sched_interleave": 0}    = + no --prefill-interleave hold at all (the bound of the hold)
#   b0b {"pp_long_bg": 0}                           = b0 again (drift)
# tp8 loop PREFILL round 79 (QUEUE R79; images from UPDATE 56 on -- an older image refuses the value: the arm is then SKIPPED, named REFUSED):
#   lbt {"pp_long_bg": 50}                          = LBG 2 + LBT (+ 16: the BG lanes fed while a lane's prefill hold runs) + LBN (+ 32: no
#                                                     time hold -- home MIXED chunks and BG pieces side by side): fills the ~40 % both nodes
#                                                     idled in lq297's b0 burst (leader working 61.3 %, follower 60.4 %)
#   lbt18 {"pp_long_bg": 18}                        = LBG 2 + LBT under LBG's 5 s time hold
# tp8 loop PREFILL round 80 (QUEUE P79b; images from UPDATE 57 on, else SKIPPED as REFUSED):
#   lbw {"pp_long_bg": 114}                         = lbt + LBW (+ 64: an IDLE BG lane's piece is the span piece an idle engine plans there,
#                                                     4,096 rows at --prefill-span 2 instead of <= 2,048: half the BG round trips a row)
#   lbw66 {"pp_long_bg": 66}                        = lb (BEST's LBG 2) + LBW
# ARMS="nm:json nm:json ..." picks / orders arms (default: b0 lb lbt lbt18 lbw lbw66 lbi b0b). Read beside burstread.py: the NODE-IDLE lines (both nodes,
# RADIANCE_PP_NODE_IDLE=2 in BEST's start) inside each arm's T0..T1 -- kit/burstfill.py RUN_DIR (leader log) FOLLOWER_LOG_GZ (NEW, round 79).
# Reads: the ORACLE lines in RUN_DIR/burst/burst.txt (all_first_token_s, then the window's agg_dec_tps / ms_decode_step); after the run, per
# arm: python3 kit/burstread.py RUN_DIR/engine-deepseek-p1.log.gz MINTOK T0 T1 with the 'BURST arm T0 T1' lines below (UTC epoch s): tok/s,
# per-prompt plan -> token / at the scheduler, chunks home MIXED vs lent, P68 whys. Identity: rule A (the same chunks on the one-process grid,
# LBG's pieces = lane_alone_chunk's); the texts are not compared here (lq283 / lq292 identity rows for LBG). ~4 x (burst + 40 s).
set -u
O=${1:?RUN_DIR}; N=${2:-16}; CTX=${3:-65536}; GEN=${GEN:-16000}; WD=${WD:-15}
URL=${DS41_URL:-http://127.0.0.1:8090}; K=$(cd "$(dirname "$0")" && pwd)
L=$O/burst; mkdir -p $L; S=$L/burst.txt
say() { echo "$(date '+%F %T') $*" | tee -a $S; }
post() { curl -s -m 30 -o /dev/null -w '%{http_code}' -X POST $URL/admin/fn4 -H 'Content-Type: application/json' -d "$1"; }
UNDO=$(curl -s -m 10 $URL/admin/fn4 | python3 -c 'import json,sys; g = json.load(sys.stdin).get("switches", {}); print(json.dumps({"pp_long_bg": g.get("pp_long_bg", 0), "sched_interleave": -1}))')
cell() {   # cell ARM SWITCHES
  local nm=$1 sw=$2
  curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache
  say "arm $nm: POST $sw -> $(post "$sw")"
  sleep 3
  local t0=$(date -u +%s)
  DS41_URL=$URL timeout 1500 python3 -I $K/oraclewin.py $N $GEN $CTX burst-$nm $L "w=$sw=$WD" 2>&1 | tee -a $L/$nm.raw | grep '^ORACLE ' | cut -c8- | while read -r r; do say "$nm (n $N, ctx $CTX): $r"; done
  say "BURST $nm $t0 $(date -u +%s)"
  sleep 25   # the canceled streams drain
}
say "LCBURST (QUEUE P79) on $URL: N $N, CTX $CTX, GEN $GEN; undo $UNDO"
ARMS=${ARMS:-'b0:{"pp_long_bg": 0} lb:{"pp_long_bg": 2} lbt:{"pp_long_bg": 50} lbt18:{"pp_long_bg": 18} lbw:{"pp_long_bg": 114} lbw66:{"pp_long_bg": 66} lbi:{"pp_long_bg": 2, "sched_interleave": 0} b0b:{"pp_long_bg": 0}'}
# split on ' NAME:' boundaries (the JSON holds spaces)
echo "$ARMS" | python3 -c 'import re,sys; [print(m.group(1) + "\t" + m.group(2)) for m in re.finditer(r"(\w+):(\{[^}]*\})", sys.stdin.read())]' > $L/arms.tsv
while IFS=$'\t' read -r nm sw <&3; do   # fd 3: the cells' programs never read the arm list
  code=$(post "$sw")
  if [ "$code" != 200 ]; then say "arm $nm: POST $sw -> $code REFUSED (an image before UPDATE 56 / 57?): skipped"; continue; fi
  cell "$nm" "$sw"
done 3< $L/arms.tsv
say "switches back: $UNDO -> $(post "$UNDO")"
say LCBURST-DONE
