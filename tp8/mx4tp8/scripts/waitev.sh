#!/bin/bash
# waitev.sh FILE PATTERN [MAXS] (MXFP4 TP8 agent 2): return when PATTERN appears in FILE, or a new 'PREFILL TEAM READY' / 'KERNEL TEAM READY'
# line appears in COORD.md, or MAXS seconds pass (default 1500). Prints what fired.
F=${1:?FILE}; P=${2:?PATTERN}; MAX=${3:-1500}; C=/home/mikoskinen/gpu/ds41/tp8/loop/COORD.md
SEEN=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/ready-seen.txt   # the count of READY lines already handled (updated by hand: seen.sh)
n0=$(cat $SEEN 2>/dev/null || grep -vE '^[0-9:]+ MXFP4 TP8 --' $C | grep -cE '(PREFILL|KERNEL) TEAM READY|PREFILL15 READY|^[0-9:]+ RSA READY|-> MXFP4 TP8.*READY'); t0=$(date +%s)
while :; do
  grep -qE "$P" $F 2>/dev/null && { echo "EVENT $P: $(grep -E "$P" $F | tail -1 | cut -c1-200)"; exit 0; }
  n=$(grep -vE '^[0-9:]+ MXFP4 TP8 --' $C | grep -cE '(PREFILL|KERNEL) TEAM READY|PREFILL15 READY|^[0-9:]+ RSA READY|-> MXFP4 TP8.*READY'); [ "$n" -gt "$n0" ] && { echo "READY LINE: $(grep -vE '^[0-9:]+ MXFP4 TP8 --' $C | grep -E '(PREFILL|KERNEL) TEAM READY|PREFILL15 READY|^[0-9:]+ RSA READY|-> MXFP4 TP8.*READY' | tail -1 | cut -c1-400)"; exit 0; }
  [ $(( $(date +%s) - t0 )) -ge $MAX ] && { echo "TIMEOUT $MAX s; $(tail -2 $F | cut -c1-200)"; exit 0; }
  sleep 20
done
