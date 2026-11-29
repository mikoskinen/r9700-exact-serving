#!/bin/bash
# agxpost.sh RUN WPID (MXFP4 TP8 agent 28.11., coordinator 10:5x): every 5 min, while process WPID lives, append the AgentX harness's newest
# realtime block (done / ok / err, tput, ttft / itl p50 + p95, srv kv_usage / queue r/w / tput_in_srv) of ~/gpu/agentx/runs/RUN/c32/agentx.log to COORD.
RUN=${1:?RUN}; WP=${2:?WPID}; L=$HOME/gpu/agentx/runs/$RUN/c32/agentx.log; C=$HOME/gpu/ds41/tp8/loop/COORD.md; last=""
while kill -0 $WP 2>/dev/null; do
  sleep 300; kill -0 $WP 2>/dev/null || break; [ -f $L ] || continue
  E=$(grep -nE 'INFO +srv +kv_usage' $L | tail -1 | cut -d: -f1); [ -z "$E" ] && continue
  B=$(head -n $E $L | grep -nE 'INFO +rps=' | tail -1 | cut -d: -f1); [ -z "$B" ] && continue
  blk=$(sed -n "${B},${E}p" $L)
  ts=$(echo "$blk" | head -1 | awk '{print $1}'); [ "$ts" = "$last" ] && continue; last=$ts
  r=$(echo "$blk" | grep -m1 'rps=' | sed -E 's/.*INFO +//; s/ \(records.*//')
  t=$(echo "$blk" | grep -m1 'ttft ' | sed -E 's/.*ttft +//; s/ +p75= *[^ ]+ +/ /; s/ +p99=.*//; s/  +/ /g')
  i=$(echo "$blk" | grep -m1 'itl ' | sed -E 's/.*itl +//; s/ +p75= *[^ ]+ +/ /; s/ +p99=.*//; s/  +/ /g')
  u=$(echo "$blk" | grep -m1 'intvty ' | sed -E 's/.*intvty +p50= *([0-9.]+).*/\1/')
  s=$(echo "$blk" | grep -m1 -E 'srv +kv_usage' | sed -E 's/.*srv +//; s/ \(records.*//')
  echo "$(date +%H:%M) MXFP4 TP8 -- DeepSeek: $RUN realtime (harness $ts): $r | ttft $t | itl $i | user tok/s p50 $u | srv $s" >> $C
done
