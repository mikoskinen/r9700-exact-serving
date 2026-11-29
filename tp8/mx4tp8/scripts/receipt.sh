#!/bin/bash
# receipt.sh [OUT] (workstation, 26.11. MXFP4 TP8): both running pair nodes' placement receipt lines (read-only docker logs): VRAM budget,
# weights by tier, mover slab / pool slots, prefill staging ring, arena lends, kv size, refused / not taken lines, expert prefetch.
O=${1:-/dev/stdout}
for hc in gpu02:deepseek gpu03:deepseek-fol; do h=${hc%%:*}; c=${hc##*:}
  echo "=== $h $c"
  ssh -n $h "docker logs $c 2>&1 | grep -v 'dbg resolve' | grep -A16 -m1 'VRAM budget, per card' | cut -c1-200;
    docker logs $c 2>&1 | grep -v 'dbg resolve' | grep -E 'weights by tier|experts  .*of it|I\[[0-9]\] mover:|prefill staging|activation arena: lends|kv: the cache can grow|expert prefetch|not taken|refus|layer ranges|ETP|host pool|resident units|n-gram table' | cut -c1-420 | head -40"
done > $O 2>&1
