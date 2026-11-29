#!/bin/bash
# dsnap.sh LABEL (MXFP4 TP8 agent 27.11. 08:5x, coordinator drift protocol step 3): gpu02 host + card state readable without root ->
# ~/gpu/ds41/tp8/mx4tp8/drift/LABEL.txt. If the leader container runs: its engine log's host-pool / n-gram lines + the engine's smaps_rollup.
L=${1:?LABEL}; O=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/drift/$L.txt
ssh -n gpu02 'date -Is; echo "== free -m"; free -m; echo "== meminfo"; cat /proc/meminfo; echo "== vmstat thp/compact"; grep -E "^(thp_|compact_)" /proc/vmstat;
 echo "== buddyinfo"; cat /proc/buddyinfo; echo "== cards"; for d in /sys/class/drm/card*/device; do b=$(basename $(readlink -f $d)); [ -e $d/mem_info_vram_used ] && echo "$b vram_used $(cat $d/mem_info_vram_used) gtt_used $(cat $d/mem_info_gtt_used) vis_vram_used $(cat $d/mem_info_vis_vram_used 2>/dev/null)"; done;
 echo "== /dev/shm"; ls -la /dev/shm | head -40; du -sh /dev/shm 2>/dev/null; echo "== thp"; for f in /sys/kernel/mm/transparent_hugepage/*; do [ -f $f ] && echo "$(basename $f): $(cat $f)"; done; cat /sys/kernel/mm/transparent_hugepage/shmem_enabled 2>/dev/null;
 echo "== hugepages"; grep -E "Huge" /proc/meminfo; echo "== containers"; docker ps --format "{{.Names}} {{.Status}}";
 if docker inspect deepseek >/dev/null 2>&1; then echo "== engine log host-pool / n-gram"; docker logs deepseek 2>&1 | grep -iE "host pool|pinned|n-gram|ngram|filled|reused" | cut -c1-250 | head -30;
   p=$(docker inspect -f "{{.State.Pid}}" deepseek); for c in $(pgrep -P $p) $p; do [ -r /proc/$c/smaps_rollup ] && { echo "== smaps_rollup pid $c $(cat /proc/$c/comm)"; cat /proc/$c/smaps_rollup; }; done 2>/dev/null; fi' > $O 2>&1
echo "$L -> $O ($(wc -l < $O) lines)"
