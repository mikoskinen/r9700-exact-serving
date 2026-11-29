#!/bin/bash
# dreads.sh LABEL (MXFP4 TP8 agent 27.11. 09:4x, drift protocol: coordinator 09:31 + PREFILL 09:35): non-root reads on BOTH nodes ->
# ~/gpu/ds41/tp8/mx4tp8/drift/LABEL-<node>.txt: /proc/vmstat (thp / compact / pgmigrate / numa), /proc/interrupts amdgpu + mlx5 lines,
# per-CPU cpuidle state usage, the engine's threads (tid, psr = CPU, %cpu, comm) and its affinity. Take one before and one after a cold;
# diff the two with dreaddiff.py.
L=${1:?LABEL}; D=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/drift
for n in gpu02 gpu03; do
  ssh -n $n 'date +%s.%N; echo "== vmstat"; grep -E "^(thp_|compact_|pgmigrate_|numa_|pgfault|pgmajfault|nr_isolated)" /proc/vmstat;
   echo "== interrupts"; head -1 /proc/interrupts | wc -w; grep -E "amdgpu|mlx5" /proc/interrupts | tr -s " ";
   echo "== cpuidle"; for c in /sys/devices/system/cpu/cpu[0-9]*; do echo -n "$(basename $c)"; for s in $c/cpuidle/state*; do [ -r $s/usage ] && echo -n " $(cat $s/name)=$(cat $s/usage)/$(cat $s/time)"; done; echo; done;
   echo "== threads"; p=$(pgrep -x radiance | head -1); [ -n "$p" ] && { taskset -cp $p 2>/dev/null; ps -L -o tid,psr,pcpu,stat,comm -p $p | sort -k3 -nr | head -24; }' > $D/$L-$n.txt 2>&1
done
echo "$L: $(wc -l < $D/$L-gpu02.txt) / $(wc -l < $D/$L-gpu03.txt) lines"
