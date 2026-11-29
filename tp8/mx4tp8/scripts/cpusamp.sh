#!/bin/bash
# cpusamp.sh RUN LABEL (MXFP4 TP8 agent 27.11. 12:3x, coordinator 12:12): around RUN's first 131k cold, on gpu02 (+ gpu03 control): mpstat -P ALL 1,
# pidstat -t of the engine (threads' CPU and core), /proc/softirqs + amdgpu / mlx5 lines of /proc/interrupts before and after -> drift/LABEL-*.txt.
RUN=${1:?RUN}; L=${2:?LABEL}; D=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/drift; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN
until ssh -n gpu02 "grep -q 'QCELL sw r ' $R/run.log 2>/dev/null"; do sleep 1; done
for n in gpu02 gpu03; do ssh -n $n "cat /proc/softirqs; grep -E 'amdgpu|mlx5' /proc/interrupts | tr -s ' '" > $D/$L-irq0-$n.txt & done; wait
for n in gpu02 gpu03; do ssh -n $n "mpstat -P ALL 1 16" > $D/$L-mpstat-$n.txt 2>&1 &
  ssh -n $n "p=\$(pgrep -x radiance | head -1); pidstat -t -p \$p 1 16" > $D/$L-pidstat-$n.txt 2>&1 & done
until ssh -n gpu02 "grep -q 'QCELL cold 130000 H1' $R/run.log 2>/dev/null"; do sleep 1; done
for n in gpu02 gpu03; do ssh -n $n "cat /proc/softirqs; grep -E 'amdgpu|mlx5' /proc/interrupts | tr -s ' '" > $D/$L-irq1-$n.txt & done; wait
echo "$L samples saved"
