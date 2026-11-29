#!/bin/bash
# p30orun.sh OUTNAME [IMG] (gpu03 or gpu02; PREFILL round 21, READY 09:26 step 1): P30o's one-card check = r4d_selftest --case fp8a8e8 of the image's
# libr4d (quant_act_fp8_ue8m0 and gemm_fp8a8e8_b32 vs libref + P30W times) on HIP card 0 (c4:00), pair down; = d22run.sh's frame (named container,
# 2-s heat watch 100 / 105 C, riser AER before / after, amdgpu fault count). summary.txt = the PASS / FAIL lines + the P30W lines.
set -u
N=${1:?OUTNAME}; IMG=${2:-radiance-local:ds41-devpf-466a063d}
O=$HOME/gpu/ds41/exl3-test/runs/xdsm/tp8loop/$N
[ -e $O ] && { echo "$O exists"; exit 1; }
[ "$(docker ps -q | wc -l)" = 0 ] || { echo "containers running: not starting"; exit 1; }
mkdir -p $O
aer() { local b s=""; for b in 0000:00:03.1 0000:01:00.0 0000:02:00.0 0000:03:00.0 0000:40:03.1 0000:46:00.0 0000:47:00.0 0000:48:00.0; do
  s="$s $b:$(awk '$1=="TOTAL_ERR_COR"{print $2}' /sys/bus/pci/devices/$b/aer_dev_correctable 2>/dev/null)/$(awk '$1=="TOTAL_ERR_NONFATAL"{print $2}' /sys/bus/pci/devices/$b/aer_dev_nonfatal 2>/dev/null)/$(awk '$1=="TOTAL_ERR_FATAL"{print $2}' /sys/bus/pci/devices/$b/aer_dev_fatal 2>/dev/null)"; done; echo "${s# }"; }
HWS=$(for b in c4:00.0 83:00.0 48:00.0 03:00.0; do ls -d /sys/bus/pci/devices/0000:$b/hwmon/hwmon* | head -1; done)
echo "start $(date '+%F %T') image $IMG caps $(for h in $HWS; do echo -n "$(( $(cat $h/power1_cap) / 1000000 ))W "; done)| AER $(aer) | kernel amdgpu faults $(journalctl -k -b --no-pager 2>/dev/null | grep -ciE 'amdgpu.*(page fault|gpu reset|ring .*timeout|VM_L2_PROTECTION|hang)')" > $O/p30orun.log
docker run -d --name p30o-$N --network none --device /dev/kfd --device /dev/dri \
  --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
  --security-opt seccomp=unconfined --user $(id -u):$(id -g) -e HIP_VISIBLE_DEVICES=0 \
  -v $O:/out --entrypoint /opt/radiance/bin/r4d_selftest $IMG /opt/radiance/share/radiance/kernels/libr4d.so --case fp8a8e8 >> $O/p30orun.log 2>&1
mj=0; mm=0
while [ -n "$(docker ps -q -f name=^/p30o-$N$)" ]; do
  for h in $HWS; do j=$(( $(cat $h/temp2_input) / 1000 )); m=$(( $(cat $h/temp3_input) / 1000 ))
    [ $j -gt $mj ] && mj=$j; [ $m -gt $mm ] && mm=$m
    if [ $j -ge 105 ] || [ $m -ge 100 ]; then echo "STOP HOT hotspot $j memory $m ($h)" >> $O/p30orun.log; docker stop -t 5 p30o-$N; break 2; fi; done
  sleep 2
done
echo "end $(date '+%F %T') exit $(docker inspect -f '{{.State.ExitCode}}' p30o-$N) max hotspot $mj C memory $mm C | AER $(aer) | kernel amdgpu faults $(journalctl -k -b --no-pager 2>/dev/null | grep -ciE 'amdgpu.*(page fault|gpu reset|ring .*timeout|VM_L2_PROTECTION|hang)')" >> $O/p30orun.log
docker logs p30o-$N > $O/container.log 2>&1
docker rm p30o-$N > /dev/null
grep -E 'PASS|FAIL|ok |P30W|failure' $O/container.log > $O/summary.txt
cat $O/p30orun.log; tail -3 $O/summary.txt; echo "$(grep -c FAIL $O/summary.txt) FAIL lines, $(grep -c P30W $O/summary.txt) P30W lines"
