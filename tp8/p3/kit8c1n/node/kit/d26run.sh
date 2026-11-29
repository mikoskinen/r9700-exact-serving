#!/bin/bash
# d26run.sh OUTNAME [IMG] (gpu03; DECODE round 22 = d25run.sh with the entrypoint /opt/d25/run-d26.sh, ~5-8 min): READY 08:30 step 1, D25 step 2 one-card byte + time checks on HIP card 0 (c4:00) with the
# pair down; = q2run.sh's frame (named container, 2-s heat watch 100 / 105 C, riser AER before / after, amdgpu fault count).
set -u
N=${1:?OUTNAME}; IMG=${2:-radiance-local:ds41-dev-309e08e7}
O=$HOME/gpu/ds41/exl3-test/runs/xdsm/tp8loop/$N
[ -e $O ] && { echo "$O exists"; exit 1; }
[ "$(docker ps -q | wc -l)" = 0 ] || { echo "containers running: not starting"; exit 1; }
mkdir -p $O
aer() { local b s=""; for b in 0000:00:03.1 0000:01:00.0 0000:02:00.0 0000:03:00.0 0000:40:03.1 0000:46:00.0 0000:47:00.0 0000:48:00.0; do
  s="$s $b:$(awk '$1=="TOTAL_ERR_COR"{print $2}' /sys/bus/pci/devices/$b/aer_dev_correctable 2>/dev/null)/$(awk '$1=="TOTAL_ERR_NONFATAL"{print $2}' /sys/bus/pci/devices/$b/aer_dev_nonfatal 2>/dev/null)/$(awk '$1=="TOTAL_ERR_FATAL"{print $2}' /sys/bus/pci/devices/$b/aer_dev_fatal 2>/dev/null)"; done; echo "${s# }"; }
HWS=$(for b in c4:00.0 83:00.0 48:00.0 03:00.0; do ls -d /sys/bus/pci/devices/0000:$b/hwmon/hwmon* | head -1; done)
echo "start $(date '+%F %T') image $IMG caps $(for h in $HWS; do echo -n "$(( $(cat $h/power1_cap) / 1000000 ))W "; done)| AER $(aer) | kernel amdgpu faults $(journalctl -k -b --no-pager 2>/dev/null | grep -ciE 'amdgpu.*(page fault|gpu reset|ring .*timeout|VM_L2_PROTECTION|hang)')" > $O/d26run.log
docker run -d --name d26-$N --network none --device /dev/kfd --device /dev/dri \
  --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
  --security-opt seccomp=unconfined --user $(id -u):$(id -g) -e HIP_VISIBLE_DEVICES=0 \
  -v $O:/out --entrypoint /opt/d25/run-d26.sh $IMG /out >> $O/d26run.log 2>&1
mj=0; mm=0
while [ -n "$(docker ps -q -f name=^/d26-$N$)" ]; do
  for h in $HWS; do j=$(( $(cat $h/temp2_input) / 1000 )); m=$(( $(cat $h/temp3_input) / 1000 ))
    [ $j -gt $mj ] && mj=$j; [ $m -gt $mm ] && mm=$m
    if [ $j -ge 105 ] || [ $m -ge 100 ]; then echo "STOP HOT hotspot $j memory $m ($h)" >> $O/d26run.log; docker stop -t 5 d26-$N; break 2; fi; done
  sleep 2
done
echo "end $(date '+%F %T') exit $(docker inspect -f '{{.State.ExitCode}}' d26-$N) max hotspot $mj C memory $mm C | AER $(aer) | kernel amdgpu faults $(journalctl -k -b --no-pager 2>/dev/null | grep -ciE 'amdgpu.*(page fault|gpu reset|ring .*timeout|VM_L2_PROTECTION|hang)')" >> $O/d26run.log
docker logs d26-$N > $O/container.log 2>&1
docker rm d26-$N > /dev/null
cat $O/d26run.log; cat $O/summary.txt 2>/dev/null | head -40
