#!/bin/bash
# p30run.sh OUTNAME (gpu03; TEST side round 8): READY 21:50 (+ 22:05 / 22:27) PREFILL P30 (a), ONE card HIP 1 = 83:00, a5run.sh's 2-s heat watch
# (stop rule 100 / 105 C); the kit's run-p30a.sh (598fb1c2) mounted read-only at /kit, output /out/p30a.
set -u
N=${1:?OUTNAME}; O=$HOME/gpu/ds41/exl3-test/runs/xdsm/tp8loop/$N; K=$HOME/gpu/ds41/tp8-s4/kit
[ -e $O ] && { echo "$O exists"; exit 1; }
mkdir -p $O
HW=$(ls -d /sys/bus/pci/devices/0000:83:00.0/hwmon/hwmon* | head -1)
echo "start $(date '+%F %T') power cap $(( $(cat $HW/power1_cap) / 1000000 )) W run-p30a $(md5sum < $K/run-p30a.sh | cut -c1-8)" > $O/p30run.log
docker run -d --name p30-$N --network none --device /dev/kfd --device /dev/dri \
  --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
  --security-opt seccomp=unconfined --user $(id -u):$(id -g) -e HIP_VISIBLE_DEVICES=1 \
  -v $K:/kit:ro -v $O:/out --entrypoint /bin/sh radiance-local:ds41-a5-ace3c252 /kit/run-p30a.sh /out/p30a >> $O/p30run.log 2>&1
mj=0; mm=0; mp=0
while [ -n "$(docker ps -q -f name=^/p30-$N$)" ]; do
  j=$(( $(cat $HW/temp2_input) / 1000 )); m=$(( $(cat $HW/temp3_input) / 1000 )); p=$(( $(cat $HW/power1_average) / 1000000 ))
  [ $j -gt $mj ] && mj=$j; [ $m -gt $mm ] && mm=$m; [ $p -gt $mp ] && mp=$p
  if [ $j -ge 105 ] || [ $m -ge 100 ]; then echo "STOP HOT hotspot $j memory $m" >> $O/p30run.log; docker stop -t 5 p30-$N; break; fi
  sleep 2
done
echo "end $(date '+%F %T') exit $(docker inspect -f '{{.State.ExitCode}}' p30-$N) max hotspot $mj C memory $mm C power $mp W" >> $O/p30run.log
docker logs p30-$N > $O/container.log 2>&1
docker rm p30-$N > /dev/null
cat $O/p30run.log
