#!/bin/bash
# f15-both.sh (gpu03): FINDINGS F15 (1) the 0:20 proxy alone profiled, then (3) the same unprofiled; image ds41-dev-f7a2fcbf
cd ~/gpu/ds41/tp8-s4/kit || exit 1
export IMG=radiance-local:ds41-dev-f7a2fcbf IMGID=cf76f57c8381
PROF=1 ./f15-proxy.sh f15-prof > ~/gpu/ds41/exl3-test/runs/xdsm/f15-prof.out 2>&1
for i in $(seq 60); do [ -z "$(docker ps -aq --filter status=running --filter status=exited --filter status=created)" ] && break; sleep 5; done
PROF=0 ./f15-proxy.sh f15-plain > ~/gpu/ds41/exl3-test/runs/xdsm/f15-plain.out 2>&1
