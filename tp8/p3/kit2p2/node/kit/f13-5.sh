#!/bin/bash
# f13-5.sh (gpu03): FINDINGS F13 arm (5), two CU splits back to back, same kit / image as f13-4
cd ~/gpu/ds41/tp8-s3hw || exit 1
export IMG=radiance-local:ds41-dev-b655b4e0 IMGID=8640c65f51df PHEAD=5000 ARMS="dA pA1 tg1"
DCU="0:0-15;1:0-15;2:0-15;3:0-15" PCU="0:16-63;1:16-63;2:16-63;3:16-63" ./f13-bench.sh f13-5a > ~/gpu/ds41/exl3-test/runs/xdsm/f13-5a.out 2>&1
for i in $(seq 60); do [ -z "$(docker ps -aq --filter status=running --filter status=exited --filter status=created)" ] && break; sleep 5; done
DCU="0:0-31;1:0-31;2:0-31;3:0-31" PCU="0:32-63;1:32-63;2:32-63;3:32-63" ./f13-bench.sh f13-5b > ~/gpu/ds41/exl3-test/runs/xdsm/f13-5b.out 2>&1
