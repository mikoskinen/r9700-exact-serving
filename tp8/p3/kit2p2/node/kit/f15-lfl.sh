#!/bin/bash
# f15-lfl.sh (gpu03, 18.11. 07:00, tp8 loop TEST side, READY 06:12 (2) b / c): the 0:20 proxy alone on ds41-dev-0d035ce2 with 16
# always-full streams (max-num-seqs 16, mb 32 clients), profiled then unprofiled.
cd ~/gpu/ds41/tp8-s4/kit || exit 1
export IMG=radiance-local:ds41-dev-0d035ce2 IMGID=0f7a52eb805a SEQS=16 MBN=16
for i in $(seq 60); do [ -z "$(docker ps -aq --filter status=running --filter status=exited --filter status=created)" ] && [ "$(pgrep -fc 'lq-run[.]sh')" = 0 ] && break; sleep 5; done
PROF=1 ./f15-proxy.sh f15m-prof > ~/gpu/ds41/exl3-test/runs/xdsm/f15l-prof.out 2>&1
for i in $(seq 60); do [ -z "$(docker ps -aq --filter status=running --filter status=exited --filter status=created)" ] && break; sleep 5; done
PROF=0 ./f15-proxy.sh f15m-plain > ~/gpu/ds41/exl3-test/runs/xdsm/f15m-plain.out 2>&1
touch ~/gpu/ds41/exl3-test/runs/xdsm/tp8loop/f15m-plain/LFL-DONE
