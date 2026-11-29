#!/bin/bash
# f15-c32.sh (gpu03, 18.11. 07:37, tp8 loop TEST side, READY 07:23 (C) + 06:59 (M2)): the 0:20 proxy alone on ds41-dev-0d035ce2, 32 rows
# in one pass (--max-num-seqs 32, mb c32), profiled. (A) = f15m-prof (16 rows, same image).
cd ~/gpu/ds41/tp8-s4/kit || exit 1
export IMG=radiance-local:ds41-dev-0d035ce2 IMGID=0f7a52eb805a SEQS=32 MBN=32
for i in $(seq 120); do [ -z "$(docker ps -aq --filter status=running --filter status=exited --filter status=created)" ] && [ "$(pgrep -fc 'lq-run[.]sh')" = 0 ] && break; sleep 5; done
PROF=1 ./f15-proxy.sh f15c-prof32 > ~/gpu/ds41/exl3-test/runs/xdsm/f15c-prof32.out 2>&1
