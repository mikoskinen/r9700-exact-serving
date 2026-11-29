#!/bin/bash
# ship-xmc.sh HOST [RATE MB/s] (26.11. MXFP4 TP8): build radiance-local:ds41-mx4-xmc1 on HOST from its context (FROM the node's own
# radiance-local:ds41-dev-eb89cc25) through ssh over the management network, rate-capped; then the two libr4d md5s inside on HOST.
set -uo pipefail
H=${1:?HOST}; RATE=${2:-5}; CTX=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/build/xmc/ctx; TAG=radiance-local:ds41-mx4-xmc1
ssh -n $H "docker image inspect -f '{{.Id}}' radiance-local:ds41-dev-eb89cc25" | cut -c8-19
( cd $CTX && tar -cf - Dockerfile libr4d.so PROVENANCE-mx4xmc.txt ) | zstd -3 -T4 -q | python3 -c '
import sys, time
r = float(sys.argv[1]) * 1e6; i, o = sys.stdin.buffer, sys.stdout.buffer; t0 = time.time(); n = 0
while True:
    b = i.read(1 << 20)
    if not b: break
    o.write(b); n += len(b)
    d = n / r - (time.time() - t0)
    if d > 0: time.sleep(d)
o.flush(); sys.stderr.write("sent %d bytes in %.1f s\n" % (n, time.time() - t0))' $RATE | ssh $H "zstd -d -q | docker build -q -t $TAG -"
ssh -n $H "docker image inspect -f '{{.Id}} {{len .RootFS.Layers}} layers' $TAG; docker run --rm --network none --entrypoint sh $TAG -c 'md5sum /opt/radiance/share/radiance/kernels/libr4d.so /opt/radiance/share/radiance-xmc/kernels/libr4d.so'"
