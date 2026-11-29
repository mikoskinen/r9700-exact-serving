#!/bin/bash
# ship-kvs.sh NODE [MB/s] (dev1129 KVS 29.11.; = tp8/kvix/kit/ship-kvix.sh 1:1, CTX / TAG / BASE / expected md5s changed): build radiance-local:ds41-kvs-psr-27f82e2f
# on NODE = ONE layer FROM radiance-local:ds41-dev-kvix-b9edb704 (the handover's image, on both nodes) from dev1129/kvs/ctx = bin fcad301a (ds41-kvs-psr 27f82e2f)
# + provenance (libr4d 402f0bc5 / deepseek41.so 0ac1b995 stay the base's), over the management network at MB/s (default 20); then the
# image id, layer count and md5s read back in a container. Refuses when the node lacks the base or already has the tag.
set -uo pipefail
H=${1:?NODE}; RATE=${2:-20}; CTX=${CTX:-/home/mikoskinen/gpu/ds41/tp8/dev1129/kvs/ctx}; TAG=${TAG:-radiance-local:ds41-kvs-psr-27f82e2f}
BASE=${BASE:-radiance-local:ds41-dev-kvix-b9edb704}
ssh -n $H "docker image inspect $BASE > /dev/null" || { echo "$H has no $BASE"; exit 1; }
ssh -n $H "docker image inspect $TAG > /dev/null 2>&1" && { echo "$H already has $TAG"; exit 1; }
( cd $CTX && tar -cf - Dockerfile opt ) | zstd -3 -T4 -q | python3 -c '
import sys, time
r = float(sys.argv[1]) * 1e6; i, o = sys.stdin.buffer, sys.stdout.buffer; t0 = time.time(); n = 0
while True:
    b = i.read(1 << 20)
    if not b: break
    o.write(b); n += len(b)
    d = n / r - (time.time() - t0)
    if d > 0: time.sleep(d)
o.flush(); sys.stderr.write("sent %d bytes in %.1f s\n" % (n, time.time() - t0))' $RATE | ssh $H "zstd -d -q | docker build -q -t $TAG -"
ssh -n $H "docker image inspect -f '{{.Id}} {{len .RootFS.Layers}} layers' $TAG; docker run --rm --network none --entrypoint sh $TAG -c 'cd /opt/radiance; md5sum bin/radiance share/radiance-a8/kernels/libr4d.so share/radiance-a8/architectures/deepseek41.so' | cut -c1-8,33-" || echo "$H: READBACK RUN FAILED"
echo "expect bin/radiance fcad301a, libr4d.so 402f0bc5, deepseek41.so 0ac1b995 (the base's)"
