#!/bin/bash
# ship-small.sh [NODE] [MB/s] (track small 29.11.; = p3k/kit/ship-p3k.sh, CTX / TAG / expected md5s changed; FOR THE COORDINATOR, after the
# owner releases gpu03): build the SMALL image on NODE (default gpu03) = ONE layer FROM ds41-dev-ars-6fdcc290 from tp8/dev1129/small/image/ctx
# = the base's bin 9af60f7f + libr4d de20db1f (ds41-small-lib 89b44461) + deepseek41.so 36034efd (ds41-small-arch 715c06b5) + provenance,
# over the management network at MB/s (default 20); then the image id, layer count and md5s read back in a container. Refuses when the
# node lacks the base or already has the tag.
set -uo pipefail
H=${1:-gpu03}; RATE=${2:-20}; S=/home/mikoskinen/gpu/ds41/tp8/dev1129/small; CTX=${CTX:-$S/image/ctx}; TAG=${TAG:-$(cat $S/image/TAG)}
BASE=${BASE:-radiance-local:ds41-dev-ars-6fdcc290}
( cd $CTX && find opt -type f -exec md5sum {} + | cut -c1-8,33- | sort -k2 ) | diff -q - $S/image/ctx.md5 > /dev/null || { echo "ctx differs from image/ctx.md5: not shipping"; exit 1; }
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
echo "expect bin/radiance 9af60f7f, libr4d.so de20db1f, deepseek41.so 36034efd"
