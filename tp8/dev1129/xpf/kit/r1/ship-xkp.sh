#!/bin/bash
# ship-xkp.sh NODE [MB/s] (dev1129 XPF 29.11.; = tp8/kvix/kit/ship-kvix.sh, CTX / TAG / BASE / expected md5s changed): build
# radiance-local:ds41-xpf-xkp-c0076490 on NODE = ONE layer FROM radiance-local:ds41-dev-kvix-b9edb704 (the handover's base image, on both
# nodes) from dev1129/xpf/ctx = bin f7b4b9e6 (ds41-xpf-core c0076490 = ds41-pp-dev-kvix 64fac292 + lever XKP; cced77c8 above it is tests
# only), over the management network at MB/s (default 20); libr4d.so / deepseek41.so are the base image's (402f0bc5 / 0ac1b995). Then
# the image id, layer count and md5s read back in a container. Refuses when the node lacks the base or already has the tag.
# DRYRUN=1: no ssh at all -- checks the ctx locally (Dockerfile, bin md5) and prints the commands it would run.
set -uo pipefail
H=${1:?NODE}; RATE=${2:-20}; CTX=${CTX:-/home/mikoskinen/gpu/ds41/tp8/dev1129/xpf/ctx}; TAG=${TAG:-radiance-local:ds41-xpf-xkp-c0076490}
BASE=${BASE:-radiance-local:ds41-dev-kvix-b9edb704}; WANT_BIN=f7b4b9e6
GOT=$(md5sum $CTX/opt/radiance/bin/radiance | cut -c1-8)
[ "$GOT" = "$WANT_BIN" ] || { echo "ctx bin $GOT, expected $WANT_BIN"; exit 1; }
grep -qx "FROM $BASE" $CTX/Dockerfile || { echo "ctx Dockerfile is not FROM $BASE"; exit 1; }
if [ "${DRYRUN:-0}" != 0 ]; then
  echo "DRYRUN ship $TAG to $H at $RATE MB/s: ctx bin $GOT ok, Dockerfile FROM $BASE ok, $(cd $CTX && find opt -type f | wc -l) file(s) in opt"
  echo "  ssh -n $H docker image inspect $BASE   (must exist)"
  echo "  ssh -n $H docker image inspect $TAG    (must NOT exist)"
  echo "  (cd $CTX && tar -cf - Dockerfile opt) | zstd -3 -T4 | <paced $RATE MB/s> | ssh $H 'zstd -d -q | docker build -q -t $TAG -'"
  echo "  readback: bin/radiance $WANT_BIN, libr4d.so 402f0bc5, deepseek41.so 0ac1b995"
  exit 0
fi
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
echo "expect bin/radiance $WANT_BIN, libr4d.so 402f0bc5, deepseek41.so 0ac1b995"
