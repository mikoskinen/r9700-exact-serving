#!/bin/bash
# ship-all.sh NODE [MB/s] (dev1129 ALL 29.11.; = xpf/kit/ship-xpf.sh with the ctx md5 list + a free-disk floor; FOR THE INSTALLER, after the
# release): build the combined image radiance-local:ds41-dev1129-all-<engine8>-<lib8>-<arch8> (kit/TAG) on NODE = ONE layer FROM
# radiance-local:ds41-dev-kvix-b9edb704 (the handover's base, on both nodes) from dev1129/all/image/ctx (bin/radiance + libr4d.so +
# deepseek41.so + provenance, ~221 MB, ~90 MB zstd) over the management network at MB/s (default 20, one stream). Then the image id,
# layer count and the three md5s read back in a container. Refuses: a ctx file whose md5 differs from image/ctx.md5, a Dockerfile not
# FROM the base, a node without the base, a node that already has the tag, < 3 GB free in the node's docker root.
# DRYRUN=1: the local checks + the node's read-only facts (image inspect, docker root free space); nothing sent, nothing built.
set -uo pipefail
H=${1:?NODE}; RATE=${2:-20}; A=/home/mikoskinen/gpu/ds41/tp8/dev1129/all; CTX=${CTX:-$A/image/ctx}; TAG=${TAG:-$(cat $A/kit/TAG)}
BASE=${BASE:-radiance-local:ds41-dev-kvix-b9edb704}; MD5=${MD5:-$A/image/ctx.md5}; MINGB=${MINGB:-3}
( cd $CTX && md5sum -c --quiet $MD5 ) || { echo "ctx differs from image/ctx.md5: not shipping"; exit 1; }
grep -qx "FROM $BASE" $CTX/Dockerfile || { echo "ctx Dockerfile is not FROM $BASE"; exit 1; }
W() { grep " opt/radiance/$1\$" $A/image/ctx.md5 | cut -c1-8; }
WB=$(W bin/radiance); WL=$(W share/radiance-a8/kernels/libr4d.so); WS=$(W share/radiance-a8/architectures/deepseek41.so)
echo "ship $TAG to $H at $RATE MB/s: ctx = image/ctx.md5 (bin $WB, libr4d $WL, deepseek41.so $WS), FROM $BASE"
base=$(ssh -n -o ConnectTimeout=10 $H "docker image inspect -f '{{.Id}}' $BASE 2>/dev/null | cut -c8-19")
have=$(ssh -n $H "docker image inspect -f '{{.Id}}' $TAG 2>/dev/null | cut -c8-19")
free=$(ssh -n $H "df -BG --output=avail \$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /) | tail -1 | tr -dc 0-9")
echo "  $H: base ${base:-MISSING}, tag ${have:-not there}, docker root ${free:-?} GB free (floor $MINGB)"
ok=1; [ -n "$base" ] || ok=0; [ -z "$have" ] || ok=0; [ "${free:-0}" -ge $MINGB ] || ok=0
if [ "${DRYRUN:-0}" != 0 ]; then
  echo "  DRYRUN would run: (cd $CTX && tar -cf - Dockerfile opt) | zstd -3 -T4 | <paced $RATE MB/s> | ssh $H 'zstd -d -q | docker build -q -t $TAG -'"
  echo "  DRYRUN readback expected: bin/radiance $WB, libr4d.so $WL, deepseek41.so $WS"
  [ $ok = 1 ] && echo "  DRYRUN: $H ready for the ship" || echo "  DRYRUN NOTE: $H would be REFUSED (base / tag / disk above)"; exit 0; fi
[ $ok = 1 ] || { echo "REFUSED on $H (base / tag / disk above)"; exit 1; }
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
got=$(ssh -n $H "docker run --rm --network none --entrypoint sh $TAG -c 'cd /opt/radiance; md5sum bin/radiance share/radiance-a8/kernels/libr4d.so share/radiance-a8/architectures/deepseek41.so'" | cut -c1-8 | tr '\n' ' ')
ssh -n $H "docker image inspect -f '{{.Id}} {{len .RootFS.Layers}} layers' $TAG" | cut -c8-
[ "$got" = "$WB $WL $WS " ] && echo "$H: readback OK ($got)" || { echo "$H: READBACK MISMATCH: got [$got], want [$WB $WL $WS]"; exit 1; }
